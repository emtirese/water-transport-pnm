"""9d persistent pending metadata, exclusive claims and explicit revalidation.

No arrival time, Eq.19, filling update, ownership transfer by reservation or
dynamic arbitration. Priorities/order are prescribed test/controller inputs.
"""
from copy import deepcopy
import json
from .reduced_event_volume import evaluate_event,event_revision
from .reduced_liquid_ownership import validate_evolution_state

STATUSES={'proposed','reserved','filling_throat','at_target','filling_pore','blocked','completed','cancelled'}
LEGAL={
    'proposed':{'reserved','blocked','cancelled','completed'},
    'reserved':{'filling_throat','at_target','filling_pore','blocked','cancelled','completed'},
    'filling_throat':{'at_target','blocked','cancelled'},
    'at_target':{'filling_pore','completed','blocked','cancelled'},
    'filling_pore':{'completed','blocked','cancelled'},
    'blocked':{'proposed','reserved','filling_throat','at_target','filling_pore','cancelled','completed'},
    'completed':set(),'cancelled':set()}


def make_pending_event(network,state,capillary,proposal, *, event_id,initiation_key=0):
    if not isinstance(event_id,str) or not event_id:raise ValueError('Nonempty stable event ID required')
    event=evaluate_event(network,state,capillary,proposal)
    event.update({'schema':'reduced_pending_event_v1','event_id':event_id,'initiation_key':int(initiation_key),
        'initiated':bool((event['candidate_throat_id'] is not None and state['throat.liquid_volume'][event['candidate_throat_id']]>0)
                         or (event['candidate_throat_id'] is None and state['pore.liquid_volume'][event['target_pore_id']]>0)),
        'claims':[],'history':[]})
    if event['initiated'] and event['status']=='proposed':event['status']=event['stage']
    return event


def refresh_pending(network,state,capillary,event, *, allow_revalidation=False,_validated=False,_revision=None):
    if event.get('schema')!='reduced_pending_event_v1' or event.get('status') not in STATUSES:raise ValueError('Invalid pending event schema/status')
    old=deepcopy(event)
    if not _validated:validate_evolution_state(network,state,capillary)
    for key,size in (('target_pore_id',network.Np),('source_pore_id',network.Np),('candidate_throat_id',network.Nt)):
        value=old.get(key)
        if value is not None and (not isinstance(value,int) or isinstance(value,bool) or not 0<=value<size):raise ValueError('Invalid persistent event index: '+key)
    if old['status']=='cancelled':return old
    revision=event_revision(state,capillary) if _revision is None else _revision
    stale=old['revision']!=revision
    if stale and not allow_revalidation:
        old.update(status='blocked',reason='stale_snapshot_requires_explicit_revalidation',claims=[]);return old
    # Actual source ownership may change ONLY through a recorded prescribed
    # contact remap. A reservation cannot change the physical owner itself.
    proposal=deepcopy(old)
    if proposal.get('owner_kind')=='physical' and str(proposal['owner_id']) in state.get('owner_remap',{}):
        proposal['owner_id']=state['owner_remap'][str(proposal['owner_id'])]
    fresh=evaluate_event(network,state,capillary,proposal,validated=True,_revision=revision)
    fresh.update({k:deepcopy(old[k]) for k in ('schema','event_id','initiation_key','initiated','history')})
    t=fresh.get('candidate_throat_id');p=fresh.get('target_pore_id')
    fresh['initiated']=fresh['initiated'] or (t is not None and state['throat.liquid_volume'][t]>0) or (t is None and state['pore.liquid_volume'][p]>0)
    fresh['claims']=[] if stale or fresh['status'] in ('blocked','completed') else deepcopy(old.get('claims',[]))
    if fresh['status']=='proposed' and fresh['initiated']:fresh['status']=fresh['stage']
    elif fresh['status']=='proposed' and old['status']=='reserved' and not stale:fresh['status']='reserved'
    if stale:fresh['history'].append({'action':'explicit_revalidation','previous_revision':old['revision'],'revision':fresh['revision']})
    if old['status']=='completed' and fresh['status']!='completed':fresh.update(status='blocked',reason='completed_event_cannot_restart_without_new_contract',claims=[])
    if old['stage']=='filling_throat' and fresh['throat_deficit_m3']==0 and fresh['status']!='blocked':
        fresh['status']='at_target';fresh['requires_rate_revalidation']=True
    if not stale and not allow_revalidation and old['status']=='blocked':
        # A reload cannot silently clear an exclusive-reservation conflict.
        # Recompute deficits above, but preserve the explicit blocked decision.
        fresh.update(status='blocked',reason=old['reason'],claims=deepcopy(old.get('claims',[])))
    return fresh


def transition_pending(network,state,capillary,event,status):
    if status not in LEGAL.get(event['status'],set()):raise ValueError('Illegal pending status transition')
    result=refresh_pending(network,state,capillary,event,allow_revalidation=True)
    if status=='cancelled':
        result.update(status=status,reason='explicit_cancellation_inventory_retained',claims=[]);return result
    if status=='filling_throat':
        t=result.get('candidate_throat_id')
        if t is None or state['throat.liquid_volume'][t]<=0 or result['stage']!='filling_throat':raise ValueError('Filling requires prescribed actual attached inventory')
    if status=='at_target' and result['throat_deficit_m3']!=0:raise ValueError('Throat is not complete')
    if status=='filling_pore' and (result['throat_deficit_m3']!=0 or result['requires_contact_revalidation']):raise ValueError('Target stage needs completed throat and unambiguous owner/contact')
    if status=='completed' and (result['total_event_deficit_m3']!=0 or result['requires_contact_revalidation']):raise ValueError('Event still has remaining capacity/contact obligation')
    if result['status']=='blocked' and status not in ('blocked','cancelled'):raise ValueError('Blocked event cannot execute')
    if status=='reserved' and not result.get('claims'):raise ValueError('Use reservation coordinator to acquire claims')
    result['status']=status
    result['initiated']=result['initiated'] or status in ('filling_throat','at_target','filling_pore')
    result['history'].append({'action':'metadata_status_transition','to':status})
    return result


def continuation_order(events):
    return sorted(events,key=lambda e:(not e.get('initiated',False),e.get('initiation_key',0),e['event_id']))


def detect_capacity_conflicts(events,claims=()):
    groups={}
    for event in events:
        if event['status'] in ('completed','cancelled','blocked'):continue
        for resource in event['resources']:
            key=(resource['kind'],resource['id'])
            groups.setdefault(key,{})[event['event_id']]={'event_id':event['event_id'],'owner_id':event['owner_id'],'owner_kind':event['owner_kind']}
    for claim in claims:
        key=(claim['kind'],claim['id']);groups.setdefault(key,{})[claim['event_id']]={k:claim[k] for k in ('event_id','owner_id','owner_kind')}
    return [{'kind':kind,'id':idx,'competitors':[entries[k] for k in sorted(entries)]}
        for (kind,idx),entries in sorted(groups.items()) if len(entries)>1]


def reserve_pending_events(network,state,capillary,events, *, claims=(),prescribed_order=None):
    if len({e['event_id'] for e in events})!=len(events):raise ValueError('Duplicate event IDs')
    validate_evolution_state(network,state,capillary);revision=event_revision(state,capillary)
    current=[refresh_pending(network,state,capillary,e,allow_revalidation=True,_validated=True,_revision=revision) for e in events]
    lookup={e['event_id']:e for e in current};ledger={};released=[]
    for claim in claims:
        key=(claim['kind'],claim['id'])
        if key in ledger:raise ValueError('Duplicate authoritative capacity claims')
        event=lookup.get(claim['event_id'])
        if event is None:raise ValueError('Claim references absent event')
        if event['status'] in ('blocked','cancelled','completed') or not any(r['kind']==key[0] and r['id']==key[1] for r in event['resources']):
            released.append({**claim,'reason':'event_no_longer_admissible'});continue
        if claim['revision']!=event['revision'] or claim['owner_id']!=event['owner_id'] or claim['owner_kind']!=event['owner_kind']:
            released.append({**claim,'reason':'stale_claim_requires_explicit_reacquisition'});continue
        ledger[key]=deepcopy(claim)
    conflicts=detect_capacity_conflicts(current,ledger.values())
    order={eid:i for i,eid in enumerate(prescribed_order or [])}
    existing_claimants={c['event_id'] for c in ledger.values()}
    ranked=sorted(current,key=lambda e:(not e['initiated'],e['event_id'] not in existing_claimants,
        order.get(e['event_id'],len(order)),e['initiation_key'],e['event_id']))
    blocked=[]
    for event in ranked:
        if event['status'] in ('blocked','cancelled','completed'):event['claims']=[];continue
        resources=[(r['kind'],r['id']) for r in event['resources']]
        occupied=[key for key in resources if key in ledger and ledger[key]['event_id']!=event['event_id']]
        if occupied:
            event.update(status='blocked',reason='capacity_claim_conflict_or_deadlock')
            event['claims']=[deepcopy(c) for c in ledger.values() if c['event_id']==event['event_id']]
            blocked.append({'event_id':event['event_id'],'resources':[{'kind':k,'id':i} for k,i in occupied]})
            continue
        for kind,idx in resources:
            ledger[(kind,idx)]={'kind':kind,'id':idx,'event_id':event['event_id'],'owner_id':event['owner_id'],
                'owner_kind':event['owner_kind'],'revision':event['revision']}
        event['claims']=[deepcopy(ledger[key]) for key in resources]
        if event['status']=='proposed':event['status']='reserved'
    return {'events':sorted(current,key=lambda e:e['event_id']),'claims':[ledger[k] for k in sorted(ledger)],
        'conflicts':conflicts,'blocked':blocked,'released_claims':released,
        'policy':'exclusive capacity claims; initiated/existing claims first, then prescribed order and stable IDs; no arrival-time winner',
        'inventory_changed':False,'time_advanced':False}


def pending_to_json(events):
    return json.dumps({'schema':'reduced_pending_events_v1','events':events},sort_keys=True,allow_nan=False)


def pending_from_json(text,network,state,capillary, *, allow_revalidation=False):
    data=json.loads(text)
    if data.get('schema')!='reduced_pending_events_v1' or not isinstance(data.get('events'),list):raise ValueError('Invalid pending serialization schema')
    events=data['events']
    if len({e['event_id'] for e in events})!=len(events):raise ValueError('Duplicate serialized event IDs')
    validate_evolution_state(network,state,capillary);revision=event_revision(state,capillary)
    result=[];seen_claims=set()
    for event in events:
        fresh=refresh_pending(network,state,capillary,event,allow_revalidation=allow_revalidation,_validated=True,_revision=revision)
        if event['revision']==fresh['revision']:
            for key in ('throat_deficit_m3','pore_deficit_m3','total_event_deficit_m3','current_sub_event_deficit_m3',
                    'post_contact_body_deficit_m3','resources','attachment_state','entry_pressure_pa','owner_id','owner_kind','event_type','stage'):
                if event[key]!=fresh[key]:raise ValueError('Serialized derived deficit disagrees with authoritative inventory')
            if fresh['status']=='reserved' and fresh['resources'] and not fresh['claims']:raise ValueError('Reserved event lacks claims')
            for claim in fresh['claims']:
                key=(claim['kind'],claim['id'])
                if key in seen_claims:raise ValueError('Duplicate serialized capacity claim')
                seen_claims.add(key)
                if claim['event_id']!=fresh['event_id'] or claim['owner_id']!=fresh['owner_id'] or claim['owner_kind']!=fresh['owner_kind'] or claim['revision']!=fresh['revision']:
                    raise ValueError('Serialized claim has stale owner/event/revision')
                if not any(r['kind']==key[0] and r['id']==key[1] for r in fresh['resources']):raise ValueError('Serialized claim not in current capacity resources')
        result.append(fresh)
    return result


def remap_pending_after_prescribed_contact(network,state,capillary,events):
    validate_evolution_state(network,state,capillary);revision=event_revision(state,capillary)
    return continuation_order([refresh_pending(network,state,capillary,event,allow_revalidation=True,_validated=True,_revision=revision) for event in events])
