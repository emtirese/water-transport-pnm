"""9d read-only capacity deficits and continuation, not a filling integrator."""
from __future__ import annotations
import hashlib
import numpy as np
from .reduced_liquid_ownership import validate_evolution_state


def event_revision(state,capillary):
    h=hashlib.sha256(state['revision'].encode())
    for k in ('throat.entry_pressure','pore.invasion_eligible','throat.invasion_eligible'):
        h.update(np.asarray(capillary[k]).tobytes())
    return h.hexdigest()


def evaluate_event(network,state,capillary,proposal, *, validated=False,_revision=None):
    if not validated:validate_evolution_state(network,state,capillary)
    n,m=network.Np,network.Nt;c=np.asarray(network['throat.conns'])
    result={'event_type':None,'status':'blocked','reason':None,'source_pore_id':proposal.get('source_pore_id'),
        'target_pore_id':proposal.get('target_pore_id'),'candidate_throat_id':proposal.get('candidate_throat_id'),
        'owner_id':proposal.get('owner_id',proposal.get('physical_cluster_id')),'owner_kind':proposal.get('owner_kind','physical'),
        'entry_pressure_pa':None,'throat_deficit_m3':None,'pore_deficit_m3':None,
        'current_sub_event_deficit_m3':None,'total_event_deficit_m3':None,'post_contact_body_deficit_m3':None,
        'stage':None,'resources':[],'revision':event_revision(state,capillary) if _revision is None else _revision,'requires_contact_revalidation':False}
    result['attachment_state']=None
    def blocked(reason):result['reason']=reason;return result
    if not state['evolution_compatible']:return blocked('unresolved_positive_inventory_blocks_execution')
    def pid(value,size,name):
        if not isinstance(value,(int,np.integer)) or isinstance(value,(bool,np.bool_)) or not 0<=value<size:raise ValueError('Invalid '+name)
        return int(value)
    p=pid(result['target_pore_id'],n,'target pore ID')
    if not capillary['pore.invasion_eligible'][p]:return blocked('target_excluded')
    dp=float(state['pore.liquid_capacity'][p]-state['pore.liquid_volume'][p])
    if state['pore.liquid_capacity'][p]<=0:return blocked('zero_target_capacity')
    t=result['candidate_throat_id'];s=result['source_pore_id']
    if t is None:
        # A partial physical body is a separate unfinished obligation. An
        # empty historical nucleus requires its CURRENT equilibrium activity.
        if s is not None:raise ValueError('Body-only event cannot carry a throat source')
        owner=int(state['pore.liquid_owner_id'][p]);positive=state['pore.liquid_volume'][p]>0
        if positive:
            if owner<0:return blocked('unresolved_body_owner')
            result.update(owner_id=owner,owner_kind='physical',event_type='unfinished_pore_fill')
        else:
            nucleus=int(state['pore.prospective_nucleus_id'][p])
            if nucleus<0 or not state['pore.active_equilibrium_interface'][p]:return blocked('inactive_historical_or_absent_nucleus')
            result.update(owner_id=nucleus,owner_kind='nucleus',event_type='nucleus_self_fill')
        result.update(status='completed' if dp==0 else 'proposed',reason='body_complete' if dp==0 else 'admissible_body_obligation',
            throat_deficit_m3=0.,pore_deficit_m3=dp,current_sub_event_deficit_m3=dp,total_event_deficit_m3=dp,
            post_contact_body_deficit_m3=0.,stage='completed' if dp==0 else 'filling_pore',
            resources=[] if dp==0 else [{'kind':'pore','id':p}])
        return result
    t=pid(t,m,'throat ID');s=pid(s,n,'source pore ID')
    if set(map(int,c[t]))!={s,p}:raise ValueError('Source/throat/target incidence mismatch')
    if not capillary['throat.invasion_eligible'][t] or not capillary['pore.invasion_eligible'][s]:return blocked('source_or_throat_excluded')
    pc=float(capillary['throat.entry_pressure'][t])
    if not capillary['throat.capillary_valid'][t] or not np.isfinite(pc) or pc<=0:raise ValueError('Invalid eligible capillary threshold')
    if proposal.get('entry_pressure_pa') is not None and float(proposal['entry_pressure_pa'])!=pc:return blocked('stale_capillary_pressure')
    result['entry_pressure_pa']=pc
    result['attachment_state']={'attached':bool(state['throat.liquid_attached'][t]),
        'endpoint_contact':state['throat.endpoint_contact'][t].tolist(),'throat_owner_id':int(state['throat.liquid_owner_id'][t])}
    owner=int(state['pore.liquid_owner_id'][s]);target_owner=int(state['pore.liquid_owner_id'][p])
    if owner<0 or not state['pore.outward_growth_ready'][s]:return blocked('no_full_source_owner')
    expected_owner=proposal.get('owner_id',proposal.get('physical_cluster_id'))
    if expected_owner is not None and int(expected_owner)!=owner:return blocked('stale_source_owner')
    result.update(owner_id=owner,owner_kind='physical')
    if state['throat.unresolved_inventory'][t] or state['throat.isolated'][t]:return blocked('unresolved_or_isolated_throat_continuation')
    stored=float(state['throat.liquid_volume'][t]);dt=float(state['throat.liquid_capacity'][t]-stored)
    if state['throat.liquid_capacity'][t]<=0:return blocked('zero_throat_capacity')
    if stored>0:
        if not state['throat.liquid_attached'][t] or int(state['throat.liquid_owner_id'][t])!=owner:return blocked('existing_attachment_owned_elsewhere')
        if state['throat.invasion_source_pore'][t]!=s or state['throat.invasion_target_pore'][t]!=p:return blocked('opposite_or_unresolved_direction')
    if state['pore.unresolved_inventory'][p]:return blocked('unresolved_target_inventory')
    positive=state['pore.liquid_volume'][p]>0
    if positive and target_owner!=owner:
        kind='cluster_connection';total=dt;post=dp;body=0.
    elif positive and target_owner==owner:
        # Existing body obligation must not be charged as a new target. If
        # throat is full/contact-completed, its pending event becomes body fill.
        kind='unfinished_pore_fill' if dt==0 and dp>0 else 'same_cluster_throat_fill'
        body=dp if kind=='unfinished_pore_fill' else 0.;total=dt+body;post=dp if body==0 else 0.
    else:kind='new_pore_invasion';body=dp;total=dt+dp;post=0.
    contact_required=kind=='cluster_connection' and dt==0
    complete=total==0 and not contact_required
    stage='completed' if complete else 'at_target' if contact_required else 'filling_throat' if dt>0 else 'filling_pore'
    resources=[]
    if dt>0:resources.append({'kind':'throat','id':t})
    if body>0:resources.append({'kind':'pore','id':p})
    result.update(event_type=kind,status='completed' if complete else 'at_target' if contact_required else 'proposed',
        reason='completed_no_repeated_capacity' if complete else 'prescribed_contact_required' if contact_required else 'admissible_geometric_obligation',
        stage=stage,throat_deficit_m3=dt,pore_deficit_m3=dp,
        current_sub_event_deficit_m3=dt if dt>0 else 0. if contact_required else body,
        total_event_deficit_m3=total,post_contact_body_deficit_m3=post,
        resources=resources,requires_contact_revalidation=contact_required,
        target_physical_cluster_id=target_owner if target_owner>=0 else None,
        throat_completion_requires_rate_revalidation=True)
    return result


def self_filling_events(network,state,capillary, *, _validated=False,_revision=None):
    if not _validated:validate_evolution_state(network,state,capillary)
    revision=event_revision(state,capillary) if _revision is None else _revision
    mask=capillary['pore.invasion_eligible'] & (state['pore.liquid_volume']<state['pore.liquid_capacity'])
    mask &= ((state['pore.liquid_volume']>0)&(state['pore.liquid_owner_id']>=0)) | (
        state['pore.active_equilibrium_interface']&(state['pore.prospective_nucleus_id']>=0))
    return [evaluate_event(network,state,capillary,{'target_pore_id':int(p),'candidate_throat_id':None},validated=True,_revision=revision) for p in np.flatnonzero(mask)]


def select_evolution_candidates(network,state,capillary,pending_events=None):
    """Continuation before fresh outward priority; no event is executed."""
    from .reduced_invasion_candidates import _validate_capillary,ready_frontier_groups
    _validate_capillary(network,capillary);validate_evolution_state(network,state,capillary)
    revision=event_revision(state,capillary)
    pid=state['pore.liquid_owner_id'];ready=state['pore.outward_growth_ready']&capillary['pore.invasion_eligible']
    groups,counts=ready_frontier_groups(network,pid,ready)
    continuations={};frontier=[];records=[]
    # Existing directional fronts and unfinished physical bodies take priority.
    for t in np.flatnonzero(state['throat.liquid_attached'] & ~state['throat.liquid_connected']):
        proposal={'source_pore_id':int(state['throat.invasion_source_pore'][t]),'target_pore_id':int(state['throat.invasion_target_pore'][t]),'candidate_throat_id':int(t)}
        event=evaluate_event(network,state,capillary,proposal,validated=True,_revision=revision)
        if event['status']!='completed':continuations.setdefault(event['owner_id'],[]).append(event)
    bodies=self_filling_events(network,state,capillary,_validated=True,_revision=revision)
    for body in bodies:
        if body['owner_kind']=='physical':continuations.setdefault(body['owner_id'],[]).append(body)
    if pending_events:
        from .reduced_pending_events import continuation_order,refresh_pending
        refreshed=[refresh_pending(network,state,capillary,event,allow_revalidation=True,_validated=True,_revision=revision) for event in pending_events]
        pending_by_owner={}
        for fresh in continuation_order(refreshed):
            if fresh['status'] not in ('completed','cancelled'):
                pending_by_owner.setdefault(fresh['owner_id'],[]).append(fresh)
        for owner,events in pending_by_owner.items():continuations[owner]=events+continuations.get(owner,[])
    owners=sorted(set(map(int,np.r_[pid[pid>=0],state['throat.liquid_owner_id'][state['throat.liquid_owner_id']>=0]])))
    for owner in owners:
        if continuations.get(owner):
            event=continuations[owner][0]
            records.append({**event,'physical_cluster_id':owner,'candidate_available':False,
                'reason':'continuation_required','continuation_available':True,'frontier_count':0})
            continue
        proposals=[]
        for t in sorted(groups.get(owner,())):
            endpoints=network['throat.conns'][t]
            options=sorted((int(s),int(p)) for s,p in (endpoints,endpoints[::-1]) if ready[s] and pid[s]==owner)
            s,p=options[0]
            event=evaluate_event(network,state,capillary,{'source_pore_id':s,'target_pore_id':p,'candidate_throat_id':int(t)},validated=True,_revision=revision)
            if event['status']=='proposed' and state['throat.liquid_volume'][t]==0:proposals.append(event)
        proposals.sort(key=lambda e:(e['entry_pressure_pa'],e['candidate_throat_id'],e['source_pore_id'],e['target_pore_id']))
        frontier.extend(proposals)
        records.append({**(proposals[0] if proposals else {}),'physical_cluster_id':owner,
            'candidate_available':bool(proposals),'continuation_available':False,'frontier_count':len(proposals),
            'equal_minimum_count':sum(e['entry_pressure_pa']==proposals[0]['entry_pressure_pa'] for e in proposals) if proposals else 0,
            'reason':'minimum_eligible_accessible_threshold' if proposals else
                'isolated_inventory_no_outward_contract' if np.any((state['throat.liquid_owner_id']==owner)&state['throat.isolated']) else 'no_eligible_frontier',
            'candidate_throat_id':proposals[0]['candidate_throat_id'] if proposals else None})
    return {'schema':'reduced_evolution_candidates_v1','records':records,'frontier':frontier,
        'selected_candidate_count':sum(r['candidate_available'] for r in records),'physical_cluster_count':len(owners),
        'growth_ready_pore_count':int(ready.sum()),'self_filling_proposals':bodies,
        'event_executed':False,'liquid_inventory_change_m3':0.,'elapsed_time_change_s':0.}
