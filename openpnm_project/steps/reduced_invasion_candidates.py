"""Step 9c: read-only per-physical-cluster capillary frontier selection.

No IP execution, event-volume calculation, rate integration or state mutation.
Native IP is used separately as a disposable, equivalent-assumption benchmark.
"""
from collections import Counter,defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .reduced_physical_liquid_state import STEP9A_TOL,_array


def validate_physical_snapshot(network,state):
    """Validate the existing 9a contract without renumbering supplied owners."""
    if state.get('schema')=='reduced_physical_evolution_v1':
        from .reduced_liquid_ownership import validate_evolution_state
        validate_evolution_state(network,state,None)
        owners=np.r_[state['pore.liquid_owner_id'],state['throat.liquid_owner_id']]
        return np.unique(owners[owners>=0])
    if state.get('schema')!='reduced_physical_liquid_state_v1':raise ValueError('Step 9a physical state required')
    n,m=network.Np,network.Nt;conns=np.asarray(network['throat.conns'])
    def check(key,expected,dtype=bool):
        value=_array(state[key],len(expected),key,dtype)
        if not np.array_equal(value,expected):raise ValueError('Inconsistent Step 9a physical state: '+key)
    # Validate exactly the accepted 9a definitions using its shared array
    # validator/tolerances, without rebuilding/renumbering all state objects.
    # Component validation uses the same SciPy graph primitive in one pass.
    active={};full={}
    for element,size in (('pore',n),('throat',m)):
        cap=_array(state[element+'.liquid_capacity'],size,element+' capacity')
        volume=_array(state[element+'.liquid_volume'],size,element+' volume')
        if np.any(cap<0) or np.any(volume<0) or np.any(volume>cap):raise ValueError('Invalid physical inventory/capacity')
        usable=cap>0;active[element]=usable & (volume>STEP9A_TOL.inventory_relative*cap)
        full[element]=usable & (volume==cap)
        saturation=np.divide(volume,cap,out=np.zeros(size),where=usable)
        check(element+'.liquid_saturation',saturation,float)
        for suffix,expected in [('capacity_usable',usable),('inventory_active',active[element]),('full',full[element]),
                                ('empty',~active[element]),('partial',active[element]&~full[element])]:
            check(element+'.'+suffix,expected)
    seeds=_array(state['pore.initial_nucleation_site'],n,'initial seeds',bool)
    eligible=_array(state['pore.nucleation_eligible'],n,'nucleation eligibility',bool)
    if np.any(seeds & ~eligible):raise ValueError('Initial seed outside nucleation domain')
    nucleus=np.full(n,-1,int);nucleus[seeds]=np.arange(int(seeds.sum()))
    supplied_nucleus=np.asarray(state['pore.nucleus_id'])
    if supplied_nucleus.dtype.kind not in 'iu' or not np.array_equal(supplied_nucleus,nucleus):raise ValueError('Inconsistent original nucleus IDs')
    for key in ('pore.active_equilibrium_interface','pore.nucleus_candidate'):_array(state[key],n,key,bool)
    check('pore.nucleus_active',active['pore']);check('pore.outward_growth_ready',full['pore'])
    connected=full['throat'] & np.all(active['pore'][conns],axis=1)
    check('throat.liquid_connected',connected)
    check('throat.gas_accessible',~full['throat'] & ~np.all(full['pore'][conns],axis=1))
    edges=conns[connected]
    graph=coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(n,n)).tocsr()
    _,labels=connected_components(graph,directed=False)
    pore_partition=np.where(active['pore'],labels,-1)
    throat_partition=np.full(m,-1,int)
    throat_partition[connected]=labels[conns[connected,0]]
    orphan=np.flatnonzero(active['throat'] & ~connected)
    throat_partition[orphan]=n+np.arange(len(orphan))
    actual=[];canonical=[]
    for element,size,ref in (('pore',n,pore_partition),('throat',m,throat_partition)):
        key=element+'.physical_cluster_id';ids=np.asarray(state[key])
        if ids.shape!=(size,) or ids.dtype.kind not in 'iu' or np.any(ids < -1):raise ValueError('Invalid physical cluster IDs')
        if not np.array_equal(ids<0,ref<0):raise ValueError('Physical IDs conflict with inventory activity')
        actual.append(ids);canonical.append(ref)
    actual=np.concatenate(actual);canonical=np.concatenate(canonical)
    # The connectivity partition must match, but valid persistent/noncanonical
    # owner numbers are retained. The selector never invents or changes IDs.
    forward={};reverse={}
    for ref,owner in zip(canonical[canonical>=0],actual[canonical>=0]):
        r,o=int(ref),int(owner)
        if forward.setdefault(r,o)!=o or reverse.setdefault(o,r)!=r:
            raise ValueError('Physical cluster IDs inconsistent with established liquid contact')
    if state.get('physical_cluster_count')!=len(forward):raise ValueError('Incorrect physical cluster count')
    if state.get('initial_nucleus_count')!=int(seeds.sum()):raise ValueError('Incorrect initial nucleus count')
    elapsed=state.get('elapsed_time_s',0)
    if not np.isfinite(elapsed) or elapsed<0:raise ValueError('Invalid snapshot elapsed time')
    return np.asarray(sorted(reverse),dtype=int)


def _validate_capillary(network,capillary):
    n,m=network.Np,network.Nt;conns=np.asarray(network['throat.conns'])
    if conns.shape!=(m,2) or conns.dtype.kind not in 'iu' or np.any(conns<0) or np.any(conns>=n) or np.any(conns[:,0]==conns[:,1]):
        raise ValueError('Invalid network topology')
    if not np.array_equal(capillary['throat.conns'],conns):raise ValueError('Capillary field topology/index mismatch')
    if not np.array_equal(capillary['pore.coords'],network['pore.coords']):raise ValueError('Capillary coordinate/index mismatch')
    pe=_array(capillary['pore.invasion_eligible'],n,'pore invasion mask',bool)
    te=_array(capillary['throat.invasion_eligible'],m,'throat invasion mask',bool)
    valid=_array(capillary['throat.capillary_valid'],m,'pressure validity mask',bool)
    pressure=np.asarray(capillary['throat.entry_pressure'],float)
    if pressure.shape!=(m,):raise ValueError('Pressure shape mismatch')
    if np.any(te & (~valid | ~np.all(pe[conns],axis=1))):raise ValueError('Inconsistent eligible throat mask')
    if np.any(valid & (~np.isfinite(pressure) | (pressure<=0))):raise ValueError('Invalid valid capillary pressure')
    for key in ('pore.source_boundary','pore.channel_boundary','pore.domain_excluded'):
        forbidden=_array(capillary[key],n,key,bool)
        if np.any(pe & forbidden):raise ValueError('Boundary/domain-excluded pore marked invasion-eligible')
    for key in ('throat.source_boundary_incident','throat.channel_boundary_incident','throat.domain_excluded',
                'throat.invalid_geometry','throat.invalid_material'):
        forbidden=_array(capillary[key],m,key,bool)
        if np.any(te & forbidden):raise ValueError('Excluded/invalid throat marked invasion-eligible')
    return conns,pe,te,valid,pressure


def ready_frontier_groups(network,pid,ready):
    """Shared grouped native adjacency query for static and contact-aware states."""
    counts=Counter(map(int,pid[np.flatnonzero(ready)]));groups=defaultdict(set)
    ids=np.flatnonzero(ready)
    if ids.size:
        for t in np.unique(network.find_neighbor_throats(pores=ids,mode='or')):
            for p in network['throat.conns'][t]:
                if ready[p]:groups[int(pid[p])].add(int(t))
    return groups,counts


def select_reduced_invasion_candidates(network,state,capillary, *, pending_events=None):
    """Select min(Pc, throat ID, source ID, target ID) on each ready frontier.

    Exact pressure ordering only: no rounding or near-tie promotion. One
    native incident-throat query is grouped by owner; full-network IP is not run.
    All positive partial-throat continuation remains explicitly unsupported.
    """
    if state.get('schema')=='reduced_physical_evolution_v1':
        from .reduced_event_volume import select_evolution_candidates
        return select_evolution_candidates(network,state,capillary,pending_events)
    conns,pe,te,valid,pressure=_validate_capillary(network,capillary)
    clusters=validate_physical_snapshot(network,state)
    pid=np.asarray(state['pore.physical_cluster_id']);ready=state['pore.outward_growth_ready'] & pe
    owner_frontiers,ready_counts=ready_frontier_groups(network,pid,ready)
    orphan_by_owner=defaultdict(list)
    for t in np.flatnonzero((state['throat.physical_cluster_id']>=0) & ~state['throat.liquid_connected']):
        orphan_by_owner[int(state['throat.physical_cluster_id'][t])].append(int(t))
    records=[];frontier=[];audit=[]
    for owner in clusters:
        owner=int(owner);source_count=ready_counts[owner]
        proposals=[];counts=Counter()
        if not source_count:
            orphan=orphan_by_owner[owner]
            for t in orphan:
                reason='unsupported_full_throat_without_endpoint_contact' if state['throat.full'][t] else 'unsupported_partial_throat_continuation'
                counts[reason]+=1
                audit.append({'physical_cluster_id':owner,'throat_id':int(t),'source_pore_id':None,'target_pore_id':None,'reason':reason})
        if source_count:
            # Native adjacency API; every incident throat considered once per
            # owner, regardless of connectivity endpoint orientation.
            for t in sorted(owner_frontiers[owner]):
                t=int(t);i,j=map(int,conns[t])
                orientations=[(s,target) for s,target in ((i,j),(j,i)) if pid[s]==owner and ready[s]]
                source,target=min(orientations)
                reason=None
                if not te[t] or not pe[target]:reason='invasion_boundary_or_domain_excluded'
                elif not valid[t]:raise ValueError('Eligible frontier pressure is invalid')
                elif not state['throat.capacity_usable'][t] or not state['pore.capacity_usable'][target]:reason='zero_capacity_element'
                elif state['throat.full'][t] and state['throat.liquid_connected'][t]:reason='already_full_connected'
                elif state['throat.full'][t]:reason='unsupported_full_throat_without_endpoint_contact'
                elif state['throat.liquid_volume'][t]>0:reason='unsupported_partial_throat_continuation'
                elif state['pore.liquid_volume'][target]>0 and not state['pore.inventory_active'][target]:
                    reason='unsupported_subactivity_target_inventory'
                if reason:
                    counts[reason]+=1
                    audit.append({'physical_cluster_id':owner,'throat_id':t,'source_pore_id':source,'target_pore_id':target,'reason':reason})
                    continue
                target_owner=int(pid[target])
                event=('same_cluster_throat_fill' if target_owner==owner else
                       'cluster_connection' if target_owner>=0 else 'new_pore_invasion')
                proposal={'physical_cluster_id':owner,'source_pore_id':source,'candidate_throat_id':t,
                    'target_pore_id':target,'target_physical_cluster_id':target_owner if target_owner>=0 else None,
                    'entry_pressure_pa':float(pressure[t]),'event_type':event,
                    'source_state':'full_growth_ready','target_state':
                        'full' if state['pore.full'][target] else 'partial' if state['pore.partial'][target] else 'empty',
                    'competing_cluster_ids':[],'shared_candidate_conflict':False}
                proposals.append(proposal)
        proposals.sort(key=lambda p:(p['entry_pressure_pa'],p['candidate_throat_id'],p['source_pore_id'],p['target_pore_id']))
        frontier.extend(proposals)
        if proposals:
            chosen=proposals[0]
            record={**chosen,'candidate_available':True,'reason':'minimum_eligible_accessible_threshold',
                'equal_minimum_count':sum(p['entry_pressure_pa']==chosen['entry_pressure_pa'] for p in proposals)}
        else:
            reason=('unsupported_continuation' if any(k.startswith('unsupported_') for k in counts) else
                    'no_growth_ready_eligible_source' if not source_count else 'no_eligible_frontier')
            record={'physical_cluster_id':owner,'candidate_available':False,'reason':reason,'event_type':None,
                'source_pore_id':None,'candidate_throat_id':None,'target_pore_id':None,'target_physical_cluster_id':None,
                'entry_pressure_pa':None,'equal_minimum_count':0,'competing_cluster_ids':[],
                'shared_candidate_conflict':False}
        record.update({'frontier_count':len(proposals),'ready_source_count':int(source_count),
            'exclusion_counts':dict(counts),'unsupported_continuation_count':sum(v for k,v in counts.items() if k.startswith('unsupported_'))})
        records.append(record)
    owners=defaultdict(set)
    for p in frontier:owners[p['candidate_throat_id']].add(p['physical_cluster_id'])
    conflicts={t:sorted(ids) for t,ids in owners.items() if len(ids)>1}
    for proposal in frontier+records:
        t=proposal['candidate_throat_id']
        if t in conflicts:
            proposal['competing_cluster_ids']=[i for i in conflicts[t] if i!=proposal['physical_cluster_id']]
            proposal['shared_candidate_conflict']=True
    return {'schema':'reduced_invasion_candidates_v1','state_schema':state['schema'],
        'rule':'incident_ready_full_sources_exact_pressure_then_original_throat_source_target_ID_v1',
        'physical_cluster_count':len(clusters),'growth_ready_pore_count':int(ready.sum()),
        'selected_candidate_count':sum(r['candidate_available'] for r in records),
        'admissible_frontier_proposal_count':len(frontier),'reason':'no_physical_clusters' if not len(clusters) else 'per_cluster_results',
        'records':records,'frontier':frontier,'excluded_or_unsupported_frontier':audit,
        'shared_throat_conflicts':[{'throat_id':t,'physical_cluster_ids':ids} for t,ids in sorted(conflicts.items())],
        'unsupported_continuation_count':sum(r['unsupported_continuation_count'] for r in records),
        'material':capillary['material'],'additional_native_ip_runs':0,'additional_heat_solves':0,'additional_vapor_solves':0,
        'event_executed':False,'elapsed_time_change_s':0.0,'liquid_inventory_change_m3':0.0,
        'limitation':'Partial-throat/orphan continuation, contact coordination and subactivity target inventories require a later contract; no event authorization'}
