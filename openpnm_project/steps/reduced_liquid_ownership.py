"""9d: explicit contact/ownership over authoritative, prescribed inventories.

No volume advancement. Static 9a snapshots are unchanged; this is a versioned
evolution-compatible view/copy with explicit pore--throat endpoint contacts.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib,json,math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .reduced_physical_liquid_state import build_physical_liquid_state,_array,STEP9A_TOL

SCHEMA='reduced_physical_evolution_v1'


def _ids(values,size,name):
    a=np.asarray(values)
    if a.shape!=(size,) or a.dtype.kind not in 'iu' or np.any(a < -1):raise ValueError('Invalid '+name)
    return a.copy()


def state_revision(network,state):
    digest=hashlib.sha256(np.asarray(network['throat.conns'],dtype=np.int64).tobytes())
    for key in ('pore.liquid_capacity','throat.liquid_capacity','pore.liquid_volume','throat.liquid_volume',
            'pore.liquid_owner_id','throat.liquid_owner_id','throat.endpoint_contact','throat.invasion_source_pore',
            'throat.invasion_target_pore','throat.isolated','pore.active_equilibrium_interface','pore.nucleus_id',
            'pore.evolution_eligible','throat.evolution_eligible','pore.prospective_nucleus_id'):
        value=np.asarray(state[key]);digest.update(key.encode());digest.update(value.dtype.str.encode());digest.update(value.tobytes())
    return digest.hexdigest()


def _components(network,state):
    n,m=network.Np,network.Nt;c=np.asarray(network['throat.conns'])
    p=state['pore.liquid_volume']>0;t=state['throat.liquid_volume']>0
    rows=[];cols=[]
    for endpoint in (0,1):
        ids=np.flatnonzero(state['throat.endpoint_contact'][:,endpoint])
        rows.extend(c[ids,endpoint]);cols.extend(n+ids)
    graph=coo_matrix((np.ones(2*len(rows)),(np.r_[rows,cols],np.r_[cols,rows])),shape=(n+m,n+m)).tocsr()
    _,labels=connected_components(graph,directed=False)
    positive=np.r_[p,t]
    return labels,positive


def build_evolution_state(network,static,capillary, *, pore_owner=None,throat_owner=None,
        endpoint_contact=None,source_pore=None,target_pore=None,isolated=None,
        active_equilibrium_mask=None,prospective_nucleus_ids=None,allow_unresolved=False,
        _prescribed_join=False):
    """Explicit static metadata contract. Nonzero legacy states need evidence.

    Owner IDs belong to raw positive volume (including subactivity residuals).
    Reserving an empty element does not assign physical ownership or contact.
    """
    n,m=network.Np,network.Nt;c=np.asarray(network['throat.conns'])
    if not np.array_equal(c,capillary['throat.conns']):raise ValueError('Capillary topology mismatch')
    base=build_physical_liquid_state(network,static['pore.initial_nucleation_site'],
        eligible_mask=static['pore.nucleation_eligible'],pore_capacity=static['pore.liquid_capacity'],
        throat_capacity=static['throat.liquid_capacity'],pore_liquid_volume=static['pore.liquid_volume'],
        throat_liquid_volume=static['throat.liquid_volume'])
    # Copy once: volumes in this returned state are the sole authoritative
    # stores. Audits/events contain derived numbers, never another water store.
    state={k:deepcopy(v) for k,v in base.items()}
    pv=state['pore.liquid_volume'];tv=state['throat.liquid_volume']
    nonzero=np.any(pv>0)|np.any(tv>0)
    explicit=endpoint_contact is not None
    if nonzero and not explicit and not allow_unresolved:raise ValueError('Nonzero inventory requires explicit attachment/contact metadata')
    state['legacy.pore.physical_cluster_id']=np.asarray(static['pore.physical_cluster_id']).copy()
    state['legacy.throat.physical_cluster_id']=np.asarray(static['throat.physical_cluster_id']).copy()
    po=np.full(n,-1,int) if pore_owner is None else _ids(pore_owner,n,'pore owners')
    to=np.full(m,-1,int) if throat_owner is None else _ids(throat_owner,m,'throat owners')
    contacts=np.zeros((m,2),bool) if endpoint_contact is None else np.asarray(endpoint_contact).copy()
    if contacts.shape!=(m,2) or contacts.dtype.kind!='b':raise ValueError('Endpoint contacts must be an Nt x 2 boolean array')
    source=np.full(m,-1,int) if source_pore is None else _ids(source_pore,m,'throat sources')
    target=np.full(m,-1,int) if target_pore is None else _ids(target_pore,m,'throat targets')
    iso=np.zeros(m,bool) if isolated is None else _array(isolated,m,'isolated throat flags',bool)
    if np.any((pv==0)&(po>=0)) or np.any((tv==0)&(to>=0)):raise ValueError('Empty elements cannot have physical liquid owners')
    if np.any((pv>0)&~capillary['pore.invasion_eligible']) or np.any((tv>0)&~capillary['throat.invasion_eligible']):
        raise ValueError('Positive physical inventory on an excluded evolution element')
    if np.any(contacts & ~(tv>0)[:,None]) or np.any(contacts & ~(pv[c]>0)):
        raise ValueError('Contact requires positive liquid at both incident graph nodes')
    if np.any(np.all(contacts,axis=1)&~state['throat.full']):raise ValueError('Two-sided contact on partial throat is unsupported')
    for t in np.flatnonzero(np.any(contacts,axis=1)):
        i,j=map(int,c[t]);s=int(source[t]);d=int(target[t])
        if s not in (i,j) or d not in (i,j) or s==d:raise ValueError('Invalid directional source/target incidence')
        endpoint=0 if s==i else 1
        if not contacts[t,endpoint] or po[s]<0 or to[t]!=po[s]:raise ValueError('Stale source or inconsistent source-side owner/contact')
        if not state['pore.full'][s]:raise ValueError('Directional attachment requires the prescribed full source body')
    if np.any(iso & np.any(contacts,axis=1)) or np.any(iso & ((source>=0)|(target>=0))):raise ValueError('Isolated throat has contradictory contact/direction')
    if np.any(((source>=0)|(target>=0)) & ~np.any(contacts,axis=1)):
        raise ValueError('Direction without established source attachment')
    unresolved_p=(pv>0)&(po<0)
    unresolved_t=(tv>0)&((to<0)|(~np.any(contacts,axis=1)&~iso))
    if np.any(contacts & unresolved_t[:,None]):raise ValueError('Unresolved throat cannot establish physical contact')
    if (np.any(unresolved_p)|np.any(unresolved_t)) and not allow_unresolved:
        raise ValueError('Unresolved positive inventory; no contact or owner may be invented')
    # Unresolved volume remains explicitly unassigned; do not count it twice.
    po[unresolved_p]=-1;to[unresolved_t]=-1
    state.update({'schema':SCHEMA,'pore.liquid_owner_id':po,'throat.liquid_owner_id':to,
        'pore.evolution_eligible':np.asarray(capillary['pore.invasion_eligible']).copy(),
        'throat.evolution_eligible':np.asarray(capillary['throat.invasion_eligible']).copy(),
        'throat.endpoint_contact':contacts,'throat.invasion_source_pore':source,'throat.invasion_target_pore':target,
        'throat.isolated':iso,'throat.liquid_attached':np.any(contacts,axis=1),
        'throat.liquid_connected':np.all(contacts,axis=1)&state['throat.full'],
        'pore.unresolved_inventory':unresolved_p,'throat.unresolved_inventory':unresolved_t,
        'attachment_provenance':'explicit prescribed endpoint contacts' if explicit else 'zero-inventory initialization / unresolved legacy diagnostic',
        'lineage':deepcopy(static.get('lineage',{})), 'evolution_compatible':not(np.any(unresolved_p)|np.any(unresolved_t)),
        'elapsed_time_s':float(static.get('elapsed_time_s',0))})
    if active_equilibrium_mask is not None:state['pore.active_equilibrium_interface']=_array(active_equilibrium_mask,n,'active equilibrium sites',bool)
    else:state['pore.active_equilibrium_interface']=_array(static['pore.active_equilibrium_interface'],n,'active equilibrium sites',bool)
    state['pore.prospective_nucleus_id']=_ids(static.get('pore.nucleus_id') if prospective_nucleus_ids is None else prospective_nucleus_ids,n,'prospective nucleus IDs')
    labels,positive=_components(network,state);owners=np.r_[po,to];remap={}
    groups={}
    for index in np.flatnonzero(positive & (owners>=0)):groups.setdefault(int(labels[index]),set()).add(int(owners[index]))
    owner_component={}
    for label,ids in groups.items():
        if len(ids)>1 and not _prescribed_join:raise ValueError('Contact joins distinct owners; explicit prescribed owner remap required')
        survivor=min(ids)
        for owner in ids:
            if owner in owner_component and owner_component[owner]!=label:raise ValueError('Unresolved split of one persistent owner across components')
            owner_component[owner]=label;remap[owner]=survivor
    if _prescribed_join:
        for array in (po,to):
            for idx in np.flatnonzero(array>=0):array[idx]=remap[int(array[idx])]
        for label,ids in groups.items():
            if len(ids)>1:
                prior=set(ids)
                for owner in ids:prior.update(state['lineage'].get(str(owner),[]))
                state['lineage'][str(min(ids))]=sorted(prior)
    state['pore.physical_cluster_id']=po.copy();state['throat.physical_cluster_id']=to.copy()
    state['pore.component_label']=np.where((pv>0)&(po>=0),labels[:n],-1)
    state['throat.component_label']=np.where((tv>0)&(to>=0),labels[n:],-1)
    state['physical_cluster_count']=len(np.unique(np.r_[po[po>=0],to[to>=0]]))
    state['owner_remap']={str(k):v for k,v in remap.items()}
    state['revision']=state_revision(network,state)
    state['inventory_audit']=inventory_audit(state)
    return state


def inventory_audit(state):
    volumes=np.r_[state['pore.liquid_volume'],state['throat.liquid_volume']]
    owners=np.r_[state['pore.liquid_owner_id'],state['throat.liquid_owner_id']]
    if np.any((volumes==0)&(owners>=0)):raise ValueError('Owner assigned to zero physical inventory')
    positive=volumes>0;assigned=positive&(owners>=0);unresolved=positive&(owners<0)
    records={}
    for i in np.flatnonzero(assigned):records.setdefault(int(owners[i]),[]).append(float(volumes[i]))
    per_owner={str(owner):{'liquid_volume_m3':math.fsum(values),'element_count':len(values)} for owner,values in sorted(records.items())}
    total=math.fsum(map(float,volumes));owned=math.fsum(r['liquid_volume_m3'] for r in per_owner.values())
    unknown=math.fsum(map(float,volumes[unresolved]));residual=total-owned-unknown
    tol=64*np.finfo(float).eps*max(total,np.finfo(float).tiny)
    if abs(residual)>tol:raise ValueError('Inventory ownership conservation failed')
    if np.count_nonzero(assigned)+np.count_nonzero(unresolved)!=np.count_nonzero(positive):raise ValueError('Inventory coverage failure')
    return {'total_liquid_volume_m3':total,'assigned_liquid_volume_m3':owned,'unresolved_liquid_volume_m3':unknown,
        'owner_inventory':per_owner,'positive_element_count':int(positive.sum()),'assigned_element_count':int(assigned.sum()),
        'unresolved_element_count':int(unresolved.sum()),'residual_m3':residual,'tolerance_m3':tol,'exact_once_coverage':True}


def validate_evolution_state(network,state,capillary):
    if state.get('schema')!=SCHEMA:raise ValueError('Evolution-compatible schema required')
    if capillary is None:
        capillary={'throat.conns':network['throat.conns'],'pore.invasion_eligible':state['pore.evolution_eligible'],
            'throat.invasion_eligible':state['throat.evolution_eligible']}
    rebuilt=build_evolution_state(network,state,capillary,pore_owner=state['pore.liquid_owner_id'],
        throat_owner=state['throat.liquid_owner_id'],endpoint_contact=state['throat.endpoint_contact'],
        source_pore=state['throat.invasion_source_pore'],target_pore=state['throat.invasion_target_pore'],
        isolated=state['throat.isolated'],active_equilibrium_mask=state['pore.active_equilibrium_interface'],
        prospective_nucleus_ids=state['pore.prospective_nucleus_id'],allow_unresolved=True)
    for k in ('revision','physical_cluster_count'):
        if rebuilt[k]!=state[k]:raise ValueError('Stale/inconsistent evolution state: '+k)
    for k,v in rebuilt.items():
        if isinstance(v,np.ndarray) and not k.startswith('legacy.') and k in state and not np.array_equal(v,state[k]):
            raise ValueError('Inconsistent derived evolution field: '+k)
    return inventory_audit(state)


def remap_prescribed_contact(network,state,capillary,new_endpoint_contact):
    """Metadata-only conservation proof on a prescribed contact-completed copy."""
    validate_evolution_state(network,state,capillary)
    result=build_evolution_state(network,state,capillary,pore_owner=state['pore.liquid_owner_id'],
        throat_owner=state['throat.liquid_owner_id'],endpoint_contact=new_endpoint_contact,
        source_pore=state['throat.invasion_source_pore'],target_pore=state['throat.invasion_target_pore'],isolated=state['throat.isolated'],
        active_equilibrium_mask=state['pore.active_equilibrium_interface'],prospective_nucleus_ids=state['pore.prospective_nucleus_id'],
        allow_unresolved=True,_prescribed_join=True)
    for key in ('pore.liquid_volume','throat.liquid_volume','pore.nucleus_id'):
        if not np.array_equal(state[key],result[key]):raise ValueError('Prescribed ownership remap changed liquid or nucleus identity')
    return result


def interface_ownership(network,state,capillary,dry_conductance):
    """One owner per nodal equilibrium contribution; no Eq.18 cluster sum."""
    validate_evolution_state(network,state,capillary)
    n=network.Np;c=np.asarray(network['throat.conns']);g=_array(dry_conductance,network.Nt,'dry vapor conductance')
    if np.any(g<0):raise ValueError('Invalid gas conductance')
    incident=np.zeros(n,bool);incident[np.unique(c[(g>0)&state['throat.gas_accessible']])]=True
    owners=[set() for _ in range(n)];unsupported=[]
    for p in np.flatnonzero(state['pore.liquid_volume']>0):
        owner=int(state['pore.liquid_owner_id'][p])
        if owner>=0:owners[p].add(owner)
        else:unsupported.append({'pore':int(p),'reason':'unresolved_liquid_owner'})
    for t in np.flatnonzero(state['throat.liquid_volume']>0):
        if state['throat.unresolved_inventory'][t] or state['throat.isolated'][t]:
            unsupported.append({'throat':int(t),'reason':'isolated_or_unresolved_liquid_exchange'});continue
        if state['throat.full'][t] and state['throat.liquid_attached'][t]:
            target=int(state['throat.invasion_target_pore'][t]);owners[target].add(int(state['throat.liquid_owner_id'][t]))
    mapping=np.full(n,-1,int);ambiguous=[]
    for p,ids in enumerate(owners):
        if len(ids)>1:ambiguous.append({'pore':p,'owners':sorted(ids),'reason':'ambiguous_shared_nodal_interface'})
        elif ids:mapping[p]=next(iter(ids))
    supplied=(mapping>=0)&(state['pore.liquid_volume']==0)
    return {'pore.interface_owner_id':mapping,'pore.supplied_empty_interface':supplied,
        'state_revision':state['revision'],
        'pore.gas_accessible_interface':(mapping>=0)&incident,'pore.gas_inaccessible_interface':(mapping>=0)&~incident,
        'ambiguous':ambiguous,'unsupported_exchange':unsupported,
        'executable':not ambiguous and not unsupported,
        'closure':'full attached throat may supply a target-node equilibrium interface; no flux through the full throat'}
