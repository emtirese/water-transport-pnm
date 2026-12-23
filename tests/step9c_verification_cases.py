"""Disposable, explicitly prescribed verification snapshots; never a global event integrator."""
import numpy as np
import openpnm as op
from openpnm_project.steps.reduced_physical_liquid_state import build_physical_liquid_state
from openpnm_project.steps.reduced_capillary_pressure import calculate_reduced_capillary_pressure
from openpnm_project.steps.reduced_invasion_candidates import select_reduced_invasion_candidates


def fixture(conns=None,coords=None,pressures=None):
    if conns is None:conns=[[0,1],[0,2],[0,3],[0,4],[2,5]]
    if coords is None:coords=np.array([[0,0,0],[-1,0,0],[1,0,0],[0,1,0],[0,-1,0],[2,0,0]],float)*200e-6
    if pressures is None:pressures=np.array([8,3,5,7,2],float)*1000
    pn=op.network.Network(coords=np.asarray(coords),conns=np.asarray(conns))
    pn['throat.diameter']=.126/np.asarray(pressures)
    pn['pore.diameter']=100e-6
    pn['pore.volume']=1e-15;pn['throat.volume']=1e-16  # explicitly prescribed numerical capacities
    cap=calculate_reduced_capillary_pressure(pn,{'fluid':{'surface_tension_n_per_m':.063},'gdl':{'contact_angle_deg':120}},
        source_pores=[],channel_pores=[])
    return pn,cap


def snapshot(pn,full=(),partial=None,throat_full=(),throat_partial=None,seeds=None):
    p=np.zeros(pn.Np);t=np.zeros(pn.Nt)
    p[list(full)]=1e-15;t[list(throat_full)]=1e-16
    for i,fraction in (partial or {}).items():p[i]=fraction*1e-15
    for i,fraction in (throat_partial or {}).items():t[i]=fraction*1e-16
    return build_physical_liquid_state(pn,np.zeros(pn.Np,bool) if seeds is None else seeds,
        pore_capacity=np.full(pn.Np,1e-15),throat_capacity=np.full(pn.Nt,1e-16),
        pore_liquid_volume=p,throat_liquid_volume=t)


def controlled_panels():
    pn,cap=fixture()
    seed=np.zeros(pn.Np,bool);seed[0]=True
    initial=snapshot(pn,full=[0],seeds=seed);first=select_reduced_invasion_candidates(pn,initial,cap)
    following=snapshot(pn,full=[0,2],throat_full=[1],seeds=seed);second=select_reduced_invasion_candidates(pn,following,cap)
    seed_pair=seed.copy();seed_pair[2]=True
    connection=snapshot(pn,full=[0],partial={2:.5},seeds=seed_pair);third=select_reduced_invasion_candidates(pn,connection,cap)
    panels=[{'title':'A · Prescribed full nucleus\nAccessible 8, 3, 5, 7 kPa; 2 kPa unreachable', 'state':initial,'selection':first},
        {'title':'B · Separately prescribed next snapshot\n2 kPa becomes accessible','state':following,'selection':second},
        {'title':'C · Independent prescribed partial target\nConnection candidate only; no merge','state':connection,'selection':third}]
    return pn,cap,panels


def benchmark_native_ip(*, loop=False):
    if loop:
        pn,cap=fixture(conns=[[0,1],[0,2],[1,3],[2,3],[1,2]],
            coords=np.array([[0,0,0],[0,1,0],[1,0,0],[1,1,0]],float)*200e-6,
            pressures=np.array([3,5,2,7,6])*1000)
    else:pn,cap=fixture()
    original_members=[id(o) for o in pn.project]
    # Native benchmark belongs to a DIFFERENT disposable project, never the
    # selector's project or either saved global reference.
    native=op.network.Network(coords=pn['pore.coords'].copy(),conns=pn['throat.conns'].copy())
    try:
        native['pore.volume']=pn['pore.volume'].copy();native['throat.volume']=pn['throat.volume'].copy()
        water=op.phase.Phase(network=native);water['throat.entry_pressure']=cap['throat.entry_pressure'].copy()
        ip=op.algorithms.InvasionPercolation(network=native,phase=water)
        ip.set_inlet_BC(pores=[0]);ip.run()
        ts=np.asarray(ip['throat.invasion_sequence']).copy();ps=np.asarray(ip['pore.invasion_sequence']).copy()
        invaded=np.flatnonzero(np.isfinite(ts)&(ts>0))
        order=invaded[np.argsort(ts[invaded])]
    finally:op.Workspace().close_project(native.project)
    full_pores={0};full_throats=set();chosen=[];new_pore_events=[];rows=[]
    for step in range(pn.Nt):
        prescribed=snapshot(pn,full=sorted(full_pores),throat_full=sorted(full_throats))
        result=select_reduced_invasion_candidates(pn,prescribed,cap)
        available=[r for r in result['records'] if r['candidate_available']]
        if not available:break
        assert len(available)==1
        event=available[0];t=event['candidate_throat_id'];target=event['target_pore_id']
        new=target not in full_pores
        chosen.append(t)
        if new:new_pore_events.append((target,len(chosen)))
        rows.append({'step':len(chosen),'throat_id':t,'source':event['source_pore_id'],'target':target,
                     'entry_pressure_pa':event['entry_pressure_pa'],'new_target':new,'event_type':event['event_type']})
        # A new prescribed test snapshot, NOT execution of a mass-authorized
        # event; no volume deficit/rate/time calculation is performed.
        full_pores.add(target);full_throats.add(t)
    np.testing.assert_array_equal(chosen,order)
    for pore,sequence in new_pore_events:assert ps[pore]==sequence,(pore,ps[pore],sequence)
    assert [id(o) for o in pn.project]==original_members
    result={'case':'loop' if loop else 'branching','native_ip_runs':1,'matched_steps':len(chosen),
        'native_throat_order':order.tolist(),'adapter_throat_order':chosen,
        'native_throat_invasion_sequence':ts.tolist(),'native_pore_invasion_sequence':ps.tolist(),
        'matched_new_target_pores':[p for p,_ in new_pore_events],'rows':rows,
        'equivalence':'Distinct thresholds, one full source, all eligible, classic throat-priority IP; no trapping or competing clusters',
        'physical_evolution':False,'benchmark_passed':True}
    op.Workspace().close_project(pn.project)
    return result
