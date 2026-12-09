"""9e saved-reference architecture diagnostics; no heat/vapor/IP execution."""
from pathlib import Path
import csv,json,hashlib,time
import numpy as np
import openpnm as op
from .reduced_capillary import load_saved_physical_case,load_capillary_pressure
from ..steps.reduced_liquid_ownership import build_evolution_state,inventory_audit,interface_ownership,validate_evolution_state
from ..steps.reduced_event_volume import self_filling_events
from ..steps.reduced_invasion_candidates import select_reduced_invasion_candidates


def evaluate_saved_architecture(folder, *, enabled=False):
    if not isinstance(enabled,bool):raise ValueError('enabled must be boolean')
    if not enabled:return None
    case=load_saved_physical_case(folder)
    try:
        start=time.perf_counter();pn=case['network'];physical=case['physical'];cap=load_capillary_pressure(folder)
        if np.any(physical['state']['pore.liquid_volume']) or np.any(physical['state']['throat.liquid_volume']):
            raise ValueError('Saved global architecture initialization requires the accepted dry reference')
        state=build_evolution_state(pn,physical['state'],cap,
            active_equilibrium_mask=physical['vapor']['pore.active_equilibrium_interface'],
            prospective_nucleus_ids=physical['vapor']['pore.diagnostic_prospective_nucleus_id'])
        candidates=select_reduced_invasion_candidates(pn,state,cap)
        events=candidates['self_filling_proposals'];values=np.array([e['total_event_deficit_m3'] for e in events])
        # Ownership is a per-contribution map only. No cluster-rate summation.
        mapping=interface_ownership(pn,state,cap,np.asarray(physical['vapor']['throat.active_vapor_conductance']))
        kind=np.full(pn.Np,'none',dtype='<U24');identity=np.full(pn.Np,-1,int)
        active=state['pore.active_equilibrium_interface'];kind[active]='independent_nucleus';identity[active]=state['pore.prospective_nucleus_id'][active]
        state['pore.rate_identity_kind']=kind;state['pore.rate_identity_id']=identity
        initial=state['pore.initial_nucleation_site']
        summary={'schema':'reduced_step9de_diagnostic_v1','state_schema':state['schema'],
            'provenance':physical['state']['provenance'],'source_snapshot_sha256':hashlib.sha256((Path(folder)/'reduced_physical_liquid_diagnostic_fields.npz').read_bytes()).hexdigest(),
            'pore_count':pn.Np,'throat_count':pn.Nt,'original_nucleus_count':int(initial.sum()),
            'active_equilibrium_count':int(active.sum()),'released_initial_count':int((initial & ~active).sum()),
            'gas_open_throat_count':int(state['throat.gas_accessible'].sum()),'eligible_throat_count':int(cap['throat.invasion_eligible'].sum()),
            'physical_cluster_count':state['physical_cluster_count'],'growth_ready_pore_count':int(state['pore.outward_growth_ready'].sum()),
            'outward_candidate_count':candidates['selected_candidate_count'],'pending_event_count':0,'claim_count':0,'conflict_count':0,
            'audit':inventory_audit(state),'pore_capacity_total_m3':float(state['pore.liquid_capacity'].sum()),
            'throat_capacity_total_m3':float(state['throat.liquid_capacity'].sum()),
            'self_fill_proposal_count':len(events),'self_fill_deficit_sum_m3':float(values.sum()),
            'self_fill_deficit_min_m3':float(values.min()) if values.size else None,
            'self_fill_deficit_max_m3':float(values.max()) if values.size else None,
            'self_fill_deficit_quantiles_m3':dict(zip(['q05','q25','q50','q75','q95'],map(float,np.quantile(values,[.05,.25,.5,.75,.95])))) if values.size else {},
            'elapsed_time_s':state['elapsed_time_s'],'new_heat_solves':0,'new_vapor_solves':0,'new_native_ip_runs':0,
            'inventory_changed':False,'original_stationary_solver_counts':physical['vapor']['stationary_solver_call_count'],
            'original_physical_diagnostic_vapor_solves':physical['vapor']['solver_call_count'],
            'original_phase_change_rate_mol_per_s':physical['vapor']['total_liquid_phase_change_rate_mol_per_s'],
            'original_vapor_residual_mol_per_s':physical['vapor']['vapor_mass_balance_residual_mol_per_s'],
            'diagnostic_seconds':time.perf_counter()-start,'interpretation':'Self-fill requirements are proposals, not stored liquid, reserved capacity or outward invasion.'}
        return {'state':state,'summary':summary,'self_fill':events,'candidates':candidates,'interface_ownership':mapping,
            'pore.coords':pn['pore.coords'].copy(),'throat.conns':pn.conns.copy(),
            'capillary':cap,'pending_events':[],'claims':[],'conflicts':[]}
    finally:op.Workspace().close_project(case['network'].project)


def export_architecture(result,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);state=result['state']
    paths=[folder/'reduced_event_volume_summary.json',folder/'reduced_step9de_state.json',folder/'reduced_step9de_fields.npz']
    paths[0].write_text(json.dumps(result['summary'],indent=2,allow_nan=False),encoding='utf-8')
    metadata={k:v for k,v in state.items() if not isinstance(v,np.ndarray)}
    paths[1].write_text(json.dumps(metadata,indent=2,allow_nan=False),encoding='utf-8')
    arrays={'state/'+k:v for k,v in state.items() if isinstance(v,np.ndarray)}
    arrays.update({k:result[k] for k in ('pore.coords','throat.conns')})
    arrays.update({'capillary/'+k:v for k,v in result['capillary'].items() if isinstance(v,np.ndarray)})
    arrays.update({'interface/'+k:v for k,v in result['interface_ownership'].items() if isinstance(v,np.ndarray)})
    np.savez_compressed(paths[2],**arrays)
    interface_path=folder/'reduced_interface_ownership.json'
    interface_path.write_text(json.dumps({k:v for k,v in result['interface_ownership'].items() if not isinstance(v,np.ndarray)},indent=2),encoding='utf-8')
    paths.append(interface_path)
    def csvfile(name,columns,rows):
        path=folder/name
        with path.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader()
            for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})
        paths.append(path)
    event_columns=['event_type','owner_kind','owner_id','target_pore_id','candidate_throat_id','source_pore_id','status','stage',
        'throat_deficit_m3','pore_deficit_m3','current_sub_event_deficit_m3','total_event_deficit_m3','post_contact_body_deficit_m3','revision']
    csvfile('reduced_self_filling_deficits.csv',event_columns,result['self_fill'])
    csvfile('reduced_outward_event_deficits.csv',event_columns,[e for e in result['candidates']['records'] if e.get('candidate_available')])
    csvfile('reduced_pending_events.csv',['event_id','owner_kind','owner_id','status','stage','revision'],result['pending_events'])
    csvfile('reduced_event_conflicts.csv',['kind','id','competitors'],result['conflicts'])
    for element in ('pore','throat'):
        size=len(state[element+'.liquid_volume']);keys=[k for k,v in state.items() if k.startswith(element+'.') and isinstance(v,np.ndarray) and v.ndim==1]
        rows=[]
        for i in range(size):
            row={'element_id':i,**{k:state[k][i].item() for k in keys}}
            if element=='throat':row.update({'endpoint_contact_0':bool(state['throat.endpoint_contact'][i,0]),'endpoint_contact_1':bool(state['throat.endpoint_contact'][i,1])})
            rows.append(row)
        columns=['element_id',*keys]+(['endpoint_contact_0','endpoint_contact_1'] if element=='throat' else [])
        csvfile('reduced_physical_ownership_'+element+'s.csv',columns,rows)
    return paths


def load_architecture(folder):
    folder=Path(folder);state=json.loads((folder/'reduced_step9de_state.json').read_text())
    with np.load(folder/'reduced_step9de_fields.npz') as data:
        arrays={k:data[k].copy() for k in data.files}
    state.update({k[6:]:v for k,v in arrays.items() if k.startswith('state/')})
    interface=json.loads((folder/'reduced_interface_ownership.json').read_text())
    interface.update({k[10:]:v for k,v in arrays.items() if k.startswith('interface/')})
    return {'state':state,'summary':json.loads((folder/'reduced_event_volume_summary.json').read_text()),
        'interface_ownership':interface,
        'pore.coords':arrays['pore.coords'],'throat.conns':arrays['throat.conns'],
        'capillary':{k[10:]:v for k,v in arrays.items() if k.startswith('capillary/')}}


def run_saved_architecture_diagnostics(folder, *, enabled=False,show=False,synthetic_dir=None):
    result=evaluate_saved_architecture(folder,enabled=enabled)
    if result is None:return None
    result['export_paths']=export_architecture(result,folder)
    if show:
        from ..plotting.reduced_step9de import display_architecture
        display_architecture(result['summary'],synthetic_dir)
    return result
