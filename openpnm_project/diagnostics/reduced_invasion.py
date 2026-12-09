"""Read-only Step 9c orchestration/export; never runs native IP or transport."""
import csv,json,time
from pathlib import Path
from ..steps.reduced_invasion_candidates import select_reduced_invasion_candidates
from .reduced_capillary import load_saved_physical_case,load_capillary_pressure
import openpnm as op

CANDIDATE_COLUMNS=('physical_cluster_id','candidate_available','reason','event_type','source_pore_id',
    'candidate_throat_id','target_pore_id','target_physical_cluster_id','entry_pressure_pa','frontier_count',
    'equal_minimum_count','competing_cluster_ids','shared_candidate_conflict','unsupported_continuation_count')


def evaluate_saved_invasion_candidates(folder, *, enabled=False, capillary_field=None):
    if not isinstance(enabled,bool):raise ValueError('enabled must be boolean')
    if not enabled:return None
    case=load_saved_physical_case(folder)
    try:
        cap=load_capillary_pressure(folder) if capillary_field is None else capillary_field
        start=time.perf_counter()
        output=select_reduced_invasion_candidates(case['network'],case['physical']['state'],cap)
        state=case['physical']['state'];vapor=case['physical']['vapor']
        output.update({'selector_seconds':time.perf_counter()-start,'provenance':state['provenance'],
            'initial_nucleus_count':state['initial_nucleus_count'],
            'active_equilibrium_count':int(vapor['pore.active_equilibrium_interface'].sum()),
            'pore_count':case['network'].Np,'throat_count':case['network'].Nt,
            'eligible_pressure_count':int(cap['throat.invasion_eligible'].sum()),
            'geometry_calibration':'Frozen synthetic sphere-cylinder geometry; not calibrated fibrous GDL porosity',
            'capillary_state_schema':cap['schema']})
        return output
    finally:op.Workspace().close_project(case['network'].project)


def export_invasion_candidates(result, output_dir):
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    paths=[folder/'reduced_invasion_candidates_summary.json',folder/'reduced_invasion_candidates.csv',
           folder/'reduced_invasion_frontier.csv',folder/'reduced_invasion_excluded_frontier.csv']
    paths[0].write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    for path,rows,columns in (
            (paths[1],result['records'],CANDIDATE_COLUMNS),
            (paths[2],result['frontier'],('physical_cluster_id','source_pore_id','candidate_throat_id','target_pore_id',
                'target_physical_cluster_id','entry_pressure_pa','event_type','source_state','target_state','competing_cluster_ids','shared_candidate_conflict')),
            (paths[3],result['excluded_or_unsupported_frontier'],('physical_cluster_id','throat_id','source_pore_id','target_pore_id','reason'))):
        with path.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader()
            for row in rows:
                writer.writerow({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items() if k in columns})
    return paths


def run_saved_capillary_candidate_diagnostics(folder, *, enabled=False, figure_dir=None,
        material_overrides=None, pressure_range_kpa=None, show=False, synthetic_figure=None):
    """Optional notebook workflow from an existing validated Step 9a export."""
    if not isinstance(enabled,bool):raise ValueError('enabled must be boolean')
    if not enabled:return None
    from .reduced_capillary import evaluate_saved_capillary,export_capillary_pressure
    from ..plotting.reduced_capillary import plot_reduced_capillary_pressure,display_capillary_figures
    from ..plotting.reduced_invasion_candidates import display_invasion_candidate_summary
    cap=evaluate_saved_capillary(folder,enabled=True,material_overrides=material_overrides)
    candidates=evaluate_saved_invasion_candidates(folder,enabled=True,capillary_field=cap)
    exports=export_capillary_pressure(cap,folder)+export_invasion_candidates(candidates,folder)
    target=Path(folder)/'physics' if figure_dir is None else Path(figure_dir)
    figures=plot_reduced_capillary_pressure(cap,target,pressure_range_kpa=pressure_range_kpa)
    if show:
        display_capillary_figures(target)
        display_invasion_candidate_summary(candidates,synthetic_figure=synthetic_figure)
    return {'capillary':cap,'candidates':candidates,'exports':exports,'figures':figures}
