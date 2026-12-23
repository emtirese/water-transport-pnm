"""Final saved-state/reference/inline verification. Does not overwrite Step 9a evidence."""
import sys,json,hashlib,time,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
import matplotlib
matplotlib.use('Agg')
import numpy as np
import openpnm as op
from unittest.mock import patch
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from verify_step9b_gate import protected_changes
from openpnm_project.diagnostics.reduced_capillary import load_saved_physical_case,load_capillary_pressure
from openpnm_project.steps.reduced_invasion_candidates import select_reduced_invasion_candidates
from openpnm_project.diagnostics.reduced_invasion import export_invasion_candidates
from openpnm_project.plotting.reduced_capillary import display_capillary_figures
from openpnm_project.plotting.reduced_invasion_candidates import plot_invasion_candidate_verification,display_invasion_candidate_summary
from step9c_verification_cases import controlled_panels,benchmark_native_ip


def add_notebook_sections():
    for name in ('structured_openpnm_workflow.ipynb','structured_openpnm_2d_diagnostics.ipynb'):
        path=ROOT/name;nb=json.loads(path.read_text(encoding='utf-8'))
        if not any(c.get('metadata',{}).get('step9bc') for c in nb['cells']):
            at=max(i for i,c in enumerate(nb['cells']) if c.get('metadata',{}).get('step9a'))+1
            two='2d_' in name
            targets="[(reference_dir, reference_dir)]" if two else "[(Path(b['output_dir']), Path(b['output_dir']) / 'physics') for b in main_bundles]"
            md='## Steps 9b/9c — capillary thresholds and read-only physical invasion candidates\n\nExplicit opt-in after Step 9a. Existing source/channel boundary pores and incident invasion throats are excluded. Material values are visible in Figure 14 and exports; they are not a calibrated advancing-angle/material set. Equilibrium sites and positive condensation rates are not full liquid inlets. A zero-inventory reference correctly has no invasion candidate. No filling volume, time or event execution is calculated. Missing Step 9a exports cause an explicit prerequisite error.\n'
            code="""RUN_STEP9BC_CAPILLARY_DIAGNOSTIC = False
if RUN_STEP9BC_CAPILLARY_DIAGNOSTIC:
    from openpnm_project.diagnostics.reduced_invasion import run_saved_capillary_candidate_diagnostics
    from openpnm_project.diagnostics.reduced_capillary import load_capillary_pressure
    from openpnm_project.plotting.reduced_capillary import common_capillary_pressure_range
    canonical = PROJECT_ROOT / 'outputs/structured_main/manual_reference_case'
    comparison_dirs = [canonical, canonical / 'diagnostics_2d/reference']
    comparisons = [load_capillary_pressure(p) for p in comparison_dirs if (p / 'reduced_capillary_pressure_fields.npz').is_file()]
    shared_pressure_range = common_capillary_pressure_range(comparisons) if comparisons else None
    synthetic = canonical / 'diagnostics/step9c/step9c_invasion_candidate_verification.png'
    for state_dir, figure_dir in TARGETS:
        capillary_candidate_diagnostic = run_saved_capillary_candidate_diagnostics(
            state_dir, enabled=True, figure_dir=figure_dir, show=True,
            pressure_range_kpa=shared_pressure_range,
            synthetic_figure=synthetic if synthetic.is_file() else None)
        if not synthetic.is_file():
            print('Synthetic verification artifact missing; generate it with tests/verify_step9bc_outputs.py. No native IP is run by this notebook section.')
else:
    print('Steps 9b/9c diagnostic disabled; stationary and Step 9a defaults unchanged.')
""".replace('TARGETS',targets)
            nb['cells'][at:at]=[{'cell_type':'markdown','metadata':{'step9bc':True},'source':md.splitlines(keepends=True)},
                {'cell_type':'code','metadata':{'step9bc':True},'execution_count':None,'outputs':[],'source':code.splitlines(keepends=True)}]
            path.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
        original=json.loads((ROOT/'tmp/step9bc/notebooks_before'/name).read_text(encoding='utf-8'))
        retained=[c for c in nb['cells'] if not c.get('metadata',{}).get('step9bc')]
        assert retained==original['cells'],'Original notebook cells/outputs changed'


def main():
    evidence_dir=ROOT/'tmp/step9bc';base=ROOT/'outputs/structured_main/manual_reference_case'
    gate=json.loads((evidence_dir/'step9b_gate.json').read_text());assert gate['gate']=='PASS' and not gate['step9c_source_present_at_gate']
    shell=InteractiveShell.instance();shell.enable_gui=lambda *args:None
    notebook=[];references={}
    # Native IP runs only on two isolated verification networks, never on a
    # reference state. Record these separately from zero heat/vapor solves.
    benchmarks=[benchmark_native_ip(loop=loop) for loop in (False,True)]
    (evidence_dir/'native_ip_benchmarks.json').write_text(json.dumps(benchmarks,indent=2))
    with patch('openpnm.algorithms.FickianDiffusion.run',side_effect=AssertionError('unexpected vapor solve')),patch('openpnm.algorithms.FourierConduction.run',side_effect=AssertionError('unexpected heat solve')),patch('openpnm.algorithms.InvasionPercolation.run',side_effect=AssertionError('native IP forbidden on global/plot path')):
        pn,cap,panels=controlled_panels()
        try:
            before=copy.deepcopy(panels)
            synthetic=plot_invasion_candidate_verification(pn['pore.coords'],pn.conns,cap['throat.entry_pressure'],panels,base/'diagnostics/step9c')
            for a,b in zip(panels,before):
                for k,v in a['state'].items():
                    if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,b['state'][k])
            source={'synthetic':True,'prescribed_capacities_m3':{'pore':1e-15,'throat':1e-16},
                'coords_m':pn['pore.coords'].tolist(),'conns':pn.conns.tolist(),'entry_pressure_pa':cap['throat.entry_pressure'].tolist(),
                'panels':[{'title':p['title'],'state':{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in p['state'].items()},
                           'selection':p['selection']} for p in panels]}
            (base/'diagnostics/step9c/prescribed_verification_snapshots.json').write_text(json.dumps(source,indent=2))
            (base/'diagnostics/step9c/native_ip_benchmarks.json').write_text(json.dumps(benchmarks,indent=2))
        finally:op.Workspace().close_project(pn.project)
        for name,path in [('3d',base),('2d',base/'diagnostics_2d/reference')]:
            workspace=set(op.Workspace().keys());case=load_saved_physical_case(path)
            try:
                pn=case['network'];physical=case['physical'];state=physical['state']
                members=[id(o) for o in pn.project];arrays={k:v.copy() for k,v in pn.items()}
                state_before=copy.deepcopy(state)
                cap=load_capillary_pressure(path)
                start=time.perf_counter();result=select_reduced_invasion_candidates(pn,state,cap);elapsed=time.perf_counter()-start
                assert result['physical_cluster_count']==result['growth_ready_pore_count']==result['selected_candidate_count']==0
                assert state['initial_nucleus_count']==(4260 if name=='3d' else 322)
                active=int(physical['vapor']['pore.active_equilibrium_interface'].sum());assert active==(746 if name=='3d' else 30)
                assert np.all(state['pore.liquid_volume']==0) and np.all(state['throat.liquid_volume']==0)
                for k,v in arrays.items():np.testing.assert_array_equal(v,pn[k])
                for k,v in state_before.items():
                    if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,state[k])
                assert members==[id(o) for o in pn.project]
                result.update({'provenance':state['provenance'],'initial_nucleus_count':state['initial_nucleus_count'],
                    'active_equilibrium_count':active,'selector_seconds':elapsed,'pore_count':pn.Np,'throat_count':pn.Nt,
                    'eligible_pressure_count':int(cap['throat.invasion_eligible'].sum()),'capillary_state_schema':cap['schema']})
                export_invasion_candidates(result,path)
                references[name]={**{k:v for k,v in result.items() if k not in ('records','frontier','excluded_or_unsupported_frontier')},
                    'exact_state_network_and_project_unchanged':True}
                figures=path/'physics' if name=='3d' else path
                shell.user_ns.update({'display_capillary_figures':display_capillary_figures,
                    'display_invasion_candidate_summary':display_invasion_candidate_summary,'figures':figures,
                    'candidate_result':result,'synthetic':synthetic})
                with capture_output(display=True) as captured:
                    out=shell.run_cell('display_capillary_figures(figures)\ndisplay_invasion_candidate_summary(candidate_result, synthetic_figure=synthetic)',store_history=False)
                if out.error_in_exec:raise out.error_in_exec
                outputs=[{'output_type':'display_data','data':o.data,'metadata':o.metadata} for o in captured.outputs]
                assert sum('image/png' in o['data'] for o in outputs)==3
                notebook.extend([{'cell_type':'markdown','metadata':{},'source':[f'## {name.upper()} — Figure 14, zero-candidate summary, synthetic verification\n']},
                    {'cell_type':'code','metadata':{},'execution_count':len(notebook)+1,
                     'source':['display_capillary_figures(figures)\ndisplay_invasion_candidate_summary(candidate_result, synthetic_figure=synthetic)\n'],'outputs':outputs}])
            finally:op.Workspace().close_project(case['network'].project)
            assert workspace==set(op.Workspace().keys())
    add_notebook_sections()
    checked,changed=protected_changes();assert not changed,changed
    (ROOT/'docs/STEP9BC_NOTEBOOK_EVIDENCE.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':4,'metadata':{},'cells':notebook},indent=1)+'\n',encoding='utf-8')
    summary={'status':'PASS','references':references,'protected_files_checked':checked,'protected_files_changed':changed,
        'inline_png_outputs':6,'new_fourier_solves':0,'new_fickian_solves':0,'global_native_ip_runs':0,
        'isolated_native_ip_benchmark_runs':len(benchmarks),'native_benchmark_matched_steps':sum(b['matched_steps'] for b in benchmarks),
        'original_notebook_cells_and_outputs_preserved':True,'physical_evolution':False}
    (evidence_dir/'output_verification.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))


if __name__=='__main__':main()
