"""Integrated Step 9e verification on saved references; no transport execution."""
import sys,json,copy,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import matplotlib
matplotlib.use('Agg')
import numpy as np
import openpnm as op
from unittest.mock import patch
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from step9e_cases import integrated_cases,competition_cases
from test_step9e_independent_audit import independent_components
from verify_step9d_gate import protection
from openpnm_project.steps.reduced_liquid_ownership import inventory_audit,validate_evolution_state,interface_ownership
from openpnm_project.steps.reduced_pending_events import pending_from_json,pending_to_json
from openpnm_project.steps.reduced_invasion_candidates import select_reduced_invasion_candidates
from openpnm_project.diagnostics.reduced_step9de import evaluate_saved_architecture,export_architecture,load_architecture
from openpnm_project.plotting.reduced_step9de import plot_architecture_verification,display_architecture

BASE=ROOT/'outputs/structured_main/manual_reference_case'
DEST=ROOT/'tmp/step9de'
SYNTHETIC=BASE/'diagnostics/step9de'
NAMES=('structured_openpnm_workflow.ipynb','structured_openpnm_2d_diagnostics.ipynb')


def serial(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {k:serial(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [serial(v) for v in value]
    return value


def notebook_sections():
    for name in NAMES:
        path=ROOT/name;original=json.loads((DEST/'before'/name).read_text(encoding='utf-8'));nb=copy.deepcopy(original)
        code=next(c for c in nb['cells'] if c.get('metadata',{}).get('step9bc') and c['cell_type']=='code')
        md=next(c for c in nb['cells'] if c.get('metadata',{}).get('step9bc') and c['cell_type']=='markdown')
        md['source']+='\n## Step 9d/e — physical inventory, ownership and pending-event architecture\n\nOpt-in saved-state diagnostics after Figure 14. Figure 15 shows prescribed synthetic snapshots, not global water growth. Self-fill deficits are requirements, not stored liquid. No transport rerun, Eq. 18, time advance or IP execution.\n'.splitlines(keepends=True)
        targets='[reference_dir]' if '2d_' in name else "[Path(b['output_dir']) for b in main_bundles]"
        code['source']+=("\nRUN_STEP9DE_ARCHITECTURE_DIAGNOSTIC = False\n"
            "if RUN_STEP9DE_ARCHITECTURE_DIAGNOSTIC:\n"
            "    from openpnm_project.diagnostics.reduced_step9de import run_saved_architecture_diagnostics\n"
            "    synthetic_dir = PROJECT_ROOT / 'outputs/structured_main/manual_reference_case/diagnostics/step9de'\n"
            f"    for state_dir in {targets}:\n"
            "        architecture_diagnostic = run_saved_architecture_diagnostics(\n"
            "            state_dir, enabled=True, show=True, synthetic_dir=synthetic_dir)\n"
            "else:\n"
            "    print('Step 9d/e diagnostic disabled; physical inventory unchanged.')\n").splitlines(keepends=True)
        for a,b in zip(original['cells'],nb['cells']):
            if a.get('metadata',{}).get('step9bc'):
                assert b['source'][:len(a['source'])]==a['source']
                assert {k:v for k,v in a.items() if k!='source'}=={k:v for k,v in b.items() if k!='source'}
            else:assert a==b
        path.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')


def main():
    gate=json.loads((DEST/'step9d_gate.json').read_text());assert gate['gate']=='PASS' and not gate['step9e_module_present_at_gate']
    before_workspace=set(op.Workspace().keys());records={};references={};cells=[]
    shell=InteractiveShell.instance();shell.enable_gui=lambda *args:None
    with patch.object(op.algorithms.FickianDiffusion,'run',side_effect=AssertionError('unexpected vapor solve')),patch.object(op.algorithms.FourierConduction,'run',side_effect=AssertionError('unexpected heat solve')),patch.object(op.algorithms.InvasionPercolation,'run',side_effect=AssertionError('unexpected IP run')):
        for kind,builder in [('inventory_cases',integrated_cases),('competition_cases',competition_cases)]:
            cases=builder();records[kind]=[]
            try:
                for r in cases:
                    pn,s=r['network'],r['state'];before=copy.deepcopy(s)
                    validate_evolution_state(pn,s,r['capillary'])
                    groups=independent_components(pn,s);assert len(groups)==s['physical_cluster_count']
                    for group in groups:
                        assert len({int(s[('pore' if k=='p' else 'throat')+'.liquid_owner_id'][i]) for k,i in group})==1
                    raw=math.fsum([*map(float,s['pore.liquid_volume']),*map(float,s['throat.liquid_volume'])])
                    assert raw==inventory_audit(s)['total_liquid_volume_m3']
                    if r.get('expected_deficit_m3') is not None:
                        np.testing.assert_allclose(r['event']['total_event_deficit_m3'],r['expected_deficit_m3'],rtol=1e-13,atol=0)
                    if 'reservation' in r:
                        ev=r['reservation']['events'];assert pending_from_json(pending_to_json(ev),pn,s,r['capillary'])==ev
                        keys=[(c['kind'],c['id']) for c in r['reservation']['claims']];assert len(keys)==len(set(keys))
                    mapping=interface_ownership(pn,s,r['capillary'],np.ones(pn.Nt))
                    for k,v in before.items():
                        if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,s[k])
                    record={k:serial(v) for k,v in r.items() if k!='network'}
                    record.update({'pore.coords':pn['pore.coords'].tolist(),'throat.conns':pn.conns.tolist(),
                        'interface_ownership':serial(mapping),'independent_components':[sorted(g) for g in groups],'verified':True})
                    records[kind].append(record)
            finally:
                for r in cases:op.Workspace().close_project(r['network'].project)
        assert before_workspace==set(op.Workspace().keys())
        SYNTHETIC.mkdir(parents=True,exist_ok=True)
        data_path=SYNTHETIC/'prescribed_architecture_inputs_and_evaluations.json'
        data_path.write_text(json.dumps(records,indent=2,allow_nan=False),encoding='utf-8')
        # Plot exclusively from the saved input/evaluation arrays.
        stored=json.loads(data_path.read_text());plot_architecture_verification(stored,SYNTHETIC)
        for name,path,count in [('3d',BASE,746),('2d',BASE/'diagnostics_2d/reference',30)]:
            result=evaluate_saved_architecture(path,enabled=True);s=result['state'];summary=result['summary']
            assert summary['active_equilibrium_count']==count
            assert summary['audit']['total_liquid_volume_m3']==summary['audit']['unresolved_liquid_volume_m3']==0
            assert summary['physical_cluster_count']==summary['growth_ready_pore_count']==summary['outward_candidate_count']==0
            assert summary['elapsed_time_s']==0
            active=s['pore.active_equilibrium_interface'] & s['pore.evolution_eligible']
            expected=s['pore.liquid_capacity'][active]
            assert len(expected)==summary['self_fill_proposal_count']
            np.testing.assert_allclose(summary['self_fill_deficit_sum_m3'],math.fsum(expected),rtol=1e-13,atol=0)
            paths=export_architecture(result,path);loaded=load_architecture(path)
            pn=op.network.Network(coords=loaded['pore.coords'],conns=loaded['throat.conns'])
            try:
                validate_evolution_state(pn,loaded['state'],loaded['capillary'])
                assert select_reduced_invasion_candidates(pn,loaded['state'],loaded['capillary'])==result['candidates']
                for k,v in result['interface_ownership'].items():
                    if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,loaded['interface_ownership'][k])
                    else:assert v==loaded['interface_ownership'][k]
            finally:op.Workspace().close_project(pn.project)
            for k,v in s.items():
                if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,loaded['state'][k])
            repeated=evaluate_saved_architecture(path,enabled=True)
            for k,v in s.items():
                if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,repeated['state'][k])
            shell.user_ns.update({'display_architecture':display_architecture,'summary':summary,'synthetic_dir':SYNTHETIC})
            with capture_output(display=True) as captured:
                execution=shell.run_cell('display_architecture(summary, synthetic_dir)',store_history=False)
            if execution.error_in_exec:raise execution.error_in_exec
            outputs=[{'output_type':'display_data','data':o.data,'metadata':o.metadata} for o in captured.outputs]
            assert sum('image/png' in o['data'] for o in outputs)==2
            cells.extend([{'cell_type':'markdown','metadata':{},'source':[f'## {name.upper()} — actual saved initialization and shared Figure 15\n']},
                {'cell_type':'code','metadata':{},'execution_count':len(cells)+1,'source':['display_architecture(summary, synthetic_dir)\n'],'outputs':outputs}])
            references[name]={**summary,'export_paths':[str(p.relative_to(ROOT)) for p in paths],
                'roundtrip_and_repeat_exact':True,'independent_capacity_sum_m3':math.fsum(expected)}
        assert before_workspace==set(op.Workspace().keys())
    notebook_sections()
    (ROOT/'docs/STEP9DE_NOTEBOOK_EVIDENCE.ipynb').write_text(json.dumps({'nbformat':4,'nbformat_minor':4,'metadata':{},'cells':cells},indent=1)+'\n',encoding='utf-8')
    guard=protection();assert not guard['unexpected_changes'],guard
    evidence={'status':'PASS','references':references,'synthetic_cases':10,'inline_png_outputs':4,
        'new_heat_solves':0,'new_vapor_solves':0,'new_native_ip_runs':0,'workspace_preserved':True,'protection':guard,
        'gate_passed_before_9e':True,'notebook_old_cells_outputs_preserved':True}
    (DEST/'output_verification.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8');print(json.dumps(evidence))


if __name__=='__main__':main()
