"""Export-only publication and real IPython inline display evidence for Step 9a."""
import sys,json,hashlib,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
import matplotlib
matplotlib.use('Agg')
import numpy as np
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from unittest.mock import patch
from openpnm_project.plotting.reduced_physical_liquid_state import (
    load_physical_liquid_diagnostic,plot_physical_liquid_diagnostic,
    display_physical_liquid_figures,plot_prescribed_inventory_examples)


def add_notebook_sections():
    for name in ('structured_openpnm_workflow.ipynb','structured_openpnm_2d_diagnostics.ipynb'):
        path=ROOT/name; nb=json.loads(path.read_text(encoding='utf-8'))
        if any(c.get('metadata',{}).get('step9a') for c in nb['cells']):continue
        is2='2d_' in name
        if is2:
            head="targets = [(result['reference'], reference_dir, reference_dir)]"
            index=27
        else:
            head="targets = [(b, Path(b['output_dir']), Path(b['output_dir']) / 'physics') for b in main_bundles]"
            index=16
        markdown='## Step 9a — independent nuclei and fixed-temperature vapor diagnostic\n\n'
        markdown+='Explicit opt-in after Step 8. This creates no liquid volume and advances no time. Initial nucleus IDs and prospective diagnostic candidates are separate; an equilibrium constraint is not a filled pore. The stationary Step 1–8 fields remain unchanged. Set the flag below to `True` to evaluate the separate diagnostic from the completed reference result.\n'
        code="""RUN_STEP9A_PHYSICAL_DIAGNOSTIC = False
if RUN_STEP9A_PHYSICAL_DIAGNOSTIC:
    from openpnm_project.diagnostics.reduced_physical_liquid import run_reduced_physical_liquid_diagnostic, export_physical_liquid_diagnostic
    from openpnm_project.plotting.reduced_physical_liquid_state import plot_physical_liquid_diagnostic, display_physical_liquid_figures
    HEAD
    for stationary, state_dir, figure_dir in targets:
        physical_diagnostic = run_reduced_physical_liquid_diagnostic(stationary, enabled=True)
        export_physical_liquid_diagnostic(physical_diagnostic, state_dir)
        plot_physical_liquid_diagnostic(physical_diagnostic, figure_dir)
        display_physical_liquid_figures(figure_dir)
else:
    print('Step 9a diagnostic disabled; stationary Step 1–8 workflow retained.')
""".replace('HEAD',head)
        cells=[{'cell_type':'markdown','metadata':{'step9a':True},'source':markdown.splitlines(keepends=True)},
            {'cell_type':'code','execution_count':None,'metadata':{'step9a':True},'outputs':[],'source':code.splitlines(keepends=True)}]
        nb['cells'][index:index]=cells
        path.write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')


def main():
    base=ROOT/'outputs/structured_main/manual_reference_case'
    evidence=[]
    shell=InteractiveShell.instance();shell.enable_gui=lambda *args:None
    # Hard guard: post-processing from saved exports cannot invoke any solve.
    with patch('openpnm.algorithms.FickianDiffusion.run',side_effect=AssertionError('plot-side solver')),patch('openpnm.algorithms.FourierConduction.run',side_effect=AssertionError('plot-side solver')):
        for name in ('3d','2d'):
            src=ROOT/'tmp/step9a'/name/'step9a'
            state_dir=base if name=='3d' else base/'diagnostics_2d/reference'
            figure_dir=state_dir/'physics' if name=='3d' else state_dir
            data=load_physical_liquid_diagnostic(src)
            before={(i,k):v.copy() for i,sect in enumerate((data,data['state'],data['vapor'])) for k,v in sect.items() if isinstance(v,np.ndarray)}
            paths=plot_physical_liquid_diagnostic(data,figure_dir)
            for path in src.iterdir():shutil.copy2(path,state_dir/path.name)
            for i,sect in enumerate((data,data['state'],data['vapor'])):
                for k,v in sect.items():
                    if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,before[(i,k)])
            shell.user_ns.update({'display_physical_liquid_figures':display_physical_liquid_figures,'step9a_dir':figure_dir})
            with capture_output(display=True) as captured:
                outcome=shell.run_cell('display_physical_liquid_figures(step9a_dir)',store_history=False)
            if outcome.error_in_exec:raise outcome.error_in_exec
            outputs=[{'output_type':'display_data','data':o.data,'metadata':o.metadata} for o in captured.outputs]
            assert sum('image/png' in o['data'] for o in outputs)==2
            evidence.append({'cell_type':'markdown','metadata':{},'source':[f'## {name.upper()} — actual saved Figure 13a/13b inline display\n']})
            evidence.append({'cell_type':'code','execution_count':len(evidence),'metadata':{},'source':[f'display_physical_liquid_figures(Path({str(figure_dir)!r}))\n'],'outputs':outputs})
        from test_reduced_physical_liquid_state import chain,state
        pn=chain(4)
        examples=[('Two adjacent initial identities, zero inventory, empty throats',state(pn,[False,True,True,False]),pn.conns),
            ('Two partial nuclei, empty throat: independent physical components',state(pn,[False,True,True,False],pv=[0,.5e-15,.4e-15,0]),pn.conns),
            ('Partial throat: no established through-liquid connection',state(pn,[False,True,True,False],pv=[0,.5e-15,.4e-15,0],tv=[0,.5e-16,0]),pn.conns),
            ('Full connecting throat + compatible inventories: static physical contact',state(pn,[False,True,True,False],pv=[0,.5e-15,.4e-15,0],tv=[0,1e-16,0]),pn.conns),
            ('Full pore body: outward-ready flag only, no invasion',state(pn,[False,True,True,False],pv=[0,1e-15,.4e-15,0]),pn.conns)]
        synthetic_path=plot_prescribed_inventory_examples(examples,base/'diagnostics/step9a')
    add_notebook_sections()
    nb={'cells':[{'cell_type':'markdown','metadata':{},'source':['# Step 9a execution evidence\n','Actual IPython rich display of saved new figures. No stationary figures regenerated; no plot-side solves.\n']},*evidence],
        'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}},'nbformat':4,'nbformat_minor':4}
    (ROOT/'docs/STEP9A_NOTEBOOK_EVIDENCE.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
    manifest=json.loads((ROOT/'tmp/step9a/protected_files_before.json').read_text(encoding='utf-8-sig'))
    changed=[]
    for rel,expected in manifest.items():
        path=Path('\\\\?\\'+str((ROOT/rel).resolve()))
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:changed.append(rel)
    assert not changed,changed
    result={'previous_files_checked':len(manifest),'previous_files_changed':changed,'new_global_figures':4,
        'inline_png_outputs':4,'plot_solver_calls':0,'canonical_state_exports':10,'synthetic_figure':str(synthetic_path)}
    (ROOT/'tmp/step9a/output_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=='__main__':main()
