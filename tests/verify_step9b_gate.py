"""Mandatory sequential gate: run before any Step 9c implementation."""
import sys,json,hashlib,time,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
from unittest.mock import patch
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from openpnm_project.diagnostics.reduced_capillary import evaluate_saved_capillary,export_capillary_pressure,load_capillary_pressure
from openpnm_project.plotting.reduced_capillary import plot_reduced_capillary_pressure,common_capillary_pressure_range,display_capillary_figures


def protected_changes():
    checked=0;changes=[]
    for filename in ('protected_before.json','protected_sources_before.json'):
        manifest=json.loads((ROOT/'tmp/step9bc'/filename).read_text(encoding='utf-8-sig'))
        for name,expected in manifest.items():
            path=Path('\\\\?\\'+str((ROOT/name).resolve()))
            checked+=1
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:changes.append(name)
    return checked,changes


def main():
    folder=ROOT/'tmp/step9bc';folder.mkdir(exist_ok=True,parents=True)
    suite=unittest.TestSuite()
    for pattern in ('test_reduced_capillary_pressure.py','test_reduced_physical_liquid_state.py','test_step9a_outputs.py'):
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise RuntimeError('Step 9b gate failed; Step 9c must not begin')
    base=ROOT/'outputs/structured_main/manual_reference_case'
    cases={'3d':base,'2d':base/'diagnostics_2d/reference'};fields={};timings={};evidence=[]
    shell=InteractiveShell.instance();shell.enable_gui=lambda *args:None
    with patch('openpnm.algorithms.FickianDiffusion.run',side_effect=AssertionError('unexpected vapor solve')),patch('openpnm.algorithms.FourierConduction.run',side_effect=AssertionError('unexpected heat solve')):
        for name,path in cases.items():
            start=time.perf_counter();fields[name]=evaluate_saved_capillary(path,enabled=True);timings[name]=time.perf_counter()-start
            f=fields[name]
            assert (len(f['pore.coords']),len(f['throat.conns']))==((7200,20220) if name=='3d' else (600,1150))
            assert np.all(f['throat.capillary_valid'])
            export_capillary_pressure(f,folder/name/'capillary')
        bounds=common_capillary_pressure_range(list(fields.values()))
        for name,path in cases.items():
            f=load_capillary_pressure(folder/name/'capillary')
            original={k:v.copy() for k,v in f.items() if isinstance(v,np.ndarray)}
            pngs=plot_reduced_capillary_pressure(f,folder/name/'figures',pressure_range_kpa=bounds)
            for k,v in original.items():np.testing.assert_array_equal(v,f[k])
            # Only new capillary filenames and Figure 14 files are published.
            import shutil
            for artifact in (folder/name/'capillary').iterdir():shutil.copy2(artifact,path/artifact.name)
            dest=path/'physics' if name=='3d' else path
            for artifact in pngs:shutil.copy2(artifact,dest/artifact.name)
            shell.user_ns.update({'display_capillary_figures':display_capillary_figures,'figure_folder':dest})
            with capture_output(display=True) as captured:
                outcome=shell.run_cell('display_capillary_figures(figure_folder)',store_history=False)
            if outcome.error_in_exec:raise outcome.error_in_exec
            outputs=[{'output_type':'display_data','data':o.data,'metadata':o.metadata} for o in captured.outputs]
            assert sum('image/png' in o['data'] for o in outputs)==2
            evidence.extend([{'cell_type':'markdown','metadata':{},'source':[f'## {name.upper()} — real inline Figure 14a/b display\n']},
                {'cell_type':'code','metadata':{},'execution_count':len(evidence)+1,'source':[f'display_capillary_figures(Path({str(dest)!r}))\n'],'outputs':outputs}])
    checked,changed=protected_changes();assert not changed,changed
    nb={'nbformat':4,'nbformat_minor':4,'metadata':{},'cells':evidence}
    (ROOT/'docs/STEP9B_GATE_NOTEBOOK_EVIDENCE.ipynb').write_text(json.dumps(nb,indent=1)+'\n',encoding='utf-8')
    summary={'gate':'PASS','step9c_authorized_by_gate':True,'tests_run':result.testsRun,'failures':len(result.failures),
        'errors':len(result.errors),'skipped':len(result.skipped),'protected_files_checked':checked,'protected_files_changed':changed,
        'new_fourier_solves':0,'new_fickian_solves':0,'inline_png_outputs':4,'pressure_range_kpa':bounds,'capillary_seconds':timings,
        'step9c_source_present_at_gate':(ROOT/'openpnm_project/steps/reduced_invasion_candidates.py').exists()}
    (folder/'step9b_gate.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
