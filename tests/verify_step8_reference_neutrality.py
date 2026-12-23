"""Capture pre-change reference evidence, or check it and write only Step 8 artifacts.

python -B tests/verify_step8_reference_neutrality.py before  # already captured before Step 8 edits
python -B tests/verify_step8_reference_neutrality.py after

Evidence is scratch data in tmp/step8_evidence, not a replacement regression
baseline. Existing saved reference files are hash-checked and never regenerated.
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from openpnm_project.config import load_main_config
from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.diagnostics.coupled_physics_2d import solve_case
from openpnm_project.numerical_tolerances import NUMERICAL_TOLERANCES as TOL

def fields(b):
    out={}
    def collect(v,prefix):
        if isinstance(v,dict):
            for k,x in v.items(): collect(x,prefix+'/'+k)
        elif isinstance(v,np.ndarray) and v.dtype.kind in 'biuf':out[prefix]=v.copy()
        elif isinstance(v,(float,int,bool,np.number)):out[prefix]=np.asarray(v)
    for k in ('reduced_diagnostic_states','reduced_nucleation_bundle','reduced_latent_heat_bundle','heat_bundle','vapor_bundle','relative_humidity_bundle','final_state'):
        collect(b[k],k)
    for k in ('pore.coords','pore.diameter','throat.conns','throat.diameter'):out[k]=np.asarray(b['case_bundle']['network'][k]).copy()
    return out

def run():
    mode=sys.argv[1]
    dest=ROOT/'tmp'/'step8_evidence';dest.mkdir(parents=True,exist_ok=True)
    saved=json.loads((ROOT/'outputs/structured_main/manual_reference_case/config_snapshot.json').read_text())
    cfg=load_main_config(ROOT/'configs/reduced_aghighi_2017_development_config.json')
    for key in ('geometry','network','liquid_model','reduced_vapor_transport','thermal','manual_operating_point'):
        if cfg[key]!=saved[key]:
            print('CONFIG DIFFERENCE',key,json.dumps(cfg[key]),json.dumps(saved[key]))
            raise RuntimeError('Reference configuration mismatch: '+key)
    if mode=='before':
        base=ROOT/'outputs/structured_main/manual_reference_case'
        manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in base.rglob('*') if p.is_file()}
        (dest/'saved_files_before.json').write_text(json.dumps(manifest,indent=2))
    bundles={
        '3d':run_main_case_stepwise(ROOT/'configs/reduced_aghighi_2017_development_config.json',operating_point_override=saved['active_operating_point'],config_overrides={'project':{'case_name':'manual_reference_case'},'output':{'directory':str(dest/mode/'3d')}},enable_case_plots=False),
        '2d':solve_case(output_root=dest/mode/'2d'),
    }
    for name,b in bundles.items():
        f=fields(b)
        if mode=='before':np.savez(dest/(name+'_before.npz'),**f)
        else:
            old=np.load(dest/(name+'_before.npz'))
            assert set(old.files)==set(f)
            differences={}
            for key,v in f.items():
                if v.dtype.kind in 'biu':np.testing.assert_array_equal(v,old[key],err_msg=name+': '+key)
                else:
                    atol=TOL.regression_absolute
                    if 'delta_temperature' in key:atol=1e-9  # Existing 2D temperature equality criterion.
                    if 'delta_rh' in key:atol=1e-9  # Existing 2D RH identity criterion; differences may be roundoff-zero.
                    if 'energy_balance_residual' in key:atol=TOL.energy_balance_absolute_w
                    if 'energy_balance_relative_residual' in key:atol=TOL.energy_balance_relative
                    if 'relative_error' in key or 'normalized' in key:atol=TOL.energy_balance_relative
                    np.testing.assert_allclose(v,old[key],rtol=TOL.regression_relative,atol=atol,err_msg=name+': '+key)
                    if v.size:differences[key]=float(np.max(np.abs(v-old[key])))
            (dest/(name+'_field_differences.json')).write_text(json.dumps(differences,indent=2))
            print(name,'UNCHANGED WITHIN EXISTING TOLERANCES',len(f),'fields/scalars')
        print(name,'seeds',np.count_nonzero(b['reduced_nucleation_bundle']['pore.nucleation_site']),'vapor residual',b['vapor_bundle']['vapor_mass_balance_error_mol_per_s'])
    if mode=='after':
        from openpnm_project.plotting.reduced_liquid_state import plot_reduced_liquid_state
        from openpnm_project.steps.reduced_liquid_state import export_reduced_liquid_state
        for name,b in bundles.items():
            folder=ROOT/'outputs/structured_main/manual_reference_case'
            if name=='2d':folder=folder/'diagnostics_2d/reference'
            plots=plot_reduced_liquid_state(b,folder/'physics' if name=='3d' else folder)
            paths=export_reduced_liquid_state(b,folder)
            print(name,'ARTIFACTS',plots,paths)
        manifest=json.loads((dest/'saved_files_before.json').read_text())
        changed=[p for p,h in manifest.items() if not (ROOT/p).is_file() or hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
        assert not changed,changed
        print('ALL',len(manifest),'previous saved files unchanged')
if __name__=='__main__':run()
