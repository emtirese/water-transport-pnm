"""Reproduce accepted stationary/static physical fields in scratch only."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import numpy as np
import openpnm as op
from verify_step8_reference_neutrality import fields
from verify_step9a_reference import compare_fields
from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.diagnostics.coupled_physics_2d import solve_case
from openpnm_project.diagnostics.reduced_physical_liquid import run_reduced_physical_liquid_diagnostic
from verify_step9d_gate import protection


def main():
    dest=ROOT/'tmp/step9de';base=ROOT/'outputs/structured_main/manual_reference_case'
    saved=json.loads((base/'config_snapshot.json').read_text());result={}
    for name in ('3d','2d'):
        start=time.perf_counter();print('RUN',name,flush=True)
        if name=='3d':
            b=run_main_case_stepwise(ROOT/'configs/reduced_aghighi_2017_development_config.json',operating_point_override=saved['active_operating_point'],
                config_overrides={'project':{'case_name':'manual_reference_case'},'output':{'directory':str(dest/'neutrality'/name)}},enable_case_plots=False)
        else:b=solve_case(output_root=dest/'neutrality'/name)
        try:
            actual=fields(b)
            with np.load(ROOT/'tmp/step8_evidence'/(name+'_before.npz')) as old:diff=compare_fields(old,actual)
            diagnostic=run_reduced_physical_liquid_diagnostic(b,enabled=True)
            prior=base if name=='3d' else base/'diagnostics_2d/reference'
            checked=0;maximum={}
            with np.load(prior/'reduced_physical_liquid_diagnostic_fields.npz') as old:
                for prefix,section in [('state/',diagnostic['state']),('vapor/',diagnostic['vapor'])]:
                    for k,v in section.items():
                        if not isinstance(v,np.ndarray):continue
                        key=prefix+k;assert key in old.files,key
                        if v.dtype.kind in 'biuUS':np.testing.assert_array_equal(v,old[key],err_msg=key)
                        else:
                            # Existing physical diagnostic tolerances; rates use the
                            # actual recorded effective molar-rate tolerance.
                            atol=diagnostic['vapor']['tolerances']['effective_rate_tolerance_mol_per_s'] if 'rate' in k or 'residual' in k else 1e-12
                            if 'liquid_volume_rate' in k:
                                # Convert the existing molar solver tolerance to
                                # its derived volumetric units, not an absolute
                                # pore-volume tolerance (this field is a rate).
                                atol=diagnostic['vapor']['tolerances']['effective_rate_tolerance_mol_per_s']*diagnostic['vapor']['water_molar_mass_kg_per_mol']/diagnostic['vapor']['water_density_kg_per_m3']
                            elif 'volume' in k:atol=0
                            np.testing.assert_allclose(v,old[key],rtol=1e-12,atol=atol,err_msg=key)
                            maximum[key]=float(np.max(np.abs(v-old[key]),initial=0))
                        checked+=1
            for k,v in actual.items():np.testing.assert_array_equal(v,fields(b)[k],err_msg='production mutation '+k)
            assert b['reduced_diagnostic_states']['solver_call_count']=={'heat':2,'vapor':3}
            result[name]={'stationary_fields_compared':len(actual),'stationary_field_max_differences':diff,
                'old_static_physical_arrays_compared':checked,'old_static_array_max_differences':maximum,
                'stationary_solver_counts':b['reduced_diagnostic_states']['solver_call_count'],
                'static_physical_vapor_solves':diagnostic['vapor']['solver_call_count'],
                'vapor_residual_mol_per_s':diagnostic['vapor']['vapor_mass_balance_residual_mol_per_s'],
                'seconds':time.perf_counter()-start,'status':'PASS'}
            print(name,'PASS',len(actual),'stationary +',checked,'physical arrays',flush=True)
        finally:op.Workspace().close_project(b['case_bundle']['network'].project)
    guard=protection();assert not guard['unexpected_changes'],guard
    result['protection']=guard
    (dest/'reference_neutrality.json').write_text(json.dumps(result,indent=2));print('PASS: both reference dimensions')


if __name__=='__main__':main()
