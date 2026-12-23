"""Mandatory Step-9a 3D/2D reference verification in scratch, no old plot writes."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
from verify_step8_reference_neutrality import fields
from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.diagnostics.coupled_physics_2d import solve_case
from openpnm_project.diagnostics.reduced_physical_liquid import run_reduced_physical_liquid_diagnostic, export_physical_liquid_diagnostic
from openpnm_project.numerical_tolerances import NUMERICAL_TOLERANCES as TOL


def compare_fields(old,new):
    assert set(old)==set(new)
    differences={}
    for k,v in new.items():
        if v.dtype.kind in 'biu':np.testing.assert_array_equal(v,old[k],err_msg=k)
        else:
            atol=TOL.regression_absolute
            if 'delta_temperature' in k or 'delta_rh' in k:atol=1e-9
            if 'energy_balance_residual' in k:atol=TOL.energy_balance_absolute_w
            if 'energy_balance_relative_residual' in k or 'relative_error' in k or 'normalized' in k:atol=TOL.energy_balance_relative
            np.testing.assert_allclose(v,old[k],rtol=TOL.regression_relative,atol=atol,err_msg=k)
            differences[k]=float(np.max(np.abs(v-old[k]),initial=0))
    return differences


def main():
    dest=ROOT/'tmp/step9a';dest.mkdir(parents=True,exist_ok=True)
    cfg=ROOT/'configs/reduced_aghighi_2017_development_config.json'
    saved=json.loads((ROOT/'outputs/structured_main/manual_reference_case/config_snapshot.json').read_text())
    results={}
    for name in ('3d','2d'):
        print('RUN',name,flush=True)
        if name=='3d':
            b=run_main_case_stepwise(cfg,operating_point_override=saved['active_operating_point'],
                config_overrides={'project':{'case_name':'manual_reference_case'},'output':{'directory':str(dest/name)}},enable_case_plots=False)
        else:b=solve_case(output_root=dest/name)
        f=fields(b); old=np.load(ROOT/'tmp/step8_evidence'/(name+'_before.npz'))
        diff=compare_fields(old,f)
        pn=b['case_bundle']['network']
        network_before={k:np.asarray(pn[k]).copy() for k in pn.keys()}
        topology_before={k:v.copy() for k,v in b['reduced_liquid_state'].items() if isinstance(v,np.ndarray)}
        project_before=[id(o) for o in pn.project]
        assert run_reduced_physical_liquid_diagnostic(b) is None
        d=run_reduced_physical_liquid_diagnostic(b,enabled=True)
        # Exact immutability of the production arrays, including any network data.
        now=fields(b)
        for k,v in f.items():np.testing.assert_array_equal(v,now[k],err_msg='diagnostic mutation '+k)
        for k,v in network_before.items():np.testing.assert_array_equal(v,pn[k],err_msg=k)
        for k,v in topology_before.items():np.testing.assert_array_equal(v,b['reduced_liquid_state'][k],err_msg=k)
        assert project_before==[id(o) for o in pn.project]
        s,v=d['state'],d['vapor']
        assert s['initial_nucleus_count']==(4260 if name=='3d' else 322)
        assert s['physical_cluster_count']==0
        old_topology=b['reduced_liquid_state']['diagnostics']
        assert old_topology['cluster_count']==1
        assert old_topology['seed_connection_throat_count']==(11461 if name=='3d' else 595)
        assert old_topology['interface_pore_count']==(1612 if name=='3d' else 68)
        assert not s['pore.liquid_volume'].any() and not s['throat.liquid_volume'].any()
        assert not s['pore.liquid_saturation'].any() and not s['throat.liquid_saturation'].any()
        assert s['throat.gas_accessible'].all()
        assert b['reduced_diagnostic_states']['solver_call_count']=={'heat':2,'vapor':3}
        assert v['converged']
        assert v['minimum_empty_interface_rate_mol_per_s']>=-v['tolerances']['effective_rate_tolerance_mol_per_s']
        assert v['max_free_potential_violation']<=v['tolerances']['potential_absolute']
        assert v['max_nodal_balance_residual_mol_per_s']<=v['tolerances']['effective_rate_tolerance_mol_per_s']
        q=v['pore.liquid_phase_change_rate_mol_per_s']
        np.testing.assert_array_equal(v['pore.latent_heat_source_w'],q*v['delta_h_vap_j_per_mol'])
        assert np.isclose(v['total_latent_heat_diagnostic_w'],np.sum(v['pore.latent_heat_source_w']),rtol=1e-12,atol=0)
        export_physical_liquid_diagnostic(d,dest/name/'step9a')
        results[name]={'stationary_fields_compared':len(f),'stationary_field_max_differences':diff,
            'stationary_arrays_unchanged_after_diagnostic':True,'network_and_project_unchanged':True,
            'initial_nuclei':s['initial_nucleus_count'],'physical_clusters':s['physical_cluster_count'],
            'pore_count':pn.Np,'throat_count':pn.Nt,'active_equilibrium_count':int(v['pore.active_equilibrium_interface'].sum()),
            'new_diagnostic_candidate_count':int(v['pore.new_diagnostic_candidate'].sum()),
            'old_internal_wet_pore_count':len(b['vapor_bundle']['internal_wet_pores']),
            'old_internal_now_active_count':int(v['pore.active_equilibrium_interface'][b['vapor_bundle']['internal_wet_pores']].sum()),
            'solver_call_count':v['solver_call_count'],'mass_balance_residual_mol_per_s':v['vapor_mass_balance_residual_mol_per_s']}
        print(name,json.dumps(results[name],default=str),flush=True)
    (dest/'reference_verification.json').write_text(json.dumps(results,indent=2))
    print('PASS: stationary baseline + both Step 9a mandatory global checks',flush=True)


if __name__=='__main__':main()
