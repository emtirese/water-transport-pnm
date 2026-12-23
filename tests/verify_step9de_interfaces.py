"""Independent edge-flux audit of the optional owner-aware nodal closure."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import numpy as np
import openpnm as op
from step9d_cases import case
from openpnm_project.steps.reduced_liquid_ownership import interface_ownership
from openpnm_project.steps.reduced_physical_vapor import solve_physical_vapor_diagnostic


def main():
    rows=[];workspace=set(op.Workspace().keys())
    for label,xc,zero_gas,empty in [('condensation',-.3,False,False),('evaporation',-.1,False,False),
        ('no_gas_access',-.1,True,False),('empty_nucleus',-.1,False,True)]:
        pn,cap,s=case(active=[0]) if empty else case(full=[0],throat_full=[1],attach=[(1,0,2,False)])
        try:
            g=np.ones(pn.Nt)
            if zero_gas:g[4]=0
            ownership=interface_ownership(pn,s,cap,g);objects=[id(o) for o in pn.project]
            d=solve_physical_vapor_diagnostic(pn,s,dry_conductance=g,saturation_log_xb=np.full(pn.Np,-.2),
                channel_pores=np.array([1,3,4,5]),channel_log_xb=xc,bottom_pores=np.array([],int),bottom_rates=np.array([]),interface_ownership=ownership)
            x=d['pore.log_stagnant_gas_mole_fraction'];a,b=pn.conns.T
            edge=d['throat.active_vapor_conductance']*(x[a]-x[b])
            raw=np.zeros(pn.Np);np.add.at(raw,a,edge);np.add.at(raw,b,-edge)
            q=d['pore.liquid_phase_change_rate_mol_per_s'];mask=d['pore.active_equilibrium_interface']
            np.testing.assert_allclose(q[mask],raw[mask],rtol=1e-13,atol=1e-14)
            residual=-float(raw[[1,3,4,5]].sum())-float(q.sum())
            assert abs(residual)<1e-13
            if not empty and not zero_gas:np.testing.assert_allclose(q[2],.1 if label=='condensation' else -.1,rtol=1e-13,atol=1e-14)
            if zero_gas:assert q[2]==0
            if empty:assert not np.any(q)
            assert objects==[id(o) for o in pn.project]
            rows.append({'case':label,'supplied_target_owner_id':int(ownership['pore.interface_owner_id'][2]),
                'target_body_liquid_m3':float(s['pore.liquid_volume'][2]),'target_rate_mol_per_s':float(q[2]),
                'all_interface_rates_mol_per_s':q.tolist(),'independent_vapor_residual_mol_per_s':residual,
                'reported_residual_mol_per_s':d['vapor_mass_balance_residual_mol_per_s'],
                'full_throat_gas_conductance':float(d['throat.active_vapor_conductance'][1]),
                'openpnm_vapor_solves':d['solver_call_count'],'inventory_unchanged':True})
        finally:op.Workspace().close_project(pn.project)
    assert workspace==set(op.Workspace().keys())
    record={'status':'PASS','cases':rows,'total_controlled_vapor_solves':sum(r['openpnm_vapor_solves'] for r in rows),
        'heat_solves':0,'global_reference_solves':0,'note':'Synthetic conductance 1 mol/s; analytical contract check, not a material prediction.'}
    (ROOT/'tmp/step9de/interface_verification.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))


if __name__=='__main__':main()
