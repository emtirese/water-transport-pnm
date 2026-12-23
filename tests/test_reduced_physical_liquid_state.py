"""Step-9a controlled static inventories and OpenPNM obstacle diagnostics."""
import copy
from dataclasses import replace
import itertools
import unittest
from unittest.mock import patch
import numpy as np
import openpnm as op
from openpnm_project.steps.reduced_physical_liquid_state import (
    build_physical_liquid_state, liquid_volume_rate, STEP9A_TOL, audit_void_capacities)
from openpnm_project.steps.reduced_physical_vapor import (
    solve_physical_vapor_diagnostic, PhysicalVaporConvergenceError)


def chain(n=4):
    return op.network.Cubic(shape=[n, 1, 1], spacing=1e-5)


def state(pn, seeds=None, pv=None, tv=None):
    seeds = np.zeros(pn.Np, bool) if seeds is None else seeds
    eligible = np.ones(pn.Np, bool); eligible[[0, pn.Np-1]] = False
    return build_physical_liquid_state(pn, seeds, eligible_mask=eligible,
        pore_capacity=np.full(pn.Np, 1e-15), throat_capacity=np.full(pn.Nt, 1e-16),
        pore_liquid_volume=pv, throat_liquid_volume=tv)


def solve(pn, st, xs=None, xc=-.1, generation=0., trial=None, g=None, **kwargs):
    return solve_physical_vapor_diagnostic(pn, st,
        dry_conductance=np.ones(pn.Nt) if g is None else g,
        saturation_log_xb=np.full(pn.Np, -.2) if xs is None else xs,
        channel_pores=np.array([0]), channel_log_xb=xc,
        bottom_pores=np.array([pn.Np-1]), bottom_rates=np.array([generation]),
        initial_active_mask=trial, **kwargs)


class TestPhysicalState(unittest.TestCase):
    def test_empty_and_independent_adjacent_ids(self):
        pn=chain(); st=state(pn, [False, True, True, False])
        np.testing.assert_array_equal(st['pore.nucleus_id'], [-1,0,1,-1])
        self.assertEqual(st['physical_cluster_count'],0)
        self.assertTrue(st['throat.gas_accessible'].all())
        for key in ('pore.liquid_volume','throat.liquid_volume','pore.liquid_saturation'):
            self.assertFalse(st[key].any())
        self.assertFalse(st['pore.outward_growth_ready'].any())
        np.testing.assert_array_equal(state(pn)['pore.nucleus_id'], -np.ones(4))

    def test_determinism_boundary_eligibility_and_no_mutation(self):
        pn=chain(); mask=np.array([False,True,True,False]); before=mask.copy()
        a,b=state(pn,mask),state(pn,mask)
        np.testing.assert_array_equal(a['pore.nucleus_id'],b['pore.nucleus_id'])
        np.testing.assert_array_equal(mask,before)
        with self.assertRaises(ValueError): state(pn,[True,False,False,False])

    def test_partial_full_and_static_connection(self):
        pn=chain(); pv=np.array([0,.5e-15,.4e-15,0])
        a=state(pn,pv=pv)
        self.assertEqual(a['physical_cluster_count'],2)
        self.assertFalse(a['pore.outward_growth_ready'].any())
        b=state(pn,pv=pv,tv=[0,.5e-16,0])
        self.assertFalse(b['throat.liquid_connected'].any())
        self.assertTrue(b['throat.gas_accessible'].all())
        c=state(pn,pv=pv,tv=[0,1e-16,0])
        self.assertEqual(c['physical_cluster_count'],1)
        self.assertTrue(c['throat.liquid_connected'][1])
        self.assertFalse(c['throat.gas_accessible'][1])
        d=state(pn,pv=[0,1e-15,0,0])
        self.assertTrue(d['pore.outward_growth_ready'][1])
        self.assertEqual(d['pore.liquid_saturation'][1],1)
        self.assertEqual(d['pore.liquid_volume'].sum(),1e-15)

    def test_invalid_and_zero_capacities(self):
        pn=chain()
        for pv in ([0,-1e-30,0,0],[0,2e-15,0,0],[0,float('nan'),0,0]):
            with self.assertRaises(ValueError):state(pn,pv=pv)
        for cap in ([0,-1,1,1],[0,np.inf,1,1]):
            with self.assertRaises(ValueError):build_physical_liquid_state(pn,[False]*4,pore_capacity=cap,throat_capacity=[1]*3)
        a=build_physical_liquid_state(pn,[False]*4,pore_capacity=[0]*4,throat_capacity=[0]*3)
        self.assertFalse(a['pore.liquid_saturation'].any())
        self.assertFalse(a['pore.full'].any())

    def test_unit_conversion_only(self):
        q=np.array([2.,-1.,0.]); before=q.copy()
        np.testing.assert_allclose(liquid_volume_rate(q,water_molar_mass_kg_per_mol=.018,water_density_kg_per_m3=1000),q*1.8e-5)
        np.testing.assert_array_equal(q,before)

    def test_native_geometry_capacity_audit(self):
        pn=chain(); pn.add_model_collection(op.models.collections.geometry.spheres_and_cylinders)
        pn.models['pore.seed@all']['seed']=42;pn.regenerate_models()
        pv,tv,audit=audit_void_capacities(pn)
        np.testing.assert_array_equal(pv,pn['pore.volume'])
        np.testing.assert_array_equal(tv,pn['throat.volume'])
        self.assertFalse(audit['lattice_control_volume_used'])


class TestPhysicalVapor(unittest.TestCase):
    def test_empty_supersaturated_condenses_conservatively(self):
        pn=chain(3); st=state(pn); d=solve(pn,st,xc=-.3)
        self.assertTrue(d['pore.empty_equilibrium_active'][1])
        self.assertAlmostEqual(d['pore.liquid_phase_change_rate_mol_per_s'][1],.1)
        self.assertAlmostEqual(d['vapor_mass_balance_residual_mol_per_s'],0)
        self.assertEqual(st['initial_nucleus_count'],0)
        self.assertTrue(d['pore.new_diagnostic_candidate'][1])
        self.assertEqual(d['pore.diagnostic_prospective_nucleus_id'][1],0)
        self.assertEqual(st['pore.nucleus_id'][1],-1)

    def test_empty_undersaturated_trial_is_released_not_clipped(self):
        pn=chain(3); st=state(pn,[False,True,False]); d=solve(pn,st)
        self.assertEqual(d['solver_call_count'],2)
        self.assertEqual(d['history'][0]['released'],1)
        self.assertLess(d['history'][0]['minimum_empty_active_rate_mol_per_s'],0)
        np.testing.assert_allclose(d['pore.log_stagnant_gas_mole_fraction'],-.1)
        self.assertFalse(d['pore.active_equilibrium_interface'].any())

    def test_positive_inventory_evaporates_without_volume_change(self):
        pn=chain(3); st=state(pn,pv=[0,.2e-15,0]); before=copy.deepcopy(st)
        d=solve(pn,st)
        self.assertAlmostEqual(d['pore.liquid_phase_change_rate_mol_per_s'][1],-.1)
        for k in st:
            if isinstance(st[k],np.ndarray):np.testing.assert_array_equal(st[k],before[k])

    def test_adjacent_partial_interfaces_keep_gas_connection_unequal_equilibria(self):
        pn=chain(4); st=state(pn,pv=[0,.2e-15,.3e-15,0]); xs=np.array([-.2,-.2,-.25,-.2])
        d=solve(pn,st,xs=xs)
        self.assertEqual(d['throat.active_vapor_conductance'][1],1)
        self.assertAlmostEqual(d['pore.log_stagnant_gas_mole_fraction'][1]-d['pore.log_stagnant_gas_mole_fraction'][2],.05)
        self.assertAlmostEqual(d['vapor_mass_balance_residual_mol_per_s'],0)

    def test_full_throat_block_and_full_pore_terminal(self):
        pn=chain(5); st=state(pn,pv=[0,.4e-15,1e-15,.5e-15,0],tv=[0,0,1e-16,0])
        d=solve(pn,st,xs=np.array([-.2,-.19,-.22,-.25,-.2]))
        self.assertEqual(d['throat.active_vapor_conductance'][2],0)
        self.assertTrue(d['pore.active_equilibrium_interface'][2])
        self.assertAlmostEqual(d['pore.log_stagnant_gas_mole_fraction'][2],-.22)
        self.assertAlmostEqual(d['vapor_mass_balance_residual_mol_per_s'],0)

    def test_internal_full_anchor_has_no_gas_rate(self):
        pn=chain(5); st=state(pn,pv=[0,1e-15,1e-15,1e-15,0])
        d=solve(pn,st)
        self.assertTrue(d['pore.internal_full_numerical_anchor'][2])
        self.assertFalse(d['pore.active_equilibrium_interface'][2])
        self.assertEqual(d['pore.liquid_phase_change_rate_mol_per_s'][2],0)
        self.assertAlmostEqual(d['pore.log_stagnant_gas_mole_fraction'][2],-.2,places=14)
        np.testing.assert_array_equal(d['throat.active_vapor_conductance'][1:3],0)

    def test_constrained_boundaries_are_not_activated(self):
        pn=chain(3); d=solve(pn,state(pn),xc=-.3,generation=.1)
        self.assertFalse(d['pore.empty_complementarity_eligible'][[0,2]].any())
        self.assertAlmostEqual(d['pore.log_stagnant_gas_mole_fraction'][0],-.3)
        self.assertAlmostEqual(d['generated_water_rate_mol_per_s'],.1)
        self.assertAlmostEqual(d['vapor_mass_balance_residual_mol_per_s'],0)

    def test_empty_equilibrium_and_all_interior_active(self):
        pn=chain(4)
        for xc in (-.1,-.2,-.3):
            d=solve(pn,state(pn),xc=xc)
            self.assertLess(abs(d['vapor_mass_balance_residual_mol_per_s']),1e-12)
            self.assertLess(d['max_free_potential_violation'],1e-11)
            self.assertGreaterEqual(d['minimum_empty_interface_rate_mol_per_s'],-1e-10)

    def test_invalid_disconnected_and_iteration_limit(self):
        pn=chain(3); st=state(pn)
        with self.assertRaisesRegex(ValueError,'no valid'):solve(pn,st,g=[0,0])
        for g in ([-1,1],[np.nan,1]):
            with self.assertRaises(ValueError):solve(pn,st,g=g)
        with self.assertRaises(PhysicalVaporConvergenceError):
            solve(pn,state(pn,[False,True,False]),tolerances=replace(STEP9A_TOL,max_active_set_iterations=1))
        original=[id(obj) for obj in pn.project]
        def failed_kernel(network, phase, **kwargs):
            op.algorithms.FickianDiffusion(network=network,phase=phase)
            raise ValueError('controlled OpenPNM failure')
        with patch('openpnm_project.steps.reduced_physical_vapor._run_openpnm_stagnant_film_transport',side_effect=failed_kernel):
            with self.assertRaisesRegex(ValueError,'controlled OpenPNM failure'):solve(pn,st)
        self.assertEqual(original,[id(obj) for obj in pn.project])

    def test_coupled_activation_release_matches_exhaustive_reference(self):
        # A nonuniform four-node obstacle requires activation AND release
        # from a deliberately wrong initial active set. Exhaust all subsets.
        pn=chain(4); st=state(pn)
        xs=np.array([-.2,-.12,-.3,-.2]); trial=np.array([False,False,True,False])
        d=solve(pn,st,xs=xs,xc=-.2,generation=.02,trial=trial)
        self.assertTrue(any(h['activated'] for h in d['history']))
        self.assertTrue(any(h['released'] for h in d['history']))
        # Independent dense *analytical toy* reference only, never production.
        L=np.array([[1,-1,0,0],[-1,2,-1,0],[0,-1,2,-1],[0,0,-1,1]],float)
        admissible=[]
        for subset in itertools.product((False,True),repeat=2):
            a=np.array([False,*subset,False]); mat=L.copy(); rhs=np.array([0,0,0,-.02])
            for i,v in [(0,-.2)]+[(i,xs[i]) for i in np.flatnonzero(a)]:mat[i]=0;mat[i,i]=1;rhs[i]=v
            x=np.linalg.solve(mat,rhs); q=L@x
            if np.all(q[a]>=-1e-12) and np.all(x[1:3][~a[1:3]]>=xs[1:3][~a[1:3]]-1e-12):admissible.append(x)
        self.assertEqual(len(admissible),1)
        np.testing.assert_allclose(d['pore.log_stagnant_gas_mole_fraction'],admissible[0],atol=1e-12)


if __name__=='__main__':unittest.main()
