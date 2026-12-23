import copy
from decimal import Decimal
import unittest

import numpy as np
import openpnm as op

from step9d_cases import case
from step11_cases import analytical, arguments
from test_step12a_timing import dry_inputs, kwargs
from test_step9e_independent_audit import independent_components
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_event_timing import evaluate_event_timing
from openpnm_project.steps.reduced_initial_liquid_accumulation import advance_initial_liquid_once
from openpnm_project.steps.reduced_liquid_ownership import state_revision
from openpnm_project.steps.reduced_pending_events import pending_from_json, pending_to_json
from openpnm_project.steps.reduced_physical_vapor import solve_physical_vapor_diagnostic
from openpnm_project.diagnostics.reduced_step12ab import refresh_first_event


def execute(inp):
    plan = evaluate_event_timing(**inp)
    return advance_initial_liquid_once(plan,**inp)


class Accumulation(unittest.TestCase):
    def setUp(self):
        self.projects = set(op.Workspace())

    def tearDown(self):
        for key in set(op.Workspace())-self.projects:
            op.Workspace().close_project(op.Workspace()[key])

    def test_synchronized_two_body_and_persistence(self):
        inp = dry_inputs()
        before = copy.deepcopy(inp["state"])
        result = execute(inp)
        new = result["state"]
        self.assertAlmostEqual(new["elapsed_time_s"],2.)
        np.testing.assert_allclose(new["pore.liquid_volume"][[0,2]]*1e15,[1,.4],rtol=1e-14)
        self.assertEqual(len(result["lineage"]),2)
        self.assertEqual(result["completed_count"],result["unfinished_count"])
        self.assertEqual(len(result["claims"]),1)
        self.assertEqual(result["events"][1]["owner_id"],2)
        self.assertAlmostEqual(result["events"][1]["pore_deficit_m3"]*1e15,.6)
        self.assertEqual(len(independent_components(inp["network"],new)),2)
        self.assertEqual(pending_from_json(pending_to_json(result["events"]),inp["network"],new,inp["capillary"]),result["events"])
        for k,v in before.items():
            if isinstance(v,np.ndarray):
                np.testing.assert_array_equal(inp["state"][k],v)
            else:
                self.assertEqual(inp["state"][k],v)
        self.assertEqual(execute(inp)["transaction_id"],result["transaction_id"])
        with self.assertRaisesRegex(ValueError,"zero-time"):
            advance_initial_liquid_once(evaluate_event_timing(**inp),**{**inp,"state":new})

    def test_exact_tie_zero_tiny_and_adjacent_dry_throat(self):
        pn,cap,s = case(active=[0,2,3,5])
        s["pore.prospective_nucleus_id"][[3,5]] = [20,10]
        s["revision"] = state_revision(pn,s)
        result = execute(kwargs(analytical(pn,cap,s,[1,0,1,1e-20,0,0])))
        st = result["state"]
        self.assertEqual(result["completed_count"],2)
        self.assertEqual(result["unfinished_count"],1)
        self.assertFalse(st["throat.gas_accessible"][1])
        self.assertFalse(st["throat.liquid_volume"].any())
        self.assertFalse(st["throat.endpoint_contact"].any())
        self.assertGreater(st["pore.liquid_volume"][3],0)
        self.assertEqual(st["pore.liquid_owner_id"][5],-1)
        self.assertEqual(len(independent_components(pn,st)),3)

    def test_near_tie_remains_partial_or_rejects_unrepresentable(self):
        inp = dry_inputs((.5,.5-2e-16))
        plan = evaluate_event_timing(**inp)
        result = advance_initial_liquid_once(plan,**inp)
        self.assertEqual(result["completed_count"],1)
        self.assertLess(result["state"]["pore.liquid_volume"][2],inp["state"]["pore.liquid_capacity"][2])
        self.assertEqual(len(plan["near_tie_ids"]),1)

    def test_stale_capacity_rates_and_blocked_plan_do_not_advance(self):
        for rates in ((0,0),(.5,-1e-15)):
            inp = dry_inputs(rates)
            with self.assertRaisesRegex(ValueError,"Cannot advance"):
                execute(inp)
            self.assertFalse(inp["state"]["pore.liquid_volume"].any())
        inp = dry_inputs()
        plan = evaluate_event_timing(**inp)
        falsified = copy.deepcopy(plan)
        falsified["rows"].append(falsified["rows"][0])
        with self.assertRaisesRegex(ValueError,"Stale or forged"):
            advance_initial_liquid_once(falsified,**inp)
        inp["state"]["pore.liquid_capacity"][0] *= .5
        inp["state"]["revision"] = state_revision(inp["network"],inp["state"])
        with self.assertRaises(ValueError):
            advance_initial_liquid_once(plan,**inp)

    def test_native_bound_interval_and_separate_refresh(self):
        pn,cap,s = case(active=[0,2])
        boundary = {"channel_pores":np.array([1,3,4,5]),"bottom_pores":np.array([],int),
                    "bottom_rates":np.array([],float),"channel_log_xb":-.3}
        vapor = solve_physical_vapor_diagnostic(pn,s,dry_conductance=np.ones(pn.Nt),
                                               saturation_log_xb=np.full(pn.Np,-.2),**boundary)
        s[mb.ACTIVE] = vapor[mb.ACTIVE].copy()
        s["pore.prospective_nucleus_id"] = vapor[mb.PROSPECTIVE].copy()
        s["revision"] = state_revision(pn,s)
        inp = kwargs(arguments(pn,s,vapor,cap,boundary,"controlled_native",temperature_k=350.15))
        plan = evaluate_event_timing(**inp)
        result = advance_initial_liquid_once(plan,**inp)
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            evaluate_event_timing(**{**inp,"state":result["state"]})
        refreshed = refresh_first_event(result,inp)
        self.assertEqual(refreshed["status"],"converged")
        self.assertEqual(refreshed["state"]["elapsed_time_s"],plan["minimum_s"])
        self.assertNotEqual(refreshed["fingerprint"],inp["fingerprint"])
        self.assertLess(abs(result["ledger"]["integrated_vapor"]["integrated_residual_mol"]),1e-23)

    def test_native_refresh_retains_negative_rate_after_tied_full_endpoints(self):
        pn,cap,s = case(active=[0,2])
        boundary = {"channel_pores":np.array([1,3,4]),"bottom_pores":np.array([5]),
                    "bottom_rates":np.array([.12]),"channel_log_xb":-.19}
        xs = np.full(pn.Np,-.2)
        xs[2] = -.25
        vapor = solve_physical_vapor_diagnostic(pn,s,dry_conductance=np.ones(pn.Nt),
                                               saturation_log_xb=xs,**boundary)
        self.assertTrue((vapor[mb.RATE][[0,2]]>0).all())
        # Multiplication by two preserves the binary rate exactly, giving
        # two true simultaneous completions in this synthetic topology.
        s["pore.liquid_capacity"][[0,2]] = 2*(vapor[mb.RATE][[0,2]]*(mb.WATER_MOLAR_MASS_KG_PER_MOL/997))
        s[mb.ACTIVE] = vapor[mb.ACTIVE].copy()
        s["pore.prospective_nucleus_id"] = vapor[mb.PROSPECTIVE].copy()
        s["revision"] = state_revision(pn,s)
        inp = kwargs(arguments(pn,s,vapor,cap,boundary,"controlled_native",temperature_k=350.15))
        tx = execute(inp)
        self.assertEqual(tx["completed_count"],2)
        refresh = refresh_first_event(tx,inp)
        self.assertEqual(refresh["next_growth_status"],"blocked_negative_rate")
        self.assertEqual([r["identity_id"] for r in refresh["negative_identities"]],[0])
        self.assertAlmostEqual(refresh["negative_identities"][0]["net_mol_per_s"],-.03)
        np.testing.assert_array_equal(refresh["state"]["pore.liquid_volume"],tx["state"]["pore.liquid_volume"])

