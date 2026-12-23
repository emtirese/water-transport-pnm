import copy
from decimal import Decimal, localcontext
import unittest

import numpy as np
import openpnm as op

from step9d_cases import case, outward
from step11_cases import analytical, native
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_event_timing import evaluate_event_timing
from openpnm_project.steps.reduced_liquid_ownership import state_revision
from openpnm_project.steps.reduced_pending_events import make_pending_event, reserve_pending_events


def kwargs(inputs):
    return {**inputs,"water_density_kg_per_m3":997.}


def dry_inputs(rates=(.5,.2), capacities=None):
    pn, cap, state = case(active=[0,2])
    if capacities:
        state["pore.liquid_capacity"][[0,2]] = capacities
        state["revision"] = state_revision(pn,state)
    q = np.zeros(pn.Np)
    q[[0,2]] = np.array(rates)*1e-15/(mb.WATER_MOLAR_MASS_KG_PER_MOL/997.)
    return kwargs(analytical(pn,cap,state,q))


class Timing(unittest.TestCase):
    def setUp(self):
        self.projects = set(op.Workspace())

    def tearDown(self):
        for key in set(op.Workspace())-self.projects:
            op.Workspace().close_project(op.Workspace()[key])

    def test_self_fill_exact_tie_near_tie_and_heterogeneous(self):
        for rates, caps, expected, winner, ties in (
                ((.5,0),None,2,0,1), ((.5,.2),None,2,0,1),
                ((.5,.2),(1e-15,.2e-15),1,2,1),
                ((.5,.5),None,2,0,2), ((.5,np.nextafter(.5,0)),None,2,0,1)):
            inp = dry_inputs(rates,caps)
            old = copy.deepcopy(inp["state"])
            plan = evaluate_event_timing(**inp)
            self.assertEqual(plan["status"],"ready")
            self.assertAlmostEqual(plan["minimum_s"],expected)
            self.assertEqual(plan["exact_tie_count"],ties)
            self.assertEqual(next(r["pore_id"] for r in plan["rows"] if r["limiting"]),winner)
            self.assertEqual(plan,evaluate_event_timing(**inp))
            for k,v in old.items():
                if isinstance(v,np.ndarray):
                    np.testing.assert_array_equal(v,inp["state"][k])
                else:
                    self.assertEqual(v,inp["state"][k])
        self.assertEqual(len(plan["near_tie_ids"]),1)

    def test_blocks_negative_tiny_and_unrepresentable(self):
        self.assertEqual(evaluate_event_timing(**dry_inputs((0,0)))["status"],"quiescent")
        plan = evaluate_event_timing(**dry_inputs((.5,-1e-15)))
        self.assertEqual(plan["status"],"blocked")
        self.assertLess(plan["rows"][1]["molar_rate_mol_per_s"],0)
        plan = evaluate_event_timing(**dry_inputs((.5,1e-200)))
        self.assertIsNotNone(plan["rows"][1]["completion_time_s"])
        inp = dry_inputs()
        inp["vapor"][mb.RATE][2] = np.nextafter(0.,1.)
        with self.assertRaisesRegex(ValueError,"fingerprint"):
            evaluate_event_timing(**inp)
        inp["fingerprint"] = mb.snapshot_fingerprint(
            inp["network"],inp["state"],inp["vapor"],inp["boundary"],inp["provenance"])
        self.assertEqual(evaluate_event_timing(**inp)["status"],"blocked")
        pn,cap,s = case(active=[0])
        cap["pore.invasion_eligible"][0] = False
        cap["throat.invasion_eligible"][:4] = False
        s["pore.evolution_eligible"][0] = False
        s["throat.evolution_eligible"][:4] = False
        s["revision"] = state_revision(pn,s)
        self.assertEqual(evaluate_event_timing(**kwargs(analytical(pn,cap,s,[1,0,0,0,0,0])))["status"],"blocked")

    def test_prescribed_finite_stage_and_namespaced_order(self):
        pn,cap,s = case(full=[0],owners={0:1},active=[0,2])
        inp = kwargs(analytical(pn,cap,s,[1,0,1,0,0,0]))
        event = make_pending_event(pn,s,cap,outward(0,1,0),event_id="finite")
        held = reserve_pending_events(pn,s,cap,[event])["events"]
        plan = evaluate_event_timing(**inp,pending=held)
        self.assertEqual(plan["status"],"ready")
        self.assertEqual([r["identity_id"] for r in plan["rows"]],[1,1])
        finite = plan["rows"][1]
        self.assertEqual(finite["current_stage_deficit_m3"],1e-16)
        self.assertGreater(finite["total_event_deficit_m3"],1e-16)
        self.assertTrue(finite["limiting"])
        self.assertEqual(evaluate_event_timing(**inp)["status"],"blocked")
        diffuse = make_pending_event(pn,s,cap,outward(),event_id="competing-body")
        conflicting = reserve_pending_events(pn,s,cap,[diffuse])["events"]
        blocked = evaluate_event_timing(**inp,pending=conflicting)
        self.assertEqual(blocked["status"],"blocked")
        self.assertEqual(blocked["rows"][0]["reason"],"independent_body_already_claimed_or_proposed")
        second = make_pending_event(pn,s,cap,outward(0,3,2),event_id="second")
        both = reserve_pending_events(pn,s,cap,[event,second])["events"]
        self.assertEqual(evaluate_event_timing(**inp,pending=both),evaluate_event_timing(**inp,pending=both[::-1]))
        self.assertEqual(evaluate_event_timing(**inp,pending=both)["status"],"blocked")
        forged = copy.deepcopy(held)
        forged[0]["current_sub_event_deficit_m3"] *= .5
        with self.assertRaises(ValueError):
            evaluate_event_timing(**inp,pending=forged)
        with self.assertRaises(ValueError):
            evaluate_event_timing(**inp,pending=held+held)
        self.assertEqual(evaluate_event_timing(**kwargs(native(-.1)))["status"],"blocked")

    def test_partial_body_completed_and_numerical_time_failure(self):
        pn,cap,s = case(partial={0:.4},active=[0])
        event = make_pending_event(pn,s,cap,{"target_pore_id":0},event_id="partial")
        held = reserve_pending_events(pn,s,cap,[event])["events"]
        plan = evaluate_event_timing(**kwargs(analytical(pn,cap,s,[1,0,0,0,0,0])),pending=held)
        self.assertEqual(plan["status"],"ready")
        self.assertAlmostEqual(plan["rows"][0]["current_stage_deficit_m3"]/1e-15,.6)
        pn,cap,s = case(full=[0],active=[0])
        event = make_pending_event(pn,s,cap,{"target_pore_id":0},event_id="done")
        self.assertEqual(evaluate_event_timing(**kwargs(analytical(pn,cap,s,[1,0,0,0,0,0])),
                                               pending=[event])["status"],"blocked")
        inp = dry_inputs((1,0),(1e-300,1e-15))
        inp["vapor"][mb.RATE][0] = 1e100
        inp["fingerprint"] = mb.snapshot_fingerprint(
            inp["network"],inp["state"],inp["vapor"],inp["boundary"],inp["provenance"])
        self.assertEqual(evaluate_event_timing(**inp)["rows"][0]["reason"],"event_time_not_representable")

