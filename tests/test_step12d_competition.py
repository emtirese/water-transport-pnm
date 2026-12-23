"""Independent water ledger, competition, contact and order fixtures."""
from functools import partial
from itertools import permutations
import math
import unittest
from unittest.mock import patch

import numpy as np
import openpnm as op

from step9d_cases import case, outward
from step9c_verification_cases import fixture, snapshot
from step11_cases import analytical, arguments, budget
from step12c_baseline import REFERENCES
from test_step12c_growth import rates, stage
from openpnm_project.diagnostics.reduced_step12c import _digest
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step12d import continue_competition_once
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_capillary_competition import arbitrate, reconcile_after_contact, select_exclusive
from openpnm_project.steps.reduced_growth_continuation import GrowthBlocked, apply_growth_plan, plan_growth
from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state, interface_ownership, state_revision
from openpnm_project.steps.reduced_pending_events import make_pending_event, pending_from_json, pending_to_json
from openpnm_project.steps.reduced_physical_vapor import solve_physical_vapor_diagnostic


def event(pn, cap, state, source, target, throat, name):
    return make_pending_event(pn,state,cap,outward(source,target,throat),event_id=name)


def advance(args, pending=()):
    decisions = []
    timing,live = plan_growth(pending=pending,arbitration=partial(arbitrate,decisions=decisions),**args)
    result = apply_growth_plan(args["network"],args["state"],args["capillary"],timing,live,
                               contact_policy=reconcile_after_contact)
    return timing,result,decisions


def opposing_case():
    pn,cap,state = case(full=[0,2],active=[0,2])
    # Both owners see throat 1 as their lowest threshold. Owner 0 can
    # redirect to throat 2, while owner 2 reaches through-contact first.
    cap["throat.entry_pressure"][4] = 6000.
    args = rates(analytical(pn,cap,state,[1,0,2,0,0,0]))
    return pn,cap,state,args


class Competition(unittest.TestCase):
    def setUp(self):
        self.projects = set(op.Workspace())

    def tearDown(self):
        for key in set(op.Workspace())-self.projects:
            op.Workspace().close_project(op.Workspace()[key])

    def test_opposite_throat_actual_fallback_and_partial_continuation(self):
        pn,cap,s,args = opposing_case()
        before = _digest(s)
        _,record,decisions = advance(args)
        result = record["state"]
        self.assertEqual(decisions[0]["owner_id"],10)
        self.assertEqual(decisions[0]["resources"],[{"kind":"throat","id":1}])
        self.assertEqual(record["contacts"][0]["owners"],[12,10])
        self.assertTrue(result["throat.liquid_connected"][1])
        self.assertEqual(result["throat.liquid_owner_id"][2],10)
        self.assertGreater(result["throat.liquid_volume"][2],0)
        self.assertLess(result["throat.liquid_volume"][2],s["throat.liquid_capacity"][2])
        self.assertFalse(result["throat.liquid_connected"][2])
        self.assertEqual(result["pore.liquid_volume"][0],s["pore.liquid_volume"][0])
        self.assertEqual(_digest(s),before)
        e = event(pn,cap,result,0,3,2,"incumbent")
        self.assertTrue(e["initiated"])
        self.assertEqual(e["throat_deficit_m3"],s["throat.liquid_capacity"][2]-result["throat.liquid_volume"][2])

    def test_one_throat_time_order_and_permutation(self):
        pn,cap,s = case(full=[0,2])
        a,b = event(pn,cap,s,0,2,1,"a"),event(pn,cap,s,2,0,1,"b")
        for qb,expected in [(2.,"b"),(1.,"a"),(math.nextafter(1.,math.inf),"b")]:
            for order in permutations([a,b]):
                reloaded = pending_from_json(pending_to_json(order),pn,s,cap)
                winners,decisions = select_exclusive(reloaded,{10:1.,12:qb})
                self.assertEqual([x["event_id"] for x in winners],[expected])
                self.assertEqual(len(decisions),1)
                self.assertEqual(decisions[0]["blocking_events"],[expected])

    def test_distinct_throats_claim_one_target_and_same_owner_path(self):
        pn,cap = fixture([[0,1],[1,2],[0,2],[0,3],[2,4]],pressures=[3000,3000,9000,5000,5100])
        static = snapshot(pn,full=[0,2])
        s = build_evolution_state(pn,static,cap,pore_owner=np.array([10,-1,12,-1,-1,-1]),
                                  endpoint_contact=np.zeros((5,2),bool))
        a,b = event(pn,cap,s,0,1,0,"a"),event(pn,cap,s,2,1,1,"b")
        c = event(pn,cap,s,2,4,4,"c")
        for order in permutations([a,b,c]):
            winners,decisions = select_exclusive(order,{10:2.,12:1.})
            self.assertEqual([x["event_id"] for x in winners],["a","c"])
            self.assertIn({"kind":"pore","id":1},decisions[0]["resources"])
        static = snapshot(pn,full=[0,2],throat_full=[2])
        endpoints = np.zeros((5,2),bool)
        endpoints[2]=True
        joined = build_evolution_state(pn,static,cap,
                pore_owner=np.array([10,-1,10,-1,-1,-1]),throat_owner=np.array([-1,-1,10,-1,-1]),
                endpoint_contact=endpoints,source_pore=np.array([-1,-1,0,-1,-1]),
                target_pore=np.array([-1,-1,2,-1,-1]))
        paths = [event(pn,cap,joined,0,1,0,"a"),event(pn,cap,joined,2,1,1,"b")]
        self.assertEqual([e["event_id"] for e in select_exclusive(paths,{10:1.})[0]],["a"])
        self.assertEqual(_digest(joined["pore.liquid_volume"]),_digest(static["pore.liquid_volume"]))

    def test_conflicting_partial_paths_without_alternative_preserve_both_inventories(self):
        pn,cap = fixture([[0,1],[1,2]],pressures=[3000,3500])
        static = snapshot(pn,full=[0,2],throat_partial={0:.3,1:.4})
        s = build_evolution_state(pn,static,cap,pore_owner=np.array([10,-1,12,-1,-1,-1]),
             throat_owner=np.array([10,12]),endpoint_contact=np.array([[True,False],[False,True]]),
             source_pore=np.array([0,2]),target_pore=np.array([1,1]),
             active_equilibrium_mask=np.array([True,False,True,False,False,False]))
        args = rates(analytical(pn,cap,s,[1,0,2,0,0,0]))
        before = _digest(s)
        with self.assertRaisesRegex(GrowthBlocked,"positive_owner_has_no_exclusive_storage") as blocked:
            advance(args)
        self.assertEqual(blocked.exception.evidence["owners"],[10])
        self.assertEqual(_digest(s),before)

    def test_independent_target_merges_at_complete_throat_and_retains_body_fill(self):
        pn,cap,s = case(full=[0],partial={2:.5},throat_partial={1:.9},attach=[(1,0,2,False)],active=[0,2])
        _,result,_ = advance(rates(analytical(pn,cap,s,[1,0,.1,0,0,0])))
        child = result["state"]
        self.assertEqual(s["physical_cluster_count"],2)
        self.assertFalse(s["throat.liquid_connected"][1])
        self.assertEqual(child["physical_cluster_count"],1)
        self.assertTrue(child["throat.liquid_connected"][1])
        self.assertEqual(result["owner_remap"],{"10":10,"12":10})
        self.assertEqual(result["owner_lineage"],{"10":[10,12]})
        self.assertEqual(result["contacts"],[{"throat":1,"source":0,"target":2,"owners":[10,12]}])
        self.assertEqual(len(result["pending"]),1)
        self.assertEqual(result["pending"][0]["owner_id"],10)
        self.assertEqual(len(result["contact_claim_decisions"]),1)
        self.assertAlmostEqual(result["conservation"]["actual_element_change_m3"]*1e16,.11,places=13)
        self.assertGreater(child["pore.liquid_volume"][2],s["pore.liquid_volume"][2])
        self.assertEqual(pending_from_json(pending_to_json(result["pending"]),pn,child,cap),result["pending"])
        g = np.full(pn.Nt,1e-8)
        boundary = {"channel_pores":np.array([1,3,4,5]),"channel_log_xb":-.4,
                    "bottom_pores":np.array([],int),"bottom_rates":np.array([])}
        vapor = solve_physical_vapor_diagnostic(pn,child,dry_conductance=g,saturation_log_xb=np.full(pn.Np,-.2),
                    interface_ownership=interface_ownership(pn,child,cap,g),**boundary)
        refreshed = {**child,mb.ACTIVE:vapor[mb.ACTIVE],"pore.prospective_nucleus_id":vapor[mb.PROSPECTIVE]}
        refreshed["revision"] = state_revision(pn,refreshed)
        signed = arguments(pn,refreshed,vapor,cap,boundary,"controlled_native")
        audit = budget(signed)
        self.assertEqual([row["identity_id"] for row in audit["records"]],[10])
        self.assertLessEqual(abs(audit["vapor_balance"]["eq18_residual_mol_per_s"]),
                             audit["vapor_balance"]["tolerance_mol_per_s"])
        restored = pending_from_json(pending_to_json(result["pending"]),pn,refreshed,cap)
        _,following,_ = advance(rates(signed),restored)
        self.assertFalse(following["contacts"])
        self.assertEqual(following["owner_lineage"],{"10":[10,12]})
        self.assertEqual(following["state"]["throat.liquid_volume"][1],child["throat.liquid_volume"][1])

    def test_exact_tie_transitive_contacts(self):
        # 2 needs its own accessible gas link for physical Eq. 18 attribution.
        # Keep the 5-side body partial for that link, with zero signed rate.
        pn,cap,s = case(full=[0,2],partial={5:.5},throat_partial={1:.5,4:.5},
                       attach=[(1,0,2,False),(4,2,5,False)],active=[0,2,5])
        args = rates(analytical(pn,cap,s,[1,0,1,0,0,0]))
        timing,result,_ = advance(args)
        self.assertEqual(timing["exact_tie_count"],2)
        self.assertEqual(result["owner_remap"],{"10":10,"12":10,"15":10})
        self.assertEqual(result["owner_lineage"],{"10":[10,12,15]})
        self.assertEqual([item["throat"] for item in result["contacts"]],[1,4])
        np.testing.assert_array_equal(result["state"]["pore.liquid_volume"],s["pore.liquid_volume"])
        self.assertAlmostEqual(result["conservation"]["actual_element_change_m3"]*1e16,1.)
        self.assertEqual(result["pending"][0]["target_pore_id"],5)

    def test_unrepresentable_time_stale_and_orphan_fail_closed(self):
        pn,cap,s = case(partial={0:.5},active=[0])
        s["elapsed_time_s"] = 1e20
        args = rates(analytical(pn,cap,s,[1,0,0,0,0,0]))
        original = _digest(s)
        with self.assertRaisesRegex(GrowthBlocked,"below_elapsed_time_resolution"):
            advance(args)
        self.assertEqual(_digest(s),original)
        old = make_pending_event(pn,s,cap,{"target_pore_id":0},event_id="old")
        with self.assertRaisesRegex(ValueError,"Stale growth claim"):
            advance(args,[{**old,"revision":"stale"}])
        pn,cap,s = case(full=[0],throat_partial={1:.25},isolated=[1],active=[0])
        original = _digest(s)
        with self.assertRaisesRegex(GrowthBlocked,"isolated_inventory"):
            advance(rates(analytical(pn,cap,s,[1,0,0,0,0,0])))
        self.assertEqual(_digest(s),original)

    def test_no_contention_matches_12c(self):
        pn,cap,s = case(partial={0:.5,2:.25},active=[0,2])
        args = rates(analytical(pn,cap,s,[1,0,.5,0,0,0]))
        _,base = stage(args)
        _,new,decisions = advance(args)
        self.assertFalse(decisions)
        for key in ("state","ledger","conservation"):
            self.assertEqual(_digest(base[key]),_digest(new[key]))

    def test_trial_refresh_failure_preserves_restart_with_gap_evidence(self):
        folder = REFERENCES["2d"]
        path = folder/d.FOLDER/"event_0001.json"
        with d.reference_session(folder) as (inputs,root):
            saved = d.load_checkpoint(path,inputs,root)
            parent_refresh = saved["rate"]
            original = d.refresh_first_event
            calls = 0

            def reject_trial(transaction,*args):
                nonlocal calls
                calls += 1
                if calls==2:
                    raise ValueError("fixture: unsupported Level A gas component")
                return original(transaction,*args)

            with patch.object(d,"refresh_first_event",side_effect=reject_trial):
                result = continue_competition_once(inputs,saved)
            self.assertEqual(result["status"],"blocked")
            self.assertEqual(result["reason"],"level_a_refresh_unsupported")
            gap = next(g for g in result["evidence"]["full_full_gaps"] if g["throat"]==851)
            self.assertNotEqual(*gap["pore_components"])
            self.assertFalse(gap["connected"])
            self.assertEqual(result["parent_digest"],_digest(d.load_checkpoint(path,inputs,root)))
            self.assertEqual(saved["rate"]["fingerprint"],parent_refresh["fingerprint"])


if __name__=="__main__":
    unittest.main()

