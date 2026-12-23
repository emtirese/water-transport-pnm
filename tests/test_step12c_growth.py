"""Independent one-interval oracles and fail-closed restart fixtures."""
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import openpnm as op

from step9d_cases import case, outward
from step11_cases import analytical
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_growth_continuation import GrowthBlocked, apply_growth_plan, plan_growth
from openpnm_project.steps.reduced_pending_events import make_pending_event, reserve_pending_events


def rates(args):
    return {**args,"water_density_kg_per_m3":997.}


def stage(args,events=()):
    timing,live = plan_growth(pending=events,**args)
    result = apply_growth_plan(args["network"],args["state"],args["capillary"],timing,live)
    return timing,result


class Growth(unittest.TestCase):
    def setUp(self):
        self.projects = set(op.Workspace())

    def tearDown(self):
        for key in set(op.Workspace())-self.projects:
            op.Workspace().close_project(op.Workspace()[key])

    def test_exact_common_time_and_per_owner_accumulation(self):
        pn,cap,s = case(partial={0:.5,2:.25},active=[0,2])
        conv = mb.WATER_MOLAR_MASS_KG_PER_MOL/997.
        q = rates(analytical(pn,cap,s,[.5e-15/conv,0,.25e-15/conv,0,0,0]))
        before = d._digest(s)
        _,record = stage(q)
        self.assertAlmostEqual(record["after_s"],1.)
        np.testing.assert_allclose(record["state"]["pore.liquid_volume"][[0,2]]*1e15,[1,.5],rtol=1e-14)
        self.assertEqual(len(record["completed"]),1)
        self.assertEqual(len(record["pending"]),1)
        self.assertEqual(record["pending"][0]["owner_id"],12)
        self.assertEqual(d._digest(s),before)
        audit = record["conservation"]
        self.assertAlmostEqual(audit["actual_element_change_m3"]*1e15,.75)
        self.assertLessEqual(abs(audit["storage_residual_m3"]),audit["storage_bound_m3"])

    def test_partial_throat_precedes_target_body(self):
        pn,cap,s = case(full=[0],throat_partial={1:.3},attach=[(1,0,2,False)],active=[0])
        q = rates(analytical(pn,cap,s,[1,0,0,0,0,0]))
        timing,record = stage(q)
        self.assertAlmostEqual(timing["rows"][0]["current_stage_deficit_m3"]/1e-16,.7)
        self.assertEqual(record["state"]["throat.liquid_volume"][1],s["throat.liquid_capacity"][1])
        self.assertEqual(record["state"]["pore.liquid_volume"][2],0)
        self.assertEqual(record["pending"][0]["stage"],"filling_pore")
        self.assertFalse(record["state"]["throat.liquid_connected"][1])

    def test_body_after_supplied_target_establishes_same_owner_contact(self):
        pn,cap,s = case(full=[0],throat_full=[1],attach=[(1,0,2,False)],active=[0,2])
        args = rates(analytical(pn,cap,s,[1,0,1,0,0,0]))
        _,record=stage(args)
        self.assertEqual(record["state"]["pore.liquid_owner_id"][2],10)
        self.assertTrue(record["state"]["throat.liquid_connected"][1])
        self.assertEqual(record["state"]["physical_cluster_count"],1)

    def test_near_resolution_preserves_deficit_and_clock(self):
        pn,cap,s = case(partial={0:.5},active=[0])
        s["elapsed_time_s"] = 1.e20
        args = rates(analytical(pn,cap,s,[1,0,0,0,0,0]))
        original = d._digest(s)
        with self.assertRaisesRegex(GrowthBlocked,"below_elapsed_time_resolution") as error:
            stage(args)
        self.assertGreater(error.exception.evidence["limiting_rows"][0]["current_stage_deficit_m3"],0)
        self.assertEqual(d._digest(s),original)
        # A mathematically positive increment below local volume resolution
        # must also block when a different owner's event drives the interval.
        pn,cap,s = case(partial={0:.5,2:.5},active=[0,2])
        args = rates(analytical(pn,cap,s,[1,0,1e-40,0,0,0]))
        with self.assertRaisesRegex(GrowthBlocked,"unrepresentable_local_increment"):
            stage(args)

    def test_quiescence_negative_and_independent_contact_block(self):
        pn,cap,s = case(partial={0:.5},active=[0])
        for q,reason in ((0.,"no_positive_growth_event"),(-1e-25,"signed_rate_requires_retraction")):
            with self.assertRaisesRegex(GrowthBlocked,reason):
                stage(rates(analytical(pn,cap,s,[q,0,0,0,0,0])))
        pn,cap,s = case(full=[0],partial={2:.5},throat_partial={1:.9},attach=[(1,0,2,False)],active=[0,2])
        args = rates(analytical(pn,cap,s,[1,0,.1,0,0,0]))
        before = d._digest(s)
        with self.assertRaisesRegex(GrowthBlocked,"requires_step12d_contact"):
            stage(args)
        self.assertEqual(d._digest(s),before)

    def test_existing_claims_cannot_be_substituted_after_revision_change(self):
        pn,cap,s = case(full=[0],active=[0])
        args = rates(analytical(pn,cap,s,[1,0,0,0,0,0]))
        event = make_pending_event(pn,s,cap,outward(),event_id="old")
        events = reserve_pending_events(pn,s,cap,[event])["events"]
        events = [{**e,"initiated":bool(e["initiated"]),"revision":"stale"} for e in events]
        with self.assertRaisesRegex(ValueError,"Stale growth claim"):
            stage(args,events)


if __name__=="__main__":
    unittest.main()

