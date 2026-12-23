"""Step 10d Gate 2. Simultaneous signed allocation and native checkpoint replay."""
from pathlib import Path
import tempfile

import numpy as np

from step10d_cases import mixed_prescribed,native_mixed,root_inputs
from step10_cases import model
from test_step10a_retraction import Cases
from test_step10d_approach_a import APPROACH_A
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once,load_signed_checkpoint
from openpnm_project.steps.reduced_bidirectional_events import plan_signed_interval,stage_signed_interval
from openpnm_project.steps.reduced_retraction import Drainage
from openpnm_project.steps.reduced_growth_continuation import GrowthBlocked


def stage(growth,shrink,elapsed=0.):
    pn,cap,state,rates = mixed_prescribed(growth,shrink,elapsed=elapsed)
    plan = plan_signed_interval(pn,state,cap,[],rates,APPROACH_A,rates["vapor"][d.mb.G])
    return stage_signed_interval(pn,state,cap,[],plan)


class Signed(Cases):
    def test_growth_first_and_retraction_first(self):
        for growth,shrink,expected,limit in ((.75,.75,[1.,.50],"growth"),(.25,.25,[.50,0.],"retraction")):
            trial=stage(growth,shrink)
            self.assertAlmostEqual(trial["trace"]["interval_s"],1.)
            np.testing.assert_allclose(trial["state"]["pore.liquid_volume"][1:]*1e15,expected)
            self.assertEqual([r["direction"] for r in trial["trace"]["ledger"] if r["limiting"]],[limit])
            self.assertAlmostEqual(trial["trace"]["signed_conservation"]["growth_requested_m3"]*1e15,.25)

    def test_exact_tie_both_limits(self):
        trial=stage(.5,.5)
        self.assertAlmostEqual(trial["trace"]["interval_s"],2.)
        self.assertEqual([r["direction"] for r in trial["trace"]["ledger"] if r["limiting"]],["growth","retraction"])
        self.assertEqual([trial["state"]["pore.liquid_volume"][i] for i in (1,2)],[1e-15,0.])
        self.assertEqual(trial["trace"]["signed_conservation"]["net_stored_m3"],0.)

    def test_subresolution_signed_interval_is_blocked(self):
        elapsed = float(2**52)
        resolved = stage(.75,.75,elapsed=elapsed)
        self.assertEqual(resolved["trace"]["after_s"]-elapsed,1.)
        self.assertAlmostEqual(resolved["trace"]["interval_s"],1.)
        with self.assertRaisesRegex(GrowthBlocked,"below_elapsed_time_resolution"):
            stage(.5,.5,elapsed=1e20)

    def test_growth_contact_into_withdrawing_owner_rejects_candidate(self):
        pn,cap,state,ch=model([[0,1],[0,2],[1,2]],pressures=[9000,9000,1000],
                              full=[1],partial={2:.8},active=[1,2])
        inputs,root=root_inputs(pn,cap,state,ch,[-.17,-.1,-.2],"opposing_contact")
        original=d._digest(root)
        captured=continue_signed_once(inputs,root,drainage=APPROACH_A)
        self.assertEqual(captured["status"],"blocked")
        self.assertEqual(captured["reason"],"cross_sign_contact_requires_same_time_arbitration")
        self.assertEqual(captured["evidence"]["contacts"][0]["owners"],[11,12])
        self.assertEqual(d._digest(root),original)

    def test_native_mixed_refresh_reload_and_repeat(self):
        inputs,root=native_mixed()
        original=d._digest(root)
        result=continue_signed_once(inputs,root,drainage=APPROACH_A)
        self.assertEqual(result["status"],"accepted",str(result.get("evidence")))
        child=result["checkpoint"]
        self.assertEqual(d._digest(root),original)
        t=child["transition"]
        self.assertEqual([r["direction"] for r in t["ledger"]],["growth","retraction"])
        self.assertIsNone(t["drainage"]["gas_over_liquid_pressure_pa"])
        self.assertEqual(child["state"]["pore.liquid_volume"][1],1e-15)
        self.assertAlmostEqual(child["state"]["pore.liquid_volume"][2]*1e15,.5)
        self.assertEqual(t["parent_fickian_solves"]+t["child_fickian_solves"],2)
        with tempfile.TemporaryDirectory() as work:
            path=d.save_checkpoint(Path(work)/"event.json",child)
            again=load_signed_checkpoint(path,inputs,root)
            self.assertEqual(d._digest(child),d._digest(again))
            from_memory=continue_signed_once(inputs,child,drainage=APPROACH_A)
            reloaded=continue_signed_once(inputs,again,drainage=APPROACH_A)
            self.assertEqual(d._digest(from_memory),d._digest(reloaded))
        retry=continue_signed_once(inputs,root,drainage=Drainage(mode="capillary_priority"))
        self.assertEqual(retry["reason"],"negative_owner_has_no_admissible_retreat")
        self.assertEqual(retry["parent_digest"],original)

