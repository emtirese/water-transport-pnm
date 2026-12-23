"""Step 10d Gate 3. Directional onset, interrupted retreat and rollback."""
from dataclasses import replace
from pathlib import Path
import tempfile

import numpy as np

from step10d_cases import interrupted_bridge
from test_step10a_retraction import Cases
from test_step10d_approach_a import APPROACH_A
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once,load_signed_checkpoint


DIRECTIONAL = replace(APPROACH_A,open_throat_mouths=((2,2),))


class Interrupted(Cases):
    def test_loop_opens_contact_replans_and_reloads_mid_throat(self):
        inputs,root=interrupted_bridge(loop=True)
        result=continue_signed_once(inputs,root,drainage=DIRECTIONAL)
        self.assertEqual(result["status"],"accepted",str(result.get("evidence")))
        child=result["checkpoint"]
        t=child["transition"]
        self.assertIsNone(t["drainage"]["gas_over_liquid_pressure_pa"])
        self.assertEqual(t["onset"]["inventory_change_m3"],0.)
        self.assertEqual(t["onset"]["lost_contacts"],[{"throat":2,"pore":2}])
        self.assertEqual(t["onset"]["interrupted"][0]["gas_path_pores"],[0,2])
        self.assertNotEqual(t["onset"]["pre_onset_rate_fingerprint"],t["onset"]["post_onset_rate_fingerprint"])
        self.assertEqual(t["onset"]["refresh_fickian_solves"],1)
        self.assertEqual(t["onset"]["lineage"][0]["status"],"retained")
        row=next(r for r in t["ledger"] if r["direction"]=="retraction")
        self.assertEqual((row["index"],row["gas_pore"]),(2,2))
        self.assertEqual(row["before_m3"],1e-16)
        self.assertFalse(row["limiting"])
        self.assertTrue(0<row["after_m3"]<1e-16)
        np.testing.assert_array_equal(child["state"]["throat.endpoint_contact"][2],[True,False])
        self.assertTrue(child["state"]["pore.full"][5])
        self.assertEqual(child["state"]["physical_cluster_count"],2)
        with tempfile.TemporaryDirectory() as work:
            path=d.save_checkpoint(Path(work)/"signed.json",child)
            restored=load_signed_checkpoint(path,inputs,root)
            self.assertEqual(d._digest(restored),d._digest(child))
            next_event=continue_signed_once(inputs,restored,drainage=DIRECTIONAL)
            uninterrupted=continue_signed_once(inputs,child,drainage=DIRECTIONAL)
            self.assertEqual(d._digest(next_event),d._digest(uninterrupted))
        self.assertEqual(next_event["status"],"accepted",str(next_event.get("evidence")))
        emptied=next_event["checkpoint"]
        self.assertEqual(emptied["state"]["throat.liquid_volume"][2],0.)
        self.assertEqual(emptied["transition"]["lost_contacts"],[{"throat":2,"pore":1}])
        row2=next(r for r in emptied["transition"]["ledger"] if r["direction"]=="retraction")
        self.assertEqual(row2["before_m3"],row["after_m3"])
        self.assertTrue(row2["limiting"])

    def test_bridge_with_ambiguous_level_a_node_is_rejected_atomically(self):
        inputs,root=interrupted_bridge(loop=False)
        before=d._digest(root)
        trial=continue_signed_once(inputs,root,drainage=DIRECTIONAL)
        self.assertEqual(trial["status"],"blocked")
        self.assertEqual(trial["reason"],"level_a_refresh_unsupported")
        self.assertIn("ambiguous",trial["evidence"]["message"])
        self.assertEqual(trial["evidence"]["ambiguous_interfaces"],
                         [{"pore":2,"owners":[10,21],"reason":"ambiguous_shared_nodal_interface"}])
        self.assertEqual(trial["interrupted_candidates"][0]["index"],2)
        self.assertGreater(trial["interrupted_candidates"][0]["requested_withdrawal_m3"],0.)
        self.assertEqual(trial["scratch_onset"]["lineage"][0]["status"],"split")
        self.assertEqual(d._digest(root),before)
        self.assertEqual(trial["parent_digest"],before)
        self.assertEqual(d._digest(trial),d._digest(continue_signed_once(inputs,root,drainage=DIRECTIONAL)))

    def test_ambiguous_declared_mouths_block_before_contact_change(self):
        inputs,root=interrupted_bridge(loop=True)
        bad=replace(DIRECTIONAL,open_throat_mouths=((2,1),(2,2)))
        result=continue_signed_once(inputs,root,drainage=bad)
        self.assertEqual(result["reason"],"ambiguous_or_unsupported_directional_recession_onset")
        self.assertIsNone(result["scratch_onset"])
        self.assertEqual(result["parent_digest"],d._digest(root))

