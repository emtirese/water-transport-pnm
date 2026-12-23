"""Step 10e bounded restart, stop and geometry diagnostics."""
from pathlib import Path
import tempfile

from step10d_cases import native_mixed
from test_step10a_retraction import Cases
from step12c_baseline import REFERENCES,read
from step10e_entry import reference_parent
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10e import Continuation,Limits,summarize_state


class BoundedContinuation(Cases):
    def open(self,work):
        inputs,root=native_mixed(growth=.2,withdrawal=.1)
        directory=Path(work)
        origin=d.save_checkpoint(directory/"parent.json",root)
        return inputs,root,origin,directory/"step10e"

    def test_two_events_across_restart_and_configured_limit(self):
        with tempfile.TemporaryDirectory() as work:
            inputs,root,origin,folder=self.open(work)
            first=Continuation(inputs,root,origin,root,folder)
            self.assertEqual(first.advance(Limits(1,30.)),"configured_event_limit")
            saved=first.current_path.read_bytes()
            resumed=Continuation(inputs,root,origin,root,folder)
            self.assertEqual(d._digest(resumed.current),d._digest(first.current))
            self.assertEqual(resumed.advance(Limits(2,30.)),"configured_event_limit")
            self.assertEqual(len(resumed.history),2)
            self.assertEqual(resumed.current["sequence"],2)
            self.assertEqual(resumed.history[0]["signs"]["negative"],0)
            self.assertEqual(first.current_path.read_bytes(),saved)
            self.assertIsNone(resumed.config["drainage"]["gas_over_liquid_pressure_pa"])

    def test_atomic_block_and_pseudo_time_no_commit(self):
        with tempfile.TemporaryDirectory() as work:
            inputs,root,origin,folder=self.open(work)
            runner=Continuation(inputs,root,origin,root,folder)
            expected=origin.read_bytes()
            self.assertEqual(runner.advance(Limits(2,30.,0.)),"configured_pseudo_time_limit")
            def refuse(inputs,parent,*,drainage):
                return {"status":"blocked","reason":"controlled_stop","parent_digest":d._digest(parent)}
            self.assertEqual(runner.advance(Limits(2,30.),run_event=refuse),"controlled_stop")
            self.assertEqual(origin.read_bytes(),expected)
            self.assertFalse(list(folder.glob("event_*.json")))
            self.assertEqual(read(folder/"attempts/attempt_0002.json")["status"],"blocked")

    def test_real_archived_2d_gap_diagnostic(self):
        folder=REFERENCES["2d"]
        with d.reference_session(folder) as (inputs,root):
            _,parent=reference_parent(folder,inputs,root)
            record=summarize_state(inputs,parent)
            gap=next(g for g in record["full_full_gas_gaps"] if g["throat"]==851)
            self.assertEqual(len(set(gap["owners"])),2)
            self.assertGreater(gap["remaining_m3"],0.)
            self.assertFalse(gap["gas_accessible"])
            self.assertEqual(sum(gap["endpoint_contact"]),1)

