"""Explicit replay from an event boundary on both reference cases."""
import sys
import tempfile
import time
from unittest.mock import patch

from step12c_baseline import ROOT, DEST, REFERENCES, read, write, protection
sys.path.insert(0,str(ROOT))

import openpnm as op
import numpy as np

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_physical_liquid_state import STEP9A_TOL


def assert_identical(left, right, path="root"):
    if d._digest(left)==d._digest(right):
        return
    if isinstance(left,dict) and isinstance(right,dict) and left.keys()==right.keys():
        for key in left:
            assert_identical(left[key],right[key],path+"."+key)
    elif isinstance(left,list) and isinstance(right,list) and len(left)==len(right):
        for index,(a,b) in enumerate(zip(left,right)):
            assert_identical(a,b,f"{path}[{index}]")
    else:
        raise AssertionError(f"{path}: {str(left)[:160]} != {str(right)[:160]}")


def compare_recomputed(saved, fresh, inputs):
    a,b = (item["state"] for item in (saved,fresh))
    for key in ("pore.liquid_owner_id","throat.liquid_owner_id","throat.endpoint_contact",
                "pore.full","throat.full","throat.gas_accessible","pore.active_equilibrium_interface"):
        np.testing.assert_array_equal(a[key],b[key],err_msg=key)
    stats = {}
    for key in ("pore.liquid_volume","throat.liquid_volume"):
        np.testing.assert_allclose(a[key],b[key],rtol=1e-10,atol=0,err_msg=key)
        stats[key+"_max_abs_delta_m3"] = float(np.max(np.abs(a[key]-b[key])))
    for key in ("before_s","after_s","interval_s"):
        np.testing.assert_allclose(saved["transition"][key],fresh["transition"][key],rtol=1e-10,atol=0)
    for key in ("ledger",):
        x,y = (item["transition"][key] for item in (saved,fresh))
        cols = ("identity_kind","identity_id","owner_id","pore_id","throat_id","element","limiting")
        assert [tuple(row[k] for k in cols) for row in x]==[tuple(row[k] for k in cols) for row in y]
        q_saved,q_fresh = (np.array([row["q_mol_per_s"] for row in rows]) for rows in (x,y))
        q_atol = max(item["transition"]["timing"]["initial_vapor_balance"]["tolerance_mol_per_s"]
                     for item in (saved,fresh))
        np.testing.assert_allclose(q_saved,q_fresh,rtol=STEP9A_TOL.rate_relative,atol=q_atol)
        stats["assigned_rate_max_abs_delta_mol_per_s"] = float(np.max(np.abs(q_saved-q_fresh)))
    x,y = (item["rate"]["vapor"][mb.X] for item in (saved,fresh))
    np.testing.assert_allclose(x,y,rtol=0,atol=STEP9A_TOL.potential_absolute)
    stats["log_xb_max_abs_delta"] = float(np.max(np.abs(x-y)))
    fields = ("source_pore_id","candidate_throat_id","target_pore_id","owner_id","stage","status")
    for item in (saved,fresh):
        assert item["rate"]["fickian_solves"]==1
        assert d.next_operation(inputs,item)["status"]=="ready"
    assert [tuple(e[k] for k in fields) for e in saved["pending"]]==[
        tuple(e[k] for k in fields) for e in fresh["pending"]]
    stats["rate_fingerprint_identical"] = saved["rate"]["fingerprint"]==fresh["rate"]["fingerprint"]
    stats["elapsed_difference_s"] = b["elapsed_time_s"]-a["elapsed_time_s"]
    return stats


def main():
    before_groups = set(op.Workspace())
    results = {}
    for dim,folder in REFERENCES.items():
        path = folder / d.FOLDER / "event_0001.json"
        start = time.perf_counter()
        count = [0]
        original = op.algorithms.FickianDiffusion.run

        def counted(self,*args,**kwargs):
            count[0] += 1
            return original(self,*args,**kwargs)

        with patch.object(op.algorithms.FickianDiffusion,"run",counted), \
             patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
             patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError):
            with d.reference_session(folder) as (inputs,root):
                uninterrupted = d.continue_growth_once(inputs,root)
                assert uninterrupted["status"]=="accepted"
                memory = uninterrupted["checkpoint"]
                saved = d.load_checkpoint(path,inputs,root)
                recomputed = compare_recomputed(saved,memory,inputs)
                with tempfile.TemporaryDirectory(dir=DEST) as scratch:
                    scratch_path = d.save_checkpoint(DEST/scratch/"event.json",memory)
                    memory_reload = d.load_checkpoint(scratch_path,inputs,root)
                    assert_identical(memory,memory_reload)
                forward = d.continue_growth_once(inputs,memory_reload)
                resumed = d.continue_growth_once(inputs,saved)
                assert forward["status"]==resumed["status"]
                summary = {"status":resumed["status"],"checkpoint":str(path),"matches":True,
                           "same_state_save_reload_exact":True,"fresh_recomputation":recomputed,
                           "physical_replay_committed":False,"vapor_solves":count[0],"seconds":time.perf_counter()-start}
                if resumed["status"]=="accepted":
                    child = resumed["checkpoint"]
                    summary["scratch_continuation_comparison"] = compare_recomputed(child,forward["checkpoint"],inputs)
                    summary.update(next_elapsed_s=child["state"]["elapsed_time_s"],
                        next_liquid_m3=child["state"]["inventory_audit"]["total_liquid_volume_m3"],
                        next_state_revision=child["state"]["revision"],next_rate_fingerprint=child["rate"]["fingerprint"],
                        next_winners=[row for row in child["transition"]["ledger"] if row["limiting"]],
                        next_vapor_balance=child["rate"]["budget"]["vapor_balance"])
                else:
                    assert resumed["reason"]==forward["reason"]
                    summary.update(blocked_reason=resumed["reason"],evidence=resumed["evidence"])
        results[dim] = summary
        print(dim,summary["status"],summary.get("blocked_reason"),"scratch verification solves",count[0],flush=True)
    assert set(op.Workspace())==before_groups
    write(DEST/"replay.json",d._pack({"references":results,"protected":protection()}))
    return 0


if __name__=="__main__":
    sys.exit(main())

