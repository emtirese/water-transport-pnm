"""Seal local Step 10d evidence and validate historical artifact hashes."""
import re
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import openpnm as op
import scipy

from step12c_baseline import ROOT,read,sha,write
from verify_step10d_entry import DEST
from verify_step10d_deliverables import OUT
from step10d_cases import interrupted_bridge,native_mixed
from openpnm_project.diagnostics.reduced_step10d import load_signed_checkpoint


REPORT = "docs/STEP10D_IMPLEMENTATION_REPORT.md"
SHARED = {f"openpnm_project/steps/{name}.py" for name in
          ("reduced_event_timing","reduced_growth_continuation","reduced_retraction")}


def main():
    entry,tests,control,growth = (read(DEST/f"{name}.json") for name in
                                 ("entry","regressions","controlled","growth_replay"))
    assert tests["tests"]==tests["passed"]==146 and tests["exit_code"]==0
    assert {k:v["sha256"] for k,v in entry["growth"].items()}=={k:v["sha256"] for k,v in growth.items()}
    protected = {**read(ROOT/"tmp/step12c/baseline.json")["files"],**entry["hashes"]}
    changes = {rel:{"before_sha256":old,"after_sha256":sha(ROOT/rel)}
               for rel,old in protected.items() if old!=sha(ROOT/rel)}
    assert set(changes)==SHARED
    records = {}
    for number,initial,final in ((1,3,3),(2,4,5),(3,3,3)):
        raw=(DEST/f"gate{number}.log").read_text(encoding="utf-8-sig")
        count=re.search(r"Ran (\d+) tests",raw)
        assert count and int(count[1])==initial and "\nOK" in raw
        records[str(number)]={"status":"PASS","focused_tests":initial,"focused_exit_code":0,
                              "final_fixture_count":final}
        write(DEST/f"gate{number}.json",records[str(number)])
    a=read(OUT/"approach_a_candidate_and_pressure_control.json")
    assert a["capillary_priority"]["displacement_pressure_pa"] is None
    assert a["separate_pressure_control"]["displacement_pressure_pa"]==20000.
    paths = {}
    with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError):
        for name,(inputs,root) in (("mixed",native_mixed()),("interrupted_loop",interrupted_bridge(loop=True))):
            bundle=control[name]
            previous = root
            assert sha(ROOT/bundle["parent"])==bundle["parent_sha256"]
            paths[name]=[]
            for event in bundle["events"]:
                path=ROOT/event["checkpoint"]
                assert sha(path)==event["sha256"]
                child=load_signed_checkpoint(path,inputs,root,parent=previous)
                trace=child["transition"]
                v=child["rate"]["budget"]["vapor_balance"]
                c=trace["signed_conservation"]
                assert abs(v["eq18_residual_mol_per_s"])<=v["tolerance_mol_per_s"]
                assert abs(c["storage_residual_m3"])<=c["storage_bound_m3"]
                assert trace["drainage"]["gas_over_liquid_pressure_pa"] is None
                assert len(trace["ledger"])>=2
                paths[name].append({"checkpoint":event["checkpoint"],"sha256":event["sha256"],
                                  "after_s":trace["after_s"],"conservation":c})
                previous=child
            op.Workspace().close_project(inputs["network"].project)
    bridge=control["blocked_bridge"]
    assert sha(ROOT/bridge["parent"])==bridge["parent_sha256"]
    assert bridge["retry_equivalent"] and bridge["blocked"]["committed_time_s"]==0
    assert bridge["blocked"]["evidence"]["ambiguous_interfaces"][0]["pore"]==2
    table = OUT/"interrupted_event_table.csv"
    assert len(table.read_text(encoding="utf-8").splitlines())==5
    diff = subprocess.run(["git","diff","--check"],cwd=ROOT,text=True,capture_output=True)
    (DEST/"git_diff_check.log").write_text(diff.stdout+diff.stderr+f"exit_code={diff.returncode}\n",encoding="utf-8")
    diff.check_returncode()
    write(DEST/"final_acceptance.json",{"status":"PASS_WITH_EXPLICIT_TOPOLOGY_LIMITS","root":str(ROOT),
          "route":"Track A, Route A, prescribed T, Level A","python":sys.executable,"openpnm":op.__version__,
          "numpy":np.__version__,"scipy":scipy.__version__,"baseline_head":entry["head"],"baseline_status":entry["status"],
          "baseline_tests":entry["baseline_tests"],"gates":records,"tests":tests,"protected_prior_files":len(protected)-len(changes),
          "intentional_shared_source_updates":changes,"reference_provenance":entry["growth"],"growth_replay":growth,
          "controlled_checkpoints":paths,"blocked_bridge":bridge["blocked"]["evidence"],
          "event_table":table.relative_to(ROOT).as_posix(),"git_diff_check_exit_code":diff.returncode,"report":REPORT})
    files = [ROOT/REPORT,*[ROOT/name for name in SHARED],*OUT.rglob("*"),
             *(ROOT/"tests").glob("*step10d*.py"),
             ROOT/"openpnm_project/diagnostics/reduced_step10d.py",
             ROOT/"openpnm_project/steps/reduced_bidirectional_events.py"]
    files += [p for p in DEST.iterdir() if p.name not in ("reproducibility_manifest.json","finalize.log")]
    write(DEST/"reproducibility_manifest.json",{"files":{p.relative_to(ROOT).as_posix():sha(p)
                                                      for p in sorted(set(files)) if p.is_file()}})
    print("PASS, 3 gates;",tests["passed"],"tests;",len(protected)-len(changes),"prior files unchanged;",
          len(changes),"shared source updates")


if __name__=="__main__":
    main()

