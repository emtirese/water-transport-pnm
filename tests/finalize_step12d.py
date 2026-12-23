"""Audit native checkpoint readback and seal local Step 12d evidence."""
import shutil
import subprocess
import sys
from unittest.mock import patch

from step12c_baseline import ROOT, REFERENCES, protection, read, sha, write
sys.path.insert(0,str(ROOT))

import numpy as np
import openpnm as op
import scipy

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step12d import FOLDER


DEST = ROOT/"tmp/step12d"
SOURCE = ["openpnm_project/diagnostics/reduced_step12c.py",
          "openpnm_project/steps/reduced_growth_continuation.py",
          "openpnm_project/diagnostics/reduced_step12d.py",
          "openpnm_project/steps/reduced_capillary_competition.py"]
TESTS = ["tests/test_step12d_competition.py","tests/run_step12d_checks.py",
         "tests/verify_step12d_references.py","tests/verify_step12d_outputs.py","tests/finalize_step12d.py"]
REPORT = "docs/STEP12D_IMPLEMENTATION_REPORT.md"


def main():
    checks = read(DEST/"tests.json")
    assert checks["tests"]==checks["passed"]==122 and checks["exit_code"]==0
    preserved = protection()
    assert checks["protected_upstream_files"]==preserved
    prev_manifest = read(ROOT/"tmp/step12c/reproducibility_manifest.json")["files"]
    changes = {rel:{"previous_sha256":prior,"current_sha256":sha(ROOT/rel)}
               for rel,prior in prev_manifest.items() if sha(ROOT/rel)!=prior}
    replay = "tmp/step12c/replay.json"
    assert changes.keys() <= set(SOURCE[:2]+[replay])
    replay_copy = DEST/"entry_step12c_replay.json"
    shutil.copyfile(ROOT/replay,replay_copy)
    assert all(r["matches"] and r["status"]=="accepted" for r in read(replay_copy)["references"].values())
    output_hashes = read(DEST/"outputs.json")
    assert all(sha(ROOT/name)==digest for name,digest in output_hashes.items())
    fixture = read(DEST/"controlled_fixture.json")
    assert fixture["owner_remap"]=={"10":10,"12":10} and len(fixture["claims"])==len(fixture["contacts"])==1
    refs = {}
    files = set(SOURCE+TESTS+[REPORT]) | set(output_hashes)
    with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError):
        for dim,folder in REFERENCES.items():
            summary = read(DEST/f"{dim}_reference.json")
            origin = summary["archived_parent"]
            parent_path = folder/d.FOLDER/"event_0001.json"
            assert sha(parent_path)==origin["sha256"]
            with d.reference_session(folder) as (inputs,root):
                parent = d.load_checkpoint(parent_path,inputs,root)
                assert d._digest(parent)==origin["digest"]
                events = []
                for item in summary["events"]:
                    path = ROOT/item["path"]
                    assert sha(path)==item["sha256"]
                    child = d.load_checkpoint(path,inputs,root,parent=parent)
                    assert child["sequence"]==parent["sequence"]+1
                    storage = item["conservation"]
                    assert abs(storage["storage_residual_m3"])<=storage["storage_bound_m3"]
                    for key in ("eq18_residual_mol_per_s","vapor_residual_mol_per_s"):
                        assert abs(item["balance"][key])<=item["balance"]["tolerance_mol_per_s"]
                    assert item["native_calls"]==item["replay_calls"]==2
                    assert not item["claim_decisions"] and not item["contacts"]
                    if dim=="2d":
                        gap = next(g for g in item["gaps"] if g["throat"]==851)
                        assert gap["owners"]==[281,301] and gap["pore_components"][0]!=gap["pore_components"][1]
                        assert not gap["gas_accessible"] and not gap["connected"] and gap["remaining_m3"]>0
                    events.append({k:item[k] for k in ("path","sha256","winners","elapsed_s","dt_s","inventory_m3","replay")})
                    files.add(item["path"])
                    parent = child
            assert len(events)==2 and summary["stop"]=="configured_verification_event_limit"
            assert summary["heat_calls"]==summary["ip_calls"]==0
            refs[dim] = {"origin":origin,"events":events,"stop":summary["stop"],"native_vapor_calls":summary["native_vapor_calls"],
                         "trace":f"tmp/step12d/{dim}_reference.json"}
    diff = subprocess.run(["git","diff","--check"],cwd=ROOT,text=True,capture_output=True)
    (DEST/"git_diff_check.log").write_text(diff.stdout+diff.stderr+f"exit_code={diff.returncode}\n",encoding="utf-8")
    diff.check_returncode()
    write(DEST/"final_acceptance.json",{"status":"PASS","root":str(ROOT),
        "baseline_head":"f67b1be625469877af980af976b0cb6d75bc93dc","baseline_status":"clean",
        "python":sys.executable,"openpnm":op.__version__,"numpy":np.__version__,"scipy":scipy.__version__,
        "tests":checks,"references":refs,"protected_upstream_files":preserved,"step12c_manifest_differences":changes,
        "controlled_fixture":"tmp/step12d/controlled_fixture.json","git_diff_check_exit_code":diff.returncode,
        "extent":"bounded positive growth, exclusive claims and continuous-contact ownership under Level A",
        "closure_limit":"No exclusive storage for a positive owner, unsupported Level A refresh, or negative owner rate blocks commit.",
        "report":REPORT})
    files.update(p.relative_to(ROOT).as_posix() for p in DEST.iterdir() if p.is_file() and p.name not in
                 ("reproducibility_manifest.json","finalize.log"))
    write(DEST/"reproducibility_manifest.json",{"files":{rel:sha(ROOT/rel) for rel in sorted(files)}})
    print("PASS",checks["passed"],"tests;",preserved,"protected files;",len(files),"hashed artifacts")


if __name__=="__main__":
    main()

