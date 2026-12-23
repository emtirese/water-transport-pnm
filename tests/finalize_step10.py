"""Seal three Step 10 gates after checking results and prior artifacts."""
import re
import subprocess
import sys

from step12c_baseline import ROOT, protection,read,sha,write
from verify_step10_entry import DEST
sys.path.insert(0,str(ROOT))

import numpy as np
import openpnm as op
import scipy

from verify_step10_deliverables import OUT


REPORT = "docs/STEP10ABC_IMPLEMENTATION_REPORT.md"
SOURCE = ["openpnm_project/steps/reduced_retraction.py","openpnm_project/diagnostics/reduced_step10.py"]
SCRIPTS = ["verify_step10_entry","step10_cases","test_step10a_retraction","test_step10b_retraction",
           "test_step10c_retraction","run_step10_regressions","verify_step10_deliverables","finalize_step10"]


def main():
    entry,tests,control,growth = (read(DEST/f"{name}.json") for name in
                                     ("entry","regressions","controlled","growth_replay"))
    assert tests["tests"]==tests["passed"]==135 and tests["exit_code"]==0
    assert all(sha(ROOT/name)==expected for name,expected in entry["protected"].items())
    assert all(not data["meaningful_negative"] for data in entry["reference"].values())
    protected = protection()
    assert protected==2387
    gate_stats = {}
    for step,focused,final in (("10a",4,4),("10b",4,4),("10c",4,5)):
        transcript = (DEST/f"gate_{step}.log").read_text(encoding="utf-8-sig")
        count = re.search(r"Ran (\d+) tests",transcript)
        assert count and int(count[1])==focused and "\nOK" in transcript
        gate_stats[step]={"status":"PASS","focused_tests":focused,"focused_exit_code":0,
                          "final_scoped_fixture_count":final,"log":f"tmp/step10abc/gate_{step}.log"}
        write(DEST/f"gate_{step}.json",gate_stats[step])
    ledger = read(OUT/"prescribed_fixture_ledgers.json")
    for record in [*ledger.values(),control["bridge"],control["loop"]]:
        c = record["conservation"]
        assert abs(c["storage_residual_m3"])<=c["storage_bound_m3"] and c["actual_signed_storage_m3"]<0
    assert control["bridge"]["lineage"][0]["status"]=="split"
    assert control["loop"]["lineage"][0]["status"]=="retained"
    for name in ("bridge","loop"):
        record = control[name]
        assert sha(ROOT/record["checkpoint"])==record["sha256"]
        assert sha(ROOT/record["parent"])==record["parent_sha256"]
        balance = record["post_vapor_balance"]
        assert abs(balance["eq18_residual_mol_per_s"])<=balance["tolerance_mol_per_s"]
        assert record["vapor_solves"]==2
    assert sha(ROOT/control["figure"]["path"])==control["figure"]["sha256"]
    assert {k:v["sha256"] for k,v in entry["reference"].items()}=={k:v["sha256"] for k,v in growth.items()}
    check = subprocess.run(["git","diff","--check"],cwd=ROOT,text=True,capture_output=True)
    (DEST/"git_diff_check.log").write_text(check.stdout+check.stderr+f"exit_code={check.returncode}\n",encoding="utf-8")
    check.check_returncode()
    write(DEST/"final_acceptance.json",{"status":"PASS","root":str(ROOT),"route":"Track A, Route A, prescribed T, Level A",
           "python":sys.executable,"openpnm":op.__version__,"numpy":np.__version__,"scipy":scipy.__version__,
           "head":"f67b1be625469877af980af976b0cb6d75bc93dc","gates":gate_stats,"tests":tests,
           "protected_earlier_files":protected,"protected_step12d_manifest_files":len(entry["protected"]),
           "reference_provenance":entry["reference"],"growth_replay":growth,"controlled":control,
           "explicit_scope_limits":["requires explicit receding pressure and angle","no production mouth inference",
                    "no mixed-sign event","no ambiguous/orphan Level A exchange","no partial full-throat recession"],
           "git_diff_check_exit_code":check.returncode,"report":REPORT})
    files = [ROOT/p for p in [*SOURCE,REPORT,*(f"tests/{s}.py" for s in SCRIPTS),control["figure"]["path"]]]
    files += [p for p in OUT.rglob("*.json")]
    files += [p for p in DEST.iterdir() if p.is_file() and p.name not in
              ("reproducibility_manifest.json","finalize.log")]
    write(DEST/"reproducibility_manifest.json",{"files":{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}})
    print("PASS 10a, 10b, 10c;",tests["passed"],"tests;",protected,"upstream +",len(entry["protected"]),
          "Step 12d manifest files checked")


if __name__=="__main__":
    main()

