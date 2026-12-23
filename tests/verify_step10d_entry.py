"""Validate archived growth and retraction, then run the accepted scope in a new namespace."""
import subprocess
import sys

from step12c_baseline import ROOT,PATTERNS,read,sha,write,run_tests
from verify_step10_entry import audit

from openpnm_project.diagnostics.reduced_step10 import load_retraction_checkpoint
from openpnm_project.diagnostics.reduced_step12c import _digest
from step10_cases import native

DEST = ROOT/"tmp/step10d"
BASE_TESTS = [*PATTERNS,"test_step12c_pre.py","test_step12c_growth.py","test_step12c_restart.py",
              "test_step12d_competition.py","test_step10a_retraction.py","test_step10b_retraction.py",
              "test_step10c_retraction.py"]


if __name__=="__main__":
    growth = audit()
    manifest = read(ROOT/"tmp/step10abc/reproducibility_manifest.json")["files"]
    assert all(sha(ROOT/name)==digest for name,digest in manifest.items())
    acceptance = read(ROOT/"tmp/step10abc/final_acceptance.json")
    assert acceptance["status"]=="PASS" and acceptance["tests"]["passed"]==135
    controls = {}
    for name in ("bridge","loop"):
        inputs,root,_ = native(loop=name=="loop")
        record = acceptance["controlled"][name]
        path = ROOT/record["checkpoint"]
        assert sha(path)==record["sha256"]
        child = load_retraction_checkpoint(path,inputs,root)
        controls[name] = {"path":str(path),"sha256":sha(path),"digest":_digest(child),
                          "elapsed_s":child["state"]["elapsed_time_s"]}
    tests = run_tests(BASE_TESTS)
    assert tests["tests"]==tests["passed"]==135
    write(DEST/"entry.json",{"growth":growth["reference"],"retraction":controls,"baseline_tests":tests,
        "head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "status":subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True).splitlines(),
        "hashes":{**growth["protected"],**manifest}})

