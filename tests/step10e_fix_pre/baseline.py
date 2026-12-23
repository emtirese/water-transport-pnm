"""Audit historical files and run the unchanged acceptance scope."""
import subprocess
import sys
import openpnm as op
import numpy as np
import scipy

from step12c_baseline import ROOT,read,sha,write,run_tests
from step10e_entry import PATTERNS

DEST = ROOT/"tmp/step10e_fix_pre"

def verify(protected):
    changed=[name for name,expected in protected.items() if sha(ROOT/name)!=expected]
    if changed:
        raise ValueError(f"Protected artifacts differ: {changed}")

if __name__=="__main__":
    acceptance=read(ROOT/"tmp/step10e/final_acceptance.json")
    assert acceptance["status"]=="BLOCKED"
    pre=read(ROOT/"tmp/step10e/entry.json")["protected_hashes"]
    old=read(ROOT/"tmp/step10d/entry.json")["hashes"]
    updates=read(ROOT/"tmp/step10d/final_acceptance.json")["intentional_shared_source_updates"]
    scoped={**{name:updates.get(name,{}).get("after_sha256",value) for name,value in old.items()},**pre}
    manifest=ROOT/"tmp/step10e/reproducibility_manifest.json"
    scoped.update(read(manifest)["files"])
    scoped[manifest.relative_to(ROOT).as_posix()]=sha(manifest)
    verify(scoped)
    result=run_tests([*PATTERNS,"test_step10e_continuation.py"])
    assert result["tests"]==result["passed"]==149
    write(DEST/"baseline.json",{"root":str(ROOT),"head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
           "status":subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True).splitlines(),
           "python":sys.executable,"openpnm":op.__version__,"numpy":np.__version__,"scipy":scipy.__version__,
           "baseline_tests":result,"protected_hashes":scoped})
    print("Validated baseline",len(scoped),flush=True)

