"""Step 10e entry gate, kept separate from historical run artifacts."""
import subprocess
import sys
import openpnm as op
import numpy as np
import scipy

from step12c_baseline import ROOT,REFERENCES,read,sha,write,run_tests
from verify_step10d_entry import BASE_TESTS
from step10d_cases import interrupted_bridge,native_mixed
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import load_signed_checkpoint

DEST = ROOT/"tmp/step10e"
PATTERNS = [*BASE_TESTS,"test_step10d_approach_a.py","test_step10d_signed.py","test_step10d_interrupted.py"]


def reference_parent(folder, inputs, initial):
    first = d.load_checkpoint(folder/d.FOLDER/"event_0001.json",inputs,initial)
    prior = first
    for sequence in (2,3):
        path = folder/"step12d_level_a"/f"event_{sequence:04}.json"
        prior = d.load_checkpoint(path,inputs,initial,parent=prior)
    return path,prior


def main():
    original = read(ROOT/"tmp/step10d/final_acceptance.json")
    assert original["status"]=="PASS_WITH_EXPLICIT_TOPOLOGY_LIMITS"
    for stage in ("10abc","10d"):
        m=read(ROOT/f"tmp/step{stage}/reproducibility_manifest.json")["files"]
        if stage=="10abc":
            for key,listed in original["intentional_shared_source_updates"].items():
                if key in m:
                    assert m[key]==listed["before_sha256"]
                    m[key]=listed["after_sha256"]
        assert all(sha(ROOT/key)==value for key,value in m.items())
    historical=read(ROOT/"tmp/step12c/baseline.json")["files"]
    for key,listed in original["intentional_shared_source_updates"].items():
        if key in historical:
            assert historical[key]==listed["before_sha256"]
            historical[key]=listed["after_sha256"]
    historical.update(read(ROOT/"tmp/step10d/reproducibility_manifest.json")["files"])
    historical.update(m)
    historical["tmp/step10d/reproducibility_manifest.json"]=sha(ROOT/"tmp/step10d/reproducibility_manifest.json")
    assert all(sha(ROOT/key)==value for key,value in historical.items())
    refs={}
    for dim,folder in REFERENCES.items():
        with d.reference_session(folder) as (inputs,initial):
            path,child=reference_parent(folder,inputs,initial)
            expected=original["reference_provenance"][dim]
            assert sha(path)==expected["sha256"] and d._digest(child)==expected["digest"]
            refs[dim]={**expected,"resolved_case":str(folder),"resolved_checkpoint":str(path)}
    controls={}
    for case,(inputs,root) in (("mixed",native_mixed()),("interrupted_loop",interrupted_bridge(loop=True))):
        parent=root
        rows=[]
        for item in original["controlled_checkpoints"][case]:
            path=ROOT/item["checkpoint"]
            assert sha(path)==item["sha256"]
            parent=load_signed_checkpoint(path,inputs,root,parent=parent)
            rows.append({"checkpoint":str(path),"sha256":sha(path),"digest":d._digest(parent)})
        controls[case]=rows
        op.Workspace().close_project(inputs["network"].project)
    result=run_tests(PATTERNS)
    assert result["tests"]==result["passed"]==146
    write(DEST/"entry.json",{"root":str(ROOT),"head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "working_tree":subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True).splitlines(),
          "python":sys.executable,"openpnm":op.__version__,"numpy":np.__version__,"scipy":scipy.__version__,
          "references":refs,"controlled":controls,"baseline_tests":result,"protected_hashes":historical})
    print("Entry passed",len(historical),"historic hashes",flush=True)


if __name__=="__main__":
    main()

