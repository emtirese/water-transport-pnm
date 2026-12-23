"""Local checkpoint and protected-file evidence for Step 12c."""
from pathlib import Path
import subprocess
import sys
import unittest

from step12ab_baseline import ROOT, BASE, read, write, sha
from run_step12ab_checks import PATTERNS

sys.path.insert(0,str(ROOT))
import numpy as np
import openpnm as op
import scipy

from openpnm_project.diagnostics.reduced_step12ab import load_first_reference_event

DEST = ROOT/"tmp/step12c"
REFERENCES = {"3d":BASE,"2d":BASE/"diagnostics_2d/reference"}


def protection():
    baseline = read(DEST/"baseline.json")
    changed = [p for p,d in baseline["files"].items() if sha(ROOT/p)!=d]
    if changed:
        raise ValueError(f"Unexpected protected changes: {changed}")
    return len(baseline["files"])


def run_tests(patterns):
    suite = unittest.TestSuite()
    for pattern in patterns:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=pattern))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return {"tests":result.testsRun,"passed":result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
            "failures":[str(t) for t,_ in result.failures],"errors":[str(t) for t,_ in result.errors],
            "skips":len(result.skipped),"exit_code":0 if result.wasSuccessful() else 1}


def main():
    out = DEST/"baseline.json"
    if out.exists():
        raise ValueError("Preserve the original Step 12c baseline")
    manifest = ROOT/"tmp/step12c_pre/reproducibility_manifest.json"
    paths = set(read(manifest)["entries"]) | {manifest.relative_to(ROOT).as_posix()}
    paths.update(subprocess.check_output(["git","ls-files"],cwd=ROOT,text=True).splitlines())
    # Repo-relative inputs explicitly exclude newly generated Step 12c data.
    hashes = {p:sha(ROOT/p) for p in sorted(paths)}
    parents = {}
    for dim,folder in REFERENCES.items():
        try:
            a = load_first_reference_event(folder)
            s = a["summary"]
            parents[dim] = {"status":"validated","case":str(folder),"summary":s,
                "time_s":a["state"]["elapsed_time_s"],"liquid_m3":a["ledger"]["actual_m3"],
                "pending_events":len(a["events"]),"owners":a["state"]["physical_cluster_count"],
                "wet_throats":int(np.count_nonzero(a["state"]["throat.liquid_volume"])),
                "rate_fingerprint":a["refresh"]["fingerprint"],
                "config_snapshot_sha256":sha(folder/"config_snapshot.json"),
                "first_event_summary_sha256":sha(folder/"step12ab_first_event/reduced_step12ab_summary.json")}
        except (ValueError,AssertionError,KeyError,OSError) as exc:
            parents[dim] = {"status":"blocked","case":str(folder),"error":str(exc)}
    tests = run_tests(PATTERNS)
    write(out,{"root":str(ROOT),"head":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
               "python":sys.executable,"openpnm":op.__version__,"numpy":np.__version__,"scipy":scipy.__version__,
               "parents":parents,"baseline_tests":tests,"files":hashes})
    print(tests,{k:v["status"] for k,v in parents.items()},"protected",protection())
    return tests["exit_code"] or int(any(v["status"]!="validated" for v in parents.values()))


if __name__=="__main__":
    sys.exit(main())

