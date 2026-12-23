"""A0-R1a entry, independent final regression and protection checks."""
import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import openpnm as op
import scipy

from step10e_entry import PATTERNS
from step12c_baseline import ROOT,read,sha,write,run_tests
from openpnm_project.diagnostics.reduced_step12c import _unpack

OLD = ROOT/"tmp/a0_r1_0"
SOURCE = ROOT/"outputs/structured_main/manual_reference_case/diagnostics/a0_r1_0"
PAPER = Path(os.environ.get("A0_R1A_PAPER", ROOT/"external"/"aghighi_gostick_2017.pdf"))
RUN = os.environ.get("A0_R1A_RUN","local_01")
WORK = ROOT/"tmp/a0_r1a"/RUN
OUT = SOURCE.parent/"a0_r1a"/RUN


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).splitlines()


def verify_hashes(expected):
    changed = [name for name,value in expected.items() if sha(ROOT/name)!=value]
    if changed:
        raise RuntimeError(f"Unexplained changed files: {changed}")


def baseline():
    a = read(OLD/"final_acceptance.json")
    assert a["diagnostic_status"]=="PARTIAL" and a["A0-R"]=="NOT_RUN"
    assert a["checks"]=={"PASS":191,"FAIL":0,"UNSUPPORTED":3,"BLOCKED":0}
    assert a["baseline"]["passed"]==a["final"]["passed"]==149
    verify_hashes(a["artifacts"])
    matrix = read(SOURCE/"comparison_matrix.json")
    assert a["matrix"]==matrix and len(matrix)==12
    with (SOURCE/"comparisons.csv").open(newline="",encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))
    for row in matrix:
        j = read(SOURCE/f'{row["case"]}.json')
        assert j["A0-R"]["status"]=="NOT_RUN"
        assert all(sum(x["status"]==status for x in j["comparisons"])==n
                   ==sum(x["test"]==row["case"] and x["status"]==status for x in csv_rows)
                   for status,n in row["checks"].items())
    v01 = _unpack(read(SOURCE/"V01.json"))["evidence"]
    for record,want in (("series",[1.3333333333333333e-11]*2),
                        ("series_equal_saturation_control",[2e-11,0])):
        np.testing.assert_allclose(v01[record]["level"]["signed_water_a_to_b"],want,
                                   rtol=2e-10,atol=2e-24)
    return {"baseline_root":str(SOURCE),"acceptance_sha256":sha(OLD/"final_acceptance.json"),
            "counts":a["checks"],"V01_free_and_activated_distinct":True,
            "trial_used":False,"A0-R":"NOT_RUN"}


def capture():
    old = read(OLD/"protected_initial.json")
    verify_hashes(old)
    accepted = baseline()
    additions = git("ls-files")+git("ls-files","--others","--exclude-standard")
    additions += list(read(OLD/"final_acceptance.json")["artifacts"])
    for folder in (OLD,ROOT/"outputs/reconstructed_visualizations"):
        additions += [p.relative_to(ROOT).as_posix() for p in folder.rglob("*") if p.is_file()]
    for name in set(additions):
        if name not in old and (ROOT/name).is_file():
            old[name] = sha(ROOT/name)
    env = {"root":str(ROOT),"head":git("rev-parse","HEAD")[0],"status":git("status","--short","--untracked-files=all"),
           "python":sys.executable,"python_version":sys.version,"pythonpath":os.environ.get("PYTHONPATH"),
           "package_versions":{x.__name__:{"version":x.__version__,"path":x.__file__} for x in (op,np,scipy)},
           "baseline":accepted,"paper_sha256":sha(PAPER) if PAPER.is_file() else None}
    WORK.mkdir(parents=True,exist_ok=True)
    for filename,data in (("environment.json",env),("protected_initial.json",old)):
        if (WORK/filename).exists():
            raise FileExistsError(WORK/filename)
        write(WORK/filename,data)
    regressions("before")


def regressions(when):
    dest = WORK/f"regressions_{when}.json"
    if dest.exists():
        raise FileExistsError(dest)
    result = run_tests([*PATTERNS,"test_step10e_continuation.py"])
    write(dest,result)
    if result["exit_code"] or result["tests"]!=149 or result["passed"]!=149:
        raise ValueError(f"Regression mismatch: {result}")


if __name__=="__main__":
    if sys.argv[1]=="entry":
        capture()
    elif sys.argv[1]=="after":
        regressions("after")
    else:
        raise ValueError(sys.argv[1])
