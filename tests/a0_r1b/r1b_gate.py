"""Verify original R1a/R1.0 artifacts and preserve the local worktree."""
import os
import sys

import numpy
import openpnm
import scipy

from gate import ROOT,PAPER,baseline,git,verify_hashes
from step10e_entry import PATTERNS
from step12c_baseline import read,sha,write,run_tests

RUN = os.environ.get("A0_R1B_RUN","local_01")
WORK = ROOT/"tmp/a0_r1b"/RUN
OUT = ROOT/"outputs/structured_main/manual_reference_case/diagnostics/a0_r1b"/RUN
PREVIOUS = ROOT/"outputs/structured_main/manual_reference_case/diagnostics/a0_r1a/local_01"


def regressions(label):
    p = WORK/f"regressions_{label}.json"
    if p.exists():
        raise FileExistsError(p)
    stats = run_tests([*PATTERNS,"test_step10e_continuation.py"])
    write(p,stats)
    assert stats["passed"]==stats["tests"]==149 and stats["exit_code"]==0


def entry():
    old = read(PREVIOUS/"final_acceptance.json")
    assert old["inventory_rows"]==31 and old["R1b"]=="READY_FOR_ARCHITECTURE_ASSESSMENT"
    assert old["probes"]=={f"P{i:02}":"PASS" for i in range(1,7)}
    original = baseline()
    expected = read(ROOT/"tmp/a0_r1a/local_01/protected_initial.json")
    for path,value in old["artifacts"].items():
        if path in expected and expected[path]!=value:
            raise ValueError(f"Conflicting prior manifest entry {path}")
        expected[path] = value
    verify_hashes(expected)
    reference = PREVIOUS.parent.parent.parent
    more = git("ls-files")+git("ls-files","--others","--exclude-standard")
    for directory in (ROOT/"tmp/a0_r1a/local_01",reference/"physics"):
        more.extend(p.relative_to(ROOT).as_posix() for p in directory.iterdir() if p.is_file())
    more.append((PREVIOUS/"final_acceptance.json").relative_to(ROOT).as_posix())
    for name in set(more):
        if name not in expected and (ROOT/name).is_file():
            expected[name] = sha(ROOT/name)
    record = {"head":git("rev-parse","HEAD")[0],"status":git("status","--short","--untracked-files=all"),
              "interpreter":sys.executable,"pythonpath":os.environ.get("PYTHONPATH"),
              "packages":{p.__name__:{"version":p.__version__,"file":p.__file__} for p in (openpnm,numpy,scipy)},
              "paper_sha256":sha(PAPER) if PAPER.is_file() else None,
              "r1a_sha256":sha(PREVIOUS/"final_acceptance.json"),"A0-R1.0":original}
    for filename,val in (("protected_initial.json",expected),("environment.json",record)):
        if (WORK/filename).exists():
            raise FileExistsError(WORK/filename)
        write(WORK/filename,val)
    regressions("before")


if __name__=="__main__":
    {"entry":entry,"after":lambda:regressions("after")}[sys.argv[1]]()
