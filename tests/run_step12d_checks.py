"""Run Step 12c dependency/restart, Step 12c-pre and Step 12d checks."""
import sys

from step12c_baseline import ROOT, PATTERNS, protection, run_tests, write

if __name__=="__main__":
    scope = ["test_step12c_pre.py","test_step12c_growth.py","test_step12c_restart.py","test_step12d_competition.py"]
    result = run_tests([*PATTERNS,*scope])
    result["protected_upstream_files"] = protection()
    write(ROOT/"tmp/step12d/tests.json",result)
    sys.exit(result["exit_code"])

