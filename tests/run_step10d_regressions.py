"""Run the established 135-test baseline and all Step 10d gates."""
import sys

from step12c_baseline import run_tests,write
from verify_step10d_entry import BASE_TESTS,DEST


if __name__=="__main__":
    checks = run_tests([*BASE_TESTS,"test_step10d_approach_a.py","test_step10d_signed.py","test_step10d_interrupted.py"])
    write(DEST/"regressions.json",checks)
    sys.exit(checks["exit_code"])

