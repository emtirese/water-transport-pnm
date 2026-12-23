"""Run the previously accepted regression set and the Step 12c tests."""
import sys

from step12c_baseline import DEST, PATTERNS, protection, run_tests, write

if __name__=="__main__":
    checks = run_tests([*PATTERNS,"test_step12c_growth.py","test_step12c_restart.py"])
    checks["protected_files"] = protection()
    write(DEST/"tests.json",checks)
    sys.exit(checks["exit_code"])

