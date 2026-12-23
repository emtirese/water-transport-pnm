"""Run the accepted 122-test scope and the new ordered retraction tests."""
import sys
import unittest

from step12c_baseline import ROOT,PATTERNS,run_tests,write
from verify_step10_entry import DEST

if __name__=="__main__":
    scope = ["test_step12c_pre.py","test_step12c_growth.py","test_step12c_restart.py","test_step12d_competition.py",
             "test_step10a_retraction.py","test_step10b_retraction.py","test_step10c_retraction.py"]
    stats = run_tests([*PATTERNS,*scope])
    write(DEST/"regressions.json",stats)
    sys.exit(stats["exit_code"])

