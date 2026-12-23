"""Run the accepted Step 12a/b dependency scope and the new experiment tests."""
from collections import Counter
from contextlib import ExitStack
import time
import sys
import unittest
from unittest.mock import patch

from run_step12ab_checks import PATTERNS as PREVIOUS
from step12c_pre_baseline import ROOT, DEST, check, write

import openpnm as op


def main():
    start = time.perf_counter()
    patterns = PREVIOUS + ("test_step12c_pre.py",)
    suite = unittest.TestSuite()
    for pattern in patterns:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=pattern))
    calls = Counter()
    category = "dependency"

    class Result(unittest.TextTestResult):
        def startTest(self,test):
            nonlocal category
            category = "experiment" if test.__class__.__module__=="test_step12c_pre" else "dependency"
            super().startTest(test)

    def label(name,original):
        def run(self,*a,**kw):
            calls[category+"_"+name] += 1
            if category=="experiment" and name!="FickianDiffusion":
                raise AssertionError("Unexpected rerun of an unrelated solver")
            return original(self,*a,**kw)
        return run

    with ExitStack() as stack:
        for name in ("FickianDiffusion","FourierConduction","InvasionPercolation"):
            cls = getattr(op.algorithms,name)
            stack.enter_context(patch.object(cls,"run",label(name,cls.run)))
        result = unittest.TextTestRunner(verbosity=2,resultclass=Result).run(suite)
    rc = 0 if result.wasSuccessful() else 1
    record = {"tests":result.testsRun,"passed":result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
              "failed":[str(t) for t,_ in result.failures],"errors":[str(t) for t,_ in result.errors],"skipped":len(result.skipped),
              "exit_code":rc,"scope":patterns,"solver_counts":dict(calls),"protection":check(),
              "seconds":time.perf_counter()-start}
    write(DEST/"test_results.json",record)
    print(record)
    return rc


if __name__=="__main__":
    sys.exit(main())

