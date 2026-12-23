"""Step 11 dependency suite plus Step 12a/b scientific and output tests."""
from collections import Counter
from contextlib import ExitStack
import sys
import time
import unittest
from unittest.mock import patch

from run_step11_checks import PATTERNS as PREVIOUS
from step12ab_baseline import ROOT, DEST, check, write

import openpnm as op

PATTERNS = PREVIOUS + ("test_step12a_timing.py","test_step12b_accumulation.py","test_step12ab_outputs.py")


def main():
    start = time.perf_counter()
    suite = unittest.TestSuite()
    for pattern in PATTERNS:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=pattern))
    calls = Counter()
    category = "previous"

    class Result(unittest.TextTestResult):
        def startTest(self,test):
            nonlocal category
            category = "step12ab" if test.__class__.__module__.startswith("test_step12") else "previous"
            super().startTest(test)

    def count(name, original):
        def run(self,*a,**kw):
            calls[category+"_"+name] += 1
            return original(self,*a,**kw)
        return run

    with ExitStack() as stack:
        for name in ("FickianDiffusion","FourierConduction","InvasionPercolation"):
            cls = getattr(op.algorithms,name)
            stack.enter_context(patch.object(cls,"run",count(name,cls.run)))
        result = unittest.TextTestRunner(verbosity=2,resultclass=Result).run(suite)
    rc = 0 if result.wasSuccessful() else 1
    record = {"tests":result.testsRun,"passes":result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
              "failures":[str(t) for t,_ in result.failures],"errors":[str(t) for t,_ in result.errors],
              "skips":len(result.skipped),"raw_exit_code":rc,"patterns":PATTERNS,
              "solver_calls":dict(calls),"seconds":time.perf_counter()-start,"protection":check()}
    write(DEST/"test_results.json",record)
    print(record)
    return rc


if __name__=="__main__":
    sys.exit(main())

