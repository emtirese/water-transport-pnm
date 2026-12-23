"""Run Step 11 plus relevant accepted Step 9 state/transport/architecture tests."""
from collections import Counter
import json
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import openpnm as op
from step11_baseline import DEST, check

PATTERNS = ("test_reduced_physical_liquid_state.py","test_step9a_outputs.py",
            "test_reduced_capillary_pressure.py","test_reduced_invasion_candidates.py","test_step9bc_outputs.py",
            "test_reduced_event_architecture.py","test_step9e_independent_audit.py","test_step9de_outputs.py",
            "test_step11_attribution.py","test_step11_balance.py","test_step11_outputs.py")


def main():
    start = time.perf_counter()
    suite = unittest.TestSuite()
    for pattern in PATTERNS:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=pattern))
    calls = Counter()
    category = "dependency"

    class Result(unittest.TextTestResult):
        def startTest(self,test):
            nonlocal category
            category = "step11" if test.__class__.__module__.startswith("test_step11") else "dependency"
            super().startTest(test)

    def instrument(name, original):
        def run(self,*a,**kw):
            calls[category+"_"+name] += 1
            return original(self,*a,**kw)
        return run

    with ExitStack() as stack:
        for name in ("FickianDiffusion","FourierConduction","InvasionPercolation"):
            cls = getattr(op.algorithms,name)
            stack.enter_context(patch.object(cls,"run",instrument(name,cls.run)))
        result = unittest.TextTestRunner(verbosity=2,resultclass=Result).run(suite)
    rc = 0 if result.wasSuccessful() else 1
    record = {"tests":result.testsRun,"passed":result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
              "failures":[str(t) for t,_ in result.failures],"errors":[str(t) for t,_ in result.errors],
              "skipped":len(result.skipped),"raw_exit_code":rc,"patterns":PATTERNS,"solver_calls":dict(calls),
              "protection":check(),"seconds":time.perf_counter()-start}
    (DEST/"test_results.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps(record))
    return rc


if __name__=="__main__":
    sys.exit(main())

