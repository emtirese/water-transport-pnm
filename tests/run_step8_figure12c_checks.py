"""Dependency-relevant Figure 12c checks only; physical solver calls prohibited."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"tests"))
import openpnm as op


def main():
    modules=("test_step8_figure12c","test_step8_finalization","test_step8_visual_standardization","test_reduced_liquid_state")
    suite=unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(name) for name in modules)
    with patch.object(op.algorithms,"FickianDiffusion",side_effect=AssertionError("Physical solver prohibited")), \
         patch.object(op.algorithms,"FourierConduction",side_effect=AssertionError("Physical solver prohibited")), \
         patch.object(op.algorithms,"InvasionPercolation",side_effect=AssertionError("IP prohibited")):
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    folder=ROOT/"tmp/step8_figure12c";folder.mkdir(parents=True,exist_ok=True)
    (folder/"test_results.json").write_text(json.dumps({"tests_run":result.testsRun,
        "failures":len(result.failures),"errors":len(result.errors),"skipped":len(result.skipped),
        "physical_solver_calls":0,"modules":modules,"success":result.wasSuccessful()},indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__=="__main__":sys.exit(main())
