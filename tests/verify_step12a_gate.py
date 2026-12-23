"""Run and preserve the Step 12a gate before inventory advancement exists."""
import copy
from contextlib import ExitStack
from decimal import Decimal, localcontext
import sys
import unittest
from unittest.mock import patch

from step12ab_baseline import ROOT, BASE, DEST, check, write

sys.path.insert(0,str(ROOT))
import numpy as np
import openpnm as op

from openpnm_project.diagnostics.reduced_step12a import initial_timing_inputs
from openpnm_project.steps.reduced_event_timing import evaluate_event_timing


def oracle(inputs, arrays, summary):
    s = inputs["state"]
    active = np.flatnonzero(arrays["active"])
    conversion = summary["water_molar_mass_kg_per_mol"]/summary["water_density_kg_per_m3"]
    with localcontext() as ctx:
        ctx.prec = 100
        times = {int(p):Decimal.from_float(float(s["pore.liquid_capacity"][p])) /
                 Decimal.from_float(float(float(arrays["q"][p])*conversion)) for p in active}
    return times


def benchmarks():
    references = {}
    with ExitStack() as stack:
        spies = {n:stack.enter_context(patch.object(getattr(op.algorithms,n),"run",
                 side_effect=AssertionError(f"Unexpected {n}"))) for n in
                 ("FourierConduction","FickianDiffusion","InvasionPercolation")}
        projects = set(op.Workspace())
        for dim,folder,count in (("3d",BASE,746),("2d",BASE/"diagnostics_2d/reference",30)):
            with initial_timing_inputs(folder) as (inputs,summary,arrays):
                before = copy.deepcopy(inputs["state"])
                plan = evaluate_event_timing(**inputs)
                assert plan["status"]=="ready" and len(plan["rows"])==count
                all_times = oracle(inputs,arrays,summary)
                minimum = min(all_times.values())
                wins = sorted(p for p,t in all_times.items() if t==minimum)
                assert sorted(r["pore_id"] for r in plan["rows"] if r["limiting"])==wins
                assert plan["minimum_s"]==float(minimum)
                for row in plan["rows"]:
                    assert row["completion_time_s"]==float(all_times[row["pore_id"]])
                for k,v in before.items():
                    if isinstance(v,np.ndarray):
                        np.testing.assert_array_equal(v,inputs["state"][k])
                    else:
                        assert v==inputs["state"][k]
                assert not before["pore.liquid_volume"].any() and not before["throat.liquid_volume"].any()
                assert before["elapsed_time_s"]==0 and plan==evaluate_event_timing(**inputs)
                references[dim] = {
                    "independent_minimum_exact_decimal":str(minimum),"minimum_s":float(minimum),
                    "minimizer_pores":wins, "winner_coordinates_m":arrays["coords"][wins].tolist(),
                    "winner_rows":[r for r in plan["rows"] if r["limiting"]],
                    "near_tie_ids":plan["near_tie_ids"],"count":count,"statistics_s":plan["time_statistics_s"],
                    "inputs_unchanged":True,"fingerprint":summary["fingerprint"]}
        assert projects==set(op.Workspace())
    return references,{n:spy.call_count for n,spy in spies.items()}


def main():
    report = DEST/"step12a_gate.json"
    assert not report.exists(), "Original sequencing record already exists"
    absent = not (ROOT/"openpnm_project/steps/reduced_initial_liquid_accumulation.py").exists()
    assert absent
    suite = unittest.TestSuite()
    patterns = ("test_step12a_timing.py","test_step11_attribution.py","test_step11_balance.py",
                "test_reduced_event_architecture.py")
    for p in patterns:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/"tests"),pattern=p))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    refs,solves = benchmarks()
    protection = check()
    assert protection["unchanged"]==protection["checked"]
    write(report,{"status":"PASS","advancement_module_absent":absent,"tests":result.testsRun,
          "passes":result.testsRun,"failures":0,"errors":0,"skips":len(result.skipped),"raw_exit_code":0,
          "command":"python -B tests/verify_step12a_gate.py","patterns":patterns,"reference_oracle":refs,
          "reference_solver_calls":solves,"protection":protection})
    print("Step 12a PASS before advancement module exists",refs)
    return 0


if __name__=="__main__":
    sys.exit(main())

