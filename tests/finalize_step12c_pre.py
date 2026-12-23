"""Audit measured comparison evidence and create exact reproducibility hashes."""
import base64
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from step12c_pre_baseline import ROOT, DEST, check, read, write, sha
sys.path.insert(0,str(ROOT))

import openpnm as op

from openpnm_project.diagnostics.reduced_step12c_pre import OUTPUT, load_comparison


def main():
    data = read(DEST/"numerical_verification.json")
    tests = read(DEST/"test_results.json")
    figures = read(DEST/"output_verification.json")
    baseline = read(DEST/"baseline.json")
    assert tests["tests"]==tests["passed"] and tests["exit_code"]==tests["skipped"]==0
    assert not tests["failed"] and not tests["errors"]
    assert tests["solver_counts"]["dependency_InvasionPercolation"]==2
    orders = read(ROOT/"tmp/step9bc/native_ip_benchmarks.json")
    native = [[1,4,2,3,0],[0,2,1,4,3]]
    assert [r["native_throat_order"] for r in orders]==[r["adapter_throat_order"] for r in orders]==native
    assert all(data["solver_calls"][key]==0 for key in ("Fourier","IP","advancement","reload"))
    assert not any(figures["solver_calls"].values())
    assert figures["inline_pngs"]==3 and figures["inline_tables"]==2
    before = set(op.Workspace())
    with ExitStack() as stack:
        spies = [stack.enter_context(patch.object(getattr(op.algorithms,name),"run",side_effect=AssertionError))
                 for name in ("FickianDiffusion","FourierConduction","InvasionPercolation")]
        syn,three,two = [load_comparison(OUTPUT/f"{name}/comparison.json")
                         for name in ("synthetic","reference_3d","reference_2d")]
        assert [len(d["cases"]) for d in (syn,three,two)]==[83,8,7]
        assert all(spy.call_count==0 for spy in spies)
    assert before==set(op.Workspace())
    assert all(d["metadata"]["reference_status"]=="validated" for d in (three,two))
    exact_tiny = min((row for row in two["cases"] if row["saturation"]>0),key=lambda row:row["saturation"])
    bt = exact_tiny["models"]["B_thermal"]
    assert 0<bt["source_owner_net_mol_per_s"]<bt["audit"]["rate_tolerance"]
    assert bt["forecast"]["seconds"] is None and bt["forecast"]["status"]=="positive_below_numerical_resolution"
    for record in data["reports"].values():
        assert record["worst_nodal_residual_mol_per_s"]<record["minimum_rate_tolerance_mol_per_s"]
        assert record["worst_identity_residual_mol_per_s"]==0
    thermal = next(row for row in syn["cases"] if row["label"]=="temperature")
    assert thermal["models"]["A"]["source_owner_net_mol_per_s"]>0>thermal["models"]["B_thermal"]["source_owner_net_mol_per_s"]

    nb = read(ROOT/"docs/STEP12C_PRE_NOTEBOOK_EVIDENCE.ipynb")
    outputs = [o for c in nb["cells"] for o in c.get("outputs",[])]
    assert all(o["output_type"]=="display_data" for o in outputs)
    for o,fig in zip([o for o in outputs if "image/png" in o["data"]],figures["figures"],strict=True):
        p = ROOT/fig["path"]
        assert base64.b64decode(o["data"]["image/png"])==p.read_bytes() and sha(p)==fig["sha256"]
    guard = check()
    diff = subprocess.run(["git","diff","--check"],cwd=ROOT,capture_output=True,text=True)
    (DEST/"git_diff_check.log").write_text(diff.stdout+diff.stderr,encoding="utf-8")
    assert diff.returncode==0
    status = subprocess.check_output(["git","status","--short","--untracked-files=all"],cwd=ROOT,text=True)
    (DEST/"git_status_after.txt").write_text(status,encoding="utf-8")
    checks = {
        "1_source_mapping":{"status":"PASS","paper_pages":[1327,1328,1331,1332]},
        "2_level_a":{"status":"PASS","native_solves":data["solver_calls"]["A"],"protection":guard},
        "3_level_b":{"status":"PASS","native_solves":data["solver_calls"]["B_including_thermal"],"sweep_oracles":66,
                     "exact_and_reordered_scratch_graphs_tested":True},
        "4_balances":{"status":"PASS","verification":data["reports"],"thermal_model_sign_reversal":True},
        "5_limits":{"status":"PASS","quantified":data["synthetic_analytical_sensitivity"]},
        "6_topology":{"status":"PASS","blocked_explicitly":data["reports"]["synthetic"]["blocked"]},
        "7_references":{"status":"PASS","verified_dimensions":["3d","2d"],"2d_positive_below_resolution_rejected_for_timing":True},
        "8_sensitivity":{"status":"PASS","recommendation":"Inconclusive — additional closure/data required"},
        "9_regressions_and_artifacts":{"status":"PASS","tests":tests,"figures":figures,"review_width_px":1000,
                                       "git_diff_check_exit_code":diff.returncode,"native_IP_orders":native},
        "10_scope":{"status":"PASS","solver_counts":data["solver_calls"],"production_closure_activation":False}}
    write(DEST/"final_acceptance.json",{"status":"CONDITIONAL PASS — valid controlled comparison with unresolved modeling decision",
          "recommendation":"Inconclusive — additional closure/data required","checks":checks})
    paths = set(baseline["files"])
    paths.update(p.relative_to(ROOT).as_posix() for pattern in (
        "openpnm_project/**/reduced_step12c_pre.py","openpnm_project/steps/reduced_directional_front_diagnostic.py",
        "tests/*step12c_pre*.py","docs/STEP12C_PRE_*","tmp/step12c_pre/*",
    ) for p in ROOT.glob(pattern) if p.is_file())
    paths.update(p.relative_to(ROOT).as_posix() for p in OUTPUT.rglob("*") if p.is_file())
    paths -= {"tmp/step12c_pre/final_acceptance.log","tmp/step12c_pre/reproducibility_manifest.json"}
    ignore = subprocess.run(["git","check-ignore","--stdin"],cwd=ROOT,input="\n".join(sorted(paths))+"\n",capture_output=True,text=True)
    assert ignore.returncode in (0,1)
    ignored = set(ignore.stdout.splitlines())
    write(DEST/"reproducibility_manifest.json",{"environment":baseline["environment"],"head":baseline["head"],
          "entries":{key:{"sha256":sha(ROOT/key),"baseline_sha256":baseline["files"].get(key),"git_ignored":key in ignored}
                     for key in sorted(paths)}})
    print(f"Conditional pass: {len(checks)} audited categories, {len(paths)} manifest entries")


if __name__=="__main__":
    main()

