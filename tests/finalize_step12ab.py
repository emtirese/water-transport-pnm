"""Audit Step 12a/b evidence without rerunning the first interval."""
import base64
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from step12ab_baseline import ROOT, BASE, DEST, NOTEBOOKS, check, read, write, sha

sys.path.insert(0,str(ROOT))
import openpnm as op

from openpnm_project.diagnostics import reduced_step12ab as diag


def main():
    gate = read(DEST/"step12a_gate.json")
    tests = read(DEST/"test_results.json")
    refs = read(DEST/"reference_verification.json")["references"]
    output = read(DEST/"output_verification.json")
    assert gate["status"]=="PASS" and gate["advancement_module_absent"] and gate["passes"]==gate["tests"]==40
    assert not any(gate["reference_solver_calls"].values())
    assert tests["tests"]==tests["passes"]==100 and not tests["failures"] and not tests["errors"]
    assert tests["raw_exit_code"]==tests["skips"]==0 and tests["solver_calls"]["previous_InvasionPercolation"]==2
    assert output["inline_pngs"]==8 and output["inline_tables"]==2 and output["advancements"]==0
    assert not any(output["solver_calls"].values())
    native = read(ROOT/"tmp/step9bc/native_ip_benchmarks.json")
    sequences = [[1,4,2,3,0],[0,2,1,4,3]]
    assert [r["native_throat_order"] for r in native]==[r["adapter_throat_order"] for r in native]==sequences
    guard = check()
    assert guard["checked"]==1799 and guard["unchanged"]==1797 and set(guard["notebooks"])==set(NOTEBOOKS)
    for name in NOTEBOOKS:
        old = read(DEST/("before_"+name))
        new = read(ROOT/name)
        assert old["metadata"]==new["metadata"] and len(old["cells"])==len(new["cells"])
        for a,b in zip(old["cells"],new["cells"]):
            if a.get("metadata",{}).get("step9bc"):
                assert b["source"][:len(a["source"])]==a["source"]
                assert all(a[k]==b[k] for k in a if k!="source")
            else:
                assert a==b
    evidence = read(ROOT/"docs/STEP12AB_NOTEBOOK_EVIDENCE.ipynb")
    code = [cell for cell in evidence["cells"] if cell["cell_type"]=="code"]
    assert len(code)==2
    with ExitStack() as stack:
        for alg in ("FourierConduction","FickianDiffusion","InvasionPercolation"):
            stack.enter_context(patch.object(getattr(op.algorithms,alg),"run",side_effect=AssertionError))
        advancement = stack.enter_context(patch.object(diag,"advance_initial_liquid_once",side_effect=AssertionError))
        for dim,cell in zip(("3d","2d"),code):
            r = refs[dim]
            assert r["solver_counts"]=={"advance":1,"before_refresh_vapor":0,"refresh_vapor":1,"heat":0,"ip":0}
            assert r["refresh_status"]=="converged" and r["refresh_negative_count"]==0
            assert r["completed"]==1 and r["owners"]==r["unfinished"]+1 and r["claims"]==r["unfinished"]
            assert r["dt_s"]==gate["reference_oracle"][dim]["minimum_s"]
            ledger = r["ledger"]
            assert abs(ledger["volume_residual_m3"])<=ledger["inventory_tolerance_m3"]
            assert abs(ledger["integrated_vapor"]["integrated_residual_mol"])<=ledger["integrated_vapor"]["integrated_tolerance_mol"]
            saved = diag.load_first_reference_event(ROOT/r["case"])
            assert saved["summary"]["transaction_id"]==r["transaction_id"]
            assert abs(r["refresh_independent_residual_mol_per_s"])<=saved["refresh"]["budget"]["vapor_balance"]["tolerance_mol_per_s"]
            assert all(o["output_type"]=="display_data" for o in cell["outputs"])
            embedded = [base64.b64decode(o["data"]["image/png"]) for o in cell["outputs"] if "image/png" in o["data"]]
            assert len(embedded)==4
            for image,item in zip(embedded,output["figure_hashes"][dim]):
                p = ROOT/item["path"]
                assert image==p.read_bytes() and sha(p)==item["sha256"]
        assert advancement.call_count==0

    diff = subprocess.run(["git","diff","--check"],cwd=ROOT,capture_output=True,text=True)
    (DEST/"git_diff_check.log").write_text(diff.stdout+diff.stderr,encoding="utf-8")
    assert diff.returncode==0
    record = {
        "recommendation":"CONDITIONAL PASS — all mandatory checks passed; documented non-blocking scientific limitations",
        "scope":"Step 12a/b only, first interval and separate rate refresh",
        "checks":{
            "1_timing_gate":{"passed":40,"before_advancement_module":True,"paired_oracle":gate["reference_oracle"]},
            "2_initial_provenance":{"protection":guard,"reference_archives":{d:r["initial_verified"] for d,r in refs.items()}},
            "3_synchronization":{d:{"dt_s":r["dt_s"],"advancements":r["solver_counts"]["advance"]} for d,r in refs.items()},
            "4_precision":{d:{"max_local_discrepancy_m3":r["independent_local_max_error_m3"],
                             "adjustments":r["ledger"]["adjustments"]} for d,r in refs.items()},
            "5_owners":{d:r["owners"] for d,r in refs.items()},
            "6_pending":{d:{"completed":r["completed"],"live_claims":r["claims"]} for d,r in refs.items()},
            "7_conservation":{d:r["ledger"] for d,r in refs.items()},
            "8_post_event_rates":{d:{k:r[k] for k in ("refresh_status","refresh_budget","next_growth_status",
                "refresh_independent_residual_mol_per_s","solver_counts")} for d,r in refs.items()},
            "9_reference_evidence":{d:r["export"] for d,r in refs.items()},
            "10_regressions_and_artifacts":{"tests":tests,"figures":output,"review_width_px":1000,
                                           "native_IP_orders":sequences,"git_diff_check_exit_code":0},
            "11_scope":{"second_advancements":0,"fourier_and_global_ip":0,"next_stage":"scientific review before 12c"}}}
    write(DEST/"final_acceptance.json",record)
    baseline = read(DEST/"baseline.json")
    paths = set(baseline["files"])
    paths.update(p.relative_to(ROOT).as_posix() for pattern in (
        "openpnm_project/**/reduced_step12*.py","openpnm_project/steps/reduced_initial_liquid_accumulation.py",
        "openpnm_project/steps/reduced_event_timing.py","tests/*step12*.py","docs/STEP12AB_*","tmp/step12ab/*",
    ) for p in ROOT.glob(pattern) if p.is_file())
    for dim,r in refs.items():
        paths.update(p.relative_to(ROOT).as_posix() for p in (ROOT/r["export"]).iterdir() if p.is_file())
        paths.update(Path(item["path"]).as_posix() for item in output["figure_hashes"][dim])
    paths -= {"tmp/step12ab/final_acceptance.log","tmp/step12ab/reproducibility_manifest.json"}
    ignore = subprocess.run(["git","check-ignore","--stdin"],cwd=ROOT,input="\n".join(sorted(paths))+"\n",capture_output=True,text=True)
    assert ignore.returncode in (0,1)
    ignored = set(ignore.stdout.splitlines())
    write(DEST/"reproducibility_manifest.json",{
        "environment":{k:v for k,v in baseline.items() if k!="files"},
        "entries":{key:{"sha256":sha(ROOT/key),"baseline_sha256":baseline["files"].get(key),"git_ignored":key in ignored}
                   for key in sorted(paths)}})
    print("Conditional pass: 11 mandatory acceptance categories checked,",len(paths),"manifest entries")


if __name__=="__main__":
    main()

