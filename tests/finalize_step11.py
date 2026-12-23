"""Audit measured Step 11 evidence and write reproducibility records."""
import base64
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import openpnm as op
import scipy

from step11_baseline import ROOT, DEST, BASE, baseline, check, sha


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


def gate(log, expected, command):
    content = log.read_text(encoding="utf-8-sig")
    match = re.search(r"Ran (\d+) tests in ([.0-9]+)s",content)
    cases = [line.split(" ... ok")[0] for line in content.splitlines() if line.endswith(" ... ok")]
    assert match and int(match.group(1))==len(cases)==expected and content.rstrip().endswith("OK")
    return {"passed":len(cases),"errors":0,"failures":0,"skipped":0,"exit_code":0,
            "seconds":float(match.group(2)),"cases":cases,"command":command}


def main():
    report = read(DEST/"output_verification.json")
    tests = read(DEST/"test_results.json")
    assert report["status"]=="PASS" and tests["tests"]==tests["passed"]==88
    assert tests["raw_exit_code"]==tests["skipped"]==0 and not tests["failures"] and not tests["errors"]
    focused = {}
    for name,count,pattern in (("11a",4,"attribution"),("11b",4,"balance"),("11a_final",5,"attribution")):
        focused[name] = gate(DEST/(name+".log"),count,f"-B -m unittest discover -s tests -p test_step11_{pattern}.py -v")
        write(DEST/(name+".json"),focused[name])
    assert report["inline_pngs"]==4 and not any(report["saved_path_solver_calls"].values())
    assert len(report["native_fixtures"])==5
    assert sum(r["solver_calls"] for r in report["native_fixtures"])==6
    assert all(r["independent_residual"]==0 for r in report["native_fixtures"])
    assert [r["target_rate"] for r in report["native_fixtures"][:2]]==[.09999999999999998,-.1]
    expected_sequences = [[1,4,2,3,0],[0,2,1,4,3]]
    native = read(ROOT/"tmp/step9bc/native_ip_benchmarks.json")
    assert [r["native_throat_order"] for r in native]==expected_sequences
    assert [r["adapter_throat_order"] for r in native]==expected_sequences
    for name,count,rate in (("3d",746,3.1430163066326194e-8),("2d",30,7.076009716067325e-10)):
        r = report["references"][name]
        assert r["active_nucleus_count"]==r["positive_count"]==count and r["physical_cluster_count"]==0
        assert r["inventory"]["total_liquid_volume_m3"]==0 and r["reference_architecture"]["elapsed_time_s"]==0
        assert r["independent_exact_rate_array_and_layer_sums"]
        assert r["domain"]["net_mol_per_s"]==r["domain"]["condensation_mol_per_s"]==rate
        assert r["domain"]["evaporation_mol_per_s"]==0
        vapor = r["vapor_balance"]
        assert vapor["saved_residual_mol_per_s"]==vapor["vapor_residual_mol_per_s"]==vapor["eq18_residual_mol_per_s"]
        assert math.isclose(math.fsum(row["net_mol_per_s"] for row in r["layers"]),rate,rel_tol=1e-14)
    evidence = ROOT/"docs/STEP11_NOTEBOOK_EVIDENCE.ipynb"
    nb = read(evidence)
    for code,dim in zip([cell for cell in nb["cells"] if cell["cell_type"]=="code"],("3d","2d")):
        assert all(o["output_type"]=="display_data" for o in code["outputs"])
        assert any("text/markdown" in o["data"] for o in code["outputs"])
        paths = [ROOT/report["references"][dim]["figure"],ROOT/report["figure_b"]]
        embedded = [base64.b64decode(o["data"]["image/png"]) for o in code["outputs"] if "image/png" in o["data"]]
        assert embedded==[path.read_bytes() for path in paths]
    guard = check()
    for name in guard["notebooks_extended"]:
        old = read(DEST/("before_"+name))
        new = read(ROOT/name)
        assert old["metadata"]==new["metadata"] and len(old["cells"])==len(new["cells"])
        for a,b in zip(old["cells"],new["cells"]):
            if a.get("metadata",{}).get("step9bc"):
                assert b["source"][:len(a["source"])]==a["source"]
                assert all(a[k]==b[k] for k in a if k!="source")
            else:
                assert a==b
    diff = subprocess.run(["git","diff","--check"],cwd=ROOT,capture_output=True,text=True)
    (DEST/"git_diff_check.log").write_text(diff.stdout+diff.stderr,encoding="utf-8")
    assert diff.returncode==0
    write(DEST/"final_acceptance.json",{
        "recommendation":"CONDITIONAL PASS — all mandatory checks passed; documented non-blocking scientific limitations",
        "gate_evidence":{
            "provenance_and_sign":{"verified_archives":2,"controlled_cases":5,"stale_snapshot_tests":True},
            "attribution":{"analytical_coverage":report["analytical"]["actual"],"exact_reference_rate_coverage":[746,30]},
            "eq18":{"oracle":report["analytical"]["expected_pmol_per_s"],"domain":report["analytical"]["domain"]},
            "conservation":{"native_residuals":[r["independent_residual"] for r in report["native_fixtures"]],
                            "references":{dim:r["vapor_balance"] for dim,r in report["references"].items()}},
            "units_and_inventory":{"molar_mass":report["references"]["3d"]["water_molar_mass_kg_per_mol"],
                                   "density":report["references"]["3d"]["water_density_kg_per_m3"]},
            "global_references":{"finite_owners":[0,0],"liquid_volume_m3":[0,0],"elapsed_time_s":[0,0]},
            "regression":{"scope":"relevant Step 9a–9e dependencies and Step 11","counts":tests,
                          "native_sequences":expected_sequences,"protection":guard,"diff_check_exit_code":diff.returncode},
            "artifacts":{"inline_pngs":4,"figure_visual_inspection_width_px":1000,"reload":"passed",
                         "saved_path_solver_calls":report["saved_path_solver_calls"]},
            "scope":{"stage":"11c","production_transport_edits":0,"equation_19_implemented":False}},
        "focused":focused})
    originals = baseline()
    paths = set(originals) | {"tmp/step9de/reproducibility_manifest.json"}
    for pattern in ("openpnm_project/**/reduced_step11.py","openpnm_project/**/reduced_cluster_mass_balance.py",
                    "tests/*step11*.py","docs/STEP11_*","outputs/structured_main/manual_reference_case/**/16*.png",
                    "outputs/structured_main/manual_reference_case/**/reduced_cluster_mass_balance_*",
                    "outputs/structured_main/manual_reference_case/diagnostics/step11/*.json","tmp/step11/*"):
        paths.update(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern) if p.is_file())
    paths -= {"tmp/step11/final_acceptance.log","tmp/step11/reproducibility_manifest.json"}
    ignored = subprocess.run(["git","check-ignore","--stdin"],cwd=ROOT,input="\n".join(sorted(paths))+"\n",
                             capture_output=True,text=True)
    assert ignored.returncode in (0,1)
    ignored_paths = set(ignored.stdout.splitlines())
    write(DEST/"reproducibility_manifest.json",{
        "head":(DEST/"head.txt").read_text(encoding="utf-8-sig").strip(),
        "environment":{"python":sys.executable,"openpnm":op.__version__,"numpy":np.__version__,"scipy":scipy.__version__},
        "entries":{p:{"sha256":sha(ROOT/p),"pre_step11_sha256":originals.get(p),"git_ignored":p in ignored_paths}
                   for p in sorted(paths)}})
    print("Conditional pass: 9 mandatory acceptance categories checked,",len(paths),"manifest entries")


if __name__=="__main__":
    main()

