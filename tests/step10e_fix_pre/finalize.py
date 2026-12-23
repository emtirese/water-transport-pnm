"""Final immutable-source and diagnostic evidence audit."""
import subprocess

from step12c_baseline import ROOT,read,sha
from openpnm_project.diagnostics.reduced_step10e import write_json
from baseline import verify
from replay import OUT,DEST

REPORT=ROOT/"docs/STEP10E_FIX_PRE_IMPLEMENTATION_REPORT.md"


def main():
    before=read(DEST/"baseline.json")
    tests=read(DEST/"final_regressions.json")
    assert before["baseline_tests"]["passed"]==tests["passed"]==tests["tests"]==149
    verify(before["protected_hashes"])
    rows=read(OUT/"test_matrix.json")
    assert [r["test"] for r in rows]==[f"T{i}" for i in range(1,13)]
    assert all(r["diagnostic"]=="PASS" and (OUT/r["evidence"]).is_file() for r in rows)
    manifest=read(DEST/"figures.json")
    assert len(manifest)==5 and all(sha(ROOT/name)==expected for name,expected in manifest.items())
    t10=read(OUT/"T10_reproducibility.json")
    require_replay={"natural_3d":"remaining_contact_has_no_supported_full_source",
                    "controlled_dry_2d":"remaining_contact_has_no_supported_full_source"}
    c0,c1,c2={},{},{}
    for case,blocked in require_replay.items():
        data=read(OUT/f"{case}.json")
        assert data["C0"]["reason"]==blocked
        assert data["C1"]["native_level_a_refusal"]
        assert sha(data["archived_path"])==data["sha256"]
        c0[case]={"reason":blocked,"parent":data["archived_path"],"parent_sha256":data["sha256"],
                  "uncommitted_interval_s":data["uncommitted_interval_s"]}
        c1[case]=data["C1"]["status"]
        c2[case]=[{"pore":r["pore"],"throat":r["throat"],"variant":r["variant"],
                   "hypothetical_after":r["projected_after"]} for r in data["C2"]]
    verify_diff=subprocess.run(["git","diff","--check"],cwd=ROOT,text=True,capture_output=True)
    (DEST/"git_diff_check.log").write_text(verify_diff.stdout+verify_diff.stderr+f"exit_code={verify_diff.returncode}\n",
                                          encoding="utf-8")
    verify_diff.check_returncode()
    write_json(DEST/"final_acceptance.json",{"diagnostic_status":"PASS",
        "scientific_recommendation":"INSUFFICIENT_EVIDENCE_FOR_PRODUCTION_REVERSIBLE_CONTACT",
        "production_authorized":False,"root":str(ROOT),"head":before["head"],"python":before["python"],
        "openpnm":before["openpnm"],"numpy":before["numpy"],"scipy":before["scipy"],
        "protected_files":len(before["protected_hashes"]),"unchanged_baseline":before["baseline_tests"],
        "unchanged_final_regressions":tests,"matrix":rows,"C0":c0,"C1":c1,"C2":c2,
        "reproducibility":t10,"figures":manifest,"git_diff_check_exit_code":verify_diff.returncode,
        "report":REPORT.relative_to(ROOT).as_posix()})
    files={REPORT,*[ROOT/name for name in manifest],*(ROOT/"tests/step10e_fix_pre").glob("*.py")}
    files.update(p for p in OUT.iterdir() if p.is_file())
    files.update(p for p in DEST.rglob("*") if p.is_file() and p.name not in ("finalize.log","reproducibility_manifest.json"))
    write_json(DEST/"reproducibility_manifest.json",
               {"files":{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}})
    print("Diagnostic PASS",len(rows),"matrix rows;",tests["passed"],"regressions;",
          len(before["protected_hashes"]),"prior hashes. Production recommendation remains insufficient evidence.")


if __name__=="__main__":
    main()

