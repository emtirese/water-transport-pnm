"""Audit isolation and seal all A0 diagnostic outputs."""
import subprocess

from step12c_baseline import ROOT,read,sha
from openpnm_project.diagnostics.reduced_step10e import write_json
from baseline import verify
from entry import DEST,OUT,PDF

REPORT=ROOT/"docs/STEP10E_FIX_PRE2_LEVEL_A0_REPORT.md"
CONTRACT=ROOT/"docs/STEP10E_FIX_PRE2_LEVEL_A0_CONTRACT.md"


def main():
    before=read(DEST/"entry.json")
    after=read(DEST/"final_regressions.json")
    assert before["baseline"]["tests"]==before["baseline"]["passed"]==after["passed"]==after["tests"]==149
    verify(before["hashes"])
    assert sha(PDF)==before["paper_sha256"]
    render=read(DEST/"figures.json")
    assert len(render)==6 and all(sha(ROOT/name)==value for name,value in render.items())
    matrix=read(OUT/"test_matrix.json")
    assert len(matrix)==12 and all(row["diagnostic"]=="PASS" for row in matrix)
    paths=read(OUT/"archive_A0_attempts.json")
    assert all(v["bounds"]["accepted_intervals"]==v["bounds"]["positive_clock_advance_s"]==0 for v in paths.values())
    case=read(OUT/"A0_controlled.json")
    probe=read(OUT/"occupancy_sweeps.json")
    assert len(case["cycle"]["events"])==4 and not probe["route_a_6210"]["local_full_partial_indicator"]["spontaneous_cycle_observed"]
    change=subprocess.run(["git","diff","--check"],cwd=ROOT,text=True,capture_output=True)
    (DEST/"git_diff_check.log").write_text(change.stdout+change.stderr+f"exit_code={change.returncode}\n",encoding="utf-8")
    change.check_returncode()
    write_json(DEST/"final_acceptance.json",{"diagnostic_status":"PASS",
        "scientific_recommendation":"INCONCLUSIVE_FOR_PRODUCTION_CONTROLLED_WITNESSED_SCOPE_ONLY",
        "production_authorized":False,"old_reference_acceptance_unchanged":True,"root":str(ROOT),"head":before["head"],
        "python":before["python"],"openpnm":before["openpnm"],"numpy":before["numpy"],"scipy":before["scipy"],
        "paper":{"path":PDF,"sha256":before["paper_sha256"],"printed_pages":[1328,1329,1330,1331,1332]},
        "baseline_tests":before["baseline"],"final_tests":after,"protected_historical_files":len(before["hashes"]),
        "matrix":matrix,"archived_A0_refusals":paths,"controlled_mixed_conservation":case["mixed"]["A0"]["audit"],
        "cumulative_controlled_cycle":{k:v for k,v in case["cycle"].items() if k.startswith("cumulative")},
        "full_partial_indicator":probe["route_a_6210"]["local_full_partial_indicator"],
        "reproducibility":read(OUT/"reproducibility.json"),"figures":render,
        "git_diff_check_exit_code":change.returncode,"report":REPORT.relative_to(ROOT).as_posix()})
    files={REPORT,CONTRACT,*[ROOT/name for name in render],*(ROOT/"tests/step10e_fix_pre2_level_a0").glob("*.py")}
    files.update(p for p in OUT.iterdir() if p.is_file())
    files.update(p for p in DEST.rglob("*") if p.is_file() and p.name not in ("finalize.log","reproducibility_manifest.json"))
    write_json(DEST/"reproducibility_manifest.json",
              {"files":{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}})
    print("Diagnostic PASS;",len(matrix),"matrix rows;",after["passed"],"regressions;",
          len(before["hashes"]),"historical hashes; both archived A0 trials refused safely")


if __name__=="__main__":
    main()

