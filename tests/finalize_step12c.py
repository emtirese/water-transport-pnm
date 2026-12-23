"""Audit preserved files, reference transitions and report artifacts."""
import subprocess

from step12c_baseline import DEST, REFERENCES, ROOT, protection, read, sha, write


def main():
    report = ROOT/"docs/STEP12C_IMPLEMENTATION_REPORT.md"
    baseline,tests,replay,figures = (read(DEST/f"{name}.json") for name in
                                     ("baseline","tests","replay","figures"))
    assert baseline["baseline_tests"]["passed"]==baseline["baseline_tests"]["tests"]==100
    assert tests["passed"]==tests["tests"]==107 and tests["exit_code"]==0
    preserved = protection()
    assert tests["protected_files"]==replay["protected"]==preserved
    references = {}
    balance_checks = ("vapor_residual_mol_per_s","eq18_residual_mol_per_s")
    for dim,folder in REFERENCES.items():
        evidence = read(DEST/f"{dim}_reference.json")
        assert evidence["status"]=="accepted" and evidence["same_memory_and_reload"]
        assert evidence["native_vapor_calls"]==2 and evidence["heat_calls"]==evidence["ip_calls"]==0
        assert evidence["elapsed_s"]>evidence["before_s"] and evidence["interval_s"]>0
        assert evidence["next_operation"]["status"]=="ready"
        assert sha(ROOT/evidence["checkpoint"])==evidence["sha256"]
        assert sorted(p.name for p in (folder/"step12c_level_a").iterdir())==["event_0001.json"]
        for balance in (evidence["conservation"]["initial_vapor_balance"],evidence["post_vapor_balance"]):
            assert all(abs(balance[key])<=balance["tolerance_mol_per_s"] for key in balance_checks)
        audit = evidence["conservation"]
        assert abs(audit["storage_residual_m3"])<=audit["storage_bound_m3"]
        restart = replay["references"][dim]
        assert restart["matches"] and restart["same_state_save_reload_exact"]
        assert restart["status"]=="accepted" and restart["physical_replay_committed"] is False
        assert restart["vapor_solves"]==6
        assert sha(ROOT/figures[dim]["path"])==figures[dim]["sha256"]
        assert figures[dim]["path"].split("/")[-1] in report.read_text(encoding="utf-8")
        if dim=="2d":
            gap = evidence["trace_301_851_281"]
            assert gap["source_owner"]!=gap["target_owner"] and sum(gap["endpoint_contact"])==1
            assert not gap["gas_accessible"] and gap["throat_liquid_m3"]>0 and gap["throat_remaining_m3"]>0
        references[dim] = {
            "status":"accepted","checkpoint":evidence["checkpoint"],"checkpoint_sha256":evidence["sha256"],
            "parent_digest":evidence["parent_digest"],"event_interval_s":evidence["interval_s"],
            "body_ids":[w["pore_id"] for w in evidence["winners"]],
            "scratch_next_body_ids":[w["pore_id"] for w in restart["next_winners"]],
            "storage_residual_m3":audit["storage_residual_m3"],
            "child_vapor_residual_mol_per_s":evidence["post_vapor_balance"]["eq18_residual_mol_per_s"],
            "native_vapor_solves":evidence["native_vapor_calls"],"scratch_native_vapor_solves":restart["vapor_solves"],
            "figure":figures[dim],"replay_exact_at_readback":True}
    assert (DEST/"references.log").read_text().index("3d accepted")<(DEST/"references.log").read_text().index("2d accepted")
    diff = subprocess.run(["git","diff","--check"],cwd=ROOT,text=True,capture_output=True)
    (DEST/"git_diff_check.log").write_text(diff.stdout+diff.stderr+f"exit_code={diff.returncode}\n",encoding="utf-8")
    diff.check_returncode()
    write(DEST/"final_acceptance.json",{"status":"PASS","root":str(ROOT),"head":baseline["head"],
        "route":"Track A / Route A / prescribed temperature / Level A","protected_files":preserved,
        "baseline_tests":baseline["baseline_tests"],"final_tests":tests,"references":references,
        "git_diff_check_exit_code":diff.returncode,"step12d_entry":"validated Level A reference checkpoints",
        "scope_exclusions":["new competition and merge policy","Level B","retraction","discharge","heat recoupling"],
        "report":report.relative_to(ROOT).as_posix()})
    files = [report,ROOT/"openpnm_project/diagnostics/reduced_step12c.py",
             ROOT/"openpnm_project/steps/reduced_growth_continuation.py",
             ROOT/"openpnm_project/plotting/reduced_step12c.py"]
    files += [ROOT/"tests"/name for name in ("step12c_baseline.py","test_step12c_growth.py",
              "test_step12c_restart.py","verify_step12c_references.py","run_step12c_checks.py",
              "replay_step12c.py","verify_step12c_outputs.py","finalize_step12c.py")]
    files += [ROOT/e[k] for e in references.values() for k in ("checkpoint",)]
    files += [ROOT/e["figure"]["path"] for e in references.values()]
    files += [p for p in DEST.iterdir() if p.is_file() and p.name not in
              ("reproducibility_manifest.json","finalize.log")]
    write(DEST/"reproducibility_manifest.json",{"files":{p.relative_to(ROOT).as_posix():sha(p) for p in sorted(files)}})
    print("PASS",tests["passed"],"tests;",preserved,"protected files;",len(files),"hashed Step 12c artifacts")


if __name__=="__main__":
    main()

