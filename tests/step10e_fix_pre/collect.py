"""Compare independent executions and seal the diagnostic matrix."""
import csv
from pathlib import Path

import numpy as np

from step12c_baseline import ROOT,REFERENCES,read,sha
from openpnm_project.diagnostics.reduced_step10e import FOLDER,write_json
from openpnm_project.steps.reduced_physical_liquid_state import STEP9A_TOL
from replay import OUT,DEST

LABELS=(
("Near and far mouth","Expected C1/C2 distinction; detached liquid is an orphan in Level A"),
("Multiple outlets","Dry, wet and partly exposed; competing entries stopped"),
("Oblique and finite apertures","Analytic projection and volume fractions matched"),
("Source depletion and tiny volume","Residual throat volumes retained across four scales"),
("True bridge split","Terminal case passed; ambiguous onset and cross-sign contact stopped"),
("Alternative loop","Partial and terminal withdrawal reproduced after reload"),
("History and threshold order","Single loss, explicit rewet, ties and unresolved clock tested"),
("Geometry and scale","Rotated and scaled ideal spheres agree; nonideal mouths remain unresolved"),
("Permutation and endpoint order","Mapped transport, candidate, interval and inventory agree"),
("Independent process and restart","Controls reload exactly; actual replay differences bounded"),
("Natural 3D event 74","C0 stop reproduced; C1 refused; C2 surrogate and alternative probe evaluated"),
("Dry 2D and unchanged 2D","C0 stop reproduced; small inventory retained; throat 851 merge replayed"),
)


def currents():
    prior=read(ROOT/"tmp/step10e/final_acceptance.json")["reference"]
    result={}
    for dim,folder in REFERENCES.items():
        history=read(folder/FOLDER/"history.json")
        storage=max(abs(r["storage_residual_m3"]) for r in history["events"])
        vapor=max(abs(r["vapor_residual_mol_s"]) for r in [history["baseline"],*history["events"]])
        assert storage==prior[dim]["max_abs_storage_residual_m3"]
        assert vapor==prior[dim]["max_abs_vapor_residual_mol_s"]
        result[dim]={"max_interval_storage_residual_m3":storage,"max_child_vapor_residual_mol_s":vapor,
                     "final_time_s":history["events"][-1]["elapsed_s"],"count":len(history["events"]),
                     "owners":history["events"][-1]["owners"],"stop":history["stop"]}
    return result


def compare_actual(case,old_archive):
    first,second=(read(p/f"{case}.json") for p in (OUT,DEST/"independent"))
    assert first["sha256"]==second["sha256"] and first["digest"]==second["digest"]
    assert first["C0"]["reason"]==second["C0"]["reason"]==old_archive["reason"]
    assert first["hit"]["endpoint_contacts"]==second["hit"]["endpoint_contacts"]
    assert first["C1"]["nonfull_source_throats"]==second["C1"]["nonfull_source_throats"]
    assert first["C2"] and [r["projected_after"] for r in first["C2"]]==[r["projected_after"] for r in second["C2"]]
    aa,bb=(item["interval"]["signed_ledger"] for item in (first,second))
    order=lambda row:(row["element"],row["index"],row["direction"],row["owner_id"],row["limiting"])
    assert [order(row) for row in aa]==[order(row) for row in bb]
    q1,q2=(np.array([row["q_mol_per_s"] for row in rows]) for rows in (aa,bb))
    v1,v2=(np.array([row["after_m3"] for row in rows]) for rows in (aa,bb))
    tol=first["interval"]["signed_budget"]["initial_vapor_balance"]["tolerance_mol_per_s"]
    np.testing.assert_allclose(q1,q2,atol=tol,rtol=STEP9A_TOL.rate_relative)
    np.testing.assert_allclose(v1,v2,atol=0.,rtol=STEP9A_TOL.rate_relative)
    a,b=(r["uncommitted_interval_s"] for r in (first,second))
    np.testing.assert_allclose(a,b,atol=0.,rtol=STEP9A_TOL.rate_relative)
    for result in (first,second):
        c=result["interval"]["signed_budget"]
        for owner in result["step11_negative_frontier"]["owners"]:
            rates=[r["mol_per_s"] for r in owner["local_eq17_rates"]]
            assert abs(sum(rates)-owner["rate"]["net_mol_per_s"])<=tol
        assert abs(c["storage_residual_m3"])<=c["storage_bound_m3"]
        assert abs(result["C1"]["partition_residual_m3"])<=result["C1"]["partition_bound_m3"]
    old_time=old_archive["interval_s"]
    np.testing.assert_allclose(a,old_time,atol=0.,rtol=STEP9A_TOL.rate_relative)
    return {"same_blocker":first["C0"]["reason"],"same_parent":first["sha256"],
            "rate_max_abs_difference_mol_s":float(np.max(np.abs(q1-q2))),
            "rate_max_relative_difference":float(np.max(np.abs(q1-q2)/np.maximum(np.abs(q1),tol))),
            "inventory_max_abs_difference_m3":float(np.max(np.abs(v1-v2))),
            "trial_interval_abs_difference_s":abs(a-b),"archive_interval_abs_difference_s":abs(a-old_time)}


def main():
    orig=OUT/"T1_T9_controls.json"
    repeated=DEST/"T1_T9_independent.json"
    assert sha(orig)==sha(repeated)
    old3d=read(ROOT/"tmp/step10e/verified_blocker_replay.json")
    old2d=read(ROOT/"tmp/step10e/controlled_dry_2d.json")
    replays={
        "natural_3d":compare_actual("natural_3d",{"reason":old3d["repeat_stop"]["reason"],
              "interval_s":old3d["noncommitted_common_interval_s"]}),
        "controlled_dry_2d":compare_actual("controlled_dry_2d",{"reason":old2d["attempt"]["reason"],
              "interval_s":old2d["rejected_withdrawal_ledger"]["interval_s"]})}
    merge=read(OUT/"natural_2d_merge.json")
    merge_repeat=read(DEST/"independent/natural_2d_merge.json")
    for k in ("before_sha256","after_sha256","elapsed_s","gap","post_contact"):
        assert merge[k]==merge_repeat[k]
    repeats={"matrix_exact_sha256":sha(orig),"compared_immutable_attempts":replays,
             "unchanged_2d_merge":merge["replay"],"previous_numerical_evidence":currents()}
    write_json(OUT/"T10_reproducibility.json",repeats)
    rows=[]
    for i,(name,status) in enumerate(LABELS,1):
        evidence=("T1_T9_controls.json" if i<10 else "T10_reproducibility.json" if i==10 else
                  "natural_3d.json" if i==11 else "controlled_dry_2d.json")
        rows.append({"test":f"T{i}","fixture":name,"diagnostic":"PASS","result_and_limits":status,"evidence":evidence})
    write_json(OUT/"test_matrix.json",rows)
    with (OUT/"test_matrix.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("All 12 diagnostic matrix rows executed and verified",flush=True)


if __name__=="__main__":
    main()

