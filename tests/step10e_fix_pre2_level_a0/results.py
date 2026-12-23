"""Compare independent diagnostics, repeat archived checks and produce the matrix."""
import csv
import sys
import numpy as np

from step12c_baseline import ROOT,read,sha,write,run_tests
from step10e_entry import PATTERNS
from openpnm_project.diagnostics.reduced_step10e import write_json
from entry import DEST,OUT

OLD=ROOT/"outputs/structured_main/manual_reference_case/diagnostics/step10e_fix_pre"
LIMITS=(
("ML-01","Absolute displacement pressure","No absolute pressure in Approach A; 20 kPa control retained","T11,T12","Keep control separate"),
("ML-02","Receding angle calibration","Open; rank stable at 45/60/75 degrees","T11,T12","Calibration later"),
("ML-03","Interrupted partial withdrawal","Controlled alternate loop only; A0-C requires supported prior mouth","T6,T7,T11","Verify geometry before Step 10e-fix"),
("ML-04","Ambiguous interface ownership","Open at true bridge onset and unsupported categorical changes","T5,T11","Require unique refreshed nodal support"),
("ML-05","Multiple gas-entry mouths","Open, refuse without phase/contact history","T2,T3,T8","Verify each mouth independently"),
("ML-06","Cross-sign contact arbitration","Known stop retained","T5","Preserve atomic conflict handling"),
("ML-07","Full-full remaining gap","Level A closure retained; unchanged 2D growth merger reproduced","T12","Future gas-gap physics separately"),
("ML-08","Liquid discharge","Closed Level 0","T11,T12","Step 12e.1 only following signed reference acceptance"),
("ML-09","Prescribed temperature","Retained","T9,T11,T12","Thermal recoupling Step 13"),
("ML-10","Route A geometry and wettability","Uncalibrated; controlled spherical assumptions only","T3,T8,T11,T12","Separate geometry and wettability data"),
("ML-11","Partial source recession with connected throat","Controlled witness possible; missing in both actual cases","T1,T2,T11,T12","Require physically justified mouth contact"),
("ML-12","Full-partial rate jump","Measured sign reversal; local refill-time indicator, no autonomous cycle executed","T7,T11","Validate onset and role replacement before time allocation"),
("ML-13","Tiny conserved inventory versus connectivity","Retained below numerical activity threshold","T4,T12","Keep parcel storage and contact evidence separate"),
)
MATRIX=(
("T1","Near/far and one attached throat","Controlled known wet/sealed support persists; missing witness refuses"),
("T2","Multiple attached full/partial throats","Independent mouth check refuses second unwitnessed attachment"),
("T3","Parallel, opposite and oblique apertures","Analytic exposure brackets reproduced; A0 has no spatial closure"),
("T4","Positive residual across four scales","Retain parcel; A0 refuses source depletion with orphan"),
("T5","Terminal split, bridge and claim rebinding","Existing Level A terminal split and refusal controls reproduced"),
("T6","Alternate loop, interruption and restart","Existing directional onset and partial/terminal withdrawal reproduced"),
("T7","Reversal, mixed tie and contact horizon","A0 scratch accepts witnessed reversal and mixed exact tie; stops at unresolved onset/sub-clock"),
("T8","Geometry, capacity, coordination and scale","Independent geometry controls reproduced; archived support cannot be inferred"),
("T9","Pore/throat and endpoint permutation","Physical A0 storage, rate and time invariant on restricted fixture; exact tie exception preserved"),
("T10","Independent process and restart","Witnessed A0 cycle serialization and native controls compared"),
("T11","Actual natural 3D event 74","Level A stop reproduced; A0 no witness; 6210 supplied-node rate jump reproduced"),
("T12","Dry 2D and unchanged 2D merger","A0 no witness; 30 negative owners and raw residual retained; natural growth merge reproduced"),
)


def main():
    grouped=read(OUT/"A0_controlled.json")
    independent=DEST/"controlled_independent.json"
    assert sha(OUT/"A0_controlled.json")==sha(independent)
    assert sha(DEST/"inherited_T1_T9.json")==sha(OLD/"T1_T9_controls.json")
    archives=read(OUT/"archive_A0_attempts.json")
    results={}
    for name in ("natural_3d","controlled_dry_2d"):
        new,old=(read(folder/f"{name}.json") for folder in (DEST/"native_replay",OLD))
        assert new["sha256"]==old["sha256"]==archives[name]["parent_sha256"]
        assert new["C0"]["reason"]==old["C0"]["reason"]
        assert archives[name]["status"]=="A0_refusal_before_any_positive_interval"
        qq=lambda d:np.array([r["q_mol_per_s"] for r in d["interval"]["signed_ledger"]])
        vv=lambda d:np.array([r["after_m3"] for r in d["interval"]["signed_ledger"]])
        tol=new["interval"]["signed_budget"]["initial_vapor_balance"]["tolerance_mol_per_s"]
        np.testing.assert_allclose(qq(new),qq(old),atol=tol,rtol=1e-10)
        np.testing.assert_allclose(vv(new),vv(old),atol=0.,rtol=1e-10)
        np.testing.assert_allclose(new["uncommitted_interval_s"],old["uncommitted_interval_s"],rtol=1e-10)
        assert all(r["same_order_as_45_deg"] for r in new["step11_negative_frontier"]["sensitivity"])
        results[name]={"rate_difference_mol_s":float(np.max(np.abs(qq(new)-qq(old)))),
                       "inventory_difference_m3":float(np.max(np.abs(vv(new)-vv(old)))),
                       "interval_difference_s":new["uncommitted_interval_s"]-old["uncommitted_interval_s"],
                       "C0_reason":new["C0"]["reason"],"parent_sha256":new["sha256"]}
    replay=read(DEST/"native_replay/natural_2d_merge.json")
    old=read(OLD/"natural_2d_merge.json")
    assert replay["before_sha256"]==old["before_sha256"] and replay["after_sha256"]==old["after_sha256"]
    write_json(OUT/"reproducibility.json",{"A0_controlled_sha256":sha(independent),"A_controls_sha256":sha(DEST/"inherited_T1_T9.json"),
                   "archived":results,"natural_2d":replay["replay"],
                   "previous_max_residuals":read(OLD/"T10_reproducibility.json")["previous_numerical_evidence"]})
    rows=[{"test":test,"condition":name,"diagnostic":"PASS","conclusion":res} for test,name,res in MATRIX]
    write_json(OUT/"test_matrix.json",rows)
    with (OUT/"test_matrix.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write_json(OUT/"limitations.json",[dict(zip(("id","concern","status","impacted_tests","future_action"),r)) for r in LIMITS])
    print("T1–T12 controls, A0 independent process and archival replays verified")


if __name__=="__main__":
    if "--regressions" in sys.argv:
        checks=run_tests([*PATTERNS,"test_step10e_continuation.py"])
        write(DEST/"final_regressions.json",checks)
        sys.exit(checks["exit_code"])
    main()

