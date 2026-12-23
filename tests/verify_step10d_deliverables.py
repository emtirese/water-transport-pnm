"""Save only isolated signed tests and replay existing growth intervals."""
import csv
import json
from unittest.mock import patch

import openpnm as op

from step12c_baseline import ROOT,REFERENCES,sha,write
from verify_step10d_entry import DEST
import verify_step10_deliverables as earlier_reference_replay

from step10d_cases import interrupted_bridge,native_mixed
from test_step10d_approach_a import APPROACH_A
from test_step10d_interrupted import DIRECTIONAL
from test_step10d_signed import stage
from step10_cases import SETTINGS,model,rates
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import FOLDER,continue_signed_once,load_signed_checkpoint
from openpnm_project.steps.reduced_retraction import select_retraction,withdraw_scratch

OUT = REFERENCES["3d"]/"diagnostics"/FOLDER


def gate1_evidence():
    pn,cap,state,ch=model([[0,1],[1,2],[0,2]],pressures=[9000,5000,3500],partial={2:.5},active=[2])
    args=rates(pn,cap,state,ch,[0,0,-1e-8])
    a=select_retraction(**args,drainage=APPROACH_A)
    assert a["displacement_pressure_pa"] is None
    b=select_retraction(**args,drainage=SETTINGS)
    write(OUT/"approach_a_candidate_and_pressure_control.json",d._pack(
          {"capillary_priority":a,"separate_pressure_control":b,
           "without_pressure_withdrawal":withdraw_scratch(**args,drainage=APPROACH_A)}))
    op.Workspace().close_project(pn.project)


def save_event(folder,inputs,root,parent,drainage,result):
    assert result["status"]=="accepted",result
    calculated = result["checkpoint"]
    path = folder/f"event_{calculated['sequence']:04}.json"
    d.save_checkpoint(path,calculated)
    with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError):
        saved=load_signed_checkpoint(path,inputs,root,parent=parent)
    assert d._digest(calculated)==d._digest(saved)
    trace = saved["transition"]
    assert trace["drainage"]["gas_over_liquid_pressure_pa"] is None
    budget = saved["rate"]["budget"]
    report = {"checkpoint":path.relative_to(ROOT).as_posix(),"sha256":sha(path),"parent_digest":saved["parent_digest"],
              "trace":trace,"post_vapor_balance":budget["vapor_balance"],
              "post_attribution_residuals_mol_per_s":budget["attribution_residuals"],"post_eq18_records":budget["records"],
              "post_eq17_rates_mol_per_s":saved["rate"]["vapor"][d.mb.RATE],
              "final_owner_count":saved["state"]["physical_cluster_count"],
              "throat_endpoint_contacts":saved["state"]["throat.endpoint_contact"]}
    write(folder/f"trace_{calculated['sequence']:04}.json",d._pack(report))
    return saved,report


def native_evidence():
    sources = {"mixed":(native_mixed(),APPROACH_A),"interrupted_loop":(interrupted_bridge(loop=True),DIRECTIONAL),
               "blocked_bridge":(interrupted_bridge(loop=False),DIRECTIONAL)}
    result = {}
    for name,((inputs,root),drainage) in sources.items():
        folder = OUT/name
        origin=d.save_checkpoint(folder/"parent_0000.json",root)
        outcome=continue_signed_once(inputs,root,drainage=drainage)
        if outcome["status"]=="blocked":
            assert name=="blocked_bridge"
            assert outcome["parent_digest"]==d._digest(root)
            payload=json.loads(origin.read_text(encoding="utf-8"))
            restored=d._unpack(payload["checkpoint"])
            assert d._digest(restored)==payload["sha256"]
            repeat=continue_signed_once(inputs,restored,drainage=drainage)
            assert d._digest(repeat)==d._digest(outcome)
            assert not list(folder.glob("event_*.json"))
            write(folder/"blocked_attempt.json",d._pack(outcome))
            result[name]={"parent":origin.relative_to(ROOT).as_posix(),"parent_sha256":sha(origin),
                          "retry_equivalent":True,"blocked":outcome}
        else:
            saved,trace=save_event(folder,inputs,root,root,drainage,outcome)
            record = {"parent":origin.relative_to(ROOT).as_posix(),"parent_sha256":sha(origin),"events":[trace]}
            child=outcome["checkpoint"]
            resumed=continue_signed_once(inputs,saved,drainage=drainage)
            uninterrupted=continue_signed_once(inputs,child,drainage=drainage)
            assert d._digest(resumed)==d._digest(uninterrupted)
            record["next_replay_status"] = resumed["status"]
            if name=="interrupted_loop":
                _,terminal=save_event(folder,inputs,root,saved,drainage,resumed)
                record["events"].append(terminal)
            result[name]=record
        op.Workspace().close_project(inputs["network"].project)
    return result


def event_table(result):
    fields = ["fixture","status","limit","before_s","after_s","throat","gas_entry_pore","throat_before_m3",
              "requested_withdrawal_m3","stored_throat_after_m3","contacts_after","owner_result"]
    rows = []
    for case in ("mixed","interrupted_loop"):
        for accepted in result[case]["events"]:
            trace = accepted["trace"]
            row = next(r for r in trace["ledger"] if r["direction"]=="retraction")
            is_throat = row["element"]=="throat"
            rows.append(dict(fixture=case,status="accepted",limit="/".join(r["direction"] for r in trace["ledger"] if r["limiting"]),
                before_s=trace["before_s"],after_s=trace["after_s"],throat=row["index"] if is_throat else "",
                gas_entry_pore=row["gas_pore"],throat_before_m3=row["before_m3"] if is_throat else "",
                requested_withdrawal_m3=row["requested_withdrawal_m3"],stored_throat_after_m3=row["after_m3"] if is_throat else "",
                contacts_after=accepted["throat_endpoint_contacts"][row["index"]].tolist() if is_throat else "",
                owner_result=f"{accepted['final_owner_count']} physical owners"))
    blocked = result["blocked_bridge"]["blocked"]
    row=blocked["interrupted_candidates"][0]
    rows.append(dict(fixture="blocked_bridge",status=blocked["reason"],limit="rejected growth interval",
                     before_s=0.,after_s=0.,throat=row["index"],gas_entry_pore=row["gas_pore"],
                     throat_before_m3=row["inventory_m3"],requested_withdrawal_m3=row["requested_withdrawal_m3"],
                     stored_throat_after_m3=row["inventory_m3"],contacts_after=row["endpoint_contact"],
                     owner_result="unchanged; scratch onset would split retreating owner"))
    with (OUT/"interrupted_event_table.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
         patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError), \
         patch.object(earlier_reference_replay,"DEST",DEST):
        earlier_reference_replay.references()
        gate1_evidence()
        independent={name:stage(*variants)["trace"] for name,variants in
                     {"growth_first":(.75,.75),"retraction_first":(.25,.25),"exact_tie":(.5,.5)}.items()}
        write(OUT/"prescribed_signed_cases.json",d._pack(independent))
        outcome=native_evidence()
        write(DEST/"controlled.json",d._pack(outcome))
        event_table(outcome)
    print("Saved controlled mixed-sign, interrupted-loop and blocked-bridge evidence",flush=True)

