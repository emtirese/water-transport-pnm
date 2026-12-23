"""Angle sensitivity with reference sigma, and a labelled dry-channel control."""
from dataclasses import asdict
from unittest.mock import patch

import openpnm as op

from step12c_baseline import REFERENCES,read
from step10e_entry import DEST,reference_parent
from step10_cases import model,rates
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once,load_signed_checkpoint
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE,FOLDER,negative_frontier,sensitivity,write_json
from openpnm_project.steps.reduced_capillary_pressure import calculate_reduced_capillary_pressure
from openpnm_project.steps.reduced_bidirectional_events import plan_signed_interval
from openpnm_project.steps.reduced_retraction import apply_withdrawal


def controlled_sensitivity(sigmas):
    pn,_,state,channel=model([[0,1],[0,2],[1,3],[2,3],[0,3]],
                             pressures=[8500,8500,4000,4000,5000],partial={3:.5},active=[3])
    output={}
    for sigma in sigmas:
        cap=calculate_reduced_capillary_pressure(pn,{"fluid":{"surface_tension_n_per_m":sigma},
                                                "gdl":{"contact_angle_deg":120}},
                                                source_pores=[],channel_pores=[])
        bound=rates(pn,cap,state,channel,[0,0,0,-1e-8])
        for key in ("network","state","capillary"):
            del bound[key]
        rows=sensitivity(pn,state,cap,bound,bound["vapor"][d.mb.G])
        assert all(row["same_order_as_45_deg"] for row in rows)
        assert all([c["entry_throat"] for c in row["ordered_candidates"]]==[2,3,4] for row in rows)
        output[str(sigma)]={"geometry":"controlled frontier with an exact tie","records":rows}
    write_json(DEST/"capillary_sensitivity.json",output)
    op.Workspace().close_project(pn.project)


def dry_channel_control():
    folder=REFERENCES["2d"]
    out=folder/FOLDER/"controlled_dry_channel"
    with d.reference_session(folder) as (inputs,initial):
        source,parent=reference_parent(folder,inputs,initial)
        old=inputs["boundary"]["channel_log_xb"]
        condition={"channel_log_xb_original":old,"channel_log_xb_control":0.0,"channel_rh_control":0.,
                   "source_parent_sha256":d._sha(source),"method":"change channel vapor composition only",
                   "drainage":asdict(DRAINAGE),"controlled_not_natural":True}
        controlled={**inputs,"boundary":{**inputs["boundary"],"channel_log_xb":0.},
                    "provenance":{**inputs["provenance"],"step10e_controlled_override":condition}}
        root={**parent,"sequence":0,"anchor":{**parent["anchor"],"step10e_control":condition},
              "rate":None,"transition":None,"parent_digest":None}
        origin=d.save_checkpoint(out/"parent_0000.json",root)
        state,pending,rate=d._refresh(controlled,root["state"],root["pending"],d._digest(root))
        state_with_rate={**root,"state":state,"pending":pending,"rate":rate}
        frontier=negative_frontier(controlled,state_with_rate)
        trial=continue_signed_once(controlled,root,drainage=DRAINAGE)
        data={"condition":condition,"parent":str(origin.resolve()),"parent_sha256":d._sha(origin),
              "frontier":frontier,"status":trial["status"]}
        if trial["status"]=="accepted":
            child=trial["checkpoint"]
            path=d.save_checkpoint(out/"event_0001.json",child)
            assert d._digest(load_signed_checkpoint(path,controlled,root))==d._digest(child)
            data.update(checkpoint=str(path.resolve()),sha256=d._sha(path),transition=child["transition"])
        else:
            assert d._digest(root)==trial["parent_digest"]
            data["attempt"]=trial
            if trial["reason"]=="remaining_contact_has_no_supported_full_source":
                plan=plan_signed_interval(controlled["network"],state,controlled["capillary"],pending,
                                         d._rate_inputs(controlled,rate),DRAINAGE,controlled["vapor"][d.mb.G])
                proposed=apply_withdrawal(state,plan["retreat"],plan["withdrawal_stages"],plan["interval"],
                                          shared_clock=True)
                data["rejected_withdrawal_ledger"]={k:v for k,v in proposed.items() if k!="inventories"}
        write_json(out/"controlled_result.json",data)
        write_json(DEST/"controlled_dry_2d.json",data)
        print("Controlled dry 2D",trial["status"],trial.get("reason"),
              "negative owners",0 if not frontier else len(frontier["owners"]),flush=True)


if __name__=="__main__":
    sigmas=set()
    for folder in REFERENCES.values():
        with d.reference_session(folder) as (inputs,_):
            sigmas.update(map(float,inputs["capillary"]["throat.surface_tension"]))
    with patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
         patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError):
        controlled_sensitivity(sorted(sigmas))
        assert not read(DEST/"2d_summary.json")["first_negative"]
        dry_channel_control()

