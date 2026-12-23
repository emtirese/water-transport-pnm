"""Reproduce the natural 3D stop from its saved parent and expose its timed plan."""
from pathlib import Path
from unittest.mock import patch

import openpnm as op

from step12c_baseline import REFERENCES,read,sha
from step10e_entry import DEST,reference_parent
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once,load_signed_checkpoint
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE,FOLDER,write_json
from openpnm_project.steps.reduced_bidirectional_events import plan_signed_interval
from openpnm_project.steps.reduced_event_timing import exact_time
from openpnm_project.steps.reduced_retraction import apply_withdrawal


def main():
    folder=REFERENCES["3d"]
    out=folder/FOLDER
    saved=read(out/"history.json")
    observed=saved["terminal"]
    if observed is None:
        return
    preceding,last=saved["events"][-2:]
    previous_path,path=(Path(r["checkpoint"]) for r in (preceding,last))
    for f,row in zip((previous_path,path),(preceding,last)):
        assert sha(f)==row["sha256"]
    envelope=read(previous_path)
    previous=d._unpack(envelope["checkpoint"])
    assert d._digest(previous)==envelope["sha256"]
    with patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
         patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError):
        with d.reference_session(folder) as (inputs,root):
            reference_parent(folder,inputs,root)
            parent=load_signed_checkpoint(path,inputs,root,parent=previous)
            assert d._digest(parent)==observed["parent_digest"]
            repeated=continue_signed_once(inputs,parent,drainage=DRAINAGE)
            for key in ("status","reason","parent_digest","committed_time_s","evidence"):
                assert repeated[key]==observed[key]
            state,pending,rate=d._refresh(inputs,parent["state"],parent["pending"],d._digest(parent))
            network,cap=inputs["network"],inputs["capillary"]
            plan=plan_signed_interval(network,state,cap,pending,d._rate_inputs(inputs,rate),
                                      DRAINAGE,inputs["vapor"][d.mb.G])
            horizon=plan["interval"]
            trial=apply_withdrawal(state,plan["retreat"],plan["withdrawal_stages"],horizon,shared_clock=True)
            t=observed["evidence"]["throat"]
            start,target=(int(state["throat.invasion_"+k+"_pore"][t]) for k in ("source","target"))
            route={"throat":t,"source":start,"target":target,
                   "throat_liquid_m3":float(state["throat.liquid_volume"][t]),
                   "capacity_m3":float(state["throat.liquid_capacity"][t]),
                   "source_liquid_m3":float(state["pore.liquid_volume"][start]),
                   "target_liquid_m3":float(state["pore.liquid_volume"][target]),
                   "endpoint_contact":state["throat.endpoint_contact"][t].tolist(),
                   "gas_accessible":bool(state["throat.gas_accessible"][t]),
                   "owner_id":int(state["throat.liquid_owner_id"][t])}
            winners=[row for row in plan["timing"]["rows"] if row["limiting"] and
                     exact_time(row["current_stage_deficit_m3"],row["volume_rate_m3_per_s"])==horizon]
            assert winners and trial["ledger"][0]["index"]==start
            data={"checkpoint":str(path),"sha256":sha(path),"repeat_stop":repeated,"last_contact":route,
                  "first_negative":saved["first_negative"],"noncommitted_common_interval_s":float(horizon),
                  "growth_limiters":winners,"withdrawal_plan":[*trial["ledger"]],"clock_at_stop_s":parent["state"]["elapsed_time_s"]}
            assert sha(path)==last["sha256"]
            assert not (out/f"event_{parent['sequence']+1:04}.json").exists()
            write_json(out/"verified_blocker_replay.json",data)
            write_json(DEST/"verified_blocker_replay.json",data)
            print("Reproduced",observed["reason"],"throat",t,"planned interval",float(horizon),flush=True)


if __name__=="__main__":
    main()

