"""Run Step 10e bounded reference batches and replay from a saved event."""
import argparse
import csv
import json
import math
import shutil
import time
from unittest.mock import patch

import numpy as np
import openpnm as op

from step12c_baseline import REFERENCES,read
from step10e_entry import DEST,reference_parent
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once
from openpnm_project.diagnostics.reduced_step10e import Continuation,DRAINAGE,FOLDER,Limits,summarize_state,write_json
from openpnm_project.steps.reduced_physical_liquid_state import STEP9A_TOL


def compare(saved, fresh):
    a,b = saved["state"],fresh["state"]
    for key in ("pore.liquid_owner_id","throat.liquid_owner_id","pore.full","throat.full",
                "throat.endpoint_contact","throat.gas_accessible"):
        np.testing.assert_array_equal(a[key],b[key])
    for key in ("pore.liquid_volume","throat.liquid_volume"):
        np.testing.assert_allclose(a[key],b[key],atol=0.,rtol=STEP9A_TOL.rate_relative)
    ta,tb = saved["transition"],fresh["transition"]
    np.testing.assert_allclose([ta["interval_s"],ta["after_s"]],[tb["interval_s"],tb["after_s"]],
                              rtol=STEP9A_TOL.rate_relative,atol=0.)
    assert [(r["element"],r["index"],r["direction"],r["owner_id"],r["limiting"]) for r in ta["ledger"]]==[
            (r["element"],r["index"],r["direction"],r["owner_id"],r["limiting"]) for r in tb["ledger"]]
    assert [r["claims"] for r in saved["pending"]]==[r["claims"] for r in fresh["pending"]] or \
           [[(c["kind"],c["id"],c["owner_id"]) for c in r["claims"]] for r in saved["pending"]]==[
            [(c["kind"],c["id"],c["owner_id"]) for c in r["claims"]] for r in fresh["pending"]]
    for key in ("growth_contacts","lost_contacts","growth_owner_remap"):
        assert ta[key]==tb[key]
    assert a["lineage"]==b["lineage"]
    xv,yv=(c["rate"]["vapor"] for c in (saved,fresh))
    tol=max(c["rate"]["budget"]["vapor_balance"]["tolerance_mol_per_s"] for c in (saved,fresh))
    np.testing.assert_allclose(xv[d.mb.X],yv[d.mb.X],atol=STEP9A_TOL.potential_absolute,rtol=0)
    np.testing.assert_allclose(xv[d.mb.RATE],yv[d.mb.RATE],atol=tol,rtol=STEP9A_TOL.rate_relative)
    return {"potential_max_abs_difference":float(np.max(np.abs(xv[d.mb.X]-yv[d.mb.X]))),
            "rate_max_abs_difference_mol_s":float(np.max(np.abs(xv[d.mb.RATE]-yv[d.mb.RATE])))}


def replay(runner):
    files=sorted(runner.folder.glob("event_*.json"))
    if not files:
        assert runner.terminal is not None
        trial=continue_signed_once(runner.inputs,runner.parent,drainage=DRAINAGE)
        assert trial["status"]=="blocked" and trial["reason"]==runner.terminal["reason"]
        return {"source":str(runner.origin_path),"status":"same_blocked_reason","reason":trial["reason"]}
    first=runner.load(files[0],runner.origin_path,runner.parent)
    if len(files)==1:
        fresh=continue_signed_once(runner.inputs,runner.parent,drainage=DRAINAGE)
        assert fresh["status"]=="accepted"
        return {"source":str(runner.origin_path),"target":str(files[0]),"status":"reproduced",**compare(first,fresh["checkpoint"])}
    second=runner.load(files[1],files[0],first)
    fresh=continue_signed_once(runner.inputs,first,drainage=DRAINAGE)
    assert fresh["status"]=="accepted"
    return {"source":str(files[0]),"target":str(files[1]),"status":"reproduced",**compare(second,fresh["checkpoint"])}


def extension_allowed(history,first_negative):
    return not first_negative and not any(r["grown_contacts"] or r["lost_contacts"] or
                                         r["merged_owners"] or r["split_owners"] for r in history)


def cumulative(history):
    fields=("growth_m3","withdrawal_m3","generated_mol","vapor_outlet_mol","signed_owner_phase_mol",
            "stored_liquid_change_mol","vapor_integral_residual_mol","vapor_integral_bound_mol",
            "stored_change_m3","storage_residual_m3","storage_bound_m3")
    result={name:math.fsum(r[name] for r in history) for name in fields}
    vapor_residual=result["vapor_integral_residual_mol"]
    assert abs(vapor_residual)<=result["vapor_integral_bound_mol"]
    assert abs(result["storage_residual_m3"])<=result["storage_bound_m3"]
    scope=math.fsum(abs(r["generated_mol"])+abs(r["vapor_outlet_mol"])+abs(r["stored_liquid_change_mol"])
                    for r in history)
    result["vapor_residual_normalized_by_gross_water_movement"]=vapor_residual/scope if scope else 0.
    return result


def summarize(dim,runner,initial,stop,calls):
    rows = runner.history
    attempts={p.name:read(p) for p in sorted((runner.folder/"attempts").glob("*.json"))}
    batches={p.name:read(p) for p in sorted((runner.folder/"batches").glob("*.json"))}
    record={"case":dim,"configuration":runner.config,"baseline":initial,"events":rows,
            "attempts":attempts,"batches":batches,"stop":stop,"accepted_count":len(rows),
            "fresh_calls":calls,"first_negative":runner.first_negative,"terminal":runner.terminal,
            "cumulative":cumulative(rows),"last_checkpoint":str(runner.current_path.resolve()),
            "last_checkpoint_sha256":d._sha(runner.current_path)}
    replay_started=time.monotonic()
    record["replay"]=replay(runner) if rows or runner.terminal else {"status":"no_attempt"}
    record["replay"]["seconds"]=time.monotonic()-replay_started
    if runner.first_negative:
        n=runner.first_negative["sequence"]
        record["first_negative"]["next_observed"]=next((r["limiting_stages"] for r in rows if r["sequence"]==n+1),None)
    classification = ("BLOCKED" if runner.terminal else "PASS" if
                      runner.first_negative and any(r["withdrawal_m3"]>0 for r in rows) and
                      any(r["grown_contacts"] or r["lost_contacts"] for r in rows) else "CONDITIONAL PASS")
    record["classification"]=classification
    write_json(runner.folder/"history.json",record)
    write_json(DEST/f"{dim}_summary.json",{k:v for k,v in record.items() if k not in ("events","attempts")})
    columns=["sequence","elapsed_s","interval_s","liquid_m3","owners","pending_events","live_claims","growth_m3",
             "withdrawal_m3","stored_change_m3","local_condensation_mol_s","local_evaporation_mol_s",
             "generated_mol","vapor_outlet_mol","signed_owner_phase_mol","vapor_integral_residual_mol",
             "storage_residual_m3","storage_bound_m3","solver_calls","limiting_stages","signs"]
    with (runner.folder/"history.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row,"limiting_stages":json.dumps(row["limiting_stages"]),"signs":json.dumps(row["signs"])})
    print(dim,classification,stop,"accepted",len(rows),"cumulative",record["cumulative"],flush=True)


def run(dim, maximum, runtime, pseudo_time):
    folder=REFERENCES[dim]
    original=op.algorithms.FickianDiffusion.run
    native=0

    def counted(self,*args,**kwargs):
        nonlocal native
        native+=1
        return original(self,*args,**kwargs)

    with d.reference_session(folder) as (inputs,initial):
        path,parent=reference_parent(folder,inputs,initial)
        origin=read(DEST/"entry.json")["references"][dim]
        assert d._sha(path)==origin["sha256"] and d._digest(parent)==origin["digest"]
        runner=Continuation(inputs,initial,path,parent,folder/FOLDER)
        targets=sorted(set(min(n,maximum) for n in (5,25,50,75,100)))
        stop="configured_event_limit"
        for target in targets:
            if len(runner.history)>=target:
                continue
            if target>25 and not extension_allowed(runner.history,runner.first_negative):
                break
            if target>25:
                measured=math.fsum(r["attempt_seconds"] for r in runner.history)/len(runner.history)
                file_size=runner.current_path.stat().st_size
                remaining_storage=(target-len(runner.history))*file_size
                remaining_runtime=(target-len(runner.history))*measured
                if remaining_storage>shutil.disk_usage(runner.folder).free/2 or remaining_runtime>runtime:
                    stop="extension_resource_budget"
                    write_json(runner.folder/"extension_budget.json",{"target_count":target,
                            "estimated_storage_bytes":remaining_storage,"estimated_solver_seconds":remaining_runtime,
                            "available_storage_bytes":shutil.disk_usage(runner.folder).free,"batch_runtime_limit_s":runtime})
                    break
            limits=Limits(target,runtime,pseudo_time)
            print(dim,"batch to",target,"runtime cap",runtime,"pseudo-time cap",pseudo_time,flush=True)
            with patch.object(op.algorithms.FickianDiffusion,"run",counted), \
                 patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
                 patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError):
                stop=runner.advance(limits,counter=lambda:native)
            if stop!="configured_event_limit":
                break
            if target==5:
                write_json(runner.folder/"smoke_gate.json",{"status":"PASS","accepted_count":len(runner.history),
                           "checkpoint":str(runner.current_path),"sha256":d._sha(runner.current_path),
                           "native_solves":native})
        summarize(dim,runner,summarize_state(inputs,parent),stop,native)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("case",choices=tuple(REFERENCES))
    cli.add_argument("--max-events",type=int,default=100,choices=range(1,101),metavar="1..100")
    cli.add_argument("--runtime-per-batch",type=float,default=300.)
    cli.add_argument("--pseudo-time",type=float)
    args=cli.parse_args()
    run(args.case,args.max_events,args.runtime_per_batch,args.pseudo_time)

