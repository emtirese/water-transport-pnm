"""Fresh immutable C0 replay and alternative diagnostics on actual Route A cases."""
from pathlib import Path
import math
from unittest.mock import patch

import numpy as np
import openpnm as op

from step12c_baseline import ROOT,REFERENCES,read,sha
from step10e_entry import reference_parent
from run_step10e_references import compare
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once,load_signed_checkpoint
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE,FOLDER,negative_frontier,summarize_state,write_json
from openpnm_project.steps.reduced_bidirectional_events import (
    audit_signed_interval,plan_signed_interval,release_interrupted_contacts)
from openpnm_project.steps.reduced_growth_continuation import GrowthBlocked,apply_growth_plan
from openpnm_project.steps.reduced_capillary_competition import reconcile_after_contact
from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state
from openpnm_project.steps.reduced_pending_events import refresh_pending
from openpnm_project.steps.reduced_retraction import apply_withdrawal
from closure import event_bracket,exposure,geometry_on_network,inventory_scale,shadow_graph

DEST = ROOT/"tmp/step10e_fix_pre"
OUT = REFERENCES["3d"]/"diagnostics/step10e_fix_pre"


def unpack(path):
    payload=read(path)
    state=d._unpack(payload["checkpoint"])
    assert d._digest(state)==payload["sha256"]
    return state


def snapshot(inputs,state,pv,tv,contact=None,partitions=()):
    net=inputs["network"]
    po,to,src,dst=[state[key].copy() for key in ("pore.liquid_owner_id","throat.liquid_owner_id",
                                                "throat.invasion_source_pore","throat.invasion_target_pore")]
    po[pv==0]=-1
    to[tv==0]=-1
    for component in partitions:
        po[component["pores"]]=to[component["throats"]]=component["owner"]
    contact=(state["throat.endpoint_contact"] if contact is None else contact).copy()
    contact &= (tv>0)[:,None] & (pv[net.conns]>0)
    isolated=(tv>0)&~contact.any(axis=1)
    inactive=~contact.any(axis=1)
    src[inactive]=dst[inactive]=-1
    return build_evolution_state(inputs["network"],{**state,"pore.liquid_volume":pv,
            "throat.liquid_volume":tv},inputs["capillary"],pore_owner=po,throat_owner=to,
            endpoint_contact=contact,source_pore=src,target_pore=dst,
            isolated=isolated,active_equilibrium_mask=state[d.mb.ACTIVE],
            prospective_nucleus_ids=state["pore.prospective_nucleus_id"])


def interval_check(inputs,state,plan,decline):
    net,cap=inputs["network"],inputs["capillary"]
    tv,pv=(decline["inventories"][k] for k in ("throat","pore"))
    after={**state,"pore.liquid_volume":pv.copy(),"throat.liquid_volume":tv.copy()}
    ledger=[{**r,"direction":"retraction","requested_signed_m3":-r["requested_withdrawal_m3"],
             "stored_signed_m3":r["signed_storage_change_m3"],"roundoff_bound_m3":r["local_bound_m3"]}
            for r in decline["ledger"]]
    growth=None
    if plan["timing"] is not None:
        growth=apply_growth_plan(net,state,cap,{**plan["timing"],"initial_vapor_balance":None},
                                 plan["growth_events"],contact_policy=reconcile_after_contact,
                                 shared_interval=plan["interval"])
        for r in growth["ledger"]:
            after[r["element"]+".liquid_volume"][r["index"]]=r["after_m3"]
            ledger.append({**r,"direction":"growth","requested_signed_m3":r["credited_m3"],
                           "stored_signed_m3":r["stored_delta_m3"],"roundoff_bound_m3":r["local_roundoff_bound_m3"]})
    dt=float(plan["interval"])
    check=audit_signed_interval(state,after,plan["retreat"]["budget"],ledger,dt)
    raw=math.fsum(r["net_mol_per_s"] for r in plan["retreat"]["budget"]["records"])
    independently_integrated=raw*dt*d.mb.WATER_MOLAR_MASS_KG_PER_MOL/inputs["water_density_kg_per_m3"]
    independent_error=check["net_stored_m3"]-independently_integrated
    assert abs(independent_error)<=check["storage_bound_m3"]
    return {"signed_budget":check,"independent_integral_m3":independently_integrated,
            "independent_residual_m3":independent_error,"limiting_growth":[] if growth is None else
            [r for r in growth["ledger"] if r["limiting"]],"signed_ledger":ledger}


def geo_rows(inputs,state,decline):
    net,cap=inputs["network"],inputs["capillary"]
    results=[]
    for row in decline["ledger"]:
        if row["element"]!="pore":
            continue
        p=row["index"]
        for t in np.flatnonzero(np.any((net.conns==p)&state["throat.endpoint_contact"],axis=1)):
            for mode in ("circle_on_sphere","mouth_halfway_between_centers"):
                axial=None
                if mode=="mouth_halfway_between_centers":
                    a,b=net.conns[t]
                    axial=np.linalg.norm(net.coords[a]-net.coords[b])/2
                geo=geometry_on_network(net,state,p,row["gas_pore"],int(t),cap["throat.diameter"][t],axial_offset=axial)
                before=state["throat.endpoint_contact"][t].tolist()
                withdrawn=row["requested_withdrawal_m3"]
                results.append({"pore":p,"throat":int(t),"owner":row["owner_id"],"variant":mode,"old_flags":before,
                     "geometry":geo,"projected_after":exposure(geo,withdrawn),
                     "provisional_times":event_bracket(geo,row["withdrawal_rate_m3_per_s"],decline["interval_s"],
                                                       decline["interval_s"],state["elapsed_time_s"]),
                     "inventory_scale":inventory_scale(float(state["throat.liquid_volume"][t]),
                                                       float(state["throat.liquid_capacity"][t])),
                     "hydraulic_status":"unresolved; geometry is an exposure surrogate"})
    return results


def alternative_6210(inputs,parent,state,pending,rate,plan):
    net,cap=inputs["network"],inputs["capillary"]
    row=next(r for r in plan["retreat"]["candidates"] if r["element"]=="throat" and r["index"]==6210)
    assert row["reason"]=="admissible" and not all(row["endpoint_contact"])
    q=next(r["net_m3_per_s"] for r in rate["budget"]["records"] if r["identity_id"]==row["owner_id"] and
           r["identity_kind"]=="physical_owner")
    try:
        release_interrupted_contacts(net,cap,state,pending,DRAINAGE,plan,[row])
    except GrowthBlocked as exc:
        onset={"status":"unsupported","reason":exc.reason,"evidence":exc.evidence}
    else:
        raise AssertionError("This source-only full throat must not use a two-contact onset")
    tv=state["throat.liquid_volume"].copy()
    old=float(tv[6210])
    tv[6210]=np.nextafter(old,0.)
    # This is a separate prescribed nearby morphology, not a zero-mass
    # onset or a calculation advancing the archived state.
    trial=snapshot(inputs,state,state["pore.liquid_volume"],tv)
    new_state,_,new_rate=d._refresh(inputs,trial,[],d._digest(parent))
    rec=next(r for r in new_rate["budget"]["records"] if r["identity_id"]==7097 and r["identity_kind"]=="physical_owner")
    affected=[]
    for event in pending:
        if event["candidate_throat_id"]==6210:
            fresh=refresh_pending(net,new_state,cap,event,allow_revalidation=True)
            affected.append({"event":event["event_id"],"before":event["stage"],"after":fresh["stage"],
                             "old_claims":event["claims"],"trial_claims":fresh["claims"]})
    return {"candidate":row,"time_to_empty_at_parent_rate_s":old/-q,"onset":onset,
            "probe_kind":"one-ULP prescribed partially filled conduit; no interval or ledger credit",
            "committed":False,"prescribed_volume_change_m3":float(tv[6210])-old,
            "probe_gas_accessible":bool(new_state["throat.gas_accessible"][6210]),
            "probe_owner":rec,"probe_interface_rates":[{"pore":i,"q_mol_s":float(new_rate["vapor"][d.mb.RATE][i])}
                                                       for i in rec["interface_ids"]],
            "probe_vapor_balance":new_rate["budget"]["vapor_balance"],
            "probe_attribution_residuals_mol_s":new_rate["budget"]["attribution_residuals"],
            "probe_solves":new_rate["fickian_solves"],"claim_preview":affected}


def evaluate_case(name,inputs,parent,path,expected,audit_throat):
    net,cap=inputs["network"],inputs["capillary"]
    digest=d._digest(parent)
    old_sha=sha(path)
    c0=continue_signed_once(inputs,parent,drainage=DRAINAGE)
    assert c0["status"]=="blocked" and c0["reason"]==expected["reason"]
    assert c0["evidence"]["throat"]==audit_throat and c0["parent_digest"]==digest
    assert d._digest(parent)==digest and sha(path)==old_sha
    state,pending,rate=d._refresh(inputs,parent["state"],parent["pending"],digest)
    plan=plan_signed_interval(net,state,cap,pending,d._rate_inputs(inputs,rate),DRAINAGE,inputs["vapor"][d.mb.G])
    scratch=apply_withdrawal(state,plan["retreat"],plan["withdrawal_stages"],plan["interval"],shared_clock=True)
    t=audit_throat
    i,j=(int(state["throat.invasion_"+k+"_pore"][t]) for k in ("source","target"))
    decline=next(r for r in scratch["ledger"] if r["element"]=="pore" and r["index"]==i)
    tv,pv=(scratch["inventories"][k] for k in ("throat","pore"))
    c1=shadow_graph(net,state,pv,tv)
    try:
        snapshot(inputs,state,pv,tv)
    except ValueError as exc:
        assert "full source" in str(exc)
        c1["native_level_a_refusal"]=str(exc)
    else:
        raise AssertionError("Full-source standard validator unexpectedly accepted C1")
    c1["topology_scope"]="withdrawal-only shadow; the separate signed budget also accounts for all growth"
    c1["status"]="inventory_retained_but_not_accepted_by_current_Level_A"
    c1["claims_require_revalidation"]=[e for e in pending if e["source_pore_id"]==i or e["target_pore_id"]==i]
    c2=geo_rows(inputs,state,scratch)
    local_ids=list(dict.fromkeys([*decline["gas_path_pores"],i,j]))
    local_edges=[{"throat":int(edge),"pores":net.conns[edge].tolist()}
                 for edge in np.flatnonzero(np.all(np.isin(net.conns,local_ids),axis=1))]
    hit={"throat":t,"owner":int(state["throat.liquid_owner_id"][t]),"source":i,"target":j,
         "source_volume_before_m3":float(state["pore.liquid_volume"][i]),"source_volume_after_trial_m3":float(pv[i]),
         "target_volume_m3":float(state["pore.liquid_volume"][j]),"throat_scale":inventory_scale(
             float(state["throat.liquid_volume"][t]),float(state["throat.liquid_capacity"][t])),
         "endpoint_contacts":state["throat.endpoint_contact"][t].tolist(),
         "gas_accessible":bool(state["throat.gas_accessible"][t]),"gas_entry":decline}
    saved_rates=negative_frontier(inputs,{**parent,"state":state,"rate":rate,"pending":pending})
    stats={"archived_path":str(path),"sha256":old_sha,"digest":digest,"elapsed_s":state["elapsed_time_s"],
           "geometry_shape":[net.Np,net.Nt],"gas_pressure_range_pa":[float(np.min(rate["vapor"]["pore.pressure_pa"])),
                                                                     float(np.max(rate["vapor"]["pore.pressure_pa"]))],
           "temperature_range_k":[float(np.min(rate["vapor"]["pore.temperature_k"])),
                                  float(np.max(rate["vapor"]["pore.temperature_k"]))],
           "config_anchor":parent["anchor"],"pending_count":len(pending),"hit":hit,"C0":c0,"C1":c1,"C2":c2,
           "step11_negative_frontier":saved_rates,"uncommitted_interval_s":scratch["interval_s"],
           "interval":interval_check(inputs,state,plan,scratch),
           "local_network":{"pores":[{"id":p,"coord_m":net.coords[p].tolist()} for p in local_ids],"edges":local_edges}}
    if name=="natural_3d":
        stats["alternative_6210"]=alternative_6210(inputs,parent,state,pending,rate,plan)
    assert d._digest(parent)==digest and sha(path)==old_sha
    write_json(OUT/f"{name}.json",stats)
    print(name,"C0",c0["reason"],"C1",c1["native_level_a_refusal"],"C2 rows",len(c2),flush=True)


def main():
    for dim,folder in REFERENCES.items():
        history=read(folder/FOLDER/"history.json")
        with d.reference_session(folder) as (inputs,initial):
            reference_parent(folder,inputs,initial)
            if dim=="3d":
                prior_row,row=history["events"][-2:]
                prior,path=(Path(x["checkpoint"]) for x in (prior_row,row))
                assert sha(prior)==prior_row["sha256"] and sha(path)==row["sha256"]
                parent=load_signed_checkpoint(path,inputs,initial,parent=unpack(prior))
                evaluate_case("natural_3d",inputs,parent,path,history["terminal"],6210)
            else:
                events={r["sequence"]:r for r in history["events"]}
                p12,p13,p14=(Path(events[s]["checkpoint"]) for s in (12,13,14))
                assert all(sha(p)==events[s]["sha256"] for s,p in ((12,p12),(13,p13),(14,p14)))
                before=load_signed_checkpoint(p13,inputs,initial,parent=unpack(p12))
                after=load_signed_checkpoint(p14,inputs,initial,parent=before)
                retry=continue_signed_once(inputs,before,drainage=DRAINAGE)
                assert retry["status"]=="accepted"
                diff=compare(after,retry["checkpoint"])
                gap=next(g for g in summarize_state(inputs,before)["full_full_gas_gaps"] if g["throat"]==851)
                assert not gap["gas_accessible"] and after["transition"]["growth_owner_remap"]["301"]==281
                write_json(OUT/"natural_2d_merge.json",{"before":str(p13),"after":str(p14),"before_sha256":sha(p13),
                    "after_sha256":sha(p14),"gap":gap,"post_contact":after["state"]["throat.endpoint_contact"][851].tolist(),
                    "elapsed_s":after["state"]["elapsed_time_s"],"replay":diff,"status":"unchanged_reference_growth_and_merge"})
                control=read(ROOT/"tmp/step10e/controlled_dry_2d.json")
                path=Path(control["parent"])
                assert sha(path)==control["parent_sha256"]
                parent=unpack(path)
                condition=control["condition"]
                controlled={**inputs,"boundary":{**inputs["boundary"],"channel_log_xb":condition["channel_log_xb_control"]},
                     "provenance":{**inputs["provenance"],"step10e_controlled_override":condition}}
                evaluate_case("controlled_dry_2d",controlled,parent,path,control["attempt"],811)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    OUT=cli.parse_args().out
    with patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
         patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError):
        main()

