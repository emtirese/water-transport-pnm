"""Native Level A endpoint controls and physically guarded A0 archive refusal."""
from pathlib import Path
import math
import time
from unittest.mock import patch

import numpy as np
import openpnm as op

from step12c_baseline import ROOT,REFERENCES,read,sha
from step10d_cases import interrupted_bridge
from step10e_entry import reference_parent
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import load_signed_checkpoint
from openpnm_project.diagnostics.reduced_step10e import FOLDER,write_json
from openpnm_project.steps.reduced_growth_continuation import GrowthBlocked
from replay import snapshot,unpack
from a0 import initial,_transport_projection
from entry import DEST,OUT


def occupancy(inputs,root,throat,owner,two_sided=False):
    base=root["state"]
    cap=float(base["throat.liquid_capacity"][throat])
    src,target=(int(base["throat.invasion_"+k+"_pore"][throat]) for k in ("source","target"))
    old=base["throat.endpoint_contact"][throat]
    points=[("zero",0.),("zero_plus_one_ulp",np.nextafter(0.,cap)),("near_zero",cap*1e-8),
            ("quarter",cap*.25),("mid",cap*.5),("near_full",cap*(1-1e-8)),
            ("full_minus_one_ulp",np.nextafter(cap,0.)),("full",cap)]
    result={}
    for direction,order in (("advance",points),("recede",points[::-1])):
        rows=[]
        for label,v in order:
            tv=base["throat.liquid_volume"].copy()
            contact=base["throat.endpoint_contact"].copy()
            tv[throat]=v
            if two_sided and v<cap:
                # The existing controlled alternate loop supplies a separate
                # physical path. Its tested directional onset is a given.
                contact[throat,inputs["network"].conns[throat]==target]=False
            trial=snapshot(inputs,base,base["pore.liquid_volume"],tv,contact)
            stepped,_,rate=d._refresh(inputs,trial,[],d._digest(root))
            rr=next(r for r in rate["budget"]["records"] if r["identity_id"]==owner and r["identity_kind"]=="physical_owner")
            balance=rate["budget"]["vapor_balance"]
            assert abs(balance["eq18_residual_mol_per_s"])<=balance["tolerance_mol_per_s"]
            a0=("same_native_endpoint_if_supported" if label in ("zero","full") else
                "refuse_persistence_entry_breaks_target_wetness" if direction=="recede" and not two_sided else
                "known_loop_releases_mouth_and_refreshes_Level_A" if direction=="recede" and two_sided else
                "requires_justified_gas_and_liquid_paths_at_unfinished_stage")
            rows.append({"sample":label,"volume_m3":float(v),"fill_fraction":float(v/cap),
                        "contacts":stepped["throat.endpoint_contact"][throat].tolist(),
                        "gas_accessible":bool(stepped["throat.gas_accessible"][throat]),
                        "gas_conductance_mol_per_s":float(rate["vapor"][d.mb.G][throat]),
                        "owner":rr,"source_eq17":float(rate["vapor"][d.mb.RATE][src]),
                        "target_eq17":float(rate["vapor"][d.mb.RATE][target]),
                        "vapor_balance":balance,"solver_calls":rate["fickian_solves"],"A0_status":a0})
        result[direction]=rows
    for a,b in zip(result["advance"],result["recede"][::-1]):
        np.testing.assert_allclose(a["owner"]["net_mol_per_s"],b["owner"]["net_mol_per_s"],
                                   atol=a["vapor_balance"]["tolerance_mol_per_s"],rtol=1e-10)
        assert a["contacts"]==b["contacts"] and a["gas_accessible"]==b["gas_accessible"]
    return {"source":src,"target":target,"owner":owner,"throat":throat,"capacity_m3":cap,
            "original_contacts":old.tolist(),"semantics":"prescribed morphology only, zero committed reference intervals",**result}


def check_actual(inputs,root,record):
    wall_limit=120.
    start_time=time.monotonic()
    current=initial(root)
    digest=d._digest(current)
    # Try the already replayed signed withdrawal geometry on a disposable
    # actual-volume copy only. Never force other accepted growth claims away.
    projected={**current,"pore_volume_m3":current["pore_volume_m3"].copy()}
    for row in record["interval"]["signed_ledger"]:
        if row["direction"]=="retraction" and row["element"]=="pore":
            projected["pore_volume_m3"][row["index"]]=row["after_m3"]
    start=_transport_projection(inputs,root["state"],current,None)
    assert start["revision"]==root["state"]["revision"]
    try:
        _transport_projection(inputs,root["state"],projected,None)
    except GrowthBlocked as exc:
        assert exc.reason=="missing_archived_wet_mouth_support"
        assert exc.evidence["throat"]==record["hit"]["throat"]
        refused={"status":"A0_refusal_before_any_positive_interval","reason":exc.reason,"details":exc.evidence}
    else:
        raise AssertionError("Reference wet-mouth support must not be inferred")
    assert d._digest(current)==digest
    spent=time.monotonic()-start_time
    if spent>wall_limit:
        raise RuntimeError("Archive A0 preflight exceeded its runtime budget")
    return {**refused,"parent_sha256":record["sha256"],"candidate_interval_s":record["uncommitted_interval_s"],
            "bounds":{"attempts":1,"accepted_intervals":0,"paper_stage_time_horizon_s":record["uncommitted_interval_s"],
                      "positive_clock_advance_s":0.,"native_calls_in_A0_preflight":0,
                      "runtime_budget_s":wall_limit,"preflight_wall_s":spent},
            "archive_persistence_q_is_only_a_counterfactual":True}


def main():
    controlled,loop=interrupted_bridge(loop=True)
    data2=occupancy(controlled,loop,2,10,two_sided=True)
    op.Workspace().close_project(controlled["network"].project)
    refs={}
    for dim,folder in REFERENCES.items():
        name="natural_3d" if dim=="3d" else "controlled_dry_2d"
        rec=read(DEST/"native_replay"/f"{name}.json")
        path=Path(rec["archived_path"])
        before=sha(path)
        assert before==rec["sha256"]
        with d.reference_session(folder) as (inputs,root):
            first_path,first=reference_parent(folder,inputs,root)
            if dim=="3d":
                history=read(folder/FOLDER/"history.json")
                prior=Path(history["events"][-2]["checkpoint"])
                assert sha(prior)==history["events"][-2]["sha256"]
                parent=load_signed_checkpoint(path,inputs,root,parent=unpack(prior))
                data3=occupancy(inputs,parent,6210,7097)
                samples=data3["advance"]
                full=samples[-1]["owner"]["net_mol_per_s"]
                just=samples[-2]["owner"]["net_mol_per_s"]
                assert full<0<just
                needed=data3["capacity_m3"]-samples[-2]["volume_m3"]
                data3["local_full_partial_indicator"]={"refill_volume_m3":needed,
                    "refill_interval_at_post_probe_s":needed/samples[-2]["owner"]["net_m3_per_s"],
                    "clock_ulp_s":math.ulp(parent["state"]["elapsed_time_s"]),
                    "spontaneous_cycle_observed":False}
            else:
                parent=unpack(path)
                condition=read(ROOT/"tmp/step10e/controlled_dry_2d.json")["condition"]
                inputs={**inputs,"boundary":{**inputs["boundary"],"channel_log_xb":condition["channel_log_xb_control"]}}
            refs[name]=check_actual(inputs,parent,rec)
        assert sha(path)==before
    write_json(OUT/"occupancy_sweeps.json",{"route_a_6210":data3,"controlled_alternate_loop":data2})
    write_json(OUT/"archive_A0_attempts.json",refs)
    print("Endpoint sweeps completed and both immutable archive A0 trials refused safely")


if __name__=="__main__":
    with patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
         patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError):
        main()

