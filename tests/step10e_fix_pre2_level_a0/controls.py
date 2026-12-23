"""Exercise A0-C only where explicitly prescribed phase support exists."""
import argparse
from dataclasses import replace
from pathlib import Path
import tempfile

import numpy as np
import openpnm as op

from step10_cases import model
from step10d_cases import root_inputs
from test_step10d_interrupted import DIRECTIONAL
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE,write_json
from a0 import Support,advance,initial
from entry import OUT


def case(*, mixed=False,multi=False,permute=False):
    edges=[[0,1],[1,2],[0,2]]
    ids=[2,0,1] if permute else list(range(4 if multi or mixed else 3))
    pressures=[2000,6000,8000]
    if mixed:
        edges.append([0,3])
        pressures.append(9000)
    if multi:
        edges.extend([[1,3],[0,3]])
        pressures.extend([6200,7600])
    order=[2,0,1] if permute else list(range(len(edges)))
    mapped=[[ids[v] for v in reversed(edges[e])] for e in order]
    throat=order.index(1)
    attachments={throat:(ids[1],ids[2],1.,False)}
    if multi:
        attachments[order.index(len(edges)-2)]=(ids[1],ids[3],1.,False)
    owners={ids[1]:101}
    if mixed:
        owners[ids[3]]=102
    net,cap,state,ch=model(mapped,pressures=[pressures[e] for e in order],full=[ids[1]],
             partial={ids[3]:.9} if mixed else None,throats=attachments,active=[ids[1],ids[2]]+
             ([ids[3]] if mixed or multi else []),owners=owners,channel=(ids[0],))
    xs=np.array([-.18,-.12,-.23,-.23 if multi else -.10][:net.Np])[np.argsort(ids[:net.Np])]
    inputs,root=root_inputs(net,cap,state,ch,xs,"A0_explicit_wet_sealed_mouth")
    loc={101:ids[1]}
    if mixed:
        loc[102]=ids[3]
    witness=Support(ids[1],throat,ids[2],101,
                    "Controlled prescribed wet source mouth and sealed full throat, even during slight pore-body retreat")
    return inputs,root,loc,witness


def rate(result,identity):
    return next(row["net_mol_per_s"] for row in result["post_eq18"] if row["identity_id"]==identity)


def mixed_step():
    env,root,loc,w=case(mixed=True)
    physical=initial(root)
    c0=continue_signed_once(env,root,drainage=DRAINAGE)
    assert c0["reason"]=="remaining_contact_has_no_supported_full_source"
    accepted=advance(env,root,physical,loc,horizon=10.,witness=w)
    assert accepted["status"]=="accepted_scratch_only",accepted
    rows=accepted["signed_ledger"]
    assert {r["owner_id"]:r["limiting"] for r in rows}=={101:False,102:True}
    exact=(1e-15-physical["pore_volume_m3"][3])*997./(d.mb.WATER_MOLAR_MASS_KG_PER_MOL*5e-10)
    np.testing.assert_allclose(accepted["dt_s"],exact,rtol=1e-13)
    np.testing.assert_allclose(accepted["state"]["pore_volume_m3"][[1,3]],[.9e-15,1e-15],rtol=1e-13)
    no_witness=advance(env,root,physical,loc,horizon=10.)
    assert no_witness["reason"]=="missing_archived_wet_mouth_support"
    assert no_witness["parent_digest"]==d._digest(physical)
    unresolved=advance(env,root,physical,loc,horizon=10.,witness=w,topology_limit=exact/2)
    assert unresolved["reason"]=="unresolved_contact_event_precedes_horizon"
    return {"C0":c0,"A0":accepted,"refused_without_witness":no_witness,"earlier_contact":unresolved,
            "analytic_time_s":exact,"support":w.__dict__}


def cycle():
    env,parent,loc,w=case()
    current=initial(parent)
    path=[]
    for i,xb in enumerate((-.15,-.22,-.15,-.22)):
        env={**env,"boundary":{**env["boundary"],"channel_log_xb":xb}}
        trial=advance(env,parent,current,loc,horizon=.01,witness=w)
        assert trial["status"]=="accepted_scratch_only",trial
        child=trial["state"]
        assert child["elapsed_s"]>current["elapsed_s"] and trial["vapor_solves"]==2
        np.testing.assert_array_equal(child["contacts"],current["contacts"])
        assert abs(trial["audit"]["storage_residual_m3"])<=trial["audit"]["storage_bound_m3"]
        with tempfile.TemporaryDirectory() as work:
            f=Path(work)/"history.json"
            write_json(f,{"state":child,"support":w.__dict__})
            import json
            restored=d._unpack(json.loads(f.read_text(encoding="utf-8")))
            assert d._digest(restored["state"])==d._digest(child)
            assert Support(**restored["support"])==w
        path.append({**trial,"prescribed_channel_xb":xb,"source_fill":float(child["pore_volume_m3"][w.source]/1e-15),
                     "owner_q_mol_s":rate(trial,101),"restart_exact":True})
        current=restored["state"]
    assert [v["signed_ledger"][0]["direction"] for v in path]==["retraction","growth","retraction","growth"]
    dry={**env,"boundary":{**env["boundary"],"channel_log_xb":-.15}}
    stop=advance(dry,parent,current,loc,horizon=100.,witness=w)
    assert stop["reason"]=="orphan_inventory_at_source_depletion"
    assert stop["parent_digest"]==d._digest(current)
    unresolvable=advance(dry,parent,{**current,"elapsed_s":1e20},loc,horizon=.01,witness=w)
    assert unresolvable["reason"]=="positive_interval_below_elapsed_time_resolution"
    onset=advance(dry,parent,current,loc,horizon=.01,witness=w,topology_limit=0.)
    assert onset["reason"]=="zero_time_topology_requires_refresh_before_positive_time"
    return {"events":path,"terminal":stop,"subclock":unresolvable,"onset":onset,
            "distinction":"Rate sign changes were imposed by alternating the channel. This is not a spontaneous numerical cycle.",
            "cumulative_storage_residual_m3":sum(r["audit"]["storage_residual_m3"] for r in path),
            "cumulative_storage_bound_m3":sum(r["audit"]["storage_bound_m3"] for r in path),
            "cumulative_vapor_residual_mol":sum(r["audit"]["integrated_vapor_residual_mol"] for r in path)}


def additional():
    env,root,loc,w=case(multi=True)
    state=initial(root)
    refused=advance(env,root,state,loc,horizon=.01,witness=w)
    assert refused["reason"]=="missing_archived_wet_mouth_support" and refused["details"]["throat"]!=w.throat
    two_owner_tie=tied_completion()
    perm={}
    for i,p in enumerate((False,True)):
        x,b,locations,witness=case(permute=p)
        first=advance(x,b,initial(b),locations,horizon=.01,witness=witness)
        assert first["status"]=="accepted_scratch_only"
        perm[str(i)]={"q_mol_s":rate(first,101),"dt_s":first["dt_s"],
                      "source_m3":float(first["state"]["pore_volume_m3"][witness.source]),
                      "attached_volume_m3":float(first["state"]["throat_volume_m3"][witness.throat])}
    assert perm["0"]==perm["1"]
    return {"T2_independent_mouth_refusal":refused,"T9_permutation":perm,"mixed_terminal_tie":two_owner_tie}


def tied_completion():
    from step10d_cases import native_mixed
    env,root=native_mixed(growth=.5,withdrawal=.5)
    # Binary exact fixed potentials keep the two net magnitudes identical.
    env["vapor"][d.mb.XS][1:]=[-.125,-.375]
    env["vapor"][d.mb.G][:]=2.**-26
    env["boundary"]["channel_log_xb"]=-.25
    trial=advance(env,root,initial(root),{11:1,12:2},horizon=1.)
    assert trial["status"]=="accepted_scratch_only",trial
    assert all(r["limiting"] for r in trial["signed_ledger"]),trial["signed_ledger"]
    assert trial["state"]["pore_volume_m3"].tolist()==[0.,1e-15,0.]
    return trial


def main(output):
    data={"mixed":mixed_step(),"cycle":cycle(),"additional":additional()}
    write_json(output,data)
    print("Controlled A0 checks passed: mixed scratch, rewet cycle, refusal, permutation, simultaneous completion")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT/"A0_controlled.json")
    main(cli.parse_args().out)

