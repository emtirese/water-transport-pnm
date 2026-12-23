"""A0-P analytic and native controlled fixtures with restartable credit."""
import json
import math
import sys
from pathlib import Path
from fractions import Fraction

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10e import write_json
from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state
from step10_cases import model
from step10d_cases import root_inputs
from paired import Stage, Unsupported, advance, pack, unpack


def refuse(reason, *args, **kwargs):
    try:
        advance(*args, **kwargs)
    except Unsupported as exc:
        assert str(exc) == reason
    else:
        raise AssertionError(reason)
    return reason


def analytic():
    f = Fraction
    a = Stage(11, (("pore", 2), ("throat", 1)), (0, 0), (f("0.30"), f("0.10")))
    b = Stage(13, (("pore", 3),), (f("0.06"),), (f("0.06"),), -1)
    child, first = advance((a,b), {11:f(".20"),13:f("-.10")}, 0., 4)
    assert first["dt_s"] == .6 and first["endpoint_owners"] == [13]
    assert child[0].progress == f(".12") and child[0].obligation-child[0].progress == f(".28")
    payload = json.loads(json.dumps(pack(child[:1]),default=str))
    payload[0]["capacities"] = [f(v) for v in payload[0]["capacities"]]
    restored = unpack(payload)
    reversed_stages, reverse = advance(restored, {11:f("-.10")}, first["elapsed_s"], 4)
    assert reversed_stages == (a,) and reverse["dt_s"] == 1.2
    completed, finish = advance(reversed_stages, {11:f(".20")}, reverse["elapsed_s"], 4)
    assert completed[0].stored == f(".40") and finish["dt_s"] == 2.
    inherited = Stage(11, a.elements, (f(".03"), f(".02")), a.capacities)
    filled, inherited_step = advance((inherited,), {11:f(".20")}, 0., 4)
    assert filled[0].stored == f(".40") and inherited_step["dt_s"] == 1.75
    # One shared claimant must not duplicate capacity. A separate exact tie is valid.
    tied, tie = advance((a,b), {11:f(".20"),13:f("-.03")}, 0., 4)
    assert tie["endpoint_owners"] == [11,13] and tied[1].stored == 0
    conflict = Stage(17, (("throat",1),), (0,), (1,))
    refused = [
        refuse("competing_owner_or_capacity_reservation", (a,conflict), {11:1,17:1},0.,4),
        refuse("earlier_or_simultaneous_unresolved_topology", (a,),{11:1},0.,4,topology_bound=.125),
        refuse("zero_or_subclock_transition_requires_refresh", (a,),{11:1},1e20,4),
    ]
    for scale in (Fraction(1,10**18), Fraction(1,10**9), Fraction(10**6)):
        stage = Stage(11,a.elements,(0,0),tuple(c*scale for c in a.capacities))
        assert advance((stage,),{11:f(".20")*scale},0.,4)[1]["dt_s"] == 2.
    steps = dict(first=first,reverse=reverse,complete=finish,inherited=inherited_step,tie=tie)
    return {**{name:{k.replace("_m3","_pL"):v for k,v in row.items()}
               for name,row in steps.items()},"refusals":refused}


def native(*, permuted=False, forced=False):
    ids = [2,0,3,1] if permuted else list(range(4))
    ch,source,target,retreat = ids
    edges = [(ch,source),(source,target),(target,ch),(ch,retreat)]
    order = [2,3,1,0] if permuted else list(range(4))
    edges = [list(edges[e][::-1] if permuted else edges[e]) for e in order]
    throat = order.index(1)
    net,cap,state,ch_nodes = model(edges, full=[source], partial={retreat:.06},
        active=[source,retreat], owners={source:11,retreat:13}, channel=(ch,))
    xs = np.asarray([-.25,-.125,-.35,-.375])[np.argsort(ids)]
    inputs,parent = root_inputs(net,cap,state,ch_nodes,xs,"A0P_prescribed_nodal_fixture",xch=-.25)
    inputs["vapor"][d.mb.G][:] = np.asarray([1.,1.,1.,.75])[order]*1e-8
    state["pore.liquid_capacity"][target] = .30e-15
    state["throat.liquid_capacity"][throat] = .10e-15
    assert any(set(pair)=={target,ch} for pair in net.conns)
    p = Stage(11,(("pore",target),("throat",throat)),(0.,0.),(.30e-15,.10e-15))
    rvol = float(state["pore.liquid_volume"][retreat])
    r = Stage(13,(("pore",retreat),),(rvol,),(rvol,),-1)
    stages, dt, rows = (p,r), 0., []
    digest = d._digest(parent)

    def refresh(xb, state):
        trial = {**inputs,"boundary":{**inputs["boundary"],"channel_log_xb":xb}}
        revised,_,rate = d._refresh(trial,state,[],digest)
        budget = rate["budget"]
        record = {i["identity_id"]:i for i in budget["records"] if i["net_m3_per_s"]}
        return revised, record, budget["vapor_balance"], rate["fickian_solves"]

    def committed(source_extended, retreat_depleted):
        base = {**state,"pore.liquid_volume":state["pore.liquid_volume"].copy(),
                "throat.liquid_volume":state["throat.liquid_volume"].copy()}
        po,to,fr,dst,flags,mask = (state[k].copy() for k in (
            "pore.liquid_owner_id","throat.liquid_owner_id","throat.invasion_source_pore",
            "throat.invasion_target_pore","throat.endpoint_contact",d.mb.ACTIVE))
        if retreat_depleted:
            base["pore.liquid_volume"][retreat] = 0.
            po[retreat],mask[retreat] = -1,False
        if source_extended:
            base["pore.liquid_volume"][target],base["throat.liquid_volume"][throat] = p.capacities
            po[target] = to[throat] = 11
            fr[throat],dst[throat],flags[throat],mask[target] = source,target,True,True
        return build_evolution_state(net,base,cap,pore_owner=po,throat_owner=to,source_pore=fr,
            target_pore=dst,endpoint_contact=flags,active_equilibrium_mask=mask)

    settings = [(-.25,10.)]
    if forced:
        settings.append((-.05,10.))
    settings += [(-.25,.004),(-.25,10.)]
    current = committed(False,False)
    for xb,horizon in settings:
        _,records,vapor,count = refresh(xb,current)
        rates = {i:rec["net_m3_per_s"] for i,rec in records.items()}
        child,row = advance(stages,rates,dt,horizon)
        residual = ((vapor[d.mb.GEN]-vapor[d.mb.OUT])*row["dt_s"] -
                    row["net_m3"]*997./d.mb.WATER_MOLAR_MASS_KG_PER_MOL)
        bound = vapor["tolerance_mol_per_s"]*row["dt_s"]
        assert abs(residual) <= bound
        rows.append({**row,"channel_xb":xb,"rates":{i:rec["net_mol_per_s"] for i,rec in records.items()},
                     "vapor_residual_mol":residual,"vapor_bound_mol":bound,"native_calls":count})
        dt = row["elapsed_s"]
        source_extended = child[0].progress == child[0].obligation
        retreat_depleted = len(child)==1 or child[1].progress == child[1].obligation
        current = committed(source_extended,retreat_depleted)
        # Serialize actual pair credit without rewriting the physical element arrays.
        stages = unpack(json.loads(json.dumps(pack(child[:1] if retreat_depleted else child))))
        assert stages[0] == child[0]
        if source_extended:
            break
    assert source_extended and retreat_depleted and d._digest(parent)==digest
    _,final,balance,calls = refresh(-.25,current)
    assert set(final)=={11}
    assert all(r["rates"][11] > 0 for r in rows if r["channel_xb"]==-.25)
    if forced:
        assert rows[1]["rates"][11] < 0 and rows[1]["progress_m3"][11]==0.
    op.Workspace().close_project(net.project)
    return {"intervals":rows,"final_owner_q_mol_s":final[11]["net_mol_per_s"],
            "final_interfaces":len(final[11]["interface_ids"]),"final_vapor":balance,
            "final_native_calls":calls,"bounded_endpoint":"owner 11 paired growth completion",
            "event_count":len(rows),"cumulative_vapor_residual_mol":math.fsum(r["vapor_residual_mol"] for r in rows),
            "cumulative_vapor_bound_mol":math.fsum(r["vapor_bound_mol"] for r in rows)}


def main(path):
    fixed,permutation,forced = native(),native(permuted=True),native(forced=True)
    for k in ("elapsed_s","net_m3"):
        np.testing.assert_allclose([r[k] for r in fixed["intervals"]],
                                   [r[k] for r in permutation["intervals"]],rtol=1e-12)
    write_json(path,{"analytic":analytic(),"native_fixed":fixed,
                     "native_forced":forced,"native_permuted":permutation})


if __name__=="__main__":
    main(Path(sys.argv[1]))
