"""Independent small-geometry controls for the diagnostic matrix."""
import argparse
from dataclasses import replace
import math
from pathlib import Path
import tempfile

import numpy as np
import openpnm as op

from step10_cases import model,native
from step10d_cases import interrupted_bridge,root_inputs
from test_step10d_interrupted import DIRECTIONAL
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10 import continue_retraction_once
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once,load_signed_checkpoint
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE,write_json
from openpnm_project.steps.reduced_liquid_ownership import interface_ownership
from openpnm_project.steps.reduced_retraction import select_retraction
from closure import event_bracket,exposure,geometry_on_network,inventory_scale,mouth_geometry,shadow_graph
from replay import OUT,snapshot

X=np.array([1.,0.,0.])
Y=np.array([0.,1.,0.])
Z=np.array([0.,0.,1.])


def controlled_pore(fractions):
    n=len(fractions)
    return model([[0,1],*[[1,i+2] for i in range(n)]],full=[1],
                 throats={i+1:(1,i+2,f,False) for i,f in enumerate(fractions)},active=[1])


def t1():
    net,cap,state,ch=controlled_pore([1.])
    capv=state["pore.liquid_capacity"][1]
    near=mouth_geometry(1.,.6,.8*X,X,X,capv)
    far=mouth_geometry(1.,.6,.8*X,X,-X,capv)
    np.testing.assert_allclose(near["withdrawal_fraction"],[.028,.028],rtol=1e-14)
    np.testing.assert_allclose(far["withdrawal_fraction"],[.972,.972],rtol=1e-14)
    p=state["pore.liquid_volume"].copy()
    p[1]*=.90
    throat=state["throat.liquid_volume"]
    assert exposure(near,.1*capv)=="dry_mouth" and exposure(far,.1*capv)=="wet_mouth"
    c1=shadow_graph(net,state,p,throat)
    c2=shadow_graph(net,state,p,throat,[(1,1)])
    assert c1["contacts"][1]!=c2["contacts"][1] and c2["orphan_throats"]==[1]
    orphan=snapshot({"network":net,"capillary":cap},state,p,throat,np.array(c2["contacts"],bool),c2["subcomponents"])
    ownership=interface_ownership(net,orphan,cap,np.ones(net.Nt))
    assert not ownership["executable"] and ownership["unsupported_exchange"][0]["throat"]==1
    return {"near":near,"far":far,"C1":c1,"C2":c2,"native_orphan_refusal":ownership["unsupported_exchange"]}


def t2():
    net,cap,state,ch=controlled_pore([1.,.4,1.])
    capv=state["pore.liquid_capacity"][1]
    geometries=[mouth_geometry(1.,.6,.8*axis,axis,X,capv) for axis in (X,-X,Y)]
    withdrawn=.5*capv
    states=[exposure(g,withdrawn) for g in geometries]
    assert states==["dry_mouth","wet_mouth","partial_aperture"]
    p=state["pore.liquid_volume"].copy()
    p[1]-=withdrawn
    result=shadow_graph(net,state,p,state["throat.liquid_volume"],[(1,1)])
    assert result["orphan_throats"]==[1] and len(result["subcomponents"])==2
    inputs,root=interrupted_bridge(loop=True)
    dubious=replace(DIRECTIONAL,open_throat_mouths=((2,1),(2,2)))
    stop=continue_signed_once(inputs,root,drainage=dubious)
    assert stop["reason"]=="ambiguous_or_unsupported_directional_recession_onset"
    return {"mouth_states":states,"exposure_brackets":geometries,"C2":result,
            "multiple_entry_stop":stop}


def t3():
    results=[]
    for a in (0.,.20):
        for deg in (0.,35.,90.,180.):
            phi=math.radians(deg)
            n=math.cos(phi)*X+math.sin(phi)*Y
            got=mouth_geometry(1.,a,.6*X,X,n,1.)
            exact=[.6*math.cos(phi)-a*abs(math.sin(phi)),.6*math.cos(phi)+a*abs(math.sin(phi))]
            h=[1-exact[1],1-exact[0]]
            scalar=lambda u: (3*u*u-u*u*u)/4
            np.testing.assert_allclose(got["projected_bounds_m"],exact,atol=2e-16,rtol=1e-14)
            np.testing.assert_allclose(got["withdrawal_fraction"],[scalar(u) for u in h],atol=1e-16,rtol=1e-14)
            results.append({"angle_deg":deg,"aperture_to_radius":a,"computed":got,
                            "independent_fraction":[scalar(u) for u in h]})
    assert mouth_geometry(1.,.4,1.2*X,X,X,1.)["status"]=="mouth_outside_ideal_sphere"
    return results


def t4():
    records=[]
    for fraction in (.9,1e-8,8.81e-14,1e-18):
        net,cap,state,_=controlled_pore([fraction])
        p=state["pore.liquid_volume"].copy()
        p[1]=0.
        v=state["throat.liquid_volume"]
        diag=shadow_graph(net,state,p,v)
        assert len(diag["subcomponents"])==1 and diag["orphan_throats"]==[1]
        assert diag["inventory_m3"]==v[1] and diag["contacts"][1]==[False,False]
        records.append({"scale":inventory_scale(float(v[1]),float(state["throat.liquid_capacity"][1])),
                        "preserved":diag})
    return records


def t5():
    inputs,parent,drainage=native()
    result=continue_retraction_once(inputs,parent,drainage=drainage)
    assert result["status"]=="accepted"
    child=result["checkpoint"]
    trace=child["transition"]
    assert [r["owner_id"] for r in trace["lineage"][0]["children"]]==[10,11]
    assert child["pending"][0]["owner_id"]==11
    env,root=interrupted_bridge(loop=False)
    state=root["state"]
    graph=shadow_graph(env["network"],state,state["pore.liquid_volume"],state["throat.liquid_volume"],[(2,2)])
    assert len(graph["subcomponents"])==3
    attempt=continue_signed_once(env,root,drainage=DIRECTIONAL)
    assert attempt["status"]=="blocked" and attempt["evidence"]["ambiguous_interfaces"][0]["pore"]==2
    net,cap,state,ch=model([[0,1],[0,2],[1,2]],pressures=[9000,9000,1000],
                          full=[1],partial={2:.8},active=[1,2])
    opposite,base=root_inputs(net,cap,state,ch,[-.17,-.1,-.2],"opposing_contact")
    cross=continue_signed_once(opposite,base,drainage=DRAINAGE)
    assert cross["reason"]=="cross_sign_contact_requires_same_time_arbitration"
    return {"known_terminal_split":trace["lineage"],"native_signed_storage":trace["conservation"],
            "child_vapor_balance":child["rate"]["budget"]["vapor_balance"],
            "rebound_pending":child["pending"],"zero_time_graph":graph,"native_onset":attempt,"cross_sign_contact":cross}


def t6():
    inputs,root=interrupted_bridge(loop=True)
    state=root["state"]
    graph=shadow_graph(inputs["network"],state,state["pore.liquid_volume"],state["throat.liquid_volume"],[(2,2)])
    assert len(graph["subcomponents"])==state["physical_cluster_count"]
    first=continue_signed_once(inputs,root,drainage=DIRECTIONAL)["checkpoint"]
    assert first["transition"]["onset"]["inventory_change_m3"]==0.
    with tempfile.TemporaryDirectory() as work:
        path=d.save_checkpoint(Path(work)/"loop.json",first)
        restored=load_signed_checkpoint(path,inputs,root)
        assert d._digest(restored)==d._digest(first)
        a,b=(continue_signed_once(inputs,p,drainage=DIRECTIONAL) for p in (first,restored))
        assert d._digest(a)==d._digest(b) and a["status"]=="accepted"
    finish=a["checkpoint"]
    assert finish["state"]["throat.liquid_volume"][2]==0.
    assert first["state"]["physical_cluster_count"]==finish["state"]["physical_cluster_count"]
    return {"zero_time_graph":graph,"native_partial_then_terminal_volumes_m3":[first["state"]["throat.liquid_volume"][2],0.],
            "onset":first["transition"]["onset"],"first":first["transition"]["signed_conservation"],
            "next":finish["transition"]["signed_conservation"],"child_vapor_balance":finish["rate"]["budget"]["vapor_balance"],
            "restart_exact":True}


def t7():
    cap=1e-15
    geo=mouth_geometry(1.,.6,.8*X,X,X,cap)
    critical=geo["withdrawal_normalized_m3"][1]
    bound=event_bracket(geo,critical,1.,2.,0.)["last_exposure"]
    assert bound["order_relative_to_growth"]=="equal"
    cases=[event_bracket(geo,critical,t,3.,0.)["last_exposure"] for t in (.5,1.,2.)]
    assert [i["order_relative_to_growth"] for i in cases]==["later","equal","earlier"]
    onset=event_bracket(geo,critical,1.,2.,1.,volume_already_withdrawn=critical)["last_exposure"]
    tiny=event_bracket(geo,critical*2**56,1.,2.,1.)["last_exposure"]
    assert onset["status"]=="same_time_needs_refresh" and tiny["status"]=="unresolvable_clock"
    state=cap
    attached=True
    count=0
    history=[]
    for step in (0.,-.01,-.02,-.01,.035,.005,-.05,.05,-.05,.05):
        previous=state
        state+=step*cap
        wet=exposure(geo,max(0.,cap-state))
        before=attached
        if attached and wet=="dry_mouth":
            attached=False
            count+=1
        residual=(state-previous)-step*cap
        assert abs(residual)<=math.ulp(cap)
        history.append({"stored_m3":state,"signed_credit_m3":step*cap,"residual_m3":residual,
                        "state":wet,"contact_before":before,"contact_after":attached})
    assert count==1 and not attached and abs(state-cap)<=math.ulp(cap)
    inputs,root=interrupted_bridge(loop=True)
    interrupted=continue_signed_once(inputs,root,drainage=DIRECTIONAL)
    assert interrupted["status"]=="accepted"
    pivot=interrupted["checkpoint"]
    assert pivot["state"]["throat.endpoint_contact"][2].tolist()==[True,False]
    wet_input={**inputs,"boundary":{**inputs["boundary"],"channel_log_xb":-.24},
               "provenance":{**inputs["provenance"],"controlled_rewet":True}}
    rewet=[]
    next_parent=pivot
    for _ in range(4):
        trial=continue_signed_once(wet_input,next_parent,drainage=DIRECTIONAL)
        assert trial["status"]=="accepted",trial
        next_parent=trial["checkpoint"]
        volume=float(next_parent["state"]["throat.liquid_volume"][2])
        capacity=float(next_parent["state"]["throat.liquid_capacity"][2])
        flags=next_parent["state"]["throat.endpoint_contact"][2].tolist()
        rewet.append({"volume_m3":volume,"capacity_m3":capacity,"flags":flags,
                      "storage":next_parent["transition"]["signed_conservation"],
                      "vapor":next_parent["rate"]["budget"]["vapor_balance"]})
        assert flags[1]==(volume==capacity)
        if flags[1]:
            break
    assert rewet[-1]["flags"]==[True,True]
    return {"signed_history":history,"contact_changes":count,"competing_thresholds":cases,
            "same_time":onset,"subresolution":tiny,
            "native_loop_rewet":{"controlled_channel_xb":-.24,"initial_flags":[True,False],"steps":rewet},
            "limit":"Controlled native loop; morphology cycles do not infer hydraulic contact."}


def t8():
    rows=[]
    for radius in (2e-6,8e-6,64e-6):
        for fraction in (.15,.45,.8):
            for orientation in (X,Y,(X+Y+Z)/np.sqrt(3.)):
                rotation=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
                for cap_multiplier in (.2,1.,4.):
                    cap=cap_multiplier*4*math.pi*radius**3/3
                    center=np.sqrt(1-fraction**2)*radius*X
                    first=mouth_geometry(radius,fraction*radius,center,X,orientation,cap)
                    rotated=mouth_geometry(radius,fraction*radius,rotation@center,rotation@X,rotation@orientation,cap)
                    f=first["withdrawal_fraction"]
                    np.testing.assert_allclose(f,rotated["withdrawal_fraction"],atol=1e-15)
                    normal=mouth_geometry(1.,fraction,center/radius,X,orientation,1.)
                    np.testing.assert_allclose(f,normal["withdrawal_fraction"],atol=1e-15)
                    rows.append({"radius_m":radius,"aperture_ratio":fraction,"capacity_ratio":cap_multiplier,
                                 "entry_orientation":orientation.tolist(),"exposure_fraction":f,
                                 "rotation_error":max(abs(a-b) for a,b in zip(f,rotated["withdrawal_fraction"]))})
    bad=mouth_geometry(1.,1.1,np.zeros(3),X,Y,1.)
    assert bad["status"]=="unsupported_mouth_geometry"
    spacing=[]
    for pitch_over_diameter in (.5,1.,2.,4.):
        test=mouth_geometry(1.,.2,pitch_over_diameter*X,X,X,1.)
        assert (test["status"]=="exposure_bracket_only")==bool(pitch_over_diameter<=1.)
        spacing.append({"center_spacing_over_pore_diameter":pitch_over_diameter,"midpoint_trial":test})
    return {"sphere_assumptions":rows,"invalid_geometry":bad,
            "conduit_aspect_sweep":spacing,
            "limits":"Non-circular apertures, arbitrary aspect ratios and competing spatial fronts require extra geometry."}


def permuted(physical_to_id, order, *, tie=False):
    original=[[0,1],[1,2],[2,3],[0,3]]
    m=physical_to_id
    edges=[[m[original[t][1]],m[original[t][0]]] for t in order]
    index=order.index(1)
    net,cap,state,ch=model(edges,pressures=[2000 if x==1 or (tie and x==0) else 9000 for x in order],
                            full=[m[1]],throats={index:(m[1],m[2],.4,False)},active=[m[1]],channel=(m[0],),
                            owners={m[1]:101})
    coords=np.array([[-1.,0.,0.],[0.,0.,0.],[1.,0.,0.],[-1.,1.,0.]])*1e-4
    net["pore.coords"]=coords[np.argsort(m)]
    cap["pore.coords"]=net.coords.copy()
    inputs,root=root_inputs(net,cap,state,ch,np.array([-.18,-.2,-.3,-.3])[np.argsort(m)],
                             "equivalent_permutation",xch=-.05)
    revised,_,rate=d._refresh(inputs,state,[],d._digest(root))
    result=select_retraction(network=net,state=revised,capillary=cap,drainage=DRAINAGE,
                             dry_conductance=inputs["vapor"][d.mb.G],**d._rate_inputs(inputs,rate))
    inv=np.argsort(m)
    def normalized(row):
        return (row["element"],int(inv[row["index"]]) if row["element"]=="pore" else order[row["index"]],
                int(inv[row["gas_pore"]]),row["threshold_pa"])
    selected=[normalized(row) for row in result["selected"]]
    if tie:
        priority=min(row["threshold_pa"] for row in result["candidates"] if row["reason"]=="admissible")
        return {"alternatives":sorted(normalized(row) for row in result["candidates"]
                               if row["reason"]=="admissible" and row["threshold_pa"]==priority),"selected":selected}
    trial=continue_retraction_once(inputs,root,drainage=DRAINAGE)
    assert trial["status"]=="accepted",trial
    child=trial["checkpoint"]
    return {"candidate":selected,"x":rate["vapor"][d.mb.X][m],"q":rate["vapor"][d.mb.RATE][m],
            "geometry":geometry_on_network(net,state,m[1],m[0],index,cap["throat.diameter"][index]),
            "vapor_balance":rate["budget"]["vapor_balance"],"interval_s":child["transition"]["interval_s"],
            "stored_pore_m3":child["state"]["pore.liquid_volume"][m],
            "stored_throat_m3":child["state"]["throat.liquid_volume"][np.argsort(order)]}


def t9():
    p=permuted([0,1,2,3],[0,1,2,3])
    q=permuted([3,2,0,1],[2,0,3,1])
    assert p["candidate"]==q["candidate"]
    np.testing.assert_allclose(p["x"],q["x"],atol=1e-11,rtol=0.)
    np.testing.assert_allclose(p["q"],q["q"],atol=p["vapor_balance"]["tolerance_mol_per_s"],rtol=1e-10)
    np.testing.assert_allclose(p["interval_s"],q["interval_s"],atol=0.,rtol=1e-10)
    np.testing.assert_array_equal(p["stored_pore_m3"],q["stored_pore_m3"])
    np.testing.assert_array_equal(p["stored_throat_m3"],q["stored_throat_m3"])
    assert p["geometry"]["withdrawal_fraction"]==q["geometry"]["withdrawal_fraction"]
    first_tie=permuted([0,1,2,3],[0,1,2,3],tie=True)
    reordered_tie=permuted([3,2,0,1],[2,1,3,0],tie=True)
    assert first_tie["alternatives"]==reordered_tie["alternatives"] and len(first_tie["alternatives"])==2
    assert first_tie["selected"]!=reordered_tie["selected"]
    return {"original":p,"permuted":q,"max_abs_x_difference":float(np.max(np.abs(p["x"]-q["x"]))),
            "max_abs_rate_difference_mol_s":float(np.max(np.abs(p["q"]-q["q"]))),
            "exact_tie":[first_tie,reordered_tie],
            "tie_exception":"exact capillary ties use stable IDs; geometrically equivalent alternatives are enumerated"}


def main(path):
    results={}
    for i,func in enumerate((t1,t2,t3,t4,t5,t6,t7,t8,t9),1):
        previous=set(op.Workspace())
        try:
            results[f"T{i}"]=func()
        finally:
            for name in set(op.Workspace())-previous:
                op.Workspace().close_project(op.Workspace()[name])
        print(f"T{i} completed",flush=True)
    write_json(path,results)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT/"T1_T9_controls.json")
    main(cli.parse_args().out)

