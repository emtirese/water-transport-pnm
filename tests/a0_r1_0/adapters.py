"""Thin, disposable adapters for native OpenPNM and the existing Level A APIs."""
from fractions import Fraction

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE
from openpnm_project.steps.reduced_bidirectional_events import plan_signed_interval, stage_signed_interval
from openpnm_project.steps.reduced_capillary_pressure import calculate_reduced_capillary_pressure
from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state
from openpnm_project.steps.reduced_physical_liquid_state import build_physical_liquid_state
from step10d_cases import root_inputs

X = "pore.log_stagnant_gas_mole_fraction"
GAS = "throat.active_vapor_conductance"


def network(edges):
    n = 1+max(max(e) for e in edges)
    return op.network.Network(coords=np.c_[np.arange(n)*1e-4,np.zeros((n,2))],
                               conns=np.asarray(edges))


def native_diffusion(edges,g,fixed):
    pn = network(edges)
    try:
        phase = op.phase.Phase(network=pn)
        phase["throat.diffusive_conductance"] = g
        fd = op.algorithms.FickianDiffusion(network=pn,phase=phase)
        fd.set_value_BC(pores=list(fixed),values=list(fixed.values()))
        fd.run()
        return {"potential":fd["pore.concentration"].copy(),
                "node_outward":fd.rate(pores=np.arange(pn.Np),mode="single"),
                "throat_magnitude":fd.rate(throats=np.arange(pn.Nt),mode="single"),
                "signed_water_a_to_b":signed(pn.conns,g,fd["pore.concentration"])}
    finally:
        op.Workspace().close_project(pn.project)


def signed(conns,g,x):
    return np.asarray(g)*(x[conns[:,1]]-x[conns[:,0]])


def setup(edges,*,xs,xb,g=None,diam=None,channels=(0,),volumes=None,pcap=None,tcap=None,
          attached=None,owners=None):
    pn = network(edges)
    pn["pore.diameter"] = 80e-6
    pn["throat.diameter"] = np.asarray(diam if diam is not None else [20]*pn.Nt)*1e-6
    cap = calculate_reduced_capillary_pressure(pn,{"fluid":{"surface_tension_n_per_m":.072},
                "gdl":{"contact_angle_deg":98}},source_pores=[],channel_pores=list(channels))
    pcap = np.asarray(pcap if pcap is not None else np.ones(pn.Np))*1e-15
    tcap = np.asarray(tcap if tcap is not None else np.full(pn.Nt,.1))*1e-15
    pv = np.zeros(pn.Np)
    tv = np.zeros(pn.Nt)
    po,to = np.full(pn.Np,-1),np.full(pn.Nt,-1)
    source,target = to.copy(),to.copy()
    contact = np.zeros((pn.Nt,2),bool)
    for pid,v in (volumes or {}).items():
        pv[pid] = v*1e-15
        po[pid] = (owners or {}).get(pid,10+pid)
    for tid,(i,j,fraction,both) in (attached or {}).items():
        tv[tid] = fraction*tcap[tid]
        to[tid],source[tid],target[tid] = po[i],i,j
        contact[tid] = True if both else pn.conns[tid]==i
    state = build_physical_liquid_state(pn,np.zeros(pn.Np,bool),pore_capacity=pcap,
                throat_capacity=tcap,pore_liquid_volume=pv,throat_liquid_volume=tv,
                eligible_mask=~np.isin(np.arange(pn.Np),channels))
    state = build_evolution_state(pn,state,cap,pore_owner=po,throat_owner=to,endpoint_contact=contact,
                                 source_pore=source,target_pore=target)
    inputs,parent = root_inputs(pn,cap,state,list(channels),xs,"A0_R1_0",xch=xb)
    inputs["vapor"][d.mb.G][:] = g if g is not None else 1e-9
    return inputs,parent


def refresh(inputs,root):
    return d._refresh(inputs,root["state"],root["pending"],d._digest(root))


def signed_step(inputs,parent,*,drainage=DRAINAGE):
    before = d._digest(parent)
    attempt = continue_signed_once(inputs,parent,drainage=drainage)
    assert before==d._digest(parent)
    return attempt


def clipped_step(inputs,root,seconds):
    state,pending,rate = refresh(inputs,root)
    pn,cap = inputs["network"],inputs["capillary"]
    plan = plan_signed_interval(pn,state,cap,pending,d._rate_inputs(inputs,rate),DRAINAGE,
                                inputs["vapor"][d.mb.G])
    assert Fraction(seconds) < plan["interval"]
    result = stage_signed_interval(pn,state,cap,pending,{**plan,"interval":Fraction(seconds)})
    _,_,post = d._refresh(inputs,result["state"],result["pending"],d._digest(root))
    return result,post


def snapshot(inputs,state,rate):
    pn = inputs["network"]
    vapor = rate["vapor"]
    q = np.asarray(vapor[d.mb.RATE])
    flux = signed(pn.conns,vapor[GAS],vapor[X])
    incoming = np.zeros(pn.Np)
    np.add.at(incoming,pn.conns[:,0],-flux)
    np.add.at(incoming,pn.conns[:,1],flux)
    channel = inputs["boundary"]["channel_pores"]
    free = np.ones(pn.Np,bool)
    free[channel] = False
    free[inputs["boundary"]["bottom_pores"]] = False
    residual = incoming-q
    reported = rate["budget"]["vapor_balance"]
    tol = reported["tolerance_mol_per_s"]
    if np.max(np.abs(residual[free]),initial=0)>tol:
        raise AssertionError("independent signed nodal flux closure failed")
    if abs(float(incoming[channel].sum())-reported[d.mb.OUT])>tol:
        raise AssertionError("independent signed boundary flux check failed")
    return {"potential":vapor[X],"q":q,"signed_water_a_to_b":flux,"node_water_incoming":incoming,
            "gross_condensation":float(q[q>0].sum()),"gross_evaporation":float(-q[q<0].sum()),
            "active_conductance":vapor[GAS],"balance":reported,"owner_records":rate["budget"]["records"],
            "owner_net_condensing":sum(r["net_mol_per_s"] for r in rate["budget"]["records"] if r["net_mol_per_s"]>0),
            "owner_net_evaporating":-sum(r["net_mol_per_s"] for r in rate["budget"]["records"] if r["net_mol_per_s"]<0),
            "native_solves":rate["fickian_solves"],"contacts":state["throat.endpoint_contact"],
            "state":{k:state[k] for k in ("elapsed_time_s", "pore.liquid_owner_id","throat.liquid_owner_id",
                     "pore.prospective_nucleus_id","pore.liquid_volume","throat.liquid_volume",
                     "pore.liquid_capacity","throat.liquid_capacity")}}


def definition(inputs,root):
    st = root["state"]
    return {"edges":inputs["network"].conns,"boundary":inputs["boundary"],
            "xs":inputs["vapor"][d.mb.XS],"prescribed_g":inputs["vapor"][d.mb.G],
            "diameter_m":inputs["network"]["throat.diameter"],
            "inventory":{k:st[k] for k in ("pore.liquid_volume","throat.liquid_volume",
                        "pore.liquid_capacity","throat.liquid_capacity","throat.endpoint_contact",
                        "pore.liquid_owner_id","throat.liquid_owner_id")}}
