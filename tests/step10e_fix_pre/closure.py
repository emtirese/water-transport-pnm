"""Diagnostic mouth geometry and inventory graph. Never used by production."""
from collections import defaultdict
from fractions import Fraction
import math

import numpy as np

from openpnm_project.steps.reduced_liquid_ownership import _components
from openpnm_project.steps.reduced_physical_liquid_state import STEP9A_TOL


def unit(vector):
    vector=np.asarray(vector,float)
    size=np.linalg.norm(vector)
    if not math.isfinite(size) or size<=0:
        raise ValueError("A finite nonzero direction is required")
    return vector/size


def sphere_cap(radius,depth):
    return math.pi*depth**2*(radius-depth/3)


def mouth_geometry(radius,aperture,center,normal,entry,capacity):
    """Planar front through an ideal circular disk. Exposure is a bracket."""
    if not 0<=aperture<=radius or not capacity>0 or not radius>0:
        return {"status":"unsupported_mouth_geometry"}
    n,m=unit(entry),unit(normal)
    axial=float(n@np.asarray(center,float))
    transverse=aperture*np.linalg.norm(np.cross(n,m))
    lower,upper=axial-transverse,axial+transverse
    slack=16*np.finfo(float).eps*radius
    if lower< -radius-slack or upper>radius+slack:
        return {"status":"mouth_outside_ideal_sphere","projected_bounds_m":[lower,upper]}
    depths=[min(2*radius,max(0.,radius-u)) for u in (upper,lower)]
    v_sphere=sphere_cap(radius,2*radius)
    raw=[sphere_cap(radius,h) for h in depths]
    fractions=[v/v_sphere for v in raw]
    return {"status":"exposure_bracket_only","projected_bounds_m":[lower,upper],"front_depths_m":depths,
            "gas_volume_sphere_m3":raw,"sphere_total_m3":v_sphere,"capacity_m3":capacity,
            "sphere_to_capacity_ratio":v_sphere/capacity,"withdrawal_fraction":fractions,
            "withdrawal_normalized_m3":[f*capacity for f in fractions]}


def exposure(geometry,withdrawn):
    if geometry["status"]!="exposure_bracket_only":
        return geometry["status"]
    first,last=geometry["withdrawal_normalized_m3"]
    return "dry_mouth" if withdrawn>=last else "partial_aperture" if withdrawn>=first else "wet_mouth"


def event_bracket(geometry,magnitude,growth,horizon,clock, *, volume_already_withdrawn=0.):
    """Exact stored ratios and no positive progress at an unrepresentable clock."""
    if geometry["status"]!="exposure_bracket_only":
        return {"status":"geometry_unsupported"}
    bound=[Fraction(max(0.,q-volume_already_withdrawn))/Fraction(magnitude)
           for q in geometry["withdrawal_normalized_m3"]]
    timing={}
    for name,value in zip(("first_exposure","last_exposure"),bound):
        limiter=min(value,Fraction(growth),Fraction(horizon))
        at=float(Fraction(clock)+limiter)
        timing[name]={"onset_s":float(value),"next_s":float(limiter),"at_s":at,
               "order_relative_to_growth":"equal" if value==Fraction(growth) else "earlier" if value<Fraction(growth) else "later",
               "status":"same_time_needs_refresh" if limiter==0 else
                        "unresolvable_clock" if at<=clock else "hypothetical_only"}
    return timing


def geometry_on_network(network,state,pore,entry_from,throat,diameter, *, axial_offset=None):
    conns=network.conns
    neighbor=int(next(p for p in conns[throat] if p!=pore))
    x0=network.coords[pore]
    m=unit(network.coords[neighbor]-x0)
    n=unit(network.coords[entry_from]-x0)
    radius=float(network["pore.diameter"][pore])/2
    aperture=float(diameter)/2
    capacity=float(state["pore.liquid_capacity"][pore])
    if not 0<aperture<=radius:
        return {"status":"unsupported_mouth_geometry","radius_m":radius,"aperture_m":aperture}
    axial=math.sqrt(max(0.,radius**2-aperture**2)) if axial_offset is None else axial_offset
    info=mouth_geometry(radius,aperture,m*axial,m,n,capacity)
    return {**info,"radius_m":radius,"aperture_m":aperture,"assumed_center_relative_m":(m*axial).tolist(),
            "gas_entry_unit":n.tolist(),"mouth_normal_unit":m.tolist(),"entry_pore":entry_from,
            "source_pore":pore,"neighbor_pore":neighbor,"throat":throat,
            "assumption":"sphere with normalized capacity and circular coaxial mouth; no measured mouth or interface position"}


def shadow_graph(network,state,pv,tv,release=()):
    """Track parcels through contact edits without granting solver admissibility."""
    contact=state["throat.endpoint_contact"].copy()
    contact &= (tv>0)[:,None] & (pv[network.conns]>0)
    for t,p in release:
        endpoint=np.flatnonzero(network.conns[t]==p)
        if len(endpoint)!=1 or not contact[t,endpoint[0]]:
            raise ValueError("Cannot create or repeatedly remove a contact")
        contact[t,endpoint[0]]=False
    assert np.all(~contact | state["throat.endpoint_contact"])
    volumes=np.r_[pv,tv]
    capacity=np.r_[state["pore.liquid_capacity"],state["throat.liquid_capacity"]]
    assert np.all(np.isfinite(volumes)) and np.all((volumes>=0)&(volumes<=capacity))
    owner=np.r_[state["pore.liquid_owner_id"],state["throat.liquid_owner_id"]]
    labels,positive=_components(network,{"pore.liquid_volume":pv,"throat.liquid_volume":tv,
                                        "throat.endpoint_contact":contact})
    groups=defaultdict(list)
    for node in np.flatnonzero(positive):
        groups[int(labels[node])].append(int(node))
    old={int(o) for o in owner if o>=0}
    next_id=max(old|{network.Np-1})+1
    used=set()
    partitions=[]
    for nodes in sorted(groups.values(),key=lambda m:m[0]):
        incoming=sorted({int(owner[n]) for n in nodes if owner[n]>=0})
        if len(incoming)!=1:
            raise ValueError("Diagnostic contact loss cannot attach or merge parcels")
        former=incoming[0]
        if former in used:
            ident=next_id
            next_id+=1
        else:
            ident=former
            used.add(former)
        partitions.append({"owner":ident,"parent_owner":former,
                           "pores":[n for n in nodes if n<network.Np],
                           "throats":[n-network.Np for n in nodes if n>=network.Np],
                           "volume_m3": math.fsum(volumes[n] for n in nodes)})
    total=math.fsum(volumes)
    residual=math.fsum(r["volume_m3"] for r in partitions)-total
    bound=64*np.finfo(float).eps*max(total,np.finfo(float).tiny)
    assert abs(residual)<=bound
    invalid=[int(t) for t in np.flatnonzero(contact.any(axis=1)) if
             pv[state["throat.invasion_source_pore"][t]]!=state["pore.liquid_capacity"][state["throat.invasion_source_pore"][t]]]
    return {"contacts":contact.tolist(),"subcomponents":partitions,"unassigned_volume_m3":0.,
            "orphan_throats":np.flatnonzero((tv>0)&~contact.any(axis=1)).tolist(),
            "inventory_m3":total,"partition_residual_m3":residual,"partition_bound_m3":bound,
            "nonfull_source_throats":invalid}


def inventory_scale(volume,capacity):
    return {"volume_m3":volume,"capacity_m3":capacity,"fraction_of_capacity":volume/capacity,
            "capacity_ulp_m3":math.ulp(capacity),"volume_in_capacity_ulps":volume/math.ulp(capacity),
            "activity_threshold_m3":capacity*STEP9A_TOL.inventory_relative,
            "active_by_step9a":volume>capacity*STEP9A_TOL.inventory_relative}

