"""Experimental gas-side terminals on disposable OpenPNM graphs."""
from collections import defaultdict
from contextlib import contextmanager
import math

import numpy as np
import openpnm as op
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .reduced_liquid_ownership import interface_ownership
from .reduced_physical_liquid_state import STEP9A_TOL
from .reduced_saturation_pressure import ensure_reduced_antoine_saturation_pressure
from .vapor_diffusion import _run_openpnm_stagnant_film_transport


@contextmanager
def scratch(coords, conns):
    pn = op.network.Network(coords=np.asarray(coords, float).copy(), conns=np.asarray(conns, int).reshape(-1, 2).copy())
    try:
        yield pn
    finally:
        op.Workspace().close_project(pn.project)


def equilibrium(network, temperatures, pressures):
    psat = ensure_reduced_antoine_saturation_pressure({"network": network}, temperature_k=temperatures)
    if np.any(~np.isfinite(pressures)) or np.any(pressures <= psat):
        raise ValueError("Require finite 0 < saturation pressure < absolute pressure")
    return np.log1p(-psat/pressures)


def edge_audit(conns, g, x, q, reported_outlet, channel, bottom, source, scale):
    terms = defaultdict(list)
    for (a, b), conductance in zip(conns, g):
        flux = float(conductance*(x[a]-x[b]))
        terms[a].append(flux)
        terms[b].append(-flux)
    direct = np.array([math.fsum(terms[i]) for i in range(len(x))])
    residual = direct - q
    residual[bottom] += source
    residual[channel] = 0.
    err = float(np.max(np.abs(residual), initial=0))
    outlet = math.fsum(direct[channel])
    gen = math.fsum(source)
    balance = math.fsum((gen, -float(reported_outlet), -math.fsum(q)))
    tol = max(STEP9A_TOL.rate_relative, STEP9A_TOL.rate_roundoff_multiplier*np.finfo(float).eps)*scale
    domain_tol = max(tol, STEP9A_TOL.rate_relative*max(abs(gen), abs(outlet), math.fsum(np.abs(q))))
    if err > tol or max(abs(outlet-reported_outlet), abs(balance)) > domain_tol:
        raise ArithmeticError("Native solution fails independent vapor/contribution balance")
    return {"generation":gen,"outlet":float(reported_outlet),"independent_outlet":outlet,
            "vapor_residual":balance,"independent_balance":math.fsum((gen,-outlet,-math.fsum(q))),
            "max_nodal_residual":err,"nodal_residual":residual.tolist(),
            "rate_tolerance":tol,"domain_tolerance":domain_tol}


def rate_scale(g, xs, xc, source):
    return max(float(np.max(g, initial=0))*max(float(np.max(np.abs(xs), initial=0)), abs(xc)),
               float(np.max(source, initial=0)), np.finfo(float).tiny)


def front_graph(network, state, capillary, resistances, g, throat):
    """Build one gas-target link and omit the original directional conduit."""
    own = interface_ownership(network,state,capillary,g)
    if not own["executable"]:
        raise ValueError(f"Unresolved interface ownership: {own['ambiguous'] or own['unsupported_exchange']}")
    active = np.asarray(g)*state["throat.gas_accessible"]
    i = int(state["throat.invasion_source_pore"][throat])
    j = int(state["throat.invasion_target_pore"][throat])
    conns = network.conns
    left, right = map(int,conns[throat])
    if {i,j}!={left,right} or not state["throat.liquid_attached"][throat]:
        raise ValueError("Directional metadata is missing or inconsistent")
    if state["pore.full"][j]:
        raise ValueError("Full–full internal gas gap requires a separate gas storage/contact closure")
    side = 0 if i==left else 1
    ri, rt, rj = np.asarray(resistances)[[0,1,2] if side==0 else [2,1,0]]
    s = float(state["throat.liquid_saturation"][throat])
    if not 0<s<1:
        raise ValueError("Directional front requires a strict partial plug")
    resistance = (1-s)*rt+rj
    if not math.isfinite(resistance) or resistance<=0:
        raise ValueError("Nonrepresentable front resistance")
    front_g = 1./resistance
    if not math.isfinite(front_g) or front_g<=0:
        raise ValueError("Nonrepresentable front conductance")
    keep = np.arange(network.Nt)!=throat
    return {"conns":np.vstack([conns[keep],[j,network.Np]]),
            "g":np.r_[active[keep],front_g],"source":i,"target":j,"target_side":1-side,
            "saturation":s,"owner":int(state["throat.liquid_owner_id"][throat]),
            "resistances_ohm_style_s_per_mol":[float(ri),float(rt),float(rj)],
            "front_g":front_g,"original_interface_owner":own["pore.interface_owner_id"].copy()}


def solve_augmented(network, graph, state, xs, temperatures, pressures, lengths, boundary,
                    *, interpolate=False, reorder=False):
    """Use the accepted native kernel with a scratch-only active-set driver.

    The production active set assumes every equilibrium terminal maps to an
    original pore. The added terminal has no physical state on this graph.
    """
    s, i, j = (graph[k] for k in ("saturation","source","target"))
    sp, lt, tp = [float(v) for v in lengths] if graph["target_side"]==1 else [float(v) for v in lengths[::-1]]
    fraction = (sp+s*lt)/(sp+lt+tp)
    T = (1-fraction)*temperatures[i]+fraction*temperatures[j]
    P = (1-fraction)*pressures[i]+fraction*pressures[j]
    front_position = (1-fraction)*network.coords[i]+fraction*network.coords[j]
    coords = np.vstack([network.coords,front_position])
    conns, g = graph["conns"], graph["g"]
    perm = np.arange(len(coords))[::-1] if reorder else np.arange(len(coords))
    inverse = np.argsort(perm)
    channel = boundary["channel_pores"]
    bottom = boundary["bottom_pores"]
    source = boundary["bottom_rates"]
    xc = boundary["channel_log_xb"]
    with scratch(coords[perm],inverse[conns]) as pn:
        front_xs = float(xs[i])
        if interpolate:
            eq = equilibrium(pn,np.r_[temperatures,T][perm],np.r_[pressures,P][perm])[inverse]
            front_xs = float(eq[-1])
        eq = np.r_[xs,front_xs]
        scale = rate_scale(g,eq,xc,source)
        tol = max(STEP9A_TOL.rate_relative,STEP9A_TOL.rate_roundoff_multiplier*np.finfo(float).eps)*scale
        constrained = np.zeros(len(coords),bool)
        constrained[np.r_[channel,bottom]] = True
        incident = np.zeros(len(coords),bool)
        positive = conns[g>0]
        incident[np.unique(positive)] = True
        finite = np.r_[graph["original_interface_owner"]>=0,True]
        if np.any(finite & constrained):
            raise ValueError("Finite inventory conflicts with external vapor BC")
        equilibrium_terminal = finite & incident
        numerical_anchor = finite & ~incident
        eligible = np.r_[state["pore.nucleation_eligible"],False] & incident & ~finite & ~constrained
        active = eligible & np.r_[state["pore.active_equilibrium_interface"],False]
        edges = coo_matrix((np.ones(len(positive)), (positive[:,0],positive[:,1])), shape=(len(coords),len(coords)))
        _, labels = connected_components(edges,directed=False)
        phase = op.phase.Phase(network=pn)
        phase["throat.stagnant_film_diffusive_conductance"] = g.copy()
        seen, history = set(), []
        for iteration in range(STEP9A_TOL.max_active_set_iterations):
            if active.tobytes() in seen:
                raise ValueError("Experimental empty-site active set cycled")
            seen.add(active.tobytes())
            sites = active | equilibrium_terminal
            anchors = np.flatnonzero(sites | numerical_anchor)
            if set(labels)!=set(labels[np.r_[anchors,channel]]):
                raise ValueError("Unanchored gas component in directional scratch graph")
            fd, raw = _run_openpnm_stagnant_film_transport(pn,phase,top_channel=inverse[channel],bottom=inverse[bottom],
                channel_log_stagnant_mole_fraction=xc,bottom_rates=source,channel_boundary_model="dirichlet",
                channel_transformed_conductance_mol_per_s=np.zeros(len(coords)),
                interface_pores=inverse[anchors],interface_log_stagnant_mole_fraction=eq[anchors])
            x = raw[inverse].copy()
            q = np.zeros(len(coords))
            q[sites] = np.asarray(fd.rate(pores=inverse[np.flatnonzero(sites)],mode="single"))
            outlet = float(np.sum(fd.rate(pores=inverse[channel])))
            if not np.isfinite(x).all() or not np.isfinite(q).all():
                raise ValueError("Nonfinite directional vapor solution")
            release = active & (q < -tol)
            activate = eligible & ~active & (x < eq-STEP9A_TOL.potential_absolute)
            history.append({"iteration":iteration+1,"active_empty":np.flatnonzero(active).tolist(),
                            "release":np.flatnonzero(release).tolist(),"activate":np.flatnonzero(activate).tolist()})
            if not np.any(release | activate):
                break
            active = (active & ~release) | activate
        else:
            raise ValueError("Experimental active-set iteration limit")
        if np.any(q[active] < -tol) or np.any(x[eligible & ~active]<eq[eligible & ~active]-STEP9A_TOL.potential_absolute):
            raise ArithmeticError("Experimental empty-site complementarity failed")
        audit = edge_audit(conns,g,x,q,outlet,channel,bottom,source,scale)
    return {"x":x.tolist(),"q":q.tolist(),"xs":eq.tolist(),"active":np.flatnonzero(sites).tolist(),
            "empty_active":np.flatnonzero(active).tolist(),"gas_eligible":np.flatnonzero(eligible).tolist(),
            "conns":conns.tolist(),"g":g.tolist(),"coords":coords.tolist(),"canonical_to_scratch":inverse.tolist(),
            "history":history,"native_solves":len(history),"audit":audit,
            "front_temperature_k":float(T if interpolate else temperatures[i]),
            "front_pressure_pa":float(P if interpolate else pressures[i]),
            "front_position_fraction":float(fraction)}

