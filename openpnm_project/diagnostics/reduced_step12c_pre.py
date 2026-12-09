"""Opt-in A/B experiment. All liquid inputs are independent prescribed states."""
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import openpnm as op

from ..constants import WATER_MOLAR_MASS_KG_PER_MOL
from ..steps.reduced_capillary_pressure import calculate_reduced_capillary_pressure
from ..steps.reduced_liquid_ownership import build_evolution_state, interface_ownership
from ..steps.reduced_physical_liquid_state import build_physical_liquid_state, STEP9A_TOL
from ..steps.reduced_physical_vapor import solve_physical_vapor_diagnostic, PhysicalVaporConvergenceError
from ..steps.vapor_diffusion import paper_eq2_segment_conductance, paper_eq3_conduit_conductance
from ..steps.reduced_directional_front_diagnostic import (
    scratch, equilibrium, edge_audit, rate_scale, front_graph, solve_augmented,
)

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT/"outputs/structured_main/manual_reference_case"
OUTPUT = CASE/"diagnostics/step12c_pre"
SCHEMA = "reduced_partial_throat_comparison_v1"


def plain(value):
    if isinstance(value,dict):
        return {key:plain(item) for key,item in value.items()}
    if isinstance(value,(list,tuple)):
        return [plain(item) for item in value]
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    return value


def fingerprint(record):
    return hashlib.sha256(json.dumps(plain(record),sort_keys=True,allow_nan=False).encode()).hexdigest()


def segment_resistances(lengths, diameters, coefficients):
    lengths, diameters, coefficients = map(lambda x:np.asarray(x,float),(lengths,diameters,coefficients))
    g = paper_eq2_segment_conductance(coefficients,diameters/2,lengths)
    if g.shape!=(3,) or not np.isfinite(g).all() or np.any(g<=0):
        raise ValueError("Nonrepresentable segment conductance")
    r = 1/g
    dry = float(paper_eq3_conduit_conductance(*g))
    if not np.isfinite(r).all() or not np.isfinite(dry) or dry<=0:
        raise ValueError("Nonrepresentable series resistance")
    return r,dry


def _original_solution(pn,state,cap,g,xs,boundary):
    owner = interface_ownership(pn,state,cap,g)
    if not owner["executable"]:
        raise ValueError(f"Unresolved interface ownership: {owner['ambiguous'] or owner['unsupported_exchange']}")
    native = solve_physical_vapor_diagnostic(pn,state,dry_conductance=g,saturation_log_xb=xs,
             interface_ownership=owner,initial_active_mask=state["pore.active_equilibrium_interface"],**boundary)
    q = native["pore.liquid_phase_change_rate_mol_per_s"]
    x = native["pore.log_stagnant_gas_mole_fraction"]
    active_g = native["throat.active_vapor_conductance"]
    audit = edge_audit(pn.conns,active_g,x,q,native["vapor_outlet_rate_mol_per_s"],boundary["channel_pores"],
        boundary["bottom_pores"],boundary["bottom_rates"],rate_scale(g,xs,boundary["channel_log_xb"],boundary["bottom_rates"]))
    return {"x":x.tolist(),"q":q.tolist(),"xs":xs.tolist(),"conns":pn.conns.tolist(),"g":active_g.tolist(),
            "coords":pn.coords.tolist(),"canonical_to_scratch":list(range(pn.Np)),
            "active":np.flatnonzero(native["pore.active_equilibrium_interface"]).tolist(),
            "empty_active":np.flatnonzero(native["pore.empty_equilibrium_active"]).tolist(),
            "gas_eligible":np.flatnonzero(native["pore.empty_complementarity_eligible"]).tolist(),
            "history":native["history"],"native_solves":native["solver_call_count"],"audit":audit}


def _group_rates(solution,owner,revision,throat,model,side=None):
    rows = []
    empty = set(solution["empty_active"])
    for node in solution["active"]:
        q = float(solution["q"][node])
        if node < len(owner):
            if node in empty:
                key = f"nucleus:{node}"
            else:
                if owner[node]<0:
                    raise ArithmeticError("Active original interface has no assigned owner")
                key = f"owner:{int(owner[node])}"
            diagnostic = f"pore:{node}"
            original_pore = node
        else:
            key = f"owner:{int(solution['front_owner'])}"
            diagnostic = f"{model}:{revision}:throat:{throat}:side:{side}:{key}"
            original_pore = None
        rows.append({"key":diagnostic,"identity":key,"node":node,"original_pore":original_pore,
                     "virtual_original_throat":throat if original_pore is None else None,
                     "scratch_node":solution["canonical_to_scratch"][node],
                     "equilibrium_xb":solution["xs"][node],"q_mol_per_s":q})
    if len({r["key"] for r in rows})!=len(rows) or set(solution["active"])!={r["node"] for r in rows}:
        raise ArithmeticError("Duplicate or omitted interface contribution")
    groups = {key:[r["q_mol_per_s"] for r in rows if r["identity"]==key] for key in {r["identity"] for r in rows}}
    totals = {key:{"net":math.fsum(values),"condensation":math.fsum(v for v in values if v>0),
                   "evaporation":math.fsum(-v for v in values if v<0)} for key,values in sorted(groups.items())}
    residual = math.fsum([*(r["q_mol_per_s"] for r in rows),*(-v["net"] for v in totals.values())])
    if abs(residual)>32*np.finfo(float).eps*math.fsum(abs(r["q_mol_per_s"]) for r in rows):
        raise ArithmeticError("Identity grouping does not cover interface rates")
    return rows,totals,residual


def _forecast(q, deficit, density, *, resolution=0.):
    if q is None:
        return {"status":"unsupported","seconds":None}
    if q<=0:
        return {"status":"blocked_negative_rate" if q<0 else "quiescent","seconds":None}
    if q<=resolution:
        return {"status":"positive_below_numerical_resolution","seconds":None}
    if deficit<=0:
        return {"status":"no_remaining_stage","seconds":None}
    rate = q*(WATER_MOLAR_MASS_KG_PER_MOL/density)
    seconds = deficit/rate if rate>0 else math.inf
    return {"status":"frozen_rate_estimate" if math.isfinite(seconds) else "unrepresentable",
            "seconds":seconds if math.isfinite(seconds) else None,"volume_rate_m3_per_s":rate}


def _blocked(exc):
    return {"status":"blocked","reason":str(exc),"history":getattr(exc,"history",[]),"native_solves":len(getattr(exc,"history",[]))}


def compare_snapshot(pn,state,capillary, *, throat, lengths, diameters, coefficients, external_g,
                     temperatures, pressures, boundary, label, context, reorder=False, density=997.):
    """Compare two models on identical physical inputs and BCs."""
    before = fingerprint(state)
    r, dry = segment_resistances(lengths,diameters,coefficients)
    g = np.asarray([dry,*external_g],float)
    if len(g)!=pn.Nt or np.any(~np.isfinite(g)) or np.any(g<0) or throat!=0:
        raise ValueError("Invalid comparison conduit or matching external conductances")
    temperature, pressure = np.asarray(temperatures,float), np.asarray(pressures,float)
    with scratch(pn.coords,pn.conns) as thermo:
        xs = equilibrium(thermo,temperature,pressure)
    i,j = int(context["local_source"]),int(context["local_target"])
    tr_sat = float(state["throat.liquid_saturation"][throat])
    rs = r if pn.conns[throat,0]==i else r[::-1]
    record = {"schema":SCHEMA,"label":label,"context":context,"physical_revision":state["revision"],
              "physical_state_sha256":before,"elapsed_time_s":state["elapsed_time_s"],
              "state":plain(state),"physical_coords":pn.coords.tolist(),"physical_conns":pn.conns.tolist(),
              "saturation":tr_sat,"selected_throat":throat,"source":i,"target":j,
              "lengths_in_endpoint_order_m":plain(lengths),"diameters_in_endpoint_order_m":plain(diameters),
              "coefficients_in_endpoint_order_mol_per_m_s":plain(coefficients),
              "resistances_source_throat_target_s_per_mol":rs.tolist(),"dry_g":g.tolist(),
              "temperature_k":temperature.tolist(),"pressure_pa":pressure.tolist(),"boundary":plain(boundary),
              "density_kg_per_m3":density,"molar_mass_kg_per_mol":WATER_MOLAR_MASS_KG_PER_MOL,"models":{}}
    # Provide an independent scratch project for A as well.
    try:
        own = interface_ownership(pn,state,capillary,g)
        with scratch(pn.coords,pn.conns) as accepted:
            a = _original_solution(accepted,state,capillary,g,xs,boundary)
        a["status"] = "supported"
    except (ValueError,RuntimeError) as exc:
        a = _blocked(exc)
    record["models"]["A"] = a
    for model,interpolate in (("B",False),("B_thermal",True)):
        if model=="B_thermal" and np.all(temperature==temperature[0]) and np.all(pressure==pressure[0]):
            continue
        if not 0<tr_sat<1:
            reused = copy.deepcopy(a)
            reused["native_solves"] = 0
            reused["endpoint_rule"] = "exact_zero_original_nodal" if tr_sat==0 else "exact_full_accepted_nodal"
            record["models"][model] = reused
            continue
        try:
            graph = front_graph(pn,state,capillary,r,g,throat)
            b = solve_augmented(pn,graph,state,xs,temperature,pressure,np.asarray(lengths),boundary,
                                interpolate=interpolate,reorder=reorder)
            b.update(status="supported",front_owner=graph["owner"],front_g=graph["front_g"],
                     target_side=graph["target_side"],replaced_throat=throat)
        except (ValueError,RuntimeError) as exc:
            b = _blocked(exc)
        record["models"][model] = b

    source_key = f"owner:{int(state['pore.liquid_owner_id'][i])}"
    deficit = float(state["throat.liquid_capacity"][throat]-state["throat.liquid_volume"][throat])
    for model,solution in record["models"].items():
        if solution["status"]=="supported":
            rows,totals,residual = _group_rates(solution,own["pore.interface_owner_id"],state["revision"],
                                                throat,model,solution.get("target_side"))
            for physical in sorted(set(int(owner) for owner in state["pore.liquid_owner_id"] if owner>=0)):
                totals.setdefault(f"owner:{physical}",{"net":0.,"condensation":0.,"evaporation":0.})
            q = totals.get(source_key,{}).get("net",0.)
            port = len(pn.coords) if "front_g" in solution else i
            if tr_sat==1 and own["pore.supplied_empty_interface"][j]:
                port = j
            solution.update(interfaces=rows,identities=totals,identity_residual_mol_per_s=residual,
                            source_owner_net_mol_per_s=q,exchange_port=port,
                            comparison_exchange_potential=solution["xs"][port],
                            forecast=_forecast(q,deficit,density,resolution=solution["audit"]["rate_tolerance"]),
                            target_body_forecast=_forecast(
                                totals.get(f"owner:{int(state['pore.liquid_owner_id'][j])}",{}).get("net"),
                                float(state["pore.liquid_capacity"][j]-state["pore.liquid_volume"][j]),density,
                                resolution=solution["audit"]["rate_tolerance"])
                                if state["pore.liquid_owner_id"][j]>=0 and state["pore.liquid_owner_id"][j]!=state["pore.liquid_owner_id"][i] else None)
        solution["fingerprint"] = fingerprint({"model":model,"physical":before,"temperature":record["temperature_k"],
                                               "pressure":record["pressure_pa"],"boundary":record["boundary"],"solution":solution})
    if fingerprint(state)!=before:
        raise ArithmeticError("Diagnostic changed the prescribed liquid state")
    record["case_fingerprint"] = fingerprint(record)
    return record


def fixture_case(label, saturation, *, partition="throat", sign=1, reverse=False, nonisothermal=False,
                 target="empty", dry_source=False, eligible=False, reorder=False, source_branch=False,
                 singular=False, source_rate=0., reference=None, cold_target=False,
                 invalid_direction=False):
    """Three-node prescribed line, optionally with a source branch or isolated node."""
    i,j,k = (1,0,2) if reverse else (0,1,2)
    conns = [[0,1],[j,k]]
    if source_branch:
        conns.append([i,k])
    coords = np.zeros((4 if singular else 3,3))
    coords[[i,j,k],0] = [0,60e-6,120e-6]
    if singular:
        coords[3,1] = 60e-6
    lengths = np.array([10,40,10],float)*1e-6
    side_diameters = np.array([20,12 if partition=="throat" else 24,18],float)*1e-6
    # Synthetic diameter-squared diffusion area; audited liquid capacity
    # uses the matching cylinder's geometric volume.
    desired = np.array([.3,4,.55] if partition=="throat" else [3,.65,2.4])*1e8
    coeff = lengths/(desired*side_diameters**2)
    ext = [1/(.4e8 if partition=="throat" else 6e8)]
    if source_branch:
        ext.append(1/8e8)
    temperature = np.full(len(coords),350.15)
    pressure = np.full(len(coords),110000.)
    if nonisothermal:
        temperature[[i,j,k]] = [342,358,350]
        if cold_target:
            temperature[[i,j]] = temperature[[j,i]]
    cap_pore = np.full(len(coords),1e-14)
    cap_throat = np.full(len(conns),1e-15)
    cap_throat[0] = math.pi*side_diameters[1]**2/4*lengths[1]
    context = {"local_source":i,"local_target":j,"partition":partition,"normalized_synthetic_resistances":True,
               "prescription":target,"external_boundary":"single imposed reservoir through access resistor",
               "driving_sign_requested":sign}
    if reference is not None:
        lengths,side_diameters,coeff = (np.array(reference[key],float) for key in
            ("local_lengths_m","local_diameters_m","local_coefficients_mol_per_m_s"))
        ext = [float(reference["external_g"])]
        temperature[:] = reference["temperature_k"]
        pressure[:] = reference["pressure_pa"]
        cap_pore[:] = reference["capacity_pore_m3"]
        cap_throat[:] = reference["capacity_throat_m3"]
        coords = np.array(reference["coords_m"])
        context.update(reference)
    if reverse:
        lengths,side_diameters,coeff = lengths[::-1],side_diameters[::-1],coeff[::-1]
    pv = np.zeros(len(coords))
    tv = np.zeros(len(conns))
    po = np.full(len(coords),-1,int)
    to = np.full(len(conns),-1,int)
    src, dst = to.copy(),to.copy()
    contact = np.zeros((len(conns),2),bool)
    isolated = np.zeros(len(conns),bool)
    owner_source = int(context.get("source_owner_id",71))
    owner_target = int(context.get("target_owner_id",93))
    if not dry_source:
        pv[i]=cap_pore[i]
        po[i]=owner_source
    if target in ("partial","ambiguous","full","connected"):
        pv[j] = cap_pore[j]*(float(context.get("target_saturation",.4)) if target in ("partial","ambiguous") else 1.)
        po[j] = owner_source if target=="connected" else owner_target
    if saturation:
        tv[0] = saturation*cap_throat[0]
        if target in ("isolated","unresolved"):
            if target=="isolated":
                to[0]=401
                isolated[0]=True
        else:
            src[0],dst[0],to[0] = i,j,owner_source
            if invalid_direction:
                src[0] = k
            contact[0,int(reverse)] = True
            if target=="connected":
                contact[0,:]=True
    seeds = np.zeros(len(coords),bool)
    permit = np.zeros(len(coords),bool)
    if eligible:
        seeds[j]=permit[j]=True
    with scratch(coords,conns) as pn:
        pn["pore.diameter"] = np.full(len(coords),20e-6)
        pn["throat.diameter"] = np.full(len(conns),side_diameters[1])
        cap = calculate_reduced_capillary_pressure(pn, {},source_pores=[],channel_pores=[k])
        static = build_physical_liquid_state(pn,seeds,eligible_mask=permit,pore_capacity=cap_pore,
            throat_capacity=cap_throat,pore_liquid_volume=pv,throat_liquid_volume=tv)
        state = build_evolution_state(pn,static,cap,pore_owner=po,throat_owner=to,endpoint_contact=contact,
                        source_pore=src,target_pore=dst,isolated=isolated,active_equilibrium_mask=seeds,
                        allow_unresolved=target=="unresolved")
        xs = equilibrium(pn,temperature,pressure)
        xc = float(reference["external_x"] if reference is not None else
                   (xs[i]+(xs[j]-xs[i])*.21 if nonisothermal else xs[i]-.012*sign))
        boundary = {"channel_pores":np.array([k]),"bottom_pores":np.array([j] if source_rate else [],int),
                    "bottom_rates":np.array([source_rate] if source_rate else [],float),"channel_log_xb":xc}
        return compare_snapshot(pn,state,cap,throat=0,lengths=lengths,diameters=side_diameters,coefficients=coeff,
              external_g=ext,temperatures=temperature,pressures=pressure,boundary=boundary,label=label,
              context=context,reorder=reorder,density=float(context.get("density_kg_per_m3",997.)))

def reference_inputs(case_dir, dimension):
    """Validate original restart and reconstruct its actual Eq. (2) segments."""
    from .reduced_step12a import initial_timing_inputs
    from .reduced_step12ab import load_first_reference_event, FOLDER
    from ..steps.case_setup import _add_reduced_h2o_vapor_transport_properties, _add_paper_eq2_eq3_conduit_lengths

    saved = load_first_reference_event(case_dir)
    child, refreshed = saved["state"], saved["refresh"]
    if refreshed["status"]!="converged":
        raise ValueError(f"Child refresh is {refreshed['status']}")
    candidates = [r for r in saved["summary"]["candidate_records"] if r.get("candidate_available")]
    if len(candidates)!=1:
        raise ValueError(f"Expected one read-only outward candidate, found {len(candidates)}")
    candidate = candidates[0]
    t,i,j = (candidate[k] for k in ("candidate_throat_id","source_pore_id","target_pore_id"))
    with initial_timing_inputs(case_dir) as (inputs,_,__):
        original = inputs["network"]
        if not child["pore.full"][i] or child["throat.liquid_volume"][t]!=0:
            raise ValueError("Selected candidate is not the expected dry throat at a full source")
        temperature = inputs["vapor"]["pore.temperature_k"]
        pressure = inputs["vapor"]["pore.pressure_pa"]
        dry = inputs["vapor"]["throat.active_vapor_conductance"]
        with np.load(Path(case_dir)/FOLDER/"reduced_step12ab_fields.npz",allow_pickle=False) as arrays:
            x = arrays["refresh/vapor/pore.log_stagnant_gas_mole_fraction"]
            active_g = arrays["refresh/vapor/throat.active_vapor_conductance"]
        with scratch(original.coords,original.conns) as pn:
            for prop in ("pore.diameter","throat.diameter"):
                pn[prop] = original[prop].copy()
            _add_paper_eq2_eq3_conduit_lengths(pn)
            pn.add_model(propname="throat.diffusive_size_factors",model=op.models.geometry.diffusive_size_factors.spheres_and_cylinders)
            air = op.phase.Phase(network=pn)
            air["pore.temperature"],air["pore.pressure"] = temperature.copy(),pressure.copy()
            _add_reduced_h2o_vapor_transport_properties(air,pn)
            air.regenerate_models()
            a,b = pn.conns[t]
            lengths = pn["throat.conduit_lengths"][t]
            diameters = [pn["pore.diameter"][a],pn["throat.diameter"][t],pn["pore.diameter"][b]]
            cD = air["pore.stagnant_film_transport_coefficient"]
            coeff = [cD[a],air["throat.stagnant_film_transport_coefficient"][t],cD[b]]
            order = slice(None) if a==i else slice(None,None,-1)
            lengths,diameters,coeff = (np.array(p)[order] for p in (lengths,diameters,coeff))
            r,recovered = segment_resistances(lengths,diameters,coeff)
            if not math.isclose(recovered,float(dry[t]),rel_tol=1e-12):
                raise ValueError(f"Reconstructed Eq. (2)–(3) does not match archived dry conductance for throat {t}")
        neighbor_options = []
        for edge in original.find_neighbor_throats([j]):
            if edge == t or active_g[edge]<=0:
                continue
            other = int(next(p for p in original.conns[edge] if p!=j))
            if child["pore.liquid_volume"][other]==0:
                neighbor_options.append((float(active_g[edge]),int(edge),other))
        if not neighbor_options:
            raise ValueError("No accessible dry external neighbor for selected local comparison")
        external_g,external_edge,k = max(neighbor_options)
        source_owner = int(child["pore.liquid_owner_id"][i])
        target_owner = int(child["pore.liquid_owner_id"][j])
        budgets = {row["identity_id"]:row["net_mol_per_s"] for row in refreshed["budget"]["records"]
                   if row["identity_kind"]=="physical_owner"}
        density = float(inputs["water_density_kg_per_m3"])
        stages = []
        for event in saved["events"]:
            if event["status"]!="filling_pore":
                continue
            q = budgets[event["owner_id"]]
            deficit = event["current_sub_event_deficit_m3"]
            forecast = _forecast(q,deficit,density)
            stages.append({"pore_id":event["target_pore_id"],"owner_id":event["owner_id"],
                           "deficit_m3":deficit,"rate_mol_per_s":q,**forecast})
        finite = [r for r in stages if r["seconds"] is not None]
        first_body = min(finite,key=lambda row:(row["seconds"],row["pore_id"])) if finite else None
        target_body = next((r for r in stages if r["pore_id"]==j),None)
        throat_cap = float(child["throat.liquid_capacity"][t])
        outgoing = _forecast(budgets[source_owner],throat_cap,density)
        fraction = (first_body["seconds"]/outgoing["seconds"] if first_body and outgoing["seconds"] else None)
        target_fraction = float(child["pore.liquid_saturation"][j])
        report = {"case":dimension,"reference_status":"validated","physical_revision":child["revision"],
                  "rate_revision":refreshed["rate_revision"],"rate_fingerprint":refreshed["fingerprint"],
                  "elapsed_time_s":child["elapsed_time_s"],"liquid_m3":saved["ledger"]["actual_m3"],
                  "owners":child["physical_cluster_count"],"full_pores":int(child["pore.full"].sum()),
                  "partial_pores":int(child["pore.partial"].sum()),"filled_throats":int(np.count_nonzero(child["throat.liquid_volume"])),
                  "pending_claims":len(saved["summary"]["claims"]),"pending_claims_hash":fingerprint(saved["summary"]["claims"]),
                  "lineage_hash":fingerprint(saved["lineage"]),
                  "candidate":candidate,"source_owner_id":source_owner,"target_owner_id":target_owner,
                  "source_owner_refresh_q":budgets[source_owner],"target_owner_refresh_q":budgets.get(target_owner),
                  "target_saturation":target_fraction,"earliest_body":first_body,"target_body":target_body,
                  "body_obligations_forecasts":stages,"selected_throat_forecast":outgoing,
                  "forecast_partial_fraction":fraction,"archived_dry_g":float(dry[t]),"reconstructed_dry_g":recovered,
                  "resistances_source_throat_target_s_per_mol":r.tolist(),
                  "local_lengths_m":lengths.tolist(),"local_diameters_m":diameters.tolist(),
                  "local_coefficients_mol_per_m_s":coeff.tolist(),"external_g":external_g,
                  "external_original_throat":external_edge,"external_original_pore":k,"external_x":float(x[k]),
                  "external_boundary":"archived X_B of dry neighbor, imposed through its retained dry access conduit",
                  "original_pores":[i,j,k],"original_throats":[t,external_edge],
                  "coords_m":original.coords[[i,j,k]].tolist(),"temperature_k":temperature[[i,j,k]].tolist(),
                  "pressure_pa":pressure[[i,j,k]].tolist(),"density_kg_per_m3":density,
                  "capacity_pore_m3":child["pore.liquid_capacity"][[i,j,k]].tolist(),
                  "capacity_throat_m3":child["throat.liquid_capacity"][[t,external_edge]].tolist(),
                  "normalized_synthetic_resistances":False}
        return report


def reference_experiment(case_dir, dimension):
    try:
        info = reference_inputs(case_dir,dimension)
    except (FileNotFoundError,ValueError,AssertionError,KeyError,RuntimeError) as exc:
        return {"case":dimension,"reference_status":"reference_review_blocked","reason":str(exc)},[]
    fraction = info["forecast_partial_fraction"]
    points = [0,.01,.1,.5,.9,.99]
    if fraction is not None and 0<fraction<1:
        points.append(fraction)
    target = "empty" if info["target_owner_id"]<0 else "partial"
    if target=="empty":
        points.append(1.)
    results = [fixture_case(f"reference_{dimension}_{s:.12g}",s,target=target,reference=info)
               for s in sorted(set(points))]
    return info,results


SWEEP = (0.,1e-7,.01,.1,.25,.5,.75,.9,.99,1-1e-7,1.)


def synthetic_experiment():
    rows = [fixture_case(f"{partition}_{sign:+d}_{s:.8g}",s,partition=partition,sign=sign)
            for partition in ("throat","access") for sign in (-1,0,1) for s in SWEEP]
    specific = (
        ("dry",0,{"dry_source":True}),
        ("source_branch",.5,{"source_branch":True}),
        ("reversed",.5,{"reverse":True}),
        ("scratch_permuted",.5,{"reorder":True}),
        ("temperature",.5,{"nonisothermal":True}),
        ("temperature_reversed",.5,{"nonisothermal":True,"reverse":True}),
        ("partial_target",.5,{"target":"partial","nonisothermal":True,"source_branch":True}),
        ("partial_target_reversed",.5,{"target":"partial","nonisothermal":True,"source_branch":True,"reverse":True}),
        ("target_empty_condensation",.5,{"eligible":True,"nonisothermal":True,"cold_target":True,"sign":1}),
        ("target_empty_releases",.5,{"eligible":True,"sign":-1}),
        ("source_term",.5,{"source_rate":3e-10,"sign":-1}),
        ("established_contact",1.,{"target":"connected"}),
        ("full_full_gap",.5,{"target":"full"}),
        ("isolated",.5,{"target":"isolated"}),
        ("unresolved",.5,{"target":"unresolved"}),
        ("ambiguous_at_completion",1.,{"target":"ambiguous"}),
        ("singular_gas_component",.5,{"singular":True}),
    )
    rows.extend(fixture_case(name,s,**options) for name,s,options in specific)
    return rows


def pair_values(record):
    a,b = (record["models"][k] for k in ("A","B"))
    qa,qb = (model.get("source_owner_net_mol_per_s") for model in (a,b))
    at,bt = (model.get("forecast",{}).get("seconds") for model in (a,b))
    scale = max((m.get("audit",{}).get("rate_tolerance",0) for m in (a,b)),default=0)
    return {"case":record["label"],"saturation":record["saturation"],
            "A_status":a["status"],"B_status":b["status"],"A_rate_mol_per_s":qa,"B_rate_mol_per_s":qb,
            "B_minus_A_mol_per_s":None if qa is None or qb is None else qb-qa,
            "relative_to_abs_A":None if qa is None or qb is None or abs(qa)<=scale else (qb-qa)/abs(qa),
            "A_time_s":at,"B_time_s":bt,"B_minus_A_time_s":None if at is None or bt is None else bt-at,
            "A_reason":a.get("reason"),"B_reason":b.get("reason")}


def _write(path, value):
    path.write_text(json.dumps(plain(value),indent=2,allow_nan=False),encoding="utf-8")


def export_comparison(root, name, rows, info):
    folder = Path(root)/name
    folder.mkdir(parents=True,exist_ok=True)
    data = {"schema":SCHEMA,"metadata":info,"cases":rows}
    data["fingerprint"] = fingerprint(data)
    _write(folder/"comparison.json",data)
    paired = [pair_values(row) for row in rows]
    if paired:
        with (folder/"paired_rates.csv").open("w",encoding="utf-8",newline="") as stream:
            out = csv.DictWriter(stream,fieldnames=list(paired[0]))
            out.writeheader()
            out.writerows(paired)
    return folder/"comparison.json"


def load_comparison(path):
    """Verify both levels' archived input/solution bindings and balances, without solving."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    digest = data.pop("fingerprint")
    if data["schema"]!=SCHEMA or fingerprint(data)!=digest:
        raise ValueError("Comparison archive fingerprint mismatch")
    for row in data["cases"]:
        expected = row["case_fingerprint"]
        if fingerprint({k:v for k,v in row.items() if k!="case_fingerprint"})!=expected or fingerprint(row["state"])!=row["physical_state_sha256"]:
            raise ValueError("Prescribed snapshot fingerprint mismatch")
        b = row["boundary"]
        for model,solution in row["models"].items():
            if fingerprint({"model":model,"physical":row["physical_state_sha256"],"temperature":row["temperature_k"],
                            "pressure":row["pressure_pa"],"boundary":b,
                            "solution":{k:v for k,v in solution.items() if k!="fingerprint"}})!=solution["fingerprint"]:
                raise ValueError("Model-specific solution fingerprint mismatch")
            if solution["status"]!="supported":
                continue
            x,g,q = (np.asarray(solution[k],float) for k in ("x","g","q"))
            audit = solution["audit"]
            scale = rate_scale(g,solution["xs"],b["channel_log_xb"],b["bottom_rates"])
            edge_audit(solution["conns"],g,x,q,audit["outlet"],np.asarray(b["channel_pores"],int),
                np.asarray(b["bottom_pores"],int),np.asarray(b["bottom_rates"],float),scale)
            nodes = [r["node"] for r in solution["interfaces"]]
            if sorted(nodes)!=solution["active"] or len(set(nodes))!=len(nodes):
                raise ValueError("Archived interfaces do not provide exact native contribution coverage")
    return {**data,"fingerprint":digest}


def run_comparison(*, enabled=False, root=OUTPUT):
    if not isinstance(enabled,bool):
        raise ValueError("enabled must be boolean")
    if not enabled:
        return None
    archived = {"synthetic":export_comparison(root,"synthetic",synthetic_experiment(),
                    {"reference_status":"prescribed synthetic cases","state_note":"independent snapshots, no evolution"})}
    for dimension,source in (("3d",CASE),("2d",CASE/"diagnostics_2d/reference")):
        info,rows = reference_experiment(source,dimension)
        archived["reference_"+dimension] = export_comparison(root,"reference_"+dimension,rows,info)
    return archived


