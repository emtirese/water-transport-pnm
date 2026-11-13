"""G2b isothermal, dry vapor verification using prepared native OpenPNM FD.

No independent diffusion solver or transport matrix. Signed flux budgets are
post-processing of the native solution, not source/outlet corrections.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from copy import deepcopy
import csv
import hashlib
import importlib
import json
from pathlib import Path
import re

import numpy as np
import openpnm as op
from unittest.mock import patch

from ..geometry.bpp_microgrooves import ROOT, OUTPUT_RELATIVE, add_bpp_microgrooves
from ..geometry.bpp_microgroove_transport_properties import (
    VAPOR, CATEGORIES, assumed_test_parameters, build_transport_pair, assemble_case, prepare_algorithms,
    refresh_transport_properties, validate_algorithm,
)
from ..steps.vapor_diffusion import (
    solve_vapor_diffusion, log_variable_to_stagnant_mole_fraction,
    stagnant_mole_fraction_to_h2o_mole_fraction, h2o_mole_fraction_to_concentration,
)
from ..steps.reduced_saturation_pressure import reduced_antoine_saturation_pressure_at_temperature
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL
from .bpp_microgroove_g2b_case_names import CASES, CANONICAL_TO_LEGACY

OUTPUT=ROOT/OUTPUT_RELATIVE/"g2b_vapor_transport"
G2A=ROOT/OUTPUT_RELATIVE/"g2a_transport_setup"
QUANTITY="pore.stagnant_gas_log_mole_fraction"
RATE_ATOL=TOL.regression_absolute  # 1e-18 mol/s, also absolute near-zero refinement criterion
FIELD_RTOL=TOL.regression_relative
FIELD_ATOL=TOL.regression_absolute
BALANCE_RTOL=TOL.mass_balance_relative  # 1e-6, stricter than the requested 1e-3 target
NORMALIZATION_FLOOR=TOL.phase_change_mass_balance_mol_per_s  # existing mol/s scale for zero-source tests
REFINEMENT_RTOL=.05


@contextmanager
def vapor_only(counts):
    """Native FD only. Production regression tests run outside this context."""
    def reject(name):
        def fail(*args,**kwargs):
            counts[name]+=1
            raise RuntimeError("Forbidden physics in dry G2b: "+name)
        return fail
    native_run=op.algorithms.FickianDiffusion.run
    def count_fd(algorithm,*args,**kwargs):
        counts["FickianDiffusion.run"]+=1
        return native_run(algorithm,*args,**kwargs)
    with ExitStack() as stack:
        counts["FickianDiffusion.run"]=0
        for cls in (op.algorithms.FourierConduction,op.algorithms.InvasionPercolation,op.algorithms.StokesFlow,op.algorithms.Drainage):
            name=cls.__name__+".run";counts[name]=0
            stack.enter_context(patch.object(cls,"run",reject(name)))
        for module,attribute in (("heat_transfer","solve_heat_transfer"),("reduced_nucleation","detect_reduced_nucleation"),
                ("reduced_nucleation","finalize_reduced_nucleation"),("interfacial_phase_change","apply_interfacial_phase_change"),
                ("reduced_nucleation","_compute_eq16_nucleation_rates"),
                ("reduced_latent_heat","reduced_latent_heat_source"),("global_pseudotime","run_global_pseudotime")):
            target=importlib.import_module("openpnm_project.steps."+module)
            if hasattr(target,attribute):
                name=module+"."+attribute;counts[name]=0
                stack.enter_context(patch.object(target,attribute,reject(name)))
        stack.enter_context(patch.object(op.algorithms.FickianDiffusion,"run",count_fd))
        yield


def verify_g2a_evidence():
    required=("g2a_verification.json","gdl_conductance_identity.json","interface_conductance_assumptions.json",
        "vapor_conductance_inventory.csv","vapor_boundary_assignment.csv","solver_preparation_report.json","g2a_implementation_report.md")
    for name in required:
        if not (G2A/name).is_file():raise FileNotFoundError("Missing G2a evidence: "+name)
    verification=json.loads((G2A/required[0]).read_text(encoding="utf-8"))
    if verification["status"]!="PASS" or not all(verification[key] for key in (
        "G2A_PROPERTY_ASSEMBLY_READY","G2A_VAPOR_CONDUCTANCE_READY","G2A_BC_ASSIGNMENT_READY","G2A_OPENPNM_SETUP_READY")):
        raise ValueError("G2a property/BC preparation has not passed")
    # Read all prerequisite JSON/CSV reports without rewriting them.
    inspected={}
    for path in G2A.iterdir():
        if path.suffix==".json":inspected[path.name]=len(json.loads(path.read_text(encoding="utf-8")))
        elif path.suffix==".csv":
            with path.open(encoding="utf-8",newline="") as stream:inspected[path.name]=sum(1 for _ in csv.DictReader(stream))
    return {"status":"PASS","inspected_reports":inspected,
        "source_SHA256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in G2A.iterdir() if p.is_file()}}


def raw_admissibility(log_xb):
    """Validate BEFORE the shared conversion helpers' numerical clipping."""
    x=np.asarray(log_xb,float)
    if not np.isfinite(x).all():raise ValueError("Nonfinite raw solved X_B")
    with np.errstate(over="ignore",under="ignore"):
        xb=np.exp(x)
    h2o=1-xb
    tol=TOL.result_comparison_absolute
    if not np.isfinite(xb).all() or np.any(xb<=0) or np.any(xb>1+tol) or np.any(h2o < -tol) or np.any(h2o>=1):
        raise ValueError("Physically inadmissible raw vapor solution; clipping cannot validate it")
    return {"status":"PASS","raw_XB_min":float(x.min()),"raw_XB_max":float(x.max()),
        "raw_xB_min":float(xb.min()),"raw_xB_max":float(xb.max()),"raw_H2O_min":float(h2o.min()),"raw_H2O_max":float(h2o.max()),
        "mole_fraction_roundoff_tolerance":tol}


def oriented_flux(conns,flux,selected,from_mask,to_mask):
    """Return selected H2O fluxes in region-defined direction, independent of IDs."""
    indices=np.flatnonzero(selected);ij=conns[indices]
    forward=from_mask[ij[:,0]] & to_mask[ij[:,1]]
    reverse=to_mask[ij[:,0]] & from_mask[ij[:,1]]
    if not np.all(forward ^ reverse):raise ValueError("Connection endpoints do not match requested flux regions")
    return indices,np.where(forward,1.,-1.)*flux[indices]


def _label(pn,key,element="pore"):
    return np.asarray(pn.get(key,np.zeros(pn.Np if element=="pore" else pn.Nt,bool)),bool).copy()


def _weighted(values,volumes,mask):
    return float(np.average(values[mask],weights=volumes[mask])) if mask.any() else None


def summarize_solution(case,name):
    pn,air,fd=case["network"],case["air"],case["vapor_algorithm"]
    raw=np.asarray(fd[QUANTITY],float).copy();admissible=raw_admissibility(raw)
    xb=log_variable_to_stagnant_mole_fraction(raw)
    h2o=stagnant_mole_fraction_to_h2o_mole_fraction(xb)
    temp=np.asarray(case["temperature_input_k"],float);pressure=np.asarray(air["pore.pressure"],float)
    concentration=h2o_mole_fraction_to_concentration(h2o,temperature_k=temp,pressure_pa=pressure)
    if not np.all(temp==temp[0]):raise ValueError("G2b requires a prescribed uniform isothermal field")
    psat=reduced_antoine_saturation_pressure_at_temperature(float(temp[0]))
    partial=h2o*pressure;rh=partial/psat
    conns=pn.conns.copy();conductance=air[VAPOR].copy()
    # Water direction is opposite the solved X_B potential's raw outward rate.
    q=conductance*(raw[conns[:,1]]-raw[conns[:,0]])
    out=np.zeros(pn.Np);np.add.at(out,conns[:,0],q);np.add.at(out,conns[:,1],-q)
    raw_rate=np.asarray(fd.rate(pores=np.arange(pn.Np),mode="single"),float).reshape(-1)
    if not np.allclose(raw_rate,-out,rtol=FIELD_RTOL,atol=RATE_ATOL):raise AssertionError("Native OpenPNM rate sign disagrees with signed throat H2O budget")
    source=np.where(np.isfinite(fd["pore.bc.rate"]),-fd["pore.bc.rate"],0.)
    channel=np.zeros(pn.Np,bool);channel[np.asarray(case["meta"]["top_channel"],int)]=True
    mouths=_label(pn,"pore.channel_mouth");groove=_label(pn,"pore.microgroove");gdl=pn["pore.gdl"].copy()
    reservoir=np.isfinite(fd["pore.bc.value"]);reaction=np.where(reservoir,raw_rate,0.)
    local=source-out-reaction
    generation=float(source.sum());conventional=float(raw_rate[channel].sum());mouth_net=float(raw_rate[mouths].sum())
    residual=generation-conventional-mouth_net
    acceptance=max(RATE_ATOL,abs(generation)*BALANCE_RTOL)
    internal=~reservoir
    intermask=pn["throat.gdl_groove_interface"]
    itids,iflux=oriented_flux(conns,q,intermask,gdl,groove)
    mtids,mflux=oriented_flux(conns,q,pn["throat.groove_channel_mouth"] if "throat.groove_channel_mouth" in pn else np.zeros(pn.Nt,bool),groove,mouths)
    gid=np.asarray(pn.get("pore.groove_id",np.full(pn.Np,-1)),int)
    left=_label(pn,"pore.groove_mouth_left");right=_label(pn,"pore.groove_mouth_right")
    grooves=[]
    for g in sorted(np.unique(gid[groove])):
        iface=np.any(groove[conns[itids]] & (gid[conns[itids]]==g),axis=1)
        inflow=float(iflux[iface].sum())
        l=float(raw_rate[left & (gid==g)].sum());r=float(raw_rate[right & (gid==g)].sum())
        gres=inflow-l-r
        grooves.append({"case":name,"groove_id":int(g),"GDL_influx_mol_per_s":inflow,"left_outward_mol_per_s":l,
            "right_outward_mol_per_s":r,"net_mouth_outward_mol_per_s":l+r,"residual_mol_per_s":gres,
            "within_tolerance":abs(gres)<=acceptance})
    vol=pn["pore.volume"].copy();y=pn.coords[:,1]
    y0=case["meta"]["geometry"]["channel_left_width_m"];y1=y0+case["meta"]["geometry"]["rib_width_m"]
    rib=gdl & (y>y0) & (y<y1)
    top=np.zeros(pn.Np,bool);top[case["meta"]["top_face"]]=True
    bottom=np.zeros(pn.Np,bool);bottom[case["meta"]["bottom_face"]]=True
    source_ok=bool(np.all(np.flatnonzero(np.isfinite(fd["pore.bc.rate"]))==np.flatnonzero(bottom)) and not np.any(source[~bottom]))
    tolerance_checks={"global_mass_balance":abs(residual)<=acceptance,
        "groove_mass_balance":all(r["within_tolerance"] for r in grooves),
        "local_internal_balance":bool(np.max(np.abs(local[internal]))<=acceptance),
        "source_eligibility":source_ok,"physical_admissibility":True,"rate_sign_matches_OpenPNM":True,
        "no_internal_groove_Dirichlet":not np.any(reservoir & groove)}
    summary={"case":name,"legacy_case_id":CANONICAL_TO_LEGACY.get(name,name),"gas_open_fraction":None if not groove.any() else float(case["parameters"]["gas_open_fraction"]),
        "Np":pn.Np,"Nt":pn.Nt,"temperature_K":float(temp[0]),"pressure_Pa":float(pressure[0]),"CL_area_m2":case["CL_area_m2"],
        "CL_source_pore_count":int(bottom.sum()),"H2O_mole_fraction_min":float(h2o.min()),"H2O_mole_fraction_max":float(h2o.max()),
        "RH_min":float(rh.min()),"RH_max":float(rh.max()),"GDL_RH_volume_mean":_weighted(rh,vol,gdl),"GDL_RH_max":float(rh[gdl].max()),
        "GDL_supersaturated_pore_volume_fraction":float(vol[gdl & (rh>1)].sum()/vol[gdl].sum()),
        "GDL_supersaturated_pore_count":int(np.count_nonzero(gdl & (rh>1))),
        "groove_RH_volume_mean":_weighted(rh,vol,groove),"groove_RH_max":float(rh[groove].max()) if groove.any() else None,
        "under_rib_RH_volume_mean":_weighted(rh,vol,rib),"under_rib_RH_max":float(rh[rib].max()),
        "under_rib_top_RH_volume_mean":_weighted(rh,vol,rib & top),"under_rib_CL_RH_volume_mean":_weighted(rh,vol,rib & bottom),
        "under_rib_supersaturated_volume_fraction":float(vol[rib & (rh>1)].sum()/vol[rib].sum()),
        "effective_gas_interface_area_m2":float(case["connection_geometry"]["area_vapor_m2"][intermask].sum()),
        "generation_mol_per_s":generation,"conventional_channel_outward_mol_per_s":conventional,
        "GDL_to_groove_net_mol_per_s":float(iflux.sum()),"groove_mouth_net_outward_mol_per_s":mouth_net,
        "mass_balance_residual_mol_per_s":residual,"mass_balance_normalized":abs(residual)/max(abs(generation),NORMALIZATION_FLOOR),
        "mass_balance_tolerance_mol_per_s":acceptance,"maximum_internal_pore_residual_mol_per_s":float(np.abs(local[internal]).max()),
        "groove_removal_fraction":mouth_net/generation if generation else None,
        "conventional_removal_fraction":conventional/generation if generation else None,
        "supersaturation_present":bool(np.any(rh[gdl]>1)),"status":"PASS" if all(tolerance_checks.values()) else "FAIL"}
    interface_inflow=np.zeros(pn.Np)
    for t,rate in zip(itids,iflux):
        endpoints=conns[t];node=endpoints[groove[endpoints]][0];interface_inflow[node]+=rate
    profile=[]
    for g in sorted(np.unique(gid[groove])):
        ids=np.flatnonzero((groove | mouths) & (gid==g));ids=ids[np.argsort(y[ids])]
        for node in ids:
            profile.append({"case":name,"groove_id":int(g),"record":"node","pore_id":int(node),"y_m":float(y[node]),
                "H2O_mole_fraction":float(h2o[node]),"RH":float(rh[node]),"local_GDL_influx_mol_per_s":float(interface_inflow[node]),
                "is_mouth":bool(mouths[node]),"axial_H2O_plus_y_mol_per_s":""})
        tids=np.flatnonzero((pn["throat.groove_axial"] | pn["throat.groove_channel_mouth"]) & np.any((gid[conns]==g)&groove[conns],axis=1))
        for t in tids:
            i,j=conns[t];rate=q[t] if y[j]>y[i] else -q[t]
            profile.append({"case":name,"groove_id":int(g),"record":"connection","throat_id":int(t),"y_m":float((y[i]+y[j])/2),
                "axial_H2O_plus_y_mol_per_s":float(rate),"is_mouth_connection":bool(mouths[i] or mouths[j])})
    arrays={"coords":pn.coords.copy(),"conns":conns,"pore_volume_m3":vol,"pore_gdl":gdl,"pore_groove":groove,
        "pore_channel_mouth":mouths,"pore_left_mouth":left,"pore_right_mouth":right,"pore_channel_GDL":channel,
        "pore_bottom_source":bottom,"pore_under_rib":rib,"pore_top":top,"groove_id":gid,
        "X_B":raw,"stagnant_mole_fraction":xb,"h2o_mole_fraction":h2o,"h2o_concentration_mol_per_m3":concentration,
        "water_partial_pressure_pa":partial,"relative_humidity":rh,"water_saturation_pressure_pa":np.full(pn.Np,psat),
        "vapor_conductance_mol_per_s":conductance,"signed_throat_H2O_flux_0_to_1_mol_per_s":q,
        "pore_water_outflow_mol_per_s":out,"raw_OpenPNM_pore_rate_mol_per_s":raw_rate,
        "external_reservoir_outward_mol_per_s":reaction,"pore_generation_mol_per_s":source,"pore_residual_mol_per_s":local,
        "internal_pore":internal,"temperature_input_K":temp.copy(),"pressure_input_Pa":pressure.copy()}
    arrays.update({key.replace("throat.","throat_"):pn[key].copy() for key in CATEGORIES.values()})
    return {"name":name,"summary":summary,"checks":tolerance_checks,"admissibility":admissible,"arrays":arrays,
        "groove_balances":grooves,"profiles":profile,"metadata":{"parameters":deepcopy(case["parameters"]),
        "thermal_parameters_active":False,"grooves":deepcopy(case["microgrooves"].get("grooves",[])),
        "segments":deepcopy(case["microgrooves"].get("segments",[])),"rib_y_bounds_m":[y0,y1],
        "solver_settings":vars(fd.settings).copy(),"OpenPNM_version":op.__version__,"isothermal":True,"phase_change_active":False,
        "GDL_realization_SHA256":{key:hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() for key,value in (
            ("coordinates",pn.coords[gdl]),("connections",conns[pn["throat.gdl"]]),
            ("pore_volumes",vol[gdl]),("vapor_conductance",conductance[pn["throat.gdl"]]))}}}


def solve_prepared(case,name):
    temperature=float(case["reference"]["config"]["fluid"]["temperature_k"])
    refresh_transport_properties(case,np.full(case["network"].Np,temperature))
    validate_algorithm(case["vapor_algorithm"],case["air"])
    before=case["air"][VAPOR].copy()
    case["vapor_algorithm"].run()
    if not np.array_equal(before,case["air"][VAPOR]):raise AssertionError("Native solve changed assigned G2a conductances")
    result=summarize_solution(case,name)
    if result["summary"]["status"]!="PASS":raise AssertionError("Dry vapor verification failed: "+str(result["checks"]))
    return result


def production_comparison(setup,flat):
    reference=setup["reference"];case=reference["case"]
    config=deepcopy(reference["config"])
    case["model_route"]={"active_mode":"reduced_aghighi_2017"}
    case["latest_fourier_temperature_field_k"]=np.full(case["network"].Np,config["fluid"]["temperature_k"])
    production=solve_vapor_diffusion(config,case,reference["boundary_conditions"],interface_pores=[],
        wet_pore_mask=np.zeros(case["network"].Np,bool),phase_change_molar_source_mol_per_s=np.zeros(case["network"].Np))
    if production["phase_change_mode"]!="disabled" or len(production["interface_pores"]):raise AssertionError("Production reference must remain dry")
    comparisons={};passed=True
    for key,field in (("X_B",QUANTITY),("h2o_mole_fraction","pore.h2o_vapor_mole_fraction"),
                      ("h2o_concentration_mol_per_m3","pore_water_vapor_concentration_mol_per_m3")):
        expected=np.asarray(production[field]);actual=flat["arrays"][key]
        raw_admissibility(production[QUANTITY])
        ok=bool(np.allclose(actual,expected,rtol=FIELD_RTOL,atol=FIELD_ATOL))
        comparisons[key]={"max_absolute_difference":float(np.max(np.abs(actual-expected))),"within_tolerance":ok};passed &=ok
    for key,actual,expected in (
        ("channel_outlet_mol_per_s",flat["summary"]["conventional_channel_outward_mol_per_s"],production["vapor_outlet_rate_mol_per_s"]),
        ("generation_mol_per_s",flat["summary"]["generation_mol_per_s"],production["generated_water_rate_mol_per_s"]),
        ("mass_balance_residual_mol_per_s",flat["summary"]["mass_balance_residual_mol_per_s"],production["vapor_mass_balance_error_mol_per_s"])):
        ok=bool(np.isclose(actual,expected,rtol=FIELD_RTOL,atol=RATE_ATOL));passed &=ok
        comparisons[key]={"adapter":actual,"production":float(expected),"absolute_difference":float(abs(actual-expected)),"within_tolerance":ok}
    return {"status":"PASS" if passed else "FAIL","reference_API":"steps.vapor_diffusion.solve_vapor_diffusion, dry reduced route only",
        "complete_pore_field_count":case["network"].Np,"rtol":FIELD_RTOL,"atol_field":FIELD_ATOL,"atol_rate_mol_per_s":RATE_ATOL,
        "comparison":comparisons,"phase_change_mode":production["phase_change_mode"]}


def isolated_groove_check(case):
    """Actual native solver on an extracted G2a groove, both finite mouths retained."""
    pn=case["network"];gid=pn["pore.groove_id"]
    ids=np.flatnonzero((pn["pore.microgroove"]|pn["pore.channel_mouth"]) & (gid==0));lookup={int(p):i for i,p in enumerate(ids)}
    tids=np.flatnonzero((pn["throat.groove_axial"]|pn["throat.groove_channel_mouth"]) & np.all(gid[pn.conns]==0,axis=1))
    chain=op.network.Network(coords=pn.coords[ids].copy(),conns=[[lookup[int(i)],lookup[int(j)]] for i,j in pn.conns[tids]])
    phase=op.phase.Phase(network=chain);phase[VAPOR]=case["air"][VAPOR][tids].copy()
    fd=op.algorithms.FickianDiffusion(network=chain,phase=phase)
    fd.settings["quantity"]=QUANTITY;fd.settings["conductance"]=VAPOR
    left=int(np.argmin(chain.coords[:,1]));right=int(np.argmax(chain.coords[:,1]))
    x_right=float(case["channel_log_xb"]);x_left=x_right-.1
    fd.set_value_BC(pores=[left,right],values=[x_left,x_right]);fd.run()
    geom=case["microgrooves"]["grooves"][0]
    k=float(case["air"]["pore.stagnant_film_transport_coefficient"][0]);expected_g=k*geom["width_m"]*geom["depth_m"]/geom["length_m"]
    expected=expected_g*(x_right-x_left)
    out=float(fd.rate(pores=[right])[0]);inward=-float(fd.rate(pores=[left])[0])
    analytic=x_left+(x_right-x_left)*(chain.coords[:,1]-chain.coords[left,1])/geom["length_m"]
    field_error=float(np.abs(fd[QUANTITY]-analytic).max())
    return {"segments":geom["segment_count"],"expected_chain_conductance_mol_per_s":expected_g,"delta_XB":x_right-x_left,
        "analytical_H2O_plus_y_mol_per_s":expected,"native_right_outward_mol_per_s":out,"native_left_inward_mol_per_s":inward,
        "relative_flux_error":abs(out-expected)/abs(expected),"maximum_XB_field_error":field_error,
        "raw_OpenPNM_sign":"right reservoir rate positive equals outward H2O; left reservoir rate negative equals H2O supply",
        "status":"PASS" if np.isclose(out,expected,rtol=FIELD_RTOL,atol=RATE_ATOL) and np.isclose(inward,expected,rtol=FIELD_RTOL,atol=RATE_ATOL)
                    and np.allclose(fd[QUANTITY],analytic,rtol=FIELD_RTOL,atol=FIELD_ATOL) else "FAIL"}


def refinement_comparison(refinements):
    a,b=refinements[30],refinements[60]
    rows=[]
    values={key:(a["summary"][key],b["summary"][key]) for key in (
        "groove_mouth_net_outward_mol_per_s","GDL_to_groove_net_mol_per_s","under_rib_RH_volume_mean","under_rib_RH_max")}
    for ga,gb in zip(a["groove_balances"],b["groove_balances"]):
        for side in ("left_outward_mol_per_s","right_outward_mol_per_s"):
            values[f"groove_{ga['groove_id']+1}_{side}"]=(ga[side],gb[side])
    for key,(v30,v60) in values.items():
        absolute=abs(v60-v30);scale=max(abs(v30),abs(v60));near=scale<=RATE_ATOL if "mol_per_s" in key else False
        rel=None if near else absolute/scale
        rows.append({"quantity":key,"value_30":v30,"value_60":v60,"absolute_difference":absolute,
            "relative_difference":rel,"near_zero_absolute_criterion":near,
            "within_tolerance":absolute<=RATE_ATOL if near else rel<=REFINEMENT_RTOL})
    profiles=[]
    for gid in (0,1):
        pa=sorted([r for r in a["profiles"] if r["record"]=="node" and r["groove_id"]==gid],key=lambda r:r["y_m"])
        pb=sorted([r for r in b["profiles"] if r["record"]=="node" and r["groove_id"]==gid],key=lambda r:r["y_m"])
        for field in ("H2O_mole_fraction","RH"):
            error=np.array([r[field] for r in pa])-np.interp([r["y_m"] for r in pa],[r["y_m"] for r in pb],[r[field] for r in pb])
            profiles.append({"groove_id":gid,"quantity":field,"max_absolute_profile_difference":float(np.abs(error).max()),
                "RMS_profile_difference":float(np.sqrt(np.mean(error**2))),"comparison":"60-segment solved profile sampled at 30-segment coordinates for diagnostic comparison only"})
    return {"status":"PASS" if all(r["within_tolerance"] for r in rows) else "FAIL","relative_target":REFINEMENT_RTOL,
        "near_zero_absolute_tolerance_mol_per_s":RATE_ATOL,"comparisons":rows,"profile_comparisons":profiles}


def run_experiment():
    evidence=verify_g2a_evidence()
    setup=build_transport_pair(assumed_test_parameters());flat_case=setup["flat"];reference=setup["reference"];pair=setup["pair"]
    results={"V0_Flat":solve_prepared(flat_case,"V0_Flat")};cases={"V0_Flat":flat_case}
    for name,fraction in CASES[1:]:
        if fraction==.5:case=setup["grooved"]
        else:
            params=assumed_test_parameters();params.update(gas_open_fraction=fraction,allow_closed_gas_interface=fraction==0,
                gas_open_assumption=f"G2b ASSUMED gas-accessibility fraction {fraction:g}; not measured; 1 is ideal-open bound")
            case=prepare_algorithms(assemble_case(pair["grooved"],reference,params))
        cases[name]=case;results[name]=solve_prepared(case,name)
    reference_match=production_comparison(setup,results["V0_Flat"])
    blocked=results["V1_Blocked"];flat=results["V0_Flat"]
    dxb=blocked["arrays"]["X_B"][blocked["arrays"]["pore_gdl"]]-flat["arrays"]["X_B"]
    blocked_check={"GDL_XB_max_absolute_difference":float(np.max(np.abs(dxb))),
        "GDL_field_matches":bool(np.allclose(blocked["arrays"]["X_B"][blocked["arrays"]["pore_gdl"]],flat["arrays"]["X_B"],rtol=FIELD_RTOL,atol=FIELD_ATOL)),
        "interface_flux_exactly_zero":bool(np.all(blocked["arrays"]["signed_throat_H2O_flux_0_to_1_mol_per_s"][blocked["arrays"]["throat_gdl_groove_interface"]]==0)),
        "net_mouth_flux_mol_per_s":blocked["summary"]["groove_mouth_net_outward_mol_per_s"],
        "no_artificial_mouth_flux":abs(blocked["summary"]["groove_mouth_net_outward_mol_per_s"])<=RATE_ATOL}
    refinements={30:results["V3_Open50"]};ref_cases={30:cases["V3_Open50"]}
    for n in (15,60):
        settings={**pair["flat"]["g1_settings"],"enabled":True,"target_segment_length_m":pair["flat"]["meta"]["geometry"]["rib_width_m"]/n}
        bundle=add_bpp_microgrooves(pair["flat"],settings)
        case=prepare_algorithms(assemble_case(bundle,reference,assumed_test_parameters()))
        ref_cases[n]=case;refinements[n]=solve_prepared(case,f"segmentation_{n}")
    analytic=[isolated_groove_check(ref_cases[n]) for n in (15,30,60)]
    eqcase=prepare_algorithms(assemble_case(pair["grooved"],reference,assumed_test_parameters()))
    eqcase["vapor_algorithm"].set_rate_BC(pores=eqcase["meta"]["bottom_face"],rates=0.,mode="overwrite")
    equilibrium=solve_prepared(eqcase,"uniform_equilibrium")
    equilibrium_check={"maximum_XB_deviation":float(np.abs(equilibrium["arrays"]["X_B"]-eqcase["channel_log_xb"]).max()),
        "maximum_absolute_throat_flux_mol_per_s":float(np.abs(equilibrium["arrays"]["signed_throat_H2O_flux_0_to_1_mol_per_s"]).max())}
    equilibrium_check["status"]="PASS" if np.allclose(equilibrium["arrays"]["X_B"],eqcase["channel_log_xb"],rtol=FIELD_RTOL,atol=FIELD_ATOL) and equilibrium_check["maximum_absolute_throat_flux_mol_per_s"]<=RATE_ATOL else "FAIL"
    repeat_case=prepare_algorithms(assemble_case(pair["grooved"],reference,assumed_test_parameters()))
    repeat=solve_prepared(repeat_case,"reference_repeat")
    repetition={"fields_array_equal":bool(np.array_equal(repeat["arrays"]["X_B"],results["V3_Open50"]["arrays"]["X_B"])),
        "mouth_flux_difference_mol_per_s":repeat["summary"]["groove_mouth_net_outward_mol_per_s"]-results["V3_Open50"]["summary"]["groove_mouth_net_outward_mol_per_s"]}
    identity={name:{"GDL_coords_identical":bool(np.array_equal(c["network"].coords[c["network"]["pore.gdl"]],flat_case["network"].coords)),
        "GDL_conductance_array_equal":bool(np.array_equal(c["air"][VAPOR][c["network"]["throat.gdl"]],flat_case["air"][VAPOR]))} for name,c in cases.items()}
    convergence=refinement_comparison(refinements)
    flags={"G2B_PRODUCTION_REFERENCE_MATCH":reference_match["status"]=="PASS",
        "G2B_BLOCKED_INTERFACE_CONTROL_PASS":blocked_check["GDL_field_matches"] and blocked_check["interface_flux_exactly_zero"] and blocked_check["no_artificial_mouth_flux"],
        "G2B_VAPOR_MASS_BALANCE_PASS":all(r["checks"]["global_mass_balance"] for r in [*results.values(),*refinements.values()]),
        "G2B_GROOVE_MASS_BALANCE_PASS":all(r["checks"]["groove_mass_balance"] for r in [*results.values(),*refinements.values()]),
        "G2B_VAPOR_FIELD_PHYSICALLY_ADMISSIBLE":all(r["checks"]["physical_admissibility"] for r in results.values()),
        "G2B_INTERFACE_SENSITIVITY_COMPLETED":True,"G2B_SEGMENT_REFINEMENT_COMPLETED":True}
    passed=all(flags.values()) and convergence["status"]=="PASS" and equilibrium_check["status"]=="PASS" and all(r["status"]=="PASS" for r in analytic)
    passed=passed and repetition["fields_array_equal"] and all(all(v.values()) for v in identity.values())
    verification={"status":"PASS" if passed else "FAIL",**flags,"G2B_VAPOR_SOLVE_VALIDATED":passed,
        "G2B_INTERFACE_PHYSICALLY_CALIBRATED":False,"G2B_QUANTITATIVE_PREDICTION_READY":False,
        "G2C_THERMAL_SOLVE_VALIDATED":False,"G2D_COUPLED_SOLVE_VALIDATED":False,
        "production_reference":reference_match,"blocked_control":blocked_check,"equilibrium":equilibrium_check,"analytical_chain":analytic,
        "refinement":convergence,"repeatability":repetition,"GDL_identity":identity,"G2a_input":evidence,
        "case_checks":{r["name"]:r["checks"] for r in [*results.values(),*[r for n,r in refinements.items() if n!=30]]},
        "raw_admissibility":{r["name"]:r["admissibility"] for r in [*results.values(),*[r for n,r in refinements.items() if n!=30]]},
        "tolerances":{"field_rtol":FIELD_RTOL,"field_atol":FIELD_ATOL,"rate_atol_mol_per_s":RATE_ATOL,
            "mass_balance_relative":BALANCE_RTOL,"normalization_floor_mol_per_s":NORMALIZATION_FLOOR,"refinement_relative":REFINEMENT_RTOL},
        "rate_sign_convention":"q_H2O(i->j)=g*(XB_j-XB_i); raw OpenPNM rate = minus internal H2O outflow; at channel reservoirs raw rate is signed outward H2O removal",
        "OpenPNM_version":op.__version__}
    return {"results":results,"refinements":refinements,"verification":verification,"operating_conditions":deepcopy(reference["config"]["operating_point"]),
        "equilibrium_solution":equilibrium,"repeated_solution":repeat}


def _jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):_jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_jsonable(v) for v in value]
    if isinstance(value,set):return sorted(_jsonable(v) for v in value)
    if value is None or isinstance(value,(str,int,float,bool)):return value
    return str(value)


def _json(path,value):path.write_text(json.dumps(_jsonable(value),indent=2,allow_nan=False)+"\n",encoding="utf-8")


def _csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def regression_evidence():
    evidence={}
    for name in ("network_regression_results.txt","advanced_regression_results.txt"):
        path=OUTPUT/name
        content=path.read_text(encoding="utf-8-sig",errors="replace") if path.exists() else ""
        match=re.search(r"Ran (\d+) tests? in .*?\n\s*\n(OK|FAILED[^\n]*)",content)
        evidence[name]={"status":"NOT_RECORDED_YET" if match is None else ("PASS" if match[2]=="OK" else "FAIL"),
            "test_count":None if match is None else int(match[1]),"SHA256":hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None}
    return evidence


def export_results(experiment):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    results=experiment["results"];flat=results["V0_Flat"]["arrays"]
    all_results=[*results.values(),*[r for n,r in experiment["refinements"].items() if n!=30]]
    boundaries=[];locals_=[];profiles=[];balances=[]
    for r in all_results:
        arr=r["arrays"];gdl=arr["pore_gdl"]
        arr["GDL_delta_RH_vs_flat"]=arr["relative_humidity"][gdl]-flat["relative_humidity"]
        arr["GDL_delta_h2o_mole_fraction_vs_flat"]=arr["h2o_mole_fraction"][gdl]-flat["h2o_mole_fraction"]
        metadata={"name":r["name"],"summary":r["summary"],"units":{"X_B":"dimensionless","relative_humidity":"fraction, unclipped",
            "vapor_conductance":"mol/s per unit X_B","signed_throat_H2O_flux":"mol/s, conns[:,0] toward conns[:,1]", "temperature_input":"K, prescribed not Fourier-solved"},
            "operating_conditions":experiment["operating_conditions"],**r["metadata"]}
        np.savez_compressed(OUTPUT/(r["name"]+"_vapor_solution.npz"),**arr,metadata_json=np.array(json.dumps(_jsonable(metadata),allow_nan=False)))
        for i in range(len(arr["coords"])):
            role="CL_source" if arr["pore_bottom_source"][i] else ("mouth_reservoir" if arr["pore_channel_mouth"][i]
                else ("conventional_channel_reservoir" if arr["pore_channel_GDL"][i] else ("groove_internal" if arr["pore_groove"][i] else "GDL_internal")))
            row={"case":r["name"],"pore_id":i,"role":role,"source_mol_per_s":arr["pore_generation_mol_per_s"][i],
                "internal_H2O_outflow_mol_per_s":arr["pore_water_outflow_mol_per_s"][i],"reservoir_external_outward_mol_per_s":arr["external_reservoir_outward_mol_per_s"][i],
                "residual_mol_per_s":arr["pore_residual_mol_per_s"][i],"RH":arr["relative_humidity"][i],"supersaturated":arr["relative_humidity"][i]>1,
                "x_m":arr["coords"][i,0],"y_m":arr["coords"][i,1],"z_m":arr["coords"][i,2]}
            locals_.append(row)
            if not arr["internal_pore"][i] or arr["pore_bottom_source"][i]:boundaries.append(row)
        balances.append({"case":r["name"],"region":"global",**{k:r["summary"][k] for k in (
            "generation_mol_per_s","conventional_channel_outward_mol_per_s","GDL_to_groove_net_mol_per_s","groove_mouth_net_outward_mol_per_s",
            "mass_balance_residual_mol_per_s","mass_balance_normalized","maximum_internal_pore_residual_mol_per_s")}})
        balances.extend({"region":"groove",**g} for g in r["groove_balances"]);profiles.extend(r["profiles"])
    _csv(OUTPUT/"g2b_case_summary.csv",[r["summary"] for r in results.values()])
    _csv(OUTPUT/"g2b_mass_balance.csv",balances)
    _csv(OUTPUT/"g2b_interface_sensitivity.csv",[r["summary"] for name,r in results.items() if name!="V0_Flat"])
    _csv(OUTPUT/"g2b_segmentation_convergence.csv",[{"segments_per_groove":n,**r["summary"]} for n,r in sorted(experiment["refinements"].items())])
    _csv(OUTPUT/"g2b_groove_flux_profiles.csv",profiles)
    _csv(OUTPUT/"g2b_boundary_fluxes.csv",boundaries);_csv(OUTPUT/"g2b_pore_residuals.csv",locals_)
    _json(OUTPUT/"g2b_production_reference_comparison.json",experiment["verification"]["production_reference"])
    _json(OUTPUT/"g2b_assumptions.json",{"opening_fractions":[0,.25,.5,1.],"status":"ASSUMED, not measured",
        "primary_fraction":.5,"thermal_parameters":"Required by G2a setup only; INACTIVE for G2b. No Fourier or latent-heat run.",
        "parameters_by_case":{name:r["metadata"]["parameters"] for name,r in results.items()},
        "temperature":"Configured, uniform prescribed value; not a solved Fourier field",
        "RH_above_one":"Reported as dry-model supersaturation. No condensation, nucleation or RH clipping.",
        "quantitative_prediction_ready":False,"numerical_tolerances":experiment["verification"]["tolerances"]})


def write_report(experiment):
    v=experiment["verification"];results=experiment["results"];primary=results["V3_Open50"]
    lines=["# G2b — Dry isothermal vapor transport","",
        "Native OpenPNM FickianDiffusion on the G2a prepared algorithms. No new solver, global matrix assembly, heat solution, phase change or liquid physics. "
        "G2a constitutive models, Eq. (2)–(3), source definitions and channel BCs are unchanged.","",
        f"Repository: `{ROOT}`.","",
        "## Scope, inputs and provenance","",
        "The G1.1 paired builder creates the original GDL once. Flat and all grooved/fraction/refinement cases retain that realization. "
        "No G1.3 liquid dataset is used. The old G2a/G1 reports are read and hashed, never rewritten. "
        "The production reference calls only solve_vapor_diffusion on the private 320 µm GDL with an empty wet/interface state and zero phase-change source.","",
        f"Configured T={primary['summary']['temperature_K']} K; P={primary['summary']['pressure_Pa']} Pa. "
        f"Operating point: {experiment['operating_conditions']}. CL area {primary['summary']['CL_area_m2']:.9g} m² on 240 bottom pores. "
        "The G2a thermal assumptions/heat BC metadata remain inactive because FourierConduction is not executed.","",
        "## Equations and signed rate bookkeeping","",
        "X_B=ln(x_B), x_B=1-x_H2O; K_v=P*D_H2O/(R*T). Existing GDL paper Eq. (2)–(3) and G2a geometric conductances "
        "supply throat.stagnant_film_diffusive_conductance in mol/s. The solved quantity is pore.stagnant_gas_log_mole_fraction.","",
        "For stored endpoints i,j, q_H2O(i→j)=g_ij*(X_B,j-X_B,i). The raw OpenPNM pore rate is minus the sum of outward H2O throat fluxes. "
        "At an external Dirichlet reservoir, raw rate is the signed outward H2O removal from the simulated domain. "
        "Interface/mouth directions are resolved from region labels, independently of endpoint index ordering. Positive mouth rates remove vapor; negative rates supply it.","",
        "Global: n_gen − n_conventional − n_mouths,net = 0. Per groove: n_GDL→groove − n_left − n_right = 0. "
        "GDL→groove is INTERNAL transfer, never an additional external outlet. Local: source − internal outward throat sum − external reservoir reaction = 0. "
        "Reservoirs are not treated as internal source-free pores; bottom source terms and Dirichlet reaction rates are exported explicitly.","",
        "Raw finite X_B and exp(X_B) are checked before invoking shared bounded conversion helpers. RH=x_H2O*P/p_sat(T) uses the shared "
        "reduced OpenPNM Antoine helper; RH is not clipped. No RH>1 pore becomes a wet pore.","",
        "## Solved cases","","V0_Flat is the baseline (opening not applicable); V3_Open50 is the primary grooved reference. Opening fractions are assumed effective gas-accessible interface fractions, not measured porosities.","",
        "| Case | Opening | Conventional outlet [mol/s] | Net groove outlet [mol/s] | Groove removal [%] | Mean under-rib RH | Max GDL RH | Global normalized residual |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in results.items():
        s=r["summary"]
        lines.append(f"| {name} | {'N/A' if s['gas_open_fraction'] is None else s['gas_open_fraction']} | {s['conventional_channel_outward_mol_per_s']:.9g} | {s['groove_mouth_net_outward_mol_per_s']:.9g} | "
            f"{s['groove_removal_fraction']*100:.5g} | {s['under_rib_RH_volume_mean']:.6f} | {s['GDL_RH_max']:.6f} | {s['mass_balance_normalized']:.5g} |")
    lines += ["",f"Reference generation: {primary['summary']['generation_mol_per_s']:.10g} mol/s. All rates above retain their sign; none is replaced "
              "by an absolute value or rescaled to force conservation. GDL averages use only original GDL pore volumes; groove gas is reported separately.","",
              "## Flat reproduction, blocked control and numerical tolerance","",
              f"Production reproduction: **{v['production_reference']['status']}** across 1920 pores. "
              f"Maximum X_B difference {v['production_reference']['comparison']['X_B']['max_absolute_difference']:.5g}. "
              f"Blocked GDL maximum X_B difference {v['blocked_control']['GDL_XB_max_absolute_difference']:.5g}; all interface fluxes are exactly zero. "
              f"Blocked net mouth rate {v['blocked_control']['net_mouth_flux_mol_per_s']:.5g} mol/s is retained as solver roundoff, not reset to zero.","",
              f"Field equivalence uses existing repository rtol={FIELD_RTOL:g}, atol={FIELD_ATOL:g}; rates use atol={RATE_ATOL:g} mol/s. "
              "Initial probes showed few-ulp blocked/equilibrium field deviations (about 1e-15); comparisons consistently use the same existing "
              "relative field criterion as production reproduction, rather than an inconsistent zero-relative-tolerance test of a difference array. "
              "No solver settings, physical values or sources were changed to improve these comparisons.","",
              f"Global, local and groove rate acceptance: max({RATE_ATOL:g} mol/s, {BALANCE_RTOL:g}*|generation|), stricter than the requested 0.1% global target. "
              f"Normalized residual denominator is max(|generation|,{NORMALIZATION_FLOOR:g} mol/s), using the existing molar-rate tolerance as a zero-source scale. "
              "For near-zero refinement fluxes the absolute 1e-18 mol/s criterion is used instead of unstable percentages.","",
              "## Individual grooves — primary 50%-open reference","",
              "| Groove | GDL influx [mol/s] | Left outward [mol/s] | Right outward [mol/s] | Balance residual [mol/s] |",
              "|---|---:|---:|---:|---:|"]
    for g in primary["groove_balances"]:
        lines.append(f"| {g['groove_id']+1} | {g['GDL_influx_mol_per_s']:.10g} | {g['left_outward_mol_per_s']:.10g} | {g['right_outward_mol_per_s']:.10g} | {g['residual_mol_per_s']:.5g} |")
    lines += ["","## Accessibility, segmentation and scientific limits","",
              "The 0/0.25/0.50/1.00 accessibility sweep varies only the assumed effective interface area; the original GDL geometry/conductance stays identical. "
              "The ideal-open case is an upper bound, not a measured wettability. The flux sensitivity shown in the figures requires better interface characterization "
              "before quantitative prediction. A decrease in vapor RH is not evidence of liquid drainage or fuel-cell performance improvement.","",
              f"30→60 solved-field refinement: **{v['refinement']['status']}**. "
              f"Maximum relative difference across the tested integrated flux/RH quantities: {max(r['relative_difference'] or 0 for r in v['refinement']['comparisons'])*100:.6g}%. "
              "Actual 15/30/60 solutions, individual mouth rates and axial profile comparisons are exported. No mesh-independence claim relies only on the G2a resistance test.","",
              f"Primary supersaturated GDL pore-volume fraction: {primary['summary']['GDL_supersaturated_pore_volume_fraction']:.6g}. "
              "Locations and raw RH are stored in NPZ and g2b_pore_residuals.csv. This is a dry supersaturated gas prediction, not a steady two-phase state.","",
              "The isolated extracted groove includes both half-segment mouths and uses native FickianDiffusion. For 15/30/60 segments, "
              "the solved flux is checked against K_v*w*h/L_g*Delta_X_B and the full linear X_B profile. Uniform-equilibrium and repeated-reference solves are also recorded.","",
              "## Readiness and remaining work","",
              f"Numerical status: **{v['status']}**. G2B_VAPOR_SOLVE_VALIDATED={v['G2B_VAPOR_SOLVE_VALIDATED']}. "
              "Interface physically calibrated=false; quantitative prediction ready=false. G2c thermal and G2d coupled solve validation remain false. "
              "No thermal solve, nucleation, Eq.16/17 activation, latent feedback, IP, hydraulic flow or oxygen solve is part of the G2b path. "
              "Original production regression tests execute separately outside the vapor-only guard as explicitly required for V12.","",
              "New files: diagnostics/bpp_microgroove_g2b.py, plotting/bpp_microgroove_g2b.py, tests/test_bpp_microgroove_g2b.py. "
              "Only the dedicated microgroove notebook receives an appended disabled G2b section; G2a and all original production modules/configs/notebooks remain unchanged.","",
              "## Inspection, tests and output manifest","",
              "Inspected existing geometry/bpp_microgrooves.py, geometry/gdl_groove_interface.py, geometry/bpp_microgroove_transport_properties.py; "
              "diagnostics/bpp_microgroove_geometry.py, diagnostics/bpp_microgroove_readiness.py, diagnostics/bpp_microgroove_g2a.py; "
              "steps/case_setup.py, steps/vapor_diffusion.py, steps/operating_point_boundary_conditions.py, steps/relative_humidity.py, "
              "steps/reduced_saturation_pressure.py, steps/reduced_latent_heat.py; numerical_tolerances.py; plotting/bpp_microgroove_geometry.py; "
              "tests/test_bpp_microgroove_g2a.py, tests/test_network_geometry.py, tests/test_reference_case_regression.py; "
              "the dedicated microgroove notebook; all G2a JSON/CSV reports and the G2a implementation report.","",
              "G2b V1–V14 and plotting/notebook/orientation checks: `python -m unittest discover -s tests -p test_bpp_microgroove_g2b.py -v`. "
              "The result is in g2b_test_results.txt. Existing production checks: `test_network_geometry.py` (7 tests including the reduced 1200 µm "
              "geometry/latent-corrector numerical regression) and `test_reference_case_regression.py` (advanced deterministic regression, 1 test). "
              f"Their separately recorded evidence: {experiment['verification'].get('production_regression_evidence', {})}.","",
              "All CSV/NPZ/JSON files and figures are under `outputs/structured_main/manual_reference_case/micro_groove/g2b_vapor_transport/`. "
              "CSV: case summary, global/groove mass balance, interface sensitivity, actual segmentation convergence, signed node/connection profiles, "
              "boundary fluxes and local pore residuals. NPZ: five mandatory cases plus 15/60-segment refinements, physical fields/geometry/fluxes and metadata. "
              "JSON: verification, production reproduction and inactive/assumed parameter provenance.","",
              "Figures: "+", ".join(experiment["verification"].get("figures",[]))+".","",
              "Activation: `RUN_G2B_VAPOR = False` remains the notebook default; set it true to run. "
              "CLI: `python -m openpnm_project.diagnostics.bpp_microgroove_g2b --run-once` (without the flag, no simulation starts).", "",
              "Stop after G2b. Review gas opening assumptions, supersaturation and solved conservation/refinement results before G2c or G2d."]
    (OUTPUT/"g2b_implementation_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def protected_hashes():
    files=[]
    for folder in ("openpnm_project","configs","scripts"):
        files.extend(p for p in (ROOT/folder).rglob("*") if p.suffix in (".py",".json",".ipynb") and "__pycache__" not in p.parts and "_runtime_validation_configs" not in p.parts)
    files.extend(ROOT.glob("*.ipynb"))
    files.extend(p for p in (ROOT/OUTPUT_RELATIVE).rglob("*") if p.is_file() and OUTPUT not in p.parents)
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run_g2b(*, make_plots=True):
    OUTPUT.mkdir(parents=True,exist_ok=True);before=protected_hashes();counts={};experiment=None;error=None
    try:
        with vapor_only(counts):
            experiment=run_experiment()
            v=experiment["verification"];v["solver_call_counts"]=counts
            evidence=regression_evidence();v["production_regression_evidence"]=evidence
            if not all(r["status"]=="PASS" for r in evidence.values()):
                v["G2B_VAPOR_SOLVE_VALIDATED"]=False
                v["status"]="REGRESSION_PENDING_OR_FAILED" if v["status"]=="PASS" else v["status"]
            export_results(experiment)
            if make_plots:
                from ..plotting.bpp_microgroove_g2b import plot_g2b
                count_before=counts["FickianDiffusion.run"]
                v["figures"]=[p.name for p in plot_g2b(experiment,OUTPUT)]
                if counts["FickianDiffusion.run"]!=count_before:raise AssertionError("Plotting executed an unexpected solver")
            write_report(experiment)
    except BaseException as exc:error=exc
    finally:
        after=protected_hashes();changed=[k for k in set(before)|set(after) if before.get(k)!=after.get(k)]
        if experiment is None:experiment={"verification":{"status":"FAIL"}}
        v=experiment["verification"]
        v.update(source_SHA256_before=before,source_SHA256_after=after,changed_protected_files=changed,
                 forbidden_physics_executed=any(value for key,value in counts.items() if key!="FickianDiffusion.run"))
        if changed or v["forbidden_physics_executed"]:
            v.update(status="FAIL",G2B_VAPOR_SOLVE_VALIDATED=False);error=error or RuntimeError("G2b isolation checks failed")
        if error is not None:v.update(status="FAIL",G2B_VAPOR_SOLVE_VALIDATED=False,error_type=type(error).__name__,error=str(error))
        _json(OUTPUT/"g2b_verification.json",v)
    if error is not None:raise error
    return experiment


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run-once",action="store_true")
    parser.add_argument("--no-plots",action="store_true");args=parser.parse_args()
    if args.run_once:
        result=run_g2b(make_plots=not args.no_plots)
        print(result["verification"]["status"],OUTPUT)
        if result["verification"]["status"]!="PASS":raise SystemExit(1)
    else:print("G2b inactive. Supply --run-once for dry vapor validation.")
