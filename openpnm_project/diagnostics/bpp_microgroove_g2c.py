"""G2c standalone dry Fourier verification on the authoritative G2a adapter.

No alternative heat solver, matrix assembly, coupled iteration or vapor solve.
Gas properties are evaluated once at configured reference T, then held fixed.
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
from unittest.mock import patch

import numpy as np
import openpnm as op

from ..geometry.bpp_microgrooves import ROOT, OUTPUT_RELATIVE, add_bpp_microgrooves
from ..geometry.bpp_microgroove_transport_properties import (
    THERMAL, VAPOR, CATEGORIES, assumed_test_parameters, build_transport_pair,
    assemble_case, prepare_algorithms, refresh_transport_properties, validate_algorithm, series_conductance,
)
from ..steps.heat_transfer import solve_heat_transfer, _add_linear_reservoir, _add_constant_heat_source
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL
from .bpp_microgroove_g2b import oriented_flux, verify_g2a_evidence, _jsonable

OUTPUT=ROOT/OUTPUT_RELATIVE/"g2c_thermal_transport"
CASES=(("H0_Flat",None),("H1_NoInterface",0.),("H2_Thermal25",.25),("H3_Thermal50",.5),("H4_Thermal100",1.))
DIAGONAL="ACCESS_DIAGONAL_G2A"
NORMAL="ACCESS_FACE_NORMAL_DIAGNOSTIC"
REFINEMENT_RELATIVE=.05


@contextmanager
def thermal_only(counts):
    """Guard G2c; existing production regressions execute outside this context."""
    def reject(name):
        def fail(*args,**kwargs):
            counts[name]+=1
            raise RuntimeError("Forbidden physics in thermal-only G2c: "+name)
        return fail
    native_run=op.algorithms.FourierConduction.run
    def count_heat(algorithm,*args,**kwargs):
        counts["FourierConduction.run"]+=1
        return native_run(algorithm,*args,**kwargs)
    with ExitStack() as stack:
        counts["FourierConduction.run"]=0
        for cls in (op.algorithms.FickianDiffusion,op.algorithms.InvasionPercolation,op.algorithms.StokesFlow,op.algorithms.Drainage):
            name=cls.__name__+".run";counts[name]=0
            stack.enter_context(patch.object(cls,"run",reject(name)))
        for module,attribute in (("vapor_diffusion","solve_vapor_diffusion"),("reduced_nucleation","detect_reduced_nucleation"),
                ("reduced_nucleation","finalize_reduced_nucleation"),("reduced_nucleation","_compute_eq16_nucleation_rates"),
                ("interfacial_phase_change","apply_interfacial_phase_change"),("reduced_latent_heat","reduced_latent_heat_source"),
                ("global_pseudotime","run_global_pseudotime")):
            target=importlib.import_module("openpnm_project.steps."+module)
            if hasattr(target,attribute):
                name=module+"."+attribute;counts[name]=0
                stack.enter_context(patch.object(target,attribute,reject(name)))
        stack.enter_context(patch.object(op.algorithms.FourierConduction,"run",count_heat))
        yield


def prerequisites():
    g2a=verify_g2a_evidence()
    thermal=json.loads((ROOT/OUTPUT_RELATIVE/"g2a_transport_setup/g2a_verification.json").read_text(encoding="utf-8"))
    g2b_path=ROOT/OUTPUT_RELATIVE/"g2b_vapor_transport/g2b_verification.json"
    g2b=json.loads(g2b_path.read_text(encoding="utf-8"))
    if not thermal["G2A_THERMAL_CONDUCTANCE_READY"] or not g2b["G2B_VAPOR_SOLVE_VALIDATED"] or g2b["status"]!="PASS":
        raise ValueError("G2c requires passed G2a thermal preparation and G2b validation")
    return {"G2a":g2a,"G2b_status":g2b["status"],"G2b_verification_SHA256":hashlib.sha256(g2b_path.read_bytes()).hexdigest()}


def _mask(pn,key):
    return np.asarray(pn.get(key,np.zeros(pn.Np,bool)),bool).copy()


def _weighted(values,volumes,mask):
    return float(np.average(values[mask],weights=volumes[mask])) if mask.any() else None


def energy_tolerance(input_w):
    return max(TOL.energy_balance_absolute_w,abs(input_w)*TOL.energy_balance_relative)


def rise_comparison(actual,expected,tref):
    """Never normalize small temperature differences by the 350 K offset."""
    a,b=np.asarray(actual)-tref,np.asarray(expected)-tref
    error=float(np.max(np.abs(a-b)));scale=float(max(np.max(np.abs(a)),np.max(np.abs(b))))
    limit=TOL.result_comparison_absolute+TOL.regression_relative*scale
    return {"max_absolute_temperature_difference_K":error,"temperature_rise_scale_K":scale,
            "normalized_to_rise_error":error/max(scale,TOL.positive_denominator),
            "temperature_error_limit_K":limit,"within_tolerance":error<=limit}


def contact_area_audit(case):
    m=case["surface_mapping"];pn=case["network"];geom=case["meta"]["geometry"]
    groove=float(np.sum(m["area_groove_m2"]));flat=float(np.sum(m["area_flat_rib_m2"]))
    rib=float(case["meta"]["resolved_geometry"]["lx_m"]*geom["rib_width_m"])
    partial=case["partial_rib_pores"];lookup={int(p):i for i,p in enumerate(m["surface_pore_ids"])}
    kz=case["reference"]["thermal_settings"]["effective_thermal_conductivity_through_plane_w_per_m_k"]
    expected=np.array([kz*m["area_flat_rib_m2"][lookup[int(i)]]/(geom["gdl_thickness_m"]-pn.coords[i,2]) for i in partial])
    actual=case["reservoir_conductances"]["g2a_partial_flat"][partial]
    return {"rib_area_m2":rib,"groove_projected_area_m2":groove,"remaining_flat_area_m2":flat,
        "area_residual_m2":flat+groove-rib,"area_budget_pass":bool(np.isclose(flat+groove,rib,rtol=TOL.geometry_area_relative,atol=TOL.geometry_area_absolute_m2)),
        "full_rib_pore_count":len(case["full_rib_pores"]),"partial_rib_pore_count":len(partial),
        "partial_conductance_formula_array_exact":bool(np.array_equal(expected,actual)),
        "material_contact_resistance_added":False}


def override_face_normal_access(case):
    """Isolated sensitivity only: change interface G_T, using G2a series helper."""
    pn=case["network"];g=case["thermal"][THERMAL].copy();mask=pn["throat.gdl_groove_interface"]
    for t in np.flatnonzero(mask):
        i,j=pn.conns[t]
        if not pn["pore.gdl"][i] or not pn["pore.microgroove"][j]:
            raise ValueError("G2a thermal interface metadata must identify GDL and groove endpoints")
        dz=case["meta"]["geometry"]["gdl_thickness_m"]-pn.coords[i,2]
        kz=case["reference"]["thermal_settings"]["effective_thermal_conductivity_through_plane_w_per_m_k"]
        kg=case["air"]["pore.thermal_conductivity"][j]
        g[t]=series_conductance(case["connection_geometry"]["area_thermal_m2"][t],dz,
            case["connection_geometry"]["length_j_m"][t],kz,kg)
    case["thermal"][THERMAL]=g


def summarize_solution(case,name,*,access_model=DIAGONAL):
    pn,phase,heat=case["network"],case["thermal"],case["thermal_algorithm"]
    T=np.asarray(heat["pore.temperature"],float).copy()
    if not np.isfinite(T).all() or np.any(T<=0):raise ValueError("Nonfinite/nonphysical thermal solution")
    g=phase[THERMAL].copy();conns=pn.conns.copy();q=g*(T[conns[:,0]]-T[conns[:,1]])
    outward=np.zeros(pn.Np);np.add.at(outward,conns[:,0],q);np.add.at(outward,conns[:,1],-q)
    raw=np.asarray(heat.rate(pores=np.arange(pn.Np),mode="single"),float).reshape(-1)
    if not np.allclose(raw,outward,rtol=TOL.result_comparison_relative,atol=TOL.energy_balance_absolute_w):
        raise AssertionError("Native Fourier rate sign differs from signed heat throat fluxes")
    rate=heat["pore.bc.rate"];source=np.where(np.isfinite(rate),rate,0.)
    value=np.isfinite(heat["pore.bc.value"]);tref=case["reference"]["thermal_settings"]["rib_plate_temperature_k"]
    reservoirs={key:val.copy() for key,val in case["reservoir_conductances"].items()}
    removed={key:val*(T-tref) for key,val in reservoirs.items()}
    reaction=np.where(value,-raw,0.)  # raw rate at a cold Dirichlet sink is negative
    total_reservoir=np.sum(list(removed.values()),axis=0)
    local=source-outward-total_reservoir-reaction
    total_input=float(source.sum());full=float(reaction.sum());roof=float(removed["g2a_roof"].sum())
    side=float(removed["g2a_sidewalls"].sum());partial=float(removed["g2a_partial_flat"].sum())
    residual=total_input-full-partial-roof-side;limit=energy_tolerance(total_input)
    gdl=pn["pore.gdl"].copy();groove=_mask(pn,"pore.microgroove");mouth=_mask(pn,"pore.channel_mouth")
    it,iq=oriented_flux(conns,q,pn["throat.gdl_groove_interface"],gdl,groove)
    mt,mq=oriented_flux(conns,q,pn["throat.groove_channel_mouth"],groove,mouth)
    gid=np.asarray(pn.get("pore.groove_id",np.full(pn.Np,-1)),int);left=_mask(pn,"pore.groove_mouth_left");right=_mask(pn,"pore.groove_mouth_right")
    inflow=np.zeros(pn.Np)
    for t,rate_i in zip(it,iq):
        ends=conns[t];node=ends[groove[ends]][0];inflow[node]+=rate_i
    budgets=[];profiles=[]
    for k in sorted(np.unique(gid[groove])):
        segment=groove & (gid==k);tids=mt[np.any((gid[conns[mt]]==k)&groove[conns[mt]],axis=1)]
        mask=np.isin(mt,tids)
        l=float(mq[mask & np.any(left[conns[mt]],axis=1)].sum());r=float(mq[mask & np.any(right[conns[mt]],axis=1)].sum())
        gain=float(inflow[segment].sum());qr=float(removed["g2a_roof"][segment].sum());qs=float(removed["g2a_sidewalls"][segment].sum())
        gres=gain-qr-qs-l-r
        budgets.append({"case":name,"groove_id":int(k),"GDL_to_groove_W":gain,"roof_W":qr,"sidewalls_W":qs,
            "left_mouth_outward_W":l,"right_mouth_outward_W":r,"net_mouth_outward_W":l+r,"energy_residual_W":gres,
            "temperature_min_K":float(T[segment].min()),"temperature_max_K":float(T[segment].max()),
            "temperature_volume_mean_K":_weighted(T,pn["pore.volume"],segment),"within_tolerance":abs(gres)<=limit})
        ids=np.flatnonzero((groove|mouth)&(gid==k));ids=ids[np.argsort(pn.coords[ids,1])]
        for i in ids:
            profiles.append({"case":name,"groove_id":int(k),"record":"node","pore_id":int(i),"y_m":float(pn.coords[i,1]),
                "temperature_K":float(T[i]),"temperature_rise_K":float(T[i]-tref),"GDL_inflow_W":float(inflow[i]),
                "roof_W":float(removed["g2a_roof"][i]),"sidewalls_W":float(removed["g2a_sidewalls"][i]),"is_mouth":bool(mouth[i])})
        tids=np.flatnonzero((pn["throat.groove_axial"]|pn["throat.groove_channel_mouth"]) & np.any((gid[conns]==k)&groove[conns],axis=1))
        for t in tids:
            i,j=conns[t]
            profiles.append({"case":name,"groove_id":int(k),"record":"connection","throat_id":int(t),
                "y_m":float((pn.coords[i,1]+pn.coords[j,1])/2),"axial_heat_plus_y_W":float(q[t] if pn.coords[j,1]>pn.coords[i,1] else -q[t])})
    y=pn.coords[:,1];geom=case["meta"]["geometry"];y0=geom["channel_left_width_m"];y1=y0+geom["rib_width_m"]
    rib=gdl&(y>y0)&(y<y1);top=np.zeros(pn.Np,bool);top[case["meta"]["top_face"]]=True
    bottom=np.zeros(pn.Np,bool);bottom[case["meta"]["bottom_face"]]=True
    full_mask=np.zeros(pn.Np,bool);full_mask[case["full_rib_pores"]]=True
    partial_mask=np.zeros(pn.Np,bool);partial_mask[case["partial_rib_pores"]]=True
    channel=np.zeros(pn.Np,bool);channel[case["meta"]["top_channel"]]=True
    source_masks=np.zeros(pn.Np,bool)
    for key in heat.keys():
        if key.startswith("pore.source."):source_masks|=heat[key]
    audit=contact_area_audit(case)
    checks={"finite_temperature":True,"global_energy_balance":abs(residual)<=limit,
        "groove_energy_balance":all(b["within_tolerance"] for b in budgets),
        "local_energy_balance":float(np.abs(local).max())<=limit,
        "original_240_heat_source_pores":bool(np.array_equal(np.flatnonzero(np.isfinite(heat["pore.bc.rate"])),np.flatnonzero(bottom)) and bottom.sum()==240 and not np.any(source[~bottom])),
        "full_contact_Dirichlet_only":bool(np.array_equal(value,full_mask)),
        "no_BC_source_overlap":bool(not np.any(value&np.isfinite(rate)) and not np.any(source_masks&(value|np.isfinite(rate)))),
        "no_channel_or_mouth_reservoir":bool(not np.any(np.sum(list(reservoirs.values()),axis=0)[channel|mouth]) and not np.any(value[channel|groove|mouth])),
        "full_partial_counts":len(case["full_rib_pores"])==(48 if groove.any() else 96) and len(case["partial_rib_pores"])==(48 if groove.any() else 0),
        "contact_area_budget":audit["area_budget_pass"],"partial_contact_formula":audit["partial_conductance_formula_array_exact"],
        "adiabatic_mouth_flux":bool(np.all(np.abs(mq)<=limit))}
    vol=pn["pore.volume"].copy();summary={"case":name,"Np":pn.Np,"Nt":pn.Nt,"rib_temperature_K":tref,"CL_area_m2":case["CL_area_m2"],
        "thermal_interface_area_fraction":None if not groove.any() else float(case["parameters"]["thermal_interface_area_fraction"]),
        "wall_roof_volume_fraction":None if not groove.any() else float(case["parameters"]["wall_roof_volume_fraction"]),"access_model":access_model,
        "property_evaluation_temperature_K":float(case["temperature_input_k"][0]),"GDL_temperature_min_K":float(T[gdl].min()),
        "GDL_temperature_max_K":float(T[gdl].max()),"GDL_temperature_volume_mean_K":_weighted(T,vol,gdl),
        "GDL_temperature_rise_volume_mean_K":_weighted(T-tref,vol,gdl),"GDL_temperature_std_K":float(T[gdl].std()),
        "under_rib_temperature_volume_mean_K":_weighted(T,vol,rib),"under_rib_temperature_max_K":float(T[rib].max()),
        "under_rib_top_temperature_volume_mean_K":_weighted(T,vol,rib&top),"under_rib_CL_temperature_volume_mean_K":_weighted(T,vol,rib&bottom),
        "CL_temperature_volume_mean_K":_weighted(T,vol,bottom),"heat_input_W":total_input,"full_rib_removal_W":full,
        "partial_flat_removal_W":partial,"roof_removal_W":roof,"sidewalls_removal_W":side,"GDL_to_groove_W":float(iq.sum()),
        "mouth_net_outward_W":float(mq.sum()),"energy_residual_W":residual,
        "energy_residual_absolute_W":abs(residual),"energy_residual_normalized":abs(residual)/max(abs(total_input),TOL.energy_balance_absolute_w),
        "energy_tolerance_W":limit,"local_residual_max_absolute_W":float(np.abs(local[~value]).max()),
        "interface_effective_area_m2":float(case["connection_geometry"]["area_thermal_m2"][pn["throat.gdl_groove_interface"]].sum()),
        "interface_conductance_sum_W_per_K":float(g[pn["throat.gdl_groove_interface"]].sum()),
        "roof_conductance_sum_W_per_K":float(reservoirs["g2a_roof"].sum()),"sidewalls_conductance_sum_W_per_K":float(reservoirs["g2a_sidewalls"].sum()),
        "full_rib_pore_count":len(case["full_rib_pores"]),"partial_rib_pore_count":len(case["partial_rib_pores"]),
        "status":"PASS" if all(checks.values()) else "FAIL"}
    flat_area=np.zeros(pn.Np);flat_area[case["surface_mapping"]["surface_pore_ids"]]=case["surface_mapping"]["area_flat_rib_m2"]
    groove_area=np.zeros(pn.Np);groove_area[case["surface_mapping"]["surface_pore_ids"]]=case["surface_mapping"]["area_groove_m2"]
    arrays={"coords":pn.coords.copy(),"conns":conns,"pore_gdl":gdl,"pore_groove":groove,"pore_channel_mouth":mouth,
        "groove_id":gid,"pore_top":top,"pore_bottom_source":bottom,"pore_under_rib":rib,"pore_full_rib_Dirichlet":full_mask,
        "pore_partial_flat_contact":partial_mask,"pore_channel_GDL":channel,"pore_volume_m3":vol,
        "temperature_K":T,"temperature_rise_K":T-tref,"thermal_conductance_W_per_K":g,"signed_throat_heat_0_to_1_W":q,
        "pore_heat_input_W":source,"pore_internal_heat_outflow_W":outward,"pore_raw_OpenPNM_rate_W":raw,
        "pore_Dirichlet_removal_W":reaction,"pore_residual_W":local,"pore_value_BC_K":heat["pore.bc.value"].copy(),
        "pore_rate_BC_W":heat["pore.bc.rate"].copy(),"property_evaluation_temperature_K":case["temperature_input_k"].copy(),
        "gas_thermal_conductivity_W_per_m_K":case["air"]["pore.thermal_conductivity"].copy(),
        "pore_partial_flat_area_m2":flat_area,"pore_groove_projected_area_m2":groove_area,
        "interface_area_m2":case["connection_geometry"]["area_thermal_m2"].copy(),
        "connection_length_i_m":case["connection_geometry"]["length_i_m"].copy(),
        "connection_length_j_m":case["connection_geometry"]["length_j_m"].copy(),
        "vapor_conductance_prepared_inactive":case["air"][VAPOR].copy()}
    for key,val in reservoirs.items():arrays[key+"_conductance_W_per_K"]=val;arrays[key+"_removal_W"]=removed[key]
    arrays.update({key.replace("throat.","throat_"):pn[key].copy() for key in CATEGORIES.values()})
    return {"name":name,"summary":summary,"arrays":arrays,"checks":checks,"contact_audit":audit,"groove_budgets":budgets,"profiles":profiles,
        "metadata":{"parameters":deepcopy(case["parameters"]),"grooves":deepcopy(case["microgrooves"].get("grooves",[])),
            "segments":deepcopy(case["microgrooves"].get("segments",[])),"wall_rows":deepcopy(case["wall_rows"]),"rib_y_bounds_m":[y0,y1],
            "settings":deepcopy(case["reference"]["thermal_settings"]),"operating_point":deepcopy(case["reference"]["config"]["operating_point"]),
            "solver_settings":vars(heat.settings).copy(),"OpenPNM_version":op.__version__,"access_model":access_model,
            "gas_open_fraction_active":False,"conductivity_iteration_active":False,"latent_heat_active":False,
            "GDL_realization_SHA256":{key:hashlib.sha256(np.ascontiguousarray(val).tobytes()).hexdigest() for key,val in (
                ("coords",pn.coords[gdl]),("conns",conns[pn["throat.gdl"]]),("pore_volume",vol[gdl]),("thermal_conductance",g[pn["throat.gdl"]]))}}}


def solve_prepared(case,name,*,access_model=DIAGONAL,heat_multiplier=1.):
    refresh_transport_properties(case,np.full(case["network"].Np,float(case["reference"]["config"]["fluid"]["temperature_k"])))
    if access_model==NORMAL:override_face_normal_access(case)
    elif access_model!=DIAGONAL:raise ValueError("Unknown G2c access-model diagnostic")
    heat=case["thermal_algorithm"]
    if heat_multiplier!=1:
        ids=case["meta"]["bottom_face"]
        heat.set_rate_BC(pores=ids,rates=heat["pore.bc.rate"][ids]*heat_multiplier,mode="overwrite")
    validate_algorithm(heat,case["thermal"],reservoirs=case["reservoir_conductances"])
    before=case["thermal"][THERMAL].copy();kg=case["air"]["pore.thermal_conductivity"].copy()
    heat.run()
    if not np.array_equal(before,case["thermal"][THERMAL]) or not np.array_equal(kg,case["air"]["pore.thermal_conductivity"]):
        raise AssertionError("Standalone solve changed fixed reference-temperature coefficients")
    result=summarize_solution(case,name,access_model=access_model)
    if not all(result["checks"].values()):raise AssertionError("G2c case failed: "+str(result["checks"]))
    return result


def production_comparison(setup,flat):
    reference=setup["reference"];captured=[];native=op.algorithms.FourierConduction.run
    def capture(alg,*args,**kwargs):
        captured.append(alg);return native(alg,*args,**kwargs)
    with patch.object(op.algorithms.FourierConduction,"run",capture):
        production=solve_heat_transfer(reference["config"],reference["case"],reference["boundary_conditions"],pore_heat_source_w=None)
    alg=captured[-1];phase=alg.project[alg.settings["phase"]]
    if production["mode"]!="openpnm_fourier" or production["thermal_boundary_model"]!="paper_rib_dirichlet":
        raise AssertionError("Flat reproduction requires the production Fourier/Dirichlet route")
    a=flat["arrays"];tref=flat["summary"]["rib_temperature_K"]
    cmp=rise_comparison(a["temperature_K"],production["pore_temperature_k"],tref)
    checks={"absolute_temperature_field":bool(np.allclose(a["temperature_K"],production["pore_temperature_k"],rtol=TOL.regression_relative,atol=TOL.regression_absolute)),
        "temperature_rise_field":cmp["within_tolerance"],"conductance_array_exact":bool(np.array_equal(a["thermal_conductance_W_per_K"],phase[THERMAL])),
        "value_BC_mask_exact":bool(np.array_equal(np.isfinite(a["pore_value_BC_K"]),np.isfinite(alg["pore.bc.value"]))),
        "value_BC_values_exact":bool(np.array_equal(a["pore_value_BC_K"],alg["pore.bc.value"],equal_nan=True)),
        "rate_BC_array_exact":bool(np.array_equal(a["pore_rate_BC_W"],alg["pore.bc.rate"],equal_nan=True)),
        "source_equal":bool(np.isclose(flat["summary"]["heat_input_W"],production["applied_heat_rate_w"],rtol=TOL.regression_relative,atol=TOL.energy_balance_absolute_w)),
        "signed_rib_removal_equal":bool(np.isclose(flat["summary"]["full_rib_removal_W"],-float(alg.rate(pores=setup["flat"]["full_rib_pores"])[0]),rtol=TOL.regression_relative,atol=TOL.energy_balance_absolute_w)),
        "residual_equal":bool(np.isclose(flat["summary"]["energy_residual_W"],production["energy_balance_residual_w"],rtol=TOL.regression_relative,atol=TOL.energy_balance_absolute_w)),
        "no_latent_heat":production["latent_heat_rate_w"]==0,"production_energy_balance":production["energy_balance_converged"]}
    return {"status":"PASS" if all(checks.values()) else "FAIL","checks":checks,"pore_count":len(a["temperature_K"]),
        "temperature_comparison":cmp,"production_T_min_K":production["temperature_min_k"],"production_T_max_K":production["temperature_max_k"],
        "production_heat_input_W":production["applied_heat_rate_w"],"production_signed_rib_removal_W":-float(alg.rate(pores=setup["flat"]["full_rib_pores"])[0]),
        "production_energy_residual_W":production["energy_balance_residual_w"],"API":"steps.heat_transfer.solve_heat_transfer; pore_heat_source_w=None"}


def isolated_chain_check(case):
    pn=case["network"];gid=pn["pore.groove_id"]
    ids=np.flatnonzero((pn["pore.microgroove"]|pn["pore.channel_mouth"])&(gid==0));lookup={int(p):i for i,p in enumerate(ids)}
    tids=np.flatnonzero((pn["throat.groove_axial"]|pn["throat.groove_channel_mouth"]) & np.all(gid[pn.conns]==0,axis=1))
    chain=op.network.Network(coords=pn.coords[ids].copy(),conns=[[lookup[int(i)],lookup[int(j)]] for i,j in pn.conns[tids]])
    phase=op.phase.Phase(network=chain);phase[THERMAL]=case["thermal"][THERMAL][tids].copy()
    tref=case["reference"]["thermal_settings"]["rib_plate_temperature_k"];phase["pore.temperature"]=tref
    h=op.algorithms.FourierConduction(network=chain,phase=phase);h.settings["conductance"]=THERMAL
    left=int(np.argmin(chain.coords[:,1]));right=int(np.argmax(chain.coords[:,1]))
    h.set_value_BC(pores=[left,right],values=[tref+1,tref]);h.run()
    geom=case["microgrooves"]["grooves"][0];kg=float(case["air"]["pore.thermal_conductivity"][0])
    expected=kg*geom["width_m"]*geom["depth_m"]/geom["length_m"]
    removed=-float(h.rate(pores=[right])[0]);supplied=float(h.rate(pores=[left])[0])
    analytic=tref+1-(chain.coords[:,1]-chain.coords[left,1])/geom["length_m"]
    field=rise_comparison(h["pore.temperature"],analytic,tref)
    return {"segments":geom["segment_count"],"expected_chain_conductance_W_per_K":expected,"imposed_delta_T_K":1.,
        "analytical_heat_W":expected,"raw_left_rate_W":supplied,"raw_right_rate_W":-removed,"removed_W":removed,
        "relative_heat_error":abs(removed-expected)/abs(expected),"temperature_comparison":field,
        "sign_convention":"raw Fourier rate positive at hot supply, negative at cold reservoir; external removal = minus cold-reservoir raw rate",
        "status":"PASS" if field["within_tolerance"] and np.isclose(removed,expected,rtol=TOL.regression_relative,atol=TOL.energy_balance_absolute_w) and np.isclose(supplied,expected,rtol=TOL.regression_relative,atol=TOL.energy_balance_absolute_w) else "FAIL"}


def partial_reservoir_check(primary_case):
    """Single unknown; two native source_terms.linear contributions, no custom solver."""
    i=int(primary_case["partial_rib_pores"][0]);G=float(primary_case["reservoir_conductances"]["g2a_partial_flat"][i])
    Q=float(primary_case["total_external_heat_w"]/len(primary_case["meta"]["bottom_face"]))
    tref=primary_case["reference"]["thermal_settings"]["rib_plate_temperature_k"]
    pn=op.network.Network(coords=[[0.,0.,0.]],conns=np.empty((0,2),int));phase=op.phase.Phase(network=pn)
    phase["pore.temperature"]=tref;phase[THERMAL]=np.array([])
    reservoir=_add_linear_reservoir(phase,name="g2c_partial_test",conductance_w_per_k=np.array([G]),reservoir_temperature_k=tref)
    source=_add_constant_heat_source(phase,name="g2c_prescribed_test",heat_rate_w=np.array([Q]))
    h=op.algorithms.FourierConduction(network=pn,phase=phase);h.settings["conductance"]=THERMAL
    h.set_source(pores=[0],propname=reservoir);h.set_source(pores=[0],propname=source);h.run()
    actual=float(h["pore.temperature"][0]-tref);expected=Q/G
    return {"G_W_per_K":G,"input_W":Q,"expected_temperature_rise_K":expected,"solved_temperature_rise_K":actual,
        "residual_W":Q-G*actual,"status":"PASS" if np.isclose(actual,expected,rtol=TOL.regression_relative,atol=TOL.result_comparison_absolute) and abs(Q-G*actual)<=energy_tolerance(Q) else "FAIL"}


def compare_refinement(refinements):
    a,b=refinements[30],refinements[60];tref=a["summary"]["rib_temperature_K"];rows=[]
    keys=("GDL_temperature_max_K","under_rib_temperature_volume_mean_K","CL_temperature_volume_mean_K",
          "GDL_to_groove_W","roof_removal_W","sidewalls_removal_W")
    values={key:(a["summary"][key],b["summary"][key]) for key in keys}
    for ga,gb in zip(a["groove_budgets"],b["groove_budgets"]):
        for key in ("GDL_to_groove_W","roof_W","sidewalls_W"):
            values[f"groove_{ga['groove_id']+1}_{key}"]=(ga[key],gb[key])
    for key,(v30,v60) in values.items():
        temperature=key.endswith("_K");scale=max(abs(v30-tref),abs(v60-tref)) if temperature else max(abs(v30),abs(v60))
        near=not temperature and scale<=TOL.energy_balance_absolute_w
        relative=None if near else abs(v60-v30)/max(scale,TOL.positive_denominator)
        rows.append({"quantity":key,"value_30":v30,"value_60":v60,"absolute_difference":abs(v60-v30),
            "normalization":"temperature rise above rib" if temperature else "heat-rate magnitude","relative_difference":relative,
            "within_tolerance":abs(v60-v30)<=TOL.energy_balance_absolute_w if near else relative<=REFINEMENT_RELATIVE})
    profiles=[]
    for gid in (0,1):
        pa=sorted((p for p in a["profiles"] if p["record"]=="node" and p["groove_id"]==gid),key=lambda p:p["y_m"])
        pb=sorted((p for p in b["profiles"] if p["record"]=="node" and p["groove_id"]==gid),key=lambda p:p["y_m"])
        va=np.array([p["temperature_K"] for p in pa]);vb=np.array([p["temperature_K"] for p in pb])
        err=va-np.interp([p["y_m"] for p in pa],[p["y_m"] for p in pb],vb);scale=max(abs(va-tref).max(),abs(vb-tref).max())
        profiles.append({"groove_id":gid,"max_absolute_temperature_difference_K":float(abs(err).max()),
            "RMS_difference_K":float(np.sqrt(np.mean(err**2))),"temperature_rise_scale_K":float(scale),
            "maximum_error_relative_to_rise":float(abs(err).max()/max(scale,TOL.positive_denominator)),
            "method":"60-segment solved field interpolated only for comparison at 30-segment coordinates"})
    gdl_error=b["arrays"]["temperature_K"][b["arrays"]["pore_gdl"]]-a["arrays"]["temperature_K"][a["arrays"]["pore_gdl"]]
    return {"status":"PASS" if all(r["within_tolerance"] for r in rows) and all(p["maximum_error_relative_to_rise"]<=REFINEMENT_RELATIVE for p in profiles) else "FAIL",
        "target_relative":REFINEMENT_RELATIVE,"comparisons":rows,"profiles":profiles,"original_GDL_max_absolute_difference_K":float(abs(gdl_error).max())}


def run_experiment():
    evidence=prerequisites();setup=build_transport_pair(assumed_test_parameters())
    pair,ref=setup["pair"],setup["reference"]
    cases={"H0_Flat":setup["flat"],"H4_Thermal100":setup["grooved"]}
    def prepared(*,fraction=1.,beta=1/3,bundle=None):
        params=assumed_test_parameters();params.update(thermal_interface_area_fraction=fraction,allow_closed_thermal_interface=fraction==0,
            thermal_interface_assumption=f"G2c ASSUMED effective thermal fraction {fraction:g}; independent of inactive gas opening",
            wall_roof_volume_fraction=beta,wall_assumption=f"G2c ASSUMED disjoint gas-volume roof allocation {beta:g}; not exact shape factor")
        return prepare_algorithms(assemble_case(pair["grooved"] if bundle is None else bundle,ref,params))
    results={}
    for name,fraction in CASES:
        if name not in cases:cases[name]=prepared(fraction=fraction)
        results[name]=solve_prepared(cases[name],name)
        if name=="H0_Flat":
            production=production_comparison(setup,results[name])
            if production["status"]!="PASS":raise AssertionError("First acceptance gate: production flat thermal reproduction failed")
    primary=results["H4_Thermal100"]
    normal=solve_prepared(prepared(),"H4_FaceNormal",access_model=NORMAL)
    partitions={1/3:primary}
    for beta in (.2,.5):partitions[beta]=solve_prepared(prepared(beta=beta),f"H4_WallBeta{beta:g}")
    refinements={30:primary};ref_cases={30:cases["H4_Thermal100"]}
    for n in (15,60):
        settings={**pair["flat"]["g1_settings"],"enabled":True,"target_segment_length_m":pair["flat"]["meta"]["geometry"]["rib_width_m"]/n}
        bundle=add_bpp_microgrooves(pair["flat"],settings)
        ref_cases[n]=prepared(bundle=bundle);refinements[n]=solve_prepared(ref_cases[n],f"H4_Segments{n}")
    equilibrium={}
    for key,bundle in (("flat",pair["flat"]),("grooved",pair["grooved"])):
        case=prepared(bundle=bundle);equilibrium[key]=solve_prepared(case,"Equilibrium_"+key,heat_multiplier=0.)
    scaled=solve_prepared(prepared(),"Linearity_2Q",heat_multiplier=2.)
    repeated=solve_prepared(prepared(),"Primary_repeat")
    chains=[isolated_chain_check(ref_cases[n]) for n in (15,30,60)];partial=partial_reservoir_check(cases["H4_Thermal100"])
    all_results=[*results.values(),normal,*[v for k,v in partitions.items() if k!=1/3],*[v for k,v in refinements.items() if k!=30],*equilibrium.values(),scaled,repeated]
    flat=results["H0_Flat"]["arrays"]
    for r in all_results:
        a=r["arrays"];delta=a["temperature_K"][a["pore_gdl"]]-flat["temperature_K"]
        a["GDL_temperature_difference_vs_flat_K"]=delta
        rib=a["pore_under_rib"][a["pore_gdl"]]
        r["summary"]["under_rib_mean_difference_vs_flat_K"]=float(np.average(delta[rib],weights=flat["pore_volume_m3"][rib]))
        r["summary"]["under_rib_max_difference_vs_flat_K"]=float(delta[rib].max())
        r["summary"]["GDL_max_absolute_difference_vs_flat_K"]=float(abs(delta).max())
    identity={r["name"]:{"coordinates_array_exact":bool(np.array_equal(r["arrays"]["coords"][r["arrays"]["pore_gdl"]],flat["coords"])),
        "conductance_array_exact":bool(np.array_equal(r["arrays"]["thermal_conductance_W_per_K"][r["arrays"]["throat_gdl"]],flat["thermal_conductance_W_per_K"]))} for r in all_results}
    a=primary["arrays"];b=normal["arrays"];inter=a["throat_gdl_groove_interface"]
    access_checks={"only_thermal_interface_conductance_changed":bool(np.array_equal(a["thermal_conductance_W_per_K"][~inter],b["thermal_conductance_W_per_K"][~inter])),
        "vapor_conductance_unchanged":bool(np.array_equal(a["vapor_conductance_prepared_inactive"],b["vapor_conductance_prepared_inactive"])),
        "reservoirs_unchanged":all(np.array_equal(a[k+"_conductance_W_per_K"],b[k+"_conductance_W_per_K"]) for k in ("g2a_roof","g2a_sidewalls","g2a_partial_flat")),
        "sources_and_BCs_unchanged":bool(np.array_equal(a["pore_heat_input_W"],b["pore_heat_input_W"]) and np.array_equal(a["pore_value_BC_K"],b["pore_value_BC_K"],equal_nan=True))}
    sensitivity_checks={}
    for name in list(results)[1:]:
        arr=results[name]["arrays"]
        sensitivity_checks[name]={"GDL_and_noninterface_thermal_conductances_unchanged":bool(np.array_equal(arr["thermal_conductance_W_per_K"][~inter],a["thermal_conductance_W_per_K"][~inter])),
            "vapor_conductance_unchanged":bool(np.array_equal(arr["vapor_conductance_prepared_inactive"],a["vapor_conductance_prepared_inactive"])),
            "contact_geometry_unchanged":bool(np.array_equal(arr["pore_partial_flat_area_m2"],a["pore_partial_flat_area_m2"])) ,
            "reservoirs_unchanged":all(np.array_equal(arr[k+"_conductance_W_per_K"],a[k+"_conductance_W_per_K"]) for k in ("g2a_roof","g2a_sidewalls","g2a_partial_flat"))}
    wall_checks={str(beta):all(np.isclose(w["roof_allocated_volume_m3"]+w["sidewalls_allocated_volume_m3"],w["groove_volume_m3"],rtol=TOL.geometry_area_relative,atol=0)
        and w["roof_effective_conduction_area_m2"]<=w["roof_area_m2"]+TOL.geometry_area_absolute_m2
        and w["sidewalls_effective_conduction_area_m2"]<=w["sidewalls_area_m2"]+TOL.geometry_area_absolute_m2 for w in r["metadata"]["wall_rows"]) for beta,r in partitions.items()}
    eq_checks={key:{"max_temperature_deviation_K":float(abs(r["arrays"]["temperature_rise_K"]).max()),
        "max_absolute_throat_heat_W":float(abs(r["arrays"]["signed_throat_heat_0_to_1_W"]).max()),
        "pass":bool(np.allclose(r["arrays"]["temperature_K"],r["summary"]["rib_temperature_K"],rtol=TOL.regression_relative,atol=TOL.regression_absolute)
             and abs(r["arrays"]["signed_throat_heat_0_to_1_W"]).max()<=TOL.energy_balance_absolute_w)} for key,r in equilibrium.items()}
    linear=rise_comparison(scaled["arrays"]["temperature_K"],primary["summary"]["rib_temperature_K"]+2*primary["arrays"]["temperature_rise_K"],primary["summary"]["rib_temperature_K"])
    linear["external_rates_double"]=all(np.isclose(scaled["summary"][key],2*primary["summary"][key],rtol=TOL.result_comparison_relative,atol=TOL.energy_balance_absolute_w)
        for key in ("full_rib_removal_W","partial_flat_removal_W","roof_removal_W","sidewalls_removal_W"))
    repeat={"temperature_array_exact":bool(np.array_equal(repeated["arrays"]["temperature_K"],a["temperature_K"])),
        "residual_array_exact":bool(np.array_equal(repeated["arrays"]["pore_residual_W"],a["pore_residual_W"])),
        "outlet_rates_exact":all(repeated["summary"][key]==primary["summary"][key] for key in ("full_rib_removal_W","partial_flat_removal_W","roof_removal_W","sidewalls_removal_W"))}
    refinement=compare_refinement(refinements)
    no_interface=results["H1_NoInterface"]["arrays"]
    negative={"interface_conductance_exactly_zero":bool(np.all(no_interface["thermal_conductance_W_per_K"][inter]==0)),
        "interface_heat_exactly_zero":bool(np.all(no_interface["signed_throat_heat_0_to_1_W"][inter]==0)),
        "partial_contact_same_as_primary":bool(np.array_equal(no_interface["g2a_partial_flat_conductance_W_per_K"],a["g2a_partial_flat_conductance_W_per_K"])),
        "full_rib_mask_same_as_primary":bool(np.array_equal(no_interface["pore_full_rib_Dirichlet"],a["pore_full_rib_Dirichlet"]))}
    flags={"G2C_PRODUCTION_REFERENCE_MATCH":production["status"]=="PASS",
        "G2C_GDL_CONDUCTANCE_IDENTITY_PASS":all(all(c.values()) for c in identity.values()),
        "G2C_SOURCE_AND_BC_ASSIGNMENT_PASS":all(r["checks"]["original_240_heat_source_pores"] and r["checks"]["no_BC_source_overlap"] and r["checks"]["full_contact_Dirichlet_only"] and r["checks"]["no_channel_or_mouth_reservoir"] for r in all_results),
        "G2C_PARTIAL_RIB_CONTACT_PASS":all(r["checks"]["partial_contact_formula"] and r["checks"]["contact_area_budget"] and r["checks"]["full_partial_counts"] for r in all_results) and partial["status"]=="PASS" and all(negative.values()),
        "G2C_GLOBAL_ENERGY_BALANCE_PASS":all(r["checks"]["global_energy_balance"] for r in all_results),
        "G2C_GROOVE_ENERGY_BALANCE_PASS":all(r["checks"]["groove_energy_balance"] for r in all_results),
        "G2C_LOCAL_ENERGY_BALANCE_PASS":all(r["checks"]["local_energy_balance"] for r in all_results),
        "G2C_ANALYTICAL_THERMAL_CHECKS_PASS":all(c["status"]=="PASS" for c in chains) and all(c["pass"] for c in eq_checks.values()) and linear["within_tolerance"] and linear["external_rates_double"] and all(repeat.values()),
        "G2C_THERMAL_INTERFACE_SENSITIVITY_COMPLETED":all(all(c.values()) for c in sensitivity_checks.values()),
        "G2C_WALL_PARTITION_SENSITIVITY_COMPLETED":all(wall_checks.values()),
        "G2C_INTERFACE_ACCESS_COMPARISON_COMPLETED":all(access_checks.values()),
        "G2C_SEGMENT_REFINEMENT_COMPLETED":refinement["status"]=="PASS"}
    passed=all(flags.values())
    verification={"status":"PASS" if passed else "FAIL",**flags,"G2C_THERMAL_SOLVE_VALIDATED":passed,
        "G2C_THERMAL_INTERFACE_PHYSICALLY_CALIBRATED":False,"G2C_WALL_MODEL_PHYSICALLY_CALIBRATED":False,
        "G2C_BPP_MATERIAL_FEASIBILITY_VERIFIED":False,"G2C_QUANTITATIVE_PREDICTION_READY":False,
        "G2B_VAPOR_SOLVE_VALIDATED":True,"G2D_COUPLED_SOLVE_VALIDATED":False,"prerequisites":evidence,
        "production_reference":production,"GDL_identity":identity,"case_checks":{r["name"]:r["checks"] for r in all_results},
        "negative_control":negative,"partial_reservoir_analytical_check":partial,"isolated_chain_checks":chains,"zero_source_equilibrium":eq_checks,
        "source_linearity":linear,"repeatability":repeat,"refinement":refinement,"access_model_isolation":access_checks,
        "thermal_fraction_isolation":sensitivity_checks,"wall_geometry_checks":wall_checks,
        "tolerances":{"energy_balance_relative":TOL.energy_balance_relative,"energy_balance_absolute_W":TOL.energy_balance_absolute_w,
            "normalization_floor_W":TOL.energy_balance_absolute_w,"field_comparison_relative_to_rise":TOL.regression_relative,
            "field_comparison_absolute_K":TOL.result_comparison_absolute,"refinement_relative":REFINEMENT_RELATIVE},
        "heat_sign_convention":"q(i->j)=G*(Ti-Tj); raw Fourier pore rate = internal outward heat; Dirichlet external removal = -raw rate",
        "OpenPNM_version":op.__version__}
    return {"results":results,"normal":normal,"partitions":partitions,"refinements":refinements,
        "equilibrium":equilibrium,"scaled":scaled,"repeated":repeated,"verification":verification,"all_results":all_results}


def _json(path,value):
    path.write_text(json.dumps(_jsonable(value),indent=2,allow_nan=False)+"\n",encoding="utf-8")


def _csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def compare_access_models(experiment):
    a,b=experiment["results"]["H4_Thermal100"],experiment["normal"]
    rows=[];tref=a["summary"]["rib_temperature_K"]
    for key in ("interface_conductance_sum_W_per_K","GDL_to_groove_W","roof_removal_W","sidewalls_removal_W",
                "GDL_temperature_max_K","under_rib_temperature_volume_mean_K","CL_temperature_volume_mean_K"):
        va,vb=a["summary"][key],b["summary"][key]
        scale=abs(va-tref) if key.endswith("_K") else abs(va)
        rows.append({"quantity":key,"diagonal":va,"face_normal":vb,"signed_difference":vb-va,
            "relative_difference":(vb-va)/max(scale,TOL.positive_denominator),
            "normalization":"temperature rise above rib" if key.endswith("_K") else "diagonal heat/conductance magnitude"})
    return rows


def export_results(experiment,output_dir=OUTPUT):
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    boundaries=[];local=[];profiles=[]
    units={"coords":"m","temperature_K":"K","temperature_rise_K":"K above prescribed rib temperature",
        "thermal_conductance_W_per_K":"W/K","signed_throat_heat_0_to_1_W":"W, stored conns[:,0] toward conns[:,1]",
        "pore_raw_OpenPNM_rate_W":"W, internal outward conductive heat; external Dirichlet removal = minus this rate",
        "pore_residual_W":"W, source minus internal outflow minus linear reservoir removal minus Dirichlet removal",
        "vapor_conductance_prepared_inactive":"mol/s, adapter-prepared provenance only; NOT a vapor solution"}
    for r in experiment["all_results"]:
        a=r["arrays"];metadata={"name":r["name"],"summary":r["summary"],"checks":r["checks"],"units":units,**r["metadata"]}
        np.savez_compressed(folder/(r["name"]+"_thermal_solution.npz"),**a,metadata_json=np.array(json.dumps(_jsonable(metadata),allow_nan=False)))
        for i in range(len(a["temperature_K"])):
            role="bottom_heat_source" if a["pore_bottom_source"][i] else ("full_rib_Dirichlet" if a["pore_full_rib_Dirichlet"][i]
                else ("partial_flat_contact" if a["pore_partial_flat_contact"][i] else ("groove_gas" if a["pore_groove"][i] else ("adiabatic_mouth" if a["pore_channel_mouth"][i] else "GDL_internal"))))
            row={"case":r["name"],"pore_id":i,"role":role,"x_m":a["coords"][i,0],"y_m":a["coords"][i,1],"z_m":a["coords"][i,2],
                "temperature_K":a["temperature_K"][i],"source_W":a["pore_heat_input_W"][i],"internal_outward_W":a["pore_internal_heat_outflow_W"][i],
                "Dirichlet_removal_W":a["pore_Dirichlet_removal_W"][i],"partial_flat_removal_W":a["g2a_partial_flat_removal_W"][i],
                "roof_removal_W":a["g2a_roof_removal_W"][i],"sidewalls_removal_W":a["g2a_sidewalls_removal_W"][i],"residual_W":a["pore_residual_W"][i]}
            local.append(row)
            if role!="GDL_internal":boundaries.append(row)
        profiles.extend(r["profiles"])
    _csv(folder/"g2c_case_summary.csv",[r["summary"] for r in experiment["results"].values()])
    budget_keys=("heat_input_W","full_rib_removal_W","partial_flat_removal_W","roof_removal_W","sidewalls_removal_W","GDL_to_groove_W","mouth_net_outward_W",
        "energy_residual_W","energy_residual_absolute_W","energy_residual_normalized","energy_tolerance_W","local_residual_max_absolute_W")
    _csv(folder/"g2c_energy_balance.csv",[{"case":r["name"],**{k:r["summary"][k] for k in budget_keys}} for r in experiment["all_results"]])
    _csv(folder/"g2c_groove_energy_balance.csv",[b for r in experiment["all_results"] for b in r["groove_budgets"]])
    _csv(folder/"g2c_boundary_heat_fluxes.csv",boundaries);_csv(folder/"g2c_local_residuals.csv",local)
    _csv(folder/"g2c_groove_heat_profiles.csv",profiles)
    _csv(folder/"g2c_thermal_interface_sensitivity.csv",[r["summary"] for n,r in experiment["results"].items() if n!="H0_Flat"])
    _csv(folder/"g2c_wall_partition_sensitivity.csv",[{"beta":beta,**r["summary"]} for beta,r in sorted(experiment["partitions"].items())])
    _csv(folder/"g2c_interface_access_model_comparison.csv",compare_access_models(experiment))
    _csv(folder/"g2c_segmentation_convergence.csv",[{"segments_per_groove":n,**r["summary"]} for n,r in sorted(experiment["refinements"].items())])
    _json(folder/"g2c_contact_area_audit.json",{r["name"]:r["contact_audit"] for r in experiment["all_results"]})
    _json(folder/"g2c_production_reference_comparison.json",experiment["verification"]["production_reference"])
    _json(folder/"g2c_assumptions.json",{"status":"ASSUMED / UNCALIBRATED","primary_case":"H4_Thermal100","primary_access_model":DIAGONAL,
        "face_normal":"Separate diagnostic override only; original G2a remains unchanged",
        "parameters_by_case":{r["name"]:r["metadata"]["parameters"] for r in experiment["all_results"]},
        "gas_open_fraction":"Required adapter input, INACTIVE in G2c; no vapor solve",
        "thermal_coefficient_temperature":"One uniform configured-reference property evaluation; conductivity held fixed during all solves",
        "partial_contact":"Intrinsic k_z*A_flat/d_z GDL half-cell conduction, not added material contact resistance",
        "wall_model":"Disjoint beta V and (1-beta)V gas-volume allocation, not an exact 2D shape factor",
        "BPP":"Roof and sidewalls are isothermal T_rib reservoirs; finite BPP material conduction/feasibility not resolved",
        "GDL_averaging":"Original pore.volume weights only; synthetic gas and zero-storage mouths excluded",
        "G2c_only":True,"vapor_or_latent_feedback_active":False,"quantitative_prediction_ready":False})


def regression_evidence():
    evidence={}
    for filename in ("g2a_regression_results.txt","g2b_regression_results.txt","g2b_case_labels_regression_results.txt",
                     "network_regression_results.txt","advanced_regression_results.txt"):
        path=OUTPUT/filename;content=path.read_text(encoding="utf-8-sig",errors="replace") if path.exists() else ""
        match=re.search(r"Ran (\d+) tests? in .*?\n\s*\n(OK|FAILED[^\n]*)",content)
        evidence[filename]={"status":"NOT_RECORDED_YET" if match is None else ("PASS" if match[2]=="OK" else "FAIL"),
            "test_count":None if match is None else int(match[1]),"SHA256":hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None}
    return evidence


def protected_hashes():
    files=[]
    for name in ("openpnm_project","configs","tests","scripts"):
        files.extend(p for p in (ROOT/name).rglob("*") if p.is_file() and p.suffix in (".py",".json",".ipynb") and "__pycache__" not in p.parts)
    files.extend(ROOT.glob("*.ipynb"))
    files.extend(p for p in (ROOT/OUTPUT_RELATIVE).rglob("*") if p.is_file() and OUTPUT not in p.parents)
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def write_report(experiment,output_dir=OUTPUT):
    v=experiment["verification"];results=experiment["results"];h0,h1,h4=(results[k] for k in ("H0_Flat","H1_NoInterface","H4_Thermal100"))
    a=h4["arrays"];gdl=a["pore_gdl"];rib=a["pore_under_rib"][gdl]
    delta=h4["arrays"]["GDL_temperature_difference_vs_flat_K"]
    outside=np.average(delta[~rib],weights=h0["arrays"]["pore_volume_m3"][~rib])
    q=h4["summary"]["heat_input_W"];contact=h4["contact_audit"]
    lines=["# G2c — Standalone thermal transport and verification","",
        f"Repository: `{ROOT}`. Status: **{v['status']}**. Primary grooved case: **H4_Thermal100**; primary interface formulation: **{DIAGONAL}**.","",
        "## Scope, architecture and fixed properties","",
        "The G2a build_transport_pair creates one seeded 320 × 1200 × 320 µm GDL (1920 pores, 5216 throats); its augmented copy adds 60 groove volumes and four zero-storage mouth nodes "
        "(1984 pores, 5422 throats). Original GDL sizes are generated once and copied, not resampled between cases. "
        "The original anisotropic GDL conductances are copied array-exactly in every case, including refinement. "
        "Only G2a-prepared native OpenPNM FourierConduction algorithms solve the cell systems; no new heat solver/global transport matrix is implemented.","",
        "Configured inputs: "+str(h4["metadata"]["operating_point"])+". Thermal settings: "+str(h4["metadata"]["settings"])+". "
        f"Projected source area {h4['summary']['CL_area_m2']:.10g} m²; actual input {q:.10g} W on 240 original bottom GDL pores. "
        f"Property evaluation T={h4['summary']['property_evaluation_temperature_K']} K; BPP reservoir T={h4['summary']['rib_temperature_K']} K. "
        "All gas conductivities are evaluated once via the existing G2a refresh/OpenPNM Air model and held fixed. There is no temperature-dependent conductivity iteration.","",
        "G2c does not execute FickianDiffusion, IP, Drainage, StokesFlow, nucleation, Eq.16/17, latent heat, oxygen, liquid occupancy or coupled iterations. "
        "No G1.3 liquid map or G2b vapor field is used as a source or blockage. Gas accessibility remains an explicitly assumed but inactive adapter input. "
        "Production regression tests deliberately run separately outside the thermal-only guard.","",
        "## Governing equation, conductances and native APIs","",
        "For non-Dirichlet pore i: Q_i − sum_j G_ij(T_i−T_j) − sum_alpha G_alpha,i(T_i−T_alpha) = 0. "
        "Native quantity: pore.temperature; conductance: throat.thermal_conductance. Native set_rate_BC supplies the prescribed positive bottom heat Q_i=j*eta*A_CL/N_bottom. "
        "set_value_BC fixes full-rib pores at T_rib. Existing steps.heat_transfer._add_linear_reservoir registers OpenPNM source_terms.linear with A1=−G and A2=G*T_rib; "
        "set_source activates partial-contact, roof and sidewall terms at their own pores. No reservoir is imposed on a mouth or channel GDL pore.","",
        "GDL: unchanged production _effective_lattice_thermal_conductance, G=k_axis*A_control_face/L_axis, with configured k_parallel and k_z. "
        "New rectangular gas paths: G=A/(L_i/k_i+L_j/k_j), reusing G2a series_conductance and real access lengths. Axial area is w*h and mouths retain their finite terminal half-segment lengths. "
        "Groove gas k comes from OpenPNM Air, not effective carbon-GDL k.","",
        "Partial flat contact: G_flat=k_z*A_flat/(z_face−z_pore). This is intrinsic GDL half-cell conduction to the remaining contact, not an added GDL/BPP contact resistance. "
        "Full-contact nodes retain the production pore-centred Dirichlet convention. Partially covered nodes receive no Dirichlet BC; their temperature is not multiplied by a coverage fraction.","",
        "G_roof=k_g*beta*V/(h/2)^2 and G_side=k_g*(1−beta)*V/(w/2)^2. Allocated gas volumes are disjoint; effective wall areas are bounded by distinct physical roof/sidewall areas. "
        "Both walls are isothermal T_rib reservoirs. Finite BPP material conduction is not resolved; this is an assumed lumped model, not an exact 2D shape factor or convection coefficient.","",
        "Signed throat heat: q(i→j)=G_ij*(T_i−T_j), oriented by region labels when reporting interfaces/mouths. Native Fourier rate equals internal outward conductive heat. "
        "At a cold full-rib Dirichlet reservoir, raw rate is negative; positive external removal is −raw rate, verified with the hot/cold isolated-chain tests. "
        "No absolute value, source correction or outlet rescaling is used to force the G2c balance.","",
        "Global: Q_CL − Q_full_rib − Q_partial_flat − Q_roof − Q_sidewalls = 0. GDL→groove is INTERNAL exchange and is not an extra global sink. "
        "Per groove: Q_GDL→groove − Q_roof − Q_sidewalls − Q_mouths,net = 0; adiabatic leaf mouths have zero flux within roundoff. "
        "Local residual: source − internal throat outflow − linear-reservoir removal − Dirichlet reaction removal, with the last term only on Dirichlet pores.","",
        f"Unchanged energy tolerances: rtol={TOL.energy_balance_relative:g}, atol={TOL.energy_balance_absolute_w:g} W; "
        "acceptance max(atol,rtol*|input|). Normalized residual uses max(|input|,energy_balance_absolute_w), so zero-source cases use an explicit absolute criterion. "
        f"Temperature comparisons use rtol={TOL.regression_relative:g} and numerical atol={TOL.result_comparison_absolute:g} K on the actual temperature-rise scale. "
        "Absolute-T reproduction is checked as well; a 350 K denominator is never used to hide small rise differences. Zero-source uniformity additionally reports raw absolute deviations.","",
        "## Boundary and contact audit","",
        f"Flat: 240 source pores, 96 rib Dirichlet pores, no wall/partial reservoirs. Grooved: 240 sources, 48 full-rib Dirichlet pores, 48 finite partial-flat contacts, "
        "60 groove temperature unknowns, 60 roof and 60 combined-sidewall contributions, four adiabatic mouths. Top ordinary channels and lateral boundaries are adiabatic. "
        f"Rib area={contact['rib_area_m2']:.10g} m²; groove footprint={contact['groove_projected_area_m2']:.10g} m²; remaining flat contact={contact['remaining_flat_area_m2']:.10g} m². "
        f"Area residual={contact['area_residual_m2']:.5g} m². Classification, source conflicts and source/area duplication checks pass.","",
        "H1_NoInterface does NOT reproduce H0_Flat: the missing solid contact remains missing when thermal interface area is zero. "
        "The exact-zero interface does not become a leakage path or restore full-rib Dirichlet pores. Roof/sidewall reservoirs stay active to anchor isolated groove components. "
        "The negative control checks zero GDL–groove heat exchange and correct remaining contacts, not equality to the flat temperature field.","",
        "## Production flat-rib reproduction","",
        f"Status **{v['production_reference']['status']}**; full 1920-pore maximum temperature difference "
        f"{v['production_reference']['temperature_comparison']['max_absolute_temperature_difference_K']:.6g} K. "
        "Shared solve_heat_transfer is explicitly openpnm_fourier / paper_rib_dirichlet with pore_heat_source_w=None. "
        "Absolute T, ΔT=T−T_rib, source/rib masks, boundary values/rates, signed heat removal and all 5216 thermal conductances are checked. "
        f"Production energy residual {v['production_reference']['production_energy_residual_W']:.6g} W; no latent heat is supplied.","",
        "## Primary cases — temperature and heat budgets","",
        "| Case | f_T | Max GDL T [K] | Mean under-rib T [K] | Mean CL T [K] | Full rib [W] | Partial flat [W] | Roof [W] | Sidewalls [W] | Residual [W] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,r in results.items():
        s=r["summary"];lines.append(f"| {name} | {'N/A' if s['thermal_interface_area_fraction'] is None else s['thermal_interface_area_fraction']} | {s['GDL_temperature_max_K']:.10f} | "
            f"{s['under_rib_temperature_volume_mean_K']:.10f} | {s['CL_temperature_volume_mean_K']:.10f} | {s['full_rib_removal_W']:.10g} | {s['partial_flat_removal_W']:.10g} | "
            f"{s['roof_removal_W']:.10g} | {s['sidewalls_removal_W']:.10g} | {s['energy_residual_W']:.5g} |")
    lines += ["","## Individual grooves — H4_Thermal100","",
        "| Groove | GDL influx [W] | Roof [W] | Sidewalls [W] | Left mouth [W] | Right mouth [W] | Residual [W] |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for b in h4["groove_budgets"]:
        lines.append(f"| {b['groove_id']+1} | {b['GDL_to_groove_W']:.10g} | {b['roof_W']:.10g} | {b['sidewalls_W']:.10g} | {b['left_mouth_outward_W']:.5g} | {b['right_mouth_outward_W']:.5g} | {b['energy_residual_W']:.5g} |")
    lines += ["","## Access-formulation and model-assumption sensitivity","",
        "The primary ACCESS_DIAGONAL_G2A model is unchanged: tensor-directional GDL conductivity and centre-to-overlap-centroid access. "
        "The separate face-normal case changes ONLY the thermal interface conductance to A_T/(d_z/k_z+L_groove/k_g). It retains G2a's actual groove-side access distance, "
        "all non-interface conductances, contact geometry, wall reservoirs, sources and BCs. It is diagnostic and does not replace G2a based on a cooling preference.","",
        "| Quantity | Diagonal | Face-normal | Signed relative difference (T normalized to rise) |","|---|---:|---:|---:|"]
    for row in compare_access_models(experiment):lines.append(f"| {row['quantity']} | {row['diagonal']:.10g} | {row['face_normal']:.10g} | {row['relative_difference']:.8g} |")
    lines += ["","The thermal f_T sweep uses 0,0.25,0.5,1 independently of inactive vapor accessibility. Only interface thermal area/conductance changes. "
        "Opening loss, wall paths, GDL arrays and BCs do not change. Effects are reported as solved, without enforcing a trend. "
        "The wall-partition sweep uses beta=0.20,1/3,0.50 with f_T=1; allocated volumes sum to the actual segment volume and effective areas do not exceed physical wall areas.","",
        "| beta (ASSUMED) | Roof [W] | Sidewalls [W] | GDL→groove [W] | Mean CL T [K] |","|---|---:|---:|---:|---:|"]
    for beta,r in sorted(experiment["partitions"].items()):
        s=r["summary"];lines.append(f"| {beta:.8g} | {s['roof_removal_W']:.10g} | {s['sidewalls_removal_W']:.10g} | {s['GDL_to_groove_W']:.10g} | {s['CL_temperature_volume_mean_K']:.10f} |")
    lines += ["","## Analytical, numerical and segmentation checks","",
        f"Single-unknown partial reservoir: {v['partial_reservoir_analytical_check']}. "
        "The actual existing _add_linear_reservoir and _add_constant_heat_source register native linear source models, solved by FourierConduction; no independent scalar solver is used.","",
        "Isolated groove chains include both finite terminal half segments and no GDL/wall reservoirs. Artificial hot/cold terminal Dirichlet BCs are confined to this analytical test: G_chain=k_g*w*h/L and Q=G_chain*ΔT. "
        "15/30/60 results: "+str(v["isolated_chain_checks"])+".","",
        "Zero-source equilibrium (both geometries): "+str(v["zero_source_equilibrium"])+". "
        "Unmodified coefficient/solver settings retain tiny large-offset cancellation errors; no field/flux is overwritten to make zero exact.","",
        "Twice-input linearity: "+str(v["source_linearity"])+". "
        "This is a controlled numerical check of T(2Q)−T_rib=2[T(Q)−T_rib], not a new physical operating point. Repeatability: "+str(v["repeatability"])+".","",
        f"Actual 15/30/60-segment thermal solutions: **{v['refinement']['status']}**, provisional 30→60 target 5%. "
        f"Maximum original-GDL paired difference {v['refinement']['original_GDL_max_absolute_difference_K']:.6g} K. "
        "Integrated differences and axial profile errors are recorded in g2c_verification.json. Groove profiles are interpolated only for diagnostic comparison on common axial coordinates; "
        "errors are normalized by the actual groove temperature rise, not 350 K. Each refinement retains the same original GDL and geometry; no pore-size resampling occurs.","",
        f"Maximum non-Dirichlet local energy residual across all controlled cases: {max(r['summary']['local_residual_max_absolute_W'] for r in experiment['all_results']):.6g} W. "
        "CSV contains source and reservoir terms; Dirichlet reaction heat is included rather than incorrectly testing Dirichlet pores as source-free interior nodes.","",
        "## Physical interpretation and limitations","",
        f"Effect A — lost solid contact: H1−H0 mean CL rise = {h1['summary']['CL_temperature_volume_mean_K']-h0['summary']['CL_temperature_volume_mean_K']:.10g} K. "
        f"Effect B — alternate groove path: H4−H1 mean CL change = {h4['summary']['CL_temperature_volume_mean_K']-h1['summary']['CL_temperature_volume_mean_K']:.10g} K. "
        f"H4 groove→wall removal is {h4['summary']['GDL_to_groove_W']:.10g} W ({100*h4['summary']['GDL_to_groove_W']/q:.6g}% of total heat). "
        f"Net H4−H0 mean CL change = {h4['summary']['CL_temperature_volume_mean_K']-h0['summary']['CL_temperature_volume_mean_K']:.10g} K.","",
        f"Effect C — anisotropic redistribution: H4−H0 volume-weighted mean temperature difference outside the rib is {outside:.10g} K. "
        "Differences extend beyond groove footprints through the unchanged in-plane/through-plane GDL paths. "
        "The groove does not need to cool the GDL; under these assumptions the small gas-mediated compensation does not recover the lost solid contact. "
        "No temperature change is interpreted as a condensation reduction; that requires a separately reviewed G2d coupled analysis.","",
        "Thermal interface areas, diagonal/normal access and wall allocations are uncalibrated approximations. Isothermal BPP reservoirs omit finite plate conduction; machining/roof material feasibility is unverified. "
        "Numerical convergence does not establish a physically calibrated wall model or quantitative prediction capability. The test uses an effective GDL thermal lattice, not an interpenetrating solid dual network.","",
        "## Tests, changed files, outputs and readiness","",
        "Created: openpnm_project/diagnostics/bpp_microgroove_g2c.py; openpnm_project/plotting/bpp_microgroove_g2c.py; tests/test_bpp_microgroove_g2c.py. "
        "Modified: dedicated structured_bpp_microgroove_workflow.ipynb (appended disabled G2c section) and tests/test_bpp_microgroove_g2a.py "
        "(replace stale exact-13-cell count with an exact fingerprint of all original 13 cells plus permission for appended sections; no physics assertions weakened). "
        "The G2a adapter, G2b implementation, G1.3, production modules/main config and main notebook are unchanged.","",
        "Existing regression logs: "+str(v.get("regression_evidence",{}))+". "
        "G2a test-generated artifacts were redirected only to G2c/regression_artifacts/g2a to preserve old reports. Original baselines were not updated. "
        "G2c T01–T22 and plotting/notebook tests are in tests/test_bpp_microgroove_g2c.py; see g2c_test_results.txt.","",
        "All output is under outputs/structured_main/manual_reference_case/micro_groove/g2c_thermal_transport/. "
        "Five primary NPZs and separate sensitivity/refinement/control NPZs include raw temperatures, conductances, oriented fluxes, sources, BCs, reservoir conductances/removals, local residuals, geometry/labels, units and provenance. "
        "CSVs contain primary metrics, global/groove budgets, boundary heat rates, local residuals, axial profiles, interface/wall/access and refinement comparisons. "
        "JSONs contain verification, contact audit, assumptions, production reproduction and file integrity.","",
        "Figures: "+", ".join(v.get("figures",[]))+".","",
        "Readiness: "+str({k:val for k,val in v.items() if k.startswith(("G2B_","G2C_","G2D_"))})+".","",
        "CLI: python -m openpnm_project.diagnostics.bpp_microgroove_g2c --run-once. Imports and a CLI call without --run-once do not start simulations. "
        "Dedicated notebook switch RUN_G2C_THERMAL=False remains the saved default.","",
        "Stop after G2c. No G2d heat–vapor coupling, phase change, IP/liquid development or operating-point iteration has been implemented."]
    (Path(output_dir)/"g2c_implementation_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def run_g2c(*,make_plots=True):
    OUTPUT.mkdir(parents=True,exist_ok=True);before=protected_hashes();counts={};experiment=None;error=None
    try:
        with thermal_only(counts):
            experiment=run_experiment();v=experiment["verification"];v["solver_call_counts"]=counts
            v["G2C_FORBIDDEN_PHYSICS_ISOLATION_PASS"]=not any(n for k,n in counts.items() if k!="FourierConduction.run")
            v["regression_evidence"]=regression_evidence()
            if not all(r["status"]=="PASS" for r in v["regression_evidence"].values()):
                v["G2C_THERMAL_SOLVE_VALIDATED"]=False
                if v["status"]=="PASS":v["status"]="REGRESSION_PENDING_OR_FAILED"
            export_results(experiment)
            if make_plots:
                from ..plotting.bpp_microgroove_g2c import plot_g2c
                old_count=counts["FourierConduction.run"]
                v["figures"]=[p.name for p in plot_g2c(experiment,OUTPUT)]
                if counts["FourierConduction.run"]!=old_count:raise AssertionError("Plotting invoked a thermal solver")
            write_report(experiment)
    except BaseException as exc:error=exc
    finally:
        after=protected_hashes();changed=[key for key in set(before)|set(after) if before.get(key)!=after.get(key)]
        if experiment is None:experiment={"verification":{"status":"FAIL"}}
        v=experiment["verification"];forbidden=any(n for k,n in counts.items() if k!="FourierConduction.run")
        integrity={"status":"PASS" if not changed and not forbidden else "FAIL","source_SHA256_before":before,"source_SHA256_after":after,
            "changed_protected_files":changed,"forbidden_physics_executed":forbidden,"solver_call_counts":counts}
        if changed or forbidden:error=error or AssertionError("G2c isolation/integrity check failed")
        if error is not None:v.update(status="FAIL",G2C_THERMAL_SOLVE_VALIDATED=False,error_type=type(error).__name__,error=str(error))
        v["G2C_FORBIDDEN_PHYSICS_ISOLATION_PASS"]=not forbidden;v["solver_call_counts"]=counts
        _json(OUTPUT/"g2c_task_integrity.json",integrity);_json(OUTPUT/"g2c_verification.json",v)
    if error is not None:raise error
    return experiment


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run-once",action="store_true")
    parser.add_argument("--no-plots",action="store_true");args=parser.parse_args()
    if args.run_once:
        result=run_g2c(make_plots=not args.no_plots);print(result["verification"]["status"],OUTPUT)
        if result["verification"]["status"]!="PASS":raise SystemExit(1)
    else:print("G2c inactive. Supply --run-once for standalone thermal validation.")
