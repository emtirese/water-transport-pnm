"""Dry one-way Fourier -> local vapor properties -> native Fickian transport.

Thermal and vapor evaluation cases are separate G2a clones of one realization.
No vapor-to-heat feedback, new solver, phase change, liquid state or iteration.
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

from . import bpp_microgroove_g2b as vapor_stage
from . import bpp_microgroove_g2c as heat_stage
from .bpp_microgroove_g2b_case_labels import load_saved_g2b_case
from ..geometry.bpp_microgrooves import ROOT, OUTPUT_RELATIVE, add_bpp_microgrooves
from ..geometry.bpp_microgroove_transport_properties import (
    build_transport_pair, assumed_test_parameters, assemble_case, prepare_algorithms,
    refresh_transport_properties, validate_algorithm, VAPOR, THERMAL, SHARED_GAS_PROPERTIES,
)
from ..steps.vapor_diffusion import (
    solve_vapor_diffusion, log_variable_to_stagnant_mole_fraction,
    stagnant_mole_fraction_to_h2o_mole_fraction, h2o_mole_fraction_to_concentration,
)
from ..steps.heat_transfer import solve_heat_transfer
from ..steps.relative_humidity import compute_relative_humidity
from ..steps.reduced_saturation_pressure import ensure_reduced_antoine_saturation_pressure, SATURATION_PRESSURE_MODEL, SATURATION_PRESSURE_PROPERTY
from ..constants import GAS_CONSTANT_J_PER_MOL_K as R
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL

OUTPUT=ROOT/OUTPUT_RELATIVE/"g2d_coupled_dry_transport"
G2C=ROOT/OUTPUT_RELATIVE/"g2c_thermal_transport"
CASES=(("C0_Flat",None,"V0_Flat"),("C1_BlockedGas",0.,"V1_Blocked"),("C2_Open25",.25,"V2_Open25"),
       ("C3_Open50",.5,"V3_Open50"),("C4_Open100",1.,"V4_Open100"))
_json=heat_stage._json
_csv=heat_stage._csv


@contextmanager
def dry_only(counts,trace=None):
    def reject(name):
        def fail(*args,**kwargs):
            counts[name]+=1
            raise RuntimeError("Forbidden physics in G2d dry one-way transport: "+name)
        return fail
    native_heat=op.algorithms.FourierConduction.run;native_vapor=op.algorithms.FickianDiffusion.run
    def count_heat(alg,*args,**kwargs):
        counts["FourierConduction.run"]+=1
        if trace is not None:trace.append({"algorithm":"FourierConduction","Np":alg.network.Np})
        return native_heat(alg,*args,**kwargs)
    def count_vapor(alg,*args,**kwargs):
        if alg.settings["quantity"]!=vapor_stage.QUANTITY:
            counts["oxygen_or_other_species_solve"]+=1
            raise RuntimeError("Only stagnant-film H2O FickianDiffusion is permitted in G2d")
        counts["FickianDiffusion.run"]+=1
        if trace is not None:trace.append({"algorithm":"FickianDiffusion","Np":alg.network.Np})
        return native_vapor(alg,*args,**kwargs)
    with ExitStack() as stack:
        counts.update({"FourierConduction.run":0,"FickianDiffusion.run":0,"oxygen_or_other_species_solve":0})
        for cls in (op.algorithms.InvasionPercolation,op.algorithms.StokesFlow,op.algorithms.Drainage):
            key=cls.__name__+".run";counts[key]=0;stack.enter_context(patch.object(cls,"run",reject(key)))
        for module,attribute in (("reduced_nucleation","detect_reduced_nucleation"),("reduced_nucleation","finalize_reduced_nucleation"),
                ("reduced_nucleation","_compute_eq16_nucleation_rates"),("interfacial_phase_change","apply_interfacial_phase_change"),
                ("reduced_latent_heat","reduced_latent_heat_source"),("global_pseudotime","run_global_pseudotime")):
            target=importlib.import_module("openpnm_project.steps."+module)
            if hasattr(target,attribute):
                key=module+"."+attribute;counts[key]=0;stack.enter_context(patch.object(target,attribute,reject(key)))
        stack.enter_context(patch.object(op.algorithms.FourierConduction,"run",count_heat))
        stack.enter_context(patch.object(op.algorithms.FickianDiffusion,"run",count_vapor))
        yield


def prerequisites():
    evidence=heat_stage.prerequisites()
    path=G2C/"g2c_verification.json";v=json.loads(path.read_text(encoding="utf-8"))
    if v["status"]!="PASS" or not v["G2C_THERMAL_SOLVE_VALIDATED"]:
        raise ValueError("G2d requires completed G2c thermal validation")
    evidence.update(G2c_status=v["status"],G2c_verification_SHA256=hashlib.sha256(path.read_bytes()).hexdigest(),
        earlier_15_30_60_refinement={"G2b":"PASS","G2c":v["refinement"]["status"]})
    return evidence


def prepared_case(setup,*,gas=.5,thermal=1.,beta=1/3,bundle=None):
    p=assumed_test_parameters()
    p.update(gas_open_fraction=gas,allow_closed_gas_interface=gas==0,
        gas_open_assumption=f"G2d ASSUMED effective gas-accessible interface fraction {gas:g}; not measured porosity",
        thermal_interface_area_fraction=thermal,allow_closed_thermal_interface=thermal==0,
        thermal_interface_assumption=f"G2d ASSUMED thermal exchange fraction {thermal:g}, independent of gas accessibility",
        wall_roof_volume_fraction=beta,wall_assumption=f"G2d ASSUMED disjoint roof/sidewall gas-volume partition beta={beta:g}")
    return prepare_algorithms(assemble_case(setup["pair"]["grooved"] if bundle is None else bundle,setup["reference"],p))


def _array_hashes(data):
    return {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in data.items()}


def thermal_owner_fields(case):
    """Actual thermal phase coefficients/linear-source data and algorithm BCs."""
    fields={"phase__"+k:np.asarray(v).copy() for k,v in case["thermal"].items()}
    fields.update({"algorithm__"+k:np.asarray(v).copy() for k,v in case["thermal_algorithm"].items()})
    fields.update({"reservoir__"+k:v.copy() for k,v in case["reservoir_conductances"].items()})
    return fields


def freeze_thermal(case,result):
    frozen={**result,"arrays":{k:v.copy() for k,v in result["arrays"].items()},"metadata":deepcopy(result["metadata"]),
        "frozen_owner_fields":thermal_owner_fields(case)}
    frozen["owner_SHA256"]=_array_hashes(frozen["frozen_owner_fields"])
    for data in (frozen["arrays"],frozen["frozen_owner_fields"]):
        for value in data.values():value.setflags(write=False)
    return frozen


def _weighted(a,values,mask):
    return heat_stage._weighted(values,a["pore_volume_m3"],mask)


def summarize_vapor(case,name):
    pn,air,fd=case["network"],case["air"],case["vapor_algorithm"]
    T=np.asarray(air["pore.temperature"],float).copy();P=air["pore.pressure"].copy()
    raw=np.asarray(fd[vapor_stage.QUANTITY],float).copy();admissible=vapor_stage.raw_admissibility(raw)
    x=stagnant_mole_fraction_to_h2o_mole_fraction(log_variable_to_stagnant_mole_fraction(raw))
    c=h2o_mole_fraction_to_concentration(x,temperature_k=T,pressure_pa=P)
    case["model_route"]={"active_mode":"reduced_aghighi_2017"}
    rh_bundle=compute_relative_humidity(case["reference"]["config"],case,case["reference"]["boundary_conditions"],
        {"pore_water_vapor_concentration_mol_per_m3":c},{"pore_temperature_k":T})
    psat=rh_bundle["pore_water_saturation_pressure_pa"].copy();partial=x*P
    rh=partial/psat;rh_concentration=rh_bundle["pore_relative_humidity"].copy()
    # Rounding of the existing gas constants in the two production helpers
    # gives a ~2e-11 RH difference. Preserve both helpers unchanged, check it
    # with existing tolerances, and use the explicit pressure-form R(x,T)
    # required by the exact counterfactual decomposition.
    rh_equal=bool(np.allclose(rh,rh_concentration,rtol=TOL.regression_relative,atol=TOL.result_comparison_absolute))
    g=air[VAPOR].copy();conns=pn.conns.copy();flux=g*(raw[conns[:,1]]-raw[conns[:,0]])
    out=np.zeros(pn.Np);np.add.at(out,conns[:,0],flux);np.add.at(out,conns[:,1],-flux)
    rate=np.asarray(fd.rate(pores=np.arange(pn.Np),mode="single"),float).reshape(-1)
    if not np.allclose(rate,-out,rtol=vapor_stage.FIELD_RTOL,atol=vapor_stage.RATE_ATOL):
        raise AssertionError("G2d raw Fickian rate sign differs from validated G2b convention")
    value=np.isfinite(fd["pore.bc.value"]);source=np.where(np.isfinite(fd["pore.bc.rate"]),-fd["pore.bc.rate"],0.)
    reaction=np.where(value,rate,0.);local=source-out-reaction
    gdl=pn["pore.gdl"].copy();groove=heat_stage._mask(pn,"pore.microgroove");mouth=heat_stage._mask(pn,"pore.channel_mouth")
    channel=np.zeros(pn.Np,bool);channel[case["meta"]["top_channel"]]=True
    bottom=np.zeros(pn.Np,bool);bottom[case["meta"]["bottom_face"]]=True
    top=np.zeros(pn.Np,bool);top[case["meta"]["top_face"]]=True
    y=pn.coords[:,1];geom=case["meta"]["geometry"];y0=geom["channel_left_width_m"];y1=y0+geom["rib_width_m"]
    rib=gdl&(y>y0)&(y<y1);gid=np.asarray(pn.get("pore.groove_id",np.full(pn.Np,-1)),int)
    left=heat_stage._mask(pn,"pore.groove_mouth_left");right=heat_stage._mask(pn,"pore.groove_mouth_right")
    generation=float(source.sum());conventional=float(rate[channel].sum());mouth_rate=float(rate[mouth].sum())
    residual=generation-conventional-mouth_rate;limit=max(vapor_stage.RATE_ATOL,abs(generation)*vapor_stage.BALANCE_RTOL)
    tids,interface_flux=vapor_stage.oriented_flux(conns,flux,pn["throat.gdl_groove_interface"],gdl,groove)
    inflow=np.zeros(pn.Np)
    for t,q in zip(tids,interface_flux):
        ends=conns[t];inflow[ends[groove[ends]][0]]+=q
    budgets=[]
    for k in sorted(np.unique(gid[groove])):
        mask=groove&(gid==k);gain=float(inflow[mask].sum());l=float(rate[left&(gid==k)].sum());r=float(rate[right&(gid==k)].sum())
        budgets.append({"case":name,"groove_id":int(k),"GDL_influx_mol_per_s":gain,"left_outward_mol_per_s":l,"right_outward_mol_per_s":r,
            "net_mouth_outward_mol_per_s":l+r,"residual_mol_per_s":gain-l-r,"within_tolerance":abs(gain-l-r)<=limit})
    wall_rh=np.full(pn.Np,np.nan);wall_psat=np.full(pn.Np,np.nan);wall_T=np.full(pn.Np,np.nan)
    if groove.any():
        # Separate thermodynamic-only phase on the SAME network: do not
        # overwrite the local-temperature Water property used for gas RH.
        wall_case={"network":pn};twall=float(case["reference"]["thermal_settings"]["rib_plate_temperature_k"])
        wall_state=ensure_reduced_antoine_saturation_pressure(wall_case,temperature_k=np.full(pn.Np,twall))
        wall_psat[groove]=wall_state[groove];wall_rh[groove]=partial[groove]/wall_state[groove];wall_T[groove]=twall
    arrays={"coords":pn.coords.copy(),"conns":conns,"pore_volume_m3":pn["pore.volume"].copy(),"pore_gdl":gdl,"pore_groove":groove,
        "pore_channel_mouth":mouth,"pore_channel_GDL":channel,"pore_bottom_source":bottom,"pore_under_rib":rib,"pore_top":top,"groove_id":gid,
        "pore_diameter_m":pn["pore.diameter"].copy(),"throat_diameter_m":pn["throat.diameter"].copy(),
        "X_B":raw,"h2o_mole_fraction":x,"h2o_concentration_mol_per_m3":c,"water_partial_pressure_pa":partial,
        "water_saturation_pressure_pa":psat,"h2o_saturation_concentration_mol_per_m3":rh_bundle["pore_water_vapor_saturation_concentration_mol_per_m3"].copy(),
        "relative_humidity":rh,"relative_humidity_concentration_form":rh_concentration,"vapor_temperature_K":T,"pressure_Pa":P,"vapor_conductance_mol_per_s":g,
        "pore_h2o_diffusivity_m2_per_s":air["pore.h2o_vapor_diffusivity"].copy(),"throat_h2o_diffusivity_m2_per_s":air["throat.h2o_vapor_diffusivity"].copy(),
        "pore_stagnant_film_coefficient_mol_per_m_s":air["pore.stagnant_film_transport_coefficient"].copy(),
        "throat_stagnant_film_coefficient_mol_per_m_s":air["throat.stagnant_film_transport_coefficient"].copy(),
        "signed_throat_vapor_0_to_1_mol_per_s":flux,"pore_vapor_internal_outward_mol_per_s":out,
        "pore_vapor_raw_OpenPNM_rate_mol_per_s":rate,"pore_water_generation_mol_per_s":source,
        "pore_vapor_reservoir_outward_mol_per_s":reaction,"pore_vapor_residual_mol_per_s":local,
        "pore_vapor_value_BC_XB":fd["pore.bc.value"].copy(),"pore_vapor_rate_BC_mol_per_s":fd["pore.bc.rate"].copy(),
        "groove_roof_reference_RH":wall_rh,"groove_sidewall_reference_RH":wall_rh.copy(),
        "wall_reference_saturation_pressure_Pa":wall_psat,"wall_reference_temperature_K":wall_T,
        "local_GDL_to_groove_vapor_mol_per_s":inflow}
    arrays.update({key.replace("throat.","throat_"):pn[key].copy() for key in vapor_stage.CATEGORIES.values()})
    volume=arrays["pore_volume_m3"]
    summary={"case":name,"Np":pn.Np,"Nt":pn.Nt,"gas_open_fraction":float(case["parameters"]["gas_open_fraction"]) if groove.any() else None,
        "GDL_T_min_K":float(T[gdl].min()),"GDL_T_max_K":float(T[gdl].max()),"GDL_T_volume_mean_K":_weighted(arrays,T,gdl),
        "GDL_xH2O_volume_mean":_weighted(arrays,x,gdl),"GDL_xH2O_max":float(x[gdl].max()),
        "GDL_RH_volume_mean":_weighted(arrays,rh,gdl),"GDL_RH_max":float(rh[gdl].max()),
        "under_rib_RH_volume_mean":_weighted(arrays,rh,rib),"under_rib_top_RH_volume_mean":_weighted(arrays,rh,rib&top),
        "under_rib_CL_RH_volume_mean":_weighted(arrays,rh,rib&bottom),"CL_RH_volume_mean":_weighted(arrays,rh,bottom),
        "GDL_supersaturated_volume_fraction":float(volume[gdl&(rh>1)].sum()/volume[gdl].sum()),
        "under_rib_supersaturated_volume_fraction":float(volume[rib&(rh>1)].sum()/volume[rib].sum()),
        "GDL_supersaturated_pore_count":int(np.count_nonzero(gdl&(rh>1))),"GDL_max_supersaturation":float(max(rh[gdl].max()-1,0.)),
        "groove_gas_RH_max":float(rh[groove].max()) if groove.any() else None,
        "groove_gas_RH_volume_mean":_weighted(arrays,rh,groove),"groove_wall_reference_RH_max":float(wall_rh[groove].max()) if groove.any() else None,
        "wall_supersaturated_segment_count":int(np.count_nonzero(groove&(wall_rh>1))),
        "generation_mol_per_s":generation,"conventional_outlet_mol_per_s":conventional,"groove_outlet_mol_per_s":mouth_rate,
        "GDL_to_groove_mol_per_s":float(interface_flux.sum()),"groove_removal_fraction":mouth_rate/generation,"conventional_removal_fraction":conventional/generation,
        "mass_residual_mol_per_s":residual,"mass_residual_normalized":abs(residual)/max(abs(generation),vapor_stage.NORMALIZATION_FLOOR),
        "mass_tolerance_mol_per_s":limit,"vapor_local_residual_max_mol_per_s":float(abs(local[~value]).max()),
        "RH_forms_max_absolute_difference":float(abs(rh-rh_concentration).max())}
    expected_total= P/(R*T)*air["pore.h2o_vapor_diffusivity"]
    checks={"global_mass_balance":abs(residual)<=limit,"groove_mass_balance":all(b["within_tolerance"] for b in budgets),
        "local_mass_balance":float(abs(local).max())<=limit,"raw_admissibility":True,"RH_forms_agree":rh_equal,
        "porewise_Antoine":bool(np.array_equal(psat,case["water"][SATURATION_PRESSURE_PROPERTY])),
        "property_temperature_exact":bool(np.array_equal(T,case["temperature_input_k"])),
        "positive_properties":bool(np.all(np.isfinite(g)) and np.all(g>=0) and np.all(np.isfinite(expected_total)) and np.all(expected_total>0)),
        "cD_relation":bool(np.allclose(expected_total,air["pore.stagnant_film_transport_coefficient"],rtol=TOL.regression_relative,atol=TOL.regression_absolute)),
        "source_240_original_pores":bool(bottom.sum()==len(case["meta"]["bottom_face"]) and np.array_equal(np.flatnonzero(np.isfinite(fd["pore.bc.rate"])),np.flatnonzero(bottom)) and not np.any(source[~bottom])),
        "channel_reservoir_unchanged":bool(np.all(fd["pore.bc.value"][value]==case["channel_log_xb"]) and np.array_equal(value,channel|mouth)),
        "no_internal_groove_Dirichlet":not np.any(value&groove)}
    summary["status"]="PASS" if all(checks.values()) else "FAIL"
    if summary["status"]!="PASS":raise AssertionError("Nonisothermal vapor check failed: "+str(checks))
    profiles=[]
    for k in sorted(np.unique(gid[groove])):
        ids=np.flatnonzero((groove|mouth)&(gid==k));ids=ids[np.argsort(y[ids])]
        for i in ids:
            profiles.append({"case":name,"groove_id":int(k),"record":"node","pore_id":int(i),"y_m":float(y[i]),"temperature_K":float(T[i]),
                "h2o_mole_fraction":float(x[i]),"gas_RH":float(rh[i]),"roof_reference_RH":float(wall_rh[i]) if groove[i] else None,
                "sidewall_reference_RH":float(wall_rh[i]) if groove[i] else None,"local_GDL_influx_mol_per_s":float(inflow[i]),"is_mouth":bool(mouth[i])})
        selected=(pn["throat.groove_axial"]|pn["throat.groove_channel_mouth"]) & np.any((gid[conns]==k)&groove[conns],axis=1)
        for t in np.flatnonzero(selected):
            i,j=conns[t];profiles.append({"case":name,"groove_id":int(k),"record":"connection","throat_id":int(t),"y_m":float((y[i]+y[j])/2),
                "axial_vapor_plus_y_mol_per_s":float(flux[t] if y[j]>y[i] else -flux[t])})
    models={prop:air.models[prop+"@all"]["model"].__module__+"."+air.models[prop+"@all"]["model"].__name__ for prop in SHARED_GAS_PROPERTIES}
    return {"name":name,"summary":summary,"arrays":arrays,"checks":checks,"admissibility":admissible,"groove_budgets":budgets,"profiles":profiles,
        "metadata":{"parameters":deepcopy(case["parameters"]),"rib_y_bounds_m":[y0,y1],"grooves":deepcopy(case["microgrooves"].get("grooves",[])),
            "operating_point":deepcopy(case["reference"]["config"]["operating_point"]),"property_models":models,"GDL_conductance_model":"paper_eq2_eq3",
            "saturation_pressure_model":SATURATION_PRESSURE_MODEL,"saturation_pressure_property":SATURATION_PRESSURE_PROPERTY,
            "solver_settings":vars(fd.settings).copy(),"OpenPNM_version":op.__version__,"wet_physics_active":False,
            "wall_RH_assumption":"Solved groove-volume partial pressure is used as approximate wall-adjacent partial pressure; no wall boundary layer or condensation rate",
            "wall_field_validity":"Only pore_groove; NaN elsewhere is not a physical wall state"}}


def solve_vapor_case(case,name,temperature):
    T=np.asarray(temperature,float)
    if T.shape!=(case["network"].Np,) or not np.isfinite(T).all() or np.any(T<=0):
        raise ValueError("G2d vapor input requires one positive finite Fourier temperature per pore")
    original_BC=case["vapor_algorithm"]["pore.bc.value"].copy()
    refresh_transport_properties(case,T)
    validate_algorithm(case["vapor_algorithm"],case["air"])
    g=case["air"][VAPOR].copy();case["vapor_algorithm"].run()
    if not np.array_equal(g,case["air"][VAPOR]):raise AssertionError("Native solve changed refreshed vapor conductance")
    if not np.array_equal(original_BC,case["vapor_algorithm"]["pore.bc.value"],equal_nan=True):raise AssertionError("Local T changed prescribed reservoir composition")
    return summarize_vapor(case,name)


def solve_coupled_case(setup,name,*,gas=.5,thermal=1.,beta=1/3,bundle=None,access_model=heat_stage.DIAGONAL):
    heat_case=prepared_case(setup,gas=gas,thermal=thermal,beta=beta,bundle=bundle)
    thermal_result=freeze_thermal(heat_case,heat_stage.solve_prepared(heat_case,name,access_model=access_model))
    vapor_case=prepared_case(setup,gas=gas,thermal=thermal,beta=beta,bundle=bundle)
    if not np.array_equal(heat_case["network"].coords,vapor_case["network"].coords) or not np.array_equal(heat_case["network"].conns,vapor_case["network"].conns):
        raise AssertionError("Thermal/vapor evaluation cases have different pore indexing")
    vapor=solve_vapor_case(vapor_case,name,thermal_result["arrays"]["temperature_K"])
    unchanged=thermal_result["owner_SHA256"]==_array_hashes(thermal_owner_fields(heat_case))
    recomputed=heat_stage.summarize_solution(heat_case,name,access_model=access_model)
    balance_unchanged=recomputed["summary"]==thermal_result["summary"]
    if not unchanged or not balance_unchanged:raise AssertionError("Vapor refresh corrupted the solved thermal problem")
    arrays={**vapor["arrays"],"fourier_temperature_K":thermal_result["arrays"]["temperature_K"],
        "fourier_temperature_rise_K":thermal_result["arrays"]["temperature_rise_K"],
        "frozen_thermal_conductance_W_per_K":thermal_result["arrays"]["thermal_conductance_W_per_K"]}
    arrays.update({"frozen_thermal__"+k:v for k,v in thermal_result["arrays"].items()})
    arrays.update({"frozen_thermal_owner__"+k:v for k,v in thermal_result["frozen_owner_fields"].items()})
    summary={**vapor["summary"],"thermal_interface_fraction":None if not vapor["arrays"]["pore_groove"].any() else thermal,
        "wall_roof_fraction":None if not vapor["arrays"]["pore_groove"].any() else beta,"thermal_access_model":access_model,
        **{k:thermal_result["summary"][k] for k in ("heat_input_W","full_rib_removal_W","partial_flat_removal_W","roof_removal_W","sidewalls_removal_W",
            "GDL_to_groove_W","energy_residual_W","energy_residual_normalized","energy_tolerance_W","local_residual_max_absolute_W","CL_temperature_volume_mean_K")}}
    return {"name":name,"thermal":thermal_result,"vapor":vapor,"arrays":arrays,"summary":summary,
        "checks":{**vapor["checks"],**{"thermal_"+k:v for k,v in thermal_result["checks"].items()},"frozen_thermal_owner_unchanged":unchanged,"frozen_energy_balance_unchanged":balance_unchanged},
        "metadata":{"coupling":"one-way dry thermal-to-vapor only","thermal_snapshot":"Independent G2a case; all source coefficients, BCs, solved T and thermal arrays frozen before separate vapor refresh",
            "vapor":vapor["metadata"],"thermal":thermal_result["metadata"]}}


def _compare_fields(actual,expected,mapping,*,rate_pairs=()):
    comparisons={}
    for key,oldkey in mapping:
        a,b=actual[key],expected[oldkey]
        ok=bool(a.shape==b.shape and np.allclose(a,b,rtol=TOL.regression_relative,atol=TOL.regression_absolute,equal_nan=True))
        comparisons[key]={"max_absolute_difference":float(np.nanmax(np.abs(a-b))),"within_tolerance":ok}
    for key,a,b in rate_pairs:
        comparisons[key]={"absolute_difference":float(abs(a-b)),"within_tolerance":bool(np.isclose(a,b,rtol=TOL.regression_relative,atol=vapor_stage.RATE_ATOL))}
    return {"status":"PASS" if all(c["within_tolerance"] for c in comparisons.values()) else "FAIL","comparisons":comparisons}


def load_thermal_reference(name):
    with np.load(G2C/(name+"_thermal_solution.npz"),allow_pickle=False) as archive:
        metadata=json.loads(str(archive["metadata_json"]))
        result={"arrays":{k:archive[k].copy() for k in archive.files if k!="metadata_json"},"summary":metadata["summary"]}
    with (G2C/"g2c_groove_energy_balance.csv").open(encoding="utf-8",newline="") as stream:
        result["groove_budgets"]=[row for row in csv.DictReader(stream) if row["case"]==name]
    return result


def compare_thermal_reference(result,saved):
    a=result["thermal"];tref=a["summary"]["rib_temperature_K"]
    fields=("temperature_K","thermal_conductance_W_per_K","pore_heat_input_W","pore_value_BC_K","pore_rate_BC_W",
        "g2a_roof_conductance_W_per_K","g2a_sidewalls_conductance_W_per_K","g2a_partial_flat_conductance_W_per_K",
        "g2a_roof_removal_W","g2a_sidewalls_removal_W","pore_Dirichlet_removal_W","g2a_partial_flat_removal_W",
        "signed_throat_heat_0_to_1_W","pore_internal_heat_outflow_W","pore_residual_W")
    ok={k:bool(np.array_equal(a["arrays"][k],saved["arrays"][k],equal_nan=True)) for k in fields}
    rise=heat_stage.rise_comparison(a["arrays"]["temperature_K"],saved["arrays"]["temperature_K"],tref)
    budgets={}
    for current in a["groove_budgets"]:
        previous=next((row for row in saved["groove_budgets"] if int(row["groove_id"])==current["groove_id"]),None)
        budgets[str(current["groove_id"])]=previous is not None and all(
            current[k]==float(previous[k]) for k in current if k.endswith(("_W","_K")))
    budget_match=len(a["groove_budgets"])==len(saved["groove_budgets"]) and all(budgets.values())
    return {"status":"PASS" if all(ok.values()) and rise["within_tolerance"] and budget_match else "FAIL","array_identity":ok,"rise_comparison":rise,
        "individual_groove_budget_array_exact":budgets,"individual_groove_budgets_match":budget_match,
        "energy_residual_difference_W":a["summary"]["energy_residual_W"]-saved["summary"]["energy_residual_W"]}


def production_reference(setup,flat):
    ref=setup["reference"];case=ref["case"];case["model_route"]={"active_mode":"reduced_aghighi_2017"}
    heat=solve_heat_transfer(ref["config"],case,ref["boundary_conditions"],pore_heat_source_w=None)
    case["latest_fourier_temperature_field_k"]=heat["pore_temperature_k"].copy()
    vapor=solve_vapor_diffusion(ref["config"],case,ref["boundary_conditions"],interface_pores=[],wet_pore_mask=np.zeros(case["network"].Np,bool),
        phase_change_molar_source_mol_per_s=np.zeros(case["network"].Np))
    vapor_stage.raw_admissibility(vapor[vapor_stage.QUANTITY])
    rh=compute_relative_humidity(ref["config"],case,ref["boundary_conditions"],vapor,heat)
    expected={"temperature":heat["pore_temperature_k"],"XB":vapor[vapor_stage.QUANTITY],"x":vapor["pore.h2o_vapor_mole_fraction"],
        "c":vapor["pore_water_vapor_concentration_mol_per_m3"],"rh":rh["pore_relative_humidity"]}
    comparison=_compare_fields(flat["arrays"],expected,(("fourier_temperature_K","temperature"),("X_B","XB"),("h2o_mole_fraction","x"),
        ("h2o_concentration_mol_per_m3","c"),("relative_humidity","rh")),rate_pairs=(("outlet_mol_per_s",flat["summary"]["conventional_outlet_mol_per_s"],vapor["vapor_outlet_rate_mol_per_s"]),))
    comparison.update(phase_change_mode=vapor["phase_change_mode"],interface_count=len(vapor["interface_pores"]),
        method="Existing solve_heat_transfer -> latest_fourier_temperature_field_k -> solve_vapor_diffusion -> compute_relative_humidity; empty wet state")
    if vapor["phase_change_mode"]!="disabled" or len(vapor["interface_pores"]):comparison["status"]="FAIL"
    return comparison


def rh_decomposition(flat,grooved,iso_flat,iso_grooved):
    f,g=flat["arrays"],grooved["arrays"];gm=g["pore_gdl"]
    if not np.array_equal(f["coords"],g["coords"][gm]) or not np.array_equal(f["pressure_Pa"],g["pressure_Pa"][gm]):
        raise ValueError("Paired RH decomposition requires identical original GDL coordinates and prescribed pressure")
    cross=g["h2o_mole_fraction"][gm]*f["pressure_Pa"]/f["water_saturation_pressure_pa"]
    total=g["relative_humidity"][gm]-f["relative_humidity"]
    composition=cross-f["relative_humidity"];temperature=g["relative_humidity"][gm]-cross
    iso_delta=iso_grooved["arrays"]["relative_humidity"][gm]-iso_flat["arrays"]["relative_humidity"]
    residual=total-composition-temperature
    return {"RH_cross_xG_TF":cross,"delta_RH_total":total,"delta_RH_composition_associated":composition,
        "delta_RH_temperature_associated":temperature,"decomposition_residual":residual,
        "delta_RH_paired_isothermal":iso_delta,"delta_RH_increment_nonisothermal":total-iso_delta,
        "max_absolute_residual":float(abs(residual).max()),"pass":bool(np.allclose(total,composition+temperature,rtol=TOL.regression_relative,atol=TOL.result_comparison_absolute))}


def refinement_comparison(primary,fine):
    rows=[]
    values={k:(primary["summary"][k],fine["summary"][k]) for k in ("groove_outlet_mol_per_s","under_rib_RH_volume_mean","GDL_RH_max","GDL_T_max_K")}
    for a,b in zip(primary["vapor"]["groove_budgets"],fine["vapor"]["groove_budgets"]):
        for key in ("left_outward_mol_per_s","right_outward_mol_per_s","net_mouth_outward_mol_per_s"):
            values[f"groove_{a['groove_id']+1}_{key}"]=(a[key],b[key])
    tref=primary["thermal"]["summary"]["rib_temperature_K"]
    for key,(v30,v60) in values.items():
        scale=max(abs(v30-tref),abs(v60-tref)) if key.endswith("_K") else max(abs(v30),abs(v60))
        near="mol_per_s" in key and scale<=vapor_stage.RATE_ATOL
        relative=None if near else abs(v60-v30)/max(scale,TOL.positive_denominator)
        rows.append({"quantity":key,"value_30":v30,"value_60":v60,"relative_difference":relative,
            "within_tolerance":abs(v60-v30)<=vapor_stage.RATE_ATOL if near else relative<=.05})
    profiles=[]
    for gid in (0,1):
        pa=sorted((p for p in primary["vapor"]["profiles"] if p["record"]=="node" and p["groove_id"]==gid),key=lambda p:p["y_m"])
        pb=sorted((p for p in fine["vapor"]["profiles"] if p["record"]=="node" and p["groove_id"]==gid),key=lambda p:p["y_m"])
        for key in ("temperature_K","h2o_mole_fraction","gas_RH"):
            va=np.array([p[key] for p in pa]);vb=np.array([p[key] for p in pb]);delta=va-np.interp([p["y_m"] for p in pa],[p["y_m"] for p in pb],vb)
            scale=max(abs(va-tref).max(),abs(vb-tref).max()) if key.endswith("_K") else max(abs(va).max(),abs(vb).max())
            profiles.append({"groove_id":gid,"quantity":key,"max_absolute_difference":float(abs(delta).max()),
                "relative_max_difference":float(abs(delta).max()/max(scale,TOL.positive_denominator)),"normalization":"temperature rise" if key.endswith("_K") else "field magnitude"})
    return {"status":"PASS" if all(r["within_tolerance"] for r in rows) and all(p["relative_max_difference"]<=.05 for p in profiles) else "FAIL",
        "relative_target":.05,"comparisons":rows,"profiles":profiles,"method":"Actual 30/60 solves; axial interpolation only for diagnostic comparison at common physical coordinates"}


def run_experiment():
    evidence=prerequisites();setup=build_transport_pair(assumed_test_parameters());results={}
    saved_iso={name:load_saved_g2b_case(legacy) for name,_,legacy in CASES}
    for name,fraction,_ in CASES:
        results[name]=solve_coupled_case(setup,name,gas=.5 if fraction is None else fraction,
            bundle=setup["pair"]["flat"] if fraction is None else None)
    flat,primary=results["C0_Flat"],results["C3_Open50"]
    thermal_references={"C0_Flat":compare_thermal_reference(flat,load_thermal_reference("H0_Flat")),
                        "C3_Open50":compare_thermal_reference(primary,load_thermal_reference("H4_Thermal100"))}
    isothermal={};iso_references={}
    for name,gas,bundle in (("C0_Flat",.5,setup["pair"]["flat"]),("C1_BlockedGas",0.,None),("C3_Open50",.5,None)):
        case=prepared_case(setup,gas=gas,bundle=bundle)
        result=solve_vapor_case(case,"Isothermal_"+name,np.full(case["network"].Np,setup["reference"]["config"]["fluid"]["temperature_k"]))
        isothermal[name]=result;old=saved_iso[name]
        iso_references[name]=_compare_fields(result["arrays"],old["arrays"],tuple((k,k) for k in ("X_B","h2o_mole_fraction","h2o_concentration_mol_per_m3","relative_humidity","vapor_conductance_mol_per_s")),
            rate_pairs=(("conventional_outlet",result["summary"]["conventional_outlet_mol_per_s"],old["summary"]["conventional_channel_outward_mol_per_s"]),
                        ("groove_outlet",result["summary"]["groove_outlet_mol_per_s"],old["summary"]["groove_mouth_net_outward_mol_per_s"])))
    blocked_case=prepared_case(setup,gas=0.)
    common_T=np.full(blocked_case["network"].Np,setup["reference"]["config"]["fluid"]["temperature_k"])
    common_T[:len(flat["arrays"]["fourier_temperature_K"])]=flat["arrays"]["fourier_temperature_K"]
    common=solve_vapor_case(blocked_case,"CommonTemperature_BlockedGas",common_T)
    cm=common["arrays"]["pore_gdl"]
    common_check={"XB_max_absolute_difference":float(abs(common["arrays"]["X_B"][cm]-flat["arrays"]["X_B"]).max()),
        "XB_matches_flat":bool(np.allclose(common["arrays"]["X_B"][cm],flat["arrays"]["X_B"],rtol=TOL.regression_relative,atol=TOL.regression_absolute)),
        "GDL_vapor_conductance_array_exact":bool(np.array_equal(common["arrays"]["vapor_conductance_mol_per_s"][common["arrays"]["throat_gdl"]],flat["arrays"]["vapor_conductance_mol_per_s"]))}
    sensitivities={"C3_NoThermalInterface":solve_coupled_case(setup,"C3_NoThermalInterface",thermal=0.),
        "C3_WallBeta050":solve_coupled_case(setup,"C3_WallBeta050",beta=.5),
        "C3_FaceNormal":solve_coupled_case(setup,"C3_FaceNormal",access_model=heat_stage.NORMAL)}
    settings={**setup["pair"]["flat"]["g1_settings"],"enabled":True,"target_segment_length_m":setup["pair"]["flat"]["meta"]["geometry"]["rib_width_m"]/60}
    bundle60=add_bpp_microgrooves(setup["pair"]["flat"],settings)
    fine=solve_coupled_case(setup,"C3_Segments60",bundle=bundle60)
    repeated=solve_coupled_case(setup,"C3_Repeat")
    production=production_reference(setup,flat)
    decomposition=rh_decomposition(flat,primary,saved_iso["C0_Flat"],saved_iso["C3_Open50"])
    # Independent equivalent property-only case proves production model refresh,
    # without adding a solver or refreshing the frozen thermal owner.
    check_case=prepared_case(setup);refresh_transport_properties(check_case,primary["arrays"]["fourier_temperature_K"])
    property_check={"vapor_conductance_array_exact":bool(np.array_equal(check_case["air"][VAPOR],primary["arrays"]["vapor_conductance_mol_per_s"])),
        "local_diffusivity_array_exact":bool(np.array_equal(check_case["air"]["pore.h2o_vapor_diffusivity"],primary["arrays"]["pore_h2o_diffusivity_m2_per_s"]))}
    all_coupled=[*results.values(),*sensitivities.values(),fine,repeated]
    geometry={r["name"]:{k:bool(np.array_equal(r["arrays"][k][r["arrays"]["throat_gdl"]] if k in ("conns","throat_diameter_m") else r["arrays"][k][r["arrays"]["pore_gdl"]],flat["arrays"][k],equal_nan=True))
        for k in ("coords","pore_volume_m3","pore_diameter_m","throat_diameter_m","conns")} for r in all_coupled}
    prior_geometry={name:bool(np.array_equal(r["arrays"]["coords"][r["arrays"]["pore_gdl"]],saved_iso[name]["arrays"]["coords"][saved_iso[name]["arrays"]["pore_gdl"]])) for name,r in results.items()}
    thermal_identity={name:all(np.array_equal(r["thermal"]["arrays"][k],primary["thermal"]["arrays"][k],equal_nan=True) for k in (
        "temperature_K","thermal_conductance_W_per_K","pore_heat_input_W","pore_value_BC_K","pore_rate_BC_W","g2a_roof_conductance_W_per_K","g2a_sidewalls_conductance_W_per_K","g2a_partial_flat_conductance_W_per_K"))
        for name,r in results.items() if name!="C0_Flat"}
    blocked=results["C1_BlockedGas"]["arrays"];im=blocked["throat_gdl_groove_interface"]
    blocked_checks={"interface_conductance_exact_zero":bool(np.all(blocked["vapor_conductance_mol_per_s"][im]==0)),
        "interface_flux_exact_zero":bool(np.all(blocked["signed_throat_vapor_0_to_1_mol_per_s"][im]==0)),
        "net_mouth_flux_near_zero":abs(results["C1_BlockedGas"]["summary"]["groove_outlet_mol_per_s"])<=vapor_stage.RATE_ATOL}
    repeat={k:bool(np.array_equal(primary["arrays"][k],repeated["arrays"][k],equal_nan=True)) for k in (
        "fourier_temperature_K","X_B","relative_humidity","signed_throat_vapor_0_to_1_mol_per_s","frozen_thermal_conductance_W_per_K")}
    refinement=refinement_comparison(primary,fine)
    flags={"G2D_PREREQUISITES_PASS":True,"G2D_GDL_GEOMETRY_IDENTITY_PASS":all(all(x.values()) for x in geometry.values()) and all(prior_geometry.values()),
        "G2D_THERMAL_REFERENCE_MATCH":all(v["status"]=="PASS" for v in thermal_references.values()) and all(thermal_identity.values()),
        "G2D_VAPOR_ISOTHERMAL_REFERENCE_MATCH":all(v["status"]=="PASS" for v in iso_references.values()),
        "G2D_FLAT_PRODUCTION_REFERENCE_MATCH":production["status"]=="PASS",
        "G2D_TEMPERATURE_PROPERTY_SYNC_PASS":all(r["checks"]["property_temperature_exact"] and r["checks"]["frozen_thermal_owner_unchanged"] for r in all_coupled) and all(property_check.values()),
        "G2D_POREWISE_ANTOINE_PASS":all(r["checks"]["porewise_Antoine"] and r["checks"]["RH_forms_agree"] for r in all_coupled),
        "G2D_MASS_BALANCE_PASS":all(r["checks"]["global_mass_balance"] for r in all_coupled),
        "G2D_ENERGY_BALANCE_PASS":all(r["checks"]["thermal_global_energy_balance"] and r["checks"]["frozen_energy_balance_unchanged"] for r in all_coupled),
        "G2D_INDIVIDUAL_GROOVE_BALANCES_PASS":all(r["checks"]["groove_mass_balance"] and r["checks"]["thermal_groove_energy_balance"] for r in all_coupled),
        "G2D_LOCAL_RESIDUALS_PASS":all(r["checks"]["local_mass_balance"] and r["checks"]["thermal_local_energy_balance"] for r in all_coupled),
        "G2D_RAW_VAPOR_ADMISSIBILITY_PASS":all(r["checks"]["raw_admissibility"] for r in all_coupled),"G2D_RH_DECOMPOSITION_PASS":decomposition["pass"],
        "G2D_ACCESSIBILITY_SENSITIVITY_COMPLETED":all(thermal_identity.values()) and all(blocked_checks.values()) and all(common_check[k] for k in ("XB_matches_flat","GDL_vapor_conductance_array_exact")),
        "G2D_SEGMENTATION_VALIDATED":refinement["status"]=="PASS"}
    passed=all(flags.values()) and all(repeat.values())
    verification={"status":"PASS" if passed else "FAIL",**flags,"G2D_NONISOTHERMAL_DRY_VALIDATED":passed,"G2D_COUPLED_SOLVE_VALIDATED":passed,
        **{key:False for key in ("G2D_FULLY_COUPLED_MULTIPHASE_VALIDATED","G2D_CONDENSATION_VALIDATED","G2D_LIQUID_DRAINAGE_VALIDATED",
            "G2D_GROOVE_WALL_CONDENSATION_MODEL_VALIDATED","G2D_INTERFACE_PHYSICALLY_CALIBRATED","G2D_BPP_MATERIAL_FEASIBILITY_VERIFIED","G2D_QUANTITATIVE_PREDICTION_READY")},
        "coupled_flag_meaning":"Compatibility flag means dry one-way thermal-to-vapor only, not bidirectional/multiphase coupling",
        "prerequisites":evidence,"thermal_reference_reproduction":thermal_references,"isothermal_reference_reproduction":iso_references,
        "flat_production_reference":production,"property_reproduction":property_check,"GDL_geometry_identity":geometry,"prior_G2b_geometry_identity":prior_geometry,
        "grooved_thermal_identity":thermal_identity,"blocked_gas_control":blocked_checks,"common_temperature_blocked_control":common_check,
        "RH_decomposition_max_absolute_residual":decomposition["max_absolute_residual"],"refinement":refinement,"repeatability":repeat,
        "case_checks":{r["name"]:r["checks"] for r in all_coupled},"tolerances":{"mass_relative":vapor_stage.BALANCE_RTOL,"mass_absolute_mol_per_s":vapor_stage.RATE_ATOL,
            "energy_relative":TOL.energy_balance_relative,"energy_absolute_W":TOL.energy_balance_absolute_w,"field_relative":TOL.regression_relative,"field_absolute":TOL.regression_absolute,"refinement_relative":.05},
        "OpenPNM_version":op.__version__}
    return {"results":results,"isothermal":isothermal,"saved_isothermal":saved_iso,"common_temperature_control":common,"sensitivities":sensitivities,
        "fine":fine,"repeated":repeated,"all_coupled":all_coupled,"decomposition":decomposition,"verification":verification}


def isothermal_comparison_rows(experiment):
    rows=[]
    for name,result in experiment["results"].items():
        old=experiment["saved_isothermal"][name];s=result["summary"];b=old["summary"];a=result["arrays"];om=old["arrays"]["pore_gdl"];m=a["pore_gdl"]
        row={"case":name,"isothermal_source_file":old["source_result_file"],"isothermal_groove_fraction":b["groove_removal_fraction"],
            "nonisothermal_groove_fraction":s["groove_removal_fraction"],"groove_fraction_difference_percentage_points":100*(s["groove_removal_fraction"]-b["groove_removal_fraction"]),
            "groove_fraction_relative_difference_percent":100*(s["groove_removal_fraction"]-b["groove_removal_fraction"])/b["groove_removal_fraction"] if abs(b["groove_removal_fraction"])>vapor_stage.BALANCE_RTOL else None,
            "isothermal_under_rib_mean_RH":b["under_rib_RH_volume_mean"],"nonisothermal_under_rib_mean_RH":s["under_rib_RH_volume_mean"],
            "isothermal_max_RH":b["GDL_RH_max"],"nonisothermal_max_RH":s["GDL_RH_max"],
            "isothermal_supersaturated_GDL_fraction":b["GDL_supersaturated_pore_volume_fraction"],"nonisothermal_supersaturated_GDL_fraction":s["GDL_supersaturated_volume_fraction"],
            "isothermal_conventional_outlet_mol_per_s":b["conventional_channel_outward_mol_per_s"],"nonisothermal_conventional_outlet_mol_per_s":s["conventional_outlet_mol_per_s"],
            "isothermal_groove_outlet_mol_per_s":b["groove_mouth_net_outward_mol_per_s"],"nonisothermal_groove_outlet_mol_per_s":s["groove_outlet_mol_per_s"]}
        for key in ("h2o_mole_fraction","h2o_concentration_mol_per_m3","water_saturation_pressure_pa","relative_humidity"):
            delta=a[key][m]-old["arrays"][key][om]
            row[key+"_GDL_volume_mean_change"]=float(np.average(delta,weights=a["pore_volume_m3"][m]))
            row[key+"_GDL_max_absolute_change"]=float(abs(delta).max())
        rows.append(row)
    return rows


def scientific_summary(experiment):
    f=experiment["results"]["C0_Flat"];g=experiment["results"]["C3_Open50"];decomp=experiment["decomposition"]
    a=f["arrays"];rib=a["pore_under_rib"];vol=a["pore_volume_m3"];gm=g["arrays"]["pore_gdl"]
    mean=lambda values:float(np.average(values[rib],weights=vol[rib]))
    parts={key:mean(decomp[key]) for key in ("delta_RH_total","delta_RH_composition_associated","delta_RH_temperature_associated", "delta_RH_paired_isothermal","delta_RH_increment_nonisothermal")}
    locations={}
    for name,r in experiment["results"].items():
        p=r["arrays"];ids=np.flatnonzero(p["pore_gdl"]);i=int(ids[np.argmax(p["relative_humidity"][ids])])
        locations[name]={"pore_id":i,"coords_m":p["coords"][i].tolist(),"RH":float(p["relative_humidity"][i]),
            "under_rib":bool(p["pore_under_rib"][i]),"at_bottom_water_source":bool(p["pore_bottom_source"][i])}
    flat_psat=a["water_saturation_pressure_pa"];grooved_psat=g["arrays"]["water_saturation_pressure_pa"][gm]
    ref_psat=experiment["saved_isothermal"]["C0_Flat"]["arrays"]["water_saturation_pressure_pa"]
    return {"under_rib_RH_decomposition_volume_means":parts,"max_RH_locations":locations,
        "primary_isothermal_comparison":next(r for r in isothermal_comparison_rows(experiment) if r["case"]=="C3_Open50"),
        "flat_CL_temperature_rise_K":f["summary"]["CL_temperature_volume_mean_K"]-f["thermal"]["summary"]["rib_temperature_K"],
        "extra_grooved_CL_temperature_rise_K":g["summary"]["CL_temperature_volume_mean_K"]-f["summary"]["CL_temperature_volume_mean_K"],
        "flat_max_psat_increase_from_isothermal_percent":float(np.max(flat_psat/ref_psat-1)*100),
        "extra_grooved_max_psat_increase_percent":float(np.max(grooved_psat/flat_psat-1)*100),
        "primary_wall_minus_gas_RH_max":float(np.nanmax(g["arrays"]["groove_roof_reference_RH"]-g["arrays"]["relative_humidity"])),
        "primary_wall_supersaturated_locations_m":g["arrays"]["coords"][g["arrays"]["pore_groove"]&(g["arrays"]["groove_roof_reference_RH"]>1)].tolist()}


def _field_unit(key,value):
    short=key.split("__")[-1]
    if key.startswith("frozen_thermal_owner__reservoir__"):return "W/K"
    if short in ("coords","pore.coords") or short.endswith("_m"):return "m"
    if short=="conns" or short=="throat.conns" or short=="groove_id":return "index"
    if np.asarray(value).dtype.kind=="b":return "boolean mask"
    if short.endswith("_m3"):return "m^3"
    if short.endswith("_m2"):return "m^2"
    if short.endswith("m2_per_s"):return "m^2/s"
    if short.endswith("mol_per_m_s"):return "mol/(m s)"
    if short.endswith("mol_per_m3"):return "mol/m^3"
    if short.endswith("mol_per_s"):return "mol/s"
    if short.endswith("_Pa") or short.endswith("_pa") or short=="pore.pressure":return "Pa"
    if short.endswith("W_per_m_K"):return "W/(m K)"
    if short.endswith("W_per_K") or short=="throat.thermal_conductance" or short.endswith(("_a1",".S1")):return "W/K"
    if short.endswith("_W") or short.endswith(("_a2",".S2",".rate")) or short=="pore.bc.rate":return "W"
    if short.endswith("_K") or short in ("pore.temperature","pore.bc.value","pore.initial_guess"):return "K"
    if short=="vapor_conductance_prepared_inactive":return "mol/s (unused G2a preparation metadata)"
    if short in ("X_B","pore_vapor_value_BC_XB"):return "dimensionless ln(x_B)"
    if "RH" in short or "humidity" in short or "mole_fraction" in short:return "dimensionless"
    raise ValueError("Missing explicit export unit for G2d field "+key)


def export_results(experiment,output_dir=OUTPUT):
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    local=[];boundaries=[];walls=[];profiles=[];joint=[]
    for r in experiment["all_coupled"]:
        a=r["arrays"];t=r["thermal"]["arrays"]
        metadata={"name":r["name"],"summary":r["summary"],"checks":r["checks"],"units":{k:_field_unit(k,v) for k,v in a.items()},**r["metadata"]}
        np.savez_compressed(folder/(r["name"]+"_coupled_dry_solution.npz"),**a,metadata_json=np.array(json.dumps(vapor_stage._jsonable(metadata),allow_nan=False)))
        for i in range(len(a["coords"])):
            row={"case":r["name"],"pore_id":i,"x_m":a["coords"][i,0],"y_m":a["coords"][i,1],"z_m":a["coords"][i,2],
                "GDL":a["pore_gdl"][i],"groove":a["pore_groove"][i],"channel_reservoir":a["pore_channel_GDL"][i],"mouth":a["pore_channel_mouth"][i],
                "water_source_mol_per_s":a["pore_water_generation_mol_per_s"][i],"vapor_internal_outward_mol_per_s":a["pore_vapor_internal_outward_mol_per_s"][i],
                "vapor_external_outward_mol_per_s":a["pore_vapor_reservoir_outward_mol_per_s"][i],"mass_residual_mol_per_s":a["pore_vapor_residual_mol_per_s"][i],
                "heat_source_W":t["pore_heat_input_W"][i],"heat_full_rib_removal_W":t["pore_Dirichlet_removal_W"][i],
                "heat_partial_flat_removal_W":t["g2a_partial_flat_removal_W"][i],"roof_heat_removal_W":t["g2a_roof_removal_W"][i],
                "sidewall_heat_removal_W":t["g2a_sidewalls_removal_W"][i],"energy_residual_W":t["pore_residual_W"][i],
                "temperature_K":a["fourier_temperature_K"][i],"RH":a["relative_humidity"][i],"supersaturated_dry_pore":bool(a["relative_humidity"][i]>1)}
            local.append(row)
            if a["pore_bottom_source"][i] or a["pore_channel_GDL"][i] or a["pore_channel_mouth"][i] or a["pore_groove"][i] or t["pore_full_rib_Dirichlet"][i] or t["pore_partial_flat_contact"][i]:boundaries.append(row)
            if a["pore_groove"][i]:
                wall_row=next(w for w in r["thermal"]["metadata"]["wall_rows"] if w["pore_id"]==i)
                walls.append({"case":r["name"],"pore_id":i,"groove_id":a["groove_id"][i],"y_m":a["coords"][i,1],"gas_temperature_K":a["fourier_temperature_K"][i],
                    "wall_temperature_K":a["wall_reference_temperature_K"][i],"gas_partial_pressure_Pa":a["water_partial_pressure_pa"][i],"gas_RH":a["relative_humidity"][i],
                    "roof_reference_RH":a["groove_roof_reference_RH"][i],"sidewall_reference_RH":a["groove_sidewall_reference_RH"][i],
                    "wall_RH_exceeds_one":bool(a["groove_roof_reference_RH"][i]>1),"roof_physical_area_m2":wall_row["roof_area_m2"],"sidewall_physical_area_m2":wall_row["sidewalls_area_m2"]})
        for m,h in zip(r["vapor"]["groove_budgets"],r["thermal"]["groove_budgets"]):
            joint.append({**m,**{"heat_"+k:v for k,v in h.items() if k not in ("case","groove_id")}})
        profiles.extend(r["vapor"]["profiles"])
    auxiliaries=[*experiment["isothermal"].values(),experiment["common_temperature_control"]]
    for r in auxiliaries:
        np.savez_compressed(folder/(r["name"]+"_vapor_diagnostic.npz"),**r["arrays"],metadata_json=np.array(json.dumps(vapor_stage._jsonable({
            "name":r["name"],"summary":r["summary"],"units":{k:_field_unit(k,v) for k,v in r["arrays"].items()},"meaning":"Isothermal/common-temperature diagnostic, not a coupled Fourier state",**r["metadata"]}),allow_nan=False)))
    _csv(folder/"g2d_case_summary.csv",[r["summary"] for r in experiment["results"].values()])
    mass_keys=("generation_mol_per_s","conventional_outlet_mol_per_s","groove_outlet_mol_per_s","GDL_to_groove_mol_per_s","mass_residual_mol_per_s","mass_residual_normalized","mass_tolerance_mol_per_s")
    heat_keys=("heat_input_W","full_rib_removal_W","partial_flat_removal_W","roof_removal_W","sidewalls_removal_W","GDL_to_groove_W","energy_residual_W","energy_residual_normalized","energy_tolerance_W")
    _csv(folder/"g2d_mass_balance.csv",[{"case":r["name"],**{k:r["summary"][k] for k in mass_keys}} for r in [*experiment["all_coupled"],*auxiliaries]])
    _csv(folder/"g2d_energy_balance.csv",[{"case":r["name"],**{k:r["summary"][k] for k in heat_keys}} for r in experiment["all_coupled"]])
    _csv(folder/"g2d_individual_groove_balances.csv",joint);_csv(folder/"g2d_boundary_fluxes.csv",boundaries);_csv(folder/"g2d_local_residuals.csv",local)
    _csv(folder/"g2d_wall_RH_diagnostic.csv",walls);_csv(folder/"g2d_groove_axial_profiles.csv",profiles)
    dec=experiment["decomposition"];a=experiment["results"]["C0_Flat"]["arrays"]
    _csv(folder/"g2d_RH_decomposition.csv",[{"pore_id":i,"x_m":xyz[0],"y_m":xyz[1],"z_m":xyz[2],"under_rib":a["pore_under_rib"][i],
        **{k:v[i] for k,v in dec.items() if isinstance(v,np.ndarray)}} for i,xyz in enumerate(a["coords"])])
    _csv(folder/"g2d_isothermal_vs_nonisothermal.csv",isothermal_comparison_rows(experiment))
    _csv(folder/"g2d_gas_open_sensitivity.csv",[r["summary"] for n,r in experiment["results"].items() if n!="C0_Flat"])
    _csv(folder/"g2d_thermal_sensitivity.csv",[experiment["results"]["C3_Open50"]["summary"],*[r["summary"] for r in experiment["sensitivities"].values()]])
    _csv(folder/"g2d_segmentation_convergence.csv",[{"segments_per_groove":n,**r["summary"]} for n,r in ((30,experiment["results"]["C3_Open50"]),(60,experiment["fine"]))])
    v=experiment["verification"]
    _json(folder/"g2d_reference_reproduction.json",{"thermal":v["thermal_reference_reproduction"],"isothermal_vapor":v["isothermal_reference_reproduction"],"dry_production":v["flat_production_reference"]})
    _json(folder/"g2d_assumptions.json",{"coupling":"Dry one-way T -> vapor properties -> vapor only; no return feedback or artificial alternating iteration",
        "thermal_ownership":"Independent thermal and vapor evaluation cases; frozen thermal arrays, source terms and BCs remain associated with the actual Fourier solve",
        "primary":"C3_Open50 = gas accessibility 0.50, thermal interface fraction 1, diagonal G2a access, roof volume fraction 1/3",
        "parameters_by_case":{r["name"]:r["vapor"]["metadata"]["parameters"] for r in experiment["all_coupled"]},
        "wall_RH":"Solved groove-gas partial pressure approximates wall-adjacent vapor pressure; both physical surfaces at prescribed T_rib; no boundary-layer/wall-film model",
        "RH":"Primary pressure form x*P/p_sat(T); existing concentration-form helper also checked, with existing gas-constant rounding retained unchanged",
        "decomposition":"Exact algebraic path via R(x_G,T_F); composition depends on solved T and is not a pure geometry effect. Increment vs G2b includes conductance and saturation-pressure responses.",
        "excluded":"Phase change, Eq16/17, liquid inventory, IP, latent heat, O2, gas flow, Soret, sensible enthalpy/Stefan-flow heat transport, finite BPP conduction",
        "physical_calibration":False,"quantitative_prediction_ready":False})
    _json(folder/"g2d_scientific_summary.json",scientific_summary(experiment))


def regression_evidence():
    evidence={}
    for filename in ("g2a_regression_results.txt","g2b_regression_results.txt","g2b_case_labels_regression_results.txt","g2c_regression_results.txt","network_regression_results.txt","advanced_regression_results.txt"):
        p=OUTPUT/filename;content=p.read_text(encoding="utf-8-sig",errors="replace") if p.exists() else ""
        match=re.search(r"Ran (\d+) tests? in .*?\n\s*\n(OK|FAILED[^\n]*)",content)
        evidence[filename]={"status":"NOT_RECORDED_YET" if match is None else ("PASS" if match[2]=="OK" else "FAIL"),
            "test_count":None if match is None else int(match[1]),"SHA256":hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None}
    return evidence


def protected_hashes():
    files=[]
    for folder in ("openpnm_project","configs","tests","scripts"):
        files.extend(p for p in (ROOT/folder).rglob("*") if p.is_file() and p.suffix in (".py",".json",".ipynb") and "__pycache__" not in p.parts)
    files.extend(ROOT.glob("*.ipynb"))
    files.extend(p for p in (ROOT/OUTPUT_RELATIVE).rglob("*") if p.is_file() and OUTPUT not in p.parents)
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def write_report(experiment,output_dir=OUTPUT):
    v=experiment["verification"];science=scientific_summary(experiment);r=experiment["results"];f,g=r["C0_Flat"],r["C3_Open50"]
    comparison=science["primary_isothermal_comparison"];decomp=science["under_rib_RH_decomposition_volume_means"]
    lines=["# G2d — Dry nonisothermal one-way heat–vapor transport","",
        f"Repository: `{ROOT}`. Status **{v['status']}**. Main baseline C0_Flat; primary grooved reference C3_Open50.","",
        "## Implementation and reused physics","",
        "The G2a paired builder generates one deterministic 320 × 1200 × 320 µm GDL (1920 pores, 5216 throats). All other cases clone this realization; groove segmentation alone changes for the 60-segment check. "
        "The reference groove adds 60 gas-volume nodes and four zero-storage mouths (1984 pores, 5422 throats). Dimensions, pore/throat sizes, source area and original material properties are unchanged.","",
        "Sequence: G2c.solve_prepared -> native OpenPNM FourierConduction -> freeze full thermal state -> separate equivalent G2a vapor-evaluation case -> "
        "G2a.refresh_transport_properties(T_Fourier) -> native FickianDiffusion -> authoritative vector Antoine/RH -> post-processing. "
        "The separate vapor case may refresh its own unused thermal metadata; it cannot replace the coefficients/source terms of the actual thermal owner. "
        "Thermal phase coefficients, source S1/S2/A1/A2/rates, reservoir conductances, algorithm BCs/masks and solved T are copied read-only and hashed. The original thermal owner and recomputed frozen-coefficient heat budget remain unchanged.","",
        "There is no vapor-to-thermal feedback, fixed-point loop or artificial alternating solve. No gas sensible enthalpy, Stefan-flow heat transport, latent heat, Soret, flow/pressure solver, O2, IP, occupancy, Eq.16/17 or wet physics is introduced. "
        "The energy balance is that of the implemented conductive model and imposed j*eta source, not a complete multiphase thermodynamic energy balance.","",
        "Thermal quantity/conductance: pore.temperature / throat.thermal_conductance. Original anisotropic GDL, intrinsic partial flat-contact k_z*A_flat/d_z, rectangular gas paths and isothermal BPP roof/sidewalls are exactly G2c. "
        "Thermal coefficients are evaluated at configured reference T once, then frozen. No channel thermal convection or material contact resistance is added. "
        "Flat: 240 bottom heat sources, 96 rib-temperature pores; grooved: 240 sources, 48 full-rib Dirichlet pores, 48 partial contacts, 60 gas unknowns, 60 roof and sidewall contributions, four adiabatic thermal mouths.","",
        "Vapor quantity/conductance: pore.stagnant_gas_log_mole_fraction / throat.stagnant_film_diffusive_conductance. X_B=ln(1−x_H2O). "
        "Local c_total=P/(R*T), explicit existing H2O/dry-cathode-gas FSG D(T,P), K_v=c_total*D. Original GDL uses existing paper_eq2_eq3; added paths use G2a geometric series resistance A/(L_i/K_i+L_j/K_j). "
        "No cylindrical/spherical pore model is applied to added rectangular groove nodes. Different solved temperatures can change GDL vapor conductances while geometry and equations remain identical.","",
        "Vapor BCs remain the original 240 bottom j/(2F) source pores, 144 channel-facing GDL composition Dirichlet pores and four groove-mouth composition reservoirs. "
        "Channel X_B is fixed from the prescribed reservoir T/P/RH via the existing operating-point conversion; local GDL/groove temperatures do not redefine the channel composition. Pressure remains prescribed. "
        "The mouth simultaneously has a vapor composition BC and an adiabatic thermal convention; no artificial gas-temperature BC is added.","",
        "RH=x_H2O*P/p_sat(T_Fourier), with vector OpenPNM Water pore.water_saturation_pressure / liquid_pure_antoine from the authoritative ensure_reduced_antoine_saturation_pressure helper (called by shared compute_relative_humidity). "
        "A Water phase is a property owner only: no liquid occupancy or transport is initialized. Concentration c_H2O and c_sat use existing helpers and their forms of RH are checked with existing tolerances. "
        "The existing gas-constant rounding causes only approximately 2e-11 RH differences between the two reporting forms; neither production helper nor tolerance was changed. The explicit pressure form is used for the exact R(x,T) decomposition.","",
        "Signed vapor q(i→j)=g*(X_B,j−X_B,i); native Fickian pore rate is minus internal outward H2O flux, and positive reservoir rate is vapor removal. "
        "Signed heat q(i→j)=G*(T_i−T_j); native Fourier pore rate is internal outward heat, with external Dirichlet removal = minus the raw sink-pore rate. "
        "Regions determine interface/mouth direction independently of endpoint numbering. Internal GDL→groove transfers are never extra external sinks; no absolute-value outlet replacement or source rescaling forces closure.","",
        "Global dry vapor: n_gen−n_conventional−n_mouths,net=0. Global conductive heat: Q_CL−Q_full−Q_partial−Q_roof−Q_side=0. "
        "Each groove independently balances its internal influx against its two vapor mouths, and its heat influx against its walls (thermal mouths adiabatic). Local residuals include bottom sources and external Dirichlet reactions. "
        "Existing G2b mass and G2c energy tolerances are used unchanged; absolute and normalized residuals are exported.","",
        "## Five main cases","",
        "| Case | Assumed gas fraction | Mean under-rib RH | Max GDL RH | Supersaturated GDL volume fraction | Groove removal [%] | Max GDL T [K] | Mass residual [mol/s] | Heat residual [W] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name,case in r.items():
        s=case["summary"];lines.append(f"| {name} | {'N/A' if s['gas_open_fraction'] is None else s['gas_open_fraction']} | {s['under_rib_RH_volume_mean']:.9g} | {s['GDL_RH_max']:.9g} | {s['GDL_supersaturated_volume_fraction']:.9g} | {s['groove_removal_fraction']*100:.8g} | {s['GDL_T_max_K']:.10f} | {s['mass_residual_mol_per_s']:.5g} | {s['energy_residual_W']:.5g} |")
    lines += ["","C1–C4 share f_T=1, diagonal G2a access, beta=1/3 and identical thermal data, verified array-exactly. "
        "C1_BlockedGas does not have to reproduce C0 under different temperature fields. Its interface conductance/flux are exactly zero, its isolated groove exchanges no net vapor with the GDL, and the additional identical-GDL-temperature control reproduces the flat vapor field/conductance.","",
        "## Cross-stage and production reproduction","",
        "G2c H0/H4 full thermal reproduction: "+str(v["thermal_reference_reproduction"])+".","",
        "Fresh isothermal vapor solves reproduce G2b V0/V1/V3 full X_B, x_H2O, concentration, RH, conductance and outlet rates: "+str(v["isothermal_reference_reproduction"])+". "
        "Other isothermal comparisons use compatible saved G2b V2/V4 fields with identical original geometry and operating inputs; these are reference comparisons, not coupled inputs.","",
        "Actual flat production dry reference: "+str(v["flat_production_reference"])+". "
        "Only existing solve_heat_transfer, latest_fourier_temperature_field_k, solve_vapor_diffusion and compute_relative_humidity are called. Wet/interface arrays are empty and phase-change sources zero; the full production wet pipeline is not called.","",
        "## Question A — vapor-removal advantage","",
        f"Primary G2b groove fraction={comparison['isothermal_groove_fraction']*100:.9g}%; G2d={comparison['nonisothermal_groove_fraction']*100:.9g}%. "
        f"Change={comparison['groove_fraction_difference_percentage_points']:.9g} percentage points ({comparison['groove_fraction_relative_difference_percent']:.9g}% relative). "
        "The diffusive vapor-removal pathway persists; temperature-dependent properties change its share only slightly for this reference. This is not a prediction of liquid drainage or fuel-cell performance.","",
        "## Question B — RH benefit and exact decomposition","",
        "R(x,T)=x*P/p_sat(T). RH_cross=R(x_G,T_F). ΔRH_x=RH_cross−R(x_F,T_F); ΔRH_T=R(x_G,T_G)−RH_cross; ΔRH_total=ΔRH_x+ΔRH_T. "
        f"Maximum per-pore algebraic residual={v['RH_decomposition_max_absolute_residual']:.6g}. All components/counterfactual values are exported for 1920 paired original GDL pores.","",
        "Volume-weighted under-rib decomposition: "+str(decomp)+". "
        "The RH reduction persists. The paired nonisothermal-minus-isothermal increment includes changes of both conductance and saturation pressure; it is not a pure temperature-only effect. "
        "Likewise ΔRH_x is composition-associated, not a purely geometric effect: x_G already depends on temperature-dependent transport.","",
        "## Question C — remaining supersaturation","",
        "Raw admissible gas compositions and unclipped RH are retained. Max-RH locations: "+str(science["max_RH_locations"])+". "
        "Total and under-rib supersaturated pore-volume fractions, CL/top means and locations are in the main CSV/NPZ/local exports. Synthetic gas volumes and zero-storage mouths are excluded from GDL statistics. "
        "RH>1 is a dry-model tendency, not an equilibrium two-phase state, condensation rate or a liquid-filled pore.","",
        "## Question D — thermal effect, without return feedback","",
        f"Flat mean CL rise above BPP={science['flat_CL_temperature_rise_K']:.9g} K; extra grooved mean CL rise={science['extra_grooved_CL_temperature_rise_K']:.9g} K. "
        f"Maximum flat local saturation-pressure rise from isothermal={science['flat_max_psat_increase_from_isothermal_percent']:.9g}%; "
        f"maximum extra paired grooved saturation-pressure increase={science['extra_grooved_max_psat_increase_percent']:.9g}%. "
        "The roughly 1 K GDL heating is distinct from the roughly 14.285 mK additional groove-related CL warming. Its contribution to the paired RH difference is quantified above. No vapor-to-heat feedback is present.","",
        "## Question E — groove-wall condensation tendency","",
        f"Primary groove-gas RH_max={g['summary']['groove_gas_RH_max']:.9g}; wall-reference RH_max={g['summary']['groove_wall_reference_RH_max']:.9g}; "
        f"segments with wall-reference RH>1={g['summary']['wall_supersaturated_segment_count']}. "
        f"Maximum wall-reference minus gas RH={science['primary_wall_minus_gas_RH_max']:.9g}. "
        "Roof and sidewalls are distinct surfaces but have the same prescribed T_rib, so their reference RH values agree at a segment. Separate thermal areas/removal remain recorded. "
        "The solved gas-volume partial pressure is only an approximation for wall-adjacent vapor: no gas-side concentration boundary layer is resolved. No film, condensate amount or rate is computed.","",
        "## Question F — assumption sensitivity and mesh comparison","",
        "Gas-accessibility cases vary only their assumed effective area, with identical proved thermal fields; no trend is forced. "
        "At gas fraction 0.50 the isolated additional thermal cases use no thermal interface, roof partition beta=0.50, and diagnostic face-normal access. Their Fourier fields are solved, vapor properties refreshed and FickianDiffusion rerun; "
        "standalone G2b/G2c sensitivities alone are not used to claim coupled robustness. None replaces the primary diagonal/beta=1/3 thermal assumption.","",
        "| Thermal robustness case | Mean under-rib RH | Groove fraction [%] | Max T [K] | Wall-reference RH max |","|---|---:|---:|---:|---:|"]
    for case in (g,*experiment["sensitivities"].values()):
        s=case["summary"];lines.append(f"| {case['name']} | {s['under_rib_RH_volume_mean']:.10g} | {s['groove_removal_fraction']*100:.9g} | {s['GDL_T_max_K']:.10f} | {s['groove_wall_reference_RH_max']:.10g} |")
    lines += ["","Actual nonisothermal 30/60-segment comparison: "+str(v["refinement"])+". "
        "Original GDL mapping remains unchanged. Axial profiles use physical y coordinates; interpolation is diagnostic only. Thermal-profile errors normalize by actual temperature rise. Earlier 15/30/60 G2b/G2c validation remains preserved.","",
        "## Individual primary groove budgets","",
        "| Groove | Vapor influx [mol/s] | Left outlet [mol/s] | Right outlet [mol/s] | Vapor residual [mol/s] | Heat influx [W] | Roof [W] | Sidewalls [W] | Heat residual [W] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m,h in zip(g["vapor"]["groove_budgets"],g["thermal"]["groove_budgets"]):
        lines.append(f"| {m['groove_id']+1} | {m['GDL_influx_mol_per_s']:.10g} | {m['left_outward_mol_per_s']:.10g} | {m['right_outward_mol_per_s']:.10g} | {m['residual_mol_per_s']:.5g} | "
            f"{h['GDL_to_groove_W']:.10g} | {h['roof_W']:.10g} | {h['sidewalls_W']:.10g} | {h['energy_residual_W']:.5g} |")
    lines += ["","## Files, validation and limits","",
        "Created: openpnm_project/diagnostics/bpp_microgroove_g2d.py, openpnm_project/plotting/bpp_microgroove_g2d.py and tests/test_bpp_microgroove_g2d.py. "
        "Only the dedicated microgroove notebook receives an appended disabled RUN_G2D_COUPLED_DRY section. No G2a–G2c implementation, production module, main configuration/notebook, G1.3 or earlier output is modified.","",
        "Reused sources: G2a geometry/transport adapter and algorithms; G2c solve_prepared, thermal energy extraction and rise comparisons; G2b sign/orientation, raw-admissibility, tolerances and alias-aware saved-reference loader; "
        "production vapor conversion/property models, heat/vapor dry solvers, compute_relative_humidity and authoritative Antoine helper. No governing equation or global solver is duplicated.","",
        "Existing regression evidence: "+str(v.get("regression_evidence",{}))+". "
        "Earlier regression suites run separately outside the dry guard; G2a test artifacts are redirected under the G2d output folder so original reports remain byte-exact. "
        "New tests cover D01–D32 and solver-free/nonmutating plotting. Tests do not weaken thresholds or update baselines.","",
        "All outputs: outputs/structured_main/manual_reference_case/micro_groove/g2d_coupled_dry_transport/. Main/auxiliary NPZs separate frozen thermal arrays/source terms from vapor-evaluation data and include explicit field units/provenance. "
        "CSVs provide main cases, global/groove mass/energy budgets, boundary/local residuals, exact RH decomposition, isothermal comparisons, gas/thermal sensitivity, wall-reference states, axial profiles and refinement. "
        "JSONs provide references, assumptions, scientific summary, numerical validation and file integrity.","",
        "Figures: "+", ".join(v.get("figures",[]))+".","",
        "Readiness: "+str({k:val for k,val in v.items() if k.startswith("G2D_")})+". "
        "Compatibility G2D_COUPLED_SOLVE_VALIDATED means only this dry one-way model. All multiphase, condensation, drainage, wall-film, physical-calibration and quantitative-readiness flags remain false.","",
        "Gas aperture, thermal exchange and wall partition are assumed effective parameters; finite BPP material conduction/machining feasibility remain unresolved. "
        "Numerical conservation/convergence does not establish calibration or a two-phase solution. No condensation inference is substituted for a wet-physics calculation.","",
        "CLI: python -m openpnm_project.diagnostics.bpp_microgroove_g2d --run-once. No simulations run on import or without the activation flag. "
        "Notebook default RUN_G2D_COUPLED_DRY=False remains disabled. Stop after G2d; no subsequent wet-physics implementation is started."]
    (Path(output_dir)/"g2d_implementation_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def run_g2d(*,make_plots=True):
    OUTPUT.mkdir(parents=True,exist_ok=True);before=protected_hashes();counts={};trace=[];experiment=None;error=None
    try:
        with dry_only(counts,trace):
            experiment=run_experiment();v=experiment["verification"]
            v["regression_evidence"]=regression_evidence();v["solver_call_counts"]=counts;v["execution_trace"]=trace
            v["G2D_FORBIDDEN_PHYSICS_ISOLATION_PASS"]=not any(n for k,n in counts.items() if k not in ("FourierConduction.run","FickianDiffusion.run"))
            if not all(r["status"]=="PASS" for r in v["regression_evidence"].values()):
                v["G2D_NONISOTHERMAL_DRY_VALIDATED"]=False;v["G2D_COUPLED_SOLVE_VALIDATED"]=False
                if v["status"]=="PASS":v["status"]="REGRESSION_PENDING_OR_FAILED"
            export_results(experiment)
            if make_plots:
                from ..plotting.bpp_microgroove_g2d import plot_g2d
                original_counts=dict(counts);v["figures"]=[p.name for p in plot_g2d(experiment,OUTPUT)]
                if counts!=original_counts:raise AssertionError("G2d plotting invoked a solver")
            write_report(experiment)
    except BaseException as exc:error=exc
    finally:
        after=protected_hashes();changed=[k for k in set(before)|set(after) if before.get(k)!=after.get(k)]
        if experiment is None:experiment={"verification":{"status":"FAIL"}}
        forbidden=any(n for k,n in counts.items() if k not in ("FourierConduction.run","FickianDiffusion.run"))
        v=experiment["verification"];v["solver_call_counts"]=counts;v["G2D_FORBIDDEN_PHYSICS_ISOLATION_PASS"]=not forbidden
        integrity={"status":"PASS" if not changed and not forbidden else "FAIL","changed_protected_files":changed,
            "source_SHA256_before":before,"source_SHA256_after":after,"forbidden_physics_executed":forbidden,"solver_call_counts":counts}
        if changed or forbidden:error=error or AssertionError("G2d dry isolation/integrity failed")
        if error is not None:v.update(status="FAIL",G2D_NONISOTHERMAL_DRY_VALIDATED=False,G2D_COUPLED_SOLVE_VALIDATED=False,error_type=type(error).__name__,error=str(error))
        _json(OUTPUT/"g2d_task_integrity.json",integrity);_json(OUTPUT/"g2d_verification.json",v)
    if error is not None:raise error
    return experiment


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run-once",action="store_true");parser.add_argument("--no-plots",action="store_true")
    args=parser.parse_args()
    if args.run_once:
        result=run_g2d(make_plots=not args.no_plots);print(result["verification"]["status"],OUTPUT)
        if result["verification"]["status"]!="PASS":raise SystemExit(1)
    else:print("G2d inactive. Supply --run-once for dry one-way nonisothermal validation.")
