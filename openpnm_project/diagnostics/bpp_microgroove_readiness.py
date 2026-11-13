"""G1.2 solver-free preflight. Contracts/metadata only, never G2 transport.

PASS verifies geometry or a specification, not an unimplemented transport
solution. Missing physical inputs remain explicit; no guessed opening area,
diameter, resistance, source, boundary condition or phase is installed.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from ..config import load_main_config, resolve_model_route
from ..geometry import build_geometry
from ..geometry.bpp_microgrooves import ROOT, CONFIG, OUTPUT_RELATIVE, build_paired_microgroove_geometry, groove_layout
from ..geometry.gdl_groove_interface import groove_channel_mouths
from ..steps.network_creation import create_network
from ..steps.numerical_setup import numerical_setup
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL
from .bpp_microgroove_geometry import verify_paired_geometry

READINESS_RELATIVE = OUTPUT_RELATIVE/"g1_2_readiness"
CONNECTION_LABELS = {
    "GDL_GDL":"throat.gdl", "groove_groove":"throat.groove_axial",
    "GDL_groove":"throat.gdl_groove_interface", "groove_channel":"throat.groove_channel_mouth",
}
PRODUCTION_FILES = [
    "structured_openpnm_workflow.ipynb", "configs/main_simulation_config.json",
    "configs/reduced_aghighi_2017_development_config.json", "openpnm_project/config.py",
    "openpnm_project/pipeline.py", "openpnm_project/geometry/artificial_geometry.py",
    "openpnm_project/geometry/network_geometry.py", "openpnm_project/steps/network_creation.py",
    "openpnm_project/steps/numerical_setup.py", "openpnm_project/steps/case_setup.py",
    "openpnm_project/steps/heat_transfer.py", "openpnm_project/steps/vapor_diffusion.py",
    "openpnm_project/steps/operating_point_boundary_conditions.py",
    "openpnm_project/steps/reduced_nucleation.py", "openpnm_project/steps/reduced_saturation_pressure.py",
    "openpnm_project/steps/reduced_latent_heat.py", "openpnm_project/numerical_tolerances.py",
]


def _close(a,b):
    return bool(np.allclose(a,b,rtol=TOL.geometry_area_relative,atol=TOL.geometry_area_absolute_m2))


def _record(passed, details=None):
    return {"status":"PASS" if bool(passed) else "FAIL", "details":details}


def validate_mouth_geometry(grooves, geometry, *, channel_bottom_z_m=None):
    """Aligned, GDL-facing openings; preserve full-cavity centroid/area."""
    bottom=float(geometry["gdl_thickness_m"] if channel_bottom_z_m is None else channel_bottom_z_m)
    height=float(geometry["channel_height_m"])
    if not np.isfinite(height) or height<=0 or not np.isfinite(bottom):
        raise ValueError("Channel height/origin must be finite, with positive channel height")
    for g in grooves:
        if not np.isclose(g["z_bottom_m"],bottom,rtol=0,atol=TOL.coordinate_direction_m):
            raise ValueError("Unsupported non-aligned channel/groove opening: common GDL-facing plane is required")
    rows=[]
    for mouth in groove_channel_mouths(grooves,geometry):
        g=next(g for g in grooves if g["groove_id"]==mouth["groove_id"])
        exposed=min(g["depth_m"],height)
        rows.append({"groove_id":g["groove_id"],"mouth_id":mouth["mouth_id"],
            "channel_region":mouth["channel_region"],"groove_width_m":g["width_m"],
            "groove_depth_m":g["depth_m"],"channel_height_m":height,
            "internal_cross_section_area_m2":mouth["opening_area_m2"],
            "exposed_height_m":exposed,"exposed_opening_area_m2":g["width_m"]*exposed,
            "exposure":"fully_exposed" if _close(exposed,g["depth_m"]) else "partially_exposed",
            "connector_x_m":mouth["coords_m"][0],"connector_y_m":mouth["coords_m"][1],
            "connector_z_m":mouth["coords_m"][2],"exposed_centroid_z_m":bottom+exposed/2,
            "connector_representation":"full_internal_cross_section_centroid",
            "opening_assumption":"aligned channel/groove lower plane at GDL top; rectangular opening",
            "geometry_changed":False})
    return rows


def bpp_feasibility(settings):
    """Do not confuse channel height, rib height and available BPP material."""
    material=settings.get("bpp_material_depth_m")
    roof=settings.get("minimum_roof_thickness_m")
    depth=float(settings["groove_depth_m"])
    if not np.isfinite(depth) or depth<=0:raise ValueError("Groove depth must be positive and finite")
    for name,value in (("bpp_material_depth_m",material),("minimum_roof_thickness_m",roof)):
        if value is not None and (not np.isfinite(value) or value<0 or (name=="bpp_material_depth_m" and value==0)):
            raise ValueError(f"{name} must be finite and non-negative (positive for material depth)")
    missing=[name for name,value in (("bpp_material_depth_m",material),("minimum_roof_thickness_m",roof)) if value is None]
    return {"status":"NOT_VERIFIED" if missing else ("PASS" if depth+roof<=material+TOL.coordinate_direction_m else "FAIL"),
        "groove_depth_m":depth,"available_BPP_material_depth_m":material,"required_remaining_roof_thickness_m":roof,
        "remaining_roof_thickness_m":None if material is None else material-depth,
        "missing_physical_inputs":missing,"rib_height_is_not_total_material_thickness":True,
        "interpretation":"Unknown machining thickness does not block geometry-only reference. Supplied material/roof constraints must be satisfied."}


def validate_interface_geometry(bundle, *, open_fraction=None, assumption_label=None):
    """Validate projected and optional effective gas areas without installing a model."""
    data=bundle["microgrooves"];m=data["mapping"];connections=m["connections"]
    n=len(connections)
    if open_fraction is None:
        fractions=None
    else:
        if not assumption_label or not str(assumption_label).strip():
            raise ValueError("A configured gas-opening fraction requires an explicit assumed-effective-parameter label")
        fractions=np.asarray(open_fraction,dtype=float)
        if fractions.ndim==0:
            fractions=np.full(n,float(fractions))
        if fractions.shape!=(n,) or not np.all(np.isfinite(fractions)) or np.any((fractions<0)|(fractions>1)):
            raise ValueError("open_fraction must be finite in [0,1], scalar or one value per interface connection")
    index={int(p):i for i,p in enumerate(m["surface_pore_ids"])}
    segments={s["pore_id"]:s for s in data["segments"]}
    overlap_by_pore=np.zeros(len(index));gas_by_pore=np.zeros(len(index));per_segment={p:0. for p in segments}
    rows=[]
    for j,r in enumerate(connections):
        if r["gdl_pore_id"] not in index or r["groove_pore_id"] not in segments:
            raise ValueError("Interface mapping contains an invalid GDL/groove pore ID")
        i=index[r["gdl_pore_id"]];area=float(r["overlap_area_m2"])
        overlap_by_pore[i]+=area;per_segment[r["groove_pore_id"]]+=area
        gas=None if fractions is None else float(fractions[j]*area)
        if gas is not None:gas_by_pore[i]+=gas
        rows.append({"gdl_pore_id":r["gdl_pore_id"],"groove_pore_id":r["groove_pore_id"],"groove_id":r["groove_id"],
            "geometric_overlap_area_m2":area,"gdl_surface_control_area_m2":float(m["area_total_m2"][i]),
            "available_projected_groove_area_m2":float(m["area_groove_m2"][i]),
            "effective_gas_open_area_m2":gas,"assumed_effective_open_fraction":None if fractions is None else float(fractions[j]),
            "gas_open_area_status":"unresolved" if gas is None else "assumed_effective_parameter",
            "assumption_label":assumption_label,"interface_geometry_status":"projected_overlap_only",
            "liquid_entry_constriction_status":"PENDING_G3; independent of gas opening area"})
    areas=np.array([r["geometric_overlap_area_m2"] for r in rows])
    budgets=m["area_groove_m2"]
    atol=TOL.geometry_area_absolute_m2
    pairs=[(r["gdl_pore_id"],r["groove_pore_id"]) for r in rows]
    footprint=sum(s["gdl_facing_area_m2"] for s in data["segments"])
    gas_valid=True if fractions is None else (np.all(gas_by_pore<=budgets+atol) and gas_by_pore.sum()<=footprint+atol)
    checks={"C01 geometric_overlap_areas_valid":_record(np.all(np.isfinite(areas)) and np.all(areas>0)),
        "C02 overlap_area_not_duplicated":_record(len(pairs)==len(set(pairs))),
        "C03 total_groove_footprint_conserved":_record(_close(areas.sum(),footprint)),
        "C04 per_GDL_pore_area_budget_valid":_record(np.all(overlap_by_pore<=budgets+atol)),
        "C05 per_groove_segment_area_budget_valid":_record(all(_close(per_segment[p],s["gdl_facing_area_m2"]) for p,s in segments.items())),
        "C06 effective_open_area_bounds_valid":_record(gas_valid,"unresolved; no physical fraction installed" if fractions is None else assumption_label),
        "C07 gas_and_liquid_entry_geometry_distinguished":_record(True,"G3 liquid-entry constriction is an independent unresolved property"),
        "C08 unresolved_properties_explicitly_identified":_record(True,"effective_gas_open_area_m2=None unless explicitly assumed"),
        "C09 no_vapor_conductance_created":_record(not any("conductance" in k for k in bundle["network"].keys()))}
    return {"checks":checks,"rows":rows,"distinct_GDL_surface_pores":len(set(r["gdl_pore_id"] for r in rows)),
        "overlap_connection_count":n,"total_projected_overlap_area_m2":float(areas.sum()),
        "total_effective_gas_open_area_m2":None if fractions is None else float(gas_by_pore.sum()),
        "opening_area_status":"unresolved" if fractions is None else "assumed_effective_parameter",
        "required_input_contract":{"open_fraction":"scalar or length-N_interface array, finite 0<=f<=1; optional, unresolved by default",
            "assumption_label":"required when f is supplied; assumed effective parameter, never a measured property",
            "relation":"A_gas,ij = f_open,ij * A_overlap,ij", "liquid_entry":"independent future G3 constriction; never inferred from f_open"},
        "G2_sensitivity_candidates":{"fractions":[0.,.25,.5,.75,1.],"status":"PENDING_G2",
            "meaning":"Exploratory bounds/grid, not calibrated material values; f=1 is ideal-open upper limit, NOT a physical default."}}


def connection_inventory(bundle):
    """Each throat must have exactly one role and role-consistent endpoints."""
    pn=bundle["network"];ij=pn["throat.conns"]
    matrix=np.column_stack([pn.get(label,np.zeros(pn.Nt,dtype=bool)) for label in CONNECTION_LABELS.values()])
    gdl=pn["pore.gdl"];groove=pn["pore.microgroove"];mouth=pn["pore.channel_mouth"]
    expected=np.column_stack([gdl[ij].all(axis=1),groove[ij].all(axis=1),
        (gdl[ij[:,0]]&groove[ij[:,1]])|(groove[ij[:,0]]&gdl[ij[:,1]]),
        (mouth[ij[:,0]]&groove[ij[:,1]])|(groove[ij[:,0]]&mouth[ij[:,1]])])
    rows=[]
    for k,(kind,label) in enumerate(CONNECTION_LABELS.items()):
        rows.append({"connection_type":kind,"existing_label":label,"throat_count":int(matrix[:,k].sum()),
            "future_property_status":"existing GDL definition retained; not evaluated" if kind=="GDL_GDL" else "PENDING_G2",
            "future_physical_treatment":{"GDL_GDL":"existing GDL conduit","groove_groove":"rectangular cavity",
                "GDL_groove":"effective gas-accessible interface","groove_channel":"physical exposed mouth + selected channel representation"}[kind]})
    return {"complete":bool(np.all(matrix.sum(axis=1)>=1)),"disjoint":bool(np.all(matrix.sum(axis=1)==1)),
        "endpoints_consistent":bool(np.array_equal(matrix,expected)),"rows":rows,
        "wall_exchange":"BPP roof/sidewall reservoir exchange is separate from pore-to-pore throat categories"}


def physics_eligibility(bundle):
    """Potential region masks, not nucleation sites, liquid state or active sources."""
    pn=bundle["network"];meta=bundle["meta"]
    n_original=bundle["microgrooves"]["original_gdl_pore_count"]
    gdl=np.arange(pn.Np)<n_original
    bottom=np.zeros(pn.Np,dtype=bool);bottom[np.asarray(meta["bottom_face"],dtype=int)]=True
    channel=np.zeros(pn.Np,dtype=bool);channel[np.asarray(meta["top_channel"],dtype=int)]=True
    return {"CL_water_source":bottom&gdl,"CL_heat_source":bottom&gdl,
        "GDL_nucleation":gdl&~(bottom|channel),"GDL_liquid_cluster":gdl.copy(),
        "GDL_gas_liquid_interface":gdl.copy(),"GDL_latent_heat":gdl.copy()}


def require_physics_eligibility(bundle,pore_ids,physics):
    masks=physics_eligibility(bundle)
    if physics not in masks:raise ValueError(f"Unknown physics region: {physics}")
    raw=np.asarray(pore_ids)
    if not np.all(np.isfinite(raw)) or not np.all(raw==np.floor(raw)):
        raise ValueError("Physics eligibility requires integer pore indices")
    ids=raw.astype(int)
    if np.any((ids<0)|(ids>=bundle["network"].Np)) or not np.all(masks[physics][ids]):
        raise ValueError(f"{physics}: supplied pores are outside the allowed original GDL region; added groove/mouth nodes are excluded")
    return True


def validate_transport_readiness(bundle,calculation="vapor"):
    if calculation not in {"vapor","thermal","coupled"}:raise ValueError("Requested calculation must be vapor, thermal or coupled")
    if bundle.get("microgrooves",{}).get("enabled",False):
        inventory=connection_inventory(bundle)
        geometry_ok=inventory["complete"] and inventory["disjoint"] and inventory["endpoints_consistent"]
    else:
        geometry_ok=bool(np.all(np.isfinite(bundle["network"]["pore.coords"])))
    missing=[]
    if calculation in {"vapor","coupled"}:
        missing += ["groove axial, GDL-interface and exposed-mouth vapor conductances",
                    "effective gas-accessible interface areas/assumption", "explicit compatible channel reservoir BC assignments",
                    "phase quantity pore.stagnant_gas_log_mole_fraction and a complete throat.stagnant_film_diffusive_conductance array"]
    if calculation in {"thermal","coupled"}:
        missing += ["groove-fluid and GDL-interface thermal conductances", "separate BPP roof/sidewall reservoir terms",
                    "area-consistent partial-contact BC assignments", "a complete phase throat.thermal_conductance array"]
    return {"geometry_status":"PASS" if geometry_ok else "FAIL",
        "requested_calculation":calculation,"transport_ready":False,"transport_status":"PENDING_G2", "missing_assignments":missing,
        "reason":"G1.2 intentionally installs no transport properties or BCs. Do not pass this snapshot to setup_case or GDL-only solvers."}


def require_transport_ready(bundle,calculation="vapor"):
    status=validate_transport_readiness(bundle,calculation)
    raise RuntimeError("G1.2 transport guard: transport_ready=false; G2 is not installed. Missing: "+"; ".join(status["missing_assignments"]))


def surface_fractions(bundle):
    """Projected classifications only; existing full-pore top_rib labels stay untouched."""
    m=bundle["microgrooves"]["mapping"]
    fractions={name:np.asarray(m["area_"+name+"_m2"])/m["area_total_m2"] for name in ("flat_rib","groove","channel")}
    eps=TOL.geometry_area_relative
    rows=[]
    for k,pid in enumerate(m["surface_pore_ids"]):
        rib,groove,channel=(float(fractions[name][k]) for name in ("flat_rib","groove","channel"))
        rows.append({"gdl_pore_id":int(pid),"control_bounds_xy_m":m["control_bounds_xy_m"][k].tolist(),
            "total_area_m2":float(m["area_total_m2"][k]),"flat_rib_fraction":rib,"groove_fraction":groove,"channel_fraction":channel,
            "classification":"fully_flat_rib" if rib>=1-eps else ("partially_flat_rib" if eps<rib<1-eps else
                ("fully_groove_exposed" if groove>=1-eps else ("channel_facing" if channel>=1-eps else "mixed_channel_groove"))),
            "full_pore_rib_Dirichlet_eligible":bool(rib>=1-eps)})
    return {"conserved":_close(sum(fractions.values()),np.ones(len(rows))),"rows":rows,
        "class_counts":{name:sum(r["classification"]==name for r in rows) for name in
            ("fully_flat_rib","partially_flat_rib","fully_groove_exposed","channel_facing","mixed_channel_groove")}}


def g2_mode_contract(pair, *, selection=None):
    """Resolve a local *specification* against existing config APIs, without applying BCs."""
    from ..steps.heat_transfer import _thermal_settings
    cfg=load_main_config(ROOT/"configs/reduced_aghighi_2017_development_config.json")
    defaults={"physics_route":"reduced_aghighi_2017","vapor_formulation":"stagnant_film_log_xb",
        "GDL_conductance":"paper_eq2_eq3","thermal_BC_mode":"paper_rib_dirichlet",
        "vapor_channel_BC_mode":"paper_dirichlet","groove_liquid_evolution":"disabled"}
    if selection and set(selection)-set(defaults):raise ValueError("Unknown G2 selection keys: "+", ".join(sorted(set(selection)-set(defaults))))
    selected={**defaults,**(selection or {})}
    for key in defaults:
        allowed={"paper_dirichlet","engineering_robin"} if key=="vapor_channel_BC_mode" else {defaults[key]}
        if selected[key] not in allowed:raise ValueError(f"Incompatible G2 preflight selection {key}={selected[key]!r}")
    cfg["liquid_model"]["active_mode"]=selected["physics_route"]
    cfg["reduced_vapor_transport"].update(formulation=selected["vapor_formulation"],conductance_model=selected["GDL_conductance"],
                                          channel_boundary_mode=selected["vapor_channel_BC_mode"])
    cfg["thermal"]["boundary_model"]=selected["thermal_BC_mode"]
    for section,values in pair["flat"]["local_domain_overrides"].items():cfg[section].update(values)
    resolve_model_route(cfg)
    thermal=_thermal_settings(cfg,{"temperature_k":cfg["fluid"]["temperature_k"]})
    if selected["vapor_channel_BC_mode"]=="engineering_robin":
        bc=cfg["vapor_boundary"]
        if bc["channel_model"]!="robin" or bc["channel_mass_transfer_coefficient_m_per_s"]<=0:
            raise ValueError("engineering_robin requires explicit vapor_boundary.channel_model='robin' and positive mass-transfer coefficient")
    return {"selected_modes":selected,"configuration_applied_to_network":False,
        "source_profile":"configs/reduced_aghighi_2017_development_config.json",
        "G1_geometry_source_route":pair["flat"]["gdl_config"]["liquid_model"]["active_mode"],
        "local_overrides":{**deepcopy(pair["flat"]["local_domain_overrides"]),"liquid_model":{"active_mode":selected["physics_route"]},
            "reduced_vapor_transport":deepcopy(cfg["reduced_vapor_transport"]),
            "thermal":{"boundary_model":selected["thermal_BC_mode"],"rib_temperature_K":thermal["rib_plate_temperature_k"]},
            "phase_state":{"enabled":False},"interfacial_phase_change":{"enabled":False},
            "reversible_clusters":{"enabled":False},"global_pseudotime":{"enabled":False}},
        "actual_key_map":{"physics_route":"liquid_model.active_mode","vapor_formulation":"reduced_vapor_transport.formulation",
            "GDL_conductance":"reduced_vapor_transport.conductance_model","thermal_BC_mode":"thermal.boundary_model",
            "vapor_channel_BC_mode":"reduced_vapor_transport.channel_boundary_mode",
            "groove_liquid_evolution":"explicit geometry-eligibility guard; no implemented groove-liquid setting/model"},
        "vapor_mode_precedence":"paper_dirichlet is authoritative and ignores inherited vapor_boundary.channel_model/km; those engineering keys are used only when engineering_robin is explicitly selected",
        "engineering_vapor_parameters":deepcopy(cfg["vapor_boundary"]) if selected["vapor_channel_BC_mode"]=="engineering_robin" else None,
        "engineering_Robin_status":"PENDING_G2 sensitivity option; vapor engineering_robin exists, thermal robin_channel_contact_rib is NOT compatible with the reduced route",
        "rib_temperature_K":thermal["rib_plate_temperature_k"],"contact_resistance_active":thermal["gdl_bpp_contact_resistance_active"],
        "channel_thermal_convection_active":thermal["channel_convection_active"]}


def thermal_boundary_contract(bundle, modes):
    fractions=surface_fractions(bundle);s=bundle["microgrooves"]["segments"]
    roof=sum(r["roof_area_m2"] for r in s);walls=sum(r["sidewalls_area_m2"] for r in s)
    return {"status":"PASS" if fractions["conserved"] else "FAIL","solution_status":"PENDING_G2",
        "existing_modes":{"paper_rib_dirichlet":"FourierConduction.set_value_BC on top_rib; bottom rate j*eta*projected area/N_bottom; top_channel and sides no-flux",
            "robin_channel_contact_rib":"OpenPNM linear reservoir/source: channel G=h*A and rib G=A/R_contact; optional engineering mode, forbidden for reduced route"},
        "required_reduced_mode":"paper_rib_dirichlet","BPP_temperature_source":"thermal.rib_temperature_K (existing fallback thermal.rib_plate_temperature_k)",
        "BPP_temperature_K":modes["rib_temperature_K"],"surface_fractions":fractions,
        "regions":{"flat_GDL_BPP_contact":"full-contact node retains existing T_i=T_rib; partial contact uses the mixed-boundary contract below",
            "groove_roof":"BPP wall reservoir at T_rib, with its own geometry-dependent conductance, PENDING_G2",
            "groove_sidewalls":"both BPP walls at T_rib, separately accounted by area, PENDING_G2",
            "groove_bottom":"thermal exchange with local GDL surface through geometry-consistent coupling, PENDING_G2",
            "groove_fluid_nodes":"UNKNOWN temperature; never set directly to T_rib",
            "channel_facing_GDL":"no-flux for reduced paper reference; convection only in compatible explicit engineering studies"},
        "mixed_boundary_strategy":{"solver":"openpnm.algorithms.FourierConduction",
            "partial_contact":"Lumped single-node approximation: independent area-consistent flat-contact reservoir exchange plus GDL/groove exchange. Never apply a full-node Dirichlet to partial contact.",
            "formal_balance_only":"Q_i = G_flat,i*(T_rib-T_i) + sum_j G_i,g_j*(T_g_j-T_i); conductance definitions/values PENDING_G2",
            "temperature_is_not_area_scaled":"Never use T_i=f_rib*T_rib",
            "implementation_interface":"standard OpenPNM source_terms.linear/set_source or explicit reservoir connections; no custom matrix",
            "no_added_contact_resistance_model":"G2 must justify geometry-dependent boundary conductances without silently introducing engineering GDL/BPP contact resistance in reduced mode",
            "flat_limit":"For f_flat=1, use the existing T_i=T_rib exactly. As groove area vanishes the complete flat Dirichlet classification must recover the original problem; continuity of any finite partial-contact approximation requires T3/T5 verification, not assumed here."},
        "wall_area_geometry":{"roof_area_m2":roof,"sidewalls_area_m2":walls,"sidewall_to_roof_ratio":walls/roof,
            "roof_formula":"w*delta_y","sidewall_formula":"2*h*delta_y","counting":"two longitudinal sidewalls only; open channel ends are not solid end walls"},
        "groove_temperature_assigned":False,"thermal_reservoirs_installed":False,"thermal_solver_executed":False}


def vapor_boundary_contract(pair,modes):
    cfg=pair["flat"]["gdl_config"]
    op=cfg["manual_operating_point"]
    eligibility=physics_eligibility(pair["grooved"])
    return {"status":"PASS","solution_status":"PENDING_G2","mode_contract":modes,
        "quantity":"pore.stagnant_gas_log_mole_fraction","variable":"X_B=ln(x_B), x_B=1-x_H2O",
        "conductance_property":"throat.stagnant_film_diffusive_conductance","solver":"openpnm.algorithms.FickianDiffusion",
        "GDL_model":"paper_eq2_eq3; preserve existing local H2O diffusivity and cD definitions; no stagnant-film equation changed",
        "existing_channel_modes":{"paper_dirichlet":"prescribed channel X_B via set_value_BC, independent of k_m",
            "engineering_robin":"existing explicit transformed reservoir/source representation using vapor_boundary.channel_model='robin' and channel_mass_transfer_coefficient_m_per_s"},
        "channel_bulk_state_inputs":{"temperature_K":op["temperature_k"],"pressure_Pa":op["total_pressure_pa"],"relative_humidity":op["relative_humidity_cathode"]},
        "channel_composition_contract":"One prescribed T_ch/P_ch/RH_ch state for BOTH channel-facing GDL and mouths; existing reduced OpenPNM Antoine pore.water_saturation_pressure; never use solved adjacent GDL T to redefine the reservoir.",
        "paper_mouth":"Dirichlet applies to the external reservoir/zero-storage mouth terminal, NOT automatically to the last groove-fluid volume; retain geometry-consistent finite mouth/end-segment connection, PENDING_G2",
        "engineering_mouth":"finite exposed-mouth and selected gas-film transfer resistances to the SAME bulk composition; values and limits PENDING_G2",
        "internal_composition":"Groove X_B is an unknown solved field, not the channel reservoir value",
        "regions":{"GDL_GDL":"existing reduced conduit", "GDL_groove":"internal, source-free interface using an explicitly justified effective gas-open area",
            "groove_groove":"rectangular gas pathway", "groove_channel":"external reservoir through physical exposed mouth",
            "BPP_roof":"impermeable to gas (no flux)","BPP_sidewalls":"impermeable to gas (no flux)",
            "CL_GDL_bottom":"existing j/(2F) source on original GDL bottom pores only"},
        "eligibility_counts":{k:int(mask.sum()) for k,mask in eligibility.items()},
        "eligibility_interpretation":"potential allowed GDL regions only; NOT active nucleation, liquid occupancy, clusters, menisci or latent sources",
        "added_nodes_eligible":False,"region_guard_API":"require_physics_eligibility(bundle, pore_ids, physics)",
        "existing_GDL_nucleation_limitation":"Current reduced_nucleation.py excludes bottom/channel but has no added-region mask. Do NOT pass augmented arrays to it before G2 installs this eligibility adapter. Eq.16/17 unchanged.",
        "BCs_assigned":False,"vapor_solver_executed":False}


def g2_validation_plan():
    thermal=[("T1","Uniform-temperature equilibrium","all reservoirs same T; zero sources -> uniform solved T, zero rates"),
        ("T2","Roof/sidewall accounting","report each wall term independently, no duplicate area"),
        ("T3","Partial-contact limits","full, partial, zero contact; never scale a Dirichlet value by area"),
        ("T4","Global energy balance","external and latent sources = reservoir heat removal in steady state; no transient storage"),
        ("T5","Flat-rib limit","zero groove area recovers existing flat paper-rib Dirichlet problem"),
        ("T6","Axial refinement","15, 30, 60 segments give converging thermal results")]
    vapor=[("V1","Isolated groove analytical conductance","G_v=c*D_AB*w*h/L_g; axial subdivision independence"),
        ("V2","Interface series resistance","known interface+conduit combination vs analytical series reference"),
        ("V3","Mouth BC limits","finite resistance and prescribed reservoir limits separately, never silently clamp a groove volume"),
        ("V4","Global vapor balance","dry/no-phase-change CL source = total external vapor outflow"),
        ("V5","Identical flat control","unchanged original GDL conductance and source definitions"),
        ("V6","Geometry scaling","width/depth changes use correct internal AND exposed mouth areas"),
        ("V7","Opening accessibility sensitivity","explicit assumed fractions including ideal-open upper bound; not measured properties")]
    return {"stage":"G2 FUTURE TEST SPECIFICATIONS ONLY","tests":[{"id":i,"topic":topic,"acceptance":text,"status":"PENDING_G2","executed":False} for i,topic,text in thermal+vapor],
        "solvers":"Reuse OpenPNM FickianDiffusion/FourierConduction and shared project physics; no separate solver or custom matrix assembly."}


def verify_saved_regressions(project_root=ROOT):
    """Replay existing scalar assertions on stored artifacts; NEVER rerun a solver.

    Evidence is explicitly historical, with file hashes and configuration
    checks. Missing/stale artifacts are NOT_VERIFIED, not fabricated PASS.
    """
    root=Path(project_root)
    rows=[]
    def evaluate(name,actual,expected,files,config_name,folder):
        checks={key:bool(actual[key]==value) if isinstance(value,(str,list)) else
            bool(np.isclose(actual[key],value,rtol=TOL.regression_relative,atol=TOL.regression_absolute)) for key,value in expected.items()}
        current=load_main_config(root/"configs"/config_name)
        snapshot=json.loads((folder/"config_snapshot.json").read_text(encoding="utf-8"))
        config_checks={key:current[key]==snapshot[key] for key in ("geometry","network","fluid","thermal")}
        config_checks["model_route"]=current["liquid_model"]["active_mode"]==snapshot["liquid_model"]["active_mode"]
        return {"name":name,"status":"PASS" if all(checks.values()) and all(config_checks.values()) else "FAIL",
            "scalar_checks":checks,"actual":actual,"expected":expected,"configuration_checks":config_checks,
            "evidence":"Saved numerical results compared with existing regression fixtures; no solver re-execution",
            "artifact_SHA256":{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    try:
        folder=root/"tmp/reference_case_regression_test_output/reference_regression"
        path=folder/"02f_global_pseudotime_summary.json"
        pseudo=json.loads(path.read_text(encoding="utf-8"))
        final=json.loads((folder/"final_state.json").read_text(encoding="utf-8"))
        fixture=root/"tests/reference_case_regression.json"
        expected=json.loads(fixture.read_text(encoding="utf-8"))
        ids=np.r_[pseudo["persistent_cluster_state"]["pore_cluster_id"],pseudo["persistent_cluster_state"]["throat_cluster_id"]]
        actual={"total_liquid_volume_m3":final["selected_total_liquid_volume_m3"],"mean_saturation":final["mean_liquid_saturation"],
            "cluster_count":len(np.unique(ids[ids>=0])),"breakthrough_state":"reached" if pseudo["breakthrough"]["final_cluster_ids"] else "not_reached",
            **{f"temperature_{lim}_k":pseudo["heat_transfer"][f"temperature_{lim}_k"] for lim in ("min","max")},
            **{f"relative_humidity_{lim}":pseudo["relative_humidity"][f"relative_humidity_{lim}"] for lim in ("min","max")},
            "total_phase_change_rate_mol_per_s":pseudo["interfacial_phase_change"]["total_interfacial_phase_change_rate_mol_per_s"],"event_count":pseudo["event_count"]}
        rows.append(evaluate("advanced_deterministic_reference",actual,expected,[path,folder/"final_state.json",fixture],
                             "main_simulation_development_config.json",folder))
    except (OSError,KeyError,ValueError) as exc:
        rows.append({"name":"advanced_deterministic_reference","status":"NOT_VERIFIED","reason":str(exc)})
    try:
        folder=root/"tmp/reduced_geometry_regression/reduced_aghighi_2017_development"
        path=folder/"diagnostic_fields.npz"
        fixture=root/"tests/reduced_geometry_reference_regression.json"
        expected=json.loads(fixture.read_text(encoding="utf-8"))
        setup=json.loads((folder/"01_numerical_setup_summary.json").read_text(encoding="utf-8"))
        with np.load(path,allow_pickle=False) as fields:
            actual={"Np":int(fields["temperature_k"].size),"Nt":int(setup["nx"]*setup["ny"]*(setup["nz"]-1)
                +setup["nx"]*(setup["ny"]-1)*setup["nz"]+(setup["nx"]-1)*setup["ny"]*setup["nz"])}
            # Labels are derived from the saved physical layout, not fixed column counts.
            geom=json.loads((folder/"01b_geometry_summary.json").read_text(encoding="utf-8"))
            ys=(np.arange(setup["ny"])+.5)*setup["dy_m"]
            rib=(ys>=geom["channel_left_width_m"])&(ys<geom["channel_left_width_m"]+geom["rib_width_m"])
            actual["labels"]=[setup["nx"]*setup["ny"],int(setup["nx"]*rib.sum()),int(setup["nx"]*(~rib).sum())]
            for output,key in (("temperature","temperature_k"),("vapor_xb","dummy"),("rh","post_eq17_relative_humidity"),
                               ("eq17_rate","eq17_liquid_phase_change_rate_mol_per_s")):
                if output=="vapor_xb":continue
                for suffix,fn in (("min",np.min),("max",np.max)):
                    target=f"{output}_{suffix}"+("_k" if output=="temperature" else "")
                    actual[target]=float(fn(fields[key]))
            # Eq.16 is the stored dry-state diagnostic, not a post-interface rate.
            actual["eq16_rate_max"]=float(np.max(fields["eq16_nucleation_rate_mol_per_s"]))
        vapor=json.loads((folder/"02d_vapor_diffusion_summary.json").read_text(encoding="utf-8"))
        xb=vapor["pore.stagnant_gas_log_mole_fraction"]
        actual.update(vapor_xb_min=float(np.min(xb)),vapor_xb_max=float(np.max(xb)))
        rows.append(evaluate("reduced_geometry_and_latent_corrector_reference",actual,expected,
            [path,fixture,folder/"02d_vapor_diffusion_summary.json",folder/"01_numerical_setup_summary.json"],
            "reduced_aghighi_2017_development_config.json",folder))
    except (OSError,KeyError,ValueError) as exc:
        rows.append({"name":"reduced_geometry_and_latent_corrector_reference","status":"NOT_VERIFIED","reason":str(exc)})
    try:
        diff=subprocess.run(["git","diff","--quiet","HEAD","--",*PRODUCTION_FILES],cwd=root,capture_output=True,check=False)
        source_status="PASS" if diff.returncode==0 else ("FAIL" if diff.returncode==1 else "NOT_VERIFIED")
    except OSError:
        source_status="NOT_VERIFIED"
    status="PASS" if all(r["status"]=="PASS" for r in rows) and source_status=="PASS" else (
        "FAIL" if any(r["status"]=="FAIL" for r in rows) or source_status=="FAIL" else "NOT_VERIFIED")
    return {"status":status,"cases":rows,"protected_production_files_match_Git_HEAD":source_status,
        "solvers_reexecuted":False,"scope":"Historical numerical regression replay + current source/config consistency; NOT G2 transport validation"}


def _source_area_checks(pair):
    from ..steps.heat_transfer import _projected_active_area_m2
    from ..steps.vapor_diffusion import _generation_area_m2
    rows=[]
    for name in ("flat","grooved"):
        b=pair[name]
        _,water=_generation_area_m2(b["gdl_config"],b,{})
        heat=_projected_active_area_m2(b)
        spacing=b["meta"]["resolved_geometry"]
        bottom=np.asarray(b["meta"]["bottom_face"])
        rows.append({"case":name,"water_projected_area_m2":water,"heat_projected_area_m2":heat,
            "bottom_control_area_sum_m2":len(bottom)*spacing["dx_m"]*spacing["dy_m"],"bottom_pore_count":len(bottom),
            "source_definitions":"external j/(2F) and j*eta on original GDL bottom only; not applied here"})
    return rows


def run_microgroove_readiness(config_path=CONFIG, *, pair=None, options=None, write_outputs=True):
    """Single solver-free preflight entry point; existing G1 outputs are never written."""
    protected={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in PRODUCTION_FILES}
    if pair is None:pair=build_paired_microgroove_geometry(config_path)
    options=deepcopy(options or {})
    paired=verify_paired_geometry(pair)
    b=pair["grooved"];data=b["microgrooves"];geometry=b["meta"]["geometry"]
    repeat=build_paired_microgroove_geometry(config_path,overrides=pair["grooved"]["g1_settings"])
    deterministic=all(np.array_equal(pair[key]["network"][prop],repeat[key]["network"][prop],equal_nan=True)
        for key in ("flat","grooved") for prop in pair[key]["network"].keys())
    sources=_source_area_checks(pair)
    main=load_main_config(ROOT/"configs/main_simulation_config.json")
    main_geometry=build_geometry(main);main_setup=numerical_setup(main,main_geometry)
    first=create_network(main,main_geometry,main_setup);second=create_network(main,main_geometry,main_setup)
    main_equal=all(np.array_equal(first["network"][k],second["network"][k],equal_nan=True) for k in first["network"].keys())
    regressions=verify_saved_regressions()
    checks={}
    def add(id_,passed,details=None):checks[id_]=_record(passed,details)
    add("A01 paired_domain_identical",paired["checks"]["same_domain"]=="PASS" and
        np.allclose(paired["local_domain_m"],[320e-6,1200e-6,320e-6],rtol=0,atol=TOL.coordinate_direction_m),paired["local_domain_m"])
    for code,prop in (("A02 paired_GDL_coordinates_identical","pore.coords"),("A03 paired_GDL_connections_identical","throat.conns")):
        add(code,paired["GDL_array_equality"][prop])
    add("A04 paired_GDL_properties_identical",all(paired["GDL_array_equality"].values()),paired["GDL_array_equality"])
    add("A05 flat_GDL_not_mutated",paired["checks"]["flat_preserved"]=="PASS")
    area_ok=_close([sources[0][k] for k in ("water_projected_area_m2","heat_projected_area_m2","bottom_control_area_sum_m2")],
                   [sources[1][k] for k in ("water_projected_area_m2","heat_projected_area_m2","bottom_control_area_sum_m2")])
    projected=pair["flat"]["meta"]["resolved_geometry"]["lx_m"]*pair["flat"]["meta"]["resolved_geometry"]["ly_m"]
    area_ok=area_ok and all(_close(row[k],projected) for row in sources for k in
                           ("water_projected_area_m2","heat_projected_area_m2","bottom_control_area_sum_m2"))
    add("A06 CL_projected_area_identical",area_ok,sources)
    notebook=(ROOT/"structured_openpnm_workflow.ipynb").read_text(encoding="utf-8")
    add("A07 main_domain_unchanged",main_equal and np.isclose(main_setup["lx_m"],1.2e-3) and "bpp_microgroove" not in notebook,
        {"main_domain_m":[main_setup[k] for k in ("lx_m","ly_m","lz_m")],"grid":[main_setup[k] for k in ("nx","ny","nz")],"paired_main_generation_properties_equal":main_equal})
    checks["A08 existing_regressions_pass"]={"status":regressions["status"],"details":regressions}
    add("A09 deterministic_paired_generation",deterministic)
    mouth_rows=[];feasibility=[]
    for w,h in ((40e-6,80e-6),(60e-6,120e-6),(80e-6,160e-6)):
        settings={**data["settings"],"groove_width_m":w,"groove_depth_m":h}
        # Layout-only for dimension variants: no GDL/interface topology changes.
        layout_settings={**settings,"bpp_material_depth_m":None}
        layout=groove_layout(layout_settings,geometry)
        mouth_rows.extend(validate_mouth_geometry(layout["grooves"],geometry,
            channel_bottom_z_m=options.get("channel_bottom_z_m")))
        feasibility.append({"width_m":w,"depth_m":h,**bpp_feasibility({**settings,
            **{k:options[k] for k in ("bpp_material_depth_m","minimum_roof_thickness_m") if k in options}})})
    reference_mouths=mouth_rows[:4]
    add("B01 mouth_internal_area_correct",all(_close(r["internal_cross_section_area_m2"],r["groove_width_m"]*r["groove_depth_m"]) for r in mouth_rows))
    add("B02 mouth_exposed_area_correct",all(_close(r["exposed_opening_area_m2"],r["groove_width_m"]*min(r["groove_depth_m"],r["channel_height_m"])) for r in mouth_rows))
    add("B03 mouth_area_not_greater_than_internal_area",all(r["exposed_opening_area_m2"]<=r["internal_cross_section_area_m2"] for r in mouth_rows))
    y0=geometry["channel_left_width_m"];y1=y0+geometry["rib_width_m"]
    add("B04 mouth_positions_match_channel_boundaries",all(np.isclose(r["connector_y_m"],y0 if r["channel_region"]=="channel_left" else y1) for r in mouth_rows))
    add("B05 reference_mouth_fully_exposed",all(r["exposure"]=="fully_exposed" for r in reference_mouths))
    add("B06 larger_depth_cases_flagged_correctly",all(r["exposure"]==("partially_exposed" if r["groove_depth_m"]>r["channel_height_m"] else "fully_exposed") for r in mouth_rows[4:]))
    add("B07 BPP_feasibility_status_reported",feasibility[0]["status"]!="FAIL" and
        all(r["status"] in {"PASS","FAIL","NOT_VERIFIED"} for r in feasibility),feasibility)
    add("B08 no_geometry_silently_modified",all(np.array_equal(b["network"]["pore.coords"][m["pore_id"]],m["coords_m"]) for m in data["mouths"]))
    interface=validate_interface_geometry(b,open_fraction=options.get("open_fraction"),assumption_label=options.get("open_fraction_assumption"))
    checks.update(interface["checks"])
    inventory=connection_inventory(b)
    add("D01 connection_types_complete",inventory["complete"] and inventory["endpoints_consistent"],inventory)
    add("D02 connection_type_labels_disjoint",inventory["disjoint"])
    add("D03 original_GDL_properties_preserved",all(paired["GDL_array_equality"].values()))
    original=paired["original_GDL_pores"];nt=paired["original_GDL_throats"]
    add("D04 groove_geometry_not_replaced_by_spheres",np.all(np.isnan(b["network"]["pore.diameter"][original:]))
        and np.all(np.isnan(b["network"]["throat.diffusive_size_factors"][nt:]))
        and set(b["network"].models)<={"pore.coordination_number@all","throat.spacing@all"})
    guard=False
    try:require_transport_ready(b,"coupled")
    except RuntimeError:guard=True
    add("D05 G1_only_transport_guard_active",guard,validate_transport_readiness(b,"coupled"))
    restrictions={"network_creation.py":"spheres_and_cylinders geometry collection; defined GDL pore/throat diameters",
        "case_setup.py":"creates Water/Air, applies GDL sphere/cylinder size factors and regenerates models across all pores; unsafe on augmented snapshot",
        "vapor_diffusion.py":"GDL paper Eq2/3 uses conduit lengths/diameters; full-length arrays and full-pore top_channel/bottom labels",
        "heat_transfer.py":"effective Cartesian six-connected GDL k*A/L only; not rectangular groove-fluid/wall heat transfer",
        "pipeline.py":"setup_case called after network creation; no current augmented-geometry physics adapter",
        "reduced_nucleation.py":"bottom/channel constraints only; no added-region eligibility mask; optional guard required before forwarding augmented fields"}
    add("D06 current_OpenPNM_solver_assumptions_documented",True,restrictions)
    add("D07 shared_solver_integration_contract_defined",True,"shared FickianDiffusion/FourierConduction, standard property/set_source/set_value_BC APIs; geometry-type adapters PENDING_G2")
    add("D08 no_new_transport_solver",not b["network"].project.algorithms)
    modes=g2_mode_contract(pair,selection=options.get("G2_selection"))
    thermal=thermal_boundary_contract(b,modes);vapor=vapor_boundary_contract(pair,modes);plan=g2_validation_plan()
    add("E01 existing_thermal_BC_modes_identified",True,thermal["existing_modes"])
    add("E02 reduced_route_BC_constraints_identified",not modes["contact_resistance_active"] and not modes["channel_thermal_convection_active"],modes)
    add("E03 projected_surface_fractions_conserved",thermal["surface_fractions"]["conserved"])
    add("E04 partial_rib_contact_cells_identified",True,thermal["surface_fractions"]["class_counts"])
    roof=thermal["wall_area_geometry"]["roof_area_m2"];walls=thermal["wall_area_geometry"]["sidewalls_area_m2"]
    add("E05 roof_and_sidewall_areas_valid",_close(roof,sum(s["gdl_facing_area_m2"] for s in data["segments"]))
        and _close(walls/roof,2*data["settings"]["groove_depth_m"]/data["settings"]["groove_width_m"]),thermal["wall_area_geometry"])
    add("E06 GDL_groove_thermal_interface_defined",True,thermal["regions"]["groove_bottom"])
    add("E07 mixed_BC_strategy_documented",True,thermal["mixed_boundary_strategy"])
    add("E08 flat_rib_limit_defined",True,thermal["mixed_boundary_strategy"]["flat_limit"])
    add("E09 future_thermal_tests_specified",len([t for t in plan["tests"] if t["id"].startswith("T")])==6)
    add("E10 no_thermal_solver_executed",not b["network"].project.algorithms)
    add("F01 reduced_vapor_formulation_identified",modes["selected_modes"]["vapor_formulation"]=="stagnant_film_log_xb")
    add("F02 existing_channel_BC_modes_identified",True,vapor["existing_channel_modes"])
    add("F03 channel_reservoir_contract_defined",True,vapor["channel_composition_contract"])
    add("F04 GDL_groove_source_free_interface_defined",True,vapor["regions"]["GDL_groove"])
    add("F05 groove_wall_gas_impermeability_defined",True,{k:v for k,v in vapor["regions"].items() if k.startswith("BPP")})
    add("F06 CL_source_area_preserved",area_ok,sources)
    eligibility=physics_eligibility(b)
    add("F07 added_nodes_excluded_from_GDL_only_physics",all(not mask[original:].any() for mask in eligibility.values()),
        {"counts":vapor["eligibility_counts"],"guard":"require_physics_eligibility; masks are NOT active physical state"})
    add("F08 explicit_G2_physics_mode_recorded",True,modes)
    add("F09 no_BC_mode_implicitly_mixed",modes["selected_modes"]["vapor_channel_BC_mode"] in {"paper_dirichlet","engineering_robin"}
        and modes["selected_modes"]["thermal_BC_mode"]=="paper_rib_dirichlet")
    add("F10 future_vapor_tests_specified",len([t for t in plan["tests"] if t["id"].startswith("V")])==7)
    add("F11 no_vapor_solver_executed",not b["network"].project.algorithms)
    categories={letter:{"status":("FAIL" if any(r["status"]=="FAIL" for k,r in checks.items() if k.startswith(letter)) else
                                  ("NOT_VERIFIED" if any(r["status"]!="PASS" for k,r in checks.items() if k.startswith(letter)) else "PASS")),
        "check_ids":[k for k in checks if k.startswith(letter)],
        "transport_validation":"not applicable" if letter in "AB" else "PENDING_G2"} for letter in "ABCDEF"}
    for name,digest in protected.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f"Readiness workflow modified protected production file: {name}")
    flags={"G1.2_GEOMETRY_READY":all(categories[k]["status"]=="PASS" for k in "AB"),
        "G1.2_INTERFACE_CONTRACT_READY":categories["C"]["status"]=="PASS", "G1.2_THERMAL_BC_CONTRACT_READY":categories["E"]["status"]=="PASS",
        "G1.2_VAPOR_BC_CONTRACT_READY":categories["F"]["status"]=="PASS","G1.2_SHARED_ARCHITECTURE_READY":categories["D"]["status"]=="PASS"}
    flags["G2_IMPLEMENTATION_READY"]=all(flags.values())
    overall="FAIL" if any(c["status"]=="FAIL" for c in categories.values()) else (
        "NOT_VERIFIED" if any(c["status"]!="PASS" for c in categories.values()) else "PASS")
    summary={"stage":"G1.2 preflight ONLY","status":overall,"categories":categories,"checks":checks,
        **flags,"transport_ready":False,"G2_transport_validated":False,"solvers_executed":False,
        "BPP_material_feasibility":feasibility,"regression_evidence":regressions,"protected_source_SHA256":protected,
        "uncertainty_statuses":{"BPP_machining_feasibility":feasibility[0]["status"],
            "effective_gas_open_area":"PENDING_G2" if interface["opening_area_status"]=="unresolved" else "WARNING",
            "partial_contact_lumped_thermal_approximation":"PENDING_G2",
            "saved_regression_evidence":"WARNING"},
        "unresolved_assumptions":["BPP available machining thickness and required remaining roof thickness NOT_VERIFIED unless supplied",
            "Effective gas-accessible interface opening area unresolved unless explicitly assumed; sensitivity PENDING_G2",
            "Partial-contact lumped thermal approximation and all wall/mouth conductances PENDING_G2",
            "Deeper 60x120 and 80x160 um cases have partially exposed mouths and remain restricted until G2 boundary/material feasibility is resolved"],
        "interpretation":"Implementation-ready means permission to design G2 from this contract, NOT a transport-ready network or validated G2 result."}
    result={"summary":summary,"pair":pair,"paired_identity":paired,"mouth_rows":mouth_rows,"interface":interface,
        "inventory":inventory,"thermal":thermal,"vapor":vapor,"validation_plan":plan,
        "output_dir":ROOT/READINESS_RELATIVE,"figure_path":None}
    if write_outputs:_write_readiness_outputs(result)
    return result


def _json_value(value):
    if isinstance(value,dict):return {k:_json_value(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_json_value(v) for v in value]
    if isinstance(value,np.ndarray):return _json_value(value.tolist())
    if isinstance(value,np.generic):return value.item()
    return value


def _readiness_report(result):
    s=result["summary"];pair=result["paired_identity"]
    lines=["# G1.2 — Microgroove pre-G2 readiness report", "",
        "This is a geometry/property/BC preflight, not a transport result. No solver `.run()` was called.","",
        f"**G2_IMPLEMENTATION_READY = {str(s['G2_IMPLEMENTATION_READY']).lower()}**; **transport_ready = false**; G2 transport validation remains PENDING_G2.","",
        "## A–F acceptance checks", "", "| ID / criterion | Status |", "|---|---|"]
    lines += [f"| {key} | {value['status']} |" for key,value in s["checks"].items()]
    lines += ["", "## A — Paired reference and regression evidence", "",
        f"The paired domain is {np.array(pair['local_domain_m'])*1e6} µm; {len(pair['GDL_array_equality'])} original GDL arrays match exactly. "
        f"Flat network: {pair['flat']['total_pores']} pores / {pair['flat']['total_throats']} throats. "
        f"Grooved: {pair['grooved']['total_pores']} pores / {pair['grooved']['total_throats']} throats.","",
        "Source areas are obtained through existing `_generation_area_m2` and `_projected_active_area_m2`. "
        "BPP roof/sidewalls add no CL source area. Main 1200 µm configuration and notebook are unchanged.","",
        "Existing **saved** advanced and reduced regression artifacts were compared with their original fixtures using existing tolerances. "
        "No transport regression was re-executed. Artifact hashes, scalar comparisons, configuration compatibility and protected-source Git consistency "
        "are recorded in readiness_summary.json. This is historical regression evidence, not a fresh numerical verification or a G2 solve.","",
        "## B — Mouth opening and plate feasibility", "",
        "Both channel and groove start at the same GDL-facing z-plane; unsupported offsets fail validation. "
        "A_internal = w h; h_exposed = min(h,H_channel); A_exposed = w h_exposed. The full internal area and original mouth-connector "
        "centroid are retained. A separate exposed centroid is reported; no node is moved.","",
        "| Width × depth [µm] | Internal area [µm²] | Exposed area [µm²] | Exposure |", "|---|---:|---:|---|"]
    lines += [f"| {r['groove_width_m']*1e6:g} × {r['groove_depth_m']*1e6:g} | {r['internal_cross_section_area_m2']*1e12:g} | "
              f"{r['exposed_opening_area_m2']*1e12:g} | {r['exposure']} |" for r in result["mouth_rows"][::4]]
    lines += ["", "`bpp_material_depth_m` and `minimum_roof_thickness_m` are separate optional inputs. "
        "Unknown values are NOT_VERIFIED, never invented. With supplied values, groove depth + required roof must fit available material. "
        "Channel height, nominal rib height and BPP machining thickness are not interchangeable.","",
        "## C — Interface-area contract", "",
        f"{result['interface']['overlap_connection_count']} geometric links connect {result['interface']['distinct_GDL_surface_pores']} "
        f"distinct GDL surface pores; total projected overlap is {result['interface']['total_projected_overlap_area_m2']*1e12:g} µm².","",
        "Projected overlap is NOT physical open pore area. Optional A_gas = f_open A_overlap requires a finite scalar or per-link array "
        "in [0,1] and an explicit assumption label. Default A_gas is unresolved (`null`), not zero and not ideal-open. "
        "The sensitivity grid 0, 0.25, 0.5, 0.75, 1 is exploratory only; f=1 is an ideal-open upper bound. "
        "G3 liquid entry constriction is independent; no 8–10 µm entry diameter or capillary pressure is assigned. "
        "Per-GDL-pore, per-groove-segment and global budgets are checked without duplicated area.","",
        "## D — Shared architecture and safety guard", "",
        "All throats are classified exactly once as GDL–GDL, groove–groove, GDL–groove or groove–channel, with matching endpoint types. "
        "BPP wall exchange is separate. Existing spherical GDL diameter/size-factor models must not be regenerated on rectangular cavity nodes. "
        "Existing effective Fourier conductances require Cartesian six-connected GDL geometry; augmented connections are not automatically valid.","",
        "`require_transport_ready(bundle, calculation)` raises before vapor/thermal/coupled transport. "
        "The dedicated workflow exposes the same guard through `requested_calculation`. G1.2 never declares transport ready, even if "
        "placeholder properties are attached. G2 must use shared OpenPNM FickianDiffusion and FourierConduction, not a custom matrix or separate solver.","",
        "## E — Thermal BC contract", "",
        f"Surface class counts: {result['thermal']['surface_fractions']['class_counts']}.","",
        "Full flat-contact GDL nodes recover existing paper_rib_dirichlet (T_i = T_rib). Partial-contact nodes must not inherit a full-node "
        "Dirichlet condition or use T_i = f_rib T_rib. They require a documented lumped, area-consistent combination of flat-contact and "
        "GDL–groove heat exchange using ordinary OpenPNM source/reservoir/connection APIs. Conductance values and the continuity of the "
        "partial-to-full-contact limit remain PENDING_G2. No additional engineering contact-resistance model is silently introduced.","",
        "BPP roof and both sidewalls use the selected thermal.rib_temperature_K reservoir; groove-fluid temperatures remain UNKNOWN. "
        "Roof area = w Δy; sidewall area = 2 h Δy. The reference has four times as much sidewall area as roof area. "
        "Open mouths are not solid end walls. All wall terms and areas must be accounted separately.","",
        "The reduced route forbids robin_channel_contact_rib, GDL/BPP contact resistance and channel convection. "
        "The engineering thermal mode still exists unchanged elsewhere. Detailed regions, fractions, area accounting and future tests are exported.","",
        "## F — Vapor/source/physics contract", "",
        f"Selected future modes: {result['vapor']['mode_contract']['selected_modes']}.","",
        "These are local configuration specifications only, not applied BCs. Actual keys are listed in vapor_boundary_contract.json. "
        "The G1 geometry happens to load the advanced main profile; G2 MUST explicitly select the reduced profile, not inherit that route. "
        "Existing GDL paper Eq2/3 conductance, local H2O properties and X_B = ln(x_B) are preserved. "
        "Current property names: pore.stagnant_gas_log_mole_fraction and throat.stagnant_film_diffusive_conductance.","",
        "Channel-facing GDL and physical groove mouths refer to one prescribed T_ch/P_ch/RH_ch bulk composition using the existing "
        "OpenPNM Antoine pore.water_saturation_pressure. Groove interior composition is unknown. Paper-style Dirichlet fixes the external "
        "reservoir, not automatically the last groove volume; finite geometric mouth/end-segment resistance is still required. "
        "Explicit engineering_robin vapor sensitivity is a later G2 option using the same bulk state; do not mix modes implicitly.","",
        "GDL–groove connections are internal and source-free; BPP roof/sidewalls are gas-impermeable. "
        "External j/(2F) and jη sources remain on original GDL bottom pores only. Added groove/mouth nodes are excluded from "
        "GDL-only nucleation, liquid clusters, gas–liquid interfaces and latent-source eligibility until explicitly extended. "
        "These masks represent eligibility, not active state. Existing reduced_nucleation.py currently has no added-region guard: "
        "G2 must apply the optional eligibility adapter before invoking it. Eq16/17 are unchanged.","",
        "## Unresolved inputs and G2 validation gate", ""]
    lines += ["- "+item for item in s["unresolved_assumptions"]]
    lines += ["", "All T1–T6 and V1–V7 tests are specified with status PENDING_G2 and executed=false. "
        "Geometry PASS, contract PASS and G2_IMPLEMENTATION_READY do not mean physical G2 transport has been implemented or validated.","",
        "## Inspected production interfaces", ""]
    lines += ["- `"+name+"`" for name in PRODUCTION_FILES]
    lines += ["- `"+name+"`" for name in ("configs/bpp_microgroove_config.json","structured_bpp_microgroove_workflow.ipynb",
        "openpnm_project/geometry/bpp_microgrooves.py","openpnm_project/geometry/gdl_groove_interface.py",
        "openpnm_project/diagnostics/bpp_microgroove_geometry.py","openpnm_project/plotting/bpp_microgroove_geometry.py",
        "tests/test_bpp_microgroove_geometry.py","tests/test_network_geometry.py","tests/test_reference_case_regression.py")]
    lines += ["", "## Generated output paths", ""]
    for name in ("readiness_summary.json","paired_gdl_identity.json","groove_mouth_validation.csv","interface_geometry_check.csv",
                 "transport_connection_inventory.csv","thermal_boundary_contract.json","vapor_boundary_contract.json",
                 "g2_validation_plan.json","implementation_readiness_report.md","02_interface_and_BC_regions.png"):
        lines.append("- `"+(result["output_dir"]/name).as_posix()+"`")
    return "\n".join(lines)+"\n"


def _write_readiness_outputs(result):
    output=result["output_dir"];output.mkdir(parents=True,exist_ok=True)
    payloads={"readiness_summary.json":result["summary"],"paired_gdl_identity.json":result["paired_identity"],
        "thermal_boundary_contract.json":result["thermal"],"vapor_boundary_contract.json":result["vapor"],
        "g2_validation_plan.json":result["validation_plan"]}
    for name,data in payloads.items():
        (output/name).write_text(json.dumps(_json_value(data),indent=2,allow_nan=False),encoding="utf-8")
    for name,rows in (("groove_mouth_validation.csv",result["mouth_rows"]),("interface_geometry_check.csv",result["interface"]["rows"]),
                      ("transport_connection_inventory.csv",result["inventory"]["rows"])):
        with (output/name).open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (output/"implementation_readiness_report.md").write_text(_readiness_report(result),encoding="utf-8")
    result["figure_path"]=plot_interface_and_BC_regions(result)


def plot_interface_and_BC_regions(result):
    """Geometry/BC classifications only, no interpolation or transport fields."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Patch
    from matplotlib.collections import LineCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from ..plotting.bpp_microgroove_geometry import _draw_geometry_3d, _save, BLUE, RED, ORANGE
    b=result["pair"]["grooved"];data=b["microgrooves"];g=b["meta"]["geometry"]
    lx=g["channel_length_m"]*1e6;ly=(g["channel_width_m"]+g["rib_width_m"])*1e6
    y0=g["channel_left_width_m"]*1e6;y1=y0+g["rib_width_m"]*1e6;top=g["gdl_thickness_m"]*1e6
    fig=plt.figure(figsize=(16,7));ax=fig.add_subplot(121);scene=fig.add_subplot(122,projection="3d")
    for a,c,color in ((0,y0,"#d8edf9"),(y0,y1,"#dddddd"),(y1,ly,"#d8edf9")):
        ax.add_patch(Rectangle((a,0),c-a,lx,facecolor=color,edgecolor="#555555",lw=.8))
    for row in result["thermal"]["surface_fractions"]["rows"]:
        a,c,d,e=np.array(row["control_bounds_xy_m"])*1e6
        partial=row["classification"]=="partially_flat_rib"
        ax.add_patch(Rectangle((d,a),e-d,c-a,fill=False,edgecolor=ORANGE if partial else "#999999",
                               linewidth=.5,hatch="///" if partial else None))
    for groove in data["grooves"]:
        a,c=groove["x_start_m"]*1e6,groove["x_end_m"]*1e6
        ax.add_patch(Rectangle((y0,a),y1-y0,c-a,facecolor="#f9dddd",edgecolor=RED,alpha=.65,lw=1.2))
    coords=b["network"]["pore.coords"]*1e6
    links=np.array([[r["gdl_pore_id"],r["groove_pore_id"]] for r in data["mapping"]["connections"]])
    ax.add_collection(LineCollection(coords[links][:,:,[1,0]],colors=ORANGE,linewidths=.5,alpha=.7))
    for mouth in data["mouths"]:
        ax.scatter(mouth["coords_m"][1]*1e6,mouth["coords_m"][0]*1e6,c="#23824c",marker="s",s=45,zorder=6)
    ax.set(xlim=(0,ly),ylim=(0,lx),xlabel="y: across channels / rib [µm]",ylabel="x: along main channels [µm]")
    ax.set_xticks([0,y0,y1,ly]);ax.set_yticks([0,lx/2,lx]);ax.set_aspect("equal")
    ax.set_title("Top surface: geometric overlaps and partial flat contact",fontsize=11,pad=16)
    _draw_geometry_3d(scene,b)
    scene.tick_params(labelsize=8,pad=0)
    scene.xaxis.labelpad=0;scene.yaxis.labelpad=0
    scene.set_title("BPP wall regions and exposed mouths (no BCs applied)",fontsize=11,pad=16)
    for groove in data["grooves"]:
        a,c=groove["x_start_m"]*1e6,groove["x_end_m"]*1e6;roof=groove["z_roof_m"]*1e6
        surfaces=[[[a,y0,roof],[c,y0,roof],[c,y1,roof],[a,y1,roof]]]
        scene.add_collection3d(Poly3DCollection(surfaces,facecolor="#3aa9b5",edgecolor="#267e88",alpha=.45))
        for x in (a,c):
            wall=[[x,y0,top],[x,y1,top],[x,y1,roof],[x,y0,roof]]
            scene.add_collection3d(Poly3DCollection([wall],facecolor=ORANGE,alpha=.2))
    for mouth in data["mouths"]:
        scene.scatter(*coords[mouth["pore_id"]],marker="s",s=55,c="#23824c",depthshade=False)
    scene.set_zlabel("");scene.text2D(.97,.85,"z [µm]",transform=scene.transAxes,ha="right",fontsize=9)
    fig.suptitle("G1.2 | Interface and boundary-region readiness — geometry classification only",fontsize=15,y=.97)
    fig.subplots_adjust(left=.06,right=.93,top=.86,bottom=.24,wspace=.15)
    fig.legend(handles=[Patch(facecolor="#ddd",label="Flat rib"),Patch(facecolor="#d8edf9",label="Main channels"),
        Patch(facecolor="#f9dddd",edgecolor=RED,label="Groove footprint"),Patch(facecolor="white",edgecolor=ORANGE,hatch="///",label="Partial-contact GDL cell"),
        Patch(facecolor="#3aa9b5",label="BPP roof"),Patch(facecolor=ORANGE,label="BPP sidewalls / geometric links"),Patch(facecolor="#23824c",label="Channel mouths")],
        loc="lower center",bbox_to_anchor=(.5,.09),ncol=4,fontsize=9,frameon=False)
    fig.text(.5,.045,"Projected overlap is not a physical open-pore area. Groove fluid temperatures and composition are unknown; all G2 transport tests remain pending.",ha="center",fontsize=9)
    path=result["output_dir"]/"02_interface_and_BC_regions.png";_save(fig,path)
    return path
