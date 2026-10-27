"""Stage 7e-2 diagnostics: uniform geometry and post-processing of the shared pipeline.

No 2D physics solver: run_main_case_stepwise performs the production reduced
two-Fourier/three-vapor predictor/corrector sequence unchanged.
"""
from copy import deepcopy
import csv
import json
from pathlib import Path

import numpy as np
import openpnm as op

from ..config import load_main_config
from ..geometry import build_geometry
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL
from ..pipeline import run_main_case_stepwise
from ..steps.network_creation import label_structured_network
from ..steps.heat_transfer import _effective_lattice_thermal_conductance, _thermal_settings

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/reduced_2d_diagnostics_config.json"


def uniform_diagnostic_network(config, geometry, setup):
    """Geometry-only factory; reuse production label and OpenPNM conduit models."""
    shape=[setup[f"n{a}"] for a in "xyz"]
    spacing=[setup[f"d{a}_m"] for a in "xyz"]
    pn=op.network.Cubic(shape=shape,spacing=spacing,connectivity=6)
    nominal=float(config["network"]["mu_log_m"])
    diameter=min(nominal,float(config["network"]["max_diameter_fraction_of_min_spacing"])*min(spacing))
    pn["pore.diameter"]=diameter
    delta=np.abs(pn["pore.coords"][pn.conns[:,1]]-pn["pore.coords"][pn.conns[:,0]])
    axes=np.argmax(delta,axis=1)
    factors=np.asarray(config["network"]["throat_diameter_factors_by_axis"])
    nominal_throat_factor=float(op.models.collections.geometry.spheres_and_cylinders["throat.diameter"]["factor"])
    pn["throat.diameter"]=diameter*nominal_throat_factor*float(config["network"]["throat_diameter_factor"])*factors[axes]
    # Geometry models only; no random pore size/seed model is attached.
    collection=deepcopy(op.models.collections.geometry.spheres_and_cylinders)
    for key in ("pore.seed","pore.max_size","pore.diameter","throat.max_size","throat.diameter"):
        collection.pop(key,None)
    pn.add_model_collection(collection)
    pn.regenerate_models()
    return label_structured_network(pn,geometry,setup)


def solve_case(config_path=CONFIG, *, output_root=None, case_name="reference", current_density=None, in_plane_k=None):
    cfg=load_main_config(config_path)
    directory=Path(output_root) if output_root is not None else ROOT/cfg["output"]["directory"]
    overrides={"project":{"case_name":case_name},"output":{"directory":str(directory)}}
    if in_plane_k is not None:
        overrides["thermal"]={"effective_thermal_conductivity_in_plane_w_per_m_k":float(in_plane_k)}
    point=deepcopy(cfg["manual_operating_point"])
    point["case_id"]=case_name
    if current_density is not None:
        point["current_density_a_per_m2"]=float(current_density)
    bundle=run_main_case_stepwise(config_path,config_overrides=overrides,
        operating_point_override=point,enable_case_plots=False,network_factory=uniform_diagnostic_network)
    return bundle


def reference_fields(bundle):
    """Extract actual solved fields; reconstruct throat rates from constitutive G*delta."""
    pn=bundle["case_bundle"]["network"]
    meta=bundle["case_bundle"]["meta"]
    states=bundle["reduced_diagnostic_states"]
    dry,wet,final=(states[k] for k in ("dry_predictor","saturated_predictor","latent_corrected"))
    conns=pn["throat.conns"]
    coords=pn["pore.coords"]
    delta=coords[conns[:,1]]-coords[conns[:,0]]
    axis=np.argmax(np.abs(delta),axis=1)
    settings=_thermal_settings(bundle["config"],bundle["boundary_conditions"])
    thermal_g=_effective_lattice_thermal_conductance(pn,settings,geometry_mode="structured_cubic",resolved_geometry=meta["resolved_geometry"])
    # Evaluate the same predictor property models on a separate phase.
    # OpenPNM array properties can alias the returned vapor bundle, so never
    # regenerate the production final phase merely to draw predictor fluxes.
    from ..steps.case_setup import _add_reduced_h2o_vapor_transport_properties
    from ..steps.vapor_diffusion import _apply_reduced_stagnant_film_conductance_model
    case=bundle["case_bundle"]
    predictor_air=op.phase.Phase(network=pn)
    predictor_air["pore.temperature"]=dry["temperature_k"].copy()
    predictor_air["pore.pressure"]=np.asarray(case["air"]["pore.pressure"]).copy()
    _add_reduced_h2o_vapor_transport_properties(predictor_air,pn)
    predictor_air.regenerate_models()
    _apply_reduced_stagnant_film_conductance_model(bundle["config"],{**case,"air":predictor_air})
    vapor_g=np.asarray(predictor_air["throat.stagnant_film_diffusive_conductance"]).copy()
    heat_rate=thermal_g*(dry["temperature_k"][conns[:,0]]-dry["temperature_k"][conns[:,1]])
    vapor_rate=vapor_g*(dry["log_stagnant_gas_mole_fraction"][conns[:,1]]-dry["log_stagnant_gas_mole_fraction"][conns[:,0]])
    return {"network":pn,"meta":meta,"dry":dry,"wet":wet,"final":final,
            "delta_T":states["derived_differences"]["delta_temperature_latent_k"],
            "axis":axis,"midpoint":coords[conns].mean(axis=1),"thermal_conductance":thermal_g,
            "vapor_conductance":vapor_g,"heat_rate":heat_rate,"vapor_rate":vapor_rate}


def _csv(path,columns):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream);writer.writerow(columns);writer.writerows(zip(*columns.values()))


def export_case(bundle,fields):
    folder=Path(bundle["output_dir"])
    pn,meta=fields["network"],fields["meta"]
    coords=pn["pore.coords"]
    geometry=meta["resolved_geometry"]
    dry,wet,final=(fields[k] for k in ("dry","wet","final"))
    rib=np.asarray(pn["pore.rib"],dtype=bool)
    _csv(folder/"pores.csv",{"pore_index":np.arange(pn.Np),"lateral_y_m":coords[:,1],"z_m":coords[:,2],
        "y_over_L":coords[:,1]/geometry["ly_m"],"z_over_L_GDL":coords[:,2]/geometry["lz_m"],
        "region":np.where(rib,"rib","channel"),"pore_diameter_m":pn["pore.diameter"],
        "T_predictor_k":dry["temperature_k"],"x_H2O_dry":dry["h2o_mole_fraction"],
        "c_H2O_dry_mol_per_m3":dry["h2o_vapor_concentration_mol_per_m3"],"X_B_dry":dry["log_stagnant_gas_mole_fraction"],
        "RH_dry":dry["relative_humidity"],"eq16_nucleation":wet["eq16_nucleation_site_mask"],
        "eq17_interface":wet["eq17_interface_mask"],"RH_post_nucleation":wet["relative_humidity"],
        "eq17_rate_predictor_mol_per_s":wet["eq17_liquid_phase_change_rate_mol_per_s"],
        "latent_heat_source_w":wet["latent_heat_source_w"],"delta_T_latent_k":fields["delta_T"],
        "T_corrected_k":final["temperature_k"],"RH_corrected":final["relative_humidity"],
        "eq17_rate_corrected_mol_per_s":final["eq17_liquid_phase_change_rate_mol_per_s"]})
    conns=pn["throat.conns"]
    _csv(folder/"throats.csv",{"throat_index":np.arange(pn.Nt),"pore_i":conns[:,0],"pore_j":conns[:,1],
        "orientation":np.array(["x","y","z"])[fields["axis"]],"midpoint_y_m":fields["midpoint"][:,1],
        "midpoint_z_m":fields["midpoint"][:,2],"throat_diameter_m":pn["throat.diameter"],
        "vapor_conductance_mol_per_s":fields["vapor_conductance"],"vapor_rate_i_to_j_mol_per_s":fields["vapor_rate"],
        "thermal_conductance_w_per_k":fields["thermal_conductance"],"heat_rate_i_to_j_w":fields["heat_rate"]})


def conservation_metrics(bundle,f):
    """Boundary balances from actual stored states and their conduit rates."""
    conns=f["network"]["throat.conns"]
    count=f["network"].Np
    meta=f["meta"]
    generation=bundle["vapor_bundle"]["generated_water_rate_mol_per_s"]
    states={}
    wet_mask=f["wet"]["eq16_nucleation_site_mask"]
    wet_g=f["vapor_conductance"].copy()
    wet_g[wet_mask[conns[:,0]] & wet_mask[conns[:,1]]]=0.
    for name,g in (("dry",f["vapor_conductance"]),("wet",wet_g),
                   ("final",bundle["vapor_bundle"]["throat.stagnant_film_diffusive_conductance"])):
        state=f[name]
        xb=state["log_stagnant_gas_mole_fraction"]
        flow=g*(xb[conns[:,1]]-xb[conns[:,0]])
        outward=np.zeros(count)
        np.add.at(outward,conns[:,0],flow);np.add.at(outward,conns[:,1],-flow)
        outlet=-float(outward[meta["top_channel"]].sum())
        net=0. if name=="dry" else float(state["eq17_liquid_phase_change_rate_mol_per_s"].sum())
        states[name]={"generation_mol_per_s":generation,"outlet_mol_per_s":outlet,
            "net_liquid_rate_mol_per_s":net,"residual_mol_per_s":generation-outlet-net}
    heat_outward=np.zeros(count)
    np.add.at(heat_outward,conns[:,0],f["heat_rate"])
    np.add.at(heat_outward,conns[:,1],-f["heat_rate"])
    external=bundle["heat_bundle"]["applied_heat_rate_w"]
    states["heat_predictor"]={"external_w":external,"rib_removal_w":-float(heat_outward[meta["top_rib"]].sum()),
                             "residual_w":external+float(heat_outward[meta["top_rib"]].sum())}
    states["heat_corrected"]={k:bundle["heat_bundle"][k] for k in
        ("applied_heat_rate_w","latent_heat_rate_w","total_heat_input_w","top_heat_removal_rate_w","energy_balance_residual_w")}
    return states


def reference_checks(bundle,f):
    """Evaluate lateral directions and coupled feedback, not mere convergence."""
    pn,meta=f["network"],f["meta"]
    dry,wet,final=(f[k] for k in ("dry","wet","final"))
    conns=pn["throat.conns"]
    is_rib=np.asarray(pn["pore.rib"],dtype=bool)
    across=(is_rib[conns[:,0]]!=is_rib[conns[:,1]]) & (f["axis"]==1)
    # Positive oriented crossing means rib -> channel.
    rib_to_channel=np.where(is_rib[conns[:,0]],1.,-1.)
    heat_toward_rib=float(np.sum(-rib_to_channel[across]*f["heat_rate"][across]))
    vapor_toward_channel=float(np.sum(rib_to_channel[across]*f["vapor_rate"][across]))
    rows=[]
    def add(name,expected,observed,metrics,passed):
        rows.append({"check":name,"expected_physical_behavior":expected,"observed_behavior":observed,
                     "quantitative_metric":metrics,"pass_fail":"PASS" if passed else "FAIL"})
    add("lateral_heat_redistribution","Heat generated under channels travels laterally toward the rib sink",
        "Net channel-to-rib crossing heat measured on both region boundaries",{"net_channel_to_rib_w":heat_toward_rib},heat_toward_rib>0)
    add("lateral_vapor_redistribution","Vapor generated under rib travels laterally toward channels",
        "Net rib-to-channel crossing vapor measured on both region boundaries",{"net_rib_to_channel_mol_per_s":vapor_toward_channel},vapor_toward_channel>0)
    c_total=bundle["boundary_conditions"]["total_pressure_pa"]/(8.31446261815324*dry["temperature_k"])
    pressure_from_state=dry["h2o_vapor_concentration_mol_per_m3"]*8.31446261815324*dry["temperature_k"]
    rh_from_state=pressure_from_state/dry["saturation_pressure_pa"]
    rh_error=float(np.max(np.abs(dry["relative_humidity"]-rh_from_state)))
    add("coupled_T_vapor_RH","RH reflects local H2O content and local predictor saturation pressure",
        "Local coupled RH consistency and under-rib/channel contrast reported",
        {"max_RH_reconstruction_error":rh_error,"rib_mean_dry_RH":float(dry["relative_humidity"][is_rib].mean()),
         "channel_mean_dry_RH":float(dry["relative_humidity"][~is_rib].mean()),
         "rib_mean_x_H2O":float(dry["h2o_mole_fraction"][is_rib].mean()),
         "channel_mean_x_H2O":float(dry["h2o_mole_fraction"][~is_rib].mean()),
         "rib_mean_T_k":float(dry["temperature_k"][is_rib].mean()),"channel_mean_T_k":float(dry["temperature_k"][~is_rib].mean())},
         rh_error<1e-9 and np.allclose(dry["h2o_vapor_concentration_mol_per_m3"],dry["h2o_mole_fraction"]*c_total))
    eligible=np.ones(pn.Np,dtype=bool)
    eligible[np.union1d(meta["bottom_face"],meta["top_channel"])]=False
    sites=wet["eq16_nucleation_site_mask"]
    interface=wet["eq17_interface_mask"]
    rate=wet["eq17_liquid_phase_change_rate_mol_per_s"]
    zero_outside=bool(np.all(rate[~interface]==0))
    add("spatial_Eq16_Eq17_response","Sites follow coupled dry supersaturation; Eq.17 activity is confined to gas-accessible interfaces",
        "Nucleation locations and equilibrium-constrained interface activity compared",
        {"nucleation_count":int(sites.sum()),"interface_count":int(interface.sum()),
         "outside_interface_nonzero_rate_count":int(np.count_nonzero(rate[~interface])),
         "gross_condensation_mol_per_s":float(np.maximum(rate,0).sum()),"gross_evaporation_mol_per_s":float(np.maximum(-rate,0).sum()),
         "interface_RH_max_error":float(np.max(np.abs(wet["relative_humidity"][interface]-1))) if interface.any() else 0},
        np.array_equal(sites,(dry["relative_humidity"]>1)&eligible) and interface.any() and zero_outside and np.allclose(wet["relative_humidity"][interface],1,atol=1e-9))
    positive=rate>0
    latent=wet["latent_heat_source_w"]
    delta=f["delta_T"]
    delta_rate=final["eq17_liquid_phase_change_rate_mol_per_s"]-rate
    # Re-evaluate the RH tendency at frozen predictor composition using the
    # corrected saturation pressure; actual RH is separately exported because
    # the vapor field is re-solved and interfaces are again saturated.
    frozen_RH=wet["h2o_mole_fraction"]*bundle["boundary_conditions"]["total_pressure_pa"]/final["saturation_pressure_pa"]
    add("latent_heat_feedback","Condensation releases heat; warming reduces frozen-composition RH tendency; re-solved rates may redistribute",
        "Local source signs, temperature response, RH tendency, and corrected rates reported",
        {"latent_power_w":float(latent.sum()),"delta_T_min_k":float(delta.min()),"delta_T_max_k":float(delta.max()),
         "warming_condensing_interface_count":int(np.count_nonzero(positive & (delta>0))),
         "condensing_interface_count":int(positive.sum()),
         "delta_net_phase_change_mol_per_s":float(delta_rate.sum()),
         "predictor_gross_condensation_mol_per_s":float(np.maximum(rate,0).sum()),
         "corrected_gross_condensation_mol_per_s":float(np.maximum(final["eq17_liquid_phase_change_rate_mol_per_s"],0).sum()),
         "predictor_gross_evaporation_mol_per_s":float(np.maximum(-rate,0).sum()),
         "corrected_gross_evaporation_mol_per_s":float(np.maximum(-final["eq17_liquid_phase_change_rate_mol_per_s"],0).sum()),
         "cooling_evaporating_interface_count":int(np.count_nonzero((rate<0)&(delta<0))),
         "evaporating_interface_count":int(np.count_nonzero(rate<0)),
         "delta_actual_RH_min":float(np.min(final["relative_humidity"]-wet["relative_humidity"])),
         "delta_actual_RH_max":float(np.max(final["relative_humidity"]-wet["relative_humidity"]))},
        positive.any() and np.all(latent[positive]>0) and np.all(delta[positive]>0) and
        np.all(frozen_RH[positive]<wet["relative_humidity"][positive]) and np.any(delta_rate[interface]!=0))
    return rows


def case_metrics(bundle,f):
    dry,wet,final=(f[k] for k in ("dry","wet","final"))
    y=f["network"]["pore.coords"][:,1]
    rib=np.asarray(f["network"]["pore.rib"],dtype=bool)
    return {"current_density_a_per_m2":bundle["boundary_conditions"]["current_density_a_per_m2"],
        "in_plane_k_w_per_m_k":bundle["config"]["thermal"]["effective_thermal_conductivity_in_plane_w_per_m_k"],
        "max_dry_RH":float(dry["relative_humidity"].max()),"supersaturated_pore_fraction":float(np.mean(dry["relative_humidity"]>1)),
        "nucleation_count":int(wet["eq16_nucleation_site_mask"].sum()),
        "predictor_condensation_mol_per_s":float(np.maximum(wet["eq17_liquid_phase_change_rate_mol_per_s"],0).sum()),
        "corrected_condensation_mol_per_s":float(np.maximum(final["eq17_liquid_phase_change_rate_mol_per_s"],0).sum()),
        "lateral_temperature_contrast_k":float(np.max([np.ptp(dry["temperature_k"][f["meta"]["Iz"]==layer]) for layer in np.unique(f["meta"]["Iz"])])),
        "channel_minus_rib_mean_T_k":float(dry["temperature_k"][~rib].mean()-dry["temperature_k"][rib].mean()),
        "mass_balance_final_mol_per_s":float(bundle["vapor_bundle"]["vapor_mass_balance_error_mol_per_s"]),
        "heat_balance_final_w":float(bundle["heat_bundle"]["energy_balance_residual_w"])}


def run_diagnostics(config_path=CONFIG,output_dir=None,*,make_plots=True):
    cfg=load_main_config(config_path)
    output=Path(output_dir) if output_dir is not None else ROOT/cfg["output"]["directory"]
    reference=solve_case(config_path,output_root=output)
    f=reference_fields(reference)
    export_case(reference,f)
    checks=reference_checks(reference,f)
    current=[];conductivity=[]
    j0=reference["boundary_conditions"]["current_density_a_per_m2"]
    k0=cfg["thermal"]["effective_thermal_conductivity_in_plane_w_per_m_k"]
    for j in cfg["diagnostics_2d"]["current_densities_a_per_m2"]:
        b=reference if j==j0 else solve_case(config_path,output_root=output/"current_density_response",case_name=f"j_{j:g}",current_density=j)
        fields=f if b is reference else reference_fields(b)
        export_case(b,fields)
        current.append({"parameter":j,"bundle":b,"fields":fields,"metrics":case_metrics(b,fields)})
    for factor in cfg["diagnostics_2d"]["in_plane_conductivity_factors"]:
        k=k0*factor
        b=reference if k==k0 else solve_case(config_path,output_root=output/"in_plane_conductivity_response",case_name=f"k_{k:g}",in_plane_k=k)
        fields=f if b is reference else reference_fields(b)
        export_case(b,fields)
        conductivity.append({"parameter":k,"bundle":b,"fields":fields,"metrics":case_metrics(b,fields)})
    jmetrics=[r["metrics"] for r in current]
    kmetrics=[r["metrics"] for r in conductivity]
    monotonic=all(np.all(np.diff([m[name] for m in jmetrics])>=0) for name in ("max_dry_RH","nucleation_count","predictor_condensation_mol_per_s"))
    checks.append({"check":"current_density_response","expected_physical_behavior":"Increasing j increases supersaturation/nucleation/condensation in the coupled solution",
        "observed_behavior":"Water and heat sources both vary with j at fixed eta; actual coupled ordering evaluated",
        "quantitative_metric":jmetrics,"pass_fail":"PASS" if monotonic else "FAIL"})
    lateral=np.array([m["lateral_temperature_contrast_k"] for m in kmetrics])
    checks.append({"check":"in_plane_conductivity_response","expected_physical_behavior":"Higher lateral conductivity reduces channel/rib temperature contrast",
        "observed_behavior":"Only k_in_plane varied; k_through_plane, source and BCs fixed",
        "quantitative_metric":kmetrics,"pass_fail":"PASS" if np.all(np.diff(lateral)<0) else "FAIL"})
    paths=[]
    if make_plots:
        from ..plotting.coupled_physics_2d import plot_reference,plot_response
        paths.extend(plot_reference(reference,f,output/"reference"))
        paths.extend(plot_response(current,output/"current_density_response","current"))
        paths.extend(plot_response(conductivity,output/"in_plane_conductivity_response","conductivity"))
    summary={"stage":"7e-2","shape":[1,30,20],"lateral_axis":"y","geometry":f["meta"]["resolved_geometry"],
        "rib_channel_columns":[len(f["meta"]["top_channel_left"]),len(f["meta"]["top_rib"]),len(f["meta"]["top_channel_right"])],
        "pore_diameter_m":float(f["network"]["pore.diameter"][0]),
        "throat_diameters_m":np.unique(f["network"]["throat.diameter"]).tolist(),
        "solver_calls":reference["reduced_diagnostic_states"]["solver_call_count"],
        "boundary_conditions":reference["boundary_conditions"],
        "conservation":conservation_metrics(reference,f),
        "interpretation_notes":[
            "Unused x dimension represents one original 40 um control-volume strip; lateral width and GDL thickness are unchanged.",
            "Throat diameter uses the existing OpenPNM collection nominal factor (0.5), with existing y/z directional factors. No random sizes are sampled.",
            "Internal wet pores are numerical gas anchors, masked in post-interface RH maps; no liquid inventory is predicted.",
            "Simultaneous condensation and evaporation are possible in the initial equilibrium-site topology. Gross rates and signed net are distinct.",
            "Latent heating changes the re-solved vapor field. Actual RH can rise in some pores; gas interfaces remain constrained to saturation.",
            "Reference gross condensation is source-limited and stays nearly unchanged after correction; evaporation increases and net liquid gain decreases. This is reported, not forced to follow a gross-condensation trend."],
        "checks":checks,"plots":paths,"all_physical_checks_passed":all(r["pass_fail"]=="PASS" for r in checks)}
    (output/"physical_response_summary_2d.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    with (output/"physical_response_summary_2d.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(checks[0]));writer.writeheader()
        for row in checks: writer.writerow({**row,"quantitative_metric":json.dumps(row["quantitative_metric"])})
    return {"reference":reference,"fields":f,"current":current,"conductivity":conductivity,"summary":summary,"output_dir":output}


if __name__=="__main__":
    print(json.dumps(run_diagnostics()["summary"],indent=2))
