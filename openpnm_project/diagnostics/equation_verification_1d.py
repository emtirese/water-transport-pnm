"""Stage 7e-1 orchestration and analytical references; no dimensional physics solver.

All physical solves call the existing project modules. Analytical chain
references below are verification oracles only, never inputs to a solver.
The column represents one original xy control volume, with refined z.
"""
from __future__ import annotations

import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import openpnm as op

from ..config import load_main_config
from ..geometry import build_geometry, resolve_structured_geometry
from ..steps.case_setup import setup_case
from ..steps.heat_transfer import solve_heat_transfer, _effective_lattice_thermal_conductance, _thermal_settings
from ..steps.operating_point_boundary_conditions import derive_boundary_conditions_from_operating_point
from ..steps.reduced_latent_heat import reduced_latent_heat_source
from ..steps.reduced_nucleation import detect_reduced_nucleation
from ..steps.reduced_saturation_pressure import reduced_antoine_saturation_pressure_at_temperature
from ..steps.relative_humidity import compute_relative_humidity
from ..steps.vapor_diffusion import solve_vapor_diffusion

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/reduced_1d_diagnostics_config.json"


def make_column(region: str, config_path: str | Path = CONFIG):
    """Deterministic uniform geometry only; retain shared phase/BC construction."""
    if region not in {"channel", "rib"}:
        raise ValueError("region must be channel or rib")
    cfg = load_main_config(config_path)
    reference = load_main_config(Path(config_path).parent / cfg["diagnostics_1d"]["reference_config"])
    original = resolve_structured_geometry(reference, build_geometry(reference))
    # One original xy control volume, not the full 3D electrode area fed into
    # a single microscopic gas conduit. Refinement changes z only.
    geom = deepcopy(build_geometry(reference))
    geom.update(layout="single_channel_rib", channel_length_m=original["dx_m"],
                channel_width_m=original["dy_m"] if region == "channel" else 0.,
                rib_width_m=original["dy_m"] if region == "rib" else 0.)
    cfg["geometry"] = geom
    resolved = resolve_structured_geometry(cfg, geom)
    spacing = [resolved[f"d{axis}_m"] for axis in "xyz"]
    nominal = float(reference["network"]["mu_log_m"])
    diameter = min(nominal, float(reference["network"]["max_diameter_fraction_of_min_spacing"]) * min(spacing))
    throat_diameter = diameter * float(reference["network"]["throat_diameter_factor"]) * float(reference["network"]["throat_diameter_factors_by_axis"][2])
    pn = op.network.Cubic(shape=[resolved[f"n{a}"] for a in "xyz"], spacing=spacing, connectivity=6)
    pn["pore.diameter"] = diameter
    pn["throat.diameter"] = throat_diameter
    # Exact OpenPNM geometry used by the production property setup.
    pn.add_model(propname="throat.length", model=op.models.geometry.throat_length.spheres_and_cylinders)
    coords = np.asarray(pn["pore.coords"])
    top, bottom = np.array([pn.Np - 1]), np.array([0])
    empty = np.array([], dtype=int)
    meta = {"geometry": geom, "resolved_geometry": resolved, "bottom_face": bottom, "top_face": top,
            "top_channel": top if region == "channel" else empty,
            "top_rib": top if region == "rib" else empty,
            "Nx": resolved["nx"], "Ny": resolved["ny"], "Nz": resolved["nz"],
            "Ix": np.zeros(pn.Np, dtype=int), "Iy": np.zeros(pn.Np, dtype=int),
            "Iz": np.arange(pn.Np), "x_user": coords[:, 0], "y_user": coords[:, 1], "z_user": coords[:, 2]}
    case = setup_case(cfg, {"network": pn, "meta": meta})
    case["model_route"] = {"active_mode": "reduced_aghighi_2017"}
    bc = derive_boundary_conditions_from_operating_point(cfg, cfg["manual_operating_point"])
    case["latest_fourier_temperature_field_k"] = np.full(pn.Np, bc["temperature_k"])
    return cfg, case, bc


def _vapor(cfg, case, bc, wet=None):
    vapor = solve_vapor_diffusion(cfg, case, bc, wet_pore_mask=wet)
    rh = compute_relative_humidity(cfg, case, bc, vapor,
        {"pore_temperature_k": case["latest_fourier_temperature_field_k"]})
    return vapor, rh


def _chain_temperature(conductance, source, top_temperature):
    """Analytical discrete 1D resistance sum with prescribed pore sources."""
    edge_heat = np.cumsum(source)[:-1]
    return top_temperature + np.r_[np.cumsum((edge_heat / conductance)[::-1])[::-1], 0.]


def channel_vapor_diagnostic(config_path=CONFIG):
    cfg, case, bc = make_column("channel", config_path)
    pn = case["network"]
    dry, rh = _vapor(cfg, case, bc)
    g = np.asarray(dry["throat.stagnant_film_diffusive_conductance_dry"]).copy()
    xb = np.asarray(dry["pore.stagnant_gas_log_mole_fraction"])
    generation = dry["generated_water_rate_mol_per_s"]
    reference_xb = xb[-1] - generation * np.r_[np.cumsum((1 / g)[::-1])[::-1], 0.]
    conns = pn["throat.conns"]
    edge_rate = g * (xb[conns[:, 1]] - xb[conns[:, 0]])
    # Independent Eq. 2/3 oracle from the production segment lengths/diameters.
    cD = np.asarray(case["air"]["pore.stagnant_film_transport_coefficient"])
    ctDt = np.asarray(case["air"]["throat.stagnant_film_transport_coefficient"])
    diameter = np.column_stack([pn["pore.diameter"][conns[:, 0]], pn["throat.diameter"], pn["pore.diameter"][conns[:, 1]]])
    coefficients = np.column_stack([cD[conns[:, 0]], ctDt, cD[conns[:, 1]]])
    segment_g = coefficients * diameter**2 / pn["throat.conduit_lengths"]
    g_reference = 1 / np.sum(1 / segment_g, axis=1)
    nucleation = detect_reduced_nucleation(case, rh, dry)
    wet, post_rh = _vapor(cfg, case, bc, nucleation["wet_pore_mask_for_vapor"])

    # Controlled Eq.17 signs: same physical source/channel BC implementations.
    # j=0 is an explicit diagnostic operating point; the reservoir remains at
    # reference RH/T/P. Only the prescribed subsystem temperature is varied.
    point = deepcopy(cfg["manual_operating_point"])
    point["current_density_a_per_m2"] = 0.
    zero_bc = derive_boundary_conditions_from_operating_point(cfg, point)
    target = zero_bc["channel_water_vapor_partial_pressure_pa"]
    lo, hi = 273.15, zero_bc["temperature_k"]
    for _ in range(60):  # Invert the existing saturation property, not a new correlation.
        mid = .5 * (lo + hi)
        if reduced_antoine_saturation_pressure_at_temperature(mid) < target:
            lo = mid
        else:
            hi = mid
    dew = .5 * (lo + hi)
    # Known-temperature supersaturation case with the original j and channel
    # reservoir: exercise Eq.16 -> existing wet-mask Eq.17 without heat coupling.
    case["latest_fourier_temperature_field_k"] = np.full(pn.Np, dew - 2.)
    cold_dry, cold_rh = _vapor(cfg, case, bc)
    cold_sites = detect_reduced_nucleation(case, cold_rh, cold_dry)
    cold_wet, cold_post_rh = _vapor(cfg, case, bc, cold_sites["wet_pore_mask_for_vapor"])
    cold = {"dry": cold_dry, "dry_rh": cold_rh, "nucleation": cold_sites,
            "wet": cold_wet, "post_rh": cold_post_rh, "temperature_k": dew - 2.}
    sign_cases = {}
    mask = np.zeros(pn.Np, dtype=bool)
    mask[pn.Np // 2] = True
    for label, offset in (("condensation", -2.), ("equilibrium", 0.), ("evaporation", 2.)):
        case["latest_fourier_temperature_field_k"] = np.full(pn.Np, dew + offset)
        value, state_rh = _vapor(cfg, case, zero_bc, mask)
        pore = pn.Np // 2
        resistance_to_channel = np.sum(1 / value["throat.stagnant_film_diffusive_conductance"][pore:])
        xstar = float(value["interface_equilibrium_log_stagnant_mole_fraction"][0])
        xchannel = value["transport_property_metadata"]["channel_log_stagnant_mole_fraction"]
        expected_rate = (xstar - xchannel) / resistance_to_channel
        sign_cases[label] = {"vapor": value, "rh": state_rh, "temperature_k": dew + offset,
                             "analytical_rate_mol_per_s": expected_rate}
    case["latest_fourier_temperature_field_k"] = np.full(pn.Np, bc["temperature_k"])
    # Restore phase properties to the reported reference state.
    _vapor(cfg, case, bc, nucleation["wet_pore_mask_for_vapor"])
    return {"config": cfg, "case": case, "bc": bc, "dry": dry, "dry_rh": rh,
            "nucleation": nucleation, "wet": wet, "post_rh": post_rh,
            "analytical_xb": reference_xb, "conductance": g, "analytical_conductance": g_reference,
            "segment_conductance": segment_g, "edge_rate": edge_rate, "sign_cases": sign_cases, "cold_nucleation": cold,
            "sign_case_boundary_conditions": zero_bc,
            "metrics": {"max_xb_error": float(np.max(np.abs(xb - reference_xb))),
                        "conductance_relative_error": float(np.max(np.abs(g / g_reference - 1))),
                        "series_resistance": float(np.sum(1 / g)),
                        "max_edge_rate_error_mol_per_s": float(np.max(np.abs(edge_rate - generation))),
                        "dry_mass_balance_residual_mol_per_s": dry["vapor_mass_balance_error_mol_per_s"],
                        "wet_mass_balance_residual_mol_per_s": wet["vapor_mass_balance_error_mol_per_s"],
                        "accepted_nucleation_pores": np.flatnonzero(nucleation["pore.nucleation_site"]).tolist(),
                        "cold_accepted_nucleation_pores": np.flatnonzero(cold_sites["pore.nucleation_site"]).tolist(),
                        "cold_temperature_k": dew - 2.,
                        "reference_prescribed_temperature_k": bc["temperature_k"],
                        "reference_pressure_pa": bc["total_pressure_pa"],
                        "reference_current_density_a_per_m2": bc["current_density_a_per_m2"],
                        "diffusivity_min_m2_per_s": float(np.min(case["air"]["pore.h2o_vapor_diffusivity"])),
                        "diffusivity_max_m2_per_s": float(np.max(case["air"]["pore.h2o_vapor_diffusivity"])),
                        "cold_supersaturated_bottom_source_boundary_count": cold_sites["supersaturated_bottom_source_boundary_pore_count"],
                        "cold_supersaturated_channel_boundary_count": cold_sites["supersaturated_channel_boundary_pore_count"],
                        "cold_interface_count": int(len(cold_wet["interface_pores"])),
                        "cold_post_site_RH_max_error": float(np.max(np.abs(cold_post_rh["pore_relative_humidity"][cold_sites["pore.nucleation_site"]]-1.))),
                        "cold_wet_mass_balance_residual_mol_per_s": cold_wet["vapor_mass_balance_error_mol_per_s"],
                        "eq17_sign_analytical_error_mol_per_s": {k: v["vapor"]["total_liquid_phase_change_rate_mol_per_s"]-v["analytical_rate_mol_per_s"] for k,v in sign_cases.items()},
                        "eq17_sign_rates_mol_per_s": {k: v["vapor"]["total_liquid_phase_change_rate_mol_per_s"] for k, v in sign_cases.items()}}}


def rib_thermal_diagnostic(config_path=CONFIG):
    cfg, case, bc = make_column("rib", config_path)
    pn = case["network"]
    base = solve_heat_transfer(cfg, case, bc)
    settings = _thermal_settings(cfg, bc)
    g = _effective_lattice_thermal_conductance(pn, settings, geometry_mode="structured_cubic",
        resolved_geometry=case["meta"]["resolved_geometry"])
    source = np.zeros(pn.Np)
    source[0] = base["applied_heat_rate_w"]
    reference = _chain_temperature(g, source, base["rib_plate_temperature_k"])
    runs = {}
    for name, sign in (("condensation", 1.), ("evaporation", -1.), ("zero", 0.)):
        rates = np.zeros(pn.Np)
        rates[pn.Np // 2] = sign * float(cfg["diagnostics_1d"]["latent_test_rate_mol_per_s"])
        latent = reduced_latent_heat_source(cfg, rates, n_pores=pn.Np)
        heat = solve_heat_transfer(cfg, case, bc, pore_heat_source_w=latent["pore.latent_heat_source_w"])
        exact = _chain_temperature(g, source + latent["pore.latent_heat_source_w"], base["rib_plate_temperature_k"])
        runs[name] = {"rate": rates, "latent": latent, "heat": heat, "analytical_temperature": exact}
    return {"config": cfg, "case": case, "bc": bc, "base": base, "conductance": g,
            "external_source": source, "analytical_temperature": reference, "latent_runs": runs,
            "metrics": {"max_temperature_error_k": float(np.max(np.abs(base["pore_temperature_k"] - reference))),
                "heat_balance_residual_w": base["energy_balance_residual_w"],
                "latent_temperature_error_k": {k: float(np.max(np.abs(v["heat"]["pore_temperature_k"] - v["analytical_temperature"]))) for k, v in runs.items()},
                "latent_heat_balance_residual_w": {k: v["heat"]["energy_balance_residual_w"] for k, v in runs.items()}}}


def _write_csv(path, columns):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(zip(*columns.values()))


def _plot(path, z, series, ylabel, *, reference=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, values in series.items():
        ax.plot(z * 1e6, values, "o-", markersize=4, label=label)
    if reference is not None:
        ax.plot(z * 1e6, reference, "k--", label="Analytical resistance reference")
    if ylabel == "Relative humidity":
        ax.axhline(1., color="black", linestyle=":", label="RH = 1")
    ax.set(xlabel="Through-plane z [µm]", ylabel=ylabel)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def run_diagnostics(config_path=CONFIG, output_dir=None, *, save_sanity_plots=False):
    """Run response experiments; retain numerical sanity checks as CSV/JSON.

    Old analytical-overlay plots are optional and live in ``sanity/``.
    The default notebook/output emphasizes physical input-response curves.
    """
    vapor, heat = channel_vapor_diagnostic(config_path), rib_thermal_diagnostic(config_path)
    output = Path(output_dir) if output_dir is not None else ROOT / vapor["config"]["diagnostics_1d"]["output_directory"]
    paths = []
    for region, result in (("channel_vapor", vapor), ("rib_thermal", heat)):
        folder = output / region
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "boundary_conditions.json").write_text(json.dumps(result["bc"], indent=2), encoding="utf-8")
        pn = result["case"]["network"]
        z = pn["pore.coords"][:, 2]
        L = result["case"]["meta"]["resolved_geometry"]["lz_m"]
        conns = pn["throat.conns"]
        zm = np.mean(z[conns], axis=1)
        pore = {"pore_index": np.arange(pn.Np), "z_m": z, "z_over_L_GDL": z / L,
                "pore_diameter_m": pn["pore.diameter"]}
        throat = {"throat_index": np.arange(pn.Nt), "z_midpoint_m": zm, "throat_diameter_m": pn["throat.diameter"]}
        def plot(name, x, series, label, reference=None):
            legacy = folder / name
            sanity = folder / "sanity"
            if legacy.is_file() or save_sanity_plots:
                sanity.mkdir(exist_ok=True)
            if legacy.is_file():
                legacy.replace(sanity / name)
            if not save_sanity_plots:
                return
            path = sanity / name
            _plot(path, x, series, label, reference=reference)
            paths.append(str(path))
        if region == "channel_vapor":
            dry, rh, wet = result["dry"], result["dry_rh"], result["wet"]
            pore.update(X_B=dry["pore.stagnant_gas_log_mole_fraction"], x_H2O=dry["pore.h2o_vapor_mole_fraction"],
                c_H2O_mol_per_m3=dry["pore_water_vapor_concentration_mol_per_m3"], RH=rh["pore_relative_humidity"],
                eq16_nucleation=result["nucleation"]["pore.nucleation_site"],
                eq16_rate_mol_per_s=result["nucleation"]["pore.eq16_nucleation_rate_change_mol_per_s"],
                eq17_liquid_phase_change_rate=wet["pore.liquid_phase_change_rate_mol_per_s"],
                post_X_B=wet["pore.stagnant_gas_log_mole_fraction"], post_RH=result["post_rh"]["pore_relative_humidity"],
                diffusivity_m2_per_s=result["case"]["air"]["pore.h2o_vapor_diffusivity"],
                analytical_X_B=result["analytical_xb"])
            cold=result["cold_nucleation"]
            cold_fields={"pore_index": np.arange(pn.Np), "z_m":z,
                "prescribed_temperature_k":np.full(pn.Np,cold["temperature_k"]),
                "RH_dry":cold["dry_rh"]["pore_relative_humidity"],
                "RH_post":cold["post_rh"]["pore_relative_humidity"],
                "nucleation_site":cold["nucleation"]["pore.nucleation_site"],
                "eq16_rate_mol_per_s":cold["nucleation"]["pore.eq16_nucleation_rate_change_mol_per_s"],
                "eq17_rate_mol_per_s":cold["wet"]["pore.liquid_phase_change_rate_mol_per_s"]}
            _write_csv(folder / "cold_nucleation_pores.csv", cold_fields)
            throat.update(paper_eq2_eq3_conductance=result["conductance"], resistance=1/result["conductance"], molar_rate_mol_per_s=result["edge_rate"])
            lengths = pn["throat.conduit_lengths"]
            for idx, label in enumerate(("pore_i_half", "throat", "pore_j_half")):
                throat[label + "_length_m"] = lengths[:, idx]
                throat[label + "_conductance"] = result["segment_conductance"][:, idx]
            plot("01_X_B.png", z, {"Dry OpenPNM": pore["X_B"]}, "X_B = ln(x_B)", result["analytical_xb"])
            plot("02_H2O_mole_fraction.png", z, {"Dry H2O": pore["x_H2O"]}, "H2O mole fraction")
            plot("03_RH.png", z, {"Reference dry RH": pore["RH"], "Cold dry RH": cold_fields["RH_dry"], "Cold post Eq.17 RH": cold_fields["RH_post"]}, "Relative humidity")
            plot("04_Eq16_sites.png", z, {"Reference Eq.16": pore["eq16_nucleation"], "Cold Eq.16":cold_fields["nucleation_site"]}, "Nucleation state")
            plot("05_Eq17_rate.png", z, {"Reference Eq.17": pore["eq17_liquid_phase_change_rate"], "Cold Eq.17":cold_fields["eq17_rate_mol_per_s"]}, "Liquid rate [mol/s]; + = condensation")
            plot("06_conductance.png", zm, {"Eq.2/3": result["conductance"]}, "Throat conductance [mol/s]", result["analytical_conductance"])
            plot("07_molar_rate.png", zm, {"Dry chain": result["edge_rate"]}, "H2O rate [mol/s]")
            plot("08_diffusivity.png", z, {"OpenPNM H2O FSG": pore["diffusivity_m2_per_s"]}, "Diffusivity [m²/s]")
            sign_data = {"pore_index": np.arange(pn.Np), "z_m": z}
            for label, data in result["sign_cases"].items():
                sign_data[label + "_rate_mol_per_s"] = data["vapor"]["pore.liquid_phase_change_rate_mol_per_s"]
                sign_data[label + "_RH"] = data["rh"]["pore_relative_humidity"]
                sign_data[label + "_temperature_k"] = np.full(pn.Np, data["temperature_k"])
            sign_data["prescribed_interface"] = np.isin(np.arange(pn.Np), result["sign_cases"]["equilibrium"]["vapor"]["interface_pores"])
            _write_csv(folder / "eq17_sign_cases.csv", sign_data)
            (folder / "eq17_sign_boundary_conditions.json").write_text(json.dumps(result["sign_case_boundary_conditions"], indent=2), encoding="utf-8")
            plot("09_Eq17_signs.png", z, {label: v["vapor"]["pore.liquid_phase_change_rate_mol_per_s"] for label, v in result["sign_cases"].items()}, "Controlled Eq.17 liquid rate [mol/s]")
        else:
            pore.update(temperature_k=result["base"]["pore_temperature_k"], external_heat_source_w=result["external_source"], analytical_temperature_k=result["analytical_temperature"])
            for label, run in result["latent_runs"].items():
                pore[label + "_latent_heat_source_w"] = run["latent"]["pore.latent_heat_source_w"]
                pore[label + "_total_heat_source_w"] = result["external_source"] + run["latent"]["pore.latent_heat_source_w"]
                pore[label + "_temperature_k"] = run["heat"]["pore_temperature_k"]
                pore[label + "_analytical_temperature_k"] = run["analytical_temperature"]
                pore[label + "_prescribed_liquid_rate_mol_per_s"] = run["rate"]
            throat.update(thermal_conductance_w_per_k=result["conductance"], heat_rate_w=result["conductance"]*(pore["temperature_k"][conns[:, 0]]-pore["temperature_k"][conns[:, 1]]))
            plot("01_temperature.png", z, {"OpenPNM Fourier": pore["temperature_k"]}, "Temperature [K]", result["analytical_temperature"])
            plot("02_heat_sources.png", z, {"External CL": result["external_source"], **{k: v["latent"]["pore.latent_heat_source_w"] for k,v in result["latent_runs"].items()}}, "Pore heat source [W]")
            plot("03_latent_temperature_response.png", z, {k: v["heat"]["pore_temperature_k"]-pore["temperature_k"] for k,v in result["latent_runs"].items()}, "Temperature response to latent heat [K]")
            plot("04_thermal_conductance.png", zm, {"Thermal conductance": result["conductance"]}, "Throat conductance [W/K]")
            plot("05_heat_rate.png", zm, {"Conduction": throat["heat_rate_w"]}, "Throat heat rate [W]")
        _write_csv(folder / "pores.csv", pore)
        _write_csv(folder / "throats.csv", throat)
    resolved = vapor["case"]["meta"]["resolved_geometry"]
    summary = {"stage": "7e-1", "shape": [1,1,20], "gdl_thickness_m": resolved["lz_m"], "dz_m": resolved["dz_m"],
        "pore_diameter_m": float(vapor["case"]["network"]["pore.diameter"][0]),
        "throat_diameter_m": float(vapor["case"]["network"]["throat.diameter"][0]),
        "column_area_m2": resolved["dx_m"]*resolved["dy_m"],
        "diameter_policy": "min(reference mu_log_m, existing spacing-bound factor * minimum spacing); existing z throat factor",
        "channel_vapor": vapor["metrics"], "rib_thermal": heat["metrics"], "plots": paths,
        "channel_BCs": "existing bottom j/(2F) and channel composition Dirichlet; known temperature input, no thermal solve",
        "rib_BCs": "existing bottom j*eta and rib T Dirichlet; no vapor solve/outlet",
        "latent_diagnostic_rate_mol_per_s": vapor["config"]["diagnostics_1d"]["latent_test_rate_mol_per_s"],
        "latent_total_power_w": {k:v["latent"]["total_latent_heat_source_w"] for k,v in heat["latent_runs"].items()},
        "external_thermal_power_w": heat["base"]["applied_heat_rate_w"],
        "eq17_controlled_sign_operating_point": "j=0; same prescribed reference channel RH/T/P; known uniform diagnostic temperatures at dewpoint +/-2 K",
        "cell_center_convention": "N*dz=L; Dirichlet is on top pore center, analytical reference spans actual pore centers"}
    (output / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    from .physical_response_1d import physical_responses, save_physical_responses
    response = physical_responses(vapor, heat, config_path)
    paths.extend(save_physical_responses(response, vapor, heat, output))
    summary["physical_response_checks"] = response["checks"]
    summary["all_physical_responses_passed"] = all(r["pass_fail"] == "PASS" for r in response["checks"])
    (output / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"channel_vapor": vapor, "rib_thermal": heat, "summary": summary, "output_dir": output,
            "physical_response": response}


if __name__ == "__main__":
    print(json.dumps(run_diagnostics()["summary"], indent=2))
