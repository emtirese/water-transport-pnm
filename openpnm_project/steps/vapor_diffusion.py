from __future__ import annotations

from typing import Any

import numpy as np
import openpnm as op
from openpnm.models.physics import source_terms

from ..constants import WATER_MOLAR_MASS_KG_PER_MOL
from ..numerical_tolerances import NUMERICAL_TOLERANCES
from .reduced_saturation_pressure import (
    SATURATION_PRESSURE_MODEL,
    SATURATION_PRESSURE_PROPERTY,
    ensure_reduced_antoine_saturation_pressure,
    reduced_antoine_saturation_pressure,
)


_UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K = 8.31446261815324


def h2o_concentration_to_mole_fraction(
    h2o_concentration_mol_per_m3: np.ndarray | float,
    *,
    temperature_k: np.ndarray | float,
    pressure_pa: np.ndarray | float,
) -> np.ndarray:
    """Convert H2O molar concentration to its ideal-gas mole fraction."""
    concentration = np.asarray(h2o_concentration_mol_per_m3, dtype=float)
    total_concentration = np.asarray(pressure_pa, dtype=float) / (
        _UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * np.asarray(temperature_k, dtype=float)
    )
    return np.clip(concentration / np.maximum(total_concentration, NUMERICAL_TOLERANCES.positive_denominator), 0.0, 1.0)


def h2o_mole_fraction_to_stagnant_mole_fraction(h2o_mole_fraction: np.ndarray | float) -> np.ndarray:
    """Return the stagnant cathode-gas fraction, ``x_B = 1 - x_H2O``."""
    return np.clip(1.0 - np.asarray(h2o_mole_fraction, dtype=float), 0.0, 1.0)


def stagnant_mole_fraction_to_log_variable(stagnant_mole_fraction: np.ndarray | float) -> np.ndarray:
    """Return Aghighi--Gostick's transformed variable, ``X_B = ln(x_B)``."""
    return np.log(np.clip(np.asarray(stagnant_mole_fraction, dtype=float), 1.0e-15, 1.0))


def log_variable_to_stagnant_mole_fraction(log_stagnant_mole_fraction: np.ndarray | float) -> np.ndarray:
    """Invert ``X_B = ln(x_B)`` with physically bounded mole fractions."""
    return np.clip(np.exp(np.asarray(log_stagnant_mole_fraction, dtype=float)), 0.0, 1.0)


def stagnant_mole_fraction_to_h2o_mole_fraction(stagnant_mole_fraction: np.ndarray | float) -> np.ndarray:
    """Convert the stagnant-gas fraction back to the H2O mole fraction."""
    return np.clip(1.0 - np.asarray(stagnant_mole_fraction, dtype=float), 0.0, 1.0)


def h2o_mole_fraction_to_concentration(
    h2o_mole_fraction: np.ndarray | float,
    *,
    temperature_k: np.ndarray | float,
    pressure_pa: np.ndarray | float,
) -> np.ndarray:
    """Convert H2O mole fraction to ideal-gas concentration for RH reporting."""
    total_concentration = np.asarray(pressure_pa, dtype=float) / (
        _UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * np.asarray(temperature_k, dtype=float)
    )
    return np.clip(np.asarray(h2o_mole_fraction, dtype=float), 0.0, 1.0) * total_concentration


def _sync_reduced_h2o_properties_with_fourier_temperature(case_bundle: dict[str, Any]) -> None:
    """Synchronize reduced H2O properties with the latest Fourier field.

    Pressure remains the prescribed gas pressure.  This deliberately does not
    introduce a gas-flow or pressure solve.
    """
    air = case_bundle["air"]
    pn = case_bundle["network"]
    temperature = np.asarray(
        case_bundle.get("latest_fourier_temperature_field_k", air["pore.temperature"]), dtype=float
    )
    if temperature.shape != (pn.Np,) or not np.all(np.isfinite(temperature)) or np.any(temperature <= 0.0):
        raise ValueError("latest Fourier temperature field must be finite, positive, and contain one value per pore")
    air["pore.temperature"] = temperature
    air.regenerate_models(
        propnames=[
            "pore.h2o_vapor_diffusivity",
            "throat.h2o_vapor_diffusivity",
            "throat.h2o_vapor_diffusive_conductance",
            "pore.stagnant_film_transport_coefficient",
            "throat.stagnant_film_transport_coefficient",
            "throat.stagnant_film_diffusive_conductance",
        ]
    )
    ensure_reduced_antoine_saturation_pressure(case_bundle, temperature_k=temperature)


def paper_eq2_segment_conductance(
    transport_coefficient_mol_per_m_s: np.ndarray | float,
    radius_m: np.ndarray | float,
    length_m: np.ndarray | float,
) -> np.ndarray:
    """Aghighi--Gostick Eq. (2): ``g = c D_AB (2r)^2 / L``.

    The coefficient is the already-used local ``cD = P D_AB/(RT)``.  Radius
    and segment length are supplied directly from the existing network.
    """
    coefficient = np.asarray(transport_coefficient_mol_per_m_s, dtype=float)
    radius = np.asarray(radius_m, dtype=float)
    length = np.asarray(length_m, dtype=float)
    if np.any(~np.isfinite(coefficient)) or np.any(~np.isfinite(radius)) or np.any(~np.isfinite(length)):
        raise ValueError("Paper Eq. (2) transport coefficients, radii, and lengths must be finite")
    if np.any(coefficient <= 0.0) or np.any(radius <= 0.0) or np.any(length <= 0.0):
        raise ValueError("Paper Eq. (2) requires positive cD, radius, and conduit segment length")
    return coefficient * (2.0 * radius) ** 2 / length


def paper_eq3_conduit_conductance(
    pore_i_conductance_mol_per_s: np.ndarray,
    throat_conductance_mol_per_s: np.ndarray,
    pore_j_conductance_mol_per_s: np.ndarray,
) -> np.ndarray:
    """Aghighi--Gostick Eq. (3): exact series combination of Eq.-(2) terms."""
    gi = np.asarray(pore_i_conductance_mol_per_s, dtype=float)
    gt = np.asarray(throat_conductance_mol_per_s, dtype=float)
    gj = np.asarray(pore_j_conductance_mol_per_s, dtype=float)
    if not (gi.shape == gt.shape == gj.shape) or np.any(gi <= 0.0) or np.any(gt <= 0.0) or np.any(gj <= 0.0):
        raise ValueError("Paper Eq. (3) requires equally shaped, strictly positive segment conductances")
    return 1.0 / (1.0 / gi + 1.0 / gt + 1.0 / gj)


def _reduced_conductance_model(config: dict[str, Any]) -> str:
    # The paper Eq. (2)--(3) conduit formulation is the reduced-route
    # reference.  OpenPNM size factors remain an explicit comparison mode.
    model = str(config.get("reduced_vapor_transport", {}).get("conductance_model", "paper_eq2_eq3")).strip().lower()
    if model not in {"openpnm_size_factors", "paper_eq2_eq3"}:
        raise ValueError("Unsupported reduced stagnant-film conductance model")
    return model


def _apply_reduced_stagnant_film_conductance_model(config: dict[str, Any], case_bundle: dict[str, Any]) -> str:
    """Select the paper-reference or explicit comparison conductance.

    Both options feed the same ``throat.stagnant_film_diffusive_conductance``
    property into OpenPNM's FickianDiffusion algorithm.  No matrix assembly or
    alternate vapor solver is introduced here.
    """
    model = _reduced_conductance_model(config)
    if model == "openpnm_size_factors":
        return model
    pn, air = case_bundle["network"], case_bundle["air"]
    if "throat.conduit_lengths" not in pn:
        raise RuntimeError(
            "paper_eq2_eq3 requires OpenPNM throat.conduit_lengths; the existing geometry did not provide unambiguous conduit segments"
        )
    lengths = np.asarray(pn["throat.conduit_lengths"], dtype=float)
    conns = np.asarray(pn["throat.conns"], dtype=int)
    if lengths.shape != (pn.Nt, 3):
        raise ValueError("OpenPNM throat.conduit_lengths must have i-pore, throat, j-pore columns")
    pore_radius = 0.5 * np.asarray(pn["pore.diameter"], dtype=float)
    throat_radius = 0.5 * np.asarray(pn["throat.diameter"], dtype=float)
    cD_pore = np.asarray(air["pore.stagnant_film_transport_coefficient"], dtype=float)
    cD_throat = np.asarray(air["throat.stagnant_film_transport_coefficient"], dtype=float)
    gi = paper_eq2_segment_conductance(cD_pore[conns[:, 0]], pore_radius[conns[:, 0]], lengths[:, 0])
    gt = paper_eq2_segment_conductance(cD_throat, throat_radius, lengths[:, 1])
    gj = paper_eq2_segment_conductance(cD_pore[conns[:, 1]], pore_radius[conns[:, 1]], lengths[:, 2])
    air["throat.stagnant_film_diffusive_conductance"] = paper_eq3_conduit_conductance(gi, gt, gj)
    return model


def _reduced_vapor_transport_formulation(config: dict[str, Any], case_bundle: dict[str, Any]) -> str | None:
    route = str(case_bundle.get("model_route", {}).get("active_mode", "")).strip().lower()
    if route != "reduced_aghighi_2017":
        return None
    formulation = str(
        config.get("reduced_vapor_transport", {}).get("formulation", "stagnant_film_log_xb")
    ).strip().lower()
    if formulation not in {"stagnant_film_log_xb", "concentration_fickian"}:
        raise ValueError(
            "reduced_vapor_transport.formulation must be 'stagnant_film_log_xb' or 'concentration_fickian'"
        )
    return formulation


def _resolve_reduced_interface_pores(
    config: dict[str, Any], pn: Any, supplied_interface_pores: np.ndarray | list[int] | list[bool] | None
) -> np.ndarray:
    """Resolve an optional externally prescribed reduced-model interface mask."""
    raw = supplied_interface_pores
    if raw is None:
        raw = config.get("reduced_vapor_transport", {}).get("interface_pores")
    if raw is None:
        return np.asarray([], dtype=int)
    values = np.asarray(raw)
    if values.dtype == bool:
        if values.shape != (pn.Np,):
            raise ValueError("reduced interface pore mask must contain one boolean per pore")
        return np.flatnonzero(values)
    indices = np.asarray(values, dtype=int).reshape(-1)
    if np.any(indices < 0) or np.any(indices >= pn.Np):
        raise ValueError("reduced interface pore indices must lie within the network")
    return np.unique(indices)


def _resolve_reduced_wet_pore_mask(
    config: dict[str, Any], pn: Any, supplied_wet_pore_mask: np.ndarray | list[bool] | None
) -> np.ndarray:
    """Resolve an optional externally supplied synthetic wet-pore mask."""
    raw = supplied_wet_pore_mask
    if raw is None:
        raw = config.get("reduced_vapor_transport", {}).get("wet_pore_mask")
    if raw is None:
        return np.zeros(pn.Np, dtype=bool)
    mask = np.asarray(raw, dtype=bool)
    if mask.shape != (pn.Np,):
        raise ValueError("reduced wet_pore_mask must contain one boolean per pore")
    return mask.copy()


def _apply_reduced_wet_topology(
    air: Any, pn: Any, wet_pore_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build active gas conductance and Eq.-17 interfaces from an external wet mask.

    dry--dry and dry--wet throats retain their dry vapor conductance; wet--wet
    throats are exactly blocked.  A wet pore is an Eq.-17 interface only if it
    neighbours at least one dry pore.
    """
    dry_conductance = np.asarray(air["throat.stagnant_film_diffusive_conductance"], dtype=float).copy()
    air["throat.stagnant_film_diffusive_conductance_dry"] = dry_conductance
    conns = np.asarray(pn["throat.conns"], dtype=int)
    wet_wet = wet_pore_mask[conns[:, 0]] & wet_pore_mask[conns[:, 1]]
    active_conductance = dry_conductance.copy()
    active_conductance[wet_wet] = 0.0
    air["throat.stagnant_film_diffusive_conductance"] = active_conductance

    has_dry_neighbour = np.zeros(pn.Np, dtype=bool)
    dry_wet = wet_pore_mask[conns[:, 0]] ^ wet_pore_mask[conns[:, 1]]
    for throat in np.flatnonzero(dry_wet):
        pore_i, pore_j = conns[throat]
        if wet_pore_mask[pore_i]:
            has_dry_neighbour[pore_i] = True
        if wet_pore_mask[pore_j]:
            has_dry_neighbour[pore_j] = True
    interface_pores = np.flatnonzero(wet_pore_mask & has_dry_neighbour)
    internal_wet_pores = np.flatnonzero(wet_pore_mask & ~has_dry_neighbour)
    return active_conductance, interface_pores, internal_wet_pores


def _reduced_equilibrium_interface_log_xb(case_bundle: dict[str, Any], interface_pores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return Eq. 17 equilibrium ``X_B*`` at prescribed wet interface pores."""
    air = case_bundle["air"]
    pressure = np.asarray(air["pore.pressure"], dtype=float)[interface_pores]
    saturation_pressure = reduced_antoine_saturation_pressure(case_bundle)[interface_pores]
    if np.any(saturation_pressure >= pressure):
        bad = interface_pores[np.flatnonzero(saturation_pressure >= pressure)]
        raise ValueError(
            "Equilibrium interface is nonphysical because p_sat(T) >= P at pores " + ", ".join(map(str, bad))
        )
    x_h2o_star = saturation_pressure / pressure
    x_b_star = h2o_mole_fraction_to_stagnant_mole_fraction(x_h2o_star)
    return stagnant_mole_fraction_to_log_variable(x_b_star), saturation_pressure


def aggregate_liquid_phase_change_rates(liquid_phase_change_rate_mol_per_s: np.ndarray) -> dict[str, float]:
    """Separate condensation, evaporation magnitude, and signed net liquid rate."""
    rates = np.asarray(liquid_phase_change_rate_mol_per_s, dtype=float)
    return {
        "total_condensation_rate_mol_per_s": float(np.sum(np.maximum(rates, 0.0))),
        "total_evaporation_rate_mol_per_s": float(-np.sum(np.minimum(rates, 0.0))),
        "total_liquid_phase_change_rate_mol_per_s": float(np.sum(rates)),
    }


def _vapor_transport_property_metadata(case_bundle: dict[str, Any]) -> dict[str, Any]:
    """Return the selected vapor-property diagnostics without changing flux physics."""
    air = case_bundle["air"]
    route = str(case_bundle.get("model_route", {}).get("active_mode", "")).strip().lower()
    if route == "reduced_aghighi_2017":
        diffusivity = np.asarray(air["pore.h2o_vapor_diffusivity"], dtype=float)
        temperature = np.asarray(air["pore.temperature"], dtype=float)
        pressure = np.asarray(air["pore.pressure"], dtype=float)
        details = dict(case_bundle.get("h2o_vapor_transport") or {})
        details.setdefault("diffusivity_property", "pore.h2o_vapor_diffusivity")
        details.setdefault("conductance_property", "throat.h2o_vapor_diffusive_conductance")
        details.setdefault("formulation", "OpenPNM gas_mixture_fesg (Fuller-Schettler-Giddings binary gas correlation)")
        details.setdefault(
            "species_pair", "H2O vapor / air-equivalent cathode dry stagnant gas (N2/O2 reference pseudo-component)"
        )
        return {
            "route": route,
            "diffusivity_property": details["diffusivity_property"],
            "conductance_property": details["conductance_property"],
            "diffusivity_model": details["formulation"],
            "species_pair_or_mixture_interpretation": details["species_pair"],
            "temperature_reference_or_local": "pore.temperature (reference field for this reduced, uncoupled transport step)",
            "temperature_min_k": float(np.min(temperature)),
            "temperature_max_k": float(np.max(temperature)),
            "pressure_min_pa": float(np.min(pressure)),
            "pressure_max_pa": float(np.max(pressure)),
            "h2o_vapor_diffusivity_min_m2_per_s": float(np.min(diffusivity)),
            "h2o_vapor_diffusivity_max_m2_per_s": float(np.max(diffusivity)),
        }
    return {
        "route": route,
        "diffusivity_property": "pore.diffusivity",
        "conductance_property": "throat.diffusive_conductance",
        "diffusivity_model": "legacy OpenPNM Air property path (preserved for advanced/legacy routes)",
    }


def _generation_area_m2(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
) -> tuple[str, float]:
    model = config.get("water_generation_model", {})
    mode = str(model.get("generation_area_mode", "channel_rib_projected_area")).strip().lower()
    geom = case_bundle["meta"]["geometry"]
    if mode == "channel_rib_projected_area":
        area = float(geom["channel_length_m"]) * float(geom["channel_width_m"] + geom["rib_width_m"])
        return mode, area
    if mode == "active_area":
        active_area = boundary_conditions.get("active_area_m2")
        if active_area is None:
            raise ValueError("generation_area_mode 'active_area' requires active_area_m2 in the boundary conditions")
        return mode, float(active_area)
    raise NotImplementedError(f"Unsupported water_generation_model.generation_area_mode: {mode!r}")


def _heuristic_vapor_diffusion(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    *,
    source_strength_bottom: np.ndarray | None = None,
    bottom_pores: np.ndarray | None = None,
) -> dict[str, Any]:
    n_pores = case_bundle["network"].Np
    meta = case_bundle["meta"]
    geom = meta["geometry"]
    z_norm = np.asarray(meta["z_user"], dtype=float) / max(
        float(geom["gdl_thickness_m"]), NUMERICAL_TOLERANCES.length_normalization_m
    )
    c_channel = float(boundary_conditions["water_vapor_channel_concentration_mol_per_m3"])
    c_sat = float(boundary_conditions["water_vapor_saturation_concentration_mol_per_m3"])
    pore_concentration = c_channel + (c_sat - c_channel) * (1.0 - z_norm) * 0.35
    pore_concentration = np.clip(pore_concentration, 0.0, c_sat * 2.0)

    if source_strength_bottom is not None and bottom_pores is not None:
        pore_concentration = pore_concentration.copy()
        vapor_gain = 0.20 * source_strength_bottom * c_sat
        pore_concentration[np.asarray(bottom_pores, dtype=int)] += vapor_gain
        pore_concentration = np.clip(pore_concentration, 0.0, c_sat * 2.0)

    zeros = np.zeros(n_pores, dtype=float)
    return {
        "mode": "heuristic",
        "phase_change_mode": "disabled",
        "pore.h2o_vapor_concentration": pore_concentration,
        "pore_water_vapor_concentration_mol_per_m3": pore_concentration,
        "pore.condensation_rate_mol_per_s": zeros.copy(),
        "pore.condensed_water_mol": zeros.copy(),
        "concentration_min_mol_per_m3": float(pore_concentration.min()),
        "concentration_max_mol_per_m3": float(pore_concentration.max()),
        "vapor_flux_summary": {
            "solver": "heuristic",
            "generated_water_rate_mol_per_s": None,
            "vapor_outlet_rate_mol_per_s": None,
            "vapor_mass_balance_error_mol_per_s": None,
            "phase_change_mode": "disabled",
            "total_condensation_rate_mol_per_s": 0.0,
            "phase_change_mass_balance_error_mol_per_s": None,
            "phase_change_iterations": 0,
            "phase_change_converged": True,
        },
        "generated_water_rate_mol_per_s": None,
        "vapor_outlet_rate_mol_per_s": None,
        "vapor_mass_balance_error_mol_per_s": None,
        "total_condensation_rate_mol_per_s": 0.0,
        "phase_change_mass_balance_error_mol_per_s": None,
        "phase_change_iterations": 0,
        "phase_change_converged": True,
        "description": "First-order vapor-distribution approximation from channel humidity and CL/GDL-side source enhancement.",
    }


def _estimate_condensation_area_per_pore(pn: Any) -> np.ndarray:
    if "pore.surface_area" in pn.keys():
        area = np.asarray(pn["pore.surface_area"], dtype=float)
        return np.clip(area, 0.0, None)
    pore_volume = np.asarray(pn["pore.volume"], dtype=float)
    return np.clip(np.power(np.maximum(pore_volume, 0.0), 2.0 / 3.0), 0.0, None)


def _phase_change_config(config: dict[str, Any]) -> dict[str, Any]:
    model = dict(config.get("water_generation_model", {}))
    max_iterations = model.get("max_phase_change_iterations", model.get("phase_change_max_iterations", 25))
    sink_rate = model.get(
        "condensation_rate_coefficient",
        model.get("condensation_sink_rate_constant_per_s", 25.0),
    )
    return {
        "phase_change_mode": str(model.get("phase_change_mode", "disabled")).strip().lower(),
        "sink_rate_constant_per_s": float(sink_rate),
        "max_iterations": int(max_iterations),
        "min_iterations_before_convergence_check": int(model.get("min_iterations_before_convergence_check", 2)),
        "mass_balance_tolerance_mol_per_s": float(
            model.get("phase_change_mass_balance_tolerance_mol_per_s", NUMERICAL_TOLERANCES.phase_change_mass_balance_mol_per_s)
        ),
        "mass_balance_relative_tolerance": float(model.get("mass_balance_relative_tolerance", NUMERICAL_TOLERANCES.mass_balance_relative)),
        "relative_tolerance": float(model.get("phase_change_relative_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative)),
        "field_change_tolerance": float(
            model.get("field_change_tolerance", model.get("phase_change_relative_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative))
        ),
        "condensation_relaxation_factor": float(
            model.get("condensation_sink_relaxation_factor", model.get("condensation_relaxation_factor", 1.0))
        ),
        "condensation_rate_L1_relative_tolerance": float(
            model.get("condensation_rate_L1_relative_tolerance", model.get("field_change_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative))
        ),
        "condensation_rate_L2_relative_tolerance": float(
            model.get("condensation_rate_L2_relative_tolerance", model.get("field_change_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative))
        ),
        "active_field_L1_relative_tolerance": float(
            model.get("active_field_L1_relative_tolerance", model.get("field_change_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative))
        ),
        "active_field_L2_relative_tolerance": float(
            model.get("active_field_L2_relative_tolerance", model.get("field_change_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative))
        ),
        "condensation_rate_activity_threshold_fraction": float(
            model.get("condensation_rate_activity_threshold_fraction", NUMERICAL_TOLERANCES.condensation_rate_activity_fraction)
        ),
        "water_density_kg_per_m3": float(model.get("water_density_kg_per_m3", 997.0)),
        "pseudo_time_s": float(model.get("pseudo_time_s", 1.0)),
        "throat_blocking_rule": str(model.get("throat_blocking_rule", "selected_conduits")).strip().lower(),
        "gas_conductance_reduction_factor": float(model.get("gas_conductance_reduction_factor", 1e-12)),
        "transport_response_relative_tolerance": float(model.get("transport_response_relative_tolerance", NUMERICAL_TOLERANCES.transport_response_relative)),
        "throat_blockage_relaxation_factor": float(model.get("throat_blockage_relaxation_factor", 1.0)),
    }


def _channel_vapor_boundary_settings(
    config: dict[str, Any], case_bundle: dict[str, Any], top_channel: np.ndarray
) -> tuple[str, float, np.ndarray]:
    """Return the channel vapor-boundary model and one external conductance per pore.

    The Robin form is ``n_dot = k_m A (c_pore - c_channel)``.  It represents
    unresolved gas-side film transport without turning the channel-facing GDL
    pore itself into an artificial fixed-concentration reservoir.
    """
    cfg = dict(config.get("vapor_boundary", {}))
    model = str(cfg.get("channel_model", "dirichlet")).strip().lower()
    if model not in {"dirichlet", "robin"}:
        raise ValueError("vapor_boundary.channel_model must be 'dirichlet' or 'robin'")
    km = float(cfg.get("channel_mass_transfer_coefficient_m_per_s", 0.0))
    if model == "robin" and km <= 0.0:
        raise ValueError("vapor_boundary.channel_mass_transfer_coefficient_m_per_s must be positive for Robin transfer")
    pn = case_bundle["network"]
    coords = np.asarray(pn["pore.coords"], dtype=float)
    dx = float(np.min(np.diff(np.unique(coords[:, 0]))))
    dy = float(np.min(np.diff(np.unique(coords[:, 1]))))
    conductance = np.zeros(pn.Np, dtype=float)
    if model == "robin":
        conductance[np.asarray(top_channel, dtype=int)] = km * dx * dy
    return model, km, conductance


def _add_channel_vapor_reservoir(
    air: Any, *, conductance_m3_per_s: np.ndarray, channel_concentration: float
) -> str:
    """Add the linear Robin source ``G(c_channel - c_pore)`` to the air phase."""
    air["pore.channel_vapor_transfer_a1"] = -np.asarray(conductance_m3_per_s, dtype=float)
    air["pore.channel_vapor_transfer_a2"] = np.asarray(conductance_m3_per_s, dtype=float) * float(channel_concentration)
    air.add_model(
        propname="pore.channel_vapor_transfer",
        model=source_terms.linear,
        X="pore.h2o_vapor_concentration",
        A1="pore.channel_vapor_transfer_a1",
        A2="pore.channel_vapor_transfer_a2",
    )
    air.regenerate_models(propnames=["pore.channel_vapor_transfer"])
    return "pore.channel_vapor_transfer"


def _add_channel_stagnant_film_reservoir(
    air: Any,
    *,
    conductance_mol_per_s: np.ndarray,
    channel_log_stagnant_mole_fraction: float,
) -> str:
    """Add the transformed Robin reservoir ``G_X (X_B,ch - X_B,pore)``."""
    air["pore.channel_stagnant_film_transfer_a1"] = -np.asarray(conductance_mol_per_s, dtype=float)
    air["pore.channel_stagnant_film_transfer_a2"] = (
        np.asarray(conductance_mol_per_s, dtype=float) * float(channel_log_stagnant_mole_fraction)
    )
    air.add_model(
        propname="pore.channel_stagnant_film_transfer",
        model=source_terms.linear,
        X="pore.stagnant_gas_log_mole_fraction",
        A1="pore.channel_stagnant_film_transfer_a1",
        A2="pore.channel_stagnant_film_transfer_a2",
    )
    air.regenerate_models(propnames=["pore.channel_stagnant_film_transfer"])
    return "pore.channel_stagnant_film_transfer"


def _validate_phase_change_molar_source(
    phase_change_molar_source_mol_per_s: np.ndarray | None,
    *,
    n_pores: int,
) -> np.ndarray:
    """Return a finite pore-wise vapor source with the documented sign convention.

    Positive entries generate vapor (evaporation); negative entries remove it
    (condensation).  Values are rates, not volumetric source densities.
    """
    if phase_change_molar_source_mol_per_s is None:
        return np.zeros(n_pores, dtype=float)
    source = np.asarray(phase_change_molar_source_mol_per_s, dtype=float)
    if source.shape != (n_pores,):
        raise ValueError(
            "phase_change_molar_source_mol_per_s must contain exactly one molar rate per pore"
        )
    if not np.all(np.isfinite(source)):
        raise ValueError("phase_change_molar_source_mol_per_s must contain only finite values")
    return source.copy()


def _add_phase_change_molar_source(air: Any, source_mol_per_s: np.ndarray) -> str:
    """Register a prescribed linear source ``S = q_pc`` in the species balance."""
    propname = "pore.h2o_phase_change_molar_source"
    air[f"{propname}.S1"] = np.zeros_like(source_mol_per_s, dtype=float)
    air[f"{propname}.S2"] = np.asarray(source_mol_per_s, dtype=float)
    air.add_model(
        propname=propname,
        model=source_terms.linear,
        X="pore.h2o_vapor_concentration",
        A1=f"{propname}.S1",
        A2=f"{propname}.S2",
    )
    air.regenerate_models(propnames=[propname])
    return propname


def _channel_vapor_outlet_rate(
    pore_concentration: np.ndarray,
    *,
    model: str,
    top_channel: np.ndarray,
    channel_concentration: float,
    conductance_m3_per_s: np.ndarray,
    fd: Any,
) -> float:
    if model == "robin":
        return float(np.sum(conductance_m3_per_s[top_channel] * (pore_concentration[top_channel] - channel_concentration)))
    return abs(float(fd.rate(pores=top_channel).sum()))


def _build_condensation_source(
    pore_concentration: np.ndarray,
    pore_saturation_concentration: np.ndarray,
    area_per_pore: np.ndarray,
    sink_rate_constant_per_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    excess = np.maximum(pore_concentration - pore_saturation_concentration, 0.0)
    active = excess > 0.0
    k_area = np.clip(sink_rate_constant_per_s * area_per_pore, 0.0, None)
    s1 = np.zeros_like(pore_concentration, dtype=float)
    s2 = np.zeros_like(pore_concentration, dtype=float)
    s1[active] = k_area[active]
    s2[active] = -k_area[active] * pore_saturation_concentration[active]
    condensation_rate = k_area * excess
    return s1, s2, condensation_rate


def _safe_relative_change(current: float, previous: float | None, scale_floor: float) -> float:
    if previous is None:
        return np.inf
    denominator = max(abs(current), abs(previous), abs(scale_floor), NUMERICAL_TOLERANCES.positive_denominator)
    return abs(current - previous) / denominator


def _diagnose_field_change(iteration_history: list[dict[str, Any]], tolerance: float) -> str:
    if len(iteration_history) < 3:
        return "insufficient_history"
    values = [
        float(item["relative_field_change_condensation_rate"])
        for item in iteration_history
        if item.get("relative_field_change_condensation_rate") is not None
    ]
    if len(values) < 3:
        return "insufficient_history"
    recent = np.asarray(values[-5:], dtype=float)
    if np.all(recent <= tolerance):
        return "converged"
    diffs = np.diff(recent)
    sign_changes = np.count_nonzero(np.sign(diffs[1:]) != np.sign(diffs[:-1])) if diffs.size >= 2 else 0
    if sign_changes >= 2:
        return "oscillation"
    mean_recent = float(np.mean(recent))
    if mean_recent > 0.0 and float(np.std(recent)) / mean_recent < 0.05:
        return "plateau"
    return "slow_drift"


def _relative_vector_change(delta: np.ndarray, reference: np.ndarray, *, eps: float) -> tuple[float, float]:
    reference_abs = np.abs(reference)
    l1 = float(np.sum(np.abs(delta)) / max(float(np.sum(reference_abs)), eps))
    l2 = float(np.linalg.norm(delta) / max(float(np.linalg.norm(reference)), eps))
    return l1, l2


def _field_change_metrics(
    new_rate: np.ndarray,
    old_rate: np.ndarray,
    *,
    eps: float,
    activity_threshold_fraction: float,
) -> dict[str, Any]:
    new_rate = np.asarray(new_rate, dtype=float)
    old_rate = np.asarray(old_rate, dtype=float)
    delta = new_rate - old_rate
    abs_delta = np.abs(delta)
    denom = np.maximum(np.abs(old_rate), eps)
    rel_delta = abs_delta / denom
    l1_rel, l2_rel = _relative_vector_change(delta, old_rate, eps=eps)
    max_new = float(np.max(np.abs(new_rate))) if new_rate.size else 0.0
    active_threshold = max(activity_threshold_fraction, 0.0) * max_new
    active_mask = np.abs(new_rate) > active_threshold if max_new > 0.0 else np.zeros_like(new_rate, dtype=bool)
    if np.any(active_mask):
        active_delta = delta[active_mask]
        active_old = old_rate[active_mask]
        active_l1_rel, active_l2_rel = _relative_vector_change(active_delta, active_old, eps=eps)
    else:
        active_l1_rel = 0.0
        active_l2_rel = 0.0
    return {
        "L1_relative_change_condensation_rate": float(l1_rel),
        "L2_relative_change_condensation_rate": float(l2_rel),
        "max_abs_change_condensation_rate": float(np.max(abs_delta)) if abs_delta.size else 0.0,
        "max_rel_change_condensation_rate": float(np.max(rel_delta)) if rel_delta.size else 0.0,
        "mean_abs_change_condensation_rate": float(np.mean(abs_delta)) if abs_delta.size else 0.0,
        "percentile_95_abs_change_condensation_rate": float(np.percentile(abs_delta, 95.0)) if abs_delta.size else 0.0,
        "percentile_99_abs_change_condensation_rate": float(np.percentile(abs_delta, 99.0)) if abs_delta.size else 0.0,
        "active_pore_count_for_field_convergence": int(np.count_nonzero(active_mask)),
        "active_field_L1_relative_change": float(active_l1_rel),
        "active_field_L2_relative_change": float(active_l2_rel),
    }


def _run_openpnm_vapor_transport(
    pn: Any,
    air: Any,
    *,
    top_channel: np.ndarray,
    bottom: np.ndarray,
    channel_concentration: float,
    bottom_rates: np.ndarray,
    channel_boundary_model: str,
    channel_transfer_conductance_m3_per_s: np.ndarray,
    source_pores: np.ndarray | None = None,
    phase_change_molar_source_mol_per_s: np.ndarray | None = None,
) -> tuple[Any, np.ndarray]:
    if "pore.h2o_vapor_concentration" not in air.keys():
        air["pore.h2o_vapor_concentration"] = np.full(pn.Np, float(channel_concentration), dtype=float)
    fd = op.algorithms.FickianDiffusion(network=pn, phase=air)
    fd.settings["quantity"] = "pore.h2o_vapor_concentration"
    fd.settings["conductance"] = "throat.h2o_vapor_diffusive_conductance"
    if channel_boundary_model == "dirichlet":
        fd.set_value_BC(pores=top_channel, values=channel_concentration, mode="overwrite")
    else:
        source_name = _add_channel_vapor_reservoir(
            air,
            conductance_m3_per_s=channel_transfer_conductance_m3_per_s,
            channel_concentration=channel_concentration,
        )
        fd.set_source(pores=top_channel, propname=source_name, mode="add")
    phase_change_source = _validate_phase_change_molar_source(
        phase_change_molar_source_mol_per_s, n_pores=pn.Np
    )
    # A source on a Neumann pore is represented by the equivalent net boundary
    # flux. OpenPNM cannot attach a source term and a rate BC to one pore, but
    # their sum is exactly the same linear species balance contribution.
    effective_bottom_rates = np.asarray(bottom_rates, dtype=float) + phase_change_source[bottom]
    phase_change_source[bottom] = 0.0
    fd.set_rate_BC(pores=bottom, rates=effective_bottom_rates, mode="overwrite")
    if source_pores is not None and source_pores.size:
        fd.set_source(pores=source_pores, propname="pore.h2o_condensation_source", mode="add")
    phase_change_pores = np.flatnonzero(
        np.abs(phase_change_source) > NUMERICAL_TOLERANCES.positive_denominator
    )
    constrained_pores = np.asarray([], dtype=int)
    if channel_boundary_model == "dirichlet":
        constrained_pores = np.union1d(constrained_pores, np.asarray(top_channel, dtype=int))
    conflicting_pores = np.intersect1d(phase_change_pores, constrained_pores, assume_unique=False)
    if conflicting_pores.size:
        raise ValueError(
            "phase_change_molar_source_mol_per_s must be zero on pores carrying a vapor "
            "rate or Dirichlet boundary condition; phase change belongs on unconstrained pores"
        )
    if phase_change_pores.size:
        source_name = _add_phase_change_molar_source(air, phase_change_source)
        fd.set_source(pores=phase_change_pores, propname=source_name, mode="add")
    fd.run()
    pore_concentration = np.asarray(fd["pore.h2o_vapor_concentration"], dtype=float)
    return fd, pore_concentration


def _run_openpnm_stagnant_film_transport(
    pn: Any,
    air: Any,
    *,
    case_bundle: dict[str, Any] | None = None,
    top_channel: np.ndarray,
    bottom: np.ndarray,
    channel_log_stagnant_mole_fraction: float,
    bottom_rates: np.ndarray,
    channel_boundary_model: str,
    channel_transformed_conductance_mol_per_s: np.ndarray,
    interface_pores: np.ndarray | None = None,
    interface_log_stagnant_mole_fraction: np.ndarray | None = None,
    internal_wet_pores: np.ndarray | None = None,
) -> tuple[Any, np.ndarray]:
    """Solve the paper's linear transformed-variable balance with OpenPNM.

    With ``X_B = ln(x_B)``, the conduit flux is
    ``n_dot_ij = g_d,ij * (X_B,j - X_B,i)``.  OpenPNM assembles ``g_d``
    from local pore/throat ``c_total * D_H2O`` transport coefficients and the
    existing diffusive size factors through the pore--throat--pore conduit.
    """
    if "pore.stagnant_gas_log_mole_fraction" not in air.keys():
        air["pore.stagnant_gas_log_mole_fraction"] = np.full(
            pn.Np, float(channel_log_stagnant_mole_fraction), dtype=float
        )
    fd = op.algorithms.FickianDiffusion(network=pn, phase=air)
    fd.settings["quantity"] = "pore.stagnant_gas_log_mole_fraction"
    fd.settings["conductance"] = "throat.stagnant_film_diffusive_conductance"
    wet_interface = np.asarray([] if interface_pores is None else interface_pores, dtype=int)
    interface_values = np.asarray(
        [] if interface_log_stagnant_mole_fraction is None else interface_log_stagnant_mole_fraction, dtype=float
    )
    if wet_interface.size != interface_values.size:
        raise ValueError("Each wet interface pore requires one equilibrium X_B value")
    if np.intersect1d(wet_interface, top_channel).size or np.intersect1d(wet_interface, bottom).size:
        raise ValueError("Wet interface pores cannot overlap channel Dirichlet or bottom source pores in Step 5")
    if channel_boundary_model == "dirichlet":
        fd.set_value_BC(pores=top_channel, values=channel_log_stagnant_mole_fraction, mode="overwrite")
    else:
        source_name = _add_channel_stagnant_film_reservoir(
            air,
            conductance_mol_per_s=channel_transformed_conductance_mol_per_s,
            channel_log_stagnant_mole_fraction=channel_log_stagnant_mole_fraction,
        )
        fd.set_source(pores=top_channel, propname=source_name, mode="add")
    if wet_interface.size:
        fd.set_value_BC(pores=wet_interface, values=interface_values, mode="overwrite")
    internal_wet = np.asarray([] if internal_wet_pores is None else internal_wet_pores, dtype=int)
    if internal_wet.size:
        # Exact wet--wet zero conductances can isolate a fully internal wet
        # pore.  Anchor its unused gas unknown without assigning an Eq.-17
        # phase-change rate or introducing a leakage conductance.
        effective_case = case_bundle if case_bundle is not None else {"network": pn, "air": air}
        internal_equilibrium_log_x_b, _ = _reduced_equilibrium_interface_log_xb(effective_case, internal_wet)
        fd.set_value_BC(pores=internal_wet, values=internal_equilibrium_log_x_b, mode="overwrite")
    # A positive H2O generation rate reduces x_B and hence reduces X_B.  The
    # OpenPNM rate convention is a source of the solved quantity, therefore
    # the H2O source enters the X_B balance with the opposite sign.
    fd.set_rate_BC(pores=bottom, rates=-np.asarray(bottom_rates, dtype=float), mode="overwrite")
    fd.run()
    return fd, np.asarray(fd["pore.stagnant_gas_log_mole_fraction"], dtype=float)


def _openpnm_stagnant_film_vapor_diffusion(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    *,
    source_strength_bottom: np.ndarray | None = None,
    bottom_pores: np.ndarray | None = None,
    phase_change_molar_source_mol_per_s: np.ndarray | None = None,
    interface_pores: np.ndarray | list[int] | list[bool] | None = None,
    wet_pore_mask: np.ndarray | list[bool] | None = None,
) -> dict[str, Any]:
    """Reduced Aghighi--Gostick stagnant-film H2O diffusion formulation."""
    pn = case_bundle["network"]
    air = case_bundle["air"]
    meta = case_bundle["meta"]
    _sync_reduced_h2o_properties_with_fourier_temperature(case_bundle)
    conductance_model = _apply_reduced_stagnant_film_conductance_model(config, case_bundle)

    phase_change_source = _validate_phase_change_molar_source(phase_change_molar_source_mol_per_s, n_pores=pn.Np)
    if np.any(phase_change_source != 0.0):
        raise ValueError("The reduced equilibrium-interface formulation does not accept legacy phase-change source terms.")
    bottom = np.asarray(meta["bottom_face"] if bottom_pores is None else bottom_pores, dtype=int)
    top_channel = np.asarray(meta["top_channel"], dtype=int)
    top_rib = np.asarray(meta.get("top_rib", []), dtype=int)
    side_pores = np.setdiff1d(
        np.arange(pn.Np, dtype=int), np.union1d(np.union1d(bottom, top_channel), top_rib), assume_unique=False
    )
    if bottom.size == 0 or top_channel.size == 0:
        raise ValueError("The stagnant-film vapor solve requires bottom source and top-channel pores")
    wet_mask = _resolve_reduced_wet_pore_mask(config, pn, wet_pore_mask)
    active_conductance, mask_interface_pores, internal_wet_pores = _apply_reduced_wet_topology(air, pn, wet_mask)
    supplied_interface = _resolve_reduced_interface_pores(config, pn, interface_pores)
    if np.any(wet_mask):
        if supplied_interface.size and not np.array_equal(supplied_interface, mask_interface_pores):
            raise ValueError("With wet_pore_mask, supplied interface_pores must exactly match wet pores with a dry neighbour")
        wet_interface = mask_interface_pores
    else:
        wet_interface = supplied_interface
    if np.intersect1d(wet_interface, top_channel).size or np.intersect1d(wet_interface, bottom).size:
        raise ValueError("Wet interface pores cannot overlap channel Dirichlet or bottom source pores in Step 5")
    interface_log_x_b, interface_saturation_pressure = _reduced_equilibrium_interface_log_xb(case_bundle, wet_interface)

    temperature = np.asarray(air["pore.temperature"], dtype=float)
    pressure = np.asarray(air["pore.pressure"], dtype=float)
    c_channel = float(boundary_conditions["water_vapor_concentration_channel_mol_per_m3"])
    c_sat = float(boundary_conditions["water_vapor_saturation_concentration_mol_per_m3"])
    # The channel reservoir composition is prescribed by the operating point
    # (RH, channel temperature and total pressure), never inferred from the
    # adjacent GDL temperature field.
    x_h2o_channel = float(
        boundary_conditions["channel_water_vapor_partial_pressure_pa"]
        / boundary_conditions["total_pressure_pa"]
    )
    x_b_channel = h2o_mole_fraction_to_stagnant_mole_fraction(x_h2o_channel)
    x_b_channel_log = float(stagnant_mole_fraction_to_log_variable(x_b_channel))

    total_molar_concentration = pressure / (_UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * temperature)

    generation_area_mode, generation_area_m2 = _generation_area_m2(config, case_bundle, boundary_conditions)
    generated_water_rate = float(boundary_conditions["water_generation_molar_flux_mol_per_m2_s"]) * generation_area_m2
    if source_strength_bottom is None:
        source_weights = np.ones(bottom.size, dtype=float)
    else:
        source_weights = np.clip(np.asarray(source_strength_bottom, dtype=float), 0.0, None)
        if source_weights.shape != bottom.shape:
            raise ValueError("source_strength_bottom must have the same shape as bottom_pores for vapor diffusion")
    if not np.any(source_weights > 0.0):
        source_weights = np.ones(bottom.size, dtype=float)
    bottom_rates = generated_water_rate * source_weights / np.sum(source_weights)

    boundary_mode = str(
        config.get("reduced_vapor_transport", {}).get("channel_boundary_mode", "paper_dirichlet")
    ).strip().lower()
    if boundary_mode == "paper_dirichlet":
        channel_model, km = "dirichlet", 0.0
        transformed_channel_conductance = np.zeros(pn.Np, dtype=float)
    elif boundary_mode == "engineering_robin":
        channel_model, km, channel_volume_conductance = _channel_vapor_boundary_settings(config, case_bundle, top_channel)
        # The optional engineering-film coefficient is converted at the
        # prescribed channel reservoir state, not at a GDL pore state.
        channel_total_molar_concentration = float(boundary_conditions["total_pressure_pa"]) / (
            _UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * float(boundary_conditions["temperature_k"])
        )
        transformed_channel_conductance = channel_volume_conductance * channel_total_molar_concentration * float(x_b_channel)
    else:
        raise ValueError(
            "reduced_vapor_transport.channel_boundary_mode must be 'paper_dirichlet' or 'engineering_robin'"
        )
    fd, log_x_b = _run_openpnm_stagnant_film_transport(
        pn,
        air,
        case_bundle=case_bundle,
        top_channel=top_channel,
        bottom=bottom,
        channel_log_stagnant_mole_fraction=x_b_channel_log,
        bottom_rates=bottom_rates,
        channel_boundary_model=channel_model,
        channel_transformed_conductance_mol_per_s=transformed_channel_conductance,
        interface_pores=wet_interface,
        interface_log_stagnant_mole_fraction=interface_log_x_b,
        internal_wet_pores=internal_wet_pores,
    )
    x_b = log_variable_to_stagnant_mole_fraction(log_x_b)
    x_h2o = stagnant_mole_fraction_to_h2o_mole_fraction(x_b)
    pore_concentration = h2o_mole_fraction_to_concentration(
        x_h2o, temperature_k=temperature, pressure_pa=pressure
    )
    air["pore.h2o_vapor_concentration"] = pore_concentration
    # OpenPNM's signed rate at the channel Dirichlet pores is positive when
    # vapor leaves the GDL.  Retaining this sign is required when an external
    # reservoir supplies vapor to a condensing interface.
    vapor_outlet_rate = float(np.sum(fd.rate(pores=top_channel)))
    raw_interface_rate = np.zeros(pn.Np, dtype=float)
    if wet_interface.size:
        raw_interface_rate[wet_interface] = np.asarray(
            fd.rate(pores=wet_interface, mode="single"), dtype=float
        ).reshape(-1)
    # Controlled Step-5 analytical tests establish that OpenPNM's raw rate at
    # a fixed interface is positive for gas removal into that interface.  The
    # project therefore adopts the identical sign: positive = condensation.
    liquid_phase_change_rate = raw_interface_rate.copy()
    pore_condensation_rate = np.maximum(liquid_phase_change_rate, 0.0)
    pore_evaporation_rate = np.maximum(-liquid_phase_change_rate, 0.0)
    aggregate_rates = aggregate_liquid_phase_change_rates(liquid_phase_change_rate)
    total_liquid_phase_change_rate = aggregate_rates["total_liquid_phase_change_rate_mol_per_s"]
    mass_balance_error = generated_water_rate - vapor_outlet_rate - total_liquid_phase_change_rate
    zeros = np.zeros(pn.Np, dtype=float)
    transformed_conductance = np.asarray(air["throat.stagnant_film_diffusive_conductance"], dtype=float)
    transport_metadata = {
        **_vapor_transport_property_metadata(case_bundle),
        "formulation": "Aghighi-Gostick stagnant-film transformed variable X_B = ln(x_B)",
        "solver_quantity": "pore.stagnant_gas_log_mole_fraction",
        "solver_conductance_property": "throat.stagnant_film_diffusive_conductance",
        "h2o_mole_fraction_min": float(np.min(x_h2o)),
        "h2o_mole_fraction_max": float(np.max(x_h2o)),
        "stagnant_mole_fraction_min": float(np.min(x_b)),
        "stagnant_mole_fraction_max": float(np.max(x_b)),
        "log_stagnant_mole_fraction_min": float(np.min(log_x_b)),
        "log_stagnant_mole_fraction_max": float(np.max(log_x_b)),
        "stagnant_film_conductance_min_mol_per_s": float(np.min(transformed_conductance)),
        "stagnant_film_conductance_max_mol_per_s": float(np.max(transformed_conductance)),
        "wet_interface_pore_count": int(wet_interface.size),
        "wet_pore_count": int(np.count_nonzero(wet_mask)),
        "internal_wet_pore_count": int(internal_wet_pores.size),
        "channel_h2o_mole_fraction": float(x_h2o_channel),
        "channel_stagnant_mole_fraction": float(x_b_channel),
        "channel_log_stagnant_mole_fraction": float(x_b_channel_log),
        "channel_composition_source": "prescribed operating-point channel partial pressure / total pressure",
        "conductance_model": conductance_model,
        "conductance_formula": (
            "OpenPNM generic_diffusive with throat.diffusive_size_factors"
            if conductance_model == "openpnm_size_factors"
            else "Aghighi-Gostick Eq. (2) cD_AB(2r)^2/L and Eq. (3) series resistance"
        ),
        "saturation_pressure_model": SATURATION_PRESSURE_MODEL,
        "saturation_pressure_property": SATURATION_PRESSURE_PROPERTY,
        "saturation_pressure_temperature_source": "local Fourier pore.temperature",
        "saturation_pressure_units": "Pa",
    }
    return {
        "mode": "openpnm_fickian_stagnant_film_log_xb",
        "phase_change_mode": "equilibrium_interface" if wet_interface.size else "disabled",
        "pore.h2o_vapor_concentration": pore_concentration,
        "pore_water_vapor_concentration_mol_per_m3": pore_concentration,
        "pore.h2o_vapor_mole_fraction": x_h2o,
        "pore.stagnant_gas_mole_fraction": x_b,
        "pore.stagnant_gas_log_mole_fraction": log_x_b,
        "pore.raw_openpnm_interface_rate_mol_per_s": raw_interface_rate,
        "pore.liquid_phase_change_rate_mol_per_s": liquid_phase_change_rate,
        "interface_pores": wet_interface,
        "wet_pore_mask": wet_mask,
        "internal_wet_pores": internal_wet_pores,
        "throat.stagnant_film_diffusive_conductance_dry": np.asarray(
            air["throat.stagnant_film_diffusive_conductance_dry"], dtype=float
        ),
        "throat.stagnant_film_diffusive_conductance": active_conductance,
        "interface_equilibrium_log_stagnant_mole_fraction": interface_log_x_b,
        "interface_saturation_pressure_pa": interface_saturation_pressure,
        "pore.condensation_rate_mol_per_s": pore_condensation_rate,
        "pore.evaporation_rate_mol_per_s": pore_evaporation_rate,
        "pore.condensed_water_mol": zeros.copy(),
        "concentration_min_mol_per_m3": float(np.min(pore_concentration)),
        "concentration_max_mol_per_m3": float(np.max(pore_concentration)),
        "generated_water_rate_mol_per_s": float(generated_water_rate),
        "phase_change_source_rate_mol_per_s": 0.0,
        "net_vapor_source_rate_mol_per_s": float(generated_water_rate),
        "vapor_outlet_rate_mol_per_s": float(vapor_outlet_rate),
        "vapor_mass_balance_error_mol_per_s": float(mass_balance_error),
        **aggregate_rates,
        "phase_change_mass_balance_error_mol_per_s": float(mass_balance_error),
        "phase_change_iterations": 0,
        "phase_change_converged": True,
        "phase_change_mass_balance_converged": True,
        "phase_change_field_change_converged": True,
        "phase_change_iteration_history": [],
        "transport_property_metadata": transport_metadata,
        "vapor_flux_summary": {
            "solver": "openpnm_fickian",
            "phase_change_mode": "equilibrium_interface" if wet_interface.size else "disabled",
            "transport_formulation": "stagnant_film_log_xb",
            "conductance_model": conductance_model,
            "channel_boundary_concentration_mol_per_m3": c_channel,
            "channel_boundary_model": channel_model,
            "channel_mass_transfer_coefficient_m_per_s": km,
            "saturation_concentration_mol_per_m3": c_sat,
            "generation_area_mode": generation_area_mode,
            "generation_area_m2": float(generation_area_m2),
            "bottom_source_pore_count": int(bottom.size),
            "top_channel_pore_count": int(top_channel.size),
            "top_rib_no_flux_pore_count": int(top_rib.size),
            "interior_or_side_no_flux_pore_count": int(side_pores.size),
            "generated_water_rate_mol_per_s": float(generated_water_rate),
            "vapor_outlet_rate_mol_per_s": float(vapor_outlet_rate),
            "vapor_mass_balance_error_mol_per_s": float(mass_balance_error),
            **aggregate_rates,
            "wet_interface_pore_count": int(wet_interface.size),
            "wet_pore_count": int(np.count_nonzero(wet_mask)),
            "internal_wet_pore_count": int(internal_wet_pores.size),
            "transport_property_metadata": transport_metadata,
        },
        "description": "OpenPNM FickianDiffusion in X_B = ln(x_B) for H2O diffusion through stagnant cathode gas.",
    }


def _openpnm_fickian_vapor_diffusion(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    *,
    source_strength_bottom: np.ndarray | None = None,
    bottom_pores: np.ndarray | None = None,
    throat_liquid_volume_m3: np.ndarray | None = None,
    phase_change_molar_source_mol_per_s: np.ndarray | None = None,
) -> dict[str, Any]:
    pn = case_bundle["network"]
    air = case_bundle["air"]
    meta = case_bundle["meta"]

    bottom = np.asarray(meta["bottom_face"] if bottom_pores is None else bottom_pores, dtype=int)
    top_channel = np.asarray(meta["top_channel"], dtype=int)
    top_rib = np.asarray(meta.get("top_rib", []), dtype=int)
    side_pores = np.setdiff1d(
        np.arange(pn.Np, dtype=int),
        np.union1d(np.union1d(bottom, top_channel), top_rib),
        assume_unique=False,
    )

    c_channel = float(boundary_conditions["water_vapor_concentration_channel_mol_per_m3"])
    c_sat = float(boundary_conditions["water_vapor_saturation_concentration_mol_per_m3"])
    generation_area_mode, generation_area_m2 = _generation_area_m2(config, case_bundle, boundary_conditions)
    generated_water_rate_mol_per_s = (
        float(boundary_conditions["water_generation_molar_flux_mol_per_m2_s"]) * generation_area_m2
    )
    phase_change_source = _validate_phase_change_molar_source(
        phase_change_molar_source_mol_per_s, n_pores=pn.Np
    )
    total_phase_change_source_mol_per_s = float(np.sum(phase_change_source))
    net_vapor_source_rate_mol_per_s = (
        generated_water_rate_mol_per_s + total_phase_change_source_mol_per_s
    )

    if bottom.size == 0:
        raise ValueError("No bottom-face pores were found for the vapor source boundary")
    if top_channel.size == 0:
        raise ValueError("No top-channel pores were found for the vapor concentration boundary")
    channel_boundary_model, channel_mass_transfer_coefficient, channel_transfer_conductance = (
        _channel_vapor_boundary_settings(config, case_bundle, top_channel)
    )

    if source_strength_bottom is None:
        source_weights = np.ones(bottom.size, dtype=float)
    else:
        source_weights = np.asarray(source_strength_bottom, dtype=float).copy()
        if source_weights.shape != bottom.shape:
            raise ValueError(
                "source_strength_bottom must have the same shape as bottom_pores for vapor diffusion"
            )
    source_weights = np.clip(source_weights, 0.0, None)
    if not np.any(source_weights > 0.0):
        source_weights = np.ones(bottom.size, dtype=float)
    source_weights /= source_weights.sum()
    bottom_rates = generated_water_rate_mol_per_s * source_weights

    route = str(case_bundle.get("model_route", {}).get("active_mode", "")).strip().lower()
    conductance_property = (
        "throat.h2o_vapor_diffusive_conductance"
        if route == "reduced_aghighi_2017"
        else "throat.diffusive_conductance"
    )
    if conductance_property not in air.keys():
        raise KeyError(f"Selected vapor transport property {conductance_property!r} is unavailable")
    g_base = np.asarray(air[conductance_property]).copy()
    if throat_liquid_volume_m3 is None:
        gas_conductance = g_base
    else:
        liquid_volume = np.asarray(throat_liquid_volume_m3, dtype=float)
        throat_volume = np.asarray(pn["throat.volume"], dtype=float)
        if liquid_volume.shape != (pn.Nt,):
            raise ValueError("throat_liquid_volume_m3 must contain one liquid volume per throat")
        reduction = float(config.get("liquid_distribution", {}).get("gas_conductance_reduction_factor", 1.0e-6))
        if not 0.0 < reduction <= 1.0:
            raise ValueError("liquid_distribution.gas_conductance_reduction_factor must lie in (0, 1]")
        liquid_fraction = np.clip(liquid_volume / np.maximum(throat_volume, 1.0e-30), 0.0, 1.0)
        gas_conductance = g_base * (1.0 - liquid_fraction + reduction * liquid_fraction)
    air["throat.h2o_vapor_diffusive_conductance"] = gas_conductance

    phase_change_cfg = _phase_change_config(config)
    phase_change_mode = str(phase_change_cfg["phase_change_mode"])
    pseudo_time_s = max(float(phase_change_cfg["pseudo_time_s"]), 0.0)
    water_density_kg_per_m3 = max(float(phase_change_cfg["water_density_kg_per_m3"]), 1e-30)

    if phase_change_mode != "iterative_condensation_sink":
        fd, pore_concentration = _run_openpnm_vapor_transport(
            pn,
            air,
            top_channel=top_channel,
            bottom=bottom,
            channel_concentration=c_channel,
            bottom_rates=bottom_rates,
            channel_boundary_model=channel_boundary_model,
            channel_transfer_conductance_m3_per_s=channel_transfer_conductance,
            phase_change_molar_source_mol_per_s=phase_change_source,
        )
        pore_concentration = np.clip(pore_concentration, 0.0, c_sat * 10.0)
        air["pore.h2o_vapor_concentration"] = pore_concentration
        zeros = np.zeros(pn.Np, dtype=float)
        vapor_outlet_rate_mol_per_s = _channel_vapor_outlet_rate(
            pore_concentration, model=channel_boundary_model, top_channel=top_channel,
            channel_concentration=c_channel, conductance_m3_per_s=channel_transfer_conductance, fd=fd,
        )
        bottom_rate_check = abs(float(fd.rate(pores=bottom).sum()))
        vapor_mass_balance_error_mol_per_s = vapor_outlet_rate_mol_per_s - net_vapor_source_rate_mol_per_s
        return {
            "mode": "openpnm_fickian",
            "phase_change_mode": "disabled",
            "pore.h2o_vapor_concentration": pore_concentration,
            "pore_water_vapor_concentration_mol_per_m3": pore_concentration,
            "pore.condensation_rate_mol_per_s": zeros.copy(),
            "pore.condensed_water_mol": zeros.copy(),
            "concentration_min_mol_per_m3": float(pore_concentration.min()),
            "concentration_max_mol_per_m3": float(pore_concentration.max()),
            "generated_water_rate_mol_per_s": float(generated_water_rate_mol_per_s),
            "phase_change_source_rate_mol_per_s": float(total_phase_change_source_mol_per_s),
            "net_vapor_source_rate_mol_per_s": float(net_vapor_source_rate_mol_per_s),
            "vapor_outlet_rate_mol_per_s": float(vapor_outlet_rate_mol_per_s),
            "vapor_mass_balance_error_mol_per_s": float(vapor_mass_balance_error_mol_per_s),
            "total_condensation_rate_mol_per_s": 0.0,
            "phase_change_mass_balance_error_mol_per_s": float(vapor_mass_balance_error_mol_per_s),
            "phase_change_iterations": 0,
            "phase_change_converged": True,
            "phase_change_mass_balance_converged": True,
            "phase_change_field_change_converged": True,
            "phase_change_iteration_history": [],
            "vapor_flux_summary": {
                "solver": "openpnm_fickian",
                "phase_change_mode": "disabled",
                "channel_boundary_concentration_mol_per_m3": c_channel,
                "channel_boundary_model": channel_boundary_model,
                "channel_mass_transfer_coefficient_m_per_s": channel_mass_transfer_coefficient,
                "saturation_concentration_mol_per_m3": c_sat,
                "generation_area_mode": generation_area_mode,
                "generation_area_m2": float(generation_area_m2),
                "bottom_source_pore_count": int(bottom.size),
                "top_channel_pore_count": int(top_channel.size),
                "top_rib_no_flux_pore_count": int(top_rib.size),
                "interior_or_side_no_flux_pore_count": int(side_pores.size),
                "generated_water_rate_mol_per_s": float(generated_water_rate_mol_per_s),
                "phase_change_source_rate_mol_per_s": float(total_phase_change_source_mol_per_s),
                "net_vapor_source_rate_mol_per_s": float(net_vapor_source_rate_mol_per_s),
                "bottom_rate_check_mol_per_s": float(bottom_rate_check),
                "vapor_outlet_rate_mol_per_s": float(vapor_outlet_rate_mol_per_s),
                "vapor_mass_balance_error_mol_per_s": float(vapor_mass_balance_error_mol_per_s),
                "total_condensation_rate_mol_per_s": 0.0,
                "phase_change_mass_balance_error_mol_per_s": float(vapor_mass_balance_error_mol_per_s),
                "phase_change_iterations": 0,
                "phase_change_converged": True,
                "phase_change_mass_balance_converged": True,
                "phase_change_field_change_converged": True,
                "transport_property_metadata": _vapor_transport_property_metadata(case_bundle),
            },
            "transport_property_metadata": _vapor_transport_property_metadata(case_bundle),
            "description": (
                "OpenPNM Fickian water-vapor diffusion with fixed channel vapor concentration and a CL/GDL-side "
                "molar-rate source derived from the operating-point water-generation flux."
            ),
        }

    source_pores = np.setdiff1d(np.arange(pn.Np, dtype=int), np.union1d(bottom, top_channel), assume_unique=False)
    source_mask = np.zeros(pn.Np, dtype=bool)
    source_mask[source_pores] = True
    c_sat_pore = np.full(pn.Np, c_sat, dtype=float)
    air["pore.h2o_vapor_saturation_concentration"] = c_sat_pore
    area_per_pore = _estimate_condensation_area_per_pore(pn)
    air["pore.h2o_condensation_area"] = area_per_pore

    initial_fd, initial_concentration = _run_openpnm_vapor_transport(
        pn,
        air,
        top_channel=top_channel,
        bottom=bottom,
        channel_concentration=c_channel,
        bottom_rates=bottom_rates,
        channel_boundary_model=channel_boundary_model,
        channel_transfer_conductance_m3_per_s=channel_transfer_conductance,
        phase_change_molar_source_mol_per_s=phase_change_source,
    )
    pore_concentration = np.clip(initial_concentration, 0.0, c_sat * 10.0)
    condensation_rate = np.zeros(pn.Np, dtype=float)
    condensed_water_mol = np.zeros(pn.Np, dtype=float)
    phase_change_iterations = 0
    phase_change_converged = False
    phase_change_mass_balance_converged = False
    phase_change_condensation_rate_converged = False
    phase_change_field_change_converged = False
    previous_total_condensation_rate = None
    previous_condensation_rate_field = np.zeros(pn.Np, dtype=float)
    previous_s1 = np.zeros(pn.Np, dtype=float)
    previous_s2 = np.zeros(pn.Np, dtype=float)
    relaxation = float(np.clip(phase_change_cfg["condensation_relaxation_factor"], 0.0, 1.0))
    iteration_history: list[dict[str, Any]] = []
    iteration_field_snapshots: list[dict[str, np.ndarray]] = []
    fd = initial_fd

    for iteration in range(1, max(int(phase_change_cfg["max_iterations"]), 1) + 1):
        s1, s2, _ = _build_condensation_source(
            pore_concentration,
            c_sat_pore,
            area_per_pore,
            max(float(phase_change_cfg["sink_rate_constant_per_s"]), 0.0),
        )
        if iteration > 1 and relaxation < 1.0:
            s1 = relaxation * s1 + (1.0 - relaxation) * previous_s1
            s2 = relaxation * s2 + (1.0 - relaxation) * previous_s2
        previous_s1 = s1.copy()
        previous_s2 = s2.copy()
        air["pore.h2o_condensation_source.S1"] = s1
        air["pore.h2o_condensation_source.S2"] = s2
        fd, updated_concentration = _run_openpnm_vapor_transport(
            pn,
            air,
            top_channel=top_channel,
            bottom=bottom,
            channel_concentration=c_channel,
            bottom_rates=bottom_rates,
            channel_boundary_model=channel_boundary_model,
            channel_transfer_conductance_m3_per_s=channel_transfer_conductance,
            source_pores=source_pores,
            phase_change_molar_source_mol_per_s=phase_change_source,
        )
        pore_concentration = np.clip(updated_concentration, 0.0, c_sat * 10.0)
        _, _, condensation_rate = _build_condensation_source(
            pore_concentration,
            c_sat_pore,
            area_per_pore,
            max(float(phase_change_cfg["sink_rate_constant_per_s"]), 0.0),
        )
        condensation_rate = np.where(source_mask, condensation_rate, 0.0)
        vapor_outlet_rate_mol_per_s = _channel_vapor_outlet_rate(
            pore_concentration, model=channel_boundary_model, top_channel=top_channel,
            channel_concentration=c_channel, conductance_m3_per_s=channel_transfer_conductance, fd=fd,
        )
        actual_condensation_rate = max(net_vapor_source_rate_mol_per_s - vapor_outlet_rate_mol_per_s, 0.0)
        condensation_scale_floor = generated_water_rate_mol_per_s * float(phase_change_cfg["relative_tolerance"])
        relative_change = _safe_relative_change(
            actual_condensation_rate,
            previous_total_condensation_rate,
            condensation_scale_floor,
        )
        eps = max(
            generated_water_rate_mol_per_s * NUMERICAL_TOLERANCES.rate_relative_scale,
            NUMERICAL_TOLERANCES.positive_denominator,
        )
        field_metrics = _field_change_metrics(
            condensation_rate,
            previous_condensation_rate_field,
            eps=eps,
            activity_threshold_fraction=float(phase_change_cfg["condensation_rate_activity_threshold_fraction"]),
        )
        relative_field_change = float(field_metrics["L1_relative_change_condensation_rate"])
        phase_change_mass_balance_error = (
            net_vapor_source_rate_mol_per_s - vapor_outlet_rate_mol_per_s - actual_condensation_rate
        )
        phase_change_mass_balance_relative_error = abs(phase_change_mass_balance_error) / max(
            abs(generated_water_rate_mol_per_s),
            NUMERICAL_TOLERANCES.positive_denominator,
        )
        phase_change_mass_balance_converged = (
            abs(phase_change_mass_balance_error) <= float(phase_change_cfg["mass_balance_tolerance_mol_per_s"])
            or phase_change_mass_balance_relative_error <= float(phase_change_cfg["mass_balance_relative_tolerance"])
        )
        phase_change_condensation_rate_converged = (
            field_metrics["L1_relative_change_condensation_rate"]
            <= float(phase_change_cfg["condensation_rate_L1_relative_tolerance"])
            and field_metrics["L2_relative_change_condensation_rate"]
            <= float(phase_change_cfg["condensation_rate_L2_relative_tolerance"])
        )
        phase_change_field_change_converged = (
            field_metrics["active_field_L1_relative_change"]
            <= float(phase_change_cfg["active_field_L1_relative_tolerance"])
            and field_metrics["active_field_L2_relative_change"]
            <= float(phase_change_cfg["active_field_L2_relative_tolerance"])
            and phase_change_condensation_rate_converged
        )
        phase_change_iterations = iteration
        previous_total_condensation_rate = actual_condensation_rate
        iteration_history.append(
            {
                "iteration": int(iteration),
                "generated_water_rate_mol_per_s": float(generated_water_rate_mol_per_s),
                "phase_change_source_rate_mol_per_s": float(total_phase_change_source_mol_per_s),
                "net_vapor_source_rate_mol_per_s": float(net_vapor_source_rate_mol_per_s),
                "vapor_outlet_rate_mol_per_s": float(vapor_outlet_rate_mol_per_s),
                "total_condensation_rate_mol_per_s": float(actual_condensation_rate),
                "n_gen": float(generated_water_rate_mol_per_s),
                "n_out": float(vapor_outlet_rate_mol_per_s),
                "n_cond": float(actual_condensation_rate),
                "phase_change_mass_balance_error_mol_per_s": float(phase_change_mass_balance_error),
                "phase_change_mass_balance_relative_error": float(phase_change_mass_balance_relative_error),
                "mass_balance_error": float(phase_change_mass_balance_error),
                "relative_change_n_cond": None if not np.isfinite(relative_change) else float(relative_change),
                **field_metrics,
                "max_change_condensation_rate": float(field_metrics["max_abs_change_condensation_rate"]),
                "relative_field_change_condensation_rate": float(relative_field_change),
                "selected_pore_count": None,
                "selected_throat_count": None,
                "mean_liquid_saturation": None,
                "effective_diffusivity_m2_per_s": None,
                "relative_change_effective_diffusivity": None,
            }
        )
        iteration_field_snapshots.append(
            {
                "condensation_rate_mol_per_s": condensation_rate.copy(),
            }
        )
        previous_condensation_rate_field = condensation_rate.copy()
        if iteration >= max(int(phase_change_cfg["min_iterations_before_convergence_check"]), 1) and (
            phase_change_mass_balance_converged and phase_change_field_change_converged
        ):
            phase_change_converged = True
            break

    vapor_outlet_rate_mol_per_s = _channel_vapor_outlet_rate(
        pore_concentration, model=channel_boundary_model, top_channel=top_channel,
        channel_concentration=c_channel, conductance_m3_per_s=channel_transfer_conductance, fd=fd,
    )
    actual_condensation_rate = max(net_vapor_source_rate_mol_per_s - vapor_outlet_rate_mol_per_s, 0.0)
    raw_total_condensation_rate = float(np.sum(condensation_rate[source_pores]))
    if raw_total_condensation_rate > 0.0:
        condensation_rate = condensation_rate * (actual_condensation_rate / raw_total_condensation_rate)
    elif actual_condensation_rate > 0.0:
        excess_shape = np.maximum(pore_concentration - c_sat_pore, 0.0) * source_mask.astype(float)
        shape_sum = float(np.sum(excess_shape))
        if shape_sum > 0.0:
            condensation_rate = actual_condensation_rate * (excess_shape / shape_sum)
        else:
            condensation_rate = np.zeros(pn.Np, dtype=float)
            condensation_rate[source_pores] = actual_condensation_rate / max(source_pores.size, 1)
    else:
        condensation_rate = np.zeros(pn.Np, dtype=float)

    condensed_water_mol = condensation_rate * pseudo_time_s
    total_condensation_rate = float(np.sum(condensation_rate[source_pores]))
    bottom_rate_check = abs(float(fd.rate(pores=bottom).sum()))
    vapor_mass_balance_error_mol_per_s = vapor_outlet_rate_mol_per_s - net_vapor_source_rate_mol_per_s
    phase_change_mass_balance_error_mol_per_s = (
        net_vapor_source_rate_mol_per_s - vapor_outlet_rate_mol_per_s - total_condensation_rate
    )
    field_change_diagnosis = _diagnose_field_change(
        iteration_history,
        float(phase_change_cfg["field_change_tolerance"]),
    )
    air["pore.h2o_vapor_concentration"] = pore_concentration

    return {
        "mode": "openpnm_fickian",
        "phase_change_mode": "iterative_condensation_sink",
        "pore.h2o_vapor_concentration": pore_concentration,
        "pore_water_vapor_concentration_mol_per_m3": pore_concentration,
        "pore.h2o_vapor_saturation_concentration": c_sat_pore,
        "pore.condensation_rate_mol_per_s": condensation_rate,
        "pore.condensed_water_mol": condensed_water_mol,
        "concentration_min_mol_per_m3": float(pore_concentration.min()),
        "concentration_max_mol_per_m3": float(pore_concentration.max()),
        "generated_water_rate_mol_per_s": float(generated_water_rate_mol_per_s),
        "phase_change_source_rate_mol_per_s": float(total_phase_change_source_mol_per_s),
        "net_vapor_source_rate_mol_per_s": float(net_vapor_source_rate_mol_per_s),
        "vapor_outlet_rate_mol_per_s": float(vapor_outlet_rate_mol_per_s),
        "vapor_mass_balance_error_mol_per_s": float(vapor_mass_balance_error_mol_per_s),
        "total_condensation_rate_mol_per_s": float(total_condensation_rate),
        "phase_change_mass_balance_error_mol_per_s": float(phase_change_mass_balance_error_mol_per_s),
        "phase_change_iterations": int(phase_change_iterations),
        "phase_change_converged": bool(phase_change_converged),
        "phase_change_mass_balance_converged": bool(phase_change_mass_balance_converged),
        "phase_change_condensation_rate_converged": bool(phase_change_condensation_rate_converged),
        "phase_change_field_change_converged": bool(phase_change_field_change_converged),
        "phase_change_field_change_diagnosis": field_change_diagnosis,
        "phase_change_iteration_history": iteration_history,
        "_phase_change_iteration_fields": iteration_field_snapshots,
        "vapor_flux_summary": {
            "solver": "openpnm_fickian",
            "phase_change_mode": "iterative_condensation_sink",
            "channel_boundary_concentration_mol_per_m3": c_channel,
            "channel_boundary_model": channel_boundary_model,
            "channel_mass_transfer_coefficient_m_per_s": channel_mass_transfer_coefficient,
            "saturation_concentration_mol_per_m3": c_sat,
            "generation_area_mode": generation_area_mode,
            "generation_area_m2": float(generation_area_m2),
            "bottom_source_pore_count": int(bottom.size),
            "top_channel_pore_count": int(top_channel.size),
            "top_rib_no_flux_pore_count": int(top_rib.size),
            "interior_or_side_no_flux_pore_count": int(side_pores.size),
            "generated_water_rate_mol_per_s": float(generated_water_rate_mol_per_s),
            "phase_change_source_rate_mol_per_s": float(total_phase_change_source_mol_per_s),
            "net_vapor_source_rate_mol_per_s": float(net_vapor_source_rate_mol_per_s),
            "bottom_rate_check_mol_per_s": float(bottom_rate_check),
            "vapor_outlet_rate_mol_per_s": float(vapor_outlet_rate_mol_per_s),
            "vapor_mass_balance_error_mol_per_s": float(vapor_mass_balance_error_mol_per_s),
            "total_condensation_rate_mol_per_s": float(total_condensation_rate),
            "phase_change_mass_balance_error_mol_per_s": float(phase_change_mass_balance_error_mol_per_s),
            "phase_change_iterations": int(phase_change_iterations),
            "phase_change_converged": bool(phase_change_converged),
            "phase_change_mass_balance_converged": bool(phase_change_mass_balance_converged),
            "phase_change_condensation_rate_converged": bool(phase_change_condensation_rate_converged),
            "phase_change_field_change_converged": bool(phase_change_field_change_converged),
            "phase_change_field_change_diagnosis": field_change_diagnosis,
            "transport_property_metadata": _vapor_transport_property_metadata(case_bundle),
        },
        "transport_property_metadata": _vapor_transport_property_metadata(case_bundle),
        "description": (
            "OpenPNM Fickian water-vapor diffusion with a CL/GDL-side molar-rate source, a finite channel "
            "transfer resistance, and an iterative condensation sink applied through reactive transport."
        ),
    }


def solve_vapor_diffusion(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    *,
    source_strength_bottom: np.ndarray | None = None,
    bottom_pores: np.ndarray | None = None,
    throat_liquid_volume_m3: np.ndarray | None = None,
    phase_change_molar_source_mol_per_s: np.ndarray | None = None,
    interface_pores: np.ndarray | list[int] | list[bool] | None = None,
    wet_pore_mask: np.ndarray | list[bool] | None = None,
) -> dict[str, Any]:
    model_choices = config.get("model_choices", {})
    vapor_choice = dict(model_choices.get("vapor_diffusion", {"enabled": True, "mode": "heuristic"}))
    mode = str(vapor_choice.get("mode", "heuristic")).strip().lower()

    if mode == "heuristic":
        return _heuristic_vapor_diffusion(
            config,
            case_bundle,
            boundary_conditions,
            source_strength_bottom=source_strength_bottom,
            bottom_pores=bottom_pores,
        )
    if mode == "openpnm_fickian":
        reduced_formulation = _reduced_vapor_transport_formulation(config, case_bundle)
        if reduced_formulation == "stagnant_film_log_xb":
            return _openpnm_stagnant_film_vapor_diffusion(
                config,
                case_bundle,
                boundary_conditions,
                source_strength_bottom=source_strength_bottom,
                bottom_pores=bottom_pores,
                phase_change_molar_source_mol_per_s=phase_change_molar_source_mol_per_s,
                interface_pores=interface_pores,
                wet_pore_mask=wet_pore_mask,
            )
        if reduced_formulation == "concentration_fickian":
            # Explicit comparison path: same concentration Fickian equation
            # as Step 3, but synchronized with the latest Fourier field.
            _sync_reduced_h2o_properties_with_fourier_temperature(case_bundle)
        return _openpnm_fickian_vapor_diffusion(
            config,
            case_bundle,
            boundary_conditions,
            source_strength_bottom=source_strength_bottom,
            bottom_pores=bottom_pores,
            throat_liquid_volume_m3=throat_liquid_volume_m3,
            phase_change_molar_source_mol_per_s=phase_change_molar_source_mol_per_s,
        )
    raise NotImplementedError(f"Unsupported vapor_diffusion mode: {mode!r}")
