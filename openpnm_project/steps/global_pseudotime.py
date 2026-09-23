from __future__ import annotations

"""Paper Eq. (19) pseudo-time coupling for the persistent water clusters."""

from copy import deepcopy
from typing import Any

import numpy as np

from ..constants import WATER_MOLAR_MASS_KG_PER_MOL
from ..numerical_tolerances import NUMERICAL_TOLERANCES
from .cluster_events import (
    grow_cluster_liquid,
    merge_touching_clusters,
    next_cluster_growth_event,
    next_cluster_retraction_event,
    withdraw_cluster_liquid,
)
from .cluster_state import VOLUME_TOLERANCE_M3, refresh_cluster_state
from .heat_transfer import solve_heat_transfer
from .interfacial_phase_change import apply_interfacial_phase_change
from .relative_humidity import compute_relative_humidity
from .vapor_diffusion import solve_vapor_diffusion


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    raw = dict(config.get("global_pseudotime", {}))
    values = {
        "enabled": bool(raw.get("enabled", False)),
        "max_events": int(raw.get("max_events", 20)),
        "max_time_s": float(raw.get("max_time_s", 1.0e5)),
        "minimum_cluster_rate_mol_per_s": float(raw.get("minimum_cluster_rate_mol_per_s", NUMERICAL_TOLERANCES.minimum_cluster_rate_mol_per_s)),
        "retraction_mode": str(raw.get("retraction_mode", "quasi_static_receding_ip")).strip().lower(),
        "receding_contact_angle_deg": float(
            raw.get("receding_contact_angle_deg", config.get("reversible_clusters", {}).get("receding_contact_angle_deg", 95.0))
        ),
        "convergence_check_enabled": bool(raw.get("convergence_check_enabled", True)),
        "minimum_consecutive_converged_iterations": int(raw.get("minimum_consecutive_converged_iterations", 2)),
        "temperature_absolute_tolerance_k": float(raw.get("temperature_absolute_tolerance_k", NUMERICAL_TOLERANCES.temperature_absolute_k)),
        "relative_humidity_tolerance": float(raw.get("relative_humidity_tolerance", NUMERICAL_TOLERANCES.relative_humidity)),
        "liquid_saturation_tolerance": float(raw.get("liquid_saturation_tolerance", NUMERICAL_TOLERANCES.liquid_saturation)),
        "phase_change_mass_balance_relative_tolerance": float(
            raw.get("phase_change_mass_balance_relative_tolerance", NUMERICAL_TOLERANCES.phase_change_mass_balance_relative)
        ),
        "water_conservation_absolute_tolerance_mol_per_s": float(
            raw.get("water_conservation_absolute_tolerance_mol_per_s", NUMERICAL_TOLERANCES.phase_change_mass_balance_mol_per_s)
        ),
        "water_conservation_relative_tolerance": float(
            raw.get("water_conservation_relative_tolerance", NUMERICAL_TOLERANCES.mass_balance_relative)
        ),
        "cluster_rate_tolerance_mol_per_s": float(
            raw.get("cluster_rate_tolerance_mol_per_s", raw.get("minimum_cluster_rate_mol_per_s", NUMERICAL_TOLERANCES.minimum_cluster_rate_mol_per_s))
        ),
        "fixed_topology_max_iterations": int(raw.get("fixed_topology_max_iterations", 40)),
        "fixed_topology_vapor_concentration_relative_tolerance": float(
            raw.get("fixed_topology_vapor_concentration_relative_tolerance", NUMERICAL_TOLERANCES.vapor_concentration_relative)
        ),
        "fixed_topology_temperature_absolute_tolerance_k": float(
            raw.get("fixed_topology_temperature_absolute_tolerance_k", NUMERICAL_TOLERANCES.temperature_absolute_k)
        ),
        "fixed_topology_phase_change_rate_relative_tolerance": float(
            raw.get("fixed_topology_phase_change_rate_relative_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative)
        ),
        "fixed_topology_vapor_concentration_relaxation": float(raw.get("fixed_topology_vapor_concentration_relaxation", 1.0)),
        "fixed_topology_temperature_relaxation": float(raw.get("fixed_topology_temperature_relaxation", 1.0)),
        "fixed_topology_phase_change_rate_relaxation": float(raw.get("fixed_topology_phase_change_rate_relaxation", 1.0)),
        "breakthrough_termination_mode": str(raw.get("breakthrough_termination_mode", "paper_stop")).strip().lower(),
    }
    liquid_outlet = dict(raw.get("liquid_outlet", {}))
    values["liquid_outlet_enabled"] = bool(liquid_outlet.get("enabled", False))
    values["liquid_outlet_rate_m3_per_s"] = float(liquid_outlet.get("prescribed_rate_m3_per_s", 0.0))
    if values["max_events"] < 1 or values["max_time_s"] <= 0.0 or values["minimum_cluster_rate_mol_per_s"] < 0.0:
        raise ValueError("global_pseudotime requires positive max_events/max_time_s and non-negative minimum rate")
    if values["fixed_topology_max_iterations"] < 2:
        raise ValueError("global_pseudotime.fixed_topology_max_iterations must be >= 2")
    for key in (
        "fixed_topology_vapor_concentration_relaxation",
        "fixed_topology_temperature_relaxation",
        "fixed_topology_phase_change_rate_relaxation",
    ):
        if not 0.0 < values[key] <= 1.0:
            raise ValueError(f"global_pseudotime.{key} must lie in (0, 1]")
    if values["retraction_mode"] not in {"quasi_static_receding_ip", "prescribed_pressure"}:
        raise ValueError("global_pseudotime.retraction_mode must be 'quasi_static_receding_ip' or 'prescribed_pressure'")
    if values["retraction_mode"] == "prescribed_pressure":
        values["gas_liquid_pressure_difference_pa"] = float(raw.get("gas_liquid_pressure_difference_pa", -1.0))
        if values["gas_liquid_pressure_difference_pa"] < 0.0:
            raise ValueError("prescribed_pressure retraction requires gas_liquid_pressure_difference_pa >= 0")
    if values["breakthrough_termination_mode"] not in {"paper_stop", "continue_with_liquid_outlet"}:
        raise ValueError("global_pseudotime.breakthrough_termination_mode must be 'paper_stop' or 'continue_with_liquid_outlet'")
    if values["liquid_outlet_rate_m3_per_s"] < 0.0:
        raise ValueError("global_pseudotime.liquid_outlet.prescribed_rate_m3_per_s must be non-negative")
    if values["breakthrough_termination_mode"] == "continue_with_liquid_outlet" and (
        not values["liquid_outlet_enabled"] or values["liquid_outlet_rate_m3_per_s"] <= 0.0
    ):
        raise ValueError(
            "continue_with_liquid_outlet requires global_pseudotime.liquid_outlet.enabled and a positive prescribed rate"
        )
    if values["minimum_consecutive_converged_iterations"] < 1:
        raise ValueError("global_pseudotime.minimum_consecutive_converged_iterations must be >= 1")
    for key in (
        "temperature_absolute_tolerance_k",
        "relative_humidity_tolerance",
        "liquid_saturation_tolerance",
        "phase_change_mass_balance_relative_tolerance",
        "water_conservation_absolute_tolerance_mol_per_s",
        "water_conservation_relative_tolerance",
        "cluster_rate_tolerance_mol_per_s",
        "fixed_topology_vapor_concentration_relative_tolerance",
        "fixed_topology_temperature_absolute_tolerance_k",
        "fixed_topology_phase_change_rate_relative_tolerance",
    ):
        if values[key] < 0.0:
            raise ValueError(f"global_pseudotime.{key} must be non-negative")
    return values


def _phase_state_from_cluster_state(state: dict[str, Any], case_bundle: dict[str, Any]) -> dict[str, Any]:
    pn = case_bundle["network"]
    conns = np.asarray(pn["throat.conns"], dtype=int)
    pore_volume = np.asarray(pn["pore.volume"], dtype=float)
    pore_liquid = np.asarray(state["pore_liquid_volume_m3"], dtype=float)
    pore_mask = pore_liquid > VOLUME_TOLERANCE_M3
    throat_interface = np.logical_xor(pore_mask[conns[:, 0]], pore_mask[conns[:, 1]])
    liquid_interface = np.zeros(pn.Np, dtype=bool)
    gas_interface = np.zeros(pn.Np, dtype=bool)
    for throat in np.flatnonzero(throat_interface):
        p0, p1 = conns[throat]
        liquid, gas = (int(p0), int(p1)) if pore_mask[p0] else (int(p1), int(p0))
        liquid_interface[liquid] = True
        gas_interface[gas] = True
    return {
        "pore_liquid_volume_m3": pore_liquid.copy(),
        "pore_liquid_saturation": pore_liquid / np.maximum(pore_volume, NUMERICAL_TOLERANCES.positive_denominator),
        "pore_liquid_mask": pore_mask,
        "pore_gas_mask": ~pore_mask,
        "pore_liquid_interface_mask": liquid_interface,
        "pore_gas_liquid_interface_mask": gas_interface,
        "throat_gas_liquid_interface_mask": throat_interface,
        "persistent_cluster_state": True,
    }


def _cluster_volume_rates(
    state: dict[str, Any], phase_change: dict[str, Any], density_kg_per_m3: float) -> dict[int, float]:
    pore_ids = np.asarray(state["pore_cluster_id"], dtype=int)
    molar_rates = np.asarray(phase_change["pore_liquid_inventory_rate_mol_per_s"], dtype=float)
    result: dict[int, float] = {}
    factor = WATER_MOLAR_MASS_KG_PER_MOL / density_kg_per_m3
    for record in state["clusters"]:
        cluster_id = int(record["cluster_id"])
        result[cluster_id] = float(np.sum(molar_rates[pore_ids == cluster_id]) * factor)
    return result


def _quasi_static_drive_pa(case_bundle: dict[str, Any], theta_rec_deg: float) -> float:
    """A quasi-static drainage closure: the selected receding meniscus is at threshold."""
    pn = case_bundle["network"]
    sigma = np.asarray(case_bundle["water"].get("throat.surface_tension", np.full(pn.Nt, 0.072)), dtype=float)
    radius = 0.5 * np.asarray(pn["throat.diameter"], dtype=float)
    thresholds = np.abs(-2.0 * sigma * np.cos(np.radians(theta_rec_deg)) / np.maximum(radius, NUMERICAL_TOLERANCES.positive_denominator))
    return float(np.max(thresholds))


def _candidate_event(
    state: dict[str, Any], case_bundle: dict[str, Any], rates_m3_s: dict[int, float], settings: dict[str, Any]) -> dict[str, Any] | None:
    candidates: list[dict[str, Any]] = []
    drive = (
        _quasi_static_drive_pa(case_bundle, float(settings["receding_contact_angle_deg"]))
        if settings["retraction_mode"] == "quasi_static_receding_ip"
        else float(settings["gas_liquid_pressure_difference_pa"])
    )
    for cluster_id, rate in rates_m3_s.items():
        if abs(rate) <= float(settings["minimum_cluster_rate_mol_per_s"]) * WATER_MOLAR_MASS_KG_PER_MOL / 997.0:
            continue
        if rate > 0.0:
            next_event = next_cluster_growth_event(state, case_bundle, cluster_id=cluster_id)
            kind = "growth"
        else:
            next_event = next_cluster_retraction_event(
                state,
                case_bundle,
                cluster_id=cluster_id,
                gas_liquid_pressure_difference_pa=drive,
                receding_contact_angle_deg=float(settings["receding_contact_angle_deg"]),
            )
            kind = "retraction"
        if next_event is None or float(next_event["volume_m3"]) <= VOLUME_TOLERANCE_M3:
            continue
        candidates.append(
            {
                "cluster_id": cluster_id,
                "kind": kind,
                "rate_m3_s": float(rate),
                "next_event": next_event,
                "event_time_s": float(next_event["volume_m3"]) / abs(float(rate)),
                "gas_liquid_pressure_difference_pa": drive,
            }
        )
    return min(candidates, key=lambda item: (item["event_time_s"], item["cluster_id"])) if candidates else None


def _convergence_metrics(
    state: dict[str, Any],
    case_bundle: dict[str, Any],
    heat: dict[str, Any],
    rh: dict[str, Any],
    phase_change: dict[str, Any],
    rates_m3_s: dict[int, float],
    previous: dict[str, np.ndarray] | None,
    settings: dict[str, Any],
    density_kg_per_m3: float,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    pore_volume = np.asarray(case_bundle["network"]["pore.volume"], dtype=float)
    saturation = np.asarray(state["pore_liquid_volume_m3"], dtype=float) / np.maximum(pore_volume, NUMERICAL_TOLERANCES.positive_denominator)
    current = {
        "temperature_k": np.asarray(heat["pore_temperature_k"], dtype=float).copy(),
        "relative_humidity": np.asarray(rh["pore_relative_humidity"], dtype=float).copy(),
        "liquid_saturation": saturation.copy(),
    }
    if previous is None:
        delta_temperature = float("inf")
        delta_rh = float("inf")
        delta_saturation = float("inf")
    else:
        delta_temperature = float(np.max(np.abs(current["temperature_k"] - previous["temperature_k"])))
        delta_rh = float(np.max(np.abs(current["relative_humidity"] - previous["relative_humidity"])))
        delta_saturation = float(np.max(np.abs(current["liquid_saturation"] - previous["liquid_saturation"])))
    total_phase_rate = abs(float(phase_change["total_interfacial_phase_change_rate_mol_per_s"]))
    phase_balance_error = abs(float(phase_change["phase_change_mass_balance_error_mol_per_s"]))
    phase_balance_relative_error = phase_balance_error / max(total_phase_rate, NUMERICAL_TOLERANCES.positive_denominator)
    max_cluster_rate_mol_per_s = max(
        (abs(float(rate)) * density_kg_per_m3 / WATER_MOLAR_MASS_KG_PER_MOL for rate in rates_m3_s.values()),
        default=0.0,
    )
    checks = {
        "temperature": delta_temperature <= float(settings["temperature_absolute_tolerance_k"]),
        "relative_humidity": delta_rh <= float(settings["relative_humidity_tolerance"]),
        "liquid_saturation": delta_saturation <= float(settings["liquid_saturation_tolerance"]),
        "phase_change_mass_balance": phase_balance_relative_error <= float(
            settings["phase_change_mass_balance_relative_tolerance"]
        ),
        "cluster_rate": max_cluster_rate_mol_per_s <= float(settings["cluster_rate_tolerance_mol_per_s"]),
    }
    return {
        "max_temperature_change_k": delta_temperature,
        "max_relative_humidity_change": delta_rh,
        "max_liquid_saturation_change": delta_saturation,
        "phase_change_mass_balance_relative_error": phase_balance_relative_error,
        "max_cluster_rate_mol_per_s": max_cluster_rate_mol_per_s,
        "checks": checks,
        "all_checks_passed": bool(all(checks.values())),
    }, current


def _through_plane_breakthrough_ids(state: dict[str, Any]) -> list[int]:
    """Return only clusters that form a continuous CL/GDL-to-channel path."""
    return [
        int(record["cluster_id"])
        for record in state["clusters"]
        if bool(record.get("through_plane_connected", False))
    ]


def _water_balance_diagnostics(
    *,
    vapor: dict[str, Any],
    phase_change: dict[str, Any],
    storage_before_m3: float,
    storage_after_m3: float,
    dt_s: float,
    density_kg_per_m3: float,
    liquid_outlet: dict[str, Any] | None,
    vapor_storage_before_mol: float | None = None,
    vapor_storage_after_mol: float | None = None,
    absolute_tolerance_mol_per_s: float = NUMERICAL_TOLERANCES.phase_change_mass_balance_mol_per_s,
    relative_tolerance: float = NUMERICAL_TOLERANCES.mass_balance_relative,
) -> dict[str, Any]:
    """Report the global pseudo-time-step water conservation residual.

    Positive storage denotes accumulation. Condensation and evaporation are
    internal vapor--liquid transfers, so they cancel from the global residual.
    The present Fickian solve is steady state; therefore vapor storage is zero
    unless a future transient vapor model supplies both inventories.
    """
    generation = float(vapor.get("generated_water_rate_mol_per_s") or 0.0)
    vapor_outlet = float(vapor.get("vapor_outlet_rate_mol_per_s") or 0.0)
    condensation = float(phase_change.get("total_condensation_rate_mol_per_s") or 0.0)
    evaporation = float(phase_change.get("total_evaporation_rate_mol_per_s") or 0.0)
    removed_volume = float((liquid_outlet or {}).get("removed_volume_m3", 0.0))
    molar_volume = WATER_MOLAR_MASS_KG_PER_MOL / density_kg_per_m3
    storage_change = float(storage_after_m3 - storage_before_m3)
    if dt_s > 0.0:
        storage_rate = storage_change / dt_s / molar_volume
        liquid_outlet_rate = removed_volume / dt_s / molar_volume
    else:
        storage_rate = 0.0
        liquid_outlet_rate = 0.0
    vapor_storage_applicable = vapor_storage_before_mol is not None and vapor_storage_after_mol is not None
    vapor_storage_change = (
        float(vapor_storage_after_mol) - float(vapor_storage_before_mol)
        if vapor_storage_applicable
        else 0.0
    )
    vapor_storage_rate = vapor_storage_change / dt_s if vapor_storage_applicable and dt_s > 0.0 else 0.0
    vapor_residual = generation - vapor_outlet - condensation + evaporation
    liquid_residual = condensation - evaporation - storage_rate - liquid_outlet_rate
    total_residual = generation - vapor_outlet - liquid_outlet_rate - storage_rate - vapor_storage_rate
    normalization_rate = max(
        abs(generation),
        abs(vapor_outlet),
        abs(liquid_outlet_rate),
        abs(storage_rate),
        abs(vapor_storage_rate),
        NUMERICAL_TOLERANCES.positive_denominator,
    )
    normalized_residual = abs(total_residual) / normalization_rate
    conservation_tolerance = max(
        float(absolute_tolerance_mol_per_s), float(relative_tolerance) * normalization_rate
    )
    return {
        "water_generation_rate_mol_per_s": generation,
        "vapor_outlet_rate_mol_per_s": vapor_outlet,
        "condensation_rate_mol_per_s": condensation,
        "evaporation_rate_mol_per_s": evaporation,
        "liquid_storage_change_m3": storage_change,
        "liquid_storage_rate_mol_per_s": storage_rate,
        "liquid_outlet_volume_m3": removed_volume,
        "liquid_outlet_rate_mol_per_s": liquid_outlet_rate,
        "vapor_storage_applicable": vapor_storage_applicable,
        "vapor_storage_change_mol": vapor_storage_change,
        "vapor_storage_rate_mol_per_s": vapor_storage_rate,
        "vapor_phase_residual_mol_per_s": vapor_residual,
        "liquid_phase_residual_mol_per_s": liquid_residual,
        "total_water_residual_mol_per_s": total_residual,
        "global_water_conservation_residual_mol_per_s": total_residual,
        "global_water_conservation_residual_normalized": normalized_residual,
        "global_water_conservation_tolerance_mol_per_s": conservation_tolerance,
        "global_water_conservation_within_tolerance": bool(abs(total_residual) <= conservation_tolerance),
    }


def _relative_field_change(current: np.ndarray, previous: np.ndarray, *, floor: float) -> float:
    """Return a scale-safe maximum relative change for a fixed-topology field."""
    current = np.asarray(current, dtype=float)
    previous = np.asarray(previous, dtype=float)
    if current.shape != previous.shape:
        raise ValueError("Fixed-topology coupling fields must retain their pore-wise shape")
    scale = np.maximum(np.maximum(np.abs(current), np.abs(previous)), float(floor))
    return float(np.max(np.abs(current - previous) / scale)) if current.size else 0.0


def _under_relax(current: np.ndarray, previous: np.ndarray | None, factor: float) -> np.ndarray:
    """Apply Picard under-relaxation; a factor of one keeps the raw field."""
    current = np.asarray(current, dtype=float)
    if previous is None:
        return current.copy()
    previous = np.asarray(previous, dtype=float)
    if current.shape != previous.shape:
        raise ValueError("Under-relaxed fixed-topology fields must retain their pore-wise shape")
    return float(factor) * current + (1.0 - float(factor)) * previous


def _run_fixed_topology_coupling(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    state: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Converge vapor, heat and phase-change rate without changing topology.

    The phase-change source from iteration ``k`` is inserted directly into the
    Fickian balance at ``k + 1``.  Cluster volumes and connectivity are read
    only; capillary growth/retraction remains exclusively in the outer loop.
    """
    pn = case_bundle["network"]
    phase_state = _phase_state_from_cluster_state(state, case_bundle)
    liquid_throat_volume = np.asarray(state["throat_liquid_volume_m3"], dtype=float)
    vapor_source = np.zeros(pn.Np, dtype=float)
    latent_heat_source = np.zeros(pn.Np, dtype=float)
    previous_vapor: np.ndarray | None = None
    previous_temperature: np.ndarray | None = None
    previous_phase_rate: np.ndarray | None = None
    previous_vapor_source: np.ndarray | None = None
    history: list[dict[str, Any]] = []
    vapor: dict[str, Any] | None = None
    heat: dict[str, Any] | None = None
    rh: dict[str, Any] | None = None
    phase_change: dict[str, Any] | None = None

    for iteration in range(1, int(settings["fixed_topology_max_iterations"]) + 1):
        vapor = solve_vapor_diffusion(
            config,
            case_bundle,
            boundary_conditions,
            throat_liquid_volume_m3=liquid_throat_volume,
            phase_change_molar_source_mol_per_s=vapor_source,
        )
        raw_vapor_field = np.asarray(vapor["pore_water_vapor_concentration_mol_per_m3"], dtype=float)
        vapor_field = _under_relax(
            raw_vapor_field,
            previous_vapor,
            float(settings["fixed_topology_vapor_concentration_relaxation"]),
        )
        vapor = dict(vapor)
        vapor["pore_water_vapor_concentration_mol_per_m3"] = vapor_field
        vapor["pore.h2o_vapor_concentration"] = vapor_field

        # Predictor: use the latent heat generated by the latest phase-change
        # rate from the previous nonlinear iteration (zero initially).
        heat_predictor = solve_heat_transfer(
            config, case_bundle, boundary_conditions, pore_heat_source_w=latent_heat_source
        )
        predictor_temperature = np.asarray(heat_predictor["pore_temperature_k"], dtype=float)
        predictor_heat = dict(heat_predictor)
        predictor_heat["pore_temperature_k"] = _under_relax(
            predictor_temperature,
            previous_temperature,
            float(settings["fixed_topology_temperature_relaxation"]),
        )
        predictor_rh = compute_relative_humidity(config, case_bundle, boundary_conditions, vapor, predictor_heat)
        predictor_phase_change = apply_interfacial_phase_change(
            config, case_bundle, predictor_rh, phase_state
        )

        # Corrector: immediately rebuild the heat source from the just
        # evaluated interface rate and resolve heat before accepting T/RH/rate.
        heat = solve_heat_transfer(
            config,
            case_bundle,
            boundary_conditions,
            pore_heat_source_w=np.asarray(predictor_phase_change["pore_latent_heat_rate_w"], dtype=float),
        )
        raw_temperature_field = np.asarray(heat["pore_temperature_k"], dtype=float)
        temperature_field = _under_relax(
            raw_temperature_field,
            previous_temperature,
            float(settings["fixed_topology_temperature_relaxation"]),
        )
        heat = dict(heat)
        heat["pore_temperature_k"] = temperature_field
        # The accepted interface rate therefore uses the corrected, latest
        # temperature and its corresponding saturation concentration.
        rh = compute_relative_humidity(config, case_bundle, boundary_conditions, vapor, heat)
        phase_change = apply_interfacial_phase_change(config, case_bundle, rh, phase_state)
        raw_phase_rate_field = np.asarray(phase_change["pore_liquid_inventory_rate_mol_per_s"], dtype=float)
        phase_rate_field = _under_relax(
            raw_phase_rate_field,
            previous_phase_rate,
            float(settings["fixed_topology_phase_change_rate_relaxation"]),
        )
        raw_vapor_source = np.asarray(phase_change["pore_vapor_phase_change_source_mol_per_s"], dtype=float)
        vapor_source_next = _under_relax(
            raw_vapor_source,
            previous_vapor_source,
            float(settings["fixed_topology_phase_change_rate_relaxation"]),
        )
        latent_heat = float(config.get("interfacial_phase_change", {}).get("latent_heat_vaporization_j_per_mol", 40_650.0))
        phase_change = dict(phase_change)
        phase_change["pore_raw_liquid_inventory_rate_mol_per_s"] = raw_phase_rate_field
        phase_change["pore_raw_vapor_phase_change_source_mol_per_s"] = raw_vapor_source
        phase_change["pore_liquid_inventory_rate_mol_per_s"] = phase_rate_field
        phase_change["pore_vapor_phase_change_source_mol_per_s"] = vapor_source_next
        phase_change["pore_latent_heat_rate_w"] = phase_rate_field * latent_heat
        phase_change["total_interfacial_phase_change_rate_mol_per_s"] = float(np.sum(phase_rate_field))
        phase_change["total_condensation_rate_mol_per_s"] = float(np.sum(np.clip(phase_rate_field, 0.0, None)))
        phase_change["total_evaporation_rate_mol_per_s"] = float(-np.sum(np.clip(phase_rate_field, None, 0.0)))
        phase_change["total_latent_heat_rate_w"] = float(np.sum(phase_change["pore_latent_heat_rate_w"]))
        phase_change["vapor_phase_change_mapping_error_mol_per_s"] = float(
            np.sum(vapor_source_next) + np.sum(phase_rate_field)
        )
        mapping_tolerance = max(
            NUMERICAL_TOLERANCES.phase_change_mass_balance_mol_per_s,
            float(settings["phase_change_mass_balance_relative_tolerance"])
            * abs(float(np.sum(phase_rate_field))),
        )
        phase_change["vapor_phase_change_mapping_tolerance_mol_per_s"] = float(mapping_tolerance)
        phase_change["vapor_phase_change_mapping_within_tolerance"] = bool(
            abs(float(phase_change["vapor_phase_change_mapping_error_mol_per_s"])) <= mapping_tolerance
        )
        if previous_vapor is None:
            vapor_change = float("inf")
            temperature_change = float("inf")
            phase_rate_change = float("inf")
        else:
            vapor_change = _relative_field_change(
                vapor_field, previous_vapor, floor=NUMERICAL_TOLERANCES.concentration_floor_mol_per_m3
            )
            temperature_change = float(np.max(np.abs(temperature_field - previous_temperature)))
            phase_rate_change = _relative_field_change(
                phase_rate_field, previous_phase_rate, floor=NUMERICAL_TOLERANCES.minimum_cluster_rate_mol_per_s
            )
        checks = {
            "vapor_concentration": vapor_change <= float(settings["fixed_topology_vapor_concentration_relative_tolerance"]),
            "temperature": temperature_change <= float(settings["fixed_topology_temperature_absolute_tolerance_k"]),
            "phase_change_rate": phase_rate_change <= float(settings["fixed_topology_phase_change_rate_relative_tolerance"]),
        }
        history.append(
            {
                "iteration": iteration,
                "max_relative_vapor_concentration_change": vapor_change,
                "max_temperature_change_k": temperature_change,
                "max_relative_phase_change_rate_change": phase_rate_change,
                "relaxation": {
                    "vapor_concentration": float(settings["fixed_topology_vapor_concentration_relaxation"]),
                    "temperature": float(settings["fixed_topology_temperature_relaxation"]),
                    "phase_change_rate": float(settings["fixed_topology_phase_change_rate_relaxation"]),
                },
                "checks": checks,
                "all_checks_passed": bool(all(checks.values())),
            }
        )
        if iteration > 1 and all(checks.values()):
            return {
                "converged": True,
                "iterations": iteration,
                "history": history,
                "vapor_diffusion": vapor,
                "heat_transfer": heat,
                "relative_humidity": rh,
                "interfacial_phase_change": phase_change,
                "diagnostic": "fixed_topology_converged",
            }
        previous_vapor = vapor_field.copy()
        previous_temperature = temperature_field.copy()
        previous_phase_rate = phase_rate_field.copy()
        previous_vapor_source = vapor_source_next.copy()
        vapor_source = vapor_source_next
        latent_heat_source = np.asarray(phase_change["pore_latent_heat_rate_w"], dtype=float).copy()

    return {
        "converged": False,
        "iterations": int(settings["fixed_topology_max_iterations"]),
        "history": history,
        "vapor_diffusion": vapor,
        "heat_transfer": heat,
        "relative_humidity": rh,
        "interfacial_phase_change": phase_change,
        "diagnostic": (
            "fixed_topology_max_iterations_reached: vapor concentration, temperature, and/or phase-change "
            "rate did not satisfy the configured convergence criteria"
        ),
    }


def _remove_liquid_at_channel_outlet(
    state: dict[str, Any],
    case_bundle: dict[str, Any],
    cluster_ids: list[int],
    requested_volume_m3: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply a prescribed liquid outlet only at channel-facing pores.

    This is a conservative boundary-flux closure, not a liquid-pressure model.
    It removes liquid exclusively from top-channel pores belonging to a verified
    through-plane cluster; water elsewhere in the GDL is never deleted.
    """
    if requested_volume_m3 <= VOLUME_TOLERANCE_M3 or not cluster_ids:
        return state, {"requested_volume_m3": float(requested_volume_m3), "removed_volume_m3": 0.0, "unserved_volume_m3": float(requested_volume_m3), "cluster_ids": list(cluster_ids)}
    result = deepcopy(state)
    top_channel = np.asarray(case_bundle["meta"]["top_channel"], dtype=int)
    pore_ids = np.asarray(result["pore_cluster_id"], dtype=int)
    pore_liquid = np.asarray(result["pore_liquid_volume_m3"], dtype=float)
    eligible = top_channel[np.isin(pore_ids[top_channel], np.asarray(cluster_ids, dtype=int))]
    remaining = float(requested_volume_m3)
    removed = 0.0
    # Drain the largest channel-facing inventories first, without pulling water
    # out of an interior pore or throat.
    for pore in eligible[np.argsort(-pore_liquid[eligible], kind="stable")]:
        if remaining <= VOLUME_TOLERANCE_M3:
            break
        amount = min(float(pore_liquid[pore]), remaining)
        pore_liquid[pore] -= amount
        remaining -= amount
        removed += amount
        if pore_liquid[pore] <= VOLUME_TOLERANCE_M3:
            pore_liquid[pore] = 0.0
            pore_ids[pore] = -1
    result["pore_liquid_volume_m3"] = pore_liquid
    result["pore_cluster_id"] = pore_ids
    result["cumulative_liquid_outlet_volume_m3"] = float(result.get("cumulative_liquid_outlet_volume_m3", 0.0) + removed)
    return result, {
        "requested_volume_m3": float(requested_volume_m3),
        "removed_volume_m3": float(removed),
        "unserved_volume_m3": float(max(remaining, 0.0)),
        "cluster_ids": list(cluster_ids),
    }


def run_global_pseudotime(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    initial_state: dict[str, Any],
) -> dict[str, Any]:
    """Run the globally coupled, one-capillary-event-at-a-time Step-7.4 loop.

    Each interval uses ``dt = min_c(V_next,c / |Vdot_pc,c|)``.  All clusters
    are advanced by their local phase-change inventory over that interval, but
    only one reaches a discrete capillary event; a conservative merge is then
    applied. A breakthrough requires one cluster to touch both the CL/GDL and
    the channel boundary. The default ``paper_stop`` terminates at that event;
    the optional prescribed B7.3 outlet closure continues afterward.
    """
    settings = _settings(config)
    state = deepcopy(initial_state)
    if not settings["enabled"]:
        return {"enabled": False, "persistent_cluster_state": state, "description": "Global pseudo-time disabled by configuration."}

    density = float(config.get("interfacial_phase_change", {}).get("water_density_kg_per_m3", 997.0))
    history: list[dict[str, Any]] = []
    vapor = None
    heat = None
    rh = None
    phase_change = None
    termination = "maximum_event_count"
    previous_fields: dict[str, np.ndarray] | None = None
    convergence_history: list[dict[str, Any]] = []
    water_balance_history: list[dict[str, Any]] = []
    fixed_topology_history: list[dict[str, Any]] = []
    consecutive_converged_iterations = 0
    capillary_event_count = 0
    breakthrough_history: list[dict[str, Any]] = []
    # Extra iterations are reserved for field verification after the last
    # capillary event. They do not create additional capillary events.
    max_iterations = int(settings["max_events"]) + int(settings["minimum_consecutive_converged_iterations"]) + 1
    for iteration in range(1, max_iterations + 1):
        storage_before_m3 = float(state["invariants"]["inventory_volume_m3"])
        fixed_topology = _run_fixed_topology_coupling(
            config, case_bundle, boundary_conditions, state, settings
        )
        fixed_topology_history.append({"outer_iteration": iteration, **fixed_topology})
        vapor = fixed_topology["vapor_diffusion"]
        heat = fixed_topology["heat_transfer"]
        rh = fixed_topology["relative_humidity"]
        phase_change = fixed_topology["interfacial_phase_change"]
        if not bool(fixed_topology["converged"]):
            termination = "fixed_topology_coupling_not_converged"
            break
        rates = _cluster_volume_rates(state, phase_change, density)
        chosen = _candidate_event(state, case_bundle, rates, settings)
        convergence, previous_fields = _convergence_metrics(
            state,
            case_bundle,
            heat,
            rh,
            phase_change,
            rates,
            previous_fields,
            settings,
            density,
        )
        if convergence["all_checks_passed"]:
            consecutive_converged_iterations += 1
        else:
            consecutive_converged_iterations = 0
        convergence_history.append(
            {
                "iteration": iteration,
                "time_s": float(state["time_s"]),
                "consecutive_converged_iterations": consecutive_converged_iterations,
                **convergence,
            }
        )
        if chosen is None:
            diagnostics = _water_balance_diagnostics(
                vapor=vapor,
                phase_change=phase_change,
                storage_before_m3=storage_before_m3,
                storage_after_m3=storage_before_m3,
                dt_s=0.0,
                density_kg_per_m3=density,
                liquid_outlet=None,
                absolute_tolerance_mol_per_s=float(settings["water_conservation_absolute_tolerance_mol_per_s"]),
                relative_tolerance=float(settings["water_conservation_relative_tolerance"]),
            )
            water_balance_history.append({"iteration": iteration, "time_s": float(state["time_s"]), "dt_s": 0.0, **diagnostics})
            if bool(settings["convergence_check_enabled"]) and (
                consecutive_converged_iterations >= int(settings["minimum_consecutive_converged_iterations"])
            ):
                termination = "converged"
                break
            # A verification-only iteration holds the water state fixed so
            # that the next field solution can demonstrate a fixed point.
            history.append(
                {
                    "iteration": iteration,
                    "time_s": float(state["time_s"]),
                    "dt_s": 0.0,
                    "trigger_cluster_id": None,
                    "trigger_type": "convergence_verification",
                    "cluster_count": int(len(state["clusters"])),
                    "liquid_volume_m3": float(state["invariants"]["inventory_volume_m3"]),
                    "water_balance": diagnostics,
                }
            )
            if not bool(settings["convergence_check_enabled"]):
                termination = "no_capillary_admissible_phase_change_event"
                break
            continue
        if capillary_event_count >= int(settings["max_events"]):
            termination = "maximum_event_count"
            break
        dt = float(chosen["event_time_s"])
        if state["time_s"] + dt > float(settings["max_time_s"]):
            termination = "maximum_pseudo_time"
            break

        outlet_cluster_ids_before_step = _through_plane_breakthrough_ids(state)
        advance_rows = []
        for cluster_id in sorted(rates):
            if cluster_id not in {int(record["cluster_id"]) for record in state["clusters"]}:
                continue
            amount = abs(float(rates[cluster_id])) * dt
            if amount <= VOLUME_TOLERANCE_M3:
                continue
            if rates[cluster_id] > 0.0:
                outcome = grow_cluster_liquid(state, case_bundle, cluster_id=cluster_id, requested_volume_m3=amount)
                state = outcome["state"]
                advanced = outcome["added_volume_m3"]
            else:
                outcome = withdraw_cluster_liquid(
                    state,
                    case_bundle,
                    cluster_id=cluster_id,
                    requested_volume_m3=amount,
                    gas_liquid_pressure_difference_pa=float(chosen["gas_liquid_pressure_difference_pa"]),
                    receding_contact_angle_deg=float(settings["receding_contact_angle_deg"]),
                )
                state = outcome["state"]
                advanced = outcome["removed_volume_m3"]
            advance_rows.append({"cluster_id": cluster_id, "signed_volume_change_m3": float(np.sign(rates[cluster_id]) * advanced), "unserved_volume_m3": float(outcome["unserved_volume_m3"])})

        state = merge_touching_clusters(state, case_bundle)
        outlet_row = None
        if (
            settings["breakthrough_termination_mode"] == "continue_with_liquid_outlet"
            and outlet_cluster_ids_before_step
        ):
            state, outlet_row = _remove_liquid_at_channel_outlet(
                state,
                case_bundle,
                outlet_cluster_ids_before_step,
                float(settings["liquid_outlet_rate_m3_per_s"]) * dt,
            )
        state["time_s"] = float(state["time_s"] + dt)
        state["step_index"] = int(state["step_index"] + 1)
        state = refresh_cluster_state(
            state,
            case_bundle,
            event={"type": "global_pseudotime_step", "iteration": iteration, "dt_s": dt, "trigger": chosen, "advances": advance_rows, "liquid_outlet": outlet_row},
        )
        diagnostics = _water_balance_diagnostics(
            vapor=vapor,
            phase_change=phase_change,
            storage_before_m3=storage_before_m3,
            storage_after_m3=float(state["invariants"]["inventory_volume_m3"]),
            dt_s=dt,
            density_kg_per_m3=density,
            liquid_outlet=outlet_row,
            absolute_tolerance_mol_per_s=float(settings["water_conservation_absolute_tolerance_mol_per_s"]),
            relative_tolerance=float(settings["water_conservation_relative_tolerance"]),
        )
        water_balance_history.append({"iteration": iteration, "time_s": float(state["time_s"]), "dt_s": dt, **diagnostics})
        history.append({"iteration": iteration, "time_s": float(state["time_s"]), "dt_s": dt, "trigger_cluster_id": int(chosen["cluster_id"]), "trigger_type": chosen["kind"], "cluster_count": int(len(state["clusters"])), "liquid_volume_m3": float(state["invariants"]["inventory_volume_m3"]), "liquid_outlet": outlet_row, "water_balance": diagnostics})
        capillary_event_count += 1
        breakthrough_ids = _through_plane_breakthrough_ids(state)
        if breakthrough_ids:
            breakthrough_history.append({"iteration": iteration, "time_s": float(state["time_s"]), "cluster_ids": breakthrough_ids})
            if settings["breakthrough_termination_mode"] == "paper_stop":
                termination = "through_plane_channel_breakthrough"
                break

    final_phase_state = _phase_state_from_cluster_state(state, case_bundle)
    return {
        "enabled": True,
        "equation": "dt = min_c[V_next,c / |n_dot_pc,c M_H2O / rho_l|] (Aghighi and Gostick, Eq. 19)",
        "settings": settings,
        "persistent_cluster_state": state,
        "phase_state": final_phase_state,
        "vapor_diffusion": vapor,
        "heat_transfer": heat,
        "relative_humidity": rh,
        "interfacial_phase_change": phase_change,
        "event_history": history,
        "fixed_topology_coupling_history": fixed_topology_history,
        "fixed_topology_coupling": fixed_topology_history[-1] if fixed_topology_history else None,
        "water_balance_history": water_balance_history,
        "water_balance": water_balance_history[-1] if water_balance_history else _water_balance_diagnostics(
            vapor=vapor or {},
            phase_change=phase_change or {},
            storage_before_m3=float(state["invariants"]["inventory_volume_m3"]),
            storage_after_m3=float(state["invariants"]["inventory_volume_m3"]),
            dt_s=0.0,
            density_kg_per_m3=density,
            liquid_outlet=None,
            absolute_tolerance_mol_per_s=float(settings["water_conservation_absolute_tolerance_mol_per_s"]),
            relative_tolerance=float(settings["water_conservation_relative_tolerance"]),
        ),
        "event_count": capillary_event_count,
        "termination": termination,
        "breakthrough": {
            "criterion": "one persistent liquid cluster intersects both bottom_face (CL/GDL) and top_channel",
            "history": breakthrough_history,
            "final_cluster_ids": _through_plane_breakthrough_ids(state),
        },
        "liquid_outlet": {
            "enabled": bool(settings["liquid_outlet_enabled"]),
            "mode": "prescribed_channel_boundary_flux" if settings["liquid_outlet_enabled"] else "disabled",
            "cumulative_removed_volume_m3": float(state.get("cumulative_liquid_outlet_volume_m3", 0.0)),
        },
        "convergence": {
            "enabled": bool(settings["convergence_check_enabled"]),
            "converged": termination == "converged",
            "consecutive_converged_iterations": consecutive_converged_iterations,
            "required_consecutive_iterations": int(settings["minimum_consecutive_converged_iterations"]),
            "history": convergence_history,
        },
        "description": (
            "B7.4 global pseudo-time coupling with one discrete capillary event per interval, conservative state updates, "
            "a CL-to-channel path criterion, optional B7.3 prescribed liquid outlet, and fixed-point convergence verification."
        ),
    }
