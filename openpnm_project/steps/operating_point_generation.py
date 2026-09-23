from __future__ import annotations

from typing import Any

import numpy as np

from ..constants import WATER_MOLAR_MASS_KG_PER_MOL
from ..numerical_tolerances import NUMERICAL_TOLERANCES
from ..config import resolve_liquid_distribution_settings
from .condensation_detection import detect_condensation
from .diffusion import run_diffusion
from .heat_transfer import solve_heat_transfer
from .ip_liquid_placement import place_liquid_with_condensation_nucleated_ip
from .invasion import run_invasion
from .operating_point_boundary_conditions import derive_boundary_conditions
from .relative_humidity import compute_relative_humidity
from .vapor_diffusion import solve_vapor_diffusion
from .xrm_comparison import compute_simulation_liquid_metrics


def current_density_from_voltage(config: dict[str, Any], voltage_v: float) -> float:
    """Optional future surrogate mapping from voltage to current density.

    This helper is intentionally not used in the default workflow. The default
    project mode is `external_operating_point`, where the selected operating
    point current density remains the source of truth for water production and
    heat generation. The surrogate is only available behind the explicit
    `model_choices.electrochemistry` switch.
    """
    electro = config.get("electrochemistry", {})
    open_circuit_voltage_v = float(electro.get("open_circuit_voltage_v", 0.98))
    limiting_current_density_a_per_m2 = float(
        electro.get(
            "limiting_current_density_a_per_m2",
            max(float(config["operating_point"]["current_density_a_per_m2"]), 20000.0),
        )
    )
    minimum_voltage_v = float(electro.get("minimum_voltage_v", 0.05))
    polarization_exponent = float(electro.get("polarization_exponent", 1.35))
    clipped_voltage = float(np.clip(voltage_v, minimum_voltage_v, open_circuit_voltage_v))
    drive = (open_circuit_voltage_v - clipped_voltage) / max(open_circuit_voltage_v - minimum_voltage_v, 1e-9)
    current_density = limiting_current_density_a_per_m2 * max(drive, 0.0) ** polarization_exponent
    return float(np.clip(current_density, 0.0, limiting_current_density_a_per_m2))


def _resolve_generation_boundary_conditions(
    config: dict[str, Any],
    boundary_conditions: dict[str, Any] | None,
    *,
    cell_voltage_v: float | None,
    temperature_k: float | None,
    relative_humidity_cathode: float | None,
) -> dict[str, Any]:
    model_choices = config.get("model_choices", {})
    electrochemistry_choice = dict(
        model_choices.get("electrochemistry", {"enabled": False, "mode": "external_operating_point"})
    )
    electro_enabled = bool(electrochemistry_choice.get("enabled", False))
    electro_mode = str(electrochemistry_choice.get("mode", "external_operating_point")).strip().lower()

    if boundary_conditions is None:
        boundary_conditions = derive_boundary_conditions(
            config,
            relative_humidity_cathode=relative_humidity_cathode,
            temperature_k=temperature_k,
            cell_voltage_v=cell_voltage_v,
        )

    if (not electro_enabled) or electro_mode == "external_operating_point":
        return dict(boundary_conditions)

    if electro_mode == "voltage_to_current_surrogate":
        voltage_value = boundary_conditions.get("cell_voltage_v") if cell_voltage_v is None else cell_voltage_v
        if voltage_value is None:
            raise ValueError(
                "Electrochemistry mode 'voltage_to_current_surrogate' requires cell_voltage_v in the operating point"
            )
        surrogate_current_density = current_density_from_voltage(config, float(voltage_value))
        return derive_boundary_conditions(
            config,
            current_density_a_per_m2=surrogate_current_density,
            relative_humidity_cathode=relative_humidity_cathode,
            temperature_k=temperature_k,
            cell_voltage_v=float(voltage_value),
        )

    raise NotImplementedError(
        f"Electrochemistry mode {electro_mode!r} is not implemented in operating-point generation"
    )


def _source_strength_map(
    config: dict[str, Any],
    base_case_bundle: dict[str, Any],
    dry_diffusion_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    meta = base_case_bundle["meta"]
    bottom = np.asarray(meta["bottom_face"], dtype=int)
    concentration = np.asarray(dry_diffusion_bundle["concentration"], dtype=float)
    bottom_conc = concentration[bottom]
    conc_min = float(bottom_conc.min()) if bottom_conc.size else 0.0
    conc_max = float(bottom_conc.max()) if bottom_conc.size else 1.0
    if conc_max <= conc_min:
        oxygen_factor = np.ones_like(bottom_conc, dtype=float)
    else:
        oxygen_factor = (bottom_conc - conc_min) / (conc_max - conc_min)

    geom = meta["geometry"]
    rib_factor = np.where(np.asarray(base_case_bundle["network"]["pore.rib"], dtype=bool)[bottom], 1.18, 0.92)

    x = np.asarray(meta["x_user"], dtype=float)[bottom]
    x_scale = max(float(geom["channel_length_m"]), NUMERICAL_TOLERANCES.length_normalization_m)
    x_factor = 0.90 + 0.10 * np.cos(np.pi * x / x_scale)

    source_strength = oxygen_factor * rib_factor * x_factor
    source_strength = np.clip(source_strength, NUMERICAL_TOLERANCES.rate_relative_scale, None)
    source_strength /= source_strength.mean()
    return bottom, source_strength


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


def _liquid_volume_mode(config: dict[str, Any]) -> str:
    model = config.get("water_generation_model", {})
    mode = str(model.get("liquid_volume_mode", "generated_volume")).strip().lower()
    if mode not in {"generated_volume", "condensation_limited"}:
        raise ValueError(
            "water_generation_model.liquid_volume_mode must be 'generated_volume' or "
            f"'condensation_limited', got {model.get('liquid_volume_mode')!r}"
        )
    return mode


def _phase_change_mode(config: dict[str, Any]) -> str:
    model = config.get("water_generation_model", {})
    mode = str(model.get("phase_change_mode", "disabled")).strip().lower()
    if mode not in {"disabled", "iterative_condensation_sink"}:
        raise ValueError(
            "water_generation_model.phase_change_mode must be 'disabled' or "
            f"'iterative_condensation_sink', got {model.get('phase_change_mode')!r}"
        )
    return mode


def _condensation_limited_volume(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    vapor_bundle: dict[str, Any],
    relative_humidity_bundle: dict[str, Any],
    *,
    generated_water_mol: float,
    water_density_kg_per_m3: float,
) -> dict[str, Any]:
    vapor_mode = str(vapor_bundle.get("mode", "heuristic")).strip().lower()
    if vapor_mode != "openpnm_fickian":
        raise ValueError(
            "water_generation_model.liquid_volume_mode = 'condensation_limited' requires "
            "model_choices.vapor_diffusion.mode = 'openpnm_fickian'"
        )

    network = case_bundle["network"]
    c_h2o = np.asarray(vapor_bundle["pore_water_vapor_concentration_mol_per_m3"], dtype=float)
    if "pore_water_vapor_saturation_concentration_mol_per_m3" in relative_humidity_bundle:
        c_sat = np.asarray(
            relative_humidity_bundle["pore_water_vapor_saturation_concentration_mol_per_m3"],
            dtype=float,
        )
    else:
        c_sat = np.full_like(
            c_h2o,
            float(boundary_conditions["water_vapor_saturation_concentration_mol_per_m3"]),
            dtype=float,
        )
    pore_volume_m3 = np.asarray(network["pore.volume"], dtype=float)
    excess_c = np.maximum(c_h2o - c_sat, 0.0)
    excess_mol = excess_c * pore_volume_m3
    candidate = excess_c > 0.0
    total_excess_vapor_mol = float(np.sum(excess_mol))
    condensed_water_mol = float(min(max(generated_water_mol, 0.0), total_excess_vapor_mol))
    condensed_water_volume_m3 = condensed_water_mol * WATER_MOLAR_MASS_KG_PER_MOL / water_density_kg_per_m3
    total_excess_vapor_volume_equivalent_m3 = (
        total_excess_vapor_mol * WATER_MOLAR_MASS_KG_PER_MOL / water_density_kg_per_m3
    )
    uncondensed_water_mol = float(max(generated_water_mol - condensed_water_mol, 0.0))
    rh = np.asarray(relative_humidity_bundle["pore_relative_humidity"], dtype=float)

    return {
        "pore.condensation_excess_concentration_mol_per_m3": excess_c,
        "pore.condensation_excess_mol": excess_mol,
        "pore.condensation_candidate": candidate.astype(np.uint8),
        "total_excess_vapor_mol": total_excess_vapor_mol,
        "total_excess_vapor_volume_equivalent_m3": float(total_excess_vapor_volume_equivalent_m3),
        "condensed_water_mol": condensed_water_mol,
        "condensed_water_volume_m3": float(condensed_water_volume_m3),
        "uncondensed_water_mol": uncondensed_water_mol,
        "condensation_limited_fraction": float(
            condensed_water_mol / max(generated_water_mol, NUMERICAL_TOLERANCES.positive_denominator)
        ),
        "mean_RH": float(np.mean(rh)),
        "max_RH": float(np.max(rh)),
        "condensation_candidate_fraction": float(np.mean(candidate.astype(float))),
    }


def _empty_condensation_limited_diagnostics(
    case_bundle: dict[str, Any],
    relative_humidity_bundle: dict[str, Any],
) -> dict[str, Any]:
    network = case_bundle["network"]
    rh = np.asarray(relative_humidity_bundle.get("pore_relative_humidity", np.zeros(network.Np)), dtype=float)
    zeros = np.zeros(network.Np, dtype=float)
    return {
        "pore.condensation_excess_concentration_mol_per_m3": zeros.copy(),
        "pore.condensation_excess_mol": zeros.copy(),
        "pore.condensation_candidate": np.zeros(network.Np, dtype=np.uint8),
        "total_excess_vapor_mol": 0.0,
        "total_excess_vapor_volume_equivalent_m3": 0.0,
        "condensed_water_mol": 0.0,
        "condensed_water_volume_m3": 0.0,
        "uncondensed_water_mol": 0.0,
        "condensation_limited_fraction": 0.0,
        "mean_RH": float(np.mean(rh)) if rh.size else 0.0,
        "max_RH": float(np.max(rh)) if rh.size else 0.0,
        "condensation_candidate_fraction": 0.0,
    }


def _empty_phase_change_diagnostics(
    case_bundle: dict[str, Any],
    *,
    pseudo_time_s: float,
    water_density_kg_per_m3: float,
) -> dict[str, Any]:
    network = case_bundle["network"]
    zeros = np.zeros(network.Np, dtype=float)
    return {
        "pore.condensation_rate_mol_per_s": zeros.copy(),
        "pore.condensed_water_mol": zeros.copy(),
        "total_condensation_rate_mol_per_s": 0.0,
        "condensed_water_mol": 0.0,
        "condensed_water_volume_m3": 0.0,
        "uncondensed_water_mol": 0.0,
        "phase_change_mass_balance_error_mol_per_s": 0.0,
        "phase_change_iterations": 0,
        "phase_change_converged": True,
        "phase_change_mass_balance_converged": True,
        "phase_change_condensation_rate_converged": True,
        "phase_change_field_change_converged": True,
        "phase_change_field_change_diagnosis": "disabled",
        "phase_change_iteration_history": [],
        "total_excess_vapor_mol": 0.0,
        "total_excess_vapor_volume_equivalent_m3": 0.0,
        "condensation_limited_fraction": 0.0,
        "pseudo_time_s": float(pseudo_time_s),
        "water_density_kg_per_m3": float(water_density_kg_per_m3),
    }


def _phase_change_liquid_diagnostics(
    case_bundle: dict[str, Any],
    vapor_bundle: dict[str, Any],
    relative_humidity_bundle: dict[str, Any],
    *,
    generated_water_mol: float,
    pseudo_time_s: float,
    water_density_kg_per_m3: float,
) -> dict[str, Any]:
    vapor_mode = str(vapor_bundle.get("mode", "heuristic")).strip().lower()
    phase_change_mode = str(vapor_bundle.get("phase_change_mode", "disabled")).strip().lower()
    if vapor_mode != "openpnm_fickian" or phase_change_mode != "iterative_condensation_sink":
        raise ValueError(
            "phase_change_mode 'iterative_condensation_sink' requires vapor_diffusion.mode = 'openpnm_fickian' "
            "with iterative_condensation_sink enabled"
        )
    condensation_rate = np.asarray(vapor_bundle["pore.condensation_rate_mol_per_s"], dtype=float)
    condensed_water_mol_pore = np.asarray(vapor_bundle["pore.condensed_water_mol"], dtype=float)
    total_condensation_rate = float(vapor_bundle["total_condensation_rate_mol_per_s"])
    condensed_water_mol = float(np.sum(condensed_water_mol_pore))
    condensed_water_volume_m3 = condensed_water_mol * WATER_MOLAR_MASS_KG_PER_MOL / water_density_kg_per_m3
    uncondensed_water_mol = float(max(generated_water_mol - condensed_water_mol, 0.0))
    rh = np.asarray(relative_humidity_bundle["pore_relative_humidity"], dtype=float)
    candidate = np.asarray(rh > 1.0, dtype=np.uint8)
    pore_volume = np.asarray(case_bundle["network"]["pore.volume"], dtype=float)
    excess_concentration = np.maximum(
        np.asarray(vapor_bundle["pore_water_vapor_concentration_mol_per_m3"], dtype=float)
        - np.asarray(vapor_bundle["pore.h2o_vapor_saturation_concentration"], dtype=float),
        0.0,
    )
    excess_mol = excess_concentration * pore_volume
    total_excess_vapor_mol = float(np.sum(excess_mol))
    total_excess_vapor_volume_equivalent_m3 = (
        total_excess_vapor_mol * WATER_MOLAR_MASS_KG_PER_MOL / water_density_kg_per_m3
    )
    return {
        "pore.condensation_rate_mol_per_s": condensation_rate,
        "pore.condensed_water_mol": condensed_water_mol_pore,
        "pore.condensation_excess_concentration_mol_per_m3": np.asarray(excess_concentration, dtype=float),
        "pore.condensation_excess_mol": np.asarray(excess_mol, dtype=float),
        "pore.condensation_candidate": candidate,
        "total_condensation_rate_mol_per_s": total_condensation_rate,
        "condensed_water_mol": condensed_water_mol,
        "condensed_water_volume_m3": float(condensed_water_volume_m3),
        "uncondensed_water_mol": uncondensed_water_mol,
        "phase_change_mass_balance_error_mol_per_s": float(
            vapor_bundle["phase_change_mass_balance_error_mol_per_s"]
        ),
        "phase_change_iterations": int(vapor_bundle["phase_change_iterations"]),
        "phase_change_converged": bool(vapor_bundle["phase_change_converged"]),
        "phase_change_mass_balance_converged": bool(vapor_bundle.get("phase_change_mass_balance_converged", False)),
        "phase_change_condensation_rate_converged": bool(
            vapor_bundle.get("phase_change_condensation_rate_converged", False)
        ),
        "phase_change_field_change_converged": bool(vapor_bundle.get("phase_change_field_change_converged", False)),
        "phase_change_field_change_diagnosis": str(
            vapor_bundle.get("phase_change_field_change_diagnosis", "not_reported")
        ),
        "phase_change_iteration_history": list(vapor_bundle.get("phase_change_iteration_history", [])),
        "_phase_change_iteration_fields": list(vapor_bundle.get("_phase_change_iteration_fields", [])),
        "total_excess_vapor_mol": total_excess_vapor_mol,
        "total_excess_vapor_volume_equivalent_m3": float(total_excess_vapor_volume_equivalent_m3),
        "condensation_limited_fraction": float(condensed_water_mol / max(generated_water_mol, 1e-30)),
        "mean_RH": float(np.mean(rh)),
        "max_RH": float(np.max(rh)),
        "condensation_candidate_fraction": float(np.mean(candidate.astype(float))),
        "pseudo_time_s": float(pseudo_time_s),
        "water_density_kg_per_m3": float(water_density_kg_per_m3),
    }


def _select_liquid_occupancy_by_volume(
    case_bundle: dict[str, Any],
    invasion_bundle: dict[str, Any],
    condensation_bundle: dict[str, Any],
    *,
    target_liquid_volume_m3: float,
    use_condensation_candidates_as_weights: bool,
    pore_priority_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    network = case_bundle["network"]
    invasion = invasion_bundle["invasion"]
    pore_volume = np.asarray(network["pore.volume"], dtype=float)
    throat_volume = np.asarray(network["throat.volume"], dtype=float)
    pore_sequence = np.asarray(invasion["pore.invasion_sequence"], dtype=float)
    throat_sequence = np.asarray(invasion["throat.invasion_sequence"], dtype=float)
    pore_pressure = np.asarray(invasion["pore.invasion_pressure"], dtype=float)
    throat_pressure = np.asarray(invasion["throat.invasion_pressure"], dtype=float)

    pore_condensation = np.asarray(
        condensation_bundle.get("pore_condensation_fraction", np.zeros(network.Np, dtype=float)),
        dtype=float,
    )
    if pore_priority_weights is not None:
        pore_priority_weights = np.asarray(pore_priority_weights, dtype=float)
        if pore_priority_weights.shape != (network.Np,):
            raise ValueError("pore_priority_weights must have shape (Np,) when provided")
        pore_weight = np.clip(pore_priority_weights, 0.0, None)
    else:
        pore_weight = pore_condensation
    throat_condensation = np.zeros(network.Nt, dtype=float)
    if use_condensation_candidates_as_weights and network.Nt > 0:
        conns = np.asarray(network["throat.conns"], dtype=int)
        throat_condensation = 0.5 * (pore_weight[conns[:, 0]] + pore_weight[conns[:, 1]])

    pore_valid = np.isfinite(pore_sequence) & (pore_sequence >= 0.0) & np.isfinite(pore_volume) & (pore_volume > 0.0)
    throat_valid = (
        np.isfinite(throat_sequence) & (throat_sequence >= 0.0) & np.isfinite(throat_volume) & (throat_volume > 0.0)
    )

    events: list[tuple[float, float, str, int, float, float]] = []
    if np.any(pore_valid):
        pore_secondary = -pore_weight[pore_valid] if use_condensation_candidates_as_weights else np.zeros(
            int(np.count_nonzero(pore_valid)),
            dtype=float,
        )
        for seq, secondary, idx, vol, pressure in zip(
            pore_sequence[pore_valid],
            pore_secondary,
            np.where(pore_valid)[0],
            pore_volume[pore_valid],
            pore_pressure[pore_valid],
            strict=False,
        ):
            events.append((float(seq), float(secondary), "pore", int(idx), float(vol), float(pressure)))
    if np.any(throat_valid):
        throat_secondary = (
            -throat_condensation[throat_valid]
            if use_condensation_candidates_as_weights
            else np.zeros(int(np.count_nonzero(throat_valid)), dtype=float)
        )
        for seq, secondary, idx, vol, pressure in zip(
            throat_sequence[throat_valid],
            throat_secondary,
            np.where(throat_valid)[0],
            throat_volume[throat_valid],
            throat_pressure[throat_valid],
            strict=False,
        ):
            events.append((float(seq), float(secondary), "throat", int(idx), float(vol), float(pressure)))

    events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    pore_selected = np.zeros(network.Np, dtype=np.uint8)
    throat_selected = np.zeros(network.Nt, dtype=np.uint8)
    selected_volume_m3 = 0.0
    selected_pressure_pa = 0.0
    if target_liquid_volume_m3 > 0.0:
        for _, _, kind, idx, volume, pressure in events:
            if kind == "pore":
                if pore_selected[idx]:
                    continue
                pore_selected[idx] = 1
            else:
                if throat_selected[idx]:
                    continue
                throat_selected[idx] = 1
            selected_volume_m3 += volume
            if np.isfinite(pressure):
                selected_pressure_pa = max(selected_pressure_pa, pressure)
            if selected_volume_m3 >= target_liquid_volume_m3:
                break

    available_invaded_liquid_volume_m3 = float(np.sum(pore_volume[pore_valid]) + np.sum(throat_volume[throat_valid]))
    total_void_volume_m3 = float(np.sum(pore_volume) + np.sum(throat_volume))
    return {
        "selected_pore_occupancy": pore_selected,
        "selected_throat_occupancy": throat_selected,
        "proposed_pore_occupancy": pore_selected.copy(),
        "proposed_throat_occupancy": throat_selected.copy(),
        "selected_invaded_liquid_volume_m3": float(selected_volume_m3),
        "available_invaded_liquid_volume_m3": available_invaded_liquid_volume_m3,
        "liquid_volume_balance_error_m3": float(selected_volume_m3 - target_liquid_volume_m3),
        "selected_pressure_pa": float(selected_pressure_pa),
        "mean_liquid_saturation": float(
            selected_volume_m3 / max(total_void_volume_m3, NUMERICAL_TOLERANCES.positive_denominator)
        ),
    }


def _normalize_positive(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.zeros_like(values, dtype=float)
    finite = valid & np.isfinite(values)
    if not np.any(finite):
        return out
    subset = values[finite]
    vmin = float(np.min(subset))
    vmax = float(np.max(subset))
    if vmax <= vmin:
        out[finite] = 1.0 if vmax > 0.0 else 0.0
        return out
    out[finite] = (subset - vmin) / (vmax - vmin)
    return np.clip(out, 0.0, 1.0)


def _select_liquid_occupancy_by_condensation_score(
    case_bundle: dict[str, Any],
    invasion_bundle: dict[str, Any],
    *,
    target_liquid_volume_m3: float,
    condensation_rate_pore: np.ndarray,
    condensation_excess_mol_pore: np.ndarray,
    condensation_weight: float,
    capillary_weight: float,
) -> dict[str, Any]:
    network = case_bundle["network"]
    invasion = invasion_bundle["invasion"]
    pore_volume = np.asarray(network["pore.volume"], dtype=float)
    throat_volume = np.asarray(network["throat.volume"], dtype=float)
    pore_sequence = np.asarray(invasion["pore.invasion_sequence"], dtype=float)
    throat_sequence = np.asarray(invasion["throat.invasion_sequence"], dtype=float)
    pore_pressure = np.asarray(invasion["pore.invasion_pressure"], dtype=float)
    throat_pressure = np.asarray(invasion["throat.invasion_pressure"], dtype=float)
    conns = np.asarray(network["throat.conns"], dtype=int)

    pore_valid = np.isfinite(pore_sequence) & (pore_sequence >= 0.0) & np.isfinite(pore_volume) & (pore_volume > 0.0)
    throat_valid = (
        np.isfinite(throat_sequence) & (throat_sequence >= 0.0) & np.isfinite(throat_volume) & (throat_volume > 0.0)
    )

    pore_accessibility = np.zeros(network.Np, dtype=float)
    if np.any(pore_valid):
        pore_accessibility[pore_valid] = 1.0 / (1.0 + pore_sequence[pore_valid])
    pore_accessibility = _normalize_positive(pore_accessibility, pore_valid)
    pore_condensation = _normalize_positive(np.asarray(condensation_rate_pore, dtype=float), pore_valid)
    pore_score = condensation_weight * pore_condensation + capillary_weight * pore_accessibility

    throat_accessibility = np.zeros(network.Nt, dtype=float)
    if np.any(throat_valid):
        throat_accessibility[throat_valid] = 1.0 / (1.0 + throat_sequence[throat_valid])
    throat_accessibility = _normalize_positive(throat_accessibility, throat_valid)
    throat_condensation_seed = 0.5 * (
        np.asarray(condensation_rate_pore, dtype=float)[conns[:, 0]]
        + np.asarray(condensation_rate_pore, dtype=float)[conns[:, 1]]
    )
    throat_condensation = _normalize_positive(throat_condensation_seed, throat_valid)
    throat_score = condensation_weight * throat_condensation + capillary_weight * throat_accessibility

    events: list[tuple[float, float, str, int, float, float]] = []
    for idx in np.where(pore_valid)[0]:
        events.append(
            (
                -float(pore_score[idx]),
                float(pore_sequence[idx]),
                "pore",
                int(idx),
                float(pore_volume[idx]),
                float(pore_pressure[idx]),
            )
        )
    for idx in np.where(throat_valid)[0]:
        events.append(
            (
                -float(throat_score[idx]),
                float(throat_sequence[idx]),
                "throat",
                int(idx),
                float(throat_volume[idx]),
                float(throat_pressure[idx]),
            )
        )
    events.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    pore_selected = np.zeros(network.Np, dtype=np.uint8)
    throat_selected = np.zeros(network.Nt, dtype=np.uint8)
    selected_volume_m3 = 0.0
    selected_pressure_pa = 0.0
    if target_liquid_volume_m3 > 0.0:
        for _, _, kind, idx, volume, pressure in events:
            if kind == "pore":
                if pore_selected[idx]:
                    continue
                pore_selected[idx] = 1
            else:
                if throat_selected[idx]:
                    continue
                throat_selected[idx] = 1
            selected_volume_m3 += volume
            if np.isfinite(pressure):
                selected_pressure_pa = max(selected_pressure_pa, pressure)
            if selected_volume_m3 >= target_liquid_volume_m3:
                break

    connected_selected_throats = throat_valid & (
        pore_selected[conns[:, 0]].astype(bool) | pore_selected[conns[:, 1]].astype(bool)
    )
    throat_selected = np.asarray(throat_selected | connected_selected_throats.astype(np.uint8), dtype=np.uint8)
    selected_volume_m3 = float(
        np.sum(pore_volume[pore_selected > 0]) + np.sum(throat_volume[throat_selected > 0])
    )
    available_invaded_liquid_volume_m3 = float(np.sum(pore_volume[pore_valid]) + np.sum(throat_volume[throat_valid]))
    total_void_volume_m3 = float(np.sum(pore_volume) + np.sum(throat_volume))

    selected_mask = pore_selected > 0
    condensation_rate_pore = np.asarray(condensation_rate_pore, dtype=float)
    mean_condensation_rate_selected = (
        float(np.mean(condensation_rate_pore[selected_mask])) if np.any(selected_mask) else 0.0
    )
    mean_condensation_rate_all = float(np.mean(condensation_rate_pore[pore_valid])) if np.any(pore_valid) else 0.0
    selected_to_all_ratio = (
        float(mean_condensation_rate_selected / max(mean_condensation_rate_all, NUMERICAL_TOLERANCES.positive_denominator))
        if np.any(selected_mask)
        else 0.0
    )
    top_threshold = float(np.quantile(condensation_rate_pore[pore_valid], 0.75)) if np.any(pore_valid) else np.inf
    top_mask = pore_valid & (condensation_rate_pore >= top_threshold)
    fraction_selected_top = (
        float(np.mean(selected_mask[top_mask].astype(float)))
        if np.any(top_mask)
        else 0.0
    )
    correlation = None
    selected_values = selected_mask.astype(float)
    excess_values = np.asarray(condensation_excess_mol_pore, dtype=float)
    if (
        np.count_nonzero(selected_mask) > 1
        and float(np.nanstd(excess_values)) > 0.0
        and float(np.nanstd(selected_values)) > 0.0
    ):
        correlation = float(np.corrcoef(selected_values, excess_values)[0, 1])
    return {
        "selected_pore_occupancy": pore_selected,
        "selected_throat_occupancy": throat_selected,
        "proposed_pore_occupancy": pore_selected.copy(),
        "proposed_throat_occupancy": throat_selected.copy(),
        "selected_invaded_liquid_volume_m3": float(selected_volume_m3),
        "available_invaded_liquid_volume_m3": available_invaded_liquid_volume_m3,
        "liquid_volume_balance_error_m3": float(selected_volume_m3 - target_liquid_volume_m3),
        "selected_pressure_pa": float(selected_pressure_pa),
        "mean_liquid_saturation": float(selected_volume_m3 / max(total_void_volume_m3, 1e-30)),
        "selected_pore_count": int(np.count_nonzero(pore_selected)),
        "selected_throat_count": int(np.count_nonzero(throat_selected)),
        "mean_condensation_rate_selected": mean_condensation_rate_selected,
        "mean_condensation_rate_all": mean_condensation_rate_all,
        "selected_to_all_condensation_ratio": selected_to_all_ratio,
        "fraction_selected_pores_in_top_25_percent_condensation": fraction_selected_top,
        "selected_liquid_condensation_excess_correlation": correlation,
    }


def _augment_selection_accounting(
    case_bundle: dict[str, Any],
    selection: dict[str, Any],
    *,
    target_liquid_volume_m3: float,
    previous_selected_pore_mask: np.ndarray | None,
    previous_selected_throat_mask: np.ndarray | None,
    settings: dict[str, Any],
) -> dict[str, Any]:
    network = case_bundle["network"]
    pore_volume = np.asarray(network["pore.volume"], dtype=float)
    throat_volume = np.asarray(network["throat.volume"], dtype=float)
    selected_pore_mask = np.asarray(selection["selected_pore_occupancy"], dtype=bool)
    selected_throat_mask = np.asarray(selection["selected_throat_occupancy"], dtype=bool)
    proposed_pore_mask = np.asarray(selection.get("proposed_pore_occupancy", selection["selected_pore_occupancy"]), dtype=bool)
    proposed_throat_mask = np.asarray(selection.get("proposed_throat_occupancy", selection["selected_throat_occupancy"]), dtype=bool)
    selected_pore_volume_m3 = float(np.sum(pore_volume[selected_pore_mask]))
    selected_throat_volume_m3 = float(np.sum(throat_volume[selected_throat_mask]))
    selected_total_volume_m3 = float(selected_pore_volume_m3 + selected_throat_volume_m3)
    total_void_volume_m3 = float(np.sum(pore_volume) + np.sum(throat_volume))
    selected_total_without_throats = float(selected_pore_volume_m3)
    selected_element_volumes = np.concatenate([pore_volume[selected_pore_mask], throat_volume[selected_throat_mask]])
    largest_selected_element_volume_m3 = float(np.max(selected_element_volumes)) if selected_element_volumes.size else 0.0
    overshoot_m3 = float(selected_total_volume_m3 - target_liquid_volume_m3)
    overshoot_fraction = (
        float(overshoot_m3 / max(target_liquid_volume_m3, NUMERICAL_TOLERANCES.positive_denominator))
        if target_liquid_volume_m3 > 0.0
        else 0.0
    )
    prev_pore_mask = (
        np.asarray(previous_selected_pore_mask, dtype=bool)
        if previous_selected_pore_mask is not None
        else np.zeros(network.Np, dtype=bool)
    )
    prev_throat_mask = (
        np.asarray(previous_selected_throat_mask, dtype=bool)
        if previous_selected_throat_mask is not None
        else np.zeros(network.Nt, dtype=bool)
    )
    persistence_added_pore = selected_pore_mask & ~proposed_pore_mask & prev_pore_mask
    persistence_added_throat = selected_throat_mask & ~proposed_throat_mask & prev_throat_mask
    persistence_added_volume_m3 = float(
        np.sum(pore_volume[persistence_added_pore]) + np.sum(throat_volume[persistence_added_throat])
    )
    selection.update(
        {
            "selected_pore_liquid_volume_m3": selected_pore_volume_m3,
            "selected_throat_liquid_volume_m3": selected_throat_volume_m3,
            "selected_total_liquid_volume_m3": selected_total_volume_m3,
            "selected_total_liquid_volume_without_throats_m3": selected_total_without_throats,
            "liquid_volume_overshoot_m3": overshoot_m3,
            "liquid_volume_overshoot_fraction": overshoot_fraction,
            "largest_selected_element_volume_m3": largest_selected_element_volume_m3,
            "target_liquid_volume_m3": float(target_liquid_volume_m3),
            "volume_definition_used": "pore_plus_selected_throat_volume",
            "saturation_volume_denominator_m3": total_void_volume_m3,
            "throat_volume_counted_in_saturation": True,
            "throat_volume_counted_in_target": False,
            "volume_cap_enforced": bool(
                overshoot_m3 <= largest_selected_element_volume_m3 + NUMERICAL_TOLERANCES.positive_denominator
            ),
            "persistence_added_volume_m3": persistence_added_volume_m3,
            "phase_change_iteration_type": settings["phase_change_iteration_type"],
            "allow_monotonic_accumulation_across_iterations": bool(
                settings["allow_monotonic_accumulation_across_iterations"]
            ),
            "throat_blocking_rule": settings["throat_blocking_rule"],
            "blocked_throat_transport_model": settings["blocked_throat_transport_model"],
            "gas_conductance_reduction_factor": float(settings["gas_conductance_reduction_factor"]),
            "oxygen_diffusivity_liquid_m2_per_s": float(settings["oxygen_diffusivity_liquid_m2_per_s"]),
            "oxygen_henry_dimensionless_cc": float(settings["oxygen_henry_dimensionless_cc"]),
            "selected_invaded_liquid_volume_m3": selected_total_volume_m3,
            "liquid_volume_balance_error_m3": overshoot_m3,
            "mean_liquid_saturation": float(
                selected_total_volume_m3 / max(total_void_volume_m3, NUMERICAL_TOLERANCES.positive_denominator)
            ),
        }
    )
    return selection


def _select_liquid_placement_model(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    invasion_bundle: dict[str, Any],
    *,
    target_liquid_volume_m3: float,
    condensation_rate_pore: np.ndarray,
    condensation_excess_mol_pore: np.ndarray,
    use_condensation_candidates_as_weights: bool,
    pore_priority_weights: np.ndarray | None,
    previous_selected_pore_mask: np.ndarray | None = None,
    previous_selected_throat_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    settings = resolve_liquid_distribution_settings(config)
    placement_model = settings["placement_model"]
    if placement_model == "custom_condensation_weighted":
        selection = _select_liquid_occupancy_by_condensation_score(
            case_bundle,
            invasion_bundle,
            target_liquid_volume_m3=target_liquid_volume_m3,
            condensation_rate_pore=condensation_rate_pore,
            condensation_excess_mol_pore=condensation_excess_mol_pore,
            condensation_weight=float(settings["condensation_weight"]),
            capillary_weight=float(settings["capillary_weight"]),
        )
        selection.update(
            {
                "liquid_placement_model": placement_model,
                "capillary_pressure_model": settings["capillary_pressure_model"],
                "ip_seed_mode": "not_applicable",
                "ip_sequence_source": "existing_case_invasion",
                "ip_recompute_each_iteration": False,
                "liquid_persistence_mode": settings["liquid_persistence_mode"],
                "ip_seed_count": int(np.asarray(case_bundle["meta"]["bottom_face"]).size),
                "ip_valid_invaded_pore_count": int(
                    np.count_nonzero(np.asarray(invasion_bundle["invasion"]["pore.invasion_sequence"], dtype=float) >= 0.0)
                ),
                "ip_valid_invaded_throat_count": int(
                    np.count_nonzero(np.asarray(invasion_bundle["invasion"]["throat.invasion_sequence"], dtype=float) >= 0.0)
                ),
                "capillary_accessibility_pore": np.zeros(case_bundle["network"].Np, dtype=float),
                "combined_ip_score_pore": np.asarray(condensation_rate_pore, dtype=float),
                "ip_seed_mask": np.zeros(case_bundle["network"].Np, dtype=np.uint8),
                "pore_invasion_sequence": np.asarray(invasion_bundle["invasion"]["pore.invasion_sequence"], dtype=float),
                "throat_invasion_sequence": np.asarray(invasion_bundle["invasion"]["throat.invasion_sequence"], dtype=float),
                "pore_invasion_pressure": np.asarray(invasion_bundle["invasion"]["pore.invasion_pressure"], dtype=float),
                "throat_invasion_pressure": np.asarray(invasion_bundle["invasion"]["throat.invasion_pressure"], dtype=float),
            }
        )
        return _augment_selection_accounting(
            case_bundle,
            selection,
            target_liquid_volume_m3=target_liquid_volume_m3,
            previous_selected_pore_mask=previous_selected_pore_mask,
            previous_selected_throat_mask=previous_selected_throat_mask,
            settings=settings,
        )
    if placement_model in {"condensation_nucleated_ip", "openpnm_ip_cl_injection_reference"}:
        selection = place_liquid_with_condensation_nucleated_ip(
            config,
            case_bundle,
            target_liquid_volume_m3=target_liquid_volume_m3,
            condensation_rate_pore=np.asarray(condensation_rate_pore, dtype=float),
            condensation_excess_mol_pore=np.asarray(condensation_excess_mol_pore, dtype=float),
            previous_selected_pore_mask=previous_selected_pore_mask,
            previous_selected_throat_mask=previous_selected_throat_mask,
            placement_model=placement_model,
        )
        return _augment_selection_accounting(
            case_bundle,
            selection,
            target_liquid_volume_m3=target_liquid_volume_m3,
            previous_selected_pore_mask=previous_selected_pore_mask,
            previous_selected_throat_mask=previous_selected_throat_mask,
            settings=settings,
        )
    selection = _select_liquid_occupancy_by_volume(
        case_bundle,
        invasion_bundle,
        {"pore_condensation_fraction": np.asarray(condensation_rate_pore, dtype=float)},
        target_liquid_volume_m3=target_liquid_volume_m3,
        use_condensation_candidates_as_weights=use_condensation_candidates_as_weights,
        pore_priority_weights=pore_priority_weights,
    )
    selection.update(
        {
            "liquid_placement_model": placement_model,
            "capillary_pressure_model": settings["capillary_pressure_model"],
            "ip_seed_mode": "not_applicable",
            "ip_sequence_source": "existing_case_invasion",
            "ip_recompute_each_iteration": False,
            "liquid_persistence_mode": settings["liquid_persistence_mode"],
            "ip_seed_count": int(np.asarray(case_bundle["meta"]["bottom_face"]).size),
            "ip_valid_invaded_pore_count": int(
                np.count_nonzero(np.asarray(invasion_bundle["invasion"]["pore.invasion_sequence"], dtype=float) >= 0.0)
            ),
            "ip_valid_invaded_throat_count": int(
                np.count_nonzero(np.asarray(invasion_bundle["invasion"]["throat.invasion_sequence"], dtype=float) >= 0.0)
            ),
            "capillary_accessibility_pore": np.zeros(case_bundle["network"].Np, dtype=float),
            "combined_ip_score_pore": np.asarray(condensation_rate_pore, dtype=float),
            "ip_seed_mask": np.zeros(case_bundle["network"].Np, dtype=np.uint8),
            "pore_invasion_sequence": np.asarray(invasion_bundle["invasion"]["pore.invasion_sequence"], dtype=float),
            "throat_invasion_sequence": np.asarray(invasion_bundle["invasion"]["throat.invasion_sequence"], dtype=float),
            "pore_invasion_pressure": np.asarray(invasion_bundle["invasion"]["pore.invasion_pressure"], dtype=float),
            "throat_invasion_pressure": np.asarray(invasion_bundle["invasion"]["throat.invasion_pressure"], dtype=float),
        }
    )
    return _augment_selection_accounting(
        case_bundle,
        selection,
        target_liquid_volume_m3=target_liquid_volume_m3,
        previous_selected_pore_mask=previous_selected_pore_mask,
        previous_selected_throat_mask=previous_selected_throat_mask,
        settings=settings,
    )


def _build_phase_change_selection_history(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    invasion_bundle: dict[str, Any],
    phase_change_bundle: dict[str, Any],
    *,
    dry_effective_diffusivity_m2_per_s: float | None,
    pseudo_time_s: float,
    water_density_kg_per_m3: float,
    condensation_weight: float,
    capillary_weight: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    history = [dict(item) for item in phase_change_bundle.get("phase_change_iteration_history", [])]
    field_snapshots = list(phase_change_bundle.get("_phase_change_iteration_fields", []))
    if not history or not field_snapshots or len(history) != len(field_snapshots):
        return history, {
            "phase_change_liquid_selection_converged": True,
            "phase_change_throat_selection_converged": True,
            "phase_change_transport_response_converged": None,
            "practical_convergence_iteration": None,
            "liquid_selection_converged_iteration": None,
            "throat_selection_converged_iteration": None,
            "condensation_rate_converged_iteration": None,
            "mass_balance_converged_iteration": None,
        }

    model = dict(config.get("water_generation_model", {}))
    liquid_tol = float(model.get("liquid_selection_change_tolerance", 0.0))
    throat_tol = float(model.get("throat_selection_change_tolerance", 0.0))
    transport_tol = float(
        model.get("transport_response_relative_tolerance", NUMERICAL_TOLERANCES.transport_response_relative)
    )
    min_iter = max(int(model.get("min_iterations_before_convergence_check", 2)), 1)

    prev_pore_sel: np.ndarray | None = None
    prev_throat_sel: np.ndarray | None = None
    prev_deff: float | None = None
    liquid_iter = None
    throat_iter = None
    transport_iter = None
    mass_iter = None
    cond_iter = None
    practical_iter = None
    last_liquid = False
    last_throat = False
    last_transport: bool | None = None

    for item, field in zip(history, field_snapshots, strict=False):
        condensation_rate = np.asarray(field["condensation_rate_mol_per_s"], dtype=float)
        condensed_water_mol = float(item.get("total_condensation_rate_mol_per_s", 0.0)) * pseudo_time_s
        target_liquid_volume_m3 = condensed_water_mol * WATER_MOLAR_MASS_KG_PER_MOL / max(
            water_density_kg_per_m3, NUMERICAL_TOLERANCES.positive_denominator
        )
        selection = _select_liquid_placement_model(
            config,
            case_bundle,
            invasion_bundle,
            target_liquid_volume_m3=target_liquid_volume_m3,
            condensation_rate_pore=condensation_rate,
            condensation_excess_mol_pore=np.zeros_like(condensation_rate),
            use_condensation_candidates_as_weights=False,
            pore_priority_weights=None,
            previous_selected_pore_mask=prev_pore_sel,
            previous_selected_throat_mask=prev_throat_sel,
        )
        temp_bundle = {
            **case_bundle,
            "sample_pressure_pa": float(selection["selected_pressure_pa"]),
            "selected_pore_occupancy": selection["selected_pore_occupancy"],
            "selected_throat_occupancy": selection["selected_throat_occupancy"],
            "operating_point_generation": {"mean_liquid_saturation": float(selection["mean_liquid_saturation"])},
        }
        diffusion_bundle = run_diffusion(temp_bundle, pc_pa=None)
        metrics = compute_simulation_liquid_metrics(
            {
                "diffusion_bundle": diffusion_bundle,
                "liquid_bundle": {
                    "dry_diffusion_bundle": (
                        {"effective_diffusivity_m2_per_s": float(dry_effective_diffusivity_m2_per_s)}
                        if dry_effective_diffusivity_m2_per_s is not None
                        else {}
                    ),
                    "condensation_detection": {},
                },
            }
        )
        pore_sel = np.asarray(selection["selected_pore_occupancy"], dtype=np.uint8)
        throat_sel = np.asarray(selection["selected_throat_occupancy"], dtype=np.uint8)
        if prev_pore_sel is None:
            changed_pores = int(np.count_nonzero(pore_sel))
            changed_throats = int(np.count_nonzero(throat_sel))
            frac_pores = 1.0 if pore_sel.size else 0.0
            frac_throats = 1.0 if throat_sel.size else 0.0
        else:
            changed_pores = int(np.count_nonzero(pore_sel != prev_pore_sel))
            changed_throats = int(np.count_nonzero(throat_sel != prev_throat_sel))
            frac_pores = float(changed_pores / max(pore_sel.size, 1))
            frac_throats = float(changed_throats / max(throat_sel.size, 1))
        current_deff = metrics.get("effective_diffusivity_m2_per_s")
        rel_deff = (
            None
            if prev_deff in (None, 0.0) or current_deff is None
            else float(abs(current_deff - prev_deff) / max(abs(prev_deff), NUMERICAL_TOLERANCES.positive_denominator))
        )
        liquid_conv = frac_pores <= liquid_tol
        throat_conv = frac_throats <= throat_tol
        transport_conv = None if rel_deff is None else bool(rel_deff <= transport_tol)
        if item["iteration"] >= min_iter:
            if mass_iter is None and bool(item.get("phase_change_mass_balance_relative_error", 1.0) <= float(model.get("mass_balance_relative_tolerance", NUMERICAL_TOLERANCES.mass_balance_relative))):
                mass_iter = int(item["iteration"])
            if cond_iter is None and (
                float(item.get("L1_relative_change_condensation_rate", np.inf)) <= float(model.get("condensation_rate_L1_relative_tolerance", model.get("field_change_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative)))
                and float(item.get("L2_relative_change_condensation_rate", np.inf)) <= float(model.get("condensation_rate_L2_relative_tolerance", model.get("field_change_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative)))
            ):
                cond_iter = int(item["iteration"])
            if liquid_iter is None and liquid_conv:
                liquid_iter = int(item["iteration"])
            if throat_iter is None and throat_conv:
                throat_iter = int(item["iteration"])
            if transport_iter is None and transport_conv is True:
                transport_iter = int(item["iteration"])
            if practical_iter is None and bool(item.get("phase_change_mass_balance_relative_error", 1.0) <= float(model.get("mass_balance_relative_tolerance", NUMERICAL_TOLERANCES.mass_balance_relative))) and liquid_conv and throat_conv and (transport_conv in {True, None}):
                practical_iter = int(item["iteration"])
        item["selected_pore_count"] = int(selection["selected_pore_count"])
        item["selected_throat_count"] = int(selection["selected_throat_count"])
        item["selected_total_liquid_volume_m3"] = float(selection["selected_total_liquid_volume_m3"])
        item["target_liquid_volume_m3"] = float(selection.get("target_liquid_volume_m3", target_liquid_volume_m3))
        item["changed_selected_pore_count"] = changed_pores
        item["changed_selected_throat_count"] = changed_throats
        item["fraction_selected_pores_changed"] = float(frac_pores)
        item["fraction_selected_throats_changed"] = float(frac_throats)
        item["mean_liquid_saturation"] = float(selection["mean_liquid_saturation"])
        item["under_rib_liquid_saturation"] = metrics.get("under_rib_liquid_saturation")
        item["under_channel_liquid_saturation"] = metrics.get("under_channel_liquid_saturation")
        item["selected_to_all_condensation_ratio"] = float(selection.get("selected_to_all_condensation_ratio", 0.0))
        top25_selected = float(selection.get("fraction_selected_pores_in_top_25_percent_condensation", 0.0))
        item["fraction_of_top25_condensation_pores_selected"] = top25_selected
        selected_mask = pore_sel.astype(bool)
        valid_rate = np.isfinite(condensation_rate)
        if np.any(valid_rate):
            threshold = float(np.quantile(condensation_rate[valid_rate], 0.75))
            top_mask = valid_rate & (condensation_rate >= threshold)
            item["fraction_of_selected_pores_in_top25_condensation"] = (
                float(np.mean(top_mask[selected_mask].astype(float))) if np.any(selected_mask) else 0.0
            )
        else:
            item["fraction_of_selected_pores_in_top25_condensation"] = 0.0
        item["selected_liquid_condensation_correlation"] = selection.get("selected_liquid_condensation_excess_correlation")
        item["effective_diffusivity_m2_per_s"] = current_deff
        item["relative_change_effective_diffusivity"] = rel_deff
        item["liquid_placement_model"] = selection.get("liquid_placement_model")
        item["capillary_pressure_model"] = selection.get("capillary_pressure_model")
        item["ip_seed_mode"] = selection.get("ip_seed_mode")
        item["ip_sequence_source"] = selection.get("ip_sequence_source")
        item["ip_recompute_each_iteration"] = selection.get("ip_recompute_each_iteration")
        item["liquid_persistence_mode"] = selection.get("liquid_persistence_mode")
        prev_pore_sel = pore_sel.copy()
        prev_throat_sel = throat_sel.copy()
        prev_deff = current_deff
        last_liquid = liquid_conv
        last_throat = throat_conv
        last_transport = transport_conv

    return history, {
        "phase_change_liquid_selection_converged": bool(last_liquid),
        "phase_change_throat_selection_converged": bool(last_throat),
        "phase_change_transport_response_converged": last_transport,
        "practical_convergence_iteration": practical_iter,
        "liquid_selection_converged_iteration": liquid_iter,
        "throat_selection_converged_iteration": throat_iter,
        "condensation_rate_converged_iteration": cond_iter,
        "mass_balance_converged_iteration": mass_iter,
    }


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def run_operating_point_generation(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    *,
    boundary_conditions: dict[str, Any] | None = None,
    cell_voltage_v: float | None = None,
    temperature_k: float | None = None,
    relative_humidity_cathode: float | None = None,
) -> dict[str, Any]:
    model_choices = config.get("model_choices", {})
    heat_choice = dict(model_choices.get("heat_transfer", {"enabled": True, "mode": "uniform"}))
    vapor_choice = dict(model_choices.get("vapor_diffusion", {"enabled": True, "mode": "heuristic"}))
    rh_choice = dict(model_choices.get("relative_humidity", {"enabled": True, "mode": "from_vapor_and_temperature"}))
    condensation_choice = dict(model_choices.get("condensation_detection", {"enabled": True, "mode": "rh_greater_than_one"}))

    bc = _resolve_generation_boundary_conditions(
        config,
        boundary_conditions,
        cell_voltage_v=cell_voltage_v,
        temperature_k=temperature_k,
        relative_humidity_cathode=relative_humidity_cathode,
    )
    voltage_value = bc.get("cell_voltage_v")

    base_invasion_bundle = run_invasion(case_bundle)
    dry_diffusion_bundle = run_diffusion(base_invasion_bundle, pc_pa=0.0)
    bottom, source_strength = _source_strength_map(config, base_invasion_bundle, dry_diffusion_bundle, bc)
    if bool(heat_choice.get("enabled", True)):
        heat_bundle = solve_heat_transfer(config, case_bundle, bc)
    else:
        heat_bundle = {
            "enabled": False,
            "mode": str(heat_choice.get("mode", "uniform")),
            "skipped": True,
            "description": "Heat-transfer step skipped inside operating-point generation.",
        }
    if bool(vapor_choice.get("enabled", True)):
        vapor_bundle = solve_vapor_diffusion(
            config,
            case_bundle,
            bc,
            source_strength_bottom=source_strength,
            bottom_pores=bottom,
        )
    else:
        vapor_bundle = {
            "enabled": False,
            "mode": str(vapor_choice.get("mode", "heuristic")),
            "skipped": True,
            "description": "Vapor-diffusion step skipped inside operating-point generation.",
        }
    if bool(rh_choice.get("enabled", True)):
        relative_humidity_bundle = compute_relative_humidity(config, case_bundle, bc, vapor_bundle, heat_bundle)
    else:
        relative_humidity_bundle = {
            "enabled": False,
            "mode": str(rh_choice.get("mode", "from_vapor_and_temperature")),
            "skipped": True,
            "description": "Relative-humidity step skipped inside operating-point generation.",
        }
    if bool(condensation_choice.get("enabled", True)):
        condensation_bundle = detect_condensation(
            config,
            case_bundle,
            relative_humidity_bundle,
            evaluation_pores=bottom,
        )
    else:
        condensation_bundle = {
            "enabled": False,
            "mode": str(condensation_choice.get("mode", "rh_greater_than_one")),
            "skipped": True,
            "condensation_fraction_mean": 0.0,
            "pore_condensation_fraction": np.zeros(case_bundle["network"].Np, dtype=float),
            "description": "Condensation-detection step skipped inside operating-point generation.",
        }

    saturation_model = config.get("water_generation_model", {})
    liquid_volume_mode = _liquid_volume_mode(config)
    phase_change_mode = _phase_change_mode(config)
    pseudo_time_s = max(float(saturation_model.get("pseudo_time_s", 1.0)), 0.0)
    water_density_kg_per_m3 = max(float(saturation_model.get("water_density_kg_per_m3", 997.0)), 1e-12)
    use_condensation_candidates_as_weights = bool(
        saturation_model.get("use_condensation_candidates_as_weights", False)
    )
    condensation_weight = max(float(saturation_model.get("condensation_weight", 0.7)), 0.0)
    capillary_weight = max(float(saturation_model.get("capillary_weight", 0.3)), 0.0)
    liquid_selection_relaxation_factor = float(
        np.clip(saturation_model.get("liquid_selection_relaxation_factor", 1.0), 0.0, 1.0)
    )
    generation_area_mode, generation_area_m2 = _generation_area_m2(config, case_bundle, bc)
    generated_water_mol = float(bc["water_generation_molar_flux_mol_per_m2_s"]) * generation_area_m2 * pseudo_time_s
    generated_water_kg = generated_water_mol * WATER_MOLAR_MASS_KG_PER_MOL
    generated_water_volume_m3 = generated_water_kg / water_density_kg_per_m3

    if phase_change_mode == "iterative_condensation_sink":
        phase_change_bundle = _phase_change_liquid_diagnostics(
            case_bundle,
            vapor_bundle,
            relative_humidity_bundle,
            generated_water_mol=generated_water_mol,
            pseudo_time_s=pseudo_time_s,
            water_density_kg_per_m3=water_density_kg_per_m3,
        )
        condensation_limited = phase_change_bundle
        target_liquid_volume_m3 = float(phase_change_bundle["condensed_water_volume_m3"])
    elif liquid_volume_mode == "condensation_limited":
        condensation_limited = _condensation_limited_volume(
            config,
            case_bundle,
            bc,
            vapor_bundle,
            relative_humidity_bundle,
            generated_water_mol=generated_water_mol,
            water_density_kg_per_m3=water_density_kg_per_m3,
        )
        phase_change_bundle = _empty_phase_change_diagnostics(
            case_bundle,
            pseudo_time_s=pseudo_time_s,
            water_density_kg_per_m3=water_density_kg_per_m3,
        )
        target_liquid_volume_m3 = condensation_limited["condensed_water_volume_m3"]
    else:
        condensation_limited = _empty_condensation_limited_diagnostics(case_bundle, relative_humidity_bundle)
        phase_change_bundle = _empty_phase_change_diagnostics(
            case_bundle,
            pseudo_time_s=pseudo_time_s,
            water_density_kg_per_m3=water_density_kg_per_m3,
        )
        target_liquid_volume_m3 = generated_water_volume_m3

    selection = _select_liquid_placement_model(
        config,
        case_bundle,
        base_invasion_bundle,
        target_liquid_volume_m3=target_liquid_volume_m3,
        condensation_rate_pore=np.asarray(
            phase_change_bundle["pore.condensation_rate_mol_per_s"],
            dtype=float,
        ),
        condensation_excess_mol_pore=np.asarray(
            condensation_limited["pore.condensation_excess_mol"],
            dtype=float,
        ),
        use_condensation_candidates_as_weights=use_condensation_candidates_as_weights,
        pore_priority_weights=condensation_limited["pore.condensation_excess_mol"],
    )
    condensation_fraction_mean = float(condensation_bundle["condensation_fraction_mean"])
    sample_pressure = float(selection["selected_pressure_pa"])

    local_rh_pore = np.full(case_bundle["network"].Np, float(bc["relative_humidity_cathode"]), dtype=float)
    local_source_pore = np.zeros(case_bundle["network"].Np, dtype=float)
    local_condensation_pore = np.zeros(case_bundle["network"].Np, dtype=float)
    if "pore_relative_humidity" in relative_humidity_bundle:
        local_rh_pore[:] = np.asarray(relative_humidity_bundle["pore_relative_humidity"], dtype=float)
    local_source_pore[bottom] = source_strength
    local_condensation_pore[:] = np.asarray(
        condensation_bundle.get("pore_condensation_fraction", np.zeros(case_bundle["network"].Np, dtype=float)),
        dtype=float,
    )
    local_condensation_excess_concentration_pore = np.asarray(
        condensation_limited["pore.condensation_excess_concentration_mol_per_m3"],
        dtype=float,
    )
    local_condensation_excess_mol_pore = np.asarray(
        condensation_limited["pore.condensation_excess_mol"],
        dtype=float,
    )
    local_condensation_candidate_pore = np.asarray(
        condensation_limited["pore.condensation_candidate"],
        dtype=np.uint8,
    )
    local_condensation_rate_pore = np.asarray(
        phase_change_bundle["pore.condensation_rate_mol_per_s"],
        dtype=float,
    )
    local_condensed_water_mol_pore = np.asarray(
        phase_change_bundle["pore.condensed_water_mol"],
        dtype=float,
    )

    case_bundle["network"]["pore.condensation_excess_concentration_mol_per_m3"] = local_condensation_excess_concentration_pore
    case_bundle["network"]["pore.condensation_excess_mol"] = local_condensation_excess_mol_pore
    case_bundle["network"]["pore.condensation_candidate"] = local_condensation_candidate_pore
    case_bundle["network"]["pore.condensation_rate_mol_per_s"] = local_condensation_rate_pore
    case_bundle["network"]["pore.condensed_water_mol"] = local_condensed_water_mol_pore

    condensation_limited_fraction = float(condensation_limited["condensation_limited_fraction"])
    iteration_history, convergence_audit = _build_phase_change_selection_history(
        config,
        case_bundle,
        base_invasion_bundle,
        phase_change_bundle,
        dry_effective_diffusivity_m2_per_s=(
            float(dry_diffusion_bundle.get("effective_diffusivity_m2_per_s"))
            if dry_diffusion_bundle.get("effective_diffusivity_m2_per_s") is not None
            else None
        ),
        pseudo_time_s=pseudo_time_s,
        water_density_kg_per_m3=water_density_kg_per_m3,
        condensation_weight=condensation_weight,
        capillary_weight=capillary_weight,
    )
    liquid_selection_converged = bool(convergence_audit["phase_change_liquid_selection_converged"])
    throat_selection_converged = bool(convergence_audit["phase_change_throat_selection_converged"])
    transport_response_converged = convergence_audit["phase_change_transport_response_converged"]
    condensation_rate_converged = bool(phase_change_bundle.get("phase_change_condensation_rate_converged", False))
    practical_converged = bool(
        phase_change_bundle.get("phase_change_mass_balance_converged", False)
        and liquid_selection_converged
        and throat_selection_converged
        and (
            condensation_rate_converged
            or str(phase_change_bundle.get("phase_change_field_change_diagnosis", "")) in {"plateau", "slow_drift", "oscillation"}
        )
    )
    overall_phase_change_converged = bool(
        phase_change_bundle.get("phase_change_mass_balance_converged", False)
        and condensation_rate_converged
        and bool(phase_change_bundle.get("phase_change_field_change_converged", False))
        and liquid_selection_converged
        and throat_selection_converged
        and (transport_response_converged in {True, None})
    )
    fraction_of_selected_pores_in_top25 = 0.0
    fraction_of_top25_condensation_pores_selected = float(
        selection.get("fraction_selected_pores_in_top_25_percent_condensation", 0.0)
    )
    condensation_rate_for_top = np.asarray(local_condensation_rate_pore, dtype=float)
    selected_mask = np.asarray(selection["selected_pore_occupancy"], dtype=bool)
    valid_rate = np.isfinite(condensation_rate_for_top)
    if np.any(valid_rate):
        threshold = float(np.quantile(condensation_rate_for_top[valid_rate], 0.75))
        top_mask = valid_rate & (condensation_rate_for_top >= threshold)
        if np.any(selected_mask):
            fraction_of_selected_pores_in_top25 = float(np.mean(top_mask[selected_mask].astype(float)))
        if np.any(top_mask):
            fraction_of_top25_condensation_pores_selected = float(np.mean(selected_mask[top_mask].astype(float)))

    generation_summary = {
        "liquid_placement_model": str(selection.get("liquid_placement_model", resolve_liquid_distribution_settings(config)["placement_model"])),
        "capillary_pressure_model": str(selection.get("capillary_pressure_model", resolve_liquid_distribution_settings(config)["capillary_pressure_model"])),
        "capillary_pressure_model_active": str(case_bundle.get("capillary_pressure", {}).get("capillary_pressure_model_active", selection.get("capillary_pressure_model", resolve_liquid_distribution_settings(config)["capillary_pressure_model"]))),
        "capillary_pressure_model_fallback_used": bool(case_bundle.get("capillary_pressure", {}).get("capillary_pressure_model_fallback_used", False)),
        "capillary_pressure_model_fallback_reason": case_bundle.get("capillary_pressure", {}).get("capillary_pressure_model_fallback_reason"),
        "ip_seed_mode": str(selection.get("ip_seed_mode", "not_applicable")),
        "ip_sequence_source": str(selection.get("ip_sequence_source", "not_applicable")),
        "ip_recompute_each_iteration": bool(selection.get("ip_recompute_each_iteration", False)),
        "liquid_persistence_mode": str(selection.get("liquid_persistence_mode", "none")),
        "ip_seed_count": int(selection.get("ip_seed_count", 0)),
        "ip_valid_invaded_pore_count": int(selection.get("ip_valid_invaded_pore_count", 0)),
        "ip_valid_invaded_throat_count": int(selection.get("ip_valid_invaded_throat_count", 0)),
        "liquid_volume_mode": liquid_volume_mode,
        "phase_change_mode": phase_change_mode,
        "cell_voltage_v": None if voltage_value is None else float(voltage_value),
        "current_density_a_per_m2": float(bc["current_density_a_per_m2"]),
        "water_generation_molar_flux_mol_per_m2_s": float(bc["water_generation_molar_flux_mol_per_m2_s"]),
        "water_generation_mass_flux_kg_per_m2_s": float(bc["water_generation_mass_flux_kg_per_m2_s"]),
        "generated_water_mol": float(generated_water_mol),
        "generated_water_kg": float(generated_water_kg),
        "generated_water_volume_m3": float(generated_water_volume_m3),
        "total_excess_vapor_mol": float(condensation_limited["total_excess_vapor_mol"]),
        "total_excess_vapor_volume_equivalent_m3": float(
            condensation_limited["total_excess_vapor_volume_equivalent_m3"]
        ),
        "condensed_water_mol": float(condensation_limited["condensed_water_mol"]),
        "condensed_water_volume_m3": float(condensation_limited["condensed_water_volume_m3"]),
        "uncondensed_water_mol": float(condensation_limited["uncondensed_water_mol"]),
        "condensation_limited_fraction": condensation_limited_fraction,
        "selected_invaded_liquid_volume_m3": float(selection["selected_invaded_liquid_volume_m3"]),
        "available_invaded_liquid_volume_m3": float(selection["available_invaded_liquid_volume_m3"]),
        "liquid_volume_balance_error_m3": float(selection["liquid_volume_balance_error_m3"]),
        "selected_pore_liquid_volume_m3": float(selection["selected_pore_liquid_volume_m3"]),
        "selected_throat_liquid_volume_m3": float(selection["selected_throat_liquid_volume_m3"]),
        "selected_total_liquid_volume_m3": float(selection["selected_total_liquid_volume_m3"]),
        "selected_total_liquid_volume_without_throats_m3": float(
            selection["selected_total_liquid_volume_without_throats_m3"]
        ),
        "liquid_volume_overshoot_m3": float(selection["liquid_volume_overshoot_m3"]),
        "liquid_volume_overshoot_fraction": float(selection["liquid_volume_overshoot_fraction"]),
        "largest_selected_element_volume_m3": float(selection["largest_selected_element_volume_m3"]),
        "volume_definition_used": str(selection["volume_definition_used"]),
        "saturation_volume_denominator_m3": float(selection["saturation_volume_denominator_m3"]),
        "throat_volume_counted_in_saturation": bool(selection["throat_volume_counted_in_saturation"]),
        "throat_volume_counted_in_target": bool(selection["throat_volume_counted_in_target"]),
        "volume_cap_enforced": bool(selection["volume_cap_enforced"]),
        "persistence_added_volume_m3": float(selection["persistence_added_volume_m3"]),
        "selected_pore_count": int(selection.get("selected_pore_count", np.count_nonzero(selection["selected_pore_occupancy"]))),
        "selected_throat_count": int(selection.get("selected_throat_count", np.count_nonzero(selection["selected_throat_occupancy"]))),
        "newly_selected_pore_count": int(selection.get("newly_selected_pore_count", selection.get("selected_pore_count", np.count_nonzero(selection["selected_pore_occupancy"])))),
        "newly_selected_throat_count": int(selection.get("newly_selected_throat_count", selection.get("selected_throat_count", np.count_nonzero(selection["selected_throat_occupancy"])))),
        "kept_pore_count": int(selection.get("kept_pore_count", 0)),
        "kept_throat_count": int(selection.get("kept_throat_count", 0)),
        "pseudo_time_s": float(pseudo_time_s),
        "generation_area_mode": generation_area_mode,
        "generation_area_m2": float(generation_area_m2),
        "water_density_kg_per_m3": float(water_density_kg_per_m3),
        "use_condensation_candidates_as_weights": use_condensation_candidates_as_weights,
        "condensation_weight": float(condensation_weight),
        "capillary_weight": float(capillary_weight),
        "liquid_selection_relaxation_factor": float(liquid_selection_relaxation_factor),
        "phase_change_iteration_type": str(selection.get("phase_change_iteration_type", "steady_fixed_point")),
        "allow_monotonic_accumulation_across_iterations": bool(
            selection.get("allow_monotonic_accumulation_across_iterations", False)
        ),
        "throat_blocking_rule": str(selection.get("throat_blocking_rule", "unknown")),
        "blocked_throat_transport_model": str(
            selection.get(
                "blocked_throat_transport_model",
                saturation_model.get("blocked_throat_transport_model", "liquid_diffusion_physical"),
            )
        ),
        "gas_conductance_reduction_factor": float(
            selection.get(
                "gas_conductance_reduction_factor",
                saturation_model.get("gas_conductance_reduction_factor", 1e-6),
            )
        ),
        "oxygen_diffusivity_liquid_m2_per_s": float(
            selection.get(
                "oxygen_diffusivity_liquid_m2_per_s",
                saturation_model.get("oxygen_diffusivity_liquid_m2_per_s", 2.0e-9),
            )
        ),
        "oxygen_henry_dimensionless_cc": float(
            selection.get(
                "oxygen_henry_dimensionless_cc",
                saturation_model.get("oxygen_henry_dimensionless_cc", 0.03),
            )
        ),
        "heat_flux_w_per_m2": None if bc["heat_flux_w_per_m2"] is None else float(bc["heat_flux_w_per_m2"]),
        "target_saturation_diagnostic": float(selection["mean_liquid_saturation"]),
        "target_liquid_volume_m3": float(target_liquid_volume_m3),
        "target_liquid_volume_source": (
            "phase_change_condensed_water_volume"
            if phase_change_mode == "iterative_condensation_sink"
            else ("condensation_limited_volume" if liquid_volume_mode == "condensation_limited" else "generated_water_volume")
        ),
        "mean_liquid_saturation": float(selection["mean_liquid_saturation"]),
        "condensation_fraction_mean": condensation_fraction_mean,
        "mean_RH": float(condensation_limited["mean_RH"]),
        "max_RH": float(condensation_limited["max_RH"]),
        "condensation_candidate_fraction": float(condensation_limited["condensation_candidate_fraction"]),
        "total_condensation_rate_mol_per_s": float(phase_change_bundle["total_condensation_rate_mol_per_s"]),
        "phase_change_mass_balance_error_mol_per_s": float(
            phase_change_bundle["phase_change_mass_balance_error_mol_per_s"]
        ),
        "phase_change_iterations": int(phase_change_bundle["phase_change_iterations"]),
        "phase_change_converged": bool(overall_phase_change_converged),
        "phase_change_mass_balance_converged": bool(
            phase_change_bundle.get("phase_change_mass_balance_converged", False)
        ),
        "phase_change_condensation_rate_converged": bool(condensation_rate_converged),
        "phase_change_field_change_converged": bool(
            phase_change_bundle.get("phase_change_field_change_converged", False)
        ),
        "phase_change_liquid_selection_converged": bool(liquid_selection_converged),
        "phase_change_throat_selection_converged": bool(throat_selection_converged),
        "phase_change_transport_response_converged": transport_response_converged,
        "phase_change_practically_converged": bool(practical_converged),
        "phase_change_field_change_diagnosis": str(
            phase_change_bundle.get("phase_change_field_change_diagnosis", "not_applicable")
        ),
        "convergence_failure_reason": (
            None
            if overall_phase_change_converged
            else (
                "field_change"
                if not bool(phase_change_bundle.get("phase_change_field_change_converged", False))
                else "selection_or_transport"
            )
        ),
        "mass_balance_converged_iteration": convergence_audit.get("mass_balance_converged_iteration"),
        "condensation_rate_converged_iteration": convergence_audit.get("condensation_rate_converged_iteration"),
        "liquid_selection_converged_iteration": convergence_audit.get("liquid_selection_converged_iteration"),
        "throat_selection_converged_iteration": convergence_audit.get("throat_selection_converged_iteration"),
        "practical_convergence_iteration": convergence_audit.get("practical_convergence_iteration"),
        "max_iterations_reached": bool(
            int(phase_change_bundle.get("phase_change_iterations", 0))
            >= int(saturation_model.get("max_phase_change_iterations", saturation_model.get("phase_change_max_iterations", 25)))
        ),
        "mean_condensation_rate_selected": float(selection.get("mean_condensation_rate_selected", 0.0)),
        "mean_condensation_rate_all": float(selection.get("mean_condensation_rate_all", 0.0)),
        "selected_to_all_condensation_ratio": float(
            selection.get("selected_to_all_condensation_ratio", 0.0)
        ),
        "fraction_selected_pores_in_top_25_percent_condensation": float(
            selection.get("fraction_selected_pores_in_top_25_percent_condensation", 0.0)
        ),
        "fraction_of_selected_pores_in_top25_condensation": float(fraction_of_selected_pores_in_top25),
        "fraction_of_top25_condensation_pores_selected": float(
            fraction_of_top25_condensation_pores_selected
        ),
        "selected_liquid_condensation_excess_correlation": selection.get(
            "selected_liquid_condensation_excess_correlation"
        ),
        "selected_liquid_condensation_rate_correlation": selection.get(
            "selected_liquid_condensation_rate_correlation"
        ),
        "final_L1_relative_change_condensation_rate": (
            _optional_float(iteration_history[-1].get("L1_relative_change_condensation_rate"))
            if iteration_history
            else None
        ),
        "final_L2_relative_change_condensation_rate": (
            _optional_float(iteration_history[-1].get("L2_relative_change_condensation_rate"))
            if iteration_history
            else None
        ),
        "final_active_field_L1_relative_change": (
            _optional_float(iteration_history[-1].get("active_field_L1_relative_change"))
            if iteration_history
            else None
        ),
        "final_active_field_L2_relative_change": (
            _optional_float(iteration_history[-1].get("active_field_L2_relative_change"))
            if iteration_history
            else None
        ),
        "final_max_abs_change_condensation_rate": (
            _optional_float(iteration_history[-1].get("max_abs_change_condensation_rate"))
            if iteration_history
            else None
        ),
        "final_fraction_selected_pores_changed": (
            _optional_float(iteration_history[-1].get("fraction_selected_pores_changed"))
            if iteration_history
            else None
        ),
        "final_fraction_selected_throats_changed": (
            _optional_float(iteration_history[-1].get("fraction_selected_throats_changed"))
            if iteration_history
            else None
        ),
        "final_relative_change_effective_diffusivity": (
            iteration_history[-1].get("relative_change_effective_diffusivity")
            if iteration_history
            else None
        ),
        "phase_change_iteration_history": iteration_history,
        "sample_pressure_pa": sample_pressure,
        "electrochemistry_mode": str(
            config.get("model_choices", {})
            .get("electrochemistry", {})
            .get("mode", "external_operating_point")
        ),
    }

    return {
        **base_invasion_bundle,
        "sample_pressure_pa": sample_pressure,
        "selected_pore_occupancy": selection["selected_pore_occupancy"],
        "selected_throat_occupancy": selection["selected_throat_occupancy"],
        "boundary_conditions": bc,
        "operating_point_generation": generation_summary,
        "heat_transfer": heat_bundle,
        "vapor_diffusion": vapor_bundle,
        "relative_humidity": relative_humidity_bundle,
        "condensation_detection": condensation_bundle,
        "local_relative_humidity_pore": local_rh_pore,
        "local_water_source_strength_pore": local_source_pore,
        "local_condensation_fraction_pore": local_condensation_pore,
        "local_condensation_excess_concentration_pore": local_condensation_excess_concentration_pore,
        "local_condensation_excess_mol_pore": local_condensation_excess_mol_pore,
        "local_condensation_candidate_pore": local_condensation_candidate_pore,
        "local_condensation_rate_pore": local_condensation_rate_pore,
        "local_condensed_water_mol_pore": local_condensed_water_mol_pore,
        "local_capillary_accessibility_pore": np.asarray(
            selection.get("capillary_accessibility_pore", np.zeros(case_bundle["network"].Np)),
            dtype=float,
        ),
        "local_combined_ip_score_pore": np.asarray(
            selection.get("combined_ip_score_pore", np.zeros(case_bundle["network"].Np)),
            dtype=float,
        ),
        "local_ip_seed_mask_pore": np.asarray(
            selection.get("ip_seed_mask", np.zeros(case_bundle["network"].Np)),
            dtype=np.uint8,
        ),
        "local_pore_invasion_sequence": np.asarray(
            selection.get("pore_invasion_sequence", np.full(case_bundle["network"].Np, -1.0)),
            dtype=float,
        ),
        "local_throat_invasion_sequence": np.asarray(
            selection.get("throat_invasion_sequence", np.full(case_bundle["network"].Nt, -1.0)),
            dtype=float,
        ),
        "capillary_pressure_summary": case_bundle.get("capillary_pressure", {}),
        "dry_diffusion_bundle": dry_diffusion_bundle,
        "description": (
            "Operating-condition-driven water generation at the CL/GDL side mapped to an invasion-selected liquid "
            "state. cell_voltage_v is stored for traceability and does not drive current density unless an explicit "
            "electrochemistry surrogate mode is enabled."
        ),
    }
