"""Immutable lightweight snapshots of the existing reduced Step-7d sequence."""

from __future__ import annotations

from typing import Any

import numpy as np


def _copy_field(source: dict[str, Any], key: str, n_pores: int) -> np.ndarray:
    value = np.asarray(source[key], dtype=float)
    if value.shape != (n_pores,):
        raise ValueError(f"Diagnostic field {key!r} must have one value per pore")
    return value.copy()


def _common_fields(heat: dict[str, Any], vapor: dict[str, Any], rh: dict[str, Any], n_pores: int) -> dict[str, np.ndarray]:
    return {
        "temperature_k": _copy_field(heat, "pore_temperature_k", n_pores),
        "relative_humidity": _copy_field(rh, "pore_relative_humidity", n_pores),
        "h2o_mole_fraction": _copy_field(vapor, "pore.h2o_vapor_mole_fraction", n_pores),
        "h2o_vapor_concentration_mol_per_m3": _copy_field(vapor, "pore_water_vapor_concentration_mol_per_m3", n_pores),
        "saturation_pressure_pa": _copy_field(rh, "pore_water_saturation_pressure_pa", n_pores),
        "log_stagnant_gas_mole_fraction": _copy_field(vapor, "pore.stagnant_gas_log_mole_fraction", n_pores),
    }


def snapshot_dry_predictor(heat: dict[str, Any], vapor: dict[str, Any], rh: dict[str, Any], *, n_pores: int) -> dict[str, Any]:
    """State 1: dry predictor, before Eq.-16 interface enforcement."""
    return {
        "state_name": "dry_predictor",
        "physical_meaning": "T^(0) -> dry vapor solution -> RH_dry^(0), before saturated Eq. 16 interface enforcement.",
        "is_predictor_temperature": True,
        "saturated_interface_active": False,
        "eq17_rate_available": False,
        "latent_heat_applied": False,
        **_common_fields(heat, vapor, rh, n_pores),
    }


def snapshot_saturated_predictor(
    heat: dict[str, Any], vapor: dict[str, Any], rh: dict[str, Any], nucleation: dict[str, Any], *, n_pores: int
) -> dict[str, Any]:
    """State 2: predictor temperature with Eq.-16 sites imposed as Eq.-17 interfaces."""
    interface = np.zeros(n_pores, dtype=bool)
    interface[np.asarray(vapor.get("interface_pores", []), dtype=int)] = True
    return {
        "state_name": "saturated_predictor",
        "physical_meaning": "T^(0) -> Eq. 16 sites -> saturated interface vapor re-solve -> Eq. 17 rate, before latent heat.",
        "is_predictor_temperature": True,
        "saturated_interface_active": bool(np.any(interface)),
        "eq17_rate_available": True,
        "latent_heat_applied": False,
        **_common_fields(heat, vapor, rh, n_pores),
        "eq16_nucleation_candidate_mask": np.asarray(nucleation["pore.nucleation_candidate"], dtype=bool).copy(),
        "eq16_nucleation_site_mask": np.asarray(nucleation["pore.nucleation_site"], dtype=bool).copy(),
        "eq17_interface_mask": interface,
        "eq17_liquid_phase_change_rate_mol_per_s": _copy_field(vapor, "pore.liquid_phase_change_rate_mol_per_s", n_pores),
    }


def snapshot_latent_corrected(
    heat: dict[str, Any], vapor: dict[str, Any], rh: dict[str, Any], nucleation: dict[str, Any], *, n_pores: int
) -> dict[str, Any]:
    """State 3: same interface topology after the existing one-pass heat corrector."""
    state = snapshot_saturated_predictor(heat, vapor, rh, nucleation, n_pores=n_pores)
    state.update(
        {
            "state_name": "latent_corrected",
            "physical_meaning": "Same Eq. 16/Eq. 17 topology after latent heat produces T^(1) and one corrected vapor/RH/Eq. 17 re-evaluation.",
            "is_predictor_temperature": False,
            "latent_heat_applied": True,
        }
    )
    return state


def reduced_state_differences(states: dict[str, dict[str, Any]]) -> dict[str, np.ndarray]:
    """Derived diagnostic differences; all are calculated from snapshots only."""
    dry, saturated, corrected = states["dry_predictor"], states["saturated_predictor"], states["latent_corrected"]
    return {
        "delta_temperature_latent_k": corrected["temperature_k"] - saturated["temperature_k"],
        "delta_rh_due_to_latent": corrected["relative_humidity"] - saturated["relative_humidity"],
        "delta_eq17_rate_due_to_latent": corrected["eq17_liquid_phase_change_rate_mol_per_s"] - saturated["eq17_liquid_phase_change_rate_mol_per_s"],
        "delta_rh_due_to_interface": saturated["relative_humidity"] - dry["relative_humidity"],
    }
