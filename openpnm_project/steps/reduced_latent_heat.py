"""One-pass latent-heat predictor/corrector support for the reduced route."""

from __future__ import annotations

from typing import Any

import numpy as np


def reduced_latent_heat_source(
    config: dict[str, Any],
    liquid_phase_change_rate_mol_per_s: np.ndarray,
    *,
    n_pores: int,
    active_interface_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Convert the project-signed Eq.-17 liquid rate to a thermal source.

    The project convention is positive liquid rate for condensation.  Thus
    ``q_lat = n_dot_liq * Delta_h_vap`` is positive for released condensation
    heat and negative for evaporation cooling.
    """
    rate = np.asarray(liquid_phase_change_rate_mol_per_s, dtype=float)
    if rate.shape != (n_pores,) or not np.all(np.isfinite(rate)):
        raise ValueError("Reduced latent heat requires one finite Eq.-17 rate per pore")
    delta_h = float(config.get("interfacial_phase_change", {}).get("latent_heat_vaporization_j_per_mol", 40_650.0))
    if not np.isfinite(delta_h) or delta_h <= 0.0:
        raise ValueError("interfacial_phase_change.latent_heat_vaporization_j_per_mol must be positive")
    source = rate * delta_h
    interface = np.ones(n_pores, dtype=bool) if active_interface_mask is None else np.asarray(active_interface_mask, dtype=bool)
    if interface.shape != (n_pores,):
        raise ValueError("active_interface_mask must contain one boolean value per pore")
    non_interface_nonzero = int(np.count_nonzero((~interface) & (rate != 0.0)))
    if non_interface_nonzero:
        raise ValueError("Reduced latent heat accepts Eq.-17 rates only at active gas-liquid interface pores")
    active_rate = rate[interface]
    active_source = source[interface]
    nonzero = np.abs(active_rate) > 0.0
    sign_mismatch = np.count_nonzero(nonzero & (np.sign(active_source) != np.sign(active_rate)))
    ratios = active_source[nonzero] / active_rate[nonzero]
    ratio_relative_error = float(np.max(np.abs(ratios - delta_h)) / delta_h) if ratios.size else 0.0
    condensation_rate = float(np.sum(np.maximum(active_rate, 0.0)))
    evaporation_rate = float(-np.sum(np.minimum(active_rate, 0.0)))
    net_rate = float(np.sum(active_rate))
    condensation_power = float(np.sum(np.maximum(active_source, 0.0)))
    evaporation_power = float(np.sum(np.minimum(active_source, 0.0)))
    net_power = float(np.sum(active_source))
    return {
        "enabled": True,
        "coupling": "single_predictor_corrector",
        "delta_h_vap_j_per_mol": delta_h,
        "sign_convention": "positive pore.liquid_phase_change_rate_mol_per_s = condensation = positive heat source",
        "pore.latent_heat_source_w": source,
        "total_latent_heat_source_w": net_power,
        "total_condensation_rate_mol_per_s": condensation_rate,
        "total_evaporation_rate_mol_per_s": evaporation_rate,
        "total_liquid_phase_change_rate_mol_per_s": net_rate,
        "latent_heat_mapping": {
            "method": "porewise_q_lat_equals_eq17_liquid_rate_times_delta_h_vap",
            "active_interface_pore_count": int(np.count_nonzero(interface)),
            "condensing_interface_pore_count": int(np.count_nonzero(active_rate > 0.0)),
            "evaporating_interface_pore_count": int(np.count_nonzero(active_rate < 0.0)),
            "zero_rate_interface_pore_count": int(np.count_nonzero(active_rate == 0.0)),
            "local_sign_mismatch_count": int(sign_mismatch),
            "local_ratio_min_j_per_mol": float(np.min(ratios)) if ratios.size else None,
            "local_ratio_max_j_per_mol": float(np.max(ratios)) if ratios.size else None,
            "local_ratio_max_relative_error": ratio_relative_error,
            "condensation_latent_power_w": condensation_power,
            "evaporation_latent_power_w": evaporation_power,
            "net_latent_power_w": net_power,
            "global_balance_residual_w": float(net_power - delta_h * net_rate),
            "non_interface_nonzero_rate_count": non_interface_nonzero,
        },
    }
