from __future__ import annotations

from typing import Any

import numpy as np

from ..numerical_tolerances import NUMERICAL_TOLERANCES

from ..config import resolve_liquid_distribution_settings
from .invasion import run_invasion


def _normalize(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.zeros_like(values, dtype=float)
    mask = valid & np.isfinite(values)
    if not np.any(mask):
        return out
    subset = values[mask]
    vmax = float(np.max(subset))
    vmin = float(np.min(subset))
    if vmax <= vmin:
        out[mask] = 1.0 if vmax > 0.0 else 0.0
        return out
    out[mask] = (subset - vmin) / (vmax - vmin)
    return np.clip(out, 0.0, 1.0)


def _seed_pores_from_condensation(
    condensation_rate_pore: np.ndarray,
    settings: dict[str, Any],
    meta: dict[str, Any],
) -> np.ndarray:
    rate = np.asarray(condensation_rate_pore, dtype=float)
    if rate.size == 0 or not np.any(np.isfinite(rate)):
        return np.asarray(meta["bottom_face"], dtype=int)
    max_rate = float(np.nanmax(rate))
    if max_rate <= 0.0:
        return np.asarray(meta["bottom_face"], dtype=int)
    threshold = float(settings["condensation_seed_threshold_fraction"]) * max_rate
    candidates = np.where(np.isfinite(rate) & (rate >= threshold))[0]
    top_fraction = float(settings["condensation_seed_top_fraction"])
    top_count = max(int(np.ceil(top_fraction * rate.size)), int(settings["min_condensation_seed_count"]))
    order = np.argsort(-rate, kind="stable")
    top_ranked = order[: max(1, min(top_count, int(settings["max_condensation_seed_count"])))]
    seeds = np.unique(np.concatenate([candidates, top_ranked])).astype(int)
    if seeds.size < int(settings["min_condensation_seed_count"]):
        seeds = order[: int(settings["min_condensation_seed_count"])].astype(int)
    if seeds.size > int(settings["max_condensation_seed_count"]):
        seeds = seeds[: int(settings["max_condensation_seed_count"])]
    return np.asarray(seeds, dtype=int)


def _resolve_seed_pores(
    case_bundle: dict[str, Any],
    condensation_rate_pore: np.ndarray,
    settings: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    meta = case_bundle["meta"]
    bottom = np.asarray(meta["bottom_face"], dtype=int)
    if settings["ip_seed_mode"] == "cl_side":
        seeds = bottom
    elif settings["ip_seed_mode"] == "condensation_nucleation":
        seeds = _seed_pores_from_condensation(condensation_rate_pore, settings, meta)
    else:
        cond_seeds = _seed_pores_from_condensation(condensation_rate_pore, settings, meta)
        seeds = np.unique(np.concatenate([bottom, cond_seeds])).astype(int)
    seed_mask = np.zeros(case_bundle["network"].Np, dtype=np.uint8)
    seed_mask[seeds] = 1
    return seeds, seed_mask


def _compute_pore_scores(
    invasion,
    condensation_rate_pore: np.ndarray,
    settings: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pore_seq = np.asarray(invasion["pore.invasion_sequence"], dtype=float)
    pore_valid = np.isfinite(pore_seq) & (pore_seq >= 0.0)
    cond = np.asarray(condensation_rate_pore, dtype=float)
    cond_valid = np.isfinite(cond) & (cond > 0.0)
    cond_norm = _normalize(np.maximum(cond, 0.0), np.isfinite(cond))
    access = np.zeros_like(cond_norm)
    if np.any(pore_valid):
        max_seq = float(np.max(pore_seq[pore_valid]))
        if max_seq <= 0.0:
            access[pore_valid] = 1.0
        else:
            access[pore_valid] = 1.0 - (pore_seq[pore_valid] / max_seq)
    access = np.clip(access, 0.0, 1.0)
    score = settings["condensation_weight"] * cond_norm + settings["capillary_weight"] * access
    if settings["require_ip_reachable"]:
        score = np.where(pore_valid, score, 0.0)
    if settings["require_positive_condensation"]:
        score = np.where(cond_valid, score, 0.0)
    return score, access, pore_valid


def _apply_persistence(
    proposed_mask: np.ndarray,
    score: np.ndarray,
    previous_mask: np.ndarray | None,
    settings: dict[str, Any],
) -> np.ndarray:
    if previous_mask is None:
        return np.asarray(proposed_mask, dtype=np.uint8)
    prev = np.asarray(previous_mask, dtype=bool)
    proposed = np.asarray(proposed_mask, dtype=bool)
    mode = settings["liquid_persistence_mode"]
    allow_shrink = bool(settings["allow_liquid_shrinkage_without_evaporation"])
    accumulation_allowed = bool(settings.get("allow_monotonic_accumulation_across_iterations", False)) or (
        str(settings.get("phase_change_iteration_type", "steady_fixed_point")).strip().lower() == "pseudo_transient"
    )
    if mode == "none":
        return np.asarray(proposed if (allow_shrink or not accumulation_allowed) else (prev | proposed), dtype=np.uint8)
    if mode == "monotonic_condensation":
        if not accumulation_allowed:
            return np.asarray(proposed, dtype=np.uint8)
        return np.asarray(prev | proposed, dtype=np.uint8)
    fill_thr = float(settings["liquid_fill_score_threshold"])
    empty_thr = float(settings["liquid_empty_score_threshold"])
    keep_prev = prev & (score >= empty_thr)
    fill_new = proposed & (score >= fill_thr)
    if accumulation_allowed:
        if allow_shrink:
            result = keep_prev | fill_new
        else:
            result = prev | fill_new
    else:
        result = keep_prev | fill_new
    return np.asarray(result, dtype=np.uint8)


def _build_throat_mask(
    case_bundle: dict[str, Any],
    pore_selected: np.ndarray,
    throat_valid: np.ndarray,
    throat_sequence: np.ndarray,
    settings: dict[str, Any],
) -> np.ndarray:
    conns = np.asarray(case_bundle["network"]["throat.conns"], dtype=int)
    pore_bool = np.asarray(pore_selected, dtype=bool)
    rule = settings["throat_blocking_rule"]
    both = pore_bool[conns[:, 0]] & pore_bool[conns[:, 1]]
    either = pore_bool[conns[:, 0]] | pore_bool[conns[:, 1]]
    if rule == "both_neighbor_pores_liquid":
        mask = both
    elif rule == "either_neighbor_pore_liquid":
        mask = either
    elif rule == "ip_throat_sequence_cutoff":
        max_selected_seq = None
        pore_seq = np.asarray(case_bundle.get("_active_pore_invasion_sequence", np.zeros(case_bundle["network"].Np)), dtype=float)
        if np.any(pore_bool):
            max_selected_seq = float(np.max(pore_seq[pore_bool]))
        mask = throat_valid & np.isfinite(throat_sequence)
        if max_selected_seq is not None:
            mask &= throat_sequence <= max_selected_seq
    else:
        pore_seq = np.asarray(case_bundle.get("_active_pore_invasion_sequence", np.zeros(case_bundle["network"].Np)), dtype=float)
        max_selected_seq = float(np.max(pore_seq[pore_bool])) if np.any(pore_bool) else None
        seq_cutoff = throat_valid.copy()
        if max_selected_seq is not None:
            seq_cutoff &= np.isfinite(throat_sequence) & (throat_sequence <= max_selected_seq)
        mask = both | seq_cutoff
    return np.asarray(mask.astype(np.uint8), dtype=np.uint8)


def place_liquid_with_condensation_nucleated_ip(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    *,
    target_liquid_volume_m3: float,
    condensation_rate_pore: np.ndarray,
    condensation_excess_mol_pore: np.ndarray,
    previous_selected_pore_mask: np.ndarray | None = None,
    previous_selected_throat_mask: np.ndarray | None = None,
    placement_model: str | None = None,
) -> dict[str, Any]:
    settings = resolve_liquid_distribution_settings(config)
    if placement_model is not None:
        settings["placement_model"] = str(placement_model).strip().lower()

    seeds, seed_mask = _resolve_seed_pores(case_bundle, condensation_rate_pore, settings)
    invasion_bundle = run_invasion(
        case_bundle,
        inlet_pores=seeds,
        seed_mode=settings["ip_seed_mode"],
        sequence_source="openpnm_invasion_percolation",
    )
    invasion = invasion_bundle["invasion"]
    network = case_bundle["network"]
    pore_volume = np.asarray(network["pore.volume"], dtype=float)
    throat_volume = np.asarray(network["throat.volume"], dtype=float)
    pore_seq = np.asarray(invasion["pore.invasion_sequence"], dtype=float)
    throat_seq = np.asarray(invasion["throat.invasion_sequence"], dtype=float)
    pore_pressure = np.asarray(invasion["pore.invasion_pressure"], dtype=float)
    pore_score, pore_accessibility, pore_valid = _compute_pore_scores(invasion, condensation_rate_pore, settings)
    throat_valid = np.isfinite(throat_seq) & (throat_seq >= 0.0)
    case_bundle = {**case_bundle, "_active_pore_invasion_sequence": pore_seq}

    if settings["placement_model"] == "openpnm_ip_cl_injection_reference":
        pore_sort_score = np.where(pore_valid, 1.0, 0.0)
    else:
        pore_sort_score = pore_score

    proposed = np.zeros(network.Np, dtype=np.uint8)
    valid_indices = np.where(pore_valid)[0]
    sort_order = sorted(
        valid_indices.tolist(),
        key=lambda idx: (
            -float(pore_sort_score[idx]),
            float(pore_seq[idx]) if np.isfinite(pore_seq[idx]) else np.inf,
            int(idx),
        ),
    )
    cumulative_volume = 0.0
    for idx in sort_order:
        if cumulative_volume >= target_liquid_volume_m3:
            break
        proposed[idx] = 1
        cumulative_volume += float(pore_volume[idx])

    pore_selected = _apply_persistence(proposed, pore_sort_score, previous_selected_pore_mask, settings)
    throat_selected = _build_throat_mask(case_bundle, pore_selected, throat_valid, throat_seq, settings)
    proposed_throat_selected = throat_selected.copy()
    throat_selected = _apply_persistence(
        throat_selected,
        np.where(throat_valid, 1.0 / (1.0 + np.maximum(throat_seq, 0.0)), 0.0),
        previous_selected_throat_mask,
        settings,
    )
    selected_volume_m3 = float(np.sum(pore_volume[pore_selected > 0]) + np.sum(throat_volume[throat_selected > 0]))
    total_void_volume_m3 = float(np.sum(pore_volume) + np.sum(throat_volume))
    selected_pressure_pa = float(np.nanmax(pore_pressure[pore_selected > 0])) if np.any(pore_selected > 0) else 0.0
    newly_selected_pores = int(
        np.count_nonzero((pore_selected > 0) & ~(np.asarray(previous_selected_pore_mask, dtype=bool) if previous_selected_pore_mask is not None else np.zeros_like(pore_selected, dtype=bool)))
    )
    newly_selected_throats = int(
        np.count_nonzero((throat_selected > 0) & ~(np.asarray(previous_selected_throat_mask, dtype=bool) if previous_selected_throat_mask is not None else np.zeros_like(throat_selected, dtype=bool)))
    )
    kept_pores = int(
        np.count_nonzero((pore_selected > 0) & (np.asarray(previous_selected_pore_mask, dtype=bool) if previous_selected_pore_mask is not None else np.zeros_like(pore_selected, dtype=bool)))
    )
    kept_throats = int(
        np.count_nonzero((throat_selected > 0) & (np.asarray(previous_selected_throat_mask, dtype=bool) if previous_selected_throat_mask is not None else np.zeros_like(throat_selected, dtype=bool)))
    )
    selected_mask = pore_selected.astype(bool)
    cond = np.asarray(condensation_rate_pore, dtype=float)
    mean_cond_selected = float(np.mean(cond[selected_mask])) if np.any(selected_mask) else 0.0
    mean_cond_all = float(np.mean(cond[pore_valid])) if np.any(pore_valid) else 0.0
    ratio = (
        float(mean_cond_selected / max(mean_cond_all, NUMERICAL_TOLERANCES.positive_denominator))
        if np.any(selected_mask)
        else 0.0
    )
    threshold = float(np.quantile(cond[pore_valid], 0.75)) if np.any(pore_valid) else np.inf
    top_mask = pore_valid & (cond >= threshold)
    frac_selected_in_top25 = float(np.mean(top_mask[selected_mask].astype(float))) if np.any(selected_mask) else 0.0
    frac_top25_selected = float(np.mean(selected_mask[top_mask].astype(float))) if np.any(top_mask) else 0.0
    corr = None
    if np.count_nonzero(selected_mask) > 1 and np.nanstd(cond) > 0.0 and np.nanstd(selected_mask.astype(float)) > 0.0:
        corr = float(np.corrcoef(selected_mask.astype(float), cond)[0, 1])
    return {
        "selected_pore_occupancy": np.asarray(pore_selected, dtype=np.uint8),
        "selected_throat_occupancy": np.asarray(throat_selected, dtype=np.uint8),
        "proposed_pore_occupancy": np.asarray(proposed, dtype=np.uint8),
        "proposed_throat_occupancy": np.asarray(proposed_throat_selected, dtype=np.uint8),
        "selected_invaded_liquid_volume_m3": selected_volume_m3,
        "available_invaded_liquid_volume_m3": float(np.sum(pore_volume[pore_valid]) + np.sum(throat_volume[throat_valid])),
        "liquid_volume_balance_error_m3": float(selected_volume_m3 - target_liquid_volume_m3),
        "selected_pressure_pa": selected_pressure_pa,
        "mean_liquid_saturation": float(
            selected_volume_m3 / max(total_void_volume_m3, NUMERICAL_TOLERANCES.positive_denominator)
        ),
        "selected_pore_count": int(np.count_nonzero(pore_selected)),
        "selected_throat_count": int(np.count_nonzero(throat_selected)),
        "newly_selected_pore_count": int(newly_selected_pores),
        "newly_selected_throat_count": int(newly_selected_throats),
        "kept_pore_count": int(kept_pores),
        "kept_throat_count": int(kept_throats),
        "mean_condensation_rate_selected": mean_cond_selected,
        "mean_condensation_rate_all": mean_cond_all,
        "selected_to_all_condensation_ratio": ratio,
        "fraction_selected_pores_in_top_25_percent_condensation": frac_top25_selected,
        "fraction_of_selected_pores_in_top25_condensation": frac_selected_in_top25,
        "fraction_of_top25_condensation_pores_selected": frac_top25_selected,
        "selected_liquid_condensation_excess_correlation": corr,
        "selected_liquid_condensation_rate_correlation": corr,
        "liquid_placement_model": settings["placement_model"],
        "capillary_pressure_model": settings["capillary_pressure_model"],
        "ip_seed_mode": settings["ip_seed_mode"],
        "ip_sequence_source": "openpnm_invasion_percolation",
        "ip_recompute_each_iteration": bool(settings["ip_recompute_each_iteration"]),
        "liquid_persistence_mode": settings["liquid_persistence_mode"],
        "phase_change_iteration_type": settings["phase_change_iteration_type"],
        "allow_monotonic_accumulation_across_iterations": bool(
            settings.get("allow_monotonic_accumulation_across_iterations", False)
        ),
        "throat_blocking_rule": settings["throat_blocking_rule"],
        "blocked_throat_transport_model": settings["blocked_throat_transport_model"],
        "gas_conductance_reduction_factor": float(settings["gas_conductance_reduction_factor"]),
        "oxygen_diffusivity_liquid_m2_per_s": float(settings["oxygen_diffusivity_liquid_m2_per_s"]),
        "oxygen_henry_dimensionless_cc": float(settings["oxygen_henry_dimensionless_cc"]),
        "ip_seed_count": int(seeds.size),
        "ip_valid_invaded_pore_count": int(np.count_nonzero(pore_valid)),
        "ip_valid_invaded_throat_count": int(np.count_nonzero(throat_valid)),
        "capillary_accessibility_pore": pore_accessibility,
        "combined_ip_score_pore": pore_sort_score,
        "ip_seed_mask": seed_mask,
        "pore_invasion_sequence": pore_seq,
        "throat_invasion_sequence": throat_seq,
        "pore_invasion_pressure": pore_pressure,
        "throat_invasion_pressure": np.asarray(invasion["throat.invasion_pressure"], dtype=float),
        "invasion_bundle": invasion_bundle,
    }
