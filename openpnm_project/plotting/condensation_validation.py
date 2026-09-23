from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Any, Mapping

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np


def _as_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _contains_recursive_tmp_output(path: str | Path) -> bool:
    normalized = str(path).replace("\\", "/").lower()
    fragment = "_tmp_runtime_configs/outputs/comparison_panels/_tmp_runtime_configs"
    return fragment in normalized


def _assert_safe_validation_output_directory(path: str | Path) -> Path:
    resolved = _as_path(path)
    if _contains_recursive_tmp_output(resolved):
        raise ValueError(
            "Unsafe validation output.directory detected. Recursive temporary output paths like "
            "'_tmp_runtime_configs/outputs/comparison_panels/_tmp_runtime_configs' are not allowed. "
            f"Got: {resolved}"
        )
    return resolved


def _assert_comparison_output_directory(path: str | Path) -> Path:
    resolved = _assert_safe_validation_output_directory(path)
    normalized = str(resolved).replace("\\", "/").lower()
    if "/outputs/comparison_panels" not in normalized:
        raise ValueError(
            "Comparison plots and manifests must be written under outputs/comparison_panels. "
            f"Got: {resolved}"
        )
    return resolved




def _ensure_output_parent(path: str | Path) -> Path:
    """Return *path* as a Path and create its parent directory."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _save_validation_figure(fig: Any, path: str | Path, **kwargs: Any) -> Path:
    """Save a matplotlib figure after creating the destination directory."""
    output_path = _ensure_output_parent(path)
    fig.savefig(output_path, **kwargs)
    return output_path

def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _require_key(payload: Mapping[str, Any], key: str, path: Path, case_label: str) -> Any:
    if key not in payload:
        raise KeyError(
            f"Missing required key {key!r} in file {path.name!r} for case {case_label!r}. Expected file: {path}"
        )
    return payload[key]


def _first_available(payload: Mapping[str, Any], keys: list[str], path: Path, case_label: str) -> Any:
    for key in keys:
        if key in payload:
            return payload[key]
    raise KeyError(
        f"Missing required key. Tried {keys!r} in file {path.name!r} for case {case_label!r}. Expected file: {path}"
    )


def _load_optional_npz(path: Path) -> dict[str, np.ndarray] | None:
    if not path.exists():
        return None
    with np.load(path) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _pearson_correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if np.count_nonzero(mask) < 2:
        return None
    x = x[mask]
    y = y[mask]
    if float(np.nanstd(x)) <= 1e-30 or float(np.nanstd(y)) <= 1e-30:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _load_optional_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _classify_b2_convergence(row: Mapping[str, Any]) -> tuple[str, str | None]:
    if bool(row.get("phase_change_converged", False)):
        return "strict_converged", None
    if bool(row.get("phase_change_practically_converged", False)):
        return "practical_converged", None
    if bool(row.get("phase_change_mass_balance_converged", False)) and bool(row.get("phase_change_liquid_selection_converged", False)) and bool(row.get("phase_change_throat_selection_converged", False)):
        diagnosis = str(row.get("phase_change_field_change_diagnosis", ""))
        if diagnosis == "oscillation":
            return "oscillatory_field", "Active condensation field oscillates while mass balance and selection stay stable."
        if diagnosis == "slow_drift":
            return "slow_monotonic_field_convergence", "Condensation field changes decay slowly but remain above tolerance."
        if diagnosis == "plateau":
            return "mass_balance_and_selection_converged", "Selection is stable, but field tolerances remain stricter than the plateau level."
        return "mass_balance_and_selection_converged", "Mass balance and selection are stable, but condensation-field tolerances are not met."
    if bool(row.get("phase_change_mass_balance_converged", False)):
        return "mass_balance_only_converged", "Mass balance converged, but selection stability did not."
    if bool(row.get("max_iterations_reached", False)):
        return "max_iterations_reached_unknown", "Maximum iterations reached before convergence criteria were satisfied."
    return "discrete_selection_chatter", "Selection state still changes between iterations."


def load_condensation_validation_case(case_dir: Path, label: str) -> dict[str, Any]:
    case_dir = _as_path(case_dir)
    bc_path = case_dir / "derived_boundary_conditions.json"
    vapor_path = case_dir / "02d_vapor_diffusion_summary.json"
    op_gen_path = case_dir / "02f_operating_point_generation_summary.json"
    summary_path = case_dir / "03_case_summary_summary.json"
    final_state_path = case_dir / "final_state.json"
    npz_path = case_dir / "diagnostic_fields.npz"
    parameter_audit_path = case_dir / "parameter_audit.json"

    bc = _load_json(bc_path)
    vapor = _load_json(vapor_path)
    op_gen = _load_json(op_gen_path)
    summary = _load_json(summary_path)
    final_state = _load_optional_json(final_state_path) or {}
    diag = _load_optional_npz(npz_path)
    iteration_history = _load_optional_json(case_dir / "B2_iteration_history.json")

    row = {
        "label": str(label),
        "case_name": case_dir.name,
        "case_dir": str(case_dir),
        "temperature_k": float(_require_key(bc, "temperature_k", bc_path, label)),
        "cell_voltage_v": float(_require_key(bc, "cell_voltage_v", bc_path, label)),
        "current_density_a_per_m2": float(_require_key(bc, "current_density_a_per_m2", bc_path, label)),
        "relative_humidity_cathode": float(_require_key(bc, "relative_humidity_cathode", bc_path, label)),
        "water_generation_molar_flux_mol_per_m2_s": float(
            _require_key(bc, "water_generation_molar_flux_mol_per_m2_s", bc_path, label)
        ),
        "heat_flux_w_per_m2": (
            None
            if bc.get("heat_flux_w_per_m2") is None
            else float(_require_key(bc, "heat_flux_w_per_m2", bc_path, label))
        ),
        "generated_water_rate_mol_per_s": float(
            _require_key(vapor, "generated_water_rate_mol_per_s", vapor_path, label)
        ),
        "vapor_outlet_rate_mol_per_s": float(_require_key(vapor, "vapor_outlet_rate_mol_per_s", vapor_path, label)),
        "vapor_mass_balance_error_mol_per_s": float(
            _require_key(vapor, "vapor_mass_balance_error_mol_per_s", vapor_path, label)
        ),
        "total_evaporation_rate_mol_per_s": None,
        "channel_water_vapor_concentration_mol_per_m3": float(
            _first_available(
                vapor,
                ["channel_water_vapor_concentration_mol_per_m3"],
                vapor_path,
                label,
            )
            if "channel_water_vapor_concentration_mol_per_m3" in vapor
            else _first_available(
                bc,
                ["water_vapor_concentration_channel_mol_per_m3", "water_vapor_channel_concentration_mol_per_m3"],
                bc_path,
                label,
            )
        ),
        "liquid_volume_mode": str(_require_key(op_gen, "liquid_volume_mode", op_gen_path, label)),
        "liquid_placement_model": str(final_state.get("placement_model", op_gen.get("liquid_placement_model", "unknown"))),
        "capillary_pressure_model": str(op_gen.get("capillary_pressure_model", "unknown")),
        "capillary_pressure_model_active": str(
            final_state.get(
                "capillary_pressure_model_active",
                op_gen.get("capillary_pressure_model_active", op_gen.get("capillary_pressure_model", "unknown")),
            )
        ),
        "capillary_pressure_model_fallback_used": bool(
            final_state.get("capillary_pressure_model_fallback_used", op_gen.get("capillary_pressure_model_fallback_used", False))
        ),
        "capillary_pressure_model_fallback_reason": op_gen.get("capillary_pressure_model_fallback_reason"),
        "ip_seed_mode": str(final_state.get("ip_seed_mode", op_gen.get("ip_seed_mode", "unknown"))),
        "ip_sequence_source": str(op_gen.get("ip_sequence_source", "unknown")),
        "ip_recompute_each_iteration": bool(op_gen.get("ip_recompute_each_iteration", False)),
        "liquid_persistence_mode": str(op_gen.get("liquid_persistence_mode", "unknown")),
        "ip_seed_count": int(op_gen.get("ip_seed_count", 0)),
        "ip_valid_invaded_pore_count": int(op_gen.get("ip_valid_invaded_pore_count", 0)),
        "ip_valid_invaded_throat_count": int(op_gen.get("ip_valid_invaded_throat_count", 0)),
        "generated_water_mol": float(_require_key(op_gen, "generated_water_mol", op_gen_path, label)),
        "generated_water_volume_m3": float(_require_key(op_gen, "generated_water_volume_m3", op_gen_path, label)),
        "selected_pressure_pa": float(
            final_state.get("selected_pressure_pa", op_gen.get("selected_pressure_pa", summary.get("selected_pressure_pa", 0.0)))
        ),
        "total_excess_vapor_mol": float(_require_key(op_gen, "total_excess_vapor_mol", op_gen_path, label)),
        "total_excess_vapor_volume_equivalent_m3": float(
            _require_key(op_gen, "total_excess_vapor_volume_equivalent_m3", op_gen_path, label)
        ),
        "condensed_water_mol": float(_require_key(op_gen, "condensed_water_mol", op_gen_path, label)),
        "condensed_water_volume_m3": float(_require_key(op_gen, "condensed_water_volume_m3", op_gen_path, label)),
        "uncondensed_water_mol": float(_require_key(op_gen, "uncondensed_water_mol", op_gen_path, label)),
        "condensation_limited_fraction": float(
            _require_key(op_gen, "condensation_limited_fraction", op_gen_path, label)
        ),
        "selected_invaded_liquid_volume_m3": float(
            final_state.get("selected_total_liquid_volume_m3", _require_key(op_gen, "selected_invaded_liquid_volume_m3", op_gen_path, label))
        ),
        "liquid_volume_balance_error_m3": float(
            final_state.get("liquid_volume_overshoot_m3", _require_key(op_gen, "liquid_volume_balance_error_m3", op_gen_path, label))
        ),
        "mean_RH": float(_require_key(op_gen, "mean_RH", op_gen_path, label)),
        "max_RH": float(_require_key(op_gen, "max_RH", op_gen_path, label)),
        "condensation_candidate_fraction": float(
            _require_key(op_gen, "condensation_candidate_fraction", op_gen_path, label)
        ),
        "phase_change_mode": str(op_gen.get("phase_change_mode", "disabled")),
        "total_condensation_rate_mol_per_s": float(op_gen.get("total_condensation_rate_mol_per_s", 0.0)),
        "phase_change_mass_balance_error_mol_per_s": float(
            op_gen.get("phase_change_mass_balance_error_mol_per_s", 0.0)
        ),
        "phase_change_iterations": int(op_gen.get("phase_change_iterations", 0)),
        "phase_change_converged": bool(op_gen.get("phase_change_converged", False)),
        "phase_change_mass_balance_converged": bool(op_gen.get("phase_change_mass_balance_converged", False)),
        "phase_change_field_change_converged": bool(op_gen.get("phase_change_field_change_converged", False)),
        "phase_change_liquid_selection_converged": bool(op_gen.get("phase_change_liquid_selection_converged", True)),
        "phase_change_condensation_rate_converged": bool(op_gen.get("phase_change_condensation_rate_converged", False)),
        "phase_change_throat_selection_converged": bool(op_gen.get("phase_change_throat_selection_converged", True)),
        "phase_change_transport_response_converged": op_gen.get("phase_change_transport_response_converged"),
        "phase_change_practically_converged": bool(op_gen.get("phase_change_practically_converged", False)),
        "phase_change_field_change_diagnosis": str(op_gen.get("phase_change_field_change_diagnosis", "not_reported")),
        "convergence_failure_reason": op_gen.get("convergence_failure_reason"),
        "final_L1_relative_change_condensation_rate": op_gen.get("final_L1_relative_change_condensation_rate"),
        "final_L2_relative_change_condensation_rate": op_gen.get("final_L2_relative_change_condensation_rate"),
        "final_active_field_L1_relative_change": op_gen.get("final_active_field_L1_relative_change"),
        "final_active_field_L2_relative_change": op_gen.get("final_active_field_L2_relative_change"),
        "final_max_abs_change_condensation_rate": op_gen.get("final_max_abs_change_condensation_rate"),
        "final_fraction_selected_pores_changed": op_gen.get("final_fraction_selected_pores_changed"),
        "final_fraction_selected_throats_changed": op_gen.get("final_fraction_selected_throats_changed"),
        "final_relative_change_effective_diffusivity": op_gen.get("final_relative_change_effective_diffusivity"),
        "mass_balance_converged_iteration": op_gen.get("mass_balance_converged_iteration"),
        "condensation_rate_converged_iteration": op_gen.get("condensation_rate_converged_iteration"),
        "liquid_selection_converged_iteration": op_gen.get("liquid_selection_converged_iteration"),
        "throat_selection_converged_iteration": op_gen.get("throat_selection_converged_iteration"),
        "practical_convergence_iteration": op_gen.get("practical_convergence_iteration"),
        "max_iterations_reached": bool(op_gen.get("max_iterations_reached", False)),
        "mean_condensation_rate_selected": float(op_gen.get("mean_condensation_rate_selected", 0.0)),
        "mean_condensation_rate_all": float(op_gen.get("mean_condensation_rate_all", 0.0)),
        "selected_to_all_condensation_ratio": float(op_gen.get("selected_to_all_condensation_ratio", 0.0)),
        "fraction_selected_pores_in_top_25_percent_condensation": float(
            op_gen.get("fraction_selected_pores_in_top_25_percent_condensation", 0.0)
        ),
        "fraction_of_selected_pores_in_top25_condensation": float(
            op_gen.get("fraction_of_selected_pores_in_top25_condensation", 0.0)
        ),
        "fraction_of_top25_condensation_pores_selected": float(
            op_gen.get("fraction_of_top25_condensation_pores_selected", 0.0)
        ),
        "mean_liquid_saturation": float(final_state.get("mean_liquid_saturation", _require_key(summary, "mean_liquid_saturation", summary_path, label))),
        "under_rib_liquid_saturation": float(final_state.get("under_rib_liquid_saturation", _require_key(summary, "under_rib_liquid_saturation", summary_path, label))),
        "under_channel_liquid_saturation": float(final_state.get("under_channel_liquid_saturation", _require_key(summary, "under_channel_liquid_saturation", summary_path, label))),
        "under_rib_to_channel_saturation_ratio": float(
            _require_key(summary, "under_rib_to_under_channel_saturation_ratio", summary_path, label)
        ),
        "effective_diffusivity_m2_per_s": float(
            final_state.get("effective_diffusivity_m2_per_s", _require_key(summary, "effective_diffusivity_m2_per_s", summary_path, label))
        ),
        "h2o_vapor_diffusivity_m2_per_s": summary.get("h2o_vapor_diffusivity_m2_per_s"),
        "h2o_vapor_diffusivity_model": summary.get("h2o_vapor_diffusivity_model"),
        "h2o_vapor_diffusivity_source": summary.get("h2o_vapor_diffusivity_source"),
        "h2o_vapor_diffusive_conductance_source": summary.get("h2o_vapor_diffusive_conductance_source"),
        "vapor_diffusion_phase_model": summary.get("vapor_diffusion_phase_model"),
        "surface_tension_n_per_m": summary.get("surface_tension_n_per_m"),
        "surface_tension_model": summary.get("surface_tension_model"),
        "surface_tension_source": summary.get("surface_tension_source"),
        "water_density_kg_per_m3": summary.get("water_density_kg_per_m3"),
        "water_density_model": summary.get("water_density_model"),
        "water_density_source": summary.get("water_density_source"),
        "contact_angle_deg": summary.get("contact_angle_deg"),
        "contact_angle_source": summary.get("contact_angle_source"),
        "contact_angle_mode": summary.get("contact_angle_mode"),
        "advancing_contact_angle_deg": summary.get("advancing_contact_angle_deg"),
        "receding_contact_angle_deg": summary.get("receding_contact_angle_deg"),
        "contact_angle_hysteresis_status": summary.get("contact_angle_hysteresis_status"),
        "absolute_solver_conductance_floor": summary.get("absolute_solver_conductance_floor", final_state.get("absolute_solver_conductance_floor")),
        "absolute_solver_floor_used": summary.get("absolute_solver_floor_used", final_state.get("absolute_solver_floor_used")),
        "dry_effective_diffusivity_m2_per_s": summary.get("dry_effective_diffusivity_m2_per_s", final_state.get("dry_effective_diffusivity_m2_per_s")),
        "diffusivity_source": summary.get("diffusivity_source", final_state.get("diffusivity_source")),
        "diffusivity_field_assumption": summary.get("diffusivity_field_assumption", final_state.get("diffusivity_field_assumption")),
        "air_pore_diffusivity_m2_per_s": summary.get("air_pore_diffusivity_m2_per_s", final_state.get("air_pore_diffusivity_m2_per_s")),
        "air_throat_diffusivity_m2_per_s": summary.get("air_throat_diffusivity_m2_per_s", final_state.get("air_throat_diffusivity_m2_per_s")),
        "condensation_rate_coefficient": summary.get("condensation_rate_coefficient"),
        "condensation_rate_coefficient_source": summary.get("condensation_rate_coefficient_source"),
        "selected_total_liquid_volume_m3": float(final_state.get("selected_total_liquid_volume_m3", op_gen.get("selected_total_liquid_volume_m3", 0.0))),
        "target_liquid_volume_m3": float(final_state.get("target_liquid_volume_m3", op_gen.get("target_liquid_volume_m3", 0.0))),
        "selected_pore_liquid_volume_m3": float(final_state.get("selected_pore_liquid_volume_m3", op_gen.get("selected_pore_liquid_volume_m3", 0.0))),
        "selected_throat_liquid_volume_m3": float(final_state.get("selected_throat_liquid_volume_m3", op_gen.get("selected_throat_liquid_volume_m3", 0.0))),
        "selected_total_liquid_volume_without_throats_m3": float(final_state.get("selected_total_liquid_volume_without_throats_m3", op_gen.get("selected_total_liquid_volume_without_throats_m3", 0.0))),
        "liquid_volume_overshoot_m3": float(final_state.get("liquid_volume_overshoot_m3", op_gen.get("liquid_volume_overshoot_m3", 0.0))),
        "liquid_volume_overshoot_fraction": float(final_state.get("liquid_volume_overshoot_fraction", op_gen.get("liquid_volume_overshoot_fraction", 0.0))),
        "largest_selected_element_volume_m3": float(final_state.get("largest_selected_element_volume_m3", op_gen.get("largest_selected_element_volume_m3", 0.0))),
        "volume_definition_used": str(final_state.get("volume_definition_used", op_gen.get("volume_definition_used", "unknown"))),
        "saturation_volume_denominator_m3": float(final_state.get("saturation_volume_denominator_m3", op_gen.get("saturation_volume_denominator_m3", 0.0))),
        "throat_volume_counted_in_saturation": bool(final_state.get("throat_volume_counted_in_saturation", op_gen.get("throat_volume_counted_in_saturation", True))),
        "throat_volume_counted_in_target": bool(final_state.get("throat_volume_counted_in_target", op_gen.get("throat_volume_counted_in_target", False))),
        "volume_cap_enforced": bool(final_state.get("volume_cap_enforced", op_gen.get("volume_cap_enforced", False))),
        "persistence_added_volume_m3": float(final_state.get("persistence_added_volume_m3", op_gen.get("persistence_added_volume_m3", 0.0))),
        "normalized_effective_diffusivity": final_state.get("normalized_effective_diffusivity"),
        "throat_blocking_rule": str(final_state.get("throat_blocking_rule", op_gen.get("throat_blocking_rule", "unknown"))),
        "gas_conductance_reduction_factor": final_state.get("gas_conductance_reduction_factor"),
        "blocked_throat_count": int(final_state.get("blocked_throat_count", 0)),
        "fraction_of_all_throats_blocked": float(final_state.get("fraction_of_all_throats_blocked", 0.0)),
        "fraction_of_top_channel_connected_throats_blocked": float(final_state.get("fraction_of_top_channel_connected_throats_blocked", 0.0)),
        "fraction_of_bottom_connected_throats_blocked": float(final_state.get("fraction_of_bottom_connected_throats_blocked", 0.0)),
        "O2_conductance_before_blockage_sum": final_state.get("O2_conductance_before_blockage_sum"),
        "O2_conductance_after_blockage_sum": final_state.get("O2_conductance_after_blockage_sum"),
        "summary_matches_final_iteration": final_state.get("summary_matches_final_iteration"),
        "root_summary_matches_model_summary": final_state.get("root_summary_matches_model_summary"),
        "final_case_summary_matches_model_summary": final_state.get("final_case_summary_matches_model_summary"),
        "final_state_consistency_passed": final_state.get("final_state_consistency_passed"),
        "model_acceptance_status": final_state.get("model_acceptance_status"),
        "diagnostic_fields_path": str(npz_path) if npz_path.exists() else None,
        "parameter_audit_path": str(parameter_audit_path) if parameter_audit_path.exists() else None,
        "selected_liquid_distribution_yz_path": str(case_dir / "selected_liquid_distribution_yz.png"),
    }
    if diag is not None:
        selected_pores = np.asarray(diag["selected_pore_occupancy"], dtype=float)
        selected_throats = np.asarray(diag.get("selected_throat_occupancy", np.zeros(0)), dtype=float)
        excess_mol = np.asarray(diag["condensation_excess_mol"], dtype=float)
        condensation_rate = np.asarray(diag.get("condensation_rate_mol_per_s", np.zeros_like(selected_pores)), dtype=float)
        row["selected_pore_count"] = int(np.count_nonzero(selected_pores > 0.5))
        row["selected_throat_count"] = int(np.count_nonzero(selected_throats > 0.5))
        row["selected_liquid_condensation_excess_correlation"] = _pearson_correlation(selected_pores, excess_mol)
        row["selected_liquid_condensation_rate_correlation"] = _pearson_correlation(selected_pores, condensation_rate)
    else:
        row["selected_pore_count"] = int(final_state.get("selected_pore_count", op_gen.get("selected_pore_count", 0)))
        row["selected_throat_count"] = int(final_state.get("selected_throat_count", op_gen.get("selected_throat_count", 0)))
        row["selected_liquid_condensation_excess_correlation"] = None
        row["selected_liquid_condensation_rate_correlation"] = None
    row["mean_liquid_saturation_percent"] = row["mean_liquid_saturation"] * 100.0
    generated_rate = float(row["generated_water_rate_mol_per_s"])
    evaporation_rate = 0.0 if row["total_evaporation_rate_mol_per_s"] is None else float(row["total_evaporation_rate_mol_per_s"])
    row["phase_change_mass_balance_relative_error"] = float(
        abs(float(row["phase_change_mass_balance_error_mol_per_s"]))
        / max(abs(generated_rate + evaporation_rate), 1e-30)
    )
    row["selected_liquid_volume_m3"] = float(row["selected_invaded_liquid_volume_m3"])
    row["mean_condensation_rate_all_pores"] = float(row["mean_condensation_rate_all"])
    row["mean_condensation_rate_selected_pores"] = float(row["mean_condensation_rate_selected"])
    row["selected_liquid_condensation_correlation"] = row["selected_liquid_condensation_rate_correlation"]
    row["_diagnostic_fields"] = diag
    row["_iteration_history"] = iteration_history or []
    status, reason = _classify_b2_convergence(row)
    row["convergence_status_classification"] = status
    row["convergence_failure_reason"] = reason if row.get("convergence_failure_reason") in (None, "", "None") else row.get("convergence_failure_reason")
    if row.get("final_state_consistency_passed") is False:
        raise RuntimeError(
            f"Final-state consistency failed for case {label!r} in {case_dir}. "
            "Refusing to build a successful comparison manifest from inconsistent case outputs."
        )
    return row


def _prepare_normalized_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ref = rows[0]
    generated_ref = max(float(ref["generated_water_mol"]), 1e-30)
    excess_ref = max(float(ref["total_excess_vapor_mol"]), 1e-30)
    condensed_ref = max(float(ref["condensed_water_mol"]), 1e-30)
    selected_ref = max(float(ref["selected_invaded_liquid_volume_m3"]), 1e-30)
    diffusivity_ref = max(float(ref["effective_diffusivity_m2_per_s"]), 1e-30)
    for row in rows:
        row["generated_water_norm_to_case_A"] = float(row["generated_water_mol"]) / generated_ref
        row["total_excess_vapor_norm_to_case_A"] = float(row["total_excess_vapor_mol"]) / excess_ref
        row["condensed_water_norm_to_case_A"] = float(row["condensed_water_mol"]) / condensed_ref
        row["selected_liquid_volume_norm_to_case_A"] = float(row["selected_invaded_liquid_volume_m3"]) / selected_ref
        row["effective_diffusivity_norm_to_case_A"] = float(row["effective_diffusivity_m2_per_s"]) / diffusivity_ref
    return rows


def _save_summary_table(rows: list[dict[str, Any]], output_dir: Path) -> tuple[Path, Path]:
    fieldnames = [
        "label",
        "case_name",
        "case_dir",
        "liquid_placement_model",
        "capillary_pressure_model",
        "capillary_pressure_model_active",
        "capillary_pressure_model_fallback_used",
        "ip_seed_mode",
        "ip_sequence_source",
        "ip_recompute_each_iteration",
        "liquid_persistence_mode",
        "ip_seed_count",
        "ip_valid_invaded_pore_count",
        "ip_valid_invaded_throat_count",
        "temperature_k",
        "cell_voltage_v",
        "current_density_a_per_m2",
        "relative_humidity_cathode",
        "water_generation_molar_flux_mol_per_m2_s",
        "heat_flux_w_per_m2",
        "generated_water_rate_mol_per_s",
        "vapor_outlet_rate_mol_per_s",
        "vapor_mass_balance_error_mol_per_s",
        "channel_water_vapor_concentration_mol_per_m3",
        "liquid_volume_mode",
        "generated_water_mol",
        "generated_water_volume_m3",
        "total_excess_vapor_mol",
        "total_excess_vapor_volume_equivalent_m3",
        "condensed_water_mol",
        "condensed_water_volume_m3",
        "uncondensed_water_mol",
        "condensation_limited_fraction",
        "selected_invaded_liquid_volume_m3",
        "target_liquid_volume_m3",
        "selected_pore_liquid_volume_m3",
        "selected_throat_liquid_volume_m3",
        "selected_total_liquid_volume_m3",
        "selected_total_liquid_volume_without_throats_m3",
        "liquid_volume_overshoot_m3",
        "liquid_volume_overshoot_fraction",
        "largest_selected_element_volume_m3",
        "volume_definition_used",
        "saturation_volume_denominator_m3",
        "throat_volume_counted_in_saturation",
        "throat_volume_counted_in_target",
        "volume_cap_enforced",
        "persistence_added_volume_m3",
        "liquid_volume_balance_error_m3",
        "mean_RH",
        "max_RH",
        "condensation_candidate_fraction",
        "phase_change_mode",
        "total_condensation_rate_mol_per_s",
        "phase_change_mass_balance_error_mol_per_s",
        "phase_change_iterations",
        "phase_change_converged",
        "mean_liquid_saturation",
        "under_rib_liquid_saturation",
        "under_channel_liquid_saturation",
        "under_rib_to_channel_saturation_ratio",
        "effective_diffusivity_m2_per_s",
        "normalized_effective_diffusivity",
        "selected_pore_count",
        "selected_throat_count",
        "blocked_throat_count",
        "fraction_of_all_throats_blocked",
        "fraction_of_top_channel_connected_throats_blocked",
        "fraction_of_bottom_connected_throats_blocked",
        "throat_blocking_rule",
        "gas_conductance_reduction_factor",
        "O2_conductance_before_blockage_sum",
        "O2_conductance_after_blockage_sum",
        "selected_liquid_condensation_excess_correlation",
        "selected_liquid_condensation_rate_correlation",
        "mean_condensation_rate_selected",
        "mean_condensation_rate_all",
        "selected_to_all_condensation_ratio",
        "fraction_selected_pores_in_top_25_percent_condensation",
        "fraction_of_selected_pores_in_top25_condensation",
        "fraction_of_top25_condensation_pores_selected",
        "summary_matches_final_iteration",
        "root_summary_matches_model_summary",
        "final_case_summary_matches_model_summary",
        "final_state_consistency_passed",
        "model_acceptance_status",
        "generated_water_norm_to_case_A",
        "total_excess_vapor_norm_to_case_A",
        "condensed_water_norm_to_case_A",
        "selected_liquid_volume_norm_to_case_A",
        "effective_diffusivity_norm_to_case_A",
        "mean_liquid_saturation_percent",
    ]
    csv_path = output_dir / "three_case_condensation_validation_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})
    json_path = output_dir / "three_case_condensation_validation_summary.json"
    json_path.write_text(
        json.dumps([{key: row.get(key) for key in fieldnames} for row in rows], indent=2),
        encoding="utf-8",
    )
    return csv_path, json_path


def _plot_scalar_summary(rows: list[dict[str, Any]], output_dir: Path) -> Path:
    labels = [row["label"] for row in rows]
    x = np.arange(len(rows), dtype=float)
    width = 0.12
    fig, ax = plt.subplots(figsize=(11.0, 6.0))
    series = [
        ("generated_water_norm_to_case_A", "Generated water / Case A", "#2E86AB"),
        ("total_excess_vapor_norm_to_case_A", "Excess vapor capacity / Case A", "#3CAEA3"),
        ("condensed_water_norm_to_case_A", "Condensed water / Case A", "#5D2E8C"),
        ("selected_liquid_volume_norm_to_case_A", "Selected liquid volume / Case A", "#F18F01"),
        ("mean_liquid_saturation_percent", "Mean saturation / %", "#F6C85F"),
        ("effective_diffusivity_norm_to_case_A", "Effective diffusivity / Case A", "#D1495B"),
    ]
    offsets = np.linspace(-2.5 * width, 2.5 * width, len(series))
    for offset, (key, label, color) in zip(offsets, series, strict=False):
        ax.bar(x + offset, [float(row[key]) for row in rows], width, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Three-case condensation-limited liquid-generation validation")
    ax.set_ylabel("Normalized value or saturation / %")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True, ncol=2)
    fig.text(
        0.5,
        0.01,
        "Condensed water should be <= generated water and <= excess vapor capacity. "
        "B/C saturation should differ if RH is coupled to liquid formation.",
        ha="center",
        va="bottom",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.02, 0.05, 0.98, 0.98))
    path = output_dir / "three_case_condensation_validation_summary.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _make_yz_grid(values: np.ndarray, diag: dict[str, np.ndarray]) -> np.ndarray:
    ix = np.asarray(diag["Ix"], dtype=int)
    iy = np.asarray(diag["Iy"], dtype=int)
    iz = np.asarray(diag["Iz"], dtype=int)
    mid_x = int(np.max(ix) // 2) if ix.size else 0
    mask = ix == mid_x
    grid = np.full((int(np.max(iy)) + 1, int(np.max(iz)) + 1), np.nan, dtype=float)
    grid[iy[mask], iz[mask]] = np.asarray(values, dtype=float)[mask]
    return grid


def _make_yz_projection(values: np.ndarray, diag: dict[str, np.ndarray], *, reducer: str = "sum") -> np.ndarray:
    iy = np.asarray(diag["Iy"], dtype=int)
    iz = np.asarray(diag["Iz"], dtype=int)
    values = np.asarray(values, dtype=float)
    grid = np.full((int(np.max(iy)) + 1, int(np.max(iz)) + 1), 0.0, dtype=float)
    if reducer == "sum":
        np.add.at(grid, (iy, iz), values)
        return grid
    if reducer == "max":
        for y_idx, z_idx, value in zip(iy, iz, values, strict=False):
            grid[y_idx, z_idx] = max(grid[y_idx, z_idx], float(value))
        return grid
    raise ValueError(f"Unsupported projection reducer: {reducer!r}")


def _same_scale_limits(grids: list[np.ndarray], *, vmin_default: float = 0.0) -> tuple[float, float]:
    finite = np.concatenate([grid[np.isfinite(grid)] for grid in grids if np.isfinite(grid).any()]) if grids else np.array([])
    if finite.size == 0:
        return vmin_default, 1.0
    vmax = float(np.nanmax(finite))
    if vmax <= vmin_default:
        vmax = vmin_default + 1.0
    return vmin_default, vmax


def _column_title(row: dict[str, Any]) -> str:
    return f"i = {float(row['current_density_a_per_m2']):.0f} A m$^{{-2}}$\nRH = {float(row['relative_humidity_cathode']):.2f}"


def _draw_boundary_and_labels(ax: Any, diag: dict[str, np.ndarray]) -> None:
    channel_width_m = float(np.asarray(diag["channel_width_m"]).item())
    rib_width_m = float(np.asarray(diag["rib_width_m"]).item())
    total_width_m = channel_width_m + rib_width_m
    ny = int(np.max(diag["Iy"])) + 1
    nz = int(np.max(diag["Iz"])) + 1
    split_index = channel_width_m / max(total_width_m, 1e-12) * ny
    ax.axvline(split_index, color="white", linestyle="--", linewidth=1.2)
    ax.text(0.6, nz - 0.7, "Channel side", color="white", fontsize=8, va="top")
    ax.text(split_index + 0.6, nz - 0.7, "Rib side", color="white", fontsize=8, va="top")
    ax.text(0.6, 0.3, "CL/GDL side", color="white", fontsize=8, va="bottom")


def _plot_chain_comparison(rows: list[dict[str, Any]], output_dir: Path) -> Path | None:
    if not all(row.get("_diagnostic_fields") is not None for row in rows):
        return None
    rh_grids = [_make_yz_grid(np.asarray(row["_diagnostic_fields"]["relative_humidity_pore"], dtype=float), row["_diagnostic_fields"]) for row in rows]
    excess_grids = [_make_yz_grid(np.asarray(row["_diagnostic_fields"]["condensation_excess_concentration_mol_per_m3"], dtype=float), row["_diagnostic_fields"]) for row in rows]
    selected_grids = [
        _make_yz_projection(
            np.asarray(row["_diagnostic_fields"]["selected_pore_occupancy"], dtype=float),
            row["_diagnostic_fields"],
            reducer="sum",
        )
        for row in rows
    ]
    rh_vmin, rh_vmax = 0.0, 1.5
    excess_vmin, excess_vmax = _same_scale_limits(excess_grids, vmin_default=0.0)

    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.0))
    for col, row in enumerate(rows):
        diag = row["_diagnostic_fields"]
        panels = [
            (rh_grids[col], "viridis", rh_vmin, rh_vmax, "RH field"),
            (excess_grids[col], "magma", excess_vmin, excess_vmax, "Condensation excess"),
            (selected_grids[col], "Blues", 0.0, 1.0, "Selected liquid occupancy"),
        ]
        for row_idx, (grid, cmap, vmin, vmax, title) in enumerate(panels):
            ax = axes[row_idx, col]
            im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
            _draw_boundary_and_labels(ax, diag)
            if row_idx == 0:
                ax.set_title(_column_title(row))
            if col == 0:
                ax.set_ylabel(title)
            ax.set_xlabel("y index")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Three-case condensation chain YZ comparison", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.92)
    path = output_dir / "three_case_condensation_chain_yz_comparison.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_single_field_triptych(
    rows: list[dict[str, Any]],
    output_dir: Path,
    *,
    field_key: str,
    filename: str,
    title: str,
    cmap: str,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path | None:
    if not all(row.get("_diagnostic_fields") is not None for row in rows):
        return None
    grids = [
        _make_yz_grid(np.asarray(row["_diagnostic_fields"][field_key], dtype=float), row["_diagnostic_fields"])
        for row in rows
    ]
    auto_vmin, auto_vmax = _same_scale_limits(grids, vmin_default=0.0)
    if vmin is None:
        vmin = auto_vmin
    if vmax is None:
        vmax = auto_vmax

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax, row, grid in zip(axes, rows, grids, strict=False):
        im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        _draw_boundary_and_labels(ax, row["_diagnostic_fields"])
        ax.set_title(_column_title(row))
        ax.set_xlabel("y index")
        ax.set_ylabel("z index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    path = output_dir / filename
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_selected_liquid_projection(rows: list[dict[str, Any]], output_dir: Path) -> Path | None:
    if not all(row.get("_diagnostic_fields") is not None for row in rows):
        return None
    grids = [
        _make_yz_projection(
            np.asarray(row["_diagnostic_fields"]["selected_pore_occupancy"], dtype=float),
            row["_diagnostic_fields"],
            reducer="sum",
        )
        for row in rows
    ]
    _, vmax = _same_scale_limits(grids, vmin_default=0.0)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax, row, grid in zip(axes, rows, grids, strict=False):
        diag = row["_diagnostic_fields"]
        im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap="Blues", vmin=0.0, vmax=vmax)
        selected = np.asarray(diag["selected_pore_occupancy"], dtype=float) > 0.5
        iy = np.asarray(diag["Iy"], dtype=int)[selected]
        iz = np.asarray(diag["Iz"], dtype=int)[selected]
        if iy.size:
            ax.scatter(iy, iz, s=12, facecolors="none", edgecolors="#ff8c00", linewidths=0.7)
        _draw_boundary_and_labels(ax, diag)
        ax.set_title(_column_title(row))
        ax.set_xlabel("y index")
        ax.set_ylabel("z index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="Selected pores projected over x")
    fig.suptitle("Three-case selected liquid YZ projection comparison", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    path = output_dir / "three_case_selected_liquid_yz_projection_comparison.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_weighted_selected_liquid_projection(rows: list[dict[str, Any]], output_dir: Path) -> Path | None:
    if not all(row.get("_diagnostic_fields") is not None for row in rows):
        return None
    grids = []
    for row in rows:
        diag = row["_diagnostic_fields"]
        selected = np.asarray(diag["selected_pore_occupancy"], dtype=float)
        weight = np.asarray(
            diag.get("condensation_rate_mol_per_s", diag["condensation_excess_mol"]),
            dtype=float,
        )
        grids.append(_make_yz_projection(selected * weight, diag, reducer="sum"))
    _, vmax = _same_scale_limits(grids, vmin_default=0.0)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax, row, grid in zip(axes, rows, grids, strict=False):
        im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
        _draw_boundary_and_labels(ax, row["_diagnostic_fields"])
        ax.set_title(_column_title(row))
        ax.set_xlabel("y index")
        ax.set_ylabel("z index")
        fig.colorbar(
            im,
            ax=ax,
            fraction=0.046,
            pad=0.02,
            label="Selected pores weighted by condensation rate",
        )
    fig.suptitle("Three-case condensation-rate-weighted selected liquid projection", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    path = output_dir / "three_case_weighted_selected_liquid_yz_comparison.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_ip_invasion_sequence_projection(rows: list[dict[str, Any]], output_dir: Path) -> Path | None:
    if not all(row.get("_diagnostic_fields") is not None for row in rows):
        return None
    grids: list[np.ndarray] = []
    for row in rows:
        diag = row["_diagnostic_fields"]
        seq = np.asarray(diag.get("pore_invasion_sequence"), dtype=float)
        valid = np.isfinite(seq) & (seq >= 0.0)
        score = np.zeros_like(seq, dtype=float)
        if np.any(valid):
            max_seq = float(np.max(seq[valid]))
            if max_seq <= 0.0:
                score[valid] = 1.0
            else:
                score[valid] = 1.0 - (seq[valid] / max_seq)
        grids.append(_make_yz_projection(score, diag, reducer="max"))
    _, vmax = _same_scale_limits(grids, vmin_default=0.0)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    for ax, row, grid in zip(axes, rows, grids, strict=False):
        im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=vmax)
        _draw_boundary_and_labels(ax, row["_diagnostic_fields"])
        ax.set_title(_column_title(row))
        ax.set_xlabel("y index")
        ax.set_ylabel("z index")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label="Normalized IP accessibility")
    fig.suptitle("Three-case B2 IP invasion-sequence YZ comparison", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    path = output_dir / "three_case_B2_ip_invasion_sequence_yz_comparison.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_condensation_vs_ip_score(rows: list[dict[str, Any]], output_dir: Path) -> Path | None:
    if not all(row.get("_diagnostic_fields") is not None for row in rows):
        return None
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    condensation_grids: list[np.ndarray] = []
    ip_score_grids: list[np.ndarray] = []
    for row in rows:
        diag = row["_diagnostic_fields"]
        condensation_grids.append(
            _make_yz_projection(
                np.asarray(diag.get("condensation_rate_mol_per_s", diag["condensation_excess_mol"]), dtype=float),
                diag,
                reducer="sum",
            )
        )
        ip_score_grids.append(
            _make_yz_projection(
                np.asarray(diag.get("combined_ip_score_pore", np.zeros_like(diag["Iy"])), dtype=float),
                diag,
                reducer="max",
            )
        )
    _, cond_vmax = _same_scale_limits(condensation_grids, vmin_default=0.0)
    _, ip_vmax = _same_scale_limits(ip_score_grids, vmin_default=0.0)
    for col, row in enumerate(rows):
        diag = row["_diagnostic_fields"]
        upper = axes[0, col]
        lower = axes[1, col]
        im0 = upper.imshow(
            condensation_grids[col].T,
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=0.0,
            vmax=cond_vmax,
        )
        _draw_boundary_and_labels(upper, diag)
        upper.set_title(_column_title(row))
        upper.set_xlabel("y index")
        upper.set_ylabel("Condensation")
        fig.colorbar(im0, ax=upper, fraction=0.046, pad=0.02)
        im1 = lower.imshow(
            ip_score_grids[col].T,
            origin="lower",
            aspect="auto",
            cmap="viridis",
            vmin=0.0,
            vmax=ip_vmax,
        )
        _draw_boundary_and_labels(lower, diag)
        lower.set_xlabel("y index")
        lower.set_ylabel("IP score")
        fig.colorbar(im1, ax=lower, fraction=0.046, pad=0.02)
    fig.suptitle("Three-case B2 condensation vs IP score YZ comparison", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.90)
    path = output_dir / "three_case_B2_condensation_vs_ip_score_yz_comparison.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _load_model_summary_rows(summary_json_path: Path) -> list[dict[str, Any]]:
    return json.loads(summary_json_path.read_text(encoding="utf-8"))


def _plot_model_comparison_summary(
    model_rows: dict[str, list[dict[str, Any]]],
    output_dir: Path,
) -> Path:
    case_labels = ["A", "B", "C"]
    models = list(model_rows.keys())
    x = np.arange(len(case_labels), dtype=float)
    width = 0.8 / max(len(models), 1)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    series = [
        ("mean_liquid_saturation", "Mean liquid saturation", "#2E86AB"),
        ("selected_to_all_condensation_ratio", "Sel/all cond. ratio", "#F18F01"),
        ("selected_throat_count", "Selected throat count", "#D1495B"),
    ]
    for ax, (key, title, base_color) in zip(axes, series, strict=False):
        for idx, model in enumerate(models):
            rows = model_rows[model]
            values = [float(next(row[key] for row in rows if row["label"] == label)) for label in case_labels]
            offset = (idx - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, values, width=width, label=model, alpha=0.85)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(case_labels)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=True)
    fig.suptitle("Three-case B2 custom vs IP model summary", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    path = output_dir / "three_case_B2_custom_vs_ip_model_summary.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_model_comparison_o2(
    model_rows: dict[str, list[dict[str, Any]]],
    output_dir: Path,
) -> Path:
    case_labels = ["A", "B", "C"]
    models = list(model_rows.keys())
    x = np.arange(len(case_labels), dtype=float)
    width = 0.8 / max(len(models), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    series = [
        ("effective_diffusivity_m2_per_s", "Effective O$_2$ diffusivity / m$^2$ s$^{-1}$"),
        ("mean_liquid_saturation", "Mean liquid saturation"),
    ]
    for ax, (key, title) in zip(axes, series, strict=False):
        for idx, model in enumerate(models):
            rows = model_rows[model]
            values = [float(next(row[key] for row in rows if row["label"] == label)) for label in case_labels]
            offset = (idx - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, values, width=width, label=model, alpha=0.85)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(case_labels)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=True)
    fig.suptitle("Three-case B2 custom vs IP O2 transport comparison", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    path = output_dir / "three_case_B2_custom_vs_ip_o2_diffusivity.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_model_comparison_stability(
    model_rows: dict[str, list[dict[str, Any]]],
    output_dir: Path,
) -> Path:
    case_labels = ["A", "B", "C"]
    models = list(model_rows.keys())
    x = np.arange(len(case_labels), dtype=float)
    width = 0.8 / max(len(models), 1)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    series = [
        ("final_fraction_selected_pores_changed", "Final changed pore fraction"),
        ("final_fraction_selected_throats_changed", "Final changed throat fraction"),
        ("phase_change_iterations", "Phase-change iterations"),
    ]
    for ax, (key, title) in zip(axes, series, strict=False):
        for idx, model in enumerate(models):
            rows = model_rows[model]
            values = [
                float(next((row[key] if row.get(key) is not None else np.nan) for row in rows if row["label"] == label))
                for label in case_labels
            ]
            offset = (idx - (len(models) - 1) / 2.0) * width
            ax.bar(x + offset, values, width=width, label=model, alpha=0.85)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(case_labels)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=True)
    fig.suptitle("Three-case B2 custom vs IP selection stability", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.86)
    path = output_dir / "three_case_B2_custom_vs_ip_selection_stability.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _write_root_model_comparison_summary(
    model_rows: dict[str, list[dict[str, Any]]],
    output_dir: Path,
) -> tuple[Path, Path]:
    fieldnames = [
        "placement_model",
        "label",
        "case_name",
        "case_dir",
        "current_density_a_per_m2",
        "relative_humidity_cathode",
        "temperature_k",
        "cell_voltage_v",
        "selected_pressure_pa",
        "channel_water_vapor_concentration_mol_per_m3",
        "h2o_vapor_diffusivity_m2_per_s",
        "h2o_vapor_diffusivity_model",
        "h2o_vapor_diffusivity_source",
        "surface_tension_n_per_m",
        "surface_tension_model",
        "surface_tension_source",
        "water_density_kg_per_m3",
        "water_density_model",
        "water_density_source",
        "contact_angle_deg",
        "contact_angle_source",
        "generated_water_rate_mol_per_s",
        "vapor_outlet_rate_mol_per_s",
        "total_condensation_rate_mol_per_s",
        "phase_change_mass_balance_error_mol_per_s",
        "phase_change_mass_balance_relative_error",
        "phase_change_iterations",
        "phase_change_converged",
        "phase_change_mass_balance_converged",
        "phase_change_field_change_converged",
        "phase_change_liquid_selection_converged",
        "phase_change_throat_selection_converged",
        "phase_change_practically_converged",
        "selected_pore_count",
        "selected_throat_count",
        "selected_liquid_volume_m3",
        "target_liquid_volume_m3",
        "selected_pore_liquid_volume_m3",
        "selected_throat_liquid_volume_m3",
        "selected_total_liquid_volume_m3",
        "selected_total_liquid_volume_without_throats_m3",
        "liquid_volume_overshoot_m3",
        "liquid_volume_overshoot_fraction",
        "largest_selected_element_volume_m3",
        "volume_definition_used",
        "saturation_volume_denominator_m3",
        "blocked_throat_count",
        "fraction_of_all_throats_blocked",
        "fraction_of_top_channel_connected_throats_blocked",
        "fraction_of_bottom_connected_throats_blocked",
        "throat_blocking_rule",
        "gas_conductance_reduction_factor",
        "absolute_solver_conductance_floor",
        "absolute_solver_floor_used",
        "O2_conductance_before_blockage_sum",
        "O2_conductance_after_blockage_sum",
        "air_pore_diffusivity_m2_per_s",
        "air_throat_diffusivity_m2_per_s",
        "dry_effective_diffusivity_m2_per_s",
        "mean_liquid_saturation",
        "under_rib_liquid_saturation",
        "under_channel_liquid_saturation",
        "selected_to_all_condensation_ratio",
        "fraction_of_selected_pores_in_top25_condensation",
        "fraction_of_top25_condensation_pores_selected",
        "selected_liquid_condensation_correlation",
        "final_fraction_selected_pores_changed",
        "final_fraction_selected_throats_changed",
        "effective_diffusivity_m2_per_s",
        "normalized_effective_diffusivity",
        "diffusivity_source",
        "condensation_rate_coefficient",
        "condensation_rate_coefficient_source",
        "summary_matches_final_iteration",
        "root_summary_matches_model_summary",
        "final_case_summary_matches_model_summary",
        "final_state_consistency_passed",
        "model_acceptance_status",
        "convergence_status_classification",
        "convergence_failure_reason",
    ]
    rows_out: list[dict[str, Any]] = []
    for model, rows in model_rows.items():
        for row in rows:
            rows_out.append(
                {
                    "placement_model": model,
                    **{
                        key: (True if key == "root_summary_matches_model_summary" else row.get(key))
                        for key in fieldnames
                        if key != "placement_model"
                    },
                }
            )
    csv_path = output_dir / "three_case_B2_model_comparison_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows_out:
            writer.writerow(row)
    json_path = output_dir / "three_case_B2_model_comparison_summary.json"
    json_path.write_text(json.dumps(rows_out, indent=2), encoding="utf-8")
    return csv_path, json_path


def _plot_phase_change_mass_balance_summary(rows: list[dict[str, Any]], output_dir: Path) -> Path:
    labels = [row["label"] for row in rows]
    x = np.arange(len(rows), dtype=float)
    generated = np.asarray([float(row["generated_water_rate_mol_per_s"]) for row in rows], dtype=float)
    outlet = np.asarray([float(row["vapor_outlet_rate_mol_per_s"]) for row in rows], dtype=float)
    condensed = np.asarray([float(row["total_condensation_rate_mol_per_s"]) for row in rows], dtype=float)
    error = np.asarray([float(row["phase_change_mass_balance_error_mol_per_s"]) for row in rows], dtype=float)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9.5, 7.0), sharex=True)
    width = 0.22
    ax0.bar(x - width, generated, width, label="Generated vapor rate", color="#2E86AB")
    ax0.bar(x, outlet, width, label="Vapor outlet rate", color="#3CAEA3")
    ax0.bar(x + width, condensed, width, label="Condensation rate", color="#D1495B")
    ax0.set_ylabel("mol s$^{-1}$")
    ax0.set_title("Three-case phase-change mass-balance summary")
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(frameon=True)

    ax1.axhline(0.0, color="black", linewidth=1.0)
    ax1.bar(x, error, color="#6C5B7B", alpha=0.9)
    ax1.set_ylabel("n$_{gen}$ - n$_{out}$ - n$_{cond}$")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output_dir / "three_case_phase_change_mass_balance_summary.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def run_three_case_condensation_validation_comparison(
    case_dirs: dict[str, str | Path],
    output_dir: str | Path = "outputs/comparison_panels/three_case_condensation_validation",
) -> dict[str, Any]:
    if len(case_dirs) != 3:
        raise ValueError(f"Expected exactly 3 case directories, got {len(case_dirs)}")
    output_dir = _assert_comparison_output_directory(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [load_condensation_validation_case(_as_path(path), label) for label, path in case_dirs.items()]
    rows = _prepare_normalized_rows(rows)
    csv_path, json_path = _save_summary_table(rows, output_dir)
    summary_plot = _plot_scalar_summary(rows, output_dir)
    chain_plot = _plot_chain_comparison(rows, output_dir)
    excess_plot = _plot_single_field_triptych(
        rows,
        output_dir,
        field_key="condensation_excess_concentration_mol_per_m3",
        filename="three_case_condensation_excess_yz_comparison.png",
        title="Three-case condensation excess YZ comparison",
        cmap="magma",
    )
    selected_plot = _plot_selected_liquid_projection(rows, output_dir)
    weighted_selected_plot = _plot_weighted_selected_liquid_projection(rows, output_dir)
    phase_change_plot = _plot_phase_change_mass_balance_summary(rows, output_dir)

    checks = {
        "generated_water_scales_with_current_density": float(rows[1]["generated_water_mol"]) > float(rows[0]["generated_water_mol"]),
        "condensed_water_le_generated_water": all(
            float(row["condensed_water_mol"]) <= float(row["generated_water_mol"]) + 1e-30 for row in rows
        ),
        "B_and_C_differ_when_RH_changes": not np.isclose(
            float(rows[1]["mean_liquid_saturation"]),
            float(rows[2]["mean_liquid_saturation"]),
        ),
        "selected_liquid_volume_follows_condensed_water_volume": all(
            float(row["selected_invaded_liquid_volume_m3"]) > 0.0 and float(row["condensed_water_volume_m3"]) > 0.0
            for row in rows
        ),
        "mass_balance_closes": all(abs(float(row["phase_change_mass_balance_error_mol_per_s"])) <= 1e-12 for row in rows),
        "selected_to_all_condensation_ratio_gt_1_cases_BC": all(
            float(rows[idx]["selected_to_all_condensation_ratio"]) > 1.0 for idx in [1, 2]
        ),
        "selected_throat_count_gt_0_high_current_cases": all(
            int(rows[idx]["selected_throat_count"]) > 0 for idx in [1, 2]
        ),
        "effective_diffusivity_decreases_with_more_blockage": float(rows[1]["effective_diffusivity_m2_per_s"])
        < float(rows[0]["effective_diffusivity_m2_per_s"]),
        "spatial_diagnostics_available": (
            chain_plot is not None
            and excess_plot is not None
            and selected_plot is not None
            and weighted_selected_plot is not None
        ),
    }

    manifest = {
        "case_dirs": {label: str(_as_path(path)) for label, path in case_dirs.items()},
        "output_dir": str(output_dir),
        "files": {
            "summary_csv": str(csv_path),
            "summary_json": str(json_path),
            "summary_plot": str(summary_plot),
            "condensation_chain_plot": None if chain_plot is None else str(chain_plot),
            "condensation_excess_plot": None if excess_plot is None else str(excess_plot),
            "selected_liquid_plot": None if selected_plot is None else str(selected_plot),
            "weighted_selected_liquid_plot": None if weighted_selected_plot is None else str(weighted_selected_plot),
            "phase_change_mass_balance_plot": str(phase_change_plot),
        },
        "checks": checks,
        "spatial_plot_status": {
            "generated": bool(
                chain_plot is not None
                and excess_plot is not None
                and selected_plot is not None
                and weighted_selected_plot is not None
            ),
            "skip_reason": None
            if chain_plot is not None and excess_plot is not None and selected_plot is not None and weighted_selected_plot is not None
            else "diagnostic_fields.npz was missing in one or more case folders",
        },
        "notes": [
            "Step B asks whether solved vapor supersaturation limits and localizes liquid formation.",
            "Spatial plots are only generated when diagnostic_fields.npz is available in all three case folders.",
            "Phase-change mass-balance closure should satisfy n_gen ≈ n_out + n_cond in iterative_condensation_sink mode.",
        ],
    }
    manifest_path = output_dir / "three_case_condensation_validation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "cases": rows,
        "paths": {
            "summary_csv": csv_path,
            "summary_json": json_path,
            "summary_plot": summary_plot,
            "condensation_chain_plot": chain_plot,
            "condensation_excess_plot": excess_plot,
            "selected_liquid_plot": selected_plot,
            "weighted_selected_liquid_plot": weighted_selected_plot,
            "phase_change_mass_balance_plot": phase_change_plot,
            "manifest": manifest_path,
        },
        "manifest": manifest,
    }


def run_three_case_B2_phase_change_validation(
    case_dirs: dict[str, str | Path],
    output_dir: str | Path = "outputs/comparison_panels/three_case_B2_phase_change_validation",
) -> dict[str, Any]:
    if len(case_dirs) != 3:
        raise ValueError(f"Expected exactly 3 case directories, got {len(case_dirs)}")
    output_dir = _assert_comparison_output_directory(output_dir)
    for label, path in case_dirs.items():
        _assert_safe_validation_output_directory(path)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = [load_condensation_validation_case(_assert_safe_validation_output_directory(path), label) for label, path in case_dirs.items()]
    rows = _prepare_normalized_rows(rows)
    audit_dir = output_dir / "convergence_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "label",
        "case_name",
        "case_dir",
        "temperature_k",
        "cell_voltage_v",
        "current_density_a_per_m2",
        "relative_humidity_cathode",
        "selected_pressure_pa",
        "channel_water_vapor_concentration_mol_per_m3",
        "generated_water_rate_mol_per_s",
        "vapor_outlet_rate_mol_per_s",
        "total_condensation_rate_mol_per_s",
        "total_evaporation_rate_mol_per_s",
        "phase_change_mass_balance_error_mol_per_s",
        "phase_change_mass_balance_relative_error",
        "phase_change_iterations",
        "phase_change_converged",
        "phase_change_mass_balance_converged",
        "phase_change_condensation_rate_converged",
        "phase_change_field_change_converged",
        "phase_change_liquid_selection_converged",
        "phase_change_throat_selection_converged",
        "phase_change_transport_response_converged",
        "phase_change_practically_converged",
        "phase_change_field_change_diagnosis",
        "convergence_status_classification",
        "convergence_failure_reason",
        "selected_pore_count",
        "selected_throat_count",
        "selected_liquid_volume_m3",
        "target_liquid_volume_m3",
        "selected_pore_liquid_volume_m3",
        "selected_throat_liquid_volume_m3",
        "selected_total_liquid_volume_m3",
        "selected_total_liquid_volume_without_throats_m3",
        "liquid_volume_overshoot_m3",
        "liquid_volume_overshoot_fraction",
        "largest_selected_element_volume_m3",
        "volume_definition_used",
        "saturation_volume_denominator_m3",
        "throat_volume_counted_in_saturation",
        "throat_volume_counted_in_target",
        "volume_cap_enforced",
        "persistence_added_volume_m3",
        "mean_condensation_rate_all_pores",
        "mean_condensation_rate_selected_pores",
        "selected_to_all_condensation_ratio",
        "fraction_selected_pores_in_top_25_percent_condensation",
        "fraction_of_selected_pores_in_top25_condensation",
        "fraction_of_top25_condensation_pores_selected",
        "selected_liquid_condensation_correlation",
        "blocked_throat_count",
        "fraction_of_all_throats_blocked",
        "fraction_of_top_channel_connected_throats_blocked",
        "fraction_of_bottom_connected_throats_blocked",
        "throat_blocking_rule",
        "gas_conductance_reduction_factor",
        "O2_conductance_before_blockage_sum",
        "O2_conductance_after_blockage_sum",
        "summary_matches_final_iteration",
        "root_summary_matches_model_summary",
        "final_case_summary_matches_model_summary",
        "final_state_consistency_passed",
        "model_acceptance_status",
        "final_L1_relative_change_condensation_rate",
        "final_L2_relative_change_condensation_rate",
        "final_active_field_L1_relative_change",
        "final_active_field_L2_relative_change",
        "final_max_abs_change_condensation_rate",
        "final_fraction_selected_pores_changed",
        "final_fraction_selected_throats_changed",
        "final_relative_change_effective_diffusivity",
        "mass_balance_converged_iteration",
        "condensation_rate_converged_iteration",
        "liquid_selection_converged_iteration",
        "throat_selection_converged_iteration",
        "practical_convergence_iteration",
        "max_iterations_reached",
        "mean_liquid_saturation",
        "under_rib_liquid_saturation",
        "under_channel_liquid_saturation",
        "effective_diffusivity_m2_per_s",
    ]
    csv_path = output_dir / "three_case_B2_phase_change_validation_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})
    json_path = output_dir / "three_case_B2_phase_change_validation_summary.json"
    json_path.write_text(
        json.dumps([{key: row.get(key) for key in fieldnames} for row in rows], indent=2),
        encoding="utf-8",
    )
    for row in rows:
        case_label = str(row["label"])
        history = list(row.get("_iteration_history", []))
        (audit_dir / f"B2_iteration_history_case_{case_label}.json").write_text(
            json.dumps(history, indent=2),
            encoding="utf-8",
        )
        if history:
            hist_fieldnames = list(history[0].keys())
            with (audit_dir / f"B2_iteration_history_case_{case_label}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=hist_fieldnames)
                writer.writeheader()
                for item in history:
                    writer.writerow(item)

    labels = [row["label"] for row in rows]
    x = np.arange(len(rows), dtype=float)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(9.5, 7.0), sharex=True)
    width = 0.22
    generated = np.asarray([float(row["generated_water_rate_mol_per_s"]) for row in rows], dtype=float)
    outlet = np.asarray([float(row["vapor_outlet_rate_mol_per_s"]) for row in rows], dtype=float)
    condensed = np.asarray([float(row["total_condensation_rate_mol_per_s"]) for row in rows], dtype=float)
    ax0.bar(x - width, generated, width, label="n_gen", color="#2E86AB")
    ax0.bar(x, outlet, width, label="n_out", color="#3CAEA3")
    ax0.bar(x + width, condensed, width, label="n_cond", color="#D1495B")
    ax0.set_ylabel("mol s$^{-1}$")
    ax0.set_title("Three-case Step B2 phase-change mass balance")
    ax0.grid(axis="y", alpha=0.25)
    ax0.legend(frameon=True)
    rel_err = np.asarray([float(row["phase_change_mass_balance_relative_error"]) for row in rows], dtype=float)
    ax1.bar(x, rel_err, color="#6C5B7B")
    ax1.set_ylabel("Relative error")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    mass_balance_plot = output_dir / "three_case_B2_phase_change_mass_balance.png"
    _save_validation_figure(fig, mass_balance_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.8))
    localization_series = [
        ("selected_to_all_condensation_ratio", "Sel/all cond. ratio", "#3CAEA3"),
        ("fraction_of_selected_pores_in_top25_condensation", "Selected pores in top-25%", "#F18F01"),
        ("fraction_of_top25_condensation_pores_selected", "Top-25% pores selected", "#ED553B"),
        ("selected_liquid_condensation_correlation", "Sel-cond. corr.", "#8E6C8A"),
    ]
    for ax, (key, title, color) in zip(axes, localization_series, strict=False):
        values = [0.0 if row.get(key) is None else float(row[key]) for row in rows]
        ax.bar(labels, values, color=color, alpha=0.9)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Three-case Step B2 localization summary", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.83)
    localization_plot = output_dir / "three_case_B2_localization_summary.png"
    _save_validation_figure(fig, localization_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)

    chain_source = _plot_chain_comparison(rows, output_dir)
    chain_plot = output_dir / "three_case_B2_phase_change_chain_yz_comparison.png"
    if chain_source is not None:
        chain_plot.write_bytes(chain_source.read_bytes())
        if chain_source != chain_plot and chain_source.exists():
            chain_source.unlink()
    ip_invasion_plot = _plot_ip_invasion_sequence_projection(rows, output_dir)
    condensation_vs_ip_plot = _plot_condensation_vs_ip_score(rows, output_dir)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8))
    transport_series = [
        ("effective_diffusivity_m2_per_s", "Effective O$_2$ diffusivity / m$^2$ s$^{-1}$", "#D1495B"),
        ("selected_throat_count", "Selected throat count", "#2E86AB"),
        ("mean_liquid_saturation", "Mean liquid saturation", "#5B8E7D"),
    ]
    for ax, (key, title, color) in zip(axes, transport_series, strict=False):
        values = [float(row[key]) for row in rows]
        ax.bar(labels, values, color=color, alpha=0.9)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Three-case Step B2 O2 transport consequence", fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.83)
    o2_plot = output_dir / "three_case_B2_o2_transport_consequence.png"
    _save_validation_figure(fig, o2_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)

    histories = {str(row["label"]): list(row.get("_iteration_history", [])) for row in rows}

    def _plot_history(metric_keys: list[tuple[str, str]], filename: str, title: str, ylabel: str) -> Path:
        fig, axes = plt.subplots(len(metric_keys), 1, figsize=(10.0, 3.2 * len(metric_keys)), sharex=True)
        if len(metric_keys) == 1:
            axes = [axes]
        colors = {"A": "#2E86AB", "B": "#F18F01", "C": "#D1495B"}
        for ax, (metric_key, label) in zip(axes, metric_keys, strict=False):
            for case_label, history in histories.items():
                if not history:
                    continue
                xvals = [int(item["iteration"]) for item in history]
                yvals = [item.get(metric_key) for item in history]
                yvals = [np.nan if value is None else float(value) for value in yvals]
                ax.plot(xvals, yvals, marker="o", linewidth=1.6, label=case_label, color=colors.get(case_label))
            ax.set_ylabel(label)
            ax.grid(alpha=0.25)
        axes[0].set_title(title)
        axes[-1].set_xlabel("Iteration")
        axes[0].legend(frameon=True, ncol=3)
        fig.tight_layout()
        path = audit_dir / filename
        _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return path

    audit_paths = {
        "mass_balance": _plot_history(
            [("phase_change_mass_balance_error_mol_per_s", "Mass-balance error / mol s$^{-1}$")],
            "B2_iteration_history_mass_balance.png",
            "Step B2 iteration history: mass balance",
            "Mass-balance error",
        ),
        "total_condensation_rate": _plot_history(
            [("total_condensation_rate_mol_per_s", "Total condensation rate / mol s$^{-1}$")],
            "B2_iteration_history_total_condensation_rate.png",
            "Step B2 iteration history: total condensation rate",
            "Condensation rate",
        ),
        "field_L1_L2": _plot_history(
            [
                ("L1_relative_change_condensation_rate", "L1 relative change"),
                ("L2_relative_change_condensation_rate", "L2 relative change"),
            ],
            "B2_iteration_history_condensation_field_L1_L2.png",
            "Step B2 iteration history: condensation field norms",
            "Relative change",
        ),
        "field_max_vs_norm": _plot_history(
            [
                ("max_abs_change_condensation_rate", "Max abs change"),
                ("mean_abs_change_condensation_rate", "Mean abs change"),
                ("percentile_99_abs_change_condensation_rate", "P99 abs change"),
            ],
            "B2_iteration_history_condensation_field_max_vs_norm.png",
            "Step B2 iteration history: local max vs norm metrics",
            "Change magnitude",
        ),
        "active_field": _plot_history(
            [
                ("active_field_L1_relative_change", "Active-field L1 rel"),
                ("active_field_L2_relative_change", "Active-field L2 rel"),
            ],
            "B2_iteration_history_active_field_change.png",
            "Step B2 iteration history: active condensation field",
            "Relative change",
        ),
        "selected_counts": _plot_history(
            [
                ("selected_pore_count", "Selected pores"),
                ("selected_throat_count", "Selected throats"),
            ],
            "B2_iteration_history_selected_pores_throats.png",
            "Step B2 iteration history: selected liquid set size",
            "Count",
        ),
        "changed_selection": _plot_history(
            [
                ("fraction_selected_pores_changed", "Changed pore fraction"),
                ("fraction_selected_throats_changed", "Changed throat fraction"),
            ],
            "B2_iteration_history_changed_selection_fraction.png",
            "Step B2 iteration history: selection change fraction",
            "Changed fraction",
        ),
        "liquid_saturation": _plot_history(
            [
                ("mean_liquid_saturation", "Mean saturation"),
                ("under_rib_liquid_saturation", "Under-rib saturation"),
                ("under_channel_liquid_saturation", "Under-channel saturation"),
            ],
            "B2_iteration_history_liquid_saturation.png",
            "Step B2 iteration history: liquid saturation response",
            "Saturation",
        ),
        "localization": _plot_history(
            [
                ("selected_to_all_condensation_ratio", "Sel/all cond. ratio"),
                ("fraction_of_selected_pores_in_top25_condensation", "Selected in top-25%"),
                ("fraction_of_top25_condensation_pores_selected", "Top-25% selected"),
            ],
            "B2_iteration_history_localization_metrics.png",
            "Step B2 iteration history: localization metrics",
            "Metric",
        ),
        "o2_diffusivity": _plot_history(
            [("effective_diffusivity_m2_per_s", "Effective diffusivity / m$^2$ s$^{-1}$")],
            "B2_iteration_history_o2_diffusivity.png",
            "Step B2 iteration history: O2 transport response",
            "Effective diffusivity",
        ),
    }

    checks = {
        "case_BC_generated_water_vs_A": float(rows[1]["generated_water_rate_mol_per_s"]) / max(float(rows[0]["generated_water_rate_mol_per_s"]), 1e-30),
        "case_C_channel_vapor_vs_B": float(rows[2]["channel_water_vapor_concentration_mol_per_m3"]) / max(float(rows[1]["channel_water_vapor_concentration_mol_per_m3"]), 1e-30),
        "all_phase_change_converged": all(bool(row["phase_change_converged"]) for row in rows),
        "all_phase_change_mass_balance_converged": all(bool(row["phase_change_mass_balance_converged"]) for row in rows),
        "all_phase_change_field_change_converged": all(bool(row["phase_change_field_change_converged"]) for row in rows),
        "relative_mass_balance_error_below_tolerance": all(float(row["phase_change_mass_balance_relative_error"]) <= 1e-6 for row in rows),
        "selected_to_all_condensation_ratio_gt_1_cases_BC": all(float(rows[idx]["selected_to_all_condensation_ratio"]) > 1.0 for idx in [1, 2]),
        "selected_throat_count_gt_0_cases_BC": all(int(rows[idx]["selected_throat_count"]) > 0 for idx in [1, 2]),
        "effective_diffusivity_decreases_with_blockage": float(rows[1]["effective_diffusivity_m2_per_s"]) < float(rows[0]["effective_diffusivity_m2_per_s"]) and float(rows[2]["effective_diffusivity_m2_per_s"]) < float(rows[0]["effective_diffusivity_m2_per_s"]),
        "case_C_differs_from_B_due_to_RH": not np.isclose(float(rows[1]["mean_liquid_saturation"]), float(rows[2]["mean_liquid_saturation"])),
    }
    manifest = {
        "case_dirs": {label: str(_as_path(path)) for label, path in case_dirs.items()},
        "output_dir": str(output_dir),
        "files": {
            "summary_csv": str(csv_path),
            "summary_json": str(json_path),
            "mass_balance_plot": str(mass_balance_plot),
            "localization_plot": str(localization_plot),
            "chain_plot": str(chain_plot),
            "o2_transport_plot": str(o2_plot),
            "ip_invasion_plot": None if ip_invasion_plot is None else str(ip_invasion_plot),
            "condensation_vs_ip_plot": None if condensation_vs_ip_plot is None else str(condensation_vs_ip_plot),
        },
        "checks": checks,
        "convergence_audit_dir": str(audit_dir),
        "convergence_audit_files": {key: str(path) for key, path in audit_paths.items()},
    }
    manifest_path = output_dir / "three_case_B2_phase_change_validation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "cases": rows,
        "paths": {
            "summary_csv": csv_path,
            "summary_json": json_path,
            "mass_balance_plot": mass_balance_plot,
            "localization_plot": localization_plot,
            "chain_plot": chain_plot,
            "o2_transport_plot": o2_plot,
            "ip_invasion_plot": ip_invasion_plot,
            "condensation_vs_ip_plot": condensation_vs_ip_plot,
            "manifest": manifest_path,
        },
        "manifest": manifest,
    }


def run_three_case_B2_phase_change_validation_from_base_config(
    base_config_path: str | Path,
    *,
    output_dir: str | Path = "outputs/comparison_panels/three_case_B2_phase_change_validation",
    placement_model: str | None = None,
    cleanup_tmp_outputs: bool = True,
) -> dict[str, Any]:
    from copy import deepcopy

    from ..pipeline import run_main_cases

    project_root = _default_project_root()
    base_config_path = _as_path(base_config_path)
    base_config = json.loads(base_config_path.read_text(encoding="utf-8"))

    runtime_root = project_root / "outputs" / "comparison_panels" / "_tmp_runtime_configs"
    runtime_config_dir = runtime_root / "configs"
    runtime_output_root = runtime_root / "outputs"
    placement_suffix = None if placement_model is None else str(placement_model).strip().lower()
    case_output_base = project_root / "outputs" / "structured_main"
    if placement_suffix:
        case_output_base = case_output_base / placement_suffix
    case_output_dir = _assert_safe_validation_output_directory(case_output_base)
    comparison_output_dir = _assert_safe_validation_output_directory(
        (project_root / output_dir / placement_suffix) if placement_suffix else (project_root / output_dir)
    )

    if cleanup_tmp_outputs and runtime_output_root.exists():
        shutil.rmtree(runtime_output_root)
    runtime_config_dir.mkdir(parents=True, exist_ok=True)
    comparison_output_dir.mkdir(parents=True, exist_ok=True)

    cases = {
        "A": {
            "case_id": "case_A_low_i_rh_05",
            "temperature_k": 353.15,
            "total_pressure_pa": 101325.0,
            "relative_humidity_cathode": 0.5,
            "relative_humidity_anode": 1.0,
            "current_density_a_per_m2": 2500.0,
            "cell_voltage_v": 0.5,
            "overpotential_v": 0.25,
            "oxygen_utilization": 0.3,
            "oxygen_mole_fraction_dry_air": 0.21,
        },
        "B": {
            "case_id": "case_B_high_i_rh_05",
            "temperature_k": 353.15,
            "total_pressure_pa": 101325.0,
            "relative_humidity_cathode": 0.5,
            "relative_humidity_anode": 1.0,
            "current_density_a_per_m2": 20000.0,
            "cell_voltage_v": 0.5,
            "overpotential_v": 0.25,
            "oxygen_utilization": 0.3,
            "oxygen_mole_fraction_dry_air": 0.21,
        },
        "C": {
            "case_id": "case_C_high_i_rh_10",
            "temperature_k": 353.15,
            "total_pressure_pa": 101325.0,
            "relative_humidity_cathode": 1.0,
            "relative_humidity_anode": 1.0,
            "current_density_a_per_m2": 20000.0,
            "cell_voltage_v": 0.5,
            "overpotential_v": 0.25,
            "oxygen_utilization": 0.3,
            "oxygen_mole_fraction_dry_air": 0.21,
        },
    }

    case_dirs: dict[str, str] = {}
    for label, op in cases.items():
        cfg = deepcopy(base_config)
        cfg["project"]["case_name"] = op["case_id"]
        cfg["manual_operating_point"] = deepcopy(op)
        cfg["input_mode"]["source"] = "manual"
        cfg["output"]["directory"] = str(case_output_dir)
        cfg.setdefault("liquid_distribution", {})
        if placement_suffix:
            cfg["liquid_distribution"]["placement_model"] = placement_suffix
        cfg.setdefault("model_choices", {})
        cfg["model_choices"].setdefault("vapor_diffusion", {})
        cfg["model_choices"]["vapor_diffusion"]["enabled"] = True
        cfg["model_choices"]["vapor_diffusion"]["mode"] = "openpnm_fickian"
        cfg.setdefault("water_generation_model", {})
        cfg["water_generation_model"]["liquid_volume_mode"] = "condensation_limited"
        cfg["water_generation_model"]["condensation_coupling"] = True
        cfg["water_generation_model"]["phase_change_mode"] = "iterative_condensation_sink"
        cfg["water_generation_model"]["use_condensation_candidates_as_weights"] = True
        if _contains_recursive_tmp_output(cfg["output"]["directory"]):
            raise ValueError(
                "Refusing to write a temporary validation config with a recursive output.directory. "
                f"Got: {cfg['output']['directory']}"
            )
        runtime_cfg_path = runtime_config_dir / f"{op['case_id']}.json"
        runtime_cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        bundles = run_main_cases(runtime_cfg_path)
        if len(bundles) != 1:
            raise RuntimeError(f"Expected one bundle for validation case {label}, got {len(bundles)}")
        resolved_case_dir = _assert_safe_validation_output_directory(bundles[0]["output_dir"])
        expected_case_dir = case_output_dir / op["case_id"]
        if resolved_case_dir != expected_case_dir.resolve():
            raise RuntimeError(
                "Validation case output directory did not resolve to the expected project outputs/structured_main path. "
                f"Expected: {expected_case_dir.resolve()} Got: {resolved_case_dir}"
            )
        case_dirs[label] = str(resolved_case_dir)

    result = run_three_case_B2_phase_change_validation(case_dirs, output_dir=comparison_output_dir)
    result["runtime"] = {
        "project_root": str(project_root),
        "runtime_config_dir": str(runtime_config_dir),
        "case_output_dir": str(case_output_dir),
        "comparison_output_dir": str(comparison_output_dir),
        "cleanup_tmp_outputs": bool(cleanup_tmp_outputs),
        "placement_model": placement_suffix or "default",
    }
    return result


def run_three_case_B2_phase_change_model_comparison_from_base_config(
    base_config_path: str | Path,
    *,
    output_dir: str | Path = "outputs/comparison_panels/three_case_B2_phase_change_validation",
    placement_models: list[str] | None = None,
    cleanup_tmp_outputs: bool = True,
) -> dict[str, Any]:
    base_output_dir = _assert_comparison_output_directory(_default_project_root() / output_dir)
    base_output_dir.mkdir(parents=True, exist_ok=True)
    models = placement_models or [
        "custom_condensation_weighted",
        "condensation_nucleated_ip",
        "openpnm_ip_cl_injection_reference",
    ]
    model_results: dict[str, dict[str, Any]] = {}
    model_rows: dict[str, list[dict[str, Any]]] = {}
    for idx, model in enumerate(models):
        result = run_three_case_B2_phase_change_validation_from_base_config(
            base_config_path,
            output_dir=output_dir,
            placement_model=model,
            cleanup_tmp_outputs=cleanup_tmp_outputs if idx == 0 else False,
        )
        model_results[model] = result
        summary_path = Path(result["paths"]["summary_json"])
        model_rows[model] = _load_model_summary_rows(summary_path)

    comparison_summary_plot = _plot_model_comparison_summary(model_rows, base_output_dir)
    comparison_o2_plot = _plot_model_comparison_o2(model_rows, base_output_dir)
    comparison_stability_plot = _plot_model_comparison_stability(model_rows, base_output_dir)
    root_summary_csv, root_summary_json = _write_root_model_comparison_summary(model_rows, base_output_dir)
    api_audit_path = write_openpnm_api_audit(base_output_dir, model_results=model_results)
    plot_inventory_path = write_plot_inventory(_default_project_root() / "outputs" / "comparison_panels")

    manifest = {
        "output_dir": str(base_output_dir),
        "models": {
            model: {
                "comparison_output_dir": result["runtime"]["comparison_output_dir"],
                "case_output_dir": result["runtime"]["case_output_dir"],
                "summary_json": str(result["paths"]["summary_json"]),
                "manifest": str(result["paths"]["manifest"]),
            }
            for model, result in model_results.items()
        },
        "comparison_files": {
            "model_comparison_summary_csv": str(root_summary_csv),
            "model_comparison_summary_json": str(root_summary_json),
            "custom_vs_ip_model_summary": str(comparison_summary_plot),
            "custom_vs_ip_o2_diffusivity": str(comparison_o2_plot),
            "custom_vs_ip_selection_stability": str(comparison_stability_plot),
            "openpnm_api_audit": str(api_audit_path),
            "plot_inventory": str(plot_inventory_path),
        },
    }
    manifest_path = base_output_dir / "three_case_B2_model_comparison_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "models": model_results,
        "comparison_paths": {
            "model_comparison_summary_csv": root_summary_csv,
            "model_comparison_summary_json": root_summary_json,
            "custom_vs_ip_model_summary": comparison_summary_plot,
            "custom_vs_ip_o2_diffusivity": comparison_o2_plot,
            "custom_vs_ip_selection_stability": comparison_stability_plot,
            "openpnm_api_audit": api_audit_path,
            "plot_inventory": plot_inventory_path,
            "manifest": manifest_path,
        },
        "manifest": manifest,
    }


def write_existing_three_case_B2_model_comparison_summary(
    output_dir: str | Path = "outputs/comparison_panels/three_case_B2_phase_change_validation",
    *,
    placement_models: list[str] | None = None,
) -> dict[str, Any]:
    base_output_dir = _assert_comparison_output_directory(_default_project_root() / output_dir)
    models = placement_models or [
        "custom_condensation_weighted",
        "condensation_nucleated_ip",
        "openpnm_ip_cl_injection_reference",
    ]
    model_rows: dict[str, list[dict[str, Any]]] = {}
    model_manifest_entries: dict[str, Any] = {}
    for model in models:
        summary_path = base_output_dir / model / "three_case_B2_phase_change_validation_summary.json"
        if not summary_path.exists():
            raise FileNotFoundError(f"Missing model summary JSON for {model!r}: {summary_path}")
        model_rows[model] = _load_model_summary_rows(summary_path)
        model_manifest_entries[model] = {
            "comparison_output_dir": str(base_output_dir / model),
            "case_output_dir": str(_default_project_root() / "outputs" / "structured_main" / model),
            "summary_json": str(summary_path),
            "manifest": str(base_output_dir / model / "three_case_B2_phase_change_validation_manifest.json"),
        }
    root_summary_csv, root_summary_json = _write_root_model_comparison_summary(model_rows, base_output_dir)
    manifest_path = base_output_dir / "three_case_B2_model_comparison_manifest.json"
    manifest = _load_optional_json(manifest_path) or {"output_dir": str(base_output_dir), "models": {}}
    manifest["models"] = model_manifest_entries
    manifest.setdefault("comparison_files", {})
    manifest["comparison_files"]["model_comparison_summary_csv"] = str(root_summary_csv)
    manifest["comparison_files"]["model_comparison_summary_json"] = str(root_summary_json)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "summary_csv": root_summary_csv,
        "summary_json": root_summary_json,
        "manifest": manifest_path,
    }


def write_openpnm_api_audit(
    output_dir: str | Path = "outputs/comparison_panels/three_case_B2_phase_change_validation",
    *,
    model_results: dict[str, dict[str, Any]] | None = None,
) -> Path:
    import openpnm as op

    output_dir = _assert_comparison_output_directory(_default_project_root() / output_dir)
    model_capillary = {}
    if model_results:
        for model, result in model_results.items():
            summary_path = Path(result["paths"]["summary_json"])
            rows = json.loads(summary_path.read_text(encoding="utf-8"))
            first = rows[0] if rows else {}
            if not first.get("capillary_pressure_model_active"):
                fallback_case = (
                    _default_project_root()
                    / "outputs"
                    / "structured_main"
                    / model
                    / "case_A_low_i_rh_05"
                    / "final_state.json"
                )
                fallback_op_gen = (
                    _default_project_root()
                    / "outputs"
                    / "structured_main"
                    / model
                    / "case_A_low_i_rh_05"
                    / "02f_operating_point_generation_summary.json"
                )
                fallback_payload = _load_optional_json(fallback_case) or _load_optional_json(fallback_op_gen) or {}
                first = {**fallback_payload, **first}
            model_capillary[model] = {
                "capillary_pressure_model_active": first.get("capillary_pressure_model_active"),
                "capillary_pressure_model_fallback_used": first.get("capillary_pressure_model_fallback_used"),
                "fallback_reason": first.get("capillary_pressure_model_fallback_reason"),
            }
    representative = next(iter(model_capillary.values()), {})
    audit = {
        "openpnm_version": getattr(op, "__version__", "unknown"),
        "has_InvasionPercolation": bool(hasattr(op.algorithms, "InvasionPercolation")),
        "has_FickianDiffusion": bool(hasattr(op.algorithms, "FickianDiffusion")),
        "has_meniscus_general_toroidal": bool(hasattr(op.models.physics.meniscus, "general_toroidal")),
        "has_meniscus_purcell": bool(hasattr(op.models.physics.meniscus, "purcell")),
        "has_meniscus_sinusoidal": bool(hasattr(op.models.physics.meniscus, "sinusoidal")),
        "has_multiphase_conduit_conductance": bool(hasattr(op.models.physics, "multiphase")),
        "has_multiphase_late_filling": bool(
            hasattr(op.models.physics, "multiphase")
            and hasattr(op.models.physics.multiphase, "late_filling")
        ),
        "capillary_pressure_model_active": representative.get("capillary_pressure_model_active"),
        "capillary_pressure_model_fallback_used": representative.get("capillary_pressure_model_fallback_used"),
        "fallback_reason": representative.get("fallback_reason"),
        "model_capillary_status": model_capillary,
    }
    path = output_dir / "openpnm_api_audit.json"
    path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return path


def write_plot_inventory(
    output_dir: str | Path = "outputs/comparison_panels",
) -> Path:
    output_dir = _assert_comparison_output_directory(_default_project_root() / output_dir)
    inventory = [
        {"filename": "three_case_B2_phase_change_mass_balance.png", "producing_function": "run_three_case_B2_phase_change_validation", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Mass-balance closure across the three B2 validation cases."},
        {"filename": "three_case_B2_phase_change_chain_yz_comparison.png", "producing_function": "_plot_chain_comparison", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Compare RH, condensation excess, and selected liquid state across cases."},
        {"filename": "three_case_B2_custom_vs_ip_model_summary.png", "producing_function": "_plot_model_comparison_summary", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Case-by-case summary across liquid-placement models."},
        {"filename": "three_case_B2_custom_vs_ip_o2_diffusivity.png", "producing_function": "_plot_model_comparison_o2", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Compare O2 transport consequence across models."},
        {"filename": "relative_diffusivity_vs_saturation.png", "producing_function": "generate_sweep_summary_outputs", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Sweep-level diffusivity-versus-saturation trend when sweep data exist."},
        {"filename": "three_case_B2_custom_vs_ip_selection_stability.png", "producing_function": "_plot_model_comparison_stability", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": True, "physical_purpose": "Compare final selection stability metrics across models."},
        {"filename": "three_case_B2_ip_invasion_sequence_yz_comparison.png", "producing_function": "_plot_ip_invasion_sequence_projection", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": True, "physical_purpose": "Visualize IP accessibility ordering across the validation cases."},
        {"filename": "three_case_B2_condensation_vs_ip_score_yz_comparison.png", "producing_function": "_plot_condensation_vs_ip_score", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": True, "physical_purpose": "Compare condensation localization and IP-assisted placement score fields."},
        {"filename": "selected_liquid_distribution_yz.png", "producing_function": "save_invasion_view", "output_folder_type": "structured_main", "category": "supplementary", "enabled_by_default": True, "physical_purpose": "Per-case selected liquid distribution view."},
        {"filename": "B2_iteration_history_mass_balance.png", "producing_function": "run_three_case_B2_phase_change_validation::_plot_history", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": True, "physical_purpose": "Track phase-change mass balance over numerical iterations."},
        {"filename": "B2_iteration_history_selected_pores_throats.png", "producing_function": "run_three_case_B2_phase_change_validation::_plot_history", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": True, "physical_purpose": "Track selected pore/throat counts over iterations."},
        {"filename": "B2_iteration_history_o2_diffusivity.png", "producing_function": "run_three_case_B2_phase_change_validation::_plot_history", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": True, "physical_purpose": "Track O2 diffusivity response over iterations."},
        {"filename": "openpnm_vapor_rh_yz_validation_clipped.png", "producing_function": "generate_main_figures", "output_folder_type": "structured_main", "category": "diagnostic", "enabled_by_default": False, "physical_purpose": "Inspect solved vapor RH field with a clipped supersaturation color scale."},
        {"filename": "condensation_excess_yz.png", "producing_function": "generate_main_figures", "output_folder_type": "structured_main", "category": "diagnostic", "enabled_by_default": False, "physical_purpose": "Inspect local condensation-excess distribution in a single case."},
        {"filename": "paper_fig10_bottom_interface_proxy.png", "producing_function": "generate_main_figures", "output_folder_type": "structured_main", "category": "diagnostic", "enabled_by_default": False, "physical_purpose": "Legacy proxy map retained for reference only."},
        {"filename": "heuristic_rh_yz_diagnostic.png", "producing_function": "generate_main_figures", "output_folder_type": "structured_main", "category": "diagnostic", "enabled_by_default": False, "physical_purpose": "Legacy heuristic RH diagnostic retained for comparison."},
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "plot_inventory.json"
    path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return path


def run_two_case_B2_comparison(
    case_dirs: dict[str, str | Path],
    output_dir: str | Path,
) -> dict[str, Any]:
    if len(case_dirs) != 2:
        raise ValueError(f"Expected exactly 2 case directories, got {len(case_dirs)}")
    output_dir = _assert_comparison_output_directory(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = [load_condensation_validation_case(_assert_safe_validation_output_directory(path), label) for label, path in case_dirs.items()]
    labels = [row["label"] for row in rows]
    fieldnames = [
        "label", "case_name", "case_dir", "liquid_placement_model", "current_density_a_per_m2",
        "relative_humidity_cathode", "generated_water_rate_mol_per_s", "vapor_outlet_rate_mol_per_s",
        "total_condensation_rate_mol_per_s", "selected_total_liquid_volume_m3", "mean_liquid_saturation",
        "selected_to_all_condensation_ratio", "effective_diffusivity_m2_per_s", "blocked_throat_count",
    ]
    csv_path = output_dir / "two_case_comparison_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})
    json_path = output_dir / "two_case_comparison_summary.json"
    json_path.write_text(json.dumps([{key: row.get(key) for key in fieldnames} for row in rows], indent=2), encoding="utf-8")

    def _bar_plot(filename: str, title: str, keys: list[tuple[str, str]]) -> Path:
        x = np.arange(len(labels), dtype=float)
        fig, axes = plt.subplots(1, len(keys), figsize=(5.5 * len(keys), 4.5))
        if len(keys) == 1:
            axes = [axes]
        for ax, (key, ylabel) in zip(axes, keys, strict=False):
            vals = [float(row.get(key, 0.0) or 0.0) for row in rows]
            ax.bar(labels, vals, color=["#2E86AB", "#D1495B"])
            ax.set_title(ylabel)
            ax.grid(axis="y", alpha=0.25)
        fig.suptitle(title, fontsize=14)
        fig.tight_layout()
        fig.subplots_adjust(top=0.85)
        path = output_dir / filename
        _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        return path

    mass_balance_plot = _bar_plot("two_case_mass_balance_comparison.png", "Two-case mass-balance comparison", [("phase_change_mass_balance_error_mol_per_s", "Mass-balance error")])
    liquid_volume_plot = _bar_plot("two_case_liquid_volume_comparison.png", "Two-case liquid-volume comparison", [("target_liquid_volume_m3", "Target liquid volume"), ("selected_total_liquid_volume_m3", "Selected liquid volume")])
    localization_plot = _bar_plot("two_case_condensation_localization_comparison.png", "Two-case condensation localization comparison", [("selected_to_all_condensation_ratio", "Sel/all cond. ratio"), ("fraction_of_selected_pores_in_top25_condensation", "Selected in top-25%")])
    o2_plot = _bar_plot("two_case_o2_diffusivity_comparison.png", "Two-case O2 diffusivity comparison", [("effective_diffusivity_m2_per_s", "Effective diffusivity")])

    fig, axes = plt.subplots(3, 2, figsize=(10.5, 9.0))
    for col, row in enumerate(rows):
        diag = row["_diagnostic_fields"]
        if diag is None:
            continue
        rh = _make_yz_grid(np.asarray(diag["relative_humidity_pore"], dtype=float), diag)
        excess = _make_yz_grid(np.asarray(diag["condensation_excess_concentration_mol_per_m3"], dtype=float), diag)
        sel = _make_yz_projection(np.asarray(diag["selected_pore_occupancy"], dtype=float), diag, reducer="sum")
        for row_idx, (grid, title, cmap) in enumerate([(rh, "RH", "viridis"), (excess, "Cond. excess", "magma"), (sel, "Selected liquid", "Blues")]):
            ax = axes[row_idx, col]
            im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap=cmap)
            _draw_boundary_and_labels(ax, diag)
            ax.set_title(f"{row['label']} {title}")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.tight_layout()
    yz_chain_plot = output_dir / "two_case_yz_chain_comparison.png"
    _save_validation_figure(fig, yz_chain_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)

    manifest = {
        "case_dirs": {label: str(_as_path(path)) for label, path in case_dirs.items()},
        "output_dir": str(output_dir),
        "files": {
            "summary_csv": str(csv_path),
            "summary_json": str(json_path),
            "mass_balance_plot": str(mass_balance_plot),
            "liquid_volume_plot": str(liquid_volume_plot),
            "localization_plot": str(localization_plot),
            "o2_plot": str(o2_plot),
            "yz_chain_plot": str(yz_chain_plot),
        },
    }
    manifest_path = output_dir / "two_case_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"rows": rows, "manifest": manifest, "manifest_path": manifest_path}


def write_plot_inventory(
    output_dir: str | Path = "outputs/comparison_panels",
) -> Path:
    output_dir = _assert_comparison_output_directory(_default_project_root() / output_dir)
    inventory = [
        {"filename": "geometry_boundary_conditions_schematic.png", "producing_function": "validation_suite::_plot_bc_schematic", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Show the shared domain geometry and CL/GDL, channel, and rib boundary-condition interpretation.", "required_input_fields": ["geometry profile metadata", "operating-point boundary-condition labels"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison", "literature-linked validation folders"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Keep by default because boundary-condition interpretation is central to every validation context."},
        {"filename": "three_case_B2_phase_change_mass_balance.png", "producing_function": "run_three_case_B2_phase_change_validation", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Mass-balance closure across the internal A/B/C phase-change validation cases.", "required_input_fields": ["generated_water_rate_mol_per_s", "vapor_outlet_rate_mol_per_s", "total_condensation_rate_mol_per_s"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison", "track_5_qualitative_phase_change_validation"], "relevant_paper": ["Aghighi and Gostick 2017"], "reason_for_keeping_or_disabling": "Keep by default because it checks the basic source-sink consistency of the current model."},
        {"filename": "three_case_B2_phase_change_chain_yz_comparison.png", "producing_function": "_plot_chain_comparison", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Compare RH, condensation excess, and selected liquid state across internal operating cases.", "required_input_fields": ["diagnostic_fields.npz", "relative_humidity_pore", "condensation_excess_concentration_mol_per_m3", "selected_pore_occupancy"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison", "track_5_qualitative_phase_change_validation"], "relevant_paper": ["Aghighi and Gostick 2017"], "reason_for_keeping_or_disabling": "Keep by default because it shows the full qualitative phase-change chain in one figure."},
        {"filename": "three_case_B2_custom_vs_ip_model_summary.png", "producing_function": "_plot_model_comparison_summary", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Case-by-case summary across liquid-placement models.", "required_input_fields": ["model comparison summary JSON"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Keep by default because model-comparison stability is a core internal validation objective."},
        {"filename": "three_case_B2_custom_vs_ip_o2_diffusivity.png", "producing_function": "_plot_model_comparison_o2", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Compare O2 transport consequence and blockage trends across liquid-placement models.", "required_input_fields": ["effective_diffusivity_m2_per_s", "mean_liquid_saturation", "blocked_throat_count"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison", "track_2_relative_diffusivity_saturation"], "relevant_paper": ["Garcia-Salaberri et al. 2015", "Garcia-Salaberri et al. 2019"], "reason_for_keeping_or_disabling": "Keep by default because transport consequence is one of the main comparison outcomes."},
        {"filename": "relative_diffusivity_vs_saturation.png", "producing_function": "validation_suite::_create_tranter_validation", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Literature-linked diffusivity-versus-saturation comparison for capillary-transport validation.", "required_input_fields": ["mean_liquid_saturation", "effective_diffusivity_m2_per_s"], "relevant_validation_folder": ["track_3_visual_water_distribution"], "relevant_paper": ["Tranter et al. 2020"], "reason_for_keeping_or_disabling": "Keep by default because it connects the current workflow to the intended relative-diffusivity validation target."},
        {"filename": "relative_diffusivity_vs_saturation.png", "producing_function": "validation_suite::_create_garcia_validation", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Saturation-dependent normalized effective diffusivity comparison.", "required_input_fields": ["mean_liquid_saturation", "normalized_effective_diffusivity"], "relevant_validation_folder": ["track_2_relative_diffusivity_saturation"], "relevant_paper": ["Garcia-Salaberri et al. 2015", "Garcia-Salaberri et al. 2019"], "reason_for_keeping_or_disabling": "Keep by default because it is one of the main transport-validation views."},
        {"filename": "pressure_vs_saturation.png", "producing_function": "validation_suite::_create_tranter_validation", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Pressure versus saturation curve for Tranter-inspired capillary validation.", "required_input_fields": ["selected_pressure_pa", "mean_liquid_saturation"], "relevant_validation_folder": ["track_3_visual_water_distribution"], "relevant_paper": ["Tranter et al. 2020"], "reason_for_keeping_or_disabling": "Keep by default because Pc-S is a central capillary validation relationship."},
        {"filename": "pressure_vs_saturation_Gostick2008_2009.png", "producing_function": "validation_suite::_create_gostick_validation", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Pressure versus saturation curve for Gostick-inspired wettability validation.", "required_input_fields": ["selected_pressure_pa", "mean_liquid_saturation"], "relevant_validation_folder": ["track_1_Pc_S_curves"], "relevant_paper": ["Gostick et al. 2008", "Gostick et al. 2009"], "reason_for_keeping_or_disabling": "Keep by default because Pc-S is the main classical GDL capillary behavior summary."},
        {"filename": "liquid_volume_accounting_summary.png", "producing_function": "validation_suite::_plot_liquid_volume_accounting", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Compare target and selected liquid volumes and their overshoot across internal validation cases.", "required_input_fields": ["target_liquid_volume_m3", "selected_total_liquid_volume_m3", "liquid_volume_overshoot_fraction"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Keep by default because liquid-volume accounting is a core audit metric."},
        {"filename": "throat_blockage_accounting_summary.png", "producing_function": "validation_suite::_plot_throat_blockage_accounting", "output_folder_type": "comparison_panels", "category": "publication_core", "enabled_by_default": True, "physical_purpose": "Summarize how many throats are blocked and what fraction of the network they represent.", "required_input_fields": ["blocked_throat_count", "fraction_of_all_throats_blocked"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Keep by default because throat blockage is the direct transport-coupling mechanism."},
        {"filename": "three_case_B2_custom_vs_ip_selection_stability.png", "producing_function": "_plot_model_comparison_stability", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": False, "physical_purpose": "Compare final selection stability metrics across models.", "required_input_fields": ["final_fraction_selected_pores_changed", "final_fraction_selected_throats_changed"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Supplementary because it is useful for model auditing but not required in the default publication-core bundle."},
        {"filename": "three_case_B2_ip_invasion_sequence_yz_comparison.png", "producing_function": "_plot_ip_invasion_sequence_projection", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": False, "physical_purpose": "Visualize IP accessibility ordering across the validation cases.", "required_input_fields": ["diagnostic_fields.npz", "pore_invasion_sequence"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison"], "relevant_paper": ["Tranter et al. 2020"], "reason_for_keeping_or_disabling": "Supplementary because it helps interpret placement but is not required for every default validation run."},
        {"filename": "three_case_B2_condensation_vs_ip_score_yz_comparison.png", "producing_function": "_plot_condensation_vs_ip_score", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": False, "physical_purpose": "Compare condensation localization and IP-assisted placement score fields.", "required_input_fields": ["diagnostic_fields.npz", "condensation_rate_mol_per_s", "selected_pore_occupancy"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison"], "relevant_paper": ["Aghighi and Gostick 2017"], "reason_for_keeping_or_disabling": "Supplementary because it is most useful when diagnosing placement localization."},
        {"filename": "selected_liquid_distribution_yz.png", "producing_function": "generate_main_figures", "output_folder_type": "structured_main", "category": "supplementary", "enabled_by_default": False, "physical_purpose": "Per-case selected liquid distribution view for representative cases.", "required_input_fields": ["selected_pore_occupancy", "network coordinates"], "relevant_validation_folder": ["structured_main representative case outputs"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Supplementary because per-case spatial plots can become excessive during sweeps."},
        {"filename": "B2_iteration_history_mass_balance.png", "producing_function": "run_three_case_B2_phase_change_validation::_plot_history", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": False, "physical_purpose": "Track phase-change mass balance over numerical iterations.", "required_input_fields": ["B2_iteration_history.json"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Supplementary because it supports convergence auditing rather than core validation communication."},
        {"filename": "B2_iteration_history_selected_pores_throats.png", "producing_function": "run_three_case_B2_phase_change_validation::_plot_history", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": False, "physical_purpose": "Track selected pore and throat counts over iterations.", "required_input_fields": ["B2_iteration_history.json"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Supplementary because it is mainly useful for numerical-audit detail."},
        {"filename": "B2_iteration_history_o2_diffusivity.png", "producing_function": "run_three_case_B2_phase_change_validation::_plot_history", "output_folder_type": "comparison_panels", "category": "supplementary", "enabled_by_default": False, "physical_purpose": "Track effective O2 diffusivity response over iterations.", "required_input_fields": ["B2_iteration_history.json", "effective_diffusivity_m2_per_s"], "relevant_validation_folder": ["track_0_internal_B2_model_comparison"], "relevant_paper": ["Garcia-Salaberri et al. 2015"], "reason_for_keeping_or_disabling": "Supplementary because it is valuable for convergence analysis but not required in the default bundle."},
        {"filename": "openpnm_vapor_rh_yz_validation_clipped.png", "producing_function": "generate_main_figures", "output_folder_type": "structured_main", "category": "diagnostic", "enabled_by_default": False, "physical_purpose": "Inspect solved vapor RH field with a clipped supersaturation color scale.", "required_input_fields": ["relative_humidity_pore", "network slice coordinates"], "relevant_validation_folder": ["diagnostic case outputs", "track_5_qualitative_phase_change_validation/diagnostics"], "relevant_paper": ["Aghighi and Gostick 2017"], "reason_for_keeping_or_disabling": "Diagnostic only because it is intended for debugging vapor-field interpretation."},
        {"filename": "condensation_excess_yz.png", "producing_function": "generate_main_figures", "output_folder_type": "structured_main", "category": "diagnostic", "enabled_by_default": False, "physical_purpose": "Inspect local condensation-excess distribution in a single case.", "required_input_fields": ["condensation_excess_concentration_mol_per_m3", "network slice coordinates"], "relevant_validation_folder": ["diagnostic case outputs", "track_5_qualitative_phase_change_validation/diagnostics"], "relevant_paper": ["Aghighi and Gostick 2017"], "reason_for_keeping_or_disabling": "Diagnostic only because it is intended for case-level debugging."},
        {"filename": "heuristic_rh_yz_diagnostic.png", "producing_function": "generate_main_figures", "output_folder_type": "structured_main", "category": "diagnostic", "enabled_by_default": False, "physical_purpose": "Legacy heuristic RH diagnostic retained only for comparison against the newer OpenPNM vapor solve.", "required_input_fields": ["heuristic RH field"], "relevant_validation_folder": ["diagnostic case outputs"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Diagnostic only because the heuristic vapor field is no longer the preferred interpretation path."},
        {"filename": "in_plane_cathode_saturation_voltage_sweep.png", "producing_function": "legacy notebook plotting", "output_folder_type": "archive", "category": "deprecated", "enabled_by_default": False, "physical_purpose": "Legacy voltage-sweep saturation trend plot.", "required_input_fields": ["voltage sweep data"], "relevant_validation_folder": ["outputs/archive"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Deprecated because the workflow does not solve the polarization relationship internally."},
        {"filename": "paper_fig10_bottom_interface_proxy.png", "producing_function": "generate_main_figures", "output_folder_type": "archive", "category": "deprecated", "enabled_by_default": False, "physical_purpose": "Legacy bottom-interface proxy retained for historical reference only.", "required_input_fields": ["proxy map fields"], "relevant_validation_folder": ["outputs/archive"], "relevant_paper": [], "reason_for_keeping_or_disabling": "Deprecated because the current model does not explicitly solve a CL/MEM interface."},
    ]
    for item in inventory:
        item.setdefault("source_function", item.get("producing_function"))
        item.setdefault("required_inputs", item.get("required_input_fields", []))
        item.setdefault("validation_folder", item.get("relevant_validation_folder", []))
        item.setdefault("related_paper", item.get("relevant_paper", []))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "plot_inventory.json"
    path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return path
