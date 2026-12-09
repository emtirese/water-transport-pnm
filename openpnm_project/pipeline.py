from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np

from .analysis import summarize_case, write_step_summary
from .config import (
    apply_model_choice_overrides,
    apply_xrm_overrides,
    ensure_supported_model_choices,
    load_main_config,
    resolve_model_route,
    resolve_oxygen_diagnostic,
    resolve_output_dir,
)
from .numerical_tolerances import NUMERICAL_TOLERANCES
from .geometry import build_geometry
from .diagnostics import (
    reduced_state_differences,
    snapshot_dry_predictor,
    snapshot_latent_corrected,
    snapshot_saturated_predictor,
)
from .plotting import generate_main_figures
from .plotting.main_figures import generate_sweep_summary_outputs
from .plotting.output_routing import reset_plot_output_dirs
from .reporting import augment_summary_with_reporting, build_case_parameter_audit, write_parameter_audit
from .steps.case_setup import setup_case
from .steps.diffusion import run_diffusion
from .steps.heat_transfer import solve_heat_transfer
from .steps.liquid_distribution import run_liquid_distribution
from .steps.network_creation import create_network
from .steps.numerical_setup import numerical_setup
from .steps.operating_point_boundary_conditions import derive_boundary_conditions
from .steps.operating_point_inputs import (
    apply_operating_point_to_config,
    load_operating_points,
    resolved_operating_point_from_config,
)
from .steps.relative_humidity import compute_relative_humidity
from .steps.reduced_nucleation import detect_reduced_nucleation, finalize_reduced_nucleation
from .steps.reduced_liquid_state import initialize_reduced_liquid_state, export_reduced_liquid_state
from .steps.reduced_latent_heat import reduced_latent_heat_source
from .steps.phase_state import initialize_phase_state
from .steps.interfacial_phase_change import apply_interfacial_phase_change
from .steps.reversible_clusters import update_reversible_clusters
from .steps.global_pseudotime import run_global_pseudotime
from .steps.vapor_diffusion import solve_vapor_diffusion
from .steps.xrm_comparison import compare_simulation_to_xrm, compute_simulation_liquid_metrics, load_xrm_data, write_xrm_outputs
from .visualization import save_diffusion_view, save_geometry_views, save_invasion_progress_gif, save_invasion_view


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = deepcopy(value)
    return base


def _plotting_config(config: dict[str, Any]) -> dict[str, bool]:
    defaults = {
        "fast_diagnostics_only": False,
        "save_core_single_case_plots": True,
        "save_debug_geometry_plots": False,
        "save_paper_analog_plots": True,
        "save_interface_proxy_plots": False,
        "save_voltage_sweep_plot": False,
        "save_animation": False,
        "save_sweep_summary_plots": True,
        "save_all_case_spatial_plots_in_sweep": False,
    }
    return {**defaults, **dict(config.get("plotting", {}))}


def _cleanup_case_plot_outputs(output_dir: Path) -> None:
    known_plot_files = [
        "step_geometry_xy.png",
        "step_geometry_yz.png",
        "step_invasion_yz.png",
        "selected_liquid_distribution_yz.png",
        "step_diffusion_yz.png",
        "invasion_percolation_progress.gif",
        "graphical_abstract_geometry_exact_from_code.png",
        "saturation_vs_pressure.png",
        "figure_7b_effective_diffusivity_vs_saturation.png",
        "figure_9_through_plane_slice.png",
        "heuristic_rh_yz_diagnostic.png",
        "openpnm_vapor_rh_yz_validation.png",
        "openpnm_vapor_rh_yz_validation_clipped.png",
        "condensation_excess_yz.png",
        "paper_fig10_bottom_interface_proxy.png",
        "paper_fig10_bottom_interface_proxy_layer_1.png",
        "paper_fig10_bottom_interface_proxy_layer_2.png",
        "figure_10_bottom_interface_maps.png",
        "figure_10_bottom_interface_maps_layer_1.png",
        "in_plane_cathode_saturation_voltage_sweep.png",
        "through_plane_saturation_profile.png",
        "under_rib_vs_under_channel_saturation_summary.png",
        "B2_iteration_history_mass_balance.png",
        "B2_iteration_history_condensation_change.png",
        "B2_iteration_history_selected_pores_throats.png",
        "fast_diagnostics_fields_yz.png",
        "fast_diagnostics_through_plane_profiles.png",
        "fast_diagnostics_balance.png",
        "step7_reduced_physics_yz.png",
        "step7_rh_pre_post_yz.png",
        "step7_eq16_nucleation_rate_yz.png",
        "step7_eq16_vs_eq17_rate.png",
        "step7_nucleation_fraction_through_plane.png",
        "step7_vapor_mass_balance.png",
        "fig8b_h2o_mole_fraction_yz.png",
        "fig8b_h2o_mole_fraction_xy.png",
        "fig8c_temperature_yz.png",
        "fig8c_temperature_xy.png",
        "fig9_relative_humidity_yz.png",
        "fig9_relative_humidity_xy.png",
        "h2o_mole_fraction_distribution_yz.png",
        "h2o_mole_fraction_distribution_xy.png",
        "temperature_distribution_yz.png",
        "temperature_distribution_xy.png",
        "relative_humidity_distribution_yz.png",
        "relative_humidity_distribution_xy.png",
        "condensation_interface_locations.png",
        "latent_heat_temperature_effect.png",
        "corrected_temperature_distribution.png",
        "fig8b_water_vapor_concentration_yz.png",
        "fig8d_persistent_liquid_clusters_yz.png",
    ]
    for name in known_plot_files:
        path = output_dir / name
        if path.exists():
            path.unlink()
    reset_plot_output_dirs(output_dir)


def _step_status(model_name: str, enabled: bool, mode: str, *, description: str, reason: str | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "enabled": enabled,
        "mode": mode,
        "skipped": not enabled,
        "description": description,
    }
    if reason is not None:
        payload["reason"] = reason
    return payload


def _as_scalar(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _as_scalar(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_scalar(item) for item in value]
    return value


def _is_close(
    a: Any,
    b: Any,
    *,
    rtol: float = NUMERICAL_TOLERANCES.result_comparison_relative,
    atol: float = NUMERICAL_TOLERANCES.result_comparison_absolute,
) -> bool:
    if a is None or b is None:
        return a is b
    return bool(np.isclose(float(a), float(b), rtol=rtol, atol=atol, equal_nan=True))


def _build_final_state(
    config: dict[str, Any],
    liquid_bundle: dict[str, Any],
    diffusion_bundle: dict[str, Any],
    simulation_liquid_metrics: dict[str, Any],
) -> dict[str, Any]:
    op_gen = liquid_bundle.get("operating_point_generation", {})
    interfacial_phase_change = liquid_bundle.get("interfacial_phase_change", {})
    network = liquid_bundle["network"]
    meta = liquid_bundle["meta"]
    pore_volume = np.asarray(network["pore.volume"], dtype=float)
    throat_volume = np.asarray(network["throat.volume"], dtype=float)
    phase_state = dict(liquid_bundle.get("phase_state", {}))
    persistent_map = str(liquid_bundle.get("water_map_source", "")) == "persistent_global_pseudotime"
    if persistent_map:
        pore_liquid_volume = np.asarray(phase_state["pore_liquid_volume_m3"], dtype=float)
        throat_liquid_volume = np.asarray(phase_state["throat_liquid_volume_m3"], dtype=float)
        pore_mask = pore_liquid_volume > NUMERICAL_TOLERANCES.liquid_volume_activity_m3
        throat_mask = throat_liquid_volume > NUMERICAL_TOLERANCES.liquid_volume_activity_m3
    else:
        pore_mask = np.asarray(liquid_bundle["selected_pore_occupancy"], dtype=bool)
        throat_mask = np.asarray(liquid_bundle["selected_throat_occupancy"], dtype=bool)
        pore_liquid_volume = pore_volume * pore_mask
        throat_liquid_volume = throat_volume * throat_mask
    conns = np.asarray(network["throat.conns"], dtype=int)
    total_void_volume = float(np.sum(pore_volume) + np.sum(throat_volume))
    selected_pore_volume = float(np.sum(pore_liquid_volume))
    selected_throat_volume = float(np.sum(throat_liquid_volume))
    selected_total_volume = float(selected_pore_volume + selected_throat_volume)
    selected_total_without_throats = float(selected_pore_volume)
    largest_selected_element_volume = 0.0
    selected_element_volumes = np.concatenate([pore_liquid_volume[pore_mask], throat_liquid_volume[throat_mask]])
    if selected_element_volumes.size:
        largest_selected_element_volume = float(np.max(selected_element_volumes))
    top_pores = np.asarray(meta["top_channel"], dtype=int)
    bottom_pores = np.asarray(meta["bottom_face"], dtype=int)
    top_connected = np.any(np.isin(conns, top_pores), axis=1)
    bottom_connected = np.any(np.isin(conns, bottom_pores), axis=1)
    blocked_throat_count = int(diffusion_bundle.get("blocked_throat_count", np.count_nonzero(throat_mask)))
    dry_bundle = liquid_bundle.get("dry_diffusion_bundle", {})
    dry_deff = dry_bundle.get("effective_diffusivity_m2_per_s")
    effective_deff = diffusion_bundle.get("effective_diffusivity_m2_per_s")
    normalized_deff = (
        float(effective_deff) / max(float(dry_deff), NUMERICAL_TOLERANCES.positive_denominator)
        if effective_deff is not None and dry_deff not in (None, 0, 0.0)
        else None
    )
    final_state = {
        "placement_model": op_gen.get("liquid_placement_model"),
        "water_map_source": liquid_bundle.get("water_map_source", "legacy_ip_proxy"),
        "legacy_ip_proxy_active": bool(liquid_bundle.get("legacy_ip_proxy_active", True)),
        "case_name": config["project"]["case_name"],
        "selected_pore_mask": pore_mask.astype(np.uint8),
        "selected_throat_mask": throat_mask.astype(np.uint8),
        "selected_pore_count": int(np.count_nonzero(pore_mask)),
        "selected_throat_count": int(np.count_nonzero(throat_mask)),
        "target_liquid_volume_m3": op_gen.get("target_liquid_volume_m3"),
        "target_liquid_volume_source": op_gen.get("target_liquid_volume_source"),
        "selected_pore_liquid_volume_m3": selected_pore_volume,
        "selected_throat_liquid_volume_m3": selected_throat_volume,
        "selected_total_liquid_volume_m3": selected_total_volume,
        "selected_total_liquid_volume_without_throats_m3": selected_total_without_throats,
        "liquid_volume_overshoot_m3": float(selected_total_volume - float(op_gen.get("target_liquid_volume_m3", 0.0))),
        "liquid_volume_overshoot_fraction": (
            float(selected_total_volume - float(op_gen.get("target_liquid_volume_m3", 0.0)))
            / max(float(op_gen.get("target_liquid_volume_m3", 0.0)), NUMERICAL_TOLERANCES.positive_denominator)
            if float(op_gen.get("target_liquid_volume_m3", 0.0)) > 0.0
            else 0.0
        ),
        "largest_selected_element_volume_m3": largest_selected_element_volume,
        "volume_definition_used": op_gen.get("volume_definition_used", "pore_plus_selected_throat_volume"),
        "saturation_volume_denominator_m3": total_void_volume,
        "mean_liquid_saturation": float(simulation_liquid_metrics["mean_liquid_saturation"]),
        "under_rib_liquid_saturation": float(simulation_liquid_metrics["under_rib_liquid_saturation"]),
        "under_channel_liquid_saturation": float(simulation_liquid_metrics["under_channel_liquid_saturation"]),
        "effective_diffusivity_m2_per_s": effective_deff,
        "normalized_effective_diffusivity": normalized_deff,
        "dry_effective_diffusivity_m2_per_s": dry_deff,
        "generated_water_rate_mol_per_s": liquid_bundle["vapor_diffusion"].get("generated_water_rate_mol_per_s"),
        "vapor_outlet_rate_mol_per_s": liquid_bundle["vapor_diffusion"].get("vapor_outlet_rate_mol_per_s"),
        "total_condensation_rate_mol_per_s": op_gen.get("total_condensation_rate_mol_per_s"),
        "step_5_interfacial_phase_change_rate_mol_per_s": interfacial_phase_change.get(
            "total_interfacial_phase_change_rate_mol_per_s"
        ),
        "step_5_interfacial_condensation_rate_mol_per_s": interfacial_phase_change.get(
            "total_condensation_rate_mol_per_s"
        ),
        "step_5_interfacial_evaporation_rate_mol_per_s": interfacial_phase_change.get(
            "total_evaporation_rate_mol_per_s"
        ),
        "step_5_latent_heat_rate_w": interfacial_phase_change.get("total_latent_heat_rate_w"),
        "step_5_phase_mass_balance_error_mol_per_s": interfacial_phase_change.get(
            "phase_change_mass_balance_error_mol_per_s"
        ),
        "step_5_active_interface_throat_count": interfacial_phase_change.get("active_interface_throat_count"),
        "phase_change_mass_balance_error_mol_per_s": op_gen.get("phase_change_mass_balance_error_mol_per_s"),
        "phase_change_mass_balance_converged": op_gen.get("phase_change_mass_balance_converged"),
        "phase_change_field_change_converged": op_gen.get("phase_change_field_change_converged"),
        "phase_change_liquid_selection_converged": op_gen.get("phase_change_liquid_selection_converged"),
        "phase_change_throat_selection_converged": op_gen.get("phase_change_throat_selection_converged"),
        "phase_change_practically_converged": op_gen.get("phase_change_practically_converged"),
        "phase_change_converged": op_gen.get("phase_change_converged"),
        "capillary_pressure_model_active": op_gen.get("capillary_pressure_model_active"),
        "capillary_pressure_model_fallback_used": op_gen.get("capillary_pressure_model_fallback_used"),
        "ip_seed_mode": op_gen.get("ip_seed_mode"),
        "throat_blocking_rule": op_gen.get("throat_blocking_rule"),
        "gas_conductance_reduction_factor": diffusion_bundle.get(
            "gas_conductance_reduction_factor",
            op_gen.get("gas_conductance_reduction_factor"),
        ),
        "absolute_solver_conductance_floor": diffusion_bundle.get(
            "absolute_solver_conductance_floor",
            diffusion_bundle.get("solver_absolute_conductance_floor"),
        ),
        "absolute_solver_floor_used": diffusion_bundle.get(
            "absolute_solver_floor_used",
            diffusion_bundle.get("solver_floor_applied"),
        ),
        "blocked_conductance_model": diffusion_bundle.get("blocked_conductance_model"),
        "air_pore_diffusivity_m2_per_s": diffusion_bundle.get("air_pore_diffusivity_m2_per_s"),
        "air_throat_diffusivity_m2_per_s": diffusion_bundle.get("air_throat_diffusivity_m2_per_s"),
        "diffusivity_source": diffusion_bundle.get("diffusivity_source"),
        "diffusivity_field_assumption": diffusion_bundle.get("diffusivity_field_assumption"),
        "throat_volume_counted_in_saturation": op_gen.get("throat_volume_counted_in_saturation"),
        "throat_volume_counted_in_target": op_gen.get("throat_volume_counted_in_target"),
        "volume_cap_enforced": op_gen.get("volume_cap_enforced"),
        "persistence_added_volume_m3": op_gen.get("persistence_added_volume_m3"),
        "blocked_throat_count": blocked_throat_count,
        "fraction_of_all_throats_blocked": float(blocked_throat_count / max(network.Nt, 1)),
        "fraction_of_top_channel_connected_throats_blocked": float(
            np.count_nonzero(throat_mask & top_connected) / max(np.count_nonzero(top_connected), 1)
        ),
        "fraction_of_bottom_connected_throats_blocked": float(
            np.count_nonzero(throat_mask & bottom_connected) / max(np.count_nonzero(bottom_connected), 1)
        ),
        "O2_conductance_before_blockage_sum": diffusion_bundle.get("O2_conductance_before_blockage_sum"),
        "O2_conductance_after_blockage_sum": diffusion_bundle.get("O2_conductance_after_blockage_sum"),
        "solver_floor_applied": diffusion_bundle.get("solver_floor_applied"),
        "solver_floor_applied_blocked_throat_count": diffusion_bundle.get("solver_floor_applied_blocked_throat_count"),
        "summary_matches_final_iteration": None,
        "root_summary_matches_model_summary": None,
        "final_case_summary_matches_model_summary": None,
        "final_state_consistency_passed": None,
        "model_acceptance_status": (
            "physically_accepted"
            if bool(op_gen.get("phase_change_mass_balance_converged", False))
            and bool(op_gen.get("phase_change_practically_converged", False))
            else "numerically_stable_only"
        ),
    }
    return final_state


def _check_final_state_consistency(
    final_state: dict[str, Any],
    op_gen: dict[str, Any],
    summary: dict[str, Any],
) -> dict[str, bool]:
    history = list(op_gen.get("phase_change_iteration_history", []))
    last = history[-1] if history else {}
    summary_matches_final_iteration = all(
        [
            _is_close(final_state["selected_pore_count"], last.get("selected_pore_count"), atol=0.0),
            _is_close(final_state["selected_throat_count"], last.get("selected_throat_count"), atol=0.0),
            _is_close(final_state["mean_liquid_saturation"], last.get("mean_liquid_saturation")),
            _is_close(final_state["effective_diffusivity_m2_per_s"], last.get("effective_diffusivity_m2_per_s")),
            _is_close(final_state["selected_total_liquid_volume_m3"], last.get("selected_total_liquid_volume_m3")),
            _is_close(final_state["target_liquid_volume_m3"], last.get("target_liquid_volume_m3")),
        ]
    ) if last else True
    final_case_summary_matches_model_summary = all(
        [
            _is_close(final_state["selected_pore_count"], summary.get("selected_pore_count"), atol=0.0),
            _is_close(final_state["selected_throat_count"], summary.get("selected_throat_count"), atol=0.0),
            _is_close(final_state["mean_liquid_saturation"], summary.get("mean_liquid_saturation")),
            _is_close(final_state["effective_diffusivity_m2_per_s"], summary.get("effective_diffusivity_m2_per_s")),
            _is_close(final_state["selected_total_liquid_volume_m3"], summary.get("selected_total_liquid_volume_m3")),
            _is_close(final_state["target_liquid_volume_m3"], summary.get("target_liquid_volume_m3")),
        ]
    )
    final_state_consistency_passed = bool(summary_matches_final_iteration and final_case_summary_matches_model_summary)
    return {
        "summary_matches_final_iteration": summary_matches_final_iteration,
        "final_case_summary_matches_model_summary": final_case_summary_matches_model_summary,
        "final_state_consistency_passed": final_state_consistency_passed,
    }


def _write_diagnostic_fields_npz(
    output_dir: Path,
    bundle: dict[str, Any],
) -> Path:
    diffusion_bundle = bundle["diffusion_bundle"]
    meta = diffusion_bundle["meta"]
    geom = meta["geometry"]
    relative_humidity_bundle = bundle.get("relative_humidity_bundle", {})
    npz_path = output_dir / "diagnostic_fields.npz"
    reduced_step7 = str(bundle.get("model_mode", "")) == "reduced_aghighi_2017"
    if reduced_step7:
        vapor = dict(diffusion_bundle.get("vapor_diffusion", {}))
        nucleation = dict(diffusion_bundle.get("reduced_nucleation", vapor.get("reduced_nucleation", {})))
        n_pores = diffusion_bundle["network"].Np
        zeros = np.zeros(n_pores, dtype=float)
        reduced_states = bundle.get("reduced_diagnostic_states") or {}
        saturated_predictor = dict(reduced_states.get("saturated_predictor", {}))
        np.savez_compressed(
            npz_path,
            Ix=np.asarray(meta["Ix"], dtype=int), Iy=np.asarray(meta["Iy"], dtype=int), Iz=np.asarray(meta["Iz"], dtype=int),
            x_user=np.asarray(meta["x_user"], dtype=float), y_user=np.asarray(meta["y_user"], dtype=float), z_user=np.asarray(meta["z_user"], dtype=float),
            temperature_k=np.asarray(diffusion_bundle.get("heat_transfer", {}).get("pore_temperature_k", np.full(n_pores, np.nan)), dtype=float),
            h2o_vapor_mole_fraction=np.asarray(vapor.get("pore.h2o_vapor_mole_fraction", np.full(n_pores, np.nan)), dtype=float),
            h2o_vapor_concentration_mol_per_m3=np.asarray(vapor.get("pore.h2o_vapor_concentration", np.full(n_pores, np.nan)), dtype=float),
            pre_nucleation_relative_humidity=np.asarray(nucleation.get("pre_nucleation_relative_humidity", np.full(n_pores, np.nan)), dtype=float),
            post_eq17_relative_humidity=np.asarray(relative_humidity_bundle.get("pore_relative_humidity", np.full(n_pores, np.nan)), dtype=float),
            nucleation_candidate=np.asarray(nucleation.get("pore.nucleation_candidate", zeros), dtype=np.uint8),
            nucleation_site=np.asarray(nucleation.get("pore.nucleation_site", zeros), dtype=np.uint8),
            eq16_nucleation_rate_mol_per_s=np.asarray(nucleation.get("pore.eq16_nucleation_rate_change_mol_per_s", zeros), dtype=float),
            eq17_liquid_phase_change_rate_mol_per_s=np.asarray(vapor.get("pore.liquid_phase_change_rate_mol_per_s", zeros), dtype=float),
            initial_latent_heat_source_w=np.asarray(saturated_predictor.get("latent_heat_source_w", zeros), dtype=float),
            condensation_rate_mol_per_s=np.asarray(vapor.get("pore.condensation_rate_mol_per_s", zeros), dtype=float),
            evaporation_rate_mol_per_s=np.asarray(vapor.get("pore.evaporation_rate_mol_per_s", zeros), dtype=float),
            channel_width_m=float(geom["channel_width_m"]), rib_width_m=float(geom["rib_width_m"]), gdl_thickness_m=float(geom["gdl_thickness_m"]),
            liquid_state_note=np.asarray("No physical liquid saturation, occupancy, inventory, or cluster state is exported at reduced Step 7."),
        )
        return npz_path
    np.savez_compressed(
        npz_path,
        Ix=np.asarray(meta["Ix"], dtype=int),
        Iy=np.asarray(meta["Iy"], dtype=int),
        Iz=np.asarray(meta["Iz"], dtype=int),
        x_user=np.asarray(meta["x_user"], dtype=float),
        y_user=np.asarray(meta["y_user"], dtype=float),
        z_user=np.asarray(meta["z_user"], dtype=float),
        relative_humidity_pore=np.asarray(
            relative_humidity_bundle.get(
                "pore_relative_humidity",
                diffusion_bundle.get("local_relative_humidity_pore", np.zeros(diffusion_bundle["network"].Np)),
            ),
            dtype=float,
        ),
        condensation_excess_concentration_mol_per_m3=np.asarray(
            diffusion_bundle.get(
                "local_condensation_excess_concentration_pore",
                np.zeros(diffusion_bundle["network"].Np),
            ),
            dtype=float,
        ),
        condensation_excess_mol=np.asarray(
            diffusion_bundle.get("local_condensation_excess_mol_pore", np.zeros(diffusion_bundle["network"].Np)),
            dtype=float,
        ),
        condensation_candidate=np.asarray(
            diffusion_bundle.get("local_condensation_candidate_pore", np.zeros(diffusion_bundle["network"].Np)),
            dtype=np.uint8,
        ),
        condensation_rate_mol_per_s=np.asarray(
            diffusion_bundle.get("local_condensation_rate_pore", np.zeros(diffusion_bundle["network"].Np)),
            dtype=float,
        ),
        condensed_water_mol=np.asarray(
            diffusion_bundle.get("local_condensed_water_mol_pore", np.zeros(diffusion_bundle["network"].Np)),
            dtype=float,
        ),
        capillary_accessibility_pore=np.asarray(
            diffusion_bundle.get("local_capillary_accessibility_pore", np.zeros(diffusion_bundle["network"].Np)),
            dtype=float,
        ),
        combined_ip_score_pore=np.asarray(
            diffusion_bundle.get("local_combined_ip_score_pore", np.zeros(diffusion_bundle["network"].Np)),
            dtype=float,
        ),
        ip_seed_mask_pore=np.asarray(
            diffusion_bundle.get("local_ip_seed_mask_pore", np.zeros(diffusion_bundle["network"].Np)),
            dtype=np.uint8,
        ),
        pore_invasion_sequence=np.asarray(
            diffusion_bundle.get("local_pore_invasion_sequence", np.full(diffusion_bundle["network"].Np, -1.0)),
            dtype=float,
        ),
        throat_invasion_sequence=np.asarray(
            diffusion_bundle.get("local_throat_invasion_sequence", np.full(diffusion_bundle["network"].Nt, -1.0)),
            dtype=float,
        ),
        selected_pore_occupancy=np.asarray(
            diffusion_bundle.get("selected_pore_occupancy", np.zeros(diffusion_bundle["network"].Np)),
            dtype=np.uint8,
        ),
        selected_throat_occupancy=np.asarray(
            diffusion_bundle.get("selected_throat_occupancy", np.zeros(diffusion_bundle["network"].Nt)),
            dtype=np.uint8,
        ),
        pore_occupancy=np.asarray(diffusion_bundle["pore_occupancy"], dtype=np.uint8),
        liquid_placement_model=np.asarray(
            diffusion_bundle.get("operating_point_generation", {}).get("liquid_placement_model", "unknown")
        ),
        capillary_pressure_model=np.asarray(
            diffusion_bundle.get("operating_point_generation", {}).get("capillary_pressure_model", "unknown")
        ),
        ip_seed_mode=np.asarray(
            diffusion_bundle.get("operating_point_generation", {}).get("ip_seed_mode", "unknown")
        ),
        channel_width_m=float(geom["channel_width_m"]),
        rib_width_m=float(geom["rib_width_m"]),
        gdl_thickness_m=float(geom["gdl_thickness_m"]),
    )
    return npz_path


def _dry_diffusion_placeholder(case_bundle: dict[str, Any]) -> dict[str, Any]:
    network = case_bundle["network"]
    pore_occupancy = np.asarray(case_bundle.get("selected_pore_occupancy", np.zeros(network.Np)), dtype=np.uint8)
    throat_occupancy = np.asarray(case_bundle.get("selected_throat_occupancy", np.zeros(network.Nt)), dtype=np.uint8)
    return {
        **case_bundle,
        "selected_pressure_pa": 0.0,
        "pore_occupancy": pore_occupancy,
        "throat_occupancy": throat_occupancy,
        "concentration": None,
        "effective_diffusivity_m2_per_s": None,
        "skipped": True,
        "description": "Oxygen diffusion skipped because the model choice disabled it.",
    }


def _persistent_water_map_bundle(
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    pseudotime_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Expose the Step-7.4 state as the sole active liquid map for Step 7.5.

    This deliberately bypasses ``run_liquid_distribution`` and its legacy
    global-IP proxy.  Binary occupancies are supplied only where an existing
    transport API requires them; all saturation metrics retain the conserved
    partial pore/throat liquid volumes from the persistent state.
    """
    state = pseudotime_bundle["persistent_cluster_state"]
    network = case_bundle["network"]
    pore_volume = np.asarray(network["pore.volume"], dtype=float)
    throat_volume = np.asarray(network["throat.volume"], dtype=float)
    pore_liquid = np.asarray(state["pore_liquid_volume_m3"], dtype=float)
    throat_liquid = np.asarray(state["throat_liquid_volume_m3"], dtype=float)
    tolerance = NUMERICAL_TOLERANCES.liquid_volume_activity_m3
    pore_mask = pore_liquid > tolerance
    throat_mask = throat_liquid > tolerance
    total_liquid = float(np.sum(pore_liquid) + np.sum(throat_liquid))
    total_void = float(np.sum(pore_volume) + np.sum(throat_volume))
    phase_state = {
        **dict(pseudotime_bundle["phase_state"]),
        "pore_liquid_volume_m3": pore_liquid,
        "throat_liquid_volume_m3": throat_liquid,
        "pore_liquid_saturation": pore_liquid / np.maximum(pore_volume, NUMERICAL_TOLERANCES.positive_denominator),
        "throat_liquid_saturation": throat_liquid / np.maximum(throat_volume, NUMERICAL_TOLERANCES.positive_denominator),
        "pore_liquid_mask": pore_mask,
        "throat_liquid_mask": throat_mask,
        "pore_cluster_id": np.asarray(state["pore_cluster_id"], dtype=int),
        "throat_cluster_id": np.asarray(state["throat_cluster_id"], dtype=int),
        "water_map_source": "persistent_global_pseudotime",
    }
    return {
        **case_bundle,
        "sample_pressure_pa": 0.0,
        "boundary_conditions": boundary_conditions,
        "selected_pore_occupancy": pore_mask.astype(np.uint8),
        "selected_throat_occupancy": throat_mask.astype(np.uint8),
        "persistent_pore_liquid_volume_m3": pore_liquid,
        "persistent_throat_liquid_volume_m3": throat_liquid,
        "persistent_pore_liquid_saturation": phase_state["pore_liquid_saturation"],
        "persistent_throat_liquid_saturation": phase_state["throat_liquid_saturation"],
        "phase_state": phase_state,
        "operating_point_generation": {
            "liquid_placement_model": "persistent_global_pseudotime",
            "selected_pore_liquid_volume_m3": float(np.sum(pore_liquid)),
            "selected_throat_liquid_volume_m3": float(np.sum(throat_liquid)),
            "selected_total_liquid_volume_m3": total_liquid,
            "selected_total_liquid_volume_without_throats_m3": float(np.sum(pore_liquid)),
            "mean_liquid_saturation": float(total_liquid / max(total_void, NUMERICAL_TOLERANCES.positive_denominator)),
            "target_liquid_volume_m3": total_liquid,
            "target_liquid_volume_source": "persistent_global_pseudotime",
            "volume_definition_used": "persistent_pore_plus_throat_liquid_volume",
            "saturation_volume_denominator_m3": total_void,
            "throat_volume_counted_in_saturation": True,
            "throat_volume_counted_in_target": True,
            "selected_pore_count": int(np.count_nonzero(pore_mask)),
            "selected_throat_count": int(np.count_nonzero(throat_mask)),
            "selected_invaded_liquid_volume_m3": total_liquid,
            "available_invaded_liquid_volume_m3": total_liquid,
            "liquid_volume_balance_error_m3": float(state["invariants"]["global_volume_residual_m3"]),
            "water_map_source": "persistent_global_pseudotime",
            "legacy_ip_proxy_active": False,
        },
        "water_map_source": "persistent_global_pseudotime",
        "legacy_ip_proxy_active": False,
        "description": "Step 7.5 active water map from the conservative Step-7.4 persistent cluster state; legacy global IP is diagnostic-only.",
    }


def _reduced_aghighi_2017_placeholder_water_map_bundle(
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    phase_state: dict[str, Any],
) -> dict[str, Any]:
    """Return the intentionally dry placeholder map for the reduced route.

    This remains a routing boundary rather than a liquid-placement model.
    Reduced-model Eq. 16 nucleation, Eq. 17 equilibrium-interface phase-change
    rates, and wet/dry vapor topology are active, while physical liquid-volume
    inventory, cluster evolution, invasion percolation, and pseudo-time remain
    deferred.  Network creation, OpenPNM phases, vapor transport, heat
    conduction, operating-point sources, and diagnostics remain shared.
    """
    network = case_bundle["network"]
    pore_occupancy = np.zeros(network.Np, dtype=np.uint8)
    throat_occupancy = np.zeros(network.Nt, dtype=np.uint8)
    zero_phase_state = {
        **dict(phase_state),
        "pore_liquid_saturation": np.zeros(network.Np, dtype=float),
        "pore_liquid_volume_m3": np.zeros(network.Np, dtype=float),
        "throat_liquid_volume_m3": np.zeros(network.Nt, dtype=float),
        "pore_liquid_mask": np.zeros(network.Np, dtype=bool),
        "throat_liquid_mask": np.zeros(network.Nt, dtype=bool),
        "water_map_source": "reduced_aghighi_2017_placeholder",
    }
    return {
        **case_bundle,
        "sample_pressure_pa": 0.0,
        "boundary_conditions": boundary_conditions,
        "selected_pore_occupancy": pore_occupancy,
        "selected_throat_occupancy": throat_occupancy,
        "phase_state": zero_phase_state,
        "operating_point_generation": {
            **_inactive_operating_point_generation(boundary_conditions),
            "liquid_placement_model": "reduced_aghighi_2017_placeholder",
            "selected_pore_liquid_volume_m3": 0.0,
            "selected_throat_liquid_volume_m3": 0.0,
            "selected_total_liquid_volume_m3": 0.0,
            "selected_total_liquid_volume_without_throats_m3": 0.0,
            "mean_liquid_saturation": 0.0,
            "target_liquid_volume_m3": 0.0,
            "target_liquid_volume_source": "reduced_route_placeholder",
            "volume_definition_used": "no_liquid_placement_yet",
            "saturation_volume_denominator_m3": float(
                np.sum(network["pore.volume"]) + np.sum(network["throat.volume"])
            ),
            "selected_pore_count": 0,
            "selected_throat_count": 0,
            "water_map_source": "reduced_aghighi_2017_placeholder",
            "legacy_ip_proxy_active": False,
        },
        "water_map_source": "reduced_aghighi_2017_placeholder",
        "legacy_ip_proxy_active": False,
        "model_route": "reduced_aghighi_2017",
        "description": (
            "Reduced Aghighi-Gostick 2017 route: heat/vapor transport, strict Eq. 16 nucleation, "
            "Eq. 17 equilibrium-interface phase-change rates, and wet/dry vapor topology are active; "
            "physical liquid-volume inventory, cluster evolution, pseudo-time, and IP remain deferred."
        ),
    }


def _write_phase_change_iteration_outputs(
    output_dir: Path,
    liquid_bundle: dict[str, Any],
    *,
    write_plots: bool = True,
) -> dict[str, Path] | None:
    op_gen = liquid_bundle.get("operating_point_generation")
    if not isinstance(op_gen, dict):
        return None
    history = list(op_gen.get("phase_change_iteration_history", []))
    if not history:
        return None

    csv_path = output_dir / "B2_iteration_history.csv"
    json_path = output_dir / "B2_iteration_history.json"
    fieldnames = [
        "iteration",
        "generated_water_rate_mol_per_s",
        "vapor_outlet_rate_mol_per_s",
        "total_condensation_rate_mol_per_s",
        "phase_change_mass_balance_error_mol_per_s",
        "phase_change_mass_balance_relative_error",
        "n_gen",
        "n_out",
        "n_cond",
        "mass_balance_error",
        "relative_change_n_cond",
        "max_change_condensation_rate",
        "relative_field_change_condensation_rate",
        "L1_relative_change_condensation_rate",
        "L2_relative_change_condensation_rate",
        "max_abs_change_condensation_rate",
        "max_rel_change_condensation_rate",
        "mean_abs_change_condensation_rate",
        "percentile_95_abs_change_condensation_rate",
        "percentile_99_abs_change_condensation_rate",
        "active_pore_count_for_field_convergence",
        "active_field_L1_relative_change",
        "active_field_L2_relative_change",
        "selected_pore_count",
        "selected_throat_count",
        "selected_total_liquid_volume_m3",
        "target_liquid_volume_m3",
        "changed_selected_pore_count",
        "changed_selected_throat_count",
        "fraction_selected_pores_changed",
        "fraction_selected_throats_changed",
        "mean_liquid_saturation",
        "under_rib_liquid_saturation",
        "under_channel_liquid_saturation",
        "selected_to_all_condensation_ratio",
        "fraction_of_selected_pores_in_top25_condensation",
        "fraction_of_top25_condensation_pores_selected",
        "selected_liquid_condensation_correlation",
        "effective_diffusivity_m2_per_s",
        "relative_change_effective_diffusivity",
    ]
    import csv

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({key: row.get(key) for key in fieldnames})
    json_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    if not write_plots:
        return {
            "history_csv": csv_path,
            "history_json": json_path,
        }

    iterations = np.asarray([int(item["iteration"]) for item in history], dtype=int)
    mass_balance_error = np.asarray([float(item["mass_balance_error"]) for item in history], dtype=float)
    relative_change = np.asarray(
        [np.nan if item.get("relative_change_n_cond") is None else float(item["relative_change_n_cond"]) for item in history],
        dtype=float,
    )
    max_change = np.asarray([float(item["max_change_condensation_rate"]) for item in history], dtype=float)
    relative_field_change = np.asarray(
        [
            np.nan if item.get("relative_field_change_condensation_rate") is None else float(item["relative_field_change_condensation_rate"])
            for item in history
        ],
        dtype=float,
    )

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.plot(iterations, mass_balance_error, marker="o", linewidth=1.8, color="#2E86AB")
    ax.set_title("B2 iteration history: mass balance")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("n_gen - n_out - n_cond / mol s$^{-1}$")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    mass_plot = output_dir / "B2_iteration_history_mass_balance.png"
    fig.savefig(mass_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    if np.any(np.isfinite(relative_change)):
        ax.plot(iterations, relative_change, marker="o", linewidth=1.8, color="#D1495B", label="Relative change n_cond")
    if np.any(np.isfinite(relative_field_change)):
        ax.plot(
            iterations,
            relative_field_change,
            marker="s",
            linewidth=1.6,
            color="#3CAEA3",
            label="Relative field change",
        )
    else:
        ax.plot(iterations, max_change, marker="s", linewidth=1.6, color="#3CAEA3", label="Max change condensation rate")
    ax.set_title("B2 iteration history: condensation change")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Change metric")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    change_plot = output_dir / "B2_iteration_history_condensation_change.png"
    fig.savefig(change_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)

    selected_pore_count = np.asarray(
        [0.0 if item.get("selected_pore_count") is None else float(item["selected_pore_count"]) for item in history],
        dtype=float,
    )
    selected_throat_count = np.asarray(
        [0.0 if item.get("selected_throat_count") is None else float(item["selected_throat_count"]) for item in history],
        dtype=float,
    )
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(iterations, selected_pore_count, marker="o", linewidth=1.8, color="#2E86AB", label="Selected pores")
    ax.plot(iterations, selected_throat_count, marker="s", linewidth=1.6, color="#F18F01", label="Selected throats")
    ax.set_title("B2 iteration history: selected pores and throats")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Count")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    selection_plot = output_dir / "B2_iteration_history_selected_pores_throats.png"
    fig.savefig(selection_plot, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "history_csv": csv_path,
        "history_json": json_path,
        "mass_balance_plot": mass_plot,
        "condensation_change_plot": change_plot,
        "selected_pores_throats_plot": selection_plot,
    }


def _inactive_operating_point_generation(boundary_conditions: dict[str, Any]) -> dict[str, Any]:
    return {
        "cell_voltage_v": boundary_conditions.get("cell_voltage_v"),
        "current_density_a_per_m2": boundary_conditions.get("current_density_a_per_m2"),
        "water_generation_molar_flux_mol_per_m2_s": boundary_conditions.get("water_generation_molar_flux_mol_per_m2_s"),
        "water_generation_mass_flux_kg_per_m2_s": boundary_conditions.get("water_generation_mass_flux_kg_per_m2_s"),
        "target_saturation": None,
        "condensation_fraction_mean": None,
        "sample_pressure_pa": 0.0,
        "transport_penalty": None,
        "skipped": True,
    }


def run_main_case_stepwise(
    config_path: str | Path,
    *,
    operating_point_override: dict[str, Any] | None = None,
    config_overrides: dict[str, Any] | None = None,
    model_choice_overrides: dict[str, dict[str, Any]] | None = None,
    xrm_enabled_override: bool | None = None,
    xrm_input_path_override: str | None = None,
    xrm_input_type_override: str | None = None,
    enable_case_plots: bool = True,
    network_factory: Callable | None = None,
) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = load_main_config(config_path)
    project_root = config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    if config_overrides is not None:
        config = _deep_update(config, deepcopy(config_overrides))
    if operating_point_override is not None:
        config = apply_operating_point_to_config(config, operating_point_override)
    config = apply_xrm_overrides(
        config,
        enabled=xrm_enabled_override,
        input_path=xrm_input_path_override,
        input_type=xrm_input_type_override,
    )
    effective_model_choice_overrides = deepcopy(model_choice_overrides or {})
    if xrm_enabled_override is True and "xrm_comparison" not in effective_model_choice_overrides:
        effective_model_choice_overrides["xrm_comparison"] = {"enabled": True, "mode": "simple_metrics"}
    elif xrm_enabled_override is False and "xrm_comparison" not in effective_model_choice_overrides:
        effective_model_choice_overrides["xrm_comparison"] = {"enabled": False}
    config = apply_model_choice_overrides(config, effective_model_choice_overrides or None)
    config["_project_root"] = str(project_root)
    model_choices = ensure_supported_model_choices(config)
    liquid_model = resolve_model_route(config)
    oxygen_diagnostic = resolve_oxygen_diagnostic(config)
    operating_point_input = resolved_operating_point_from_config(config)
    output_dir = resolve_output_dir(project_root, config["output"]["directory"], config["project"]["case_name"])

    geometry = build_geometry(config, project_root=project_root)
    setup = numerical_setup(config, geometry)
    # A supplied geometry factory allows deterministic dimensional diagnostics
    # to use this exact transport/coupling route. The default is unchanged.
    network_bundle = (create_network if network_factory is None else network_factory)(config, geometry, setup)

    bc = derive_boundary_conditions(config)
    case_bundle = setup_case(config, network_bundle)
    case_bundle["oxygen_concentration_inlet"] = bc["oxygen_concentration_inlet_mol_per_m3"]
    case_bundle["oxygen_concentration_outlet"] = bc["oxygen_concentration_outlet_mol_per_m3"]
    case_bundle["water_source_mode"] = bc["water_source_mode"]
    case_bundle["boundary_conditions"] = bc
    case_bundle["model_choices"] = deepcopy(model_choices)
    case_bundle["model_route"] = dict(liquid_model)
    reduced_diagnostic_states: dict[str, Any] | None = None
    reduced_solver_call_count = {"heat": 0, "vapor": 0}

    heat_choice = model_choices["heat_transfer"]
    if heat_choice["enabled"]:
        heat_bundle = solve_heat_transfer(config, case_bundle, bc)
        if liquid_model["active_mode"] == "reduced_aghighi_2017":
            reduced_solver_call_count["heat"] += 1
        # The reduced stagnant-film transport formulation uses the current
        # Fourier temperature field to update its H2O vapor property before
        # its subsequent OpenPNM Fickian solve.
        if liquid_model["active_mode"] == "reduced_aghighi_2017":
            case_bundle["latest_fourier_temperature_field_k"] = np.asarray(
                heat_bundle.get("pore_temperature_k", np.full(network_bundle["network"].Np, bc["temperature_k"])),
                dtype=float,
            )
    else:
        heat_bundle = _step_status(
            "heat_transfer",
            False,
            str(heat_choice["mode"]),
            description="Heat-transfer step skipped; the workflow keeps the operating-point temperature.",
        )

    vapor_choice = model_choices["vapor_diffusion"]
    if vapor_choice["enabled"]:
        vapor_bundle = solve_vapor_diffusion(
            config,
            case_bundle,
            bc,
            **(
                {"wet_pore_mask": np.zeros(network_bundle["network"].Np, dtype=bool)}
                if liquid_model["active_mode"] == "reduced_aghighi_2017"
                else {}
            ),
        )
        if liquid_model["active_mode"] == "reduced_aghighi_2017":
            reduced_solver_call_count["vapor"] += 1
    else:
        vapor_bundle = _step_status(
            "vapor_diffusion",
            False,
            str(vapor_choice["mode"]),
            description="Vapor-diffusion step skipped by model choice.",
        )

    rh_choice = model_choices["relative_humidity"]
    if rh_choice["enabled"]:
        relative_humidity_bundle = compute_relative_humidity(config, case_bundle, bc, vapor_bundle, heat_bundle)
    else:
        relative_humidity_bundle = _step_status(
            "relative_humidity",
            False,
            str(rh_choice["mode"]),
            description="Relative-humidity reconstruction skipped by model choice.",
        )

    reduced_nucleation_bundle = None
    reduced_liquid_state = None
    reduced_latent_heat_bundle = None
    if (
        liquid_model["active_mode"] == "reduced_aghighi_2017"
        and str(config.get("reduced_vapor_transport", {}).get("formulation", "stagnant_film_log_xb")).strip().lower()
        == "stagnant_film_log_xb"
        and rh_choice["enabled"]
        and vapor_choice["enabled"]
    ):
        n_reduced_pores = network_bundle["network"].Np
        # State 1 snapshot follows the existing dry vapor/RH solve and is
        # deliberately taken before Eq. 16 sites are made saturated.
        reduced_diagnostic_states = {
            "dry_predictor": snapshot_dry_predictor(
                heat_bundle, vapor_bundle, relative_humidity_bundle, n_pores=n_reduced_pores
            )
        }
        # Eq. 16 always starts from the dry Step-4/6 state.  The strict
        # candidate mask is then passed to the existing Eq. 17 solver; no
        # finite liquid inventory or capillary state is created here.
        reduced_nucleation_bundle = detect_reduced_nucleation(case_bundle, relative_humidity_bundle, vapor_bundle)
        sites = np.asarray(reduced_nucleation_bundle["pore.nucleation_site"], dtype=bool)
        # First Eq.-17 solve uses the predictor Fourier field.  Its signed
        # rate becomes q_lat = n_dot_liq*Delta_h_vap for one corrected Fourier
        # solve.  This deliberately is not a Picard/fixed-topology loop.
        vapor_bundle = solve_vapor_diffusion(config, case_bundle, bc, wet_pore_mask=sites)
        reduced_solver_call_count["vapor"] += 1
        relative_humidity_bundle = compute_relative_humidity(config, case_bundle, bc, vapor_bundle, heat_bundle)
        # State 2 uses the *same* T^(0), with only the existing saturated
        # Eq. 16/Eq. 17 vapor topology applied.
        reduced_diagnostic_states["saturated_predictor"] = snapshot_saturated_predictor(
            heat_bundle, vapor_bundle, relative_humidity_bundle, reduced_nucleation_bundle, n_pores=n_reduced_pores
        )
        if heat_choice["enabled"]:
            reduced_latent_heat_bundle = reduced_latent_heat_source(
                config,
                vapor_bundle["pore.liquid_phase_change_rate_mol_per_s"],
                n_pores=network_bundle["network"].Np,
                active_interface_mask=reduced_diagnostic_states["saturated_predictor"]["eq17_interface_mask"],
            )
            reduced_latent_heat_bundle["predictor_phase_change_rate_mol_per_s"] = np.asarray(
                vapor_bundle["pore.liquid_phase_change_rate_mol_per_s"], dtype=float
            ).copy()
            # Retain already-solved predictor fields for reporting only.  RH
            # is the dry pre-nucleation field used by Eq. 16, so its RH>1
            # pattern remains visible rather than being overwritten by the
            # subsequent saturated-interface constraint.
            reduced_latent_heat_bundle["pore.predictor_temperature_k"] = np.asarray(
                heat_bundle["pore_temperature_k"], dtype=float
            ).copy()
            reduced_latent_heat_bundle["pore.predictor_relative_humidity"] = np.asarray(
                reduced_nucleation_bundle["pre_nucleation_relative_humidity"], dtype=float
            ).copy()
            # This is the exact local source used by the one corrected Fourier
            # solve.  Delta T is stored separately as its conducted response.
            reduced_diagnostic_states["saturated_predictor"]["latent_heat_source_w"] = np.asarray(
                reduced_latent_heat_bundle["pore.latent_heat_source_w"], dtype=float
            ).copy()
            heat_bundle = solve_heat_transfer(
                config,
                case_bundle,
                bc,
                pore_heat_source_w=reduced_latent_heat_bundle["pore.latent_heat_source_w"],
            )
            reduced_solver_call_count["heat"] += 1
            # The vapor-property and Antoine models read this current Fourier
            # field.  Re-solve only once using the already detected wet mask:
            # Step 7 intentionally does not invent a topology/time iteration.
            case_bundle["latest_fourier_temperature_field_k"] = np.asarray(heat_bundle["pore_temperature_k"], dtype=float)
            vapor_bundle = solve_vapor_diffusion(config, case_bundle, bc, wet_pore_mask=sites)
            reduced_solver_call_count["vapor"] += 1
            relative_humidity_bundle = compute_relative_humidity(config, case_bundle, bc, vapor_bundle, heat_bundle)
            reduced_latent_heat_bundle.update(
                {
                    "corrected_temperature_re_solve_performed": True,
                    "corrected_total_condensation_rate_mol_per_s": float(vapor_bundle["total_condensation_rate_mol_per_s"]),
                    "corrected_total_evaporation_rate_mol_per_s": float(vapor_bundle["total_evaporation_rate_mol_per_s"]),
                    "corrected_total_liquid_phase_change_rate_mol_per_s": float(
                        vapor_bundle["total_liquid_phase_change_rate_mol_per_s"]
                    ),
                }
            )
            reduced_diagnostic_states["latent_corrected"] = snapshot_latent_corrected(
                heat_bundle, vapor_bundle, relative_humidity_bundle, reduced_nucleation_bundle, n_pores=n_reduced_pores
            )
            reduced_diagnostic_states["derived_differences"] = reduced_state_differences(reduced_diagnostic_states)
            reduced_diagnostic_states["solver_call_count"] = dict(reduced_solver_call_count)
        else:
            reduced_latent_heat_bundle = {
                "enabled": False,
                "reason": "Reduced latent-heat correction requires the existing openpnm_fourier step.",
            }
        reduced_nucleation_bundle = finalize_reduced_nucleation(
            reduced_nucleation_bundle, vapor_bundle, relative_humidity_bundle
        )
        vapor_bundle = {
            **vapor_bundle,
            "pore.nucleation_candidate": reduced_nucleation_bundle["pore.nucleation_candidate"],
            "pore.nucleation_site": reduced_nucleation_bundle["pore.nucleation_site"],
            "reduced_nucleation": reduced_nucleation_bundle,
        }
        reduced_liquid_state = initialize_reduced_liquid_state(
            case_bundle["network"], reduced_nucleation_bundle, vapor_bundle
        )

    if rh_choice["enabled"]:
        phase_state_bundle = initialize_phase_state(config, case_bundle, relative_humidity_bundle)
    else:
        phase_state_bundle = _step_status(
            "phase_state",
            False,
            "requires_relative_humidity",
            description="Step 5a phase-state construction skipped because RH is unavailable.",
        )

    if rh_choice["enabled"] and bool(phase_state_bundle.get("enabled", False)):
        initial_interfacial_phase_change_bundle = apply_interfacial_phase_change(
            config, case_bundle, relative_humidity_bundle, phase_state_bundle
        )
        phase_state_bundle = {
            **phase_state_bundle,
            "pore_cluster_inventory_volume_m3_after_explicit_step": initial_interfacial_phase_change_bundle[
                "pore_cluster_inventory_volume_m3_after_explicit_step"
            ],
        }
        if bool(config.get("reversible_clusters", {}).get("enabled", True)):
            reversible_cluster_bundle = update_reversible_clusters(
                case_bundle, phase_state_bundle, initial_interfacial_phase_change_bundle
            )
            phase_state_bundle = {**phase_state_bundle, **reversible_cluster_bundle}
        else:
            reversible_cluster_bundle = _step_status(
                "reversible_clusters",
                False,
                "disabled",
                description="B6 reversible-cluster update disabled by configuration.",
            )
        # One explicit Step-5 energy update. The repeated vapor/T/RH/phase loop is Step 7.
        heat_bundle = solve_heat_transfer(
            config,
            case_bundle,
            bc,
            pore_heat_source_w=initial_interfacial_phase_change_bundle["pore_latent_heat_rate_w"],
        )
        relative_humidity_bundle = compute_relative_humidity(config, case_bundle, bc, vapor_bundle, heat_bundle)
        if liquid_model["active_mode"] in {"advanced_persistent_legacy", "legacy_ip_diagnostic"}:
            pseudotime_bundle = run_global_pseudotime(
                config,
                case_bundle,
                bc,
                reversible_cluster_bundle["persistent_cluster_state"],
            )
        else:
            pseudotime_bundle = _step_status(
                "global_pseudotime",
                False,
                "disabled_for_legacy_ip_fallback",
                description="B7.4 bypassed because liquid_model.active_mode explicitly selected legacy IP fallback.",
            )
        if bool(pseudotime_bundle.get("enabled", False)):
            phase_state_bundle = {**phase_state_bundle, **pseudotime_bundle["phase_state"]}
            phase_state_bundle["persistent_cluster_state"] = pseudotime_bundle["persistent_cluster_state"]
            heat_bundle = pseudotime_bundle["heat_transfer"]
            vapor_bundle = pseudotime_bundle["vapor_diffusion"]
            relative_humidity_bundle = pseudotime_bundle["relative_humidity"]
            final_interfacial_phase_change_bundle = pseudotime_bundle["interfacial_phase_change"]
        else:
            final_interfacial_phase_change_bundle = initial_interfacial_phase_change_bundle
    else:
        initial_interfacial_phase_change_bundle = _step_status(
            "interfacial_phase_change",
            False,
            "requires_phase_state",
            description="Step-5 interfacial flux skipped because a phase state is unavailable.",
        )
        reversible_cluster_bundle = _step_status(
            "reversible_clusters",
            False,
            "requires_phase_state",
            description="B6 reversible-cluster update skipped because a phase state is unavailable.",
        )
        pseudotime_bundle = _step_status(
            "global_pseudotime",
            False,
            "requires_phase_state",
            description="Step 7.4 global pseudo-time coupling skipped because no persistent cluster state is available.",
        )
        final_interfacial_phase_change_bundle = initial_interfacial_phase_change_bundle

    # The canonical bundle below is the final state used by reporting,
    # diagnostics, and final-state construction.  The initial Step-5 result is
    # retained separately for auditability and is never overwritten.
    interfacial_phase_change_bundle = final_interfacial_phase_change_bundle

    liquid_choice = model_choices["liquid_distribution"]
    if liquid_model["active_mode"] == "reduced_aghighi_2017":
        liquid_bundle = _reduced_aghighi_2017_placeholder_water_map_bundle(
            case_bundle, bc, phase_state_bundle
        )
    elif liquid_model["active_mode"] in {"advanced_persistent_legacy", "legacy_ip_diagnostic"} and bool(
        pseudotime_bundle.get("enabled", False)
    ):
        liquid_bundle = _persistent_water_map_bundle(case_bundle, bc, pseudotime_bundle)
        if liquid_model["active_mode"] == "legacy_ip_diagnostic":
            legacy_bundle = run_liquid_distribution(config, case_bundle, bc, phase_state_bundle)
            liquid_bundle["legacy_ip_diagnostic"] = {
                "water_map_source": legacy_bundle.get("water_map_source", "legacy_ip_proxy"),
                "placement_model": legacy_bundle.get("operating_point_generation", {}).get("liquid_placement_model"),
                "selected_total_liquid_volume_m3": legacy_bundle.get("operating_point_generation", {}).get(
                    "selected_total_liquid_volume_m3"
                ),
                "mean_liquid_saturation": legacy_bundle.get("operating_point_generation", {}).get(
                    "mean_liquid_saturation"
                ),
            }
    elif liquid_choice["enabled"]:
        liquid_bundle = run_liquid_distribution(config, case_bundle, bc, phase_state_bundle)
    else:
        liquid_bundle = {
            **case_bundle,
            "sample_pressure_pa": 0.0,
            "boundary_conditions": bc,
            "heat_transfer": heat_bundle,
            "vapor_diffusion": vapor_bundle,
            "relative_humidity": relative_humidity_bundle,
            "phase_state": phase_state_bundle,
            "interfacial_phase_change": interfacial_phase_change_bundle,
            "initial_interfacial_phase_change": initial_interfacial_phase_change_bundle,
            "final_interfacial_phase_change": final_interfacial_phase_change_bundle,
            "reversible_clusters": reversible_cluster_bundle,
            "global_pseudotime": pseudotime_bundle,
            "operating_point_generation": _inactive_operating_point_generation(bc),
            "description": "Liquid-distribution step skipped by model choice.",
            **_step_status(
                "liquid_distribution",
                False,
                str(liquid_choice["mode"]),
                description="Liquid-distribution step skipped by model choice.",
            ),
        }
    bc = liquid_bundle.get("boundary_conditions", bc)

    active_phase_state = (
        dict(liquid_bundle["phase_state"])
        if str(liquid_bundle.get("water_map_source", "")) == "persistent_global_pseudotime"
        else phase_state_bundle
    )
    liquid_bundle = {
        **liquid_bundle,
        "heat_transfer": heat_bundle,
        "vapor_diffusion": vapor_bundle,
        "relative_humidity": relative_humidity_bundle,
        "phase_state": active_phase_state,
        "interfacial_phase_change": interfacial_phase_change_bundle,
        "initial_interfacial_phase_change": initial_interfacial_phase_change_bundle,
        "final_interfacial_phase_change": final_interfacial_phase_change_bundle,
        "reversible_clusters": reversible_cluster_bundle,
        "global_pseudotime": pseudotime_bundle,
        "boundary_conditions": bc,
        **({"reduced_nucleation": reduced_nucleation_bundle} if reduced_nucleation_bundle is not None else {}),
        **({"reduced_latent_heat": reduced_latent_heat_bundle} if reduced_latent_heat_bundle is not None else {}),
    }
    if oxygen_diagnostic["enabled"]:
        diffusion_bundle = run_diffusion(liquid_bundle)
        diffusion_bundle["oxygen_diagnostic"] = {
            "enabled": True,
            "mode": oxygen_diagnostic["mode"],
            "description": "Post-processing O2 diffusion on the final liquid-water map; no feedback to the coupled water/heat solve.",
        }
    else:
        diffusion_bundle = _dry_diffusion_placeholder(liquid_bundle)
        diffusion_bundle["oxygen_diagnostic"] = {
            "enabled": False,
            "mode": oxygen_diagnostic["mode"],
            "description": "O2 diagnostic not requested; main coupled water/heat simulation remains O2-decoupled.",
        }
    simulation_liquid_metrics = compute_simulation_liquid_metrics(
        {
            "config": config,
            "boundary_conditions": bc,
            "liquid_bundle": liquid_bundle,
            "diffusion_bundle": diffusion_bundle,
        }
    )
    final_state = _build_final_state(config, liquid_bundle, diffusion_bundle, simulation_liquid_metrics)
    diffusion_bundle["final_state"] = final_state
    summary = summarize_case(config, setup, diffusion_bundle)
    summary["model_route"] = dict(liquid_model)
    if reduced_liquid_state is not None:
        summary["reduced_liquid_state"] = dict(reduced_liquid_state["diagnostics"])
    summary["model_choices"] = deepcopy(model_choices)
    if reduced_diagnostic_states is not None:
        summary["reduced_diagnostic_states"] = {
            "state_names": ["dry_predictor", "saturated_predictor", "latent_corrected"],
            "solver_call_count": dict(reduced_diagnostic_states.get("solver_call_count", {})),
            "description": "Copied snapshots of already solved reduced predictor/corrector states; no diagnostic solver calls.",
        }
    if reduced_latent_heat_bundle is not None:
        summary["reduced_latent_heat"] = {
            key: value
            for key, value in reduced_latent_heat_bundle.items()
            if key
            not in {
                "pore.latent_heat_source_w",
                "predictor_phase_change_rate_mol_per_s",
                "pore.predictor_temperature_k",
                "pore.predictor_relative_humidity",
            }
        }
    summary["oxygen_diagnostic"] = dict(diffusion_bundle["oxygen_diagnostic"])
    summary["initial_interfacial_phase_change"] = {
        "total_rate_mol_per_s": initial_interfacial_phase_change_bundle.get("total_interfacial_phase_change_rate_mol_per_s"),
        "active_interface_throat_count": initial_interfacial_phase_change_bundle.get("active_interface_throat_count"),
    }
    summary["final_interfacial_phase_change"] = {
        "total_rate_mol_per_s": final_interfacial_phase_change_bundle.get("total_interfacial_phase_change_rate_mol_per_s"),
        "active_interface_throat_count": final_interfacial_phase_change_bundle.get("active_interface_throat_count"),
        "vapor_phase_change_mapping_error_mol_per_s": final_interfacial_phase_change_bundle.get(
            "vapor_phase_change_mapping_error_mol_per_s"
        ),
        "vapor_phase_change_mapping_tolerance_mol_per_s": final_interfacial_phase_change_bundle.get(
            "vapor_phase_change_mapping_tolerance_mol_per_s"
        ),
        "vapor_phase_change_mapping_within_tolerance": final_interfacial_phase_change_bundle.get(
            "vapor_phase_change_mapping_within_tolerance"
        ),
    }
    summary.update(simulation_liquid_metrics)
    if bool(pseudotime_bundle.get("enabled", False)):
        water_balance = dict(pseudotime_bundle.get("water_balance", {}))
        summary["water_balance"] = water_balance
        summary.update({f"water_balance_{key}": value for key, value in water_balance.items()})
    summary.update(
        {
            "selected_pore_count": final_state["selected_pore_count"],
            "selected_throat_count": final_state["selected_throat_count"],
            "selected_total_liquid_volume_m3": final_state["selected_total_liquid_volume_m3"],
            "target_liquid_volume_m3": final_state["target_liquid_volume_m3"],
            "liquid_volume_overshoot_m3": final_state["liquid_volume_overshoot_m3"],
            "liquid_volume_overshoot_fraction": final_state["liquid_volume_overshoot_fraction"],
            "normalized_effective_diffusivity": final_state["normalized_effective_diffusivity"],
            "throat_blocking_rule": final_state["throat_blocking_rule"],
            "gas_conductance_reduction_factor": final_state["gas_conductance_reduction_factor"],
        }
    )
    augment_summary_with_reporting(
        summary,
        config=config,
        operating_point_input=operating_point_input,
        case_bundle=case_bundle,
        vapor_bundle=vapor_bundle,
        diffusion_bundle=diffusion_bundle,
        liquid_bundle=liquid_bundle,
        final_state=final_state,
    )
    consistency = _check_final_state_consistency(
        final_state,
        liquid_bundle.get("operating_point_generation", {}),
        summary,
    )
    final_state.update(consistency)
    summary.update(consistency)
    if not consistency["final_state_consistency_passed"]:
        raise RuntimeError(
            f"Final-state consistency check failed for case {config['project']['case_name']}"
        )

    plot_cfg = _plotting_config(config)
    geometry_figures: dict[str, Path] = {}
    invasion_figure = None
    diffusion_figure = None
    restored_figures: dict[str, Path] = {}
    animation_figure = None
    if enable_case_plots:
        reduced_step7 = str(liquid_model["active_mode"]) == "reduced_aghighi_2017"
        if plot_cfg["fast_diagnostics_only"] or reduced_step7:
            _cleanup_case_plot_outputs(output_dir)
        else:
            geometry_figures = save_geometry_views(
                network_bundle,
                output_dir,
                save_xy=plot_cfg["save_debug_geometry_plots"],
                save_yz=plot_cfg["save_core_single_case_plots"] and not reduced_step7,
            )
            if liquid_choice["enabled"] and not reduced_step7:
                invasion_figure = save_invasion_view(
                    liquid_bundle,
                    output_dir,
                    enabled=plot_cfg["save_core_single_case_plots"],
                )
                animation_figure = save_invasion_progress_gif(
                    liquid_bundle,
                    output_dir,
                    enabled=plot_cfg["save_animation"],
                )
            if oxygen_diagnostic["enabled"]:
                diffusion_figure = save_diffusion_view(
                    diffusion_bundle,
                    output_dir,
                    enabled=plot_cfg["save_core_single_case_plots"],
                )
        restored_figures = generate_main_figures(
            config=config,
            network_bundle=network_bundle,
            invasion_bundle=liquid_bundle,
            diffusion_bundle=diffusion_bundle,
            output_dir=output_dir,
            boundary_conditions=bc,
            reduced_diagnostic_states=reduced_diagnostic_states,
            case_bundle=case_bundle,
        )
    else:
        _cleanup_case_plot_outputs(output_dir)

    through_plane_plot = restored_figures.get("through_plane_saturation_profile")
    summary["through_plane_saturation_profile_path"] = None if through_plane_plot is None else str(through_plane_plot)

    xrm_choice = model_choices["xrm_comparison"]
    if xrm_choice["enabled"]:
        xrm_data = load_xrm_data(config)
        xrm_summary = compare_simulation_to_xrm(simulation_liquid_metrics, xrm_data, config)
    else:
        xrm_data = {
            "enabled": False,
            "skipped": True,
            "input_type": str(config.get("xrm_comparison", {}).get("input_type", "none")),
        }
        xrm_summary = {
            "enabled": False,
            "skipped": True,
            "input_type": xrm_data["input_type"],
            "description": "XRM comparison disabled by model choice.",
            "notes": ["Normal simulation run completed without any XRM input."],
        }
    xrm_output_paths = write_xrm_outputs(output_dir, xrm_summary)
    summary["xrm_comparison"] = {
        "enabled": bool(xrm_summary.get("enabled", False)),
        "skipped": bool(xrm_summary.get("skipped", False)),
        "input_type": xrm_summary.get("input_type", "none"),
        "summary_path": str(xrm_output_paths["summary"]),
    }

    write_step_summary(output_dir, "01_numerical_setup", setup)
    write_step_summary(output_dir, "01b_geometry", geometry)
    operating_point_input_path = output_dir / "operating_point_input.json"
    operating_point_input_path.write_text(json.dumps(operating_point_input, indent=2), encoding="utf-8")
    model_choices_path = output_dir / "model_choices.json"
    model_choices_path.write_text(json.dumps(model_choices, indent=2), encoding="utf-8")
    boundary_conditions_summary_path = write_step_summary(output_dir, "02_boundary_conditions", bc)
    (output_dir / "derived_boundary_conditions.json").write_text(json.dumps(bc, indent=2), encoding="utf-8")
    write_step_summary(output_dir, "02c_heat_transfer", heat_bundle)
    if reduced_latent_heat_bundle is not None:
        write_step_summary(
            output_dir,
            "02c_reduced_latent_heat_mapping",
            {
                key: value
                for key, value in reduced_latent_heat_bundle.items()
                if key not in {
                    "pore.latent_heat_source_w",
                    "predictor_phase_change_rate_mol_per_s",
                    "pore.predictor_temperature_k",
                    "pore.predictor_relative_humidity",
                }
            },
        )
    write_step_summary(output_dir, "02d_vapor_diffusion", vapor_bundle)
    write_step_summary(output_dir, "02e_relative_humidity", relative_humidity_bundle)
    write_step_summary(output_dir, "02e_phase_state", phase_state_bundle)
    initial_phase_change_summary_path = write_step_summary(
        output_dir, "02e_initial_interfacial_phase_change", initial_interfacial_phase_change_bundle
    )
    final_phase_change_summary_path = write_step_summary(
        output_dir, "02f_final_interfacial_phase_change", final_interfacial_phase_change_bundle
    )
    write_step_summary(output_dir, "02e_reversible_clusters", reversible_cluster_bundle)
    write_step_summary(output_dir, "02f_global_pseudotime", pseudotime_bundle)
    if "operating_point_generation" in liquid_bundle:
        write_step_summary(output_dir, "02f_operating_point_generation", liquid_bundle["operating_point_generation"])
    iteration_output_paths = _write_phase_change_iteration_outputs(
        output_dir,
        liquid_bundle,
        write_plots=not plot_cfg["fast_diagnostics_only"],
    )
    write_step_summary(output_dir, "02g_xrm_comparison", xrm_summary)
    final_state_path = output_dir / "final_state.json"
    final_state["final_state_path"] = str(final_state_path)
    summary["final_state_path"] = str(final_state_path)
    write_step_summary(output_dir, "03_case_summary", summary)
    final_state_path.write_text(json.dumps(_as_scalar(final_state), indent=2), encoding="utf-8")
    (output_dir / "config_snapshot.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    parameter_audit = build_case_parameter_audit(
        config=config,
        operating_point_input=operating_point_input,
        case_bundle=case_bundle,
        vapor_bundle=vapor_bundle,
        diffusion_bundle=diffusion_bundle,
        liquid_bundle=liquid_bundle,
    )
    parameter_audit_path = write_parameter_audit(output_dir / "parameter_audit.json", parameter_audit)
    diagnostic_fields_path = _write_diagnostic_fields_npz(
        output_dir,
        {
            "diffusion_bundle": diffusion_bundle,
            "relative_humidity_bundle": relative_humidity_bundle,
            "model_mode": liquid_model["active_mode"],
            "reduced_diagnostic_states": reduced_diagnostic_states,
        },
    )

    result = {
        "config": config,
        "source_config_path": str(config_path),
        "geometry_generation_policy": (
            "openpnm_project.steps.network_creation.create_network (configured seeded geometry)"
            if network_factory is None else f"{network_factory.__module__}.{network_factory.__qualname__} (supplied geometry factory)"
        ),
        "geometry_uses_configured_rng": network_factory is None,
        "output_dir": output_dir,
        "geometry": geometry,
        "setup": setup,
        "network_bundle": network_bundle,
        "operating_point_input": operating_point_input,
        "operating_point_input_path": operating_point_input_path,
        "model_choices": model_choices,
        "model_choices_path": model_choices_path,
        "boundary_conditions": bc,
        "boundary_conditions_summary_path": boundary_conditions_summary_path,
        "simulation_liquid_metrics": simulation_liquid_metrics,
        "xrm_data": xrm_data,
        "xrm_comparison": xrm_summary,
        "xrm_output_paths": xrm_output_paths,
        "case_bundle": case_bundle,
        "heat_bundle": heat_bundle,
        "vapor_bundle": vapor_bundle,
        "relative_humidity_bundle": relative_humidity_bundle,
        "reduced_nucleation_bundle": reduced_nucleation_bundle,
        "reduced_liquid_state": reduced_liquid_state,
        "reduced_latent_heat_bundle": reduced_latent_heat_bundle,
        "reduced_diagnostic_states": reduced_diagnostic_states,
        "initial_interfacial_phase_change": initial_interfacial_phase_change_bundle,
        "final_interfacial_phase_change": final_interfacial_phase_change_bundle,
        "interfacial_phase_change_bundle": final_interfacial_phase_change_bundle,
        "interfacial_phase_change_summary_paths": {
            "initial": initial_phase_change_summary_path,
            "final": final_phase_change_summary_path,
        },
        "pseudotime_bundle": pseudotime_bundle,
        "liquid_bundle": liquid_bundle,
        "invasion_bundle": liquid_bundle,
        "diffusion_bundle": diffusion_bundle,
        "summary": summary,
        "final_state": final_state,
        "final_state_path": final_state_path,
        "parameter_audit": parameter_audit,
        "parameter_audit_path": parameter_audit_path,
        "diagnostic_fields_path": diagnostic_fields_path,
        "phase_change_iteration_output_paths": iteration_output_paths,
        "figures": {
            **({"geometry_xy": geometry_figures["xy"]} if "xy" in geometry_figures else {}),
            **({"geometry_yz": geometry_figures["yz"]} if "yz" in geometry_figures else {}),
            **({"invasion_yz": invasion_figure} if invasion_figure is not None else {}),
            **({"diffusion_yz": diffusion_figure} if diffusion_figure is not None else {}),
            **({"invasion_progress_gif": animation_figure} if animation_figure is not None else {}),
            **restored_figures,
        },
    }
    if reduced_liquid_state is not None:
        result["reduced_liquid_state_output_paths"] = export_reduced_liquid_state(result, output_dir)
        if enable_case_plots and _plotting_config(config)["save_core_single_case_plots"]:
            from .plotting.reduced_liquid_state import plot_reduced_liquid_state
            paths = plot_reduced_liquid_state(result, output_dir / "physics")
            result["figures"].update({path.stem: path for path in paths})
    return result


def run_main_case(config_path: str | Path) -> dict[str, Any]:
    return run_main_case_stepwise(config_path)


def run_main_cases(
    config_path: str | Path,
    *,
    input_mode: str | None = None,
    notebook_operating_point: dict[str, Any] | None = None,
    experimental_csv_path: str | Path | None = None,
    model_choice_overrides: dict[str, dict[str, Any]] | None = None,
    xrm_enabled_override: bool | None = None,
    xrm_input_path_override: str | None = None,
    xrm_input_type_override: str | None = None,
) -> list[dict[str, Any]]:
    config_path = Path(config_path).resolve()
    config = load_main_config(config_path)
    if input_mode is not None and not bool(config.get("input_mode", {}).get("allow_cli_override", True)):
        raise ValueError("CLI/input override was requested, but input_mode.allow_cli_override is false in the config")
    project_root = config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    config["_project_root"] = str(project_root)
    operating_points = load_operating_points(
        config,
        input_mode=input_mode,
        notebook_operating_point=notebook_operating_point,
        experimental_csv_path=experimental_csv_path,
    )
    plot_cfg = _plotting_config(config)
    multiple_cases = len(operating_points) > 1
    save_all_case_spatial_plots = bool(plot_cfg["save_all_case_spatial_plots_in_sweep"])
    run_label = str(input_mode or config.get("input_mode", {}).get("source", "cases"))
    bundles = []
    for idx, operating_point in enumerate(operating_points):
        enable_case_plots = True
        if multiple_cases and not save_all_case_spatial_plots:
            enable_case_plots = idx == 0
        bundles.append(
            run_main_case_stepwise(
                config_path,
                operating_point_override=operating_point,
                model_choice_overrides=model_choice_overrides,
                xrm_enabled_override=xrm_enabled_override,
                xrm_input_path_override=xrm_input_path_override,
                xrm_input_type_override=xrm_input_type_override,
                enable_case_plots=enable_case_plots,
            )
        )

    reduced_step7 = str(config.get("liquid_model", {}).get("active_mode", "")) == "reduced_aghighi_2017"
    needs_representative_case_plots = (
        multiple_cases
        and not save_all_case_spatial_plots
        and (not reduced_step7 or bool(plot_cfg["save_sweep_summary_plots"]) or bool(plot_cfg["save_voltage_sweep_plot"]))
    )
    if needs_representative_case_plots:
        saturation_values = [float(bundle["summary"]["mean_liquid_saturation"]) for bundle in bundles]
        representative_indexes = {0, int(min(range(len(bundles)), key=lambda i: saturation_values[i])), int(max(range(len(bundles)), key=lambda i: saturation_values[i]))}
        for idx in sorted(representative_indexes):
            if not bundles[idx]["figures"]:
                bundles[idx] = run_main_case_stepwise(
                    config_path,
                    operating_point_override=operating_points[idx],
                    model_choice_overrides=model_choice_overrides,
                    xrm_enabled_override=xrm_enabled_override,
                    xrm_input_path_override=xrm_input_path_override,
                    xrm_input_type_override=xrm_input_type_override,
                    enable_case_plots=True,
                )

    if run_label in {"synthetic_sweep", "experimental_csv"} and bool(plot_cfg["save_sweep_summary_plots"]):
        base_output_dir = bundles[0]["output_dir"].parent
        summary_output_dir = base_output_dir / f"{run_label}_summary"
        generate_sweep_summary_outputs(config, bundles, summary_output_dir, run_label)

    return bundles


def run_step7c_conductance_benchmark(
    config_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Compare Step-7 conductance formulations through the shared pipeline.

    This is verification-only: the two runs differ solely in the selected
    reduced-vapor conductance property and both use OpenPNM FickianDiffusion.
    """
    config_path = Path(config_path).resolve()
    config = load_main_config(config_path)
    if str(resolve_model_route(config)["active_mode"]) != "reduced_aghighi_2017":
        raise ValueError("Step-7c conductance benchmark is only defined for reduced_aghighi_2017")
    project_root = config_path.parent.parent if config_path.parent.name == "configs" else config_path.parent
    if output_dir is None:
        base = resolve_output_dir(project_root, str(config["output"]["directory"]), str(config["project"]["case_name"])).parent
        benchmark_dir = base / "step7c_conductance_benchmark"
    else:
        benchmark_dir = Path(output_dir).resolve()
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    def _run(model: str) -> dict[str, Any]:
        return run_main_case_stepwise(
            config_path,
            config_overrides={
                "output": {"directory": str(benchmark_dir / model)},
                "reduced_vapor_transport": {"conductance_model": model},
            },
            enable_case_plots=False,
        )

    # The paper Eq. (2)--(3) path is the reduced reference.  The existing
    # OpenPNM size-factor path is retained solely as a diagnostic comparison.
    comparison = _run("openpnm_size_factors")
    reference = _run("paper_eq2_eq3")
    pv, qv = comparison["vapor_bundle"], reference["vapor_bundle"]
    g_open = np.asarray(pv["throat.stagnant_film_diffusive_conductance_dry"], dtype=float)
    g_paper = np.asarray(qv["throat.stagnant_film_diffusive_conductance_dry"], dtype=float)
    ratio = g_paper / g_open

    def _difference_stats(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
        delta = np.asarray(right, dtype=float) - np.asarray(left, dtype=float)
        return {"min": float(np.min(delta)), "mean": float(np.mean(delta)), "median": float(np.median(delta)), "max": float(np.max(delta)), "max_abs": float(np.max(np.abs(delta)))}

    prod_sites = np.asarray(comparison["reduced_nucleation_bundle"]["pore.nucleation_site"], dtype=bool)
    paper_sites = np.asarray(reference["reduced_nucleation_bundle"]["pore.nucleation_site"], dtype=bool)
    union = np.count_nonzero(prod_sites | paper_sites)
    summary: dict[str, Any] = {
        "benchmark": "Step 7c Aghighi-Gostick Eq. (2)-(3) conductance verification",
        "reference_conductance_model": "paper_eq2_eq3",
        "comparison_conductance_model": "openpnm_size_factors",
        "shared_solver": "openpnm.algorithms.FickianDiffusion",
        "conductance_ratio_paper_over_openpnm": {"min": float(np.min(ratio)), "mean": float(np.mean(ratio)), "median": float(np.median(ratio)), "max": float(np.max(ratio))},
        "dry_log_xb_difference_paper_minus_openpnm": _difference_stats(comparison["reduced_nucleation_bundle"]["pre_nucleation_log_stagnant_mole_fraction"], reference["reduced_nucleation_bundle"]["pre_nucleation_log_stagnant_mole_fraction"]),
        "h2o_mole_fraction_difference_paper_minus_openpnm": _difference_stats(comparison["reduced_nucleation_bundle"]["pre_nucleation_h2o_mole_fraction"], reference["reduced_nucleation_bundle"]["pre_nucleation_h2o_mole_fraction"]),
        "pre_nucleation_rh_difference_paper_minus_openpnm": _difference_stats(comparison["reduced_nucleation_bundle"]["pre_nucleation_relative_humidity"], reference["reduced_nucleation_bundle"]["pre_nucleation_relative_humidity"]),
        "nucleation": {"openpnm_site_count": int(np.count_nonzero(prod_sites)), "paper_site_count": int(np.count_nonzero(paper_sites)), "jaccard_overlap": float(np.count_nonzero(prod_sites & paper_sites) / union) if union else 1.0},
        "eq16_rate_difference_paper_minus_openpnm": _difference_stats(comparison["reduced_nucleation_bundle"]["pore.eq16_nucleation_rate_change_mol_per_s"], reference["reduced_nucleation_bundle"]["pore.eq16_nucleation_rate_change_mol_per_s"]),
        "eq17_phase_change_rates_mol_per_s": {key: {"openpnm_size_factors": float(pv[key]), "paper_eq2_eq3": float(qv[key])} for key in ("total_condensation_rate_mol_per_s", "total_evaporation_rate_mol_per_s", "total_liquid_phase_change_rate_mol_per_s")},
        "vapor_outlet_rate_mol_per_s": {"openpnm_size_factors": float(pv["vapor_outlet_rate_mol_per_s"]), "paper_eq2_eq3": float(qv["vapor_outlet_rate_mol_per_s"])},
        "vapor_mass_balance_residual_mol_per_s": {"openpnm_size_factors": float(pv["vapor_mass_balance_error_mol_per_s"]), "paper_eq2_eq3": float(qv["vapor_mass_balance_error_mol_per_s"])},
    }
    json_path = benchmark_dir / "step7c_conductance_benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plots: dict[str, str] = {}
    if save_plots:
        fig, ax = plt.subplots(figsize=(6.2, 5.0), constrained_layout=True)
        ax.scatter(g_open, g_paper, s=10, alpha=0.65)
        bounds = [float(min(np.min(g_open), np.min(g_paper))), float(max(np.max(g_open), np.max(g_paper)))]
        ax.plot(bounds, bounds, color="0.3", linewidth=1.0, linestyle="--")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("OpenPNM size-factor conductance / mol s$^{-1}$"); ax.set_ylabel("Paper Eq. (2)-(3) conductance / mol s$^{-1}$"); ax.set_title("Step-7c conductance benchmark")
        scatter_path = benchmark_dir / "step7c_conductance_scatter.png"; fig.savefig(scatter_path, dpi=180); plt.close(fig); plots["conductance_scatter"] = str(scatter_path)
        meta = comparison["diffusion_bundle"]["meta"]
        rh_delta = np.asarray(reference["reduced_nucleation_bundle"]["pre_nucleation_relative_humidity"], dtype=float) - np.asarray(comparison["reduced_nucleation_bundle"]["pre_nucleation_relative_humidity"], dtype=float)
        grid = np.full((meta["Ny"], meta["Nz"]), np.nan); mask = np.asarray(meta["Ix"], dtype=int) == meta["Nx"] // 2; grid[np.asarray(meta["Iy"])[mask], np.asarray(meta["Iz"])[mask]] = rh_delta[mask]
        vmax = max(float(np.nanmax(np.abs(grid))), 1e-15)
        fig, ax = plt.subplots(figsize=(8.0, 4.6), constrained_layout=True); image = ax.imshow(grid.T, origin="lower", aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax); ax.set_title("Step-7c dry RH difference: paper - OpenPNM"); ax.set_xlabel("y index"); ax.set_ylabel("z index"); fig.colorbar(image, ax=ax, label="ΔRH / -")
        rh_path = benchmark_dir / "step7c_rh_difference_yz.png"; fig.savefig(rh_path, dpi=180); plt.close(fig); plots["rh_difference_yz"] = str(rh_path)
    return {"output_dir": str(benchmark_dir), "summary_path": str(json_path), "summary": summary, "plots": plots, "openpnm_bundle": comparison, "paper_bundle": reference}
