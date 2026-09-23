from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def summarize_case(config: dict[str, Any], setup: dict[str, Any], diffusion_bundle: dict[str, Any]) -> dict[str, Any]:
    pore_occ = np.asarray(diffusion_bundle["pore_occupancy"], dtype=float)
    final_state = diffusion_bundle.get("final_state")
    op_gen = diffusion_bundle.get("operating_point_generation")
    if isinstance(final_state, dict) and final_state.get("mean_liquid_saturation") is not None:
        saturation = float(final_state["mean_liquid_saturation"])
    elif isinstance(op_gen, dict) and op_gen.get("mean_liquid_saturation") is not None:
        saturation = float(op_gen["mean_liquid_saturation"])
    else:
        saturation = float(pore_occ.mean())
    summary = {
        "case_name": config["project"]["case_name"],
        "geometry_source": config["geometry_source"]["mode"],
        "water_source_mode": config["water_source"]["mode"],
        "model_choices": config.get("model_choices", {}),
        "grid_shape": [setup["nx"], setup["ny"], setup["nz"]],
        "selected_pressure_pa": diffusion_bundle["selected_pressure_pa"],
        "effective_diffusivity_m2_per_s": (
            float(final_state["effective_diffusivity_m2_per_s"])
            if isinstance(final_state, dict) and final_state.get("effective_diffusivity_m2_per_s") is not None
            else diffusion_bundle["effective_diffusivity_m2_per_s"]
        ),
        "mean_liquid_saturation": saturation,
        "channel_boundary": (
            "y < channel_left_width or y >= channel_left_width + rib_width"
            if config.get("geometry", {}).get("layout") == "channel_rib_channel"
            else "y < channel_width"
        ),
        "rib_boundary": (
            "channel_left_width <= y < channel_left_width + rib_width"
            if config.get("geometry", {}).get("layout") == "channel_rib_channel"
            else "y >= channel_width"
        ),
    }
    if isinstance(final_state, dict):
        summary.update(
            {
                "final_state_path": final_state.get("final_state_path"),
                "selected_pore_count": final_state.get("selected_pore_count"),
                "selected_throat_count": final_state.get("selected_throat_count"),
                "selected_total_liquid_volume_m3": final_state.get("selected_total_liquid_volume_m3"),
                "target_liquid_volume_m3": final_state.get("target_liquid_volume_m3"),
                "liquid_volume_overshoot_m3": final_state.get("liquid_volume_overshoot_m3"),
                "liquid_volume_overshoot_fraction": final_state.get("liquid_volume_overshoot_fraction"),
                "normalized_effective_diffusivity": final_state.get("normalized_effective_diffusivity"),
                "throat_blocking_rule": final_state.get("throat_blocking_rule"),
                "gas_conductance_reduction_factor": final_state.get("gas_conductance_reduction_factor"),
                "final_state_consistency_passed": final_state.get("final_state_consistency_passed"),
            }
        )
    if isinstance(op_gen, dict):
        summary.update(
            {
                "operating_point_generation_voltage_v": op_gen.get("cell_voltage_v"),
                "operating_point_generation_current_density_a_per_m2": op_gen.get("current_density_a_per_m2"),
                "operating_point_generation_generated_water_volume_m3": op_gen.get("generated_water_volume_m3"),
                "operating_point_generation_condensed_water_volume_m3": op_gen.get("condensed_water_volume_m3"),
                "operating_point_generation_total_excess_vapor_mol": op_gen.get("total_excess_vapor_mol"),
                "operating_point_generation_condensation_limited_fraction": op_gen.get("condensation_limited_fraction"),
                "operating_point_generation_selected_liquid_volume_m3": op_gen.get("selected_invaded_liquid_volume_m3"),
                "operating_point_generation_liquid_volume_balance_error_m3": op_gen.get("liquid_volume_balance_error_m3"),
                "operating_point_generation_pseudo_time_s": op_gen.get("pseudo_time_s"),
                "operating_point_generation_liquid_volume_mode": op_gen.get("liquid_volume_mode"),
                "operating_point_generation_target_saturation_diagnostic": op_gen.get("target_saturation_diagnostic"),
                "operating_point_generation_condensation_fraction": op_gen.get("condensation_fraction_mean"),
                "operating_point_generation_phase_change_mode": op_gen.get("phase_change_mode"),
                "operating_point_generation_total_condensation_rate_mol_per_s": op_gen.get("total_condensation_rate_mol_per_s"),
                "operating_point_generation_phase_change_mass_balance_error_mol_per_s": op_gen.get(
                    "phase_change_mass_balance_error_mol_per_s"
                ),
                "operating_point_generation_phase_change_iterations": op_gen.get("phase_change_iterations"),
                "operating_point_generation_phase_change_converged": op_gen.get("phase_change_converged"),
                "operating_point_generation_selected_pore_count": op_gen.get("selected_pore_count"),
                "operating_point_generation_selected_throat_count": op_gen.get("selected_throat_count"),
                "operating_point_generation_selected_to_all_condensation_ratio": op_gen.get(
                    "selected_to_all_condensation_ratio"
                ),
            }
        )
    return summary


def write_step_summary(output_dir: Path, step_name: str, payload: dict[str, Any]) -> Path:
    def _jsonify(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {key: _jsonify(val) for key, val in value.items()}
        if isinstance(value, (list, tuple)):
            return [_jsonify(item) for item in value]
        return value

    path = output_dir / f"{step_name}_summary.json"
    path.write_text(json.dumps(_jsonify(payload), indent=2), encoding="utf-8")
    return path
