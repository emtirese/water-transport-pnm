from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .constants import FARADAY_CONSTANT_C_PER_MOL, GAS_CONSTANT_J_PER_MOL_K, WATER_MOLAR_MASS_KG_PER_MOL


ALLOWED_PARAMETER_SOURCES = {
    "physical_constant",
    "OpenPNM",
    "config",
    "user_input",
    "literature",
    "empirical_closure",
    "numerical_safety",
    "surrogate_geometry",
}


def _mean_or_none(values: Any) -> float | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return None
    return float(np.nanmean(arr))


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


def ensure_reporting_defaults(config: dict[str, Any]) -> dict[str, Any]:
    materials = dict(config.get("materials", {}))
    fluid = dict(config.get("fluid", {}))
    gdl = dict(config.get("gdl", {}))
    water_generation = dict(config.get("water_generation_model", {}))
    vapor_props = dict(config.get("vapor_diffusion", {}))
    liquid_distribution = dict(config.get("liquid_distribution", {}))

    materials.setdefault("surface_tension_model", "constant")
    materials.setdefault("surface_tension_n_per_m", float(fluid.get("surface_tension_n_per_m", 0.062)))
    materials.setdefault("surface_tension_source", "config")
    materials.setdefault("water_density_model", "constant")
    materials.setdefault("water_density_kg_per_m3", float(water_generation.get("water_density_kg_per_m3", 971.8)))
    materials.setdefault("water_density_source", "config")

    gdl.setdefault("contact_angle_source", "config")
    gdl.setdefault("contact_angle_mode", "uniform")
    gdl.setdefault("advancing_contact_angle_deg", float(gdl.get("contact_angle_deg", 120.0)))
    gdl.setdefault("receding_contact_angle_deg", float(gdl.get("contact_angle_deg", 120.0)))
    gdl.setdefault("contact_angle_hysteresis_status", "not_implemented")

    vapor_props.setdefault("h2o_vapor_diffusivity_model", "approximated_from_air_phase")
    vapor_props.setdefault("h2o_vapor_diffusivity_m2_per_s", 2.6e-5)
    vapor_props.setdefault("h2o_vapor_diffusivity_source", "config")
    vapor_props.setdefault("temperature_pressure_correction_enabled", False)

    water_generation.setdefault("condensation_rate_coefficient_source", "empirical_closure")
    liquid_distribution.setdefault("absolute_solver_conductance_floor", 1e-20)

    config["materials"] = materials
    config["gdl"] = gdl
    config["vapor_diffusion"] = vapor_props
    config["water_generation_model"] = water_generation
    config["liquid_distribution"] = liquid_distribution
    return config


def _vapor_diffusivity_metadata(
    config: Mapping[str, Any],
    case_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    vapor_cfg = dict(config.get("vapor_diffusion", {}))
    model = str(vapor_cfg.get("h2o_vapor_diffusivity_model", "approximated_from_air_phase"))
    source = str(vapor_cfg.get("h2o_vapor_diffusivity_source", "config"))
    air = case_bundle.get("air")
    air_diff = None
    if air is not None:
        try:
            air_diff = _mean_or_none(air["pore.diffusivity"])
        except Exception:
            air_diff = None
    if model == "approximated_from_air_phase" and air_diff is not None:
        value = air_diff
        conductance_source = "approximated_from_air_phase"
        phase_model = "OpenPNM_Air"
    else:
        value = float(vapor_cfg.get("h2o_vapor_diffusivity_m2_per_s", 2.6e-5))
        conductance_source = "config_constant"
        phase_model = "config_constant" if model == "constant" else model
    return {
        "h2o_vapor_diffusivity_m2_per_s": value,
        "h2o_vapor_diffusivity_model": model,
        "h2o_vapor_diffusivity_source": source,
        "h2o_vapor_diffusive_conductance_source": conductance_source,
        "vapor_diffusion_phase_model": phase_model,
    }


def augment_summary_with_reporting(
    summary: dict[str, Any],
    *,
    config: Mapping[str, Any],
    operating_point_input: Mapping[str, Any],
    case_bundle: Mapping[str, Any],
    vapor_bundle: Mapping[str, Any],
    diffusion_bundle: Mapping[str, Any],
    liquid_bundle: Mapping[str, Any],
    final_state: Mapping[str, Any],
) -> dict[str, Any]:
    config = ensure_reporting_defaults(dict(config))
    materials = dict(config.get("materials", {}))
    gdl = dict(config.get("gdl", {}))
    air = case_bundle.get("air")
    pore_diff = _mean_or_none(None if air is None else air["pore.diffusivity"])
    throat_diff = _mean_or_none(None if air is None else air["throat.diffusivity"])
    vapor_meta = _vapor_diffusivity_metadata(config, case_bundle)
    dry_bundle = liquid_bundle.get("dry_diffusion_bundle", {})
    summary.update(
        {
            "placement_model": final_state.get("placement_model") or liquid_bundle.get("operating_point_generation", {}).get("liquid_placement_model"),
            "capillary_pressure_model_active": final_state.get("capillary_pressure_model_active"),
            "current_density_a_per_m2": operating_point_input.get("current_density_a_per_m2"),
            "relative_humidity_cathode": operating_point_input.get("relative_humidity_cathode"),
            "temperature_k": operating_point_input.get("temperature_k"),
            "cell_voltage_v": operating_point_input.get("cell_voltage_v"),
            **vapor_meta,
            "surface_tension_n_per_m": materials.get("surface_tension_n_per_m", config.get("fluid", {}).get("surface_tension_n_per_m")),
            "surface_tension_model": materials.get("surface_tension_model", "constant"),
            "surface_tension_source": materials.get("surface_tension_source", "config"),
            "water_density_kg_per_m3": materials.get("water_density_kg_per_m3", config.get("water_generation_model", {}).get("water_density_kg_per_m3")),
            "water_density_model": materials.get("water_density_model", "constant"),
            "water_density_source": materials.get("water_density_source", "config"),
            "contact_angle_deg": gdl.get("contact_angle_deg"),
            "contact_angle_source": gdl.get("contact_angle_source", "config"),
            "contact_angle_mode": gdl.get("contact_angle_mode", "uniform"),
            "advancing_contact_angle_deg": gdl.get("advancing_contact_angle_deg"),
            "receding_contact_angle_deg": gdl.get("receding_contact_angle_deg"),
            "contact_angle_hysteresis_status": gdl.get("contact_angle_hysteresis_status", "not_implemented"),
            "gas_conductance_reduction_factor": diffusion_bundle.get("gas_conductance_reduction_factor", final_state.get("gas_conductance_reduction_factor")),
            "absolute_solver_conductance_floor": diffusion_bundle.get("absolute_solver_conductance_floor", diffusion_bundle.get("solver_absolute_conductance_floor")),
            "absolute_solver_floor_used": diffusion_bundle.get("absolute_solver_floor_used", diffusion_bundle.get("solver_floor_applied")),
            "blocked_conductance_model": diffusion_bundle.get("blocked_conductance_model"),
            "dry_effective_diffusivity_m2_per_s": dry_bundle.get("effective_diffusivity_m2_per_s"),
            "effective_diffusivity_m2_per_s": final_state.get("effective_diffusivity_m2_per_s", summary.get("effective_diffusivity_m2_per_s")),
            "normalized_effective_diffusivity": final_state.get("normalized_effective_diffusivity", summary.get("normalized_effective_diffusivity")),
            "diffusivity_source": "OpenPNM_Air",
            "diffusivity_field_assumption": "uniform_mean_from_OpenPNM_Air",
            "air_pore_diffusivity_m2_per_s": pore_diff,
            "air_throat_diffusivity_m2_per_s": throat_diff,
            "condensation_rate_coefficient": config.get("water_generation_model", {}).get("condensation_rate_coefficient"),
            "condensation_rate_coefficient_source": config.get("water_generation_model", {}).get("condensation_rate_coefficient_source", "empirical_closure"),
        }
    )
    return summary


def build_case_parameter_audit(
    *,
    config: Mapping[str, Any],
    operating_point_input: Mapping[str, Any],
    case_bundle: Mapping[str, Any],
    vapor_bundle: Mapping[str, Any],
    diffusion_bundle: Mapping[str, Any],
    liquid_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    config = ensure_reporting_defaults(dict(config))
    materials = dict(config.get("materials", {}))
    gdl = dict(config.get("gdl", {}))
    air = case_bundle.get("air")
    vapor_meta = _vapor_diffusivity_metadata(config, case_bundle)
    parameter_entries = {
        "faraday_constant": {"value": FARADAY_CONSTANT_C_PER_MOL, "source": "physical_constant"},
        "gas_constant": {"value": GAS_CONSTANT_J_PER_MOL_K, "source": "physical_constant"},
        "water_molar_mass": {"value": WATER_MOLAR_MASS_KG_PER_MOL, "source": "physical_constant"},
        "oxygen_diffusivity": {"value": _mean_or_none(None if air is None else air["pore.diffusivity"]), "source": "OpenPNM"},
        "water_vapor_diffusivity": {"value": vapor_meta["h2o_vapor_diffusivity_m2_per_s"], "source": vapor_meta["h2o_vapor_diffusivity_source"]},
        "surface_tension": {"value": materials.get("surface_tension_n_per_m"), "source": materials.get("surface_tension_source", "config")},
        "water_density": {"value": materials.get("water_density_kg_per_m3"), "source": materials.get("water_density_source", "config")},
        "contact_angle": {"value": gdl.get("contact_angle_deg"), "source": gdl.get("contact_angle_source", "config")},
        "oxygen_mole_fraction_dry_air": {"value": operating_point_input.get("oxygen_mole_fraction_dry_air"), "source": "user_input"},
        "oxygen_utilization": {"value": operating_point_input.get("oxygen_utilization"), "source": "user_input"},
        "condensation_rate_coefficient": {"value": config.get("water_generation_model", {}).get("condensation_rate_coefficient"), "source": config.get("water_generation_model", {}).get("condensation_rate_coefficient_source", "empirical_closure")},
        "gas_conductance_reduction_factor": {"value": diffusion_bundle.get("gas_conductance_reduction_factor"), "source": "config"},
        "absolute_solver_conductance_floor": {"value": diffusion_bundle.get("absolute_solver_conductance_floor", diffusion_bundle.get("solver_absolute_conductance_floor")), "source": "numerical_safety"},
        "capillary_pressure_model": {"value": liquid_bundle.get("operating_point_generation", {}).get("capillary_pressure_model_active"), "source": "config"},
        "network_geometry_source": {"value": config.get("geometry_source", {}).get("mode"), "source": "surrogate_geometry"},
        "pore_throat_size_source": {"value": config.get("geometry_source", {}).get("mode"), "source": "surrogate_geometry"},
    }
    for entry in parameter_entries.values():
        source = str(entry.get("source"))
        if source not in ALLOWED_PARAMETER_SOURCES:
            entry["source"] = "config"
    return {
        "case_id": operating_point_input.get("case_id", config.get("project", {}).get("case_name")),
        "placement_model": liquid_bundle.get("operating_point_generation", {}).get("liquid_placement_model"),
        "parameter_entries": parameter_entries,
    }


def write_parameter_audit(path: Path, payload: Mapping[str, Any]) -> Path:
    path.write_text(json.dumps(_jsonify(dict(payload)), indent=2), encoding="utf-8")
    return path


def write_generated_parameter_table(output_dir: Path, rows: list[dict[str, Any]], *, filename_prefix: str = "generated_parameter_table") -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    filtered_rows = [{k: v for k, v in row.items() if not str(k).startswith("_")} for row in rows]
    fieldnames = sorted({key for row in filtered_rows for key in row.keys()})
    csv_path = output_dir / f"{filename_prefix}.csv"
    json_path = output_dir / f"{filename_prefix}.json"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in filtered_rows:
            writer.writerow({key: row.get(key) for key in fieldnames})
    json_path.write_text(json.dumps(filtered_rows, indent=2), encoding="utf-8")
    return csv_path, json_path


def build_validation_parameter_audit(
    validation_name: str,
    rows: list[dict[str, Any]],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    parameter_summary: dict[str, Any] = {"validation_name": validation_name, "parameters": {}}
    interesting = [
        "placement_model",
        "capillary_pressure_model_active",
        "current_density_a_per_m2",
        "relative_humidity_cathode",
        "temperature_k",
        "cell_voltage_v",
        "surface_tension_n_per_m",
        "water_density_kg_per_m3",
        "contact_angle_deg",
        "gas_conductance_reduction_factor",
        "absolute_solver_conductance_floor",
        "condensation_rate_coefficient",
        "h2o_vapor_diffusivity_m2_per_s",
    ]
    for key in interesting:
        values = sorted({json.dumps(row.get(key), sort_keys=True) for row in rows})
        parameter_summary["parameters"][key] = {
            "values": [json.loads(v) for v in values],
            "source": "generated_from_validation_rows",
        }
    parameter_summary["config_path"] = cfg.get("_config_path")
    return parameter_summary
