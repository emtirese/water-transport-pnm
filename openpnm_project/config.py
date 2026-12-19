from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any

from .reporting import ensure_reporting_defaults
from .numerical_tolerances import NUMERICAL_TOLERANCES


DEFAULT_MODEL_CHOICES: dict[str, dict[str, Any]] = {
    "oxygen_diffusion": {"enabled": False, "mode": "disabled"},
    "water_source": {"enabled": True, "mode": "operating_point_flux"},
    "vapor_diffusion": {"enabled": True, "mode": "heuristic"},
    "heat_transfer": {"enabled": True, "mode": "uniform"},
    "relative_humidity": {"enabled": True, "mode": "from_vapor_and_temperature"},
    "condensation_detection": {"enabled": True, "mode": "rh_greater_than_one"},
    "liquid_distribution": {"enabled": True, "mode": "managed_by_liquid_model"},
    "electrochemistry": {"enabled": False, "mode": "external_operating_point"},
    "xrm_comparison": {"enabled": False, "mode": "disabled"},
}

DEFAULT_LIQUID_DISTRIBUTION_SETTINGS: dict[str, Any] = {
    "placement_model": "custom_condensation_weighted",
    "capillary_pressure_model": "washburn",
    "ip_seed_mode": "condensation_nucleation",
    "condensation_seed_top_fraction": 0.1,
    "condensation_seed_threshold_fraction": 0.75,
    "min_condensation_seed_count": 1,
    "max_condensation_seed_count": 128,
    "condensation_weight": 0.7,
    "capillary_weight": 0.3,
    "require_ip_reachable": True,
    "require_positive_condensation": False,
    "ip_recompute_each_iteration": True,
    "liquid_persistence_mode": "none",
    "allow_liquid_shrinkage_without_evaporation": False,
    "liquid_fill_score_threshold": 0.5,
    "liquid_empty_score_threshold": 0.35,
    "liquid_score_relaxation_factor": 1.0,
    "throat_blocking_rule": "hybrid",
    "phase_change_iteration_type": "steady_fixed_point",
    "allow_monotonic_accumulation_across_iterations": False,
    "blocked_throat_transport_model": "liquid_diffusion_physical",
    "gas_conductance_reduction_factor": 1e-6,
    "oxygen_diffusivity_liquid_m2_per_s": 2.0e-9,
    "oxygen_henry_dimensionless_cc": 0.03,
}

SUPPORTED_MODEL_MODES: dict[str, set[str]] = {
    "oxygen_diffusion": {"disabled"},
    "water_source": {"operating_point_flux", "bottom_invasion"},
    "vapor_diffusion": {"heuristic", "openpnm_fickian"},
    "heat_transfer": {"uniform", "openpnm_fourier"},
    "relative_humidity": {"from_vapor_and_temperature"},
    "condensation_detection": {"rh_greater_than_one"},
    "liquid_distribution": {"managed_by_liquid_model"},
    "electrochemistry": {"external_operating_point", "voltage_to_current_surrogate"},
    "xrm_comparison": {"disabled", "simple_metrics"},
}


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Merge one JSON configuration overlay without mutating its base."""
    merged = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _load_json(path: str | Path, *, _seen: set[Path] | None = None) -> dict[str, Any]:
    """Load a JSON config, optionally extending one relative base config."""
    resolved = Path(path).resolve()
    seen = set() if _seen is None else set(_seen)
    if resolved in seen:
        raise ValueError(f"Configuration extends cycle detected at {resolved}")
    seen.add(resolved)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    extends = payload.pop("extends", None)
    if extends is None:
        return payload
    if not isinstance(extends, str) or not extends.strip():
        raise ValueError(f"Configuration {resolved} has an invalid 'extends' entry")
    base_path = (resolved.parent / extends).resolve()
    return _deep_update(_load_json(base_path, _seen=seen), payload)


def load_main_config(path: str | Path) -> dict[str, Any]:
    config = _load_json(path)
    config = ensure_reporting_defaults(config)
    required = [
        "project",
        "input_mode",
        "reference_paths",
        "geometry_source",
        "geometry",
        "network",
        "fluid",
        "gdl",
        "operating_point",
        "water_source",
        "xrm_comparison",
        "output",
    ]
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError("Missing main config section(s): " + ", ".join(missing))
    _validate_main_config(config)
    return config


def resolve_liquid_distribution_settings(config: dict[str, Any]) -> dict[str, Any]:
    resolved = copy.deepcopy(DEFAULT_LIQUID_DISTRIBUTION_SETTINGS)
    raw = config.get("liquid_distribution", {})
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("liquid_distribution must be a mapping when provided")
    resolved.update(raw)

    water_generation_model = config.get("water_generation_model", {})
    resolved["condensation_weight"] = float(
        raw.get("condensation_weight", water_generation_model.get("condensation_weight", resolved["condensation_weight"]))
    )
    resolved["capillary_weight"] = float(
        raw.get("capillary_weight", water_generation_model.get("capillary_weight", resolved["capillary_weight"]))
    )
    resolved["liquid_fill_score_threshold"] = float(resolved["liquid_fill_score_threshold"])
    resolved["liquid_empty_score_threshold"] = float(resolved["liquid_empty_score_threshold"])
    resolved["liquid_score_relaxation_factor"] = float(resolved["liquid_score_relaxation_factor"])
    resolved["condensation_seed_top_fraction"] = float(resolved["condensation_seed_top_fraction"])
    resolved["condensation_seed_threshold_fraction"] = float(resolved["condensation_seed_threshold_fraction"])
    resolved["min_condensation_seed_count"] = int(resolved["min_condensation_seed_count"])
    resolved["max_condensation_seed_count"] = int(resolved["max_condensation_seed_count"])
    resolved["require_ip_reachable"] = bool(resolved["require_ip_reachable"])
    resolved["require_positive_condensation"] = bool(resolved["require_positive_condensation"])
    resolved["ip_recompute_each_iteration"] = bool(resolved["ip_recompute_each_iteration"])
    resolved["allow_liquid_shrinkage_without_evaporation"] = bool(
        resolved["allow_liquid_shrinkage_without_evaporation"]
    )
    resolved["allow_monotonic_accumulation_across_iterations"] = bool(
        raw.get(
            "allow_monotonic_accumulation_across_iterations",
            water_generation_model.get(
                "allow_monotonic_accumulation_across_iterations",
                resolved["allow_monotonic_accumulation_across_iterations"],
            ),
        )
    )
    resolved["placement_model"] = str(resolved["placement_model"]).strip().lower()
    resolved["capillary_pressure_model"] = str(resolved["capillary_pressure_model"]).strip().lower()
    resolved["ip_seed_mode"] = str(resolved["ip_seed_mode"]).strip().lower()
    resolved["liquid_persistence_mode"] = str(resolved["liquid_persistence_mode"]).strip().lower()
    resolved["phase_change_iteration_type"] = str(
        raw.get(
            "phase_change_iteration_type",
            water_generation_model.get("phase_change_iteration_type", resolved["phase_change_iteration_type"]),
        )
    ).strip().lower()
    resolved["blocked_throat_transport_model"] = str(
        raw.get(
            "blocked_throat_transport_model",
            raw.get(
                "oxygen_blocked_throat_transport_mode",
                water_generation_model.get(
                    "blocked_throat_transport_model",
                    water_generation_model.get(
                        "oxygen_blocked_throat_transport_mode",
                        resolved["blocked_throat_transport_model"],
                    ),
                ),
            ),
        )
    ).strip().lower()
    resolved["gas_conductance_reduction_factor"] = float(
        raw.get(
            "gas_conductance_reduction_factor",
            water_generation_model.get(
                "gas_conductance_reduction_factor",
                resolved["gas_conductance_reduction_factor"],
            ),
        )
    )
    resolved["oxygen_diffusivity_liquid_m2_per_s"] = float(
        raw.get(
            "oxygen_diffusivity_liquid_m2_per_s",
            water_generation_model.get(
                "oxygen_diffusivity_liquid_m2_per_s",
                resolved["oxygen_diffusivity_liquid_m2_per_s"],
            ),
        )
    )
    resolved["oxygen_henry_dimensionless_cc"] = float(
        raw.get(
            "oxygen_henry_dimensionless_cc",
            water_generation_model.get(
                "oxygen_henry_dimensionless_cc",
                resolved["oxygen_henry_dimensionless_cc"],
            ),
        )
    )
    legacy_throat_rule = str(
        raw.get("throat_blocking_rule", water_generation_model.get("throat_blocking_rule", resolved["throat_blocking_rule"]))
    ).strip().lower()
    legacy_mapping = {
        "selected_conduits": "hybrid",
        "selected_throats_only": "both_neighbor_pores_liquid",
    }
    resolved["throat_blocking_rule"] = legacy_mapping.get(legacy_throat_rule, legacy_throat_rule)
    return resolved


LIQUID_MODEL_MODES = {
    "reduced_aghighi_2017",
    "advanced_persistent_legacy",
    "legacy_ip_diagnostic",
    "legacy_ip_fallback",
}


def resolve_model_route(config: dict[str, Any]) -> dict[str, str]:
    """Resolve the authoritative model route and optional liquid-map implementation."""
    if "final_water_map" in config:
        raise ValueError("final_water_map is deprecated. Use liquid_model.active_mode as the sole liquid-map selector.")
    raw = config.get("liquid_model")
    if not isinstance(raw, dict):
        raise ValueError("liquid_model must be a mapping with required key 'active_mode'")
    mode = str(raw.get("active_mode", "")).strip().lower()
    if mode not in LIQUID_MODEL_MODES:
        raise ValueError(
            "liquid_model.active_mode must be 'reduced_aghighi_2017', 'advanced_persistent_legacy', "
            "'legacy_ip_diagnostic', or 'legacy_ip_fallback'"
        )
    legacy_settings = config.get("liquid_distribution", {})
    if not isinstance(legacy_settings, dict):
        raise ValueError("liquid_distribution must be a mapping when provided")
    has_legacy_placement = "placement_model" in legacy_settings
    if mode in {"reduced_aghighi_2017", "advanced_persistent_legacy"} and has_legacy_placement:
        raise ValueError(
            "liquid_distribution.placement_model is a legacy-IP selector and conflicts with "
            "the reduced or advanced persistent route. Remove it, or explicitly select "
            "legacy_ip_diagnostic/legacy_ip_fallback."
        )
    if mode in {"legacy_ip_diagnostic", "legacy_ip_fallback"} and not has_legacy_placement:
        raise ValueError(
            f"liquid_model.active_mode={mode!r} requires liquid_distribution.placement_model "
            "to explicitly select the legacy IP implementation."
        )
    raw_liquid_choice = dict(config.get("model_choices", {}).get("liquid_distribution", {}))
    if raw_liquid_choice.get("mode") not in {None, "managed_by_liquid_model"}:
        raise ValueError(
            "model_choices.liquid_distribution.mode is deprecated as a liquid-model selector; "
            "use 'managed_by_liquid_model' and liquid_model.active_mode."
        )
    pseudotime_enabled = bool(config.get("global_pseudotime", {}).get("enabled", False))
    if mode in {"advanced_persistent_legacy", "legacy_ip_diagnostic"} and not pseudotime_enabled:
        raise ValueError(f"liquid_model.active_mode={mode!r} requires global_pseudotime.enabled = true")
    if mode == "reduced_aghighi_2017":
        reduced_vapor = config.get("reduced_vapor_transport", {})
        if not isinstance(reduced_vapor, dict):
            raise ValueError("reduced_vapor_transport must be a mapping for reduced_aghighi_2017")
        conductance_model = str(reduced_vapor.get("conductance_model", "paper_eq2_eq3")).strip().lower()
        if conductance_model not in {"openpnm_size_factors", "paper_eq2_eq3"}:
            raise ValueError(
                "reduced_vapor_transport.conductance_model must be 'openpnm_size_factors' or 'paper_eq2_eq3'"
            )
        advanced_flags = {
            "global_pseudotime.enabled": pseudotime_enabled,
            "phase_state.enabled": bool(config.get("phase_state", {}).get("enabled", False)),
            "interfacial_phase_change.enabled": bool(config.get("interfacial_phase_change", {}).get("enabled", False)),
            "reversible_clusters.enabled": bool(config.get("reversible_clusters", {}).get("enabled", False)),
            "oxygen_diagnostic.enabled": bool(config.get("oxygen_diagnostic", {}).get("enabled", False)),
            "model_choices.oxygen_diffusion.enabled": bool(
                config.get("model_choices", {}).get("oxygen_diffusion", {}).get("enabled", False)
            ),
            "model_choices.electrochemistry.enabled": bool(
                config.get("model_choices", {}).get("electrochemistry", {}).get("enabled", False)
            ),
        }
        enabled_advanced = [name for name, enabled in advanced_flags.items() if enabled]
        if enabled_advanced:
            raise ValueError(
                "reduced_aghighi_2017 does not automatically enable advanced features: "
                + ", ".join(enabled_advanced)
            )
        if str(config.get("thermal", {}).get("boundary_model", "")).strip().lower() == "robin_channel_contact_rib":
            raise ValueError(
                "reduced_aghighi_2017 does not use the advanced rib contact-resistance boundary; "
                "select thermal.boundary_model='paper_rib_dirichlet'."
            )
    if mode == "legacy_ip_fallback" and pseudotime_enabled:
        raise ValueError("legacy_ip_fallback requires global_pseudotime.enabled = false")
    return {"active_mode": mode}


def resolve_active_liquid_model(config: dict[str, Any]) -> dict[str, str]:
    """Backward-compatible name for callers that only need the map selector."""
    return resolve_model_route(config)


def resolve_oxygen_diagnostic(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve the optional, post-processing-only O2 transport diagnostic."""
    raw = config.get("oxygen_diagnostic", {})
    if not isinstance(raw, dict):
        raise ValueError("oxygen_diagnostic must be a mapping")
    mode = str(raw.get("mode", "postprocess_fickian")).strip().lower()
    if mode != "postprocess_fickian":
        raise ValueError("oxygen_diagnostic.mode must be 'postprocess_fickian'")
    enabled = bool(raw.get("enabled", False))
    oxygen_choice = dict(config.get("model_choices", {}).get("oxygen_diffusion", {}))
    if bool(oxygen_choice.get("enabled", False)):
        raise ValueError(
            "model_choices.oxygen_diffusion is disabled for the main coupled simulation. "
            "Use oxygen_diagnostic.enabled=true for explicit post-processing."
        )
    return {"enabled": enabled, "mode": mode}


def load_groove_config(path: str | Path) -> dict[str, Any]:
    config = _load_json(path)
    required = ["project", "reference_paths", "groove", "background", "fluid", "output"]
    missing = [key for key in required if key not in config]
    if missing:
        raise KeyError("Missing groove config section(s): " + ", ".join(missing))
    return config


def _validate_positive(section: dict[str, Any], keys: list[str], section_name: str) -> None:
    for key in keys:
        value = float(section[key])
        if value <= 0.0:
            raise ValueError(f"{section_name}.{key} must be positive, got {value!r}")


def _validate_main_config(config: dict[str, Any]) -> None:
    geometry = config["geometry"]
    network = config["network"]
    fluid = config["fluid"]
    gdl = config["gdl"]
    operating_point = config["operating_point"]
    validation = config.get("validation", {})
    input_mode = config.get("input_mode", {})
    xrm_cfg = config.get("xrm_comparison", {})
    water_generation_model = config.get("water_generation_model", {})

    _validate_positive(
        geometry,
        [
            "gdl_thickness_m",
            "channel_width_m",
            "rib_width_m",
            "channel_length_m",
            "channel_height_m",
            "rib_height_m",
        ],
        "geometry",
    )
    geometry_mode = str(network.get("geometry_mode", "structured_cubic")).strip().lower()
    if geometry_mode not in {"structured_cubic", "xrm"}:
        raise ValueError("network.geometry_mode must be 'structured_cubic' or 'xrm'")
    if geometry_mode == "structured_cubic":
        for key in ("nx", "ny", "nz"):
            if int(network[key]) <= 0:
                raise ValueError(f"network.{key} must be a positive integer, got {network[key]!r}")
    _validate_positive(network, ["mu_log_m", "min_diameter_m", "throat_diameter_factor"], "network")
    if int(network["connectivity"]) <= 0:
        raise ValueError(f"network.connectivity must be positive, got {network['connectivity']!r}")

    _validate_positive(fluid, ["temperature_k", "total_pressure_pa", "surface_tension_n_per_m"], "fluid")
    oxygen_fraction = float(fluid.get("oxygen_mole_fraction_dry_air", 0.21))
    if not 0.0 < oxygen_fraction <= 1.0:
        raise ValueError(f"fluid.oxygen_mole_fraction_dry_air must be in (0, 1], got {oxygen_fraction!r}")

    contact_angle = float(gdl["contact_angle_deg"])
    if not 0.0 <= contact_angle <= 180.0:
        raise ValueError(f"gdl.contact_angle_deg must be between 0 and 180 deg, got {contact_angle!r}")

    current_density = float(operating_point["current_density_a_per_m2"])
    if current_density < 0.0:
        raise ValueError(f"operating_point.current_density_a_per_m2 must be non-negative, got {current_density!r}")

    rh_cathode = float(operating_point["relative_humidity_cathode"])
    rh_anode = float(operating_point.get("relative_humidity_anode", 1.0))
    allow_supersaturated = bool(validation.get("allow_relative_humidity_above_one", False))
    rh_upper = 10.0 if allow_supersaturated else 1.0
    if not 0.0 <= rh_cathode <= rh_upper:
        raise ValueError(
            f"operating_point.relative_humidity_cathode must be between 0 and {rh_upper}, got {rh_cathode!r}"
        )
    if not 0.0 <= rh_anode <= rh_upper:
        raise ValueError(
            f"operating_point.relative_humidity_anode must be between 0 and {rh_upper}, got {rh_anode!r}"
        )

    oxygen_utilization = float(operating_point.get("oxygen_utilization", 0.30))
    if not 0.0 <= oxygen_utilization <= 1.0:
        raise ValueError(f"operating_point.oxygen_utilization must be between 0 and 1, got {oxygen_utilization!r}")

    cell_voltage_v = operating_point.get("cell_voltage_v")
    if cell_voltage_v is not None and float(cell_voltage_v) <= 0.0:
        raise ValueError(f"operating_point.cell_voltage_v must be positive when provided, got {cell_voltage_v!r}")

    overpotential_v = operating_point.get("overpotential_v")
    if overpotential_v is not None and float(overpotential_v) < 0.0:
        raise ValueError(f"operating_point.overpotential_v must be non-negative when provided, got {overpotential_v!r}")

    water_source_mode = str(config["water_source"]["mode"]).strip()
    if not water_source_mode:
        raise ValueError("water_source.mode must be a non-empty string")
    pseudo_time_s = float(water_generation_model.get("pseudo_time_s", 1.0))
    if pseudo_time_s < 0.0:
        raise ValueError(f"water_generation_model.pseudo_time_s must be non-negative, got {pseudo_time_s!r}")
    water_density = float(water_generation_model.get("water_density_kg_per_m3", 997.0))
    if water_density <= 0.0:
        raise ValueError(
            f"water_generation_model.water_density_kg_per_m3 must be positive, got {water_density!r}"
        )
    generation_area_mode = str(
        water_generation_model.get("generation_area_mode", "channel_rib_projected_area")
    ).strip().lower()
    if generation_area_mode not in {"channel_rib_projected_area", "active_area"}:
        raise ValueError(
            "water_generation_model.generation_area_mode must be 'channel_rib_projected_area' or 'active_area', "
            f"got {water_generation_model.get('generation_area_mode')!r}"
        )
    liquid_volume_mode = str(water_generation_model.get("liquid_volume_mode", "generated_volume")).strip().lower()
    if liquid_volume_mode not in {"generated_volume", "condensation_limited"}:
        raise ValueError(
            "water_generation_model.liquid_volume_mode must be 'generated_volume' or 'condensation_limited', "
            f"got {water_generation_model.get('liquid_volume_mode')!r}"
        )
    phase_change_mode = str(water_generation_model.get("phase_change_mode", "disabled")).strip().lower()
    if phase_change_mode not in {"disabled", "iterative_condensation_sink"}:
        raise ValueError(
            "water_generation_model.phase_change_mode must be 'disabled' or 'iterative_condensation_sink', "
            f"got {water_generation_model.get('phase_change_mode')!r}"
        )
    condensation_sink_rate_constant = float(
        water_generation_model.get(
            "condensation_rate_coefficient",
            water_generation_model.get("condensation_sink_rate_constant_per_s", 25.0),
        )
    )
    if condensation_sink_rate_constant < 0.0:
        raise ValueError(
            "water_generation_model.condensation_sink_rate_constant_per_s must be non-negative, "
            f"got {condensation_sink_rate_constant!r}"
        )
    phase_change_max_iterations = int(
        water_generation_model.get("max_phase_change_iterations", water_generation_model.get("phase_change_max_iterations", 25))
    )
    if phase_change_max_iterations <= 0:
        raise ValueError(
            "water_generation_model.phase_change_max_iterations must be positive, "
            f"got {phase_change_max_iterations!r}"
        )
    phase_change_mass_balance_tolerance = float(
        water_generation_model.get(
            "phase_change_mass_balance_tolerance_mol_per_s",
            NUMERICAL_TOLERANCES.phase_change_mass_balance_mol_per_s,
        )
    )
    if phase_change_mass_balance_tolerance < 0.0:
        raise ValueError(
            "water_generation_model.phase_change_mass_balance_tolerance_mol_per_s must be non-negative, "
            f"got {phase_change_mass_balance_tolerance!r}"
        )
    phase_change_relative_tolerance = float(
        water_generation_model.get("phase_change_relative_tolerance", NUMERICAL_TOLERANCES.phase_change_field_relative)
    )
    if phase_change_relative_tolerance < 0.0:
        raise ValueError(
            "water_generation_model.phase_change_relative_tolerance must be non-negative, "
            f"got {phase_change_relative_tolerance!r}"
        )
    field_change_tolerance = float(
        water_generation_model.get("field_change_tolerance", phase_change_relative_tolerance)
    )
    if field_change_tolerance < 0.0:
        raise ValueError(
            "water_generation_model.field_change_tolerance must be non-negative, "
            f"got {field_change_tolerance!r}"
        )
    condensation_relaxation_factor = float(
        water_generation_model.get(
            "condensation_sink_relaxation_factor",
            water_generation_model.get("condensation_relaxation_factor", 1.0),
        )
    )
    if not 0.0 <= condensation_relaxation_factor <= 1.0:
        raise ValueError(
            "water_generation_model.condensation_sink_relaxation_factor must be between 0 and 1, "
            f"got {condensation_relaxation_factor!r}"
        )
    liquid_selection_relaxation_factor = float(water_generation_model.get("liquid_selection_relaxation_factor", 1.0))
    if not 0.0 <= liquid_selection_relaxation_factor <= 1.0:
        raise ValueError(
            "water_generation_model.liquid_selection_relaxation_factor must be between 0 and 1, "
            f"got {liquid_selection_relaxation_factor!r}"
        )
    condensation_weight = float(water_generation_model.get("condensation_weight", 0.7))
    capillary_weight = float(water_generation_model.get("capillary_weight", 0.3))
    if condensation_weight < 0.0 or capillary_weight < 0.0:
        raise ValueError(
            "water_generation_model.condensation_weight and capillary_weight must be non-negative"
        )
    throat_blocking_rule = str(water_generation_model.get("throat_blocking_rule", "selected_conduits")).strip().lower()
    if throat_blocking_rule not in {"selected_conduits", "selected_throats_only"}:
        raise ValueError(
            "water_generation_model.throat_blocking_rule must be 'selected_conduits' or 'selected_throats_only', "
            f"got {water_generation_model.get('throat_blocking_rule')!r}"
        )
    gas_conductance_reduction_factor = float(water_generation_model.get("gas_conductance_reduction_factor", 1e-6))
    if gas_conductance_reduction_factor < 0.0:
        raise ValueError(
            "water_generation_model.gas_conductance_reduction_factor must be non-negative, "
            f"got {gas_conductance_reduction_factor!r}"
        )
    blocked_transport_model = str(
        water_generation_model.get("blocked_throat_transport_model", water_generation_model.get("oxygen_blocked_throat_transport_mode", "liquid_diffusion_physical"))
    ).strip().lower()
    if blocked_transport_model not in {"liquid_diffusion_physical", "heuristic_reduced", "impermeable_blocked"}:
        raise ValueError(
            "water_generation_model.blocked_throat_transport_model must be one of "
            "'liquid_diffusion_physical', 'heuristic_reduced', or 'impermeable_blocked', "
            f"got {blocked_transport_model!r}"
        )
    for key in ["oxygen_diffusivity_liquid_m2_per_s", "oxygen_henry_dimensionless_cc"]:
        if key in water_generation_model and float(water_generation_model[key]) < 0.0:
            raise ValueError(f"water_generation_model.{key} must be non-negative, got {water_generation_model[key]!r}")
    min_iterations_before_convergence_check = int(
        water_generation_model.get("min_iterations_before_convergence_check", 2)
    )
    if min_iterations_before_convergence_check < 0:
        raise ValueError(
            "water_generation_model.min_iterations_before_convergence_check must be non-negative, "
            f"got {min_iterations_before_convergence_check!r}"
        )
    mass_balance_relative_tolerance = float(
        water_generation_model.get("mass_balance_relative_tolerance", NUMERICAL_TOLERANCES.mass_balance_relative)
    )
    if mass_balance_relative_tolerance < 0.0:
        raise ValueError(
            "water_generation_model.mass_balance_relative_tolerance must be non-negative, "
            f"got {mass_balance_relative_tolerance!r}"
        )
    for key in [
        "condensation_rate_L1_relative_tolerance",
        "condensation_rate_L2_relative_tolerance",
        "active_field_L1_relative_tolerance",
        "active_field_L2_relative_tolerance",
        "transport_response_relative_tolerance",
    ]:
        value = float(water_generation_model.get(key, field_change_tolerance))
        if value < 0.0:
            raise ValueError(f"water_generation_model.{key} must be non-negative, got {value!r}")
    activity_threshold_fraction = float(
        water_generation_model.get(
            "condensation_rate_activity_threshold_fraction",
            NUMERICAL_TOLERANCES.condensation_rate_activity_fraction,
        )
    )
    if activity_threshold_fraction < 0.0:
        raise ValueError(
            "water_generation_model.condensation_rate_activity_threshold_fraction must be non-negative, "
            f"got {activity_threshold_fraction!r}"
        )
    for key in ["liquid_selection_change_tolerance", "throat_selection_change_tolerance"]:
        value = float(water_generation_model.get(key, 0.0))
        if value < 0.0:
            raise ValueError(f"water_generation_model.{key} must be non-negative, got {value!r}")
    throat_blockage_relaxation_factor = float(water_generation_model.get("throat_blockage_relaxation_factor", 1.0))
    if not 0.0 <= throat_blockage_relaxation_factor <= 1.0:
        raise ValueError(
            "water_generation_model.throat_blockage_relaxation_factor must be between 0 and 1, "
            f"got {throat_blockage_relaxation_factor!r}"
        )

    resolve_active_liquid_model(config)
    resolve_oxygen_diagnostic(config)

    liquid_distribution_settings = resolve_liquid_distribution_settings(config)
    if liquid_distribution_settings["placement_model"] not in {
        "custom_condensation_weighted",
        "condensation_nucleated_ip",
        "openpnm_ip_cl_injection_reference",
    }:
        raise ValueError(
            "liquid_distribution.placement_model must be one of "
            "'custom_condensation_weighted', 'condensation_nucleated_ip', or "
            "'openpnm_ip_cl_injection_reference', "
            f"got {liquid_distribution_settings['placement_model']!r}"
        )
    if liquid_distribution_settings["capillary_pressure_model"] not in {
        "washburn",
        "purcell",
        "sinusoidal_toroidal",
    }:
        raise ValueError(
            "liquid_distribution.capillary_pressure_model must be one of "
            "'washburn', 'purcell', or 'sinusoidal_toroidal', "
            f"got {liquid_distribution_settings['capillary_pressure_model']!r}"
        )
    if liquid_distribution_settings["ip_seed_mode"] not in {
        "cl_side",
        "condensation_nucleation",
        "hybrid_cl_and_condensation",
    }:
        raise ValueError(
            "liquid_distribution.ip_seed_mode must be one of "
            "'cl_side', 'condensation_nucleation', or 'hybrid_cl_and_condensation', "
            f"got {liquid_distribution_settings['ip_seed_mode']!r}"
        )
    if liquid_distribution_settings["liquid_persistence_mode"] not in {
        "none",
        "monotonic_condensation",
        "hysteresis",
    }:
        raise ValueError(
            "liquid_distribution.liquid_persistence_mode must be one of "
            "'none', 'monotonic_condensation', or 'hysteresis', "
            f"got {liquid_distribution_settings['liquid_persistence_mode']!r}"
        )
    if liquid_distribution_settings["phase_change_iteration_type"] not in {"steady_fixed_point", "pseudo_transient"}:
        raise ValueError(
            "liquid_distribution.phase_change_iteration_type must be 'steady_fixed_point' or "
            f"'pseudo_transient', got {liquid_distribution_settings['phase_change_iteration_type']!r}"
        )
    if liquid_distribution_settings["throat_blocking_rule"] not in {
        "both_neighbor_pores_liquid",
        "either_neighbor_pore_liquid",
        "ip_throat_sequence_cutoff",
        "hybrid",
    }:
        raise ValueError(
            "liquid_distribution.throat_blocking_rule must be one of "
            "'both_neighbor_pores_liquid', 'either_neighbor_pore_liquid', "
            "'ip_throat_sequence_cutoff', or 'hybrid', "
            f"got {liquid_distribution_settings['throat_blocking_rule']!r}"
        )
    if liquid_distribution_settings["max_condensation_seed_count"] < liquid_distribution_settings["min_condensation_seed_count"]:
        raise ValueError(
            "liquid_distribution.max_condensation_seed_count must be greater than or equal to "
            "liquid_distribution.min_condensation_seed_count"
        )
    for key in [
        "condensation_seed_top_fraction",
        "condensation_seed_threshold_fraction",
        "condensation_weight",
        "capillary_weight",
        "liquid_fill_score_threshold",
        "liquid_empty_score_threshold",
        "liquid_score_relaxation_factor",
    ]:
        value = float(liquid_distribution_settings[key])
        if value < 0.0:
            raise ValueError(f"liquid_distribution.{key} must be non-negative, got {value!r}")
    if liquid_distribution_settings["blocked_throat_transport_model"] not in {
        "liquid_diffusion_physical",
        "heuristic_reduced",
        "impermeable_blocked",
    }:
        raise ValueError(
            "liquid_distribution.blocked_throat_transport_model must be one of "
            "'liquid_diffusion_physical', 'heuristic_reduced', or 'impermeable_blocked', "
            f"got {liquid_distribution_settings['blocked_throat_transport_model']!r}"
        )
    if liquid_distribution_settings["gas_conductance_reduction_factor"] < 0.0:
        raise ValueError(
            "liquid_distribution.gas_conductance_reduction_factor must be non-negative, "
            f"got {liquid_distribution_settings['gas_conductance_reduction_factor']!r}"
        )
    if liquid_distribution_settings["oxygen_diffusivity_liquid_m2_per_s"] < 0.0:
        raise ValueError(
            "liquid_distribution.oxygen_diffusivity_liquid_m2_per_s must be non-negative, "
            f"got {liquid_distribution_settings['oxygen_diffusivity_liquid_m2_per_s']!r}"
        )
    if liquid_distribution_settings["oxygen_henry_dimensionless_cc"] < 0.0:
        raise ValueError(
            "liquid_distribution.oxygen_henry_dimensionless_cc must be non-negative, "
            f"got {liquid_distribution_settings['oxygen_henry_dimensionless_cc']!r}"
        )
    if liquid_distribution_settings["liquid_persistence_mode"] == "hysteresis":
        if liquid_distribution_settings["liquid_empty_score_threshold"] > liquid_distribution_settings["liquid_fill_score_threshold"]:
            raise ValueError(
                "liquid_distribution.liquid_empty_score_threshold must be less than or equal to "
                "liquid_distribution.liquid_fill_score_threshold when hysteresis is active"
            )

    geometry_source_mode = str(config.get("geometry_source", {}).get("mode", "")).strip().lower()
    if geometry_source_mode not in {"artificial", "paper_informed_channel_rib_channel", "tiff"}:
        raise ValueError(
            "geometry_source.mode must be 'artificial', 'paper_informed_channel_rib_channel', or 'tiff', "
            f"got {config.get('geometry_source', {}).get('mode')!r}"
        )

    input_mode_source = str(input_mode.get("source", "")).strip().lower()
    if input_mode_source not in {"manual", "synthetic_sweep", "notebook_override", "experimental_csv"}:
        raise ValueError(
            "input_mode.source must be one of 'manual', 'synthetic_sweep', "
            "'notebook_override', or 'experimental_csv'"
        )

    xrm_input_type = str(xrm_cfg.get("input_type", "none")).strip().lower()
    if xrm_input_type not in {"none", "npy", "csv_profile"}:
        raise ValueError(
            "xrm_comparison.input_type must be one of 'none', 'npy', or 'csv_profile', "
            f"got {xrm_cfg.get('input_type')!r}"
        )

    resolve_model_choices(config)


def resolve_model_choices(
    config: dict[str, Any],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    merged = copy.deepcopy(DEFAULT_MODEL_CHOICES)
    raw_choices = config.get("model_choices", {})
    if raw_choices is None:
        raw_choices = {}
    if not isinstance(raw_choices, dict):
        raise ValueError("model_choices must be a mapping of model names to {'enabled', 'mode'} sections")

    for model_name, section in raw_choices.items():
        if model_name not in merged:
            raise ValueError(f"Unsupported model_choices entry {model_name!r}")
        if not isinstance(section, dict):
            raise ValueError(f"model_choices.{model_name} must be a mapping")
        merged[model_name].update(section)

    if overrides:
        for model_name, section in overrides.items():
            if model_name not in merged:
                raise ValueError(f"Unsupported model choice override {model_name!r}")
            if not isinstance(section, dict):
                raise ValueError(f"Override for model {model_name!r} must be a mapping")
            merged[model_name].update(section)

    for model_name, section in merged.items():
        if "enabled" not in section or "mode" not in section:
            raise ValueError(
                f"model_choices.{model_name} must contain both 'enabled' and 'mode' keys"
            )
        section["enabled"] = bool(section["enabled"])
        section["mode"] = str(section["mode"]).strip().lower()
        if not section["mode"]:
            raise ValueError(f"model_choices.{model_name}.mode must be a non-empty string")

    _validate_model_choice_dependencies(config, merged)
    return merged


def apply_model_choice_overrides(
    config: dict[str, Any],
    overrides: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    updated = copy.deepcopy(config)
    model_choices = resolve_model_choices(updated, overrides=overrides)
    updated["model_choices"] = model_choices

    water_source_mode = model_choices["water_source"]["mode"]
    if water_source_mode == "operating_point_flux":
        updated["water_source"]["mode"] = "operating_point_generation"
    elif water_source_mode == "bottom_invasion":
        updated["water_source"]["mode"] = "bottom_invasion"

    return updated


def apply_xrm_overrides(
    config: dict[str, Any],
    *,
    enabled: bool | None = None,
    input_path: str | None = None,
    input_type: str | None = None,
) -> dict[str, Any]:
    updated = copy.deepcopy(config)
    xrm_cfg = dict(updated.get("xrm_comparison", {}))
    if enabled is not None:
        xrm_cfg["enabled"] = bool(enabled)
        xrm_cfg["mode"] = "simple_metrics" if enabled else "disabled"
    if input_path is not None:
        xrm_cfg["input_path"] = input_path
    if input_type is not None:
        xrm_cfg["input_type"] = str(input_type).strip().lower()
    updated["xrm_comparison"] = xrm_cfg
    return updated


def ensure_supported_model_choices(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    model_choices = config.get("model_choices")
    if model_choices is None:
        model_choices = resolve_model_choices(config)
        config["model_choices"] = model_choices

    for model_name, section in model_choices.items():
        if not bool(section["enabled"]):
            continue
        mode = str(section["mode"]).strip().lower()
        supported_modes = SUPPORTED_MODEL_MODES.get(model_name, set())
        if mode not in supported_modes:
            raise NotImplementedError(f"Model {model_name!r} with mode {mode!r} is not implemented")

    if bool(model_choices["xrm_comparison"]["enabled"]):
        xrm_path = str(config.get("xrm_comparison", {}).get("input_path", "")).strip()
        if not xrm_path:
            raise ValueError(
                "model_choices.xrm_comparison.enabled is true, but xrm_comparison.input_path is missing"
            )

    return model_choices


def _validate_model_choice_dependencies(
    config: dict[str, Any],
    model_choices: dict[str, dict[str, Any]],
) -> None:
    rh_choice = model_choices["relative_humidity"]
    vapor_choice = model_choices["vapor_diffusion"]
    condensation_choice = model_choices["condensation_detection"]
    liquid_choice = model_choices["liquid_distribution"]
    oxygen_choice = model_choices["oxygen_diffusion"]
    water_source_choice = model_choices["water_source"]

    if bool(rh_choice["enabled"]) and rh_choice["mode"] == "from_vapor_and_temperature":
        if not bool(vapor_choice["enabled"]):
            raise ValueError(
                "model_choices.relative_humidity requires model_choices.vapor_diffusion.enabled = true "
                "for mode 'from_vapor_and_temperature'"
            )

    if bool(condensation_choice["enabled"]) and not bool(rh_choice["enabled"]):
        raise ValueError("model_choices.condensation_detection requires relative_humidity to be enabled")

    if bool(liquid_choice["enabled"]) and not bool(water_source_choice["enabled"]):
        raise ValueError("model_choices.liquid_distribution currently requires water_source to be enabled")

    if bool(oxygen_choice["enabled"]):
        raise ValueError(
            "model_choices.oxygen_diffusion must remain disabled in the main coupled simulation; "
            "use oxygen_diagnostic.enabled for post-processing."
        )

    if bool(model_choices["xrm_comparison"]["enabled"]):
        xrm_path = str(config.get("xrm_comparison", {}).get("input_path", "")).strip()
        if not xrm_path:
            raise ValueError(
                "model_choices.xrm_comparison requires xrm_comparison.input_path when enabled"
            )


def resolve_output_dir(project_root: Path, output_dir: str, case_name: str) -> Path:
    base = Path(output_dir)
    if not base.is_absolute():
        result_root = os.environ.get("WTPNM_RESULTS_ROOT")
        if result_root and base.parts and base.parts[0] == "outputs":
            external_root = Path(result_root)
            if not external_root.is_absolute():
                raise ValueError("WTPNM_RESULTS_ROOT must be an absolute path")
            if ".." in base.parts:
                raise ValueError("Output directory cannot escape WTPNM_RESULTS_ROOT")
            external_root = external_root.resolve()
            base = (external_root / base).resolve()
            if not base.is_relative_to(external_root):
                raise ValueError("Output directory cannot escape WTPNM_RESULTS_ROOT")
        else:
            base = (project_root / base).resolve()
    out_dir = base / case_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir
