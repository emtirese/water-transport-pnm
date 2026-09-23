from __future__ import annotations

import csv
import gc
import json
import shutil
from itertools import product
from pathlib import Path
from typing import Any, Mapping

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from .condensation_validation import (
    load_condensation_validation_case,
    run_three_case_B2_phase_change_model_comparison_from_base_config,
    run_two_case_B2_comparison,
    write_existing_three_case_B2_model_comparison_summary,
    write_plot_inventory,
)
from .main_figures import _make_pore_grid
from .validation_visual_maps import (
    compute_in_plane_liquid_saturation,
    compute_in_plane_o2_accessibility,
    compute_projected_liquid_map,
    compute_through_plane_saturation_profile,
    compute_wettability_pattern_map,
    load_case_visual_data,
    map_pore_values_to_xy_grid,
    map_pore_values_to_z_profile,
    plot_xy_field,
    plot_z_profile,
)
from ..config import load_main_config
from ..reporting import build_validation_parameter_audit, write_generated_parameter_table, write_parameter_audit
from ..steps.diffusion import occupancy_at_pressure, run_diffusion
from ..steps.operating_point_inputs import resolved_operating_point_from_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs" / "validation"
COMPARISON_ROOT = PROJECT_ROOT / "outputs" / "comparison_panels"
LEGACY_INTERNAL_ROOT = COMPARISON_ROOT / "three_case_B2_phase_change_validation"
INTERNAL_VALIDATION_ROOT = COMPARISON_ROOT / "validation_internal_B2_three_case_operating_points"
MODEL_COMPARISON_ROOT = COMPARISON_ROOT / "model_implementation_comparison" / "internal_B2_three_case"

VALIDATION_EXECUTION_MODES = {"run_and_plot", "raw_only", "plot_only"}
VALIDATION_LEVEL_PLOT_OUTPUTS_ENABLED = True


def _normalise_execution_mode(execution_mode: str | None) -> str:
    """Return a supported validation execution mode.

    The notebook and CLI both pass this keyword. Older validation-suite versions
    did not accept it, so keep the handling central and backward-compatible.
    """
    mode = "run_and_plot" if execution_mode is None else str(execution_mode).strip()
    if not mode:
        mode = "run_and_plot"
    if mode not in VALIDATION_EXECUTION_MODES:
        raise ValueError(
            f"Unsupported validation execution_mode={mode!r}. "
            f"Expected one of {sorted(VALIDATION_EXECUTION_MODES)}."
        )
    return mode


def _case_plot_mode_from_execution_mode(execution_mode: str | None) -> str:
    """Map validation execution mode to per-case plot generation behavior."""
    mode = _normalise_execution_mode(execution_mode)
    return "none" if mode in {"raw_only", "plot_only"} else "representative"


def _validation_level_plots_enabled(execution_mode: str | None) -> bool:
    """Return whether validation-level figures should be written.

    ``raw_only`` means: run/load the validation cases and write CSV/JSON
    summaries/manifests only.  It intentionally suppresses both per-case plots
    and cross-case validation figures.  ``plot_only`` and ``run_and_plot`` are
    allowed to write validation-level figures.
    """
    return _normalise_execution_mode(execution_mode) != "raw_only"


PRESET_PATH = CONFIG_DIR / "validation_sweep_presets.json"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _ensure_output_parent(path: str | Path) -> Path:
    """Return *path* as a Path and create its parent directory.

    Validation plots may be routed into nested core/supplementary/diagnostics
    folders.  The plotting helpers should be robust when the output tree has
    been cleaned before a run, so every save operation creates its parent.
    """
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _save_validation_figure(fig: Any, path: str | Path, **kwargs: Any) -> Path:
    """Save a matplotlib figure after creating the destination directory.

    In ``raw_only`` validation mode, validation-level figures are intentionally
    suppressed.  The plotting functions may still be called to keep code paths
    simple, but this helper returns the intended path without writing an image.
    The plot manifest will then mark the plot as not generated.
    """
    output_path = Path(path)
    if not VALIDATION_LEVEL_PLOT_OUTPUTS_ENABLED:
        return output_path
    output_path = _ensure_output_parent(output_path)
    fig.savefig(output_path, **kwargs)
    return output_path


def _copy_file(src: Path, dst: Path) -> Path | None:
    if not VALIDATION_LEVEL_PLOT_OUTPUTS_ENABLED:
        return None
    if not src.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def _copy_tree_contents(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def _cleanup_validation_root_files(folder: Path) -> None:
    if not folder.exists():
        return
    targets = [folder, folder / "core", folder / "supplementary", folder / "diagnostics"]
    for target in targets:
        if not target.exists():
            continue
        for item in target.iterdir():
            if item.is_file() and item.suffix.lower() in {".png", ".gif"}:
                item.unlink()


def _load_validation_config(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"Validation config not found: {path}")
    cfg = _read_json(path)
    cfg["_config_path"] = str(path)
    return cfg


def load_validation_sweep_presets(path: Path = PRESET_PATH) -> dict[str, dict[str, Any]]:
    payload = _read_json(path)
    presets = payload.get("presets", [])
    return {str(item["preset_name"]): dict(item) for item in presets}


def _safe_case_token(value: Any) -> str:
    text = str(value).strip().replace("-", "m").replace(".", "p")
    allowed = []
    for char in text:
        if char.isalnum() or char == "_":
            allowed.append(char.lower())
        else:
            allowed.append("_")
    token = "".join(allowed).strip("_")
    while "__" in token:
        token = token.replace("__", "_")
    return token or "value"


def _float_token(value: float, *, decimals: int = 3) -> str:
    return _safe_case_token(f"{float(value):.{decimals}f}")


def _base_validation_operating_point(base_config: dict[str, Any]) -> dict[str, Any]:
    point = dict(resolved_operating_point_from_config(base_config))
    point.setdefault("source", "manual")
    return point


def _build_capillary_pc_standard_rows(preset: dict[str, Any]) -> list[dict[str, Any]]:
    """Build material-parameter cases for Pc-S validation.

    Only parameters that are actually applied to the shared structured workflow are
    included as active sweep dimensions. Geometry/wettability labels are kept fixed
    until real geometry-profile and wettability-field switching is implemented.
    """
    defaults = dict(preset.get("default_values", {}))
    capillary_models = list(defaults.get("capillary_pressure_models", ["washburn", "purcell", "sinusoidal_toroidal"]))
    contact_angles = list(defaults.get("contact_angle_deg_values", [80, 100, 120, 140]))
    surface_tensions = list(defaults.get("surface_tension_n_per_m_values", [0.062, 0.072]))
    default_theta = float(120.0 if 120 in [float(v) for v in contact_angles] else (contact_angles[2] if len(contact_angles) >= 3 else contact_angles[0]))
    default_sigma = float(0.072 if 0.072 in [float(v) for v in surface_tensions] else surface_tensions[0])
    rows: list[dict[str, Any]] = []

    def add_row(model: str, theta: float, sigma: float, tag: str) -> None:
        rows.append(
            {
                "case_name": (
                    f"{tag}_pcmodel_{_safe_case_token(model)}"
                    f"_theta_{int(float(theta))}"
                    f"_sigma_{_float_token(float(sigma))}"
                ),
                "config_overrides": {
                    "gdl": {"contact_angle_deg": float(theta)},
                    "fluid": {"surface_tension_n_per_m": float(sigma)},
                    "materials": {"surface_tension_n_per_m": float(sigma)},
                    "liquid_distribution": {"capillary_pressure_model": str(model)},
                },
                "metadata": {
                    "preset_name": preset["preset_name"],
                    "capillary_pressure_model": str(model),
                    "contact_angle_deg": float(theta),
                    "surface_tension_n_per_m": float(sigma),
                    "geometry_profile": "current_structured_surrogate",
                    "wettability_mode": "uniform_from_contact_angle",
                    "sweep_state_type": "capillary_material_case",
                    "track1_curve_family": str(tag),
                    "reference_contact_angle_deg": float(default_theta),
                    "reference_surface_tension_n_per_m": float(default_sigma),
                },
            }
        )

    for model in capillary_models:
        add_row(str(model), default_theta, default_sigma, "model")
    for theta in contact_angles:
        add_row("washburn", float(theta), default_sigma, "theta")
    for sigma in surface_tensions:
        add_row("washburn", default_theta, float(sigma), "sigma")

    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique[row["case_name"]] = row
    return list(unique.values())

def _build_visual_water_distribution_rows(preset: dict[str, Any]) -> list[dict[str, Any]]:
    defaults = dict(preset.get("default_values", {}))
    saturation_levels = list(defaults.get("selected_saturation_levels", [0.05, 0.1, 0.2, 0.35]))
    geometry_profiles = list(defaults.get("selected_geometry_profiles", ["current_structured_surrogate", "inhomogeneous_thickness_surrogate", "rib_channel_surrogate"]))
    rows: list[dict[str, Any]] = []
    for geometry_profile in geometry_profiles:
        for saturation in saturation_levels:
            rows.append(
                {
                    "case_name": f"sat_{_float_token(float(saturation))}_geometry_{_safe_case_token(geometry_profile)}",
                    "config_overrides": {
                        "liquid_distribution": {"placement_model": "openpnm_ip_cl_injection_reference"},
                    },
                    "metadata": {
                        "preset_name": preset["preset_name"],
                        "selected_saturation_level": float(saturation),
                        "geometry_profile": str(geometry_profile),
                        "visualization_plane": "YZ",
                        "runtime_warning": "geometry_profile is currently recorded as validation metadata only.",
                    },
                    "derived_row_mode": "pressure_matched_saturation",
                }
            )
    return rows


def _build_relative_diffusivity_rows(preset: dict[str, Any]) -> list[dict[str, Any]]:
    """Build pressure-sequence relative-diffusivity validation cases.

    A Tranter/Garcia-style relative-diffusivity curve must contain many
    saturation states along one capillary-pressure sequence, not one final point
    per geometry/case.  Each row produced here runs one base invasion case;
    _create_garcia_validation expands it into pressure-sequence points.
    """
    defaults = dict(preset.get("default_values", {}))
    capillary_models = list(defaults.get("capillary_pressure_models", ["washburn"]))
    throat_blocking_rules = list(defaults.get("throat_blocking_rules", ["hybrid"]))
    transport_models = list(defaults.get("blocked_throat_transport_models", ["liquid_diffusion_physical"]))
    gas_reduction_factors = list(defaults.get("gas_conductance_reduction_factors", [1e-6]))
    pressure_sequence_points = int(defaults.get("pressure_sequence_points", 40))
    rows: list[dict[str, Any]] = []

    for model, rule, transport_model in product(capillary_models, throat_blocking_rules, transport_models):
        for factor in ([None] if str(transport_model) == "liquid_diffusion_physical" else gas_reduction_factors):
            case_token = f"pressure_sequence_pcmodel_{_safe_case_token(model)}_rule_{_safe_case_token(rule)}_otrans_{_safe_case_token(transport_model)}"
            if factor is not None:
                case_token += f"_gred_{_safe_case_token(factor)}"
            liquid_distribution = {
                "placement_model": "openpnm_ip_cl_injection_reference",
                "capillary_pressure_model": str(model),
                "throat_blocking_rule": str(rule),
                "blocked_throat_transport_model": str(transport_model),
            }
            if factor is not None:
                liquid_distribution["gas_conductance_reduction_factor"] = float(factor)
            rows.append(
                {
                    "case_name": case_token,
                    "config_overrides": {"liquid_distribution": liquid_distribution},
                    "metadata": {
                        "preset_name": preset["preset_name"],
                        "saturation_source_mode": "pressure_sequence",
                        "pressure_sequence_points": pressure_sequence_points,
                        "capillary_pressure_model": str(model),
                        "throat_blocking_rule": str(rule),
                        "blocked_throat_transport_model": str(transport_model),
                        "gas_conductance_reduction_factor": None if factor is None else float(factor),
                        "geometry_profile": "current_structured_surrogate",
                        "sweep_state_type": "pressure_sequence_relative_diffusivity",
                    },
                    "derived_row_mode": "pressure_sequence_relative_diffusivity",
                }
            )
    return rows

def _build_operating_current_rh_rows(preset: dict[str, Any]) -> list[dict[str, Any]]:
    defaults = dict(preset.get("default_values", {}))
    current_values = list(defaults.get("current_density_a_per_m2_values", [0, 2500, 5000, 7500, 10000, 12500, 15000, 17500, 20000]))
    rh_values = list(defaults.get("relative_humidity_cathode_values", [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))
    temperature_values = list(defaults.get("temperature_k_values", [353.15]))
    cell_voltage_values = list(defaults.get("cell_voltage_v_values", [0.5]))
    placement_models = list(defaults.get("placement_models_for_operating_sweep", ["condensation_nucleated_ip"]))
    rows: list[dict[str, Any]] = []
    for model in placement_models:
        for temperature in temperature_values:
            for voltage in cell_voltage_values:
                for rh in rh_values:
                    for current in current_values:
                        rows.append(
                            {
                                "case_name": (
                                    f"i_{int(current)}_rh_{_float_token(float(rh), decimals=2)}"
                                    f"_t_{_float_token(float(temperature), decimals=2)}"
                                    f"_v_{_float_token(float(voltage), decimals=2)}"
                                    f"_model_{_safe_case_token(model)}"
                                ),
                                "operating_point_overrides": {
                                    "temperature_k": float(temperature),
                                    "relative_humidity_cathode": float(rh),
                                    "current_density_a_per_m2": float(current),
                                    "cell_voltage_v": float(voltage),
                                },
                                "config_overrides": {
                                    "liquid_distribution": {"placement_model": model},
                                },
                                "metadata": {
                                    "preset_name": preset["preset_name"],
                                    "current_density_a_per_m2": float(current),
                                    "relative_humidity_cathode": float(rh),
                                    "temperature_k": float(temperature),
                                    "cell_voltage_v": float(voltage),
                                    "placement_model": model,
                                },
                            }
                        )
    return rows


def _build_cartesian_rows_from_preset(preset: dict[str, Any]) -> list[dict[str, Any]]:
    """Build full Cartesian parameter rows for supported validation presets."""
    name = str(preset["preset_name"])
    defaults = dict(preset.get("default_values", {}))
    if name == "capillary_pc_saturation_standard":
        rows: list[dict[str, Any]] = []
        for model, theta, sigma in product(
            defaults.get("capillary_pressure_models", ["washburn"]),
            defaults.get("contact_angle_deg_values", [120]),
            defaults.get("surface_tension_n_per_m_values", [0.062]),
        ):
            rows.append(
                {
                    "case_name": f"pcmodel_{_safe_case_token(model)}_theta_{int(float(theta))}_sigma_{_float_token(float(sigma))}",
                    "config_overrides": {
                        "gdl": {"contact_angle_deg": float(theta)},
                        "fluid": {"surface_tension_n_per_m": float(sigma)},
                        "materials": {"surface_tension_n_per_m": float(sigma)},
                        "liquid_distribution": {"capillary_pressure_model": str(model)},
                    },
                    "metadata": {
                        "preset_name": name,
                        "capillary_pressure_model": str(model),
                        "contact_angle_deg": float(theta),
                        "surface_tension_n_per_m": float(sigma),
                        "geometry_profile": "current_structured_surrogate",
                        "wettability_mode": "uniform_from_contact_angle",
                        "sweep_state_type": "capillary_material_case",
                    "track1_curve_family": str(tag),
                    "reference_contact_angle_deg": float(default_theta),
                    "reference_surface_tension_n_per_m": float(default_sigma),
                    },
                }
            )
        return rows
    if name == "visual_water_distribution_standard":
        return _build_visual_water_distribution_rows(preset)
    if name == "relative_diffusivity_saturation_standard":
        return _build_relative_diffusivity_rows(preset)
    if name == "operating_current_rh_standard":
        return _build_operating_current_rh_rows(preset)
    return []

def build_parameter_rows_from_preset(
    preset_name: str,
    run_mode: str = "standard",
    *,
    selected_cases: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    presets = load_validation_sweep_presets()
    if preset_name not in presets:
        raise KeyError(f"Unknown validation sweep preset: {preset_name}")
    preset = presets[preset_name]
    mode = str(run_mode).strip().lower()
    if mode in {"selected", "selected_cases_only"}:
        return list(selected_cases or [])
    if mode in {"cartesian", "cartesian_product"}:
        return _build_cartesian_rows_from_preset(preset)
    if mode not in {"standard", "default", "only_standard_combinations"}:
        raise ValueError(f"Unsupported validation sweep run mode: {run_mode!r}")
    if preset_name == "capillary_pc_saturation_standard":
        return _build_capillary_pc_standard_rows(preset)
    if preset_name == "visual_water_distribution_standard":
        return _build_visual_water_distribution_rows(preset)
    if preset_name == "relative_diffusivity_saturation_standard":
        return _build_relative_diffusivity_rows(preset)
    if preset_name == "operating_current_rh_standard":
        return _build_operating_current_rh_rows(preset)
    return []


def _write_validation_readme(folder: Path, cfg: dict[str, Any]) -> Path:
    refs = cfg["validation"].get("literature_reference", [])
    purpose = cfg["validation"].get("purpose", "")
    stage = cfg["validation"].get("implementation_stage", "")
    geometry = cfg["validation"].get("geometry_profile", "")
    limits = cfg["validation"].get("limitations_note", "")
    active_models = cfg["validation"].get("active_models_note", [])
    publication = cfg["validation"].get("plots", {}).get("publication_core", [])
    supplementary = cfg["validation"].get("plots", {}).get("supplementary", [])
    diagnostics = cfg["validation"].get("plots", {}).get("diagnostics", [])
    acceptance = cfg["validation"].get("acceptance_criteria", [])
    operating = cfg["validation"].get("operating_cases", "common_A_B_C_operating_points")
    lines = [
        f"# {cfg['validation']['folder_name']}",
        "",
        "## Relevant paper(s)",
    ]
    lines.extend([f"* {ref}" for ref in refs] or ["* Internal project validation"])
    lines.extend(
        [
            "",
            "## Purpose",
            purpose,
            "",
            "## Implementation stage",
            stage,
            "",
            "## Active operating parameters",
            f"Using: `{operating}`",
            "",
            "## Geometry profile",
            geometry,
            "",
            "## Active models",
        ]
    )
    lines.extend([f"* {item}" for item in active_models] or ["* Uses the shared pipeline models selected by the validation config."])
    lines.extend(["", "## Expected publication-core plots"])
    lines.extend([f"* {name}" for name in publication] or ["* None"])
    lines.extend(["", "## Supplementary plots"])
    lines.extend([f"* {name}" for name in supplementary] or ["* None"])
    lines.extend(["", "## Diagnostic plots"])
    lines.extend([f"* {name}" for name in diagnostics] or ["* None"])
    lines.extend(["", "## Acceptance criteria"])
    lines.extend([f"* {item}" for item in acceptance] or ["* See validation manifest."])
    lines.extend(["", "## Limitations", limits or "See validation manifest for current limitations."])
    path = folder / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _plot_bc_schematic(path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    ax.add_patch(plt.Rectangle((0.08, 0.15), 0.72, 0.55, facecolor="#d8e6f3", edgecolor="black", linewidth=1.4))
    ax.add_patch(plt.Rectangle((0.08, 0.73), 0.36, 0.12, facecolor="#7fb3d5", edgecolor="black"))
    ax.add_patch(plt.Rectangle((0.44, 0.73), 0.36, 0.12, facecolor="#566573", edgecolor="black"))
    ax.text(0.26, 0.79, "Channel side", ha="center", va="center", fontsize=11, color="white")
    ax.text(0.62, 0.79, "Rib side", ha="center", va="center", fontsize=11, color="white")
    ax.text(0.44, 0.42, "GDL domain", ha="center", va="center", fontsize=12)
    ax.annotate("CL/GDL water source", xy=(0.44, 0.14), xytext=(0.44, 0.03), arrowprops=dict(arrowstyle="->"), ha="center")
    ax.annotate("Cathode RH boundary", xy=(0.26, 0.73), xytext=(0.03, 0.86), arrowprops=dict(arrowstyle="->"))
    ax.annotate("No-flux rib boundary", xy=(0.62, 0.73), xytext=(0.88, 0.86), arrowprops=dict(arrowstyle="->"))
    ax.text(0.86, 0.42, "O$_2$ outflow\nthrough GDL", ha="center", va="center", fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.suptitle("Geometry and boundary-condition schematic", fontsize=14)
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_bar_summary(rows: list[dict[str, Any]], x_key: str, y_keys: list[tuple[str, str]], title: str, path: Path) -> Path:
    labels = [str(row[x_key]) for row in rows]
    fig, axes = plt.subplots(1, len(y_keys), figsize=(5.2 * len(y_keys), 4.4))
    if len(y_keys) == 1:
        axes = [axes]
    for ax, (key, label) in zip(axes, y_keys, strict=False):
        vals = [float(row.get(key, 0.0) or 0.0) for row in rows]
        ax.bar(labels, vals, color="#2E86AB")
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.84)
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _format_group_value(value: Any) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def _short_group_key_name(key: str) -> str:
    aliases = {
        "capillary_pressure_model": "model",
        "contact_angle_deg": "theta",
        "surface_tension_n_per_m": "sigma",
        "geometry_profile": "geometry",
        "wettability_mode": "wettability",
        "saturation_source_mode": "source",
        "throat_blocking_rule": "blocking",
        "gas_conductance_reduction_factor": "g_red",
        "blocked_throat_transport_model": "blocked O2 model",
    }
    return aliases.get(key, key.replace("_", " "))


def _group_key_tuple(row: Mapping[str, Any], group_keys: list[str]) -> tuple[Any, ...]:
    return tuple(row.get(key, "default") for key in group_keys)


def _group_label(row: Mapping[str, Any], group_keys: list[str]) -> str:
    if len(group_keys) == 1:
        return _format_group_value(row.get(group_keys[0], "default"))
    parts = []
    for key in group_keys:
        value = row.get(key)
        if value is None:
            continue
        parts.append(f"{_short_group_key_name(key)}={_format_group_value(value)}")
    return " | ".join(parts) if parts else "default"


def _plot_scatter(
    rows: list[dict[str, Any]],
    x_key: str,
    y_key: str,
    hue_key: str | list[str] | tuple[str, ...],
    title: str,
    path: Path,
) -> Path:
    """Plot connected curves without mixing independent sweep segments.

    If ``hue_key`` is a list/tuple, the line grouping uses the full tuple of
    sweep-defining variables.  This is required for Pc-S curves: rows that
    differ in contact angle, surface tension, geometry, or wettability are
    independent material curves and must not be connected only because they use
    the same capillary-pressure model.
    """
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    group_keys = [str(hue_key)] if isinstance(hue_key, str) else [str(key) for key in hue_key]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        if row.get(x_key) is None or row.get(y_key) is None:
            continue
        try:
            float(row[x_key])
            float(row[y_key])
        except (TypeError, ValueError):
            continue
        groups.setdefault(_group_key_tuple(row, group_keys), []).append(row)
    colors = ["#2E86AB", "#D1495B", "#3CAEA3", "#8E6C8A", "#F18F01", "#5B8E7D", "#6A4C93", "#A23B72"]
    for idx_group, (_group, items) in enumerate(sorted(groups.items(), key=lambda item: _group_label(item[1][0], group_keys))):
        ordered = sorted(items, key=lambda item: float(item[x_key]))
        label = _group_label(ordered[0], group_keys)
        ax.plot(
            [float(item[x_key]) for item in ordered],
            [float(item[y_key]) for item in ordered],
            marker="o",
            linewidth=1.4,
            markersize=4.2,
            label=label,
            color=colors[idx_group % len(colors)],
        )
    ax.set_xlabel(x_key.replace("_", " "))
    ax.set_ylabel(y_key.replace("_", " "))
    ax.set_title(title)
    ax.grid(alpha=0.25)
    if groups:
        ax.legend(frameon=True, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path

def _plot_grouped_metric_vs_x(
    rows: list[dict[str, Any]],
    *,
    x_key: str,
    y_key: str,
    group_key: str,
    title: str,
    y_label: str,
    path: Path,
) -> Path | None:
    valid = [row for row in rows if row.get(x_key) is not None and row.get(y_key) is not None]
    if not valid:
        return None
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in valid:
        groups.setdefault(str(row.get(group_key, "default")), []).append(row)
    colors = ["#2E86AB", "#D1495B", "#3CAEA3", "#8E6C8A", "#F18F01", "#5B8E7D"]
    for color, (group, items) in zip(colors, groups.items(), strict=False):
        ordered = sorted(items, key=lambda item: float(item[x_key]))
        ax.plot(
            [float(item[x_key]) for item in ordered],
            [float(item[y_key]) for item in ordered],
            marker="o",
            linewidth=1.8,
            label=group,
            color=color,
        )
    ax.set_title(title)
    ax.set_xlabel(x_key.replace("_", " "))
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_normalized_diffusivity_vs_saturation(
    rows: list[dict[str, Any]],
    path: Path,
) -> tuple[Path | None, list[str]]:
    valid_rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for row in rows:
        norm = row.get("normalized_effective_diffusivity")
        if norm is None:
            dry = row.get("dry_effective_diffusivity_m2_per_s")
            eff = row.get("effective_diffusivity_m2_per_s")
            if dry not in (None, 0, 0.0) and eff is not None:
                norm = float(eff) / float(dry)
                row["normalized_effective_diffusivity"] = norm
        if norm is None or row.get("mean_liquid_saturation") is None:
            skipped.append(str(row.get("case_name", row.get("label", "unknown"))))
            continue
        valid_rows.append(row)
    if not valid_rows:
        return None, skipped
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    group_keys = [
        "capillary_pressure_model",
        "throat_blocking_rule",
        "blocked_throat_transport_model",
        "gas_conductance_reduction_factor",
        "geometry_profile",
        "saturation_source_mode",
    ]
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in valid_rows:
        groups.setdefault(_group_key_tuple(row, group_keys), []).append(row)
    colors = ["#D1495B", "#2E86AB", "#3CAEA3", "#8E6C8A", "#F18F01", "#5B8E7D", "#6A4C93", "#A23B72"]
    for idx_group, (_group, items) in enumerate(sorted(groups.items(), key=lambda item: _group_label(item[1][0], group_keys))):
        ordered = sorted(items, key=lambda item: float(item["mean_liquid_saturation"]))
        ax.plot(
            [float(item["mean_liquid_saturation"]) for item in ordered],
            [float(item["normalized_effective_diffusivity"]) for item in ordered],
            marker="o",
            linewidth=1.8,
            label=_group_label(ordered[0], group_keys),
            color=colors[idx_group % len(colors)],
        )
    ax.set_title("relative_diffusivity_vs_saturation")
    ax.set_xlabel("Mean liquid saturation")
    ax.set_ylabel("D_eff / D_dry")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path, skipped


def _stitch_case_images(case_dirs: dict[str, Path], filename: str, title: str, output_path: Path) -> Path:
    images: list[tuple[str, Path]] = []
    for label, case_dir in case_dirs.items():
        image_path = case_dir / filename
        if image_path.exists():
            images.append((label, image_path))
    if not images:
        return _plot_text_placeholder(output_path, title, f"Missing source image: {filename}")
    fig, axes = plt.subplots(1, len(images), figsize=(6.0 * len(images), 5.0))
    if len(images) == 1:
        axes = [axes]
    for ax, (label, image_path) in zip(axes, images, strict=False):
        ax.imshow(mpimg.imread(image_path))
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.88)
    _save_validation_figure(fig, output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _plot_text_placeholder(path: Path, title: str, message: str) -> Path:
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.axis("off")
    ax.text(0.5, 0.62, title, ha="center", va="center", fontsize=14, weight="bold")
    ax.text(0.5, 0.35, message, ha="center", va="center", fontsize=11, wrap=True)
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _project_case_field_xy(case_dir: Path, field_key: str, title: str, path: Path, *, invert: bool = False) -> Path:
    diag = np.load(case_dir / "diagnostic_fields.npz")
    ix = np.asarray(diag["Ix"], dtype=int)
    iy = np.asarray(diag["Iy"], dtype=int)
    values = np.asarray(diag[field_key], dtype=float)
    if invert:
        values = 1.0 - values
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    grid = np.full((nx, ny), np.nan, dtype=float)
    counts = np.zeros((nx, ny), dtype=float)
    for x, y, value in zip(ix, iy, values, strict=False):
        if not np.isfinite(value):
            continue
        if not np.isfinite(grid[x, y]):
            grid[x, y] = 0.0
        grid[x, y] += value
        counts[x, y] += 1.0
    mask = counts > 0.0
    grid[mask] = grid[mask] / counts[mask]
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    im = ax.imshow(grid.T, origin="lower", aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("x index")
    ax.set_ylabel("y index")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _through_plane_profile_from_case(case_dir: Path, path: Path) -> Path:
    with np.load(case_dir / "diagnostic_fields.npz") as diag:
        iz = np.asarray(diag["Iz"], dtype=int)
        occ = np.asarray(diag["pore_occupancy"], dtype=float)
    nz = int(iz.max()) + 1
    profile = np.zeros(nz, dtype=float)
    for z in range(nz):
        mask = iz == z
        profile[z] = float(np.mean(occ[mask])) if np.any(mask) else np.nan
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.plot(np.arange(nz), profile, marker="o", linewidth=1.8, color="#2E86AB")
    ax.set_title("Through-plane saturation profile")
    ax.set_xlabel("z layer index")
    ax.set_ylabel("Mean pore occupancy")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _write_plot_manifest(folder: Path, entries: list[dict[str, Any]]) -> Path:
    return _write_json(folder / "plot_manifest.json", entries)


def _category_dirs(folder: Path) -> dict[str, Path]:
    dirs = {
        "publication_core": folder / "core",
        "supplementary": folder / "supplementary",
        "diagnostic": folder / "diagnostics",
        "deprecated": PROJECT_ROOT / "outputs" / "archive",
    }
    for key, path in dirs.items():
        if key != "deprecated":
            path.mkdir(parents=True, exist_ok=True)
    return dirs


def _stage_plot_outputs(
    folder: Path,
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    dirs = _category_dirs(folder)
    staged: list[dict[str, Any]] = []
    for entry in entries:
        new_entry = dict(entry)
        new_entry["category"] = new_entry.get("plot_category")
        new_entry["path"] = new_entry.get("absolute_path")
        new_entry["reason_if_skipped"] = new_entry.pop("reason", None)
        if not entry.get("generated", False):
            staged.append(new_entry)
            continue
        src = Path(str(entry["absolute_path"]))
        category = str(entry.get("plot_category", "publication_core"))
        normalized_category = "diagnostic" if category == "diagnostics" else category
        category_dir = dirs[normalized_category]
        dst = category_dir / src.name
        if src.resolve() != dst.resolve():
            shutil.copy2(src, dst)
            if src.parent.resolve() == folder.resolve() and src.suffix.lower() in {".png", ".gif"}:
                src.unlink(missing_ok=True)
        new_entry["path"] = str(dst.resolve())
        new_entry["absolute_path"] = str(dst.resolve())
        new_entry["relative_path"] = str(dst.resolve().relative_to(PROJECT_ROOT))
        staged.append(new_entry)
    return staged


def _write_summary_aliases(folder: Path, csv_path: Path, json_path: Path) -> tuple[Path, Path]:
    generic_csv = folder / "validation_summary.csv"
    generic_json = folder / "validation_summary.json"
    if csv_path.resolve() != generic_csv.resolve():
        shutil.copy2(csv_path, generic_csv)
    if json_path.resolve() != generic_json.resolve():
        shutil.copy2(json_path, generic_json)
    return generic_csv, generic_json


def _write_validation_summary(folder: Path, rows: list[dict[str, Any]], filename_prefix: str) -> tuple[Path, Path]:
    if not rows:
        csv_path = folder / f"{filename_prefix}_summary.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            handle.write("")
        json_path = _write_json(folder / f"{filename_prefix}_summary.json", [])
        return csv_path, json_path
    fieldnames = sorted({key for row in rows for key in row.keys() if not key.startswith("_")})
    csv_path = folder / f"{filename_prefix}_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})
    json_path = folder / f"{filename_prefix}_summary.json"
    json_path.write_text(json.dumps([{k: v for k, v in row.items() if not k.startswith("_")} for row in rows], indent=2), encoding="utf-8")
    return csv_path, json_path


def _load_plot_inventory_registry() -> dict[str, dict[str, Any]]:
    inventory_path = write_plot_inventory(COMPARISON_ROOT)
    return {item["filename"]: item for item in _read_json(inventory_path)}


def _enforce_plot_output_policy(path: Path, *, source_function: str) -> Path:
    resolved = path.resolve()
    normalized = str(resolved).replace("\\", "/").lower()
    filename_lower = resolved.name.lower()
    if "comparison" in filename_lower and "/outputs/comparison_panels/" not in normalized:
        raise ValueError(
            f"Comparison-like plot {resolved.name!r} from {source_function} must be written under outputs/comparison_panels. "
            f"Got: {resolved}"
        )
    if "/outputs/structured_main/" in normalized and "/outputs/comparison_panels/" in normalized:
        raise ValueError(f"Invalid mixed output path: {resolved}")
    return resolved


def _build_plot_manifest_entries(
    cfg: dict[str, Any],
    folder: Path,
    generated_paths: Mapping[str, Path],
    *,
    core_enabled: bool,
    include_supplementary: bool,
    diagnostics: bool,
    plot_context: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    registry = _load_plot_inventory_registry()
    plot_context = plot_context or {}
    entries: list[dict[str, Any]] = []
    for category in ["publication_core", "supplementary", "diagnostics"]:
        for filename in cfg["validation"].get("plots", {}).get(category, []):
            registry_entry = dict(registry.get(filename, {}))
            context = dict(plot_context.get(filename, {}))
            path = generated_paths.get(filename)
            enabled = (
                (category == "publication_core" and core_enabled)
                or (category == "supplementary" and include_supplementary)
                or (category == "diagnostics" and diagnostics)
            )
            generated = path is not None and path.exists() and enabled and VALIDATION_LEVEL_PLOT_OUTPUTS_ENABLED
            reason = None
            if not VALIDATION_LEVEL_PLOT_OUTPUTS_ENABLED:
                reason = "Skipped because execution_mode='raw_only' suppresses validation-level plot files."
            elif not enabled:
                reason = f"Skipped because {category} plots are disabled for this run."
            elif path is None or not path.exists():
                reason = "Expected plot was not generated by the current validation builder."
            else:
                _enforce_plot_output_policy(path, source_function=registry_entry.get("producing_function", "validation_suite"))
            entries.append(
                {
                    "filename": filename,
                    "absolute_path": None if path is None else str(path.resolve()),
                    "relative_path": None if path is None else str(path.resolve().relative_to(PROJECT_ROOT)),
                    "plot_category": registry_entry.get("category", "diagnostic" if category == "diagnostics" else category),
                    "source_function": registry_entry.get("producing_function", "validation_suite"),
                    "validation_folder": folder.name,
                    "generated": generated,
                    "reason": reason,
                    "output_folder_type": registry_entry.get("output_folder_type", "comparison_panels"),
                    "physical_purpose": registry_entry.get("physical_purpose", "validation plot metadata only"),
                    "required_input_fields": registry_entry.get("required_input_fields", []),
                    "required_inputs": registry_entry.get("required_input_fields", []),
                    "relevant_validation_folder": registry_entry.get("relevant_validation_folder", [folder.name]),
                    "relevant_paper": registry_entry.get("relevant_paper", []),
                    "related_paper": registry_entry.get("relevant_paper", []),
                    "enabled_by_default": registry_entry.get("enabled_by_default", category == "publication_core"),
                    "reason_for_keeping_or_disabling": registry_entry.get("reason_for_keeping_or_disabling"),
                    "visual_data_source": context.get("visual_data_source"),
                    "field_definition": context.get("field_definition"),
                }
            )
    return entries


def _write_plot_inventory_markdown() -> Path:
    json_path = COMPARISON_ROOT / "plot_inventory.json"
    inventory = _read_json(json_path) if json_path.exists() else []
    lines = [
        "# Plot Inventory",
        "",
        "| Filename | Function | Folder Type | Category | Default | Purpose | Validation Folder | Paper | Notes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for item in inventory:
        lines.append(
            f"| {item['filename']} | {item['producing_function']} | {item['output_folder_type']} | {item['category']} | {item['enabled_by_default']} | {item['physical_purpose']} | {', '.join(item.get('relevant_validation_folder', []))} | {', '.join(item.get('relevant_paper', [])) or '-'} | {item.get('reason_for_keeping_or_disabling', '-') } |"
        )
    path = PROJECT_ROOT / "docs" / "plot_inventory.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _internal_summary_rows(internal_root: Path) -> list[dict[str, Any]]:
    summary_path = internal_root / "three_case_B2_model_comparison_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing internal model comparison summary: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def _select_representative_operating_case_names(rows: list[dict[str, Any]]) -> set[str]:
    wanted = [
        ("case_A_low_i_rh_05", 2500.0, 0.5),
        ("case_B_high_i_rh_05", 20000.0, 0.5),
        ("case_C_high_i_rh_10", 20000.0, 1.0),
    ]
    selected: set[str] = set()
    for alias, current, rh in wanted:
        for row in rows:
            meta = dict(row.get("metadata", {}))
            if (
                np.isclose(float(meta.get("current_density_a_per_m2", -1.0)), current)
                and np.isclose(float(meta.get("relative_humidity_cathode", -1.0)), rh)
            ):
                selected.add(str(row["case_name"]))
                break
    return selected


def _base_case_output_dir(validation_folder: str) -> Path:
    return PROJECT_ROOT / "outputs" / "structured_main" / "sweeps" / validation_folder


def _summary_row_from_bundle(
    bundle: dict[str, Any],
    row_spec: Mapping[str, Any],
    *,
    loader_warning: str | None = None,
) -> dict[str, Any]:
    """Build a lightweight validation row from the executed case bundle.

    Capillary/material validation sweeps do not always populate all vapor and
    phase-change summary fields.  Those tracks only need pressure, saturation,
    and transport quantities, so the sweep runner must not mark an otherwise
    usable capillary case as failed only because a vapor-only scalar is missing
    or None.
    """
    summary = dict(bundle.get("summary", {}))
    metadata = dict(row_spec.get("metadata", {}))
    final_state = dict(bundle.get("final_state", {}) or {})
    config = dict(bundle.get("config", {}) or {})
    project = dict(config.get("project", {}) or {})
    output_dir = bundle.get("output_dir")
    case_name = str(row_spec.get("case_name", project.get("case_name", "unknown_case")))

    row: dict[str, Any] = {
        **summary,
        **metadata,
        "label": case_name,
        "case_name": case_name,
        "case_dir": str(output_dir) if output_dir is not None else None,
        "case_status": "success",
        "error_message": None,
        "loader_warning": loader_warning,
        "summary_row_source": "bundle_summary_fallback" if loader_warning else "bundle_summary",
        "mean_liquid_saturation": final_state.get("mean_liquid_saturation", summary.get("mean_liquid_saturation")),
        "under_rib_liquid_saturation": final_state.get("under_rib_liquid_saturation", summary.get("under_rib_liquid_saturation")),
        "under_channel_liquid_saturation": final_state.get("under_channel_liquid_saturation", summary.get("under_channel_liquid_saturation")),
        "under_rib_to_channel_saturation_ratio": summary.get("under_rib_to_under_channel_saturation_ratio", summary.get("under_rib_to_channel_saturation_ratio")),
        "effective_diffusivity_m2_per_s": final_state.get("effective_diffusivity_m2_per_s", summary.get("effective_diffusivity_m2_per_s")),
        "dry_effective_diffusivity_m2_per_s": final_state.get("dry_effective_diffusivity_m2_per_s", summary.get("dry_effective_diffusivity_m2_per_s")),
        "normalized_effective_diffusivity": final_state.get("normalized_effective_diffusivity", summary.get("normalized_effective_diffusivity")),
        "selected_pressure_pa": final_state.get("selected_pressure_pa", summary.get("selected_pressure_pa")),
    }
    dry = row.get("dry_effective_diffusivity_m2_per_s")
    eff = row.get("effective_diffusivity_m2_per_s")
    if row.get("normalized_effective_diffusivity") is None and dry not in (None, 0, 0.0) and eff is not None:
        row["normalized_effective_diffusivity"] = float(eff) / float(dry)
    return row


def _execute_validation_case(
    base_config_path: Path,
    base_config: dict[str, Any],
    validation_folder: str,
    row_spec: dict[str, Any],
    *,
    enable_case_plots: bool,
) -> dict[str, Any]:
    from ..pipeline import run_main_case_stepwise

    operating_point = _base_validation_operating_point(base_config)
    operating_point.update(dict(row_spec.get("operating_point_overrides", {})))
    operating_point["case_id"] = str(row_spec["case_name"])
    operating_point["source"] = f"validation_preset:{row_spec.get('metadata', {}).get('preset_name', 'unknown')}"
    output_base = _base_case_output_dir(validation_folder)
    config_overrides = {
        "project": {"case_name": str(row_spec["case_name"])},
        "output": {"directory": str(output_base)},
    }
    config_overrides.update(dict(row_spec.get("config_overrides", {})))
    bundle = run_main_case_stepwise(
        base_config_path,
        operating_point_override=operating_point,
        config_overrides=config_overrides,
        enable_case_plots=enable_case_plots,
    )
    return bundle


def _run_validation_sweep_cases(
    base_config_path: Path,
    validation_folder: str,
    row_specs: list[dict[str, Any]],
    *,
    keep_bundles: bool = True,
    enable_case_plots_mode: str = "representative",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    base_config = load_main_config(base_config_path)
    representative_case_names = _select_representative_operating_case_names(row_specs)
    bundles: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    case_plot_mode = str(enable_case_plots_mode).strip().lower()
    for idx, row_spec in enumerate(row_specs):
        if case_plot_mode in {"none", "off", "false", "0"}:
            enable_case_plots = False
        elif case_plot_mode in {"all", "on", "true", "1"}:
            enable_case_plots = True
        else:
            enable_case_plots = bool(
                row_spec.get("force_case_plots", False)
                or idx == 0
                or str(row_spec["case_name"]) in representative_case_names
            )
        try:
            bundle = _execute_validation_case(
                base_config_path,
                base_config,
                validation_folder,
                row_spec,
                enable_case_plots=enable_case_plots,
            )
            if keep_bundles:
                bundles.append(bundle)
            try:
                row = load_condensation_validation_case(bundle["output_dir"], str(row_spec["case_name"]))
                row.update(dict(row_spec.get("metadata", {})))
                row["case_status"] = "success"
                row["error_message"] = None
            except (KeyError, TypeError, ValueError, FileNotFoundError) as loader_exc:
                row = _summary_row_from_bundle(
                    bundle,
                    row_spec,
                    loader_warning=(
                        "Full condensation/phase-change case loader was skipped for this "
                        f"validation sweep case: {loader_exc}"
                    ),
                )
            summary_rows.append(row)
        except Exception as exc:
            failed_row = {
                "case_name": str(row_spec["case_name"]),
                "case_status": "failed",
                "error_message": str(exc),
                **dict(row_spec.get("metadata", {})),
            }
            failures.append(failed_row)
            summary_rows.append(failed_row)
        finally:
            gc.collect()
    return bundles, summary_rows, failures


def _pressure_matched_row_from_bundle(
    bundle: dict[str, Any],
    target_saturation: float,
    *,
    source_mode: str,
    metadata: Mapping[str, Any],
    label: str,
) -> dict[str, Any]:
    cached_states = bundle.get("_pressure_matched_states")
    if cached_states is None:
        invasion_bundle = bundle["invasion_bundle"]
        entry_pressures = np.asarray(invasion_bundle["water"]["throat.entry_pressure"], dtype=float)
        positive = entry_pressures[np.isfinite(entry_pressures) & (entry_pressures > 0.0)]
        if positive.size == 0:
            raise ValueError(f"No positive throat entry pressures available for {label}")
        pressures = np.unique(np.quantile(positive, np.linspace(0.02, 0.98, 24)))
        cached_states = []
        for pressure in pressures:
            diff_bundle = run_diffusion(invasion_bundle, float(pressure))
            saturation = float(np.asarray(diff_bundle["pore_occupancy"], dtype=float).mean())
            cached_states.append(
                {
                    "selected_pressure_pa": float(pressure),
                    "mean_liquid_saturation": saturation,
                    "under_rib_liquid_saturation": float(bundle["summary"].get("under_rib_liquid_saturation", saturation)),
                    "under_channel_liquid_saturation": float(bundle["summary"].get("under_channel_liquid_saturation", saturation)),
                    "effective_diffusivity_m2_per_s": float(diff_bundle["effective_diffusivity_m2_per_s"]),
                    "dry_effective_diffusivity_m2_per_s": bundle["summary"].get("dry_effective_diffusivity_m2_per_s"),
                    "normalized_effective_diffusivity": (
                        float(diff_bundle["effective_diffusivity_m2_per_s"]) / float(bundle["summary"]["dry_effective_diffusivity_m2_per_s"])
                        if bundle["summary"].get("dry_effective_diffusivity_m2_per_s") not in (None, 0, 0.0)
                        else None
                    ),
                }
            )
        bundle["_pressure_matched_states"] = cached_states
    best = min(
        cached_states,
        key=lambda item: abs(float(item["mean_liquid_saturation"]) - float(target_saturation)),
    )
    assert best is not None
    row = dict(bundle["summary"])
    row.update(
        {
            "label": label,
            "case_name": str(bundle["config"]["project"]["case_name"]),
            "case_dir": str(bundle["output_dir"]),
            "saturation_source_mode": source_mode,
            "saturation_level": float(target_saturation),
            "selected_pressure_pa": best["selected_pressure_pa"],
            "mean_liquid_saturation": best["mean_liquid_saturation"],
            "effective_diffusivity_m2_per_s": best["effective_diffusivity_m2_per_s"],
            "dry_effective_diffusivity_m2_per_s": best["dry_effective_diffusivity_m2_per_s"],
            "normalized_effective_diffusivity": best["normalized_effective_diffusivity"],
            "case_status": "success",
            "error_message": None,
        }
    )
    row.update(dict(metadata))
    return row


def _pc_s_rows_from_bundle(
    bundle: dict[str, Any],
    *,
    metadata: Mapping[str, Any],
    label: str,
    n_points: int = 32,
) -> list[dict[str, Any]]:
    """Create a true capillary-pressure/saturation curve from one invasion run."""
    invasion_bundle = bundle["invasion_bundle"]
    entry_pressures = np.asarray(invasion_bundle["water"]["throat.entry_pressure"], dtype=float)
    positive = entry_pressures[np.isfinite(entry_pressures) & (entry_pressures > 0.0)]
    if positive.size == 0:
        summary = dict(bundle["summary"])
        summary.update(dict(metadata))
        summary.update(
            {
                "label": label,
                "case_name": str(bundle["config"]["project"]["case_name"]),
                "case_dir": str(bundle["output_dir"]),
                "case_status": "failed",
                "error_message": "No positive throat entry pressures available for Pc-S curve.",
                "sweep_state_type": "pc_s_curve_point",
            }
        )
        return [summary]
    pressures = np.unique(np.quantile(positive, np.linspace(0.0, 1.0, int(n_points))))
    rows: list[dict[str, Any]] = []
    dry = bundle["summary"].get("dry_effective_diffusivity_m2_per_s")
    for idx_pressure, pressure in enumerate(pressures):
        try:
            diff_bundle = run_diffusion(invasion_bundle, float(pressure))
            saturation = float(np.asarray(diff_bundle["pore_occupancy"], dtype=float).mean())
            effective = float(diff_bundle["effective_diffusivity_m2_per_s"])
            normalized = effective / float(dry) if dry not in (None, 0, 0.0) else None
            row = dict(bundle["summary"])
            row.update(dict(metadata))
            row.update(
                {
                    "label": label,
                    "case_name": str(bundle["config"]["project"]["case_name"]),
                    "case_dir": str(bundle["output_dir"]),
                    "pc_curve_point_index": int(idx_pressure),
                    "selected_pressure_pa": float(pressure),
                    "mean_liquid_saturation": saturation,
                    "effective_diffusivity_m2_per_s": effective,
                    "dry_effective_diffusivity_m2_per_s": dry,
                    "normalized_effective_diffusivity": normalized,
                    "blocked_throat_transport_model": diff_bundle.get("blocked_throat_transport_model", row.get("blocked_throat_transport_model")),
                    "gas_conductance_reduction_factor": diff_bundle.get("gas_conductance_reduction_factor", row.get("gas_conductance_reduction_factor")),
                    "gas_conductance_reduction_factor_source": diff_bundle.get("gas_conductance_reduction_factor_source"),
                    "oxygen_diffusivity_liquid_m2_per_s": diff_bundle.get("oxygen_diffusivity_liquid_m2_per_s"),
                    "oxygen_henry_dimensionless_cc": diff_bundle.get("oxygen_henry_dimensionless_cc"),
                    "case_status": "success",
                    "error_message": None,
                    "sweep_state_type": "pc_s_curve_point",
                    "derived_row_mode": "invasion_pressure_sequence",
                }
            )
            rows.append(row)
        except Exception as exc:
            row = dict(bundle["summary"])
            row.update(dict(metadata))
            row.update(
                {
                    "label": label,
                    "case_name": str(bundle["config"]["project"]["case_name"]),
                    "case_dir": str(bundle["output_dir"]),
                    "pc_curve_point_index": int(idx_pressure),
                    "selected_pressure_pa": float(pressure),
                    "case_status": "failed",
                    "error_message": str(exc),
                    "sweep_state_type": "pc_s_curve_point",
                }
            )
            rows.append(row)
    return rows


def _case_visual_data_at_pressure(bundle: dict[str, Any], pc_pa: float) -> dict[str, Any]:
    case_data = load_case_visual_data(bundle["output_dir"])
    pore_occ, throat_occ = occupancy_at_pressure(bundle["invasion_bundle"], float(pc_pa))
    case_data["selected_pore_occupancy"] = np.asarray(pore_occ, dtype=float)
    case_data["pore_occupancy"] = np.asarray(pore_occ, dtype=float)
    case_data["throat_occupancy"] = np.asarray(throat_occ, dtype=float)
    return case_data


def _select_visual_rows(rows: list[dict[str, Any]], *, max_panels: int = 6) -> list[dict[str, Any]]:
    valid = [row for row in rows if row.get("case_status") == "success" and row.get("case_name") and row.get("selected_pressure_pa") is not None]
    if not valid:
        return []
    valid_sorted = sorted(valid, key=lambda row: float(row.get("mean_liquid_saturation", 0.0) or 0.0))
    if len(valid_sorted) <= max_panels:
        return valid_sorted
    indices = np.unique(np.linspace(0, len(valid_sorted) - 1, max_panels).round().astype(int))
    return [valid_sorted[int(i)] for i in indices]


def _xy_layer_field_from_case_data(
    case_data: dict[str, Any],
    pore_values: np.ndarray,
    *,
    layer_index: int,
) -> np.ndarray:
    coords = case_data
    ix = np.asarray(coords["Ix"], dtype=int)
    iy = np.asarray(coords["Iy"], dtype=int)
    iz = np.asarray(coords["Iz"], dtype=int)
    values = np.asarray(pore_values, dtype=float)
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    grid = np.full((nx, ny), np.nan, dtype=float)
    counts = np.zeros((nx, ny), dtype=float)
    layer_mask = iz == int(layer_index)
    for x_idx, y_idx, value in zip(ix[layer_mask], iy[layer_mask], values[layer_mask], strict=False):
        if not np.isfinite(value):
            continue
        if not np.isfinite(grid[x_idx, y_idx]):
            grid[x_idx, y_idx] = 0.0
        grid[x_idx, y_idx] += float(value)
        counts[x_idx, y_idx] += 1.0
    valid = counts > 0.0
    grid[valid] = grid[valid] / counts[valid]
    return grid


def _layer_index_from_name(case_data: dict[str, Any], layer_name: str) -> tuple[int, str]:
    iz = np.asarray(case_data["Iz"], dtype=int)
    if str(layer_name).lower() in {"cl", "cl_surface", "cl_gdl", "bottom"}:
        idx = int(np.nanmin(iz))
        return idx, f"CL-GDL facing surface (z = {idx})"
    idx = int(np.nanmax(iz))
    return idx, f"Top/channel-facing GDL surface (z = {idx})"


def _plot_xy_panel_from_pressure_rows(
    rows: list[dict[str, Any]],
    bundle_lookup: Mapping[str, dict[str, Any]],
    path: Path,
    *,
    title: str,
    value_kind: str,
    colorbar_label: str,
    layer_name: str,
    max_panels: int = 6,
) -> tuple[Path | None, dict[str, Any]]:
    selected_rows = _select_visual_rows(rows, max_panels=max_panels)
    if not selected_rows:
        return None, {
            "visual_data_source": None,
            "field_definition": f"{value_kind}_panel_not_generated_no_valid_pressure_rows",
        }
    n = len(selected_rows)
    ncols = min(3, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 5.2 * nrows), squeeze=False)
    all_finite: list[np.ndarray] = []
    field_definition = ""
    source = "sweep_pressure_matched_states"
    im = None
    layer_label = str(layer_name)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, selected_rows, strict=False):
        bundle = bundle_lookup.get(str(row["case_name"]))
        if bundle is None:
            continue
        case_data = _case_visual_data_at_pressure(bundle, float(row["selected_pressure_pa"]))
        layer_idx, physical_layer_label = _layer_index_from_name(case_data, layer_name)
        layer_label = physical_layer_label
        pore_values = np.asarray(case_data["selected_pore_occupancy"], dtype=float)
        field = _xy_layer_field_from_case_data(case_data, pore_values, layer_index=layer_idx)
        if value_kind == "o2_accessibility":
            field = 1.0 - field
            field_definition = f"o2_accessibility_xy_{layer_name} = 1 - pressure_matched_liquid_saturation_xy at {physical_layer_label}"
        else:
            field_definition = f"liquid_saturation_xy_{layer_name} = selected_pore_occupancy on {physical_layer_label}"
        finite = field[np.isfinite(field)]
        if finite.size:
            all_finite.append(finite)
        im = ax.imshow(field.T, origin="lower", aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        panel_title = (
            f"S = {float(row.get('mean_liquid_saturation', 0.0) or 0.0):.3f}\n"
            f"Pc = {float(row['selected_pressure_pa']):.2g} Pa"
        )
        ax.set_title(panel_title, fontsize=9, pad=10)
        ax.set_xlabel("x index")
        ax.set_ylabel("y index")
        ax.axis("on")
    fig.suptitle(f"{title}\n{layer_label}", fontsize=13, y=0.995)
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), label=colorbar_label, shrink=0.78, pad=0.02)
    fig.subplots_adjust(hspace=0.55, wspace=0.25, top=0.82, right=0.88)
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    finite_joined = np.concatenate(all_finite) if all_finite else np.asarray([], dtype=float)
    meta = {
        "visual_data_source": source,
        "field_definition": field_definition,
        "field_min": None if finite_joined.size == 0 else float(np.nanmin(finite_joined)),
        "field_max": None if finite_joined.size == 0 else float(np.nanmax(finite_joined)),
        "gdl_layer": layer_label,
    }
    return path, meta

def _plot_z_profile_from_pressure_rows(
    rows: list[dict[str, Any]],
    bundle_lookup: Mapping[str, dict[str, Any]],
    path: Path,
    *,
    title: str,
    max_profiles: int = 6,
) -> tuple[Path | None, dict[str, Any]]:
    selected_rows = _select_visual_rows(rows, max_panels=max_profiles)
    if not selected_rows:
        return None, {
            "visual_data_source": None,
            "field_definition": "through_plane_profile_not_generated_no_valid_pressure_rows",
        }
    profile_rows: list[dict[str, Any]] = []
    all_finite: list[np.ndarray] = []
    for row in selected_rows:
        bundle = bundle_lookup.get(str(row["case_name"]))
        if bundle is None:
            continue
        case_data = _case_visual_data_at_pressure(bundle, float(row["selected_pressure_pa"]))
        profile = map_pore_values_to_z_profile(case_data, np.asarray(case_data["selected_pore_occupancy"], dtype=float), aggregation="mean")
        finite = profile[np.isfinite(profile)]
        if finite.size:
            all_finite.append(finite)
        profile_rows.append({"label": f"S={float(row.get('mean_liquid_saturation', 0.0) or 0.0):.3f}", "profile": profile})
    if not profile_rows:
        return None, {"visual_data_source": None, "field_definition": "through_plane_profile_not_generated_missing_bundles"}
    path = plot_z_profile(profile_rows, path, title=title)
    finite_joined = np.concatenate(all_finite) if all_finite else np.asarray([], dtype=float)
    return path, {
        "visual_data_source": "sweep_pressure_matched_states",
        "field_definition": "through_plane_saturation_profile_z = pressure_matched_selected_pore_count_in_layer / available_pore_count_in_layer",
        "through_plane_saturation_definition": "pressure_matched_occupancy_fraction_per_z_layer",
        "through_plane_saturation_min": None if finite_joined.size == 0 else float(np.nanmin(finite_joined)),
        "through_plane_saturation_max": None if finite_joined.size == 0 else float(np.nanmax(finite_joined)),
    }

def _cleanup_recursive_tmp_outputs() -> None:
    tmp_outputs = COMPARISON_ROOT / "_tmp_runtime_configs" / "outputs"
    if tmp_outputs.exists():
        shutil.rmtree(tmp_outputs)


def _case_dirs_for_model(model: str) -> dict[str, Path]:
    return {
        "A": PROJECT_ROOT / "outputs" / "structured_main" / model / "case_A_low_i_rh_05",
        "B": PROJECT_ROOT / "outputs" / "structured_main" / model / "case_B_high_i_rh_05",
        "C": PROJECT_ROOT / "outputs" / "structured_main" / model / "case_C_high_i_rh_10",
    }


def _load_case_rows_for_models(models: list[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in models:
        for label, case_dir in _case_dirs_for_model(model).items():
            row = load_condensation_validation_case(case_dir, label)
            row["placement_model"] = model
            rows.append(row)
    return rows


def _ensure_internal_validation_core(base_config_path: Path, include_supplementary: bool, diagnostics: bool) -> Path:
    _cleanup_recursive_tmp_outputs()
    target = MODEL_COMPARISON_ROOT
    if (target / "three_case_B2_model_comparison_summary.json").exists():
        return target
    if LEGACY_INTERNAL_ROOT.exists():
        if target.exists():
            shutil.rmtree(target)
        _copy_tree_contents(LEGACY_INTERNAL_ROOT, target)
        write_existing_three_case_B2_model_comparison_summary(
            output_dir="outputs/comparison_panels/model_implementation_comparison/internal_B2_three_case"
        )
    else:
        run_three_case_B2_phase_change_model_comparison_from_base_config(
            base_config_path,
            output_dir="outputs/comparison_panels/model_implementation_comparison/internal_B2_three_case",
            placement_models=["custom_condensation_weighted", "condensation_nucleated_ip", "openpnm_ip_cl_injection_reference"],
            cleanup_tmp_outputs=True,
        )
    return target


def _write_validation_manifest(
    folder: Path,
    cfg: dict[str, Any],
    *,
    preset_name: str,
    number_of_generated_cases: int,
    number_of_successful_cases: int,
    number_of_failed_cases: int,
    summary_csv: Path,
    summary_json: Path,
    plot_manifest: Path,
    generated_plots: list[dict[str, Any]],
) -> Path:
    manifest = {
        "validation_name": cfg["validation"]["name"],
        "validation_folder": cfg["validation"]["folder_name"],
        "preset_name": preset_name,
        "number_of_generated_cases": int(number_of_generated_cases),
        "number_of_successful_cases": int(number_of_successful_cases),
        "number_of_failed_cases": int(number_of_failed_cases),
        "literature_reference": cfg["validation"].get("literature_reference", []),
        "purpose": cfg["validation"].get("purpose"),
        "implementation_stage": cfg["validation"].get("implementation_stage"),
        "limitations_note": cfg["validation"].get("limitations_note"),
        "validation_config_snapshot": str(folder / "validation_config_snapshot.json"),
        "validation_summary_csv": str(summary_csv),
        "validation_summary_json": str(summary_json),
        "validation_summary_csv_generic": str(folder / "validation_summary.csv"),
        "validation_summary_json_generic": str(folder / "validation_summary.json"),
        "plot_manifest": str(plot_manifest),
        "parameter_audit": str(folder / "parameter_audit.json"),
        "generated_parameter_table_csv": str(folder / "generated_parameter_table.csv"),
        "generated_parameter_table_json": str(folder / "generated_parameter_table.json"),
        "core_folder": str(folder / "core"),
        "supplementary_folder": str(folder / "supplementary"),
        "diagnostics_folder": str(folder / "diagnostics"),
        "publication_core_only_default": True,
        "generated_plot_count": int(sum(1 for item in generated_plots if item.get("generated", False))),
        "generated_plot_count_by_category": {
            category: int(sum(1 for item in generated_plots if item.get("generated", False) and item.get("plot_category") == category))
            for category in ["publication_core", "supplementary", "diagnostic", "deprecated"]
        },
    }
    return _write_json(folder / "validation_manifest.json", manifest)


def _plot_liquid_volume_accounting(rows: list[dict[str, Any]], path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    labels = [f"{row['placement_model']}\n{row['label']}" for row in rows]
    target = [float(row.get("target_liquid_volume_m3", 0.0) or 0.0) for row in rows]
    sel_total = [float(row.get("selected_total_liquid_volume_m3", 0.0) or 0.0) for row in rows]
    overshoot = [float(row.get("liquid_volume_overshoot_fraction", 0.0) or 0.0) for row in rows]
    x = np.arange(len(rows), dtype=float)
    axes[0].bar(x - 0.18, target, 0.36, label="Target volume", color="#2E86AB")
    axes[0].bar(x + 0.18, sel_total, 0.36, label="Selected total volume", color="#D1495B")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=45, ha="right")
    axes[0].set_title("Liquid volume accounting")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=True)
    axes[1].bar(x, overshoot, color="#F18F01")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=45, ha="right")
    axes[1].set_title("Overshoot fraction")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_throat_blockage_accounting(rows: list[dict[str, Any]], path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    labels = [f"{row['placement_model']}\n{row['label']}" for row in rows]
    blocked = [int(row.get("blocked_throat_count", 0) or 0) for row in rows]
    frac = [float(row.get("fraction_of_all_throats_blocked", 0.0) or 0.0) for row in rows]
    x = np.arange(len(rows), dtype=float)
    axes[0].bar(x, blocked, color="#2E86AB")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=45, ha="right")
    axes[0].set_title("Blocked throat count")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x, frac, color="#D1495B")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=45, ha="right")
    axes[1].set_title("Fraction of all throats blocked")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _finalize_validation_outputs(
    folder: Path,
    cfg: dict[str, Any],
    *,
    preset_name: str,
    rows: list[dict[str, Any]],
    plot_paths: dict[str, Path | None],
    plot_context: dict[str, dict[str, Any]] | None,
    core_enabled: bool,
    include_supplementary: bool,
    diagnostics: bool,
) -> Path:
    visual_summary_fields = [
        "visual_data_source",
        "liquid_projection_definition",
        "in_plane_saturation_definition",
        "o2_accessibility_definition",
        "through_plane_saturation_definition",
        "liquid_projection_min",
        "liquid_projection_max",
        "in_plane_saturation_min",
        "in_plane_saturation_max",
        "o2_accessibility_min",
        "o2_accessibility_max",
        "through_plane_saturation_min",
        "through_plane_saturation_max",
    ]
    for row in rows:
        for key in visual_summary_fields:
            row.setdefault(key, None)
    validation_summary_csv, validation_summary_json = _write_validation_summary(folder, rows, "validation")
    _write_summary_aliases(folder, validation_summary_csv, validation_summary_json)
    write_generated_parameter_table(folder, rows)
    write_parameter_audit(folder / "parameter_audit.json", build_validation_parameter_audit(cfg["validation"]["name"], rows, cfg))
    generated_plots = _build_plot_manifest_entries(
        cfg,
        folder,
        {key: value for key, value in plot_paths.items() if value is not None},
        core_enabled=core_enabled,
        include_supplementary=include_supplementary,
        diagnostics=diagnostics,
        plot_context=plot_context,
    )
    plot_manifest = _write_plot_manifest(folder, _stage_plot_outputs(folder, generated_plots))
    successful = sum(1 for row in rows if row.get("case_status", "success") == "success")
    failed = sum(1 for row in rows if row.get("case_status") == "failed")
    _write_validation_manifest(
        folder,
        cfg,
        preset_name=preset_name,
        number_of_generated_cases=len(rows),
        number_of_successful_cases=successful,
        number_of_failed_cases=failed,
        summary_csv=validation_summary_csv,
        summary_json=validation_summary_json,
        plot_manifest=plot_manifest,
        generated_plots=generated_plots,
    )
    return plot_manifest


def _create_internal_validation(base_config_path: Path, cfg: dict[str, Any], core_enabled: bool, include_supplementary: bool, diagnostics: bool, *, execution_mode: str = "run_and_plot") -> Path:
    execution_mode = _normalise_execution_mode(execution_mode)
    folder = _ensure_internal_validation_core(base_config_path, include_supplementary, diagnostics)
    _write_json(folder / "validation_config_snapshot.json", cfg)
    _write_validation_readme(folder, cfg)
    rows = _internal_summary_rows(folder)
    validation_summary_csv, validation_summary_json = _write_validation_summary(folder, rows, "model_comparison")
    _write_summary_aliases(folder, validation_summary_csv, validation_summary_json)
    representative_model_dir = folder / "condensation_nucleated_ip"
    core_dir = folder / "core"
    supplementary_dir = folder / "supplementary"
    mass_balance_root = core_dir / "three_case_B2_phase_change_mass_balance.png"
    if not mass_balance_root.exists():
        _copy_file(representative_model_dir / "three_case_B2_phase_change_mass_balance.png", mass_balance_root)
    chain_root = core_dir / "three_case_B2_phase_change_chain_yz_comparison.png"
    if not chain_root.exists():
        _copy_file(representative_model_dir / "three_case_B2_phase_change_chain_yz_comparison.png", chain_root)
    generated_paths: dict[str, Path] = {
        "geometry_boundary_conditions_schematic.png": _plot_bc_schematic(core_dir / "geometry_boundary_conditions_schematic.png"),
        "three_case_B2_phase_change_mass_balance.png": mass_balance_root,
        "three_case_B2_phase_change_chain_yz_comparison.png": chain_root,
        "three_case_B2_custom_vs_ip_model_summary.png": core_dir / "three_case_B2_custom_vs_ip_model_summary.png",
        "three_case_B2_custom_vs_ip_o2_diffusivity.png": core_dir / "three_case_B2_custom_vs_ip_o2_diffusivity.png",
        "three_case_B2_custom_vs_ip_selection_stability.png": supplementary_dir / "three_case_B2_custom_vs_ip_selection_stability.png",
    }
    _plot_liquid_volume_accounting(rows, core_dir / "liquid_volume_accounting_summary.png")
    _plot_throat_blockage_accounting(rows, core_dir / "throat_blockage_accounting_summary.png")
    generated_paths["liquid_volume_accounting_summary.png"] = core_dir / "liquid_volume_accounting_summary.png"
    generated_paths["throat_blockage_accounting_summary.png"] = core_dir / "throat_blockage_accounting_summary.png"
    if not include_supplementary:
        supplementary_path = generated_paths["three_case_B2_custom_vs_ip_selection_stability.png"]
        if supplementary_path.exists():
            supplementary_path.unlink()
    generated_plots = _build_plot_manifest_entries(
        cfg,
        folder,
        generated_paths,
        core_enabled=core_enabled,
        include_supplementary=include_supplementary,
        diagnostics=diagnostics,
    )
    for entry in generated_plots:
        if entry["filename"] in {"three_case_B2_phase_change_mass_balance.png", "three_case_B2_phase_change_chain_yz_comparison.png"}:
            path = generated_paths.get(entry["filename"])
            if path is not None and path.exists():
                entry["generated"] = True
                entry["reason"] = None
    write_generated_parameter_table(folder, rows)
    write_parameter_audit(folder / "parameter_audit.json", build_validation_parameter_audit(cfg["validation"]["name"], rows, cfg))
    staged_plots = _stage_plot_outputs(folder, generated_plots)
    plot_manifest = _write_plot_manifest(folder, staged_plots)
    _write_validation_manifest(
        folder,
        cfg,
        preset_name="internal_B2_three_case",
        number_of_generated_cases=len(rows),
        number_of_successful_cases=len(rows),
        number_of_failed_cases=0,
        summary_csv=validation_summary_csv,
        summary_json=validation_summary_json,
        plot_manifest=plot_manifest,
        generated_plots=staged_plots,
    )
    _write_json(
        folder / "model_comparison_manifest.json",
        {
            "model_comparison_name": "internal_B2_three_case",
            "output_dir": str(folder),
            "model_comparison_summary_csv": str(validation_summary_csv),
            "model_comparison_summary_json": str(validation_summary_json),
            "plot_manifest": str(plot_manifest),
        },
    )
    return folder


def _load_case_dirs_for_model(internal_root: Path, model: str) -> dict[str, Path]:
    return _case_dirs_for_model(model)


def _create_tranter_validation(base_config_path: Path, cfg: dict[str, Any], core_enabled: bool, include_supplementary: bool, diagnostics: bool, *, execution_mode: str = "run_and_plot") -> Path:
    execution_mode = _normalise_execution_mode(execution_mode)
    folder = COMPARISON_ROOT / cfg["validation"]["folder_name"]
    folder.mkdir(parents=True, exist_ok=True)
    _cleanup_validation_root_files(folder)
    _write_json(folder / "validation_config_snapshot.json", cfg)
    _write_validation_readme(folder, cfg)
    preset_name = "visual_water_distribution_standard"
    row_specs = build_parameter_rows_from_preset(preset_name)
    bundles, _rows, failures = _run_validation_sweep_cases(
        base_config_path,
        cfg["validation"]["folder_name"],
        row_specs,
        enable_case_plots_mode=_case_plot_mode_from_execution_mode(execution_mode),
    )
    bundle_lookup = {str(bundle["config"]["project"]["case_name"]): bundle for bundle in bundles}
    rows: list[dict[str, Any]] = []
    for bundle, row_spec in zip(bundles, row_specs, strict=False):
        target = row_spec.get("metadata", {}).get("selected_saturation_level", 0.1)
        rows.append(
            _pressure_matched_row_from_bundle(
                bundle,
                float(target),
                source_mode="prescribed_saturation_cutoff",
                metadata=row_spec.get("metadata", {}),
                label=str(row_spec["case_name"]),
            )
        )
    rows.extend(failures)
    if not _validation_level_plots_enabled(execution_mode):
        _finalize_validation_outputs(
            folder,
            cfg,
            preset_name=preset_name,
            rows=rows,
            plot_paths={},
            plot_context={},
            core_enabled=core_enabled,
            include_supplementary=include_supplementary,
            diagnostics=diagnostics,
        )
        return folder
    core_dir = folder / "core"
    representative_case_dirs = {
        row["case_name"]: Path(row["case_dir"])
        for row in _select_visual_rows(rows, max_panels=4)
        if row.get("case_dir")
    }
    plot_context: dict[str, dict[str, Any]] = {}
    liquid_projection = _stitch_case_images(
        representative_case_dirs,
        "selected_liquid_distribution_yz.png",
        "Liquid occupancy YZ or projection",
        core_dir / "liquid_occupancy_yz_or_projection.png",
    )
    projected_map, projected_meta = _plot_xy_panel_from_pressure_rows(
        rows,
        bundle_lookup,
        core_dir / "water_thickness_or_projected_liquid_map.png",
        title="Projected liquid map by pressure-matched saturation",
        value_kind="liquid_saturation",
        colorbar_label="Projected liquid occupancy",
        layer_name="top",
        max_panels=6,
    )
    plot_context["water_thickness_or_projected_liquid_map.png"] = {
        "visual_data_source": projected_meta.get("visual_data_source"),
        "field_definition": projected_meta.get("field_definition"),
    }
    plot_context["liquid_occupancy_yz_or_projection.png"] = {
        "visual_data_source": "sweep_case_outputs" if representative_case_dirs else None,
        "field_definition": "stitched_selected_liquid_distribution_yz_from_representative_sweep_cases",
    }
    for row in rows:
        row["visual_data_source"] = projected_meta.get("visual_data_source")
        row["liquid_projection_definition"] = projected_meta.get("field_definition")
        row["liquid_projection_min"] = projected_meta.get("field_min")
        row["liquid_projection_max"] = projected_meta.get("field_max")
    wettability_map = None
    if include_supplementary:
        first_bundle = next(iter(bundle_lookup.values()), None)
        if first_bundle is not None:
            case_data = load_case_visual_data(first_bundle["output_dir"])
            wettability_field, wettability_meta = compute_wettability_pattern_map(case_data)
            wettability_map = plot_xy_field(
                wettability_field,
                folder / "supplementary" / "wettability_pattern_map.png",
                title=f"Wettability pattern: {cfg['validation']['name']} | {Path(first_bundle['output_dir']).name}",
                colorbar_label="Contact angle / deg",
                cmap="plasma",
            )
            plot_context["wettability_pattern_map.png"] = {
                "visual_data_source": wettability_meta["visual_data_source"],
                "field_definition": wettability_meta["field_definition"],
            }
    _finalize_validation_outputs(
        folder,
        cfg,
        preset_name=preset_name,
        rows=rows,
        plot_paths={
            "pressure_vs_saturation.png": _plot_scatter(rows, "selected_pressure_pa", "mean_liquid_saturation", ["capillary_pressure_model", "contact_angle_deg", "surface_tension_n_per_m", "geometry_profile", "wettability_mode"], "pressure_vs_saturation", core_dir / "pressure_vs_saturation.png"),
            "relative_diffusivity_vs_saturation.png": _plot_scatter(rows, "mean_liquid_saturation", "normalized_effective_diffusivity", ["capillary_pressure_model", "throat_blocking_rule", "blocked_throat_transport_model", "gas_conductance_reduction_factor", "geometry_profile", "saturation_source_mode"], "relative_diffusivity_vs_saturation", core_dir / "relative_diffusivity_vs_saturation.png"),
            "liquid_occupancy_yz_or_projection.png": liquid_projection,
            "water_thickness_or_projected_liquid_map.png": projected_map,
            "wettability_pattern_map.png": wettability_map,
        },
        plot_context=plot_context,
        core_enabled=core_enabled,
        include_supplementary=include_supplementary,
        diagnostics=diagnostics,
    )
    return folder

def _create_gostick_validation(base_config_path: Path, cfg: dict[str, Any], core_enabled: bool, include_supplementary: bool, diagnostics: bool, *, execution_mode: str = "run_and_plot") -> Path:
    execution_mode = _normalise_execution_mode(execution_mode)
    folder = COMPARISON_ROOT / cfg["validation"]["folder_name"]
    folder.mkdir(parents=True, exist_ok=True)
    _cleanup_validation_root_files(folder)
    _write_json(folder / "validation_config_snapshot.json", cfg)
    _write_validation_readme(folder, cfg)
    preset_name = "capillary_pc_saturation_standard"
    row_specs = build_parameter_rows_from_preset(preset_name)
    bundles, _case_rows, failures = _run_validation_sweep_cases(
        base_config_path,
        cfg["validation"]["folder_name"],
        row_specs,
        enable_case_plots_mode=_case_plot_mode_from_execution_mode(execution_mode),
    )
    rows: list[dict[str, Any]] = []
    row_spec_by_name = {str(spec["case_name"]): spec for spec in row_specs}
    for bundle in bundles:
        case_name = str(bundle["config"]["project"]["case_name"])
        spec = row_spec_by_name.get(case_name, {})
        rows.extend(
            _pc_s_rows_from_bundle(
                bundle,
                metadata=spec.get("metadata", {}),
                label=case_name,
                n_points=32,
            )
        )
    rows.extend(failures)
    if not _validation_level_plots_enabled(execution_mode):
        _finalize_validation_outputs(
            folder,
            cfg,
            preset_name=preset_name,
            rows=rows,
            plot_paths={},
            plot_context={},
            core_enabled=core_enabled,
            include_supplementary=include_supplementary,
            diagnostics=diagnostics,
        )
        return folder
    core_dir = folder / "core"
    success_rows = [row for row in rows if row.get("case_status") == "success"]
    ref_theta = 120.0
    ref_sigma = 0.072

    def _row_float(row: Mapping[str, Any], key: str) -> float | None:
        value = row.get(key)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _is_close(row: Mapping[str, Any], key: str, target: float) -> bool:
        value = _row_float(row, key)
        return value is not None and abs(value - float(target)) <= 1e-12

    model_rows = [
        row for row in success_rows
        if _is_close(row, "contact_angle_deg", ref_theta) and _is_close(row, "surface_tension_n_per_m", ref_sigma)
    ]
    theta_rows = [
        row for row in success_rows
        if str(row.get("capillary_pressure_model")) == "washburn" and _is_close(row, "surface_tension_n_per_m", ref_sigma)
    ]
    sigma_rows = [
        row for row in success_rows
        if str(row.get("capillary_pressure_model")) == "washburn" and _is_close(row, "contact_angle_deg", ref_theta)
    ]

    capillary_path = _plot_scatter(
        model_rows,
        "selected_pressure_pa",
        "mean_liquid_saturation",
        ["capillary_pressure_model"],
        "pressure_vs_saturation",
        core_dir / "pressure_vs_saturation.png",
    )
    sensitivity_path = _plot_scatter(
        theta_rows,
        "selected_pressure_pa",
        "mean_liquid_saturation",
        ["contact_angle_deg"],
        "contact_angle_sensitivity_pressure_vs_saturation",
        core_dir / "contact_angle_sensitivity_pressure_vs_saturation.png",
    )
    surface_tension_path = _plot_scatter(
        sigma_rows,
        "selected_pressure_pa",
        "mean_liquid_saturation",
        ["surface_tension_n_per_m"],
        "surface_tension_sensitivity_pressure_vs_saturation",
        core_dir / "surface_tension_sensitivity_pressure_vs_saturation.png",
    )
    _finalize_validation_outputs(
        folder,
        cfg,
        preset_name=preset_name,
        rows=rows,
        plot_paths={
            "pressure_vs_saturation.png": capillary_path,
            "contact_angle_sensitivity_pressure_vs_saturation.png": sensitivity_path,
            "surface_tension_sensitivity_pressure_vs_saturation.png": surface_tension_path,
        },
        plot_context=None,
        core_enabled=core_enabled,
        include_supplementary=include_supplementary,
        diagnostics=diagnostics,
    )
    return folder

def _create_garcia_validation(base_config_path: Path, cfg: dict[str, Any], core_enabled: bool, include_supplementary: bool, diagnostics: bool, *, execution_mode: str = "run_and_plot") -> Path:
    execution_mode = _normalise_execution_mode(execution_mode)
    folder = COMPARISON_ROOT / cfg["validation"]["folder_name"]
    folder.mkdir(parents=True, exist_ok=True)
    _cleanup_validation_root_files(folder)
    _write_json(folder / "validation_config_snapshot.json", cfg)
    _write_validation_readme(folder, cfg)
    preset_name = "relative_diffusivity_saturation_standard"
    row_specs = build_parameter_rows_from_preset(preset_name)
    bundles, _summary_rows, failures = _run_validation_sweep_cases(
        base_config_path,
        cfg["validation"]["folder_name"],
        row_specs,
        enable_case_plots_mode=_case_plot_mode_from_execution_mode(execution_mode),
    )
    bundle_lookup = {str(bundle["config"]["project"]["case_name"]): bundle for bundle in bundles}
    rows: list[dict[str, Any]] = []
    for row_spec in row_specs:
        case_name = str(row_spec["case_name"])
        bundle = bundle_lookup.get(case_name)
        if bundle is None:
            rows.append({"case_name": case_name, "case_status": "failed", "error_message": "Base case bundle missing.", **dict(row_spec.get("metadata", {}))})
            continue
        mode = str(row_spec.get("derived_row_mode", "final_case_state"))
        metadata = dict(row_spec.get("metadata", {}))
        if mode == "pressure_sequence_relative_diffusivity":
            rows.extend(
                _pc_s_rows_from_bundle(
                    bundle,
                    metadata=metadata,
                    label=case_name,
                    n_points=int(metadata.get("pressure_sequence_points", 32)),
                )
            )
        elif mode == "pressure_matched_saturation" and metadata.get("saturation_level") is not None:
            rows.append(
                _pressure_matched_row_from_bundle(
                    bundle,
                    float(metadata["saturation_level"]),
                    source_mode=str(metadata.get("saturation_source_mode", "prescribed_saturation_cutoff")),
                    metadata=metadata,
                    label=case_name,
                )
            )
        else:
            summary = dict(bundle["summary"])
            row = {
                **summary,
                "label": case_name,
                "case_name": case_name,
                "case_dir": str(bundle["output_dir"]),
                "mean_liquid_saturation": summary.get("mean_liquid_saturation"),
                "under_rib_liquid_saturation": summary.get("under_rib_liquid_saturation"),
                "under_channel_liquid_saturation": summary.get("under_channel_liquid_saturation"),
                "under_rib_to_channel_saturation_ratio": summary.get("under_rib_to_under_channel_saturation_ratio"),
                "effective_diffusivity_m2_per_s": summary.get("effective_diffusivity_m2_per_s"),
                "dry_effective_diffusivity_m2_per_s": summary.get("dry_effective_diffusivity_m2_per_s"),
                "normalized_effective_diffusivity": summary.get("normalized_effective_diffusivity"),
            }
            row.update(metadata)
            row["case_status"] = "success"
            row["error_message"] = None
            row["sweep_state_type"] = "raw_case_final_state"
            rows.append(row)
    rows.extend(failures)
    if not _validation_level_plots_enabled(execution_mode):
        _finalize_validation_outputs(
            folder,
            cfg,
            preset_name=preset_name,
            rows=rows,
            plot_paths={},
            plot_context={},
            core_enabled=core_enabled,
            include_supplementary=include_supplementary,
            diagnostics=diagnostics,
        )
        return folder
    core_dir = folder / "core"
    relative_path, skipped = _plot_normalized_diffusivity_vs_saturation(rows, core_dir / "relative_diffusivity_vs_saturation.png")
    plot_context: dict[str, dict[str, Any]] = {
        "relative_diffusivity_vs_saturation.png": {
            "visual_data_source": "pressure_sequence_states",
            "field_definition": "relative_diffusivity = D_eff / D_dry",
        }
    }
    in_plane_liquid_cl, liquid_cl_meta = _plot_xy_panel_from_pressure_rows(
        rows,
        bundle_lookup,
        core_dir / "in_plane_liquid_saturation_CL_surface.png",
        title="In-plane liquid saturation by pressure-matched state",
        value_kind="liquid_saturation",
        colorbar_label="Liquid saturation",
        layer_name="cl",
        max_panels=6,
    )
    in_plane_liquid_top, liquid_top_meta = _plot_xy_panel_from_pressure_rows(
        rows,
        bundle_lookup,
        core_dir / "in_plane_liquid_saturation_top_surface.png",
        title="In-plane liquid saturation by pressure-matched state",
        value_kind="liquid_saturation",
        colorbar_label="Liquid saturation",
        layer_name="top",
        max_panels=6,
    )
    in_plane_access_cl, access_cl_meta = _plot_xy_panel_from_pressure_rows(
        rows,
        bundle_lookup,
        core_dir / "in_plane_O2_accessibility_CL_surface.png",
        title="In-plane O2 accessibility by pressure-matched state",
        value_kind="o2_accessibility",
        colorbar_label="Normalized O2 accessibility",
        layer_name="cl",
        max_panels=6,
    )
    in_plane_access_top, access_top_meta = _plot_xy_panel_from_pressure_rows(
        rows,
        bundle_lookup,
        core_dir / "in_plane_O2_accessibility_top_surface.png",
        title="In-plane O2 accessibility by pressure-matched state",
        value_kind="o2_accessibility",
        colorbar_label="Normalized O2 accessibility",
        layer_name="top",
        max_panels=6,
    )
    through_plane, profile_meta = _plot_z_profile_from_pressure_rows(
        rows,
        bundle_lookup,
        core_dir / "through_plane_saturation_profile_z.png",
        title="Through-plane saturation profile by pressure-matched saturation",
        max_profiles=6,
    )
    plot_context["in_plane_liquid_saturation_CL_surface.png"] = {
        "visual_data_source": liquid_cl_meta.get("visual_data_source"),
        "field_definition": liquid_cl_meta.get("field_definition"),
    }
    plot_context["in_plane_liquid_saturation_top_surface.png"] = {
        "visual_data_source": liquid_top_meta.get("visual_data_source"),
        "field_definition": liquid_top_meta.get("field_definition"),
    }
    plot_context["in_plane_O2_accessibility_CL_surface.png"] = {
        "visual_data_source": access_cl_meta.get("visual_data_source"),
        "field_definition": access_cl_meta.get("field_definition"),
    }
    plot_context["in_plane_O2_accessibility_top_surface.png"] = {
        "visual_data_source": access_top_meta.get("visual_data_source"),
        "field_definition": access_top_meta.get("field_definition"),
    }
    plot_context["through_plane_saturation_profile_z.png"] = {
        "visual_data_source": profile_meta.get("visual_data_source"),
        "field_definition": profile_meta.get("field_definition"),
    }
    for row in rows:
        row["visual_data_source"] = liquid_cl_meta.get("visual_data_source")
        row["in_plane_saturation_definition"] = "CL and top surface layer-specific occupancy maps"
        row["in_plane_saturation_min"] = liquid_cl_meta.get("field_min")
        row["in_plane_saturation_max"] = liquid_top_meta.get("field_max")
        row["o2_accessibility_definition"] = "CL and top surface layer-specific 1 - occupancy maps"
        row["o2_accessibility_min"] = access_cl_meta.get("field_min")
        row["o2_accessibility_max"] = access_top_meta.get("field_max")
        row["through_plane_saturation_definition"] = profile_meta.get("through_plane_saturation_definition")
        row["through_plane_saturation_min"] = profile_meta.get("through_plane_saturation_min")
        row["through_plane_saturation_max"] = profile_meta.get("through_plane_saturation_max")
    supplementary_under_rib = None
    supplementary_ratio = None
    if include_supplementary:
        supplementary_under_rib = _plot_bar_summary(rows, "case_name", [("under_rib_liquid_saturation", "Under-rib saturation"), ("under_channel_liquid_saturation", "Under-channel saturation")], "Under-rib vs under-channel saturation", folder / "supplementary" / "under_rib_vs_under_channel_saturation.png")
        supplementary_ratio = _plot_bar_summary(rows, "case_name", [("under_rib_to_channel_saturation_ratio", "Under-rib/channel ratio")], "Under-rib/channel saturation ratio", folder / "supplementary" / "under_rib_channel_saturation_ratio.png")
    _finalize_validation_outputs(
        folder,
        cfg,
        preset_name=preset_name,
        rows=rows,
        plot_paths={
            "relative_diffusivity_vs_saturation.png": relative_path,
            "pressure_vs_saturation.png": _plot_scatter(rows, "selected_pressure_pa", "mean_liquid_saturation", ["capillary_pressure_model", "throat_blocking_rule", "blocked_throat_transport_model", "gas_conductance_reduction_factor", "geometry_profile", "saturation_source_mode"], "pressure_vs_saturation", core_dir / "pressure_vs_saturation.png"),
            "effective_diffusivity_vs_mean_saturation.png": _plot_scatter(rows, "mean_liquid_saturation", "effective_diffusivity_m2_per_s", ["capillary_pressure_model", "throat_blocking_rule", "blocked_throat_transport_model", "gas_conductance_reduction_factor", "geometry_profile", "saturation_source_mode"], "effective_diffusivity_vs_mean_saturation", core_dir / "effective_diffusivity_vs_mean_saturation.png"),
            "local_saturation_vs_diffusivity_summary.png": _plot_bar_summary(rows, "saturation_source_mode", [("effective_diffusivity_m2_per_s", "Effective diffusivity"), ("mean_liquid_saturation", "Mean saturation")], "Local saturation vs diffusivity summary", core_dir / "local_saturation_vs_diffusivity_summary.png"),
            "under_rib_vs_under_channel_saturation.png": supplementary_under_rib,
            "under_rib_channel_saturation_ratio.png": supplementary_ratio,
            "in_plane_liquid_saturation_CL_surface.png": in_plane_liquid_cl,
            "in_plane_liquid_saturation_top_surface.png": in_plane_liquid_top,
            "in_plane_O2_accessibility_CL_surface.png": in_plane_access_cl,
            "in_plane_O2_accessibility_top_surface.png": in_plane_access_top,
            "through_plane_saturation_profile_z.png": through_plane,
        },
        plot_context=plot_context,
        core_enabled=core_enabled,
        include_supplementary=include_supplementary,
        diagnostics=diagnostics,
    )
    if skipped:
        manifest_path = folder / "plot_manifest.json"
        if manifest_path.exists():
            manifest = _read_json(manifest_path)
            for entry in manifest:
                if entry.get("filename") == "relative_diffusivity_vs_saturation.png" and skipped:
                    entry["reason_if_skipped"] = "Skipped rows: " + ", ".join(skipped)
            _write_json(manifest_path, manifest)
    return folder

def _create_aghighi_validation(base_config_path: Path, cfg: dict[str, Any], core_enabled: bool, include_supplementary: bool, diagnostics: bool, *, execution_mode: str = "run_and_plot") -> Path:
    execution_mode = _normalise_execution_mode(execution_mode)
    folder = COMPARISON_ROOT / cfg["validation"]["folder_name"]
    folder.mkdir(parents=True, exist_ok=True)
    _cleanup_validation_root_files(folder)
    _write_json(folder / "validation_config_snapshot.json", cfg)
    _write_validation_readme(folder, cfg)
    preset_name = "operating_current_rh_standard"
    row_specs = build_parameter_rows_from_preset(preset_name)
    _bundles, rows, _failures = _run_validation_sweep_cases(
        base_config_path,
        cfg["validation"]["folder_name"],
        row_specs,
        enable_case_plots_mode=_case_plot_mode_from_execution_mode(execution_mode),
    )
    success_rows = [row for row in rows if row.get("case_status") == "success"]
    if not _validation_level_plots_enabled(execution_mode):
        _finalize_validation_outputs(
            folder,
            cfg,
            preset_name=preset_name,
            rows=rows,
            plot_paths={},
            plot_context={},
            core_enabled=core_enabled,
            include_supplementary=include_supplementary,
            diagnostics=diagnostics,
        )
        return folder
    representative_labels = {
        "A": next((Path(row["case_dir"]) for row in success_rows if np.isclose(float(row.get("current_density_a_per_m2", -1.0)), 2500.0) and np.isclose(float(row.get("relative_humidity_cathode", -1.0)), 0.5)), None),
        "B": next((Path(row["case_dir"]) for row in success_rows if np.isclose(float(row.get("current_density_a_per_m2", -1.0)), 20000.0) and np.isclose(float(row.get("relative_humidity_cathode", -1.0)), 0.5)), None),
        "C": next((Path(row["case_dir"]) for row in success_rows if np.isclose(float(row.get("current_density_a_per_m2", -1.0)), 20000.0) and np.isclose(float(row.get("relative_humidity_cathode", -1.0)), 1.0)), None),
    }
    representative_case_dirs = {key: value for key, value in representative_labels.items() if value is not None}
    core_dir = folder / "core"
    generated_paths = {
        "mean_saturation_vs_current_density_by_rh.png": _plot_grouped_metric_vs_x(success_rows, x_key="current_density_a_per_m2", y_key="mean_liquid_saturation", group_key="relative_humidity_cathode", title="Mean saturation vs current density by RH", y_label="Mean liquid saturation", path=core_dir / "mean_saturation_vs_current_density_by_rh.png"),
        "fig6b_saturation_vs_current_density_by_rh.png": _plot_grouped_metric_vs_x(success_rows, x_key="current_density_a_per_m2", y_key="mean_liquid_saturation", group_key="relative_humidity_cathode", title="Fig. 6b-style saturation vs current density by RH", y_label="Mean liquid saturation", path=core_dir / "fig6b_saturation_vs_current_density_by_rh.png"),
        "under_rib_saturation_vs_current_density_by_rh.png": _plot_grouped_metric_vs_x(success_rows, x_key="current_density_a_per_m2", y_key="under_rib_liquid_saturation", group_key="relative_humidity_cathode", title="Under-rib saturation vs current density by RH", y_label="Under-rib saturation", path=core_dir / "under_rib_saturation_vs_current_density_by_rh.png"),
        "under_channel_saturation_vs_current_density_by_rh.png": _plot_grouped_metric_vs_x(success_rows, x_key="current_density_a_per_m2", y_key="under_channel_liquid_saturation", group_key="relative_humidity_cathode", title="Under-channel saturation vs current density by RH", y_label="Under-channel saturation", path=core_dir / "under_channel_saturation_vs_current_density_by_rh.png"),
        "under_rib_channel_ratio_vs_current_density_by_rh.png": _plot_grouped_metric_vs_x(success_rows, x_key="current_density_a_per_m2", y_key="under_rib_to_channel_saturation_ratio", group_key="relative_humidity_cathode", title="Under-rib/channel ratio vs current density by RH", y_label="Saturation ratio", path=core_dir / "under_rib_channel_ratio_vs_current_density_by_rh.png"),
        "phase_change_mass_balance_vs_current_density.png": _plot_grouped_metric_vs_x(success_rows, x_key="current_density_a_per_m2", y_key="phase_change_mass_balance_error_mol_per_s", group_key="relative_humidity_cathode", title="Phase-change mass balance vs current density", y_label="Mass-balance error / mol s-1", path=core_dir / "phase_change_mass_balance_vs_current_density.png"),
        "AghighiGostick2017_phase_change_chain_yz_comparison.png": _stitch_case_images(representative_case_dirs, "selected_liquid_distribution_yz.png", "Aghighi/Gostick chain YZ comparison", core_dir / "AghighiGostick2017_phase_change_chain_yz_comparison.png"),
        "AghighiGostick2017_rh_or_vapor_yz.png": _stitch_case_images(representative_case_dirs, "openpnm_vapor_rh_yz_validation.png", "Aghighi/Gostick RH or vapor YZ", core_dir / "AghighiGostick2017_rh_or_vapor_yz.png"),
        "AghighiGostick2017_condensation_yz.png": _stitch_case_images(representative_case_dirs, "condensation_excess_yz.png", "Aghighi/Gostick condensation YZ", core_dir / "AghighiGostick2017_condensation_yz.png"),
        "AghighiGostick2017_selected_liquid_yz.png": _stitch_case_images(representative_case_dirs, "selected_liquid_distribution_yz.png", "Aghighi/Gostick selected liquid YZ", core_dir / "AghighiGostick2017_selected_liquid_yz.png"),
        "AghighiGostick2017_o2_transport_consequence.png": _plot_grouped_metric_vs_x(success_rows, x_key="current_density_a_per_m2", y_key="effective_diffusivity_m2_per_s", group_key="relative_humidity_cathode", title="Aghighi/Gostick O2 transport consequence", y_label="Effective diffusivity / m2 s-1", path=core_dir / "AghighiGostick2017_o2_transport_consequence.png"),
        "AghighiGostick2017_mass_balance_summary.png": _plot_grouped_metric_vs_x(success_rows, x_key="current_density_a_per_m2", y_key="total_condensation_rate_mol_per_s", group_key="relative_humidity_cathode", title="Aghighi/Gostick mass-balance summary", y_label="Condensation rate / mol s-1", path=core_dir / "AghighiGostick2017_mass_balance_summary.png"),
    }
    if diagnostics and representative_case_dirs:
        c_case = representative_case_dirs.get("C") or next(iter(representative_case_dirs.values()))
        generated_paths["condensation_excess_yz.png"] = _copy_file(c_case / "condensation_excess_yz.png", folder / "diagnostics" / "condensation_excess_yz.png")
        generated_paths["openpnm_vapor_rh_yz_validation_clipped.png"] = _copy_file(c_case / "openpnm_vapor_rh_yz_validation_clipped.png", folder / "diagnostics" / "openpnm_vapor_rh_yz_validation_clipped.png")
    _finalize_validation_outputs(
        folder,
        cfg,
        preset_name=preset_name,
        rows=rows,
        plot_paths=generated_paths,
        plot_context=None,
        core_enabled=core_enabled,
        include_supplementary=include_supplementary,
        diagnostics=diagnostics,
    )
    return folder


def _two_case_pair_specs() -> dict[str, tuple[dict[str, Any], dict[str, Any]]]:
    base_op = {"temperature_k": 353.15, "cell_voltage_v": 0.5}

    def spec(name: str, *, current: float, rh: float, model: str = "condensation_nucleated_ip", capillary_model: str | None = None, comparison: str, side: str) -> dict[str, Any]:
        config_overrides: dict[str, Any] = {"liquid_distribution": {"placement_model": model}}
        if capillary_model is not None:
            config_overrides["liquid_distribution"]["capillary_pressure_model"] = capillary_model
        return {
            "case_name": name,
            "operating_point_overrides": {**base_op, "current_density_a_per_m2": float(current), "relative_humidity_cathode": float(rh)},
            "config_overrides": config_overrides,
            "metadata": {
                "preset_name": comparison,
                "comparison_name": comparison,
                "comparison_side": side,
                "current_density_a_per_m2": float(current),
                "relative_humidity_cathode": float(rh),
                "temperature_k": base_op["temperature_k"],
                "cell_voltage_v": base_op["cell_voltage_v"],
                "placement_model": model,
                "capillary_pressure_model": capillary_model,
            },
        }

    return {
        "two_case_same_current_different_rh": (
            spec("two_same_i_rh_0p50", current=20000, rh=0.5, comparison="two_case_same_current_different_rh", side="case_1"),
            spec("two_same_i_rh_1p00", current=20000, rh=1.0, comparison="two_case_same_current_different_rh", side="case_2"),
        ),
        "two_case_same_rh_different_current": (
            spec("two_same_rh_i_2500", current=2500, rh=0.5, comparison="two_case_same_rh_different_current", side="case_1"),
            spec("two_same_rh_i_20000", current=20000, rh=0.5, comparison="two_case_same_rh_different_current", side="case_2"),
        ),
        "two_case_same_operating_point_different_model": (
            spec("two_same_op_model_custom", current=20000, rh=0.5, model="custom_condensation_weighted", comparison="two_case_same_operating_point_different_model", side="case_1"),
            spec("two_same_op_model_nucleated_ip", current=20000, rh=0.5, model="condensation_nucleated_ip", comparison="two_case_same_operating_point_different_model", side="case_2"),
        ),
        "two_case_same_model_different_capillary_model": (
            spec("two_same_model_cap_washburn", current=20000, rh=0.5, model="condensation_nucleated_ip", capillary_model="washburn", comparison="two_case_same_model_different_capillary_model", side="case_1"),
            spec("two_same_model_cap_sinusoidal_toroidal", current=20000, rh=0.5, model="condensation_nucleated_ip", capillary_model="sinusoidal_toroidal", comparison="two_case_same_model_different_capillary_model", side="case_2"),
        ),
    }


def _create_two_case_root(base_config_path: Path, cfg: dict[str, Any], core_enabled: bool, include_supplementary: bool, diagnostics: bool, *, execution_mode: str = "run_and_plot") -> Path:
    execution_mode = _normalise_execution_mode(execution_mode)
    folder = COMPARISON_ROOT / cfg["validation"]["folder_name"]
    folder.mkdir(parents=True, exist_ok=True)
    _cleanup_validation_root_files(folder)
    _write_json(folder / "validation_config_snapshot.json", cfg)
    _write_validation_readme(folder, cfg)
    base_config = load_main_config(base_config_path)
    all_rows: list[dict[str, Any]] = []
    all_plot_entries: list[dict[str, Any]] = []
    all_specs: list[dict[str, Any]] = []
    plot_names = [
        "two_case_mass_balance_comparison.png",
        "two_case_liquid_volume_comparison.png",
        "two_case_condensation_localization_comparison.png",
        "two_case_o2_diffusivity_comparison.png",
        "two_case_yz_chain_comparison.png",
    ]
    for comparison_name, pair in _two_case_pair_specs().items():
        comparison_folder = folder / comparison_name
        comparison_folder.mkdir(parents=True, exist_ok=True)
        _cleanup_validation_root_files(comparison_folder)
        case_dirs: dict[str, Path] = {}
        pair_rows: list[dict[str, Any]] = []
        for idx_pair, row_spec in enumerate(pair, start=1):
            all_specs.append({"case_name": row_spec["case_name"], **row_spec.get("metadata", {})})
            try:
                bundle = _execute_validation_case(
                    base_config_path,
                    base_config,
                    cfg["validation"]["folder_name"],
                    row_spec,
                    enable_case_plots=True,
                )
                label = f"case_{idx_pair}"
                case_dirs[label] = Path(bundle["output_dir"])
                row = load_condensation_validation_case(bundle["output_dir"], label)
                row.update(dict(row_spec.get("metadata", {})))
                row["case_status"] = "success"
                row["error_message"] = None
                pair_rows.append(row)
                all_rows.append(row)
            except Exception as exc:
                failed = {"case_name": row_spec["case_name"], "case_status": "failed", "error_message": str(exc), **dict(row_spec.get("metadata", {}))}
                pair_rows.append(failed)
                all_rows.append(failed)
        if len(case_dirs) == 2:
            run_two_case_B2_comparison(case_dirs, comparison_folder)
        (comparison_folder / "README.md").write_text(
            "\n".join(
                [
                    f"# {comparison_name}",
                    "",
                    "This folder contains one targeted two-case comparison generated by the validation suite.",
                    "Generated plots are routed to core/, supplementary/, or diagnostics/.",
                ]
            ),
            encoding="utf-8",
        )
        _write_validation_summary(comparison_folder, pair_rows, "two_case_comparison")
        _write_json(comparison_folder / "two_case_manifest.json", {"comparison_name": comparison_name, "case_count": len(pair_rows)})
        generated_plots = [
            {
                "filename": name,
                "absolute_path": str((comparison_folder / name).resolve()),
                "relative_path": str((comparison_folder / name).resolve().relative_to(PROJECT_ROOT)),
                "plot_category": "publication_core",
                "source_function": "run_two_case_B2_comparison",
                "validation_folder": comparison_folder.name,
                "generated": (comparison_folder / name).exists(),
                "reason": None if (comparison_folder / name).exists() else "Expected two-case plot missing.",
                "output_folder_type": "comparison_panels",
                "physical_purpose": "Targeted two-case comparison output.",
                "required_input_fields": ["two case folders", "diagnostic_fields.npz"],
                "required_inputs": ["two case folders", "diagnostic_fields.npz"],
                "relevant_validation_folder": [folder.name],
                "relevant_paper": [],
                "related_paper": [],
                "enabled_by_default": True,
                "reason_for_keeping_or_disabling": "Keep by default because two-case targeted checks are part of the validation framework.",
            }
            for name in plot_names
        ]
        comparison_staged = _stage_plot_outputs(comparison_folder, generated_plots)
        _write_plot_manifest(comparison_folder, comparison_staged)
        all_plot_entries.extend(comparison_staged)
    validation_summary_csv, validation_summary_json = _write_validation_summary(folder, all_rows, "validation_two_case_targeted_checks")
    _write_summary_aliases(folder, validation_summary_csv, validation_summary_json)
    write_generated_parameter_table(folder, all_specs or all_rows)
    write_parameter_audit(folder / "parameter_audit.json", build_validation_parameter_audit(cfg["validation"]["name"], all_rows, cfg))
    plot_manifest = _write_plot_manifest(folder, all_plot_entries)
    _write_validation_manifest(
        folder,
        cfg,
        preset_name="two_case_targeted_checks",
        number_of_generated_cases=len(all_rows),
        number_of_successful_cases=sum(1 for row in all_rows if row.get("case_status") == "success"),
        number_of_failed_cases=sum(1 for row in all_rows if row.get("case_status") == "failed"),
        summary_csv=validation_summary_csv,
        summary_json=validation_summary_json,
        plot_manifest=plot_manifest,
        generated_plots=all_plot_entries,
    )
    return folder

def run_validation_by_name(
    validation_name: str,
    *,
    base_config_path: str | Path,
    core_enabled: bool = True,
    include_supplementary: bool = False,
    diagnostics: bool = False,
    execution_mode: str = "run_and_plot",
) -> Path:
    global VALIDATION_LEVEL_PLOT_OUTPUTS_ENABLED
    execution_mode = _normalise_execution_mode(execution_mode)
    VALIDATION_LEVEL_PLOT_OUTPUTS_ENABLED = _validation_level_plots_enabled(execution_mode)
    aliases = {
        "Tranter2020_capillary_relative_diffusivity": "validation_Tranter2020_capillary_relative_diffusivity",
        "Gostick2008_2009_capillary_pressure_hysteresis": "validation_Gostick2008_2009_capillary_pressure_hysteresis",
        "GarciaSalaberri2015_2019_effective_diffusivity_saturation": "validation_GarciaSalaberri2015_2019_effective_diffusivity_saturation",
        "AghighiGostick2017_phase_change_qualitative": "validation_AghighiGostick2017_phase_change_qualitative",
        "two_case_targeted_checks": "validation_two_case_targeted_checks",
        "track_1_Pc_S_curves": "validation_Gostick2008_2009_capillary_pressure_hysteresis",
        "track_2_relative_diffusivity_saturation": "validation_GarciaSalaberri2015_2019_effective_diffusivity_saturation",
        "track_3_visual_water_distribution": "validation_Tranter2020_capillary_relative_diffusivity",
        "track_5_qualitative_phase_change_validation": "validation_AghighiGostick2017_phase_change_qualitative",
    }
    validation_name = aliases.get(validation_name, validation_name)
    if validation_name.startswith("validation_") and not str(COMPARISON_ROOT).replace("\\", "/").lower().endswith("/outputs/comparison_panels"):
        raise ValueError("Validation outputs must be routed under outputs/comparison_panels")
    cfg = _load_validation_config(validation_name)
    base_config_path = Path(base_config_path)
    COMPARISON_ROOT.mkdir(parents=True, exist_ok=True)
    write_plot_inventory(COMPARISON_ROOT)
    _write_plot_inventory_markdown()
    if validation_name == "validation_Tranter2020_capillary_relative_diffusivity":
        return _create_tranter_validation(base_config_path, cfg, core_enabled, include_supplementary, diagnostics, execution_mode=execution_mode)
    if validation_name == "validation_Gostick2008_2009_capillary_pressure_hysteresis":
        return _create_gostick_validation(base_config_path, cfg, core_enabled, include_supplementary, diagnostics, execution_mode=execution_mode)
    if validation_name == "validation_GarciaSalaberri2015_2019_effective_diffusivity_saturation":
        return _create_garcia_validation(base_config_path, cfg, core_enabled, include_supplementary, diagnostics, execution_mode=execution_mode)
    if validation_name == "validation_AghighiGostick2017_phase_change_qualitative":
        return _create_aghighi_validation(base_config_path, cfg, core_enabled, include_supplementary, diagnostics, execution_mode=execution_mode)
    if validation_name == "validation_two_case_targeted_checks":
        return _create_two_case_root(base_config_path, cfg, core_enabled, include_supplementary, diagnostics, execution_mode=execution_mode)
    raise ValueError(f"Unsupported validation name: {validation_name}")


def run_validation_suite(
    validation: str,
    *,
    base_config_path: str | Path,
    core_enabled: bool = True,
    include_supplementary: bool = False,
    diagnostics: bool = False,
    execution_mode: str = "run_and_plot",
) -> dict[str, str]:
    execution_mode = _normalise_execution_mode(execution_mode)
    available = [
        "validation_Tranter2020_capillary_relative_diffusivity",
        "validation_Gostick2008_2009_capillary_pressure_hysteresis",
        "validation_GarciaSalaberri2015_2019_effective_diffusivity_saturation",
        "validation_AghighiGostick2017_phase_change_qualitative",
        "validation_two_case_targeted_checks",
    ]
    selected = available if validation == "all" else [validation]
    outputs = {}
    for name in selected:
        outputs[name] = str(
            run_validation_by_name(
                name,
                base_config_path=base_config_path,
                core_enabled=core_enabled,
                include_supplementary=include_supplementary,
                diagnostics=diagnostics,
                execution_mode=execution_mode,
            )
        )
    return outputs


def run_model_comparison_by_name(
    model_comparison_name: str,
    *,
    base_config_path: str | Path,
    core_enabled: bool = True,
    include_supplementary: bool = False,
    diagnostics: bool = False,
) -> Path:
    if model_comparison_name != "internal_B2_three_case":
        raise ValueError(f"Unsupported model comparison: {model_comparison_name}")
    cfg = _load_validation_config("validation_internal_B2_three_case_operating_points")
    return _create_internal_validation(Path(base_config_path), cfg, core_enabled, include_supplementary, diagnostics)
