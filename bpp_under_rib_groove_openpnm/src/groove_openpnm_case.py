"""
Reduced OpenPNM benchmark for BPP under-rib groove drainage comparison.

Geometry conventions intentionally follow the user's GDL notebook:
- x: along-channel
- y: cross-channel
- z: through-plane

The cropped domain contains the full rib plus half of the adjacent channel and
only a small top section of the GDL. Groove families are repeated, parallel
stripes located under the rib and limited to the top surface layers.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from copy import deepcopy
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import openpnm as op
from PIL import Image

_BASE_NETWORK_CACHE: dict[str, tuple[op.network.Network, dict[str, Any]]] = {}


@dataclass(frozen=True)
class CaseResult:
    """Stores one angle case result."""

    case_name: str
    beta_deg: float
    groove_count_or_density: float
    has_grooves: bool
    groove_throat_fraction: float
    density_definition: str
    target_groove_area_fraction: float
    actual_groove_area_fraction: float
    density_error: float
    density_warning: bool
    groove_top_pore_count: int
    total_top_rib_pore_count: int
    groove_width_m: float
    selected_groove_pitch_m: float
    selected_land_width_m: float
    breakthrough_sequence: float
    breakthrough_pressure_pa: float
    breakthrough_invaded_pore_fraction: float
    breakthrough_invaded_throat_fraction: float
    connected_path_length_m: float
    liquid_flow_rate_m3_per_s: float
    drainage_time_s: float
    relative_drainage_time_to_no_groove: float
    final_saturation: float
    S_total_GDL: float
    S_under_rib: float
    S_under_groove: float
    S_under_channel: float
    interpretation: str
    geometry_mode: str = "centerline_symmetric_two_channel"
    actual_groove_area_fraction_left: float = float("nan")
    actual_groove_area_fraction_right: float = float("nan")
    density_error_left_right_balance: float = float("nan")
    left_outlet_pore_count: int = 0
    right_outlet_pore_count: int = 0
    liquid_flow_rate_left_m3_per_s: float = float("nan")
    liquid_flow_rate_right_m3_per_s: float = float("nan")
    flow_split_left: float = float("nan")
    flow_split_right: float = float("nan")
    post_breakthrough_enabled: bool = False
    post_breakthrough_sample_count: int = 0
    post_breakthrough_final_sequence: float = float("nan")
    post_breakthrough_max_liquid_flow_rate_m3_per_s: float = float("nan")
    post_breakthrough_cumulative_drained_volume_m3: float = float("nan")
    post_breakthrough_final_outlet_connected_fraction: float = float("nan")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a JSON configuration file."""

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_transport_constraints(config: dict[str, Any]) -> dict[str, float | int]:
    """
    Return transport-constraint parameters with backward-compatible fallbacks.

    New configs should use the dedicated ``transport_constraints`` section.
    Legacy configs that still store these values in ``model`` remain supported.
    """

    model = config.get("model", {})
    raw = config.get("transport_constraints", {})
    return {
        "inlet_band_fraction_of_rib": float(
            raw.get("inlet_band_fraction_of_rib", model.get("inlet_band_fraction_of_rib", 0.2))
        ),
        "channel_capture_rows": int(
            raw.get("channel_capture_rows", model.get("channel_capture_rows", 1))
        ),
        "inactive_entry_pressure_pa": float(
            raw.get("inactive_entry_pressure_pa", model.get("inactive_entry_pressure_pa", 1e9))
        ),
        "inactive_conductance_scale": float(
            raw.get("inactive_conductance_scale", model.get("inactive_conductance_scale", 1e-10))
        ),
        "gif_n_frames": int(raw.get("gif_n_frames", model.get("gif_n_frames", 18))),
    }


def recommended_transport_constraint_ranges() -> dict[str, str]:
    """Return concise recommended tuning ranges for the reduced benchmark."""

    return {
        "inlet_band_fraction_of_rib": "0.10 to 0.30; smaller = more localized under-rib source",
        "channel_capture_rows": "1 to 2 rows; larger values make outlet access easier",
        "inactive_entry_pressure_pa": "1e7 to 1e10 Pa; larger values suppress inactive invasion more strongly",
        "inactive_conductance_scale": "1e-12 to 1e-8; smaller values suppress inactive flow bypass more strongly",
        "gif_n_frames": "12 to 24 frames; visual only, does not change physics",
    }


def get_post_breakthrough_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Return validated post-breakthrough continuation settings with safe defaults."""

    raw = config.get("post_breakthrough_drainage", {})
    return {
        "enabled": bool(raw.get("enabled", False)),
        "mode": str(raw.get("mode", "continued_invasion_hydraulic_proxy")).strip().lower(),
        "max_additional_invaded_throats": int(raw.get("max_additional_invaded_throats", 250)),
        "sample_every_n_invasion_steps": int(raw.get("sample_every_n_invasion_steps", 10)),
        "stop_when_outlet_connected_fraction_reaches": float(
            raw.get("stop_when_outlet_connected_fraction_reaches", 0.95)
        ),
        "use_fixed_pressure_drop_pa": float(
            raw.get("use_fixed_pressure_drop_pa", config.get("model", {}).get("flow_pressure_drop_Pa", 1000.0))
        ),
        "pseudo_time_mode": str(raw.get("pseudo_time_mode", "from_flow_rate")).strip().lower(),
        "drainage_time_step_s": float(raw.get("drainage_time_step_s", 0.01)),
        "max_drainage_time_s": float(raw.get("max_drainage_time_s", 1.0)),
        "remove_drained_water_at_outlet": bool(raw.get("remove_drained_water_at_outlet", True)),
        "keep_invaded_path_open": bool(raw.get("keep_invaded_path_open", True)),
    }


def _z_display_min_um(config: dict[str, Any], *, gdl_slice_um: float) -> float:
    """Return the lower z-limit used for YZ setup visualization."""

    plotting_cfg = config.get("plotting", {})
    default_z_min_um = float(config.get("network", {}).get("z_min_m", 0.0)) * 1e6
    z_min_um = float(plotting_cfg.get("z_display_min_um", default_z_min_um))
    return min(max(z_min_um, 0.0), max(gdl_slice_um, 0.0))


def _base_network_cache_key(config: dict[str, Any]) -> str:
    """Return a stable cache key for the geometry-defining base-network settings."""

    payload = {
        "network": config.get("network", {}),
        "background": config.get("background", {}),
        "groove_geometry_mode": config.get("groove", {}).get("geometry_mode", "centerline_symmetric_two_channel"),
        "centerline_seed_band_width_m": config.get("groove", {}).get("centerline_seed_band_width_m"),
    }
    return json.dumps(payload, sort_keys=True)


def validate_config(config: dict[str, Any]) -> None:
    """Validate key input ranges for the reduced benchmark."""

    network = config["network"]
    fluid = config["fluid"]
    background = config["background"]
    groove = config["groove"]
    model = config["model"]
    constraints = get_transport_constraints(config)
    groove_density_sweep = config.get("groove_density_sweep", {})
    angle_sweep = config.get("angle_sweep", {})
    post_breakthrough = get_post_breakthrough_settings(config)

    for key in (
        "channel_length_m",
        "channel_width_full_m",
        "rib_width_m",
        "gdl_slice_thickness_m",
        "dx_m",
        "dy_m",
        "dz_m",
    ):
        if float(network[key]) <= 0.0:
            raise ValueError(f"network.{key} must be positive.")

    if not (0.0 < float(network["included_channel_fraction"]) <= 1.0):
        raise ValueError("network.included_channel_fraction must lie in (0, 1].")

    if float(fluid["surface_tension_N_per_m"]) <= 0.0:
        raise ValueError("fluid.surface_tension_N_per_m must be positive.")
    if float(fluid["viscosity_Pa_s"]) <= 0.0:
        raise ValueError("fluid.viscosity_Pa_s must be positive.")

    if float(model["reference_volume_m3"]) <= 0.0:
        raise ValueError("model.reference_volume_m3 must be positive.")
    if float(model["flow_pressure_drop_Pa"]) <= 0.0:
        raise ValueError("model.flow_pressure_drop_Pa must be positive.")
    if constraints["inlet_band_fraction_of_rib"] <= 0.0:
        raise ValueError(
            "transport_constraints.inlet_band_fraction_of_rib must be positive."
        )
    if constraints["channel_capture_rows"] <= 0:
        raise ValueError("transport_constraints.channel_capture_rows must be positive.")
    z_min_m = float(network.get("z_min_m", 0.0))
    if z_min_m < 0.0:
        raise ValueError("network.z_min_m must be nonnegative.")
    if "z_max_m" in network:
        z_max_m = float(network["z_max_m"])
        if z_max_m <= z_min_m:
            raise ValueError("network.z_max_m must be greater than network.z_min_m.")
    z_min_um = float(config.get("plotting", {}).get("z_display_min_um", 0.0))
    if z_min_um < 0.0:
        raise ValueError("plotting.z_display_min_um must be nonnegative.")
    if constraints["inactive_entry_pressure_pa"] <= 0.0:
        raise ValueError(
            "transport_constraints.inactive_entry_pressure_pa must be positive."
        )
    if not (0.0 < constraints["inactive_conductance_scale"] < 1.0):
        raise ValueError(
            "transport_constraints.inactive_conductance_scale must lie between 0 and 1."
        )
    if constraints["gif_n_frames"] < 4:
        raise ValueError("transport_constraints.gif_n_frames must be at least 4.")
    if post_breakthrough["mode"] not in {"continued_invasion_hydraulic_proxy"}:
        raise ValueError(
            "post_breakthrough_drainage.mode must be 'continued_invasion_hydraulic_proxy'."
        )
    if post_breakthrough["max_additional_invaded_throats"] < 0:
        raise ValueError("post_breakthrough_drainage.max_additional_invaded_throats must be nonnegative.")
    if post_breakthrough["sample_every_n_invasion_steps"] <= 0:
        raise ValueError("post_breakthrough_drainage.sample_every_n_invasion_steps must be positive.")
    if not (0.0 < post_breakthrough["stop_when_outlet_connected_fraction_reaches"] <= 1.0):
        raise ValueError(
            "post_breakthrough_drainage.stop_when_outlet_connected_fraction_reaches must lie in (0, 1]."
        )
    if post_breakthrough["use_fixed_pressure_drop_pa"] <= 0.0:
        raise ValueError("post_breakthrough_drainage.use_fixed_pressure_drop_pa must be positive.")
    if post_breakthrough["pseudo_time_mode"] not in {"from_flow_rate"}:
        raise ValueError("post_breakthrough_drainage.pseudo_time_mode must be 'from_flow_rate'.")
    if post_breakthrough["drainage_time_step_s"] <= 0.0:
        raise ValueError("post_breakthrough_drainage.drainage_time_step_s must be positive.")
    if post_breakthrough["max_drainage_time_s"] <= 0.0:
        raise ValueError("post_breakthrough_drainage.max_drainage_time_s must be positive.")

    geometry_mode = _groove_geometry_mode(config)
    if geometry_mode not in {"centerline_symmetric_two_channel", "single_channel_plus_rib"}:
        raise ValueError(
            "groove.geometry_mode must be 'centerline_symmetric_two_channel' or 'single_channel_plus_rib' "
            "(legacy alias: 'one_sided')."
        )
    groove_pattern_mode = _groove_pattern_mode(config)
    if groove_pattern_mode not in {"centerline_symmetric", "continuous_across_rib"}:
        raise ValueError(
            "groove.pattern_mode must be 'centerline_symmetric' or 'continuous_across_rib' "
            "(legacy alias: 'durchgehend')."
        )
    if geometry_mode == "centerline_symmetric_two_channel":
        if float(groove.get("centerline_seed_band_width_m", groove.get("groove_width_m", 0.0))) <= 0.0:
            raise ValueError("groove.centerline_seed_band_width_m must be positive in centerline_symmetric_two_channel mode.")
        seed_mode = str(groove.get("centerline_seed_band_width_mode", "absolute_m")).strip().lower()
        if seed_mode not in {"absolute_m", "fraction_of_rib"}:
            raise ValueError(
                "groove.centerline_seed_band_width_mode must be 'absolute_m' or 'fraction_of_rib'."
            )

    for angle_name, angle_value in (
        ("background.contact_angle_deg", float(background["contact_angle_deg"])),
        ("groove.contact_angle_deg", float(groove["contact_angle_deg"])),
    ):
        if not (0.0 < angle_value < 180.0):
            raise ValueError(f"{angle_name} must be strictly between 0 and 180 deg.")

    if float(background["throat_diameter_m"]) <= 0.0:
        raise ValueError("background.throat_diameter_m must be positive.")
    if float(background["pore_diameter_m"]) <= 0.0:
        raise ValueError("background.pore_diameter_m must be positive.")
    if float(groove["throat_diameter_m"]) <= 0.0:
        raise ValueError("groove.throat_diameter_m must be positive.")
    if float(groove["groove_width_m"]) <= 0.0:
        raise ValueError("groove.groove_width_m must be positive.")
    if float(groove["land_width_m"]) < 0.0:
        raise ValueError("groove.land_width_m must be nonnegative.")
    if int(groove["top_surface_layer_count"]) <= 0:
        raise ValueError("groove.top_surface_layer_count must be positive.")
    if "groove_count" in groove and int(groove["groove_count"]) < -1:
        raise ValueError("groove.groove_count must be -1 or nonnegative when provided.")
    if "groove_pitch_m" in groove and float(groove["groove_pitch_m"]) <= 0.0:
        raise ValueError("groove.groove_pitch_m must be positive when provided.")
    if "target_groove_area_fraction" in groove:
        target = float(groove["target_groove_area_fraction"])
        if target < 0.0 or target > 0.8:
            raise ValueError("target_groove_area_fraction must lie between 0 and 0.8.")
    if "density_tolerance" in groove and float(groove["density_tolerance"]) < 0.0:
        raise ValueError("groove.density_tolerance must be nonnegative.")

    for beta_deg in model["groove_angles_deg"]:
        beta = float(beta_deg)
        if beta < 0.0 or beta > 90.0:
            raise ValueError("All groove angles must lie between 0 and 90 deg.")

    if groove_density_sweep.get("enabled", False):
        fixed_angle_deg = float(groove_density_sweep.get("fixed_angle_deg", 0.0))
        if fixed_angle_deg < 0.0 or fixed_angle_deg > 90.0:
            raise ValueError("groove_density_sweep.fixed_angle_deg must lie between 0 and 90 deg.")
        cases = groove_density_sweep.get("cases", [])
        if not isinstance(cases, list) or len(cases) == 0:
            raise ValueError("groove_density_sweep.cases must be a non-empty list when the sweep is enabled.")
        for case in cases:
            if "groove_count" in case and int(case["groove_count"]) < 0:
                raise ValueError("groove_density_sweep case groove_count must be nonnegative.")
            if "target_groove_area_fraction" in case:
                target = float(case["target_groove_area_fraction"])
                if target < 0.0 or target > 0.8:
                    raise ValueError("groove_density_sweep case target_groove_area_fraction must lie between 0 and 0.8.")
    if bool(angle_sweep.get("enabled", False)):
        angles = angle_sweep.get("angles_deg", [])
        if not isinstance(angles, list) or len(angles) == 0:
            raise ValueError("angle_sweep.angles_deg must be a non-empty list when enabled.")
        for beta_deg in angles:
            beta = float(beta_deg)
            if beta < 0.0 or beta > 90.0:
                raise ValueError("angle_sweep angles must lie between 0 and 90 deg.")
        target = float(angle_sweep.get("fixed_target_groove_area_fraction", groove.get("target_groove_area_fraction", 0.25)))
        if target < 0.0 or target > 0.8:
            raise ValueError("angle_sweep.fixed_target_groove_area_fraction must lie between 0 and 0.8.")


def resolve_output_dir(config: dict[str, Any], config_path: Path) -> Path:
    """Resolve the output directory relative to the config file."""

    output_dir = Path(config["output"].get("directory", "../outputs"))
    if not output_dir.is_absolute():
        base_dir = config_path.parent.parent if config_path.parent.name.lower() == "configs" else config_path.parent
        output_dir = (base_dir / output_dir).resolve()
    pattern_mode = _groove_pattern_mode(config)
    if output_dir.name != pattern_mode:
        output_dir = output_dir / pattern_mode
    mirror_folder = "mirrored" if _mirror_groove_direction(config) else "non_mirrored"
    if output_dir.name != mirror_folder:
        output_dir = output_dir / mirror_folder
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def set_plot_style() -> None:
    """Apply a consistent plotting style."""

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "axes.titleweight": "bold",
            "legend.frameon": True,
            "legend.framealpha": 0.95,
            "grid.alpha": 0.6,
            "lines.linewidth": 2.2,
        }
    )


def build_base_network(config: dict[str, Any]) -> tuple[op.network.Network, dict[str, Any]]:
    """
    Build the cropped network using v7-like axis conventions.

    The physical region is:
    - full rib width
    - half of the adjacent channel width
    - only a small top slice of the GDL thickness
    """

    net_cfg = config["network"]
    bg_cfg = config["background"]

    channel_length = float(net_cfg["channel_length_m"])
    channel_width_full = float(net_cfg["channel_width_full_m"])
    included_channel_fraction = float(net_cfg["included_channel_fraction"])
    rib_width_requested = float(net_cfg["rib_width_m"])
    z_min = float(net_cfg.get("z_min_m", 0.0))
    if "z_max_m" in net_cfg:
        z_max = float(net_cfg["z_max_m"])
        gdl_slice_requested = z_max - z_min
    else:
        gdl_slice_requested = float(net_cfg["gdl_slice_thickness_m"])
    dx = float(net_cfg["dx_m"])
    dy = float(net_cfg["dy_m"])
    dz = float(net_cfg["dz_m"])

    included_channel_requested = channel_width_full * included_channel_fraction
    geometry_mode = _groove_geometry_mode(config)

    nx = max(2, int(round(channel_length / dx)))
    ny_channel = max(1, int(round(included_channel_requested / dy)))
    ny_rib = max(1, int(round(rib_width_requested / dy)))
    nz = max(2, int(round(gdl_slice_requested / dz)))
    if geometry_mode == "centerline_symmetric_two_channel":
        ny_left_channel = ny_channel
        ny_right_channel = ny_channel
        ny = ny_left_channel + ny_rib + ny_right_channel
        y_rib_min = ny_left_channel * dy
        y_rib_max = y_rib_min + ny_rib * dy
        y_rib_center = 0.5 * (y_rib_min + y_rib_max)
        y_split = y_rib_min  # legacy name: left channel/rib boundary
    else:
        ny_left_channel = ny_channel
        ny_right_channel = 0
        ny = ny_channel + ny_rib
        y_rib_min = ny_channel * dy
        y_rib_max = y_rib_min + ny_rib * dy
        y_rib_center = 0.5 * (y_rib_min + y_rib_max)
        y_split = y_rib_min

    actual_channel_length = nx * dx
    actual_included_channel_width = ny_channel * dy
    actual_rib_width = ny_rib * dy
    actual_total_width = ny * dy
    actual_gdl_slice_thickness = nz * dz

    pn = op.network.Cubic(shape=[nx, ny, nz], spacing=[dx, dy, dz], connectivity=6)
    coords = pn["pore.coords"]
    coords[:, 2] = coords[:, 2] + z_min
    x_user = coords[:, 0]
    y_user = coords[:, 1]
    z_user = coords[:, 2]

    ix = np.floor(x_user / dx).astype(int)
    iy = np.floor(y_user / dy).astype(int)
    iz = np.floor((z_user - z_min) / dz).astype(int)

    if geometry_mode == "centerline_symmetric_two_channel":
        pn["pore.left_channel"] = y_user < y_rib_min
        pn["pore.right_channel"] = y_user >= y_rib_max
        pn["pore.channel"] = pn["pore.left_channel"] | pn["pore.right_channel"]
        pn["pore.rib"] = (y_user >= y_rib_min) & (y_user < y_rib_max)
        pn["pore.rib_left_half"] = pn["pore.rib"] & (y_user < y_rib_center)
        pn["pore.rib_right_half"] = pn["pore.rib"] & (y_user >= y_rib_center)
        center_half_width = 0.5 * _centerline_seed_band_width(config, {"rib_width_m": actual_rib_width})
        pn["pore.rib_center_band"] = pn["pore.rib"] & (np.abs(y_user - y_rib_center) <= center_half_width + 1e-12)
    else:
        pn["pore.left_channel"] = y_user < y_split
        pn["pore.right_channel"] = np.zeros(pn.Np, dtype=bool)
        pn["pore.channel"] = y_user < y_split
        pn["pore.rib"] = y_user >= y_split
        pn["pore.rib_left_half"] = pn["pore.rib"] & (y_user < y_rib_center)
        pn["pore.rib_right_half"] = pn["pore.rib"] & (y_user >= y_rib_center)
        pn["pore.rib_center_band"] = pn["pore.rib"] & (np.abs(y_user - y_rib_center) <= 0.5 * actual_rib_width + 1e-12)

    top_face = pn.pores("top")
    bottom_face = pn.pores("bottom")
    top_channel = np.intersect1d(top_face, pn.pores("channel"))
    top_rib = np.intersect1d(top_face, pn.pores("rib"))
    top_left_channel = np.intersect1d(top_face, pn.pores("left_channel"))
    top_right_channel = np.intersect1d(top_face, pn.pores("right_channel"))

    pn["pore.top_channel"] = False
    pn["pore.top_channel"][top_channel] = True
    pn["pore.top_left_channel"] = False
    pn["pore.top_left_channel"][top_left_channel] = True
    pn["pore.top_right_channel"] = False
    pn["pore.top_right_channel"][top_right_channel] = True
    pn["pore.top_rib"] = False
    pn["pore.top_rib"][top_rib] = True
    pn["pore.inlet_bottom"] = False
    pn["pore.inlet_bottom"][bottom_face] = True

    p1 = pn.conns[:, 0]
    p2 = pn.conns[:, 1]
    dx_t = coords[p2, 0] - coords[p1, 0]
    dy_t = coords[p2, 1] - coords[p1, 1]
    pn["throat.in_plane_angle_deg"] = np.degrees(
        np.arctan2(np.abs(dy_t), np.abs(dx_t) + 1e-30)
    )

    pn["pore.diameter"] = float(bg_cfg["pore_diameter_m"])
    pn["throat.diameter"] = float(bg_cfg["throat_diameter_m"])

    geometry = op.models.collections.geometry.spheres_and_cylinders
    pn.add_model_collection(geometry, domain="all")
    pn.regenerate_models()

    meta = {
        "Nx": nx,
        "Ny": ny,
        "Nz": nz,
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "Ix": ix,
        "Iy": iy,
        "Iz": iz,
        "x_user": x_user,
        "y_user": y_user,
        "z_user": z_user,
        "z_min_m": z_min,
        "z_max_m": z_min + actual_gdl_slice_thickness,
        "channel_length_m": actual_channel_length,
        "included_channel_width_m": actual_included_channel_width,
        "left_channel_width_m": ny_left_channel * dy,
        "right_channel_width_m": ny_right_channel * dy,
        "rib_width_m": actual_rib_width,
        "total_width_m": actual_total_width,
        "gdl_slice_thickness_m": actual_gdl_slice_thickness,
        "geometry_mode": geometry_mode,
        "y_split_m": y_split,
        "y_rib_min_m": y_rib_min,
        "y_rib_max_m": y_rib_max,
        "y_rib_center_m": y_rib_center,
    }
    return pn, meta


def get_base_network(config: dict[str, Any]) -> tuple[op.network.Network, dict[str, Any]]:
    """Return a fresh base network, reusing a cached build when possible."""

    cache_key = _base_network_cache_key(config)
    cached = _BASE_NETWORK_CACHE.get(cache_key)
    if cached is None:
        print("[geometry_cache] Building base geometry")
        cached = build_base_network(config)
        _BASE_NETWORK_CACHE[cache_key] = cached
    else:
        print("[geometry_cache] Using cached base geometry")
    pn_cached, meta_cached = cached
    # OpenPNM objects must be copied through their Project; a raw deepcopy loses
    # the attached project and later model regeneration fails with
    # ``AttributeError: 'NoneType' object has no attribute 'network'``.
    pn_fresh = pn_cached.project.copy().network
    return pn_fresh, deepcopy(meta_cached)



def _groove_geometry_mode(config: dict[str, Any]) -> str:
    """Return the configured groove geometry mode.

    Standard/default mode is a symmetric rib between two adjacent channels.
    The legacy reduced half-domain benchmark can still be selected with
    ``single_channel_plus_rib``. The older name ``one_sided`` remains accepted
    as a backward-compatible alias.
    """
    raw_mode = str(
        config.get("groove", {}).get("geometry_mode", "centerline_symmetric_two_channel")
    ).strip().lower()
    aliases = {
        "one_sided": "single_channel_plus_rib",
    }
    return aliases.get(raw_mode, raw_mode)


def _is_symmetric_two_channel(config: dict[str, Any]) -> bool:
    return _groove_geometry_mode(config) == "centerline_symmetric_two_channel"


def _groove_pattern_mode(config: dict[str, Any]) -> str:
    """Return the groove-family pattern used on the chosen domain."""

    groove_cfg = config.get("groove", {})
    raw_mode = str(groove_cfg.get("pattern_mode", "")).strip().lower()
    aliases = {
        "durchgehend": "continuous_across_rib",
        "continuous": "continuous_across_rib",
    }
    if raw_mode:
        return aliases.get(raw_mode, raw_mode)
    if _is_symmetric_two_channel(config):
        return "centerline_symmetric"
    return "continuous_across_rib"


def _use_two_sided_outlets(config: dict[str, Any]) -> bool:
    return bool(config.get("groove", {}).get("two_sided_outlets", False))


def _mirror_groove_direction(config: dict[str, Any]) -> bool:
    return bool(config.get("groove", {}).get("mirror_grooves_about_rib_centerline", True))


def _rib_bounds(meta: dict[str, Any]) -> tuple[float, float, float]:
    """Return rib min, max, and center y-coordinate in meters."""

    y_min = float(meta.get("y_rib_min_m", meta.get("y_split_m", 0.0)))
    y_max = float(meta.get("y_rib_max_m", y_min + float(meta["rib_width_m"])))
    return y_min, y_max, 0.5 * (y_min + y_max)


def _centerline_seed_band_width(config: dict[str, Any], meta: dict[str, Any]) -> float:
    groove_cfg = config.get("groove", {})
    if "centerline_seed_band_width_m" in groove_cfg:
        raw_value = float(groove_cfg["centerline_seed_band_width_m"])
        mode = str(groove_cfg.get("centerline_seed_band_width_mode", "absolute_m")).strip().lower()
        if mode == "fraction_of_rib":
            return raw_value * float(meta["rib_width_m"])
        return raw_value
    constraints = get_transport_constraints(config)
    return float(constraints["inlet_band_fraction_of_rib"]) * float(meta["rib_width_m"])


def _rib_center_band_mask(pn: op.network.Network, config: dict[str, Any], meta: dict[str, Any]) -> np.ndarray:
    _, _, y_center = _rib_bounds(meta)
    half_width = 0.5 * _centerline_seed_band_width(config, meta)
    y_user = np.asarray(pn["pore.coords"][:, 1], dtype=float)
    return (
        np.asarray(pn["pore.rib"], dtype=bool)
        & (np.abs(y_user - y_center) <= half_width + 1e-12)
    )


def _symmetric_transport_zone_mask(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
) -> np.ndarray:
    """Top-surface rib plus shallow capture rows in both neighbouring channels.

    This helper only builds a pore mask. It must not call
    build_transport_masks_centerline_symmetric_two_channel(...), because that
    function needs beta_deg and itself calls this helper.
    """

    constraints = get_transport_constraints(config)
    coords = pn["pore.coords"]
    y_user = np.asarray(coords[:, 1], dtype=float)
    top_face_mask = np.asarray(pn["pore.top"], dtype=bool)

    y_rib_min, y_rib_max, _ = _rib_bounds(meta)
    channel_capture_depth = int(constraints["channel_capture_rows"]) * float(meta["dy"])

    left_capture = (
        (y_user < y_rib_min)
        & (y_user >= y_rib_min - channel_capture_depth - 1e-12)
    )
    right_capture = (
        (y_user > y_rib_max)
        & (y_user <= y_rib_max + channel_capture_depth + 1e-12)
    )
    rib = (
        (y_user >= y_rib_min - 1e-12)
        & (y_user <= y_rib_max + 1e-12)
    )

    return top_face_mask & (rib | left_capture | right_capture)


def _outlet_side_masks_from_transport_zone(
    pn: op.network.Network,
    transport_zone_pores: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return left, right, and combined outlet pore indices."""

    left_mask = transport_zone_pores & (np.asarray(pn["pore.top_left_channel"], dtype=bool) if "pore.top_left_channel" in pn.keys() else np.zeros(pn.Np, dtype=bool))
    right_mask = transport_zone_pores & (np.asarray(pn["pore.top_right_channel"], dtype=bool) if "pore.top_right_channel" in pn.keys() else np.zeros(pn.Np, dtype=bool))
    if not np.any(left_mask) and not np.any(right_mask):
        # Legacy fallback: one top-channel side only.
        combined = np.where(transport_zone_pores & np.asarray(pn["pore.top_channel"], dtype=bool))[0]
        return np.array([], dtype=int), np.array([], dtype=int), combined
    return np.where(left_mask)[0], np.where(right_mask)[0], np.where(left_mask | right_mask)[0]


def _selected_outlet_pores_for_two_channel_domain(
    config: dict[str, Any],
    left_outlet_pores: np.ndarray,
    right_outlet_pores: np.ndarray,
) -> np.ndarray:
    """Return active outlet pores for the full channel|rib|channel domain."""

    if _use_two_sided_outlets(config):
        return np.unique(np.concatenate([left_outlet_pores, right_outlet_pores])).astype(int)
    # Legacy/default behavior: only the left channel acts as the active outlet.
    return np.asarray(left_outlet_pores, dtype=int)


def _top_rib_side_masks(pn: op.network.Network, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    top_rib_mask = _top_rib_surface_mask(pn)
    y_user = np.asarray(pn["pore.coords"][:, 1], dtype=float)
    _, _, y_center = _rib_bounds(meta)
    left = top_rib_mask & (y_user < y_center)
    right = top_rib_mask & (y_user >= y_center)
    return top_rib_mask, left, right

def _parallel_stripe_selector(
    x_values: np.ndarray,
    y_values: np.ndarray,
    beta_deg: float,
    groove_width: float,
    pitch: float,
    phase_offset: float,
) -> np.ndarray:
    """Return a boolean mask for repeated parallel stripe families."""

    theta = math.radians(float(beta_deg))
    normal_x = -math.sin(theta)
    normal_y = math.cos(theta)
    s = normal_x * x_values + normal_y * y_values
    nearest_center_distance = np.abs(((s - phase_offset + 0.5 * pitch) % pitch) - 0.5 * pitch)
    return nearest_center_distance <= 0.5 * groove_width


def _groove_feature_enabled(config: dict[str, Any]) -> bool:
    groove_cfg = config.get("groove", {})
    return bool(groove_cfg.get("enabled", True))


def _groove_density_definition(config: dict[str, Any]) -> str:
    groove_cfg = config.get("groove", {})
    return str(groove_cfg.get("density_definition", "groove_count")).strip().lower()


def _target_groove_area_fraction(config: dict[str, Any]) -> float | None:
    groove_cfg = config.get("groove", {})
    if "target_groove_area_fraction" not in groove_cfg:
        return None
    return float(groove_cfg["target_groove_area_fraction"])


def _density_tolerance(config: dict[str, Any]) -> float:
    groove_cfg = config.get("groove", {})
    return float(groove_cfg.get("density_tolerance", 0.02))


def _resolved_groove_count(config: dict[str, Any]) -> int:
    groove_cfg = config.get("groove", {})
    if not _groove_feature_enabled(config):
        return 0
    return int(groove_cfg.get("groove_count", -1))


def _top_rib_surface_mask(pn: op.network.Network) -> np.ndarray:
    return np.asarray(pn["pore.top_rib"], dtype=bool)


def compute_groove_area_fraction(
    pn: op.network.Network,
    groove_mask: np.ndarray,
) -> dict[str, float | int]:
    """Compute groove footprint fraction using top rib surface pores only."""

    top_rib_mask = _top_rib_surface_mask(pn)
    groove_top_mask = top_rib_mask & np.asarray(groove_mask, dtype=bool)
    n_top_rib = int(np.count_nonzero(top_rib_mask))
    n_groove = int(np.count_nonzero(groove_top_mask))
    if n_top_rib == 0:
        return {
            "actual_groove_area_fraction": float("nan"),
            "groove_top_pore_count": 0,
            "total_top_rib_pore_count": 0,
        }
    return {
        "actual_groove_area_fraction": float(n_groove / n_top_rib),
        "groove_top_pore_count": n_groove,
        "total_top_rib_pore_count": n_top_rib,
    }



def _compute_symmetric_density_metrics(
    pn: op.network.Network,
    meta: dict[str, Any],
    groove_mask: np.ndarray,
    target_groove_area_fraction: float,
) -> dict[str, Any]:
    top_rib, left, right = _top_rib_side_masks(pn, meta)
    groove_bool = np.asarray(groove_mask, dtype=bool)
    n_total = int(np.count_nonzero(top_rib))
    n_left = int(np.count_nonzero(left))
    n_right = int(np.count_nonzero(right))
    n_g_total = int(np.count_nonzero(top_rib & groove_bool))
    n_g_left = int(np.count_nonzero(left & groove_bool))
    n_g_right = int(np.count_nonzero(right & groove_bool))
    actual_total = float(n_g_total / n_total) if n_total else float("nan")
    actual_left = float(n_g_left / n_left) if n_left else float("nan")
    actual_right = float(n_g_right / n_right) if n_right else float("nan")
    lr_balance = abs(actual_left - actual_right) if math.isfinite(actual_left) and math.isfinite(actual_right) else float("nan")
    return {
        "actual_groove_area_fraction": actual_total,
        "actual_groove_area_fraction_total": actual_total,
        "actual_groove_area_fraction_left": actual_left,
        "actual_groove_area_fraction_right": actual_right,
        "density_error": abs(actual_total - target_groove_area_fraction) if math.isfinite(actual_total) else float("inf"),
        "density_error_left_right_balance": lr_balance,
        "groove_top_pore_count": n_g_total,
        "groove_top_pore_count_left": n_g_left,
        "groove_top_pore_count_right": n_g_right,
        "total_top_rib_pore_count": n_total,
        "total_top_left_rib_pore_count": n_left,
        "total_top_right_rib_pore_count": n_right,
    }


def _symmetric_stripe_selector(
    pn: op.network.Network,
    meta: dict[str, Any],
    config: dict[str, Any],
    beta_deg: float,
    groove_width: float,
    pitch: float,
    phase_offset: float,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Return mirrored groove stripes about the rib centerline.

    beta is interpreted as the angle from the along-channel x direction; 90 deg
    gives the shortest cross-channel path from rib centerline toward both
    neighbouring channels, while 0 deg is parallel to the channels.
    """

    coords = pn["pore.coords"]
    x_user = np.asarray(coords[:, 0], dtype=float)
    y_user = np.asarray(coords[:, 1], dtype=float)
    _, _, y_center = _rib_bounds(meta)
    y_rel = y_user - y_center
    if _mirror_groove_direction(config):
        y_pattern = np.abs(y_rel)
    else:
        y_pattern = y_rel
    return valid_mask & _parallel_stripe_selector(
        x_user,
        y_pattern,
        beta_deg,
        groove_width,
        pitch,
        phase_offset,
    )


def _continuous_two_channel_stripe_selector(
    pn: op.network.Network,
    meta: dict[str, Any],
    config: dict[str, Any],
    beta_deg: float,
    groove_width: float,
    pitch: float,
    phase_offset: float,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Return a continuous groove family spanning the full rib between channels."""

    coords = pn["pore.coords"]
    x_user = np.asarray(coords[:, 0], dtype=float)
    y_user = np.asarray(coords[:, 1], dtype=float)
    y_local = y_user - float(meta["y_split_m"])
    if _mirror_groove_direction(config):
        y_local = -y_local
    return valid_mask & _parallel_stripe_selector(
        x_user,
        y_local,
        beta_deg,
        groove_width,
        pitch,
        phase_offset,
    )


def build_groove_mask_for_target_density_centerline_symmetric_two_channel(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
    beta_deg: float,
    target_groove_area_fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Search pitch for mirrored two-channel grooves at a target rib-top area fraction."""

    groove_cfg = config.get("groove", {})
    groove_width = float(groove_cfg["groove_width_m"])
    phase_offset = float(groove_cfg.get("phase_offset_m", 0.5 * groove_width))
    density_tolerance = _density_tolerance(config)
    top_rib_mask = _top_rib_surface_mask(pn)

    if target_groove_area_fraction <= 0.0:
        empty_mask = np.zeros(pn.Np, dtype=bool)
        metrics = _compute_symmetric_density_metrics(pn, meta, empty_mask, 0.0)
        return empty_mask, {
            "density_definition": "top_rib_groove_area_fraction",
            "target_groove_area_fraction": 0.0,
            "actual_groove_area_fraction": 0.0,
            "actual_groove_area_fraction_left": 0.0,
            "actual_groove_area_fraction_right": 0.0,
            "density_error": 0.0,
            "density_warning": False,
            "density_error_left_right_balance": 0.0,
            "groove_top_pore_count": metrics["groove_top_pore_count"],
            "total_top_rib_pore_count": metrics["total_top_rib_pore_count"],
            "selected_groove_pitch_m": float("nan"),
            "selected_land_width_m": float("nan"),
        }

    # Keep the centerline band out of the physical groove footprint. It is used
    # separately as an inlet/seed aid, but should not inflate the groove area.
    base_pitch = groove_width / max(target_groove_area_fraction, 1e-12)
    candidate_pitches = np.linspace(0.5 * base_pitch, 2.0 * base_pitch, 90)

    best_mask = np.zeros(pn.Np, dtype=bool)
    best_pitch = float("nan")
    best_error = float("inf")
    best_metrics = _compute_symmetric_density_metrics(pn, meta, best_mask, target_groove_area_fraction)
    for pitch in candidate_pitches:
        if pitch <= groove_width:
            continue
        stripes = _symmetric_stripe_selector(
            pn,
            meta,
            config,
            beta_deg,
            groove_width,
            float(pitch),
            phase_offset,
            top_rib_mask,
        )
        groove_mask = top_rib_mask & stripes
        metrics = _compute_symmetric_density_metrics(pn, meta, groove_mask, target_groove_area_fraction)
        error = float(metrics["density_error"])
        if error < best_error:
            best_error = error
            best_pitch = float(pitch)
            best_mask = groove_mask.copy()
            best_metrics = metrics

    density_warning = bool(best_error > density_tolerance)
    lr_balance = float(best_metrics.get("density_error_left_right_balance", float("nan")))
    if math.isfinite(lr_balance) and lr_balance > 0.03:
        density_warning = True
        print(
            "[groove_density] warning: left/right groove density differs by more than 0.03 "
            f"(left={best_metrics['actual_groove_area_fraction_left']:.4f}, "
            f"right={best_metrics['actual_groove_area_fraction_right']:.4f})."
        )
    if density_warning:
        print(
            "[groove_density] warning: actual groove area fraction differs from target or left/right balance is poor "
            f"(target={target_groove_area_fraction:.4f}, actual={best_metrics['actual_groove_area_fraction']:.4f}, "
            f"error={best_error:.4f})."
        )
    return best_mask, {
        "density_definition": "top_rib_groove_area_fraction",
        "target_groove_area_fraction": float(target_groove_area_fraction),
        "actual_groove_area_fraction": float(best_metrics["actual_groove_area_fraction"]),
        "actual_groove_area_fraction_left": float(best_metrics["actual_groove_area_fraction_left"]),
        "actual_groove_area_fraction_right": float(best_metrics["actual_groove_area_fraction_right"]),
        "density_error": float(best_error),
        "density_warning": density_warning,
        "density_error_left_right_balance": lr_balance,
        "groove_top_pore_count": int(best_metrics["groove_top_pore_count"]),
        "total_top_rib_pore_count": int(best_metrics["total_top_rib_pore_count"]),
        "selected_groove_pitch_m": best_pitch,
        "selected_land_width_m": float(best_pitch - groove_width) if math.isfinite(best_pitch) else float("nan"),
    }


def build_groove_mask_for_target_density_two_channel_continuous(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
    beta_deg: float,
    target_groove_area_fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Search pitch for continuous grooves across the full rib between channels."""

    top_rib_mask = _top_rib_surface_mask(pn)
    groove_cfg = config.get("groove", {})
    groove_width = float(groove_cfg["groove_width_m"])
    phase_offset = float(groove_cfg.get("phase_offset_m", 0.5 * groove_width))
    density_tolerance = _density_tolerance(config)

    if target_groove_area_fraction <= 0.0:
        empty_mask = np.zeros(pn.Np, dtype=bool)
        metrics = compute_groove_area_fraction(pn, empty_mask)
        return empty_mask, {
            "density_definition": "top_rib_groove_area_fraction",
            "target_groove_area_fraction": 0.0,
            "actual_groove_area_fraction": 0.0,
            "density_error": 0.0,
            "density_warning": False,
            "groove_top_pore_count": metrics["groove_top_pore_count"],
            "total_top_rib_pore_count": metrics["total_top_rib_pore_count"],
            "selected_groove_pitch_m": float("nan"),
            "selected_land_width_m": float("nan"),
        }

    base_pitch = groove_width / max(target_groove_area_fraction, 1e-12)
    candidate_pitches = np.linspace(0.5 * base_pitch, 2.0 * base_pitch, 80)

    best_mask = np.zeros(pn.Np, dtype=bool)
    best_pitch = float("nan")
    best_actual = 0.0
    best_error = float("inf")
    for pitch in candidate_pitches:
        if pitch <= groove_width:
            continue
        groove_mask = _continuous_two_channel_stripe_selector(
            pn,
            meta,
            config,
            beta_deg,
            groove_width,
            float(pitch),
            phase_offset,
            top_rib_mask,
        )
        metrics = compute_groove_area_fraction(pn, groove_mask)
        actual = float(metrics["actual_groove_area_fraction"])
        error = abs(actual - target_groove_area_fraction)
        if error < best_error:
            best_error = error
            best_pitch = float(pitch)
            best_actual = actual
            best_mask = groove_mask.copy()

    metrics = compute_groove_area_fraction(pn, best_mask)
    density_warning = bool(best_error > density_tolerance)
    if density_warning:
        print(
            "[groove_density] warning: actual groove area fraction differs from target by more than density_tolerance "
            f"(target={target_groove_area_fraction:.4f}, actual={best_actual:.4f}, error={best_error:.4f})."
        )
    return best_mask, {
        "density_definition": "top_rib_groove_area_fraction",
        "target_groove_area_fraction": float(target_groove_area_fraction),
        "actual_groove_area_fraction": float(best_actual),
        "density_error": float(best_error),
        "density_warning": density_warning,
        "groove_top_pore_count": int(metrics["groove_top_pore_count"]),
        "total_top_rib_pore_count": int(metrics["total_top_rib_pore_count"]),
        "selected_groove_pitch_m": best_pitch,
        "selected_land_width_m": float(best_pitch - groove_width) if math.isfinite(best_pitch) else float("nan"),
    }

def build_groove_mask_for_target_density(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
    beta_deg: float,
    target_groove_area_fraction: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Search for a groove pitch that matches the target top-rib groove area fraction."""

    if _is_symmetric_two_channel(config):
        if _groove_pattern_mode(config) == "centerline_symmetric":
            return build_groove_mask_for_target_density_centerline_symmetric_two_channel(
                pn, config, meta, beta_deg, target_groove_area_fraction
            )
        return build_groove_mask_for_target_density_two_channel_continuous(
            pn, config, meta, beta_deg, target_groove_area_fraction
        )

    top_rib_mask = _top_rib_surface_mask(pn)
    groove_cfg = config.get("groove", {})
    groove_width = float(groove_cfg["groove_width_m"])
    phase_offset = float(groove_cfg.get("phase_offset_m", 0.5 * groove_width))
    density_tolerance = _density_tolerance(config)

    if target_groove_area_fraction <= 0.0:
        empty_mask = np.zeros(pn.Np, dtype=bool)
        metrics = compute_groove_area_fraction(pn, empty_mask)
        return empty_mask, {
            "density_definition": "top_rib_groove_area_fraction",
            "target_groove_area_fraction": 0.0,
            "actual_groove_area_fraction": 0.0,
            "density_error": 0.0,
            "density_warning": False,
            "groove_top_pore_count": metrics["groove_top_pore_count"],
            "total_top_rib_pore_count": metrics["total_top_rib_pore_count"],
            "selected_groove_pitch_m": float("nan"),
            "selected_land_width_m": float("nan"),
        }

    coords = pn["pore.coords"]
    x_user = np.asarray(coords[:, 0], dtype=float)
    y_local = np.asarray(coords[:, 1], dtype=float) - float(meta["y_split_m"])
    base_pitch = groove_width / max(target_groove_area_fraction, 1e-12)
    candidate_pitches = np.linspace(0.5 * base_pitch, 2.0 * base_pitch, 80)

    best_mask = np.zeros(pn.Np, dtype=bool)
    best_pitch = float("nan")
    best_actual = 0.0
    best_error = float("inf")
    for pitch in candidate_pitches:
        if pitch <= groove_width:
            continue
        inside = _parallel_stripe_selector(
            x_user,
            y_local,
            beta_deg,
            groove_width,
            float(pitch),
            phase_offset,
        )
        groove_mask = top_rib_mask & inside
        metrics = compute_groove_area_fraction(pn, groove_mask)
        actual = float(metrics["actual_groove_area_fraction"])
        error = abs(actual - target_groove_area_fraction)
        if error < best_error:
            best_error = error
            best_pitch = float(pitch)
            best_actual = actual
            best_mask = groove_mask.copy()

    metrics = compute_groove_area_fraction(pn, best_mask)
    density_warning = bool(best_error > density_tolerance)
    if density_warning:
        print(
            "[groove_density] warning: actual groove area fraction differs from target by more than density_tolerance "
            f"(target={target_groove_area_fraction:.4f}, actual={best_actual:.4f}, error={best_error:.4f})."
        )
    return best_mask, {
        "density_definition": "top_rib_groove_area_fraction",
        "target_groove_area_fraction": float(target_groove_area_fraction),
        "actual_groove_area_fraction": float(best_actual),
        "density_error": float(best_error),
        "density_warning": density_warning,
        "groove_top_pore_count": int(metrics["groove_top_pore_count"]),
        "total_top_rib_pore_count": int(metrics["total_top_rib_pore_count"]),
        "selected_groove_pitch_m": best_pitch,
        "selected_land_width_m": float(best_pitch - groove_width) if math.isfinite(best_pitch) else float("nan"),
    }


def _groove_region_mask(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
    beta_deg: float,
    *,
    top_only: bool = False,
) -> np.ndarray:
    if not _groove_feature_enabled(config):
        return np.zeros(pn.Np, dtype=bool)

    groove_cfg = config.get("groove", {})
    density_definition = _groove_density_definition(config)
    target_density = _target_groove_area_fraction(config)
    if density_definition == "top_rib_groove_area_fraction" or target_density is not None:
        groove_mask, _ = build_groove_mask_for_target_density(
            pn,
            config,
            meta,
            beta_deg,
            0.0 if target_density is None else float(target_density),
        )
        mask = np.asarray(groove_mask, dtype=bool)
        if top_only:
            mask &= np.asarray(pn["pore.top"], dtype=bool)
        return mask

    groove_count = _resolved_groove_count(config)
    if groove_count == 0:
        return np.zeros(pn.Np, dtype=bool)

    groove_width = float(groove_cfg["groove_width_m"])
    pitch = float(groove_cfg.get("groove_pitch_m", groove_width + float(groove_cfg.get("land_width_m", 0.0))))
    phase_offset = float(groove_cfg.get("phase_offset_m", 0.5 * groove_width))
    theta = math.radians(float(beta_deg))
    normal_x = -math.sin(theta)
    normal_y = math.cos(theta)
    coords = pn["pore.coords"]
    x_user = np.asarray(coords[:, 0], dtype=float)
    y_local = np.asarray(coords[:, 1], dtype=float) - float(meta["y_split_m"])
    s = normal_x * x_user + normal_y * y_local

    if groove_count > 0:
        inside = np.zeros(pn.Np, dtype=bool)
        centers = phase_offset + np.arange(groove_count, dtype=float) * pitch
        for center in centers:
            inside |= np.abs(s - center) <= 0.5 * groove_width
    else:
        inside = _parallel_stripe_selector(
            x_user,
            y_local,
            beta_deg,
            groove_width,
            pitch,
            phase_offset,
        )

    mask = np.asarray(pn["pore.rib"], dtype=bool) & inside
    if top_only:
        mask &= np.asarray(pn["pore.top"], dtype=bool)
    return mask


def _format_number_for_name(value: float) -> str:
    text = f"{float(value):g}"
    return text.replace("-", "m").replace(".", "p")


def baseline_case_name() -> str:
    """Return the dedicated true no-groove baseline case name."""

    return "no_groove_baseline"


def build_case_name(config: dict[str, Any], beta_deg: float, explicit_name: str | None = None) -> str:
    if explicit_name:
        return str(explicit_name)
    groove_count = _resolved_groove_count(config)
    density_definition = _groove_density_definition(config)
    target_density = _target_groove_area_fraction(config)
    angle_text = _format_number_for_name(beta_deg)
    if groove_count == 0 or not _groove_feature_enabled(config):
        return baseline_case_name()
    if density_definition == "top_rib_groove_area_fraction" or target_density is not None:
        phi_text = _format_number_for_name(0.0 if target_density is None else float(target_density))
        return f"angle{angle_text}_phi{phi_text}"
    if groove_count > 0:
        return f"angle{angle_text}_grooves{groove_count}"
    return f"angle{angle_text}_default_density"


def canonical_density_case_name(beta_deg: float, groove_count: int) -> str:
    angle_text = _format_number_for_name(beta_deg)
    if int(groove_count) == 0:
        return baseline_case_name()
    return f"angle{angle_text}_grooves{int(groove_count)}"


def _pore_weights_and_mode(pn: op.network.Network) -> tuple[np.ndarray, str]:
    if "pore.volume" in pn.keys():
        weights = np.asarray(pn["pore.volume"], dtype=float)
        weights = np.clip(weights, 0.0, None)
        return weights, "volume_weighted"
    print("[liquid_water_saturation] pore.volume missing; falling back to unweighted occupancy fraction")
    return np.ones(pn.Np, dtype=float), "occupancy_fraction"


def _weighted_saturation(occupancy: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool)
    if not np.any(mask):
        return float("nan")
    selected_weights = np.asarray(weights[mask], dtype=float)
    denom = float(selected_weights.sum())
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(selected_weights * np.asarray(occupancy[mask], dtype=float)) / denom)


def compute_liquid_water_metrics(
    pn: op.network.Network,
    meta: dict[str, Any],
    masks: dict[str, np.ndarray],
    pore_occupancy: np.ndarray,
    *,
    beta_deg: float,
    config: dict[str, Any],
) -> dict[str, Any]:
    occupancy = np.asarray(pore_occupancy, dtype=float)
    weights, weighting_mode = _pore_weights_and_mode(pn)
    groove_region = _groove_region_mask(pn, config, meta, beta_deg, top_only=False)
    rib_region = np.asarray(pn["pore.rib"], dtype=bool) & ~groove_region
    channel_region = np.asarray(pn["pore.channel"], dtype=bool)
    total_region = np.ones(pn.Np, dtype=bool)

    s_total = _weighted_saturation(occupancy, weights, total_region)
    s_rib = _weighted_saturation(occupancy, weights, rib_region)
    s_channel = _weighted_saturation(occupancy, weights, channel_region)
    s_groove = _weighted_saturation(occupancy, weights, groove_region)

    nx = int(meta["Nx"])
    ny = int(meta["Ny"])
    nz = int(meta["Nz"])
    ix = np.asarray(meta["Ix"], dtype=int)
    iy = np.asarray(meta["Iy"], dtype=int)
    iz = np.asarray(meta["Iz"], dtype=int)
    xy_num = np.zeros((nx, ny), dtype=float)
    xy_den = np.zeros((nx, ny), dtype=float)
    z_num = np.zeros(nz, dtype=float)
    z_den = np.zeros(nz, dtype=float)

    for pid in range(pn.Np):
        w = float(weights[pid])
        xy_num[ix[pid], iy[pid]] += occupancy[pid] * w
        xy_den[ix[pid], iy[pid]] += w
        z_num[iz[pid]] += occupancy[pid] * w
        z_den[iz[pid]] += w

    xy_map = np.divide(xy_num, xy_den, out=np.full_like(xy_num, np.nan), where=xy_den > 0.0)
    z_profile = np.divide(z_num, z_den, out=np.full_like(z_num, np.nan), where=z_den > 0.0)
    x_coords = np.arange(nx, dtype=float) * float(meta["dx"]) * 1e6
    y_coords = np.arange(ny, dtype=float) * float(meta["dy"]) * 1e6
    z_coords = (float(meta.get("z_min_m", 0.0)) + np.arange(nz, dtype=float) * float(meta["dz"])) * 1e6

    return {
        "S_total_GDL": s_total,
        "S_under_rib": s_rib,
        "S_under_groove": s_groove,
        "S_under_channel": s_channel,
        "final_saturation": s_total,
        "weighting_mode": weighting_mode,
        "water_saturation_xy": xy_map,
        "water_saturation_z_profile": z_profile,
        "x_coords_um": x_coords,
        "y_coords_um": y_coords,
        "z_coords_um": z_coords,
        "groove_region_mask": groove_region,
        "occupied_z_layer_count": int(np.count_nonzero(z_num > 0.0)),
        "region_warning": (
            "Liquid-water saturation is confined to a small number of top layers in this reduced top-surface transport model."
            if int(np.count_nonzero(z_num > 0.0)) <= 1 and float(np.nansum(occupancy)) > 0.0
            else ""
        ),
        "channel_warning": (
            "S_under_channel is zero because no invaded pores reached the channel-region pore set in this case."
            if np.isfinite(s_channel) and abs(float(s_channel)) <= 1e-15 and float(np.nansum(occupancy)) > 0.0
            else ""
        ),
    }


def groove_density_cases(config: dict[str, Any]) -> list[dict[str, Any]]:
    sweep_cfg = config.get("groove_density_sweep", {})
    cases = list(sweep_cfg.get("cases", []))
    include_baseline = bool(sweep_cfg.get("include_no_groove_baseline", False))
    if include_baseline and not any(
        float(case.get("target_groove_area_fraction", -1.0)) == 0.0
        or int(case.get("groove_count", -1)) == 0
        for case in cases
    ):
        cases.insert(0, {"name": "no_groove", "target_groove_area_fraction": 0.0})
    return cases



def groove_pore_mask_centerline_symmetric_two_channel(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
    beta_deg: float,
) -> np.ndarray:
    """Build mirrored top-surface groove pores from rib centerline to both channels."""

    if not _groove_feature_enabled(config):
        return np.zeros(pn.Np, dtype=bool)
    target_density = _target_groove_area_fraction(config)
    if target_density is not None and float(target_density) <= 0.0:
        return np.zeros(pn.Np, dtype=bool)

    groove_cfg = config.get("groove", {})
    groove_width = float(groove_cfg["groove_width_m"])
    phase_offset = float(groove_cfg.get("phase_offset_m", 0.5 * groove_width))
    constraints = get_transport_constraints(config)
    top_face_mask = np.asarray(pn["pore.top"], dtype=bool)
    transport_zone = _symmetric_transport_zone_mask(pn, config, meta)

    if _groove_density_definition(config) == "top_rib_groove_area_fraction" or target_density is not None:
        rib_groove_mask, density_meta = build_groove_mask_for_target_density(pn, config, meta, beta_deg, 0.0 if target_density is None else float(target_density))
        selected_pitch = float(density_meta.get("selected_groove_pitch_m", float("nan")))
        if not math.isfinite(selected_pitch):
            return rib_groove_mask
        if _groove_pattern_mode(config) == "centerline_symmetric":
            capture_stripes = _symmetric_stripe_selector(
                pn,
                meta,
                config,
                beta_deg,
                groove_width,
                selected_pitch,
                phase_offset,
                transport_zone,
            )
            # The centerline band is a seed aid only, not part of the physical
            # groove footprint shown in geometry and saturation overlays.
            return top_face_mask & transport_zone & capture_stripes
        capture_stripes = _continuous_two_channel_stripe_selector(
            pn,
            meta,
            config,
            beta_deg,
            groove_width,
            selected_pitch,
            phase_offset,
            transport_zone,
        )
        return top_face_mask & transport_zone & capture_stripes

    # Legacy groove-count mode inside the symmetric two-channel domain.
    groove_count = _resolved_groove_count(config)
    if groove_count == 0:
        return np.zeros(pn.Np, dtype=bool)
    pitch = float(groove_cfg.get("groove_pitch_m", groove_width + float(groove_cfg.get("land_width_m", 0.0))))
    if groove_count > 0:
        # Approximate fixed-count mode by masking the periodic pattern to a finite
        # number of bands measured from the centerline. This mode is retained only
        # for backward compatibility and is not angle-comparable.
        if _groove_pattern_mode(config) == "centerline_symmetric":
            base = _symmetric_stripe_selector(pn, meta, config, beta_deg, groove_width, pitch, phase_offset, transport_zone)
            return top_face_mask & transport_zone & base
        base = _continuous_two_channel_stripe_selector(pn, meta, config, beta_deg, groove_width, pitch, phase_offset, transport_zone)
        return top_face_mask & transport_zone & base
    if _groove_pattern_mode(config) == "centerline_symmetric":
        return top_face_mask & transport_zone & _symmetric_stripe_selector(
            pn, meta, config, beta_deg, groove_width, pitch, phase_offset, transport_zone
        )
    return top_face_mask & transport_zone & _continuous_two_channel_stripe_selector(
        pn, meta, config, beta_deg, groove_width, pitch, phase_offset, transport_zone
    )


def build_transport_masks_centerline_symmetric_two_channel(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
    beta_deg: float,
) -> dict[str, np.ndarray]:
    """Build top-surface lateral transport masks for a rib between two channels."""

    conns = pn["throat.conns"]
    groove_pores = groove_pore_mask_centerline_symmetric_two_channel(pn, config, meta, beta_deg)
    transport_zone_pores = _symmetric_transport_zone_mask(pn, config, meta)
    seed_aid_pores = np.asarray(pn["pore.top"], dtype=bool) & _rib_center_band_mask(pn, config, meta)
    end0_groove = groove_pores[conns[:, 0]]
    end1_groove = groove_pores[conns[:, 1]]
    end0_seed = seed_aid_pores[conns[:, 0]]
    end1_seed = seed_aid_pores[conns[:, 1]]
    active_throats = (
        transport_zone_pores[conns[:, 0]]
        & transport_zone_pores[conns[:, 1]]
        & (end0_groove | end1_groove | end0_seed | end1_seed)
    )

    inlet_mask = seed_aid_pores
    if np.any(groove_pores):
        # Prefer source pores that are part of the active groove/manifold footprint.
        inlet_mask = inlet_mask & groove_pores
    inlet_pores = np.where(inlet_mask)[0]

    left_outlet_pores, right_outlet_pores, _ = _outlet_side_masks_from_transport_zone(
        pn, transport_zone_pores
    )
    outlet_pores = _selected_outlet_pores_for_two_channel_domain(config, left_outlet_pores, right_outlet_pores)
    if outlet_pores.size == 0:
        raise ValueError(
            "centerline_symmetric_two_channel mode requires at least one active channel outlet pore."
        )
    return {
        "groove_pores": groove_pores,
        "transport_zone_pores": transport_zone_pores,
        "active_throats": active_throats,
        "inlet_pores": inlet_pores,
        "outlet_pores": outlet_pores,
        "left_outlet_pores": left_outlet_pores,
        "right_outlet_pores": right_outlet_pores,
    }


def build_no_groove_baseline_masks_centerline_symmetric_two_channel(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Build a conventional flat-rib baseline with two symmetric channel outlets."""

    conns = pn["throat.conns"]
    transport_zone_pores = _symmetric_transport_zone_mask(pn, config, meta)
    active_throats = transport_zone_pores[conns[:, 0]] & transport_zone_pores[conns[:, 1]]
    inlet_mask = np.asarray(pn["pore.top"], dtype=bool) & _rib_center_band_mask(pn, config, meta)
    inlet_pores = np.where(inlet_mask)[0]
    left_outlet_pores, right_outlet_pores, _ = _outlet_side_masks_from_transport_zone(
        pn, transport_zone_pores
    )
    outlet_pores = _selected_outlet_pores_for_two_channel_domain(config, left_outlet_pores, right_outlet_pores)
    if outlet_pores.size == 0:
        raise ValueError(
            "centerline_symmetric_two_channel no-groove baseline requires at least one active channel outlet pore."
        )
    return {
        "groove_pores": np.zeros(pn.Np, dtype=bool),
        "transport_zone_pores": transport_zone_pores,
        "active_throats": active_throats,
        "inlet_pores": inlet_pores,
        "outlet_pores": outlet_pores,
        "left_outlet_pores": left_outlet_pores,
        "right_outlet_pores": right_outlet_pores,
    }

def groove_pore_mask(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
    beta_deg: float,
) -> np.ndarray:
    """
    Build repeated, parallel groove pores in a strictly lateral transport layer.

    The active groove network is restricted to the top surface and mostly to the
    rib region, with only a shallow channel-side capture extension so drainage
    must remain under-rib lateral rather than through-plane.
    """

    if _is_symmetric_two_channel(config):
        return groove_pore_mask_centerline_symmetric_two_channel(pn, config, meta, beta_deg)

    groove_cfg = config["groove"]
    if not _groove_feature_enabled(config):
        return np.zeros(pn.Np, dtype=bool)

    density_definition = _groove_density_definition(config)
    target_density = _target_groove_area_fraction(config)
    if target_density is not None and target_density == 0.0:
        return np.zeros(pn.Np, dtype=bool)
    if density_definition == "top_rib_groove_area_fraction" or target_density is not None:
        groove_mask, _ = build_groove_mask_for_target_density(
            pn,
            config,
            meta,
            beta_deg,
            0.0 if target_density is None else float(target_density),
        )
        return groove_mask

    constraints = get_transport_constraints(config)
    if _resolved_groove_count(config) == 0:
        return np.zeros(pn.Np, dtype=bool)

    groove_width = float(groove_cfg["groove_width_m"])
    land_width = float(groove_cfg["land_width_m"])
    pitch = groove_width + land_width
    phase_offset = float(groove_cfg.get("phase_offset_m", 0.5 * groove_width))
    channel_capture_rows = int(constraints["channel_capture_rows"])

    coords = pn["pore.coords"]
    x_user = coords[:, 0]
    y_user = coords[:, 1]
    y_local = y_user - float(meta["y_split_m"])
    top_face_mask = np.asarray(pn["pore.top"], dtype=bool)

    channel_capture_depth = channel_capture_rows * float(meta["dy"])
    pore_in_rib_or_capture = ((y_local >= 0.0) & (y_local <= float(meta["rib_width_m"]))) | (
        (y_local < 0.0) & (y_local >= -channel_capture_depth)
    )
    inside_groove = _parallel_stripe_selector(
        x_user,
        y_local,
        beta_deg,
        groove_width,
        pitch,
        phase_offset,
    )
    return top_face_mask & pore_in_rib_or_capture & inside_groove


def build_transport_masks(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
    beta_deg: float,
) -> dict[str, np.ndarray]:
    """
    Build the strict under-rib lateral transport masks.

    This suppresses bypass routes by:
    - confining transport to the top surface,
    - limiting active pores to groove stripes under the rib plus a tiny channel
      capture extension, and
    - defining the inlet near the rib center so a 0 deg groove cannot directly
      connect to the outlet.
    """

    if _is_symmetric_two_channel(config):
        return build_transport_masks_centerline_symmetric_two_channel(pn, config, meta, beta_deg)

    constraints = get_transport_constraints(config)
    coords = pn["pore.coords"]
    conns = pn["throat.conns"]
    y_user = coords[:, 1]

    groove_pores = groove_pore_mask(pn, config, meta, beta_deg)
    top_face_mask = np.asarray(pn["pore.top"], dtype=bool)
    y_local = y_user - float(meta["y_split_m"])
    channel_capture_depth = int(constraints["channel_capture_rows"]) * float(meta["dy"])
    transport_zone_pores = top_face_mask & (
        ((y_local >= 0.0) & (y_local <= float(meta["rib_width_m"])))
        | ((y_local < 0.0) & (y_local >= -channel_capture_depth))
    )

    end0_groove = groove_pores[conns[:, 0]]
    end1_groove = groove_pores[conns[:, 1]]
    active_throats = (
        transport_zone_pores[conns[:, 0]]
        & transport_zone_pores[conns[:, 1]]
        & (end0_groove | end1_groove)
    )

    rib_center_y = float(meta["y_split_m"]) + 0.5 * float(meta["rib_width_m"])
    inlet_band_fraction = float(constraints["inlet_band_fraction_of_rib"])
    inlet_half_width = 0.5 * inlet_band_fraction * float(meta["rib_width_m"])
    inlet_pores = np.where(
        groove_pores & (np.abs(y_user - rib_center_y) <= inlet_half_width + 1e-12)
    )[0]

    channel_side = np.asarray(pn["pore.top_channel"], dtype=bool)
    outlet_candidates = np.zeros(pn.Np, dtype=bool)
    for i, j in conns[active_throats]:
        if channel_side[i]:
            outlet_candidates[i] = True
        if channel_side[j]:
            outlet_candidates[j] = True
    outlet_pores = np.where(outlet_candidates)[0]

    return {
        "groove_pores": groove_pores,
        "transport_zone_pores": transport_zone_pores,
        "active_throats": active_throats,
        "inlet_pores": inlet_pores,
        "outlet_pores": outlet_pores,
    }


def build_no_groove_baseline_masks(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
) -> dict[str, np.ndarray]:
    """
    Build a true conventional flat-rib baseline.

    This keeps the same reduced GDL geometry and top-surface transport-zone
    convention as the grooved benchmark, but removes groove footprints and uses
    the normal channel-side top boundary as the drainage outlet.
    """

    if _is_symmetric_two_channel(config):
        return build_no_groove_baseline_masks_centerline_symmetric_two_channel(pn, config, meta)

    constraints = get_transport_constraints(config)
    coords = pn["pore.coords"]
    conns = pn["throat.conns"]
    top_face_mask = np.asarray(pn["pore.top"], dtype=bool)
    y_user = np.asarray(coords[:, 1], dtype=float)
    y_local = y_user - float(meta["y_split_m"])
    channel_capture_depth = int(constraints["channel_capture_rows"]) * float(meta["dy"])
    transport_zone_pores = top_face_mask & (
        ((y_local >= 0.0) & (y_local <= float(meta["rib_width_m"])))
        | ((y_local < 0.0) & (y_local >= -channel_capture_depth))
    )

    active_throats = transport_zone_pores[conns[:, 0]] & transport_zone_pores[conns[:, 1]]

    rib_center_y = float(meta["y_split_m"]) + 0.5 * float(meta["rib_width_m"])
    inlet_band_fraction = float(constraints["inlet_band_fraction_of_rib"])
    inlet_half_width = 0.5 * inlet_band_fraction * float(meta["rib_width_m"])
    inlet_pores = np.where(
        top_face_mask
        & np.asarray(pn["pore.rib"], dtype=bool)
        & (np.abs(y_user - rib_center_y) <= inlet_half_width + 1e-12)
    )[0]

    outlet_pores = np.where(transport_zone_pores & np.asarray(pn["pore.top_channel"], dtype=bool))[0]
    return {
        "groove_pores": np.zeros(pn.Np, dtype=bool),
        "transport_zone_pores": transport_zone_pores,
        "active_throats": active_throats,
        "inlet_pores": inlet_pores,
        "outlet_pores": outlet_pores,
    }


def has_active_path(
    pn: op.network.Network,
    active_throats: np.ndarray,
    inlet_pores: np.ndarray,
    outlet_pores: np.ndarray,
) -> bool:
    """Return True if the active top-layer groove graph connects inlet to outlet."""

    if inlet_pores.size == 0 or outlet_pores.size == 0:
        return False

    conns = pn["throat.conns"]
    adjacency: dict[int, list[int]] = {}
    for i, j in conns[active_throats]:
        i = int(i)
        j = int(j)
        adjacency.setdefault(i, []).append(j)
        adjacency.setdefault(j, []).append(i)

    outlet_set = {int(p) for p in outlet_pores}
    pending = [int(p) for p in inlet_pores]
    visited = set(pending)
    while pending:
        node = pending.pop()
        if node in outlet_set:
            return True
        for neigh in adjacency.get(node, []):
            if neigh not in visited:
                visited.add(neigh)
                pending.append(neigh)
    return False


def assign_groove_case(
    pn: op.network.Network,
    config: dict[str, Any],
    meta: dict[str, Any],
    beta_deg: float,
) -> tuple[op.network.Network, dict[str, np.ndarray], dict[str, Any]]:
    """Assign groove-specific throat properties on a fresh network."""

    groove_cfg = config["groove"]
    bg_cfg = config["background"]
    has_grooves = _groove_feature_enabled(config) and _resolved_groove_count(config) != 0
    density_meta: dict[str, Any] = {
        "density_definition": _groove_density_definition(config),
        "target_groove_area_fraction": float("nan") if _target_groove_area_fraction(config) is None else float(_target_groove_area_fraction(config)),
        "actual_groove_area_fraction": 0.0,
        "density_error": 0.0,
        "density_warning": False,
        "groove_domain_intersects_xy": False,
        "groove_pore_count": 0,
        "groove_top_pore_count": 0,
        "total_top_rib_pore_count": int(np.count_nonzero(_top_rib_surface_mask(pn))),
        "selected_groove_pitch_m": float("nan"),
        "selected_land_width_m": float("nan"),
    }
    if has_grooves:
        masks = build_transport_masks(pn, config, meta, beta_deg)
        groove_mask = masks["active_throats"]
        groove_pores = masks["groove_pores"]
        if _groove_density_definition(config) == "top_rib_groove_area_fraction" or _target_groove_area_fraction(config) is not None:
            _, density_meta = build_groove_mask_for_target_density(
                pn,
                config,
                meta,
                beta_deg,
                0.0 if _target_groove_area_fraction(config) is None else float(_target_groove_area_fraction(config)),
            )
        groove_domain_intersects_xy = bool(np.any(groove_pores))
        density_meta["groove_domain_intersects_xy"] = groove_domain_intersects_xy
        density_meta["groove_pore_count"] = int(np.count_nonzero(groove_pores))
        if not groove_domain_intersects_xy:
            raise ValueError(
                "Grooves are enabled, but the simulated XY domain does not intersect any groove footprint pores. "
                "Check groove geometry, target_groove_area_fraction / groove_count, and the in-plane domain settings."
            )
    else:
        masks = build_no_groove_baseline_masks(pn, config, meta)
        groove_mask = np.zeros(pn.Nt, dtype=bool)
        groove_pores = np.zeros(pn.Np, dtype=bool)
        density_meta.update(
            {
                "target_groove_area_fraction": 0.0,
                "actual_groove_area_fraction": 0.0,
                "density_error": 0.0,
                "groove_domain_intersects_xy": False,
                "groove_pore_count": 0,
                "groove_top_pore_count": 0,
            }
        )

    pn["throat.groove"] = groove_mask
    pn["throat.land"] = ~groove_mask
    pn["pore.groove"] = groove_pores

    pn["throat.contact_angle_deg"] = float(bg_cfg["contact_angle_deg"])
    if has_grooves:
        pn["throat.contact_angle_deg"][groove_mask] = float(groove_cfg["contact_angle_deg"])

    pn["throat.diameter"] = float(bg_cfg["throat_diameter_m"])
    if has_grooves:
        pn["throat.diameter"][groove_mask] = float(groove_cfg["throat_diameter_m"])

    pn["pore.diameter"] = float(bg_cfg["pore_diameter_m"])
    pn.regenerate_models()
    return pn, masks, density_meta


def make_geometry_bundle(config: dict[str, Any], beta_deg: float) -> dict[str, Any]:
    """Build one groove-angle geometry case for interactive notebook inspection."""

    pn, meta = get_base_network(config)
    pn, masks, density_meta = assign_groove_case(pn, config, meta, beta_deg)
    return {"network": pn, "meta": meta, "masks": masks, "density_meta": density_meta, "beta_deg": float(beta_deg)}


def plot_angle_reference(
    max_beta_deg: float = 90.0,
    tick_step_deg: float = 15.0,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot the axis convention for beta with 15-degree guides."""

    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.set_aspect("equal")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

    ax.arrow(0.0, 0.0, 0.95, 0.0, width=0.004, head_width=0.04, head_length=0.05, color="#2E5AAC")
    ax.arrow(0.0, 0.0, 0.0, 0.95, width=0.004, head_width=0.04, head_length=0.05, color="#C1492E")
    ax.text(0.98, -0.04, "x: along channel", ha="right", va="top", fontsize=11, color="#2E5AAC")
    ax.text(-0.03, 0.98, "y: cross-channel", ha="right", va="top", rotation=90, fontsize=11, color="#C1492E")

    ticks = np.arange(0.0, max_beta_deg + 0.01, tick_step_deg)
    radius = 0.78
    for beta_deg in ticks:
        x_end = radius * math.cos(math.radians(beta_deg))
        y_end = radius * math.sin(math.radians(beta_deg))
        ax.plot([0.0, x_end], [0.0, y_end], linestyle="--", linewidth=1.0, color="#888888")
        ax.text(
            0.86 * math.cos(math.radians(beta_deg)),
            0.86 * math.sin(math.radians(beta_deg)),
            f"{int(beta_deg)} deg",
            fontsize=9,
            ha="center",
            va="center",
        )

    arc_deg = np.linspace(0.0, max_beta_deg, 200)
    arc_r = 0.32
    ax.plot(arc_r * np.cos(np.radians(arc_deg)), arc_r * np.sin(np.radians(arc_deg)), color="#444444")
    ax.text(0.24, 0.12, "beta", fontsize=11, color="#222222")
    ax.set_title("Angle definition used in the benchmark")
    ax.set_xticks([])
    ax.set_yticks([])
    return fig, ax


def plot_case_geometry_schematic(
    config: dict[str, Any],
    beta_deg: float,
    overlay_network: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    """
    Plot a continuous schematic of the reduced geometry.

    This view complements the pore-network preview with a cleaner conceptual
    sketch: rib, included half-channel, repeated groove/land bands, the
    under-rib source band, and the channel-edge outlet as continuous regions.
    """

    bundle = make_geometry_bundle(config, beta_deg)
    pn = bundle["network"]
    meta = bundle["meta"]
    masks = bundle["masks"]
    groove_cfg = config["groove"]
    constraints = get_transport_constraints(config)
    groove_pores = masks["groove_pores"]
    groove_throats = masks["active_throats"]
    inlet_pores = masks["inlet_pores"]
    outlet_pores = masks["outlet_pores"]

    coords = pn["pore.coords"]
    conns = pn["throat.conns"]
    x_um = coords[:, 0] * 1e6
    y_um = coords[:, 1] * 1e6

    channel_length_um = float(meta["channel_length_m"]) * 1e6
    y_split_um = float(meta["y_split_m"]) * 1e6
    total_width_um = float(meta["total_width_m"]) * 1e6
    rib_width_um = float(meta["rib_width_m"]) * 1e6

    groove_width_um = float(groove_cfg["groove_width_m"]) * 1e6
    land_width_um = float(groove_cfg["land_width_m"]) * 1e6
    pitch_um = groove_width_um + land_width_um
    if pitch_um <= 0.0:
        pitch_um = groove_width_um

    inlet_band_um = float(constraints["inlet_band_fraction_of_rib"]) * rib_width_um
    inlet_band_um = min(max(inlet_band_um, 0.0), rib_width_um)
    inlet_y0 = y_split_um + 0.5 * (rib_width_um - inlet_band_um)
    inlet_y1 = inlet_y0 + inlet_band_um

    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.set_aspect("equal")

    # Continuous regions for the included half-channel and under-rib area.
    ax.add_patch(
        plt.Rectangle(
            (0.0, 0.0),
            channel_length_um,
            y_split_um,
            facecolor="#DCEAF6",
            edgecolor="#7AA6D1",
            linewidth=1.2,
            alpha=0.95,
        )
    )
    ax.add_patch(
        plt.Rectangle(
            (0.0, y_split_um),
            channel_length_um,
            rib_width_um,
            facecolor="#EAF3E4",
            edgecolor="#7FA76B",
            linewidth=1.2,
            alpha=0.95,
        )
    )

    # Channel-edge outlet and under-rib source band.
    ax.axhline(y_split_um, color="#111111", linewidth=1.8, linestyle="--")
    ax.axhspan(inlet_y0, inlet_y1, xmin=0.0, xmax=1.0, facecolor="#1B6CA8", alpha=0.12)

    # Draw continuous groove bands clipped to the rib region.
    rib_clip = plt.Rectangle((0.0, y_split_um), channel_length_um, rib_width_um, transform=ax.transData)
    theta = math.radians(beta_deg)
    d_vec = np.array([math.cos(theta), math.sin(theta)], dtype=float)
    n_vec = np.array([-math.sin(theta), math.cos(theta)], dtype=float)
    corners = np.array(
        [
            [0.0, y_split_um],
            [channel_length_um, y_split_um],
            [0.0, total_width_um],
            [channel_length_um, total_width_um],
        ],
        dtype=float,
    )
    offsets = corners @ n_vec
    s_min = float(offsets.min()) - pitch_um
    s_max = float(offsets.max()) + pitch_um
    s_values = np.arange(s_min, s_max + pitch_um, pitch_um)
    center = np.array([0.5 * channel_length_um, y_split_um + 0.5 * rib_width_um], dtype=float)
    line_extent_um = 1.8 * max(channel_length_um, total_width_um)

    for s_val in s_values:
        anchor = center + s_val * n_vec
        p0 = anchor - line_extent_um * d_vec
        p1 = anchor + line_extent_um * d_vec
        line = plt.Line2D(
            [p0[0], p1[0]],
            [p0[1], p1[1]],
            color="#C1492E",
            linewidth=max(5.0, groove_width_um / 2.5),
            alpha=0.45,
            solid_capstyle="butt",
        )
        line.set_clip_path(rib_clip)
        ax.add_line(line)

    if overlay_network:
        # Optional overlay for users who want the active network on top of the
        # continuous conceptual bands. Off by default to keep the schematic easy to read.
        for tid, (i, j) in enumerate(conns):
            if not groove_throats[tid]:
                continue
            ax.plot(
                [x_um[i], x_um[j]],
                [y_um[i], y_um[j]],
                color="#7A1E14",
                linewidth=0.9,
                alpha=0.75,
                zorder=5,
            )

        ax.scatter(
            x_um[groove_pores],
            y_um[groove_pores],
            s=10,
            color="#F3D7CF",
            edgecolor="#7A1E14",
            linewidth=0.3,
            alpha=0.85,
            zorder=6,
        )

    # Groove-direction arrow inside the rib.
    arrow_origin = np.array([0.14 * channel_length_um, y_split_um + 0.16 * rib_width_um], dtype=float)
    arrow_len = 0.14 * min(channel_length_um, rib_width_um)
    arrow_end = arrow_origin + arrow_len * d_vec
    ax.annotate(
        "",
        xy=arrow_end,
        xytext=arrow_origin,
        arrowprops=dict(arrowstyle="->", linewidth=2.2, color="#8A2D1C"),
    )
    ax.text(
        arrow_end[0] + 6.0,
        arrow_end[1] + 6.0,
        "groove direction",
        fontsize=10,
        color="#8A2D1C",
        ha="left",
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, boxstyle="round,pad=0.18"),
    )

    # Minimal labels to tie the schematic back to the physical interpretation.
    ax.text(10.0, 0.5 * y_split_um, "half-channel", fontsize=10, color="#1F4E79", va="center")
    ax.text(10.0, y_split_um + 0.90 * rib_width_um, "rib", fontsize=10, color="#406A2F", va="top")
    ax.text(
        10.0,
        y_split_um + 6.0,
        "channel edge",
        fontsize=10,
        color="#111111",
        va="bottom",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, boxstyle="round,pad=0.15"),
    )
    ax.text(
        0.5 * channel_length_um,
        0.5 * (inlet_y0 + inlet_y1),
        "source band at rib center",
        fontsize=10,
        color="#1B4F72",
        ha="center",
        va="center",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.70, boxstyle="round,pad=0.18"),
    )

    # Small inset to show that beta is measured from the x direction.
    inset = fig.add_axes([0.73, 0.14, 0.18, 0.22])
    inset.set_aspect("equal")
    inset.set_xlim(-0.05, 1.05)
    inset.set_ylim(-0.05, 1.05)
    inset.arrow(0.0, 0.0, 0.85, 0.0, width=0.010, head_width=0.08, head_length=0.08, color="#2E5AAC")
    inset.arrow(0.0, 0.0, 0.0, 0.85, width=0.010, head_width=0.08, head_length=0.08, color="#C1492E")
    inset.plot(
        [0.0, 0.80 * math.cos(theta)],
        [0.0, 0.80 * math.sin(theta)],
        color="#8A2D1C",
        linewidth=2.4,
    )
    arc_deg = np.linspace(0.0, beta_deg, 100)
    arc_r = 0.28
    inset.plot(
        arc_r * np.cos(np.radians(arc_deg)),
        arc_r * np.sin(np.radians(arc_deg)),
        color="#333333",
        linewidth=1.5,
    )
    inset.text(0.90, -0.03, "x", color="#2E5AAC", ha="center", va="top", fontsize=9)
    inset.text(-0.03, 0.90, "y", color="#C1492E", ha="right", va="center", fontsize=9)
    inset.text(0.34, 0.10, "beta", color="#333333", fontsize=9)
    inset.set_title("beta from x", fontsize=9, pad=2)
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_alpha(0.35)

    ax.set_xlim(0.0, channel_length_um)
    ax.set_ylim(0.0, total_width_um)
    ax.set_xlabel("x / um")
    ax.set_ylabel("y / um")
    ax.set_title(f"Simple groove concept sketch at beta = {beta_deg:g} deg")
    return fig, ax


def plot_case_geometry(
    config: dict[str, Any],
    beta_deg: float,
    show_pores: bool = True,
) -> tuple[plt.Figure, np.ndarray]:
    """
    Plot the created reduced geometry for one groove-angle case.

    Panel 1: XY top view with repeated parallel grooves and lands.
    Panel 2: YZ view of the cropped top GDL section, including the top-surface
    lateral transport layer and the outlet boundary cues.
    Panel 3: angle reference with 15-degree guides.
    """

    bundle = make_geometry_bundle(config, beta_deg)
    pn = bundle["network"]
    meta = bundle["meta"]
    masks = bundle["masks"]
    groove_mask = masks["active_throats"]
    groove_pores = masks["groove_pores"]
    inlet_pores = masks["inlet_pores"]
    outlet_pores = masks["outlet_pores"]

    coords = pn["pore.coords"]
    conns = pn["throat.conns"]
    x_um = coords[:, 0] * 1e6
    y_um = coords[:, 1] * 1e6
    z_um = coords[:, 2] * 1e6

    y_split_um = float(meta["y_split_m"]) * 1e6
    total_width_um = float(meta["total_width_m"]) * 1e6
    z_min_um = float(meta.get("z_min_m", 0.0)) * 1e6
    gdl_slice_um = float(meta.get("z_max_m", meta["gdl_slice_thickness_m"])) * 1e6
    z_display_min_um = _z_display_min_um(config, gdl_slice_um=gdl_slice_um)
    ix = np.asarray(meta["Ix"])
    iy = np.asarray(meta["Iy"])
    iz = np.asarray(meta["Iz"])

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8))

    ax0 = axes[0]
    for tid, (i, j) in enumerate(conns):
        xi = [x_um[i], x_um[j]]
        yi = [y_um[i], y_um[j]]
        if groove_mask[tid]:
            dy_seg = abs(y_um[j] - y_um[i])
            dx_seg = abs(x_um[j] - x_um[i])
            if abs(beta_deg - 90.0) < 1e-9 and dy_seg <= dx_seg:
                continue
            if abs(beta_deg) < 1e-9 and dx_seg <= dy_seg:
                continue
            ax0.plot(xi, yi, color="#C1492E", linewidth=2.0, alpha=0.95)
        else:
            ax0.plot(xi, yi, color="#CDD2D8", linewidth=0.8, alpha=0.65)

    if show_pores:
        ax0.scatter(x_um[pn["pore.channel"]], y_um[pn["pore.channel"]], s=8, color="#4C78A8", alpha=0.40, label="Half-channel pores")
        ax0.scatter(x_um[pn["pore.rib"]], y_um[pn["pore.rib"]], s=8, color="#59A14F", alpha=0.40, label="Under-rib pores")
        ax0.scatter(
            x_um[groove_pores],
            y_um[groove_pores],
            s=20,
            marker="s",
            color="#EAA08B",
            alpha=0.70,
            label="Groove transport pores",
        )

    top_channel = pn.pores("top_channel")
    top_rib = pn.pores("top_rib")
    ax0.scatter(x_um[top_channel], y_um[top_channel], s=18, marker="o", facecolor="none", edgecolor="#111111", linewidth=1.0, label="Top-channel outlet")
    ax0.scatter(x_um[top_rib], y_um[top_rib], s=18, marker="s", facecolor="none", edgecolor="#7A4C9F", linewidth=1.0, label="Top-rib wall")
    if inlet_pores.size:
        ax0.scatter(x_um[inlet_pores], y_um[inlet_pores], s=34, marker="D", color="#1B6CA8", label="Under-rib center inlet")
    if outlet_pores.size:
        ax0.scatter(x_um[outlet_pores], y_um[outlet_pores], s=34, marker="o", facecolor="#111111", edgecolor="white", linewidth=0.4, label="Active outlet pores")
    ax0.axhline(y_split_um, color="#222222", linestyle="--", linewidth=1.2)
    ax0.text(5, y_split_um - 15, "included half-channel", fontsize=10, va="top")
    ax0.text(5, y_split_um + 15, "under-rib region", fontsize=10, va="bottom")
    ax0.set_xlabel("x / um")
    ax0.set_ylabel("y / um")
    ax0.set_title(f"XY top view: strict top-layer groove transport at beta = {beta_deg:g} deg")
    ax0.set_xlim(x_um.min() - 10, x_um.max() + 10)
    ax0.set_ylim(y_um.min() - 10, total_width_um + 10)
    ax0.legend(loc="upper right", fontsize=9)

    ax1 = axes[1]
    x_slice = int(meta["Nx"]) // 2
    slice_pores = pn.pores()[ix == x_slice]
    view_map = np.zeros((int(meta["Ny"]), int(meta["Nz"])))
    view_map[iy[slice_pores], iz[slice_pores]] = 1.0
    ax1.imshow(
        view_map.T,
        origin="lower",
        aspect="auto",
        cmap="Greys",
        vmin=0.0,
        vmax=1.0,
        extent=[0.0, total_width_um, z_min_um, gdl_slice_um],
    )
    ax1.axvline(y_split_um, color="#C1492E", linestyle="--", linewidth=1.5)
    ax1.axhline(z_display_min_um, color="#2E5AAC", linestyle="--", linewidth=1.3)
    top_layers = int(config["groove"]["top_surface_layer_count"])
    groove_slice_depth_um = top_layers * float(meta["dz"]) * 1e6
    ax1.axhspan(gdl_slice_um - groove_slice_depth_um, gdl_slice_um, color="#FBE3DD", alpha=0.85)
    ax1.text(8, z_display_min_um + 2.5, "top-surface transport layer", fontsize=9, va="bottom", color="#2E5AAC")
    ax1.text(8, gdl_slice_um - 4, "top groove-influence slice", fontsize=9, va="top", color="#8A2D1C")
    ax1.text(total_width_um - 8, gdl_slice_um - 4, "top-channel outlet / top-rib wall", fontsize=9, va="top", ha="right", color="#333333")
    ax1.set_xlabel("y / um")
    ax1.set_ylabel("z / um")
    ax1.set_title("YZ view: half-channel + rib with top-surface lateral transport layer")
    ax1.set_ylim(max(z_display_min_um, z_min_um), gdl_slice_um)

    ax2 = axes[2]
    ax2.set_aspect("equal")
    ax2.set_xlim(-0.05, 1.05)
    ax2.set_ylim(-0.05, 1.05)
    ax2.arrow(0.0, 0.0, 0.95, 0.0, width=0.004, head_width=0.04, head_length=0.05, color="#2E5AAC")
    ax2.arrow(0.0, 0.0, 0.0, 0.95, width=0.004, head_width=0.04, head_length=0.05, color="#C1492E")
    ax2.text(0.98, -0.04, "x", ha="right", va="top", fontsize=11, color="#2E5AAC")
    ax2.text(-0.03, 0.98, "y", ha="right", va="top", rotation=90, fontsize=11, color="#C1492E")

    ticks = np.arange(0.0, 90.0 + 0.01, 15.0)
    radius = 0.80
    for tick in ticks:
        ax2.plot(
            [0.0, radius * math.cos(math.radians(tick))],
            [0.0, radius * math.sin(math.radians(tick))],
            linestyle="--",
            linewidth=1.0,
            color="#B0B0B0",
        )
        ax2.text(
            0.88 * math.cos(math.radians(tick)),
            0.88 * math.sin(math.radians(tick)),
            f"{int(tick)}",
            fontsize=9,
            ha="center",
            va="center",
        )

    ax2.plot(
        [0.0, 0.9 * math.cos(math.radians(beta_deg))],
        [0.0, 0.9 * math.sin(math.radians(beta_deg))],
        color="#C1492E",
        linewidth=2.8,
    )
    arc_deg = np.linspace(0.0, beta_deg, 120)
    arc_r = 0.26
    ax2.plot(arc_r * np.cos(np.radians(arc_deg)), arc_r * np.sin(np.radians(arc_deg)), color="#333333")
    ax2.text(0.26, 0.08, f"beta = {beta_deg:g} deg", fontsize=11)
    ax2.set_title("Angle reference with 15 deg guide lines")
    ax2.set_xticks([])
    ax2.set_yticks([])

    fig.tight_layout()
    return fig, axes


def make_water_phase(
    pn: op.network.Network,
    config: dict[str, Any],
    active_throats: np.ndarray | None = None,
) -> op.phase.Phase:
    """Create water phase and assign capillary entry pressure."""

    sigma = float(config["fluid"]["surface_tension_N_per_m"])
    constraints = get_transport_constraints(config)
    inactive_entry_pressure = float(constraints["inactive_entry_pressure_pa"])
    water = op.phase.Water(network=pn)
    entry_pressure = (
        -4.0
        * sigma
        * np.cos(np.radians(pn["throat.contact_angle_deg"]))
        / pn["throat.diameter"]
    )
    if active_throats is not None:
        entry_pressure = np.where(active_throats, entry_pressure, inactive_entry_pressure)
    water["throat.entry_pressure"] = entry_pressure
    return water


def get_throat_length_array(pn: op.network.Network) -> np.ndarray:
    """Return a reasonable throat-length array across OpenPNM setups."""

    for key in ("throat.total_length", "throat.length", "throat.spacing"):
        if key in pn.keys():
            return np.asarray(pn[key], dtype=float)

    coords = pn["pore.coords"]
    conns = pn["throat.conns"]
    return np.linalg.norm(coords[conns[:, 1]] - coords[conns[:, 0]], axis=1)


def run_invasion(
    pn: op.network.Network,
    water: op.phase.Phase,
    inlet_pores: np.ndarray,
    outlet_pores: np.ndarray,
) -> op.algorithms.InvasionPercolation:
    """
    Run invasion in a strict under-rib lateral setup:
    - water enters in a top-surface band near the rib center
    - only active top-channel pores are outlets
    - inactive pores/throats are strongly penalized to suppress bypass routes
    """

    if inlet_pores.size == 0:
        raise ValueError("No active inlet pores were generated for this case.")
    if outlet_pores.size == 0:
        raise ValueError("No active outlet pores were generated for this case.")

    ip = op.algorithms.InvasionPercolation(network=pn, phase=water)
    ip.set_inlet_BC(pores=inlet_pores)
    ip.set_outlet_BC(pores=outlet_pores)
    ip.run()
    return ip


def breakthrough_metrics(
    pn: op.network.Network,
    water: op.phase.Phase,
    ip: op.algorithms.InvasionPercolation,
    outlet_pores: np.ndarray,
) -> tuple[float, float, float, float]:
    """Extract breakthrough sequence, pressure, and invaded fractions."""

    outlet_seq = ip["pore.invasion_sequence"][outlet_pores]
    valid_outlet_seq = outlet_seq[outlet_seq >= 0]
    if valid_outlet_seq.size == 0:
        return math.inf, math.inf, 0.0, 0.0

    breakthrough_seq = float(valid_outlet_seq.min())
    pore_mask = ip["pore.invasion_sequence"] >= 0
    throat_mask = ip["throat.invasion_sequence"] >= 0

    pore_breakthrough_mask = (
        (ip["pore.invasion_sequence"] >= 0)
        & (ip["pore.invasion_sequence"] <= breakthrough_seq)
    )
    throat_breakthrough_mask = (
        (ip["throat.invasion_sequence"] >= 0)
        & (ip["throat.invasion_sequence"] <= breakthrough_seq)
    )

    invaded_pressures = water["throat.entry_pressure"][throat_breakthrough_mask]
    breakthrough_pressure = float(invaded_pressures.max()) if invaded_pressures.size else math.inf
    pore_fraction = float(pore_breakthrough_mask.sum() / pore_mask.size)
    throat_fraction = float(throat_breakthrough_mask.sum() / throat_mask.size)
    return breakthrough_seq, breakthrough_pressure, pore_fraction, throat_fraction


def compute_connected_path_length(
    pn: op.network.Network,
    ip: op.algorithms.InvasionPercolation,
    breakthrough_seq: float,
    inlet: np.ndarray,
    outlet: np.ndarray,
) -> float:
    """Estimate shortest connected path length across invaded throats."""

    if not math.isfinite(breakthrough_seq):
        return math.inf

    conns = pn["throat.conns"]
    invaded = (
        (ip["throat.invasion_sequence"] >= 0)
        & (ip["throat.invasion_sequence"] <= breakthrough_seq)
    )
    t_lengths = get_throat_length_array(pn)

    adjacency: dict[int, list[tuple[int, float]]] = {}
    for tid in np.where(invaded)[0]:
        i, j = int(conns[tid, 0]), int(conns[tid, 1])
        length = float(t_lengths[tid])
        adjacency.setdefault(i, []).append((j, length))
        adjacency.setdefault(j, []).append((i, length))

    best = math.inf
    for source in inlet:
        distances = {int(source): 0.0}
        pending = [(0.0, int(source))]
        while pending:
            pending.sort(key=lambda item: item[0])
            dist, node = pending.pop(0)
            if dist > distances[node]:
                continue
            if node in outlet:
                best = min(best, dist)
                break
            for neigh, weight in adjacency.get(node, []):
                new_dist = dist + weight
                if new_dist < distances.get(neigh, math.inf):
                    distances[neigh] = new_dist
                    pending.append((new_dist, neigh))
    return best


def estimate_liquid_flow(
    pn: op.network.Network,
    ip: op.algorithms.InvasionPercolation,
    breakthrough_seq: float,
    config: dict[str, Any],
    inlet_pores: np.ndarray,
    outlet_pores: np.ndarray,
    active_throats: np.ndarray,
) -> float:
    """
    Estimate liquid transport capacity through the invaded connected structure.

    This is the reduced OpenPNM proxy used for angle comparison:
    invaded throats carry flow, non-invaded throats are heavily suppressed,
    and a fixed pressure drop is applied from bottom to top-channel pores.
    """

    if not math.isfinite(breakthrough_seq):
        return 0.0

    mu = float(config["fluid"]["viscosity_Pa_s"])
    dp = float(config["model"]["flow_pressure_drop_Pa"])
    return estimate_liquid_flow_at_sequence(
        pn,
        ip,
        breakthrough_seq,
        config,
        inlet_pores,
        outlet_pores,
        active_throats,
        pressure_drop_pa=dp,
    )


def estimate_liquid_flow_at_sequence(
    pn: op.network.Network,
    ip: op.algorithms.InvasionPercolation,
    invasion_cutoff_seq: float,
    config: dict[str, Any],
    inlet_pores: np.ndarray,
    outlet_pores: np.ndarray,
    active_throats: np.ndarray,
    *,
    pressure_drop_pa: float,
) -> float:
    """Estimate total outlet flow through the invaded structure up to a chosen invasion cutoff."""

    if not math.isfinite(invasion_cutoff_seq):
        return 0.0

    mu = float(config["fluid"]["viscosity_Pa_s"])
    constraints = get_transport_constraints(config)
    invaded = (
        (ip["throat.invasion_sequence"] >= 0)
        & (ip["throat.invasion_sequence"] <= invasion_cutoff_seq)
    )

    d = pn["throat.diameter"].copy()
    length = np.maximum(get_throat_length_array(pn), 1e-12)
    g = (np.pi * d**4) / (128.0 * mu * length)
    positive = g[(g > 0.0) & active_throats]
    scale = float(constraints["inactive_conductance_scale"])
    floor = positive.min() * scale if positive.size else 1e-30
    g_eff = np.where(invaded, g, floor)

    water = op.phase.Water(network=pn)
    water["throat.hydraulic_conductance"] = g_eff

    sf = op.algorithms.StokesFlow(network=pn, phase=water)
    sf.settings["quantity"] = "pore.pressure"
    sf.settings["conductance"] = "throat.hydraulic_conductance"
    sf.set_value_BC(pores=inlet_pores, values=float(pressure_drop_pa), mode="overwrite")
    sf.set_value_BC(pores=outlet_pores, values=0.0, mode="overwrite")
    sf.run()
    return float(abs(sf.rate(pores=outlet_pores).sum()))


def run_post_breakthrough_drainage_extension(
    pn: op.network.Network,
    ip: op.algorithms.InvasionPercolation,
    config: dict[str, Any],
    inlet_pores: np.ndarray,
    outlet_pores: np.ndarray,
    active_throats: np.ndarray,
    *,
    breakthrough_seq: float,
) -> dict[str, Any]:
    """Continue evaluating the invaded structure beyond first breakthrough using a reduced hydraulic proxy."""

    settings = get_post_breakthrough_settings(config)
    disabled = {
        "enabled": False,
        "settings": settings,
        "history_rows": [],
        "summary": {
            "post_breakthrough_enabled": False,
            "sample_count": 0,
            "final_sequence": float("nan"),
            "max_liquid_flow_rate_m3_per_s": float("nan"),
            "cumulative_drained_volume_m3": float("nan"),
            "final_outlet_connected_fraction": float("nan"),
        },
    }
    if not settings["enabled"] or not math.isfinite(breakthrough_seq):
        return disabled

    max_seq = int(np.max(np.asarray(ip["throat.invasion_sequence"], dtype=float)))
    if max_seq < 0:
        return disabled

    start_seq = int(math.ceil(float(breakthrough_seq)))
    stop_seq = min(max_seq, start_seq + max(int(settings["max_additional_invaded_throats"]), 0))
    step = int(settings["sample_every_n_invasion_steps"])
    pressure_drop_pa = float(settings["use_fixed_pressure_drop_pa"])
    dt = float(settings["drainage_time_step_s"])
    max_time_s = float(settings["max_drainage_time_s"])

    sampled_sequences = list(range(start_seq, stop_seq + 1, step))
    if sampled_sequences[-1] != stop_seq:
        sampled_sequences.append(stop_seq)

    cumulative_drained_volume = 0.0
    pseudo_time_s = 0.0
    history_rows: list[dict[str, Any]] = []

    throat_seq = np.asarray(ip["throat.invasion_sequence"], dtype=float)
    pore_seq = np.asarray(ip["pore.invasion_sequence"], dtype=float)
    outlet_total = max(int(np.asarray(outlet_pores, dtype=int).size), 1)

    for seq in sampled_sequences:
        invaded_pore_mask = (pore_seq >= 0.0) & (pore_seq <= float(seq))
        invaded_throat_mask = (throat_seq >= 0.0) & (throat_seq <= float(seq))
        q_seq = estimate_liquid_flow_at_sequence(
            pn,
            ip,
            float(seq),
            config,
            inlet_pores,
            outlet_pores,
            active_throats,
            pressure_drop_pa=pressure_drop_pa,
        )
        connected_path_length = compute_connected_path_length(
            pn,
            ip,
            float(seq),
            inlet_pores,
            outlet_pores,
        )
        outlet_connected_fraction = float(invaded_pore_mask[np.asarray(outlet_pores, dtype=int)].sum() / outlet_total)
        dV = q_seq * dt
        cumulative_drained_volume += dV
        history_rows.append(
            {
                "invasion_sequence_cutoff": int(seq),
                "additional_steps_from_breakthrough": int(seq - start_seq),
                "invaded_pore_fraction": float(invaded_pore_mask.mean()),
                "invaded_throat_fraction": float(invaded_throat_mask.mean()),
                "outlet_connected_pore_fraction": outlet_connected_fraction,
                "connected_path_length_m": float(connected_path_length),
                "liquid_flow_rate_m3_per_s": float(q_seq),
                "relative_flow_capacity_to_first_breakthrough": float("nan"),
                "pseudo_time_s": float(pseudo_time_s),
                "drained_volume_increment_m3": float(dV),
                "cumulative_drained_volume_m3": float(cumulative_drained_volume),
            }
        )
        pseudo_time_s += dt
        if outlet_connected_fraction >= float(settings["stop_when_outlet_connected_fraction_reaches"]):
            break
        if pseudo_time_s > max_time_s + 1e-15:
            break

    if history_rows:
        q_ref = float(history_rows[0]["liquid_flow_rate_m3_per_s"])
        if math.isfinite(q_ref) and q_ref > 0.0:
            for row in history_rows:
                row["relative_flow_capacity_to_first_breakthrough"] = float(
                    row["liquid_flow_rate_m3_per_s"] / q_ref
                )

    max_flow_rate = max(
        (float(row["liquid_flow_rate_m3_per_s"]) for row in history_rows),
        default=float("nan"),
    )
    final_sequence = float(history_rows[-1]["invasion_sequence_cutoff"]) if history_rows else float("nan")
    final_outlet_connected_fraction = (
        float(history_rows[-1]["outlet_connected_pore_fraction"]) if history_rows else float("nan")
    )
    return {
        "enabled": True,
        "settings": settings,
        "history_rows": history_rows,
        "summary": {
            "post_breakthrough_enabled": True,
            "sample_count": int(len(history_rows)),
            "final_sequence": final_sequence,
            "max_liquid_flow_rate_m3_per_s": float(max_flow_rate),
            "cumulative_drained_volume_m3": float(cumulative_drained_volume),
            "final_outlet_connected_fraction": final_outlet_connected_fraction,
        },
    }



def _augment_result_with_geometry(
    result: CaseResult,
    config: dict[str, Any],
    masks: dict[str, np.ndarray],
    density_meta: dict[str, Any],
) -> CaseResult:
    """Populate geometry-mode and symmetric two-channel metadata on a CaseResult."""

    left_outlet = np.asarray(masks.get("left_outlet_pores", np.array([], dtype=int)))
    right_outlet = np.asarray(masks.get("right_outlet_pores", np.array([], dtype=int)))
    return replace(
        result,
        geometry_mode=_groove_geometry_mode(config),
        actual_groove_area_fraction_left=float(
            density_meta.get("actual_groove_area_fraction_left", float("nan"))
        ),
        actual_groove_area_fraction_right=float(
            density_meta.get("actual_groove_area_fraction_right", float("nan"))
        ),
        density_error_left_right_balance=float(
            density_meta.get("density_error_left_right_balance", float("nan"))
        ),
        left_outlet_pore_count=int(left_outlet.size),
        right_outlet_pore_count=int(right_outlet.size),
    )

def run_case_bundle(config: dict[str, Any], beta_deg: float, case_name: str | None = None) -> dict[str, Any]:
    """Run one groove-angle case and return both scalar results and plotting data."""

    pn, meta = build_base_network(config)
    pn, masks, density_meta = assign_groove_case(pn, config, meta, beta_deg)
    resolved_case_name = build_case_name(config, beta_deg, explicit_name=case_name)
    has_grooves = _groove_feature_enabled(config) and _resolved_groove_count(config) != 0
    is_true_baseline = (not has_grooves) and resolved_case_name == baseline_case_name()
    groove_throat_fraction = float(masks["active_throats"].mean()) if has_grooves else 0.0
    groove_count_or_density_value = (
        float(density_meta.get("actual_groove_area_fraction", 0.0))
        if str(density_meta.get("density_definition", "")).lower() == "top_rib_groove_area_fraction"
        else float(_resolved_groove_count(config))
    )
    target_density = density_meta.get("target_groove_area_fraction", float("nan"))
    if math.isfinite(target_density) and (target_density < 0.0 or target_density > 0.8):
        raise ValueError("target_groove_area_fraction must lie between 0 and 0.8.")
    if float(target_density) == 0.0 and (has_grooves or np.any(np.asarray(masks["groove_pores"], dtype=bool))):
        raise ValueError("If target_groove_area_fraction == 0, has_grooves must be false or groove_mask must be empty.")
    if resolved_case_name == "angle0_default_density" and is_true_baseline:
        raise ValueError("angle0_default_density must not be used as the no-groove baseline.")

    if not has_active_path(pn, masks["active_throats"], masks["inlet_pores"], masks["outlet_pores"]):
        occupancy = np.zeros(pn.Np, dtype=float)
        saturation = compute_liquid_water_metrics(
            pn,
            meta,
            masks,
            occupancy,
            beta_deg=beta_deg,
            config=config,
        )
        result = CaseResult(
            case_name=resolved_case_name,
            beta_deg=float(beta_deg),
            groove_count_or_density=groove_count_or_density_value,
            has_grooves=bool(has_grooves),
            groove_throat_fraction=groove_throat_fraction,
            density_definition=str(density_meta.get("density_definition", "groove_count")),
            target_groove_area_fraction=float(density_meta.get("target_groove_area_fraction", float("nan"))),
            actual_groove_area_fraction=float(density_meta.get("actual_groove_area_fraction", 0.0)),
            density_error=float(density_meta.get("density_error", 0.0)),
            density_warning=bool(density_meta.get("density_warning", False)),
            groove_top_pore_count=int(density_meta.get("groove_top_pore_count", 0)),
            total_top_rib_pore_count=int(density_meta.get("total_top_rib_pore_count", 0)),
            groove_width_m=float(config["groove"]["groove_width_m"]),
            selected_groove_pitch_m=float(density_meta.get("selected_groove_pitch_m", float("nan"))),
            selected_land_width_m=float(density_meta.get("selected_land_width_m", float("nan"))),
            breakthrough_sequence=math.inf,
            breakthrough_pressure_pa=math.inf,
            breakthrough_invaded_pore_fraction=0.0,
            breakthrough_invaded_throat_fraction=0.0,
            connected_path_length_m=math.inf,
            liquid_flow_rate_m3_per_s=0.0,
            drainage_time_s=math.inf,
            relative_drainage_time_to_no_groove=math.inf,
            final_saturation=float(saturation["final_saturation"]),
            S_total_GDL=float(saturation["S_total_GDL"]),
            S_under_rib=float(saturation["S_under_rib"]),
            S_under_groove=float(saturation["S_under_groove"]),
            S_under_channel=float(saturation["S_under_channel"]),
            interpretation=(
                "WARNING: conventional no-groove baseline has no active channel-side drainage path"
                if is_true_baseline
                else "No direct active top-layer groove path reaches the channel outlet"
            ),
        )
        result = _augment_result_with_geometry(result, config, masks, density_meta)
        if is_true_baseline:
            print("WARNING: no_groove_baseline has zero saturation; check baseline outlet/invasion setup.")
        return {
            "result": result,
            "network": pn,
            "meta": meta,
            "masks": masks,
            "pore_occupancy": occupancy,
            "saturation": saturation,
            "ip": None,
            "post_breakthrough_drainage": {
                "enabled": False,
                "settings": get_post_breakthrough_settings(config),
                "history_rows": [],
                "summary": {
                    "post_breakthrough_enabled": False,
                    "sample_count": 0,
                    "final_sequence": float("nan"),
                    "max_liquid_flow_rate_m3_per_s": float("nan"),
                    "cumulative_drained_volume_m3": float("nan"),
                    "final_outlet_connected_fraction": float("nan"),
                },
            },
        }

    water = make_water_phase(pn, config, active_throats=masks["active_throats"])
    ip = run_invasion(pn, water, masks["inlet_pores"], masks["outlet_pores"])

    breakthrough_seq, breakthrough_pressure, pore_fraction, throat_fraction = breakthrough_metrics(
        pn, water, ip, masks["outlet_pores"]
    )
    path_length = compute_connected_path_length(
        pn,
        ip,
        breakthrough_seq,
        masks["inlet_pores"],
        masks["outlet_pores"],
    )
    flow_rate = estimate_liquid_flow(
        pn,
        ip,
        breakthrough_seq,
        config,
        masks["inlet_pores"],
        masks["outlet_pores"],
        masks["active_throats"],
    )

    ref_volume = float(config["model"]["reference_volume_m3"])
    if flow_rate > 0.0:
        drainage_time = ref_volume / flow_rate
        interpretation = "Connected bottom-to-top_channel drainage path exists"
    else:
        drainage_time = math.inf
        interpretation = "No effective connected path reaches the top-channel outlet"

    pore_sequence = np.asarray(ip["pore.invasion_sequence"], dtype=float)
    pore_occupancy = (
        (pore_sequence >= 0.0) & (pore_sequence <= breakthrough_seq)
        if math.isfinite(breakthrough_seq)
        else np.zeros(pn.Np, dtype=bool)
    ).astype(float)
    saturation = compute_liquid_water_metrics(
        pn,
        meta,
        masks,
        pore_occupancy,
        beta_deg=beta_deg,
        config=config,
    )
    if is_true_baseline and np.any(np.asarray(saturation["groove_region_mask"], dtype=bool)):
        raise ValueError("no_groove_baseline must not use groove footprint masks.")
    post_breakthrough = run_post_breakthrough_drainage_extension(
        pn,
        ip,
        config,
        masks["inlet_pores"],
        masks["outlet_pores"],
        masks["active_throats"],
        breakthrough_seq=breakthrough_seq,
    )

    result = CaseResult(
        case_name=resolved_case_name,
        beta_deg=float(beta_deg),
        groove_count_or_density=groove_count_or_density_value,
        has_grooves=bool(has_grooves),
        groove_throat_fraction=groove_throat_fraction,
        density_definition=str(density_meta.get("density_definition", "groove_count")),
        target_groove_area_fraction=float(density_meta.get("target_groove_area_fraction", float("nan"))),
        actual_groove_area_fraction=float(density_meta.get("actual_groove_area_fraction", 0.0)),
        density_error=float(density_meta.get("density_error", 0.0)),
        density_warning=bool(density_meta.get("density_warning", False)),
        groove_top_pore_count=int(density_meta.get("groove_top_pore_count", 0)),
        total_top_rib_pore_count=int(density_meta.get("total_top_rib_pore_count", 0)),
        groove_width_m=float(config["groove"]["groove_width_m"]),
        selected_groove_pitch_m=float(density_meta.get("selected_groove_pitch_m", float("nan"))),
        selected_land_width_m=float(density_meta.get("selected_land_width_m", float("nan"))),
        breakthrough_sequence=breakthrough_seq,
        breakthrough_pressure_pa=breakthrough_pressure,
        breakthrough_invaded_pore_fraction=pore_fraction,
        breakthrough_invaded_throat_fraction=throat_fraction,
        connected_path_length_m=path_length,
        liquid_flow_rate_m3_per_s=flow_rate,
        drainage_time_s=drainage_time,
        relative_drainage_time_to_no_groove=math.inf,
        final_saturation=float(saturation["final_saturation"]),
        S_total_GDL=float(saturation["S_total_GDL"]),
        S_under_rib=float(saturation["S_under_rib"]),
        S_under_groove=float(saturation["S_under_groove"]),
        S_under_channel=float(saturation["S_under_channel"]),
        interpretation=interpretation,
        post_breakthrough_enabled=bool(post_breakthrough["summary"]["post_breakthrough_enabled"]),
        post_breakthrough_sample_count=int(post_breakthrough["summary"]["sample_count"]),
        post_breakthrough_final_sequence=float(post_breakthrough["summary"]["final_sequence"]),
        post_breakthrough_max_liquid_flow_rate_m3_per_s=float(
            post_breakthrough["summary"]["max_liquid_flow_rate_m3_per_s"]
        ),
        post_breakthrough_cumulative_drained_volume_m3=float(
            post_breakthrough["summary"]["cumulative_drained_volume_m3"]
        ),
        post_breakthrough_final_outlet_connected_fraction=float(
            post_breakthrough["summary"]["final_outlet_connected_fraction"]
        ),
    )
    result = _augment_result_with_geometry(result, config, masks, density_meta)
    if bool(density_meta.get("density_warning", False)):
        print(f"[groove_density] {resolved_case_name}: density_warning=true")
    if is_true_baseline and all(
        abs(float(value)) <= 1e-15
        for value in (result.S_total_GDL, result.S_under_rib, result.S_under_channel, result.final_saturation)
    ):
        print("WARNING: no_groove_baseline has zero saturation; check baseline outlet/invasion setup.")
    if saturation.get("region_warning"):
        print(f"[liquid_water_saturation] {resolved_case_name}: {saturation['region_warning']}")
    if saturation.get("channel_warning"):
        print(f"[liquid_water_saturation] {resolved_case_name}: {saturation['channel_warning']}")
    return {
        "result": result,
        "network": pn,
        "meta": meta,
        "masks": masks,
        "pore_occupancy": pore_occupancy,
        "saturation": saturation,
        "ip": ip,
        "post_breakthrough_drainage": post_breakthrough,
    }


def run_case(config: dict[str, Any], beta_deg: float) -> CaseResult:
    """Run one groove-angle case."""

    return run_case_bundle(config, beta_deg)["result"]


def _safe_case_slug(case_name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(case_name).strip())
    return slug.strip("._-") or "case"


def export_case_bundle_to_vtk(
    case_bundle: dict[str, Any],
    output_dir: str | Path,
    *,
    fill_nans: float = -1.0,
    fill_infs: float = -1.0,
) -> Path:
    """Export one solved groove case to VTK/VTP for ParaView inspection."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pn = case_bundle["network"]
    masks = case_bundle["masks"]
    result = case_bundle["result"]
    ip = case_bundle.get("ip")
    pore_occupancy = np.asarray(case_bundle.get("pore_occupancy", np.zeros(pn.Np)), dtype=float)

    # Keep the exact OpenPNM-style field names requested for ParaView export.
    if "pore.groove_drainage" not in pn.keys():
        pn["pore.groove_drainage"] = np.zeros(pn.Np, dtype=int)

    pn["pore.case_water_occupancy"] = pore_occupancy
    pn["pore.case_transport_zone"] = np.asarray(masks.get("transport_zone_pores", np.zeros(pn.Np)), dtype=int)
    pn["pore.case_groove"] = np.asarray(masks.get("groove_pores", np.zeros(pn.Np)), dtype=int)
    pn["pore.case_channel"] = np.asarray(pn["pore.channel"], dtype=int)
    pn["pore.case_rib"] = np.asarray(pn["pore.rib"], dtype=int)
    pn["pore.case_top"] = np.asarray(pn["pore.top"], dtype=int)
    inlet_mask = np.zeros(pn.Np, dtype=int)
    inlet_mask[np.asarray(masks.get("inlet_pores", np.array([], dtype=int)), dtype=int)] = 1
    outlet_mask = np.zeros(pn.Np, dtype=int)
    outlet_mask[np.asarray(masks.get("outlet_pores", np.array([], dtype=int)), dtype=int)] = 1
    pn["pore.case_inlet"] = inlet_mask
    pn["pore.case_outlet"] = outlet_mask
    pn["pore.case_has_grooves"] = np.full(pn.Np, int(bool(result.has_grooves)), dtype=int)
    pn["throat.case_active"] = np.asarray(masks.get("active_throats", np.zeros(pn.Nt)), dtype=int)
    pn["throat.case_groove"] = np.asarray(pn["throat.groove"], dtype=int)

    if ip is None:
        pn["pore.invasion_sequence"] = np.full(pn.Np, -1.0, dtype=float)
        pn["throat.invasion_sequence"] = np.full(pn.Nt, -1.0, dtype=float)
        pn["pore.case_invasion_sequence"] = np.full(pn.Np, -1.0, dtype=float)
        pn["throat.case_invasion_sequence"] = np.full(pn.Nt, -1.0, dtype=float)
        pn["throat.case_water_occupancy"] = np.zeros(pn.Nt, dtype=float)
    else:
        pore_seq = np.asarray(ip["pore.invasion_sequence"], dtype=float)
        throat_seq = np.asarray(ip["throat.invasion_sequence"], dtype=float)
        throat_occ = (
            (throat_seq >= 0.0) & (throat_seq <= float(result.breakthrough_sequence))
            if math.isfinite(float(result.breakthrough_sequence))
            else np.zeros(pn.Nt, dtype=bool)
        ).astype(float)
        pn["pore.invasion_sequence"] = pore_seq
        pn["throat.invasion_sequence"] = throat_seq
        pn["pore.case_invasion_sequence"] = pore_seq
        pn["throat.case_invasion_sequence"] = throat_seq
        pn["throat.case_water_occupancy"] = throat_occ

    vtk_root = output_dir / f"{_safe_case_slug(result.case_name)}"
    op.io.project_to_vtk(pn.project, filename=str(vtk_root), fill_nans=fill_nans, fill_infs=fill_infs)
    return vtk_root.with_suffix(".vtp")


def build_true_no_groove_baseline_bundle(config: dict[str, Any], beta_deg: float) -> dict[str, Any]:
    """Run the dedicated conventional flat-rib baseline case."""

    baseline_cfg = deepcopy(config)
    baseline_cfg["groove"]["enabled"] = False
    baseline_cfg["groove"]["groove_count"] = 0
    bundle = run_case_bundle(
        baseline_cfg,
        float(beta_deg),
        case_name=baseline_case_name(),
    )
    bundle["config"] = baseline_cfg
    return bundle


def _normalize_relative_drainage_times(
    results: list[CaseResult],
    reference_drainage_time_s: float,
) -> list[CaseResult]:
    """Normalize drainage time against a provided no-groove reference."""

    normalized_results: list[CaseResult] = []
    for result in results:
        if (
            math.isfinite(result.drainage_time_s)
            and math.isfinite(reference_drainage_time_s)
            and reference_drainage_time_s > 0.0
        ):
            rel_drainage = result.drainage_time_s / reference_drainage_time_s
        else:
            rel_drainage = math.inf
        normalized_results.append(replace(result, relative_drainage_time_to_no_groove=rel_drainage))
    return normalized_results


def run_angle_sweep(
    config: dict[str, Any],
    *,
    reference_drainage_time_s: float,
) -> tuple[list[CaseResult], list[dict[str, Any]]]:
    """Run all configured groove-angle cases and normalize the results."""

    sweep_config = deepcopy(config)
    angle_sweep = sweep_config.get("angle_sweep", {})
    if bool(angle_sweep.get("enabled", False)):
        sweep_config["model"]["groove_angles_deg"] = [float(beta) for beta in angle_sweep.get("angles_deg", [])]
        sweep_config["groove"]["density_definition"] = angle_sweep.get(
            "density_definition",
            sweep_config["groove"].get("density_definition", "top_rib_groove_area_fraction"),
        )
        sweep_config["groove"]["target_groove_area_fraction"] = float(
            angle_sweep.get(
                "fixed_target_groove_area_fraction",
                sweep_config["groove"].get("target_groove_area_fraction", 0.25),
            )
        )
        sweep_config["groove"]["density_tolerance"] = float(
            angle_sweep.get(
                "density_tolerance",
                sweep_config["groove"].get("density_tolerance", 0.02),
            )
        )

    raw_case_bundles = [
        run_case_bundle(sweep_config, beta_deg=float(beta), case_name=build_case_name(sweep_config, float(beta)))
        for beta in _angle_values(sweep_config)
    ]
    raw_results = [bundle["result"] for bundle in raw_case_bundles]
    normalized_results = _normalize_relative_drainage_times(raw_results, reference_drainage_time_s)
    for bundle, normalized in zip(raw_case_bundles, normalized_results):
        bundle["result"] = normalized
        bundle["config"] = config
    return normalized_results, raw_case_bundles


def results_to_rows(results: list[CaseResult]) -> list[dict[str, Any]]:
    """Convert dataclass results to plain dict rows."""

    return [
        {
            "case_name": result.case_name,
            "beta_deg": result.beta_deg,
            "groove_count_or_density": result.groove_count_or_density,
            "has_grooves": result.has_grooves,
            "groove_throat_fraction": result.groove_throat_fraction,
            "density_definition": result.density_definition,
            "target_groove_area_fraction": result.target_groove_area_fraction,
            "actual_groove_area_fraction": result.actual_groove_area_fraction,
            "density_error": result.density_error,
            "density_warning": result.density_warning,
            "groove_top_pore_count": result.groove_top_pore_count,
            "total_top_rib_pore_count": result.total_top_rib_pore_count,
            "groove_width_m": result.groove_width_m,
            "selected_groove_pitch_m": result.selected_groove_pitch_m,
            "selected_land_width_m": result.selected_land_width_m,
            "breakthrough_sequence": result.breakthrough_sequence,
            "breakthrough_pressure_pa": result.breakthrough_pressure_pa,
            "breakthrough_invaded_pore_fraction": result.breakthrough_invaded_pore_fraction,
            "breakthrough_invaded_throat_fraction": result.breakthrough_invaded_throat_fraction,
            "connected_path_length_m": result.connected_path_length_m,
            "liquid_flow_rate_m3_per_s": result.liquid_flow_rate_m3_per_s,
            "drainage_time_s": result.drainage_time_s,
            "relative_drainage_time_to_no_groove": result.relative_drainage_time_to_no_groove,
            "final_saturation": result.final_saturation,
            "S_total_GDL": result.S_total_GDL,
            "S_under_rib": result.S_under_rib,
            "S_under_groove": result.S_under_groove,
            "S_under_channel": result.S_under_channel,
            "interpretation": result.interpretation,
            "geometry_mode": result.geometry_mode,
            "actual_groove_area_fraction_left": result.actual_groove_area_fraction_left,
            "actual_groove_area_fraction_right": result.actual_groove_area_fraction_right,
            "density_error_left_right_balance": result.density_error_left_right_balance,
            "left_outlet_pore_count": result.left_outlet_pore_count,
            "right_outlet_pore_count": result.right_outlet_pore_count,
            "liquid_flow_rate_left_m3_per_s": result.liquid_flow_rate_left_m3_per_s,
            "liquid_flow_rate_right_m3_per_s": result.liquid_flow_rate_right_m3_per_s,
            "flow_split_left": result.flow_split_left,
            "flow_split_right": result.flow_split_right,
            "post_breakthrough_enabled": result.post_breakthrough_enabled,
            "post_breakthrough_sample_count": result.post_breakthrough_sample_count,
            "post_breakthrough_final_sequence": result.post_breakthrough_final_sequence,
            "post_breakthrough_max_liquid_flow_rate_m3_per_s": result.post_breakthrough_max_liquid_flow_rate_m3_per_s,
            "post_breakthrough_cumulative_drained_volume_m3": result.post_breakthrough_cumulative_drained_volume_m3,
            "post_breakthrough_final_outlet_connected_fraction": result.post_breakthrough_final_outlet_connected_fraction,
        }
        for result in results
    ]


def comparison_rows(results: list[CaseResult], *, fixed_angle_deg: float | None = None) -> list[dict[str, Any]]:
    """Build a compact comparison-table schema for the groove study."""

    rows: list[dict[str, Any]] = []
    for result in results:
        row: dict[str, Any] = {
            "case_name": result.case_name,
            "groove_angle_deg": None if fixed_angle_deg is not None and not result.has_grooves else result.beta_deg,
            "fixed_angle_deg": fixed_angle_deg,
            "groove_count_or_density": result.groove_count_or_density,
            "has_grooves": result.has_grooves,
            "geometry_mode": result.geometry_mode,
            "actual_groove_area_fraction_left": result.actual_groove_area_fraction_left,
            "actual_groove_area_fraction_right": result.actual_groove_area_fraction_right,
            "S_GDL": result.S_total_GDL,
            "S_under_rib": result.S_under_rib,
            "S_groove": result.S_under_groove,
            "breakthrough_sequence": result.breakthrough_sequence,
            "connected_path_length_m": result.connected_path_length_m,
            "liquid_flow_rate_m3_per_s": result.liquid_flow_rate_m3_per_s,
            "drainage_time_s": result.drainage_time_s,
            "relative_drainage_time_to_no_groove": result.relative_drainage_time_to_no_groove,
            "notes": result.interpretation,
        }
        rows.append(row)
    return rows


def write_results_csv(results: list[CaseResult], path: str | Path) -> Path:
    """Write case results to CSV."""

    path = Path(path)
    rows = results_to_rows(results)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_results_json(results: list[CaseResult], path: str | Path) -> Path:
    path = Path(path)
    rows = results_to_rows(results)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return path


def flatten_results_by_angle(results_by_angle: dict[float, list[CaseResult]]) -> list[CaseResult]:
    """Flatten angle-keyed groove-density sweep results into one ordered list."""

    flat: list[CaseResult] = []
    for angle in sorted(results_by_angle):
        flat.extend(results_by_angle[angle])
    return flat


def write_comparison_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write the compact groove-study comparison table to CSV."""

    path = Path(path)
    if not rows:
        raise ValueError("comparison table rows must not be empty")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_comparison_json(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write the compact groove-study comparison table to JSON."""

    path = Path(path)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return path


def write_post_breakthrough_histories(case_bundles: list[dict[str, Any]], output_dir: str | Path) -> list[Path]:
    """Persist optional post-breakthrough histories for each solved case."""

    output_dir = Path(output_dir) / "post_breakthrough"
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for bundle in case_bundles:
        post = bundle.get("post_breakthrough_drainage", {})
        if not post or not post.get("enabled") or not post.get("history_rows"):
            continue
        slug = _safe_case_slug(bundle["result"].case_name)
        case_dir = output_dir / slug
        case_dir.mkdir(parents=True, exist_ok=True)
        csv_path = case_dir / "history.csv"
        json_path = case_dir / "history.json"
        summary_path = case_dir / "summary.json"
        rows = list(post["history_rows"])
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        payload = {
            "case_name": str(bundle["result"].case_name),
            "summary": post.get("summary", {}),
            "settings": post.get("settings", {}),
            "rows": rows,
            "history_csv": str(csv_path),
        }
        json_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )
        summary_path.write_text(
            json.dumps(
                {
                    "case_name": str(bundle["result"].case_name),
                    "summary": post.get("summary", {}),
                    "settings": post.get("settings", {}),
                    "history_csv": str(csv_path),
                    "history_json": str(json_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        saved_paths.extend([csv_path, json_path, summary_path])
    return saved_paths


def plot_post_breakthrough_flow_capacity(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> Path | None:
    """Plot post-breakthrough flow-capacity evolution when the optional extension is enabled."""

    bundles_with_history = [
        bundle for bundle in case_bundles
        if bundle.get("post_breakthrough_drainage", {}).get("enabled")
        and bundle.get("post_breakthrough_drainage", {}).get("history_rows")
    ]
    if not bundles_with_history:
        return None

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for bundle in bundles_with_history:
        rows = bundle["post_breakthrough_drainage"]["history_rows"]
        x = [row["invasion_sequence_cutoff"] for row in rows]
        y = [row["liquid_flow_rate_m3_per_s"] for row in rows]
        ax.plot(x, y, "o-", linewidth=1.6, markersize=4, label=bundle["result"].case_name)
    ax.set_xlabel("Invasion sequence cutoff [-]")
    ax.set_ylabel("Liquid flow rate [m3/s]")
    ax.set_title("Post-breakthrough flow capacity vs invasion sequence")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=True, fontsize=8)
    plot_dir = Path(output_dir) / "post_breakthrough"
    plot_dir.mkdir(parents=True, exist_ok=True)
    path = plot_dir / "post_breakthrough_flow_capacity_vs_invasion_sequence.png"
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _result_flow_capacity_for_comparison(result: CaseResult) -> float:
    if result.post_breakthrough_enabled and math.isfinite(result.post_breakthrough_max_liquid_flow_rate_m3_per_s):
        return float(result.post_breakthrough_max_liquid_flow_rate_m3_per_s)
    return float(result.liquid_flow_rate_m3_per_s)


def plot_relative_drainage_capability_vs_angle(
    results: list[CaseResult],
    output_dir: str | Path,
    dpi: int = 180,
) -> tuple[Path, Path, Path]:
    """Plot grooved-only liquid flow rate vs groove angle, grouped by phi_g."""

    grooved_results = [result for result in results if result.has_grooves]
    if not grooved_results:
        raise ValueError("No grooved cases available for relative drainage capability plotting.")

    phi_groups: dict[float, list[CaseResult]] = {}
    for result in grooved_results:
        phi = result.target_groove_area_fraction
        if not math.isfinite(phi):
            phi = result.actual_groove_area_fraction
        phi_groups.setdefault(float(phi), []).append(result)

    rows: list[dict[str, Any]] = []
    for phi, group in sorted(phi_groups.items()):
        for result in group:
            q_case = _result_flow_capacity_for_comparison(result)
            blocked = (not math.isfinite(q_case)) or q_case <= 0.0
            rows.append(
                {
                    "case_name": result.case_name,
                    "groove_angle_deg": float(result.beta_deg),
                    "target_groove_area_fraction": float(result.target_groove_area_fraction),
                    "liquid_flow_rate_m3_per_s": float(q_case),
                    "blocked": bool(blocked),
                    "phi_group": float(phi),
                }
            )

    if not rows:
        raise ValueError("No valid rows available for relative drainage capability plotting.")

    output_dir = Path(output_dir)
    csv_path = output_dir / "relative_drainage_capability_vs_angle.csv"
    json_path = output_dir / "relative_drainage_capability_vs_angle.json"
    png_path = output_dir / "relative_drainage_capability_vs_angle.png"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    blocked_label_added = False
    for phi in sorted({row["phi_group"] for row in rows}):
        phi_rows = sorted([row for row in rows if row["phi_group"] == phi], key=lambda row: row["groove_angle_deg"])
        line_x = [row["groove_angle_deg"] for row in phi_rows if not row["blocked"]]
        line_y = [row["liquid_flow_rate_m3_per_s"] for row in phi_rows if not row["blocked"]]
        if line_x:
            ax.plot(line_x, line_y, "o-", linewidth=1.8, markersize=5, label=f"phi_g = {phi:.2f}")
        for row in phi_rows:
            if row["blocked"]:
                ax.scatter(row["groove_angle_deg"], 0.0, marker="x", s=64, color="#B03A2E", label="blocked" if not blocked_label_added else None)
                blocked_label_added = True
    ax.set_title("Liquid flow rate vs groove angle")
    ax.set_xlabel("Groove angle [deg]")
    ax.set_ylabel("Liquid flow rate [m3/s]")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)
    return png_path, csv_path, json_path


def plot_under_rib_holdup_proxy(
    results: list[CaseResult],
    output_dir: str | Path,
    dpi: int = 180,
    max_holdup: float = 6.0,
) -> Path:
    """
    Plot an approximate relative under-rib holdup profile using the OpenPNM proxy.

    This mirrors the screening-model-style holdup plot, but scales the profile
    with the OpenPNM drainage-time ratio instead of the purely geometric
    relation. Faster drainage therefore maps to lower relative holdup.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    x = np.linspace(0.0, 1.0, 300)
    base_profile = 2.0 * x - x**2
    colors = plt.get_cmap("viridis")

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    for index, result in enumerate(results):
        color = colors(index / max(len(results) - 1, 1))
        if math.isfinite(result.relative_drainage_time_to_no_groove):
            profile = np.clip(base_profile * result.relative_drainage_time_to_no_groove, 0.0, max_holdup)
            label = f"{result.beta_deg:g} deg"
            line_style = "-"
        else:
            profile = np.full_like(x, max_holdup)
            label = f"{result.beta_deg:g} deg: blocked/no direct path"
            line_style = "--"

        ax.plot(x, profile, linestyle=line_style, color=color, label=label)

    ax.set_xlabel("Normalized position across rib, x/L (0 = channel edge, 1 = rib center)")
    ax.set_ylabel("Relative under-rib water holdup, S/S_90")
    ax.set_title("Approximate under-rib water holdup from OpenPNM proxy")
    ax.set_ylim(0.0, max_holdup * 1.05)
    ax.legend(title="Groove angle")
    fig.tight_layout()

    path = output_dir / "openpnm_under_rib_relative_water_holdup.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def create_time_evolution_gif(
    config: dict[str, Any],
    output_dir: str | Path,
    dpi: int = 140,
) -> Path:
    """
    Create a representative time-dependent water-evolution GIF across angle cases.

    Each panel shows top-surface groove transport pores and the invaded pore set
    growing from the under-rib center inlet toward the top-channel outlet.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gif_dir = output_dir / "gif"
    gif_dir.mkdir(parents=True, exist_ok=True)

    beta_values = _angle_values(config)
    constraints = get_transport_constraints(config)
    n_frames = int(constraints["gif_n_frames"])
    case_data: list[dict[str, Any]] = []

    for beta_deg in beta_values:
        pn, meta = build_base_network(config)
        pn, masks, _ = assign_groove_case(pn, config, meta, beta_deg)
        if has_active_path(pn, masks["active_throats"], masks["inlet_pores"], masks["outlet_pores"]):
            water = make_water_phase(pn, config, active_throats=masks["active_throats"])
            ip = run_invasion(pn, water, masks["inlet_pores"], masks["outlet_pores"])
            seq = np.asarray(ip["pore.invasion_sequence"], dtype=float)
            valid_seq = seq[seq >= 0]
            max_seq = float(valid_seq.max()) if valid_seq.size else 1.0
            blocked = False
        else:
            seq = np.full(pn.Np, -1.0, dtype=float)
            max_seq = 1.0
            blocked = True
        case_data.append(
            {
                "beta_deg": beta_deg,
                "pn": pn,
                "meta": meta,
                "masks": masks,
                "sequence": seq,
                "max_seq": max_seq,
                "blocked": blocked,
            }
        )

    n_cases = len(case_data)
    n_cols = min(3, n_cases)
    n_rows = int(math.ceil(n_cases / n_cols))
    frames: list[Image.Image] = []

    for frame_index in range(n_frames):
        seq_fraction = frame_index / max(n_frames - 1, 1)
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(5.0 * n_cols, 3.8 * n_rows),
            squeeze=False,
        )

        for ax in axes.flat[n_cases:]:
            ax.axis("off")

        for case_index, case in enumerate(case_data):
            ax = axes.flat[case_index]
            pn = case["pn"]
            meta = case["meta"]
            masks = case["masks"]
            coords = pn["pore.coords"]
            x_um = coords[:, 0] * 1e6
            y_um = coords[:, 1] * 1e6
            y_split_um = float(meta["y_split_m"]) * 1e6

            current_threshold = seq_fraction * case["max_seq"]
            invaded = (case["sequence"] >= 0) & (case["sequence"] <= current_threshold)
            active = masks["groove_pores"]

            ax.scatter(x_um[pn["pore.channel"]], y_um[pn["pore.channel"]], s=8, color="#C7D6EA", alpha=0.55)
            ax.scatter(x_um[pn["pore.rib"]], y_um[pn["pore.rib"]], s=8, color="#D8E6D0", alpha=0.55)
            ax.scatter(x_um[active], y_um[active], s=22, marker="s", color="#F0B7A5", alpha=0.75)
            ax.scatter(x_um[invaded & active], y_um[invaded & active], s=26, marker="s", color="#2E5AAC", alpha=0.95)

            if masks["inlet_pores"].size:
                ax.scatter(
                    x_um[masks["inlet_pores"]],
                    y_um[masks["inlet_pores"]],
                    s=34,
                    marker="D",
                    color="#1B6CA8",
                )
            if masks["outlet_pores"].size:
                ax.scatter(
                    x_um[masks["outlet_pores"]],
                    y_um[masks["outlet_pores"]],
                    s=34,
                    marker="o",
                    color="#111111",
                )

            ax.axhline(y_split_um, color="#555555", linestyle="--", linewidth=1.0)
            title = f"beta = {case['beta_deg']:g} deg"
            if case["blocked"]:
                title += " (blocked)"
            ax.set_title(title)
            ax.set_xlabel("x / um")
            ax.set_ylabel("y / um")
            ax.set_xlim(x_um.min() - 10, x_um.max() + 10)
            ax.set_ylim(y_um.min() - 10, y_um.max() + 10)

        fig.suptitle(
            f"Representative invaded-water evolution in the top lateral transport layer (frame {frame_index + 1}/{n_frames})",
            fontsize=13,
            fontweight="bold",
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))

        buffer = BytesIO()
        fig.savefig(buffer, format="png", dpi=dpi)
        plt.close(fig)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("P"))

    gif_path = gif_dir / "openpnm_time_evolution.gif"
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=220,
        loop=0,
    )
    return gif_path


def plot_water_saturation_xy(case_bundle: dict[str, Any], output_dir: str | Path, dpi: int = 180) -> Path:
    result: CaseResult = case_bundle["result"]
    meta = case_bundle["meta"]
    saturation = case_bundle["saturation"]
    xy_map = np.asarray(saturation["water_saturation_xy"], dtype=float).T
    x_coords = np.asarray(saturation["x_coords_um"], dtype=float)
    y_coords = np.asarray(saturation["y_coords_um"], dtype=float)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    extent = [
        float(x_coords.min()),
        float(x_coords.max() + float(meta["dx"]) * 1e6),
        float(y_coords.min()),
        float(y_coords.max() + float(meta["dy"]) * 1e6),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    im = ax.imshow(xy_map, origin="lower", aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0, extent=extent)
    y_split_um = float(meta["y_split_m"]) * 1e6
    ax.axhline(y_split_um, color="#222222", linestyle="--", linewidth=1.2)
    groove_cfg = case_bundle.get("config", {}).get("groove", {})
    if result.has_grooves:
        groove_mask_top = _groove_region_mask(case_bundle["network"], case_bundle["config"], meta, result.beta_deg, top_only=True)
        coords = case_bundle["network"]["pore.coords"]
        if np.any(groove_mask_top):
            ax.scatter(
                coords[groove_mask_top, 0] * 1e6,
                coords[groove_mask_top, 1] * 1e6,
                s=10,
                color="#E76F51",
                alpha=0.45,
                label="Groove footprint",
            )
    ax.set_xlabel("x / um")
    ax.set_ylabel("y / um")
    ax.set_title(f"Liquid-water saturation in GDL (XY) - {result.case_name}")
    ax.legend(loc="upper right") if result.has_grooves else None
    fig.colorbar(im, ax=ax, label="Liquid-water saturation / water-filled pore fraction")
    fig.tight_layout()
    path = output_dir / f"water_saturation_xy_{result.case_name}.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_water_saturation_z_profile_comparison(
    case_bundles: list[dict[str, Any]],
    output_dir: str | Path,
    dpi: int = 180,
    filename: str = "water_saturation_z_profile_comparison.png",
    title: str = "Through-plane GDL liquid-water saturation profile",
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for bundle in case_bundles:
        result: CaseResult = bundle["result"]
        saturation = bundle["saturation"]
        ax.plot(
            saturation["z_coords_um"],
            saturation["water_saturation_z_profile"],
            marker="o",
            linewidth=2.0,
            label=result.case_name,
        )
    ax.set_xlabel("z [um]")
    ax.set_ylabel("Average liquid-water saturation [-]")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_water_saturation_summary(
    case_bundles: list[dict[str, Any]],
    output_dir: str | Path,
    dpi: int = 180,
    filename: str = "water_saturation_summary_vs_groove_density.png",
    title: str = "GDL liquid-water saturation summary vs groove density / case",
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels = [bundle["result"].case_name for bundle in case_bundles]
    x = np.arange(len(labels), dtype=float)
    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    ax.plot(x, [bundle["result"].S_total_GDL for bundle in case_bundles], "o-", label="S_total_GDL")
    ax.plot(x, [bundle["result"].S_under_rib for bundle in case_bundles], "s-", label="S_under_rib")
    ax.plot(x, [bundle["result"].S_under_channel for bundle in case_bundles], "^-", label="S_under_channel")
    groove_values = np.array([bundle["result"].S_under_groove for bundle in case_bundles], dtype=float)
    if np.any(np.isfinite(groove_values)):
        ax.plot(x, groove_values, "d-", label="S_under_groove")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("Liquid-water saturation")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def run_groove_density_sweep(config: dict[str, Any]) -> tuple[list[CaseResult], list[dict[str, Any]]]:
    sweep_cfg = config.get("groove_density_sweep", {})
    fixed_angle_deg = float(sweep_cfg["fixed_angle_deg"])
    results: list[CaseResult] = []
    case_bundles: list[dict[str, Any]] = []
    reference_geometry: dict[str, float] | None = None

    for case in groove_density_cases(config):
        case_config = deepcopy(config)
        case_config["groove_density_sweep"] = dict(sweep_cfg)
        case_config["groove_density_sweep"]["enabled"] = False
        case_config["model"]["groove_angles_deg"] = [fixed_angle_deg]
        if "target_groove_area_fraction" in case or sweep_cfg.get("density_definition") == "top_rib_groove_area_fraction":
            target_density = float(case.get("target_groove_area_fraction", case_config["groove"].get("target_groove_area_fraction", 0.0)))
            case_config["groove"]["density_definition"] = sweep_cfg.get("density_definition", "top_rib_groove_area_fraction")
            case_config["groove"]["target_groove_area_fraction"] = target_density
            case_config["groove"]["density_tolerance"] = float(
                sweep_cfg.get("density_tolerance", case_config["groove"].get("density_tolerance", 0.02))
            )
            if target_density == 0.0:
                case_config["groove"]["enabled"] = False
                case_config["groove"]["groove_count"] = 0
                bundle = build_true_no_groove_baseline_bundle(case_config, fixed_angle_deg)
            else:
                case_config["groove"]["enabled"] = bool(case.get("enabled", True))
                case_name = str(case.get("name", build_case_name(case_config, fixed_angle_deg)))
                bundle = run_case_bundle(case_config, fixed_angle_deg, case_name=case_name)
                bundle["config"] = case_config
            bundle["config"]["groove_density_case_name"] = str(case.get("name", "density_case"))
            groove_count = int(round(target_density * 1000.0))
        else:
            groove_count = int(case.get("groove_count", case_config.get("groove", {}).get("groove_count", -1)))
            case_config["groove"]["groove_count"] = groove_count
            if groove_count == 0:
                bundle = build_true_no_groove_baseline_bundle(case_config, fixed_angle_deg)
            else:
                case_config["groove"]["enabled"] = bool(case.get("enabled", True))
                if "groove_pitch_m" in case:
                    case_config["groove"]["groove_pitch_m"] = float(case["groove_pitch_m"])
                case_name = canonical_density_case_name(fixed_angle_deg, groove_count)
                bundle = run_case_bundle(case_config, fixed_angle_deg, case_name=case_name)
                bundle["config"] = case_config
            bundle["config"]["groove_density_case_name"] = str(case.get("name", "density_case"))
        if groove_count == 0 and not bundle["result"].has_grooves:
            bundle = build_true_no_groove_baseline_bundle(case_config, fixed_angle_deg)
        result = bundle["result"]
        geometry_signature = {
            "channel_length_m": bundle["meta"]["channel_length_m"],
            "included_channel_width_m": bundle["meta"]["included_channel_width_m"],
            "rib_width_m": bundle["meta"]["rib_width_m"],
            "gdl_slice_thickness_m": bundle["meta"]["gdl_slice_thickness_m"],
            "dx": bundle["meta"]["dx"],
            "dy": bundle["meta"]["dy"],
            "dz": bundle["meta"]["dz"],
        }
        if reference_geometry is None:
            reference_geometry = geometry_signature
        elif geometry_signature != reference_geometry:
            print("[groove_density_sweep] warning: outer domain dimensions changed across cases")
        if float(result.target_groove_area_fraction) == 0.0 and result.groove_throat_fraction != 0.0:
            print("[groove_density_sweep] warning: no-groove case still has nonzero groove throat fraction")
        results.append(result)
        case_bundles.append(bundle)
    return results, case_bundles


def run_groove_density_sweep_all_angles(
    config: dict[str, Any],
) -> tuple[dict[float, list[CaseResult]], dict[float, list[dict[str, Any]]]]:
    """Run groove-density sweeps for all configured angles and keep both normalized results and bundles."""

    results_by_angle: dict[float, list[CaseResult]] = {}
    bundles_by_angle: dict[float, list[dict[str, Any]]] = {}
    angles = [float(beta) for beta in config.get("model", {}).get("groove_angles_deg", [])]
    for angle in angles:
        per_angle_bundles: list[dict[str, Any]] = []
        per_angle_results: list[CaseResult] = []
        for case in groove_density_cases(config):
            case_config = deepcopy(config)
            case_config["groove_density_sweep"] = dict(config.get("groove_density_sweep", {}))
            case_config["groove_density_sweep"]["enabled"] = False
            case_config["model"]["groove_angles_deg"] = [angle]
            if "target_groove_area_fraction" in case or case_config["groove_density_sweep"].get("density_definition") == "top_rib_groove_area_fraction":
                target_density = float(case.get("target_groove_area_fraction", case_config["groove"].get("target_groove_area_fraction", 0.0)))
                case_config["groove"]["density_definition"] = case_config["groove_density_sweep"].get(
                    "density_definition",
                    "top_rib_groove_area_fraction",
                )
                case_config["groove"]["target_groove_area_fraction"] = target_density
                case_config["groove"]["density_tolerance"] = float(
                    case_config["groove_density_sweep"].get("density_tolerance", case_config["groove"].get("density_tolerance", 0.02))
                )
                if target_density == 0.0:
                    case_config["groove"]["enabled"] = False
                    case_config["groove"]["groove_count"] = 0
                    bundle = build_true_no_groove_baseline_bundle(case_config, angle)
                else:
                    case_config["groove"]["enabled"] = bool(case.get("enabled", True))
                    case_name = str(case.get("name", build_case_name(case_config, angle)))
                    bundle = run_case_bundle(case_config, angle, case_name=case_name)
                    bundle["config"] = case_config
            else:
                groove_count = int(case.get("groove_count", case_config.get("groove", {}).get("groove_count", -1)))
                case_config["groove"]["groove_count"] = groove_count
                if groove_count == 0:
                    bundle = build_true_no_groove_baseline_bundle(case_config, angle)
                else:
                    case_config["groove"]["enabled"] = bool(case.get("enabled", True))
                    if "groove_pitch_m" in case:
                        case_config["groove"]["groove_pitch_m"] = float(case["groove_pitch_m"])
                    case_name = canonical_density_case_name(angle, groove_count)
                    bundle = run_case_bundle(case_config, angle, case_name=case_name)
                    bundle["config"] = case_config
            bundle["config"]["groove_density_case_name"] = str(case.get("name", "density_case"))
            per_angle_bundles.append(bundle)
            per_angle_results.append(bundle["result"])
        baseline_result = next((result for result in per_angle_results if not result.has_grooves), None)
        if baseline_result is None:
            continue
        normalized_results = _normalize_relative_drainage_times(per_angle_results, baseline_result.drainage_time_s)
        for bundle, normalized in zip(per_angle_bundles, normalized_results):
            bundle["result"] = normalized
        results_by_angle[angle] = normalized_results
        bundles_by_angle[angle] = per_angle_bundles
    return results_by_angle, bundles_by_angle


def plot_final_xy_saturation_by_angle_at_matched_phi_g(
    density_bundle_grid: dict[float, list[dict[str, Any]]],
    output_dir: str | Path,
    dpi: int = 180,
) -> Path:
    """Show matched groove-area-fraction cases by row and angle by column."""

    if not density_bundle_grid:
        raise ValueError("Matched-phi_g XY comparison requires density sweep bundle data.")

    angles = sorted(density_bundle_grid)
    reference_angle = 90.0 if 90.0 in density_bundle_grid else angles[-1]
    reference_bundles = [
        bundle for bundle in density_bundle_grid[reference_angle] if bundle["result"].has_grooves
    ]
    if not reference_bundles:
        raise ValueError("Matched-phi_g XY comparison requires grooved density cases.")

    row_specs: list[tuple[str, float]] = [
        (
            str(bundle.get("config", {}).get("groove_density_case_name", bundle["result"].case_name)),
            float(bundle["result"].actual_groove_area_fraction),
        )
        for bundle in sorted(reference_bundles, key=lambda item: item["result"].actual_groove_area_fraction)
    ]
    case_name_by_angle: dict[float, dict[str, dict[str, Any]]] = {
        angle: {
            str(bundle.get("config", {}).get("groove_density_case_name", bundle["result"].case_name)): bundle
            for bundle in bundles
            if bundle["result"].has_grooves
        }
        for angle, bundles in density_bundle_grid.items()
    }

    vmax = 0.0
    for bundles in density_bundle_grid.values():
        for bundle in bundles:
            if bundle["result"].has_grooves:
                vmax = max(vmax, float(np.nanmax(bundle["saturation"]["water_saturation_xy"])))
    vmax = max(vmax, 1e-12)

    n_rows = len(row_specs)
    n_cols = len(angles)
    fig = plt.figure(
        figsize=(3.4 * n_cols + 0.8, 2.9 * n_rows + 0.5),
        constrained_layout=True,
    )
    gs = fig.add_gridspec(n_rows, n_cols + 1, width_ratios=[*[1.0] * n_cols, 0.045])
    axes = np.empty((n_rows, n_cols), dtype=object)
    for ridx in range(n_rows):
        for cidx in range(n_cols):
            axes[ridx, cidx] = fig.add_subplot(gs[ridx, cidx])
    cax = fig.add_subplot(gs[:, n_cols])
    last_im = None

    for ridx, (case_name, phi_g) in enumerate(row_specs):
        for cidx, angle in enumerate(angles):
            ax = axes[ridx, cidx]
            bundle = case_name_by_angle.get(angle, {}).get(case_name)
            if bundle is None:
                ax.axis("off")
                continue
            meta = bundle["meta"]
            sat = bundle["saturation"]
            xy_map = np.asarray(sat["water_saturation_xy"], dtype=float).T
            extent = [
                0.0,
                float(meta["Nx"]) * float(meta["dx"]) * 1e6,
                0.0,
                float(meta["Ny"]) * float(meta["dy"]) * 1e6,
            ]
            last_im = ax.imshow(
                xy_map,
                origin="lower",
                aspect="auto",
                cmap="Blues",
                vmin=0.0,
                vmax=vmax,
                extent=extent,
            )
            ax.axhline(float(meta["y_split_m"]) * 1e6, color="#222222", linestyle="--", linewidth=0.9)
            groove_mask_top = _groove_region_mask(
                bundle["network"], bundle["config"], meta, bundle["result"].beta_deg, top_only=True
            )
            coords = bundle["network"]["pore.coords"]
            if np.any(groove_mask_top):
                ax.scatter(
                    coords[groove_mask_top, 0] * 1e6,
                    coords[groove_mask_top, 1] * 1e6,
                    s=5,
                    color="#E76F51",
                    alpha=0.25,
                )
            if ridx == 0:
                ax.set_title(f"{int(angle)} deg", fontsize=11)
            if cidx == 0:
                ax.set_ylabel(f"{case_name}\nphi_g ~= {phi_g:.2f}\ny [um]")
            else:
                ax.set_ylabel("")
            if ridx == n_rows - 1:
                ax.set_xlabel("x [um]")
            else:
                ax.set_xlabel("")

    fig.suptitle("XY liquid-water saturation maps at matched groove area fraction", fontsize=14)
    fig.colorbar(last_im, cax=cax, label="Liquid-water saturation [-]")
    path = Path(output_dir) / "figure_2f_xy_saturation_by_angle_at_matched_phi_g.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def run_baseline_vs_grooved_comparison(config: dict[str, Any]) -> list[dict[str, Any]]:
    selected_angles = list(config.get("baseline_vs_grooved_comparison", {}).get("angles_deg", [45, 90]))
    case_bundles: list[dict[str, Any]] = []
    if not selected_angles:
        return case_bundles

    baseline_angle = float(selected_angles[0])
    baseline_bundle = build_true_no_groove_baseline_bundle(config, baseline_angle)
    case_bundles.append(baseline_bundle)

    for angle in selected_angles:
        case_cfg = deepcopy(config)
        case_cfg["groove"]["enabled"] = True
        bundle = run_case_bundle(
            case_cfg,
            float(angle),
            case_name=build_case_name(case_cfg, float(angle)),
        )
        bundle["config"] = case_cfg
        case_bundles.append(bundle)
    return case_bundles


def plot_baseline_vs_grooved(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = [bundle["result"] for bundle in case_bundles]
    labels = [result.case_name for result in results]
    x = np.arange(len(results), dtype=float)
    saved: dict[str, Path] = {}

    saved["baseline_vs_grooved_saturation_summary"] = plot_water_saturation_summary(
        case_bundles,
        output_dir,
        dpi=dpi,
        filename="baseline_vs_grooved_saturation_summary.png",
        title="Baseline vs grooved GDL liquid-water saturation summary",
    )

    fig1, ax1 = plt.subplots(figsize=(8.8, 4.8))
    ax1.bar(x, [result.breakthrough_pressure_pa for result in results], color="#5B8C5A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax1.set_ylabel("Breakthrough capillary pressure / Pa")
    ax1.set_title("Baseline vs grooved breakthrough comparison")
    fig1.tight_layout()
    path1 = output_dir / "baseline_vs_grooved_breakthrough.png"
    fig1.savefig(path1, dpi=dpi)
    plt.close(fig1)
    saved["baseline_vs_grooved_breakthrough"] = path1

    n_cases = len(case_bundles)
    fig2, axes = plt.subplots(1, n_cases, figsize=(5.0 * n_cases, 4.2), squeeze=False)
    for ax, bundle in zip(axes[0], case_bundles):
        result: CaseResult = bundle["result"]
        meta = bundle["meta"]
        saturation = bundle["saturation"]
        xy_map = np.asarray(saturation["water_saturation_xy"], dtype=float).T
        extent = [
            0.0,
            float(bundle["meta"]["Nx"]) * float(meta["dx"]) * 1e6,
            0.0,
            float(bundle["meta"]["Ny"]) * float(meta["dy"]) * 1e6,
        ]
        im = ax.imshow(xy_map, origin="lower", aspect="auto", cmap="Blues", vmin=0.0, vmax=1.0, extent=extent)
        ax.axhline(float(meta["y_split_m"]) * 1e6, color="#222222", linestyle="--", linewidth=1.0)
        ax.set_title(result.case_name)
        ax.set_xlabel("x / um")
        ax.set_ylabel("y / um")
    fig2.colorbar(im, ax=axes[0].tolist(), label="Liquid-water saturation / water-filled pore fraction")
    fig2.tight_layout()
    path2 = output_dir / "baseline_vs_grooved_xy_maps.png"
    fig2.savefig(path2, dpi=dpi)
    plt.close(fig2)
    saved["baseline_vs_grooved_xy_maps"] = path2

    return saved


def plot_results(
    results: list[CaseResult],
    output_dir: str | Path,
    dpi: int = 180,
    case_bundles: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Create comparison plots."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    betas = np.array([result.beta_deg for result in results], dtype=float)
    tau_ratio = np.array([result.relative_drainage_time_to_no_groove for result in results], dtype=float)
    breakthrough = np.array([result.breakthrough_pressure_pa for result in results], dtype=float)
    path_length = np.array([result.connected_path_length_m * 1e6 for result in results], dtype=float)

    saved: dict[str, Path] = {}

    fig1, ax1 = plt.subplots(figsize=(7.8, 4.8))
    ax1.plot(betas, tau_ratio, "s-", color="#C1492E", label="Relative drainage time")
    ax1.set_xlabel("Groove angle, beta / deg")
    ax1.set_ylabel("Relative drainage time / no-groove baseline")
    ax1.set_title("OpenPNM vs screening trend")
    ax1.set_yscale("log")
    ax1.set_xticks(np.arange(0.0, 91.0, 15.0))
    ax1.legend()
    fig1.tight_layout()
    path1 = output_dir / "relative_drainage_time_vs_angle_legacy.png"
    fig1.savefig(path1, dpi=dpi)
    plt.close(fig1)
    saved["tau_ratio"] = path1

    fig2, ax2 = plt.subplots(figsize=(7.8, 4.8))
    ax2.bar(betas, breakthrough, color="#5B8C5A", width=8)
    ax2.set_xlabel("Groove angle, beta / deg")
    ax2.set_ylabel("Breakthrough capillary pressure / Pa")
    ax2.set_title("Breakthrough pressure by groove angle")
    ax2.set_xticks(np.arange(0.0, 91.0, 15.0))
    fig2.tight_layout()
    path2 = output_dir / "breakthrough_pressure_vs_angle.png"
    fig2.savefig(path2, dpi=dpi)
    plt.close(fig2)
    saved["breakthrough"] = path2

    fig3, ax3 = plt.subplots(figsize=(7.8, 4.8))
    ax3.plot(betas, path_length, "o-", color="#7A4C9F")
    ax3.set_xlabel("Groove angle, beta / deg")
    ax3.set_ylabel("Connected invaded path length / um")
    ax3.set_title("Connected path length at breakthrough")
    ax3.set_xticks(np.arange(0.0, 91.0, 15.0))
    fig3.tight_layout()
    path3 = output_dir / "connected_path_length_vs_angle.png"
    fig3.savefig(path3, dpi=dpi)
    plt.close(fig3)
    saved["path_length"] = path3

    holdup_path = plot_under_rib_holdup_proxy(
        results,
        output_dir,
        dpi=dpi,
        max_holdup=6.0,
    )
    saved["holdup"] = holdup_path

    if case_bundles:
        saved["water_saturation_z_profile_comparison"] = plot_water_saturation_z_profile_comparison(
            case_bundles,
            output_dir,
            dpi=dpi,
            filename="water_saturation_z_profile_vs_groove_angle.png",
            title="Through-plane GDL liquid-water saturation profile vs groove angle",
        )
        saved["water_saturation_summary"] = plot_water_saturation_summary(
            case_bundles,
            output_dir,
            dpi=dpi,
            filename="water_saturation_summary_vs_groove_angle.png",
            title="GDL liquid-water saturation summary vs groove angle",
        )
        for bundle in case_bundles:
            path = plot_water_saturation_xy(bundle, output_dir, dpi=dpi)
            saved[f"water_saturation_xy_{bundle['result'].case_name}"] = path

    return saved


def plot_density_sweep_results(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = [bundle["result"] for bundle in case_bundles]
    saved: dict[str, Path] = {}

    density_labels = [result.case_name for result in results]
    x = np.arange(len(results), dtype=float)

    fig1, ax1 = plt.subplots(figsize=(9.0, 4.8))
    ax1.bar(x, [result.breakthrough_pressure_pa for result in results], color="#5B8C5A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(density_labels, rotation=25, ha="right")
    ax1.set_ylabel("Breakthrough capillary pressure / Pa")
    ax1.set_title("Breakthrough pressure vs groove density case")
    fig1.tight_layout()
    path1 = output_dir / "breakthrough_pressure_vs_groove_density.png"
    fig1.savefig(path1, dpi=dpi)
    plt.close(fig1)
    saved["breakthrough_pressure_vs_groove_density"] = path1

    saved["water_saturation_z_profile_comparison"] = plot_water_saturation_z_profile_comparison(
        case_bundles,
        output_dir,
        dpi=dpi,
        filename="water_saturation_z_profile_vs_groove_density.png",
        title="Through-plane GDL liquid-water saturation profile vs groove density",
    )
    saved["water_saturation_summary"] = plot_water_saturation_summary(
        case_bundles,
        output_dir,
        dpi=dpi,
        filename="water_saturation_summary_vs_groove_density.png",
        title="GDL liquid-water saturation summary vs groove density",
    )
    fig2, ax2 = plt.subplots(figsize=(9.0, 4.8))
    ax2.plot(x, [result.connected_path_length_m * 1e6 for result in results], "o-", color="#7A4C9F")
    ax2.set_xticks(x)
    ax2.set_xticklabels(density_labels, rotation=25, ha="right")
    ax2.set_ylabel("Connected invaded path length / um")
    ax2.set_title("Connected path length vs groove density case")
    fig2.tight_layout()
    path2 = output_dir / "connected_path_length_vs_groove_density.png"
    fig2.savefig(path2, dpi=dpi)
    plt.close(fig2)
    saved["connected_path_length_vs_groove_density"] = path2
    for bundle in case_bundles:
        path = plot_water_saturation_xy(bundle, output_dir, dpi=dpi)
        saved[f"water_saturation_xy_{bundle['result'].case_name}"] = path

    return saved


def _plot_groups(config: dict[str, Any]) -> set[str]:
    plotting = config.get("plotting", {})
    groups = plotting.get("plot_groups", ["final", "support", "gif"])
    if not isinstance(groups, list):
        return {"final", "support", "gif"}
    return {str(group).strip().lower() for group in groups}


def _angle_label(beta_deg: float) -> str:
    return f"{int(beta_deg)} deg"


def _initial_condition_angle_deg(config: dict[str, Any]) -> float:
    plotting = config.get("plotting", {})
    if "initial_condition_angle_deg" in plotting:
        return float(plotting["initial_condition_angle_deg"])
    sweep_cfg = config.get("groove_density_sweep", {})
    if "fixed_angle_deg" in sweep_cfg:
        return float(sweep_cfg["fixed_angle_deg"])
    positive_angles = [float(beta) for beta in config.get("model", {}).get("groove_angles_deg", []) if float(beta) > 0.0]
    if positive_angles:
        return positive_angles[0]
    return 45.0


def _angle_values(config: dict[str, Any]) -> list[float]:
    angle_sweep = config.get("angle_sweep", {})
    if bool(angle_sweep.get("enabled", False)):
        return [float(beta) for beta in angle_sweep.get("angles_deg", [])]
    return [float(beta) for beta in config.get("model", {}).get("groove_angles_deg", [])]


def _bundle_by_case_name(case_bundles: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {bundle["result"].case_name: bundle for bundle in case_bundles}


def _filter_connected_grooved_results(case_bundles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    for bundle in case_bundles:
        result: CaseResult = bundle["result"]
        if not result.has_grooves:
            continue
        if result.beta_deg <= 0.0:
            continue
        if not math.isfinite(result.connected_path_length_m) or result.connected_path_length_m <= 0.0:
            continue
        selected.append(bundle)
    return selected


def _bundle_for_angle(case_bundles: list[dict[str, Any]], beta_deg: float) -> dict[str, Any] | None:
    for bundle in case_bundles:
        if math.isclose(bundle["result"].beta_deg, float(beta_deg)):
            return bundle
    return None


def plot_initial_conditions_xy(case_bundle: dict[str, Any], output_dir: str | Path, dpi: int = 180) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result: CaseResult = case_bundle["result"]
    pn = case_bundle["network"]
    meta = case_bundle["meta"]
    masks = case_bundle["masks"]
    coords = pn["pore.coords"]
    conns = pn["throat.conns"]
    x_um = coords[:, 0] * 1e6
    y_um = coords[:, 1] * 1e6
    y_split_um = float(meta["y_split_m"]) * 1e6
    total_width_um = float(meta["total_width_m"]) * 1e6
    channel_length_um = float(meta["channel_length_m"]) * 1e6
    groove_mask = np.asarray(masks["active_throats"], dtype=bool) if result.has_grooves else np.zeros(pn.Nt, dtype=bool)
    groove_pores = np.asarray(masks["groove_pores"], dtype=bool) if result.has_grooves else np.zeros(pn.Np, dtype=bool)

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for tid, (i, j) in enumerate(conns):
        xi = [x_um[i], x_um[j]]
        yi = [y_um[i], y_um[j]]
        if groove_mask[tid]:
            ax.plot(xi, yi, color="#C1492E", linewidth=1.8, alpha=0.95)
        else:
            ax.plot(xi, yi, color="#D0D6DD", linewidth=0.7, alpha=0.65)

    ax.scatter(x_um[np.asarray(pn["pore.channel"], dtype=bool)], y_um[np.asarray(pn["pore.channel"], dtype=bool)], s=8, color="#4C78A8", alpha=0.35, label="Half-channel pores")
    ax.scatter(x_um[np.asarray(pn["pore.rib"], dtype=bool)], y_um[np.asarray(pn["pore.rib"], dtype=bool)], s=8, color="#59A14F", alpha=0.35, label="Under-rib pores")
    if np.any(groove_pores):
        ax.scatter(x_um[groove_pores], y_um[groove_pores], s=16, marker="s", color="#EAA08B", alpha=0.75, label="Groove transport pores")

    if masks["inlet_pores"].size:
        ax.scatter(x_um[masks["inlet_pores"]], y_um[masks["inlet_pores"]], s=28, marker="o", facecolor="#1B6CA8", edgecolor="white", linewidth=0.4, label="Initial inlet band")
    if masks["outlet_pores"].size:
        ax.scatter(x_um[masks["outlet_pores"]], y_um[masks["outlet_pores"]], s=32, marker="o", facecolor="#111111", edgecolor="white", linewidth=0.4, label="Channel-side outlet")

    ax.axhline(y_split_um, color="#222222", linestyle="--", linewidth=1.2)
    ax.text(10.0, y_split_um - 12.0, "channel/rib boundary", fontsize=10, va="top", color="#222222")
    ax.set_xlim(0.0, channel_length_um)
    ax.set_ylim(0.0, total_width_um)
    ax.set_xlabel("x [um]")
    ax.set_ylabel("y [um]")
    ax.set_title(f"Initial conditions (XY): {result.case_name}")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    path = output_dir / "figure_1a_initial_conditions_xy.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_initial_conditions_yz(case_bundle: dict[str, Any], output_dir: str | Path, dpi: int = 180) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result: CaseResult = case_bundle["result"]
    pn = case_bundle["network"]
    meta = case_bundle["meta"]
    masks = case_bundle["masks"]
    coords = pn["pore.coords"]
    y_um = coords[:, 1] * 1e6
    z_um = coords[:, 2] * 1e6
    ix = np.asarray(meta["Ix"], dtype=int)
    x_mid = int(np.median(np.unique(ix)))
    slice_mask = ix == x_mid
    top_mask = slice_mask & np.asarray(pn["pore.top"], dtype=bool)
    groove_pores = np.asarray(masks["groove_pores"], dtype=bool) if result.has_grooves else np.zeros(pn.Np, dtype=bool)
    z_min_um = float(meta.get("z_min_m", 0.0)) * 1e6
    gdl_slice_um = float(meta.get("z_max_m", meta["gdl_slice_thickness_m"])) * 1e6
    z_display_min_um = _z_display_min_um(case_bundle.get("config", {}), gdl_slice_um=gdl_slice_um)
    y_split_um = float(meta["y_split_m"]) * 1e6
    total_width_um = float(meta["total_width_m"]) * 1e6

    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    ax.scatter(y_um[slice_mask & np.asarray(pn["pore.channel"], dtype=bool)], z_um[slice_mask & np.asarray(pn["pore.channel"], dtype=bool)], s=18, color="#4C78A8", alpha=0.45, label="Half-channel pores")
    ax.scatter(y_um[slice_mask & np.asarray(pn["pore.rib"], dtype=bool)], z_um[slice_mask & np.asarray(pn["pore.rib"], dtype=bool)], s=18, color="#59A14F", alpha=0.45, label="Under-rib pores")
    if np.any(top_mask):
        ax.scatter(y_um[top_mask], z_um[top_mask], s=22, facecolor="none", edgecolor="#333333", linewidth=0.8, label="Top-surface pores")
    if np.any(slice_mask & groove_pores):
        ax.scatter(y_um[slice_mask & groove_pores], z_um[slice_mask & groove_pores], s=30, marker="s", color="#EAA08B", alpha=0.80, label="Groove transport pores")
    if np.any(slice_mask & np.isin(np.arange(pn.Np), masks["inlet_pores"])):
        inlet_mask = slice_mask & np.isin(np.arange(pn.Np), masks["inlet_pores"])
        ax.scatter(y_um[inlet_mask], z_um[inlet_mask], s=36, facecolor="#1B6CA8", edgecolor="white", linewidth=0.4, label="Initial inlet band")
    if np.any(slice_mask & np.isin(np.arange(pn.Np), masks["outlet_pores"])):
        outlet_mask = slice_mask & np.isin(np.arange(pn.Np), masks["outlet_pores"])
        ax.scatter(y_um[outlet_mask], z_um[outlet_mask], s=40, facecolor="#111111", edgecolor="white", linewidth=0.4, label="Channel-side outlet")

    ax.axvline(y_split_um, color="#222222", linestyle="--", linewidth=1.2)
    ax.text(
        y_split_um + 6.0,
        0.5 * (z_display_min_um + gdl_slice_um),
        "channel/rib boundary",
        fontsize=10,
        rotation=90,
        va="center",
        color="#222222",
    )
    ax.set_xlim(0.0, total_width_um)
    ax.set_ylim(max(z_display_min_um, z_min_um), gdl_slice_um)
    ax.set_xlabel("y [um]")
    ax.set_ylabel("z [um]")
    ax.set_title(f"Initial conditions (YZ mid-slice): {result.case_name}")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    path = output_dir / "figure_1b_initial_conditions_yz.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_xy_saturation_baseline_45_90(
    baseline_bundle: dict[str, Any],
    angle45_bundle: dict[str, Any],
    angle90_bundle: dict[str, Any],
    output_dir: str | Path,
    dpi: int = 180,
) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    phi45 = angle45_bundle["result"].actual_groove_area_fraction
    phi90 = angle90_bundle["result"].actual_groove_area_fraction
    panels = [
        ("No groove baseline", baseline_bundle),
        (f"45 deg, phi_g ~= {phi45:.2f}", angle45_bundle),
        (f"90 deg, phi_g ~= {phi90:.2f}", angle90_bundle),
    ]
    vmax = 0.0
    for _, bundle in panels:
        vmax = max(vmax, float(np.nanmax(bundle["saturation"]["water_saturation_xy"])))
    vmax = max(vmax, 1e-12)

    fig = plt.figure(figsize=(15.8, 4.8), constrained_layout=True)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.045])
    axes = [fig.add_subplot(gs[0, idx]) for idx in range(3)]
    cax = fig.add_subplot(gs[0, 3])
    last_im = None
    for ax, (title, bundle) in zip(axes, panels):
        meta = bundle["meta"]
        sat = bundle["saturation"]
        xy_map = np.asarray(sat["water_saturation_xy"], dtype=float).T
        extent = [
            0.0,
            float(bundle["meta"]["Nx"]) * float(meta["dx"]) * 1e6,
            0.0,
            float(bundle["meta"]["Ny"]) * float(meta["dy"]) * 1e6,
        ]
        last_im = ax.imshow(xy_map, origin="lower", aspect="auto", cmap="Blues", vmin=0.0, vmax=vmax, extent=extent)
        ax.set_facecolor("white")
        ax.grid(False)
        ax.axhline(float(meta["y_rib_min_m"]) * 1e6, color="#222222", linestyle="--", linewidth=1.0)
        ax.axhline(float(meta["y_rib_max_m"]) * 1e6, color="#222222", linestyle="--", linewidth=1.0)
        if bundle["result"].has_grooves:
            groove_mask_top = _groove_region_mask(bundle["network"], bundle["config"], meta, bundle["result"].beta_deg, top_only=True)
            coords = bundle["network"]["pore.coords"]
            if np.any(groove_mask_top):
                ax.scatter(coords[groove_mask_top, 0] * 1e6, coords[groove_mask_top, 1] * 1e6, s=8, color="#E76F51", alpha=0.35)
        ax.set_title(title)
        ax.set_xlabel("x [um]")
        ax.set_ylabel("y [um]")
    cax.set_facecolor("white")
    fig.colorbar(last_im, cax=cax, label="Liquid-water saturation [-]")
    path = output_dir / "figure_2a_xy_saturation_baseline_45_90.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_saturation_vs_angle(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> Path:
    bundles = _filter_connected_grooved_results(case_bundles)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    angles = [bundle["result"].beta_deg for bundle in bundles]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(angles, [bundle["result"].S_total_GDL for bundle in bundles], "o-", label="S_GDL")
    ax.plot(angles, [bundle["result"].S_under_rib for bundle in bundles], "s-", label="S_under_rib")
    ax.plot(angles, [bundle["result"].S_under_groove for bundle in bundles], "d-", label="S_groove")
    ax.set_xlabel("Groove angle [deg]")
    ax.set_ylabel("Liquid-water saturation [-]")
    ax.set_title("Liquid-water saturation vs groove angle")
    ax.set_xticks(angles)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "figure_2b_saturation_vs_angle.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_baseline_vs_angles_saturation(
    baseline_bundle: dict[str, Any],
    angle_case_bundles: list[dict[str, Any]],
    output_dir: str | Path,
    dpi: int = 180,
) -> Path:
    bundles = [baseline_bundle, *_filter_connected_grooved_results(angle_case_bundles)]
    labels = ["No groove", *[_angle_label(bundle["result"].beta_deg) for bundle in bundles[1:]]]
    x = np.arange(len(bundles), dtype=float)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.plot(x, [bundle["result"].S_total_GDL for bundle in bundles], "o-", label="S_GDL")
    ax.plot(x, [bundle["result"].S_under_rib for bundle in bundles], "s-", label="S_under_rib")
    ax.plot(x, [bundle["result"].S_under_groove for bundle in bundles], "d-", label="S_groove")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_xlabel("Groove case [-]")
    ax.set_ylabel("Liquid-water saturation [-]")
    ax.set_title("No-groove baseline vs grooved angles")
    ax.legend()
    fig.tight_layout()
    path = Path(output_dir) / "figure_2c_baseline_vs_angles_saturation.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_density_sweep_45deg(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> Path:
    x = np.array([bundle["result"].actual_groove_area_fraction for bundle in case_bundles], dtype=float)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(x, [bundle["result"].S_total_GDL for bundle in case_bundles], "o-", label="S_GDL")
    ax.plot(x, [bundle["result"].S_under_rib for bundle in case_bundles], "s-", label="S_under_rib")
    ax.plot(
        x,
        [np.nan if not bundle["result"].has_grooves else bundle["result"].S_under_groove for bundle in case_bundles],
        "d-",
        label="S_groove",
    )
    annotations = [
        "No groove" if not bundle["result"].has_grooves else str(bundle.get("config", {}).get("groove_density_case_name", bundle["result"].case_name))
        for bundle in case_bundles
    ]
    for xv, bundle, text in zip(x, case_bundles, annotations):
        ax.annotate(text.replace("_", " "), (xv, bundle["result"].S_total_GDL), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.set_xlabel("Actual groove area fraction on top rib surface [-]")
    ax.set_ylabel("Liquid-water saturation [-]")
    ax.set_title("45 deg groove-density sweep")
    ax.legend()
    fig.tight_layout()
    path = Path(output_dir) / "figure_2d_density_sweep_45deg.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_connected_path_length_vs_angle(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> Path:
    bundles = _filter_connected_grooved_results(case_bundles)
    angles = [bundle["result"].beta_deg for bundle in bundles]
    values = [bundle["result"].connected_path_length_m * 1e6 for bundle in bundles]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(angles, values, "o-", color="#7A4C9F")
    ax.set_xlabel("Groove angle [deg]")
    ax.set_ylabel("Connected path length [um]")
    ax.set_title("Connected path length vs groove angle")
    ax.set_xticks(angles)
    fig.tight_layout()
    path = Path(output_dir) / "figure_2e_connected_path_length_vs_angle.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_breakthrough_sequence_vs_angle(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> Path:
    bundles = _filter_connected_grooved_results(case_bundles)
    angles = [bundle["result"].beta_deg for bundle in bundles]
    values = [bundle["result"].breakthrough_sequence for bundle in bundles]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(angles, values, "o-", color="#2E86AB")
    ax.set_xlabel("Groove angle [deg]")
    ax.set_ylabel("Breakthrough sequence [-]")
    ax.set_title("Breakthrough sequence vs groove angle")
    ax.set_xticks(angles)
    fig.tight_layout()
    path = Path(output_dir) / "figure_3a_breakthrough_sequence_vs_angle.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_drainage_time_vs_angle(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> Path:
    bundles = _filter_connected_grooved_results(case_bundles)
    angles = [bundle["result"].beta_deg for bundle in bundles]
    values = [bundle["result"].drainage_time_s for bundle in bundles]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(angles, values, "o-", color="#C1492E")
    ax.set_xlabel("Groove angle [deg]")
    ax.set_ylabel("Drainage time [s]")
    ax.set_title("Drainage time vs groove angle")
    ax.set_xticks(angles)
    ax.set_yscale("log")
    fig.tight_layout()
    path = Path(output_dir) / "figure_3b_drainage_time_vs_angle.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_liquid_flow_rate_vs_angle(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> Path:
    bundles = _filter_connected_grooved_results(case_bundles)
    angles = [bundle["result"].beta_deg for bundle in bundles]
    values = [bundle["result"].liquid_flow_rate_m3_per_s for bundle in bundles]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    ax.plot(angles, values, "o-", color="#3D9970")
    ax.set_xlabel("Groove angle [deg]")
    ax.set_ylabel("Liquid flow rate [m3/s]")
    ax.set_title("Liquid flow-rate proxy vs groove angle")
    ax.set_xticks(angles)
    ax.set_yscale("log")
    fig.tight_layout()
    path = Path(output_dir) / "figure_3c_liquid_flow_rate_vs_angle.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_relative_drainage_time_vs_angle(
    case_bundles: list[dict[str, Any]],
    output_dir: str | Path,
    dpi: int = 180,
    density_grid_results: dict[float, list[CaseResult]] | None = None,
) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    plotted_any = False
    if density_grid_results:
        reference_results = {
            result.case_name: result
            for result in density_grid_results.get(90.0, [])
            if result.has_grooves and math.isfinite(result.drainage_time_s) and result.drainage_time_s > 0.0
        }
        matched_phi_values = sorted(
            {
                round(float(result.actual_groove_area_fraction), 6)
                for angle_results in density_grid_results.values()
                for result in angle_results
                if result.has_grooves and float(result.actual_groove_area_fraction) > 0.0
            }
        )
        for phi_value in matched_phi_values:
            x_plot: list[float] = []
            y_plot: list[float] = []
            for angle in sorted(density_grid_results):
                if math.isclose(float(angle), 0.0):
                    continue
                candidate = next(
                    (
                        result
                        for result in density_grid_results[angle]
                        if result.has_grooves
                        and math.isclose(
                            float(result.actual_groove_area_fraction),
                            phi_value,
                            rel_tol=0.0,
                            abs_tol=5e-4,
                        )
                    ),
                    None,
                )
                if candidate is None or not math.isfinite(candidate.drainage_time_s):
                    continue
                reference = reference_results.get(candidate.case_name)
                if reference is None:
                    continue
                x_plot.append(float(angle))
                y_plot.append(float(candidate.drainage_time_s) / float(reference.drainage_time_s))
            if x_plot:
                plotted_any = True
                ax.plot(
                    np.array(x_plot, dtype=float),
                    np.array(y_plot, dtype=float),
                    "o-",
                    label=f"phi_g ~= {phi_value:.2f}",
                )
    if not plotted_any:
        bundles = _filter_connected_grooved_results(case_bundles)
        reference_bundle = _bundle_for_angle(bundles, 90.0)
        if reference_bundle is None or reference_bundle["result"].drainage_time_s <= 0.0:
            raise ValueError("A connected 90 deg grooved case is required for angle-normalized breakthrough-time plotting.")
        angles = np.array([bundle["result"].beta_deg for bundle in bundles], dtype=float)
        reference_drainage_time = float(reference_bundle["result"].drainage_time_s)
        tau_ratio = np.array(
            [
                float(bundle["result"].drainage_time_s) / reference_drainage_time
                if math.isfinite(bundle["result"].drainage_time_s) and reference_drainage_time > 0.0
                else math.inf
                for bundle in bundles
            ],
            dtype=float,
        )
        ax.plot(angles, tau_ratio, "s-", color="#C1492E", label="phi_g sweep unavailable")
    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Groove angle [deg]")
    ax.set_ylabel("Relative breakthrough-time [-]")
    ax.set_title("Relative breakthrough-time vs groove angle")
    xticks = sorted(
        {
            int(round(float(bundle["result"].beta_deg)))
            for bundle in _filter_connected_grooved_results(case_bundles)
        }
    )
    if density_grid_results:
        xticks = sorted({int(round(float(angle))) for angle in density_grid_results if not math.isclose(float(angle), 0.0)})
    if xticks:
        ax.set_xticks(xticks)
    ax.legend(title="Groove density", fontsize=9)
    fig.tight_layout()
    path = Path(output_dir) / "figure_3d_relative_drainage_time_vs_angle.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_final_relative_drainage_time_vs_density(
    density_grid_results: dict[float, list[CaseResult]],
    output_dir: str | Path,
    dpi: int = 180,
) -> Path:
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    reference_results = {
        result.case_name: result
        for result in density_grid_results.get(90.0, [])
        if result.has_grooves
    }
    skipped_labels: list[str] = []
    for angle in sorted(density_grid_results):
        if math.isclose(float(angle), 0.0):
            continue
        results = density_grid_results[angle]
        grooved_results = [result for result in results if result.has_grooves]
        x_plot: list[float] = []
        y_plot: list[float] = []
        for result in grooved_results:
            reference = reference_results.get(result.case_name)
            if reference is None or not math.isfinite(reference.drainage_time_s) or reference.drainage_time_s <= 0.0:
                continue
            if not math.isfinite(result.drainage_time_s):
                continue
            x_plot.append(float(result.actual_groove_area_fraction))
            y_plot.append(float(result.drainage_time_s) / float(reference.drainage_time_s))
        x_vals = np.array(x_plot, dtype=float)
        y_vals = np.array(y_plot, dtype=float)
        finite_mask = np.isfinite(y_vals) & (x_vals > 0.0)
        label = f"{int(angle)} deg"
        if np.any(finite_mask):
            ax.plot(x_vals[finite_mask], y_vals[finite_mask], "o-", label=label)
        else:
            skipped_labels.append(f"{label} deg")
    ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0)
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("Actual groove area fraction on top rib surface [-]")
    ax.set_ylabel("Relative breakthrough-time [-]")
    ax.set_title("Relative breakthrough-time vs groove density (grooved cases only)")
    if skipped_labels:
        ax.text(
            0.98,
            0.02,
            "Skipped: " + ", ".join(skipped_labels),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=9,
            color="#555555",
        )
    ax.legend(title="Groove angle", fontsize=9)
    fig.tight_layout()
    path = Path(output_dir) / "figure_3e_relative_drainage_time_vs_density.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_support_z_profile(case_bundles: list[dict[str, Any]], output_dir: str | Path, dpi: int = 180) -> Path:
    bundles = _filter_connected_grooved_results(case_bundles)
    return plot_water_saturation_z_profile_comparison(
        bundles,
        output_dir,
        dpi=dpi,
        filename="figure_s1_z_profile_vs_angle.png",
        title="Through-plane GDL liquid-water saturation profile vs groove angle",
    )


def _cleanup_output_directory(output_dir: Path) -> None:
    allowed_root = {
        "figure_1a_initial_conditions_xy.png",
        "figure_1b_initial_conditions_yz.png",
        "groove_study_angle_comparison.csv",
        "groove_study_angle_comparison.json",
        "groove_study_density_comparison.csv",
        "groove_study_density_comparison.json",
        "figure_2a_xy_saturation_baseline_45_90.png",
        "figure_2b_saturation_vs_angle.png",
        "figure_2c_baseline_vs_angles_saturation.png",
        "figure_2d_density_sweep_45deg.png",
        "figure_2e_connected_path_length_vs_angle.png",
        "figure_2f_xy_saturation_by_angle_at_matched_phi_g.png",
        "figure_3a_breakthrough_sequence_vs_angle.png",
        "figure_3b_drainage_time_vs_angle.png",
        "figure_3c_liquid_flow_rate_vs_angle.png",
        "figure_3d_relative_drainage_time_vs_angle.png",
        "figure_3e_relative_drainage_time_vs_density.png",
        "relative_drainage_capability_vs_angle.png",
        "relative_drainage_capability_vs_angle.csv",
        "relative_drainage_capability_vs_angle.json",
        "post_breakthrough_flow_capacity_vs_invasion_sequence.png",
        "figure_s1_z_profile_vs_angle.png",
        "angle_comparison_summary.csv",
        "angle_comparison_summary.json",
        "groove_density_summary.csv",
        "groove_density_summary.json",
    }
    for path in output_dir.iterdir():
        if path.is_file() and path.name not in allowed_root:
            if path.suffix.lower() in {".png", ".csv", ".json", ".gif"}:
                path.unlink(missing_ok=True)


def run_benchmark(config_path: str | Path) -> dict[str, Any]:
    """Run the full benchmark from config and return all outputs."""

    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    validate_config(config)
    set_plot_style()
    output_dir = resolve_output_dir(config, config_path)
    _cleanup_output_directory(output_dir)
    plot_groups = _plot_groups(config)
    dpi = int(config["output"].get("dpi", 180))

    baseline_bundle = build_true_no_groove_baseline_bundle(config, 45.0)
    if baseline_bundle["result"].case_name != baseline_case_name():
        raise ValueError("angle0_default_density must not be used as the no-groove baseline.")
    angle_results, angle_case_bundles = run_angle_sweep(
        config,
        reference_drainage_time_s=baseline_bundle["result"].drainage_time_s,
    )
    normalized_baseline_result = _normalize_relative_drainage_times(
        [baseline_bundle["result"]],
        baseline_bundle["result"].drainage_time_s,
    )[0]
    baseline_bundle["result"] = normalized_baseline_result
    summary_results = [normalized_baseline_result, *angle_results]
    angle_comparison_rows = comparison_rows(summary_results)
    groove_density_enabled = bool(config.get("groove_density_sweep", {}).get("enabled", False))
    density_results: list[CaseResult] = []
    density_case_bundles: list[dict[str, Any]] = []
    density_comparison_rows: list[dict[str, Any]] = []
    density_grid_results: dict[float, list[CaseResult]] = {}
    density_bundle_grid: dict[float, list[dict[str, Any]]] = {}
    if groove_density_enabled:
        density_results, density_case_bundles = run_groove_density_sweep(config)
        no_groove_density_result = next((result for result in density_results if not result.has_grooves), None)
        density_reference_drainage = (
            no_groove_density_result.drainage_time_s
            if no_groove_density_result is not None
            else baseline_bundle["result"].drainage_time_s
        )
        density_results = _normalize_relative_drainage_times(density_results, density_reference_drainage)
        for bundle, normalized in zip(density_case_bundles, density_results):
            bundle["result"] = normalized
        density_comparison_rows = comparison_rows(
            density_results,
            fixed_angle_deg=float(config.get("groove_density_sweep", {}).get("fixed_angle_deg", 45.0)),
        )
        density_grid_results, density_bundle_grid = run_groove_density_sweep_all_angles(config)

    angle_csv_path = write_results_csv(summary_results, output_dir / "angle_comparison_summary.csv")
    angle_json_path = write_results_json(summary_results, output_dir / "angle_comparison_summary.json")
    angle_comp_csv_path = write_comparison_csv(angle_comparison_rows, output_dir / "groove_study_angle_comparison.csv")
    angle_comp_json_path = write_comparison_json(angle_comparison_rows, output_dir / "groove_study_angle_comparison.json")
    density_csv_path = None
    density_json_path = None
    density_comp_csv_path = None
    density_comp_json_path = None
    density_all_angles_csv_path = None
    density_all_angles_json_path = None
    if groove_density_enabled:
        density_csv_path = write_results_csv(density_results, output_dir / "groove_density_summary.csv")
        density_json_path = write_results_json(density_results, output_dir / "groove_density_summary.json")
        density_comp_csv_path = write_comparison_csv(density_comparison_rows, output_dir / "groove_study_density_comparison.csv")
        density_comp_json_path = write_comparison_json(density_comparison_rows, output_dir / "groove_study_density_comparison.json")
        if density_grid_results:
            flat_density_grid_results = flatten_results_by_angle(density_grid_results)
            density_all_angles_csv_path = write_results_csv(
                flat_density_grid_results,
                output_dir / "groove_density_all_angles_summary.csv",
            )
            density_all_angles_json_path = write_results_json(
                flat_density_grid_results,
                output_dir / "groove_density_all_angles_summary.json",
            )

    figure_paths: dict[str, Path] = {}
    baseline_comparison_bundles = run_baseline_vs_grooved_comparison(config)
    baseline_bundle = next((bundle for bundle in baseline_comparison_bundles if bundle["result"].case_name == baseline_case_name()), baseline_bundle)
    angle45_bundle = _bundle_for_angle(angle_case_bundles, 45.0)
    angle90_bundle = _bundle_for_angle(angle_case_bundles, 90.0)
    initial_angle = _initial_condition_angle_deg(config)
    initial_bundle = _bundle_for_angle(angle_case_bundles, initial_angle)
    if initial_bundle is None:
        initial_bundle = angle45_bundle or angle90_bundle or baseline_bundle

    if "final" in plot_groups and baseline_bundle is not None and angle45_bundle is not None and angle90_bundle is not None:
        if initial_bundle is not None:
            figure_paths["initial_conditions_xy"] = plot_initial_conditions_xy(initial_bundle, output_dir, dpi=dpi)
            figure_paths["initial_conditions_yz"] = plot_initial_conditions_yz(initial_bundle, output_dir, dpi=dpi)
        figure_paths["final_xy_saturation_baseline_45_90"] = plot_final_xy_saturation_baseline_45_90(
            baseline_bundle,
            angle45_bundle,
            angle90_bundle,
            output_dir,
            dpi=dpi,
        )
        figure_paths["final_saturation_vs_angle"] = plot_final_saturation_vs_angle(angle_case_bundles, output_dir, dpi=dpi)
        figure_paths["final_baseline_vs_angles_saturation"] = plot_final_baseline_vs_angles_saturation(
            baseline_bundle,
            angle_case_bundles,
            output_dir,
            dpi=dpi,
        )
        figure_paths["final_connected_path_length_vs_angle"] = plot_final_connected_path_length_vs_angle(
            angle_case_bundles,
            output_dir,
            dpi=dpi,
        )
        figure_paths["final_breakthrough_sequence_vs_angle"] = plot_final_breakthrough_sequence_vs_angle(
            angle_case_bundles,
            output_dir,
            dpi=dpi,
        )
        figure_paths["final_drainage_time_vs_angle"] = plot_final_drainage_time_vs_angle(
            angle_case_bundles,
            output_dir,
            dpi=dpi,
        )
        figure_paths["final_relative_drainage_time_vs_angle"] = plot_final_relative_drainage_time_vs_angle(
            angle_case_bundles,
            output_dir,
            dpi=dpi,
            density_grid_results=density_grid_results,
        )
        figure_paths["final_liquid_flow_rate_vs_angle"] = plot_final_liquid_flow_rate_vs_angle(
            angle_case_bundles,
            output_dir,
            dpi=dpi,
        )
        rel_q_png, rel_q_csv, rel_q_json = plot_relative_drainage_capability_vs_angle(
            angle_results,
            output_dir,
            dpi=dpi,
        )
        figure_paths["relative_drainage_capability_vs_angle"] = rel_q_png
        if groove_density_enabled and density_case_bundles:
            figure_paths["final_density_sweep_45deg"] = plot_final_density_sweep_45deg(
                density_case_bundles,
                output_dir,
                dpi=dpi,
            )
            figure_paths["final_xy_saturation_by_angle_at_matched_phi_g"] = plot_final_xy_saturation_by_angle_at_matched_phi_g(
                density_bundle_grid,
                output_dir,
                dpi=dpi,
            )
            figure_paths["final_relative_drainage_time_vs_density"] = plot_final_relative_drainage_time_vs_density(
                density_grid_results,
                output_dir,
                dpi=dpi,
            )

    if "support" in plot_groups:
        figure_paths["support_z_profile_vs_angle"] = plot_support_z_profile(
            angle_case_bundles,
            output_dir,
            dpi=dpi,
        )

    post_breakthrough_paths = write_post_breakthrough_histories(
        [baseline_bundle, *angle_case_bundles, *density_case_bundles],
        output_dir,
    )
    post_breakthrough_plot = plot_post_breakthrough_flow_capacity(
        [baseline_bundle, *angle_case_bundles, *density_case_bundles],
        output_dir,
        dpi=dpi,
    )
    if post_breakthrough_plot is not None:
        figure_paths["post_breakthrough_flow_capacity"] = post_breakthrough_plot

    gif_path = None
    if "gif" in plot_groups:
        gif_path = create_time_evolution_gif(config, output_dir, dpi=max(dpi // 2, 100))

    workflow_name = "angle_and_density" if groove_density_enabled else "angle_sweep"
    vtk_dir = output_dir / "vtk"
    vtk_paths: dict[str, Path] = {}
    unique_case_bundles: dict[str, dict[str, Any]] = {}
    for bundle in [*angle_case_bundles, *density_case_bundles, *baseline_comparison_bundles]:
        unique_case_bundles.setdefault(str(bundle["result"].case_name), bundle)
    for case_name, bundle in unique_case_bundles.items():
        vtk_paths[case_name] = export_case_bundle_to_vtk(bundle, vtk_dir)

    baseline_source = baseline_comparison_bundles if baseline_comparison_bundles else angle_case_bundles
    baseline_results = [bundle["result"] for bundle in baseline_source if not bundle["result"].has_grooves]
    baseline_is_groove_free = all(float(result.groove_throat_fraction) == 0.0 for result in baseline_results) if baseline_results else True
    run_report = {
        "created_plots": [str(path) for path in figure_paths.values()],
        "vtk_exports": [str(path) for path in vtk_paths.values()],
        "post_breakthrough_exports": [str(path) for path in post_breakthrough_paths],
        "density_sweep_ran": groove_density_enabled,
        "baseline_is_groove_free": baseline_is_groove_free,
    }
    print("[groove_benchmark] created plots:")
    for path in figure_paths.values():
        print(f"  - {path}")
    print("[groove_benchmark] created vtk files:")
    for path in vtk_paths.values():
        print(f"  - {path}")
    if post_breakthrough_paths:
        print("[groove_benchmark] created post-breakthrough files:")
        for path in post_breakthrough_paths:
            print(f"  - {path}")
    print(f"[groove_benchmark] density_sweep_ran={groove_density_enabled}")
    print(f"[groove_benchmark] baseline_is_groove_free={baseline_is_groove_free}")
    return {
        "config": config,
        "results": summary_results,
        "csv_path": angle_csv_path,
        "json_path": angle_json_path,
        "angle_comparison_table_csv": angle_comp_csv_path,
        "angle_comparison_table_json": angle_comp_json_path,
        "figure_paths": figure_paths,
        "gif_path": gif_path,
        "output_dir": output_dir,
        "workflow_name": workflow_name,
        "case_bundles": angle_case_bundles,
        "baseline_bundle": baseline_bundle,
        "density_results": density_results,
        "density_case_bundles": density_case_bundles,
        "density_csv_path": density_csv_path,
        "density_json_path": density_json_path,
        "density_all_angles_csv_path": density_all_angles_csv_path,
        "density_all_angles_json_path": density_all_angles_json_path,
        "density_comparison_table_csv": density_comp_csv_path,
        "density_comparison_table_json": density_comp_json_path,
        "post_breakthrough_paths": post_breakthrough_paths,
        "vtk_paths": vtk_paths,
        "run_report": run_report,
    }


def print_summary(results: list[CaseResult]) -> None:
    """Print a concise summary to the console."""

    print("\n=== BPP under-rib groove OpenPNM benchmark ===")
    for result in results:
        tau_text = (
            f"{result.relative_drainage_time_to_no_groove:.3f}"
            if math.isfinite(result.relative_drainage_time_to_no_groove)
            else "inf"
        )
        print(
            f"{result.case_name:>18} | "
            f"beta={result.beta_deg:>5.1f} deg | "
            f"Pc_break={result.breakthrough_pressure_pa:>10.2f} Pa | "
            f"tau/tau_ng={tau_text:>8} | "
            f"Q={result.liquid_flow_rate_m3_per_s:.3e} m3/s | "
            f"S_total={result.S_total_GDL:.3f}"
        )


def default_config_path() -> Path:
    """Return the default config path relative to this source file."""

    return Path(__file__).resolve().parents[1] / "config" / "groove_openpnm_case.json"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""

    argv = list(sys.argv[1:] if argv is None else argv)
    config_path = Path(argv[0]).resolve() if argv else default_config_path()
    bundle = run_benchmark(config_path)
    print_summary(bundle["results"])
    print(f"\nCSV: {bundle['csv_path']}")
    print(f"JSON: {bundle['json_path']}")
    for name, fig_path in bundle["figure_paths"].items():
        print(f"{name}: {fig_path}")
    print(f"gif: {bundle['gif_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
