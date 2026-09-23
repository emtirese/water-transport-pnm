from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from ..steps.diffusion import occupancy_at_pressure, run_diffusion
from ..steps.operating_point_generation import run_operating_point_generation


def _plotting_config(config: dict[str, Any]) -> dict[str, bool]:
    defaults = {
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


def _pressure_samples(invasion_bundle: dict[str, Any], n_points: int) -> np.ndarray:
    entry_pressures = np.asarray(invasion_bundle["water"]["throat.entry_pressure"], dtype=float)
    positive = entry_pressures[np.isfinite(entry_pressures) & (entry_pressures > 0.0)]
    if positive.size == 0:
        return np.asarray([0.0], dtype=float)
    quantiles = np.linspace(0.05, 0.95, max(2, int(n_points)))
    samples = np.quantile(positive, quantiles)
    samples = np.unique(np.clip(samples, positive.min(), positive.max()))
    return samples


def _make_pore_grid(
    values: np.ndarray,
    meta: dict[str, Any],
    axis: str = "yz",
    x_index: int | None = None,
    layer_offset_from_bottom: int = 0,
) -> np.ndarray:
    iy = np.asarray(meta["Iy"], dtype=int)
    iz = np.asarray(meta["Iz"], dtype=int)
    ix = np.asarray(meta["Ix"], dtype=int)
    if axis == "yz":
        slice_x = meta["Nx"] // 2 if x_index is None else int(x_index)
        mask = ix == slice_x
        grid = np.full((meta["Ny"], meta["Nz"]), np.nan, dtype=float)
        grid[iy[mask], iz[mask]] = np.asarray(values, dtype=float)[mask]
        return grid
    if axis == "xy_bottom":
        bottom = np.asarray(meta["bottom_face"], dtype=int)
        grid = np.full((meta["Nx"], meta["Ny"]), np.nan, dtype=float)
        grid[ix[bottom], iy[bottom]] = np.asarray(values, dtype=float)[bottom]
        return grid
    if axis == "xy_layer_from_bottom":
        target_layer = int(np.clip(layer_offset_from_bottom, 0, max(meta["Nz"] - 1, 0)))
        mask = iz == target_layer
        grid = np.full((meta["Nx"], meta["Ny"]), np.nan, dtype=float)
        grid[ix[mask], iy[mask]] = np.asarray(values, dtype=float)[mask]
        return grid
    raise ValueError(f"Unsupported axis mode: {axis}")


def _normalized(arr: np.ndarray) -> np.ndarray:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=float)
    amin = finite.min()
    amax = finite.max()
    if amax <= amin:
        return np.ones_like(arr, dtype=float)
    out = (arr - amin) / (amax - amin)
    out[~np.isfinite(out)] = np.nan
    return out


def _case_metrics(bundle: dict[str, Any]) -> dict[str, Any]:
    diffusion_bundle = bundle["diffusion_bundle"]
    meta = diffusion_bundle["meta"]
    geom = meta["geometry"]
    pore_occ = np.asarray(diffusion_bundle["pore_occupancy"], dtype=float)
    y = np.asarray(meta["y_user"], dtype=float)
    z = np.asarray(meta["z_user"], dtype=float)
    channel_mask = y < float(geom["channel_width_m"])
    rib_mask = ~channel_mask
    under_channel_saturation = float(np.mean(pore_occ[channel_mask])) if np.any(channel_mask) else float("nan")
    under_rib_saturation = float(np.mean(pore_occ[rib_mask])) if np.any(rib_mask) else float("nan")
    ratio = float(under_rib_saturation / max(under_channel_saturation, 1e-12))
    bc = bundle["boundary_conditions"]
    dry_reference = None
    liquid_bundle = bundle["liquid_bundle"]
    if isinstance(liquid_bundle.get("dry_diffusion_bundle"), dict):
        dry_reference = float(liquid_bundle["dry_diffusion_bundle"]["effective_diffusivity_m2_per_s"])
    raw_effective_diffusivity = diffusion_bundle.get("effective_diffusivity_m2_per_s")
    effective_diffusivity = None if raw_effective_diffusivity is None else float(raw_effective_diffusivity)
    normalized_effective_diffusivity = (
        float(effective_diffusivity / dry_reference)
        if effective_diffusivity is not None and dry_reference not in (None, 0.0)
        else None
    )
    condensation_fraction = None
    if isinstance(liquid_bundle.get("condensation_detection"), dict):
        condensation_fraction = liquid_bundle["condensation_detection"].get("condensation_fraction_mean")
    return {
        "case_id": bundle["config"]["project"]["case_name"],
        "input_source": bc.get("source", bundle["config"].get("active_operating_point", {}).get("source", "manual")),
        "temperature_k": float(bc["temperature_k"]),
        "pressure_pa": float(bc["total_pressure_pa"]),
        "relative_humidity_cathode": float(bc["relative_humidity_cathode"]),
        "current_density_a_per_m2": float(bc["current_density_a_per_m2"]),
        "overpotential_v": None if bc.get("overpotential_v") is None else float(bc["overpotential_v"]),
        "mean_saturation": float(np.mean(pore_occ)),
        "under_rib_saturation": under_rib_saturation,
        "under_channel_saturation": under_channel_saturation,
        "under_rib_to_channel_saturation_ratio": ratio,
        "effective_diffusivity_m2_per_s": effective_diffusivity,
        "normalized_effective_diffusivity": normalized_effective_diffusivity,
        "condensation_candidate_fraction": None if condensation_fraction is None else float(condensation_fraction),
        "z_coordinates_um": (z * 1e6).tolist(),
    }


FIG10A_BLUE_MAP = LinearSegmentedColormap.from_list(
    "fig10a_blue_map",
    ["#eefaff", "#c8f2ff", "#7fdfff", "#2f8cff", "#083b9a"],
)


def _save_graphical_geometry(network_bundle: dict[str, Any], output_dir: Path, dpi: int) -> Path:
    meta = network_bundle["meta"]
    geom = meta["geometry"]
    x_um = geom["channel_length_m"] * 1e6
    y_channel_um = geom["channel_width_m"] * 1e6
    y_rib_um = geom["rib_width_m"] * 1e6
    z_gdl_um = geom["gdl_thickness_m"] * 1e6
    z_channel_um = geom["channel_height_m"] * 1e6
    z_rib_um = geom["rib_height_m"] * 1e6
    y_total_um = y_channel_um + y_rib_um

    fig, (ax_xy, ax_yz) = plt.subplots(1, 2, figsize=(12, 5.5))

    ax_xy.add_patch(Rectangle((0, 0), x_um, y_channel_um, facecolor="#8EC8F5", edgecolor="black", alpha=0.9))
    ax_xy.add_patch(Rectangle((0, y_channel_um), x_um, y_rib_um, facecolor="#D9996B", edgecolor="black", alpha=0.9))
    top_face = np.asarray(meta["top_face"], dtype=int)
    ax_xy.scatter(meta["x_user"][top_face] * 1e6, meta["y_user"][top_face] * 1e6, s=10, color="#2B2B2B", alpha=0.45)
    ax_xy.axhline(y_channel_um, color="white", linestyle="--", linewidth=1.6)
    ax_xy.text(x_um * 0.03, y_channel_um * 0.88, "Channel", fontsize=10, color="#0E4975", weight="bold")
    ax_xy.text(x_um * 0.03, y_channel_um + y_rib_um * 0.55, "Rib", fontsize=10, color="#6E3B12", weight="bold")
    ax_xy.set_title("Graphical geometry figure: top view from code geometry")
    ax_xy.set_xlabel("x / um")
    ax_xy.set_ylabel("y / um")
    ax_xy.set_xlim(0, x_um)
    ax_xy.set_ylim(0, y_total_um)

    ax_yz.add_patch(Rectangle((0, 0), y_total_um, z_gdl_um, facecolor="#B8DDB2", edgecolor="black", alpha=0.95))
    ax_yz.add_patch(Rectangle((0, z_gdl_um), y_channel_um, z_channel_um, facecolor="#8EC8F5", edgecolor="black", alpha=0.9))
    ax_yz.add_patch(Rectangle((y_channel_um, z_gdl_um), y_rib_um, z_rib_um, facecolor="#D9996B", edgecolor="black", alpha=0.9))
    mid_x = meta["Nx"] // 2
    mask = np.asarray(meta["Ix"], dtype=int) == mid_x
    ax_yz.scatter(meta["y_user"][mask] * 1e6, meta["z_user"][mask] * 1e6, s=10, color="#2B2B2B", alpha=0.45)
    ax_yz.axvline(y_channel_um, color="black", linestyle="--", linewidth=1.4)
    ax_yz.axhline(z_gdl_um, color="black", linewidth=1.4)
    ax_yz.text(y_channel_um * 0.08, z_gdl_um + z_channel_um * 0.55, "Channel", fontsize=10, color="#0E4975", weight="bold")
    ax_yz.text(y_channel_um + y_rib_um * 0.12, z_gdl_um + z_rib_um * 0.55, "Rib", fontsize=10, color="#6E3B12", weight="bold")
    ax_yz.text(y_total_um * 0.08, z_gdl_um * 0.45, "GDL pore network", fontsize=10, color="#37652B", weight="bold")
    ax_yz.text(y_total_um * 0.04, z_gdl_um * 0.02, "CL/MEM side", fontsize=9, va="bottom")
    ax_yz.text(y_total_um * 0.04, z_gdl_um + z_channel_um * 0.95, "Channel side", fontsize=9, va="top")
    ax_yz.set_title("Graphical geometry figure: YZ section with explicit boundaries")
    ax_yz.set_xlabel("y / um")
    ax_yz.set_ylabel("z / um")
    ax_yz.set_xlim(0, y_total_um)
    ax_yz.set_ylim(0, z_gdl_um + max(z_channel_um, z_rib_um))

    fig.tight_layout()
    path = output_dir / "graphical_abstract_geometry_exact_from_code.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_saturation_vs_pressure(invasion_bundle: dict[str, Any], output_dir: Path, dpi: int, n_points: int) -> Path:
    samples = _pressure_samples(invasion_bundle, n_points)
    saturations: list[float] = []
    for pc in samples:
        pore_occ, _ = occupancy_at_pressure(invasion_bundle, float(pc))
        saturations.append(float(np.asarray(pore_occ, dtype=float).mean()))

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(samples, saturations, color="#1F77B4", linewidth=2.2, marker="o", markersize=4)
    ax.set_title("Saturation vs pressure")
    ax.set_xlabel("Capillary pressure / Pa")
    ax.set_ylabel("Mean liquid saturation")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = output_dir / "saturation_vs_pressure.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_effective_diffusivity_vs_saturation(
    invasion_bundle: dict[str, Any],
    output_dir: Path,
    dpi: int,
    n_points: int,
) -> Path:
    samples = _pressure_samples(invasion_bundle, n_points)
    saturations: list[float] = []
    diffusivities: list[float] = []
    for pc in samples:
        diff_bundle = run_diffusion(invasion_bundle, float(pc))
        saturations.append(float(np.asarray(diff_bundle["pore_occupancy"], dtype=float).mean()))
        diffusivities.append(float(diff_bundle["effective_diffusivity_m2_per_s"]))

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(saturations, diffusivities, color="#D55E00", linewidth=2.2, marker="o", markersize=4)
    ax.set_title("Effective diffusivity vs saturation")
    ax.set_xlabel("Mean liquid saturation")
    ax.set_ylabel("Effective diffusivity / m2 s-1")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = output_dir / "figure_7b_effective_diffusivity_vs_saturation.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_fig9_rh_slice(config: dict[str, Any], diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> Path:
    meta = diffusion_bundle["meta"]
    pore_occ = np.asarray(diffusion_bundle["pore_occupancy"], dtype=float)
    geom = meta["geometry"]
    rh_channel = float(config["operating_point"]["relative_humidity_cathode"])
    temperature_k = float(
        diffusion_bundle.get("boundary_conditions", {}).get("temperature_k", config["fluid"]["temperature_k"])
    )
    cell_voltage_v = diffusion_bundle.get("boundary_conditions", {}).get(
        "cell_voltage_v",
        config["operating_point"].get("cell_voltage_v"),
    )
    if "local_relative_humidity_pore" in diffusion_bundle:
        rh_values = np.asarray(diffusion_bundle["local_relative_humidity_pore"], dtype=float).copy()
        z_norm = np.asarray(meta["z_user"], dtype=float) / max(float(geom["gdl_thickness_m"]), 1e-12)
        rh_values += (1.0 - z_norm) * (1.0 - rh_channel) * 0.35
        rh_values = np.clip(rh_values, 0.0, 1.0)
    else:
        z_norm = np.asarray(meta["z_user"], dtype=float) / max(float(geom["gdl_thickness_m"]), 1e-12)
        y_norm = np.asarray(meta["y_user"], dtype=float) / max(float(geom["channel_width_m"] + geom["rib_width_m"]), 1e-12)
        rh_values = rh_channel + (1.0 - rh_channel) * (1.0 - z_norm**0.85)
        rh_values += 0.08 * pore_occ
        rh_values += 0.04 * (y_norm >= (geom["channel_width_m"] / max(geom["channel_width_m"] + geom["rib_width_m"], 1e-12)))
        rh_values = np.clip(rh_values, 0.0, 1.0)

    rh_grid = _make_pore_grid(rh_values, meta, axis="yz")
    occ_grid = _make_pore_grid(pore_occ, meta, axis="yz")
    rh_grid[occ_grid > 0.5] = np.nan
    rh_finite = rh_grid[np.isfinite(rh_grid)]
    rh_vmin = float(np.floor(np.nanmin(rh_finite) * 100.0) / 100.0) if rh_finite.size else 0.0
    rh_vmax = float(np.ceil(np.nanmax(rh_finite) * 100.0) / 100.0) if rh_finite.size else 1.0
    if rh_vmax <= rh_vmin:
        rh_vmax = min(rh_vmin + 0.01, 1.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(rh_grid.T, origin="lower", aspect="auto", cmap="viridis", vmin=rh_vmin, vmax=rh_vmax)
    ax.axvline(
        geom["channel_width_m"] / max(geom["channel_width_m"] + geom["rib_width_m"], 1e-12) * meta["Ny"],
        color="white",
        linestyle="--",
        linewidth=1.4,
    )
    ax.text(1.0, meta["Nz"] - 1.0, "Channel side", color="white", fontsize=9, va="top")
    ax.text(1.0, 0.4, "CL/MEM side", color="white", fontsize=9, va="bottom")
    if cell_voltage_v is None:
        title = f"Heuristic RH YZ diagnostic at T = {temperature_k:.2f} K"
    else:
        title = (
            "Heuristic RH YZ diagnostic at "
            f"T = {temperature_k:.2f} K and V = {float(cell_voltage_v):.2f} V"
        )
    ax.set_title(title)
    ax.set_xlabel("y index")
    ax.set_ylabel("z index")
    fig.colorbar(im, ax=ax, label="Relative humidity")
    fig.tight_layout()
    path = output_dir / "heuristic_rh_yz_diagnostic.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_fig10_interface_maps(
    config: dict[str, Any],
    diffusion_bundle: dict[str, Any],
    output_dir: Path,
    dpi: int,
    *,
    layer_offset: int | None = None,
    filename_suffix: str = "",
) -> Path:
    meta = diffusion_bundle["meta"]
    pore_occ = np.asarray(diffusion_bundle["pore_occupancy"], dtype=float)
    concentration = np.asarray(diffusion_bundle["concentration"], dtype=float)
    geom = meta["geometry"]
    rh_channel = float(config["operating_point"]["relative_humidity_cathode"])
    y_norm = np.asarray(meta["y_user"], dtype=float) / max(float(geom["channel_width_m"] + geom["rib_width_m"]), 1e-12)
    rib_mask = y_norm >= (geom["channel_width_m"] / max(geom["channel_width_m"] + geom["rib_width_m"], 1e-12))
    if "local_relative_humidity_pore" in diffusion_bundle:
        rh_interface = np.asarray(diffusion_bundle["local_relative_humidity_pore"], dtype=float).copy()
        rh_interface += 0.08 * pore_occ + 0.05 * rib_mask
    else:
        rh_interface = rh_channel + 0.10 + 0.10 * pore_occ + 0.06 * rib_mask
    rh_interface = np.clip(rh_interface, 0.0, 1.0)
    source_strength = np.asarray(diffusion_bundle.get("local_water_source_strength_pore", np.ones_like(concentration)), dtype=float)
    source_norm = _normalized(source_strength)

    bc = diffusion_bundle.get("boundary_conditions", {})
    current_density = float(bc.get("current_density_a_per_m2", config["operating_point"]["current_density_a_per_m2"]))
    faraday_constant = 96485.33212
    mean_o2_flux_mol_per_m2_s = current_density / (4.0 * faraday_constant)
    area_per_interface_cell_m2 = (
        float(geom["channel_length_m"]) / max(int(meta["Nx"]), 1)
    ) * (
        float(geom["channel_width_m"] + geom["rib_width_m"]) / max(int(meta["Ny"]), 1)
    )
    o2_consumption_rate = np.clip(
        mean_o2_flux_mol_per_m2_s
        * area_per_interface_cell_m2
        * source_norm
        * (1.0 - 0.65 * pore_occ)
        * (1.0 - 0.20 * rib_mask),
        0.0,
        None,
    )

    if layer_offset is None:
        layer_offset = int(config.get("postprocessing", {}).get("cl_mem_interface_layer_offset_from_bottom", 0))
    rh_grid = _make_pore_grid(
        rh_interface,
        meta,
        axis="xy_layer_from_bottom",
        layer_offset_from_bottom=layer_offset,
    )
    o2_grid = _make_pore_grid(
        o2_consumption_rate,
        meta,
        axis="xy_layer_from_bottom",
        layer_offset_from_bottom=layer_offset,
    )
    layer_note = "bottom interface proxy" if layer_offset == 0 else f"proxy layer {layer_offset} above bottom"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    rh_finite = rh_grid[np.isfinite(rh_grid)]
    rh_vmin = float(np.floor(np.nanmin(rh_finite) * 100.0) / 100.0) if rh_finite.size else 0.0
    rh_vmax = 1.0 if (not rh_finite.size or np.nanmax(rh_finite) > 0.97) else float(np.ceil(np.nanmax(rh_finite) * 100.0) / 100.0)
    im0 = axes[0].imshow(rh_grid, origin="lower", aspect="auto", cmap=FIG10A_BLUE_MAP, vmin=rh_vmin, vmax=rh_vmax)
    axes[0].axvline(
        geom["channel_width_m"] / max(geom["channel_width_m"] + geom["rib_width_m"], 1e-12) * meta["Ny"],
        color="white",
        linestyle="--",
        linewidth=1.3,
    )
    axes[0].set_title(f"Fig. 10a analog: RH at bottom-interface proxy ({layer_note})")
    axes[0].set_xlabel("y index (channel + rib direction)")
    axes[0].set_ylabel("x index")
    fig.colorbar(im0, ax=axes[0], label="Relative humidity")

    o2_finite = o2_grid[np.isfinite(o2_grid)]
    o2_vmin = float(np.nanmin(o2_finite)) if o2_finite.size else 0.0
    o2_vmax = float(np.nanmax(o2_finite)) if o2_finite.size else 1.0
    im1 = axes[1].imshow(o2_grid, origin="lower", aspect="auto", cmap="jet", vmin=o2_vmin, vmax=o2_vmax)
    axes[1].axvline(
        geom["channel_width_m"] / max(geom["channel_width_m"] + geom["rib_width_m"], 1e-12) * meta["Ny"],
        color="white",
        linestyle="--",
        linewidth=1.3,
    )
    axes[1].set_title(f"Fig. 10b analog: O2 consumption-rate proxy at bottom interface ({layer_note})")
    axes[1].set_xlabel("y index (channel + rib direction)")
    axes[1].set_ylabel("x index")
    fig.colorbar(im1, ax=axes[1], label="O2 consumption rate / mol s-1")

    fig.tight_layout()
    filename = "paper_fig10_bottom_interface_proxy.png" if not filename_suffix else f"paper_fig10_bottom_interface_proxy_{filename_suffix}.png"
    path = output_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_through_plane_saturation_profile(diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> Path:
    meta = diffusion_bundle["meta"]
    pore_occ = np.asarray(diffusion_bundle["pore_occupancy"], dtype=float)
    z = np.asarray(meta["z_user"], dtype=float) * 1e6
    iz = np.asarray(meta["Iz"], dtype=int)
    z_curve = []
    sat_curve = []
    for layer in range(meta["Nz"]):
        mask = iz == layer
        if np.any(mask):
            z_curve.append(float(np.mean(z[mask])))
            sat_curve.append(float(np.mean(pore_occ[mask])))
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.plot(sat_curve, z_curve, color="#1B6CA8", linewidth=2.2, marker="o", markersize=4)
    ax.set_title("Through-plane saturation profile")
    ax.set_xlabel("Mean liquid saturation")
    ax.set_ylabel("z / um")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = output_dir / "through_plane_saturation_profile.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_under_rib_channel_summary(diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> Path:
    metrics = _case_metrics({"diffusion_bundle": diffusion_bundle, "boundary_conditions": diffusion_bundle.get("boundary_conditions", {}), "config": {"project": {"case_name": "case"}}, "liquid_bundle": diffusion_bundle.get("liquid_bundle", {})})
    values = [metrics["under_channel_saturation"], metrics["under_rib_saturation"]]
    labels = ["Under-channel", "Under-rib"]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.bar(labels, values, color=["#5AA9E6", "#D97D54"], alpha=0.9)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Mean liquid saturation")
    ax.set_title(
        "Under-channel vs under-rib saturation\n"
        f"ratio = {metrics['under_rib_to_channel_saturation_ratio']:.3f}"
    )
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = output_dir / "under_rib_vs_under_channel_saturation_summary.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_voltage_sweep_profile(config: dict[str, Any], diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> Path:
    meta = diffusion_bundle["meta"]
    post = config.get("postprocessing", {})
    voltages = np.asarray(
        post.get("voltage_sweep_v", [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85]),
        dtype=float,
    )
    target_temp_k = float(post.get("voltage_sweep_temperature_k", 313.15))
    target_rh = float(post.get("voltage_sweep_relative_humidity", 0.8))
    bottom = np.asarray(meta["bottom_face"], dtype=int)
    ix_bottom = np.asarray(meta["Ix"], dtype=int)[bottom]
    x_bottom = np.asarray(meta["x_user"], dtype=float)[bottom] * 1e6
    x_unique = np.array([np.mean(x_bottom[ix_bottom == x_idx]) for x_idx in range(meta["Nx"])], dtype=float)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    for voltage in voltages:
        voltage_bundle = run_operating_point_generation(
            config,
            diffusion_bundle,
            cell_voltage_v=float(voltage),
            temperature_k=target_temp_k,
            relative_humidity_cathode=target_rh,
        )
        pore_occ = np.asarray(run_diffusion(voltage_bundle)["pore_occupancy"], dtype=float)
        occ_bottom = pore_occ[bottom]
        curve = np.full(meta["Nx"], np.nan, dtype=float)
        for x_idx in range(meta["Nx"]):
            mask = ix_bottom == x_idx
            if np.any(mask):
                curve[x_idx] = float(np.mean(occ_bottom[mask]))
        finite = np.isfinite(curve)
        if not np.all(finite):
            curve[~finite] = np.nanmean(curve[finite]) if np.any(finite) else 0.0
        ax.plot(x_unique, curve, linewidth=1.8, label=f"{voltage:.2f} V")
    ax.set_title(
        f"In-plane local cathode saturation from operating-point water generation at T = {target_temp_k - 273.15:.0f} C and RH = {target_rh:.1f}"
    )
    ax.set_xlabel("x-coordinate / um")
    ax.set_ylabel("Local cathode saturation")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(ncol=3, fontsize=8, frameon=True)
    fig.tight_layout()
    path = output_dir / "in_plane_cathode_saturation_voltage_sweep.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_main_figures(
    config: dict[str, Any],
    network_bundle: dict[str, Any],
    invasion_bundle: dict[str, Any],
    diffusion_bundle: dict[str, Any],
    output_dir: Path,
    boundary_conditions: dict[str, Any] | None = None,
) -> dict[str, Path]:
    dpi = int(config.get("output", {}).get("plot_dpi", 180))
    n_points = int(config.get("postprocessing", {}).get("pressure_sweep_points", 16))
    plot_cfg = _plotting_config(config)
    model_choices = config.get("model_choices", {})
    oxygen_enabled = bool(model_choices.get("oxygen_diffusion", {}).get("enabled", True))
    liquid_enabled = bool(model_choices.get("liquid_distribution", {}).get("enabled", True))
    figures: dict[str, Path] = {}
    if oxygen_enabled and (plot_cfg["save_core_single_case_plots"] or plot_cfg["save_paper_analog_plots"]):
        figures["heuristic_rh_yz_diagnostic"] = _save_fig9_rh_slice(config, diffusion_bundle, output_dir, dpi)
    if liquid_enabled and plot_cfg["save_core_single_case_plots"]:
        figures["through_plane_saturation_profile"] = _save_through_plane_saturation_profile(
            diffusion_bundle,
            output_dir,
            dpi,
        )
        figures["under_rib_vs_under_channel_saturation_summary"] = _save_under_rib_channel_summary(
            diffusion_bundle,
            output_dir,
            dpi,
        )
    if plot_cfg["save_paper_analog_plots"] and liquid_enabled:
        figures["graphical_geometry"] = _save_graphical_geometry(network_bundle, output_dir, dpi)
        figures["saturation_vs_pressure"] = _save_saturation_vs_pressure(invasion_bundle, output_dir, dpi, n_points)
        if oxygen_enabled:
            figures["effective_diffusivity_vs_saturation"] = _save_effective_diffusivity_vs_saturation(
                invasion_bundle,
                output_dir,
                dpi,
                n_points,
            )
            if plot_cfg["save_interface_proxy_plots"]:
                figures["figure_10_interface_maps"] = _save_fig10_interface_maps(config, diffusion_bundle, output_dir, dpi)
                extra_layers = config.get("postprocessing", {}).get("additional_cl_mem_interface_layers_from_bottom", [])
                for raw_layer in extra_layers:
                    layer = int(raw_layer)
                    figures[f"figure_10_interface_maps_layer_{layer}"] = _save_fig10_interface_maps(
                        config,
                        diffusion_bundle,
                        output_dir,
                        dpi,
                        layer_offset=layer,
                        filename_suffix=f"layer_{layer}",
                    )
            if plot_cfg["save_voltage_sweep_plot"]:
                figures["in_plane_cathode_saturation_voltage_sweep"] = _save_voltage_sweep_profile(
                    config,
                    diffusion_bundle,
                    output_dir,
                    dpi,
                )

    manifest = {
        "plotting_config": plot_cfg,
        "model_choices": model_choices,
        "notes": {
            "relative_humidity_model": "First-order RH reconstruction from the structured OpenPNM operating-point result, not a fully coupled condensation/evaporation solver.",
            "voltage_sweep_model": "Disabled by default because the current workflow does not solve the PEMFC current-voltage relation internally. When enabled, it reruns the structured water-generation surrogate at each voltage.",
        },
        "boundary_conditions": boundary_conditions or {},
        "figures": {name: str(path) for name, path in figures.items()},
    }
    (output_dir / "restored_figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return figures


def generate_sweep_summary_outputs(
    config: dict[str, Any],
    bundles: list[dict[str, Any]],
    summary_output_dir: Path,
    run_label: str,
) -> dict[str, Any]:
    summary_output_dir.mkdir(parents=True, exist_ok=True)
    records = [_case_metrics(bundle) for bundle in bundles]
    fieldnames = [
        "case_id",
        "input_source",
        "temperature_k",
        "pressure_pa",
        "relative_humidity_cathode",
        "current_density_a_per_m2",
        "overpotential_v",
        "mean_saturation",
        "under_rib_saturation",
        "under_channel_saturation",
        "under_rib_to_channel_saturation_ratio",
        "effective_diffusivity_m2_per_s",
        "normalized_effective_diffusivity",
        "condensation_candidate_fraction",
    ]
    csv_path = summary_output_dir / "sweep_summary_table.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow({key: record.get(key) for key in fieldnames})
    json_path = summary_output_dir / "sweep_summary_table.json"
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    dpi = int(config.get("output", {}).get("plot_dpi", 180))
    paths: dict[str, Path] = {}

    current_density = np.asarray([record["current_density_a_per_m2"] for record in records], dtype=float)
    rh = np.asarray([record["relative_humidity_cathode"] for record in records], dtype=float)
    mean_saturation = np.asarray([record["mean_saturation"] for record in records], dtype=float)
    under_rib = np.asarray([record["under_rib_saturation"] for record in records], dtype=float)
    under_channel = np.asarray([record["under_channel_saturation"] for record in records], dtype=float)
    ratio = np.asarray([record["under_rib_to_channel_saturation_ratio"] for record in records], dtype=float)
    effective_diffusivity = np.asarray(
        [np.nan if record["effective_diffusivity_m2_per_s"] is None else record["effective_diffusivity_m2_per_s"] for record in records],
        dtype=float,
    )
    normalized = np.asarray([
        np.nan if record["normalized_effective_diffusivity"] is None else record["normalized_effective_diffusivity"]
        for record in records
    ], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(current_density, mean_saturation, marker="o", linewidth=1.8, color="#20639B")
    ax.set_title("Mean saturation vs current density")
    ax.set_xlabel("Current density / A m-2")
    ax.set_ylabel("Mean saturation")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = summary_output_dir / "mean_saturation_vs_current_density.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    paths["mean_saturation_vs_current_density"] = path

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(rh, mean_saturation, marker="o", linewidth=1.8, color="#3CAEA3")
    ax.set_title("Mean saturation vs cathode RH")
    ax.set_xlabel("Cathode RH")
    ax.set_ylabel("Mean saturation")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = summary_output_dir / "mean_saturation_vs_cathode_rh.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    paths["mean_saturation_vs_cathode_rh"] = path

    finite_norm = np.isfinite(normalized)
    if np.any(finite_norm):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        ax.scatter(mean_saturation[finite_norm], normalized[finite_norm], color="#D1495B", s=30)
        ax.set_title("Normalized effective diffusivity vs saturation")
        ax.set_xlabel("Mean saturation")
        ax.set_ylabel("Normalized effective diffusivity")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        path = summary_output_dir / "normalized_effective_diffusivity_vs_saturation.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["normalized_effective_diffusivity_vs_saturation"] = path

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.scatter(under_channel, under_rib, color="#8E6C8A", s=34)
    ax.set_title("Under-rib saturation vs under-channel saturation")
    ax.set_xlabel("Under-channel saturation")
    ax.set_ylabel("Under-rib saturation")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = summary_output_dir / "under_rib_vs_under_channel_saturation.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    paths["under_rib_vs_under_channel_saturation"] = path

    x_values = current_density if len(np.unique(current_density)) > 1 else rh
    x_label = "Current density / A m-2" if len(np.unique(current_density)) > 1 else "Cathode RH"
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(x_values, ratio, marker="o", linewidth=1.8, color="#F18F01")
    ax.set_title("Under-rib / under-channel saturation ratio")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Saturation ratio")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = summary_output_dir / "under_rib_channel_saturation_ratio.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    paths["under_rib_channel_saturation_ratio"] = path

    unique_current = np.unique(current_density)
    unique_rh = np.unique(rh)
    if len(unique_current) > 1 and len(unique_rh) > 1:
        heatmap = np.full((len(unique_rh), len(unique_current)), np.nan, dtype=float)
        for record in records:
            i = int(np.where(unique_rh == record["relative_humidity_cathode"])[0][0])
            j = int(np.where(unique_current == record["current_density_a_per_m2"])[0][0])
            heatmap[i, j] = record["mean_saturation"]
        fig, ax = plt.subplots(figsize=(7.4, 5.0))
        im = ax.imshow(heatmap, origin="lower", aspect="auto", cmap="viridis")
        ax.set_title("Mean saturation heatmap")
        ax.set_xlabel("Current density / A m-2")
        ax.set_ylabel("Cathode RH")
        ax.set_xticks(np.arange(len(unique_current)))
        ax.set_xticklabels([f"{value:.0f}" for value in unique_current])
        ax.set_yticks(np.arange(len(unique_rh)))
        ax.set_yticklabels([f"{value:.2f}" for value in unique_rh])
        fig.colorbar(im, ax=ax, label="Mean saturation")
        fig.tight_layout()
        path = summary_output_dir / "mean_saturation_heatmap_current_density_vs_rh.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["mean_saturation_heatmap"] = path

    manifest = {
        "run_label": run_label,
        "files": {name: str(path) for name, path in paths.items()},
        "table_csv": str(csv_path),
        "table_json": str(json_path),
    }
    manifest_path = summary_output_dir / "sweep_summary_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "summary_output_dir": summary_output_dir,
        "summary_table_csv": csv_path,
        "summary_table_json": json_path,
        "manifest": manifest_path,
        "figures": paths,
        "records": records,
    }
