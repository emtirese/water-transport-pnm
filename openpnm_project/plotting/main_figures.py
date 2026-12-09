from __future__ import annotations

import csv
import gc
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import BoundaryNorm, Colormap, LinearSegmentedColormap, ListedColormap, Normalize, to_rgba
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from ..steps.diffusion import occupancy_at_pressure, run_diffusion
from ..steps.operating_point_generation import run_operating_point_generation
from .reduced_network_diagnostics import plot_reduced_network_diagnostics
from .output_routing import get_plot_output_dirs


# Blue -> white -> red colormap retained for reduced-route visual continuity.
# Reduced plots determine their numerical limits from their own fields.
AGHIGHI_PAPER_COLORMAP = LinearSegmentedColormap.from_list(
    "aghighi_paper_blue_white_red",
    ["#173fbd", "#6f9fe8", "#f4f4f4", "#f0a26b", "#b2172b"],
)

# Common reduced-process convention: blue is low and red is high.  The
# diverging counterpart has an explicit white zero, for signed pore fields.
SEQUENTIAL_BLUE_RED = LinearSegmentedColormap.from_list(
    "reduced_sequential_blue_red", ["#1a4f9f", "#5f9fe0", "#e6aa87", "#b21f2d"]
)
DIVERGING_BLUE_WHITE_RED = LinearSegmentedColormap.from_list(
    "reduced_diverging_blue_white_red", ["#1a4f9f", "#79aee3", "#f7f7f7", "#e69a78", "#b21f2d"]
)
RH_SUPERSATURATED_COLOR = "#ff00ff"
RH_SUPERSATURATION_MAX = 1.35
RH_SUPERSATURATION_GRADIENT = LinearSegmentedColormap.from_list(
    "rh_supersaturation_pink_magenta", ["#ffe4f2", "#f5a5d9", "#df56ba", "#ab168e", "#5a0049"], N=4096
)


class _RelativeHumidityPiecewiseColormap(Colormap):
    """Retain the existing below-unity map and grade supersaturation."""

    def __init__(self, transition: float) -> None:
        super().__init__("relative_humidity_blue_red_magenta", N=256)
        self.transition = float(transition)

    def __call__(self, X: Any, alpha: float | None = None, bytes: bool = False) -> Any:
        values = np.ma.asarray(X)
        scaled = np.clip(np.asarray(values, dtype=float) / self.transition, 0.0, 1.0)
        rgba = np.array(SEQUENTIAL_BLUE_RED(scaled, alpha=alpha, bytes=bytes), copy=True)
        supersaturated = np.asarray(values, dtype=float) > self.transition
        gradient_position = (np.asarray(values, dtype=float) - self.transition) / (1.0 - self.transition)
        gradient = RH_SUPERSATURATION_GRADIENT(np.clip(gradient_position, 0, 1), alpha=alpha, bytes=bytes)
        rgba = np.where(np.expand_dims(supersaturated, -1), gradient, rgba)
        return rgba


def _relative_humidity_colorbar_mappable(vmin: float, vmax: float) -> ScalarMappable:
    """Preserve the sub-saturation scale; show 1–1.35 with a graded band."""
    if vmax <= 1.0:
        return ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=SEQUENTIAL_BLUE_RED)
    vmin = min(vmin, 1.0 - 1e-9)
    upper = RH_SUPERSATURATION_MAX
    transition = (1.0 - vmin) / (upper - vmin)
    return ScalarMappable(
        norm=Normalize(vmin=vmin, vmax=upper, clip=False),
        cmap=_RelativeHumidityPiecewiseColormap(transition),
    )


def _relative_humidity_colorbar_ticks(vmin: float, vmax: float, default_ticks: np.ndarray) -> np.ndarray:
    """Keep continuous-range ticks through RH=1 and one true upper endpoint."""
    ticks = np.asarray(default_ticks, dtype=float)
    ticks = ticks[(ticks >= vmin) & (ticks <= 1.0)]
    return np.unique(np.r_[ticks, 1.0, 1.1, 1.2, 1.3, RH_SUPERSATURATION_MAX]) if vmax > 1 else ticks


def _save_reduced_png(fig: plt.Figure, path: Path, dpi: int) -> Path:
    """Save one reduced-route PNG without a second tight-layout render pass.

    Reduced figures already use ``constrained_layout``.  Avoiding
    ``bbox_inches='tight'`` keeps the rendering footprint bounded for the
    normal single-case plot set; it does not alter plotted data or physics.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    gc.collect()
    return path


def _add_matched_scalar_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    mappable: Any,
    label: str,
    *,
    width: str = "2.8%",
    x_offset: float = 1.035,
    extend: str = "neither",
) -> Any:
    """Add a scalar colorbar exactly aligned to the physical plot box.

    The inset is anchored in axes coordinates: its lower and upper edges are
    therefore the same as the equal-aspect pore-network axes, independent of
    the unused white space above and below the shallow YZ domain.
    """
    cax = inset_axes(
        ax,
        width=width,
        height="100%",
        loc="lower left",
        bbox_to_anchor=(x_offset, 0.0, 1.0, 1.0),
        bbox_transform=ax.transAxes,
        borderpad=0.0,
    )
    colorbar = fig.colorbar(mappable, cax=cax, extend=extend)
    colorbar.set_label(label)
    return colorbar


def _plotting_config(config: dict[str, Any]) -> dict[str, bool]:
    defaults = {
        "fast_diagnostics_only": False,
        "save_core_single_case_plots": True,
        "save_debug_geometry_plots": False,
        "save_paper_analog_plots": True,
        "save_animation": False,
        "save_sweep_summary_plots": True,
        "save_fig6b_style_plots": True,
        "save_fig8_analog_plots": False,
        "save_vtk_fields": False,
        "save_all_case_spatial_plots_in_sweep": False,
    }
    return {**defaults, **dict(config.get("plotting", {}))}


def _is_reduced_aghighi_2017(config: dict[str, Any]) -> bool:
    """Whether plotting must follow the dry/Step-7 reduced-model policy."""
    return str(config.get("liquid_model", {}).get("active_mode", "")).strip() == "reduced_aghighi_2017"


def _active_pore_liquid_saturation(diffusion_bundle: dict[str, Any]) -> np.ndarray:
    """Return the Step-7.5 saturation field, with legacy occupancy as fallback."""
    phase_state = dict(diffusion_bundle.get("phase_state", {}))
    return np.asarray(
        phase_state.get("pore_liquid_saturation", diffusion_bundle["pore_occupancy"]), dtype=float
    )


def _fast_diagnostics_payload(diffusion_bundle: dict[str, Any]) -> dict[str, Any]:
    """Return auditable quantities for the inexpensive single-case diagnostic run."""
    heat = dict(diffusion_bundle.get("heat_transfer", {}))
    vapor = dict(diffusion_bundle.get("vapor_diffusion", {}))
    op_gen = dict(diffusion_bundle.get("operating_point_generation", {}))
    phase_state = dict(diffusion_bundle.get("phase_state", {}))
    cluster = dict(diffusion_bundle.get("reversible_clusters", {}))
    phase_state = dict(diffusion_bundle.get("phase_state", {}))
    pore_occ = np.asarray(
        phase_state.get("pore_liquid_saturation", diffusion_bundle["pore_occupancy"]), dtype=float
    )
    generated = vapor.get("generated_water_rate_mol_per_s")
    if generated is None and op_gen.get("generated_water_mol") is not None:
        generated = float(op_gen["generated_water_mol"]) / max(float(op_gen.get("pseudo_time_s", 1.0)), 1e-30)
    outlet = vapor.get("vapor_outlet_rate_mol_per_s")
    condensed = vapor.get("total_condensation_rate_mol_per_s")
    phase_error = vapor.get("phase_change_mass_balance_error_mol_per_s")
    return {
        "water_balance": {
            "transport_mode": vapor.get("mode"),
            "water_balance_available": vapor.get("vapor_outlet_rate_mol_per_s") is not None,
            "generated_water_rate_mol_per_s": generated,
            "vapor_outlet_rate_mol_per_s": outlet,
            "condensation_rate_mol_per_s": condensed,
            "phase_change_mass_balance_error_mol_per_s": phase_error,
            "phase_change_mass_balance_converged": vapor.get("phase_change_mass_balance_converged"),
        },
        "liquid_state": {
            "mean_pore_saturation": float(np.mean(pore_occ)),
            "min_pore_saturation": float(np.min(pore_occ)),
            "max_pore_saturation": float(np.max(pore_occ)),
            "selected_pore_count": op_gen.get("selected_pore_count"),
            "selected_throat_count": op_gen.get("selected_throat_count"),
            "step_5a_nucleation_candidate_count": phase_state.get("nucleation_candidate_count"),
            "step_5a_nucleation_seed_count": phase_state.get("nucleation_seed_count"),
            "step_5a_interface_pore_count": phase_state.get("gas_liquid_interface_pore_count"),
            "step_5a_interface_throat_count": phase_state.get("gas_liquid_interface_throat_count"),
            "step_5a_initial_liquid_volume_m3": phase_state.get("initial_liquid_volume_m3"),
            "step_6_cluster_count": cluster.get("cluster_count"),
            "step_6_cluster_volume_balance_error_m3": cluster.get("cluster_volume_balance_error_m3"),
        },
        "thermal_state": {
            "applied_heat_flux_w_per_m2": heat.get("heat_flux_w_per_m2"),
            "temperature_min_k": heat.get("temperature_min_k"),
            "temperature_max_k": heat.get("temperature_max_k"),
            "applied_heat_rate_w": heat.get("applied_heat_rate_w"),
            "top_heat_removal_rate_w": heat.get("top_heat_removal_rate_w"),
            "energy_balance_residual_w": heat.get("energy_balance_residual_w"),
            "energy_balance_relative_residual": heat.get("energy_balance_relative_residual"),
            "energy_balance_converged": heat.get("energy_balance_converged"),
            "energy_balance_available": bool(heat.get("energy_balance_available", False)),
            "energy_balance_note": heat.get("energy_balance_note"),
        },
    }


def _fast_diagnostic_fields(diffusion_bundle: dict[str, Any]) -> dict[str, np.ndarray]:
    n_pores = diffusion_bundle["network"].Np
    heat = dict(diffusion_bundle.get("heat_transfer", {}))
    vapor = dict(diffusion_bundle.get("vapor_diffusion", {}))
    rh_bundle = dict(diffusion_bundle.get("relative_humidity", {}))
    phase_state = dict(diffusion_bundle.get("phase_state", {}))
    rh = rh_bundle.get("pore_relative_humidity", diffusion_bundle.get("local_relative_humidity_pore"))
    if rh is None:
        rh = np.full(n_pores, np.nan, dtype=float)
    return {
        "saturation": np.asarray(
            phase_state.get("pore_liquid_saturation", diffusion_bundle["pore_occupancy"]), dtype=float
        ),
        "temperature_k": np.asarray(heat.get("pore_temperature_k", np.full(n_pores, np.nan)), dtype=float),
        "relative_humidity": np.asarray(rh, dtype=float),
        "phase_change_rate_mol_per_s": np.asarray(
            vapor.get("pore.condensation_rate_mol_per_s", np.zeros(n_pores)), dtype=float
        ),
        "gas_liquid_interface": np.asarray(
            phase_state.get("pore_gas_liquid_interface_mask", np.zeros(n_pores)), dtype=float
        ),
    }


def _save_fast_diagnostic_field_maps(diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> Path:
    meta = diffusion_bundle["meta"]
    geom = meta["geometry"]
    fields = _fast_diagnostic_fields(diffusion_bundle)
    panels = [
        ("Step 7.5 persistent liquid saturation", fields["saturation"], "Blues", "Saturation", 0.0, 1.0),
        ("Pore temperature", fields["temperature_k"], "inferno", "Temperature / K", None, None),
        ("Relative humidity", fields["relative_humidity"], "viridis", "RH / -", 0.0, None),
        ("Step 5a gas-liquid interface (gas side)", fields["gas_liquid_interface"], "Greens", "Interface mask / -", 0.0, 1.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
    left_channel_width = float(geom.get("channel_left_width_m", geom["channel_width_m"]))
    rib_width = float(geom["rib_width_m"])
    split_indices = (
        left_channel_width / max(float(geom["channel_length_m"]), 1e-12) * meta["Ny"],
        (left_channel_width + rib_width) / max(float(geom["channel_length_m"]), 1e-12) * meta["Ny"],
    )
    for ax, (title, values, cmap, label, vmin, vmax) in zip(axes.flat, panels):
        grid = _make_pore_grid(values, meta, axis="yz").T
        finite = grid[np.isfinite(grid)]
        if vmin is None and finite.size:
            vmin = float(np.nanmin(finite))
        if vmax is None and finite.size:
            vmax = float(np.nanmax(finite))
        if title == "Pore temperature" and vmin is not None and vmax is not None and np.isclose(vmax, vmin):
            vmin -= 0.5
            vmax += 0.5
        if vmax is not None and vmin is not None and vmax <= vmin:
            vmax = vmin + 1e-12
        image = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        for split_index in split_indices:
            ax.axvline(split_index, color="white", linestyle="--", linewidth=1.1)
        ax.set_title(title)
        ax.set_xlabel("y index (channel | rib | channel)")
        ax.set_ylabel("z index (CL/GDL to top)")
        fig.colorbar(image, ax=ax, label=label)
    path = output_dir / "fast_diagnostics_fields_yz.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_fast_diagnostic_profiles(diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> Path:
    meta = diffusion_bundle["meta"]
    geom = meta["geometry"]
    fields = _fast_diagnostic_fields(diffusion_bundle)
    iz = np.asarray(meta["Iz"], dtype=int)
    y = np.asarray(meta["y_user"], dtype=float)
    z = np.asarray(meta["z_user"], dtype=float) * 1e6
    left_channel_width = float(geom.get("channel_left_width_m", geom["channel_width_m"]))
    rib_end = left_channel_width + float(geom["rib_width_m"])
    channel = (y < left_channel_width) | (y >= rib_end)
    groups = [("Under channel", channel, "#2274A5"), ("Under rib", ~channel, "#C8553D")]
    plot_fields = [
        ("saturation", "Liquid-water saturation"),
        ("temperature_k", "Temperature / K"),
        ("relative_humidity", "Relative humidity / -"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True, constrained_layout=True)
    for ax, (field_name, label) in zip(axes, plot_fields):
        values = fields[field_name]
        for group_name, group_mask, color in groups:
            xvals, zvals = [], []
            for layer in range(meta["Nz"]):
                mask = (iz == layer) & group_mask
                if np.any(mask):
                    xvals.append(float(np.nanmean(values[mask])))
                    zvals.append(float(np.mean(z[mask])))
            ax.plot(xvals, zvals, marker="o", ms=3.5, lw=1.8, label=group_name, color=color)
        ax.set_xlabel(label)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Through-plane coordinate z / um")
    axes[0].legend(frameon=True, fontsize=8)
    fig.suptitle("Fast diagnostics: through-plane profiles", y=1.02)
    path = output_dir / "fast_diagnostics_through_plane_profiles.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_fast_diagnostic_balance(diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> Path:
    vapor = dict(diffusion_bundle.get("vapor_diffusion", {}))
    heat = dict(diffusion_bundle.get("heat_transfer", {}))
    op_gen = dict(diffusion_bundle.get("operating_point_generation", {}))
    history = list(op_gen.get("phase_change_iteration_history", []))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)
    generated = vapor.get("generated_water_rate_mol_per_s")
    if generated is None and op_gen.get("generated_water_mol") is not None:
        generated = float(op_gen["generated_water_mol"]) / max(float(op_gen.get("pseudo_time_s", 1.0)), 1e-30)
    rates = [
        generated,
        vapor.get("vapor_outlet_rate_mol_per_s", 0.0),
        vapor.get("total_condensation_rate_mol_per_s", 0.0),
        vapor.get("phase_change_mass_balance_error_mol_per_s", 0.0),
    ]
    axes[0].bar(["Generated", "Channel outlet", "Condensed", "Residual"], [float(x) if x is not None else np.nan for x in rates], color=["#2E86AB", "#3CAEA3", "#F18F01", "#D1495B"])
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("Water rate / mol s$^{-1}$")
    axes[0].set_title("Water-balance quantities")
    axes[0].grid(axis="y", alpha=0.25)
    if bool(heat.get("energy_balance_available", False)):
        energy_values = [
            heat.get("applied_heat_rate_w", np.nan),
            heat.get("top_heat_removal_rate_w", np.nan),
            heat.get("energy_balance_residual_w", np.nan),
        ]
        axes[1].bar(["Applied", "Removed", "Residual"], energy_values, color=["#2E86AB", "#3CAEA3", "#D1495B"])
        axes[1].tick_params(axis="x", rotation=20)
        axes[1].set_ylabel("Heat rate / W")
        axes[1].set_title("Conductive energy balance")
        axes[1].grid(axis="y", alpha=0.25)
    elif history:
        iterations = [int(item["iteration"]) for item in history]
        residuals = [float(item.get("mass_balance_error", np.nan)) for item in history]
        axes[1].plot(iterations, residuals, marker="o", color="#2E86AB", lw=1.8)
        axes[1].axhline(0.0, color="black", lw=0.9)
        axes[1].set_xlabel("Fixed-point iteration")
        axes[1].set_ylabel("Mass-balance residual / mol s$^{-1}$")
        axes[1].set_title("Phase-change convergence")
    else:
        heat_flux = heat.get("heat_flux_w_per_m2")
        axes[1].text(0.5, 0.57, "No phase-change iteration history", ha="center", transform=axes[1].transAxes)
        axes[1].text(0.5, 0.42, f"Applied heat flux: {heat_flux!s} W m$^{{-2}}", ha="center", transform=axes[1].transAxes)
        axes[1].set_axis_off()
    path = output_dir / "fast_diagnostics_balance.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_reduced_fast_diagnostics(diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> dict[str, Path]:
    """Compact fast diagnostics without placeholder saturation or legacy interfaces."""
    fields = _reduced_step7_fields(diffusion_bundle)
    meta, geom = diffusion_bundle["meta"], diffusion_bundle["meta"]["geometry"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0), constrained_layout=True)
    specs = [
        ("Fourier temperature", fields["temperature_k"], "inferno", "T / K", False),
        ("Dry pre-nucleation RH", fields["dry_rh"], "viridis", "RH / -", False),
        ("Eq. 16 nucleation sites", fields["nucleation_site"].astype(float), "Reds", "site / -", False),
        ("Eq. 17 signed liquid phase-change rate", fields["eq17_rate"], "coolwarm", "positive: condensation / mol s$^{-1}$", True),
    ]
    for ax, (title, values, cmap, label, symmetric) in zip(axes.flat, specs):
        vmin, vmax = _finite_range(values, symmetric=symmetric)
        image, _ = _draw_yz_field(ax, values, meta, geom, cmap=cmap, label=label, title=title, vmin=vmin, vmax=vmax)
        fig.colorbar(image, ax=ax, label=label)
    fields_path = output_dir / "fast_diagnostics_fields_yz.png"; fig.savefig(fields_path, dpi=dpi, bbox_inches="tight"); plt.close(fig)

    masks = _reduced_masks(diffusion_bundle)
    iz, z = np.asarray(meta["Iz"], dtype=int), np.asarray(meta["z_user"], dtype=float) * 1e6
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True, constrained_layout=True)
    for ax, key, title in zip(axes, ("temperature_k", "dry_rh", "post_rh"), ("Temperature / K", "Dry RH / -", "Post-Eq.17 RH / -")):
        for name, group, color in (("Under channel", masks["under_channel"], "#2274A5"), ("Under rib", ~masks["under_channel"], "#C8553D")):
            xvals, zvals = [], []
            for layer in range(meta["Nz"]):
                mask = (iz == layer) & group
                if np.any(mask): xvals.append(float(np.nanmean(fields[key][mask]))); zvals.append(float(np.mean(z[mask])))
            ax.plot(xvals, zvals, marker="o", ms=3.5, lw=1.8, label=name, color=color)
        ax.set_xlabel(title); ax.grid(alpha=0.25)
    axes[0].set_ylabel("z / µm"); axes[0].legend(frameon=True, fontsize=8)
    profile_path = output_dir / "fast_diagnostics_through_plane_profiles.png"; fig.savefig(profile_path, dpi=dpi, bbox_inches="tight"); plt.close(fig)

    vapor = dict(diffusion_bundle.get("vapor_diffusion", {}))
    generated, outlet, net = (float(vapor.get(key, 0.0)) for key in ("generated_water_rate_mol_per_s", "vapor_outlet_rate_mol_per_s", "total_liquid_phase_change_rate_mol_per_s"))
    fig, ax = plt.subplots(figsize=(7.5, 4.3), constrained_layout=True)
    ax.bar(["Generated", "Channel outlet", "Liquid net", "Residual"], [generated, outlet, net, generated - outlet - net], color=["#2E86AB", "#3CAEA3", "#F18F01", "#D1495B"])
    ax.set_title("Step-7 vapor balance: signed net liquid phase change"); ax.set_ylabel("Water rate / mol s$^{-1}$"); ax.grid(axis="y", alpha=0.25)
    balance_path = output_dir / "fast_diagnostics_balance.png"; fig.savefig(balance_path, dpi=dpi, bbox_inches="tight"); plt.close(fig)
    metrics_path = output_dir / "fast_diagnostics_metrics.json"
    metrics_path.write_text(json.dumps({"phase": "reduced Step 7", "water_balance": {"generated_water_rate_mol_per_s": generated, "vapor_outlet_rate_mol_per_s": outlet, "net_liquid_phase_change_rate_mol_per_s": net, "residual_mol_per_s": generated - outlet - net}}, indent=2), encoding="utf-8")
    return {"fast_diagnostics_fields_yz": fields_path, "fast_diagnostics_through_plane_profiles": profile_path, "fast_diagnostics_balance": balance_path, "fast_diagnostics_metrics": metrics_path}


def _save_fast_diagnostics(diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int, *, reduced_step7: bool = False) -> dict[str, Path]:
    if reduced_step7:
        return _save_reduced_fast_diagnostics(diffusion_bundle, output_dir, dpi)
    metrics_path = output_dir / "fast_diagnostics_metrics.json"
    metrics_path.write_text(json.dumps(_fast_diagnostics_payload(diffusion_bundle), indent=2), encoding="utf-8")
    return {
        "fast_diagnostics_fields_yz": _save_fast_diagnostic_field_maps(diffusion_bundle, output_dir, dpi),
        "fast_diagnostics_through_plane_profiles": _save_fast_diagnostic_profiles(diffusion_bundle, output_dir, dpi),
        "fast_diagnostics_balance": _save_fast_diagnostic_balance(diffusion_bundle, output_dir, dpi),
        "fast_diagnostics_metrics": metrics_path,
    }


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


def _reduced_step7_fields(diffusion_bundle: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return only fields that have a physical interpretation at Step 7.

    This is intentionally a reporting adapter: it never reconstructs RH,
    nucleation, or phase-change physics.  In particular, dry RH is read from
    the stored Eq.-16 state, rather than from the post-Eq.-17 solution.
    """
    n_pores = diffusion_bundle["network"].Np
    vapor = dict(diffusion_bundle.get("vapor_diffusion", {}))
    heat = dict(diffusion_bundle.get("heat_transfer", {}))
    rh_bundle = dict(diffusion_bundle.get("relative_humidity", {}))
    nucleation = dict(diffusion_bundle.get("reduced_nucleation", vapor.get("reduced_nucleation", {})))
    zeros = np.zeros(n_pores, dtype=float)
    return {
        "temperature_k": np.asarray(heat.get("pore_temperature_k", np.full(n_pores, np.nan)), dtype=float),
        "h2o_mole_fraction": np.asarray(vapor.get("pore.h2o_vapor_mole_fraction", np.full(n_pores, np.nan)), dtype=float),
        "h2o_concentration_mol_per_m3": np.asarray(vapor.get("pore.h2o_vapor_concentration", np.full(n_pores, np.nan)), dtype=float),
        "dry_rh": np.asarray(nucleation.get("pre_nucleation_relative_humidity", rh_bundle.get("pore_relative_humidity", np.full(n_pores, np.nan))), dtype=float),
        "post_rh": np.asarray(rh_bundle.get("pore_relative_humidity", np.full(n_pores, np.nan)), dtype=float),
        "nucleation_candidate": np.asarray(nucleation.get("pore.nucleation_candidate", vapor.get("pore.nucleation_candidate", zeros)), dtype=bool),
        "nucleation_site": np.asarray(nucleation.get("pore.nucleation_site", vapor.get("pore.nucleation_site", zeros)), dtype=bool),
        "eq16_rate": np.asarray(nucleation.get("pore.eq16_nucleation_rate_change_mol_per_s", zeros), dtype=float),
        "eq17_rate": np.asarray(vapor.get("pore.liquid_phase_change_rate_mol_per_s", zeros), dtype=float),
        "condensation_rate": np.asarray(vapor.get("pore.condensation_rate_mol_per_s", zeros), dtype=float),
        "evaporation_rate": np.asarray(vapor.get("pore.evaporation_rate_mol_per_s", zeros), dtype=float),
    }


def _reduced_masks(diffusion_bundle: dict[str, Any]) -> dict[str, np.ndarray]:
    """Use the existing network labels to identify Step-7 constrained pores."""
    network = diffusion_bundle["network"]
    meta = diffusion_bundle["meta"]
    n_pores = network.Np
    channel = np.zeros(n_pores, dtype=bool)
    channel[np.asarray(meta.get("top_channel", []), dtype=int)] = True
    bottom = np.zeros(n_pores, dtype=bool)
    bottom[np.asarray(meta.get("bottom_face", []), dtype=int)] = True
    if "pore.channel" in network:
        under_channel = np.asarray(network["pore.channel"], dtype=bool)
    else:
        geom = meta["geometry"]
        y = np.asarray(meta["y_user"], dtype=float)
        left = float(geom.get("channel_left_width_m", geom["channel_width_m"]))
        right_start = left + float(geom["rib_width_m"])
        under_channel = (y < left) | (y >= right_start)
    return {"channel_boundary": channel, "bottom_boundary": bottom, "under_channel": under_channel}


def _reduced_snapshot_field(
    reduced_diagnostic_states: dict[str, Any], state_name: str, field_name: str, n_pores: int
) -> np.ndarray:
    """Return one stored reduced-state field without reconstructing physics."""
    try:
        values = np.asarray(reduced_diagnostic_states[state_name][field_name], dtype=float)
    except (KeyError, TypeError) as error:
        raise ValueError(f"Stored reduced state {state_name!r} lacks {field_name!r}") from error
    if values.shape != (n_pores,):
        raise ValueError(f"Stored field {state_name}.{field_name} must have one value per pore")
    return values.copy()


def _reduced_snapshot_mask(
    reduced_diagnostic_states: dict[str, Any], state_name: str, field_name: str, n_pores: int
) -> np.ndarray:
    """Return one stored reduced-state mask without inferring a liquid state."""
    try:
        values = np.asarray(reduced_diagnostic_states[state_name][field_name], dtype=bool)
    except (KeyError, TypeError) as error:
        raise ValueError(f"Stored reduced state {state_name!r} lacks {field_name!r}") from error
    if values.shape != (n_pores,):
        raise ValueError(f"Stored mask {state_name}.{field_name} must have one value per pore")
    return values.copy()


def _finite_range(values: np.ndarray, *, symmetric: bool = False, floor: float | None = None) -> tuple[float | None, float | None]:
    finite = np.asarray(values, dtype=float)[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    if symmetric:
        bound = float(np.max(np.abs(finite)))
        bound = max(bound, 1e-30)
        return -bound, bound
    low, high = float(np.min(finite)), float(np.max(finite))
    if floor is not None:
        low = floor
    if np.isclose(low, high):
        pad = max(abs(low) * 1e-6, 1e-12)
        low, high = low - pad, high + pad
    return low, high



def _representative_xy_layer(meta: dict[str, Any]) -> int:
    """Use the mid-GDL z layer for paper-analogue plan views.

    A literal top-boundary layer would be dominated by the imposed rib/channel
    boundary conditions.  The mid-GDL layer is therefore the more informative
    top-view slice for comparing spatial structure while remaining explicit
    about the selected plane.
    """
    return int(np.clip(int(meta["Nz"]) // 2, 0, max(int(meta["Nz"]) - 1, 0)))


def _xy_layer_z_um(meta: dict[str, Any], layer: int) -> float:
    iz = np.asarray(meta["Iz"], dtype=int)
    z = np.asarray(meta["z_user"], dtype=float) * 1e6
    mask = iz == int(layer)
    return float(np.mean(z[mask])) if np.any(mask) else float("nan")


def _fig8_xy_axis(ax: plt.Axes, meta: dict[str, Any], geom: dict[str, Any]) -> None:
    """Add channel-rib-channel boundaries to an XY plan-view slice."""
    left_channel_width = float(geom.get("channel_left_width_m", geom["channel_width_m"]))
    rib_width = float(geom["rib_width_m"])
    total_width = max(float(geom["channel_length_m"]), 1e-12)
    left_boundary = left_channel_width / total_width * meta["Ny"]
    right_boundary = (left_channel_width + rib_width) / total_width * meta["Ny"]
    for boundary in (left_boundary, right_boundary):
        ax.axhline(boundary, color="black", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.set_xlabel("x index (channel-flow direction)")
    ax.set_ylabel("y index (channel | rib | channel)")
    if meta["Ny"] > 0:
        top = max(meta["Nx"] - 1, 0)
        ax.text(top * 0.99, max(left_boundary * 0.5, 0.2), "Channel", ha="right", va="center", fontsize=8)
        ax.text(top * 0.99, (left_boundary + right_boundary) * 0.5, "Rib", ha="right", va="center", fontsize=8)
        ax.text(top * 0.99, (right_boundary + meta["Ny"] - 1) * 0.5, "Channel", ha="right", va="center", fontsize=8)


def _draw_xy_layer_field(
    ax: plt.Axes,
    values: np.ndarray,
    meta: dict[str, Any],
    geom: dict[str, Any],
    *,
    layer: int,
    cmap: Any,
    title: str,
    vmin: float | None = None,
    vmax: float | None = None,
):
    grid = _make_pore_grid(values, meta, axis="xy_layer_from_bottom", layer_offset_from_bottom=layer).T
    image = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    _fig8_xy_axis(ax, meta, geom)
    z_um = _xy_layer_z_um(meta, layer)
    ax.set_title(f"{title}\nXY plan view at mid-GDL layer, z ≈ {z_um:.1f} µm")
    return image, grid


def _annotate_actual_range(ax: plt.Axes, values: np.ndarray) -> None:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return
    ax.text(
        0.99,
        0.02,
        f"actual range: {np.min(finite):.4g}–{np.max(finite):.4g}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        bbox={"facecolor": "white", "alpha": 0.72, "pad": 2},
    )

def _draw_yz_field(ax: plt.Axes, values: np.ndarray, meta: dict[str, Any], geom: dict[str, Any], *, cmap: str, label: str, title: str, vmin: float | None = None, vmax: float | None = None):
    grid = _make_pore_grid(values, meta, axis="yz").T
    image = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    _fig8_yz_axis(ax, meta, geom)
    ax.set_title(title)
    return image, grid


def _save_reduced_geometry_yz(network_bundle: dict[str, Any], output_path: Path, dpi: int) -> Path:
    """A GDL-only geometry/BC view; no unmodelled CL, membrane, or MEA."""
    meta = network_bundle["meta"]
    geom = meta["geometry"]
    y_total = float(geom["channel_length_m"]) * 1e6
    z_gdl = float(geom["gdl_thickness_m"]) * 1e6
    left = float(geom.get("channel_left_width_m", geom["channel_width_m"])) * 1e6
    rib = float(geom["rib_width_m"]) * 1e6
    right = max(y_total - left - rib, 0.0)
    fig, ax = plt.subplots(figsize=(9.0, 5.2), constrained_layout=True)
    ax.add_patch(Rectangle((0, 0), y_total, z_gdl, facecolor="#b9ddb4", edgecolor="black", alpha=0.9, label="GDL"))
    top_height = max(float(geom.get("channel_height_m", 0.0)), float(geom.get("rib_height_m", 0.0))) * 1e6
    ax.add_patch(Rectangle((0, z_gdl), left, top_height, facecolor="#8fc7f3", edgecolor="black", alpha=0.9))
    ax.add_patch(Rectangle((left, z_gdl), rib, top_height, facecolor="#e8a16f", edgecolor="black", alpha=0.9))
    ax.add_patch(Rectangle((left + rib, z_gdl), right, top_height, facecolor="#8fc7f3", edgecolor="black", alpha=0.9))
    network = network_bundle["network"]
    coords_um, _, pore_mask, _ = _yz_slice_entities(network, meta)
    _add_physical_pore_circles(
        ax, coords_um, _modeled_pore_diameters_um(network), pore_mask,
        facecolor="#313131", edgecolor="white", alpha=0.9, zorder=4,
    )
    ax.text(left * 0.35, z_gdl + top_height * 0.52, "Channel\nvapor Dirichlet", ha="center", va="center", fontsize=8)
    ax.text(left + rib * 0.5, z_gdl + top_height * 0.52, "Rib\nT = T_rib", ha="center", va="center", fontsize=8)
    ax.text(left + rib + right * 0.5, z_gdl + top_height * 0.52, "Channel\nvapor Dirichlet", ha="center", va="center", fontsize=8)
    ax.annotate("external H₂O and heat source", xy=(y_total * 0.5, 0), xytext=(y_total * 0.5, -0.18 * z_gdl), ha="center", arrowprops={"arrowstyle": "->"}, fontsize=9)
    ax.set_title("Model Geometry and Boundary Conditions")
    ax.set_xlabel("y / µm (channel | rib | channel)")
    ax.set_ylabel("z / µm (GDL thickness)")
    ax.set_xlim(0, y_total)
    ax.set_ylim(-0.25 * z_gdl, z_gdl + top_height)
    _save_reduced_png(fig, output_path, dpi)
    return output_path


def _corrected_eq17_rate_plot_data(diffusion_bundle: dict[str, Any]) -> tuple[np.ndarray, float, float]:
    """Return the final Eq.-17 rate field and its symmetric display limits.

    This is a plotting adapter only.  The rate is the final reduced vapor
    bundle field, using the project convention positive=condensation and
    negative=evaporation.
    """
    rate = _reduced_step7_fields(diffusion_bundle)["eq17_rate"]
    vmin, vmax = _finite_range(rate, symmetric=True)
    if vmin is None or vmax is None:
        raise ValueError("The final Eq.-17 rate field has no finite values")
    return rate, float(vmin), float(vmax)


def _save_reduced_interfacial_phase_change_rate_yz(
    diffusion_bundle: dict[str, Any], output_path: Path, dpi: int
) -> dict[str, Path]:
    """Save the canonical final Eq.-17 interfacial phase-change-rate map."""
    rate, vmin, vmax = _corrected_eq17_rate_plot_data(diffusion_bundle)
    meta, geom = diffusion_bundle["meta"], diffusion_bundle["meta"]["geometry"]
    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    image, _ = _draw_yz_field(
        ax,
        rate,
        meta,
        geom,
        cmap="coolwarm",
        label="Liquid phase-change rate [mol s$^{-1}$]",
        title="Interfacial Phase-Change Rate",
        vmin=vmin,
        vmax=vmax,
    )
    fig.colorbar(image, ax=ax, label="Liquid phase-change rate [mol s$^{-1}$]")
    ax.text(
        0.99,
        0.02,
        "positive: condensation\nnegative: evaporation",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.78, "pad": 2},
    )
    _save_reduced_png(fig, output_path, dpi)
    return {"interfacial_phase_change_rate_yz": output_path}


def _save_reduced_condensation_model_state_progression(
    diffusion_bundle: dict[str, Any],
    output_path: Path,
    dpi: int,
    reduced_diagnostic_states: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Save the mixed-state condensation progression as a diagnostic only."""
    fields = _reduced_step7_fields(diffusion_bundle)
    masks = _reduced_masks(diffusion_bundle)
    meta, geom = diffusion_bundle["meta"], diffusion_bundle["meta"]["geometry"]
    predictor_temperature = np.asarray(
        dict((reduced_diagnostic_states or {}).get("saturated_predictor", {})).get(
            "temperature_k", fields["temperature_k"]
        ),
        dtype=float,
    )
    if predictor_temperature.shape != fields["temperature_k"].shape:
        raise ValueError("Stored predictor temperature must have one value per pore")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.3), constrained_layout=True)
    fig.suptitle("Condensation Model State Progression", fontsize=14, fontweight="bold")
    specs = [
        ("Initial Temperature", predictor_temperature, "inferno", "T / K", False),
        ("Pre-nucleation Relative Humidity", fields["dry_rh"], "viridis", "RH / -", False),
        ("Nucleation Sites", None, None, None, False),
        ("Corrected Interfacial Phase-Change Rate", fields["eq17_rate"], "coolwarm", "Liquid phase-change rate [mol s$^{-1}$]", True),
    ]
    for ax, (title, values, cmap, label, symmetric) in zip(axes.flat, specs):
        if values is None:
            base = np.zeros(diffusion_bundle["network"].Np)
            image, _ = _draw_yz_field(ax, base, meta, geom, cmap="Greys", label="", title=title, vmin=0, vmax=1)
            ix = np.asarray(meta["Ix"], dtype=int)
            iy = np.asarray(meta["Iy"], dtype=int)
            iz = np.asarray(meta["Iz"], dtype=int)
            mid = meta["Nx"] // 2
            in_slice = ix == mid
            site = fields["nucleation_site"] & in_slice
            constrained_channel = fields["nucleation_candidate"] & masks["channel_boundary"] & in_slice
            constrained_bottom = fields["nucleation_candidate"] & masks["bottom_boundary"] & in_slice
            ax.scatter(iy[site], iz[site], marker="o", c="#d7191c", s=35, label="accepted site")
            ax.scatter(iy[constrained_channel], iz[constrained_channel], marker="s", facecolors="none", edgecolors="#fdae61", s=34, label="channel constrained")
            ax.scatter(iy[constrained_bottom], iz[constrained_bottom], marker="^", facecolors="none", edgecolors="#2c7bb6", s=34, label="bottom constrained")
            if any((site.any(), constrained_channel.any(), constrained_bottom.any())):
                ax.legend(loc="upper left", fontsize=7, frameon=True)
            continue
        vmin, vmax = _finite_range(values, symmetric=symmetric)
        image, grid = _draw_yz_field(ax, values, meta, geom, cmap=cmap, label=label, title=title, vmin=vmin, vmax=vmax)
        if title.startswith("Dry") and np.isfinite(grid).any() and np.nanmin(grid) <= 1.0 <= np.nanmax(grid):
            ax.contour(np.ma.masked_invalid(grid), levels=[1.0], colors="white", linewidths=1.0)
        fig.colorbar(image, ax=ax, label=label)
    _save_reduced_png(fig, output_path, dpi)
    return {"condensation_model_state_progression": output_path}


def _save_reduced_process_scalar_yz(
    diffusion_bundle: dict[str, Any],
    values: np.ndarray,
    output_path: Path,
    dpi: int,
    *,
    title: str,
    cmap: str,
    colorbar_label: str,
    signed: bool = False,
    sign_note: str | None = None,
    colored_pore_mask: np.ndarray | None = None,
    relative_humidity_piecewise: bool = False,
) -> tuple[Path, dict[str, float | int]]:
    """Render one stored process-state field as exact pores and throats."""
    network = diffusion_bundle["network"]
    meta = diffusion_bundle["meta"]
    # Reserve only a right-side layout margin for the axes-anchored colorbar.
    # The equal-aspect axes still determine the physical plot-box dimensions.
    fig, ax = plt.subplots(figsize=(8.4, 5.2))
    fig.subplots_adjust(left=0.10, right=0.80, bottom=0.12, top=0.90)
    image, render_metadata = _plot_pore_network_scalar_yz(
        ax, network, meta, values, cmap=cmap, signed=signed, colored_pore_mask=colored_pore_mask,
        relative_humidity_piecewise=relative_humidity_piecewise,
    )
    ax.set_title(title)
    colorbar_mappable = image
    if relative_humidity_piecewise:
        colorbar_mappable = _relative_humidity_colorbar_mappable(
            render_metadata["actual_min"], render_metadata["actual_max"]
        )
    colorbar = _add_matched_scalar_colorbar(fig, ax, colorbar_mappable, colorbar_label,
        extend="max" if relative_humidity_piecewise and render_metadata["actual_max"] > RH_SUPERSATURATION_MAX else "neither")
    if relative_humidity_piecewise:
        colorbar.set_ticks(_relative_humidity_colorbar_ticks(
            render_metadata["actual_min"], render_metadata["actual_max"], colorbar.get_ticks()
        ))
    if sign_note is not None:
        ax.text(
            0.99, 0.12, sign_note, transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.78, "pad": 2},
        )
    ax.text(
        0.99, 0.02,
        f"displayed range: {render_metadata['actual_min']:.4g}–{render_metadata['actual_max']:.4g}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
        bbox={"facecolor": "white", "alpha": 0.72, "pad": 2},
    )
    fig.canvas.draw()
    axes_box = ax.get_position()
    colorbar_box = colorbar.ax.get_position()
    render_metadata.update({
        "colorbar_axes_y0": float(colorbar_box.y0),
        "colorbar_axes_y1": float(colorbar_box.y1),
        "colorbar_axes_height": float(colorbar_box.height),
        "main_axes_y0": float(axes_box.y0),
        "main_axes_y1": float(axes_box.y1),
        "main_axes_height": float(axes_box.height),
        "colorbar_axes_width": float(colorbar_box.width),
        "colorbar_horizontal_gap": float(colorbar_box.x0 - axes_box.x1),
    })
    _save_reduced_png(fig, output_path, dpi)
    return output_path, render_metadata


def _save_reduced_nucleation_sites_yz(
    diffusion_bundle: dict[str, Any],
    accepted_sites: np.ndarray,
    candidate_mask: np.ndarray,
    output_path: Path,
    dpi: int,
) -> tuple[Path, dict[str, int]]:
    """Render stored Eq.-16 sites only, without implying liquid occupancy."""
    meta, geom = diffusion_bundle["meta"], diffusion_bundle["meta"]["geometry"]
    masks = _reduced_masks(diffusion_bundle)
    network = diffusion_bundle["network"]
    coords_um, _, in_slice, throat_mask = _yz_slice_entities(network, meta)
    diameter_um = _modeled_pore_diameters_um(network)
    fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
    base = in_slice
    _add_physical_pore_circles(
        ax, coords_um, diameter_um, base, facecolor="#d0d0d0", edgecolor="0.55", alpha=0.9, zorder=2
    )
    site = in_slice & accepted_sites
    constrained_channel = in_slice & candidate_mask & masks["channel_boundary"]
    constrained_bottom = in_slice & candidate_mask & masks["bottom_boundary"]
    if np.any(site):
        _add_physical_pore_circles(
            ax, coords_um, diameter_um, site, facecolor="#d7191c", edgecolor="black", alpha=1.0, zorder=3
        )
    if np.any(constrained_channel):
        _add_physical_pore_circles(
            ax, coords_um, diameter_um, constrained_channel, facecolor="none", edgecolor="#fdae61", alpha=1.0, zorder=4
        )
    if np.any(constrained_bottom):
        _add_physical_pore_circles(
            ax, coords_um, diameter_um, constrained_bottom, facecolor="none", edgecolor="#2c7bb6", alpha=1.0, zorder=4
        )
    from matplotlib.lines import Line2D
    legend_handles = [Line2D([], [], marker="o", linestyle="", color="#d0d0d0", markeredgecolor="0.55", label="GDL pore")]
    if np.any(site): legend_handles.append(Line2D([], [], marker="o", linestyle="", color="#d7191c", markeredgecolor="black", label="Nucleation site"))
    if np.any(constrained_channel | constrained_bottom): legend_handles.append(Line2D([], [], marker="o", linestyle="", markerfacecolor="none", color="#fdae61", label="Constrained boundary"))
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8, frameon=True)
    _format_yz_network_axis(ax, geom, coords_um, in_slice)
    _save_reduced_png(fig, output_path, dpi)
    return output_path, {
        "displayed_pore_count": int(np.count_nonzero(in_slice)),
        "colored_pore_count": int(np.count_nonzero(site)),
        "displayed_throat_count": int(np.count_nonzero(throat_mask)),
        "displayed_pore_diameter_min_um": float(np.min(diameter_um[in_slice])),
        "displayed_pore_diameter_max_um": float(np.max(diameter_um[in_slice])),
    }


def _save_reduced_process_sequence(
    diffusion_bundle: dict[str, Any],
    reduced_diagnostic_states: dict[str, Any],
    physics_dir: Path,
    dpi: int,
) -> tuple[dict[str, Path], dict[str, str], dict[str, dict[str, float | int | str]]]:
    """Write the twelve causal reduced-model process plots from stored states.

    No solver is called here.  Each output is a direct view of a named state
    snapshot taken by the existing one-pass predictor/corrector pipeline.
    """
    n_pores = diffusion_bundle["network"].Np
    dry = "dry_predictor"
    predictor = "saturated_predictor"
    corrected = "latent_corrected"
    differences = "derived_differences"
    t0 = _reduced_snapshot_field(reduced_diagnostic_states, dry, "temperature_k", n_pores)
    x_dry = _reduced_snapshot_field(reduced_diagnostic_states, dry, "h2o_mole_fraction", n_pores)
    rh_dry = _reduced_snapshot_field(reduced_diagnostic_states, dry, "relative_humidity", n_pores)
    sites = _reduced_snapshot_mask(reduced_diagnostic_states, predictor, "eq16_nucleation_site_mask", n_pores)
    candidates = _reduced_snapshot_mask(reduced_diagnostic_states, predictor, "eq16_nucleation_candidate_mask", n_pores)
    interface0 = _reduced_snapshot_mask(reduced_diagnostic_states, predictor, "eq17_interface_mask", n_pores)
    rh_eq0 = _reduced_snapshot_field(reduced_diagnostic_states, predictor, "relative_humidity", n_pores)
    rate0 = _reduced_snapshot_field(reduced_diagnostic_states, predictor, "eq17_liquid_phase_change_rate_mol_per_s", n_pores)
    q_lat0 = _reduced_snapshot_field(reduced_diagnostic_states, predictor, "latent_heat_source_w", n_pores)
    delta_t = _reduced_snapshot_field(reduced_diagnostic_states, differences, "delta_temperature_latent_k", n_pores)
    t1 = _reduced_snapshot_field(reduced_diagnostic_states, corrected, "temperature_k", n_pores)
    rh_eq1 = _reduced_snapshot_field(reduced_diagnostic_states, corrected, "relative_humidity", n_pores)
    rate1 = _reduced_snapshot_field(reduced_diagnostic_states, corrected, "eq17_liquid_phase_change_rate_mol_per_s", n_pores)
    interface1 = _reduced_snapshot_mask(reduced_diagnostic_states, corrected, "eq17_interface_mask", n_pores)

    paths: dict[str, Path] = {}
    provenance: dict[str, str] = {}
    color_ranges: dict[str, dict[str, float | int | str]] = {}
    specifications = (
        ("initial_temperature", "02a_Initial_Temperature.png", t0, "Initial Temperature", SEQUENTIAL_BLUE_RED, "Temperature [K]", False, None, "initial dry-state temperature (T^(0))", None),
        ("dry_h2o_vapor_mole_fraction", "03a_Dry_H2O_Vapor_Mole_Fraction.png", x_dry, "Dry H2O Vapor Mole Fraction", SEQUENTIAL_BLUE_RED, "H2O mole fraction [-]", False, None, "initial dry-state H2O mole fraction (x_H2O,dry^(0))", None),
        ("dry_relative_humidity", "04a_Dry_Relative_Humidity.png", rh_dry, "Dry Relative Humidity", SEQUENTIAL_BLUE_RED, "Relative humidity [-]", False, None, "initial dry-state relative humidity (RH_dry^(0))", None),
        ("post_nucleation_relative_humidity", "06a_Post_Nucleation_Relative_Humidity.png", rh_eq0, "Post-Nucleation Relative Humidity", SEQUENTIAL_BLUE_RED, "Relative humidity [-]", False, None, "initial equilibrium relative humidity after nucleation (RH_eq^(0))", None),
        ("initial_interfacial_phase_change_rate", "07a_Initial_Interfacial_Phase_Change_Rate.png", rate0, "Initial Interfacial Phase-Change Rate", DIVERGING_BLUE_WHITE_RED, "Liquid phase-change rate [mol s$^{-1}$]", True, "positive: condensation\nnegative: evaporation", "initial equilibrium-interface phase-change rate (n_dot_pc^(0))", interface0),
        ("latent_heat_source", "../diagnostics/D14a_Latent_Heat_Source.png", q_lat0, "Latent Heat Source", DIVERGING_BLUE_WHITE_RED, "Latent heat source [W]", True, "positive: condensation heat release\nnegative: evaporative cooling", "saturated_predictor.latent_heat_source_w = n_dot_pc^(0) * Delta_h_vap", interface0),
        ("latent_heat_temperature_effect", "08a_Latent_Heat_Temperature_Effect.png", delta_t, "Latent Heat Temperature Effect", DIVERGING_BLUE_WHITE_RED, "Delta T [K]", True, None, "derived_differences.delta_temperature_latent_k (T^(1) - T^(0))", None),
        ("corrected_temperature_final", "09a_Corrected_Temperature_final.png", t1, "Corrected Temperature", SEQUENTIAL_BLUE_RED, "Temperature [K]", False, None, "latent_corrected.temperature_k (T^(1))", None),
        ("relative_humidity_final", "10a_Relative_Humidity_final.png", rh_eq1, "Final Relative Humidity", SEQUENTIAL_BLUE_RED, "Relative humidity [-]", False, None, "latent_corrected.relative_humidity (RH_eq^(1))", None),
        ("interfacial_phase_change_rate_final", "11a_Interfacial_Phase_Change_Rate_final.png", rate1, "Final Interfacial Phase-Change Rate", DIVERGING_BLUE_WHITE_RED, "Liquid phase-change rate [mol s$^{-1}$]", True, "positive: condensation\nnegative: evaporation", "latent_corrected.eq17_liquid_phase_change_rate_mol_per_s (n_dot_pc^(1))", interface1),
    )
    paths["nucleation_sites"], nucleation_metadata = _save_reduced_nucleation_sites_yz(
        diffusion_bundle, sites, candidates, physics_dir / "05a_Nucleation_Sites.png", dpi
    )
    provenance["nucleation_sites"] = "accepted Eq. 16 nucleation-site mask from RH_dry^(0)"
    color_ranges["nucleation_sites"] = {
        "kind": "categorical", "location": "pore", "accepted_site_count": int(np.count_nonzero(sites)),
        **nucleation_metadata,
    }
    for key, filename, values, title, cmap, label, signed, sign_note, source, colored_mask in specifications:
        paths[key], render_metadata = _save_reduced_process_scalar_yz(
            diffusion_bundle, values, physics_dir / filename, dpi, title=title, cmap=cmap,
            colorbar_label=label, signed=signed, sign_note=sign_note, colored_pore_mask=colored_mask,
            relative_humidity_piecewise=(key in {
                "dry_relative_humidity", "post_nucleation_relative_humidity", "relative_humidity_final",
            }),
        )
        provenance[key] = source
        color_ranges[key] = {
            "kind": "symmetric" if signed else "field_range",
            "location": "pore",
            "colormap": getattr(cmap, "name", str(cmap)),
            "normalization": "zero_centered" if signed else "sequential",
            **render_metadata,
        }
    return paths, provenance, color_ranges


def _cell_edges_from_pore_centers(centers_um: np.ndarray) -> np.ndarray:
    """Return visual-cell edges from ordered physical pore centers in µm."""
    centers = np.asarray(centers_um, dtype=float)
    if centers.ndim != 1 or centers.size < 2 or not np.all(np.isfinite(centers)):
        raise ValueError("Discrete b-series cells require at least two finite pore centers per axis")
    if np.any(np.diff(centers) <= 0.0):
        raise ValueError("Discrete b-series pore centers must be strictly increasing")
    midpoints = 0.5 * (centers[:-1] + centers[1:])
    return np.r_[centers[0] - 0.5 * (centers[1] - centers[0]), midpoints, centers[-1] + 0.5 * (centers[-1] - centers[-2])]


def _discrete_yz_pore_value_cells(
    network: Any,
    meta: dict[str, Any],
    values: np.ndarray,
    *,
    defined_pore_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Map one actual central-slice pore value to one non-interpolated YZ cell.

    No projected-coordinate averaging is permitted.  A duplicate y/z pair
    means that a single visual cell would be ambiguous, so it is reported as
    an error rather than hidden by an arbitrary reduction operation.
    """
    values = np.asarray(values, dtype=float)
    if values.shape != (network.Np,):
        raise ValueError("Discrete b-series plotting requires one value per actual network pore")
    coords_um, _, slice_pores, _ = _yz_slice_entities(network, meta)
    pore_ids = np.flatnonzero(slice_pores)
    y = coords_um[pore_ids, 1]
    z = coords_um[pore_ids, 2]
    pairs = np.c_[y, z]
    if np.unique(pairs, axis=0).shape[0] != pore_ids.size:
        raise ValueError("Duplicate projected y/z pore locations cannot be represented by one discrete b-series cell")
    y_unique = np.unique(y)
    z_unique = np.unique(z)
    y_edges = _cell_edges_from_pore_centers(y_unique)
    z_edges = _cell_edges_from_pore_centers(z_unique)
    field = np.full((z_unique.size, y_unique.size), np.nan, dtype=float)
    pore_id_matrix = np.full(field.shape, -1, dtype=int)
    candidate = slice_pores & np.isfinite(values)
    if defined_pore_mask is not None:
        defined_pore_mask = np.asarray(defined_pore_mask, dtype=bool)
        if defined_pore_mask.shape != (network.Np,):
            raise ValueError("defined_pore_mask must have one value per actual network pore")
        candidate &= defined_pore_mask
    for pore, y_value, z_value in zip(pore_ids, y, z, strict=True):
        yi = int(np.searchsorted(y_unique, y_value))
        zi = int(np.searchsorted(z_unique, z_value))
        pore_id_matrix[zi, yi] = int(pore)
        if candidate[pore]:
            field[zi, yi] = values[pore]
    return {
        "field": np.ma.masked_invalid(field),
        "pore_id_matrix": pore_id_matrix,
        "y_centers_um": y_unique,
        "z_centers_um": z_unique,
        "y_edges_um": y_edges,
        "z_edges_um": z_edges,
        "slice_pore_count": int(pore_ids.size),
        "defined_cell_count": int(np.count_nonzero(np.isfinite(field))),
    }


def _save_reduced_discrete_b_series(
    diffusion_bundle: dict[str, Any],
    reduced_diagnostic_states: dict[str, Any],
    physics_dir: Path,
    dpi: int,
    a_color_ranges: dict[str, dict[str, Any]],
) -> tuple[dict[str, Path], dict[str, str], dict[str, dict[str, Any]]]:
    """Create discrete b-series cells from the same pore values as the a-series.

    This routine is plotting-only: every source array is copied from an
    existing stored reduced state.  Each rendered rectangular cell represents
    precisely one physical pore in the central YZ slice; no interpolation,
    averaging, smoothing, or model callback occurs here.
    """
    network = diffusion_bundle["network"]
    meta = diffusion_bundle["meta"]
    n_pores = network.Np
    coords_um = np.asarray(network["pore.coords"], dtype=float) * 1.0e6
    dry, saturated, corrected, differences = (
        reduced_diagnostic_states["dry_predictor"],
        reduced_diagnostic_states["saturated_predictor"],
        reduced_diagnostic_states["latent_corrected"],
        reduced_diagnostic_states["derived_differences"],
    )
    specs = (
        ("initial_temperature_discrete", "02b_Initial_Temperature.png", "Initial Temperature", np.asarray(dry["temperature_k"], dtype=float), "initial_temperature", SEQUENTIAL_BLUE_RED, False, False, None, False, "dry_predictor.temperature_k"),
        ("dry_h2o_vapor_mole_fraction_discrete", "03b_Dry_H2O_Vapor_Mole_Fraction.png", "Dry H2O Vapor Mole Fraction", np.asarray(dry["h2o_mole_fraction"], dtype=float), "dry_h2o_vapor_mole_fraction", SEQUENTIAL_BLUE_RED, False, False, None, False, "dry_predictor.h2o_mole_fraction"),
        ("dry_relative_humidity_discrete", "04b_Dry_Relative_Humidity.png", "Dry Relative Humidity", np.asarray(dry["relative_humidity"], dtype=float), "dry_relative_humidity", SEQUENTIAL_BLUE_RED, False, True, None, False, "dry_predictor.relative_humidity"),
        ("nucleation_sites_discrete", "05b_Nucleation_Sites.png", "Nucleation Sites", np.asarray(saturated["eq16_nucleation_site_mask"], dtype=float), None, SEQUENTIAL_BLUE_RED, False, False, None, True, "saturated_predictor.eq16_nucleation_site_mask (binary)"),
        ("post_nucleation_relative_humidity_discrete", "06b_Post_Nucleation_Relative_Humidity.png", "Post-Nucleation Relative Humidity", np.asarray(saturated["relative_humidity"], dtype=float), "post_nucleation_relative_humidity", SEQUENTIAL_BLUE_RED, False, True, None, False, "saturated_predictor.relative_humidity"),
        ("initial_interfacial_phase_change_rate_discrete", "07b_Initial_Interfacial_Phase_Change_Rate.png", "Initial Interfacial Phase-Change Rate", np.asarray(saturated["eq17_liquid_phase_change_rate_mol_per_s"], dtype=float), "initial_interfacial_phase_change_rate", DIVERGING_BLUE_WHITE_RED, True, False, np.asarray(saturated["eq17_interface_mask"], dtype=bool), False, "saturated_predictor.eq17_liquid_phase_change_rate_mol_per_s at interface pores"),
        ("latent_heat_source_discrete", "../diagnostics/D14b_Latent_Heat_Source.png", "Latent Heat Source", np.asarray(saturated["latent_heat_source_w"], dtype=float), "latent_heat_source", DIVERGING_BLUE_WHITE_RED, True, False, np.asarray(saturated["eq17_interface_mask"], dtype=bool), False, "saturated_predictor.latent_heat_source_w at interface pores"),
        ("latent_heat_temperature_effect_discrete", "08b_Latent_Heat_Temperature_Effect.png", "Latent Heat Temperature Effect", np.asarray(differences["delta_temperature_latent_k"], dtype=float), "latent_heat_temperature_effect", DIVERGING_BLUE_WHITE_RED, True, False, None, False, "derived_differences.delta_temperature_latent_k"),
        ("corrected_temperature_final_discrete", "09b_Corrected_Temperature_final.png", "Corrected Temperature", np.asarray(corrected["temperature_k"], dtype=float), "corrected_temperature_final", SEQUENTIAL_BLUE_RED, False, False, None, False, "latent_corrected.temperature_k"),
        ("relative_humidity_final_discrete", "10b_Relative_Humidity_final.png", "Final Relative Humidity", np.asarray(corrected["relative_humidity"], dtype=float), "relative_humidity_final", SEQUENTIAL_BLUE_RED, False, True, None, False, "latent_corrected.relative_humidity"),
        ("interfacial_phase_change_rate_final_discrete", "11b_Interfacial_Phase_Change_Rate_final.png", "Final Interfacial Phase-Change Rate", np.asarray(corrected["eq17_liquid_phase_change_rate_mol_per_s"], dtype=float), "interfacial_phase_change_rate_final", DIVERGING_BLUE_WHITE_RED, True, False, np.asarray(corrected["eq17_interface_mask"], dtype=bool), False, "latent_corrected.eq17_liquid_phase_change_rate_mol_per_s at interface pores"),
    )
    paths: dict[str, Path] = {}
    provenance: dict[str, str] = {}
    metadata: dict[str, dict[str, Any]] = {}
    for key, filename, title, values, a_key, cmap, signed, is_rh, interface_mask, categorical, source in specs:
        if values.shape != (n_pores,):
            raise ValueError(f"Discrete b plot {key!r} requires one stored value per pore")
        cell_data = _discrete_yz_pore_value_cells(
            network, meta, values, defined_pore_mask=interface_mask
        )
        field = cell_data["field"]
        if a_key is None:
            vmin, vmax = 0.0, 1.0
            label = "Nucleation state [-]"
        else:
            a_range = a_color_ranges[a_key]
            vmin, vmax = float(a_range["display_vmin"]), float(a_range["display_vmax"])
            label = "Relative humidity [-]" if is_rh else (
                "Liquid phase-change rate [mol s$^{-1}$]" if "phase_change" in key else
                "Latent heat source [W]" if "latent_heat_source" in key else
                "Delta T [K]" if "latent_heat" in key else
                "Temperature [K]" if "temperature" in key else "H2O mole fraction [-]"
            )
        fig, ax = plt.subplots(figsize=(8.4, 5.2))
        fig.subplots_adjust(left=0.10, right=0.80, bottom=0.12, top=0.90)
        plot_cmap: Any = cmap
        norm = Normalize(vmin=vmin, vmax=vmax)
        if is_rh:
            rh_mappable = _relative_humidity_colorbar_mappable(vmin, vmax)
            plot_cmap, norm = rh_mappable.cmap, rh_mappable.norm
        if categorical:
            plot_cmap = ListedColormap(["#d5d5d5", "#d7191c"], name="nucleation_binary")
            norm = BoundaryNorm([-0.5, 0.5, 1.5], plot_cmap.N)
        image = ax.pcolormesh(
            cell_data["y_edges_um"], cell_data["z_edges_um"], field,
            cmap=plot_cmap, norm=norm, shading="flat", edgecolors="none", zorder=1,
        )
        _, _, slice_pores, _ = _yz_slice_entities(network, meta)
        _format_yz_network_axis(ax, meta["geometry"], coords_um, slice_pores)
        display_y_extent, display_z_extent = _yz_display_axis_extents(coords_um, slice_pores)
        ax.set_title(f"{title}\nDiscrete pore-value visualization")
        colorbar = _add_matched_scalar_colorbar(fig, ax, image, label,
            extend="max" if is_rh and np.nanmax(values) > RH_SUPERSATURATION_MAX else "neither")
        if is_rh:
            colorbar.set_ticks(_relative_humidity_colorbar_ticks(vmin, vmax, colorbar.get_ticks()))
        if categorical:
            colorbar.set_ticks([0, 1], labels=["not nucleated", "nucleation site"])
        fig.canvas.draw()
        axes_box, colorbar_box = ax.get_position(), colorbar.ax.get_position()
        path = physics_dir / filename
        _save_reduced_png(fig, path, dpi)
        paths[key] = path
        provenance[key] = source
        finite_cells = np.asarray(field.compressed(), dtype=float)
        metadata[key] = {
            "representation": "discrete_pore_value_cells",
            "paired_a_field": a_key or "nucleation_sites",
            "interpolation_method": "none",
            "smoothing_method": "none",
            "renderer": "matplotlib.axes.Axes.pcolormesh(shading='flat')",
            "source_pore_count": int(cell_data["defined_cell_count"]),
            "unique_y_count": int(cell_data["y_centers_um"].size),
            "unique_z_count": int(cell_data["z_centers_um"].size),
            "matrix_shape": [int(field.shape[0]), int(field.shape[1])],
            "source_actual_min": float(np.min(finite_cells)) if finite_cells.size else None,
            "source_actual_max": float(np.max(finite_cells)) if finite_cells.size else None,
            "display_vmin": vmin, "display_vmax": vmax,
            "signed": signed, "relative_humidity_transition": 1.0 if is_rh else None,
            "relative_humidity_supersaturated_color": "graded_pink_to_magenta" if is_rh else None,
            "cell_y_extent_um": [float(cell_data["y_edges_um"][0]), float(cell_data["y_edges_um"][-1])],
            "cell_z_extent_um": [float(cell_data["z_edges_um"][0]), float(cell_data["z_edges_um"][-1])],
            "display_y_extent_um": display_y_extent,
            "display_z_extent_um": display_z_extent,
            "one_cell_per_selected_pore": True,
            "masked_cell_count": int(np.count_nonzero(~np.isfinite(np.asarray(field.filled(np.nan))))),
            "main_axes_y0": float(axes_box.y0), "main_axes_y1": float(axes_box.y1),
            "colorbar_axes_y0": float(colorbar_box.y0), "colorbar_axes_y1": float(colorbar_box.y1),
        }
    return paths, provenance, metadata


def _save_reduced_step7_additional_plots(diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> dict[str, Path]:
    fields = _reduced_step7_fields(diffusion_bundle)
    masks = _reduced_masks(diffusion_bundle)
    meta, geom = diffusion_bundle["meta"], diffusion_bundle["meta"]["geometry"]
    paths: dict[str, Path] = {}
    # Pre/post RH: the left panel deliberately uses the stored dry state.
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7), constrained_layout=True)
    rh_limits = _finite_range(np.r_[fields["dry_rh"], fields["post_rh"]])
    for ax, title, values in zip(axes, ("Dry pre-nucleation RH", "Post-Eq.17 RH"), (fields["dry_rh"], fields["post_rh"])):
        image, grid = _draw_yz_field(ax, values, meta, geom, cmap="viridis", label="RH / -", title=title, vmin=rh_limits[0], vmax=rh_limits[1])
        if np.isfinite(grid).any() and np.nanmin(grid) <= 1.0 <= np.nanmax(grid):
            ax.contour(np.ma.masked_invalid(grid), levels=[1.0], colors="white", linewidths=1.0)
        fig.colorbar(image, ax=ax, label="RH / -")
    path = output_dir / "D03_RH_Pre_Post_Equilibrium.png"; _save_reduced_png(fig, path, dpi); paths["rh_pre_post_equilibrium"] = path

    fig, ax = plt.subplots(figsize=(8.2, 4.7), constrained_layout=True)
    vmin, vmax = _finite_range(fields["eq16_rate"], symmetric=True)
    image, _ = _draw_yz_field(ax, fields["eq16_rate"], meta, geom, cmap="coolwarm", label="positive: condensation / mol s$^{-1}$", title="Eq. 16 nucleation-rate change from dry state", vmin=vmin, vmax=vmax)
    fig.colorbar(image, ax=ax, label="positive: condensation / mol s$^{-1}$")
    path = output_dir / "D05_Eq16_Nucleation_Rate_Map.png"; _save_reduced_png(fig, path, dpi); paths["eq16_nucleation_rate_map"] = path

    sites = fields["nucleation_site"]
    fig, ax = plt.subplots(figsize=(6.3, 5.0), constrained_layout=True)
    ax.axhline(0.0, color="0.35", linewidth=0.8); ax.axvline(0.0, color="0.35", linewidth=0.8)
    if np.any(sites):
        ax.scatter(fields["eq16_rate"][sites], fields["eq17_rate"][sites], c="#d7191c", s=28, alpha=0.9)
    else:
        ax.text(0.5, 0.5, "No accepted nucleation sites", transform=ax.transAxes, ha="center")
    ax.set_xlabel("Eq. 16 dry-state nucleation rate / mol s$^{-1}$")
    ax.set_ylabel("Eq. 17 post-re-solve interface rate / mol s$^{-1}$")
    ax.set_title("Eq. 16 versus Eq. 17 diagnostic\n(rates need not be equal)")
    ax.grid(alpha=0.25)
    path = output_dir / "D06_Eq16_vs_Eq17_Rate.png"; _save_reduced_png(fig, path, dpi); paths["eq16_vs_eq17_rate"] = path

    fig, ax = plt.subplots(figsize=(7.2, 4.7), constrained_layout=True)
    iz = np.asarray(meta["Iz"], dtype=int); z_um = np.asarray(meta["z_user"], dtype=float) * 1e6
    eligible = ~(masks["channel_boundary"] | masks["bottom_boundary"])
    for name, group, color in (("Under channel", masks["under_channel"], "#2274A5"), ("Under rib", ~masks["under_channel"], "#C8553D")):
        fraction, z = [], []
        for layer in range(meta["Nz"]):
            layer_mask = (iz == layer) & group & eligible
            if np.any(layer_mask):
                fraction.append(float(np.count_nonzero(fields["nucleation_site"] & layer_mask) / np.count_nonzero(layer_mask)))
                z.append(float(np.mean(z_um[layer_mask])))
        ax.plot(fraction, z, marker="o", ms=3.5, lw=1.8, label=name, color=color)
    ax.set_xlabel("accepted nucleation fraction / -"); ax.set_ylabel("z / µm"); ax.set_title("Through-Plane Nucleation Fraction"); ax.grid(alpha=0.25); ax.legend(frameon=True)
    path = output_dir / "D07_Through_Plane_Nucleation_Fraction.png"; _save_reduced_png(fig, path, dpi); paths["through_plane_nucleation_fraction"] = path

    vapor = dict(diffusion_bundle.get("vapor_diffusion", {}))
    generated = float(vapor.get("generated_water_rate_mol_per_s", 0.0))
    outlet = float(vapor.get("vapor_outlet_rate_mol_per_s", 0.0))
    net = float(vapor.get("total_liquid_phase_change_rate_mol_per_s", 0.0))
    residual = generated - outlet - net
    fig, ax = plt.subplots(figsize=(8.0, 4.7), constrained_layout=True)
    labels = ["n_gen", "n_out", "n_liq,net", "residual"]
    values = [generated, outlet, net, residual]
    ax.bar(labels, values, color=["#2E86AB", "#3CAEA3", "#F18F01", "#D1495B"])
    ax.set_ylabel("molar rate / mol s$^{-1}$"); ax.set_title("Vapor Mass Balance: n_gen - n_out - n_liq,net") ; ax.grid(axis="y", alpha=0.25)
    gross = f"gross condensation = {float(vapor.get('total_condensation_rate_mol_per_s', 0.0)):.3e}\ngross evaporation = {float(vapor.get('total_evaporation_rate_mol_per_s', 0.0)):.3e}"
    ax.text(0.99, 0.97, gross, transform=ax.transAxes, ha="right", va="top", fontsize=8, bbox={"facecolor": "white", "alpha": 0.8})
    path = output_dir / "D02_Vapor_Mass_Balance.png"; _save_reduced_png(fig, path, dpi); paths["vapor_mass_balance"] = path
    return paths


def _save_reduced_fig8_analogues(
    diffusion_bundle: dict[str, Any], physics_dir: Path, diagnostics_dir: Path, dpi: int, *, include_yz: bool = True
) -> dict[str, Path]:
    """Save reduced H₂O and temperature distributions with local value ranges."""
    fields = _reduced_step7_fields(diffusion_bundle)
    meta, geom = diffusion_bundle["meta"], diffusion_bundle["meta"]["geometry"]
    layer = _representative_xy_layer(meta)
    paths: dict[str, Path] = {}
    specifications = (
        (
            "h2o_mole_fraction_distribution",
            "H₂O Vapor Mole Fraction Distribution",
            fields["h2o_mole_fraction"],
            "x_H₂O / -",
        ),
        (
            "temperature_distribution",
            "Corrected Temperature Distribution",
            fields["temperature_k"],
            "T / K",
        ),
    )
    for stem, title, values, label in specifications:
        vmin, vmax = _finite_range(values)
        extend = "neither"

        if include_yz:
            fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
            image, _ = _draw_yz_field(
                ax, values, meta, geom, cmap=AGHIGHI_PAPER_COLORMAP, label=label,
                title=title, vmin=vmin, vmax=vmax
            )
            fig.colorbar(image, ax=ax, label=label, extend=extend)
            _annotate_actual_range(ax, values)
            yz_path = physics_dir / (
                "02_Corrected_Temperature_Distribution_YZ.png"
                if stem == "temperature_distribution"
                else "03_H2O_Vapor_Mole_Fraction_Distribution_YZ.png"
            )
            _save_reduced_png(fig, yz_path, dpi)
            paths[f"{stem}_yz"] = yz_path

        fig, ax = plt.subplots(figsize=(8.2, 5.1), constrained_layout=True)
        image, _ = _draw_xy_layer_field(
            ax, values, meta, geom, layer=layer, cmap=AGHIGHI_PAPER_COLORMAP,
            title=title, vmin=vmin, vmax=vmax
        )
        fig.colorbar(image, ax=ax, label=label, extend=extend)
        layer_mask = np.asarray(meta["Iz"], dtype=int) == layer
        _annotate_actual_range(ax, np.asarray(values)[layer_mask])
        xy_path = diagnostics_dir / (
            "D11_Temperature_Distribution_XY.png"
            if stem == "temperature_distribution"
            else "D12_H2O_Vapor_Mole_Fraction_Distribution_XY.png"
        )
        _save_reduced_png(fig, xy_path, dpi)
        paths[f"{stem}_xy"] = xy_path
    return paths


def _save_reduced_fig9_analogue(
    diffusion_bundle: dict[str, Any], physics_dir: Path, diagnostics_dir: Path, dpi: int, *, include_yz: bool = True
) -> dict[str, Path]:
    """Save solved post-Eq.-17 relative humidity in YZ and XY views.

    Step 7 has equilibrium wet/nucleation topology but no physical liquid
    inventory.  Wet sites are therefore markers, never liquid-filled holes.
    """
    fields = _reduced_step7_fields(diffusion_bundle)
    masks = _reduced_masks(diffusion_bundle)
    meta = diffusion_bundle["meta"]
    geom = meta["geometry"]
    post_rh = fields["post_rh"]
    vmin, vmax = _finite_range(post_rh)
    extend = "neither"
    paths: dict[str, Path] = {}

    if include_yz:
        fig, ax = plt.subplots(figsize=(8.4, 5.2), constrained_layout=True)
        image, grid = _draw_yz_field(
            ax, post_rh, meta, geom, cmap=AGHIGHI_PAPER_COLORMAP, label="RH / -",
            title="Relative Humidity Distribution",
            vmin=vmin, vmax=vmax,
        )
        fig.colorbar(image, ax=ax, label="Relative humidity from solved post-Eq.17 vapor field", extend=extend)
        if np.isfinite(grid).any() and np.nanmin(grid) <= 1.0 <= np.nanmax(grid):
            ax.contour(np.ma.masked_invalid(grid), levels=[1.0], colors="black", linewidths=1.0)

        ix = np.asarray(meta["Ix"], dtype=int)
        iy = np.asarray(meta["Iy"], dtype=int)
        iz = np.asarray(meta["Iz"], dtype=int)
        slice_mask = ix == meta["Nx"] // 2
        site_slice = slice_mask & fields["nucleation_site"]
        channel_constrained = slice_mask & fields["nucleation_candidate"] & masks["channel_boundary"]
        bottom_constrained = slice_mask & fields["nucleation_candidate"] & masks["bottom_boundary"]
        if np.any(site_slice):
            ax.scatter(iy[site_slice], iz[site_slice], s=20, marker="o", facecolors="none",
                       edgecolors="#202020", linewidths=0.8, label="equilibrium wet/nucleation site")
        if np.any(channel_constrained):
            ax.scatter(iy[channel_constrained], iz[channel_constrained], s=24, marker="s", facecolors="none",
                       edgecolors="#8c510a", linewidths=0.9, label="supersaturated channel BC (not converted)")
        if np.any(bottom_constrained):
            ax.scatter(iy[bottom_constrained], iz[bottom_constrained], s=24, marker="^", facecolors="none",
                       edgecolors="#01665e", linewidths=0.9, label="supersaturated source BC (not converted)")
        if np.any(site_slice | channel_constrained | bottom_constrained):
            ax.legend(loc="upper left", fontsize=7, frameon=True)
        _annotate_actual_range(ax, post_rh)
        yz_path = physics_dir / "04_Relative_Humidity_Distribution_YZ.png"
        _save_reduced_png(fig, yz_path, dpi)
        paths["relative_humidity_distribution_yz"] = yz_path

    ix = np.asarray(meta["Ix"], dtype=int)
    iy = np.asarray(meta["Iy"], dtype=int)
    iz = np.asarray(meta["Iz"], dtype=int)
    layer = _representative_xy_layer(meta)
    fig, ax = plt.subplots(figsize=(8.2, 5.2), constrained_layout=True)
    image, xy_grid = _draw_xy_layer_field(
        ax, post_rh, meta, geom, layer=layer, cmap=AGHIGHI_PAPER_COLORMAP,
        title="Relative Humidity Distribution",
        vmin=vmin, vmax=vmax,
    )
    fig.colorbar(image, ax=ax, label="Relative humidity from solved post-Eq.17 vapor field", extend=extend)
    if np.isfinite(xy_grid).any() and np.nanmin(xy_grid) <= 1.0 <= np.nanmax(xy_grid):
        ax.contour(np.ma.masked_invalid(xy_grid), levels=[1.0], colors="black", linewidths=0.9)

    layer_mask = iz == layer
    site_layer = layer_mask & fields["nucleation_site"]
    channel_layer = layer_mask & fields["nucleation_candidate"] & masks["channel_boundary"]
    bottom_layer = layer_mask & fields["nucleation_candidate"] & masks["bottom_boundary"]
    if np.any(site_layer):
        ax.scatter(ix[site_layer], iy[site_layer], s=16, marker="o", facecolors="none",
                   edgecolors="#202020", linewidths=0.7, label="equilibrium wet/nucleation site")
    if np.any(channel_layer):
        ax.scatter(ix[channel_layer], iy[channel_layer], s=20, marker="s", facecolors="none",
                   edgecolors="#8c510a", linewidths=0.8, label="supersaturated channel BC")
    if np.any(bottom_layer):
        ax.scatter(ix[bottom_layer], iy[bottom_layer], s=20, marker="^", facecolors="none",
                   edgecolors="#01665e", linewidths=0.8, label="supersaturated source BC")
    if np.any(site_layer | channel_layer | bottom_layer):
        ax.legend(loc="upper right", fontsize=7, frameon=True)
    _annotate_actual_range(ax, post_rh[layer_mask])
    xy_path = diagnostics_dir / "D13_Relative_Humidity_Distribution_XY.png"
    _save_reduced_png(fig, xy_path, dpi)
    paths["relative_humidity_distribution_xy"] = xy_path
    return paths


def _fig8_fields(diffusion_bundle: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return the final A2/A3/B7.5 fields used in Fig.-8 analogues."""
    n_pores = diffusion_bundle["network"].Np
    vapor = dict(diffusion_bundle.get("vapor_diffusion", {}))
    heat = dict(diffusion_bundle.get("heat_transfer", {}))
    phase_state = dict(diffusion_bundle.get("phase_state", {}))
    return {
        "water_vapor_concentration_mol_per_m3": np.asarray(
            vapor.get("pore.h2o_vapor_concentration", np.full(n_pores, np.nan)), dtype=float
        ),
        "temperature_k": np.asarray(heat.get("pore_temperature_k", np.full(n_pores, np.nan)), dtype=float),
        "liquid_saturation": np.asarray(
            phase_state.get("pore_liquid_saturation", diffusion_bundle["pore_occupancy"]), dtype=float
        ),
        "cluster_id": np.asarray(phase_state.get("pore_cluster_id", np.full(n_pores, -1)), dtype=int),
    }


def _fig8_yz_axis(ax: plt.Axes, meta: dict[str, Any], geom: dict[str, Any]) -> None:
    left_channel_width = float(geom.get("channel_left_width_m", geom["channel_width_m"]))
    rib_width = float(geom["rib_width_m"])
    total_width = max(float(geom["channel_length_m"]), 1e-12)
    for boundary in (left_channel_width / total_width * meta["Ny"], (left_channel_width + rib_width) / total_width * meta["Ny"]):
        ax.axvline(boundary, color="white", linestyle="--", linewidth=1.0)
    ax.set_xlabel("y index (channel | rib | channel)")
    ax.set_ylabel("z index (CL/GDL to channel)")


def _yz_slice_entities(network: Any, meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return actual OpenPNM pores/throats in the central YZ slice.

    A pore is in the slice when its existing ``Ix`` label equals ``Nx // 2``.
    A throat is shown only when *both* endpoints are among those pores.  Thus
    every rendered segment is an unmodified ``throat.conns`` connection; no
    projected or inferred neighbours are introduced for visualization.
    """
    coords_um = np.asarray(network["pore.coords"], dtype=float) * 1.0e6
    conns = np.asarray(network["throat.conns"], dtype=int)
    pore_mask = np.asarray(meta["Ix"], dtype=int) == int(meta["Nx"]) // 2
    throat_mask = np.all(pore_mask[conns], axis=1)
    return coords_um, conns, pore_mask, throat_mask


def _format_yz_network_axis(ax: plt.Axes, geom: dict[str, Any], coords_um: np.ndarray, pore_mask: np.ndarray) -> None:
    """Format a coordinate-faithful YZ view without a reconstructed grid."""
    left = float(geom.get("channel_left_width_m", geom["channel_width_m"])) * 1.0e6
    rib = float(geom["rib_width_m"]) * 1.0e6
    for boundary in (left, left + rib):
        ax.axvline(boundary, color="0.65", linestyle="--", linewidth=0.7, alpha=0.8, zorder=0)
    y = coords_um[pore_mask, 1]
    z = coords_um[pore_mask, 2]
    if y.size:
        y_pad = max((float(np.max(y)) - float(np.min(y))) * 0.035, 1.0)
        z_pad = max((float(np.max(z)) - float(np.min(z))) * 0.075, 1.0)
        ax.set_xlim(float(np.min(y)) - y_pad, float(np.max(y)) + y_pad)
        ax.set_ylim(float(np.min(z)) - z_pad, float(np.max(z)) + z_pad)
    ax.set_xlabel("y [µm] (channel | rib | channel)")
    ax.set_ylabel("z [µm] (CL/GDL to channel)")
    # A data-coordinate circle must remain a physical circle in the YZ view.
    ax.set_aspect("equal", adjustable="box")


def _yz_display_axis_extents(coords_um: np.ndarray, pore_mask: np.ndarray) -> tuple[list[float], list[float]]:
    """Return the coordinate-faithful padded YZ limits shared by a and b views."""
    y = coords_um[pore_mask, 1]
    z = coords_um[pore_mask, 2]
    if not y.size:
        raise ValueError("A YZ display requires at least one selected pore")
    y_pad = max((float(np.max(y)) - float(np.min(y))) * 0.035, 1.0)
    z_pad = max((float(np.max(z)) - float(np.min(z))) * 0.075, 1.0)
    return [float(np.min(y)) - y_pad, float(np.max(y)) + y_pad], [float(np.min(z)) - z_pad, float(np.max(z)) + z_pad]


def _modeled_pore_diameters_um(network: Any) -> np.ndarray:
    """Return the network's modeled pore diameter in the plotted coordinate unit.

    ``pore.diameter`` is retained exactly as defined by the network model; it
    may be an equivalent diameter rather than an ideal geometric sphere.  The
    display uses that modeled physical diameter without reinterpretation.
    """
    if "pore.diameter" not in network:
        raise ValueError("Physical pore rendering requires the network property 'pore.diameter'")
    diameter_um = np.asarray(network["pore.diameter"], dtype=float) * 1.0e6
    if diameter_um.shape != (network.Np,) or not np.all(np.isfinite(diameter_um)) or np.any(diameter_um <= 0.0):
        raise ValueError("pore.diameter must contain one positive finite modeled diameter per pore")
    return diameter_um


def _add_physical_pore_circles(
    ax: plt.Axes,
    coords_um: np.ndarray,
    diameter_um: np.ndarray,
    mask: np.ndarray,
    *,
    values: np.ndarray | None = None,
    cmap: Any | None = None,
    norm: Normalize | None = None,
    facecolor: str | None = None,
    edgecolor: str = "#232323",
    alpha: float = 1.0,
    zorder: int = 3,
) -> PatchCollection:
    """Add physical pore circles whose radii are in YZ data coordinates."""
    selected = np.flatnonzero(mask)
    patches = [Circle((coords_um[index, 1], coords_um[index, 2]), radius=diameter_um[index] / 2.0) for index in selected]
    collection = PatchCollection(patches, match_original=False, edgecolor=edgecolor, linewidth=0.28, alpha=alpha, zorder=zorder)
    if values is None:
        collection.set_facecolor(facecolor or "#d5d5d5")
    else:
        collection.set_cmap(cmap)
        collection.set_norm(norm)
        collection.set_array(np.asarray(values, dtype=float)[selected])
    ax.add_collection(collection)
    return collection


def _plot_pore_network_scalar_yz(
    ax: plt.Axes,
    network: Any,
    meta: dict[str, Any],
    values: np.ndarray,
    *,
    cmap: Any,
    signed: bool,
    colored_pore_mask: np.ndarray | None = None,
    relative_humidity_piecewise: bool = False,
) -> tuple[Any, dict[str, float | int]]:
    """Render a pore scalar on exact physical pore bodies, with no throat lines.

    ``colored_pore_mask`` distinguishes a defined interface value from a
    non-interface pore; no artificial zero or throat average is introduced.
    Circle radii are the modeled ``pore.diameter / 2`` in the same micrometre
    data coordinates as the YZ pore centers.
    """
    coords_um, conns, slice_pores, slice_throats = _yz_slice_entities(network, meta)
    diameter_um = _modeled_pore_diameters_um(network)
    values = np.asarray(values, dtype=float)
    if values.shape != (network.Np,):
        raise ValueError("A pore scalar plot requires one value per actual network pore")
    defined = slice_pores & np.isfinite(values)
    if colored_pore_mask is not None:
        candidate = np.asarray(colored_pore_mask, dtype=bool)
        if candidate.shape != (network.Np,):
            raise ValueError("colored_pore_mask must have one value per actual network pore")
        defined &= candidate
    if not np.any(defined):
        raise ValueError("No defined pore values occur in the selected YZ slice")
    displayed_values = values[defined]
    vmin, vmax = _finite_range(displayed_values, symmetric=signed)
    if relative_humidity_piecewise:
        if signed:
            raise ValueError("Relative-humidity visualization cannot use signed normalization")
    neutral = slice_pores & ~defined
    if np.any(neutral):
        _add_physical_pore_circles(
            ax, coords_um, diameter_um, neutral, facecolor="#d5d5d5", edgecolor="0.55", alpha=0.9, zorder=2
        )
    if relative_humidity_piecewise:
        rh_mappable = (_relative_humidity_colorbar_mappable(vmin, vmax) if vmax > 1.0 else
                       ScalarMappable(norm=Normalize(vmin=vmin, vmax=1.0, clip=True), cmap=cmap))
        artist = _add_physical_pore_circles(
            ax, coords_um, diameter_um, defined, values=values, cmap=rh_mappable.cmap,
            norm=rh_mappable.norm, edgecolor="#232323", zorder=3,
        )
    else:
        artist = _add_physical_pore_circles(
            ax, coords_um, diameter_um, defined, values=values, cmap=cmap,
            norm=Normalize(vmin=vmin, vmax=vmax), edgecolor="#232323", zorder=3,
        )
    _format_yz_network_axis(ax, meta["geometry"], coords_um, slice_pores)
    display_y_extent, display_z_extent = _yz_display_axis_extents(coords_um, slice_pores)
    return artist, {
        "displayed_pore_count": int(np.count_nonzero(slice_pores)),
        "colored_pore_count": int(np.count_nonzero(defined)),
        "displayed_throat_count": int(np.count_nonzero(slice_throats)),
        "displayed_pore_diameter_min_um": float(np.min(diameter_um[slice_pores])),
        "displayed_pore_diameter_max_um": float(np.max(diameter_um[slice_pores])),
        "actual_min": float(np.min(displayed_values)),
        "actual_max": float(np.max(displayed_values)),
        "display_vmin": float(vmin),
        "display_vmax": float(RH_SUPERSATURATION_MAX if relative_humidity_piecewise and vmax > 1.0 else vmax),
        "relative_humidity_transition": 1.0 if relative_humidity_piecewise else None,
        "relative_humidity_supersaturated_color": "graded_pink_to_magenta" if relative_humidity_piecewise else None,
        "display_y_extent_um": display_y_extent,
        "display_z_extent_um": display_z_extent,
    }


def _save_fig8_analogues(diffusion_bundle: dict[str, Any], output_dir: Path, dpi: int) -> dict[str, Path]:
    """Save reproducible 2-D Fig. 8b-d analogues from the final model state.

    The x-midplane is used consistently because the present reference geometry
    is uniform in the channel-flow direction.  This preserves the channel-rib
    contrast in the y-z plane without interpolation of pore data.
    """
    meta = diffusion_bundle["meta"]
    geom = meta["geometry"]
    fields = _fig8_fields(diffusion_bundle)
    specifications = [
        (
            "fig8b_water_vapor_concentration_yz",
            "Fig. 8b analog: H2O vapor concentration",
            fields["water_vapor_concentration_mol_per_m3"],
            "viridis",
            "c_H2O / mol m$^{-3}$",
        ),
        (
            "fig8c_temperature_yz",
            "Fig. 8c analog: temperature field",
            fields["temperature_k"],
            "inferno",
            "T / K",
        ),
    ]
    paths: dict[str, Path] = {}
    for key, title, values, cmap, label in specifications:
        grid = _make_pore_grid(values, meta, axis="yz").T
        finite = grid[np.isfinite(grid)]
        vmin = None if finite.size == 0 else float(np.min(finite))
        vmax = None if finite.size == 0 else float(np.max(finite))
        if vmin is not None and vmax is not None and np.isclose(vmin, vmax):
            pad = max(abs(vmin) * 1e-6, 1e-9)
            vmin, vmax = vmin - pad, vmax + pad
        fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
        image = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        _fig8_yz_axis(ax, meta, geom)
        ax.set_title(title)
        fig.colorbar(image, ax=ax, label=label)
        path = output_dir / f"{key}.png"
        fig.savefig(path, dpi=dpi)
        plt.close(fig)
        paths[key] = path

    cluster_grid = _make_pore_grid(fields["cluster_id"], meta, axis="yz").T
    liquid_grid = _make_pore_grid(fields["liquid_saturation"], meta, axis="yz").T
    masked_clusters = np.ma.masked_where(cluster_grid < 0, cluster_grid)
    max_cluster = int(np.max(fields["cluster_id"])) if np.any(fields["cluster_id"] >= 0) else 0
    cluster_cmap = ListedColormap(plt.cm.tab20(np.linspace(0.0, 1.0, max(2, max_cluster + 1))))
    fig, ax = plt.subplots(figsize=(8.2, 4.6), constrained_layout=True)
    background = ax.imshow(liquid_grid, origin="lower", aspect="auto", cmap="Greys", vmin=0.0, vmax=1.0, alpha=0.25)
    image = ax.imshow(masked_clusters, origin="lower", aspect="auto", cmap=cluster_cmap, vmin=-0.5, vmax=max_cluster + 0.5)
    _fig8_yz_axis(ax, meta, geom)
    ax.set_title("Fig. 8d analog: persistent liquid-water clusters")
    fig.colorbar(image, ax=ax, label="Persistent cluster ID")
    path = output_dir / "fig8d_persistent_liquid_clusters_yz.png"
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    paths["fig8d_persistent_liquid_clusters_yz"] = path
    return paths


def _write_fig8_vtk(diffusion_bundle: dict[str, Any], output_dir: Path) -> Path:
    """Write a legacy VTK PolyData file for ParaView without extra dependencies."""
    network = diffusion_bundle["network"]
    meta = diffusion_bundle["meta"]
    fields = _fig8_fields(diffusion_bundle)
    coordinates = np.asarray(network["pore.coords"], dtype=float)
    connections = np.asarray(network["throat.conns"], dtype=int)
    path = output_dir / "fig8_final_fields.vtk"
    with path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write("# vtk DataFile Version 3.0\n")
        handle.write("PEMFC GDL Fig. 8 analogue fields; coordinates in m\nASCII\nDATASET POLYDATA\n")
        handle.write(f"POINTS {coordinates.shape[0]} float\n")
        for x, y, z in coordinates:
            handle.write(f"{x:.9e} {y:.9e} {z:.9e}\n")
        handle.write(f"LINES {connections.shape[0]} {connections.shape[0] * 3}\n")
        for first, second in connections:
            handle.write(f"2 {int(first)} {int(second)}\n")
        handle.write(f"POINT_DATA {coordinates.shape[0]}\n")
        for field_name, values in fields.items():
            vtk_name = field_name.replace("_", "_")
            vtk_type = "int" if np.issubdtype(values.dtype, np.integer) else "float"
            handle.write(f"SCALARS {vtk_name} {vtk_type} 1\nLOOKUP_TABLE default\n")
            for value in values:
                handle.write(f"{int(value)}\n" if vtk_type == "int" else f"{float(value):.9e}\n")
        channel_top = np.isin(np.arange(coordinates.shape[0]), np.asarray(meta["top_channel"], dtype=int)).astype(int)
        handle.write("SCALARS top_channel_boundary int 1\nLOOKUP_TABLE default\n")
        for value in channel_top:
            handle.write(f"{int(value)}\n")
    return path


def _write_reduced_step7_vtk(diffusion_bundle: dict[str, Any], output_dir: Path) -> Path:
    """Export Step-7 physical fields only; no saturation/occupancy placeholder."""
    network, meta = diffusion_bundle["network"], diffusion_bundle["meta"]
    fields = _reduced_step7_fields(diffusion_bundle)
    coordinates = np.asarray(network["pore.coords"], dtype=float)
    connections = np.asarray(network["throat.conns"], dtype=int)
    path = output_dir / "fig8_final_fields.vtk"
    output_fields = {
        "temperature_k": fields["temperature_k"],
        "h2o_vapor_mole_fraction": fields["h2o_mole_fraction"],
        "h2o_vapor_concentration_mol_per_m3": fields["h2o_concentration_mol_per_m3"],
        "pre_nucleation_relative_humidity": fields["dry_rh"],
        "post_eq17_relative_humidity": fields["post_rh"],
        "nucleation_candidate": fields["nucleation_candidate"].astype(np.int32),
        "nucleation_site": fields["nucleation_site"].astype(np.int32),
        "eq16_nucleation_rate_mol_per_s": fields["eq16_rate"],
        "eq17_liquid_phase_change_rate_mol_per_s": fields["eq17_rate"],
        "condensation_rate_mol_per_s": fields["condensation_rate"],
        "evaporation_rate_mol_per_s": fields["evaporation_rate"],
    }
    with path.open("w", encoding="ascii", newline="\n") as handle:
        handle.write("# vtk DataFile Version 3.0\nReduced Aghighi-Gostick Step-7 physical fields; no liquid saturation state\nASCII\nDATASET POLYDATA\n")
        handle.write(f"POINTS {coordinates.shape[0]} float\n")
        for x, y, z in coordinates: handle.write(f"{x:.9e} {y:.9e} {z:.9e}\n")
        handle.write(f"LINES {connections.shape[0]} {connections.shape[0] * 3}\n")
        for first, second in connections: handle.write(f"2 {int(first)} {int(second)}\n")
        handle.write(f"POINT_DATA {coordinates.shape[0]}\n")
        for name, values in output_fields.items():
            vtk_type = "int" if np.issubdtype(values.dtype, np.integer) else "float"
            handle.write(f"SCALARS {name} {vtk_type} 1\nLOOKUP_TABLE default\n")
            for value in values: handle.write(f"{int(value)}\n" if vtk_type == "int" else f"{float(value):.9e}\n")
        channel_top = np.isin(np.arange(coordinates.shape[0]), np.asarray(meta["top_channel"], dtype=int)).astype(int)
        handle.write("SCALARS top_channel_boundary int 1\nLOOKUP_TABLE default\n")
        for value in channel_top: handle.write(f"{int(value)}\n")
    return path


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
    pore_occ = _active_pore_liquid_saturation(diffusion_bundle)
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
    op_gen = diffusion_bundle.get("operating_point_generation")
    mean_saturation = (
        float(op_gen["mean_liquid_saturation"])
        if isinstance(op_gen, dict) and op_gen.get("mean_liquid_saturation") is not None
        else float(np.mean(pore_occ))
    )
    return {
        "case_id": bundle["config"]["project"]["case_name"],
        "input_source": bc.get("source", bundle["config"].get("active_operating_point", {}).get("source", "manual")),
        "temperature_k": float(bc["temperature_k"]),
        "pressure_pa": float(bc["total_pressure_pa"]),
        "relative_humidity_cathode": float(bc["relative_humidity_cathode"]),
        "current_density_a_per_m2": float(bc["current_density_a_per_m2"]),
        "overpotential_v": None if bc.get("overpotential_v") is None else float(bc["overpotential_v"]),
        "mean_saturation": mean_saturation,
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
    pore_occ = _active_pore_liquid_saturation(diffusion_bundle)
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


def _save_openpnm_vapor_rh_validation(
    config: dict[str, Any],
    diffusion_bundle: dict[str, Any],
    output_dir: Path,
    dpi: int,
) -> dict[str, Path] | None:
    model_choices = config.get("model_choices", {})
    vapor_mode = str(model_choices.get("vapor_diffusion", {}).get("mode", "heuristic")).strip().lower()
    reduced_step7 = _is_reduced_aghighi_2017(config)
    if vapor_mode != "openpnm_fickian" and not reduced_step7:
        return None

    rh_bundle = diffusion_bundle.get("relative_humidity", {})
    rh_values = rh_bundle.get("pore_relative_humidity")
    if rh_values is None and "local_relative_humidity_pore" in diffusion_bundle:
        rh_values = diffusion_bundle["local_relative_humidity_pore"]
    if rh_values is None:
        return None

    meta = diffusion_bundle["meta"]
    geom = meta["geometry"]
    rh_values = np.asarray(rh_values, dtype=float)
    ix = np.asarray(meta["Ix"], dtype=int)
    iy = np.asarray(meta["Iy"], dtype=int)
    iz = np.asarray(meta["Iz"], dtype=int)
    mid_x = meta["Nx"] // 2
    slice_mask = ix == mid_x
    slice_y = iy[slice_mask]
    slice_z = iz[slice_mask]
    slice_rh = rh_values[slice_mask]
    slice_occ = np.asarray(diffusion_bundle["pore_occupancy"], dtype=float)[slice_mask]
    if reduced_step7:
        fields = _reduced_step7_fields(diffusion_bundle)
        masks = _reduced_masks(diffusion_bundle)
        candidate_mask = fields["nucleation_candidate"]
        site_mask = fields["nucleation_site"]
        channel_constrained = candidate_mask & masks["channel_boundary"]
        bottom_constrained = candidate_mask & masks["bottom_boundary"]
    else:
        candidate_mask = slice_rh > 1.0
        site_mask = np.zeros(diffusion_bundle["network"].Np, dtype=bool)
        channel_constrained = np.zeros(diffusion_bundle["network"].Np, dtype=bool)
        bottom_constrained = np.zeros(diffusion_bundle["network"].Np, dtype=bool)

    rh_grid = np.full((meta["Ny"], meta["Nz"]), np.nan, dtype=float)
    rh_grid[slice_y, slice_z] = slice_rh
    rh_grid[slice_y[slice_occ > 0.5], slice_z[slice_occ > 0.5]] = np.nan

    rh_vmin, rh_vmax = _finite_range(rh_grid)
    if rh_vmin is None or rh_vmax is None:
        return None

    candidate_y = iy[slice_mask & candidate_mask]
    candidate_z = iz[slice_mask & candidate_mask]
    current_density = float(
        diffusion_bundle.get("boundary_conditions", {}).get(
            "current_density_a_per_m2",
            config["operating_point"]["current_density_a_per_m2"],
        )
    )
    cathode_rh = float(
        diffusion_bundle.get("boundary_conditions", {}).get(
            "relative_humidity_cathode",
            config["operating_point"]["relative_humidity_cathode"],
        )
    )

    split_index = (
        geom["channel_width_m"]
        / max(geom["channel_width_m"] + geom["rib_width_m"], 1e-12)
        * meta["Ny"]
    )

    def _draw_plot(*, vmin: float, vmax: float, filename: str) -> Path:
        fig, ax = plt.subplots(figsize=(8.4, 5.2))
        im = ax.imshow(rh_grid.T, origin="lower", aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
        if reduced_step7:
            # Use the same channel-rib-channel geometry convention as the
            # reduced Fig. 8/9 paper analogues.
            _fig8_yz_axis(ax, meta, geom)
        else:
            ax.axvline(split_index, color="white", linestyle="--", linewidth=1.4)

        contour_data = np.ma.masked_invalid(rh_grid.T)
        contour_array = np.asarray(contour_data.filled(np.nan), dtype=float)
        if np.isfinite(contour_array).any():
            if np.nanmin(contour_array) <= 1.0 <= np.nanmax(contour_array):
                ax.contour(contour_array, levels=[1.0], colors="white", linewidths=1.5)

        if reduced_step7:
            site_slice = slice_mask & site_mask
            channel_slice = slice_mask & channel_constrained
            bottom_slice = slice_mask & bottom_constrained
            if np.any(site_slice): ax.scatter(iy[site_slice], iz[site_slice], s=24, c="#d7191c", label="accepted site")
            if np.any(channel_slice): ax.scatter(iy[channel_slice], iz[channel_slice], s=24, marker="s", facecolors="none", edgecolors="#fdae61", label="channel constrained")
            if np.any(bottom_slice): ax.scatter(iy[bottom_slice], iz[bottom_slice], s=24, marker="^", facecolors="none", edgecolors="#2c7bb6", label="bottom constrained")
            if np.any(site_slice | channel_slice | bottom_slice): ax.legend(loc="upper left", fontsize=7)
        elif candidate_y.size:
            ax.scatter(candidate_y, candidate_z, s=18, facecolors="none", edgecolors="#ff4d4d", linewidths=1.0)

        if reduced_step7:
            left_channel_width = float(geom.get("channel_left_width_m", geom["channel_width_m"]))
            rib_width = float(geom["rib_width_m"])
            total_width = max(float(geom["channel_length_m"]), 1e-12)
            left_boundary = left_channel_width / total_width * meta["Ny"]
            right_boundary = (left_channel_width + rib_width) / total_width * meta["Ny"]
            ax.text(max(left_boundary * 0.5, 0.8), meta["Nz"] - 1.0, "Channel", color="white", fontsize=8, va="top", ha="center")
            ax.text((left_boundary + right_boundary) * 0.5, meta["Nz"] - 1.0, "Rib", color="white", fontsize=8, va="top", ha="center")
            ax.text((right_boundary + meta["Ny"]) * 0.5, meta["Nz"] - 1.0, "Channel", color="white", fontsize=8, va="top", ha="center")
        else:
            ax.text(0.8, meta["Nz"] - 1.0, "Channel side", color="white", fontsize=9, va="top")
            ax.text(split_index + 0.8, meta["Nz"] - 1.0, "Rib side", color="white", fontsize=9, va="top")
        ax.text(0.8, 0.35, "CL/GDL water-source side", color="white", fontsize=9, va="bottom")
        ax.text(
            0.99,
            0.02,
            "Stored nucleation diagnostics" if reduced_step7 else "Red circles: RH > 1 candidates",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.25, "pad": 2},
        )
        ax.set_title(
            "OpenPNM vapor RH validation YZ slice | "
            f"i = {current_density:.0f} A m$^{{-2}}$, RH$_c$ = {cathode_rh:.2f}, mode = {vapor_mode}"
        )
        if not reduced_step7:
            ax.set_xlabel("y index")
            ax.set_ylabel("z index")
        fig.colorbar(im, ax=ax, label="Relative humidity from solved vapor field")
        fig.tight_layout()
        path = output_dir / filename
        if reduced_step7:
            _save_reduced_png(fig, path, dpi)
        else:
            fig.savefig(path, dpi=dpi, bbox_inches="tight")
            plt.close(fig)
        return path

    if reduced_step7:
        return {
            "vapor_rh_solver_validation": _draw_plot(
                vmin=rh_vmin,
                vmax=rh_vmax,
                filename="D01_Vapor_RH_Solver_Validation_YZ.png",
            )
        }
    return {
        "openpnm_vapor_rh_yz_validation": _draw_plot(vmin=rh_vmin, vmax=rh_vmax, filename="openpnm_vapor_rh_yz_validation.png"),
        "openpnm_vapor_rh_yz_validation_clipped": _draw_plot(vmin=rh_vmin, vmax=rh_vmax, filename="openpnm_vapor_rh_yz_validation_clipped.png"),
    }


def _save_condensation_excess_yz(
    diffusion_bundle: dict[str, Any],
    output_dir: Path,
    dpi: int,
) -> Path | None:
    excess = diffusion_bundle.get("local_condensation_excess_concentration_pore")
    if excess is None:
        return None

    meta = diffusion_bundle["meta"]
    excess = np.asarray(excess, dtype=float)
    excess_grid = _make_pore_grid(excess, meta, axis="yz")
    pore_occ = np.asarray(diffusion_bundle["pore_occupancy"], dtype=float)
    occ_grid = _make_pore_grid(pore_occ, meta, axis="yz")
    excess_grid[occ_grid > 0.5] = np.nan
    finite = excess_grid[np.isfinite(excess_grid)]
    vmax = float(np.nanmax(finite)) if finite.size else 1.0
    if vmax <= 0.0:
        vmax = 1.0

    geom = meta["geometry"]
    split_index = geom["channel_width_m"] / max(geom["channel_width_m"] + geom["rib_width_m"], 1e-12) * meta["Ny"]
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    im = ax.imshow(excess_grid.T, origin="lower", aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
    ax.axvline(split_index, color="white", linestyle="--", linewidth=1.4)
    ax.text(0.8, meta["Nz"] - 1.0, "Channel side", color="white", fontsize=9, va="top")
    ax.text(split_index + 0.8, meta["Nz"] - 1.0, "Rib side", color="white", fontsize=9, va="top")
    ax.text(0.8, 0.35, "CL/GDL water-source side", color="white", fontsize=9, va="bottom")
    ax.set_title("Condensation excess YZ diagnostic from solved vapor field")
    ax.set_xlabel("y index")
    ax.set_ylabel("z index")
    fig.colorbar(im, ax=ax, label="Excess vapor concentration / mol m-3")
    fig.tight_layout()
    path = output_dir / "condensation_excess_yz.png"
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
    pore_occ = _active_pore_liquid_saturation(diffusion_bundle)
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
    reduced_diagnostic_states: dict[str, Any] | None = None,
    case_bundle: dict[str, Any] | None = None,
) -> dict[str, Path]:
    dpi = int(config.get("output", {}).get("plot_dpi", 180))
    n_points = int(config.get("postprocessing", {}).get("pressure_sweep_points", 16))
    plot_cfg = _plotting_config(config)
    model_choices = config.get("model_choices", {})
    oxygen_enabled = bool(model_choices.get("oxygen_diffusion", {}).get("enabled", True))
    liquid_enabled = bool(model_choices.get("liquid_distribution", {}).get("enabled", True))
    reduced_step7 = _is_reduced_aghighi_2017(config)
    plot_dirs = get_plot_output_dirs(output_dir) if reduced_step7 else {"physics": output_dir, "diagnostics": output_dir}
    figures: dict[str, Path] = {}
    physics_field_provenance: dict[str, str] = {}
    physics_color_ranges: dict[str, dict[str, float | int | str]] = {}
    if reduced_step7:
        # This route intentionally stops at Eq. 16/17.  Do not render IP,
        # saturation, or evolved liquid-cluster plots as if Step 8 existed.
        if plot_cfg["fast_diagnostics_only"]:
            figures = _save_fast_diagnostics(diffusion_bundle, plot_dirs["diagnostics"], dpi, reduced_step7=True)
        else:
            if plot_cfg["save_core_single_case_plots"]:
                figures["model_geometry_and_boundary_conditions"] = _save_reduced_geometry_yz(
                    network_bundle, plot_dirs["physics"] / "01_Model_Geometry_and_Boundary_Conditions.png", dpi
                )
                physics_field_provenance["model_geometry_and_boundary_conditions"] = "network geometry and prescribed boundary labels"
                _, _, geometry_slice_pores, geometry_slice_throats = _yz_slice_entities(
                    network_bundle["network"], network_bundle["meta"]
                )
                geometry_diameter_um = _modeled_pore_diameters_um(network_bundle["network"])
                physics_color_ranges["model_geometry_and_boundary_conditions"] = {
                    "kind": "geometry",
                    "location": "pore_and_throat",
                    "displayed_pore_count": int(np.count_nonzero(geometry_slice_pores)),
                    "displayed_throat_count": int(np.count_nonzero(geometry_slice_throats)),
                    "displayed_pore_diameter_min_um": float(np.min(geometry_diameter_um[geometry_slice_pores])),
                    "displayed_pore_diameter_max_um": float(np.max(geometry_diameter_um[geometry_slice_pores])),
                    "network_pore_diameter_min_um": float(np.min(geometry_diameter_um)),
                    "network_pore_diameter_max_um": float(np.max(geometry_diameter_um)),
                    "network_throat_count": int(network_bundle["network"].Nt),
                    "rendered_throat_lines": 0,
                }
                if reduced_diagnostic_states is None:
                    raise ValueError("The reduced process-plot sequence requires stored predictor/corrector snapshots")
                process_figures, process_provenance, process_color_ranges = _save_reduced_process_sequence(
                    diffusion_bundle, reduced_diagnostic_states, plot_dirs["physics"], dpi
                )
                figures.update(process_figures)
                physics_field_provenance.update(process_provenance)
                physics_color_ranges.update(process_color_ranges)
                b_figures, b_provenance, b_metadata = _save_reduced_discrete_b_series(
                    diffusion_bundle, reduced_diagnostic_states, plot_dirs["physics"], dpi, process_color_ranges
                )
                figures.update(b_figures)
                physics_field_provenance.update(b_provenance)
                physics_color_ranges.update(b_metadata)
                figures.update(_save_reduced_condensation_model_state_progression(
                    diffusion_bundle,
                    plot_dirs["diagnostics"] / "D04_Condensation_Model_State_Progression.png",
                    dpi,
                    reduced_diagnostic_states,
                ))
                figures.update(_save_reduced_step7_additional_plots(diffusion_bundle, plot_dirs["diagnostics"], dpi))
                # RH is a vapor diagnostic, independent of deliberately-disabled O2.
                vapor_validation = _save_openpnm_vapor_rh_validation(config, diffusion_bundle, plot_dirs["diagnostics"], dpi)
                if vapor_validation is not None:
                    figures.update(vapor_validation)
                if reduced_diagnostic_states is not None and case_bundle is not None:
                    network_figures = plot_reduced_network_diagnostics(
                        {
                            "reduced_diagnostic_states": reduced_diagnostic_states,
                            "network_bundle": network_bundle,
                            "case_bundle": case_bundle,
                            "output_dir": output_dir,
                        },
                        output_dir=plot_dirs["diagnostics"],
                        output_paths={
                            "condensation_interface_locations": plot_dirs["diagnostics"] / "D08_Condensation_and_Interface_Locations_3D.png",
                            "latent_heat_temperature_effect": plot_dirs["diagnostics"] / "D09_Latent_Heat_Temperature_Effect_3D.png",
                            "corrected_temperature_distribution": plot_dirs["diagnostics"] / "D10_Corrected_Temperature_3D_Network.png",
                        },
                    )
                    figures.update(network_figures["paths"])
            if plot_cfg["save_paper_analog_plots"]:
                figures.update(_save_reduced_fig9_analogue(
                    diffusion_bundle, plot_dirs["physics"], plot_dirs["diagnostics"], dpi, include_yz=False
                ))
            if plot_cfg["save_paper_analog_plots"] or plot_cfg["save_fig8_analog_plots"]:
                figures.update(_save_reduced_fig8_analogues(
                    diffusion_bundle, plot_dirs["physics"], plot_dirs["diagnostics"], dpi, include_yz=False
                ))
        if plot_cfg["save_vtk_fields"]:
            figures["fig8_final_fields_vtk"] = _write_reduced_step7_vtk(diffusion_bundle, output_dir)
    elif plot_cfg["fast_diagnostics_only"]:
        figures = _save_fast_diagnostics(diffusion_bundle, output_dir, dpi)
    elif oxygen_enabled and (plot_cfg["save_core_single_case_plots"] or plot_cfg["save_paper_analog_plots"]):
        figures["heuristic_rh_yz_diagnostic"] = _save_fig9_rh_slice(config, diffusion_bundle, output_dir, dpi)
        vapor_validation = _save_openpnm_vapor_rh_validation(config, diffusion_bundle, output_dir, dpi)
        if vapor_validation is not None:
            figures.update(vapor_validation)
    if not reduced_step7 and not plot_cfg["fast_diagnostics_only"] and liquid_enabled and plot_cfg["save_core_single_case_plots"]:
        condensation_excess_path = _save_condensation_excess_yz(diffusion_bundle, output_dir, dpi)
        if condensation_excess_path is not None:
            figures["condensation_excess_yz"] = condensation_excess_path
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
    if not reduced_step7 and not plot_cfg["fast_diagnostics_only"] and plot_cfg["save_paper_analog_plots"] and liquid_enabled:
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
    if not reduced_step7 and liquid_enabled and plot_cfg["save_fig8_analog_plots"]:
        figures.update(_save_fig8_analogues(diffusion_bundle, output_dir, dpi))
    if not reduced_step7 and plot_cfg["save_vtk_fields"]:
        figures["fig8_final_fields_vtk"] = _write_fig8_vtk(diffusion_bundle, output_dir)

    manifest = {
        "plotting_config": plot_cfg,
        "model_choices": model_choices,
        "notes": {
            "relative_humidity_model": "Reduced Step-7 plots use stored dry RH for Eq. 16 and final RH for Eq. 17; they do not infer nucleation from the final field." if reduced_step7 else "Relative humidity is reconstructed from the vapor concentration field and saturation concentration. Vapor can be heuristic or OpenPNM Fickian depending on model choices; condensation-to-liquid coupling is still simplified.",
            "voltage_sweep_model": "Disabled by default because the current workflow does not solve the PEMFC current-voltage relation internally. When enabled, it reruns the structured water-generation workflow at each voltage.",
        },
        "boundary_conditions": boundary_conditions or {},
        "figures": {name: str(path) for name, path in figures.items()},
        "physics_field_provenance": physics_field_provenance,
        "physics_color_ranges": physics_color_ranges,
    }
    (output_dir / "restored_figure_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return figures



def _save_metric_vs_current_by_rh(
    records: list[dict[str, Any]],
    output_dir: Path,
    dpi: int,
    *,
    metric_key: str,
    y_label: str,
    title: str,
    filename: str,
) -> Path | None:
    """Save a Fig. 6b-style plot: metric versus current density grouped by cathode RH.

    This is intended for operating-point sweeps where `current_density_a_per_m2`
    and `relative_humidity_cathode` are varied. It averages duplicate points
    with identical (RH, current density) pairs before plotting.
    """
    required = {"current_density_a_per_m2", "relative_humidity_cathode", metric_key}
    if not records or not all(required.issubset(record.keys()) for record in records):
        return None

    rows: list[tuple[float, float, float]] = []
    for record in records:
        try:
            current_density = float(record["current_density_a_per_m2"])
            rh_value = float(record["relative_humidity_cathode"])
            metric_value = float(record[metric_key])
        except (TypeError, ValueError):
            continue
        if np.isfinite(current_density) and np.isfinite(rh_value) and np.isfinite(metric_value):
            rows.append((rh_value, current_density, metric_value))

    if not rows:
        return None

    unique_currents = sorted({row[1] for row in rows})
    unique_rh = sorted({row[0] for row in rows})
    if len(unique_currents) < 2:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for rh_value in unique_rh:
        points = [(current, value) for rh, current, value in rows if np.isclose(rh, rh_value)]
        if not points:
            continue
        grouped: dict[float, list[float]] = {}
        for current, value in points:
            grouped.setdefault(current, []).append(value)
        x_values = np.asarray(sorted(grouped.keys()), dtype=float)
        y_values = np.asarray([float(np.mean(grouped[current])) for current in x_values], dtype=float)
        if x_values.size < 2:
            continue
        ax.plot(x_values, y_values, marker="o", linewidth=1.8, label=f"RH: {rh_value:g}")

    if not ax.lines:
        plt.close(fig)
        return None

    ax.set_title(title)
    ax.set_xlabel("Current density / A m$^{-2}$")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, title="Cathode RH")
    fig.tight_layout()
    path = output_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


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
        ax.set_title("relative_diffusivity_vs_saturation")
        ax.set_xlabel("Mean saturation")
        ax.set_ylabel("D_eff / D_dry")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        path = summary_output_dir / "relative_diffusivity_vs_saturation.png"
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        paths["relative_diffusivity_vs_saturation"] = path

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

    if bool(_plotting_config(config).get("save_fig6b_style_plots", True)):
        fig6b_specs = [
            (
                "mean_saturation",
                "Liquid water saturation in GDL",
                "Fig. 6b analog: GDL saturation vs imposed current density at different cathode RH",
                "fig6b_saturation_vs_current_density_by_rh.png",
                "fig6b_saturation_vs_current_density_by_rh",
            ),
            (
                "under_rib_saturation",
                "Under-rib liquid saturation",
                "Under-rib liquid saturation vs current density at different cathode RH",
                "fig6b_under_rib_saturation_vs_current_density_by_rh.png",
                "fig6b_under_rib_saturation_vs_current_density_by_rh",
            ),
            (
                "under_channel_saturation",
                "Under-channel liquid saturation",
                "Under-channel liquid saturation vs current density at different cathode RH",
                "fig6b_under_channel_saturation_vs_current_density_by_rh.png",
                "fig6b_under_channel_saturation_vs_current_density_by_rh",
            ),
            (
                "under_rib_to_channel_saturation_ratio",
                "Under-rib / under-channel saturation ratio",
                "Under-rib/channel saturation ratio vs current density at different cathode RH",
                "fig6b_under_rib_channel_ratio_vs_current_density_by_rh.png",
                "fig6b_under_rib_channel_ratio_vs_current_density_by_rh",
            ),
        ]
        for metric_key, y_label, title, filename, path_key in fig6b_specs:
            path = _save_metric_vs_current_by_rh(
                records,
                summary_output_dir,
                dpi,
                metric_key=metric_key,
                y_label=y_label,
                title=title,
                filename=filename,
            )
            if path is not None:
                paths[path_key] = path

    manifest = {
        "run_label": run_label,
        "files": {name: str(path) for name, path in paths.items()},
        "notes": [
            "Fig. 6b-style plots are diagnostic sweep summaries. They are not a direct reproduction of the paper because the current workflow still uses simplified liquid placement, condensation coupling, and uniform-temperature approximations even when OpenPNM vapor diffusion is enabled."
        ],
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
