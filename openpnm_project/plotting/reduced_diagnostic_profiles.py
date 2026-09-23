"""Through-plane reporting profiles from stored reduced diagnostic snapshots.

No solver or model is imported here: these functions only aggregate copied
arrays already present in ``result['reduced_diagnostic_states']``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


_AXIS_NAMES = ("x", "y", "z")


def _through_plane_axis(coords: np.ndarray, bottom: np.ndarray, top: np.ndarray) -> tuple[int, float, float]:
    """Infer the physical CL-to-top coordinate from existing boundary labels."""
    bottom_mean = np.mean(coords[bottom], axis=0)
    top_mean = np.mean(coords[top], axis=0)
    axis = int(np.argmax(np.abs(top_mean - bottom_mean)))
    cl_coordinate, top_coordinate = float(bottom_mean[axis]), float(top_mean[axis])
    if not np.isfinite(cl_coordinate) or not np.isfinite(top_coordinate) or np.isclose(cl_coordinate, top_coordinate):
        raise ValueError("Unable to determine a finite nonzero through-plane span from existing boundary labels")
    return axis, cl_coordinate, top_coordinate


def _profile(values: np.ndarray, layer_index: np.ndarray, n_layers: int) -> dict[str, np.ndarray]:
    values = np.asarray(values, dtype=float)
    count = np.bincount(layer_index, minlength=n_layers).astype(int)
    total = np.bincount(layer_index, weights=values, minlength=n_layers)
    mean = total / count
    sq_total = np.bincount(layer_index, weights=values * values, minlength=n_layers)
    std = np.sqrt(np.maximum(sq_total / count - mean * mean, 0.0))
    minimum = np.asarray([np.min(values[layer_index == layer]) for layer in range(n_layers)], dtype=float)
    maximum = np.asarray([np.max(values[layer_index == layer]) for layer in range(n_layers)], dtype=float)
    return {"mean": mean, "std": std, "min": minimum, "max": maximum, "pore_count": count}


def _eq17_profile(rate: np.ndarray, interface: np.ndarray, layer_index: np.ndarray, n_layers: int) -> dict[str, np.ndarray]:
    rate, interface = np.asarray(rate, dtype=float), np.asarray(interface, dtype=bool)
    active_count = np.bincount(layer_index[interface], minlength=n_layers).astype(int)
    summed = np.bincount(layer_index[interface], weights=rate[interface], minlength=n_layers)
    mean_active = np.full(n_layers, np.nan, dtype=float)
    available = active_count > 0
    mean_active[available] = summed[available] / active_count[available]
    return {"active_interface_pore_count": active_count, "sum_rate_mol_per_s": summed, "mean_active_rate_mol_per_s": mean_active}


def prepare_reduced_diagnostic_profiles(result: dict[str, Any]) -> dict[str, Any]:
    """Prepare deterministic CL-to-top profiles from the three snapshots."""
    states = result.get("reduced_diagnostic_states")
    if not isinstance(states, dict) or not all(name in states for name in ("dry_predictor", "saturated_predictor", "latent_corrected", "derived_differences")):
        raise ValueError("Reduced diagnostic snapshots are required before preparing profiles")
    network = result["network_bundle"]["network"]
    meta = result["case_bundle"]["meta"]
    coords = np.asarray(network["pore.coords"], dtype=float)
    bottom, top = np.asarray(meta["bottom_face"], dtype=int), np.asarray(meta["top_face"], dtype=int)
    axis, cl_coordinate, top_coordinate = _through_plane_axis(coords, bottom, top)
    coordinate = coords[:, axis]
    levels, layer_index = np.unique(coordinate, return_inverse=True)
    zeta_levels = (levels - cl_coordinate) / (top_coordinate - cl_coordinate)
    order = np.argsort(zeta_levels)
    inverse_order = np.empty_like(order)
    inverse_order[order] = np.arange(order.size)
    layer_index = inverse_order[layer_index]
    levels, zeta_levels = levels[order], zeta_levels[order]
    n_layers = levels.size
    dry, saturated, corrected, difference = (
        states["dry_predictor"], states["saturated_predictor"], states["latent_corrected"], states["derived_differences"]
    )
    profile = {
        "metadata": {
            "through_plane_axis": _AXIS_NAMES[axis],
            "through_plane_axis_index": axis,
            "cl_coordinate_m": cl_coordinate,
            "top_coordinate_m": top_coordinate,
            "eq17_aggregation": "sum of additive local liquid phase-change rates per through-plane layer",
            "regional_profiles_implemented": False,
        },
        "layers": {
            "physical_coordinate_m": levels,
            "normalized_depth_zeta": zeta_levels,
            "pore_count": np.bincount(layer_index, minlength=n_layers).astype(int),
        },
        "relative_humidity": {
            "dry_predictor": _profile(dry["relative_humidity"], layer_index, n_layers),
            "saturated_predictor": _profile(saturated["relative_humidity"], layer_index, n_layers),
            "latent_corrected": _profile(corrected["relative_humidity"], layer_index, n_layers),
        },
        "temperature": {
            "predictor": _profile(dry["temperature_k"], layer_index, n_layers),
            "latent_corrected": _profile(corrected["temperature_k"], layer_index, n_layers),
        },
        "differences": {
            "delta_temperature_latent_k": _profile(difference["delta_temperature_latent_k"], layer_index, n_layers),
            "delta_rh_latent": _profile(difference["delta_rh_due_to_latent"], layer_index, n_layers),
            "delta_rh_interface": _profile(difference["delta_rh_due_to_interface"], layer_index, n_layers),
        },
        "eq17": {
            "predictor": _eq17_profile(saturated["eq17_liquid_phase_change_rate_mol_per_s"], saturated["eq17_interface_mask"], layer_index, n_layers),
            "latent_corrected": _eq17_profile(corrected["eq17_liquid_phase_change_rate_mol_per_s"], corrected["eq17_interface_mask"], layer_index, n_layers),
        },
    }
    return profile


def _save_pair(fig: Any, output_dir: Path, basename: str, dpi: int) -> dict[str, Path]:
    png, pdf = output_dir / f"{basename}.png", output_dir / f"{basename}.pdf"
    fig.savefig(png, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"png": png, "pdf": pdf}


def _line_axis(ax: Any, *, ylabel: str) -> None:
    ax.axhline(0.0, color="0.35", linewidth=0.8, zorder=0)
    ax.set(xlim=(0.0, 1.0), xlabel="Normalized GDL depth, ζ [-]", ylabel=ylabel)
    ax.grid(axis="x", alpha=0.18)


def plot_reduced_diagnostic_profiles(
    result: dict[str, Any], *, output_dir: str | Path | None = None, dpi: int = 360
) -> dict[str, Any]:
    """Generate five report figures from stored snapshots, without mutation."""
    profile = prepare_reduced_diagnostic_profiles(result)
    destination = Path(output_dir) if output_dir is not None else Path(result["output_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    zeta = profile["layers"]["normalized_depth_zeta"]
    paths: dict[str, dict[str, Path]] = {}

    fig, ax = plt.subplots(figsize=(6.8, 4.5), constrained_layout=True)
    rh = profile["relative_humidity"]
    ax.plot(zeta, rh["dry_predictor"]["mean"], ":o", color="#4c78a8", label=r"Initial dry state, $RH_{\mathrm{dry}}^{(0)}$")
    ax.plot(zeta, rh["saturated_predictor"]["mean"], "--s", color="#f58518", label=r"Initial saturated state, $RH_{\mathrm{sat}}^{(0)}$")
    ax.plot(zeta, rh["latent_corrected"]["mean"], "-^", color="#54a24b", label=r"Latent corrected, $RH_{\mathrm{sat}}^{(1)}$")
    ax.axhline(1.0, color="0.2", linewidth=0.9, label="Saturation")
    ax.set(xlim=(0.0, 1.0), xlabel="Normalized GDL depth, ζ [-]", ylabel="Relative humidity, RH [-]")
    ax.legend(fontsize=8); ax.grid(axis="x", alpha=0.18)
    paths["rh_three_states"] = _save_pair(fig, destination, "reduced_rh_three_states", dpi)

    fig, ax = plt.subplots(figsize=(6.8, 4.5), constrained_layout=True)
    temp = profile["temperature"]
    ax.plot(zeta, temp["predictor"]["mean"], "--s", color="#4c78a8", label=r"Initial, $T^{(0)}$")
    ax.plot(zeta, temp["latent_corrected"]["mean"], "-^", color="#e45756", label=r"Latent corrected, $T^{(1)}$")
    ax.set(xlim=(0.0, 1.0), xlabel="Normalized GDL depth, ζ [-]", ylabel="Temperature [K]")
    ax.legend(fontsize=8); ax.grid(axis="x", alpha=0.18)
    paths["temperature_predictor_corrected"] = _save_pair(fig, destination, "reduced_temperature_predictor_corrected", dpi)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)
    diff = profile["differences"]
    axes[0].plot(zeta, diff["delta_temperature_latent_k"]["mean"], "-o", color="#e45756")
    _line_axis(axes[0], ylabel="ΔT_latent [K]")
    axes[1].plot(zeta, diff["delta_rh_latent"]["mean"], "-o", color="#54a24b")
    _line_axis(axes[1], ylabel="ΔRH_latent [-]")
    paths["latent_difference_profiles"] = _save_pair(fig, destination, "reduced_latent_difference_profiles", dpi)

    fig, ax = plt.subplots(figsize=(6.8, 4.5), constrained_layout=True)
    ax.plot(zeta, diff["delta_rh_interface"]["mean"], "--o", color="#f58518", label=r"$RH_{\mathrm{sat}}^{(0)} - RH_{\mathrm{dry}}^{(0)}$")
    _line_axis(ax, ylabel="ΔRH_interface [-]")
    ax.legend(fontsize=8)
    paths["interface_rh_effect"] = _save_pair(fig, destination, "reduced_interface_rh_effect", dpi)

    fig, ax = plt.subplots(figsize=(6.8, 4.5), constrained_layout=True)
    eq17 = profile["eq17"]
    scale = 1.0e9  # Fixed presentation unit, not per-case normalization.
    ax.plot(zeta, eq17["predictor"]["sum_rate_mol_per_s"] * scale, "--s", color="#4c78a8", label="Initial Eq. 17")
    ax.plot(zeta, eq17["latent_corrected"]["sum_rate_mol_per_s"] * scale, "-^", color="#e45756", label="Latent-corrected Eq. 17")
    _line_axis(ax, ylabel="Eq. 17 liquid phase-change rate [10^-9 mol s^-1]")
    ax.legend(fontsize=8)
    paths["eq17_rate_profiles"] = _save_pair(fig, destination, "reduced_eq17_rate_profiles", dpi)
    return {"paths": paths, "profiles": profile}
