"""Network-exact post-processing plots for the reduced condensation route.

The module consumes only stored diagnostic snapshots.  In particular, it
contains no field reconstruction, interpolation, averaging, or solver call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np


def _pore_field(state: dict[str, Any], key: str, n_pores: int) -> np.ndarray:
    value = np.asarray(state[key], dtype=float)
    if value.shape != (n_pores,):
        raise ValueError(f"{key} must be a one-value-per-pore diagnostic field")
    return value.copy()


def _mask(state: dict[str, Any], key: str, n_pores: int) -> np.ndarray:
    value = np.asarray(state[key], dtype=bool)
    if value.shape != (n_pores,):
        raise ValueError(f"{key} must be a one-value-per-pore mask")
    return value.copy()


def _range(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)[np.isfinite(values)]
    if not finite.size:
        raise ValueError("A plotted field contains no finite values")
    return float(np.min(finite)), float(np.max(finite))


def _normalization(values: np.ndarray) -> Normalize:
    lower, upper = _range(values)
    if lower == upper:
        padding = max(abs(lower) * 1.0e-9, 1.0e-12)
        return Normalize(vmin=lower - padding, vmax=upper + padding)
    return Normalize(vmin=lower, vmax=upper)


def _delta_normalization(values: np.ndarray) -> TwoSlopeNorm:
    maximum = float(np.nanmax(np.abs(np.asarray(values, dtype=float))))
    if not np.isfinite(maximum) or maximum == 0.0:
        maximum = 1.0e-12
    return TwoSlopeNorm(vmin=-maximum, vcenter=0.0, vmax=maximum)


def prepare_reduced_network_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    """Return immutable copies of exact network entities and snapshot fields."""
    states = result.get("reduced_diagnostic_states")
    required = ("dry_predictor", "saturated_predictor", "latent_corrected", "derived_differences")
    if not isinstance(states, dict) or not all(name in states for name in required):
        raise ValueError("Stored reduced diagnostic states are required")
    network = result["network_bundle"]["network"]
    coords_m = np.asarray(network["pore.coords"], dtype=float)
    conns = np.asarray(network["throat.conns"], dtype=int)
    if coords_m.ndim != 2 or coords_m.shape[1] != 3 or conns.ndim != 2 or conns.shape[1] != 2:
        raise ValueError("A three-dimensional pore network with two-endpoint throats is required")
    n_pores = coords_m.shape[0]
    predictor, corrected, difference = states["saturated_predictor"], states["latent_corrected"], states["derived_differences"]
    predictor_temperature = _pore_field(predictor, "temperature_k", n_pores)
    corrected_temperature = _pore_field(corrected, "temperature_k", n_pores)
    delta_temperature = _pore_field(difference, "delta_temperature_latent_k", n_pores)
    if not np.allclose(delta_temperature, corrected_temperature - predictor_temperature, rtol=0.0, atol=0.0, equal_nan=True):
        raise ValueError("Stored delta_temperature_latent_k is inconsistent with the stored predictor/corrected temperatures")
    corrected_rh = _pore_field(corrected, "relative_humidity", n_pores)
    corrected_rate = _pore_field(corrected, "eq17_liquid_phase_change_rate_mol_per_s", n_pores)
    nucleation = _mask(corrected, "eq16_nucleation_site_mask", n_pores)
    interface = _mask(corrected, "eq17_interface_mask", n_pores)
    condensation = interface & (corrected_rate > 0.0)
    evaporation = interface & (corrected_rate < 0.0)
    return {
        "coords_m": coords_m.copy(),
        "throat_conns": conns.copy(),
        "corrected_relative_humidity": corrected_rh,
        "predictor_temperature_k": predictor_temperature,
        "corrected_temperature_k": corrected_temperature,
        "delta_temperature_k": delta_temperature,
        "nucleation_site_mask": nucleation,
        "interface_mask": interface,
        "condensation_interface_mask": condensation,
        "evaporation_interface_mask": evaporation,
        "relative_humidity_above_one_mask": np.isfinite(corrected_rh) & (corrected_rh > 1.0),
        "corrected_eq17_rate_mol_per_s": corrected_rate,
        "metadata": {
            "relative_humidity_range": _range(corrected_rh),
            "predictor_temperature_range_k": _range(predictor_temperature),
            "corrected_temperature_range_k": _range(corrected_temperature),
            "delta_temperature_range_k": _range(delta_temperature),
            "pore_count": int(n_pores),
            "throat_count": int(conns.shape[0]),
            "nucleation_site_count": int(np.count_nonzero(nucleation)),
            "interface_pore_count": int(np.count_nonzero(interface)),
            "condensation_interface_pore_count": int(np.count_nonzero(condensation)),
            "evaporation_interface_pore_count": int(np.count_nonzero(evaporation)),
            "coordinate_units": "m in source network; displayed as micrometres",
        },
    }


def _geometry_context(ax: Any, result: dict[str, Any]) -> None:
    """Add a thin textual top-footprint cue without fabricating a field."""
    geometry = result.get("case_bundle", {}).get("meta", {}).get("geometry", {})
    if all(key in geometry for key in ("channel_left_width_m", "rib_width_m")):
        ax.text2D(0.02, 0.98, "Top footprint: Channel | Rib | Channel", transform=ax.transAxes, va="top", fontsize=8)


def _network_axes() -> tuple[Any, Any]:
    fig = plt.figure(figsize=(8.0, 6.2), constrained_layout=True)
    return fig, fig.add_subplot(111, projection="3d")


def _draw_network(
    ax: Any, data: dict[str, Any], values: np.ndarray, *, cmap: str, norm: Normalize, colorbar_label: str, title: str
) -> Any:
    coords_um = np.asarray(data["coords_m"], dtype=float) * 1.0e6
    segments = coords_um[np.asarray(data["throat_conns"], dtype=int)]
    ax.add_collection3d(Line3DCollection(segments, colors="0.55", linewidths=0.35, alpha=0.55, zorder=1))
    plotted = np.isfinite(values)
    scatter = ax.scatter(
        coords_um[plotted, 0], coords_um[plotted, 1], coords_um[plotted, 2], c=values[plotted], cmap=cmap,
        norm=norm, s=18, edgecolors="black", linewidths=0.18, depthshade=False, zorder=2,
    )
    ax.set(title=title, xlabel="x [µm]", ylabel="y [µm]", zlabel="Through-plane position [µm]")
    ax.view_init(elev=20, azim=-58)
    colorbar = ax.figure.colorbar(scatter, ax=ax, pad=0.10, shrink=0.76)
    colorbar.set_label(colorbar_label)
    return coords_um


def _overlay(ax: Any, coords_um: np.ndarray, mask: np.ndarray, *, marker: str, color: str, label: str, size: float, filled: bool = True) -> None:
    if not np.any(mask):
        return
    kwargs: dict[str, Any] = {"marker": marker, "s": size, "label": label, "depthshade": False, "zorder": 4}
    if filled:
        kwargs.update({"c": color, "edgecolors": "black", "linewidths": 0.4})
    else:
        kwargs.update({"facecolors": "none", "edgecolors": color, "linewidths": 1.15})
    ax.scatter(coords_um[mask, 0], coords_um[mask, 1], coords_um[mask, 2], **kwargs)


def _save(fig: Any, path: Path) -> Path:
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_reduced_network_diagnostics(
    result: dict[str, Any], *, output_dir: str | Path | None = None,
    output_paths: dict[str, str | Path] | None = None,
) -> dict[str, Any]:
    """Write network-exact condensation and latent-temperature PNG diagnostics."""
    data = prepare_reduced_network_diagnostics(result)
    destination = Path(output_dir) if output_dir is not None else Path(result["output_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    paths_requested = {
        "condensation_interface_locations": destination / "condensation_interface_locations.png",
        "latent_heat_temperature_effect": destination / "latent_heat_temperature_effect.png",
        "corrected_temperature_distribution": destination / "corrected_temperature_distribution.png",
    }
    if output_paths is not None:
        unknown = set(output_paths) - set(paths_requested)
        if unknown:
            raise ValueError(f"Unknown network diagnostic output names: {sorted(unknown)}")
        paths_requested.update({name: Path(path) for name, path in output_paths.items()})
    for path in paths_requested.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    fig, ax = _network_axes()
    coords_um = _draw_network(
        ax, data, data["corrected_relative_humidity"], cmap="viridis", norm=_normalization(data["corrected_relative_humidity"]),
        colorbar_label="Relative Humidity [-]", title="Condensation and Interface Locations",
    )
    _overlay(ax, coords_um, data["relative_humidity_above_one_mask"], marker="o", color="#f4a261", label="RH > 1", size=36, filled=False)
    _overlay(ax, coords_um, data["nucleation_site_mask"], marker="X", color="#d62828", label="Nucleation site", size=58)
    _overlay(ax, coords_um, data["interface_mask"], marker="D", color="#00b4d8", label="Gas-liquid interface", size=39, filled=False)
    _overlay(ax, coords_um, data["condensation_interface_mask"], marker="^", color="#2a9d8f", label="Condensation interface", size=46)
    _overlay(ax, coords_um, data["evaporation_interface_mask"], marker="v", color="#6a4c93", label="Evaporation interface", size=46)
    _geometry_context(ax, result)
    if any(np.any(data[key]) for key in ("relative_humidity_above_one_mask", "nucleation_site_mask", "interface_mask", "condensation_interface_mask", "evaporation_interface_mask")):
        ax.legend(loc="upper right", fontsize=7)
    paths["condensation_interface_locations"] = _save(fig, paths_requested["condensation_interface_locations"])

    fig, ax = _network_axes()
    _draw_network(
        ax, data, data["delta_temperature_k"], cmap="coolwarm", norm=_delta_normalization(data["delta_temperature_k"]),
        colorbar_label="ΔT [K]", title="Latent Heat Temperature Effect",
    )
    _geometry_context(ax, result)
    paths["latent_heat_temperature_effect"] = _save(fig, paths_requested["latent_heat_temperature_effect"])

    fig, ax = _network_axes()
    _draw_network(
        ax, data, data["corrected_temperature_k"], cmap="inferno", norm=_normalization(data["corrected_temperature_k"]),
        colorbar_label="Temperature [K]", title="Corrected Temperature Distribution",
    )
    _geometry_context(ax, result)
    paths["corrected_temperature_distribution"] = _save(fig, paths_requested["corrected_temperature_distribution"])
    return {"paths": paths, "metadata": data["metadata"], "data": data}
