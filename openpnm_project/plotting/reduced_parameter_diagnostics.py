"""Pore-level scatter diagnostics from stored reduced-model snapshots only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _finite_pair(x: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return finite, copied pore-level pairs without changing stored arrays."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if mask is not None:
        valid &= np.asarray(mask, dtype=bool)
    return x[valid].copy(), y[valid].copy()


def prepare_reduced_parameter_diagnostics(result: dict[str, Any]) -> dict[str, Any]:
    """Prepare raw finite scatter pairs from authoritative diagnostic snapshots."""
    states = result.get("reduced_diagnostic_states")
    required = ("dry_predictor", "saturated_predictor", "latent_corrected", "derived_differences")
    if not isinstance(states, dict) or not all(name in states for name in required):
        raise ValueError("Reduced diagnostic snapshots are required for parameter diagnostics")
    dry = states["dry_predictor"]
    predictor = states["saturated_predictor"]
    corrected = states["latent_corrected"]
    difference = states["derived_differences"]
    predictor_interface = np.asarray(predictor["eq17_interface_mask"], dtype=bool)
    corrected_interface = np.asarray(corrected["eq17_interface_mask"], dtype=bool)
    common_interface = predictor_interface & corrected_interface
    return {
        "supersaturation_vs_eq17_rate": _finite_pair(
            np.asarray(dry["relative_humidity"], dtype=float) - 1.0,
            predictor["eq17_liquid_phase_change_rate_mol_per_s"],
            predictor_interface,
        ),
        "dry_rh_vs_saturated_rh": _finite_pair(dry["relative_humidity"], predictor["relative_humidity"]),
        "latent_deltaT_vs_deltaRH": _finite_pair(
            difference["delta_temperature_latent_k"], difference["delta_rh_due_to_latent"]
        ),
        "eq17_predictor_vs_corrected_rate": _finite_pair(
            predictor["eq17_liquid_phase_change_rate_mol_per_s"],
            corrected["eq17_liquid_phase_change_rate_mol_per_s"],
            common_interface,
        ),
        "dry_rh_vs_interface_deltaRH": _finite_pair(dry["relative_humidity"], difference["delta_rh_due_to_interface"]),
        "metadata": {
            "eq17_predictor_mask": "saturated_predictor.eq17_interface_mask",
            "eq17_common_mask": "saturated_predictor.eq17_interface_mask AND latent_corrected.eq17_interface_mask",
            "point_source": "raw pore-level stored reduced_diagnostic_states arrays",
        },
    }


def _save_scatter(
    x: np.ndarray, y: np.ndarray, *, path: Path, xlabel: str, ylabel: str,
    identity: bool = False, zero: bool = False, saturation: bool = False,
) -> Path:
    fig, ax = plt.subplots(figsize=(6.6, 4.8), constrained_layout=True)
    ax.scatter(x, y, s=26, facecolors="#4c78a8", edgecolors="white", linewidths=0.35, alpha=0.85)
    if identity and x.size:
        lower, upper = min(np.min(x), np.min(y)), max(np.max(x), np.max(y))
        span = max(upper - lower, 1.0e-12)
        padding = 0.04 * span
        ax.plot([lower - padding, upper + padding], [lower - padding, upper + padding], "--", color="0.25", linewidth=1.0, label="y = x")
        ax.legend(fontsize=8)
    if zero:
        ax.axhline(0.0, color="0.35", linewidth=0.8, zorder=0)
        ax.axvline(0.0, color="0.35", linewidth=0.8, zorder=0)
    if saturation:
        ax.axhline(1.0, color="0.35", linewidth=0.8, zorder=0)
        ax.axvline(1.0, color="0.35", linewidth=0.8, zorder=0)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.16)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_reduced_parameter_diagnostics(
    result: dict[str, Any], *, output_dir: str | Path | None = None
) -> dict[str, Path]:
    """Write standalone 300-dpi PNG scatter diagnostics from stored states."""
    data = prepare_reduced_parameter_diagnostics(result)
    destination = Path(output_dir) if output_dir is not None else Path(result["output_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "supersaturation_vs_eq17_rate": _save_scatter(
            *data["supersaturation_vs_eq17_rate"], path=destination / "supersaturation_vs_eq17_rate.png",
            xlabel=r"Initial dry-state supersaturation, $RH_{\mathrm{dry}}^{(0)} - 1$ [-]",
            ylabel=r"Initial Eq. 17 liquid rate [mol s$^{-1}$]", zero=True,
        ),
        "dry_rh_vs_saturated_rh": _save_scatter(
            *data["dry_rh_vs_saturated_rh"], path=destination / "dry_rh_vs_saturated_rh.png",
            xlabel=r"Initial dry-state RH, $RH_{\mathrm{dry}}^{(0)}$ [-]",
            ylabel=r"Initial saturated-state RH, $RH_{\mathrm{sat}}^{(0)}$ [-]", identity=True, saturation=True,
        ),
        "latent_deltaT_vs_deltaRH": _save_scatter(
            *data["latent_deltaT_vs_deltaRH"], path=destination / "latent_deltaT_vs_deltaRH.png",
            xlabel=r"$\Delta T_{\mathrm{latent}}$ [K]", ylabel=r"$\Delta RH_{\mathrm{latent}}$ [-]", zero=True,
        ),
        "eq17_predictor_vs_corrected_rate": _save_scatter(
            *data["eq17_predictor_vs_corrected_rate"], path=destination / "eq17_predictor_vs_corrected_rate.png",
            xlabel=r"Initial Eq. 17 liquid rate [mol s$^{-1}$]",
            ylabel=r"Latent-corrected Eq. 17 liquid rate [mol s$^{-1}$]", identity=True, zero=True,
        ),
        "dry_rh_vs_interface_deltaRH": _save_scatter(
            *data["dry_rh_vs_interface_deltaRH"], path=destination / "dry_rh_vs_interface_deltaRH.png",
            xlabel=r"Initial dry-state RH, $RH_{\mathrm{dry}}^{(0)}$ [-]", ylabel=r"$\Delta RH_{\mathrm{interface}}$ [-]", zero=True,
        ),
    }
    return paths
