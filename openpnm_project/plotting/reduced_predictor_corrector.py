"""Report figure for already-computed reduced predictor/corrector fields.

This is strictly a post-processing adapter: it accepts a completed case bundle
and never calls a transport or thermal solver.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def _field(value: Any, n_pores: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float).copy()
    if array.shape != (n_pores,) or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite pore field of length {n_pores}")
    return array


def _mask(indices: Any, n_pores: int) -> np.ndarray:
    result = np.zeros(n_pores, dtype=bool)
    values = np.asarray(indices, dtype=int)
    if values.size:
        result[values] = True
    return result


def prepare_reduced_predictor_corrector_data(bundle: dict[str, Any]) -> dict[str, Any]:
    """Return named copies of existing Step-7d fields, without mutation."""
    if str(bundle.get("summary", {}).get("model_route", {}).get("active_mode", bundle["config"].get("liquid_model", {}).get("active_mode", ""))) != "reduced_aghighi_2017":
        raise ValueError("The predictor/corrector figure is defined only for reduced_aghighi_2017")
    pn = bundle["network_bundle"]["network"]
    n_pores = int(pn.Np)
    latent = bundle.get("reduced_latent_heat_bundle") or {}
    nucleation = bundle.get("reduced_nucleation_bundle") or {}
    vapor = bundle["vapor_bundle"]
    heat = bundle["heat_bundle"]
    rh = bundle["relative_humidity_bundle"]
    required = {
        "T_predictor": latent.get("pore.predictor_temperature_k"),
        "RH_predictor": latent.get("pore.predictor_relative_humidity"),
        "n_dot_liq_predictor": latent.get("predictor_phase_change_rate_mol_per_s"),
        "T_corrected": heat.get("pore_temperature_k"),
        "RH_corrected": rh.get("pore_relative_humidity"),
        "n_dot_liq_corrected": vapor.get("pore.liquid_phase_change_rate_mol_per_s"),
    }
    data = {name: _field(value, n_pores, name) for name, value in required.items()}
    data["delta_temperature"] = data["T_corrected"] - data["T_predictor"]
    data["delta_liquid_rate"] = data["n_dot_liq_corrected"] - data["n_dot_liq_predictor"]
    data["coords"] = np.asarray(pn["pore.coords"], dtype=float).copy()
    data["nucleation_site"] = np.asarray(nucleation.get("pore.nucleation_site", np.zeros(n_pores)), dtype=bool).copy()
    data["nucleation_candidate"] = np.asarray(nucleation.get("pore.nucleation_candidate", np.zeros(n_pores)), dtype=bool).copy()
    data["interface"] = _mask(vapor.get("interface_pores", []), n_pores)
    data["geometry"] = dict(bundle["case_bundle"]["meta"]["geometry"])
    data["diagnostics"] = {
        "predictor_condensation_rate_mol_per_s": latent.get("total_condensation_rate_mol_per_s"),
        "predictor_evaporation_rate_mol_per_s": latent.get("total_evaporation_rate_mol_per_s"),
        "latent_power_w": latent.get("total_latent_heat_source_w"),
        "corrected_condensation_rate_mol_per_s": latent.get("corrected_total_condensation_rate_mol_per_s"),
        "corrected_evaporation_rate_mol_per_s": latent.get("corrected_total_evaporation_rate_mol_per_s"),
    }
    return data


def project_reduced_fields_yz(data: dict[str, Any]) -> dict[str, Any]:
    """Deterministically project the x-replicated structured GDL onto y-z.

    Scalars are averaged across x, discrete markers use logical OR, and pore
    rates are summed because they are additive local molar contributions.
    """
    coords = np.asarray(data["coords"], dtype=float)
    y_values, iy = np.unique(coords[:, 1], return_inverse=True)
    z_values, iz = np.unique(coords[:, 2], return_inverse=True)
    shape = (z_values.size, y_values.size)
    count = np.zeros(shape, dtype=float)
    np.add.at(count, (iz, iy), 1.0)

    def mean(field: np.ndarray) -> np.ndarray:
        total = np.zeros(shape, dtype=float)
        np.add.at(total, (iz, iy), field)
        return total / count

    def summed(field: np.ndarray) -> np.ndarray:
        total = np.zeros(shape, dtype=float)
        np.add.at(total, (iz, iy), field)
        return total

    def logical_or(field: np.ndarray) -> np.ndarray:
        result = np.zeros(shape, dtype=bool)
        np.logical_or.at(result, (iz, iy), field)
        return result

    return {
        "y_mm": y_values * 1.0e3,
        "z_mm": z_values * 1.0e3,
        "T_predictor": mean(data["T_predictor"]),
        "RH_predictor": mean(data["RH_predictor"]),
        "delta_temperature": mean(data["delta_temperature"]),
        "delta_liquid_rate": summed(data["delta_liquid_rate"]),
        "nucleation_site": logical_or(data["nucleation_site"]),
        "nucleation_candidate": logical_or(data["nucleation_candidate"]),
        "interface": logical_or(data["interface"]),
        "x_reduction": "mean for temperature/RH; logical OR for masks; sum for additive Eq. 17 rates",
    }


def _symmetric_limit(values: np.ndarray) -> float:
    maximum = float(np.nanmax(np.abs(values))) if values.size else 0.0
    return maximum if maximum > 0.0 and np.isfinite(maximum) else 1.0


def _extent(projection: dict[str, Any]) -> tuple[float, float, float, float]:
    y, z = projection["y_mm"], projection["z_mm"]
    return float(y.min()), float(y.max()), float(z.min()), float(z.max())


def _decorate_axis(ax: Any, projection: dict[str, Any], geometry: dict[str, Any], label: str) -> None:
    xmin, xmax, zmin, zmax = _extent(projection)
    # Every panel has identical projected limits and the same report-oriented
    # box aspect.  ``auto`` avoids wasting most of a 2x2 page on the thin GDL
    # aspect ratio while retaining the physical millimetre coordinates.
    ax.set(xlim=(xmin, xmax), ylim=(zmin, zmax), aspect="auto", xlabel="Channel–rib–channel coordinate, y [mm]", ylabel="Through-plane coordinate, z [mm]")
    ax.text(0.01, 0.02, "CL / GDL source side", transform=ax.transAxes, fontsize=8, va="bottom")
    ax.text(0.99, 0.98, "channel / rib side", transform=ax.transAxes, fontsize=8, ha="right", va="top")
    left = float(geometry.get("channel_left_width_m", geometry["channel_width_m"])) * 1e3
    rib = float(geometry["rib_width_m"]) * 1e3
    right = max(xmax - (left + rib), 0.0)
    ax.text(left * 0.5, 0.89, "channel", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    ax.text(left + rib * 0.5, 0.89, "rib", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    if right > 0.0:
        ax.text(left + rib + right * 0.5, 0.89, "channel", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    ax.text(-0.13, 1.03, label, transform=ax.transAxes, fontweight="bold", fontsize=12)


def _image(ax: Any, field: np.ndarray, projection: dict[str, Any], *, cmap: str, label: str, norm: Any = None) -> Any:
    image = ax.imshow(field, origin="lower", extent=_extent(projection), cmap=cmap, aspect="auto", norm=norm)
    colorbar = ax.figure.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label(label)
    return image


def generate_reduced_predictor_corrector_figure(
    bundle: dict[str, Any], *, output_dir: str | Path | None = None, basename: str = "predictor_corrector_diagnostics", dpi: int = 360
) -> dict[str, Any]:
    """Write the explicit report-quality Step-7d PNG and vector PDF figure."""
    data = prepare_reduced_predictor_corrector_data(bundle)
    projection = project_reduced_fields_yz(data)
    destination = Path(output_dir) if output_dir is not None else Path(bundle["output_dir"])
    destination.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), constrained_layout=True)
    geometry = data["geometry"]

    _image(axes[0, 0], projection["T_predictor"], projection, cmap="inferno", label="Temperature, T^(0) [K]")
    _decorate_axis(axes[0, 0], projection, geometry, "(a)")

    rh_image = _image(axes[0, 1], projection["RH_predictor"], projection, cmap="viridis", label="Relative humidity, RH^(0) [-]")
    rh_grid = projection["RH_predictor"]
    if np.nanmin(rh_grid) <= 1.0 <= np.nanmax(rh_grid):
        axes[0, 1].contour(projection["y_mm"], projection["z_mm"], rh_grid, levels=[1.0], colors="white", linewidths=1.25)
    y_grid, z_grid = np.meshgrid(projection["y_mm"], projection["z_mm"])
    candidates = projection["nucleation_candidate"]
    sites = projection["nucleation_site"]
    interface = projection["interface"]
    if np.any(candidates):
        axes[0, 1].scatter(y_grid[candidates], z_grid[candidates], s=28, facecolors="none", edgecolors="orange", marker="o", label="Eq. 16 candidates", rasterized=True)
    if np.any(sites):
        axes[0, 1].scatter(y_grid[sites], z_grid[sites], s=38, c="crimson", marker="x", linewidths=1.2, label="Eq. 16 nucleation sites", rasterized=True)
    if np.any(interface):
        axes[0, 1].scatter(y_grid[interface], z_grid[interface], s=24, c="cyan", edgecolors="black", marker="D", linewidths=0.35, label="Eq. 17 saturated interfaces", rasterized=True)
    if np.any(candidates | sites | interface):
        axes[0, 1].legend(loc="lower right", fontsize=7, frameon=True)
    _decorate_axis(axes[0, 1], projection, geometry, "(b)")

    delta_t_limit = _symmetric_limit(projection["delta_temperature"])
    _image(axes[1, 0], projection["delta_temperature"], projection, cmap="coolwarm", label="Latent-heat temperature correction, Delta T [K]", norm=TwoSlopeNorm(vmin=-delta_t_limit, vcenter=0.0, vmax=delta_t_limit))
    _decorate_axis(axes[1, 0], projection, geometry, "(c)")

    delta_rate = projection["delta_liquid_rate"]
    active = projection["interface"]
    rate_limit = _symmetric_limit(delta_rate[active]) if np.any(active) else 1.0
    scale = 1.0e9  # fixed reported unit conversion, never per-case normalization
    scatter = axes[1, 1].scatter(
        y_grid[active], z_grid[active], c=(delta_rate[active] * scale), s=42, marker="o", cmap="coolwarm",
        norm=TwoSlopeNorm(vmin=-rate_limit * scale, vcenter=0.0, vmax=rate_limit * scale), edgecolors="black", linewidths=0.3, rasterized=True,
    )
    if not np.any(active):
        axes[1, 1].text(0.5, 0.5, "No active Eq. 17 interface sites", transform=axes[1, 1].transAxes, ha="center", va="center")
    colorbar = fig.colorbar(scatter, ax=axes[1, 1], pad=0.02)
    colorbar.set_label("Change in Eq. 17 liquid rate, Delta n_dot_liq [10^-9 mol s^-1]")
    _decorate_axis(axes[1, 1], projection, geometry, "(d)")

    fig.suptitle("Initial State and Latent-Heat Correction", fontsize=13)
    diagnostics = data["diagnostics"]
    # Global rates are returned as structured metadata rather than placed in
    # the axes, where they would compete with the physical field labels.
    png_path = destination / f"{basename}.png"
    pdf_path = destination / f"{basename}.pdf"
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return {"png": png_path, "pdf": pdf_path, "projection": projection, "diagnostics": diagnostics}
