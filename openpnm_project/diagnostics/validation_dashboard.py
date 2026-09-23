"""Optional, post-processing-only validation dashboard for the reduced route.

This module deliberately consumes the bundle returned by
``run_main_case_stepwise``.  It never calls an OpenPNM algorithm, regenerates
models, or writes into a phase/network.  Consequently enabling it cannot
change the heat, vapor, nucleation, or equilibrium-interface solution.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import json

import matplotlib.pyplot as plt
import numpy as np


_R = 8.31446261815324


def _array(mapping: dict[str, Any], *names: str, length: int | None = None) -> np.ndarray | None:
    """Return the first finite-compatible diagnostic array, or ``None``."""
    for name in names:
        if name in mapping and mapping[name] is not None:
            value = np.asarray(mapping[name])
            if length is None or value.shape == (length,):
                return value
    return None


def _stats(values: np.ndarray | None) -> dict[str, float | None]:
    if values is None:
        return {"min": None, "mean": None, "max": None}
    finite = np.asarray(values, dtype=float)[np.isfinite(values)]
    if not finite.size:
        return {"min": None, "mean": None, "max": None}
    return {"min": float(finite.min()), "mean": float(finite.mean()), "max": float(finite.max())}


def _finish(fig: plt.Figure, path: Path | None, show: bool) -> None:
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def _yz(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, str, str]:
    """Return the standard in-plane / through-plane GDL projection."""
    if coords.shape[1] >= 3:
        return coords[:, 1], coords[:, 2], "y [m]", "z, through-plane [m]"
    return coords[:, 0], coords[:, 1], "x [m]", "through-plane coordinate [m]"


def _layer_profile(z: np.ndarray, values: np.ndarray, mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    if mask is None:
        mask = np.ones(z.shape, dtype=bool)
    unique = np.unique(z[mask])
    return unique, np.asarray([np.mean(values[mask & np.isclose(z, level)]) for level in unique])


def _plot_scalar_map(
    coords: np.ndarray, values: np.ndarray, title: str, label: str, path: Path | None, show: bool,
    *, cmap: str = "viridis", marker_size: float = 35.0, overlays: list[tuple[np.ndarray, str, str]] | None = None,
) -> None:
    y, z, y_label, z_label = _yz(coords)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    scatter = ax.scatter(y, z, c=values, s=marker_size, cmap=cmap, edgecolors="none")
    fig.colorbar(scatter, ax=ax, label=label)
    has_overlay = False
    for mask, marker, name in overlays or []:
        if np.any(mask):
            ax.scatter(y[mask], z[mask], s=65, marker=marker, facecolors="none", edgecolors="black", linewidths=1.2, label=name)
            has_overlay = True
    if has_overlay:
        ax.legend(loc="best", frameon=True)
    ax.set(title=title, xlabel=y_label, ylabel=z_label)
    ax.grid(alpha=0.2)
    _finish(fig, path, show)


def _plot_geometry(network: Any, meta: dict[str, Any], coords: np.ndarray, pore_diameter: np.ndarray | None, path: Path | None, show: bool) -> None:
    y, z, y_label, z_label = _yz(coords)
    conns = np.asarray(network["throat.conns"], dtype=int)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for i, j in conns:
        ax.plot([y[i], y[j]], [z[i], z[j]], color="#B8C2CC", linewidth=0.55, zorder=1)
    if pore_diameter is None:
        size = 22.0
    else:
        finite = np.maximum(np.asarray(pore_diameter, dtype=float), 1.0e-30)
        size = 16.0 + 150.0 * finite / np.max(finite)
    labels = [("interior", np.ones(len(y), dtype=bool), "#7B8794"), ("bottom source", meta.get("bottom_face", []), "#D94841"), ("top rib", meta.get("top_rib", []), "#2264A7"), ("top channel", meta.get("top_channel", []), "#159F63")]
    assigned = np.zeros(len(y), dtype=bool)
    for name, pores, color in labels[1:]:
        mask = np.zeros(len(y), dtype=bool)
        mask[np.asarray(pores, dtype=int)] = True
        assigned |= mask
        ax.scatter(y[mask], z[mask], s=np.asarray(size)[mask] if np.ndim(size) else size, c=color, label=name, zorder=3)
    ax.scatter(y[~assigned], z[~assigned], s=np.asarray(size)[~assigned] if np.ndim(size) else size, c="#7B8794", label="interior", zorder=2)
    ax.set(title="Stage 0 — GDL network and boundary labels", xlabel=y_label, ylabel=z_label)
    ax.legend(loc="best", frameon=True)
    ax.grid(alpha=0.2)
    _finish(fig, path, show)


def _plot_histogram(values: np.ndarray | None, title: str, xlabel: str, path: Path | None, show: bool) -> None:
    if values is None:
        return
    finite = np.asarray(values, dtype=float)[np.isfinite(values)]
    if not finite.size:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.hist(finite, bins=min(30, max(6, int(np.sqrt(finite.size)))), color="#2C7FB8", edgecolor="white")
    ax.set(title=title, xlabel=xlabel, ylabel="count")
    ax.grid(axis="y", alpha=0.2)
    _finish(fig, path, show)


def _plot_throat_network(coords: np.ndarray, conns: np.ndarray, values: np.ndarray, path: Path | None, show: bool) -> None:
    y, z, y_label, z_label = _yz(coords)
    value = np.asarray(values, dtype=float)
    finite = np.isfinite(value) & (value > 0.0)
    scaled = np.zeros(value.size)
    if np.any(finite):
        lo, hi = np.log10(value[finite]).min(), np.log10(value[finite]).max()
        scaled[finite] = 0.8 + 3.2 * (np.log10(value[finite]) - lo) / max(hi - lo, 1.0e-14)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for index, (i, j) in enumerate(conns):
        ax.plot([y[i], y[j]], [z[i], z[j]], color=plt.cm.viridis(0.55 if not finite[index] else (scaled[index] - 0.8) / 3.2), linewidth=scaled[index] if finite[index] else 0.35)
    ax.scatter(y, z, s=8, c="#1F2933", zorder=3)
    ax.set(title="Stage 2 — active throat conductance g_d,ij", xlabel=y_label, ylabel=z_label)
    ax.text(0.01, 0.01, "line width scales with log10(g_d)", transform=ax.transAxes, fontsize=9)
    ax.grid(alpha=0.2)
    _finish(fig, path, show)


def _plot_example_pore(network: Any, coords: np.ndarray, pore: int, dry_xb: np.ndarray, xb_star: float, conductance: np.ndarray, r1: float, r2: float, rc: float, path: Path | None, show: bool) -> None:
    conns = np.asarray(network["throat.conns"], dtype=int)
    incident = np.any(conns == pore, axis=1)
    selected = conns[incident]
    neighbours = np.unique(selected[selected != pore])
    y, z, y_label, z_label = _yz(coords)
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for throat, (i, j) in zip(np.flatnonzero(incident), selected):
        ax.plot([y[i], y[j]], [z[i], z[j]], color="#1D4ED8", linewidth=2.2)
        ax.text((y[i] + y[j]) / 2, (z[i] + z[j]) / 2, f"g={conductance[throat]:.2e}", fontsize=8, color="#1D4ED8")
    ax.scatter(y[neighbours], z[neighbours], s=120, c="#BDE3F4", edgecolors="#145374", label="dry neighbours k")
    ax.scatter([y[pore]], [z[pore]], s=160, c="#FFD166", edgecolors="#7C4A03", label=f"candidate p={pore}")
    for point in np.r_[neighbours, pore]:
        ax.annotate(str(point), (y[point], z[point]), xytext=(4, 4), textcoords="offset points", fontsize=9)
    text = (f"X_B,p,dry={dry_xb[pore]:.6g}\nX_B,p*={xb_star:.6g}\n"
            f"r1={r1:.3e} mol/s\nr2={r2:.3e} mol/s\nr_c=r2-r1={rc:.3e} mol/s")
    ax.text(1.02, 0.96, text, transform=ax.transAxes, va="top", fontsize=9, bbox={"boxstyle":"round", "fc":"white", "ec":"#AAB2BD"})
    ax.set(title="Stage 5 — Eq. (16) example candidate pore", xlabel=y_label, ylabel=z_label)
    ax.legend(loc="best", frameon=True)
    ax.grid(alpha=0.2)
    _finish(fig, path, show)


def _write_summary(path: Path | None, rows: list[dict[str, Any]], limitations: list[str]) -> None:
    if path is None:
        return
    lines = ["Reduced Aghighi-2017 validation dashboard", "=" * 47, ""]
    for row in rows:
        lines.append(f"{row['stage']}: {row['status']} | {row['diagnostic']} | {row['metric']}")
        if row.get("notes"):
            lines.append(f"  {row['notes']}")
    lines += ["", "Current reduced-model limitations:"] + [f"- {item}" for item in limitations]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_validation_dashboard(
    result: dict[str, Any], *, enabled: bool = True, show_plots: bool = True, save_plots: bool = True,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Create a diagnostics dashboard from an already completed reduced case.

    Parameters are deliberately limited to the completed case ``result`` and
    plotting controls.  This function does not accept solver settings and
    does not run a solver.  With ``enabled=False`` it returns immediately and
    writes no file.
    """
    if not enabled:
        return {"enabled": False, "figures": {}, "summary_path": None}
    config = result["config"]
    route = str(result.get("summary", {}).get("model_route", {}).get("active_mode", config.get("liquid_model", {}).get("active_mode", "")))
    if route != "reduced_aghighi_2017":
        raise ValueError("The validation dashboard is defined only for reduced_aghighi_2017 results")
    network = result["network_bundle"]["network"]
    coords = np.asarray(network["pore.coords"], dtype=float)
    n_pores = int(network.Np)
    meta = result["case_bundle"]["meta"]
    air = result["case_bundle"]["air"]
    heat = result["heat_bundle"]
    vapor = result["vapor_bundle"]
    rh_bundle = result["relative_humidity_bundle"]
    nucleation = result.get("reduced_nucleation_bundle") or {}
    bc = result["boundary_conditions"]
    destination = Path(output_dir) if output_dir is not None else Path(result["output_dir"]) / "diagnostics"
    if save_plots:
        destination.mkdir(parents=True, exist_ok=True)
    figures: dict[str, str] = {}
    def out(name: str) -> Path | None:
        if not save_plots:
            return None
        path = destination / name
        figures[name] = str(path)
        return path

    pore_diameter = _array(network, "pore.diameter", length=n_pores)
    throat_diameter = _array(network, "throat.diameter", length=int(network.Nt))
    throat_length = _array(network, "throat.length", length=int(network.Nt))
    conns = np.asarray(network["throat.conns"], dtype=int)
    coordination = np.bincount(conns.ravel(), minlength=n_pores)
    temperature = _array(heat, "pore_temperature_k", length=n_pores)
    if temperature is None:
        temperature = _array(air, "pore.temperature", length=n_pores)
    pressure = _array(air, "pore.pressure", length=n_pores)
    diffusivity = _array(air, "pore.h2o_vapor_diffusivity", length=n_pores)
    c_total = None if pressure is None or temperature is None else pressure / (_R * temperature)
    c_d = None if c_total is None or diffusivity is None else c_total * diffusivity
    conductance = _array(vapor, "throat.stagnant_film_diffusive_conductance_dry", "throat.stagnant_film_diffusive_conductance", length=int(network.Nt))
    dry_xb = _array(nucleation, "pre_nucleation_log_stagnant_mole_fraction", length=n_pores)
    dry_xh2o = _array(nucleation, "pre_nucleation_h2o_mole_fraction", length=n_pores)
    dry_rh = _array(nucleation, "pre_nucleation_relative_humidity", length=n_pores)
    wet_xb = _array(vapor, "pore.stagnant_gas_log_mole_fraction", length=n_pores)
    wet_xh2o = _array(vapor, "pore.h2o_vapor_mole_fraction", length=n_pores)
    post_rh = _array(rh_bundle, "pore_relative_humidity", length=n_pores)
    candidate = np.asarray(nucleation.get("pore.nucleation_candidate", np.zeros(n_pores, dtype=bool)), dtype=bool)
    sites = np.asarray(nucleation.get("pore.nucleation_site", np.zeros(n_pores, dtype=bool)), dtype=bool)
    wet_mask = np.asarray(vapor.get("wet_pore_mask", np.zeros(n_pores, dtype=bool)), dtype=bool)
    interface = np.zeros(n_pores, dtype=bool)
    interface[np.asarray(vapor.get("interface_pores", []), dtype=int)] = True
    liquid_rate = _array(vapor, "pore.liquid_phase_change_rate_mol_per_s", length=n_pores)
    eq16_r1 = _array(nucleation, "pore.eq16_r1_mol_per_s", length=n_pores)
    eq16_r2 = _array(nucleation, "pore.eq16_r2_mol_per_s", length=n_pores)
    eq16_rc = _array(nucleation, "pore.eq16_paper_rate_change_mol_per_s", length=n_pores)

    # Stage 0
    _plot_geometry(network, meta, coords, pore_diameter, out("00_network_geometry.png"), show_plots)
    _plot_histogram(pore_diameter, "Stage 0 — pore diameter", "pore diameter [m]", out("00_pore_diameter.png"), show_plots)
    _plot_histogram(throat_diameter, "Stage 0 — throat diameter", "throat diameter [m]", out("00_throat_diameter.png"), show_plots)
    _plot_histogram(throat_length, "Stage 0 — throat length", "throat length [m]", out("00_throat_length.png"), show_plots)
    _plot_histogram(coordination, "Stage 0 — coordination number", "coordination number [-]", out("00_coordination_number.png"), show_plots)

    # Stage 1
    if temperature is not None:
        _plot_scalar_map(coords, temperature, "Stage 1 — Fourier temperature", "T [K]", out("01_temperature_field.png"), show_plots)
        _, z, _, z_label = _yz(coords)
        levels, profile = _layer_profile(z, temperature)
        fig, ax = plt.subplots(figsize=(6.6, 4.4)); ax.plot(profile, levels, marker="o", color="#C44E52")
        ax.set(title="Stage 1 — through-plane temperature", xlabel="mean T [K]", ylabel=z_label); ax.grid(alpha=0.2)
        _finish(fig, out("01_temperature_through_plane.png"), show_plots)

    # Stage 2
    if diffusivity is not None:
        _plot_scalar_map(coords, diffusivity, "Stage 2 — H₂O binary diffusivity", "D_AB [m²/s]", out("02_DAB_field.png"), show_plots)
    if c_d is not None:
        _plot_scalar_map(coords, c_d, "Stage 2 — cD transport coefficient", "cD [mol/(m·s)]", out("02_cD_field.png"), show_plots)
    if temperature is not None and diffusivity is not None:
        fig, ax = plt.subplots(figsize=(6.4, 4.3)); ax.scatter(temperature, diffusivity, s=18, c="#2878B5", alpha=0.8)
        ax.set(title="Stage 2 — local diffusivity dependence", xlabel="T [K]", ylabel="D_AB [m²/s]"); ax.grid(alpha=0.2)
        _finish(fig, out("02_DAB_vs_temperature.png"), show_plots)
    if conductance is not None:
        _plot_throat_network(coords, conns, conductance, out("02_gd_network.png"), show_plots)

    # Stage 3
    if dry_xb is not None:
        _plot_scalar_map(coords, dry_xb, "Stage 3 — dry stagnant-film variable", "X_B = ln(x_B) [-]", out("03_XB_dry.png"), show_plots)
    if dry_xh2o is not None:
        _plot_scalar_map(coords, dry_xh2o, "Stage 3 — dry H₂O mole fraction", "x_H₂O [-]", out("03_xH2O_dry.png"), show_plots)
        _, z, _, z_label = _yz(coords); levels, profile = _layer_profile(z, dry_xh2o)
        fig, ax = plt.subplots(figsize=(6.6, 4.4)); ax.plot(profile, levels, marker="o", color="#2C7FB8")
        ax.set(title="Stage 3 — through-plane dry vapor", xlabel="mean x_H₂O [-]", ylabel=z_label); ax.grid(alpha=0.2)
        _finish(fig, out("03_vapor_through_plane.png"), show_plots)

    # Stage 4
    if dry_rh is not None:
        constrained = np.zeros(n_pores, dtype=bool)
        constrained[np.asarray(meta.get("top_channel", []), dtype=int)] = True
        constrained[np.asarray(meta.get("bottom_face", []), dtype=int)] = True
        _plot_scalar_map(coords, dry_rh, "Stage 4 — pre-nucleation relative humidity", "RH [-]", out("04_RH_field.png"), show_plots, cmap="coolwarm", overlays=[(sites, "o", "accepted site"), (candidate & constrained, "s", "supersaturated constrained")])
        _plot_scalar_map(coords, (dry_rh > 1.0).astype(float), "Stage 4 — supersaturation", "RH > 1 (1=True)", out("04_RH_gt_1.png"), show_plots, cmap="Reds")
        fig, ax = plt.subplots(figsize=(6.4, 4.3)); ax.hist(dry_rh[np.isfinite(dry_rh)], bins=30, color="#5AAE61", edgecolor="white"); ax.axvline(1.0, color="#D73027", linewidth=2, label="RH = 1"); ax.legend(); ax.set(title="Stage 4 — RH distribution", xlabel="RH [-]", ylabel="count")
        _finish(fig, out("04_RH_histogram.png"), show_plots)

    # Stage 5
    _plot_scalar_map(coords, candidate.astype(float), "Stage 5 — Eq. (16) candidate mask", "candidate (1=True)", out("05_eq16_candidates.png"), show_plots, cmap="Greens", overlays=[(sites, "o", "accepted site")])
    if eq16_rc is not None:
        _plot_scalar_map(coords, eq16_rc, "Stage 5 — Eq. (16) paper-signed r_c = r₂ − r₁", "r_c [mol/s]", out("05_eq16_rc.png"), show_plots, cmap="coolwarm", overlays=[(sites, "o", "accepted site")])
    if sites.any() and dry_xb is not None and conductance is not None and eq16_r1 is not None and eq16_r2 is not None and eq16_rc is not None:
        pore = int(np.flatnonzero(sites)[np.argmax(np.abs(eq16_rc[sites]))])
        xb_star = float(np.asarray(nucleation["nucleation_site_equilibrium_log_stagnant_mole_fraction"], dtype=float)[np.flatnonzero(sites).tolist().index(pore)])
        _plot_example_pore(network, coords, pore, dry_xb, xb_star, conductance, float(eq16_r1[pore]), float(eq16_r2[pore]), float(eq16_rc[pore]), out("05_eq16_example_pore.png"), show_plots)

    # Stage 6
    if wet_xb is not None:
        _plot_scalar_map(coords, wet_xb, "Stage 6 — Eq. (17) re-solved X_B", "X_B = ln(x_B) [-]", out("06_XB_wet.png"), show_plots, overlays=[(interface, "o", "gas–liquid interface"), (wet_mask & ~interface, "s", "internal wet")])
    if wet_xb is not None and dry_xb is not None:
        _plot_scalar_map(coords, wet_xb - dry_xb, "Stage 6 — re-solve change", "ΔX_B = X_B,wet − X_B,dry [-]", out("06_delta_XB.png"), show_plots, cmap="coolwarm", overlays=[(interface, "o", "gas–liquid interface")])
    if liquid_rate is not None:
        _plot_scalar_map(coords, liquid_rate, "Stage 6 — Eq. (17) liquid phase-change rate", "ṅ_liq [mol/s]; + condensation, − evaporation", out("06_eq17_rates.png"), show_plots, cmap="coolwarm", overlays=[(interface, "o", "gas–liquid interface")])

    finite = lambda value: value is not None and bool(np.all(np.isfinite(value)))
    vapor_balance = float(vapor.get("vapor_mass_balance_error_mol_per_s", np.nan))
    resolved_geometry = dict(meta.get("resolved_geometry", {}))
    geometry_mode = str(resolved_geometry.get("geometry_mode", config.get("network", {}).get("geometry_mode", "structured_cubic")))
    if geometry_mode == "structured_cubic" and resolved_geometry:
        closure = all(np.isclose(resolved_geometry[f"n{axis}"] * resolved_geometry[f"d{axis}_m"], resolved_geometry[f"l{axis}_m"], rtol=1e-12, atol=1e-18) for axis in ("x", "y", "z"))
        geometry_notes = (
            f"structured {resolved_geometry['nx']}x{resolved_geometry['ny']}x{resolved_geometry['nz']}; "
            f"d=({resolved_geometry['dx_m']:.3e}, {resolved_geometry['dy_m']:.3e}, {resolved_geometry['dz_m']:.3e}) m; "
            f"L=({resolved_geometry['lx_m']:.3e}, {resolved_geometry['ly_m']:.3e}, {resolved_geometry['lz_m']:.3e}) m; "
            f"N*d=L: {'PASS' if closure else 'WARN'}"
        )
    elif geometry_mode == "xrm":
        lengths = np.linalg.norm(coords[conns[:, 1]] - coords[conns[:, 0]], axis=1)
        extents = np.ptp(coords, axis=0)
        geometry_notes = f"XRM bbox={extents.tolist()} m; L_ij min/mean/max=({lengths.min():.3e}, {lengths.mean():.3e}, {lengths.max():.3e}) m"
    else:
        geometry_notes = "Resolved geometry metadata unavailable"
    rows = [
        {"stage":"0", "diagnostic":"network / labels", "status":"PASS" if coords.shape[0] == n_pores and n_pores > 0 else "WARN", "metric":f"mode={geometry_mode}; Np={n_pores}, Nt={network.Nt}", "notes":f"{geometry_notes}; bottom={len(meta.get('bottom_face', []))}, rib={len(meta.get('top_rib', []))}, channel={len(meta.get('top_channel', []))}"},
        {"stage":"1", "diagnostic":"Fourier temperature", "status":"PASS" if finite(temperature) else "WARN", "metric":str(_stats(temperature)), "notes":f"T_rib={config.get('thermal', {}).get('rib_temperature_K')} K; energy balance: {heat.get('energy_balance_note', 'not available from current results')}"},
        {"stage":"2", "diagnostic":"H₂O transport properties", "status":"PASS" if finite(diffusivity) and finite(c_d) and finite(conductance) and np.all(diffusivity > 0) and np.all(c_d > 0) and np.all(conductance > 0) else "WARN", "metric":f"D_AB={_stats(diffusivity)}, cD={_stats(c_d)}, g_d={_stats(conductance)}", "notes":str(vapor.get('transport_property_metadata', {}).get('conductance_formula', 'not available'))},
        {"stage":"3", "diagnostic":"dry FickianDiffusion", "status":"PASS" if finite(dry_xb) and finite(dry_xh2o) and np.all((dry_xh2o >= 0) & (dry_xh2o < 1)) else "WARN", "metric":f"X_B={_stats(dry_xb)}, x_H2O={_stats(dry_xh2o)}", "notes":"Dry boundary-rate balance is not retained separately after a wet re-solve; no additional solve was performed."},
        {"stage":"4", "diagnostic":"relative humidity", "status":"PASS" if finite(dry_rh) else "WARN", "metric":f"RH={_stats(dry_rh)}, RH>1={int(candidate.sum())}, eligible={int(sites.sum())}", "notes":f"excluded channel/bottom supersaturated={int(candidate.sum() - sites.sum())}"},
        {"stage":"5", "diagnostic":"Eq. (16) nucleation", "status":"PASS" if finite(eq16_rc) else "WARN", "metric":f"accepted sites={int(sites.sum())}, r_c={_stats(eq16_rc)}", "notes":"r1/r2 use dry neighbours and dry conductance."},
        {"stage":"6", "diagnostic":"Eq. (17) interface re-solve", "status":"PASS" if finite(wet_xb) and (liquid_rate is None or finite(liquid_rate)) and np.isfinite(vapor_balance) else "WARN", "metric":f"wet={int(wet_mask.sum())}, interface={int(interface.sum())}, residual={vapor_balance:.3e} mol/s", "notes":f"cond={vapor.get('total_condensation_rate_mol_per_s')}, evap={vapor.get('total_evaporation_rate_mol_per_s')}, net={vapor.get('total_liquid_phase_change_rate_mol_per_s')}"},
    ]
    limitations = [
        "No finite liquid pore saturation or liquid-volume evolution.",
        "No invasion percolation and no Eq. (18)/(19) cluster pseudo-time evolution.",
        "No latent-heat feedback or repeated global heat-vapor-topology iteration.",
        "No O₂ transport/electrochemistry coupling in the reduced core route.",
        "The wet mask is an interface/topology representation, not a physical saturation solution.",
    ]
    summary_path = destination / "validation_summary.txt" if save_plots else None
    _write_summary(summary_path, rows, limitations)
    if save_plots:
        (destination / "validation_summary.json").write_text(json.dumps({"rows":rows, "limitations":limitations}, indent=2), encoding="utf-8")
    return {"enabled": True, "output_dir": None if not save_plots else str(destination), "figures": figures, "summary_path": None if summary_path is None else str(summary_path), "rows": rows}
