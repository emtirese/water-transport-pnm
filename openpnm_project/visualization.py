from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Rectangle


def save_geometry_views(
    network_bundle: dict[str, Any],
    output_dir: Path,
    *,
    save_xy: bool = True,
    save_yz: bool = True,
) -> dict[str, Path]:
    pn = network_bundle["network"]
    meta = network_bundle["meta"]
    geom = meta["geometry"]
    y_total = (geom["channel_width_m"] + geom["rib_width_m"]) * 1e6
    x_total = meta["Nx"] * (meta["x_user"][1] - meta["x_user"][0]) * 1e6 if meta["Nx"] > 1 else geom["channel_length_m"] * 1e6

    paths: dict[str, Path] = {}
    if save_xy:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.add_patch(Rectangle((0, 0), geom["channel_length_m"] * 1e6, geom["channel_width_m"] * 1e6, facecolor="#8FC7F3", edgecolor="black", alpha=0.85))
        ax.add_patch(Rectangle((0, geom["channel_width_m"] * 1e6), geom["channel_length_m"] * 1e6, geom["rib_width_m"] * 1e6, facecolor="#E8A16F", edgecolor="black", alpha=0.85))
        top_face = meta["top_face"]
        ax.scatter(meta["x_user"][top_face] * 1e6, meta["y_user"][top_face] * 1e6, s=8, color="#333333", alpha=0.35)
        ax.axhline(geom["channel_width_m"] * 1e6, color="white", linestyle="--", linewidth=1.5)
        ax.set_title("Geometry view: XY top face")
        ax.set_xlabel("x / um")
        ax.set_ylabel("y / um")
        ax.set_xlim(0, geom["channel_length_m"] * 1e6)
        ax.set_ylim(0, y_total)
        fig.tight_layout()
        xy_path = output_dir / "step_geometry_xy.png"
        fig.savefig(xy_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths["xy"] = xy_path

    if save_yz:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.add_patch(Rectangle((0, 0), y_total, geom["gdl_thickness_m"] * 1e6, facecolor="#AED8A8", edgecolor="black", alpha=0.85))
        ax.add_patch(Rectangle((0, geom["gdl_thickness_m"] * 1e6), geom["channel_width_m"] * 1e6, geom["channel_height_m"] * 1e6, facecolor="#8FC7F3", edgecolor="black", alpha=0.85))
        ax.add_patch(Rectangle((geom["channel_width_m"] * 1e6, geom["gdl_thickness_m"] * 1e6), geom["rib_width_m"] * 1e6, geom["rib_height_m"] * 1e6, facecolor="#E8A16F", edgecolor="black", alpha=0.85))
        mid_x = meta["Nx"] // 2
        mask = meta["Ix"] == mid_x
        ax.scatter(meta["y_user"][mask] * 1e6, meta["z_user"][mask] * 1e6, s=8, color="#333333", alpha=0.35)
        ax.axvline(geom["channel_width_m"] * 1e6, color="black", linestyle="--", linewidth=1.2)
        ax.axhline(geom["gdl_thickness_m"] * 1e6, color="black", linewidth=1.2)
        ax.set_title("Geometry view: YZ section with channel / rib boundary")
        ax.set_xlabel("y / um")
        ax.set_ylabel("z / um")
        ax.set_xlim(0, y_total)
        ax.set_ylim(0, (geom["gdl_thickness_m"] + geom["channel_height_m"]) * 1e6)
        fig.tight_layout()
        yz_path = output_dir / "step_geometry_yz.png"
        fig.savefig(yz_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        paths["yz"] = yz_path
    return paths


def save_invasion_view(invasion_bundle: dict[str, Any], output_dir: Path, *, enabled: bool = True) -> Path | None:
    if not enabled:
        return None
    meta = invasion_bundle["meta"]
    if "selected_pore_occupancy" in invasion_bundle:
        pore_occ = np.asarray(invasion_bundle["selected_pore_occupancy"], dtype=bool)
        title = "Selected liquid distribution in YZ slice"
    else:
        pore_occ = np.asarray(invasion_bundle["invasion"]["pore.invasion_sequence"] >= 0, dtype=bool)
        title = "Invasion percolation: invaded pores in YZ slice"
    mid_x = meta["Nx"] // 2
    mask = meta["Ix"] == mid_x

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(meta["y_user"][mask] * 1e6, meta["z_user"][mask] * 1e6, s=18, c=np.where(pore_occ[mask], "#255F85", "#D6DCE5"), alpha=0.9)
    geom = meta["geometry"]
    ax.axvline(geom["channel_width_m"] * 1e6, color="black", linestyle="--", linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("y / um")
    ax.set_ylabel("z / um")
    fig.tight_layout()
    path = output_dir / "selected_liquid_distribution_yz.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_diffusion_view(diffusion_bundle: dict[str, Any], output_dir: Path, *, enabled: bool = True) -> Path | None:
    if not enabled:
        return None
    meta = diffusion_bundle["meta"]
    geom = meta["geometry"]
    concentration = np.asarray(diffusion_bundle["concentration"], dtype=float)
    pore_occ = np.asarray(diffusion_bundle["pore_occupancy"], dtype=float)
    ix = np.asarray(meta["Ix"], dtype=int)
    iy = np.asarray(meta["Iy"], dtype=int)
    iz = np.asarray(meta["Iz"], dtype=int)
    mid_x = meta["Nx"] // 2
    pores_slice = diffusion_bundle["network"].pores()[ix == mid_x]
    conc_map = np.full((meta["Ny"], meta["Nz"]), np.nan)
    occ_map = np.zeros((meta["Ny"], meta["Nz"]))
    conc_map[iy[pores_slice], iz[pores_slice]] = concentration[pores_slice]
    occ_map[iy[pores_slice], iz[pores_slice]] = pore_occ[pores_slice]
    conc_map[occ_map > 0.5] = np.nan

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(conc_map.T, origin="lower", aspect="auto", cmap="RdYlBu_r")
    ax.axvline(geom["channel_width_m"] / max(geom["channel_width_m"] + geom["rib_width_m"], 1e-20) * meta["Ny"], color="white", linestyle="--", linewidth=1.2)
    ax.set_title("Diffusion simulation: gas concentration in YZ slice")
    ax.set_xlabel("y index")
    ax.set_ylabel("z index")
    fig.colorbar(im, ax=ax, label="Gas concentration")
    fig.tight_layout()
    path = output_dir / "step_diffusion_yz.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def save_invasion_progress_gif(
    invasion_bundle: dict[str, Any],
    output_dir: Path,
    n_frames: int = 12,
    *,
    enabled: bool = True,
) -> Path | None:
    if not enabled:
        return None
    meta = invasion_bundle["meta"]
    geom = meta["geometry"]
    ix = np.asarray(meta["Ix"], dtype=int)
    mid_x = meta["Nx"] // 2
    mask = ix == mid_x
    y_slice = np.asarray(meta["y_user"][mask], dtype=float) * 1e6
    z_slice = np.asarray(meta["z_user"][mask], dtype=float) * 1e6
    invasion_sequence = np.asarray(invasion_bundle["invasion"]["pore.invasion_sequence"], dtype=int)
    valid = invasion_sequence[invasion_sequence >= 0]
    max_seq = int(valid.max()) if valid.size else 0
    frame_sequences = np.unique(np.linspace(0, max_seq, max(2, int(n_frames)), dtype=int))

    fig, ax = plt.subplots(figsize=(8, 5))

    def _draw(seq_limit: int) -> None:
        ax.clear()
        invaded = (invasion_sequence >= 0) & (invasion_sequence <= seq_limit)
        colors = np.where(invaded[mask], "#255F85", "#D6DCE5")
        ax.scatter(y_slice, z_slice, s=18, c=colors, alpha=0.9)
        ax.axvline(geom["channel_width_m"] * 1e6, color="black", linestyle="--", linewidth=1.2)
        ax.set_title(f"Invasion progression in YZ slice: step <= {seq_limit}")
        ax.set_xlabel("y / um")
        ax.set_ylabel("z / um")
        ax.set_xlim(0, (geom["channel_width_m"] + geom["rib_width_m"]) * 1e6)
        ax.set_ylim(0, geom["gdl_thickness_m"] * 1e6)

    anim = animation.FuncAnimation(fig, lambda i: _draw(int(frame_sequences[i])), frames=len(frame_sequences), repeat=True)
    path = output_dir / "invasion_percolation_progress.gif"
    writer = animation.PillowWriter(fps=2)
    anim.save(path, writer=writer, dpi=180)
    plt.close(fig)
    return path
