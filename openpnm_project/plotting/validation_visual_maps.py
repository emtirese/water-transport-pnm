from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np



def _ensure_output_parent(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _save_validation_figure(fig, path: str | Path, **kwargs) -> Path:
    output_path = _ensure_output_parent(path)
    fig.savefig(output_path, **kwargs)
    return output_path
def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_case_visual_data(case_dir: str | Path) -> dict[str, Any]:
    case_dir = Path(case_dir).resolve()
    with np.load(case_dir / "diagnostic_fields.npz") as diag:
        payload = {key: np.asarray(diag[key]) for key in diag.files}
    payload["case_dir"] = case_dir
    payload["config_snapshot"] = _read_json(case_dir / "config_snapshot.json")
    payload["summary"] = _read_json(case_dir / "03_case_summary_summary.json")
    return payload


def get_pore_coordinates(case_data: dict[str, Any]) -> dict[str, np.ndarray]:
    if all(key in case_data for key in ("Ix", "Iy", "Iz")):
        return {
            "Ix": np.asarray(case_data["Ix"], dtype=int),
            "Iy": np.asarray(case_data["Iy"], dtype=int),
            "Iz": np.asarray(case_data["Iz"], dtype=int),
            "x": np.asarray(case_data.get("x_user", case_data["Ix"]), dtype=float),
            "y": np.asarray(case_data.get("y_user", case_data["Iy"]), dtype=float),
            "z": np.asarray(case_data.get("z_user", case_data["Iz"]), dtype=float),
        }
    return infer_structured_indices_from_coordinates(
        np.asarray(case_data["x_user"], dtype=float),
        np.asarray(case_data["y_user"], dtype=float),
        np.asarray(case_data["z_user"], dtype=float),
    )


def infer_structured_indices_from_coordinates(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    z_coords: np.ndarray,
    *,
    decimals: int = 12,
) -> dict[str, np.ndarray]:
    x_vals = np.unique(np.round(np.asarray(x_coords, dtype=float), decimals=decimals))
    y_vals = np.unique(np.round(np.asarray(y_coords, dtype=float), decimals=decimals))
    z_vals = np.unique(np.round(np.asarray(z_coords, dtype=float), decimals=decimals))
    ix = np.searchsorted(x_vals, np.round(np.asarray(x_coords, dtype=float), decimals=decimals))
    iy = np.searchsorted(y_vals, np.round(np.asarray(y_coords, dtype=float), decimals=decimals))
    iz = np.searchsorted(z_vals, np.round(np.asarray(z_coords, dtype=float), decimals=decimals))
    return {
        "Ix": ix.astype(int),
        "Iy": iy.astype(int),
        "Iz": iz.astype(int),
        "x": np.asarray(x_coords, dtype=float),
        "y": np.asarray(y_coords, dtype=float),
        "z": np.asarray(z_coords, dtype=float),
    }


def map_pore_values_to_xy_grid(
    case_data: dict[str, Any],
    pore_values: np.ndarray,
    *,
    aggregation: str = "mean",
) -> np.ndarray:
    coords = get_pore_coordinates(case_data)
    ix = coords["Ix"]
    iy = coords["Iy"]
    values = np.asarray(pore_values, dtype=float)
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    sums = np.zeros((nx, ny), dtype=float)
    counts = np.zeros((nx, ny), dtype=float)
    for x_idx, y_idx, value in zip(ix, iy, values, strict=False):
        if not np.isfinite(value):
            continue
        sums[x_idx, y_idx] += float(value)
        counts[x_idx, y_idx] += 1.0
    grid = np.full((nx, ny), np.nan, dtype=float)
    valid = counts > 0.0
    if aggregation == "sum":
        grid[valid] = sums[valid]
    else:
        grid[valid] = sums[valid] / counts[valid]
    return grid


def map_pore_values_to_z_profile(
    case_data: dict[str, Any],
    pore_values: np.ndarray,
    *,
    aggregation: str = "mean",
) -> np.ndarray:
    coords = get_pore_coordinates(case_data)
    iz = coords["Iz"]
    values = np.asarray(pore_values, dtype=float)
    nz = int(iz.max()) + 1
    sums = np.zeros(nz, dtype=float)
    counts = np.zeros(nz, dtype=float)
    for z_idx, value in zip(iz, values, strict=False):
        if not np.isfinite(value):
            continue
        sums[z_idx] += float(value)
        counts[z_idx] += 1.0
    profile = np.full(nz, np.nan, dtype=float)
    valid = counts > 0.0
    if aggregation == "sum":
        profile[valid] = sums[valid]
    else:
        profile[valid] = sums[valid] / counts[valid]
    return profile


def visual_data_source_for_case(case_dir: str | Path) -> str:
    normalized = str(Path(case_dir).resolve()).replace("\\", "/").lower()
    if "/outputs/structured_main/sweeps/" in normalized:
        return "sweep_case_outputs"
    return "fallback_existing_case_outputs"


def compute_projected_liquid_map(case_data: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    selected = np.asarray(case_data["selected_pore_occupancy"], dtype=float)
    projected = map_pore_values_to_xy_grid(case_data, selected, aggregation="mean")
    finite = projected[np.isfinite(projected)]
    return projected, {
        "visual_data_source": visual_data_source_for_case(case_data["case_dir"]),
        "field_definition": "projected_liquid_occupancy_xy = selected_pore_count_in_column / available_pore_count_in_column",
        "liquid_projection_definition": "projected_liquid_occupancy_xy = selected_pore_count_in_column / available_pore_count_in_column",
        "liquid_projection_min": None if finite.size == 0 else float(np.nanmin(finite)),
        "liquid_projection_max": None if finite.size == 0 else float(np.nanmax(finite)),
    }


def compute_wettability_pattern_map(case_data: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    coords = get_pore_coordinates(case_data)
    ix = coords["Ix"]
    iy = coords["Iy"]
    nx = int(ix.max()) + 1
    ny = int(iy.max()) + 1
    cfg = case_data["config_snapshot"]
    angle = float(cfg.get("gdl", {}).get("contact_angle_deg", 120.0))
    grid = np.full((nx, ny), angle, dtype=float)
    return grid, {
        "visual_data_source": visual_data_source_for_case(case_data["case_dir"]),
        "field_definition": "uniform_contact_angle_map_from_active_config",
        "wettability_pattern_definition": "uniform_contact_angle_map_from_active_config",
        "contact_angle_deg_min": angle,
        "contact_angle_deg_max": angle,
    }


def compute_in_plane_liquid_saturation(case_data: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    selected = np.asarray(case_data["selected_pore_occupancy"], dtype=float)
    saturation = map_pore_values_to_xy_grid(case_data, selected, aggregation="mean")
    finite = saturation[np.isfinite(saturation)]
    return saturation, {
        "visual_data_source": visual_data_source_for_case(case_data["case_dir"]),
        "field_definition": "in_plane_liquid_saturation_xy = selected_pore_count_in_column / available_pore_count_in_column",
        "in_plane_saturation_definition": "occupancy_fraction_per_xy_column",
        "in_plane_saturation_min": None if finite.size == 0 else float(np.nanmin(finite)),
        "in_plane_saturation_max": None if finite.size == 0 else float(np.nanmax(finite)),
    }


def compute_in_plane_o2_accessibility(case_data: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    saturation, sat_meta = compute_in_plane_liquid_saturation(case_data)
    accessibility = 1.0 - np.asarray(saturation, dtype=float)
    finite = accessibility[np.isfinite(accessibility)]
    return accessibility, {
        "visual_data_source": visual_data_source_for_case(case_data["case_dir"]),
        "field_definition": "o2_accessibility_xy = 1 - in_plane_liquid_saturation_xy",
        "o2_accessibility_definition": "fallback_1_minus_liquid_saturation",
        "o2_accessibility_min": None if finite.size == 0 else float(np.nanmin(finite)),
        "o2_accessibility_max": None if finite.size == 0 else float(np.nanmax(finite)),
        "in_plane_saturation_definition": sat_meta["in_plane_saturation_definition"],
    }


def compute_through_plane_saturation_profile(case_data: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    selected = np.asarray(case_data["selected_pore_occupancy"], dtype=float)
    profile = map_pore_values_to_z_profile(case_data, selected, aggregation="mean")
    finite = profile[np.isfinite(profile)]
    return profile, {
        "visual_data_source": visual_data_source_for_case(case_data["case_dir"]),
        "field_definition": "through_plane_saturation_profile_z = selected_pore_count_in_layer / available_pore_count_in_layer",
        "through_plane_saturation_definition": "occupancy_fraction_per_z_layer",
        "through_plane_saturation_min": None if finite.size == 0 else float(np.nanmin(finite)),
        "through_plane_saturation_max": None if finite.size == 0 else float(np.nanmax(finite)),
    }


def plot_xy_field(
    field: np.ndarray,
    path: str | Path,
    *,
    title: str,
    colorbar_label: str,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    im = ax.imshow(np.asarray(field, dtype=float).T, origin="lower", aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x index")
    ax.set_ylabel("y index")
    fig.colorbar(im, ax=ax, label=colorbar_label)
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_z_profile(
    profile_rows: list[dict[str, Any]],
    path: str | Path,
    *,
    title: str,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    colors = ["#2E86AB", "#D1495B", "#3CAEA3", "#8E6C8A", "#F18F01", "#5B8E7D", "#6C5B7B"]
    for color, row in zip(colors, profile_rows, strict=False):
        profile = np.asarray(row["profile"], dtype=float)
        ax.plot(np.arange(profile.size), profile, marker="o", linewidth=1.6, color=color, label=str(row["label"]))
    ax.set_title(title)
    ax.set_xlabel("z index")
    ax.set_ylabel("Liquid saturation")
    ax.grid(alpha=0.25)
    if profile_rows:
        ax.legend(frameon=True)
    fig.tight_layout()
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path