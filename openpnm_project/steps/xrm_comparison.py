from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def compute_simulation_liquid_metrics(bundle: dict[str, Any]) -> dict[str, Any]:
    diffusion_bundle = bundle["diffusion_bundle"]
    meta = diffusion_bundle["meta"]
    geom = meta["geometry"]
    phase_state = dict(diffusion_bundle.get("phase_state", {}))
    pore_occ = np.asarray(
        phase_state.get("pore_liquid_saturation", diffusion_bundle["pore_occupancy"]), dtype=float
    )
    y = np.asarray(meta["y_user"], dtype=float)
    z = np.asarray(meta["z_user"], dtype=float)
    iz = np.asarray(meta["Iz"], dtype=int)

    channel_mask = y < float(geom["channel_width_m"])
    rib_mask = ~channel_mask
    under_channel = float(np.mean(pore_occ[channel_mask])) if np.any(channel_mask) else None
    under_rib = float(np.mean(pore_occ[rib_mask])) if np.any(rib_mask) else None
    if under_rib is None or under_channel is None:
        ratio = None
    else:
        ratio = float(under_rib / max(under_channel, 1e-12))

    z_centers_um: list[float] = []
    z_profile: list[float] = []
    for layer in range(int(meta["Nz"])):
        mask = iz == layer
        if np.any(mask):
            z_centers_um.append(float(np.mean(z[mask]) * 1e6))
            z_profile.append(float(np.mean(pore_occ[mask])))

    yz_map = np.full((int(meta["Ny"]), int(meta["Nz"])), np.nan, dtype=float)
    iy = np.asarray(meta["Iy"], dtype=int)
    mid_x = int(meta["Nx"]) // 2
    ix = np.asarray(meta["Ix"], dtype=int)
    mask_yz = ix == mid_x
    yz_map[iy[mask_yz], iz[mask_yz]] = pore_occ[mask_yz]

    dry_reference = None
    liquid_bundle = bundle["liquid_bundle"]
    if isinstance(liquid_bundle.get("dry_diffusion_bundle"), dict):
        raw_dry = liquid_bundle["dry_diffusion_bundle"].get("effective_diffusivity_m2_per_s")
        if raw_dry not in (None, 0.0):
            dry_reference = float(raw_dry)
    raw_effective_diffusivity = diffusion_bundle.get("effective_diffusivity_m2_per_s")
    effective_diffusivity = None if raw_effective_diffusivity is None else float(raw_effective_diffusivity)
    normalized_effective_diffusivity = (
        float(effective_diffusivity / dry_reference)
        if effective_diffusivity is not None and dry_reference not in (None, 0.0)
        else None
    )

    condensation_candidate_fraction = None
    if isinstance(liquid_bundle.get("condensation_detection"), dict):
        value = liquid_bundle["condensation_detection"].get("condensation_fraction_mean")
        condensation_candidate_fraction = None if value is None else float(value)
    op_gen = diffusion_bundle.get("operating_point_generation")
    mean_liquid_saturation = (
        float(op_gen["mean_liquid_saturation"])
        if isinstance(op_gen, dict) and op_gen.get("mean_liquid_saturation") is not None
        else float(np.mean(pore_occ))
    )

    return {
        "mean_liquid_saturation": mean_liquid_saturation,
        "under_rib_liquid_saturation": under_rib,
        "under_channel_liquid_saturation": under_channel,
        "under_rib_to_under_channel_saturation_ratio": ratio,
        "through_plane_saturation_profile": {
            "z_coordinates_um": z_centers_um,
            "saturation": z_profile,
        },
        "in_plane_yz_saturation_map": yz_map.tolist(),
        "effective_diffusivity_m2_per_s": effective_diffusivity,
        "normalized_effective_diffusivity": normalized_effective_diffusivity,
        "condensation_candidate_fraction": condensation_candidate_fraction,
    }


def load_xrm_data(config: dict[str, Any]) -> dict[str, Any]:
    xrm_cfg = dict(config.get("xrm_comparison", {}))
    enabled = bool(xrm_cfg.get("enabled", False))
    input_type = str(xrm_cfg.get("input_type", "none")).strip().lower()
    input_path_raw = xrm_cfg.get("input_path")

    if not enabled:
        return {
            "enabled": False,
            "skipped": True,
            "input_type": input_type,
            "description": "XRM comparison disabled by configuration.",
        }

    if input_type not in {"none", "npy", "csv_profile"}:
        raise ValueError(f"Unsupported XRM input_type {input_type!r}; supported types are 'none', 'npy', 'csv_profile'")
    if input_type == "none":
        return {
            "enabled": True,
            "skipped": True,
            "input_type": input_type,
            "description": "XRM comparison enabled, but input_type is 'none'.",
        }

    if input_path_raw in (None, ""):
        raise ValueError("XRM comparison is enabled, but xrm_comparison.input_path is missing")

    project_root = Path(config.get("_project_root", Path.cwd()))
    input_path = Path(str(input_path_raw))
    if not input_path.is_absolute():
        input_path = (project_root / input_path).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"XRM comparison input file not found: {input_path}")

    if input_type == "npy":
        if input_path.suffix.lower() != ".npy":
            raise ValueError(f"XRM input_type 'npy' requires a .npy file, got {input_path.name!r}")
        array = np.asarray(np.load(input_path), dtype=float)
        return {
            "enabled": True,
            "skipped": False,
            "input_type": input_type,
            "input_path": str(input_path),
            "array": array,
            "description": "Loaded segmented liquid-water array from NumPy .npy input.",
        }

    if input_type == "csv_profile":
        if input_path.suffix.lower() != ".csv":
            raise ValueError(f"XRM input_type 'csv_profile' requires a .csv file, got {input_path.name!r}")
        z_values_um: list[float] = []
        saturation_values: list[float] = []
        with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = [name or "" for name in (reader.fieldnames or [])]
            z_key = "z_um" if "z_um" in fieldnames else fieldnames[0] if fieldnames else None
            sat_key = (
                "saturation"
                if "saturation" in fieldnames
                else fieldnames[1] if len(fieldnames) > 1 else None
            )
            if z_key is None or sat_key is None:
                raise ValueError(
                    "XRM csv_profile input requires at least two columns. Recommended columns are 'z_um' and 'saturation'."
                )
            for row_index, row in enumerate(reader, start=1):
                if row.get(z_key) in (None, "") or row.get(sat_key) in (None, ""):
                    raise ValueError(f"XRM csv_profile input is missing values in row {row_index}")
                z_values_um.append(float(row[z_key]))
                saturation_values.append(float(row[sat_key]))
        return {
            "enabled": True,
            "skipped": False,
            "input_type": input_type,
            "input_path": str(input_path),
            "through_plane_saturation_profile": {
                "z_coordinates_um": z_values_um,
                "saturation": saturation_values,
            },
            "description": "Loaded XRM through-plane saturation profile from CSV input.",
        }

    raise ValueError(f"Unsupported XRM input_type {input_type!r}")


def compare_simulation_to_xrm(
    simulation_metrics: dict[str, Any],
    xrm_data: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    if not xrm_data or bool(xrm_data.get("skipped", False)):
        return {
            "enabled": bool(config.get("xrm_comparison", {}).get("enabled", False)),
            "skipped": True,
            "input_type": xrm_data.get("input_type", "none") if isinstance(xrm_data, dict) else "none",
            "description": "XRM comparison skipped because no XRM data was loaded.",
            "notes": ["No XRM metrics were compared."],
        }

    notes: list[str] = []
    xrm_metrics: dict[str, Any] = {}
    input_type = str(xrm_data.get("input_type", "none"))
    liquid_threshold = config.get("xrm_comparison", {}).get("liquid_threshold")
    threshold = 0.5 if liquid_threshold in (None, "") else float(liquid_threshold)
    sim_profile = simulation_metrics["through_plane_saturation_profile"]
    sim_under_rib = simulation_metrics["under_rib_liquid_saturation"]
    sim_under_channel = simulation_metrics["under_channel_liquid_saturation"]
    sim_global = simulation_metrics["mean_liquid_saturation"]

    if input_type == "npy":
        array = np.asarray(xrm_data["array"], dtype=float)
        segmented = array > threshold
        xrm_metrics["global_liquid_volume_fraction"] = float(np.mean(segmented))
        if array.ndim >= 3:
            z_profile = np.mean(segmented, axis=tuple(range(array.ndim - 1)))
            z_coords_um = list(np.arange(z_profile.shape[0], dtype=float))
            xrm_metrics["through_plane_saturation_profile"] = {
                "z_coordinates_um": z_coords_um,
                "saturation": [float(value) for value in z_profile],
            }
            y_axis = 1 if array.ndim == 3 else max(array.ndim - 2, 0)
            y_split = max(int(array.shape[y_axis] * float(config["geometry"]["channel_width_m"]) / max(
                float(config["geometry"]["channel_width_m"]) + float(config["geometry"]["rib_width_m"]),
                1e-12,
            )), 1)
            if array.ndim == 3:
                under_channel = segmented[:, :y_split, :]
                under_rib = segmented[:, y_split:, :]
                if under_channel.size:
                    xrm_metrics["under_channel_liquid_saturation"] = float(np.mean(under_channel))
                if under_rib.size:
                    xrm_metrics["under_rib_liquid_saturation"] = float(np.mean(under_rib))
        else:
            notes.append("NPY XRM input is not 3D, so only global saturation was compared.")

    elif input_type == "csv_profile":
        xrm_metrics["through_plane_saturation_profile"] = dict(xrm_data["through_plane_saturation_profile"])
        notes.append("CSV profile input does not contain global or under-rib/channel saturation metrics.")

    comparison: dict[str, Any] = {
        "enabled": True,
        "skipped": False,
        "input_type": input_type,
        "simulation_metrics": simulation_metrics,
        "xrm_metrics": xrm_metrics,
        "notes": notes,
    }

    if "global_liquid_volume_fraction" in xrm_metrics:
        comparison["global_saturation_difference"] = float(sim_global - xrm_metrics["global_liquid_volume_fraction"])
    else:
        notes.append("Global saturation difference not available from the selected XRM input.")

    xrm_profile = xrm_metrics.get("through_plane_saturation_profile")
    if xrm_profile:
        sim_sat = np.asarray(sim_profile["saturation"], dtype=float)
        xrm_sat = np.asarray(xrm_profile["saturation"], dtype=float)
        if sim_sat.size and xrm_sat.size:
            if sim_sat.size != xrm_sat.size:
                x_old = np.linspace(0.0, 1.0, xrm_sat.size)
                x_new = np.linspace(0.0, 1.0, sim_sat.size)
                xrm_sat_resampled = np.interp(x_new, x_old, xrm_sat)
            else:
                xrm_sat_resampled = xrm_sat
            comparison["through_plane_profile_rmse"] = float(np.sqrt(np.mean((sim_sat - xrm_sat_resampled) ** 2)))
        else:
            notes.append("Through-plane profile RMSE could not be computed because one profile is empty.")
    else:
        notes.append("No XRM through-plane profile available for RMSE comparison.")

    xrm_under_rib = xrm_metrics.get("under_rib_liquid_saturation")
    xrm_under_channel = xrm_metrics.get("under_channel_liquid_saturation")
    if xrm_under_rib is not None and xrm_under_channel is not None:
        comparison["under_rib_saturation_difference"] = float(sim_under_rib - xrm_under_rib) if sim_under_rib is not None else None
        comparison["under_channel_saturation_difference"] = (
            float(sim_under_channel - xrm_under_channel) if sim_under_channel is not None else None
        )
    else:
        notes.append("Under-rib vs under-channel comparison is not available for the selected XRM input.")

    return comparison


def write_xrm_outputs(
    output_dir: Path,
    comparison_summary: dict[str, Any],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "xrm_comparison_summary.json"
    summary_path.write_text(json.dumps(comparison_summary, indent=2), encoding="utf-8")
    outputs: dict[str, Path] = {"summary": summary_path}

    if bool(comparison_summary.get("skipped", False)):
        return outputs

    metrics_path = output_dir / "xrm_comparison_metrics.csv"
    rows = [
        ("global_saturation_difference", comparison_summary.get("global_saturation_difference")),
        ("through_plane_profile_rmse", comparison_summary.get("through_plane_profile_rmse")),
        ("under_rib_saturation_difference", comparison_summary.get("under_rib_saturation_difference")),
        ("under_channel_saturation_difference", comparison_summary.get("under_channel_saturation_difference")),
    ]
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        for key, value in rows:
            writer.writerow([key, value])
    outputs["metrics_csv"] = metrics_path

    sim_profile = comparison_summary.get("simulation_metrics", {}).get("through_plane_saturation_profile")
    xrm_profile = comparison_summary.get("xrm_metrics", {}).get("through_plane_saturation_profile")
    if sim_profile and xrm_profile:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        ax.plot(
            sim_profile["saturation"],
            sim_profile["z_coordinates_um"],
            color="#1B6CA8",
            linewidth=2.2,
            marker="o",
            markersize=4,
            label="Simulation",
        )
        ax.plot(
            xrm_profile["saturation"],
            xrm_profile["z_coordinates_um"],
            color="#D55E00",
            linewidth=2.0,
            marker="s",
            markersize=4,
            label="XRM",
        )
        ax.set_xlabel("Liquid saturation")
        ax.set_ylabel("z / um")
        ax.set_title("Simulation vs XRM through-plane saturation profile")
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        plot_path = output_dir / "xrm_through_plane_profile_comparison.png"
        fig.savefig(plot_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        outputs["profile_plot"] = plot_path

    return outputs
