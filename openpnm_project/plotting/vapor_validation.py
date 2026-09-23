from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib.image as mpimg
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
def _as_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required JSON file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _require_key(payload: Mapping[str, Any], key: str, path: Path) -> Any:
    if key not in payload:
        raise KeyError(f"Missing required key {key!r} in file: {path}")
    return payload[key]


def load_vapor_validation_case(case_dir: Path, label: str) -> dict[str, Any]:
    """Load vapor and summary quantities from one completed case folder."""
    case_dir = _as_path(case_dir)
    vapor_path = case_dir / "02d_vapor_diffusion_summary.json"
    summary_path = case_dir / "03_case_summary_summary.json"
    bc_path = case_dir / "derived_boundary_conditions.json"

    vapor = _load_json(vapor_path)
    summary = _load_json(summary_path)
    bc = _load_json(bc_path)

    generated_rate = float(_require_key(vapor, "generated_water_rate_mol_per_s", vapor_path))
    vapor_outlet_rate = float(_require_key(vapor, "vapor_outlet_rate_mol_per_s", vapor_path))
    vapor_mass_balance_error = float(_require_key(vapor, "vapor_mass_balance_error_mol_per_s", vapor_path))
    mean_saturation = float(_require_key(summary, "mean_liquid_saturation", summary_path))
    effective_diffusivity = float(_require_key(summary, "effective_diffusivity_m2_per_s", summary_path))
    channel_vapor = float(
        _require_key(bc, "water_vapor_concentration_channel_mol_per_m3", bc_path)
    )
    current_density = float(_require_key(bc, "current_density_a_per_m2", bc_path))
    cathode_rh = float(_require_key(bc, "relative_humidity_cathode", bc_path))
    vapor_mode = str(_require_key(vapor, "mode", vapor_path))

    return {
        "label": str(label),
        "case_dir": str(case_dir),
        "case_name": case_dir.name,
        "generated_water_rate_mol_per_s": generated_rate,
        "channel_vapor_concentration_mol_per_m3": channel_vapor,
        "vapor_outlet_rate_mol_per_s": vapor_outlet_rate,
        "vapor_mass_balance_error_mol_per_s": vapor_mass_balance_error,
        "mean_liquid_saturation": mean_saturation,
        "mean_saturation_percent": mean_saturation * 100.0,
        "effective_diffusivity_m2_per_s": effective_diffusivity,
        "current_density_a_per_m2": current_density,
        "relative_humidity_cathode": cathode_rh,
        "vapor_diffusion_mode": vapor_mode,
        "rh_validation_clipped_path": str(case_dir / "openpnm_vapor_rh_yz_validation_clipped.png"),
        "rh_validation_path": str(case_dir / "openpnm_vapor_rh_yz_validation.png"),
    }


def plot_three_case_vapor_validation_summary(
    cases: list[dict[str, Any]],
    output_dir: Path,
) -> Path:
    """Create grouped bar summary plot."""
    if len(cases) != 3:
        raise ValueError(f"Expected exactly 3 cases for the three-case validation plot, got {len(cases)}")

    source_ref = float(cases[0]["generated_water_rate_mol_per_s"])
    vapor_ref = float(cases[0]["channel_vapor_concentration_mol_per_m3"])
    diffusivity_ref = float(cases[0]["effective_diffusivity_m2_per_s"])
    if source_ref == 0.0 or vapor_ref == 0.0 or diffusivity_ref == 0.0:
        raise ValueError("Case A reference values must be non-zero for normalization")

    labels = [case["label"] for case in cases]
    source_norm = [float(case["generated_water_rate_mol_per_s"]) / source_ref for case in cases]
    channel_vapor_norm = [float(case["channel_vapor_concentration_mol_per_m3"]) / vapor_ref for case in cases]
    saturation_percent = [float(case["mean_saturation_percent"]) for case in cases]
    diffusivity_norm = [float(case["effective_diffusivity_m2_per_s"]) / diffusivity_ref for case in cases]

    x = np.arange(len(cases), dtype=float)
    width = 0.18

    fig, ax = plt.subplots(figsize=(10.0, 5.8))
    ax.bar(x - 1.5 * width, source_norm, width, label="Vapor source rate / Case A", color="#2E86AB")
    ax.bar(x - 0.5 * width, channel_vapor_norm, width, label="Channel vapor concentration / Case A", color="#3CAEA3")
    ax.bar(x + 0.5 * width, saturation_percent, width, label="Mean saturation / %", color="#F6C85F")
    ax.bar(x + 1.5 * width, diffusivity_norm, width, label="Effective diffusivity / Case A", color="#D1495B")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Validation case")
    ax.set_ylabel("Normalized value or saturation / %")
    ax.set_title("Three-case OpenPNM vapor-diffusion validation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True)
    fig.text(
        0.5,
        0.01,
        "Case B and Case C having similar saturation indicates that vapor diffusion is solved, "
        "but liquid formation is not yet condensation-limited.",
        ha="center",
        va="bottom",
        fontsize=9,
    )
    fig.tight_layout(rect=(0.02, 0.05, 0.98, 0.98))
    path = output_dir / "three_case_vapor_validation_summary.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_three_case_vapor_rh_yz_comparison(
    case_dirs: Mapping[str, Path],
    output_dir: Path,
) -> Path | None:
    """Create optional 3-panel RH YZ comparison using saved clipped RH validation figures."""
    images: list[tuple[str, Path]] = []
    missing: list[str] = []
    for label, case_dir in case_dirs.items():
        case_path = _as_path(case_dir)
        image_path = case_path / "openpnm_vapor_rh_yz_validation_clipped.png"
        if not image_path.exists():
            missing.append(f"{label}: missing {image_path.name} in {case_path}")
            continue
        images.append((str(label), image_path))

    if len(images) != 3:
        note_path = output_dir / "three_case_vapor_rh_yz_comparison_skipped.txt"
        note_path.write_text(
            "Skipped RH YZ comparison because the required clipped validation figures were not available:\n"
            + "\n".join(missing),
            encoding="utf-8",
        )
        return None

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    for ax, (label, image_path) in zip(axes, images, strict=False):
        image = mpimg.imread(image_path)
        ax.imshow(image)
        ax.set_title(label, fontsize=12)
        ax.axis("off")
    fig.suptitle("Three-case OpenPNM vapor RH YZ comparison", fontsize=15)
    fig.tight_layout()
    fig.subplots_adjust(top=0.88, wspace=0.03)
    path = output_dir / "three_case_vapor_rh_yz_comparison.png"
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def run_three_case_vapor_validation_comparison(
    case_dirs: Mapping[str, str | Path],
    output_dir: str | Path,
) -> dict[str, Any]:
    """Load three completed cases, write summary CSV/JSON, and save plots."""
    if len(case_dirs) != 3:
        raise ValueError(f"Expected exactly 3 case directories, got {len(case_dirs)}")

    output_dir = _as_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    loaded_cases = [load_vapor_validation_case(_as_path(path), label) for label, path in case_dirs.items()]
    case_a = loaded_cases[0]
    source_ref = float(case_a["generated_water_rate_mol_per_s"])
    vapor_ref = float(case_a["channel_vapor_concentration_mol_per_m3"])
    diffusivity_ref = float(case_a["effective_diffusivity_m2_per_s"])

    rows: list[dict[str, Any]] = []
    for case in loaded_cases:
        rows.append(
            {
                **case,
                "source_rate_norm": float(case["generated_water_rate_mol_per_s"]) / source_ref,
                "channel_vapor_norm": float(case["channel_vapor_concentration_mol_per_m3"]) / vapor_ref,
                "diffusivity_norm": float(case["effective_diffusivity_m2_per_s"]) / diffusivity_ref,
            }
        )

    csv_path = output_dir / "three_case_vapor_validation_summary.csv"
    fieldnames = [
        "label",
        "case_name",
        "case_dir",
        "current_density_a_per_m2",
        "relative_humidity_cathode",
        "vapor_diffusion_mode",
        "generated_water_rate_mol_per_s",
        "channel_vapor_concentration_mol_per_m3",
        "vapor_outlet_rate_mol_per_s",
        "vapor_mass_balance_error_mol_per_s",
        "mean_liquid_saturation",
        "mean_saturation_percent",
        "effective_diffusivity_m2_per_s",
        "source_rate_norm",
        "channel_vapor_norm",
        "diffusivity_norm",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    json_path = output_dir / "three_case_vapor_validation_summary.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    summary_plot_path = plot_three_case_vapor_validation_summary(rows, output_dir)
    rh_comparison_path = plot_three_case_vapor_rh_yz_comparison(
        {label: _as_path(path) for label, path in case_dirs.items()},
        output_dir,
    )

    manifest = {
        "case_dirs": {label: str(_as_path(path)) for label, path in case_dirs.items()},
        "output_dir": str(output_dir),
        "files": {
            "summary_csv": str(csv_path),
            "summary_json": str(json_path),
            "summary_plot": str(summary_plot_path),
            "rh_yz_comparison": None if rh_comparison_path is None else str(rh_comparison_path),
        },
        "note": (
            "Case B and Case C having similar saturation indicates that vapor diffusion is solved, "
            "but liquid formation is not yet condensation-limited."
        ),
        "rh_comparison_generation": (
            "Used the saved clipped RH validation figures from the completed case folders."
            if rh_comparison_path is not None
            else "Skipped because one or more clipped RH validation figures were missing."
        ),
    }
    manifest_path = output_dir / "three_case_vapor_validation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "cases": rows,
        "paths": {
            "summary_csv": csv_path,
            "summary_json": json_path,
            "summary_plot": summary_plot_path,
            "rh_yz_comparison": rh_comparison_path,
            "manifest": manifest_path,
        },
        "manifest": manifest,
    }