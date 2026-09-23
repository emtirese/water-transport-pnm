from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "case_id",
    "current_density_a_per_m2",
    "relative_humidity_cathode",
    "mean_saturation",
    "under_rib_saturation",
    "under_channel_saturation",
    "under_rib_to_channel_saturation_ratio",
}

NUMERIC_COLUMNS = [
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



def _ensure_output_parent(path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path


def _save_validation_figure(fig, path: str | Path, **kwargs) -> Path:
    output_path = _ensure_output_parent(path)
    fig.savefig(output_path, **kwargs)
    return output_path
def _safe_filename(label: str) -> str:
    out = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(label).strip())
    return out.strip("_") or "sweep"


def _as_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_sweep_summary(summary_path: str | Path, sweep_label: str) -> pd.DataFrame:
    """Load one sweep-summary table and add a sweep label.

    Parameters
    ----------
    summary_path:
        Path to a `sweep_summary_table.csv` or `sweep_summary_table.json` file
        produced by the existing synthetic_sweep or experimental_csv workflow.
    sweep_label:
        Label used in plots and in the combined summary table, for example
        `theta_110`, `theta_120`, `flat_rib`, or `groove_45deg`.

    Returns
    -------
    pandas.DataFrame
        Loaded table with an additional `sweep_label` column.
    """
    path = _as_path(summary_path)
    if not path.exists():
        raise FileNotFoundError(f"Sweep summary file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path)
    elif suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw)
    else:
        raise ValueError(f"Unsupported sweep summary format {suffix!r}; use .csv or .json")

    if df.empty:
        raise ValueError(f"Sweep summary file is empty: {path}")

    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise KeyError(f"Sweep summary {path} is missing required columns: {missing}")

    df = df.copy()
    df.insert(0, "sweep_label", str(sweep_label))
    df.insert(1, "sweep_summary_path", str(path))
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _write_combined_tables(combined: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    csv_path = output_dir / "combined_sweep_summary.csv"
    json_path = output_dir / "combined_sweep_summary.json"
    combined.to_csv(csv_path, index=False)
    json_path.write_text(combined.to_json(orient="records", indent=2), encoding="utf-8")
    return {"combined_csv": csv_path, "combined_json": json_path}


def _line_plot_by_sweep(
    combined: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    output_dir: Path,
    filename: str,
    title: str,
    x_label: str,
    y_label: str,
) -> Path | None:
    if x_col not in combined.columns or y_col not in combined.columns:
        return None
    data = combined[["sweep_label", x_col, y_col]].dropna()
    if data.empty:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for sweep_label, group in data.groupby("sweep_label", sort=False):
        grouped = group.groupby(x_col, as_index=False)[y_col].mean().sort_values(x_col)
        ax.plot(grouped[x_col], grouped[y_col], marker="o", linewidth=1.8, label=str(sweep_label))
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    path = output_dir / filename
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _scatter_plot_by_sweep(
    combined: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    output_dir: Path,
    filename: str,
    title: str,
    x_label: str,
    y_label: str,
) -> Path | None:
    if x_col not in combined.columns or y_col not in combined.columns:
        return None
    data = combined[["sweep_label", x_col, y_col]].dropna()
    if data.empty:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for sweep_label, group in data.groupby("sweep_label", sort=False):
        ax.scatter(group[x_col], group[y_col], s=34, label=str(sweep_label))
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)
    ax.legend(frameon=True)
    fig.tight_layout()
    path = output_dir / filename
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _same_grid(combined: pd.DataFrame) -> bool:
    required = {"sweep_label", "current_density_a_per_m2", "relative_humidity_cathode"}
    if not required.issubset(combined.columns):
        return False
    reference: set[tuple[float, float]] | None = None
    for _, group in combined.groupby("sweep_label", sort=False):
        pairs = set(
            zip(
                group["current_density_a_per_m2"].astype(float),
                group["relative_humidity_cathode"].astype(float),
                strict=False,
            )
        )
        if reference is None:
            reference = pairs
        elif pairs != reference:
            return False
    return reference is not None and len(reference) > 0


def _pivot_metric(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    pivot = df.pivot_table(
        index="relative_humidity_cathode",
        columns="current_density_a_per_m2",
        values=metric,
        aggfunc="mean",
    )
    return pivot.sort_index().sort_index(axis=1)


def _heatmap(
    pivot: pd.DataFrame,
    *,
    output_dir: Path,
    filename: str,
    title: str,
    colorbar_label: str,
) -> Path | None:
    if pivot.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    im = ax.imshow(pivot.values, origin="lower", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Current density / A m-2")
    ax.set_ylabel("Cathode RH")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([f"{float(value):.0f}" for value in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels([f"{float(value):.2f}" for value in pivot.index])
    fig.colorbar(im, ax=ax, label=colorbar_label)
    fig.tight_layout()
    path = output_dir / filename
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _heatmaps_per_sweep(
    combined: pd.DataFrame,
    *,
    metric: str,
    output_dir: Path,
    prefix: str,
    title_prefix: str,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    if metric not in combined.columns:
        return paths
    for sweep_label, group in combined.groupby("sweep_label", sort=False):
        pivot = _pivot_metric(group, metric)
        safe = _safe_filename(str(sweep_label))
        path = _heatmap(
            pivot,
            output_dir=output_dir,
            filename=f"{prefix}_{safe}.png",
            title=f"{title_prefix}: {sweep_label}",
            colorbar_label=metric,
        )
        if path is not None:
            paths[f"{prefix}_{safe}"] = path
    return paths


def _difference_heatmap(
    combined: pd.DataFrame,
    *,
    metric: str,
    reference_sweep: str,
    comparison_sweep: str,
    output_dir: Path,
) -> Path | None:
    if metric not in combined.columns:
        return None
    ref = combined[combined["sweep_label"] == reference_sweep]
    comp = combined[combined["sweep_label"] == comparison_sweep]
    if ref.empty or comp.empty:
        return None
    ref_pivot = _pivot_metric(ref, metric)
    comp_pivot = _pivot_metric(comp, metric)
    if not ref_pivot.index.equals(comp_pivot.index) or not ref_pivot.columns.equals(comp_pivot.columns):
        return None
    diff = comp_pivot - ref_pivot
    safe_ref = _safe_filename(reference_sweep)
    safe_comp = _safe_filename(comparison_sweep)
    return _heatmap(
        diff,
        output_dir=output_dir,
        filename=f"delta_{metric}_{safe_comp}_minus_{safe_ref}.png",
        title=f"Delta {metric}: {comparison_sweep} - {reference_sweep}",
        colorbar_label=f"Delta {metric}",
    )



def _line_plot_by_rh(
    df: pd.DataFrame,
    *,
    metric: str,
    output_dir: Path,
    filename: str,
    title: str,
    y_label: str,
    label_prefix: str | None = None,
) -> Path | None:
    required = {"current_density_a_per_m2", "relative_humidity_cathode", metric}
    if not required.issubset(df.columns):
        return None
    data = df[["current_density_a_per_m2", "relative_humidity_cathode", metric]].dropna()
    if data.empty or data["current_density_a_per_m2"].nunique() < 2:
        return None

    fig, ax = plt.subplots(figsize=(7.6, 5.0))
    for rh_value, group in data.groupby("relative_humidity_cathode", sort=True):
        grouped = group.groupby("current_density_a_per_m2", as_index=False)[metric].mean()
        grouped = grouped.sort_values("current_density_a_per_m2")
        if len(grouped) < 2:
            continue
        label = f"RH: {float(rh_value):g}"
        if label_prefix:
            label = f"{label_prefix} | {label}"
        ax.plot(
            grouped["current_density_a_per_m2"],
            grouped[metric],
            marker="o",
            linewidth=1.8,
            label=label,
        )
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
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path



def _line_plot_by_sweep_and_rh(
    combined: pd.DataFrame,
    *,
    metric: str,
    output_dir: Path,
    filename: str,
    title: str,
    y_label: str,
) -> Path | None:
    required = {"sweep_label", "current_density_a_per_m2", "relative_humidity_cathode", metric}
    if not required.issubset(combined.columns):
        return None
    data = combined[["sweep_label", "current_density_a_per_m2", "relative_humidity_cathode", metric]].dropna()
    if data.empty or data["current_density_a_per_m2"].nunique() < 2:
        return None

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for (sweep_label, rh_value), group in data.groupby(["sweep_label", "relative_humidity_cathode"], sort=False):
        grouped = group.groupby("current_density_a_per_m2", as_index=False)[metric].mean()
        grouped = grouped.sort_values("current_density_a_per_m2")
        if len(grouped) < 2:
            continue
        ax.plot(
            grouped["current_density_a_per_m2"],
            grouped[metric],
            marker="o",
            linewidth=1.5,
            label=f"{sweep_label} | RH: {float(rh_value):g}",
        )
    if not ax.lines:
        plt.close(fig)
        return None
    ax.set_title(title)
    ax.set_xlabel("Current density / A m$^{-2}$")
    ax.set_ylabel(y_label)
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    path = output_dir / filename
    _save_validation_figure(fig, path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def _fig6b_style_plots_for_sweeps(combined: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    specs = [
        (
            "mean_saturation",
            "Liquid water saturation in GDL",
            "Mean GDL liquid saturation vs current density at different cathode RH",
            "fig6b_saturation_vs_current_density_by_rh",
        ),
        (
            "under_rib_saturation",
            "Under-rib liquid saturation",
            "Under-rib liquid saturation vs current density at different cathode RH",
            "fig6b_under_rib_saturation_vs_current_density_by_rh",
        ),
        (
            "under_channel_saturation",
            "Under-channel liquid saturation",
            "Under-channel liquid saturation vs current density at different cathode RH",
            "fig6b_under_channel_saturation_vs_current_density_by_rh",
        ),
        (
            "under_rib_to_channel_saturation_ratio",
            "Under-rib / under-channel saturation ratio",
            "Under-rib/channel saturation ratio vs current density at different cathode RH",
            "fig6b_under_rib_channel_ratio_vs_current_density_by_rh",
        ),
    ]

    for sweep_label, group in combined.groupby("sweep_label", sort=False):
        safe = _safe_filename(str(sweep_label))
        for metric, y_label, title, prefix in specs:
            path = _line_plot_by_rh(
                group,
                metric=metric,
                output_dir=output_dir,
                filename=f"{prefix}_{safe}.png",
                title=f"{title}: {sweep_label}",
                y_label=y_label,
            )
            if path is not None:
                paths[f"{prefix}_{safe}"] = path

    if combined["sweep_label"].nunique() > 1:
        for metric, y_label, title, prefix in specs:
            path = _line_plot_by_sweep_and_rh(
                combined,
                metric=metric,
                output_dir=output_dir,
                filename=f"{prefix}_all_sweeps.png",
                title=f"{title}: all sweeps",
                y_label=y_label,
            )
            if path is not None:
                paths[f"{prefix}_all_sweeps"] = path
    return paths


def compare_sweeps(
    summary_paths: dict[str, str | Path],
    output_dir: str | Path,
    *,
    reference_sweep: str | None = None,
    comparison_sweep: str | None = None,
) -> dict[str, Any]:
    """Compare multiple completed sweep runs using their summary tables.

    The function does not rerun simulations. It reads `sweep_summary_table.csv`
    or `.json` files generated by completed synthetic_sweep / experimental_csv
    runs, combines them, and creates sweep-to-sweep comparison plots.
    """
    if not summary_paths:
        raise ValueError("summary_paths must contain at least one sweep label -> summary file path")

    out_dir = _as_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = [load_sweep_summary(path, label) for label, path in summary_paths.items()]
    combined = pd.concat(frames, ignore_index=True, sort=False)
    paths: dict[str, Path] = _write_combined_tables(combined, out_dir)

    plot_specs = [
        (
            "current_density_a_per_m2",
            "mean_saturation",
            "mean_saturation_vs_current_density_by_sweep.png",
            "Mean saturation vs current density by sweep",
            "Current density / A m-2",
            "Mean saturation",
        ),
        (
            "current_density_a_per_m2",
            "under_rib_saturation",
            "under_rib_saturation_vs_current_density_by_sweep.png",
            "Under-rib saturation vs current density by sweep",
            "Current density / A m-2",
            "Under-rib saturation",
        ),
        (
            "current_density_a_per_m2",
            "under_channel_saturation",
            "under_channel_saturation_vs_current_density_by_sweep.png",
            "Under-channel saturation vs current density by sweep",
            "Current density / A m-2",
            "Under-channel saturation",
        ),
        (
            "current_density_a_per_m2",
            "under_rib_to_channel_saturation_ratio",
            "under_rib_channel_ratio_vs_current_density_by_sweep.png",
            "Under-rib/channel saturation ratio vs current density by sweep",
            "Current density / A m-2",
            "Under-rib / under-channel saturation ratio",
        ),
        (
            "relative_humidity_cathode",
            "mean_saturation",
            "mean_saturation_vs_cathode_rh_by_sweep.png",
            "Mean saturation vs cathode RH by sweep",
            "Cathode RH",
            "Mean saturation",
        ),
        (
            "relative_humidity_cathode",
            "under_rib_to_channel_saturation_ratio",
            "under_rib_channel_ratio_vs_cathode_rh_by_sweep.png",
            "Under-rib/channel saturation ratio vs cathode RH by sweep",
            "Cathode RH",
            "Under-rib / under-channel saturation ratio",
        ),
    ]
    for x_col, y_col, filename, title, x_label, y_label in plot_specs:
        path = _line_plot_by_sweep(
            combined,
            x_col=x_col,
            y_col=y_col,
            output_dir=out_dir,
            filename=filename,
            title=title,
            x_label=x_label,
            y_label=y_label,
        )
        if path is not None:
            paths[Path(filename).stem] = path

    scatter_specs = [
        (
            "mean_saturation",
            "effective_diffusivity_m2_per_s",
            "effective_diffusivity_vs_saturation_by_sweep.png",
            "Effective diffusivity vs saturation by sweep",
            "Mean saturation",
            "Effective diffusivity / m2 s-1",
        ),
        (
            "mean_saturation",
            "normalized_effective_diffusivity",
            "relative_diffusivity_vs_saturation_by_sweep.png",
            "relative_diffusivity_vs_saturation_by_sweep",
            "Mean saturation",
            "D_eff / D_dry",
        ),
    ]
    for x_col, y_col, filename, title, x_label, y_label in scatter_specs:
        path = _scatter_plot_by_sweep(
            combined,
            x_col=x_col,
            y_col=y_col,
            output_dir=out_dir,
            filename=filename,
            title=title,
            x_label=x_label,
            y_label=y_label,
        )
        if path is not None:
            paths[Path(filename).stem] = path

    paths.update(_fig6b_style_plots_for_sweeps(combined, out_dir))

    notes: list[str] = []
    matching_grid = _same_grid(combined)
    if matching_grid:
        for metric, prefix, title_prefix in [
            ("mean_saturation", "mean_saturation_heatmap", "Mean saturation heatmap"),
            ("under_rib_saturation", "under_rib_saturation_heatmap", "Under-rib saturation heatmap"),
            (
                "normalized_effective_diffusivity",
                "normalized_effective_diffusivity_heatmap",
                "D_eff / D_dry heatmap",
            ),
        ]:
            paths.update(_heatmaps_per_sweep(combined, metric=metric, output_dir=out_dir, prefix=prefix, title_prefix=title_prefix))

        labels = list(summary_paths.keys())
        if reference_sweep is None and labels:
            reference_sweep = labels[0]
        if comparison_sweep is None and len(labels) > 1:
            comparison_sweep = labels[1]
        if reference_sweep is not None and comparison_sweep is not None:
            for metric in [
                "mean_saturation",
                "under_rib_saturation",
                "under_channel_saturation",
                "under_rib_to_channel_saturation_ratio",
                "normalized_effective_diffusivity",
            ]:
                path = _difference_heatmap(
                    combined,
                    metric=metric,
                    reference_sweep=reference_sweep,
                    comparison_sweep=comparison_sweep,
                    output_dir=out_dir,
                )
                if path is not None:
                    paths[f"delta_{metric}_{_safe_filename(comparison_sweep)}_minus_{_safe_filename(reference_sweep)}"] = path
    else:
        notes.append(
            "Difference heatmaps were skipped because the sweeps do not share the same current_density x RH grid."
        )

    manifest = {
        "summary_paths": {label: str(_as_path(path)) for label, path in summary_paths.items()},
        "output_dir": str(out_dir),
        "reference_sweep": reference_sweep,
        "comparison_sweep": comparison_sweep,
        "matching_current_density_rh_grid": matching_grid,
        "combined_rows": int(len(combined)),
        "sweep_labels": list(summary_paths.keys()),
        "files": {name: str(path) for name, path in paths.items()},
        "notes": notes + [
            "Fig. 6b-style plots are diagnostic sweep summaries, not direct reproductions of the paper unless the same physics and boundary conditions are implemented."
        ],
    }
    manifest_path = out_dir / "sweep_comparison_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    paths["manifest"] = manifest_path

    return {
        "combined": combined,
        "paths": paths,
        "manifest": manifest,
    }