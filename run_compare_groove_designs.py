from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt


DEFAULT_METRICS = [
    "breakthrough_pressure_pa",
    "breakthrough_sequence",
    "connected_path_length_m",
    "liquid_flow_rate_m3_per_s",
    "drainage_time_s",
    "relative_drainage_time_to_no_groove",
    "S_total_GDL",
    "S_under_rib",
    "S_under_groove",
    "S_under_channel",
]


def _project_root() -> Path:
    return Path(__file__).resolve().parent


def _safe_slug(text: str) -> str:
    cleaned = "".join(ch.lower() if ch.isalnum() else "_" for ch in str(text))
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned.strip("_")


def build_comparison_output_name(
    design_specs: list[dict[str, Any]],
    summary_file: str,
    phi_values: list[float] | None,
) -> str:
    design_tokens = []
    for spec in design_specs:
        pattern_mode = _safe_slug(str(spec.get("pattern_mode", "")))
        mirror_mode = _safe_slug(str(spec.get("mirror_mode", "")))
        label = _safe_slug(str(spec.get("label", "")))
        design_tokens.append(f"{pattern_mode}_{mirror_mode}_{label}".strip("_"))

    summary_token = _safe_slug(Path(summary_file).stem)
    phi_token = "all_phi" if not phi_values else "phi_" + "_".join(
        str(value).replace(".", "p").replace("-", "m") for value in phi_values
    )
    long_name = "__vs__".join(design_tokens) + f"__{summary_token}__{phi_token}"
    digest = hashlib.sha1(long_name.encode("utf-8")).hexdigest()[:10]

    compact_design = f"{len(design_specs)}designs"
    return f"{compact_design}__{summary_token}__{phi_token}__{digest}"


def _default_csv_path(base_dir: Path, pattern_mode: str, mirror_mode: str, filename: str) -> Path:
    return base_dir / pattern_mode / mirror_mode / filename


def _parse_float(value: Any) -> float:
    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return float("nan")
    if text.lower() == "inf":
        return float("inf")
    if text.lower() == "-inf":
        return float("-inf")
    return float(text)


def _load_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _is_blocked_summary_row(row: dict[str, Any]) -> bool:
    q = _parse_float(row.get("liquid_flow_rate_m3_per_s", "nan"))
    return (not math.isfinite(q)) or q <= 0.0


def _select_reference_row(summary_rows: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    valid_rows = [row for row in summary_rows if not _is_blocked_summary_row(row)]
    if not valid_rows:
        raise ValueError("No valid connected-flow cases are available for drainage-capability normalization.")

    ninety_rows = [
        row for row in valid_rows
        if math.isfinite(_parse_float(row.get("beta_deg", "nan")))
        and math.isclose(_parse_float(row.get("beta_deg", "nan")), 90.0, rel_tol=0.0, abs_tol=1e-9)
        and str(row.get("has_grooves", "")).strip().lower() == "true"
    ]
    if ninety_rows:
        reference_row = max(ninety_rows, key=lambda item: _parse_float(item.get("liquid_flow_rate_m3_per_s", "nan")))
        return reference_row, "90 deg groove case"

    non_baseline_valid_rows = [
        row for row in valid_rows
        if str(row.get("has_grooves", "")).strip().lower() == "true"
    ]
    pool = non_baseline_valid_rows if non_baseline_valid_rows else valid_rows
    reference_row = max(pool, key=lambda item: _parse_float(item.get("liquid_flow_rate_m3_per_s", "nan")))
    return reference_row, "highest valid connected-flow case"


def build_relative_drainage_capability_rows(summary_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not summary_rows:
        raise ValueError("Summary rows are empty.")

    grooved_rows = [
        row for row in summary_rows
        if str(row.get("has_grooves", "")).strip().lower() == "true"
    ]
    if not grooved_rows:
        raise ValueError("No grooved cases are available in the selected summary rows.")

    reference_row, reference_reason = _select_reference_row(grooved_rows)
    q_ref = _parse_float(reference_row["liquid_flow_rate_m3_per_s"])
    if not math.isfinite(q_ref) or q_ref <= 0.0:
        raise ValueError("Reference liquid flow rate must be finite and positive.")

    plot_rows: list[dict[str, Any]] = []
    for row in grooved_rows:
        q_case = _parse_float(row.get("liquid_flow_rate_m3_per_s", "nan"))
        blocked = _is_blocked_summary_row(row)
        d_rel = 0.0 if blocked else (q_case / q_ref)
        plot_rows.append(
            {
                "case_name": str(row.get("case_name", "")),
                "groove_angle_deg": _parse_float(row.get("beta_deg", "nan")),
                "target_groove_area_fraction": _parse_float(row.get("target_groove_area_fraction", "nan")),
                "liquid_flow_rate_m3_per_s": q_case,
                "Q_rel": d_rel,
                "blocked": bool(blocked),
            }
        )

    metadata = {
        "reference_case_name": str(reference_row.get("case_name", "")),
        "reference_flow_rate_m3_per_s": q_ref,
        "reference_selection_reason": reference_reason,
        "note": "Relative drainage capability is computed as Q/Q_ref using the steady hydraulic flow-rate proxy through the breakthrough-connected invaded path.",
    }
    return plot_rows, metadata


def _phi_group_value(row: dict[str, Any]) -> float:
    target_phi = _parse_float(row.get("target_groove_area_fraction", "nan"))
    if math.isfinite(target_phi):
        return target_phi
    actual_phi = _parse_float(row.get("actual_groove_area_fraction", "nan"))
    if math.isfinite(actual_phi):
        return round(actual_phi, 4)
    return float("nan")


def _filter_rows_by_phi(
    rows: list[dict[str, Any]],
    phi_values: list[float] | None,
    *,
    tolerance: float,
) -> list[dict[str, Any]]:
    if not phi_values:
        return rows
    filtered: list[dict[str, Any]] = []
    for row in rows:
        row_phi = _phi_group_value(row)
        if any(math.isfinite(row_phi) and math.isclose(row_phi, float(phi), rel_tol=0.0, abs_tol=tolerance) for phi in phi_values):
            filtered.append(row)
    return filtered


def filter_summary_rows_by_phi(
    rows: list[dict[str, Any]],
    phi_values: list[float] | None,
    *,
    tolerance: float,
) -> list[dict[str, Any]]:
    if not phi_values:
        return rows
    baseline_rows, design_rows = _split_rows(rows)
    filtered_design_rows = _filter_rows_by_phi(design_rows, phi_values, tolerance=tolerance)
    return baseline_rows + filtered_design_rows


def collect_available_design_rows(
    *,
    base_dir: Path,
    design_specs: list[dict[str, Any]],
    summary_file: str,
    phi_values: list[float] | None,
    phi_tolerance: float,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Path], list[str]]:
    available_specs: list[dict[str, Any]] = []
    loaded_rows: dict[str, list[dict[str, Any]]] = {}
    source_csvs: dict[str, Path] = {}
    warnings: list[str] = []

    for spec in design_specs:
        label = str(spec.get("label", f"{spec.get('pattern_mode', '')} {spec.get('mirror_mode', '')}")).strip()
        csv_path = _default_csv_path(
            base_dir,
            str(spec["pattern_mode"]),
            str(spec["mirror_mode"]),
            summary_file,
        )
        if not csv_path.exists():
            warnings.append(f"Skipping {label}: missing summary file {csv_path}")
            continue
        source_csvs[label] = csv_path
        loaded = filter_summary_rows_by_phi(
            _load_csv_rows(csv_path),
            phi_values,
            tolerance=float(phi_tolerance),
        )
        if not loaded:
            warnings.append(f"Skipping {label}: no rows remain after phi filtering")
            continue
        available_specs.append(spec)
        loaded_rows[label] = loaded

    return available_specs, loaded_rows, source_csvs, warnings


def plot_relative_drainage_capability_vs_angle(summary_rows: list[dict[str, Any]], output_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    grooved_rows = [
        row for row in summary_rows
        if str(row.get("has_grooves", "")).strip().lower() == "true"
    ]
    if not grooved_rows:
        raise ValueError("No grooved cases are available in the selected summary rows.")

    phi_groups: dict[float, list[dict[str, Any]]] = {}
    for row in grooved_rows:
        phi = _phi_group_value(row)
        phi_groups.setdefault(phi, []).append(row)

    plot_rows: list[dict[str, Any]] = []
    for phi in sorted(phi_groups, key=lambda value: (not math.isfinite(value), value)):
        group_rows = phi_groups[phi]
        for row in group_rows:
            q_case = _parse_float(row.get("liquid_flow_rate_m3_per_s", "nan"))
            blocked = _is_blocked_summary_row(row)
            plot_rows.append(
                {
                    "case_name": str(row.get("case_name", "")),
                    "groove_angle_deg": _parse_float(row.get("beta_deg", "nan")),
                    "target_groove_area_fraction": _parse_float(row.get("target_groove_area_fraction", "nan")),
                    "liquid_flow_rate_m3_per_s": q_case,
                    "blocked": bool(blocked),
                    "phi_group": phi,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "relative_drainage_capability_vs_angle.csv"
    png_path = output_dir / "relative_drainage_capability_vs_angle.png"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_name",
                "groove_angle_deg",
                "target_groove_area_fraction",
                "liquid_flow_rate_m3_per_s",
                "blocked",
                "phi_group",
            ],
        )
        writer.writeheader()
        writer.writerows(plot_rows)

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    blocked_label_added = False
    for phi in sorted(phi_groups, key=lambda value: (not math.isfinite(value), value)):
        phi_rows = sorted(
            [row for row in plot_rows if (math.isnan(phi) and math.isnan(row["phi_group"])) or row["phi_group"] == phi],
            key=lambda item: item["groove_angle_deg"],
        )
        line_x = [row["groove_angle_deg"] for row in phi_rows if not row["blocked"] and math.isfinite(row["groove_angle_deg"])]
        line_y = [row["liquid_flow_rate_m3_per_s"] for row in phi_rows if not row["blocked"] and math.isfinite(row["groove_angle_deg"])]
        phi_label = f"phi_g = {phi:.2f}" if math.isfinite(phi) else "phi_g = n/a"
        if line_x:
            ax.plot(line_x, line_y, "o-", linewidth=1.8, markersize=5, label=phi_label)
        for row in phi_rows:
            x = row["groove_angle_deg"]
            y = row["liquid_flow_rate_m3_per_s"]
            if row["blocked"]:
                ax.scatter(x if math.isfinite(x) else 0.0, 0.0, marker="x", s=64, color="#B03A2E", label="blocked" if not blocked_label_added else None)
                blocked_label_added = True
                ax.annotate(row["case_name"], (x if math.isfinite(x) else 0.0, 0.0), textcoords="offset points", xytext=(6, 6), fontsize=8)

    ax.set_title("Liquid flow rate vs groove angle")
    ax.set_xlabel("Groove angle [deg]")
    ax.set_ylabel("Liquid flow rate [m3/s]")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.35)
    ax.text(
        0.01,
        0.01,
        "Liquid flow rate is the steady hydraulic flow-rate proxy through the breakthrough-connected invaded pathway.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color="#444444",
        wrap=True,
    )
    if blocked_label_added or phi_groups:
        ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    metadata = {
        "note": "Liquid flow rate is the steady hydraulic flow-rate proxy through the breakthrough-connected invaded path.",
    }
    return png_path, csv_path, metadata


def plot_multi_design_relative_drainage_capability_vs_angle(
    *,
    base_dir: Path,
    design_specs: list[dict[str, Any]],
    summary_file: str,
    output_dir: Path,
    phi_values: list[float] | None = None,
    phi_tolerance: float = 0.02,
) -> tuple[Path, Path, Path, dict[str, Any]]:
    if not design_specs:
        raise ValueError("design_specs must not be empty.")

    combined_rows: list[dict[str, Any]] = []
    sources: list[dict[str, str]] = []
    warnings: list[str] = []

    for spec in design_specs:
        pattern_mode = str(spec["pattern_mode"])
        mirror_mode = str(spec["mirror_mode"])
        label = str(spec.get("label", f"{pattern_mode} {mirror_mode}"))
        source_csv = _default_csv_path(base_dir, pattern_mode, mirror_mode, summary_file)
        if not source_csv.exists():
            warnings.append(f"Skipping {label}: missing summary file {source_csv}")
            continue

        raw_rows = _load_csv_rows(source_csv)
        grooved_rows = [
            row for row in raw_rows
            if str(row.get("has_grooves", "")).strip().lower() == "true"
        ]
        grooved_rows = _filter_rows_by_phi(grooved_rows, phi_values, tolerance=phi_tolerance)
        if not grooved_rows:
            warnings.append(f"Skipping {label}: no grooved rows remain after phi filtering")
            continue

        phi_groups: dict[float, list[dict[str, Any]]] = {}
        for row in grooved_rows:
            phi = _phi_group_value(row)
            phi_groups.setdefault(phi, []).append(row)

        sources.append(
            {
                "label": label,
                "pattern_mode": pattern_mode,
                "mirror_mode": mirror_mode,
                "source_csv": str(source_csv),
            }
        )

        for phi in sorted(phi_groups, key=lambda value: (not math.isfinite(value), value)):
            group_rows = phi_groups[phi]
            for row in group_rows:
                q_case = _parse_float(row.get("liquid_flow_rate_m3_per_s", "nan"))
                blocked = _is_blocked_summary_row(row)
                combined_rows.append(
                    {
                        "design_label": label,
                        "pattern_mode": pattern_mode,
                        "mirror_mode": mirror_mode,
                        "case_name": str(row.get("case_name", "")),
                        "groove_angle_deg": _parse_float(row.get("beta_deg", "nan")),
                        "target_groove_area_fraction": _parse_float(row.get("target_groove_area_fraction", "nan")),
                        "liquid_flow_rate_m3_per_s": q_case,
                        "blocked": bool(blocked),
                        "phi_group": phi,
                    }
                )

    if not combined_rows:
        raise ValueError("No comparison rows remain after applying the selected design and phi filters.")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "relative_drainage_capability_vs_angle.csv"
    json_path = output_dir / "relative_drainage_capability_vs_angle.json"
    png_path = output_dir / "relative_drainage_capability_vs_angle.png"

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(combined_rows[0].keys()))
        writer.writeheader()
        writer.writerows(combined_rows)

    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    blocked_label_added = False
    design_phi_keys = sorted(
        {(row["design_label"], row["phi_group"]) for row in combined_rows},
        key=lambda item: (item[0], not math.isfinite(item[1]), item[1]),
    )
    for design_label, phi in design_phi_keys:
        subset = sorted(
            [
                row for row in combined_rows
                if row["design_label"] == design_label and (
                    (math.isnan(phi) and math.isnan(row["phi_group"])) or row["phi_group"] == phi
                )
            ],
            key=lambda item: item["groove_angle_deg"],
        )
        line_x = [row["groove_angle_deg"] for row in subset if not row["blocked"] and math.isfinite(row["groove_angle_deg"])]
        line_y = [row["liquid_flow_rate_m3_per_s"] for row in subset if not row["blocked"] and math.isfinite(row["groove_angle_deg"])]
        phi_label = f"{phi:.2f}" if math.isfinite(phi) else "n/a"
        legend_label = f"{design_label}, phi_g={phi_label}"
        if line_x:
            ax.plot(line_x, line_y, "o-", linewidth=1.8, markersize=5, label=legend_label)
        for row in subset:
            if row["blocked"]:
                x = row["groove_angle_deg"]
                ax.scatter(x if math.isfinite(x) else 0.0, 0.0, marker="x", s=64, color="#B03A2E", label="blocked" if not blocked_label_added else None)
                blocked_label_added = True

    ax.set_title("Liquid flow rate vs groove angle")
    ax.set_xlabel("Groove angle [deg]")
    ax.set_ylabel("Liquid flow rate [m3/s]")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=True, fontsize=8)
    ax.text(
        0.01,
        0.01,
        "Relative drainage capability is computed from the steady hydraulic flow rate through the breakthrough-connected invaded pathway.",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8,
        color="#444444",
        wrap=True,
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=180)
    plt.close(fig)

    metadata = {
        "design_specs": design_specs,
        "sources": sources,
        "warnings": warnings,
        "phi_values": phi_values or "all",
        "phi_tolerance": float(phi_tolerance),
        "note": "Liquid flow rate is the steady hydraulic flow-rate proxy through the breakthrough-connected invaded path.",
    }
    json_path.write_text(json.dumps(metadata | {"rows": combined_rows}, indent=2), encoding="utf-8")
    return png_path, csv_path, json_path, metadata


def _split_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline_rows: list[dict[str, Any]] = []
    design_rows: list[dict[str, Any]] = []
    for row in rows:
        has_grooves = str(row.get("has_grooves", "")).strip().lower() == "true"
        if not has_grooves:
            baseline_rows.append(row)
        else:
            design_rows.append(row)
    return baseline_rows, design_rows


def _row_match_score(left: dict[str, Any], right: dict[str, Any]) -> tuple[float, float]:
    beta_gap = abs(_parse_float(left["beta_deg"]) - _parse_float(right["beta_deg"]))
    phi_gap = abs(
        _parse_float(left["actual_groove_area_fraction"])
        - _parse_float(right["actual_groove_area_fraction"])
    )
    return beta_gap, phi_gap


def _build_comparison_row(
    left: dict[str, Any],
    right: dict[str, Any],
    *,
    left_label: str,
    right_label: str,
    metrics: list[str],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "match_type": "baseline" if str(left.get("has_grooves", "")).strip().lower() != "true" else "grooved",
        "beta_deg": _parse_float(left["beta_deg"]),
        "case_name_left": left.get("case_name", ""),
        "case_name_right": right.get("case_name", ""),
        "target_groove_area_fraction_left": _parse_float(left.get("target_groove_area_fraction", "nan")),
        "target_groove_area_fraction_right": _parse_float(right.get("target_groove_area_fraction", "nan")),
        "actual_groove_area_fraction_left": _parse_float(left.get("actual_groove_area_fraction", "nan")),
        "actual_groove_area_fraction_right": _parse_float(right.get("actual_groove_area_fraction", "nan")),
    }
    row["delta_actual_groove_area_fraction"] = (
        row["actual_groove_area_fraction_right"] - row["actual_groove_area_fraction_left"]
    )
    row["left_pattern_mode"] = left_label
    row["right_pattern_mode"] = right_label
    for metric in metrics:
        left_value = _parse_float(left.get(metric, "nan"))
        right_value = _parse_float(right.get(metric, "nan"))
        row[f"{metric}_left"] = left_value
        row[f"{metric}_right"] = right_value
        row[f"delta_{metric}"] = right_value - left_value if math.isfinite(left_value) and math.isfinite(right_value) else float("nan")
    return row


def build_side_by_side_rows(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    *,
    left_label: str,
    right_label: str,
    density_tolerance: float,
    metrics: list[str],
) -> list[dict[str, Any]]:
    left_baseline, left_design = _split_rows(left_rows)
    right_baseline, right_design = _split_rows(right_rows)

    output_rows: list[dict[str, Any]] = []

    if left_baseline and right_baseline:
        output_rows.append(
            _build_comparison_row(
                left_baseline[0],
                right_baseline[0],
                left_label=left_label,
                right_label=right_label,
                metrics=metrics,
            )
        )

    unused_right = set(range(len(right_design)))
    for left_row in sorted(left_design, key=lambda r: (_parse_float(r["beta_deg"]), _parse_float(r["actual_groove_area_fraction"]))):
        candidates: list[tuple[tuple[float, float], int]] = []
        for idx in sorted(unused_right):
            score = _row_match_score(left_row, right_design[idx])
            if score[0] <= 1e-9 and score[1] <= density_tolerance:
                candidates.append((score, idx))
        if not candidates:
            continue
        _, best_idx = min(candidates, key=lambda item: item[0])
        right_row = right_design[best_idx]
        unused_right.remove(best_idx)
        output_rows.append(
            _build_comparison_row(
                left_row,
                right_row,
                left_label=left_label,
                right_label=right_label,
                metrics=metrics,
            )
        )

    return output_rows


def build_multi_design_comparison_rows(
    design_rows_by_label: dict[str, list[dict[str, Any]]],
    *,
    design_specs: list[dict[str, Any]],
    density_tolerance: float,
    metrics: list[str],
) -> list[dict[str, Any]]:
    if not design_specs:
        return []

    anchor_label = str(design_specs[0].get("label", "anchor"))
    if anchor_label not in design_rows_by_label:
        raise ValueError(f"Anchor design label not found in loaded rows: {anchor_label}")

    split_by_label: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {
        label: _split_rows(rows)
        for label, rows in design_rows_by_label.items()
    }
    output_rows: list[dict[str, Any]] = []

    baseline_row: dict[str, Any] = {"match_type": "baseline", "beta_deg": float("nan")}
    has_baseline = False
    for spec in design_specs:
        label = str(spec["label"])
        baseline_rows, _ = split_by_label[label]
        baseline = baseline_rows[0] if baseline_rows else None
        baseline_row[f"case_name_{label}"] = baseline.get("case_name", "") if baseline else ""
        baseline_row[f"target_groove_area_fraction_{label}"] = (
            _parse_float(baseline.get("target_groove_area_fraction", "nan")) if baseline else float("nan")
        )
        baseline_row[f"actual_groove_area_fraction_{label}"] = (
            _parse_float(baseline.get("actual_groove_area_fraction", "nan")) if baseline else float("nan")
        )
        baseline_row[f"pattern_mode_{label}"] = str(spec.get("pattern_mode", ""))
        baseline_row[f"mirror_mode_{label}"] = str(spec.get("mirror_mode", ""))
        for metric in metrics:
            baseline_row[f"{metric}_{label}"] = (
                _parse_float(baseline.get(metric, "nan")) if baseline else float("nan")
            )
        has_baseline = has_baseline or baseline is not None
    if has_baseline:
        output_rows.append(baseline_row)

    _, anchor_design_rows = split_by_label[anchor_label]
    other_labels = [str(spec["label"]) for spec in design_specs[1:]]
    other_design_rows = {label: split_by_label[label][1] for label in other_labels}

    for anchor_row in sorted(
        anchor_design_rows,
        key=lambda row: (_parse_float(row.get("beta_deg", "nan")), _parse_float(row.get("actual_groove_area_fraction", "nan"))),
    ):
        matched_rows: dict[str, dict[str, Any] | None] = {anchor_label: anchor_row}
        beta_anchor = _parse_float(anchor_row.get("beta_deg", "nan"))
        phi_anchor = _parse_float(anchor_row.get("actual_groove_area_fraction", "nan"))
        for label in other_labels:
            candidates: list[tuple[tuple[float, float], dict[str, Any]]] = []
            for candidate in other_design_rows[label]:
                beta_gap = abs(_parse_float(candidate.get("beta_deg", "nan")) - beta_anchor)
                phi_gap = abs(_parse_float(candidate.get("actual_groove_area_fraction", "nan")) - phi_anchor)
                if beta_gap <= 1e-9 and phi_gap <= density_tolerance:
                    candidates.append(((beta_gap, phi_gap), candidate))
            matched_rows[label] = min(candidates, key=lambda item: item[0])[1] if candidates else None

        if sum(1 for row in matched_rows.values() if row is not None) < 2:
            continue

        comparison_row: dict[str, Any] = {
            "match_type": "grooved",
            "beta_deg": beta_anchor,
            "anchor_design_label": anchor_label,
            "anchor_actual_groove_area_fraction": phi_anchor,
        }
        for spec in design_specs:
            label = str(spec["label"])
            row = matched_rows.get(label)
            comparison_row[f"case_name_{label}"] = row.get("case_name", "") if row else ""
            comparison_row[f"target_groove_area_fraction_{label}"] = (
                _parse_float(row.get("target_groove_area_fraction", "nan")) if row else float("nan")
            )
            comparison_row[f"actual_groove_area_fraction_{label}"] = (
                _parse_float(row.get("actual_groove_area_fraction", "nan")) if row else float("nan")
            )
            comparison_row[f"pattern_mode_{label}"] = str(spec.get("pattern_mode", ""))
            comparison_row[f"mirror_mode_{label}"] = str(spec.get("mirror_mode", ""))
            for metric in metrics:
                comparison_row[f"{metric}_{label}"] = (
                    _parse_float(row.get(metric, "nan")) if row else float("nan")
                )
        output_rows.append(comparison_row)

    return output_rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "rows": rows,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare matched groove-design CSV outputs side by side.",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=_project_root() / "outputs" / "separate_groove_analysis",
        help="Base groove-analysis output directory.",
    )
    parser.add_argument(
        "--mirror-mode",
        choices=["mirrored", "non_mirrored"],
        default="mirrored",
        help="Select which mirroring subfolder to compare.",
    )
    parser.add_argument(
        "--left-pattern",
        default="centerline_symmetric",
        help="Left pattern folder name.",
    )
    parser.add_argument(
        "--right-pattern",
        default="continuous_across_rib",
        help="Right pattern folder name.",
    )
    parser.add_argument(
        "--summary-file",
        default="angle_comparison_summary.csv",
        help="Summary CSV filename to compare in both pattern folders.",
    )
    parser.add_argument(
        "--left-csv",
        type=Path,
        default=None,
        help="Optional explicit left CSV path.",
    )
    parser.add_argument(
        "--right-csv",
        type=Path,
        default=None,
        help="Optional explicit right CSV path.",
    )
    parser.add_argument(
        "--density-tolerance",
        type=float,
        default=0.01,
        help="Maximum allowed difference in actual_groove_area_fraction for matching.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    left_csv = args.left_csv or _default_csv_path(args.base_dir, args.left_pattern, args.mirror_mode, args.summary_file)
    right_csv = args.right_csv or _default_csv_path(args.base_dir, args.right_pattern, args.mirror_mode, args.summary_file)

    if not left_csv.exists():
        raise FileNotFoundError(f"Left comparison CSV not found: {left_csv}")
    if not right_csv.exists():
        raise FileNotFoundError(f"Right comparison CSV not found: {right_csv}")

    left_rows = _load_csv_rows(left_csv)
    right_rows = _load_csv_rows(right_csv)
    if not left_rows or not right_rows:
        raise ValueError("One of the comparison CSV files is empty.")

    rows = build_side_by_side_rows(
        left_rows,
        right_rows,
        left_label=args.left_pattern,
        right_label=args.right_pattern,
        density_tolerance=float(args.density_tolerance),
        metrics=list(DEFAULT_METRICS),
    )
    if not rows:
        raise ValueError(
            "No matched angle/density rows were found. Check beta_deg alignment and the density tolerance."
        )

    comparison_dir = args.base_dir / "comparisons" / args.mirror_mode
    comparison_name = f"{args.left_pattern}_vs_{args.right_pattern}_{Path(args.summary_file).stem}"
    csv_path = comparison_dir / f"{comparison_name}.csv"
    json_path = comparison_dir / f"{comparison_name}.json"

    metadata = {
        "left_csv": str(left_csv),
        "right_csv": str(right_csv),
        "left_pattern": args.left_pattern,
        "right_pattern": args.right_pattern,
        "mirror_mode": args.mirror_mode,
        "summary_file": args.summary_file,
        "density_tolerance": float(args.density_tolerance),
        "matched_row_count": len(rows),
    }
    _write_csv(csv_path, rows)
    _write_json(json_path, rows, metadata)

    print(f"Wrote comparison CSV:  {csv_path}")
    print(f"Wrote comparison JSON: {json_path}")
    print(f"Matched rows:          {len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
