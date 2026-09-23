"""Run the reproducible Fig. 6b-style water-saturation sweep.

This is intentionally an external-current-density sweep, not a polarization
simulation: j is prescribed and determines the CL/GDL water flux j/(2F).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import argparse

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from openpnm_project.config import load_main_config
from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.plotting.main_figures import _save_metric_vs_current_by_rh


CONFIG_PATH = PROJECT_ROOT / "configs" / "main_simulation_config.json"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "structured_main"
SUMMARY_DIR = OUTPUT_ROOT / "fig6b_external_j_rh_sweep"
RH_VALUES = (0.0, 0.5, 0.7, 0.9, 1.0)
CURRENT_DENSITY_VALUES_A_PER_M2 = (2500.0, 10000.0, 15000.0)


def _case_name(relative_humidity: float, current_density: float) -> str:
    return f"fig6b_RH{relative_humidity:.2f}_j{current_density:.0f}"


def _record_from_summary(case_dir: Path) -> dict[str, float | str | bool | int]:
    summary = json.loads((case_dir / "03_case_summary_summary.json").read_text(encoding="utf-8"))
    pseudo_time = json.loads((case_dir / "02f_global_pseudotime_summary.json").read_text(encoding="utf-8"))
    convergence = dict(pseudo_time.get("convergence", {}))
    return {
        "case_id": str(summary["case_name"]),
        "relative_humidity_cathode": float(summary["relative_humidity_cathode"]),
        "current_density_a_per_m2": float(summary["current_density_a_per_m2"]),
        "mean_saturation": float(summary["mean_liquid_saturation"]),
        "under_rib_saturation": float(summary["under_rib_liquid_saturation"]),
        "under_channel_saturation": float(summary["under_channel_liquid_saturation"]),
        "pseudo_time_termination": str(pseudo_time.get("termination", "unknown")),
        "pseudo_time_event_count": int(pseudo_time.get("event_count", 0)),
        "pseudo_time_converged": bool(convergence.get("converged", False)),
        "pseudo_time_consecutive_converged_iterations": int(convergence.get("consecutive_converged_iterations", 0)),
        "pseudo_time_required_consecutive_iterations": int(convergence.get("required_consecutive_iterations", 0)),
    }


def _save_convergence_annotated_fig6b(records: list[dict[str, float | str | bool | int]]) -> None:
    """Plot saturation and make the B7.4 convergence classification explicit."""
    fig, ax = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
    rh_values = sorted({float(row["relative_humidity_cathode"]) for row in records})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for index, relative_humidity in enumerate(rh_values):
        rows = sorted(
            (row for row in records if float(row["relative_humidity_cathode"]) == relative_humidity),
            key=lambda row: float(row["current_density_a_per_m2"]),
        )
        x_values = [float(row["current_density_a_per_m2"]) for row in rows]
        y_values = [float(row["mean_saturation"]) for row in rows]
        color = colors[index % len(colors)]
        ax.plot(x_values, y_values, color=color, linewidth=1.6, label=f"RH = {relative_humidity:.1f}")
        for row, x_value, y_value in zip(rows, x_values, y_values, strict=True):
            marker = "o" if bool(row["pseudo_time_converged"]) else "x"
            ax.scatter(x_value, y_value, marker=marker, s=52, linewidths=1.6, color=color, zorder=3)

    ax.plot([], [], "ko", label="B7.4 converged")
    ax.plot([], [], "kx", markersize=7, markeredgewidth=1.6, label="B7.4 not converged")
    ax.set_xlabel("Imposed current density j / A m$^{-2}$")
    ax.set_ylabel("Mean GDL liquid saturation")
    ax.set_title("Fig. 6b analog: saturation with B7.4 convergence status")
    ax.grid(True, alpha=0.28)
    ax.legend(ncol=2, fontsize=8)
    fig.savefig(SUMMARY_DIR / "fig6b_saturation_vs_current_density_by_rh_convergence.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the external j/RH Fig. 6b analogue sweep.")
    parser.add_argument("--force", action="store_true", help="Rerun cases even when their summaries already exist.")
    args = parser.parse_args()
    config = load_main_config(CONFIG_PATH)
    base_point = copy.deepcopy(config["manual_operating_point"])
    records: list[dict[str, float | str]] = []

    for relative_humidity in RH_VALUES:
        for current_density in CURRENT_DENSITY_VALUES_A_PER_M2:
            case_name = _case_name(relative_humidity, current_density)
            case_dir = OUTPUT_ROOT / case_name
            summary_path = case_dir / "03_case_summary_summary.json"
            if args.force or not summary_path.exists():
                point = dict(
                    base_point,
                    case_id=case_name,
                    source="fig6b_external_j_rh_sweep",
                    relative_humidity_cathode=relative_humidity,
                    current_density_a_per_m2=current_density,
                )
                run_main_case_stepwise(CONFIG_PATH, operating_point_override=point, enable_case_plots=False)
            records.append(_record_from_summary(case_dir))

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    records.sort(key=lambda row: (float(row["relative_humidity_cathode"]), float(row["current_density_a_per_m2"])))
    (SUMMARY_DIR / "fig6b_sweep_records.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    _save_metric_vs_current_by_rh(
        records,
        SUMMARY_DIR,
        180,
        metric_key="mean_saturation",
        y_label="Mean GDL liquid saturation",
        title="Fig. 6b analog: GDL saturation vs imposed current density at different cathode RH",
        filename="fig6b_saturation_vs_current_density_by_rh.png",
    )
    _save_convergence_annotated_fig6b(records)
    print(f"Completed {len(records)} cases")
    print(SUMMARY_DIR / "fig6b_saturation_vs_current_density_by_rh.png")


if __name__ == "__main__":
    main()
