from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpnm_project.plotting import run_model_comparison_by_name, run_validation_suite


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run validation-folder and comparison-panel generation.")
    parser.add_argument(
        "--validation",
        default="all",
        help=(
            "Validation name or alias. Examples: all, track_1_Pc_S_curves, "
            "track_2_relative_diffusivity_saturation, track_3_visual_water_distribution, "
            "track_5_qualitative_phase_change_validation."
        ),
    )
    parser.add_argument(
        "--model-comparison",
        default=None,
        help="Run a model/implementation comparison track such as internal_B2_three_case.",
    )
    parser.add_argument(
        "--config",
        default="configs/main_simulation_config.json",
        help="Base simulation config used when the validation needs to regenerate internal comparison outputs.",
    )
    parser.add_argument("--core", dest="core", action="store_true", default=True, help="Enable publication-core plots.")
    parser.add_argument("--no-core", dest="core", action="store_false", help="Disable publication-core plots.")
    parser.add_argument("--supplementary", dest="supplementary", action="store_true", default=True, help="Enable supplementary plots.")
    parser.add_argument("--no-supplementary", dest="supplementary", action="store_false", help="Disable supplementary plots.")
    parser.add_argument("--diagnostics", dest="diagnostics", action="store_true", default=True, help="Enable diagnostic plots.")
    parser.add_argument("--no-diagnostics", dest="diagnostics", action="store_false", help="Disable diagnostic plots.")
    parser.add_argument("--core-only", action="store_true", help="Alias for --core --no-supplementary --no-diagnostics.")
    parser.add_argument(
        "--execution-mode",
        choices=["run_and_plot", "raw_only", "plot_only"],
        default="run_and_plot",
        help=(
            "Validation execution mode. Use raw_only to generate per-case raw data and summaries without plots; "
            "plot_only to create comparison-panel figures from existing raw summaries; run_and_plot for the legacy combined behavior."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    config_path = (project_root / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config).resolve()
    include_supplementary = bool(args.supplementary)
    diagnostics = bool(args.diagnostics)
    if args.core_only:
        include_supplementary = False
        diagnostics = False
    if not bool(args.core):
        include_supplementary = False
        diagnostics = False

    if args.model_comparison:
        output = run_model_comparison_by_name(
            args.model_comparison,
            base_config_path=config_path,
            core_enabled=bool(args.core),
            include_supplementary=include_supplementary,
            diagnostics=diagnostics,
        )
        print(json.dumps({"model_comparison": args.model_comparison, "output": str(output)}, indent=2))
        return 0

    outputs = run_validation_suite(
        args.validation,
        base_config_path=config_path,
        core_enabled=bool(args.core),
        include_supplementary=include_supplementary,
        diagnostics=diagnostics,
        execution_mode=args.execution_mode,
    )
    print(json.dumps({"validation": args.validation, "execution_mode": args.execution_mode, "outputs": outputs}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
