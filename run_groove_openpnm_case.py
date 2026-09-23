from __future__ import annotations

import argparse
from pathlib import Path

from openpnm_project import run_groove_analysis


def default_config_path() -> Path:
    return Path(__file__).resolve().parent / "configs" / "groove_analysis_config.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the separate groove OpenPNM benchmark step.")
    parser.add_argument("--config", default=str(default_config_path()), help="Path to the groove analysis config JSON.")
    args = parser.parse_args()

    result = run_groove_analysis(args.config)
    config = result["config"]
    bundle = result["bundle"]
    print("\n=== Separate groove analysis step ===")
    print(f"Case:       {config['project']['case_name']}")
    print(f"Output dir: {bundle['output_dir']}")
    print(f"CSV:        {bundle['csv_path']}")
    print(f"Angle table: {bundle['angle_comparison_table_csv']}")
    if bundle.get("density_csv_path") is not None:
        print(f"Density CSV: {bundle['density_csv_path']}")
    if bundle.get("density_json_path") is not None:
        print(f"Density JSON:{bundle['density_json_path']}")
    if bundle.get("density_comparison_table_csv") is not None:
        print(f"Density table: {bundle['density_comparison_table_csv']}")
    print(f"GIF:        {bundle['gif_path']}")


if __name__ == "__main__":
    main()
