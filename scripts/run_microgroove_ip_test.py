"""Explicit one-shot G1.3 launcher. No --run-once means no experiment."""
from pathlib import Path
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-once", action="store_true")
    parser.add_argument("--interface-factors", type=float, nargs="+", default=None)
    parser.add_argument("--axial-factor", type=float, default=None)
    parser.add_argument("--mouth-factor", type=float, default=None)
    parser.add_argument("--no-plots", action="store_true", help="Explicit automated-test mode; normal run creates all 8 PNGs")
    args = parser.parse_args(argv)
    if not args.run_once:
        print("G1.3 inactive. Supply --run-once to launch the disposable diagnostic.")
        return 0
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from openpnm_project.diagnostics.bpp_microgroove_ip_diagnostic import diagnostic_config, run_once
    settings = diagnostic_config()
    if args.interface_factors is not None:
        settings["interface_factors"] = args.interface_factors
    if args.axial_factor is not None:
        settings["groove_axial_entry_pressure_factor"] = args.axial_factor
    if args.mouth_factor is not None:
        settings["mouth_entry_pressure_factor"] = args.mouth_factor
    try:
        manifest = run_once(settings, make_plots=not args.no_plots)
    except Exception as exc:
        print(f"G1.3 failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(f"G1.3 {manifest['run_status']}; deactivated={manifest['automatic_test_deactivation']}; outputs={manifest['output_directory']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
