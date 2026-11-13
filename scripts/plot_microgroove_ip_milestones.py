"""One-shot visualization of SAVED G1.3 IP results; never imports OpenPNM."""
from __future__ import annotations

import argparse
import importlib.abc
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "outputs/structured_main/manual_reference_case/micro_groove/g1_3_ip_diagnostic"
CASES = ("B1_ideal", "B2_interface_0.25", "B2_interface_1", "B2_interface_4")


class NoSimulationImports(importlib.abc.MetaPathFinder):
    """Fail closed: neither OpenPNM nor production package startup is needed."""
    def __init__(self):
        self.attempts = []

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in ("openpnm", "openpnm_project"):
            self.attempts.append(fullname)
            raise ImportError("Simulation-package import forbidden in visualization-only process: " + fullname)
        return None


def load_postprocessor():
    # File loading avoids openpnm_project/__init__.py and plotting/__init__.py,
    # which import production solver modules. The helper itself is pure I/O,
    # NumPy and Matplotlib; no geometry builder or diagnostic runner is loaded.
    path = ROOT / "openpnm_project/plotting/bpp_microgroove_ip_milestones.py"
    spec = importlib.util.spec_from_file_location("_g13_saved_milestones", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-once", action="store_true")
    parser.add_argument("--case", choices=CASES, default="B1_ideal")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args(argv)
    if not args.run_once:
        print("Milestone visualization inactive. Supply --run-once; saved IP data will only be read.")
        return 0
    guard = NoSimulationImports()
    sys.meta_path.insert(0, guard)
    try:
        if any(n.split(".")[0] in ("openpnm", "openpnm_project") for n in sys.modules):
            raise RuntimeError("Launch in a fresh standalone process; simulation modules are already loaded")
        result = load_postprocessor().run_visualization(args.input_dir, args.case, guard=guard)
    except Exception as exc:
        print(f"Visualization failed: {type(exc).__name__}: {exc}. No simulation fallback is available.", file=sys.stderr)
        return 1
    finally:
        sys.meta_path.remove(guard)
    print(f"Visualization {result['status']}: {result['output_directory']}; no OpenPNM imported, no new IP simulation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
