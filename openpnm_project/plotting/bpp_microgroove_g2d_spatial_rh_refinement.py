"""Render G2d-S figure previews using saved tables only; never execute solvers."""
import json
from pathlib import Path

import numpy as np

from .bpp_microgroove_g2d_spatial_rh import (
    DEFAULT_SOURCE, REFERENCE_RH, _csv_rows, paired_lateral_differences, plot_results,
)


def _numeric_rows(path):
    rows = _csv_rows(path)
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value)
            except ValueError:
                pass
    return rows


def prepare(output_dir):
    source = DEFAULT_SOURCE / "spatial_rh_analysis"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tp = _numeric_rows(source / "through_plane_RH_profiles.csv")
    lateral = _numeric_rows(source / "channel_rib_channel_RH_profiles.csv")
    regional = _numeric_rows(source / "regional_RH_summary.csv")
    whole = regional[0]
    assert np.isclose(whole["flat_mean_RH_dimensionless"], REFERENCE_RH["C0_Flat"], atol=1e-14, rtol=0)
    assert np.isclose(whole["grooved_mean_RH_dimensionless"], REFERENCE_RH["C3_Open50"], atol=1e-14, rtol=0)
    assert np.isclose(whole["delta_RH_percentage_points"], -11.4429402342, atol=1e-9, rtol=0)
    with np.load(DEFAULT_SOURCE / "C3_Open50_coupled_dry_solution.npz", allow_pickle=False) as saved:
        meta = json.loads(saved["metadata_json"].item())["vapor"]
    ys = sorted({r["y_um"] for r in lateral})
    spacing = ys[1] - ys[0]
    spatial = {"rib_y_bounds_m": meta["rib_y_bounds_m"],
               "domain_y_bounds_m": [(ys[0]-spacing/2)*1e-6, (ys[-1]+spacing/2)*1e-6]}
    differences = paired_lateral_differences(lateral)
    assert all(np.isclose(r["z_um"], 20 if r["layer"] == "CL_side" else 300) for r in differences)
    plot_results(tp, lateral, regional, spatial, output_dir)
    for layer in ("CL_side", "Top_GDL"):
        vals = [r["delta_RH_pp"] for r in differences if r["layer"] == layer]
        print(f"{layer}: {len(vals)} paired positions; delta RH range {min(vals):.8f} to {max(vals):.8f} pp")
    print("Saved under-rib reference values verified; no solver invoked.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    prepare(parser.parse_args().output_dir)
