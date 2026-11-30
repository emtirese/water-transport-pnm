"""G2d-S: saved-array RH statistics only. No network creation or physics solve."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "outputs/structured_main/manual_reference_case/micro_groove/g2d_coupled_dry_transport"
CASES = ("C0_Flat", "C3_Open50")
FIGURES = (
    "01_through_plane_RH_by_region.png",
    "02_channel_rib_channel_RH_profiles.png",
    "03_regional_RH_and_supersaturation.png",
)
REGIONS = ("R1_EntireUnderRib", "R2_UnderGrooveFootprints", "R3_RemainingSolidRib")
# Regression references only; these values never enter averaging or plotting.
REFERENCE_RH = dict(zip(CASES, (1.150902475611715, 1.0364730732699186)))
COORD_ATOL = 1e-15  # [m], same geometric coordinate tolerance as the mapping.
RTOL = 1e-10


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def weighted_statistics(rh, weights):
    """Unclipped dimensionless RH and effective pore-volume weights [m³]."""
    rh, weights = np.asarray(rh, float), np.asarray(weights, float)
    if rh.shape != weights.shape or not np.isfinite(rh).all() or not np.isfinite(weights).all():
        raise ValueError("RH and weights must be finite arrays of equal shape")
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Weights must be nonnegative with positive total volume")
    volume = math.fsum(weights)
    return {"effective_pore_volume_m3": volume,
            "mean_RH_dimensionless": float(np.dot(weights, rh) / volume),
            "supersaturated_volume_fraction_dimensionless": math.fsum(weights[rh > 1]) / volume}


def overlap_area(bounds, rectangle):
    """Projected rectangle intersections [m²], without constructing a network."""
    bounds = np.asarray(bounds, float)
    lo = np.maximum(bounds[:, [0, 2]], np.asarray(rectangle)[[0, 2]])
    hi = np.minimum(bounds[:, [1, 3]], np.asarray(rectangle)[[1, 3]])
    return np.prod(np.maximum(hi - lo, 0), axis=1)


def footprint_fractions(bounds, footprints, rib_y_bounds):
    """Fractional spatial partition; independent of gas accessibility."""
    bounds = np.asarray(bounds, float)
    total = (bounds[:, 1] - bounds[:, 0]) * (bounds[:, 3] - bounds[:, 2])
    if np.any(total <= 0) or not np.isfinite(bounds).all():
        raise ValueError("Control rectangles must have positive finite area")
    rib = overlap_area(bounds, [-np.inf, np.inf, *rib_y_bounds])
    groove = sum((overlap_area(bounds, rect) for rect in footprints), start=np.zeros(len(bounds)))
    if np.any(groove > rib + 1e-20):
        raise ValueError("Groove footprints overlap each other or extend outside the rib")
    f = np.divide(groove, rib, out=np.zeros_like(rib), where=rib > 0)
    return {"total_area_m2": total, "rib_area_m2": rib, "groove_area_m2": groove,
            "rib_fraction": rib / total, "groove_fraction": f,
            "solid_fraction": np.where(rib > 0, 1 - f, 0)}


def load_saved_case(path):
    required = ("coords", "pore_gdl", "pore_under_rib", "pore_volume_m3",
                "relative_humidity", "pore_top", "pore_bottom_source", "metadata_json")
    with np.load(path, allow_pickle=False) as saved:
        missing = set(required) - set(saved.files)
        if missing:
            raise ValueError(f"Missing saved arrays in {path}: {sorted(missing)}")
        ids = np.flatnonzero(saved["pore_gdl"])
        fields = {key: saved[key][ids].copy() for key in required if key not in ("pore_gdl", "metadata_json")}
        fields["original_pore_index"] = ids
        fields["metadata"] = json.loads(saved["metadata_json"].item())
    if fields["coords"].shape != (len(ids), 3) or np.any(fields["pore_volume_m3"] <= 0):
        raise ValueError("Invalid GDL coordinates or pore volumes")
    if not all(np.isfinite(fields[k]).all() for k in ("coords", "pore_volume_m3", "relative_humidity")):
        raise ValueError("Nonfinite saved GDL fields")
    return fields


def verify_identity(flat, grooved):
    keys = ("original_pore_index", "coords", "pore_volume_m3", "pore_under_rib", "pore_top", "pore_bottom_source")
    checks = {k: bool(np.array_equal(flat[k], grooved[k])) for k in keys}
    if not all(checks.values()):
        raise ValueError(f"Original GDL indexing/geometry differs: {checks}")
    return checks


def build_spatial_weights(case, control_csv):
    """Read saved geometry and extend each surface fraction down its XY column."""
    xyz = case["coords"]
    axes = [np.unique(xyz[:, i]) for i in range(3)]
    spacing = []
    for axis in axes[:2]:
        delta = np.diff(axis)
        if len(delta) == 0 or not np.allclose(delta, delta[0], rtol=RTOL, atol=COORD_ATOL):
            raise ValueError("Saved reference must have uniform structured XY control faces")
        spacing.append(float(delta[0]))
    dx, dy = spacing
    meta = case["metadata"]
    rib_y = meta["vapor"]["rib_y_bounds_m"]
    grooves = meta["vapor"]["grooves"]
    if grooves != meta["thermal"]["grooves"]:
        raise ValueError("Saved vapor and thermal groove geometry differs")
    footprints = [[g["x_start_m"], g["x_end_m"], *rib_y] for g in grooves]
    segments = meta["thermal"]["segments"]
    for groove, rect in zip(grooves, footprints):
        pieces = [r["footprint_xy_m"] for r in segments if r["groove_id"] == groove["groove_id"]]
        area = sum((r[1] - r[0]) * (r[3] - r[2]) for r in pieces)
        if not np.isclose(area, (rect[1] - rect[0]) * (rect[3] - rect[2]), rtol=RTOL, atol=1e-20):
            raise ValueError("Saved segment areas do not reconstruct the footprint")
    top = np.flatnonzero(case["pore_top"])
    bounds = np.column_stack((xyz[top, 0] - dx/2, xyz[top, 0] + dx/2,
                              xyz[top, 1] - dy/2, xyz[top, 1] + dy/2))
    fractions = footprint_fractions(bounds, footprints, rib_y)
    saved_areas = {int(r["pore_id"]): r for r in _csv_rows(control_csv)}
    if set(saved_areas) != set(case["original_pore_index"][top]):
        raise ValueError("Saved G1 surface control-area IDs differ")
    for j, i in enumerate(top):
        row = saved_areas[int(case["original_pore_index"][i])]
        for column, value in (("area_total_m2", fractions["total_area_m2"][j]),
                              ("area_groove_m2", fractions["groove_area_m2"][j]),
                              ("area_flat_rib_m2", fractions["rib_area_m2"][j] - fractions["groove_area_m2"][j])):
            if not np.isclose(float(row[column]), value, rtol=RTOL, atol=1e-20):
                raise ValueError(f"Saved G1 control area mismatch: {column}")
    # Map by physical XY position, never assume a reshape or a particular ordering.
    column_keys = lambda a: [tuple(np.rint(row / COORD_ATOL).astype(np.int64)) for row in a]
    lookup = {key: j for j, key in enumerate(column_keys(xyz[top, :2]))}
    column = np.array([lookup[key] for key in column_keys(xyz[:, :2])])
    rib_fraction = fractions["rib_fraction"][column]
    f_g = fractions["groove_fraction"][column]
    f_s = fractions["solid_fraction"][column]
    volume = case["pore_volume_m3"]
    y = xyz[:, 1]
    if not np.array_equal(rib_fraction > 0, case["pore_under_rib"]):
        raise ValueError("Saved under-rib mask disagrees with control-face rib definition")
    weights = {REGIONS[0]: volume * rib_fraction,
               REGIONS[1]: volume * rib_fraction * f_g,
               REGIONS[2]: volume * rib_fraction * f_s,
               "UnderChannel1": volume * (y < rib_y[0]),
               "UnderChannel2": volume * (y > rib_y[1])}
    weights["UnderChannelsCombined"] = weights["UnderChannel1"] + weights["UnderChannel2"]
    return {"weights": weights, "groove_fraction": f_g, "solid_fraction": f_s,
            "rib_fraction": rib_fraction, "axes": axes, "rib_y_bounds_m": rib_y,
            "domain_y_bounds_m": [axes[1][0]-dy/2, axes[1][-1]+dy/2],
            "footprints_xy_m": footprints, "projected_groove_area_m2": float(fractions["groove_area_m2"].sum()),
            "projected_rib_area_m2": float(fractions["rib_area_m2"].sum()),
            "saved_G1_control_areas_match": True}


def evaluate(cases, spatial):
    tp, lateral, regional = [], [], []
    xyz = cases[CASES[0]]["coords"]
    zs, ys = spatial["axes"][2], spatial["axes"][1]
    for name, case in cases.items():
        rh, volume = case["relative_humidity"], case["pore_volume_m3"]
        for z in zs:
            layer = np.isclose(xyz[:, 2], z, atol=COORD_ATOL, rtol=0)
            for region, weights in spatial["weights"].items():
                stats = weighted_statistics(rh[layer], weights[layer])
                tp.append({"case_id": name, "region": region, "z_um": float(z * 1e6),
                           "original_GDL_pore_count": int(np.count_nonzero(weights[layer])),
                           **stats, "mean_RH_percent": 100 * stats["mean_RH_dimensionless"]})
        for layer_name, z in (("CL_side", zs[0]), ("Top_GDL", zs[-1])):
            for y in ys:
                mask = np.isclose(xyz[:, 2], z, atol=COORD_ATOL, rtol=0) & np.isclose(xyz[:, 1], y, atol=COORD_ATOL, rtol=0)
                stats = weighted_statistics(rh[mask], volume[mask])
                region = "Channel1" if y < spatial["rib_y_bounds_m"][0] else ("Channel2" if y > spatial["rib_y_bounds_m"][1] else "Rib")
                lateral.append({"case_id": name, "layer": layer_name, "region": region,
                                "y_um": float(y * 1e6), "z_um": float(z * 1e6),
                                "x_positions_averaged": int(mask.sum()), **stats,
                                "mean_RH_percent": 100 * stats["mean_RH_dimensionless"]})
    for region in REGIONS:
        f, g = [weighted_statistics(cases[n]["relative_humidity"], spatial["weights"][region]) for n in CASES]
        dr = g["mean_RH_dimensionless"] - f["mean_RH_dimensionless"]
        ds = g["supersaturated_volume_fraction_dimensionless"] - f["supersaturated_volume_fraction_dimensionless"]
        regional.append({"region": region, "flat_case_id": CASES[0], "grooved_case_id": CASES[1],
                         "effective_GDL_pore_volume_m3": f["effective_pore_volume_m3"],
                         "flat_mean_RH_dimensionless": f["mean_RH_dimensionless"],
                         "grooved_mean_RH_dimensionless": g["mean_RH_dimensionless"],
                         "delta_RH_dimensionless": dr, "delta_RH_percentage_points": 100 * dr,
                         "flat_supersaturated_volume_fraction_dimensionless": f["supersaturated_volume_fraction_dimensionless"],
                         "grooved_supersaturated_volume_fraction_dimensionless": g["supersaturated_volume_fraction_dimensionless"],
                         "delta_supersaturated_volume_fraction_percentage_points": 100 * ds})
    return tp, lateral, regional


def verify_results(cases, spatial, tp, lateral, regional, summary_rows):
    reference = {r["case"]: r for r in summary_rows}
    checks, evidence = {}, {}
    checks["V1_input_identity"] = all(verify_identity(cases[CASES[0]], cases[CASES[1]]).values())
    first = cases[CASES[0]]
    counts = [int(np.count_nonzero(first["pore_under_rib"] & np.isclose(first["coords"][:, 2], z, atol=COORD_ATOL, rtol=0))) for z in spatial["axes"][2]]
    checks["V2_under_rib_counts"] = len(first["coords"]) == 1920 and counts == [96] * 8
    checks["V3_projected_footprint_area"] = bool(np.isclose(spatial["projected_groove_area_m2"], 38400e-12, rtol=RTOL) and np.isclose(spatial["projected_rib_area_m2"], 153600e-12, rtol=RTOL))
    w = spatial["weights"]
    checks["V4_fractional_partition"] = bool(np.allclose(w[REGIONS[0]], w[REGIONS[1]] + w[REGIONS[2]], rtol=RTOL, atol=1e-30))
    evidence["under_rib_pores_per_layer"] = counts
    evidence["projected_groove_area_um2"] = spatial["projected_groove_area_m2"] * 1e12
    evidence["projected_rib_area_um2"] = spatial["projected_rib_area_m2"] * 1e12
    evidence["projected_groove_area_fraction"] = spatial["projected_groove_area_m2"] / spatial["projected_rib_area_m2"]
    evidence["effective_under_groove_volume_fraction_of_rib"] = float(w[REGIONS[1]].sum() / w[REGIONS[0]].sum())
    for n in CASES:
        direct = weighted_statistics(cases[n]["relative_humidity"], w[REGIONS[0]])
        parts = [weighted_statistics(cases[n]["relative_humidity"], w[r]) for r in REGIONS[1:]]
        reconstructed = sum(v["mean_RH_dimensionless"] * v["effective_pore_volume_m3"] for v in parts) / direct["effective_pore_volume_m3"]
        slices = [r for r in tp if r["case_id"] == n and r["region"] == REGIONS[0]]
        tp_mean = sum(r["mean_RH_dimensionless"] * r["effective_pore_volume_m3"] for r in slices) / direct["effective_pore_volume_m3"]
        checks[f"V5_{n}_RH_reference"] = bool(np.isclose(direct["mean_RH_dimensionless"], REFERENCE_RH[n], rtol=RTOL, atol=1e-14) and np.isclose(direct["mean_RH_dimensionless"], float(reference[n]["under_rib_RH_volume_mean"]), rtol=RTOL))
        checks[f"V6_{n}_reconstruction"] = bool(np.isclose(reconstructed, direct["mean_RH_dimensionless"], rtol=RTOL) and np.isclose(tp_mean, direct["mean_RH_dimensionless"], rtol=RTOL))
        whole = weighted_statistics(cases[n]["relative_humidity"], cases[n]["pore_volume_m3"])
        checks[f"V7_{n}_saved_supersaturation"] = bool(np.isclose(direct["supersaturated_volume_fraction_dimensionless"], float(reference[n]["under_rib_supersaturated_volume_fraction"]), rtol=RTOL) and np.isclose(whole["supersaturated_volume_fraction_dimensionless"], float(reference[n]["GDL_supersaturated_volume_fraction"]), rtol=RTOL))
        for layer in ("CL_side", "Top_GDL"):
            rows = [r for r in lateral if r["case_id"] == n and r["layer"] == layer]
            checks[f"V8_{n}_{layer}"] = len(rows) == 30 and all(r["x_positions_averaged"] == 8 for r in rows) and len({r["z_um"] for r in rows}) == 1
        evidence[n] = {"direct_under_rib_mean_RH": direct["mean_RH_dimensionless"], "regional_reconstruction_RH": reconstructed, "TP_reconstruction_RH": tp_mean, "reference_error": direct["mean_RH_dimensionless"] - REFERENCE_RH[n]}
    checks["V5_delta_reference"] = bool(np.isclose(regional[0]["delta_RH_dimensionless"], -0.1144294023417964, rtol=RTOL, atol=1e-14))
    checks["V7_fraction_bounds"] = all(0 <= r["supersaturated_volume_fraction_dimensionless"] <= 1 for r in tp + lateral)
    if not all(checks.values()):
        raise ValueError(f"G2d-S verification failed: {[k for k, v in checks.items() if not v]}")
    return {"status": "PASS", "checks": checks, "evidence": evidence,
            "no_RH_clipping_or_recalculation": True, "gas_open_fraction_used_in_spatial_weights": False,
            "numerical_readiness_flags_modified": False,
            "prior_G2d_validation": "Read from saved PASS report; no earlier solver suite rerun"}


def paired_lateral_differences(lateral):
    """Pair saved volume-weighted profiles without interpolation or smoothing."""
    result = []
    for layer in ("CL_side", "Top_GDL"):
        profiles = {}
        for name in CASES:
            rows = sorted((r for r in lateral if r["layer"] == layer and r["case_id"] == name), key=lambda r: float(r["y_um"]))
            if len(rows) != 30 or len({float(r["y_um"]) for r in rows}) != 30:
                raise ValueError(f"Expected 30 unique lateral positions for {layer}/{name}")
            profiles[name] = rows
        for flat, grooved in zip(profiles[CASES[0]], profiles[CASES[1]]):
            y, z = float(flat["y_um"]), float(flat["z_um"])
            if not np.isclose(y, float(grooved["y_um"]), atol=1e-8, rtol=0) or not np.isclose(z, float(grooved["z_um"]), atol=1e-8, rtol=0):
                raise ValueError(f"Mismatched lateral profile coordinates at {layer}, y={y}")
            f, g = float(flat["mean_RH_dimensionless"]), float(grooved["mean_RH_dimensionless"])
            result.append({"layer": layer, "z_um": z, "y_um": y, "flat_RH": f,
                           "grooved_RH": g, "delta_RH_pp": 100 * (g - f)})
    return result


def gdl_thickness_um(profile_rows):
    """Recover full cell-centred GDL thickness, including both half-cells."""
    z = np.unique([float(r["z_um"]) for r in profile_rows])
    if len(z) < 2 or not np.allclose(np.diff(z), z[1]-z[0]):
        raise ValueError("Expected saved uniformly spaced GDL layers")
    thickness = float(z[-1]-z[0]+z[1]-z[0])
    if not np.isclose(z[0], (z[1]-z[0])/2):
        raise ValueError("Expected GDL origin at z=0 for z/d_GDL")
    return thickness


def plot_through_plane_rh_swapped(folder):
    """Save an axis-swapped 01b view from the existing profile CSV only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(folder)
    rows = _csv_rows(folder / "through_plane_RH_profiles.csv")
    thickness = gdl_thickness_um(rows)
    colors = {REGIONS[0]: "#275675", "UnderChannelsCombined": "#BA6C26", REGIONS[1]: "#14837B", REGIONS[2]: "#8D4E72"}
    labels = {REGIONS[0]: "Entire under rib", "UnderChannelsCombined": "Under channels", REGIONS[1]: "Under groove footprints", REGIONS[2]: "Remaining solid rib"}
    styles = {CASES[0]: "--", CASES[1]: "-"}
    with plt.rc_context({"font.size": 10, "axes.facecolor": "white", "figure.facecolor": "white"}):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), layout="constrained")
        for ax, regions, title in zip(axes, ((REGIONS[0], "UnderChannelsCombined"), REGIONS[1:]), ("A  Under rib and under channels", "B  Groove footprints and remaining solid rib")):
            for region in regions:
                for name in CASES:
                    selected = sorted((r for r in rows if r["region"] == region and r["case_id"] == name), key=lambda r: float(r["z_um"]))
                    ax.plot([float(r["z_um"])/thickness for r in selected], [float(r["mean_RH_percent"]) for r in selected], color=colors[region], ls=styles[name], marker="o", ms=3, label=f"{labels[region]} / {name}")
            ax.axhline(100, color="0.45", lw=1, ls=":")
            ax.set(xlabel=r"$z/\delta_{\mathrm{GDL}}$ [-] (CL side → BPP side)", ylabel="Volume-weighted RH [%]", xlim=(0, 1), title=title)
            ax.set_xticks(np.linspace(0, 1, 6))
            ax.legend(fontsize=8, loc="best")
        fig.suptitle("G2d-S: through-plane RH from saved GDL fields")
        path = folder / "01b_through_plane_RH_by_region.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
    return path


def plot_results(tp, lateral, regional, spatial, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {REGIONS[0]: "#275675", "UnderChannelsCombined": "#BA6C26", REGIONS[1]: "#14837B", REGIONS[2]: "#8D4E72"}
    styles = {CASES[0]: "--", CASES[1]: "-"}
    labels = {REGIONS[0]: "Entire under rib", "UnderChannelsCombined": "Under channels", REGIONS[1]: "Under groove footprints", REGIONS[2]: "Remaining solid rib"}
    thickness = gdl_thickness_um(tp)
    paths = []
    with plt.rc_context({"font.size": 10, "axes.facecolor": "white", "figure.facecolor": "white"}):
        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), layout="constrained")
        for ax, regions, title in zip(axes, ((REGIONS[0], "UnderChannelsCombined"), REGIONS[1:]), ("A  Under rib and under channels", "B  Groove footprints and remaining solid rib")):
            for r in regions:
                for n in CASES:
                    rows = [v for v in tp if v["region"] == r and v["case_id"] == n]
                    ax.plot([v["mean_RH_percent"] for v in rows], [v["z_um"]/thickness for v in rows], color=colors[r], ls=styles[n], marker="o", ms=3, label=f"{labels[r]} / {n}")
            ax.axvline(100, color="0.45", lw=1, ls=":")
            ax.set(xlabel="Volume-weighted RH [%]", ylabel=r"$z/\delta_{\mathrm{GDL}}$ [-] (CL below, BPP above)", ylim=(0, 1), title=title)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.legend(fontsize=8, loc="best")
        fig.suptitle("G2d-S: through-plane RH from saved GDL fields")
        path = folder / FIGURES[0]; fig.savefig(path, dpi=180); plt.close(fig); paths.append(path)

        differences = paired_lateral_differences(lateral)
        _write_csv(folder / "channel_rib_channel_delta_RH_pp.csv", differences)
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8), layout="constrained", sharex="col", gridspec_kw={"height_ratios": [3, 1]})
        all_values = [r["mean_RH_percent"] for r in lateral] + [100]
        limits = (min(all_values) - 4, max(all_values) + 9)
        y0, y1 = np.asarray(spatial["rib_y_bounds_m"]) * 1e6
        start, end = np.asarray(spatial["domain_y_bounds_m"]) * 1e6
        dmax = max(abs(r["delta_RH_pp"]) for r in differences)
        dlimit = max(dmax * 1.12, 1e-6)
        for ax, dax, layer, title in zip(axes[0], axes[1], ("CL_side", "Top_GDL"), ("A  CL-side GDL: z = 20 µm", "B  Top GDL: z = 300 µm")):
            layer_z = {float(r["z_um"]) for r in lateral if r["layer"] == layer}
            if len(layer_z) != 1:
                raise ValueError("Expected one saved z coordinate per lateral layer")
            title = ("A  CL-side GDL" if layer == "CL_side" else "B  Top GDL") + f": $z/\\delta_{{\\mathrm{{GDL}}}}$ = {next(iter(layer_z))/thickness:.4f} [-]"
            ax.axvspan(y0, y1, color="#EDF1F4", zorder=0)
            for n, color in zip(CASES, ("#275675", "#C66336")):
                rows = [v for v in lateral if v["layer"] == layer and v["case_id"] == n]
                ax.plot([v["y_um"] for v in rows], [v["mean_RH_percent"] for v in rows], color=color, ls=styles[n], marker="o", ms=3, label=n)
            for y in (y0, y1): ax.axvline(y, color="0.5", lw=.8, ls="--")
            ax.axhline(100, color="0.45", lw=1, ls=":")
            ax.set(ylabel="Volume-weighted RH [%]", xlim=(start, end), ylim=limits, title=title)
            for center, label in (((start+y0)/2, "Channel 1"), ((y0+y1)/2, "Rib"), ((y1+end)/2, "Channel 2")):
                ax.text(center, .97, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9)
            ax.legend(loc="lower center")
            rows = [r for r in differences if r["layer"] == layer]
            dax.axvspan(y0, y1, color="#EDF1F4", zorder=0)
            for y in (y0, y1): dax.axvline(y, color="0.5", lw=.8, ls="--")
            dax.axhline(0, color="0.35", lw=.9)
            dax.plot([r["y_um"] for r in rows], [r["delta_RH_pp"] for r in rows], color="#493e75", marker="o", ms=3)
            dax.set(xlabel="Across channel–rib–channel: y [µm]", ylabel="ΔRH [pp]", ylim=(-dlimit, dlimit), xlim=(start, end))
            dax.set_xticks(np.arange(0, 1201, 120))
        fig.suptitle("G2d-S: average along x at fixed z")
        path = folder / FIGURES[1]; fig.savefig(path, dpi=180); plt.close(fig); paths.append(path)

        fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), layout="constrained")
        x = np.arange(3)
        ticklabels = ("R1\nEntire under rib", "R2\nUnder groove\nfootprints", "R3\nRemaining\nsolid rib")
        for ax, stem, delta, ylabel, title in (
            (axes[0], "mean_RH_dimensionless", "delta_RH_percentage_points", "Volume-weighted mean RH [%]", "A  Regional RH"),
            (axes[1], "supersaturated_volume_fraction_dimensionless", "delta_supersaturated_volume_fraction_percentage_points", "Predicted supersaturated GDL pore-volume fraction (RH > 1) [%]", "B  Dry-model RH > 1")):
            for offset, prefix, name, color in ((-.18, "flat", CASES[0], "#275675"), (.18, "grooved", CASES[1], "#C66336")):
                ax.bar(x+offset, [100 * r[f"{prefix}_{stem}"] for r in regional], width=.34, color=color, label=name)
            high = max(100 * r[f"{c}_{stem}"] for r in regional for c in ("flat", "grooved"))
            for j, r in enumerate(regional):
                top = max(100 * r[f"{c}_{stem}"] for c in ("flat", "grooved"))
                label_y = min(top + .035*high, 97) if ax is axes[1] else top + .035*high
                ax.text(j, label_y, f"Δ {r[delta]:+.2f} pp", ha="center", va="top" if label_y < top else "bottom", fontsize=10)
            ax.set(xticks=x, xticklabels=ticklabels, ylabel=ylabel, ylim=(0, 100 if ax is axes[1] else high*1.25), title=title)
            if ax is axes[1]: ax.set_yticks(np.arange(0, 101, 20))
            ax.legend(loc="lower right" if ax is axes[1] else "upper right")
        fig.suptitle("G2d-S: R1 combines R2 and R3 using their effective pore volumes")
        fig.supxlabel("RH > 1 indicates dry-model supersaturation, not liquid-water saturation.", fontsize=10)
        path = folder / FIGURES[2]; fig.savefig(path, dpi=180); plt.close(fig); paths.append(path)
    return paths


def protected_hashes(source_dir):
    paths = set()
    for folder in (ROOT / "openpnm_project", ROOT / "configs"):
        paths.update(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    paths.update(ROOT.glob("*.ipynb"))
    paths.update(p for p in source_dir.parent.rglob("*") if p.is_file() and "spatial_rh_analysis" not in p.parts)
    return {str(p): sha256(p) for p in sorted(paths)}


def run_spatial_rh_analysis(source_dir=DEFAULT_SOURCE, output_dir=None):
    """Load frozen solutions, verify spatial statistics, and write new diagnostics."""
    source_dir = Path(source_dir).resolve()
    folder = Path(output_dir).resolve() if output_dir else source_dir / "spatial_rh_analysis"
    if folder == source_dir or source_dir in folder.parents and folder != source_dir / "spatial_rh_analysis":
        raise ValueError("Use the dedicated spatial_rh_analysis folder or an external test folder")
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Refusing to overwrite spatial outputs: {folder}")
    paths = {n: source_dir / f"{n}_coupled_dry_solution.npz" for n in CASES}
    control_csv = source_dir.parent / "gdl_top_control_areas.csv"
    summary_csv = source_dir / "g2d_case_summary.csv"
    verification_path = source_dir / "g2d_verification.json"
    sources = [*paths.values(), control_csv, summary_csv, verification_path]
    before = protected_hashes(source_dir)
    prior = json.loads(verification_path.read_text(encoding="utf-8"))
    if prior.get("status") != "PASS" or not prior.get("G2D_NONISOTHERMAL_DRY_VALIDATED"):
        raise ValueError("Saved G2d dry solution is not marked validated")
    cases = {n: load_saved_case(path) for n, path in paths.items()}
    verify_identity(*cases.values())
    spatial = build_spatial_weights(cases[CASES[1]], control_csv)
    tp, lateral, regional = evaluate(cases, spatial)
    verification = verify_results(cases, spatial, tp, lateral, regional, _csv_rows(summary_csv))
    # Preserve the original source hashes even if a file changes during analysis.
    source_records = [{"path": str(path), "sha256": before[str(path.resolve())]} for path in sources]
    folder.mkdir(parents=True, exist_ok=True)
    _write_csv(folder / "through_plane_RH_profiles.csv", tp)
    _write_csv(folder / "channel_rib_channel_RH_profiles.csv", lateral)
    _write_csv(folder / "regional_RH_summary.csv", regional)
    first = cases[CASES[0]]
    weights_rows = [{"original_GDL_pore_index": int(pid), "x_um": float(x*1e6), "y_um": float(y*1e6), "z_um": float(z*1e6),
                     "pore_volume_m3": float(v), "rib_fraction_dimensionless": float(fr),
                     "groove_fraction_of_rib_dimensionless": float(fg), "solid_fraction_of_rib_dimensionless": float(fs),
                     "effective_under_groove_volume_m3": float(v*fr*fg), "effective_solid_rib_volume_m3": float(v*fr*fs)}
                    for pid, (x, y, z), v, fr, fg, fs in zip(first["original_pore_index"], first["coords"], first["pore_volume_m3"], spatial["rib_fraction"], spatial["groove_fraction"], spatial["solid_fraction"])]
    _write_csv(folder / "spatial_footprint_weights.csv", weights_rows)
    figures = plot_results(tp, lateral, regional, spatial, folder)
    manifest = {"stage": "G2d-S", "source_files": source_records,
                "geometry_authority": "Saved NPZ vapor/thermal groove metadata and G1 gdl_top_control_areas.csv; no geometry regeneration",
                "groove_footprints_xy_m": spatial["footprints_xy_m"], "GDL_nodes_only": 1920,
                "protected_files_before": before, "existing_G2d_flags": prior}
    _write_json(folder / "spatial_rh_source_manifest.json", manifest)
    methodology = """# G2d-S spatial RH analysis

Only saved C0_Flat and C3_Open50 RH arrays are used, unchanged and unclipped.
No Fourier, Fickian, capillary, phase-change, or hydraulic solution is run.
Only the original 1,920 GDL pores enter statistics. Coordinates, original
indices, volumes and source/top/rib labels must match exactly between cases.

## Spatial partition

The saved G1 top-control-area table verifies rectangles centred on saved top
GDL pore coordinates, extending half the saved structured mesh spacing in XY.
Groove rectangles come from the saved G2d G1/G2a geometry metadata, with the
saved thermal segment footprints checked against their aggregate areas.
Exact rectangular intersections give f_groove=A_overlap/A_rib_cell and
f_solid=1-f_groove within the rib. These fractions extend to every GDL layer
by matching XY columns. Effective weights are V*f_rib*f_groove or
V*f_rib*f_solid. This is an effective partition, not individual pore shapes.
The same spatial partition is applied to the flat case as corresponding areas.
The projected groove area is 25% of rib area. Heterogeneous pore volumes need
not yield a 25% effective volume fraction. Gas accessibility 0.50 is never
applied to these spatial weights. Groove and mouth storage are excluded.

## Statistics and units

Mean RH=sum(w*RH)/sum(w). Supersaturated fraction=sum(w*(RH>1))/sum(w).
Saved RH is dimensionless. Plot values in percent are 100*RH, without clipping.
Differences are grooved minus flat; percentage-point differences are 100*delta.
Supersaturation indicates a dry predicted field above equilibrium saturation.
It is not condensed water amount, condensation rate or liquid saturation.

TP curves average each region separately at each of eight z layers. Channel 1
and Channel 2 remain separate in CSV, with a combined curve in the plot.
Lateral profiles average pore-volume weights over x at fixed y and fixed z,
using the CL-side and top layers independently, never a thickness average.
R1 is the volume-weighted combination of R2 and R3, not an independent area.

## Verification scope

Saved G2d validation flags are read as prior evidence, never changed or rerun.
Reference RH values are independent acceptance checks, not calculation inputs.
Source hashes before/after establish preservation. New tests guard solver and
geometry entry points while running this post-processing on saved arrays.
No new multiphase or quantitative-readiness claim is made. Stop after G2d-S.
"""
    (folder / "spatial_rh_methodology.md").write_text(methodology, encoding="utf-8")
    after = protected_hashes(source_dir)
    changed = [path for path, digest in before.items() if after.get(path) != digest]
    verification["checks"]["V10_protected_files_unchanged"] = not changed
    verification["protected_file_count"] = len(before)
    verification["changed_protected_files"] = changed
    verification["solver_calls_in_analysis"] = 0
    verification["solver_isolation_basis"] = "Array-only implementation; guarded execution and AST checks in dedicated tests"
    verification["status"] = "PASS" if not changed else "FAIL"
    _write_json(folder / "spatial_rh_verification.json", verification)
    if changed:
        raise RuntimeError(f"Protected files changed: {changed}")
    return {"output_dir": folder, "figures": figures, "regional_summary": regional,
            "through_plane_profiles": tp, "channel_rib_channel_profiles": lateral, "verification": verification}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-once", action="store_true", help="Post-process saved G2d fields without running solvers")
    args = parser.parse_args(argv)
    if not args.run_once:
        parser.print_help()
        return 0
    result = run_spatial_rh_analysis()
    print("G2d-S PASS:", result["output_dir"])
    for row in result["regional_summary"]:
        print(f"{row['region']}: flat={row['flat_mean_RH_dimensionless']:.15g}, grooved={row['grooved_mean_RH_dimensionless']:.15g}, delta={row['delta_RH_percentage_points']:+.8f} pp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
