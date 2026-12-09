"""Figure 12: discrete seed-cluster topology; no liquid-saturation field."""
from pathlib import Path
import csv
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL


def load_reduced_liquid_state_exports(output_dir):
    """Reconstruct plotting inputs from the stored tables; no model/solver calls."""
    folder = Path(output_dir)
    summary = json.loads((folder/"reduced_liquid_cluster_state_summary.json").read_text(encoding="utf-8"))
    with (folder/"reduced_liquid_cluster_pores.csv").open(encoding="utf-8", newline="") as stream:
        pores = list(csv.DictReader(stream))
    with (folder/"reduced_liquid_cluster_throats.csv").open(encoding="utf-8", newline="") as stream:
        throats = list(csv.DictReader(stream))
    class ExportedNetwork(dict):
        @property
        def Np(self): return len(self["pore.coords"])
        @property
        def Nt(self): return len(self["throat.conns"])
    pn = ExportedNetwork({
        "pore.coords": np.array([[float(r[k]) for k in ("x_m", "y_m", "z_m")] for r in pores]),
        "throat.conns": np.array([[int(r[k]) for k in ("pore_i", "pore_j")] for r in throats], dtype=int).reshape(-1, 2),
        "pore.diameter": np.array([float(r["diameter_m"]) for r in pores]),
        "throat.diameter": np.array([float(r["diameter_m"]) for r in throats]),
    })
    state = {"diagnostics": summary, "clusters": summary["clusters"], "schema": summary["schema"],
             "version": summary["version"], "identity_policy": summary["identity_policy"], "next_cluster_id": summary["next_cluster_id"]}
    for rows, prefix in ((pores, "pore."), (throats, "throat.")):
        if not rows: continue
        for key in rows[0]:
            if key.startswith(prefix):
                state[key] = np.array([int(r[key]) if key.endswith("_id") else r[key].lower() in ("true", "1") for r in rows])
    g = summary["geometry"]; shape = summary["network_shape"]
    spacing = summary.get("provenance", {}).get("network_spacing_m", {})
    dy = spacing.get("y") or (g["channel_width_m"]+g["rib_width_m"])/shape[1]
    dz = spacing.get("z") or g["gdl_thickness_m"]/shape[2]
    return {"reduced_liquid_state": state, "geometry": g, "output_dir": folder,
            "case_bundle": {"network": pn, "meta": {"geometry": g, "resolved_geometry": {"dy_m": dy, "dz_m": dz}}}}


def _structured_pore_layers(result):
    """Group actual structured-grid centers using existing spacing and roundoff tolerance."""
    z = np.asarray(result["case_bundle"]["network"]["pore.coords"], dtype=float)[:, 2]
    dz = float(result["case_bundle"]["meta"]["resolved_geometry"]["dz_m"])
    if not z.size or not np.all(np.isfinite(z)) or not np.isfinite(dz) or dz <= 0:
        raise ValueError("Seed layer plots require finite coordinates and positive structured dz")
    indices = np.rint((z-z.min())/dz).astype(int)
    tolerance = max(TOL.coordinate_direction_m, abs(dz)*TOL.geometry_area_relative)
    if np.any(np.abs(z-(z.min()+indices*dz)) > tolerance):
        raise ValueError("Pore centers do not match the stored structured through-plane spacing")
    return [(float(np.mean(z[indices == k])*1e6), indices == k) for k in np.unique(indices)]


def reduced_liquid_layer_statistics(result):
    """Count exported/stored discrete classes, without reclassifying wet topology."""
    pn, state = result["case_bundle"]["network"], result["reduced_liquid_state"]
    xyz = np.asarray(pn["pore.coords"])
    g = result["geometry"]
    left = g["channel_left_width_m"]
    right = left + g["rib_width_m"]
    regions = {"left_half_channel": xyz[:, 1] < left,
               "rib": (xyz[:, 1] >= left) & (xyz[:, 1] < right),
               "right_half_channel": xyz[:, 1] >= right}
    seed = np.asarray(state["pore.liquid_seed"])
    interface = seed & state["pore.gas_liquid_interface"]
    internal = seed & state["pore.internal_wet"]
    def counts(mask):
        n = int(mask.sum())
        return {"pore_count": n, "seed_count": int((mask & seed).sum()),
                "seed_percentage": 100 * int((mask & seed).sum()) / n if n else 0.,
                "interface_count": int((mask & interface).sum()), "internal_count": int((mask & internal).sum())}
    return {"layers": [{"z_um": z_um, **counts(layer_mask),
                         "regions": {name: counts(mask & layer_mask) for name, mask in regions.items()}}
                        for z_um, layer_mask in _structured_pore_layers(result)],
            "regions": {name: counts(mask) for name, mask in regions.items()}}


# Primary colors encode the stored PORE CLASS, never cluster ID or rate sign.
PORE_CLASS_COLORS = {
    "non_seeded": "#BFC4CA",
    "interface": "#E69F00",
    "internal": "#0072B2",
}
SEED_CONNECTION_COLOR = "#666666"
PORE_MARKER = "o"
LEGEND_FONT_SIZE = 16
OBSOLETE_2D_FIGURE = "12b_Liquid_Cluster_State_Distribution.png"


def _stored_classes(state):
    """Use full-network Eq.16/Eq.17 masks unchanged, including in slices.

    Non-seeded includes constrained boundary pores; it is not an RH assertion.
    Interface color does not encode condensation, evaporation or rate magnitude.
    """
    seed = np.asarray(state["pore.liquid_seed"], dtype=bool)
    return {"non_seeded": ~seed,
            "interface": seed & np.asarray(state["pore.gas_liquid_interface"], dtype=bool),
            "internal": seed & np.asarray(state["pore.internal_wet"], dtype=bool)}


def seed_class_legend(fig, *, connections=False, top=.88):
    """One legend, exact face colors and filled-circle symbols in every view."""
    handles = [Line2D([], [], linestyle="", marker=PORE_MARKER, markersize=11,
                      markerfacecolor=PORE_CLASS_COLORS[key], markeredgecolor="none", label=label)
               for key, label in (("non_seeded", "Non-seeded pore"),
                                  ("interface", "Gas-accessible interface seed"),
                                  ("internal", "Internal seed"))]
    if connections:
        handles.append(Line2D([], [], color=SEED_CONNECTION_COLOR, linewidth=1,
                              label="Provisional seed connection"))
    return fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, top),
                      ncol=2 if connections else 3, fontsize=LEGEND_FONT_SIZE,
                      frameon=False, handletextpad=.7, columnspacing=2, labelspacing=.6)


def _draw_classes(ax, coordinates, classes, *, selected=None, sizes=None, three_d=False):
    selected = np.ones(len(coordinates), dtype=bool) if selected is None else selected
    sizes = sizes or {"non_seeded": 22, "internal": 36, "interface": 36}
    # Draw interface last, but do not infer a new interface from visible neighbours.
    for key in ("non_seeded", "internal", "interface"):
        mask = classes[key] & selected
        kwargs = {"depthshade": False} if three_d else {"zorder": 3}
        ax.scatter(*coordinates[mask].T, s=sizes[key], c=PORE_CLASS_COLORS[key],
                   marker=PORE_MARKER, edgecolors="none", linewidths=0, alpha=1., **kwargs)


def _cluster_labels(ax, coordinates, state, *, selected=None, three_d=False):
    """Secondary encoding for multiple clusters: explicit C<ID> text labels.

    Primary class colors remain unchanged. Single-cluster IDs are in the summary.
    """
    ids = np.asarray(state["pore.liquid_cluster_id"])
    unique = np.unique(ids[ids >= 0])
    if unique.size <= 1:
        return
    selected = np.ones(len(ids), dtype=bool) if selected is None else selected
    for cluster_id in unique:
        mask = selected & (ids == cluster_id)
        if not mask.any():
            continue
        position = coordinates[mask].mean(axis=0)
        ax.text(*position, f"C{cluster_id}", fontsize=12, ha="center", color="#222222",
                bbox={"facecolor": "white", "edgecolor": "#777777", "alpha": .9, "pad": 1})


def _summary(fig, state, classes, *, y=.915):
    ids = np.asarray(state["pore.liquid_cluster_id"])
    unique = np.unique(ids[ids >= 0])
    n = len(unique)
    fig.text(.5, y,
             f"{int(np.asarray(state['pore.liquid_seed']).sum())} seeds | "
             f"{int(classes['interface'].sum())} interface | {int(classes['internal'].sum())} internal | "
             f"{n} provisional cluster{'s' if n != 1 else ''}", ha="center", fontsize=14)
    identity = "Cluster ID: " + (str(unique[0]) if n == 1 else ", ".join(f"C{i}" for i in unique)) if n else "No accepted seeds — zero clusters"
    fig.text(.5, .075, identity, ha="center", fontsize=13)
    fig.text(.5, .035, "Seed connectivity does not represent physical liquid connectivity or saturation.",
             ha="center", fontsize=13)


def _decorate_seed_yz(ax, result, *, small=False):
    # Reuse the established geometry/BC positions, with neutral boundary styling
    # so the channel bars cannot be mistaken for internal (blue) seed pores.
    from .coupled_physics_2d import _decorate
    _decorate(ax, {"meta": result["case_bundle"]["meta"]})
    for line in ax.lines:
        line.set_color("#555555")
    for text in ax.texts:
        text.set_fontsize(10 if small else 12)
    ax.tick_params(labelsize=11 if small else 12)
    ax.xaxis.label.set_size(12)
    ax.yaxis.label.set_size(12)


def _plot_3d_state(result, output_dir):
    pn, state = result["case_bundle"]["network"], result["reduced_liquid_state"]
    xyz = np.asarray(pn["pore.coords"]) * 1e6
    conns = np.asarray(pn["throat.conns"])
    classes = _stored_classes(state)
    g = result["geometry"]
    length = g["channel_length_m"] * 1e6
    width = (g["channel_width_m"] + g["rib_width_m"]) * 1e6
    height = g["gdl_thickness_m"] * 1e6
    left = g["channel_left_width_m"] * 1e6
    right = left + g["rib_width_m"] * 1e6

    fig = plt.figure(figsize=(16, 8))
    fig.suptitle("Figure 12a – Nucleation-seed topology (3D reference)", fontsize=19, y=.985)
    _summary(fig, state, classes)
    seed_class_legend(fig, connections=True, top=.89)
    ax = fig.add_axes([.005, .14, .55, .60], projection="3d")
    _draw_classes(ax, xyz, classes, three_d=True,
                  sizes={"non_seeded": 3, "internal": 9, "interface": 14})
    _cluster_labels(ax, xyz, state, three_d=True)
    ax.plot([0, length, length, 0, 0], [0, 0, width, width, 0], [0]*5, color="#444444", lw=1.6)
    for label, y in (("½ channel", left/2), ("Rib", (left+right)/2), ("½ channel", (right+width)/2)):
        ax.text(0, y, height+12, label, fontsize=11, color="#333333")
    ax.set(xlim=(0, length), ylim=(0, width), zlim=(0, height), xlabel="Channel x [µm]", ylabel="Lateral y [µm]", zlabel="Thickness z [µm]")
    ax.set_box_aspect((1, 1, .5)); ax.view_init(elev=27, azim=-58); ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis): axis.pane.fill = False
    ax.set_title(f"Complete network · {pn.Np} actual pores", fontsize=14, pad=2)

    detail = fig.add_axes([.635, .28, .345, .36])
    x_values = np.unique(xyz[:, 0]); x_mid = x_values[len(x_values)//2]
    selected = xyz[:, 0] == x_mid
    _decorate_seed_yz(detail, result, small=True)
    edges = np.asarray(state["throat.liquid_seed_connection"], dtype=bool) & selected[conns[:, 0]] & selected[conns[:, 1]]
    detail.add_collection(LineCollection(xyz[conns[edges]][:, :, 1:], colors=SEED_CONNECTION_COLOR,
                                         linewidths=.8, zorder=1))
    _draw_classes(detail, xyz[:, 1:], classes, selected=selected,
                  sizes={"non_seeded": 27, "internal": 39, "interface": 39})
    _cluster_labels(detail, xyz[:, 1:], state, selected=selected)
    detail.set_title(f"Explicit subset: x = {x_mid:g} µm\n{int(selected.sum())} pores · {int(edges.sum())} seed connections",
                     fontsize=13, pad=32)
    fig.text(.29, .135, "Neutral outline at z = 0: external CL/GDL source boundary", ha="center", fontsize=12)
    fig.text(.805, .20, "Source boundary at z = 0; CL is not modeled", ha="center", fontsize=11)
    first = Path(output_dir)/"12a_Liquid_Cluster_State_Pore_Level.png"
    fig.savefig(first, dpi=300); plt.close(fig)

    stats = reduced_liquid_layer_statistics(result)
    groups = _structured_pore_layers(result)
    layers = [z for z, _ in groups]; columns = min(4, len(layers)); rows = int(np.ceil(len(layers)/columns))
    fig, axes = plt.subplots(rows, columns, figsize=(16, 4*rows+1.5), squeeze=False, sharex=True, sharey=True)
    fig.suptitle("Figure 12b – Layer-resolved nucleation-seed topology (3D reference)", fontsize=19, y=.985)
    _summary(fig, state, classes, y=.925)
    seed_class_legend(fig, top=.91)
    for k, (z, record) in enumerate(zip(layers, stats["layers"])):
        a = axes.ravel()[k]; mask = groups[k][1]
        # Neutral boundaries indicate the half-channel / rib / half-channel footprint.
        for y in (left, right): a.axhline(y, color="#555555", ls="--", lw=.9, zorder=0)
        _draw_classes(a, xyz[:, :2], classes, selected=mask,
                      sizes={"non_seeded": 12, "internal": 17, "interface": 17})
        _cluster_labels(a, xyz[:, :2], state, selected=mask)
        a.set(xlim=(0, length), ylim=(0, width), aspect="equal")
        a.set_title(f"z = {z:g} µm · {record['seed_count']}/{record['pore_count']} seeds ({record['seed_percentage']:.1f}%)\n"
                    f"Interface {record['interface_count']} · internal {record['internal_count']}", fontsize=12)
        a.set_yticks([0, left, right, width]); a.set_xticks([0, length/2, length]); a.tick_params(labelsize=10)
        if k//columns == rows-1: a.set_xlabel("Channel x [µm]", fontsize=12)
        if k % columns == 0: a.set_ylabel("Lateral y [µm]", fontsize=12)
    for a in axes.ravel()[len(layers):]: a.set_visible(False)
    fig.text(.5, .83, "Dashed boundaries: ½ channel | rib | ½ channel (lateral y). All actual pore layers; no interpolation.",
             ha="center", fontsize=12)
    fig.subplots_adjust(left=.055, right=.985, bottom=.16, top=.78, wspace=.16, hspace=.36)
    second = Path(output_dir)/"12b_Liquid_Cluster_State_Overview.png"
    fig.savefig(second, dpi=300); plt.close(fig)
    third = plot_reduced_through_plane_seed_distribution(result, output_dir)
    return [first, second, third]


def through_plane_seed_distribution_data(result):
    """Pore-number percentages from full-network stored classifications, not volume."""
    records = []
    for layer in reduced_liquid_layer_statistics(result)["layers"]:
        total = layer["pore_count"]
        if layer["internal_count"] + layer["interface_count"] != layer["seed_count"]:
            raise ValueError("Stored seed classifications do not partition the accepted seed mask")
        record = {**layer, "nonseeded_count": total-layer["seed_count"]}
        for key in ("internal", "interface", "nonseeded"):
            record[f"f_{key}"] = 100. * record[f"{key}_count"]/total
        record["f_seed"] = record["f_internal"] + record["f_interface"]
        records.append(record)
    return records


def plot_reduced_through_plane_seed_distribution(result, output_dir):
    """Figure 12c: actual z layers, pore-number percentages and total-seed labels."""
    xyz = np.asarray(result["case_bundle"]["network"]["pore.coords"])
    if np.unique(xyz[:, 0]).size <= 1:
        raise ValueError("Figure 12c is a global 3D diagnostic; no separate 2D chart is generated")
    layers = through_plane_seed_distribution_data(result)
    z = np.array([r["z_um"] for r in layers])
    dz_um = float(result["case_bundle"]["meta"]["resolved_geometry"]["dz_m"])*1e6
    upper_um = float(result["geometry"]["gdl_thickness_m"])*1e6
    fig, ax = plt.subplots(figsize=(12, 7.6))
    fig.subplots_adjust(left=.11, right=.78, bottom=.22, top=.76)
    left = np.zeros(len(layers))
    for key in ("internal", "interface", "nonseeded"):
        values = np.array([r[f"f_{key}"] for r in layers])
        color = PORE_CLASS_COLORS["non_seeded" if key == "nonseeded" else key]
        ax.barh(z, values, height=.65*dz_um, left=left, color=color, edgecolor="none")
        left = left + values
    ax.set(xlim=(0, 100), ylim=(0, upper_um), xlabel="Pore-number fraction within layer [%]",
           ylabel="Pore-center through-plane z [µm]")
    ax.set_yticks(z, labels=[f"{v:g}" for v in z]); ax.set_xticks(np.arange(0, 101, 20))
    ax.tick_params(labelsize=12); ax.xaxis.label.set_size(14); ax.yaxis.label.set_size(14)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="#555555", linewidth=1)
    ax.axhline(upper_um, color="#555555", linewidth=1)
    ax.text(1.035, 1.025, "Total seeds", transform=ax.transAxes, ha="left", fontsize=14)
    for record in layers:
        ax.text(1.035, record["z_um"], f"{record['f_seed']:.1f}%", transform=ax.get_yaxis_transform(),
                ha="left", va="center", fontsize=14, clip_on=False)
    fig.suptitle("Figure 12c – Through-plane seed distribution (3D)", fontsize=19, y=.98)
    totals = sorted({r["pore_count"] for r in layers})
    per_layer = f"{totals[0]} pores per layer" if len(totals) == 1 else "Layer totals from stored pore coordinates"
    fig.text(.5, .92, f"{len(layers)} actual layers · {per_layer}", ha="center", fontsize=14)
    seed_class_legend(fig, connections=False, top=.89)
    fig.text(.5, .12, f"CL/GDL source boundary: z = 0 µm · Upper surface: z = {upper_um:g} µm", ha="center", fontsize=13)
    fig.text(.5, .055, "Pore-number fractions, not volumetric liquid saturation.", ha="center", fontsize=14)
    folder = Path(output_dir); folder.mkdir(parents=True, exist_ok=True)
    path = folder/"12c_Through_Plane_Seed_Distribution.png"
    fig.savefig(path, dpi=300); plt.close(fig)
    return path


def plot_reduced_liquid_state(result, output_dir):
    """Render three complementary 3D views or the single retained 2D view."""
    state = result["reduced_liquid_state"]
    if state is None:
        return []
    pn = result["case_bundle"]["network"]
    folder = Path(output_dir); folder.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(pn["pore.coords"]) * 1e6
    if np.unique(xyz[:, 0]).size > 1:
        return _plot_3d_state(result, folder)
    # Exact active-output cleanup only. Archived folders are never searched.
    obsolete = folder/OBSOLETE_2D_FIGURE
    if obsolete.is_file(): obsolete.unlink()
    classes = _stored_classes(state)
    conns = np.asarray(pn["throat.conns"])
    connections = np.asarray(state["throat.liquid_seed_connection"], dtype=bool)
    fig = plt.figure(figsize=(13, 6.8))
    fig.suptitle("Figure 12a – Nucleation-seed topology (2D reference)", fontsize=19, y=.985)
    _summary(fig, state, classes, y=.90)
    seed_class_legend(fig, connections=True, top=.845)
    ax = fig.add_axes([.075, .23, .90, .48])
    _decorate_seed_yz(ax, result)
    ax.add_collection(LineCollection(xyz[conns[connections]][:, :, 1:], colors=SEED_CONNECTION_COLOR,
                                     linewidths=.8, zorder=1))
    _draw_classes(ax, xyz[:, 1:], classes, sizes={"non_seeded": 27, "internal": 40, "interface": 40})
    _cluster_labels(ax, xyz[:, 1:], state)
    fig.text(.5, .125, "Bottom z = 0: external CL/GDL source boundary (CL is not modeled)", ha="center", fontsize=12)
    path = folder/"12a_Liquid_Cluster_State_Pore_Level.png"
    fig.savefig(path, dpi=300); plt.close(fig)
    return [path]
