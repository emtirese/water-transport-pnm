"""Figure 12: discrete seed-cluster topology; no liquid-saturation field."""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection


def plot_reduced_liquid_state(result, output_dir):
    """Draw two PNGs from stored state only, at actual 3D or yz pore positions."""
    state = result["reduced_liquid_state"]
    if state is None:
        return []
    pn = result["case_bundle"]["network"]
    xyz = np.asarray(pn["pore.coords"]) * 1e6
    conns = np.asarray(pn["throat.conns"])
    ids = state["pore.liquid_cluster_id"]
    seed = ids >= 0
    interface = seed & state["pore.gas_liquid_interface"]
    internal = seed & state["pore.internal_wet"]
    connections = state["throat.liquid_seed_connection"]
    count = state["diagnostics"]["cluster_count"]
    cmap = plt.get_cmap("tab20", max(count, 1))
    norm = BoundaryNorm(np.arange(max(count, 1) + 1) - .5, cmap.N)
    colors = cmap(norm(np.maximum(ids, 0)))
    is_2d = np.unique(xyz[:, 0]).size == 1
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    names = ["12a_Liquid_Cluster_State_Pore_Level.png",
             "12b_Liquid_Cluster_State_Distribution.png" if is_2d else "12b_Liquid_Cluster_State_Overview.png"]
    legend = [Line2D([], [], marker="o", ls="", color="#cccccc", label="No seed-cluster membership"),
              Line2D([], [], marker="o", ls="", color="white", markeredgecolor="black", label="Interface seed (cluster color)"),
              Line2D([], [], marker="s", ls="", color="#666666", label="Internal seed (cluster color)"),
              Line2D([], [], color="#555555", label="Wet–wet seed connection (not vapor flux)")]
    sizes = state["diagnostics"]["cluster_sizes"]
    size_text = ", ".join(f"{i}: {n}" for i, n in enumerate(sizes[:12]))
    if len(sizes) > 12:
        size_text += f", … ({len(sizes)} clusters; complete list in JSON)"
    for overview, filename in enumerate(names):
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111) if is_2d else fig.add_subplot(111, projection="3d")
        if is_2d:
            from .coupled_physics_2d import _decorate
            _decorate(ax, {"meta": result["case_bundle"]["meta"]})
            yz = xyz[:, 1:]
            if overview:
                g = result["case_bundle"]["meta"]["resolved_geometry"]
                dy, dz = g["dy_m"] * 1e6, g["dz_m"] * 1e6
                patches = [Rectangle((y-dy/2, z-dz/2), dy, dz) for y, z in yz]
                cell_colors = colors.copy()
                cell_colors[~seed] = [.92, .92, .92, 1.]
                ax.add_collection(PatchCollection(patches, facecolors=cell_colors, edgecolors="white", linewidths=.2))
                ax.scatter(*yz[interface].T, s=12, facecolors="none", edgecolors="black", linewidths=.5)
                ax.scatter(*yz[internal].T, marker="s", s=7, c=colors[internal], edgecolors="#333333", linewidths=.3)
            else:
                ax.scatter(*yz[~seed].T, s=13, c="#dddddd", linewidths=0)
                ax.add_collection(LineCollection(yz[conns[connections]], colors="#555555", linewidths=.65, alpha=.6))
                ax.scatter(*yz[interface].T, s=30, c=colors[interface], edgecolors="black", linewidths=.6)
                ax.scatter(*yz[internal].T, s=25, marker="s", c=colors[internal], edgecolors="#333333", linewidths=.4)
            ax.text(.5, -.18, "Bottom: external CL/GDL source boundary (CL is not modeled)", transform=ax.transAxes, ha="center", fontsize=9)
        else:
            ax.scatter(*xyz[~seed].T, s=2, c="#cccccc", alpha=.15, depthshade=False)
            if not overview:
                ax.add_collection3d(Line3DCollection(xyz[conns[connections]], colors="#555555", linewidths=.25, alpha=.12))
            ax.scatter(*xyz[interface].T, s=9 if overview else 14, c=colors[interface], edgecolors="black", linewidths=.25, depthshade=False)
            ax.scatter(*xyz[internal].T, s=5 if overview else 9, marker="s", c=colors[internal], alpha=.55, depthshade=False)
            ax.set(xlabel="Channel direction x [µm]", ylabel="Lateral y [µm]", zlabel="GDL thickness z [µm]")
            g = result["geometry"]
            width = (g["channel_left_width_m"]+g["rib_width_m"]+g["channel_right_width_m"])*1e6
            thickness = g["gdl_thickness_m"]*1e6
            ax.set(xlim=(0, g["channel_length_m"]*1e6), ylim=(0, width), zlim=(0, thickness))
            ax.set_box_aspect((1, 1, .45))
            ax.view_init(elev=25, azim=-55)
            for label, y in (("½ channel", g["channel_left_width_m"]*5e5),
                             ("Rib: T = T_rib", (g["channel_left_width_m"]+g["rib_width_m"]/2)*1e6),
                             ("½ channel", (width+ (g["channel_left_width_m"]+g["rib_width_m"])*1e6)/2)):
                ax.text(0, y, thickness+12, label, fontsize=8)
        if count == 0:
            ax.text2D(.5, .5, "No accepted seeds — zero clusters", transform=ax.transAxes, ha="center") if not is_2d else ax.text(.5, .5, "No accepted seeds — zero clusters", transform=ax.transAxes, ha="center")
        fig.suptitle("Figure 12" + ("b — spatial distribution" if overview else "a — pore-level state") +
                     "\nNucleation-seeded cluster topology, not physical liquid saturation", fontsize=12, y=.98)
        fig.text(.5, .035, f"Eq.16 seeds: {int(state['pore.liquid_seed'].sum())} | Clusters: {count} | Cluster ID: seed count → {size_text or 'none'}\n"
                 "No physical liquid volume, growth, invasion or elapsed pseudo-time", ha="center", fontsize=9)
        fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .91), ncol=2, fontsize=8)
        if 0 < count <= 12:
            cluster_handles = [Line2D([], [], marker="o", ls="", color=cmap(norm(i)), label=f"Cluster {i}: {sizes[i]} seeds") for i in range(count)]
            fig.legend(handles=cluster_handles, loc="upper center", bbox_to_anchor=(.5, .82),
                       ncol=min(count, 4), fontsize=8)
        fig.subplots_adjust(bottom=.22 if is_2d else .13, top=.80, left=.08, right=.95)
        path = folder / filename
        fig.savefig(path, dpi=300)
        plt.close(fig)
        paths.append(path)
    return paths
