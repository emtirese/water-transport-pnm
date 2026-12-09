"""Figure 18 from a validated Step 12c checkpoint and its archived parent."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


def plot_growth_event(network, parent, child, path, *, two_dimensional=False):
    """Render the stored event without solving transport or advancing inventory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = child["transition"]
    before, after = parent["state"], child["state"]
    ledger = trace["ledger"]
    leader = next(row for row in ledger if row["limiting"])
    throat_rows = [row for row in ledger if row["element"]=="throat"]
    example = min(throat_rows, key=lambda row: np.linalg.norm(
        network.coords[leader["pore_id"]] - network.coords[row["pore_id"]]), default=None)
    axes = (1, 2) if two_dimensional else (1, 0)
    coords = network.coords * 1e6
    keep = (np.ones(network.Np,dtype=bool) if two_dimensional else
            coords[:,2]==coords[leader["pore_id"],2])
    horizontal, vertical = coords[:,axes].T
    fig, panels = plt.subplots(1,3,figsize=(12,3.8),width_ratios=(1,1,1.05),layout="constrained")
    try:
        for i,(ax,state) in enumerate(zip(panels[:2],(before,after))):
            frac = state["pore.liquid_volume"]/state["pore.liquid_capacity"]
            image = ax.scatter(horizontal[keep],vertical[keep],c=frac[keep],s=9,
                               cmap="Blues",norm=Normalize(0,1),edgecolors="#bac7d0",linewidths=.23)
            p = leader["pore_id"]
            ax.scatter(horizontal[p],vertical[p],s=72,facecolors="none",edgecolors="#c24b11",linewidths=1.5)
            if example is not None:
                source,target = network.conns[example["index"]]
                if keep[source] and keep[target]:
                    ax.plot(horizontal[[source,target]],vertical[[source,target]],"--",
                            lw=1.3,color="#914c92",zorder=4)
            ax.set(title=("Archived parent","Accepted child")[i],
                   xlabel="y [µm]",ylabel=("z [µm]" if two_dimensional else "x [µm]"),aspect="equal")
        fig.colorbar(image,ax=panels[:2],orientation="horizontal",shrink=.72,pad=.02,label="Pore body fill fraction")
        labels = ["Pores","Throats"]
        delta = [sum(row["stored_delta_m3"] for row in ledger if row["element"]==e)*1e15
                 for e in ("pore","throat")]
        ax = panels[2]
        bars = ax.barh(labels,delta,color=["#2d75a6","#914c92"])
        ax.bar_label(bars,fmt="%.3g",padding=3,fontsize=9)
        ax.set_xlim(0,max(delta)*1.32)
        ax.set(xlabel="Stored event increment [pL]",title="Liquid added in the common interval")
        t0,dt = trace["before_s"],trace["interval_s"]
        dimension = "2D reference" if two_dimensional else "3D slice at z = %.3g µm" % coords[leader["pore_id"],2]
        fig.suptitle(f"Figure 18  |  Level A synchronized growth  |  {dimension}\n"
                     f"Start {t0:.9g} s · Δt = {dt:.6g} s · circled pore {leader['pore_id']} completes")
        fig.savefig(path,dpi=240)
    finally:
        plt.close(fig)
    return path

