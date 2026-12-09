"""Figure 16 from exported Eq. (18) arrays and analytical fixture records."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
import numpy as np

FIGURE_A = "16a_Independent_Nucleus_Accumulation_Rates.png"
FIGURE_B = "16b_Cluster_Resolved_Phase_Change_Balance.png"


def plot_nucleus_rates(summary, arrays, folder):
    coords = arrays["coords"] * 1e6
    q = arrays["q"] * 1e12
    active = arrays["active"] & (arrays["identity_kind"] == "independent_nucleus")
    released = arrays["initial"] & ~active
    levels = np.unique(coords[:,0])
    x = levels[len(levels)//2]
    section = coords[:,0] == x
    positive = section & active & (q > 0)
    zero = section & active & (q == 0)
    numerical_negative = section & active & (q < 0)
    fig, (map_ax, layer_ax) = plt.subplots(1,2,figsize=(12,5.25),width_ratios=[2.45,1],
                                         layout="constrained")
    y,z = coords[:,1:].T
    for mask, color, size in ((section & ~released & ~active,"#d1d5db",7),(section & released,"#71798a",10)):
        map_ax.scatter(y[mask],z[mask],c=color,s=size,linewidths=0)
    norm = Normalize(0,max(float(q[active].max(initial=0)),np.finfo(float).eps))
    points = map_ax.scatter(y[positive],z[positive],c=q[positive],s=22,cmap="viridis",norm=norm,linewidths=0)
    map_ax.scatter(y[zero],z[zero],facecolors="none",edgecolors="#417e58",s=28)
    map_ax.scatter(y[numerical_negative],z[numerical_negative],c="#417e58",marker="x",s=20)
    # A horizontal colorbar leaves the section labels and true aspect intact.
    bar = fig.colorbar(points,ax=map_ax,orientation="horizontal",shrink=.82,pad=.12)
    bar.set_label("Local nucleus gain [pmol/s] · scale for this reference")
    map_ax.set(xlabel="Lateral y [µm]",ylabel="Through-plane z [µm]",aspect="equal",
               title="Central y–z slice at x = %.0f µm" % x if levels.size > 1 else "Full 2D y–z section")
    legend = [("Other gas pores","#d1d5db","o"),("Released initial sites","#71798a","o"),
              ("Active nuclei","#28978e","o")]
    if np.any(zero):
        legend.append(("Exactly zero rate","#417e58","o"))
    if np.any(numerical_negative):
        legend.append(("Negative numerical residual","#417e58","x"))
    map_ax.legend(handles=[Line2D([],[],color=color,marker=marker,linestyle="",label=label)
                           for label,color,marker in legend],loc="upper center",bbox_to_anchor=(.5,1.34),
                  ncol=3,fontsize=8,frameon=False)
    layer = summary["layers"]
    positions = np.array([r["z_m"]*1e6 for r in layer])
    height = .7*min(np.diff(positions),default=1)
    layer_ax.barh(positions,[r["net_mol_per_s"]*1e12 for r in layer],height=height,color="#287d83")
    layer_ax.set(xlabel="Layer net gain [pmol/s]",ylabel="Through-plane z [µm]",
                 title="Full-volume layer sums" if len(levels)>1 else "Full-section layer sums")
    layer_ax.grid(axis="x",alpha=.22)
    stats = summary["rate_quantiles_mol_per_s"]
    span = (" · median %.3g · range %.3g to %.3g pmol/s" %
            tuple(stats[k]*1e12 for k in ("median","min","max"))) if stats else ""
    fig.suptitle("16a · Independent nucleus accumulation rates\n"
                 f"{summary['active_nucleus_count']} active nuclei · total {summary['domain']['net_mol_per_s']*1e12:.4g} pmol/s"
                 + span + "\n0 finite physical clusters · 0 m³ stored liquid",fontsize=12)
    path = Path(folder)/FIGURE_A
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=180)
    plt.close(fig)
    return path


def plot_analytical_balance(fixture, folder):
    fig,(topology, rates) = plt.subplots(1,2,figsize=(12,5.6),width_ratios=[1.55,1],layout="constrained")
    rows = sorted(fixture["records"],key=lambda row:min(row["interface_ids"]))
    colors = ("#0072b2","#d55e00","#7d5ba1","#009e73")
    ports = {}
    labels = []
    for i,(row,color) in enumerate(zip(rows,colors)):
        y = 3-i
        ids = row["interface_ids"]
        label = ("Owner " if row["identity_kind"]=="physical_owner" else "Nucleus ")+str(row["identity_id"])
        labels.append(label)
        topology.text(-.7,y,label,ha="right",va="center",color=color)
        for x,p in enumerate(ids):
            ports[p] = (x,y,color)
            topology.plot([x,x],[y,y-.27],color="#a1a1aa",lw=1)
            topology.scatter(x,y-.27,s=13,color="#bfc4ca")
            topology.scatter(x,y,s=235,facecolors=color if i<3 else "white",edgecolors=color,zorder=3)
            topology.text(x,y,f"p{p}",color="white" if i<3 else color,ha="center",va="center",fontsize=8,zorder=4)
            topology.text(x,y+.22,f"{fixture['q'][p]*1e12:+g}",ha="center",fontsize=9)
    for a,b in fixture["through_contacts"]:
        x,y,color = ports[a]
        xx,yy,_ = ports[b]
        topology.plot([x,xx],[y,yy],color=color,lw=3)
    topology.set(xlim=(-2.1,4.55),ylim=(-.55,3.55),
                 title="Prescribed liquid contacts and gas interfaces\nLocal signed rates [pmol/s]")
    topology.axis("off")
    levels = np.arange(len(rows))
    cond = [r["condensation_mol_per_s"]*1e12 for r in rows]
    evap = [r["evaporation_mol_per_s"]*1e12 for r in rows]
    net = [r["net_mol_per_s"]*1e12 for r in rows]
    rates.barh(levels,cond,color="#0072b2",alpha=.75,label="Condensation")
    rates.barh(levels,-np.asarray(evap),color="#d55e00",alpha=.75,label="Evaporation (shown left)")
    rates.scatter(net,levels,marker="D",c="black",s=23,label="Signed net",zorder=5)
    rates.axvline(0,color="#474747",lw=.8)
    rates.set(yticks=levels,yticklabels=labels,xlabel="Phase-change rate [pmol/s]",
              title="Eq. (18) grouped balance and rate tendency",xlim=(-8.5,13))
    rates.invert_yaxis()
    for i,value in enumerate(net):
        tendency = "growth" if value>1e-12 else "depletion" if value< -1e-12 else "balanced"
        rates.text(12.7,i,f"{value:+g} · {tendency}",ha="right",va="bottom",fontsize=8)
    rates.legend(loc="upper center",bbox_to_anchor=(.5,-.13),frameon=False,fontsize=8,ncol=2)
    d = fixture["domain"]
    totals = tuple(d[key]*1e12 for key in ("condensation_mol_per_s","evaporation_mol_per_s","net_mol_per_s"))
    residual = fixture["attribution_residuals"]["net_mol_per_s"]*1e12
    fig.suptitle("16b · Cluster-resolved phase-change balance\nPrescribed analytical rates · "
                 "domain gross %.0f / %.0f, net %+.0f pmol/s · attribution residual %.2g pmol/s" %
                 (*totals,residual),fontsize=12)
    path = Path(folder)/FIGURE_B
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path,dpi=180)
    plt.close(fig)
    return path


def display_cluster_mass_balance(summary, figure_a, figure_b):
    from IPython.display import display, Image, Markdown

    if not all(Path(p).is_file() for p in (figure_a,figure_b)):
        raise FileNotFoundError("Step 11 requires both Figure 16 images")
    lines = ["| Identity class | Count | Condensation [mol/s] | Evaporation [mol/s] | Net [mol/s] |",
             "|---|---:|---:|---:|---:|"]
    for name,key,count in (("Finite physical owners","physical_owner",summary["physical_cluster_count"]),
                           ("Independent nuclei","independent_nucleus",summary["active_nucleus_count"])):
        totals = summary["by_kind"][key]
        lines.append(f"| {name} | {count} | {totals['condensation_mol_per_s']:.9g} | "
                     f"{totals['evaporation_mol_per_s']:.9g} | {totals['net_mol_per_s']:.9g} |")
    residual = summary["vapor_balance"]["saved_residual_mol_per_s"]
    display(Markdown("### Step 11 · Current phase-change balance\n\n"+"\n".join(lines)+
                     f"\n\nSaved vapor residual {residual:.3g} mol/s. Physical liquid inventory 0 m³."))
    for path in (figure_a,figure_b):
        display(Image(filename=str(path),width=1000))

