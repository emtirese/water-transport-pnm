"""Figure 17 renderers using validated, saved first-event arrays only."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np

FILES = (
    "17a_Initial_Nucleus_Filling_Times.png",
    "17b_First_Event_Physical_Liquid_Saturation.png",
    "17c_Through_Plane_Liquid_Inventory.png",
    "17d_First_Event_Time_and_Conservation.png",
)
TEAL = "#147d83"
GOLD = "#ffb400"


def _yz(ax, xyz, mask, values, show, winners, norm, cmap):
    y,z = xyz[:,1:].T
    ax.scatter(y[mask],z[mask],s=7,c="#d2d7dd",linewidths=0)
    display = mask & show
    points = ax.scatter(y[display],z[display],c=values[display],s=20,norm=norm,cmap=cmap,linewidths=0)
    if np.any(mask & winners):
        ax.scatter(y[mask & winners],z[mask & winners],marker="o",facecolors="none",edgecolors=GOLD,s=80,linewidths=1.5)
    ax.set(xlabel="Lateral y [µm]",ylabel="Through-plane z [µm]",aspect="equal")
    return points


def _save(fig, folder, name):
    path = folder/name
    fig.savefig(path,dpi=180)
    plt.close(fig)
    return path


def plot_first_event(saved, figure_dir):
    plan, state, ledger, summary = (saved[k] for k in ("plan","state","ledger","summary"))
    folder = Path(figure_dir)
    folder.mkdir(parents=True,exist_ok=True)
    xyz = saved["coords"]*1e6
    levels = np.unique(xyz[:,0])
    x = levels[len(levels)//2]
    section = (xyz[:,0]==x)
    times = np.zeros(len(xyz))
    for row in plan["rows"]:
        if row["completion_time_s"] is not None:
            times[row["pore_id"]] = row["completion_time_s"]
    winners = np.zeros(len(xyz),bool)
    ids = [row["pore_id"] for row in plan["rows"] if row["limiting"]]
    winners[ids] = True
    stats = plan["time_statistics_s"]
    dt = plan["minimum_s"]
    long_tail = stats["max"]/stats["min"]>30
    norm = LogNorm(stats["min"],stats["max"]) if long_tail else Normalize(stats["min"],stats["max"])
    have_winner_layer = np.any(winners & ~section)
    fig,ax = plt.subplots(1,3 if have_winner_layer else 2,figsize=(13 if have_winner_layer else 11,4.7),layout="constrained")
    points = _yz(ax[0],xyz,section,times,times>0,winners,norm,"viridis")
    ax[0].set_title(f"Central slice x = {x:.0f} µm" if levels.size>1 else "Full 2D section")
    if have_winner_layer:
        z = xyz[ids[0],2]
        layer = xyz[:,2]==z
        ax[1].scatter(*xyz[layer,:2].T,s=4,color="#d2d7dd",linewidths=0)
        show = layer & (times>0)
        ax[1].scatter(*xyz[show,:2].T,c=times[show],s=13,norm=norm,cmap="viridis")
        ax[1].scatter(*xyz[winners & layer,:2].T,s=75,facecolors="none",edgecolors=GOLD,linewidths=1.8)
        ax[1].set(xlabel="Channel direction x [µm]",ylabel="Lateral y [µm]",title=f"Limiting layer z = {z:.0f} µm",aspect="equal")
    fig.colorbar(points,ax=ax[:-1].tolist(),orientation="horizontal",shrink=.75,pad=.09,
                 label="Initial fixed-rate completion estimate [s]"+(" · log scale" if long_tail else ""))
    sorted_times = np.sort(times[times>0])
    ax[-1].plot(np.arange(1,len(sorted_times)+1),sorted_times,color=TEAL)
    ax[-1].scatter(np.arange(1,len(ids)+1),sorted_times[:len(ids)],facecolors="none",edgecolors=GOLD,zorder=3)
    if long_tail:
        ax[-1].set_yscale("log")
    ax[-1].set(xlabel="Rank among active nuclei",ylabel="Initial completion estimate [s]",title="All active nuclei")
    fig.suptitle("17a · Initial nucleus filling times\n"
                 f"Minimum {dt:.6g} s · median {stats['median']:.4g} s · maximum {stats['max']:.4g} s · "
                 f"gold rings: limiting pore(s) {', '.join(map(str,ids))}",fontsize=12)
    out = [_save(fig,folder,FILES[0])]

    saturation = state["pore.liquid_saturation"]
    fig,ax = plt.subplots(1,2,figsize=(11.5,4.5),layout="constrained")
    norm = Normalize(0,1)
    if levels.size>1:
        layer = xyz[:,2]==xyz[ids[0],2]
        for j,title in enumerate(("Initially dry","First event · full active XY layer")):
            ax[j].scatter(*xyz[layer,:2].T,s=6,color="#d2d7dd",linewidths=0)
            ax[j].set(xlabel="Channel direction x [µm]",ylabel="Lateral y [µm]",title=title,aspect="equal")
        show = layer & (saturation>0)
        points = ax[1].scatter(*xyz[show,:2].T,s=17,c=saturation[show],cmap="Blues",norm=norm)
        ax[1].scatter(*xyz[layer & winners,:2].T,s=82,facecolors="none",edgecolors=GOLD,linewidths=1.7)
    else:
        _yz(ax[0],xyz,section,saturation,np.zeros(len(xyz),bool),np.zeros(len(xyz),bool),norm,"Blues")
        points = _yz(ax[1],xyz,section,saturation,saturation>0,winners,norm,"Blues")
        ax[0].set_title("Initially dry")
        ax[1].set_title("First event · full y–z section")
    fig.colorbar(points,ax=ax.tolist(),shrink=.81,label="Pore-body liquid saturation [−]")
    fig.suptitle("17b · First-event physical liquid saturation\n"
        f"t = {dt:.6g} s · {summary['physical_cluster_count']} finite owners · {summary['unfinished_count']} partial bodies · "
        f"{summary['completed_count']} full (gold) · zero throat water\nMarkers encode pore liquid fraction.",fontsize=12)
    out.append(_save(fig,folder,FILES[1]))

    layers = ledger["layers"]
    positions = np.array([r["z_m"]*1e6 for r in layers])
    height = .7*min(np.diff(positions),default=1)
    fig,ax = plt.subplots(1,2,figsize=(10,4.5),sharey=True,layout="constrained")
    for a,key,scale,label in (
            (ax[0],"liquid_m3",1e15,"Liquid volume [pL]"),
            (ax[1],"pore_body_saturation",100,"Liquid / layer pore-body capacity [%]")):
        a.barh(positions,[r[key]*scale for r in layers],height=height,color=TEAL)
        a.scatter(np.zeros_like(positions),positions,s=8,c="#525a66")
        a.set(xlabel=label)
        a.grid(axis="x",alpha=.22)
    ax[0].set_ylabel("Through-plane z [µm] · bottom source to top")
    fig.suptitle("17c · Through-plane liquid inventory\n"
                 f"Full-domain inventory {ledger['actual_m3']*1e15:.6g} pL · "
                 f"{len(layers)} actual pore layers · zero throat inventory",fontsize=12)
    out.append(_save(fig,folder,FILES[2]))

    fig,(left,right) = plt.subplots(1,2,figsize=(11.5,5),layout="constrained")
    left.plot([0,dt],[0,ledger["expected_m3"]*1e15],c=TEAL,label="Integrated initial rate")
    left.scatter([0,dt],[0,ledger["actual_m3"]*1e15],facecolor="white",edgecolor="#222222",s=50,
                 zorder=3,label="Stored endpoint inventories")
    left.set(xlabel="Pseudo-time [s]",ylabel="Domain liquid [pL]",title="One constant-rate interval")
    left.legend(loc="upper left",fontsize=8)
    active = state["pore.liquid_volume"]>0
    cap = state["pore.liquid_capacity"]*1e15
    volume = state["pore.liquid_volume"]*1e15
    hi = float(cap[active].max())
    right.plot([0,hi],[0,hi],ls="--",color="#888888",label="Full capacity")
    right.scatter(cap[active],volume[active],c=TEAL,s=13,alpha=.72,label="Filled pore bodies")
    right.scatter(cap[winners],volume[winners],facecolors="none",edgecolors=GOLD,s=65,linewidths=1.6)
    right.set(xlabel="Pore capacity [pL]",ylabel="Stored liquid [pL]",title="Each participating nucleus")
    right.legend(fontsize=8,loc="lower right")
    r_step = ledger["integrated_vapor"]["integrated_residual_mol"]
    tol = ledger["integrated_vapor"]["integrated_tolerance_mol"]
    fig.suptitle("17d · First-event time and conservation\n"
        f"Stored {ledger['actual_m3']*1e15:.7g} pL · expected {ledger['expected_m3']*1e15:.7g} pL · "
        f"{summary['unfinished_count']} unfinished body claims\n"
        f"Volume residual {ledger['volume_residual_m3']:+.2e} m³ · integrated vapor residual {r_step:+.2e} mol "
        f"(bound {tol:.2e} mol)",fontsize=12)
    out.append(_save(fig,folder,FILES[3]))
    return out


def display_first_event(case_dir, figure_dir):
    from IPython.display import display, Image, Markdown
    from ..diagnostics.reduced_step12ab import load_first_reference_event

    saved = load_first_reference_event(case_dir)
    summary, ledger, refresh = (saved[k] for k in ("summary","ledger","refresh"))
    paths = [Path(figure_dir)/filename for filename in FILES]
    if not all(path.is_file() for path in paths):
        raise FileNotFoundError("Step 12a/b Figure 17 files are required for saved display")
    refresh_budget = refresh.get("budget",{})
    out = [
        ("First interval [s]",f"{summary['elapsed_time_s']:.12g}"),
        ("Finite owners / full / partial",f"{summary['physical_cluster_count']} / {summary['completed_count']} / {summary['unfinished_count']}"),
        ("Live body claims",len(summary["claims"])),
        ("Stored liquid [pL]",f"{ledger['actual_m3']*1e15:.8g}"),
        ("Pore+throat saturation [%]",f"{100*ledger['domain_saturation']:.7g}"),
        ("Integrated residual [mol]",f"{ledger['integrated_vapor']['integrated_residual_mol']:+.4g}"),
        ("Gas-open throats before / after",f"{summary['gas_open_before']} / {summary['gas_open_after']}"),
        ("Refresh / growth status",f"{refresh['status']} / {summary['next_growth_status']}"),
        ("Refreshed identities with negative net",len(refresh.get("negative_identities",[]))),
        ("Refreshed net [mol/s]",refresh_budget.get("domain",{}).get("net_mol_per_s","unavailable")),
    ]
    display(Markdown("### Step 12a/b · First synchronized liquid accumulation\n\n"
                     "| Quantity | Result |\n|---|---:|\n"+"\n".join(f"| {k} | {v} |" for k,v in out)))
    for path in paths:
        display(Image(filename=str(path),width=1000))
    return saved

