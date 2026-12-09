"""Archived comparison plots and opt-in notebook display. No transport execution."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..diagnostics.reduced_step12c_pre import OUTPUT, load_comparison

FIGURES = ("18pre-a_Nodal_and_Directional_Front.png","18pre-b_Saturation_Dependent_Exchange.png",
           "18pre-c_Ownership_and_Event_Time_Sensitivity.png")
COLORS = {"A":"#42658a","B":"#bf531f","B_thermal":"#13837d"}
LABELS = {"A":"A · nodal","B":"B · resistance only","B_thermal":"B · interpolated front T/P"}


def _row(data,name):
    return next(row for row in data["cases"] if row["label"]==name)


def _save(fig,folder,name):
    path = folder/name
    fig.savefig(path,dpi=180)
    plt.close(fig)
    return path


def plot_comparison(root=OUTPUT):
    root = Path(root)
    data = load_comparison(root/"synthetic/comparison.json")
    references = [load_comparison(root/f"reference_{dim}/comparison.json") for dim in ("3d","2d")]
    middle = _row(data,"throat_+1_0.5")
    ri,rt,rj = np.array(middle["resistances_source_throat_target_s_per_mol"])*1e-8
    s = middle["saturation"]
    fig,ax = plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
    for model,a in zip(("A","B"),ax):
        native = middle["models"][model]
        if model=="A":
            a.plot([0,2],[0,0],lw=5,color=COLORS[model],solid_capstyle="round")
            a.text(1,.18,rf"$R_i+R_t+R_j$ = {ri+rt+rj:.2f}",ha="center")
            interface = 0.
        else:
            interface = native["front_position_fraction"]*2
            a.plot([0,interface],[0,0],lw=10,color="#6daabb",alpha=.7)
            a.plot([interface,2],[0,0],lw=5,color=COLORS[model],solid_capstyle="round")
            a.axvline(interface,.30,.71,color=COLORS[model],lw=2)
            a.text((interface+2)/2,.18,rf"$(1-S)R_t+R_j$ = {(1-s)*rt+rj:.2f}",ha="center")
            a.text(interface,-.33,"Gas-side front",ha="center",color=COLORS[model])
            a.text(1.47,-.48,"Throat link replaced by front–target exchange",ha="center",fontsize=8)
        a.plot([2,3],[0,0],color="#8c959f",lw=3)
        a.scatter([0,2,3],[0,0,0],s=[140,75,60],color=["#287d9b","#929da5","#667680"],zorder=3)
        for x,label in ((0,"Full source"),(2,"Gas target"),(3,"Reservoir")):
            a.text(x,-.20,label,ha="center")
        a.text(interface,.42,rf"Eq. terminal $X^*_B={native['comparison_exchange_potential']:.4f}$",ha="center")
        a.set(xlim=(-.55,3.4),ylim=(-.5,.65),title=LABELS[model])
        a.axis("off")
    re = 1/middle["dry_g"][1]*1e-8
    fig.suptitle("18pre-a · Gas-to-liquid resistance on a prescribed half-filled throat\n"
        f"Schematic geometry · Rᵢ = {ri:.2f}, Rₜ = {rt:.2f}, Rⱼ = {rj:.2f}, access = {re:.2f}  [10⁸ s/mol]",
        fontsize=12)
    out = [_save(fig,root,FIGURES[0])]

    fig,axes = plt.subplots(2,2,figsize=(11.5,7.4),layout="constrained")
    for a,partition in zip(axes[0],("throat","access")):
        for sign,style in ((1,"-"),(-1,"--")):
            sweep = [r for r in data["cases"] if r["label"].startswith(f"{partition}_{sign:+d}_")]
            for model in ("A","B"):
                xx = [r["saturation"] for r in sweep[1:-1]]
                y = [r["models"][model]["source_owner_net_mol_per_s"]*1e12 for r in sweep]
                a.plot(xx,y[1:-1],style,color=COLORS[model],marker=".",label=f"{model} · {'cond.' if sign>0 else 'evap.'}")
                a.scatter([0,1],[y[0],y[-1]],facecolors="white",edgecolors=COLORS[model],s=35,zorder=3)
        a.axhline(0,color="#aaaaaa",lw=.8)
        a.set(xlabel="Prescribed throat liquid fraction",ylabel="Owner exchange [pmol/s]",
              title=f"{partition.capitalize()}-dominated resistance")
        a.legend(fontsize=8,frameon=False,ncol=2)
    a = axes[1,0]
    for partition,style in (("throat","-"),("access","--")):
        sweep = [r for r in data["cases"] if r["label"].startswith(f"{partition}_+1_")][1:-1]
        a.plot([r["saturation"] for r in sweep],
               [r["models"]["B"]["front_g"]/r["dry_g"][0] for r in sweep],style,label=partition)
    a.axhline(1,color=COLORS["A"],lw=1,label="A dry-conduit ratio")
    a.set(xlabel="Prescribed throat liquid fraction",ylabel="B front / A dry conductance",title="Interior conductance ratio")
    a.legend(frameon=False,fontsize=8)
    a = axes[1,1]
    row = _row(data,"temperature")
    variants = ("A","B","B_thermal")
    a.bar(np.arange(3),[row["models"][m]["source_owner_net_mol_per_s"]*1e12 for m in variants],
          color=[COLORS[m] for m in variants])
    a.set(xticks=np.arange(3),xticklabels=["A","B: source T","B: front T"],
          ylabel="Owner exchange [pmol/s]",title="342 K source → 358 K target, S = 0.5")
    a.axhline(0,color="#333333",lw=.8)
    fig.suptitle("18pre-b · Saturation and temperature sensitivity\nOpen markers show independently prescribed nodal endpoints",
                 fontsize=12)
    out.append(_save(fig,root,FIGURES[1]))

    fig,axes = plt.subplots(2,2,figsize=(11.5,7.4),layout="constrained")
    a = axes[0,0]
    row = _row(data,"partial_target")
    for offset,model in zip((-.24,0,.24),variants):
        a.bar(np.arange(2)+offset,[row["models"][model]["identities"][key]["net"]*1e12 for key in ("owner:71","owner:93")],
              width=.22,color=COLORS[model],label=LABELS[model])
    a.axhline(0,color="#333333",lw=.8)
    a.set(xticks=[0,1],xticklabels=["Full source owner","Independent partial target"],
          ylabel="Signed owner rate [pmol/s]",title="Two independent liquid owners")
    a.legend(frameon=False,fontsize=8)
    a=axes[0,1]
    sweep = [r for r in data["cases"] if r["label"].startswith("throat_+1_")][:-1]
    for model in ("A","B"):
        a.plot([r["saturation"] for r in sweep],[r["models"][model]["forecast"]["seconds"] for r in sweep],
               color=COLORS[model],marker=".",label=LABELS[model])
    a.set(xlabel="Prescribed throat liquid fraction",ylabel="Remaining stage estimate [s]",
          title="Instantaneous frozen-rate estimates")
    a.legend(frameon=False,fontsize=8)
    for a,ref in zip(axes[1],references):
        info = ref["metadata"]
        if not ref["cases"]:
            a.text(.5,.5,info["reason"],ha="center",wrap=True)
            a.axis("off")
            continue
        for model in variants:
            finite = [r for r in ref["cases"] if model in r["models"] and r["models"][model]["status"]=="supported"]
            interior = [r for r in finite if 0<r["saturation"]<1]
            if interior:
                a.plot([r["saturation"] for r in interior],
                       [r["models"][model]["source_owner_net_mol_per_s"]*1e12 for r in interior],
                       color=COLORS[model],marker=".",label=LABELS[model])
        endpoints = [r for r in ref["cases"] if r["saturation"] in (0.,1.)]
        a.scatter([r["saturation"] for r in endpoints],
                  [r["models"]["A"]["source_owner_net_mol_per_s"]*1e12 for r in endpoints],
                  facecolors="white",edgecolors=COLORS["A"],s=32,zorder=4,label="Exact nodal endpoints")
        if info["case"]=="2d":
            a.axhline(0,color="#777777",lw=.7)
            a.set_ylim(-.01,.01)
            a.text(.5,.83,"Local source exchange at roundoff scale",ha="center",transform=a.transAxes,fontsize=8)
        else:
            a.legend(frameon=False,fontsize=8)
        a.set(xlabel="Prescribed throat liquid fraction",ylabel="Local source exchange [pmol/s]",
              title=f"{info['case'].upper()} local fixture · original throat {info['original_throats'][0]}")
    fig.suptitle("18pre-c · Ownership and event-time sensitivity\nLocal imposed-reservoir fixtures · uncalibrated geometry",
                 fontsize=12)
    out.append(_save(fig,root,FIGURES[2]))
    return out


def display_comparison(*,enabled=False,root=OUTPUT):
    """Default-off archive presentation. Figures must already exist."""
    if not isinstance(enabled,bool):
        raise ValueError("enabled must be boolean")
    if not enabled:
        return None
    from IPython.display import display,Image,Markdown

    root = Path(root)
    data = load_comparison(root/"synthetic/comparison.json")
    tally = ["| Synthetic prescribed case | A [pmol/s] | B [pmol/s] | B with front T/P [pmol/s] |",
             "|---|---:|---:|---:|"]
    for name in ("throat_+1_0.5","access_+1_0.5","temperature","partial_target"):
        row = _row(data,name)
        results = [f"{row['models'][m]['source_owner_net_mol_per_s']*1e12:+.5g}" if m in row["models"] else "—"
                   for m in ("A","B","B_thermal")]
        tally.append("| "+name+" | "+" | ".join(results)+" |")
    display(Markdown("### Controlled comparison · source owner exchange\n\n"+"\n".join(tally)))
    table = ["| Reference | Source → throat → target | First body estimate [s] | Selected throat estimate [s] |",
             "|---|---|---:|---:|"]
    for dim in ("3d","2d"):
        d = load_comparison(root/f"reference_{dim}/comparison.json")["metadata"]
        if d["reference_status"]=="validated":
            r = d["candidate"]
            table.append(f"| {dim.upper()} | {r['source_pore_id']} → {r['candidate_throat_id']} → {r['target_pore_id']} | "
                         f"{d['earliest_body']['seconds']:.7g} | {d['selected_throat_forecast']['seconds']:.7g} |")
        else:
            table.append(f"| {dim.upper()} | {d['reason']} | — | — |")
    display(Markdown("### Archived reference forecasts · read-only\n\n"+"\n".join(table)))
    for name in FIGURES:
        path = root/name
        if not path.is_file():
            raise FileNotFoundError(path)
        display(Image(filename=str(path),width=1000))
    return None

