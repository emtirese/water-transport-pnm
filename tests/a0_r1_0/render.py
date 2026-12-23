"""Render saved evidence only. Running this file performs no physics solves."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from openpnm_project.diagnostics.reduced_step12c import _unpack

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"outputs/structured_main/manual_reference_case/diagnostics/a0_r1_0"
BLUE,ORANGE,GREEN,GRAY = "#237aa0","#ba632f","#337b68","#9ca8af"


def read(name):
    return _unpack(json.loads((OUT/name).read_text(encoding="utf-8")))


def evidence(n):
    return read(f"V{n:02}.json")["evidence"]


def graph(ax,coords,edges,wet=(),*,dashed=(),highlight=(),boundary=()):
    for u,v in edges:
        color = ORANGE if (u,v) in highlight else GRAY
        x,y = np.array([coords[u],coords[v]]).T
        ax.plot(x,y,color=color,lw=3 if (u,v) in highlight else 1.8,
                ls="--" if (u,v) in dashed else "-",zorder=1)
    for p,(x,y) in coords.items():
        color = BLUE if p in wet else "#e7edf0"
        ax.scatter(x,y,s=240,c=color,edgecolor="#334955",marker="s" if p in boundary else "o",zorder=2)
        ax.text(x,y,str(p),ha="center",va="center",color="white" if p in wet else "#1c2e37",zorder=3)
    ax.margins(.18)
    ax.set_axis_off()


def save(fig,label,title):
    path = OUT/f"A0_R1_0_{label}_{title}.png"
    fig.savefig(path,dpi=200,facecolor="white",bbox_inches="tight")
    plt.close(fig)
    return path


def signs():
    cases = [evidence(k) for k in (2,4,3)]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    vals = [d["level"]["q"][1]*1e12 for d in cases]
    labels = ["−0.22\nCondensation","−0.20\nEquilibrium","−0.18\nEvaporation"]
    ax.bar(labels,vals,color=[BLUE,GRAY,ORANGE],label="Level A")
    ax.plot(range(3),[20,0,-20],"ko",mfc="white",label="Hand calculation")
    ax.axhline(0,color=".35",lw=1)
    ax.set(xlabel="Gas boundary X_B (wet X_B = −0.20)",ylabel="Wet-node exchange [pmol/s]")
    ax.legend(loc="upper right")
    graph(bx,{0:(0,0),1:(1,0)},[(0,1)],wet=[1],boundary=[0])
    bx.annotate("Vapor water transfer (+20 pmol/s)",xy=(.78,.08),xytext=(.2,.30),ha="left",
                arrowprops={"arrowstyle":"->","color":BLUE},color=BLUE)
    bx.annotate("Vapor water transfer (−20 pmol/s)",xy=(.22,-.08),xytext=(.8,-.30),ha="right",
                arrowprops={"arrowstyle":"->","color":ORANGE},color=ORANGE)
    bx.set(ylim=(-.53,.53),xlim=(-.28,1.28))
    bx.text(.5,-.48,"Gas reservoir (0) · equilibrium interface (1)",ha="center",fontsize=9)
    fig.suptitle("V02–V04 · Signed vapor exchange at an established wet node",weight="bold")
    return save(fig,"a","two_pore_signs")


def branch():
    d = evidence(7)
    expected = read("manual_targets.json")["V07"]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11,4.3),layout="constrained")
    xy = {0:(0,0),1:(1,0),2:(2,.8),3:(2,0),4:(2,-.8)}
    graph(ax,xy,[(0,1),(1,2),(1,3),(1,4)],wet=[1],highlight=[(1,2)],boundary=[0])
    for y,p in zip((.58,.16,-.54),(2004.09,4008.19,8016.37)):
        ax.text(1.48,y,f"{p:,.2f} Pa",ha="center",fontsize=9)
    ax.set_title("Accessible branch · first choice 1–2")
    ax.text(.03,.02,"Node 0 excluded from liquid invasion",transform=ax.transAxes,fontsize=9)
    t = np.linspace(0,float(expected["total_s"]),101)
    v = .361389769307924*t
    for key,hand,color,kind,idx in (
        ("Throat 1–2",np.minimum(.2,v),ORANGE,"throat",1),
        ("Pore 2",np.maximum(0,v-.2),BLUE,"pore",2)):
        bx.plot(t,hand,color=color,label=key+" · hand")
        observed = [*d["partial_probes"],*d["events"]]
        bx.scatter([r["post"]["state"]["elapsed_time_s"] for r in observed],
                   [r["post"]["state"][kind+".liquid_volume"][idx]*1e15 for r in observed],
                   facecolor="white",edgecolor=color,marker="o",zorder=3,label=key+" · Level A")
    bx.set(xlabel="Time [s]",ylabel="Stored water [pL]",title="Native refresh preserves the rate for sealed branches")
    bx.legend(fontsize=8,loc="upper left")
    fig.suptitle("V06–V07 · Washburn priority and staged volume",weight="bold")
    return save(fig,"b","branch_priority_and_time")


def redistribution():
    d = evidence(8)["opposing"]
    fig,(ax,bx) = plt.subplots(2,1,figsize=(9,5.1),layout="constrained",height_ratios=[2,1.35])
    graph(ax,{i:(i,0) for i in range(5)},[(0,1),(1,2),(2,3),(3,4)],wet=[1,2],
          highlight=[(2,3)],boundary=[0,4])
    ax.annotate("Vapor → condensation  +20 pmol/s",xy=(.8,.08),xytext=(.02,.37),
                arrowprops={"arrowstyle":"->","color":BLUE},color=BLUE)
    ax.annotate("Evaporation  −5 pmol/s → vapor",xy=(3.5,.08),xytext=(2.07,.37),
                arrowprops={"arrowstyle":"->","color":ORANGE},color=ORANGE)
    ax.text(2,-.37,"Owner 11 receives +15 pmol/s. Storage is credited at throat 2–3.",ha="center",color=GREEN)
    ax.text(2,-.58,"Liquid allocation is schematic. No internal liquid flux is solved.",ha="center",fontsize=9)
    ax.set(xlim=(-.2,4.31),ylim=(-.72,.59))
    before = d["level"]["owner_records"][0]["net_mol_per_s"]*1e12
    after = d["events"][0]["post"]["owner_records"][0]["net_mol_per_s"]*1e12
    bx.bar(["Before throat completion","After interface refresh"],[before,after],color=[GREEN,BLUE])
    bx.set(ylabel="Net rate [pmol/s]",ylim=(0,19))
    bx.bar_label(bx.containers[0],fmt="%.1f",padding=3)
    fig.suptitle("V08 · Condensation location and nonlocal storage",weight="bold")
    return save(fig,"c","nonlocal_redistribution")


def mixed():
    d = evidence(10)
    e = d["event"]["event"]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    labels = ["Owner 11\ngrowth","Owner 12\nretreat","Global net"]
    obs = [r["stored_signed_m3"]*1e15 for r in e["ledger"]]+[e["signed_conservation"]["net_stored_m3"]*1e15]
    ax.bar(labels,obs,color=[BLUE,ORANGE,GREEN],label="Level A")
    ax.plot(range(3),[.125,-.05,.075],"ko",mfc="white",label="Hand calculation")
    ax.axhline(0,c=".5")
    ax.set(ylabel="Signed storage change [pL]",ylim=(-.10,.17),title="One common interval of 0.5 s")
    ax.legend()
    b = d["level"]["state"]["pore.liquid_volume"]
    after = d["event"]["post"]["state"]["pore.liquid_volume"]
    for i,color in ((1,BLUE),(2,ORANGE)):
        bx.plot([0,e["interval_s"]],[b[i]*1e15,after[i]*1e15],"o-",c=color,label=f"Pore {i}")
    bx.set(xlabel="Time [s]",ylabel="Stored water [pL]",ylim=(.25,1.1),title="Growth sets the common time")
    bx.legend()
    return save(fig,"d","mixed_owner_clock")


def split():
    d = evidence(11)
    fig,axes = plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    graph(axes[0],{1:(0,0),2:(1,0)},[(1,2)],wet=[1,2],highlight=[(1,2)])
    axes[0].set_title("Growth completes contact")
    axes[0].text(.5,.2,"Owners 11 and 12 → 11",ha="center",transform=axes[0].transAxes)
    graph(axes[1],{1:(0,0),2:(1,0)},[(1,2)],wet=[1,2],dashed=[(1,2)])
    axes[1].set_title("True bridge drains")
    after = d["terminal_split"]["known_terminal_split"][0]["children"]
    axes[1].text(.5,.2,f'New owners {after[0]["owner_id"]} and {after[1]["owner_id"]}',ha="center",
                 transform=axes[1].transAxes)
    graph(axes[2],{1:(0,0),2:(1,0),3:(.5,.65)},[(1,2),(1,3),(3,2)],wet=[1,2,3],dashed=[(1,2)])
    axes[2].set_title("Alternate path remains")
    axes[2].text(.5,.02,"Owner 10 stays connected",ha="center",transform=axes[2].transAxes)
    for ax in axes[:2]:
        ax.set_ylim(-.6,.6)
    fig.suptitle("V11 · Accepted contact changes and surviving liquid paths",weight="bold")
    return save(fig,"e","merge_bridge_and_loop")


def endpoint():
    d = evidence(12)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    a = d["endpoint_probes"]
    x = range(len(a))
    ax.plot(x,[r["level"]["owner_records"][0]["net_mol_per_s"]*1e12 for r in a],"o",label="Owner sum")
    ax.plot(x,[r["level"]["q"][2]*1e12 for r in a],"s",label="Target site 2")
    ax.axhline(0,color=".65")
    ax.set(xticks=list(x),xticklabels=["0","10⁻¹⁸","8.81×10⁻¹⁴","0.5","full − ULP","full"],
           ylabel="Signed Eq. (17)/(18) rate [pmol/s]",xlabel="Prescribed throat filling",
           title="ML-12 · Exact endpoint changes the rate sign")
    ax.tick_params(axis="x",labelrotation=30)
    ax.legend()
    graph(bx,{0:(0,0),1:(1,0),2:(2,0)},[(0,1),(1,2)],wet=[1],boundary=[0],highlight=[(1,2)])
    bx.set(xlim=(-.23,2.23),ylim=(-.65,.55),title="ML-11/13 · Rejected retreat")
    bx.text(.5,.69,"Gas entry →",ha="center",transform=bx.transAxes,color=BLUE)
    bx.text(.5,.15,"Attached liquid on the other side survives.\nFull and tiny residual cases both retain the parent.",
            ha="center",transform=bx.transAxes,fontsize=9)
    fig.suptitle("V12 · Prescribed occupancy probes and unsupported contact",weight="bold")
    return save(fig,"f","endpoint_and_contact_limits")


def matrix():
    data = read("comparison_matrix.json")
    fig,ax = plt.subplots(figsize=(8,5.0),layout="constrained")
    ax.set_axis_off()
    body = [[r["case"],r["checks"]["PASS"],r["checks"]["FAIL"],r["checks"]["UNSUPPORTED"],
             r["checks"]["BLOCKED"],r["A0-R"]] for r in data]
    table = ax.table(cellText=body,colLabels=["Case","Pass","Fail","Unsupported","Blocked","A0-R"],
                     cellLoc="center",colWidths=[.11,.12,.12,.21,.17,.27],bbox=[0,.05,1,.86])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row,_),cell in table.get_celld().items():
        cell.set_facecolor("#dce8f1" if row==0 else ["#ffffff","#f1f5f8"][row%2])
        cell.set_edgecolor("#c8d2dc")
    ax.set_title("V01–V12 · Verified checks and unsupported capabilities",loc="left",weight="bold")
    return save(fig,"g","comparison_matrix")


def main():
    files = [f() for f in (signs,branch,redistribution,mixed,split,endpoint,matrix)]
    cells = [{"cell_type":"markdown","metadata":{},"id":"overview","source":[
        "# A0-R1.0 analytical micro-network verification\n",
        "Saved Level A and native OpenPNM data. This notebook runs no transport.\n",
        "[Findings](A0_R1_0_ANALYTICAL_VERIFICATION.md) · [Hand calculations](A0_R1_0_HAND_CALCULATIONS.md)"]}]
    for p in files:
        cells.append({"cell_type":"markdown","metadata":{},"id":p.stem.split("_")[3],
                      "source":[f"![{p.stem}](../{p.relative_to(ROOT).as_posix()})"]})
    notebook = ROOT/"docs/A0_R1_0_NOTEBOOK_EVIDENCE.ipynb"
    notebook.write_text(json.dumps({"cells":cells,"nbformat":4,"nbformat_minor":5,"metadata":{}},indent=2),
                        encoding="utf-8")
    # Check that every notebook image remains loadable from its relative URI.
    for p in files:
        assert plt.imread(p).shape[2]>=3
    print(f"Rendered and loaded {len(files)} evidence figures")


if __name__=="__main__":
    main()
