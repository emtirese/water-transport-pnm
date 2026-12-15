"""True-scale XY views, readable diagnostics, and evidence comparison sheets."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image, ImageChops

from .reconstruction_data import get

GAS,LIQUID,EVAP,INK = "#e7edf1","#237aa0","#ba632f","#1b303a"


def _values(snapshot,key,default):
    f = snapshot.fields.get(key)
    return f.values if f else np.asarray(default)


def network(ax,snapshot,scales):
    g = snapshot.geometry
    xyz = g.coords*1e6
    # All A0 fixtures on this route use the original XY Cartesian view.
    # Collinear edges keep their projection. The edge table separates them.
    n,m = len(xyz),len(g.conns)
    p = _values(snapshot,"pore.liquid_saturation",np.zeros(n))
    t = _values(snapshot,"throat.liquid_saturation",np.zeros(m))
    positive = _values(snapshot,"throat.liquid_volume",np.zeros(m))>0.
    channel = _values(snapshot,"pore.channel_boundary",np.zeros(n,bool))
    nucleus = _values(snapshot,"pore.prospective_nucleus_id",np.full(n,-1))
    flux = snapshot.fields.get("throat.signed_vapor_flux_a_to_b")
    edge_color = np.where(positive,LIQUID,"#8a9ba4")
    line_ids = []
    for tid,((u,v),color) in enumerate(zip(g.conns,edge_color)):
        e = xyz[[u,v]]
        line, = ax.plot(e[:,0],e[:,1],color=color,lw=2.0 if positive[tid] else 1.0,
                        ls="-" if t[tid]==1 else (0,(4,2)),zorder=1+int(positive[tid]))
        line_ids.append(tid)
        if scales["throat"]!=1:
            ax.plot(e[:,0],e[:,1],color=color,lw=line.get_linewidth()*scales["throat"],alpha=.45,zorder=1)
    dots = []
    for i,point in enumerate(xyz):
        x,y = point[:2]
        r = g.pore_diameter[i]*.5e6*scales["pore"]
        rim = "#d07930" if nucleus[i]>=0 else INK
        fill = LIQUID if p[i]==1 else ("#9dcbe0" if p[i]>0 else GAS)
        ax.add_patch(Circle((x,y),r,facecolor=fill,edgecolor=rim,linewidth=1.6,zorder=3,
                            linestyle="--" if channel[i] else "-"))
        ax.text(x,y,str(i),ha="center",va="center",fontsize=9,zorder=4,color="white" if p[i]==1 else INK)
        dots.append(i)
    pad = max(55.,float(np.max(g.pore_diameter))*0.5e6*scales["pore"]+10.)
    ax.set_xlim(xyz[:,0].min()-pad,xyz[:,0].max()+pad)
    ax.set_ylim(xyz[:,1].min()-pad,xyz[:,1].max()+pad)
    ax.set_aspect("equal",adjustable="box")
    ax.set_yticks([])
    ax.tick_params(axis="x",labelsize=8,length=2)
    ax.spines[["left","right","top"]].set_visible(False)
    ax.set_xlabel("Original x [µm]",fontsize=8)
    title = snapshot.metadata["stage"]
    if snapshot.metadata["elapsed_s"] is not None:
        title += f' · {snapshot.metadata["elapsed_s"]:.5g} s'
    ax.set_title(title,fontsize=10,loc="left",pad=4)
    if flux:
        # Numeric edge labels live in the independent table to avoid occlusion
        # in the physical collinear view.
        assert len(flux.values)==len(line_ids)
    return {"drawn_pores":dots,"drawn_throats":line_ids,
            "positive_inventory_throat_ids":np.flatnonzero(positive).tolist()}


def _tag(ax,x,y,size=9):
    ax.text(*x,y,fontsize=size,transform=ax.transAxes,color=INK,va="top")


def edge_table(ax,snap):
    g = snap.geometry
    a = snap.fields
    items = []
    for i,(u,v) in enumerate(g.conns):
        q = a.get("throat.signed_vapor_flux_a_to_b")
        volume = a.get("throat.liquid_volume")
        pressure = a.get("throat.entry_pressure")
        label = ("Pressure [Pa]" if pressure else "Vapor a→b [pmol/s]")
        value = (f"{pressure.values[i]:.5g}" if pressure and pressure.valid[i] else
                 f"{q.values[i]*1e12:+.5g}" if q and q.valid[i] else "—")
        items.append([f"{i}   {u}→{v}",f"{g.throat_diameter[i]*1e6:.4g}",value,
                      f"{volume.values[i]*1e15:.4g}" if volume else "—"])
    table = ax.table(cellText=items,colLabels=["Throat","Ø [µm]",label,"Liquid [pL]"],
        loc="center",cellLoc="left",colLoc="left",colWidths=(.22,.18,.34,.26),bbox=(0,.06,1,.84))
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    for (row,_),cell in table.get_celld().items():
        cell.set_facecolor("#dce8f1" if not row else ("#fff" if row%2 else "#f1f5f8"))
        cell.set_edgecolor("#d0dbe0")
    ax.set_axis_off()
    ax.set_title("Every saved connection · "+snap.metadata["stage"],fontsize=9,loc="left")


def _rate_chart(ax,frames):
    width = min(.7/len(frames),.34)
    used = False
    for idx,frame in enumerate(frames):
        q = frame.fields.get("pore.liquid_phase_change_rate")
        if q:
            ax.bar(np.arange(len(q.values))+(idx-(len(frames)-1)/2)*width,q.values*1e12,width,
                   label=frame.metadata["stage"])
            used = True
    ax.set(xlabel="Pore ID",ylabel="Net phase change [pmol/s]")
    ax.axhline(0,color="#7d8f98",lw=.8)
    if used and len(frames)>1:
        ax.legend(fontsize=7)


def diagnostic(ax,case,frames,e):
    if case=="v01":
        f = frames[0]
        ax.plot(f.geometry.pore_ids,f.fields["pore.X_B"].values,"o-",color=LIQUID,label="Level A, free node")
        ax.plot(f.geometry.pore_ids,e["series"]["native"]["potential"],"s",mfc="none",color=EVAP,label="OpenPNM")
        ax.set(xlabel="Pore ID",ylabel="Stagnant-film potential $X_B$")
        ax.legend(fontsize=8)
    elif case=="v06":
        rows = e["first"]["frontier"]
        ax.bar([str(x["candidate_throat_id"]) for x in rows],[x["entry_pressure_pa"] for x in rows],
               color=[LIQUID if i==0 else GAS for i in range(len(rows))])
        ax.set(xlabel="Eligible throat ID",ylabel="Entry pressure [Pa]")
    elif case=="v07":
        stages = [e["initial"],*[x["post"] for x in [*e["events"],*e["partial_probes"]]]]
        states = sorted((x["state"] for x in stages),key=lambda q:q["elapsed_time_s"])
        times = [s["elapsed_time_s"] for s in states]
        choice = e["events"][0]["event"]["ledger"][0]["index"]
        target = e["events"][1]["event"]["ledger"][0]["index"]
        ax.plot(times,[s["throat.liquid_volume"][choice]*1e15 for s in states],"o-",label=f"Throat {choice}")
        ax.plot(times,[s["pore.liquid_volume"][target]*1e15 for s in states],"s-",label=f"Pore {target}")
        ax.set(xlabel="Diagnostic time [s]",ylabel="Stored water [pL]")
        ax.legend(fontsize=8)
    elif case=="v10":
        ledger = e["event"]["event"]["ledger"]
        ax.bar([str(r["owner_id"]) for r in ledger],[r["stored_signed_m3"]*1e15 for r in ledger],color=[LIQUID,EVAP])
        ax.set(xlabel="Liquid owner",ylabel="Signed storage change [pL]")
        ax.axhline(0,color="#7d8f98",lw=.8)
    elif case=="v11":
        lineage = e["terminal_split"]["known_terminal_split"][0]["children"]
        ax.bar([str(r["owner_id"]) for r in lineage],[r["inherited_liquid_m3"]*1e15 for r in lineage],color=LIQUID)
        ax.set(xlabel="Owner after terminal split",ylabel="Inherited liquid [pL]")
        loop = e["alternate_loop"]["native_partial_then_terminal_volumes_m3"]
        ax.set_title(f"Alternate loop throat: {loop[0]*1e15:.3g} → {loop[-1]*1e15:.3g} pL",fontsize=8)
    elif case=="v12":
        data = e["endpoint_probes"]
        ax.plot(range(len(data)),[r["level"]["owner_records"][0]["net_mol_per_s"]*1e12 for r in data],"o",color=LIQUID)
        ax.set_xticks(range(len(data)),["empty","10⁻¹⁸","tiny","half","full−ULP","full"],rotation=18)
        ax.set(xlabel="Prescribed throat state",ylabel="Signed owner rate [pmol/s]")
        ax.axhline(0,color="#7d8f98",lw=.8)
    else:
        _rate_chart(ax,frames)
        if case=="v09":
            row = e["event"]["event"]["ledger"][0]
            ax.set_title(f'Selected entry {row["entry_throat"]} · {row["threshold_pa"]:.0f} Pa',fontsize=8)
    ax.tick_params(labelsize=8)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)


def render(path,title,case,frames,evidence,scales,resolution):
    count = len(frames)
    fig = plt.figure(figsize=(11,6.8),dpi=math.ceil(resolution/11.),facecolor="white",layout="constrained")
    grid = fig.add_gridspec(max(count,2),2,width_ratios=(1.03,1))
    fig.suptitle(f"{case.upper()}   {title}",x=.02,ha="left",fontsize=20,fontweight="bold",color=INK)
    manifest = []
    for i,frame in enumerate(frames):
        manifest.append(network(fig.add_subplot(grid[i,0]),frame,scales))
    if count==1:
        ax = fig.add_subplot(grid[1,0])
        ax.set_axis_off()
        _tag(ax,(.04,.83),"Solid outline  ·  network pore\nDashed outline  ·  vapor reservoir\nBlue fill  ·  saved liquid inventory\nOrange outline  ·  prospective nucleus\nThroats shown as connected centerlines",10)
    right = grid[:,1].subgridspec(3,1,height_ratios=(1.25,1.15,.42))
    diagnostic(fig.add_subplot(right[0]),case,frames,evidence)
    edge_table(fig.add_subplot(right[1]),frames[0])
    legend = fig.add_subplot(right[2])
    legend.set_axis_off()
    _tag(legend,(.0,.95),"Blue pore / throat: liquid present   •   Dashed rim: gas boundary\nPore outlines use original diameters. Throats are centerlines.\nEdge table resolves overlapping connections in the original view.",8)
    with path.open("xb") as file:
        fig.savefig(file,format="png",facecolor="white")
    plt.close(fig)
    return manifest


def verify_image(path,min_width):
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if max(im.size)<min_width or ImageChops.difference(rgb,Image.new("RGB",im.size,"white")).getbbox() is None:
            raise ValueError(f"Blank or undersized image {path}")
        pixels = np.asarray(rgb)
        visible = float(np.mean(np.min(pixels,axis=2)<220))
        if visible<.003:
            raise ValueError(f"Insufficient visible rendering in {path}")
        return {"width_px":im.width,"height_px":im.height,"visible_ink_fraction":visible}


def sheets(output,cases,columns,resolution):
    rows = (len(cases)+columns-1)//columns
    fig,axes = plt.subplots(rows,columns,figsize=(4*columns,3*rows),squeeze=False,layout="constrained")
    for ax in axes.flat:
        ax.set_axis_off()
    for ax,(case,image) in zip(axes.flat,cases):
        if image is None:
            ax.text(.5,.5,"Source unavailable",ha="center",va="center",transform=ax.transAxes)
        else:
            with Image.open(image) as im:
                im.thumbnail((1500,1000))
                ax.imshow(im.convert("RGB"))
        ax.set_title(case,loc="left",fontsize=10,fontweight="bold")
    with output.open("xb") as file:
        fig.savefig(file,format="png",dpi=math.ceil(resolution/(4*columns)),facecolor="white")
    plt.close(fig)
