"""G1.3 IP-result-only figures; never calls a physical algorithm."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np

from .bpp_microgroove_geometry import _save, BLUE, RED
from ..diagnostics.bpp_microgroove_ip_diagnostic import matched_stage, EVENT_NAMES

ORANGE = "#e47d24"
GRAY = "#c9cfd5"
COLORS = ["#174f90", "#777777", "#d28700", "#27a37c", "#a92f57", "#7343b5"]
FOOTER = "No condensation • No vapor/thermal solver • No continuous liquid drainage"


def _finish(fig, folder, filename, title, *, bottom=0.14):
    fig.suptitle("G1.3 — TEST-ONLY INVASION PERCOLATION\n" + title, fontsize=14, weight="bold", y=0.99)
    fig.text(0.5, 0.025, FOOTER, ha="center", fontsize=10, color="#444444")
    fig.subplots_adjust(top=0.86, bottom=bottom, wspace=0.30, hspace=0.40)
    path = Path(folder) / filename
    _save(fig, path)
    return path


def _occupied(case, s):
    ps, ts = case["pore_sequence"], case["throat_sequence"]
    return (ps >= 0) & (ps <= s), (ts >= 0) & (ts <= s)


def _annotation(c, s):
    return (f"{c['name']}\nAdded volume {s['added_invaded_volume_m3']*1e12:.4f} nL "
            f"(target {s['target_added_volume_m3']*1e12:.4f})\n"
            f"S_GDL {100*s['gdl_saturation']:.2f}% • S_groove {100*s['groove_saturation']:.2f}%\n"
            f"Channel breakthrough: {'YES' if s['channel_breakthrough'] else 'NO'}")


def _legend(fig):
    entries = [Line2D([], [], marker="o", ls="", color=GRAY, label="Uninvaded GDL"),
               Line2D([], [], marker="o", ls="", color=BLUE, label="Invaded GDL"),
               Line2D([], [], marker="s", ls="", markerfacecolor="none", color=RED, label="Unoccupied groove outline"),
               Line2D([], [], marker="s", ls="", color=ORANGE, label="Invaded groove volume"),
               Line2D([], [], marker="*", ls="", markerfacecolor="#ffdc58", color="#5c2946", markersize=10, label="Invaded channel-facing pore / mouth")]
    fig.legend(handles=entries, loc="lower center", bbox_to_anchor=(.5, .063), ncol=3, fontsize=9)


def _box3d(ax, bounds, *, filled=False):
    x0, x1, y0, y1, z0, z1 = bounds
    v = np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
                  [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]])
    faces = [[v[i] for i in ids] for ids in ((0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))]
    if filled:
        ax.add_collection3d(Poly3DCollection(faces, facecolors=ORANGE, edgecolors=ORANGE, linewidths=.3, alpha=.65))
    else:
        edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
        ax.add_collection3d(Line3DCollection([[v[i],v[j]] for i,j in edges], colors=RED, linewidths=.75, alpha=.65))


def _spatial_3d(ax, c, s):
    xyz, conns = c["coords"] * 1e6, c["conns"]
    occupied, edges = _occupied(c, s["step"])
    gdl = c["pore_gdl"]
    ax.scatter(*xyz[gdl & ~occupied].T, s=4, color=GRAY, alpha=.2, depthshade=False)
    ax.add_collection3d(Line3DCollection(xyz[conns[edges & c["throat_gdl"]]], colors=BLUE, linewidths=.65, alpha=.45))
    ax.scatter(*xyz[gdl & occupied].T, s=8, color=BLUE, alpha=.85, depthshade=False)
    for g in c["groove_geometry"]:
        _box3d(ax, np.array([g["x_start_m"],g["x_end_m"],360e-6,840e-6,g["z_bottom_m"],g["z_roof_m"]])*1e6)
    for seg in c["segments"]:
        if occupied[seg["pore_id"]]:
            g = c["groove_geometry"][seg["groove_id"]]
            _box3d(ax, np.array([*seg["footprint_xy_m"],g["z_bottom_m"],g["z_roof_m"]])*1e6, filled=True)
    ax.add_collection3d(Line3DCollection(xyz[conns[edges & ~c["throat_gdl"]]], colors=ORANGE, linewidths=1, alpha=.8))
    mouth = c["mouth_left"] | c["mouth_right"]
    ax.scatter(*xyz[mouth & ~occupied].T, marker="D", facecolors="none", edgecolors=RED, s=30)
    channel = np.zeros(len(xyz), bool); channel[c["top_channel"]] = True
    hits = occupied & (mouth | channel)
    ax.scatter(*xyz[hits].T, marker="*", s=32, c="#ffdc58", edgecolors="#5c2946", linewidths=.4, depthshade=False,zorder=10)
    for y in (360,840):
        ax.plot([0,320],[y,y],[320,320], ls="--", lw=.8, color="#5b6973")
    ax.set(xlim=(0,320), ylim=(0,1200), zlim=(0,440), xlabel="", ylabel="y [µm]")
    ax.set_xticks([0,160,320]); ax.set_yticks([0,360,840,1200]); ax.set_zticks([0,160,320,400])
    ax.text2D(.96,.80,"z [µm]", transform=ax.transAxes, fontsize=9)
    ax.text2D(.08,.035,"x [µm]", transform=ax.transAxes, fontsize=9)
    ax.text2D(.24,.91,"Channel  |  Rib  |  Channel", transform=ax.transAxes, fontsize=9,color="#52606c")
    ax.set_box_aspect([320,1200,440]); ax.view_init(elev=27,azim=-38)
    ax.set_title(_annotation(c,s), fontsize=10, pad=14)
    ax.tick_params(labelsize=8)


def plot_distributions(e, folder):
    cases = [e["cases"][0], e["primary"]]
    fig = plt.figure(figsize=(14,8))
    for i,c in enumerate(cases):
        _spatial_3d(fig.add_subplot(1,2,i+1,projection="3d",computed_zorder=False), c, matched_stage(e,c))
    _legend(fig)
    files = [_finish(fig,folder,"01_flat_vs_grooved_liquid_3d.png","Matched added storage: flat versus preselected finite-barrier reference",bottom=.19)]
    fig, axs = plt.subplots(1,2,figsize=(10,10))
    for ax,c in zip(axs,cases):
        s = matched_stage(e,c); occupied,_ = _occupied(c,s["step"]); xy = c["coords"][:,:2]*1e6
        for y,h,color in ((0,360,"#e6f0f7"),(360,480,"#edeae5"),(840,360,"#e6f0f7")):
            ax.add_patch(Rectangle((0,y),320,h,facecolor=color,edgecolor="none",zorder=-2))
        surf = c["pore_gdl"] & np.isclose(c["coords"][:,2],c["coords"][c["pore_gdl"],2].max())
        ax.scatter(*xy[surf & ~occupied].T,c=GRAY,s=12)
        ax.scatter(*xy[surf & occupied].T,c=BLUE,s=17)
        for seg in c["segments"]:
            x0,x1,y0,y1 = np.array(seg["footprint_xy_m"])*1e6
            filled=occupied[seg["pore_id"]]
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0, facecolor=ORANGE if filled else "none",edgecolor=RED,lw=.45,alpha=.8))
        for g in c["groove_geometry"]:
            ax.axvline(g["x_center_m"]*1e6,ymin=.30,ymax=.70,color=RED,ls=":",lw=.8)
        mouths=c["mouth_left"]|c["mouth_right"]
        ax.scatter(*xy[mouths].T,marker="D",s=35,facecolors="none",edgecolors=RED)
        channel=np.zeros(len(xy),bool);channel[c["top_channel"]]=True
        hits=occupied & (mouths | channel)
        ax.scatter(*xy[hits].T,marker="*",s=75,c="#ffdc58",edgecolors="#5c2946")
        for y in (180,600,1020):
            ax.text(328,y,"Channel" if y!=600 else "Rib",rotation=90,va="center",fontsize=9)
        ax.set(xlim=(-10,360),ylim=(-15,1215),xlabel="x [µm]",ylabel="y [µm]")
        ax.set_yticks([0,360,840,1200]); ax.set_xticks([0,90,230,320]); ax.set_aspect("equal")
        ax.set_title(_annotation(c,s),fontsize=10)
    _legend(fig)
    files.append(_finish(fig,folder,"02_flat_vs_grooved_liquid_xy.png","True top view; original GDL surface pores and rectangular groove storage",bottom=.18))
    fig, axs = plt.subplots(2,2,figsize=(14,9),sharex=True,sharey=True)
    for row,xc in enumerate((90,230)):
        for col,c in enumerate(cases):
            ax=axs[row,col]; s=matched_stage(e,c); occupied,edges=_occupied(c,s["step"])
            xyz=c["coords"]*1e6
            xs=np.unique(xyz[c["pore_gdl"],0]); nearest=xs[np.argmin(abs(xs-xc))]
            layer=c["pore_gdl"] & np.isclose(xyz[:,0],nearest)
            ax.axvspan(360,840,color="#edeae5",alpha=.5)
            ax.scatter(xyz[layer & ~occupied,1],xyz[layer & ~occupied,2],s=15,c=GRAY)
            use=edges & c["throat_gdl"] & layer[c["conns"]].all(axis=1)
            ax.add_collection(LineCollection(xyz[c["conns"][use]][:,:,1:],colors=BLUE,lw=1,alpha=.5))
            ax.scatter(xyz[layer & occupied,1],xyz[layer & occupied,2],s=24,c=BLUE)
            for seg in c["segments"]:
                g=c["groove_geometry"][seg["groove_id"]]
                if not np.isclose(g["x_center_m"]*1e6,xc):continue
                _,_,y0,y1=np.array(seg["footprint_xy_m"])*1e6
                ax.add_patch(Rectangle((y0,320),y1-y0,80,facecolor=ORANGE if occupied[seg["pore_id"]] else "none",edgecolor=RED,lw=.6))
            mouths=(c["mouth_left"]|c["mouth_right"]) & np.isclose(xyz[:,0],xc)
            ax.scatter(xyz[mouths,1],xyz[mouths,2],marker="D",s=40,facecolors="none",edgecolors=RED)
            hits=mouths & occupied
            ax.scatter(xyz[hits,1],xyz[hits,2],marker="*",s=80,c="#ffdc58",edgecolors="#5c2946")
            ax.axhline(320,color="#777777",ls="--",lw=.8)
            for yc, label in ((180,"Channel"),(600,"Rib"),(1020,"Channel")):
                ax.text(yc,412,label,fontsize=8,ha="center",va="top",color="#52606c")
            ax.set(xlim=(0,1200),ylim=(0,425),xlabel="y [µm]",ylabel="z [µm]")
            ax.set_xticks([0,360,840,1200]);ax.set_aspect("equal")
            ax.set_title(f"{c['name']} • GDL layer x={nearest:g} µm (groove center {xc} µm)",fontsize=10)
    _legend(fig)
    files.append(_finish(fig,folder,"03_under_rib_liquid_yz.png","Same physical GDL layers; cavities shown only in grooved geometry",bottom=.19))
    return files


def _first_mouth(c):
    events=[c["events"][k] for k in EVENT_NAMES[3:5] if c["events"][k]["status"]=="REACHED"]
    return min(events,key=lambda x:x["step"]) if events else {"status":"NOT_REACHED"}


def plot_progress(e,folder):
    files=[];cases=e["cases"]
    fig,ax=plt.subplots(figsize=(11,6))
    for c,color in zip(cases,COLORS):
        p=c["progress"]
        ax.plot(p["added_invaded_volume_m3"]*1e12,p["gdl_saturation"],c=color,
                ls="--" if c["name"]=="B0_blocked" else "-",label=c["name"])
        event=c["events"][EVENT_NAMES[-1]]
        if event["status"]=="REACHED":ax.scatter(event["added_invaded_volume_m3"]*1e12,event["gdl_saturation"],marker="*",c=color,s=95,zorder=4)
    ax.set(xlabel="Cumulative post-initialization invaded volume [nL]",ylabel="GDL saturation (GDL pore + throat void only)",ylim=(0,1.03))
    ax.grid(alpha=.2);ax.legend(fontsize=9,ncol=2,loc="lower right")
    files.append(_finish(fig,folder,"04_GDL_saturation_vs_invaded_volume.png","Progression • stars: first connected any-channel breakthrough"))
    fig,axs=plt.subplots(1,2,figsize=(14,6),sharey=True)
    events=[("Direct GDL",lambda c:c["events"][EVENT_NAMES[5]],"o"),
            ("Groove mouth",_first_mouth,"s"),("Any channel",lambda c:c["events"][EVENT_NAMES[6]],"*")]
    for ax,prop,scale,label in zip(axs,("added_invaded_volume_m3","pressure_envelope_pa"),(1e12,1e-3),
                                   ("Added volume at event [nL]","Maximum preceding entry barrier [kPa]")):
        for j,(name,find,marker) in enumerate(events):
            for i,c in enumerate(cases):
                event=find(c);y=i+(j-1)*.20
                if event["status"]=="REACHED":ax.scatter(event[prop]*scale,y,marker=marker,s=70,color=COLORS[j],label=name if i==0 else None)
                else:ax.text(.04,y,"NOT REACHED",transform=ax.get_yaxis_transform(),fontsize=7,color=COLORS[j],va="center")
        ax.set_xlabel(label);ax.grid(axis="x",alpha=.2)
        ax.set_yticks(range(len(cases)),[c["name"] for c in cases])
    axs[0].invert_yaxis()
    handles=[Line2D([],[],marker=m,color=COLORS[i],ls="",label=n) for i,(n,_,m) in enumerate(events)]
    fig.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,.075),ncol=3)
    files.append(_finish(fig,folder,"05_channel_breakthrough_comparison.png","Distinct event types and units; milestones are NOT equal-volume comparisons",bottom=.22))
    fig,axs=plt.subplots(1,2,figsize=(13,6),sharey=True)
    for gid,ax in enumerate(axs,1):
        for c,color in zip(cases[2:],COLORS[2:]):
            p=c["progress"];key=f"groove_{gid}_saturation"
            ax.plot(p["added_invaded_volume_m3"]*1e12,p[key],color=color,label=c["name"])
            mouth_mask=(c["mouth_left"]|c["mouth_right"]) & (c["groove_id"]==gid-1) & (c["pore_sequence"]>=0)
            if mouth_mask.any():
                index=int(c["pore_sequence"][mouth_mask].min())
                ax.scatter(p["added_invaded_volume_m3"][index]*1e12,p[key][index],s=100,marker="*",color=color)
        ax.set(title=f"Groove {gid}",xlabel="Added invaded volume [nL]",ylabel="Groove saturation (separate void denominator)",ylim=(-.02,1.03))
        ax.grid(alpha=.2)
    axs[1].legend(fontsize=9)
    files.append(_finish(fig,folder,"06_groove_occupancy_vs_invaded_volume.png","Uncalibrated barriers • stars: first mouth reached by each groove"))
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    finite=cases[3:];alpha=[c["interface_factor"] for c in finite]
    values=[[(c["events"][EVENT_NAMES[0]]["added_invaded_volume_m3"]*1e12) for c in finite],
            [matched_stage(e,c)["groove_saturation"] for c in finite],
            [c["events"][EVENT_NAMES[-1]]["added_invaded_volume_m3"]*1e12 for c in finite],
            [c["events"][EVENT_NAMES[0]]["pressure_envelope_pa"]/1000 for c in finite]]
    for ax,val,title in zip(axs.ravel(),values,("First interface entry: added volume [nL]", "Groove saturation at matched added volume", "First any-channel breakthrough: added volume [nL]", "Pressure envelope at first interface entry [kPa]")):
        ax.scatter(alpha,val,s=65,c=RED)
        ax.set(xlabel="Assumed interface factor α_i = P_interface / P_GDL,ref",ylabel=title)
        ax.set_xscale("log");ax.set_xticks(alpha,[f"{a:g}" for a in alpha]);ax.grid(alpha=.2)
    files.append(_finish(fig,folder,"07_interface_entry_sensitivity.png",
        f"UNCALIBRATED sensitivity; independent axial α_g={e['config']['groove_axial_entry_pressure_factor']:g} "
        f"and mouth α_m={e['config']['mouth_entry_pressure_factor']:g}",bottom=.13))
    a,b=cases[:2];fig,axs=plt.subplots(1,2,figsize=(12,6))
    dp=b["pore_sequence"][b["pore_gdl"]]-a["pore_sequence"]
    dt=b["throat_sequence"][b["throat_gdl"]]-a["throat_sequence"]
    axs[0].scatter(np.arange(len(dp)),dp,s=5,label="GDL pore sequence difference")
    axs[0].scatter(np.arange(len(dt)),dt,s=3,alpha=.5,label="GDL throat sequence difference")
    axs[0].axhline(0,color="black",ls="--",lw=.7)
    axs[0].set(xlabel="Original GDL element ID",ylabel="B0 − A invasion sequence",ylim=(-1,1));axs[0].legend(fontsize=8)
    pa,pb=a["progress"],b["progress"]
    axs[1].plot(pa["added_invaded_volume_m3"]*1e12,pb["gdl_saturation"]-pa["gdl_saturation"],color=BLUE)
    axs[1].set(xlabel="Added invaded volume [nL]",ylabel="B0 − A GDL saturation",ylim=(-.01,.01))
    axs[1].text(.05,.90,f"Pore mismatches: {np.count_nonzero(dp)}\nThroat mismatches: {np.count_nonzero(dt)}\nInvaded disconnected groove/mouth nodes: "
                f"{np.count_nonzero(b['pore_sequence'][~b['pore_gdl']]>=0)}",transform=axs[1].transAxes,fontsize=11,va="top")
    for ax in axs:ax.grid(alpha=.2)
    files.append(_finish(fig,folder,"08_flat_vs_blocked_control.png","Graph-level blocking; exact ties ordered by original throat ID; physical GDL pressures identical"))
    return files


def plot_experiment(experiment, output_dir):
    """Eight figures from saved result arrays; no geometry/physics recalculation."""
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    return plot_distributions(experiment,folder)+plot_progress(experiment,folder)
