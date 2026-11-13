"""Reconstruct and render saved G1.3 states. No simulation/package imports.

Invaded sequences are event order, not time. This helper is deliberately
loadable by file path, independently of production package initialization.
"""
from __future__ import annotations

from collections import deque
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CASE_NAMES = ("A_flat", "B0_blocked", "B1_ideal", "B2_interface_0.25", "B2_interface_1", "B2_interface_4")
PANEL_STAGES = ("before_first_groove_entry", "first_groove_entry", "groove_1_25_percent", "groove_1_50_percent",
                "groove_1_full", "first_groove_mouth_breakthrough", "first_entry_groove_2", "groove_2_50_percent", "both_grooves_full")
TITLES = ("Before groove entry", "First groove entry", "Groove 1 reaches 25%", "Groove 1 reaches 50%",
          "Groove 1 full", "First groove-mouth breakthrough", "First entry into groove 2", "Groove 2 reaches 50%", "Both grooves full")
BLUE, DARK, RED, ORANGE, GRAY = "#1762a3", "#12466e", "#cf3434", "#fa7c16", "#c9cfd5"
COLORS = ("#b77700", "#159b78", "#b32f62", "#7045b5")
FOOTER = "No new IP simulation — No condensation — No continuous liquid drainage"
SAT_ATOL = 64 * np.finfo(float).eps  # equality protection only; no interpolated occupancy


def load_case(folder, name):
    path = Path(folder) / (name + "_invasion.npz")
    if not path.is_file():
        raise FileNotFoundError(f"Required saved dataset is missing: {path}")
    with np.load(path, allow_pickle=False) as saved:
        c = {k: saved[k].copy() for k in saved.files if not k.startswith("progress__") and k != "metadata_json"}
        c["progress"] = {k.removeprefix("progress__"): saved[k].copy() for k in saved.files if k.startswith("progress__")}
        c["metadata"] = json.loads(str(saved["metadata_json"]))
    required = ("coords", "conns", "pore_sequence", "throat_sequence", "pore_volume_m3", "throat_volume_m3",
                "pore_gdl", "throat_gdl", "pore_groove", "groove_id", "mouth_left", "mouth_right", "throat_interface",
                "throat_axial", "throat_mouth", "inlets", "top_channel", "entry_pressure_pa")
    missing = [k for k in required if k not in c]
    for key in ("step", "added_invaded_volume_m3", "gdl_liquid_volume_m3", "groove_liquid_volume_m3", "total_liquid_volume_m3",
                "gdl_saturation", "groove_saturation", "groove_1_saturation", "groove_2_saturation", "pressure_envelope_pa"):
        if key not in c["progress"]:missing.append("progress__" + key)
    if missing:
        raise ValueError(f"Incomplete saved dataset {path.name}: {missing}")
    if c["metadata"]["name"] != name:
        raise ValueError(f"Saved case name mismatch: {path.name}")
    c["name"] = name
    return c


def read_inputs(folder):
    folder = Path(folder)
    cases = {name: load_case(folder, name) for name in CASE_NAMES}
    records = {}
    for name in ("ip_invasion_events.csv", "ip_breakthroughs.csv", "ip_comparison_stages.csv", "ip_volume_balance.csv"):
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            records[name] = list(csv.DictReader(stream))
    for name in ("ip_assumptions.json", "ip_test_config.json"):
        records[name] = json.loads((folder / name).read_text(encoding="utf-8"))
    return cases, records


def occupancy(c, step):
    if step < 0 or step > c["progress"]["step"][-1]:
        raise ValueError("Selected invasion step outside saved history")
    p, t = c["pore_sequence"], c["throat_sequence"]
    return (p >= 0) & (p <= step), (t >= 0) & (t <= step)


def first_step(c, mask):
    indices = np.flatnonzero(mask)
    return int(c["progress"]["step"][indices[0]]) if indices.size else None


def first_pore_step(c, mask):
    seq = c["pore_sequence"][mask & (c["pore_sequence"] >= 0)]
    return int(seq.min()) if seq.size else None


def first_throat_step(c, mask):
    seq = c["throat_sequence"][mask & (c["throat_sequence"] >= 0)]
    return int(seq.min()) if seq.size else None


def milestone_steps(c):
    p = c["progress"]
    entry = first_throat_step(c, c["throat_interface"])
    g1, g2 = p["groove_1_saturation"], p["groove_2_saturation"]
    # First true saved event reaching a threshold; tolerance protects sums
    # such as 0.9999999999999998, never creates a partially filled pore.
    reached = lambda field, target: first_step(c, field >= target - SAT_ATOL)
    return dict(zip(PANEL_STAGES, (
        None if entry is None else max(0, entry - 1), entry, reached(g1, .25), reached(g1, .50), reached(g1, 1),
        first_pore_step(c, c["mouth_left"] | c["mouth_right"]),
        first_pore_step(c, c["pore_groove"] & (c["groove_id"] == 1)), reached(g2, .50),
        first_step(c, (g1 >= 1 - SAT_ATOL) & (g2 >= 1 - SAT_ATOL)),
    ))) | {
        "first_left_mouth_breakthrough": first_pore_step(c, c["mouth_left"]),
        "first_right_mouth_breakthrough": first_pore_step(c, c["mouth_right"]),
    }


def reconstruct_stage(c, step):
    """Independently sum occupied storage and compare to saved progression."""
    occupied, throats = occupancy(c, step)
    pv, tv = c["pore_volume_m3"], c["throat_volume_m3"]
    seed = float(pv[c["inlets"]].sum())
    gdl = float(pv[occupied & c["pore_gdl"]].sum() + tv[throats & c["throat_gdl"]].sum())
    groove = float(pv[occupied & c["pore_groove"]].sum())
    gdl_void = float(pv[c["pore_gdl"]].sum() + tv[c["throat_gdl"]].sum())
    groove_void = float(pv[c["pore_groove"]].sum())
    result = {"case": c["name"], "step": int(step), "status": "REACHED", "initial_seed_volume_m3": seed,
        "gdl_liquid_volume_m3": gdl, "groove_liquid_volume_m3": groove,
        "total_liquid_volume_m3": gdl + groove, "added_invaded_volume_m3": gdl + groove - seed,
        "gdl_saturation": gdl / gdl_void, "groove_saturation": groove / groove_void if groove_void else 0.,
        "left_mouth_breakthrough": bool(np.any(occupied & c["mouth_left"])),
        "right_mouth_breakthrough": bool(np.any(occupied & c["mouth_right"])),
        "channel_mouth_breakthrough": bool(np.any(occupied & (c["mouth_left"] | c["mouth_right"]))),
        "pressure_envelope_pa": float(c["entry_pressure_pa"][throats].max()) if throats.any() else 0.,
        "invaded_gdl_pore_count": int(np.count_nonzero(occupied & c["pore_gdl"]))}
    for gid in (0, 1):
        mask = c["pore_groove"] & (c["groove_id"] == gid)
        result[f"groove_{gid+1}_saturation"] = float(pv[mask & occupied].sum() / pv[mask].sum()) if mask.any() else 0.
    where = np.flatnonzero(c["progress"]["step"] == step)
    if where.size != 1:
        raise ValueError("Selected step must be present exactly once in saved progression")
    index = int(where[0]); residuals = {}
    for key in result.keys() & c["progress"].keys():
        actual, expected = result[key], c["progress"][key][index]
        atol = 1e-25 if "volume" in key else 1e-12
        if not np.isclose(actual, expected, rtol=1e-12, atol=atol):
            raise ValueError(f"Reconstruction differs from saved progression: {c['name']} step {step}, {key}: {actual} != {expected}")
        residuals[key] = float(actual - expected)
    if np.any(c["pore_volume_m3"][c["mouth_left"] | c["mouth_right"]] != 0) or np.any(tv[~c["throat_gdl"]] != 0):
        raise ValueError("Saved G1 zero-storage mouth/connection convention violated")
    result["maximum_volume_reconstruction_residual_m3"] = max((abs(v) for k,v in residuals.items() if "volume" in k),default=0.)
    return result


def validate_path(c, step, path, targets=None):
    p, t = occupancy(c, step)
    pores, throats = np.asarray(path["pores"], int), np.asarray(path["throats"], int)
    if not len(pores) or len(pores) != len(throats) + 1 or pores[0] not in c["inlets"]:
        raise ValueError("Invalid saved inlet witness path")
    if not p[pores].all() or not t[throats].all():
        raise ValueError("Highlighted path contains uninvaded elements")
    for i,j,k in zip(pores[:-1],pores[1:],throats):
        if set((int(i),int(j))) != set(map(int,c["conns"][k])):
            raise ValueError("Highlighted path is not connected through saved throats")
    if targets is not None and pores[-1] not in targets:
        raise ValueError("Witness does not reach the specified target")
    return True


def graph_witness(c, step, targets):
    """Read-only BFS on already invaded edges; not an invasion algorithm."""
    p,t=occupancy(c,step);adj=[[] for _ in p]
    for k in np.flatnonzero(t):
        i,j=c["conns"][k]
        if not p[i] or not p[j]:raise ValueError("Invaded edge has an uninvaded endpoint")
        adj[i].append((int(j),int(k)));adj[j].append((int(i),int(k)))
    parent={int(i):(None,None) for i in c["inlets"] if p[i]}; queue=deque(parent); targets=set(map(int,targets))
    while queue:
        i=queue.popleft()
        if i in targets:
            pores,throats=[i],[]
            while parent[i][0] is not None:
                i,k=parent[i];pores.append(i);throats.append(k)
            return {"pores":pores[::-1],"throats":throats[::-1]}
        for j,k in adj[i]:
            if j not in parent:parent[j]=(i,k);queue.append(j)
    return None


def event_witness(c, event, step, targets, records):
    rows=[r for r in records["ip_invasion_events.csv"] if r["case"]==c["name"] and r["event"]==event]
    if len(rows)!=1 or rows[0]["status"]!="REACHED" or int(rows[0]["step"])!=step:
        raise ValueError(f"Saved event CSV disagrees with sequence: {c['name']} {event}")
    row=rows[0]
    path=json.loads(row["witness_path"]) if row.get("witness_path") else graph_witness(c,step,targets)
    if path is None:raise ValueError("No connected invaded path to saved event")
    validate_path(c,step,path,targets)
    return {"source":"saved CSV witness" if row.get("witness_path") else "BFS of saved invaded graph",
            "step":step,"event":event,**path}


def nearest_stage(c, target):
    values=c["progress"]["added_invaded_volume_m3"]
    index=int(np.argmin(abs(values-target)))
    state=reconstruct_stage(c,int(c["progress"]["step"][index]))
    state.update(target_added_volume_m3=float(target),volume_mismatch_m3=state["added_invaded_volume_m3"]-target,
                 match_status="NEAREST_SAVED_EVENT" if target<=values[-1]+1e-25 else "TARGET_NOT_REACHABLE")
    return state


def prepare_visualizations(folder, selected_case="B1_ideal"):
    cases,records=read_inputs(folder)
    if selected_case not in CASE_NAMES[2:]:raise ValueError("Select B1_ideal or one of the saved B2 cases")
    states=[];milestones={};paths={};maximum_residual=0.
    for name,c in cases.items():
        steps=milestone_steps(c);milestones[name]=steps
        for label,step in steps.items():
            state={"case":name,"stage":label,"status":"NOT_REACHED"} if step is None else {"stage":label,**reconstruct_stage(c,step)}
            states.append(state)
            maximum_residual=max(maximum_residual,state.get("maximum_volume_reconstruction_residual_m3",0))
        # The saved CSVs must independently confirm each named entry/mouth event.
        mapped={"first_groove_entry":"first_GDL_groove_interface_invasion",
                "first_left_mouth_breakthrough":"first_left_groove_mouth_breakthrough",
                "first_right_mouth_breakthrough":"first_right_groove_mouth_breakthrough"}
        for label,event in mapped.items():
            step=steps[label]
            rows=[r for r in records["ip_invasion_events.csv"] if r["case"]==name and r["event"]==event]
            if len(rows)!=1:raise ValueError(f"Missing/duplicate saved event record: {name} {event}")
            if step is None:
                if rows[0]["status"]!="NOT_REACHED":raise ValueError("Saved event status mismatch")
            else:
                if rows[0]["status"]!="REACHED" or int(rows[0]["step"])!=step:raise ValueError("Saved event step mismatch")
                state=reconstruct_stage(c,step)
                for key in ("added_invaded_volume_m3","gdl_saturation","groove_saturation","pressure_envelope_pa"):
                    if not np.isclose(state[key],float(rows[0][key]),rtol=1e-12,atol=1e-25 if "volume" in key else 1e-12):
                        raise ValueError("Saved CSV event value mismatch: "+key)
                if "mouth" in label:
                    bt=[r for r in records["ip_breakthroughs.csv"] if r["case"]==name and r["event"]==event]
                    if len(bt)!=1 or int(bt[0]["step"])!=step:raise ValueError("Breakthrough CSV mismatch")
        if steps["first_groove_entry"] is not None:
            paths[name+"_entry"]=event_witness(c,"first_GDL_groove_interface_invasion",steps["first_groove_entry"],np.flatnonzero(c["pore_groove"]),records)
        first_mouth=steps["first_groove_mouth_breakthrough"]
        if first_mouth is not None:
            side="left" if steps["first_left_mouth_breakthrough"]==first_mouth else "right"
            paths[name+"_mouth"]=event_witness(c,f"first_{side}_groove_mouth_breakthrough",first_mouth,
                                             np.flatnonzero(c["mouth_"+side]),records)
    flat=cases["A_flat"]
    geometry_checks={name: bool(np.array_equal(c["coords"][c["pore_gdl"]],flat["coords"])
        and np.array_equal(c["conns"][c["throat_gdl"]],flat["conns"])
        and np.array_equal(c["inlets"],flat["inlets"])) for name,c in cases.items()}
    if not all(geometry_checks.values()):raise ValueError("Saved cases do not share the same original GDL/inlets")
    comparisons=[]
    for key in ("first_groove_mouth_breakthrough","both_grooves_full"):
        step=milestones[selected_case][key]
        if step is None:continue
        target=reconstruct_stage(cases[selected_case],step)["added_invaded_volume_m3"]
        # Preserve the physical milestone in the selected case even when a
        # zero-storage event has the same volume as its preceding step.
        grooved={"stage":"equal_volume_"+key,**reconstruct_stage(cases[selected_case],step),
                 "target_added_volume_m3":target,"volume_mismatch_m3":0.,"match_status":"EXACT_MILESTONE"}
        paired={"stage":"equal_volume_"+key,**nearest_stage(flat,target)}
        comparisons.append({"milestone":key,"flat":paired,"grooved":grooved})
        states.extend((paired,grooved))
    # Common volume is derived from the saved B1 first mouth event, not a
    # hard-coded volume or a parameter selected by plotting appearance.
    reference=milestones["B1_ideal"]["first_groove_mouth_breakthrough"]
    if reference is None:raise ValueError("Saved B1 first-mouth reference milestone was not reached")
    target=reconstruct_stage(cases["B1_ideal"],reference)["added_invaded_volume_m3"]
    assumption_comparison=[]
    for name in CASE_NAMES[2:]:
        row={"stage":"entry_assumptions_common_added_volume",**nearest_stage(cases[name],target)}
        assumption_comparison.append(row);states.append(row)
    event_aligned=[]
    for comparison in comparisons:
        if comparison["flat"]["match_status"]!="TARGET_NOT_REACHABLE":continue
        key=comparison["milestone"];rows=[]
        for name in CASE_NAMES[2:]:
            step=milestones[name][key]
            row={"case":name,"stage":"event_aligned_"+key+"_NOT_equal_volume","status":"NOT_REACHED"} if step is None else {
                "stage":"event_aligned_"+key+"_NOT_equal_volume",**reconstruct_stage(cases[name],step)}
            rows.append(row);states.append(row)
        event_aligned.append({"milestone":key,"states":rows})
    repeat_selection={name:milestone_steps(c) for name,c in cases.items()}
    return {"cases":cases,"records":records,"selected_case":selected_case,"milestones":milestones,"states":states,
            "comparisons":comparisons,"assumption_comparison":assumption_comparison,"event_aligned_comparisons":event_aligned,"paths":paths,
            "checks":{"V3_occupancy_reconstruction":True,"V4_events_match_saved_CSV":True,"V5_nearest_volume_selection":True,
                      "V6_highlighted_paths_connected":True,"V7_geometry_consistent":all(geometry_checks.values()),
                      "V9_repeatable_milestone_selection":repeat_selection==milestones},
            "maximum_volume_reconstruction_residual_m3":maximum_residual}


def _source_hashes(folder):
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(folder).iterdir() if p.is_file()}


def _production_hashes():
    files=[]
    for sub in ("openpnm_project","configs","scripts","bpp_under_rib_groove_openpnm"):
        files.extend(p for p in (ROOT/sub).rglob("*") if p.suffix in (".py",".json",".ipynb",".md")
                     and "__pycache__" not in p.parts and "_runtime_validation_configs" not in p.parts)
    files.extend(ROOT.glob("*.ipynb"))
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def _write_csv(path, rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def _save(fig, output, name, subtitle, *, bottom=.13, top=.88):
    fig.suptitle("G1.3 — Post-processed invasion-percolation results\n"+subtitle,fontsize=15,weight="bold",y=.99)
    fig.text(.5,.02,FOOTER,ha="center",fontsize=10)
    fig.subplots_adjust(top=top,bottom=bottom,wspace=.20,hspace=.36)
    path=output/name
    try:fig.savefig(path,dpi=300,bbox_inches="tight",facecolor="white")
    finally:plt.close(fig)
    return path


def _legend(fig, y=.055):
    handles=[Line2D([],[],marker="o",ls="",c=GRAY,label="Uninvaded GDL"),Line2D([],[],marker="o",ls="",c=BLUE,label="Invaded GDL"),
             Line2D([],[],marker="s",ls="",mfc="none",c=RED,label="Unoccupied groove geometry"),Line2D([],[],marker="s",ls="",c=ORANGE,label="Occupied groove storage"),
             Line2D([],[],marker="*",ls="",mfc="#ffe05b",c="#60214f",ms=10,label="Reached groove mouth"),
             Line2D([],[],marker="D",ls="",c="#168f61",label="First wetted interface")]
    fig.legend(handles=handles,ncol=3,loc="lower center",bbox_to_anchor=(.5,y),fontsize=9)


def _box(ax, bounds, filled=False):
    x0,x1,y0,y1,z0,z1=np.asarray(bounds)*1e6
    v=np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]])
    if filled:
        faces=[[v[i] for i in ids] for ids in ((0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7))]
        ax.add_collection3d(Poly3DCollection(faces,facecolors=ORANGE,edgecolors="#c54d06",lw=.25,alpha=.75,zorder=4))
    else:
        ids=((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7))
        ax.add_collection3d(Line3DCollection([[v[i],v[j]] for i,j in ids],colors=RED,lw=.7,alpha=.55,zorder=3))


def _bounds(c):
    xyz=c["coords"][c["pore_gdl"]]
    bounds=[]
    for axis in range(3):
        centres=np.unique(xyz[:,axis]);spacing=np.diff(centres)
        if spacing.size==0 or not np.allclose(spacing,spacing[0],rtol=1e-10,atol=1e-15):
            raise ValueError("Saved structured GDL bounds are ambiguous")
        bounds.append((float(centres[0]-spacing[0]/2),float(centres[-1]+spacing[0]/2)))
    return np.array(bounds)*1e6


def _title(state, title):
    if state is None:return title+"\nNOT_REACHED"
    return (f"{title} • step {state['step']}\nAdded {state['added_invaded_volume_m3']*1e12:.4f} nL; GDL {state['gdl_saturation']*100:.2f}%\n"
            f"Groove 1 {state['groove_1_saturation']*100:.1f}%; Groove 2 {state['groove_2_saturation']*100:.1f}%")


def _interface_marker(c, step):
    event=first_throat_step(c,c["throat_interface"])
    if event is None or event>step:return np.array([],int)
    edges=np.flatnonzero(c["throat_interface"] & (c["throat_sequence"]==event))
    return edges


def draw_3d(ax,c,state,title,*,path=None):
    if state is None:
        ax.set_axis_off();ax.text2D(.1,.5,title+"\nNOT_REACHED",transform=ax.transAxes);return
    step=state["step"];p,t=occupancy(c,step);xyz=c["coords"]*1e6;g=c["pore_gdl"]
    ax.scatter(*xyz[g & ~p].T,s=3,color=GRAY,alpha=.16,depthshade=False,zorder=1)
    ax.add_collection3d(Line3DCollection(xyz[c["conns"][t & c["throat_gdl"]]],colors=DARK,lw=.5,alpha=.35,zorder=2))
    ax.scatter(*xyz[g & p].T,s=6,color=BLUE,alpha=.70,depthshade=False,zorder=2)
    rib=np.asarray(c["metadata"]["rib_y_bounds_m"])*1e6
    for geom in c["metadata"].get("groove_geometry",[]):
        _box(ax,[geom["x_start_m"],geom["x_end_m"],rib[0]*1e-6,rib[1]*1e-6,geom["z_bottom_m"],geom["z_roof_m"]])
    for seg in c["metadata"].get("segments",[]):
        if p[seg["pore_id"]]:
            geom=c["metadata"]["groove_geometry"][seg["groove_id"]]
            _box(ax,[*seg["footprint_xy_m"],geom["z_bottom_m"],geom["z_roof_m"]],filled=True)
    ax.add_collection3d(Line3DCollection(xyz[c["conns"][t & ~c["throat_gdl"]]],colors=ORANGE,lw=2,alpha=.95,zorder=5))
    mouths=c["mouth_left"]|c["mouth_right"]
    ax.scatter(*xyz[mouths & ~p].T,s=25,facecolors="none",edgecolors=RED,marker="D",depthshade=False,zorder=6)
    ax.scatter(*xyz[mouths & p].T,s=85,c="#ffe05b",edgecolors="#60214f",marker="*",depthshade=False,zorder=9)
    entry=_interface_marker(c,step)
    if entry.size:
        ax.add_collection3d(Line3DCollection(xyz[c["conns"][entry]],colors="#168f61",lw=2.7,zorder=7))
        ax.scatter(*xyz[c["conns"][entry,1]].T,marker="D",s=22,c="#168f61",zorder=8,depthshade=False)
    if path is not None:
        line=xyz[path["pores"]]
        ax.plot(*line.T,c="#bd1087",lw=3,zorder=12)
        ax.scatter(*line[0],marker="v",s=100,c="#14b98b",edgecolors="black",zorder=13,depthshade=False)
        ax.scatter(*line[-1],marker="*",s=190,c="#ffe05b",edgecolors="black",zorder=13,depthshade=False)
    bounds=_bounds(c);roof=max((g["z_roof_m"]*1e6 for g in c["metadata"].get("groove_geometry",[])),default=bounds[2,1]+80)
    # Same geometry frame and camera for every panel, including flat cases.
    zmax=max(roof+40,bounds[2,1]+120)
    for y in rib:ax.plot(bounds[0],[y,y],[bounds[2,1]]*2,c="#78858e",ls="--",lw=.8)
    ax.set(xlim=bounds[0],ylim=bounds[1],zlim=(bounds[2,0],zmax))
    ax.set_xticks([bounds[0,0],bounds[0,1]]);ax.set_yticks([bounds[1,0],*rib,bounds[1,1]]);ax.set_zticks([0,bounds[2,1],roof])
    ax.text2D(.08,.01,"x [µm]",transform=ax.transAxes,fontsize=8)
    ax.text2D(.55,.08,"y [µm]",transform=ax.transAxes,fontsize=8)
    ax.text2D(.94,.78,"z [µm]",transform=ax.transAxes,fontsize=8)
    ax.set_box_aspect([bounds[0,1]-bounds[0,0],bounds[1,1]-bounds[1,0],zmax]);ax.view_init(elev=27,azim=-38)
    ax.tick_params(labelsize=7,pad=0);ax.set_title(_title(state,title),fontsize=9,pad=12)


def draw_xy(ax,c,state,title,*,path=None):
    if state is None:
        ax.set_axis_off();ax.text(.1,.5,title+"\nNOT_REACHED",transform=ax.transAxes);return
    p,t=occupancy(c,state["step"]);xyz=c["coords"]*1e6;rib=np.asarray(c["metadata"]["rib_y_bounds_m"])*1e6
    bounds=_bounds(c);padding=(rib[1]-rib[0])*.125
    lo,hi=rib[0]-padding,rib[1]+padding
    ax.axhspan(lo,rib[0],color="#e3f1f8");ax.axhspan(rib[0],rib[1],color="#eeece7");ax.axhspan(rib[1],hi,color="#e3f1f8")
    surf=c["pore_gdl"] & np.isclose(xyz[:,2],xyz[c["pore_gdl"],2].max())
    ax.scatter(xyz[surf & ~p,0],xyz[surf & ~p,1],s=8,c=GRAY,zorder=2)
    ax.scatter(xyz[surf & p,0],xyz[surf & p,1],s=13,c=BLUE,zorder=3)
    for seg in c["metadata"].get("segments",[]):
        x0,x1,y0,y1=np.asarray(seg["footprint_xy_m"])*1e6
        ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor=ORANGE if p[seg["pore_id"]] else "none",edgecolor=RED,lw=.45,zorder=4))
    axial=t & c["throat_axial"]
    ax.add_collection(LineCollection(xyz[c["conns"][axial]][:,:,:2],colors=ORANGE,lw=2.4,zorder=5))
    mouths=c["mouth_left"]|c["mouth_right"]
    ax.scatter(xyz[mouths & ~p,0],xyz[mouths & ~p,1],facecolors="none",edgecolors=RED,marker="D",s=20,zorder=6)
    ax.scatter(xyz[mouths & p,0],xyz[mouths & p,1],c="#ffe05b",edgecolors="#60214f",marker="*",s=95,zorder=9)
    entry=_interface_marker(c,state["step"])
    if entry.size:
        ax.add_collection(LineCollection(xyz[c["conns"][entry]][:,:,:2],colors="#168f61",lw=2.5,zorder=7))
        node=c["conns"][entry,1]
        ax.scatter(xyz[node,0],xyz[node,1],marker="D",s=32,c="#168f61",zorder=8)
    if path is not None:
        line=xyz[path["pores"]]
        ax.plot(line[:,0],line[:,1],color="#bd1087",lw=2.5,zorder=10)
        ax.scatter(line[0,0],line[0,1],c="#14b98b",edgecolors="black",marker="v",s=85,zorder=11)
        ax.scatter(line[-1,0],line[-1,1],c="#ffe05b",edgecolors="black",marker="*",s=160,zorder=11)
    for y in (lo+padding/2,hi-padding/2):
        ax.text(bounds[0].mean(),y,"Channel (zoom)",ha="center",va="center",fontsize=7,color="#52606c",
                bbox={"facecolor":"white","edgecolor":"none","alpha":.78,"pad":1.5},zorder=12)
    ax.text(bounds[0,1]+8,rib.mean(),"Rib",rotation=90,va="center",fontsize=7,color="#52606c")
    ax.set(xlim=(bounds[0,0]-10,bounds[0,1]+40),ylim=(lo,hi),xlabel="x [µm]",ylabel="y [µm]")
    ax.set_xticks([0,90,230,320]);ax.set_yticks([lo,*rib,hi]);ax.set_aspect("equal")
    ax.tick_params(labelsize=7);ax.set_title(_title(state,title),fontsize=9,pad=12)


def _selected_state(data,key):
    c=data["cases"][data["selected_case"]];step=data["milestones"][c["name"]][key]
    return None if step is None else reconstruct_stage(c,step)


def generate_figures(data,output):
    c=data["cases"][data["selected_case"]];short=c["name"].split("_")[0];files=[]
    for projection,filename in (("3d",f"01_{short}_3d_filling_milestones.png"),("xy",f"02_{short}_xy_filling_milestones.png")):
        fig=plt.figure(figsize=(19,17) if projection=="3d" else (14,17))
        for i,(key,label) in enumerate(zip(PANEL_STAGES,TITLES),1):
            ax=fig.add_subplot(3,3,i,projection="3d",computed_zorder=False) if projection=="3d" else fig.add_subplot(3,3,i)
            (draw_3d if projection=="3d" else draw_xy)(ax,c,_selected_state(data,key),f"{i}. {label}")
        _legend(fig)
        files.append(_save(fig,output,filename,c["name"]+" • saved invasion milestones; event steps are not physical time",bottom=.12,top=.91))
    fig=plt.figure(figsize=(16,13))
    for row,comparison in enumerate(data["comparisons"]):
        for col,(name,state) in enumerate((("A_flat",comparison["flat"]),(c["name"],comparison["grooved"]))):
            ax=fig.add_subplot(2,2,row*2+col+1,projection="3d",computed_zorder=False)
            target=state["target_added_volume_m3"]*1e12;mismatch=state["volume_mismatch_m3"]*1e12
            milestone_label="First groove mouth" if row==0 else "Both grooves full"
            label=f"{name} • target milestone: {milestone_label}\nTarget {target:.4f} nL; mismatch {mismatch:+.4f} nL"
            if state["match_status"]=="TARGET_NOT_REACHABLE":label+="\nTARGET NOT REACHABLE — unequal volume"
            draw_3d(ax,data["cases"][name],state,label)
    _legend(fig)
    files.append(_save(fig,output,"03_flat_vs_grooved_equal_volume.png","Nearest-event volume matching: first groove-mouth breakthrough and both grooves full",bottom=.14,top=.87))
    fig,axes=plt.subplots(1,2,figsize=(14,7),sharey=True)
    for gid,ax in enumerate(axes):
        for name,color in zip(CASE_NAMES[2:],COLORS):
            case=data["cases"][name];p=case["progress"];key=f"groove_{gid+1}_saturation"
            ax.step(p["added_invaded_volume_m3"]*1e12,p[key],where="post",color=color,label=name)
            entry=first_pore_step(case,case["pore_groove"] & (case["groove_id"]==gid))
            mouth=first_pore_step(case,(case["mouth_left"]|case["mouth_right"]) & (case["groove_id"]==gid))
            full=first_step(case,p[key]>=1-SAT_ATOL)
            for s,marker,size,fill in ((entry,"^",50,True),(full,"o",150,False),(mouth,"*",90,True)):
                if s is not None:
                    ax.scatter(p["added_invaded_volume_m3"][s]*1e12,p[key][s],marker=marker,s=size,
                               facecolors=color if fill else "none",edgecolors=color,zorder=5)
        ax.set(title=f"Groove {gid+1}",xlabel="Added invaded volume [nL]",ylabel="Individual groove saturation",ylim=(-.02,1.08));ax.grid(alpha=.2)
    axes[1].legend(fontsize=9,loc="lower right")
    handles=[Line2D([],[],ls="",marker=m,c="black",mfc="none" if m=="o" else "black",label=l) for m,l in (("^","First entry"),("o","Full groove storage"),("*","First mouth breakthrough"))]
    fig.legend(handles=handles,ncol=3,loc="lower center",bbox_to_anchor=(.5,.09),fontsize=9)
    files.append(_save(fig,output,"04_groove1_groove2_occupancy.png","Zero-storage mouth events can share volume with full occupancy but occur at different steps",bottom=.25))
    fig=plt.figure(figsize=(15,9));path=data["paths"].get(c["name"]+"_mouth")
    state=None if path is None else reconstruct_stage(c,path["step"])
    ax=fig.add_subplot(1,2,1,projection="3d",computed_zorder=False);draw_3d(ax,c,state,"Saved connected inlet-to-mouth witness",path=path)
    ax=fig.add_subplot(1,2,2);draw_xy(ax,c,state,"Same witness, x–y projection",path=path)
    if path is not None:
        ax.text(.5,-.16,"Projection can overlap; connectivity uses saved throat IDs, not visual proximity.",transform=ax.transAxes,ha="center",fontsize=8)
    handles=[Line2D([],[],c="#bd1087",lw=3,label="Saved connected witness"),Line2D([],[],ls="",marker="v",c="#14b98b",label="Bottom inlet"),Line2D([],[],ls="",marker="*",c="#d5a100",label="Reached groove mouth")]
    fig.legend(handles=handles,ncol=3,loc="lower center",bbox_to_anchor=(.5,.08),fontsize=10)
    files.append(_save(fig,output,"05_connected_invasion_path.png",c["name"]+" • every highlighted pore/throat is invaded at the saved breakthrough event",bottom=.23,top=.86))
    fig=plt.figure(figsize=(14,12))
    for i,row in enumerate(data["assumption_comparison"],1):
        case=data["cases"][row["case"]];ax=fig.add_subplot(2,2,i,projection="3d",computed_zorder=False)
        draw_3d(ax,case,row,f"{case['name']} • mismatch {row['volume_mismatch_m3']*1e12:+.4f} nL")
    _legend(fig)
    target=data["assumption_comparison"][0]["target_added_volume_m3"]*1e12
    files.append(_save(fig,output,"06_entry_assumption_comparison.png",f"UNCALIBRATED barriers • common added-volume target {target:.4f} nL (saved B1 first mouth)",bottom=.15,top=.88))
    for index,comparison in enumerate(data["event_aligned_comparisons"],7):
        fig=plt.figure(figsize=(14,12))
        for i,row in enumerate(comparison["states"],1):
            ax=fig.add_subplot(2,2,i,projection="3d",computed_zorder=False)
            case=data["cases"][row["case"]]
            draw_3d(ax,case,row if row["status"]=="REACHED" else None,row["case"])
        _legend(fig)
        files.append(_save(fig,output,f"{index:02d}_event_aligned_{comparison['milestone']}.png",
            f"EVENT-ALIGNED — DIFFERENT ADDED VOLUMES\n{comparison['milestone']}; selected milestone exceeds flat reachable storage",bottom=.15,top=.85))
    return files


def write_report(data,output,verification):
    selected=data["selected_case"]
    lines=["# G1.3 — Saved invasion milestone visualizations","",FOOTER,"",
           f"Selected case: **{selected}**. All geometry, invasion sequences and physical assumptions were read from existing NPZ/CSV/JSON files. "
           "No OpenPNM or production-package import is permitted in the one-shot plotting process.","",
           "## Milestones","","| Milestone | Step | Added volume [nL] | GDL saturation | Groove 1 | Groove 2 | Left / right mouth reached |",
           "|---|---:|---:|---:|---:|---:|---|"]
    for row in data["states"]:
        if row["case"]!=selected or row["stage"] not in data["milestones"][selected]:continue
        if row["status"]=="NOT_REACHED":lines.append(f"| {row['stage']} | NOT_REACHED | — | — | — | — | — |");continue
        lines.append(f"| {row['stage']} | {row['step']} | {row['added_invaded_volume_m3']*1e12:.8f} | {row['gdl_saturation']:.6f} | "
                     f"{row['groove_1_saturation']:.6f} | {row['groove_2_saturation']:.6f} | {row['left_mouth_breakthrough']} / {row['right_mouth_breakthrough']} |")
    seed=data["cases"][selected]["pore_volume_m3"][data["cases"][selected]["inlets"]].sum()*1e12
    lines += ["",f"Initial inlet liquid inventory: **{seed:.9f} nL**, included in total storage and excluded from added volume. "
              "Mouth nodes and new connecting throats store zero liquid.","",
              "The 25% milestone selects the first whole-pore state reaching at least 25%; 30 equal segments yield 8/30 = 26.67%. "
              "Saturation equality tolerance only protects floating-point summation. No occupancy is interpolated.","",
              "Groove 1 full occupancy and first mouth breakthrough can have exactly the same volume but different event steps. "
              "The mouth is a zero-storage node; reaching it establishes an additional connected path, not additional stored water.","",
              "## Equal added-volume comparisons","","| Target milestone | Flat step | Flat actual [nL] | Grooved step | Grooved actual [nL] | Flat mismatch [nL] | Match status |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for row in data["comparisons"]:
        a,b=row["flat"],row["grooved"]
        lines.append(f"| {row['milestone']} | {a['step']} | {a['added_invaded_volume_m3']*1e12:.8f} | {b['step']} | {b['added_invaded_volume_m3']*1e12:.8f} | {a['volume_mismatch_m3']*1e12:+.8f} | {a['match_status']} |")
    lines += ["","Flat uses the nearest available saved added-volume event. Selected grooved milestones retain their exact event step, "
              "including zero-volume mouth events. Unreachable targets are marked explicitly as unequal-volume comparisons. "
              "When a selected milestone exceeds flat reachable storage, additional event-aligned comparisons show the same milestone "
              "for each unblocked case and explicitly label their different added volumes.","",
              "## Entry assumptions and scientific interpretation","",
              "Figure 06 compares the four unblocked saved cases at the added volume of the saved B1 first-mouth event. "
              "Thresholds remain hypothetical; their unchanged stored factors are listed below. Earlier groove filling under low barriers "
              "does not establish calibrated contact-angle behavior. The earliest saved event is selected if multiple events share an equally near volume; "
              "Figure 03 retains the exact selected physical milestone instead.","",
              "| Saved case | Interface factor | Axial factor | Mouth factor |","|---|---:|---:|---:|"]
    for name in CASE_NAMES[2:]:
        meta=data["cases"][name]["metadata"]
        lines.append(f"| {name} | {meta['interface_factor']:g} | {meta['axial_factor']:g} | {meta['mouth_factor']:g} |")
    lines += ["",
              "These figures show occupied storage and connected invasion pathways. Any reduction in GDL occupancy at matched total added volume can "
              "be caused by the additional groove storage. IP event order is not physical time. No velocity, drainage/removal rate, steady-state flooding "
              "or fuel-cell performance is predicted. No under-rib reinjection, new inlet, capillary model or G2 implementation is introduced.","",
              "## Verification","",f"Status: **{verification['status']}**. Occupancy sums checked independently against saved progression; "
              f"maximum reconstructed-volume difference {verification['maximum_volume_reconstruction_residual_m3']:.5g} m³. "
              "CSV event steps/values, left/right breakthroughs, graph witnesses, shared GDL geometry and repeatable stage selection are checked. "
              "Source/result hashes before and after are recorded in visualization_verification.json.","",
              "Run: `python scripts/plot_microgroove_ip_milestones.py --run-once --case B1_ideal`. "
              "Optional `--input-dir` selects another saved diagnostic folder. Secondary cases write to their own subfolders below milestone_visualizations.",""]
    (output/"visualization_report.md").write_text("\n".join(lines),encoding="utf-8")


def run_visualization(input_dir,selected_case="B1_ideal",*,guard=None):
    import sys
    folder=Path(input_dir).resolve()
    if not folder.is_dir():raise FileNotFoundError(f"Saved G1.3 input directory does not exist: {folder}")
    source_before=_source_hashes(folder);production_before=_production_hashes()
    output=folder/"milestone_visualizations"
    if selected_case!="B1_ideal":output=output/selected_case
    output.mkdir(parents=True,exist_ok=True)
    verification={"status":"RUNNING","input_directory":str(folder),"output_directory":str(output)}
    error=None;data=None
    try:
        data=prepare_visualizations(folder,selected_case)
        # Check repeatability before rendering; arrays and labels must be identical.
        signature=json.dumps(data["states"],sort_keys=True,allow_nan=False)
        repeated=prepare_visualizations(folder,selected_case)
        if signature!=json.dumps(repeated["states"],sort_keys=True,allow_nan=False):raise ValueError("Stage reconstruction is not repeatable")
        plots=generate_figures(data,output)
        _write_csv(output/"visualization_stages.csv",data["states"])
        verification.update(status="PASS",checks=data["checks"],plots=[p.name for p in plots],
            selected_case=selected_case,selected_milestones=data["milestones"],highlighted_paths=data["paths"],
            reconstructed_stage_count=sum(s["status"]=="REACHED" for s in data["states"]),
            maximum_volume_reconstruction_residual_m3=data["maximum_volume_reconstruction_residual_m3"],
            V9_stage_and_label_signature_sha256=hashlib.sha256(signature.encode()).hexdigest())
    except BaseException as exc:
        error=exc;verification.update(status="FAIL",error_type=type(exc).__name__,error=str(exc))
    finally:
        source_after=_source_hashes(folder);production_after=_production_hashes()
        unchanged=source_before==source_after;protected=production_before==production_after
        openpnm_loaded=any(k.split(".")[0] in ("openpnm","openpnm_project") for k in sys.modules)
        attempts=[] if guard is None else list(guard.attempts)
        verification.setdefault("checks",{}).update(V1_saved_datasets_unchanged=unchanged,
            V2_no_simulation_import_or_execution=not openpnm_loaded and not attempts,
            V8_production_and_previous_results_unchanged=protected and unchanged,
            V10_one_shot_no_persistent_simulation_state=not openpnm_loaded)
        verification.update(source_sha256_before=source_before,source_sha256_after=source_after,
            production_sha256_before=production_before,production_sha256_after=production_after,
            openpnm_imported=openpnm_loaded,blocked_simulation_import_attempts=attempts,
            solver_execution_evidence="No OpenPNM/production module loaded; CLI import guard rejects simulation-package imports.")
        if not all(verification["checks"].values()):
            verification["status"]="FAIL";error=error or RuntimeError("Visualization isolation/verification failed")
        if data is not None:write_report(data,output,verification)
        (output/"visualization_verification.json").write_text(json.dumps(verification,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    if error is not None:raise error
    return verification
