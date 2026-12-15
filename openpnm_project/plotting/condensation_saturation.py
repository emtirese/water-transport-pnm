"""Reproduce the 12a/12b views with accepted physical liquid inventories."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
import numpy as np

from ..diagnostics.reduced_step9de import load_architecture
from ..diagnostics.reduced_step12ab import load_first_reference_event
from .reduced_liquid_state import PORE_CLASS_COLORS, _decorate_seed_yz

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT/"outputs/structured_main/manual_reference_case"
FIRST = "step12ab_first_event"
BEFORE = "reduced_step9de_fields.npz"
AFTER = FIRST+"/reduced_step12ab_fields.npz"
ORIGINALS = ("12a_Liquid_Cluster_State_Pore_Level.png","12b_Liquid_Cluster_State_Overview.png")
NAMES = ("12a_condensation_before_after.png","12b_condensation_before_after.png",
         "12b_condensation_before_after_difference.png","12a_12b_condensation_before_after_validation.json")
GRAY,AMBER,BLUE = (PORE_CLASS_COLORS[x] for x in ("non_seeded","interface","internal"))
SAT_CMAP = LinearSegmentedColormap.from_list("pore_blue",["#85bcd8",BLUE,"#004668"])
DIFF_CMAP = LinearSegmentedColormap.from_list("signed_change",["#a64b37","#f3f5f6",BLUE])


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(state):
    result = {}
    for kind in ("pore","throat"):
        vol,cap,eligible,full = (np.asarray(state[f"{kind}.{k}"]) for k in
                                 ("liquid_volume","liquid_capacity","evolution_eligible","full"))
        if np.any((vol<0)|(vol>cap)):
            raise ValueError(f"{kind} physical inventory outside capacity")
        result[kind] = {"liquid_m3":math.fsum(vol),"domain_capacity_m3":math.fsum(cap),
                        "accessible_capacity_m3":math.fsum(cap[eligible]),
                        "outside_accessible_liquid_m3":math.fsum(vol[~eligible]),
                        "liquid_in_accessible_m3":math.fsum(vol[eligible]),
                        "positive_stores":int(np.count_nonzero(vol)),"full_stores":int(np.count_nonzero(full)),
                        "accessible_count":int(np.count_nonzero(eligible))}
    total = sum(v["liquid_m3"] for v in result.values())
    domain = sum(v["domain_capacity_m3"] for v in result.values())
    accessible = sum(v["accessible_capacity_m3"] for v in result.values())
    wet_accessible = sum(v["liquid_in_accessible_m3"] for v in result.values())
    return {**result,"total_liquid_m3":total,"domain_capacity_m3":domain,
            "accessible_capacity_m3":accessible,"domain_saturation_percent":100*total/domain,
            "accessible_saturation_percent":100*wet_accessible/accessible}


def layer_stats(state,mask):
    cap = np.asarray(state["pore.liquid_capacity"])[mask]
    vol = np.asarray(state["pore.liquid_volume"])[mask]
    return {"count":len(vol),"positive":int(np.count_nonzero(vol)),
            "full":int(np.count_nonzero(np.asarray(state["pore.full"])[mask])),
            "liquid_m3":math.fsum(vol),"pore_saturation_percent":100*math.fsum(vol)/math.fsum(cap) if len(vol) else 0.}


def load_pair(case):
    original = {f"physics/{n}":sha(case/"physics"/n) for n in ORIGINALS}
    archive_paths = (BEFORE,"reduced_step9de_state.json",AFTER,FIRST+"/reduced_step12ab_summary.json",
                     FIRST+"/reduced_step12ab_conservation.json",FIRST+"/reduced_event_timing_summary.json",
                     FIRST+"/reduced_step12ab_pores.csv","reduced_liquid_cluster_state_summary.json","config_snapshot.json")
    protected = {**original,**{n:sha(case/n) for n in archive_paths}}
    initial = load_architecture(case)
    child = load_first_reference_event(case)
    before,after = initial["state"],child["state"]
    for name in ("pore.coords","throat.conns"):
        np.testing.assert_array_equal(initial[name],child["coords" if name=="pore.coords" else "conns"])
    for kind in ("pore","throat"):
        for field in ("evolution_eligible","liquid_capacity"):
            np.testing.assert_array_equal(before[f"{kind}.{field}"],after[f"{kind}.{field}"])
    plan,ledger,summary = (child[k] for k in ("plan","ledger","summary"))
    assert before["revision"]==summary["parent_state_revision"]
    completed = [row for row in child["lineage"] if row["completed"]]
    assert {r["event_id"] for r in completed}==set(plan["minimizer_event_ids"])
    # Integrate the parent rates only. The later refreshed rates belong to the next event.
    with np.load(case/AFTER,allow_pickle=False) as data:
        initial_q = data["initial_q"].copy()
    dt = after["elapsed_time_s"]-before["elapsed_time_s"]
    assert dt==plan["authorized_interval_s"]
    mass = plan["water_molar_mass_kg_per_mol"]
    density = plan["water_density_kg_per_m3"]
    gross_cond = dt*math.fsum(initial_q[initial_q>0])
    gross_evap = -dt*math.fsum(initial_q[initial_q<0])
    liquids = [inventory(s) for s in (before,after)]
    delta_p = np.asarray(after["pore.liquid_volume"])-np.asarray(before["pore.liquid_volume"])
    delta_t = np.asarray(after["throat.liquid_volume"])-np.asarray(before["throat.liquid_volume"])
    delta = math.fsum((math.fsum(delta_p),math.fsum(delta_t)))
    integrated = ledger["integrated_vapor"]
    rates = integrated["initial_vapor"]
    volume_bound = ledger["inventory_tolerance_m3"]
    mol_bound = integrated["integrated_tolerance_mol"]
    generated = rates["generated_water_rate_mol_per_s"]*dt
    exhausted = rates["vapor_outlet_rate_mol_per_s"]*dt
    rb = math.fsum((generated,-exhausted,-delta*density/mass))
    expected = (gross_cond-gross_evap)*mass/density
    if not (abs(rb)<=mol_bound and abs(delta-expected)<=volume_bound and
            abs(delta-ledger["actual_m3"])<=volume_bound and
            abs(liquids[1]["domain_saturation_percent"]/100-ledger["domain_saturation"])<=np.finfo(float).eps):
        raise ValueError("Accepted phase-change, storage and boundary budgets disagree")
    event_ids = [r["event_id"] for r in completed]
    credited = np.flatnonzero(delta_p)
    np.testing.assert_array_equal(np.sort(credited),sorted(r["pore_id"] for r in child["lineage"]))
    xyz = child["coords"]*1e6
    geometry = read(case/"reduced_liquid_cluster_state_summary.json")["geometry"]
    left = geometry["channel_left_width_m"]*1e6
    right = left+geometry["rib_width_m"]*1e6
    z = np.unique(xyz[:,2])
    layers = [{"z_um":float(i),"before":layer_stats(before,xyz[:,2]==i),
               "after":layer_stats(after,xyz[:,2]==i)} for i in z]
    regions = {name:{"before":layer_stats(before,mask),"after":layer_stats(after,mask)}
               for name,mask in (("left_half_channel",xyz[:,1]<left),
               ("rib",(xyz[:,1]>=left)&(xyz[:,1]<right)),("right_half_channel",xyz[:,1]>=right))}
    winner = int(np.argmax(delta_p))
    report = {"case":str(case),"original_seed_definition":"Seed classes and seed counts, no volume saturation.",
              "inputs_sha256":protected,"selected_states":[
                 {"checkpoint":BEFORE,"time_s":before["elapsed_time_s"],"revision":before["revision"],
                  "event_ids":[],"stage":"validated Step 9de parent before first atomic volume credit",**liquids[0]},
                 {"checkpoint":AFTER,"time_s":after["elapsed_time_s"],"revision":after["revision"],
                  "transaction_id":summary["transaction_id"],"event_ids":event_ids,
                  "stage":"accepted Step 12a/b first synchronized pore-body event",**liquids[1]}],
              "change":{"accessible_saturation_pp":liquids[1]["accessible_saturation_percent"]-liquids[0]["accessible_saturation_percent"],
                  "domain_saturation_pp":liquids[1]["domain_saturation_percent"]-liquids[0]["domain_saturation_percent"],
                  "completed_events":completed,"largest_pore_credit":{"pore_id":winner,"xyz_um":xyz[winner].tolist(),
                  "volume_m3":float(delta_p[winner])},"credited_pore_ids":credited.tolist(),
                  "credited_throat_ids":np.flatnonzero(delta_t).tolist(),"layers":layers,"regions":regions},
              "saturation_denominator":"Sum of pore and throat liquid capacities on saved evolution_eligible masks. "
                  "Source/channel boundary pores and their excluded incident throats are outside the eligible capacity. "
                  "The Step 12a/b whole-domain metric includes all capacities. Partial filled volume contributes without rounding.",
              "liquid_budget":{"interval_s":dt,"delta_liquid_m3":delta,
                  "gross_condensation_mol":gross_cond,"gross_evaporation_mol":gross_evap,
                  "liquid_injection_m3":0.,"liquid_discharge_m3":0.,
                  "generated_vapor_mol":generated,"vapor_outlet_mol":exhausted,
                  "volume_residual_m3":delta-expected,"volume_bound_m3":volume_bound,
                  "integrated_vapor_residual_mol":rb,"integrated_vapor_bound_mol":mol_bound},
              "phase_change_off_control":"Unavailable for the same accepted signed Level A path and target physical time. "
                  "The legacy phase_change_mode flag is not an equivalent control; no alternative route was run.",
              "intermediate_snapshot":"None. The first interval is atomic and only pore-body storage changes."}
    return (xyz,child["conns"],geometry,(before,after),report)


def points(ax,coords,state,*,three_d=False,size=12):
    sat = np.asarray(state["pore.liquid_saturation"])*100.
    full = np.asarray(state["pore.full"])
    zero = sat==0.
    extra = {"depthshade":False} if three_d else {}
    ax.scatter(*coords[zero].T,color=GRAY,s=size*.54,edgecolors="none",alpha=.7,**extra)
    ax.scatter(*coords[~zero].T,c=sat[~zero],s=size,cmap=SAT_CMAP,norm=Normalize(0,100),
               edgecolors="none",**extra)
    if full.any():
        ax.scatter(*coords[full].T,facecolors="none",edgecolors=AMBER,s=size*2.7,lw=1.5,**extra)


def sliced(state,mask):
    return {k:np.asarray(state[k])[mask] for k in ("pore.liquid_saturation","pore.full")}


def key(fig):
    items = [Line2D([],[],marker="o",color="none",markerfacecolor=GRAY,markeredgecolor="none",label="Zero liquid"),
             Line2D([],[],marker="o",color="none",markerfacecolor=BLUE,markeredgecolor="none",label="Positive stored liquid"),
             Line2D([],[],marker="o",color="none",markerfacecolor="none",markeredgecolor=AMBER,label="Full pore (100%)")]
    fig.legend(handles=items,loc="upper center",bbox_to_anchor=(.5,.92),frameon=False,ncols=3,fontsize=11)


def bounds(g):
    return (g["channel_length_m"]*1e6,(g["channel_width_m"]+g["rib_width_m"])*1e6,
            g["gdl_thickness_m"]*1e6,g["channel_left_width_m"]*1e6,
            (g["channel_left_width_m"]+g["rib_width_m"])*1e6)


def caption(side,row):
    return (f"{side} · t = {row['time_s']:.6g} s · {row['total_liquid_m3']*1e15:.3f} pL"
            f" · accessible saturation {row['accessible_saturation_percent']:.4f}%")


def colorbar(fig,cmap,norm,label,rect):
    bar = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes(rect),orientation="horizontal")
    bar.set_label(label,fontsize=10)


def figure_12a(xyz,geometry,states,report):
    length,width,height,left,right = bounds(geometry)
    fig = plt.figure(figsize=(16,9))
    fig.suptitle("12a · Condensation before and after the first pore-fill event",fontsize=19,y=.98)
    key(fig)
    centers = np.unique(xyz[:,0])
    x_mid = centers[len(centers)//2]
    mid = xyz[:,0]==x_mid
    for i,(side,state,stats) in enumerate(zip(("BEFORE · Step 9de","AFTER · Step 12a/b"),states,report["selected_states"])):
        offset = .04+.49*i
        ax = fig.add_axes([offset,.35,.43,.49],projection="3d")
        points(ax,xyz,state,three_d=True,size=7)
        ax.plot([0,length,length,0,0],[0,0,width,width,0],[0]*5,color="#444444",lw=1.4)
        for text,y in (("½ channel",left/2),("Rib",(left+right)/2),("½ channel",(right+width)/2)):
            ax.text(0,y,height+12,text,fontsize=9,color="#333333")
        ax.set(xlim=(0,length),ylim=(0,width),zlim=(0,height),xlabel="Channel x [µm]",
               ylabel="Lateral y [µm]",zlabel="Thickness z [µm]")
        ax.set_box_aspect((1,1,.5))
        ax.view_init(elev=27,azim=-58)
        ax.grid(False)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.pane.fill = False
        ax.set_title(caption(side,stats),fontsize=12,pad=1)
        detail = fig.add_axes([offset,.17,.43,.16])
        _decorate_seed_yz(detail,{"case_bundle":{"meta":{"geometry":geometry}}},small=True)
        points(detail,xyz[mid,1:],sliced(state,mid),size=22)
        detail.set_title(f"x = {x_mid:g} µm · {mid.sum()} pore centers",fontsize=10,pad=6)
    colorbar(fig,SAT_CMAP,Normalize(0,100),"Pore-body liquid saturation [%]",[.36,.087,.28,.014])
    completed = report["change"]["completed_events"]
    events = ", ".join(f"{r['event_id']} (pore {r['pore_id']})" for r in completed)
    fig.text(.5,.019,f"Completed event: {events} · No throat received liquid during this interval",
             ha="center",fontsize=11)
    return fig


def layer_axes(ax,g):
    length,width,_,left,right = bounds(g)
    for y in (left,right):
        ax.axhline(y,color="#555555",ls="--",lw=.8,zorder=0)
    ax.set(xlim=(0,length),ylim=(0,width),aspect="equal",
           xticks=[0,length/2,length],yticks=[0,left,right,width])
    ax.tick_params(labelsize=8)


def figure_12b(xyz,geometry,states,report,*,difference=False):
    layers = np.unique(xyz[:,2])
    cols = 4
    rows = math.ceil(len(layers)/(4 if difference else 2))
    fig,axes = plt.subplots(rows,cols,figsize=(16,3.05*rows+1.6),sharex=True,sharey=True,squeeze=False)
    title = ("12b · Change in pore-body saturation after the first condensation event" if difference else
             "12b · Layer-resolved pore saturation before and after condensation")
    fig.suptitle(title,fontsize=19,y=.98)
    pre,post = report["selected_states"]
    transition = f"Step 9de at {pre['time_s']:g} s → Step 12a/b at {post['time_s']:.6f} s"
    fig.text(.5,.925,transition+" · "+", ".join(post["event_ids"]),ha="center",fontsize=11)
    delta = (states[1]["pore.liquid_saturation"]-states[0]["pore.liquid_saturation"])*100.
    bound = max(float(np.max(np.abs(delta))),1.)
    norm = TwoSlopeNorm(vmin=-bound,vcenter=0,vmax=bound)
    for i,z in enumerate(layers):
        mask = xyz[:,2]==z
        info = report["change"]["layers"][i]
        if difference:
            ax = axes.ravel()[i]
            local = delta[mask]
            ax.scatter(*xyz[mask,:2].T,c=local,cmap=DIFF_CMAP,norm=norm,s=13,edgecolors="#b5bdc2",lw=.22)
            d_layer = info["after"]["pore_saturation_percent"]-info["before"]["pore_saturation_percent"]
            ax.set_title(f"z = {z:g} µm · {d_layer:+.2f} pp volume-weighted",fontsize=10)
            layer_axes(ax,geometry)
        else:
            for idx,side in enumerate(("before","after")):
                ax = axes.ravel()[i*2+idx]
                stats = info[side]
                points(ax,xyz[mask,:2],sliced(states[idx],mask),size=14)
                ax.set_title(f"{side.upper()} · z = {z:g} µm · {stats['pore_saturation_percent']:.2f}%\n"
                             f"{stats['positive']}/{stats['count']} with liquid · {stats['full']} full",fontsize=9)
                layer_axes(ax,geometry)
    for ax in axes[-1]:
        ax.set_xlabel("Channel x [µm]",fontsize=10)
    for ax in axes[:,0]:
        ax.set_ylabel("Lateral y [µm]",fontsize=10)
    fig.subplots_adjust(left=.06,right=.97,top=.865,bottom=.19 if difference else .113,hspace=.46,wspace=.19)
    colorbar(fig,DIFF_CMAP if difference else SAT_CMAP,norm if difference else Normalize(0,100),
             "AFTER − BEFORE pore saturation [percentage points]" if difference else "Pore-body liquid saturation [%]",
             [.34,.09 if difference else .066,.32,.017])
    left,right = bounds(geometry)[3:]
    fig.text(.5,.015,(f"Dashed lines at y = {left:g} and {right:g} µm mark the rib. All {len(layers)} actual layers."
                      if difference else "Layer percentages use summed pore water ÷ summed pore capacity. Throat liquid remains zero."),
             ha="center",fontsize=10)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case",type=Path,default=CASE)
    parser.add_argument("--output",type=Path,help="Defaults to the selected case's physics folder")
    args = parser.parse_args(argv)
    output = args.output or args.case/"physics"
    output.mkdir(parents=True,exist_ok=True)
    if any((output/n).exists() for n in NAMES):
        raise FileExistsError("Use a fresh --output directory to keep the existing comparison figures.")
    xyz,_,geometry,states,report = load_pair(args.case)
    for filename,figure in zip(NAMES[:3],(figure_12a(xyz,geometry,states,report),
                figure_12b(xyz,geometry,states,report),figure_12b(xyz,geometry,states,report,difference=True))):
        with (output/filename).open("xb") as file:
            figure.savefig(file,dpi=300,format="png",facecolor="white")
        plt.close(figure)
    for n,value in report["inputs_sha256"].items():
        assert sha(args.case/n)==value
    with (output/NAMES[3]).open("x",encoding="utf-8") as file:
        json.dump(report,file,indent=2,allow_nan=False)
    print(output)


if __name__=="__main__":
    main()
