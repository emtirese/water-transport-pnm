"""Figure 21 from committed Step 10e snapshots and ledgers."""
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


FILENAMES = (
    "21a_Global_Liquid_Saturation.png","21b_Physical_Owner_Rate_Signs.png",
    "21c_Through_Plane_Liquid_Saturation.png","21d_Signed_Phase_Change_and_Storage.png",
    "21e_Owner_Topology_and_Completed_Stages.png","21f_Cumulative_Water_Conservation.png",
)
COLORS = ("#156b85","#ba4e27","#663c8a","#4d782e")


def _bins(values):
    centers=np.unique(np.round(values,8))
    if centers.size<2:
        return np.array([centers[0]-.5,centers[0]+.5])
    mid=(centers[1:]+centers[:-1])/2
    return np.r_[2*centers[0]-mid[0],mid,2*centers[-1]-mid[-1]]


def _spatial(network, checkpoints):
    coords=np.asarray(network.coords)*1e6
    xyz=np.vstack((coords,coords[network.conns].mean(axis=1)))
    y_edges,z_edges=_bins(coords[:,1]),_bins(coords[:,2])
    geometry=(xyz[:,2],xyz[:,1])
    cat=lambda state,key: np.r_[state["pore."+key],state["throat."+key]]
    caps=cat(checkpoints[0]["state"],"liquid_capacity")
    denominator=np.histogram2d(*geometry,bins=(z_edges,y_edges),weights=caps)[0]
    volumes=[]
    for checkpoint in checkpoints:
        v=cat(checkpoint["state"],"liquid_volume")
        volumes.append(np.histogram2d(*geometry,bins=(z_edges,y_edges),weights=v)[0])
    numerator=np.asarray(volumes)
    return xyz,y_edges,z_edges,numerator,denominator


def _ratio(numerator,denominator):
    return np.divide(numerator,denominator,out=np.full_like(numerator,np.nan),where=denominator>0)


def _line(ax,x,y,name,color,**kwargs):
    ax.plot(x,y,label=name,color=color,marker="." if len(x)<35 else None,**kwargs)


def _prefix(rows,key):
    return np.r_[0.,[math.fsum(row[key] for row in rows[:i]) for i in range(1,len(rows)+1)]]


def figures(network,checkpoints,history,output,dataset,case):
    """Render saved case data only. Pore centers and throat midpoints set volume bins."""
    output=Path(output)
    rows=history["events"]
    timeline=np.array([row["elapsed_s"] for row in [history["baseline"],*rows]])
    xyz,ye,ze,volume,capacity=_spatial(network,checkpoints)
    saturation=_ratio(volume,capacity)
    profile=_ratio(volume.sum(axis=2),capacity.sum(axis=1))
    selected=np.array([x["state"]["elapsed_time_s"] for x in checkpoints])
    labels=["Step 12d parent",*[f"Event {x['sequence']}" for x in checkpoints[1:]]]
    title=f"{case.upper()} global GDL reference"
    by_name={}
    n=len(checkpoints)

    columns=min(2,n)
    fig,axes=plt.subplots(math.ceil(n/columns),columns,figsize=(5.4*columns+1.1,3.05*math.ceil(n/columns)),
                         squeeze=False,layout="constrained")
    for idx,ax in enumerate(axes.flat):
        if idx>=n:
            ax.set_visible(False)
            continue
        plotted=ax.pcolormesh(ye,ze,saturation[idx]*100,vmin=0,vmax=100,cmap="Blues",shading="flat")
        ax.set(title=f"{labels[idx]}\n{selected[idx]:.6g} s",xlabel="Across channel and rib, y [µm]",
               ylabel="Through-plane z [µm]" if idx%columns==0 else "")
        if idx%columns:
            ax.tick_params(labelleft=False)
    fig.colorbar(plotted,ax=list(axes.flat)[:n],label="Physical liquid saturation [%]",shrink=.82)
    fig.suptitle(f"Figure 21a · {title} · capacity-weighted YZ projection")
    by_name[FILENAMES[0]]=fig

    child=checkpoints[-1]
    state=child["state"]
    ids=np.r_[state["pore.liquid_owner_id"],state["throat.liquid_owner_id"]]
    rates={row["identity_id"]:row["tendency"] for row in child["rate"]["budget"]["records"]
           if row["identity_kind"]=="physical_owner"}
    kinds=np.array([rates.get(int(i),"dry") for i in ids])
    plane=np.ones(len(ids),bool)
    view="YZ plane"
    if case=="3d":
        layers=np.unique(np.round(xyz[:network.Np,0],8))
        center=layers[len(layers)//2]
        shrinking_points=np.flatnonzero(kinds[:network.Np]=="negative")
        if shrinking_points.size:
            center=layers[np.argmin(np.abs(layers-xyz[shrinking_points[0],0]))]
        pitch=np.min(np.diff(layers))
        plane=np.abs(xyz[:,0]-center)<.501*pitch
        view=f"{'YZ slab through a shrinking owner' if shrinking_points.size else 'central YZ slab'}, x = {center:.4g} µm"
    fig,ax=plt.subplots(figsize=(7.8,3.8),layout="constrained")
    ax.scatter(xyz[:network.Np,1][plane[:network.Np]],xyz[:network.Np,2][plane[:network.Np]],
               s=5,c="#d9e0e7",rasterized=True)
    legend=[]
    for name,key,color in zip(("Growing","Shrinking","Inactive"),
                              ("positive","negative","numerically_balanced"),
                              ("#167488","#bc452a","#705894")):
        mask=(kinds==key)&plane
        ax.scatter(xyz[mask,1],xyz[mask,2],s=15,c=color,rasterized=True)
        legend.append(Line2D([0],[0],marker="o",color=color,ls="None",label=f"{name} · {sum(v==key for v in rates.values())} owners"))
    ax.legend(handles=legend,loc="upper center",bbox_to_anchor=(.5,-.20),ncol=3,fontsize=8)
    ax.set(xlabel="Across channel and rib, y [µm]",ylabel="Through-plane z [µm]",
           xlim=(ye[0],ye[-1]),ylim=(ze[0],ze[-1]),title=f"{labels[-1]} · {selected[-1]:.6g} s · {view}")
    fig.suptitle(f"Figure 21b · {title} · physical owner Eq. (18) signs")
    by_name[FILENAMES[1]]=fig

    fig,ax=plt.subplots(figsize=(7.0,4.35),layout="constrained")
    z=(ze[:-1]+ze[1:])/2
    for i,series in enumerate(profile):
        _line(ax,z,series*100,f"{labels[i]} · {selected[i]:.5g} s",COLORS[i],lw=1.6)
    ax.legend()
    ax.set(xlabel="Through-plane z [µm]",ylabel="Liquid volume / void capacity [%]",
           ylim=(0,max(float(np.nanmax(profile)*115),.012)))
    fig.suptitle(f"Figure 21c · {title} · volume-weighted z bins")
    by_name[FILENAMES[2]]=fig

    fig,axes=plt.subplots(2,1,figsize=(8,6.1),sharex=True,layout="constrained")
    all_rows=[history["baseline"],*rows]
    condensation=[r["local_condensation_mol_s"]*1e9 for r in all_rows]
    evaporation=[-r["local_evaporation_mol_s"]*1e9 for r in all_rows]
    _line(axes[0],timeline,condensation,"Local condensation",COLORS[0])
    _line(axes[0],timeline,evaporation,"Local evaporation",COLORS[1])
    axes[0].set_ylabel("Signed local exchange [nmol/s]")
    axes[0].legend()
    for key,name,sign,color in (("growth_m3","Owner growth",1,COLORS[0]),
                                ("withdrawal_m3","Owner withdrawal",-1,COLORS[1]),
                                ("stored_change_m3","Net stored liquid",1,COLORS[2])):
        _line(axes[1],timeline,_prefix(rows,key)*sign*1e15,name,color,
              linestyle="--" if key=="stored_change_m3" else "-")
    axes[1].set(xlabel="Elapsed pseudo-time [s]",ylabel="Cumulative allocation [pL]")
    axes[1].legend()
    fig.suptitle(f"Figure 21d · {title} · local exchange and owner allocations")
    by_name[FILENAMES[3]]=fig

    topology=[]
    for item in rows:
        topology.append({"pore":sum(x["element"]=="pore" for x in item["limiting_stages"]),
                         "throat":sum(x["element"]=="throat" for x in item["limiting_stages"]),
                         "merge":len(item["merged_owners"]),"split":len(item["split_owners"])})
    fig,axes=plt.subplots(2,1,figsize=(8,6.1),sharex=True,layout="constrained")
    axes[0].step(timeline,[r["owners"] for r in all_rows],where="post",color=COLORS[0])
    axes[0].set_ylabel("Physical owners [count]")
    for key,name,color,style in zip(("pore","throat","merge","split"),
                             ("Pore completions","Throat completions","Merged owners","Split events"),
                             COLORS,("-","--","-","dotted")):
        axes[1].step(timeline,_prefix(topology,key),where="post",label=name,color=color,
                     linestyle=style,zorder=4 if key=="throat" else 3)
    axes[1].set(xlabel="Elapsed pseudo-time [s]",ylabel="Cumulative events [count]")
    axes[1].legend(ncol=2)
    fig.suptitle(f"Figure 21e · {title} · accepted physical topology")
    by_name[FILENAMES[4]]=fig

    fig,axes=plt.subplots(2,1,figsize=(8,6.1),sharex=True,layout="constrained")
    for key,name,color in zip(("generated_mol","vapor_outlet_mol","stored_liquid_change_mol"),
                             ("Generated water","Vapor outlet","Net liquid storage"),COLORS):
        _line(axes[0],timeline,_prefix(rows,key)*1e9,name,color)
    axes[0].set_ylabel("Cumulative water [nmol]")
    axes[0].legend()
    for key,bound,name,color in (("storage_residual_m3","storage_bound_m3","Storage residual",COLORS[2]),
                                 ("vapor_integral_residual_mol","vapor_integral_bound_mol","Vapor residual",COLORS[0])):
        normalized=[abs(r[key])/r[bound] if r[bound] else 0. for r in rows]
        _line(axes[1],timeline[1:],normalized,name,color)
    axes[1].axhline(1,color="#ad472f",lw=1,ls="--",label="Numerical bound")
    axes[1].set_yscale("symlog",linthresh=1e-8)
    axes[1].set_yticks([0.,1e-6,1e-4,1e-2,1.],["0","1e-6","1e-4","1e-2","1"])
    axes[1].set(xlabel="Elapsed pseudo-time [s]",ylabel="Absolute residual / bound",ylim=(-1e-9,1.9))
    axes[1].legend()
    fig.suptitle(f"Figure 21f · {title} · closed-outlet water balance")
    by_name[FILENAMES[5]]=fig

    paths=[]
    for name,fig in by_name.items():
        path=output/name
        fig.savefig(path,dpi=220)
        plt.close(fig)
        paths.append(path)
    np.savez_compressed(dataset,y_edges_um=ye,z_edges_um=ze,snapshot_time_s=selected,
                       snapshot_sequence=[c["sequence"] for c in checkpoints],
                       liquid_yz_m3=volume,capacity_yz_m3=capacity,saturation_yz=saturation,
                       saturation_z=profile,owner_coordinates_um=xyz,owner_labels=ids,
                       owner_signs=kinds,owner_slice_mask=plane,timeline_s=timeline,
                       local_condensation_nmol_s=condensation,signed_local_evaporation_nmol_s=evaporation,
                       **{key:np.asarray([r[key] for r in rows]) for key in
                          ("growth_m3","withdrawal_m3","stored_change_m3","generated_mol","vapor_outlet_mol",
                           "storage_residual_m3","storage_bound_m3","vapor_integral_residual_mol",
                           "vapor_integral_bound_mol")})
    return paths

