"""Post-process solved G2b arrays only; no solver/property calls or mutations."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from .bpp_microgroove_geometry import _save
from ..diagnostics.bpp_microgroove_g2b_case_names import canonical_results


FIGURES = (
    "01_flat_vs_grooved_vapor_3d.png", "02_flat_vs_grooved_RH_xy.png",
    "03_under_rib_delta_RH.png", "04_vapor_flux_budget.png",
    "05_groove_axial_vapor_profiles.png", "06_gas_open_fraction_sensitivity.png",
    "07_groove_segmentation_convergence.png", "08_flat_vs_blocked_vapor.png",
    "09_vapor_mass_balance_diagnostics.png",
)
LABELS = ("V0_Flat", "V1_Blocked", "V2_Open25", "V3_Open50\n(primary)", "V4_Open100")


def _profile(result, gid, record):
    return sorted((r for r in result["profiles"] if r["groove_id"] == gid and r["record"] == record), key=lambda r: r["y_m"])


def _top_mask(arr):
    return arr["pore_gdl"] & arr["pore_top"]


def _plan(ax, result, values, norm, cmap, *, footprints=True, supersaturated=False):
    """Raw top-pore x-y projection, y horizontal; no interpolated physics."""
    a=result["arrays"]; xyz=a["coords"]*1e6; mask=_top_mask(a)
    dots=ax.scatter(xyz[mask,1],xyz[mask,0],c=np.asarray(values)[mask],s=76,
                    marker="s",cmap=cmap,norm=norm,linewidths=0)
    if supersaturated:
        high=mask & (a["relative_humidity"]>1)
        ax.scatter(xyz[high,1],xyz[high,0],s=81,marker="s",facecolors="none",edgecolors="black",linewidths=.5)
    y0,y1=np.array(result["metadata"]["rib_y_bounds_m"])*1e6
    for y in (y0,y1): ax.axvline(y,color="black",lw=.8,ls="--")
    if footprints:
        for g in result["metadata"]["grooves"]:
            ax.add_patch(Rectangle((y0,g["x_start_m"]*1e6),y1-y0,g["width_m"]*1e6,
                         fill=False,edgecolor="#ad1f6d",lw=1.5))
    for y,label in ((y0/2,"1/2 channel"),((y0+y1)/2,"Rib"),((y1+1200)/2,"1/2 channel")):
        ax.text(y,335,label,ha="center",va="bottom",fontsize=8)
    ax.set(xlim=(0,1200),ylim=(0,365),xlabel="y / µm (across channel–rib–channel)",ylabel="x / µm (along main channels)")
    ax.set_xticks([0,y0,y1,1200]);ax.set_aspect("equal")
    return dots


def _cavity_wire(ax, result):
    y0,y1=np.array(result["metadata"]["rib_y_bounds_m"])*1e6
    for g in result["metadata"]["grooves"]:
        x0,x1=g["x_start_m"]*1e6,g["x_end_m"]*1e6
        z0,z1=g["z_bottom_m"]*1e6,g["z_roof_m"]*1e6
        v=np.array([[x,y,z] for z in (z0,z1) for y in (y0,y1) for x in (x0,x1)])
        edges=[(0,1),(0,2),(1,3),(2,3),(4,5),(4,6),(5,7),(6,7),(0,4),(1,5),(2,6),(3,7)]
        ax.add_collection3d(Line3DCollection([v[[i,j]] for i,j in edges],colors="#802660",linewidths=.8))


def plot_g2b(experiment, output_dir):
    """Return nine PNG paths from the stored native-FD solutions."""
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    results=canonical_results(experiment["results"]);flat=results["V0_Flat"];primary=results["V3_Open50"]
    af,ag=flat["arrays"],primary["arrays"];paths=[]
    def save(fig,index):
        path=folder/FIGURES[index];_save(fig,path);paths.append(path)
    def finish(fig,title,footer):
        # Reserve a separate footer band; constrained layout otherwise ignores
        # figure-level text and can overlap it with bottom-axis labels.
        fig.get_layout_engine().set(rect=(0,.08,1,.92))
        fig.suptitle(title,fontsize=13)
        fig.text(.5,.02,footer,ha="center",fontsize=8)

    # 01. Shared camera, GDL indices and color scale. Squares are gas cavity CVs.
    values=np.concatenate([a["h2o_mole_fraction"] for a in (af,ag)])
    norm=Normalize(values.min(),values.max())
    fig=plt.figure(figsize=(12.5,6.7),layout="constrained");axes=[]
    for k,(r,title) in enumerate(((flat,"V0_Flat — flat-rib baseline"),(primary,"V3_Open50 — primary grooved reference\nAssumed gas-accessible interface fraction 0.50"))):
        ax=fig.add_subplot(1,2,k+1,projection="3d");axes.append(ax);a=r["arrays"];xyz=a["coords"]*1e6
        lines=xyz[a["conns"][a["throat_gdl"]]]
        ax.add_collection3d(Line3DCollection(lines,colors="#b0b0b0",linewidths=.25,alpha=.35))
        gd=a["pore_gdl"]
        dots=ax.scatter(*xyz[gd].T,c=a["h2o_mole_fraction"][gd],s=8,cmap="viridis",norm=norm,depthshade=False)
        groove=a["pore_groove"]
        if groove.any():
            ax.scatter(*xyz[groove].T,c=a["h2o_mole_fraction"][groove],s=26,marker="s",cmap="viridis",norm=norm,depthshade=False,edgecolors="#802660",linewidths=.4)
            _cavity_wire(ax,r)
        ax.set(xlim=(0,320),ylim=(0,1200),zlim=(0,410),xlabel="x / µm",ylabel="y / µm",zlabel="z / µm",title=title)
        ax.view_init(elev=24,azim=-48);ax.set_box_aspect((320,1200,410));ax.tick_params(labelsize=7)
    fig.colorbar(dots,ax=axes,shrink=.63,pad=.06,label=r"H$_2$O mole fraction [−]")
    finish(fig,"G2b | Dry isothermal vapor field — matched original GDL", "Circles: porous GDL; squares / purple wire: groove gas control volumes / cavity envelope. No liquid physics.")
    save(fig,0)

    # 02. Same RH scale, uncapped values, black outlines indicate RH>1.
    v=np.concatenate([af["relative_humidity"],ag["relative_humidity"]])
    rh_norm=TwoSlopeNorm(vmin=v.min(),vcenter=1.,vmax=v.max()) if v.min()<1<v.max() else Normalize(v.min(),v.max())
    fig,axes=plt.subplots(2,1,figsize=(10,7),layout="constrained")
    for ax,r,title in zip(axes,(flat,primary),("V0_Flat — flat-rib baseline","V3_Open50 — primary reference; assumed gas-accessible fraction 0.50")):
        dots=_plan(ax,r,r["arrays"]["relative_humidity"],rh_norm,"coolwarm",supersaturated=True);ax.set_title(title,fontsize=10)
    fig.colorbar(dots,ax=list(axes),label="RH [fraction, uncapped]",shrink=.85)
    finish(fig,"G2b | Top GDL relative humidity (x–y projection)", "Black pore outlines: RH > 1; purple rectangles: exact groove footprints. Supersaturation is a dry-model limitation.")
    save(fig,1)

    # 03. Direct matching of original GDL indices, no fictitious flat groove.
    delta=ag["relative_humidity"][ag["pore_gdl"]]-af["relative_humidity"]
    scale=max(float(np.max(np.abs(delta))),np.finfo(float).eps);dnorm=TwoSlopeNorm(vmin=-scale,vcenter=0,vmax=scale)
    fig,axes=plt.subplots(2,1,figsize=(10,7),layout="constrained")
    dots=_plan(axes[0],flat,delta,dnorm,"RdBu_r",footprints=False);axes[0].set_title("Top GDL surface",fontsize=10)
    xyz=af["coords"]*1e6;x_target=primary["metadata"]["grooves"][0]["x_center_m"]*1e6
    x_values=np.unique(xyz[:,0]);x=x_values[np.argmin(abs(x_values-x_target))];mask=xyz[:,0]==x
    axes[1].scatter(xyz[mask,1],xyz[mask,2],c=delta[mask],s=76,marker="s",cmap="RdBu_r",norm=dnorm)
    axes[1].set(xlim=(0,1200),ylim=(0,320),xlabel="y / µm",ylabel="z / µm",title=f"Original GDL y–z section at x={x:g} µm (nearest groove 1)")
    axes[1].set_aspect("equal");axes[1].set_xticks([0,360,840,1200])
    for y in (360,840):axes[1].axvline(y,color="black",ls="--",lw=.7)
    fig.colorbar(dots,ax=list(axes),shrink=.85,label="RH(V3_Open50) − RH(V0_Flat) [fraction]")
    finish(fig,"G2b | V3_Open50 (primary) − V0_Flat: original GDL RH", "Negative: lower vapor relative humidity. This does not demonstrate liquid drainage.");save(fig,2)

    # 04. Signed budget: internal transfer visually separate from external outlet.
    fig,ax=plt.subplots(figsize=(12,5.7),layout="constrained");xx=np.arange(len(results));width=.15
    keys=("generation_mol_per_s","conventional_channel_outward_mol_per_s","GDL_to_groove_net_mol_per_s","groove_mouth_net_outward_mol_per_s","mass_balance_residual_mol_per_s")
    labels=("Bottom generation","Conventional channel (external)","GDL → groove (internal)","Groove mouths (external)","Signed global residual")
    for i,(key,label,color) in enumerate(zip(keys,labels,("#444444","#207bb5","#cd9c48","#35905d","#c83c4b"))):
        bars=ax.bar(xx+(i-2)*width,[r["summary"][key]*1e9 for r in results.values()],width,label=label,color=color)
        if i==2:
            for bar in bars:bar.set_hatch("///")
    ax.axhline(0,color="black",lw=.6);ax.set_xticks(xx,LABELS);ax.set_ylabel("Signed H₂O rate / nmol s⁻¹")
    ax.legend(ncols=2,fontsize=8,loc="upper right");ax.set_ylim(top=27)
    finish(fig,"G2b | Vapor budget", "Conserved outlet = conventional channel + groove mouths. Hatched internal transfer is not an additional external outlet.");save(fig,3)

    # 05. Node/connection profiles retain opposite axial-flow signs.
    fig,axes=plt.subplots(4,2,figsize=(11,10),sharex=True,layout="constrained")
    for gid in (0,1):
        nodes=_profile(primary,gid,"node");links=_profile(primary,gid,"connection")
        for row,key,label,factor in ((0,"H2O_mole_fraction","H₂O mole fraction [−]",1),(1,"RH","RH [fraction]",1),(3,"local_GDL_influx_mol_per_s","Local GDL inflow / nmol s⁻¹",1e9)):
            axes[row,gid].plot([p["y_m"]*1e6 for p in nodes],[p[key]*factor for p in nodes],"o-",ms=3,lw=.8)
            axes[row,gid].set_ylabel(label,fontsize=8)
        axes[2,gid].plot([p["y_m"]*1e6 for p in links],[p["axial_H2O_plus_y_mol_per_s"]*1e9 for p in links],"o-",ms=3,lw=.8)
        axes[2,gid].set_ylabel("Axial +y flux / nmol s⁻¹",fontsize=8);axes[2,gid].axhline(0,color="black",lw=.6)
        axes[0,gid].set_title(f"Groove {gid+1}",fontsize=10)
        for ax in axes[:,gid]:
            for y in (360,840):ax.axvline(y,color="#802660",ls="--",lw=.8)
            ax.grid(alpha=.2)
        axes[-1,gid].set(xlabel="y / µm (channel mouths at 360 and 840)",xticks=[360,480,600,720,840])
    finish(fig,"G2b | V3_Open50 (primary): solved axial groove profiles", "Assumed gas-accessible fraction 0.50. Axial flow is signed toward +y; local GDL inflow is per node, zero at mouth reservoirs.");save(fig,4)

    # 06. Assumed area sensitivity; no imposed response/forced normalization.
    sweep=[r["summary"] for name,r in results.items() if name!="V0_Flat"];x=[s["gas_open_fraction"] for s in sweep]
    fig,axes=plt.subplots(2,2,figsize=(10.8,7),layout="constrained")
    for ax,key,label,factor in zip(axes.flat,("groove_mouth_net_outward_mol_per_s","groove_removal_fraction","under_rib_RH_volume_mean","under_rib_RH_max"),
            ("Net groove-mouth rate / nmol s⁻¹","Groove fraction of generated vapor [%]","Volume-weighted under-rib RH","Maximum under-rib RH"),(1e9,100,1,1)):
        ax.plot(x,[s[key]*factor for s in sweep],"o-",lw=1.2);ax.set(xlabel="Assumed gas-accessible GDL–groove interface fraction",ylabel=label,xticks=x)
        ax.set_xticklabels(["V1_Blocked\n0", "V2_Open25\n0.25", "V3_Open50\n0.50 (primary)", "V4_Open100\n1.00"],fontsize=8);ax.grid(alpha=.25)
    finish(fig,"G2b | Interface-accessibility sensitivity — ASSUMED parameters", "V0_Flat has no groove interface. V4_Open100 is an ideal-open upper bound. These fractions are not measured porosity.");save(fig,5)

    # 07. Actual solutions at all three segment counts, not just conductances.
    refinements=experiment["refinements"];ns=sorted(refinements)
    fig,axes=plt.subplots(2,2,figsize=(11,7.8),layout="constrained")
    axes[0,0].plot(ns,[refinements[n]["summary"]["groove_mouth_net_outward_mol_per_s"]*1e9 for n in ns],"o-",label="All mouths (net)")
    axes[0,0].plot(ns,[refinements[n]["summary"]["GDL_to_groove_net_mol_per_s"]*1e9 for n in ns],"x--",label="GDL → groove")
    axes[0,0].set(xlabel="Segments / groove",ylabel="Net rate / nmol s⁻¹");axes[0,0].legend(fontsize=8)
    for gid in (0,1):
        for side in ("left","right"):
            axes[0,1].plot(ns,[refinements[n]["groove_balances"][gid][side+"_outward_mol_per_s"]*1e9 for n in ns],"o-",label=f"G{gid+1}, {side}")
    axes[0,1].set(xlabel="Segments / groove",ylabel="Individual mouth rate / nmol s⁻¹");axes[0,1].legend(fontsize=8,ncols=2)
    for key,label in (("under_rib_RH_volume_mean","Volume-weighted mean"),("under_rib_RH_max","Maximum")):
        axes[1,0].plot(ns,[refinements[n]["summary"][key] for n in ns],"o-",label=label)
    axes[1,0].set(xlabel="Segments / groove",ylabel="Under-rib RH [fraction]");axes[1,0].legend(fontsize=8)
    for n in ns:
        for gid in (0,1):
            ps=_profile(refinements[n],gid,"node")
            axes[1,1].plot([p["y_m"]*1e6 for p in ps],[p["H2O_mole_fraction"] for p in ps],ls="-" if gid==0 else "--",label=f"{n} segments, G{gid+1}")
    axes[1,1].set(xlabel="y / µm",ylabel="Solved groove H₂O mole fraction");axes[1,1].legend(fontsize=7,ncols=2)
    for ax in axes.flat:ax.grid(alpha=.25)
    rel=experiment["verification"]["refinement"]["comparisons"][0]["relative_difference"]*100
    finish(fig,"G2b | V3_Open50 (primary): axial segmentation, same GDL", f"30 → 60 segments: net mouth-flux change {rel:.4f}%. Dashed axial profiles are groove 2; all values are stored solved fields.");save(fig,6)

    # 08. Roundoff is presented as a numerical residual, not a physical map.
    ab=results["V1_Blocked"]["arrays"];dxb=ab["X_B"][ab["pore_gdl"]]-af["X_B"]
    dh=ab["h2o_mole_fraction"][ab["pore_gdl"]]-af["h2o_mole_fraction"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    axes[0].scatter(np.arange(len(dxb)),dxb,s=4);axes[0].axhline(0,color="black",lw=.6)
    axes[0].set(xlabel="Original GDL pore index",ylabel="X_B(V1_Blocked) − X_B(V0_Flat)",title="Numerical difference only")
    info=experiment["verification"]["blocked_control"]
    axes[1].axis("off");axes[1].text(.02,.93,
        f"Original blocked-control status: {experiment['verification']['G2B_BLOCKED_INTERFACE_CONTROL_PASS']}\n\nmax |ΔX_B| = {abs(dxb).max():.4g}\nmax |Δx_H₂O| = {abs(dh).max():.4g}\n\n"
        f"Net mouth flux = {info['net_mouth_flux_mol_per_s']:.4g} mol/s\n\n"
        "All interface fluxes are exactly zero.\nMouth residual is solver roundoff.\nNo artificial leakage was introduced.",va="top",fontsize=10,linespacing=1.6)
    finish(fig,"G2b | V1_Blocked versus V0_Flat — negative control", "Residuals are near floating-point precision and do not indicate a physical vapor-field change.");save(fig,7)

    # 09. Signed conservation residuals, explicit zero handling for log histogram.
    fig,axes=plt.subplots(1,2,figsize=(12,5.5),layout="constrained");xx=np.arange(5)
    for offset,label,vals in ((-.2,"Global",[r["summary"]["mass_balance_residual_mol_per_s"] for r in results.values()]),
            (0,"Groove 1",[r["groove_balances"][0]["residual_mol_per_s"] if r["groove_balances"] else 0 for r in results.values()]),
            (.2,"Groove 2",[r["groove_balances"][1]["residual_mol_per_s"] if r["groove_balances"] else 0 for r in results.values()])):
        axes[0].bar(xx+offset,vals,.2,label=label)
    axes[0].set_xticks(xx,LABELS,rotation=20);axes[0].set_ylabel("Signed balance residual / mol s⁻¹");axes[0].legend(fontsize=8)
    zeros=[]
    for name,r in results.items():
        a=r["arrays"];v=np.abs(a["pore_residual_mol_per_s"][a["internal_pore"]]);zeros.append(f"{name}: {np.count_nonzero(v==0)}")
        positive=v[v>0]
        if len(positive):axes[1].hist(np.log10(positive),bins=np.linspace(-29,-20,37),histtype="step",label=name)
    axes[1].set(xlabel="log₁₀ |internal pore residual / (mol s⁻¹)|",ylabel="Pore count");axes[1].legend(fontsize=7)
    axes[1].text(.02,.98,"Exact zeros excluded from log bins:\n"+"\n".join(zeros),transform=axes[1].transAxes,va="top",fontsize=7,
                 bbox={"facecolor":"white","edgecolor":"none","alpha":.85})
    finish(fig,"G2b | Numerical vapor conservation", "Signed rates and native Dirichlet reaction fluxes; no outlet rescaling. Flat geometry has no groove balance.");save(fig,8)
    return paths
