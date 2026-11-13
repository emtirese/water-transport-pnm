"""Eleven G2c figures from solved arrays only; no property/solver calls."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from .bpp_microgroove_geometry import _save
from .bpp_microgroove_g2b import _plan, _cavity_wire

FIGURES=("01_flat_vs_grooved_temperature_3d.png","02_flat_vs_grooved_temperature_xy.png",
    "03_delta_temperature_grooved_minus_flat.png","04_heat_flux_budget.png","05_groove_heat_transfer_profiles.png",
    "06_thermal_interface_area_sensitivity.png","07_diagonal_vs_face_normal_interface.png",
    "08_roof_sidewall_partition_sensitivity.png","09_groove_thermal_segmentation_convergence.png",
    "10_thermal_energy_balance_diagnostics.png","11_flat_vs_no_interface_temperature.png")
LABELS=("H0_Flat","H1_NoInterface","H2_Thermal25","H3_Thermal50","H4_Thermal100\n(primary)")


def _profile(result,gid,record="node"):
    return sorted((p for p in result["profiles"] if p["groove_id"]==gid and p["record"]==record),key=lambda p:p["y_m"])


def _symmetric(values):
    scale=max(float(np.max(np.abs(values))),np.finfo(float).eps)
    return TwoSlopeNorm(vmin=-scale,vcenter=0,vmax=scale)


def plot_g2c(experiment,output_dir):
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    results=experiment["results"];flat=results["H0_Flat"];primary=results["H4_Thermal100"];closed=results["H1_NoInterface"]
    af,ag=flat["arrays"],primary["arrays"];tref=primary["summary"]["rib_temperature_K"];paths=[]
    def finish(fig,index,title,footer):
        fig.get_layout_engine().set(rect=(0,.09,1,.91))
        fig.suptitle(title,fontsize=12);fig.text(.5,.02,footer,ha="center",fontsize=8)
        path=folder/FIGURES[index];_save(fig,path);paths.append(path)
    def delta_plan(ax,values,unit_scale=1):
        view={**flat,"metadata":primary["metadata"]}
        return _plan(ax,view,values*unit_scale,_symmetric(values*unit_scale),"RdBu_r")
    temp_norm=Normalize(min(af["temperature_K"].min(),ag["temperature_K"].min()),max(af["temperature_K"].max(),ag["temperature_K"].max()))

    fig=plt.figure(figsize=(12.5,6.7),layout="constrained");axes=[]
    for k,(r,title) in enumerate(((flat,"H0_Flat — production reference"),(primary,"H4_Thermal100 — primary grooved reference"))):
        ax=fig.add_subplot(1,2,k+1,projection="3d");axes.append(ax);a=r["arrays"];xyz=a["coords"]*1e6;gdl=a["pore_gdl"]
        ax.add_collection3d(Line3DCollection(xyz[a["conns"][a["throat_gdl"]]],colors="#b0b0b0",linewidths=.25,alpha=.35))
        dots=ax.scatter(*xyz[gdl].T,c=a["temperature_K"][gdl],s=8,cmap="inferno",norm=temp_norm,depthshade=False)
        groove=a["pore_groove"]
        if groove.any():
            ax.scatter(*xyz[groove].T,c=a["temperature_K"][groove],s=26,marker="s",cmap="inferno",norm=temp_norm,depthshade=False,edgecolors="#802660",linewidths=.4)
            _cavity_wire(ax,r)
        ax.set(xlim=(0,320),ylim=(0,1200),zlim=(0,410),xlabel="x / µm",ylabel="y / µm",zlabel="z / µm",title=title)
        ax.view_init(elev=24,azim=-48);ax.set_box_aspect((320,1200,410));ax.tick_params(labelsize=7)
    fig.colorbar(dots,ax=axes,shrink=.63,pad=.06,label="Temperature / K")
    finish(fig,0,"G2c | Standalone Fourier temperature — matched GDL, fixed gas properties", "Circles: original porous GDL; squares / wire: groove gas volumes / cavity. Mouths are thermally adiabatic; no latent heat.")

    fig,axes=plt.subplots(2,1,figsize=(10.7,7.4),layout="constrained")
    for ax,r,title in zip(axes,(flat,primary),("H0_Flat","H4_Thermal100 — primary")):
        dots=_plan(ax,r,r["arrays"]["temperature_K"],temp_norm,"inferno")
        a=r["arrays"];mask=a["pore_partial_flat_contact"];xyz=a["coords"]*1e6
        if mask.any():
            ax.scatter(xyz[mask,1],xyz[mask,0],s=93,facecolors="none",edgecolors="#22bbcc",linewidths=.8)
            ax.legend(handles=[Line2D([],[],marker="o",ls="",mfc="none",mec="#22bbcc",label="Partial flat contact")],fontsize=7,loc="lower left")
        ax.set_title(title,fontsize=10)
    fig.colorbar(dots,ax=list(axes),shrink=.85,label="Upper GDL temperature / K (shared scale)")
    finish(fig,1,"G2c | Upper GDL x–y temperature and partial rib contacts", "Purple: exact groove footprints; cyan circles: finite partial-flat contacts. Full rib: T=T_rib; ordinary channel top: adiabatic.")

    delta=ag["GDL_temperature_difference_vs_flat_K"]
    fig,axes=plt.subplots(2,1,figsize=(10.5,7.6),layout="constrained")
    dots=delta_plan(axes[0],delta,1e3);axes[0].set_title("Upper GDL surface",fontsize=10)
    xyz=af["coords"]*1e6;xvals=np.unique(xyz[:,0]);x=xvals[np.argmin(abs(xvals-primary["metadata"]["grooves"][0]["x_center_m"]*1e6))];mask=xyz[:,0]==x
    axes[1].scatter(xyz[mask,1],xyz[mask,2],c=delta[mask]*1e3,s=76,marker="s",cmap="RdBu_r",norm=_symmetric(delta*1e3))
    axes[1].set(xlim=(0,1200),ylim=(0,320),xlabel="y / µm",ylabel="z / µm",title=f"Original GDL y–z section, x={x:g} µm")
    axes[1].set_aspect("equal");axes[1].set_xticks([0,360,840,1200])
    for y in (360,840):axes[1].axvline(y,ls="--",lw=.7,color="black")
    fig.colorbar(dots,ax=list(axes),shrink=.85,label="T(H4) − T(H0) / mK; positive = warming")
    s=primary["summary"]
    finish(fig,2,"G2c | H4_Thermal100 − H0_Flat on original GDL pores", f"Under-rib mean change: {s['under_rib_mean_difference_vs_flat_K']*1e3:.4f} mK; maximum local change: {s['under_rib_max_difference_vs_flat_K']*1e3:.4f} mK.")

    fig,axes=plt.subplots(1,2,figsize=(13.4,5.8),layout="constrained");x=np.arange(5)
    for k,(key,label) in enumerate((("heat_input_W","Bottom input"),("full_rib_removal_W","Full rib"),("partial_flat_removal_W","Partial flat"),
        ("roof_removal_W","Roof"),("sidewalls_removal_W","Sidewalls"),("energy_residual_W","Residual"))):
        axes[0].bar(x+(k-2.5)*.125,[r["summary"][key]*1e3 for r in results.values()],.125,label=label)
    axes[0].set_ylabel("Signed heat / mW");axes[0].legend(fontsize=7,ncols=2);axes[0].set_title("Global: external reservoirs only",fontsize=10)
    axes[0].set_ylim(top=max(r["summary"]["heat_input_W"] for r in results.values())*1e3*1.30)
    for k,(key,label,color) in enumerate((("GDL_to_groove_W","GDL→groove (INTERNAL)","#c99c3b"),("roof_removal_W","Roof (external)","#477fb3"),("sidewalls_removal_W","Sidewalls (external)","#449268"))):
        bars=axes[1].bar(x+(k-1)*.24,[r["summary"][key]*1e6 for r in results.values()],.24,label=label,color=color)
        if k==0:
            for bar in bars:bar.set_hatch("///")
    axes[1].set_ylabel("Signed heat / µW");axes[1].legend(fontsize=7);axes[1].set_title("Zoom: small groove gas heat path",fontsize=10)
    for ax in axes:ax.set_xticks(x,LABELS,rotation=23,ha="right");ax.axhline(0,color="black",lw=.6);ax.tick_params(axis="x",labelsize=7)
    finish(fig,3,"G2c | Prescribed heat input and signed reservoir removal", "Hatched GDL→groove transfer is internal and is NOT added to the external heat budget. Residuals are detailed in Figure 10.")

    fig,axes=plt.subplots(5,2,figsize=(11.5,12.2),sharex=True,layout="constrained")
    for gid in (0,1):
        nodes=_profile(primary,gid);links=_profile(primary,gid,"connection")
        for row,key,label,scale in ((0,"temperature_rise_K","Gas T − T_rib / mK",1e3),(2,"GDL_inflow_W","Local GDL inflow / nW",1e9),
            (3,"roof_W","Roof removal / nW",1e9),(4,"sidewalls_W","Sidewall removal / nW",1e9)):
            axes[row,gid].plot([p["y_m"]*1e6 for p in nodes],[p[key]*scale for p in nodes],"o-",ms=3,lw=.8);axes[row,gid].set_ylabel(label,fontsize=8)
        axes[1,gid].plot([p["y_m"]*1e6 for p in links],[p["axial_heat_plus_y_W"]*1e9 for p in links],"o-",ms=3,lw=.8)
        axes[1,gid].axhline(0,color="black",lw=.6);axes[1,gid].set_ylabel("Axial +y heat / nW",fontsize=8);axes[0,gid].set_title(f"Groove {gid+1}",fontsize=10)
        for ax in axes[:,gid]:
            for y in (360,840):ax.axvline(y,color="#802660",ls="--",lw=.8)
            ax.grid(alpha=.2)
        axes[-1,gid].set(xlabel="y / µm (adiabatic mouths at 360 and 840)",xticks=[360,480,600,720,840])
    finish(fig,4,"G2c | H4_Thermal100: gas temperature and local heat paths", "Gas temperature is plotted as rise above T_rib. No heat is forced out of the mouths; axial transport redistributes heat to wall reservoirs.")

    sweep=[r["summary"] for name,r in results.items() if name!="H0_Flat"];x=[s["thermal_interface_area_fraction"] for s in sweep]
    fig,axes=plt.subplots(2,2,figsize=(11.6,7.4),layout="constrained")
    for ax,key,label in ((axes[0,0],"under_rib_temperature_volume_mean_K","Mean under-rib T change / µK"),
                         (axes[0,1],"GDL_temperature_max_K","Maximum GDL T change / µK")):
        baseline=sweep[0][key];ax.plot(x,[(s[key]-baseline)*1e6 for s in sweep],"o-");ax.set_ylabel(label)
        ax.text(.02,.97,f"Relative to H1: {baseline:.9f} K",transform=ax.transAxes,va="top",fontsize=8)
    axes[1,0].plot(x,[s["GDL_to_groove_W"]*1e6 for s in sweep],"o-");axes[1,0].set_ylabel("GDL→groove heat / µW")
    axes[1,1].plot(x,[(s["roof_removal_W"]+s["sidewalls_removal_W"])*1e6 for s in sweep],"o-");axes[1,1].set_ylabel("Roof + sidewall heat / µW")
    for ax in axes.flat:
        ax.set(xlabel="ASSUMED effective thermal interface fraction",xticks=x);ax.grid(alpha=.2)
    finish(fig,5,"G2c | Thermal-interface area sensitivity (independent of vapor opening)", "H1=0; H2=0.25; H3=0.50; H4=1.00 primary. µK changes are resolved physical responses, not a 350 K offset normalization.")

    normal=experiment["normal"];an=normal["arrays"];mask=ag["throat_gdl_groove_interface"]
    fig,axes=plt.subplots(2,2,figsize=(11.8,8.5),layout="constrained")
    gd=ag["thermal_conductance_W_per_K"][mask]*1e6;gn=an["thermal_conductance_W_per_K"][mask]*1e6
    axes[0,0].scatter(gd,gn,s=16,alpha=.7);lo=min(gd.min(),gn.min());hi=max(gd.max(),gn.max());axes[0,0].plot([lo,hi],[lo,hi],"k--",lw=.8)
    axes[0,0].set(xlabel="Diagonal interface G / µW K⁻¹",ylabel="Face-normal interface G / µW K⁻¹",title="Same effective areas and groove-side lengths")
    diff=an["temperature_K"][an["pore_gdl"]]-ag["temperature_K"][ag["pore_gdl"]]
    dots=delta_plan(axes[0,1],diff,1e6);axes[0,1].set_title("Face-normal minus diagonal: upper GDL",fontsize=9)
    fig.colorbar(dots,ax=axes[0,1],shrink=.8,label="ΔT / µK")
    keys=("GDL_to_groove_W","roof_removal_W","sidewalls_removal_W");xx=np.arange(3)
    for off,r,label in ((-.18,primary,"Diagonal (primary)"),(.18,normal,"Face-normal (diagnostic)")):
        axes[1,0].bar(xx+off,[r["summary"][key]*1e6 for key in keys],.36,label=label)
    axes[1,0].set_xticks(xx,["GDL→groove\n(internal)","Roof","Sidewalls"]);axes[1,0].set_ylabel("Heat / µW");axes[1,0].legend(fontsize=8)
    d=primary["summary"];n=normal["summary"]
    axes[1,1].axis("off");axes[1,1].text(.02,.92,
        f"Δ max GDL T = {(n['GDL_temperature_max_K']-d['GDL_temperature_max_K'])*1e6:.5g} µK\n\n"
        f"Δ mean CL T = {(n['CL_temperature_volume_mean_K']-d['CL_temperature_volume_mean_K'])*1e6:.5g} µK\n\n"
        f"Δ interface heat = {(n['GDL_to_groove_W']/d['GDL_to_groove_W']-1)*100:.4g}%\n\n"
        "Only thermal interface conductance differs.\nG2a remains diagonal; neither variant is calibrated.",va="top",fontsize=10)
    finish(fig,6,"G2c | Diagonal G2a versus diagnostic face-normal thermal access", "Face-normal: A_T / (d_z/k_z + L_groove/k_g). All other conductances, contacts, reservoirs, sources and BCs are unchanged.")

    partitions=experiment["partitions"];betas=sorted(partitions);fig,axes=plt.subplots(2,2,figsize=(11.8,8),layout="constrained")
    for off,key,label in ((-.018,"roof_removal_W","Roof"),(.018,"sidewalls_removal_W","Sidewalls")):
        axes[0,0].bar(np.array(betas)+off,[partitions[b]["summary"][key]*1e6 for b in betas],.036,label=label)
    axes[0,0].set(xlabel="ASSUMED roof volume allocation β",ylabel="External wall removal / µW",xticks=betas);axes[0,0].legend(fontsize=8)
    axes[0,1].plot(betas,[partitions[b]["summary"]["GDL_to_groove_W"]*1e6 for b in betas],"o-");axes[0,1].set(xlabel="ASSUMED β",ylabel="GDL→groove heat / µW",xticks=betas)
    base=primary["summary"]["CL_temperature_volume_mean_K"]
    axes[1,0].plot(betas,[(partitions[b]["summary"]["CL_temperature_volume_mean_K"]-base)*1e6 for b in betas],"o-")
    axes[1,0].set(xlabel="ASSUMED β",ylabel="Mean CL ΔT vs β=1/3 / µK",xticks=betas)
    for beta in betas:
        ps=_profile(partitions[beta],0);axes[1,1].plot([p["y_m"]*1e6 for p in ps],[p["temperature_rise_K"]*1e3 for p in ps],".-",label=f"β={beta:.3g}")
    axes[1,1].set(xlabel="y / µm",ylabel="Groove 1 gas T − T_rib / mK");axes[1,1].legend(fontsize=8)
    for ax in axes.flat:ax.grid(alpha=.2)
    finish(fig,7,"G2c | Roof / sidewall partition sensitivity — uncalibrated lumped paths", "βV + (1−β)V = V; effective areas remain bounded by physical wall areas. Lower predicted T does not validate a partition.")

    refinements=experiment["refinements"];ns=sorted(refinements);fig,axes=plt.subplots(2,2,figsize=(11.5,8),layout="constrained")
    for key,label in (("GDL_to_groove_W","GDL→groove"),("roof_removal_W","Roof"),("sidewalls_removal_W","Sidewalls")):
        axes[0,0].plot(ns,[refinements[n]["summary"][key]*1e6 for n in ns],"o-",label=label)
    axes[0,0].set(xlabel="Segments / groove",ylabel="Solved heat / µW",xticks=ns);axes[0,0].legend(fontsize=8)
    for key,label in (("GDL_temperature_max_K","Maximum GDL"),("under_rib_temperature_volume_mean_K","Mean under-rib"),("CL_temperature_volume_mean_K","Mean CL")):
        last=refinements[60]["summary"][key]
        axes[0,1].plot(ns,[(refinements[n]["summary"][key]-last)*1e6 for n in ns],"o-",label=label)
    axes[0,1].set(xlabel="Segments / groove",ylabel="Temperature difference vs 60 / µK",xticks=ns);axes[0,1].legend(fontsize=8)
    for n in ns:
        ps=_profile(refinements[n],0);axes[1,0].plot([p["y_m"]*1e6 for p in ps],[p["temperature_rise_K"]*1e3 for p in ps],".-",label=f"{n} segments")
    axes[1,0].set(xlabel="y / µm",ylabel="Groove 1 gas T − T_rib / mK");axes[1,0].legend(fontsize=8)
    vals=[refinements[n]["summary"]["local_residual_max_absolute_W"] for n in ns]
    axes[1,1].plot(ns,vals,"o-");axes[1,1].set(xlabel="Segments / groove",ylabel="Maximum local energy residual / W",xticks=ns);axes[1,1].ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    for ax in axes.flat:ax.grid(alpha=.2)
    error=max(p["maximum_error_relative_to_rise"] for p in experiment["verification"]["refinement"]["profiles"])*100
    finish(fig,8,"G2c | H4_Thermal100 actual solved 15 / 30 / 60 refinement", f"30→60 maximum axial profile error: {error:.3f}% of groove temperature rise. Interpolation is used only for diagnostic profile comparison.")

    fig,axes=plt.subplots(1,2,figsize=(12.7,5.8),layout="constrained");x=np.arange(5)
    for off,label,values in ((-.2,"Global",[r["summary"]["energy_residual_W"] for r in results.values()]),
        (0,"Groove 1",[r["groove_budgets"][0]["energy_residual_W"] if r["groove_budgets"] else 0 for r in results.values()]),
        (.2,"Groove 2",[r["groove_budgets"][1]["energy_residual_W"] if r["groove_budgets"] else 0 for r in results.values()])):
        axes[0].bar(x+off,values,.2,label=label)
    axes[0].set_xticks(x,LABELS,rotation=23,ha="right");axes[0].tick_params(axis="x",labelsize=7);axes[0].set_ylabel("Signed energy residual / W");axes[0].legend(fontsize=8)
    for mask,label in ((ag["pore_gdl"]&~ag["pore_full_rib_Dirichlet"],"Primary GDL (non-Dirichlet)"),(ag["pore_groove"],"Primary groove")):
        data=np.abs(ag["pore_residual_W"][mask]);positive=data[data>0]
        if len(positive):axes[1].hist(np.log10(positive),bins=np.linspace(-25,-13,45),histtype="step",label=f"{label}; exact zeros={np.count_nonzero(data==0)}")
    axes[1].set(xlabel="log₁₀ |local residual / W|",ylabel="Pore count");axes[1].legend(fontsize=7)
    tolerances=experiment["verification"]["tolerances"]
    finish(fig,9,"G2c | Numerical global, groove and internal-pore energy conservation", f"Absolute tolerance {tolerances['energy_balance_absolute_W']:g} W; relative {tolerances['energy_balance_relative']:g}. Exact zeros are excluded from log bins. Numerical checks only.")

    ac=closed["arrays"];loss=ac["GDL_temperature_difference_vs_flat_K"]
    bridge=ag["temperature_K"][ag["pore_gdl"]]-ac["temperature_K"][ac["pore_gdl"]]
    fig,axes=plt.subplots(2,2,figsize=(12,8.3),layout="constrained")
    dots=delta_plan(axes[0,0],loss,1e3);axes[0,0].set_title("Effect A: H1_NoInterface − H0_Flat",fontsize=10);fig.colorbar(dots,ax=axes[0,0],shrink=.75,label="Upper GDL ΔT / mK")
    dots=delta_plan(axes[0,1],bridge,1e6);axes[0,1].set_title("Effect B: H4_Thermal100 − H1_NoInterface",fontsize=10);fig.colorbar(dots,ax=axes[0,1],shrink=.75,label="Upper GDL ΔT / µK")
    chosen=(flat,closed,primary);axes[1,0].bar(np.arange(3),[r["summary"]["CL_temperature_volume_mean_K"]-tref for r in chosen],color=["#666666","#cf8a36","#3a87ad"])
    axes[1,0].set_xticks(np.arange(3),["H0_Flat","H1_NoInterface","H4_Thermal100"],rotation=12);axes[1,0].set_ylabel("Mean CL T − T_rib / K")
    A=closed["summary"]["CL_temperature_volume_mean_K"]-flat["summary"]["CL_temperature_volume_mean_K"]
    B=primary["summary"]["CL_temperature_volume_mean_K"]-closed["summary"]["CL_temperature_volume_mean_K"]
    axes[1,1].axis("off");axes[1,1].text(.01,.94,
        f"A | Lost direct contact: CL warming {A*1e3:.5f} mK\n\n"
        f"B | Groove gas path: CL change {B*1e6:.5f} µK\n\n"
        f"Net H4 − H0: CL warming {(A+B)*1e3:.5f} mK\n\n"
        "C | The anisotropic GDL spreads changes beyond\n     the groove footprints.\n\n"
        "H1 has missing solid contact, not restored flat rib.\nNo condensation conclusion follows from these dry fields.",va="top",fontsize=9)
    finish(fig,10,"G2c | Lost solid contact versus alternate groove-to-wall exchange", "Two difference maps use different stated units: mK for contact loss and µK for the much smaller gas-path compensation. All are solved responses.")
    return paths
