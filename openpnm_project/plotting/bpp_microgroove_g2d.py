"""G2d report figures from solved/frozen arrays and stated counterfactuals only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm, ListedColormap
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from .bpp_microgroove_geometry import _save
from .bpp_microgroove_g2b import _cavity_wire
from .shared_field_style import (_add_physical_pore_circles, SEQUENTIAL_BLUE_RED,
                           RH_SUPERSATURATION_MAX, _relative_humidity_colorbar_mappable,
                           _relative_humidity_colorbar_ticks)

FIGURES=("01_flat_vs_grooved_temperature_3d.png","02_flat_vs_grooved_H2O_mole_fraction.png","03_flat_vs_grooved_RH_xy.png",
    "04_delta_RH_grooved_minus_flat.png","05_RH_composition_vs_temperature_contributions.png","06_nonisothermal_vapor_flux_budget.png",
    "07_groove_axial_T_vapor_RH_profiles.png","08_isothermal_vs_nonisothermal.png","09_coupled_gas_open_fraction_sensitivity.png",
    "10_supersaturation_and_groove_wall_RH.png","11_coupled_mass_energy_balance.png","12_nonisothermal_segmentation_convergence.png")
LABELS=("C0_Flat","C1_BlockedGas","C2_Open25","C3_Open50\n(primary)","C4_Open100")


def _view(result):
    return {"arrays":result["arrays"],"metadata":result["metadata"]["vapor"]}


def _profile(result,gid,kind="node"):
    return sorted((p for p in result["vapor"]["profiles"] if p["groove_id"]==gid and p["record"]==kind),key=lambda p:p["y_m"])


def _symmetric(values):
    extent=max(float(abs(values).max()),np.finfo(float).eps)
    return TwoSlopeNorm(vmin=-extent,vcenter=0,vmax=extent)


def _circles(ax, xyz, diam, mask, values, norm, cmap, *, rh=False):
    values=np.asarray(values)
    if rh and norm.vmax > 1:
        mappable=_relative_humidity_colorbar_mappable(norm.vmin,norm.vmax)
        return _add_physical_pore_circles(ax,xyz,diam,mask,values=values,cmap=mappable.cmap,
                                          norm=mappable.norm,edgecolor="#232323")
    return _add_physical_pore_circles(ax,xyz,diam,mask,values=values,norm=norm,cmap=cmap,edgecolor="#232323")


def _groove_nodes(ax, xyz, mask, values, norm, cmap, *, rh=False):
    if not np.any(mask):
        return
    if rh and norm.vmax > 1:
        mappable = _relative_humidity_colorbar_mappable(norm.vmin, norm.vmax)
        norm, cmap = mappable.norm, mappable.cmap
    ax.scatter(xyz[mask, 1], xyz[mask, 2], c=np.asarray(values)[mask],
               norm=norm, cmap=cmap, marker="s", s=18, edgecolors="#301028",
               linewidths=.45, zorder=5, label="Groove nodes (schematic size)")


def _plan(ax, result, values, norm, cmap, *, footprints=True, supersaturated=False, show_groove=False):
    """Top GDL plane only; projected circles use modeled physical diameters."""
    a=result["arrays"]; xyz=a["coords"]*1e6; mask=a["pore_gdl"] & a["pore_top"]
    projected=xyz.copy(); projected[:,2]=xyz[:,0]
    dots=_circles(ax,projected,np.asarray(a["pore_diameter_m"])*1e6,mask,values,norm,cmap,rh=supersaturated)
    if show_groove:
        _groove_nodes(ax, projected, a["pore_groove"], values, norm, cmap, rh=supersaturated)
    ax.set(xlim=(0,1200),ylim=(0,320),xlabel="y [µm]",ylabel="x [µm]")
    ax.set_aspect("equal")
    return dots


def _yz(ax,result,values,norm,cmap,*,rh=False,show_boundary=False,show_groove=False):
    a=result["arrays"];xyz=a["coords"]*1e6;xs=np.unique(xyz[a["pore_gdl"],0]);x=xs[np.argmin(abs(xs-90))]
    mask=a["pore_gdl"]&(xyz[:,0]==x)
    dots=_circles(ax,xyz,np.asarray(a["pore_diameter_m"])*1e6,mask,values,norm,cmap,rh=rh)
    if show_boundary:
        from matplotlib.patches import Rectangle
        metadata=result["metadata"]["vapor"]; y0,y1=np.array(metadata["rib_y_bounds_m"])*1e6
        for start,end in ((0,y0),(y1,1200)):
            ax.add_patch(Rectangle((start,320),end-start,100,facecolor="#9bcdf2",edgecolor="black",lw=.6))
            ax.text((start+end)/2,370,"Channel",ha="center",va="center",fontsize=7)
        ax.add_patch(Rectangle((y0,320),y1-y0,100,facecolor="#e8ac7e",edgecolor="black",lw=.6))
        ax.text((y0+y1)/2,407,"Rib",ha="center",va="center",fontsize=7)
        for g in metadata.get("grooves",[]):
            if g["x_start_m"]*1e6 <= x <= g["x_end_m"]*1e6:
                ax.add_patch(Rectangle((y0,320),y1-y0,g["depth_m"]*1e6,facecolor="white",edgecolor="#ad1f6d",lw=.8))
                ax.text((y0+y1)/2,350,"Groove cavity",ha="center",fontsize=7)
    if show_groove:
        groove_mask = np.zeros(len(xyz), dtype=bool)
        for g in result["metadata"]["vapor"].get("grooves", []):
            x0, x1 = g["x_start_m"] * 1e6, g["x_end_m"] * 1e6
            if x0 <= x <= x1:
                groove_mask |= a["pore_groove"] & (xyz[:, 0] >= x0) & (xyz[:, 0] <= x1)
        _groove_nodes(ax, xyz, groove_mask, values, norm, cmap, rh=rh)
    ax.set(xlim=(0,1200),ylim=(0,420 if show_boundary else 320),xlabel="y [µm]",ylabel="z [µm]");ax.set_aspect("equal");ax.set_xticks([0,360,840,1200])
    return dots


def plot_g2d(experiment,output_dir,*,spatial_only=False):
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    results=experiment["results"];flat,primary=results["C0_Flat"],results["C3_Open50"];af,ag=flat["arrays"],primary["arrays"]
    tref=None if spatial_only else primary["thermal"]["summary"]["rib_temperature_K"];paths=[]
    def save(fig,index,title,footer):
        fig.get_layout_engine().set(rect=(0,.09,1,.91));fig.suptitle(title,fontsize=12)
        fig.text(.5,.02,footer,ha="center",fontsize=8)
        path=folder/FIGURES[index];_save(fig,path);paths.append(path)
    def paired_3d(field,index,label,cmap):
        data=np.concatenate([a[field] for a in (af,ag)]);norm=Normalize(data.min(),data.max())
        fig=plt.figure(figsize=(12.8,6.8),layout="constrained");axes=[]
        for i,(r,title) in enumerate(((flat,"C0_Flat — baseline"),(primary,"C3_Open50 — primary grooved reference"))):
            ax=fig.add_subplot(1,2,i+1,projection="3d");axes.append(ax);a=r["arrays"];xyz=a["coords"]*1e6;m=a["pore_gdl"]
            ax.add_collection3d(Line3DCollection(xyz[a["conns"][a["throat_gdl"]]],colors="#aaaaaa",linewidths=.25,alpha=.3))
            diam=np.asarray(a["pore_diameter_m"])[m]
            dots=ax.scatter(*xyz[m].T,c=a[field][m],s=8*(diam/np.median(diam))**2,cmap=cmap,norm=norm,depthshade=False)
            m=a["pore_groove"]
            if m.any():
                ax.scatter(*xyz[m].T,c=a[field][m],s=25,marker="s",cmap=cmap,norm=norm,depthshade=False,edgecolors="#802660",linewidths=.4)
                _cavity_wire(ax,_view(r))
            ax.set(xlim=(0,320),ylim=(0,1200),zlim=(0,410),xlabel="x / µm",ylabel="y / µm",zlabel="z / µm",title=title)
            ax.view_init(elev=24,azim=-48);ax.set_box_aspect((320,1200,410));ax.tick_params(labelsize=7)
        fig.colorbar(dots,ax=axes,shrink=.65,pad=.06,label=label)
        save(fig,index,"G2d | "+label+" — dry one-way Fourier → vapor", "GDL marker areas scale with diameter squared (3D display units). Squares / purple wire: groove gas volumes / cavity.")
    paired_3d("fourier_temperature_K",0,"Solved Fourier temperature / K",SEQUENTIAL_BLUE_RED)
    paired_3d("h2o_mole_fraction",1,"Nonisothermal H₂O mole fraction [−]",SEQUENTIAL_BLUE_RED)

    values=np.concatenate([af["relative_humidity"],ag["relative_humidity"]])
    norm=Normalize(values.min(),values.max())
    fig,axes=plt.subplots(2,2,figsize=(13.5,7.8),layout="constrained")
    for col,r in enumerate((flat,primary)):
        dots=_plan(axes[0,col],_view(r),r["arrays"]["relative_humidity"],norm,"coolwarm",supersaturated=True,show_groove=True)
        axes[0,col].set_title(r["name"]+" — upper GDL",fontsize=10)
        _yz(axes[1,col],r,r["arrays"]["relative_humidity"],norm,SEQUENTIAL_BLUE_RED,rh=True,show_boundary=True,show_groove=True);axes[1,col].set_title("y–z section at x=100 µm",fontsize=10)
    cb=fig.colorbar(dots,ax=list(axes.flat),shrink=.8,label="RH [−] — dry-model prediction",
                    extend="max" if values.max()>RH_SUPERSATURATION_MAX else "neither")
    cb.set_ticks(_relative_humidity_colorbar_ticks(norm.vmin,norm.vmax,cb.get_ticks()))
    save(fig,2,"G2d | Nonisothermal RH on identical GDL pores", "GDL circles: modeled diameters; squares: groove nodes (schematic size). RH > 1: dry-model diagnostic, not liquid saturation.")

    temperature=np.concatenate([a["fourier_temperature_K"][a["pore_gdl"] | a["pore_groove"]] for a in (af,ag)])
    tnorm=Normalize(float(temperature.min()),float(temperature.max()))
    fig,axes=plt.subplots(2,2,figsize=(13.5,7.8),layout="constrained")
    for col,r in enumerate((flat,primary)):
        temp=r["arrays"]["fourier_temperature_K"]
        dots=_plan(axes[0,col],_view(r),temp,tnorm,SEQUENTIAL_BLUE_RED,show_groove=True)
        axes[0,col].set_title(r["name"]+" — top GDL",fontsize=10)
        _yz(axes[1,col],r,temp,tnorm,SEQUENTIAL_BLUE_RED,show_boundary=True,show_groove=True)
        axes[1,col].set_title("y–z section at x=100 µm",fontsize=10)
    fig.colorbar(dots,ax=list(axes.flat),shrink=.8,label="Temperature [K]")
    fig.get_layout_engine().set(rect=(0,.09,1,.91));fig.suptitle("G2d | Temperature: flat and grooved GDL",fontsize=12)
    fig.text(.5,.02,"Saved temperatures; GDL circles: modeled diameters; squares: groove nodes (schematic size).",ha="center",fontsize=8)
    temperature_path=folder/"03a_flat_vs_grooved_temperature.png";_save(fig,temperature_path)
    if spatial_only:
        paths.append(temperature_path)

    decomp=experiment["decomposition"];delta=decomp["delta_RH_total"];dnorm=_symmetric(delta)
    view={"arrays":af,"metadata":primary["metadata"]["vapor"]}
    fig,axes=plt.subplots(2,1,figsize=(10.7,7.6),layout="constrained")
    dots=_plan(axes[0],view,delta,dnorm,"RdBu_r");axes[0].set_title("Upper GDL",fontsize=10)
    _yz(axes[1],flat,delta,dnorm,"RdBu_r");axes[1].set_title("Original GDL y–z section",fontsize=10)
    fig.colorbar(dots,ax=list(axes),shrink=.85,label="RH(C3_Open50) − RH(C0_Flat)")
    save(fig,3,"G2d | Paired nonisothermal RH change", "Negative: reduced vapor RH. This does not calculate condensation, liquid inventory or drainage.")

    fig,axes=plt.subplots(3,1,figsize=(11,10.4),layout="constrained");rib=af["pore_under_rib"];vol=af["pore_volume_m3"]
    keys=("delta_RH_total","delta_RH_composition_associated","delta_RH_temperature_associated")
    for ax,key,label in zip(axes,keys,("Total: R(x_G,T_G) − R(x_F,T_F)","Composition-associated: R(x_G,T_F) − R(x_F,T_F)","Temperature-associated: R(x_G,T_G) − R(x_G,T_F)")):
        dots=_plan(ax,view,decomp[key],dnorm,"RdBu_r")
        mean=np.average(decomp[key][rib],weights=vol[rib]);ax.set_title(label+f"; under-rib mean {mean:+.7f}",fontsize=9)
    fig.colorbar(dots,ax=list(axes),shrink=.85,label="ΔRH [shared scale for all three maps]")
    save(fig,4,"G2d | Exact algebraic RH decomposition via R(x_G,T_F)", f"Maximum sum residual: {decomp['max_absolute_residual']:.3g}. Composition already depends on T-dependent conductance; it is not a pure geometry effect.")

    if spatial_only:
        return paths

    fig,axes=plt.subplots(1,2,figsize=(13,5.9),layout="constrained");xx=np.arange(5)
    for i,(key,label,color) in enumerate((("generation_mol_per_s","Bottom generation","#555555"),("conventional_outlet_mol_per_s","Conventional channel","#377cb1"),
            ("groove_outlet_mol_per_s","Groove mouths","#3e9664"),("mass_residual_mol_per_s","Residual","#c63b4d"))):
        axes[0].bar(xx+(i-1.5)*.18,[r["summary"][key]*1e9 for r in results.values()],.18,label=label,color=color)
    axes[0].set_ylabel("Signed external vapor rate / nmol s⁻¹");axes[0].legend(fontsize=7,ncols=2);axes[0].set_ylim(top=max(r["summary"]["generation_mol_per_s"] for r in results.values())*1e9*1.3)
    for off,key,label in ((-.18,"groove_removal_fraction","Groove mouths"),(.18,"conventional_removal_fraction","Conventional channels")):
        axes[1].bar(xx+off,[r["summary"][key]*100 for r in results.values()],.36,label=label)
    axes[1].set_ylabel("Signed fraction of prescribed generation [%]");axes[1].legend(fontsize=7)
    for ax in axes:ax.set_xticks(xx,LABELS,rotation=22,ha="right");ax.tick_params(axis="x",labelsize=7);ax.axhline(0,color="black",lw=.6)
    save(fig,5,"G2d | Dry nonisothermal vapor budget", "Generation = conventional outlet + signed net groove-mouth outlet. Internal GDL→groove transfer is not an extra external sink.")

    fig,axes=plt.subplots(6,2,figsize=(11.8,14),sharex=True,layout="constrained")
    for gid in (0,1):
        nodes=_profile(primary,gid);links=_profile(primary,gid,"connection");y=[p["y_m"]*1e6 for p in nodes]
        for row,key,label,scale in ((0,"temperature_K","Gas T − T_rib / mK",1e3),(1,"h2o_mole_fraction","H₂O mole fraction [−]",1),
            (2,"gas_RH","Gas-volume RH",1),(5,"local_GDL_influx_mol_per_s","Local GDL influx / nmol s⁻¹",1e9)):
            vals=[(p[key]-tref if row==0 else p[key])*scale for p in nodes]
            axes[row,gid].plot(y,vals,"o-",ms=2.6,lw=.8);axes[row,gid].set_ylabel(label,fontsize=8)
        for key,label,style in (("roof_reference_RH","Roof reference","-"),("sidewall_reference_RH","Sidewall reference","--")):
            segment=[p for p in nodes if p[key] is not None];axes[3,gid].plot([p["y_m"]*1e6 for p in segment],[p[key] for p in segment],style,lw=1,label=label)
        axes[3,gid].set_ylabel("Wall-reference RH",fontsize=8);axes[3,gid].legend(fontsize=6)
        axes[4,gid].plot([p["y_m"]*1e6 for p in links],[p["axial_vapor_plus_y_mol_per_s"]*1e9 for p in links],"o-",ms=2.6,lw=.8)
        axes[4,gid].set_ylabel("Axial +y vapor / nmol s⁻¹",fontsize=8);axes[4,gid].axhline(0,color="black",lw=.6)
        axes[0,gid].set_title(f"Groove {gid+1}",fontsize=10)
        for ax in axes[:,gid]:
            for end in (360,840):ax.axvline(end,color="#802660",ls="--",lw=.7)
            ax.grid(alpha=.2)
        axes[-1,gid].set(xlabel="y / µm (mouths at 360 and 840)",xticks=[360,480,600,720,840])
    save(fig,6,"G2d | C3_Open50 solved groove temperature, vapor and RH", "Both wall surfaces use T_rib, so their reference RH overlaps. Diffusive molar flux is not a flow velocity; no wall film is calculated.")

    fig,axes=plt.subplots(2,2,figsize=(11,7.8),layout="constrained")
    for ax,oldkey,newkey,label,factor in zip(axes.flat,("groove_removal_fraction","under_rib_RH_volume_mean","GDL_RH_max","GDL_supersaturated_pore_volume_fraction"),
        ("groove_removal_fraction","under_rib_RH_volume_mean","GDL_RH_max","GDL_supersaturated_volume_fraction"),
        ("Groove vapor fraction [%]","Mean under-rib RH","Maximum GDL RH","Supersaturated GDL volume [%]"),(100,1,1,100)):
        for off,source,title in ((-.18,"iso","G2b: isothermal"),(.18,"noniso","G2d: Fourier temperatures")):
            vals=[experiment["saved_isothermal"][name]["summary"][oldkey]*factor if source=="iso" else results[name]["summary"][newkey]*factor for name in ("C0_Flat","C3_Open50")]
            ax.bar(np.array([0,1])+off,vals,.36,label=title)
        ax.set_xticks([0,1],["Flat","Primary groove"]);ax.set_ylabel(label);ax.legend(fontsize=7)
    save(fig,7,"G2d | Validated isothermal versus nonisothermal solves", "These compare actual vapor solutions with conductances updated at their own temperatures; G2b RH was not combined arithmetically with G2c T.")

    sweep=[r["summary"] for n,r in results.items() if n!="C0_Flat"];xx=[s["gas_open_fraction"] for s in sweep]
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.8),layout="constrained")
    for ax,key,label,scale in zip(axes.flat,("groove_removal_fraction","under_rib_RH_volume_mean","GDL_RH_max","GDL_supersaturated_volume_fraction"),
        ("Groove removal [%]","Mean under-rib RH","Maximum GDL RH","Supersaturated GDL volume [%]"),(100,1,1,100)):
        ax.plot(xx,[s[key]*scale for s in sweep],"o-");ax.set(xlabel="ASSUMED gas-accessible interface fraction",ylabel=label,xticks=xx);ax.grid(alpha=.2)
    save(fig,8,"G2d | Gas-accessibility sensitivity, identical thermal configuration", "C1=0, C2=0.25, C3=0.50 primary, C4=1 ideal-open bound. Thermal fields are proved array-exact; interface fractions are not measured porosity.")

    fig,axes=plt.subplots(2,2,figsize=(12.8,8.6),layout="constrained")
    for ax,r in zip(axes[0],(flat,primary)):
        _yz(ax,r,(r["arrays"]["relative_humidity"]>1).astype(float),Normalize(0,1),ListedColormap(["#b5d7ec","#c83737"]))
        ax.set_title(r["name"]+": red = dry RH>1",fontsize=10)
    for gid in (0,1):
        nodes=[p for p in _profile(primary,gid) if not p["is_mouth"]];ys=[p["y_m"]*1e6 for p in nodes]
        axes[1,0].plot(ys,[p["gas_RH"] for p in nodes],label=f"G{gid+1} gas")
        axes[1,0].plot(ys,[p["roof_reference_RH"] for p in nodes],"--",label=f"G{gid+1} roof / sidewall reference")
    axes[1,0].axhline(1,color="black",lw=.8,ls=":");axes[1,0].set(xlabel="y / µm",ylabel="RH");axes[1,0].legend(fontsize=7)
    m=ag["pore_groove"];xyz=ag["coords"]*1e6
    dots=axes[1,1].scatter(xyz[m,1],xyz[m,0],c=ag["groove_roof_reference_RH"][m],cmap="viridis",s=40,marker="s")
    high=m&(ag["groove_roof_reference_RH"]>1)
    if high.any():axes[1,1].scatter(xyz[high,1],xyz[high,0],facecolors="none",edgecolors="red",s=90)
    axes[1,1].set(xlim=(360,840),ylim=(0,320),xlabel="y / µm",ylabel="x / µm",title=f"Wall-reference RH>1: {primary['summary']['wall_supersaturated_segment_count']} segments")
    fig.colorbar(dots,ax=axes[1,1],label="Roof / sidewall reference RH",shrink=.8)
    save(fig,9,"G2d | Supersaturation and approximate groove-wall RH", "Wall reference uses gas-volume partial pressure at prescribed T_rib. No wall concentration boundary layer, condensation, wet pore or liquid film is activated.")

    fig,axes=plt.subplots(2,2,figsize=(12.8,8.6),layout="constrained");xx=np.arange(5)
    for off,label,kind in ((-.2,"Global","global"),(0,"Groove 1",0),(.2,"Groove 2",1)):
        mv=[];hv=[]
        for r in results.values():
            if kind=="global":mv.append(r["summary"]["mass_residual_mol_per_s"]);hv.append(r["summary"]["energy_residual_W"])
            elif r["vapor"]["groove_budgets"]:mv.append(r["vapor"]["groove_budgets"][kind]["residual_mol_per_s"]);hv.append(r["thermal"]["groove_budgets"][kind]["energy_residual_W"])
            else:mv.append(0);hv.append(0)
        axes[0,0].bar(xx+off,mv,.2,label=label);axes[0,1].bar(xx+off,hv,.2,label=label)
    for ax,label in ((axes[0,0],"Signed vapor residual / mol s⁻¹"),(axes[0,1],"Signed conductive heat residual / W")):
        ax.set_xticks(xx,LABELS,rotation=24,ha="right");ax.tick_params(axis="x",labelsize=7);ax.set_ylabel(label);ax.legend(fontsize=7)
    for col,field,mask,label in ((0,"pore_vapor_residual_mol_per_s",~np.isfinite(ag["pore_vapor_value_BC_XB"]),"log₁₀ |local vapor residual / (mol s⁻¹)|"),
        (1,"frozen_thermal__pore_residual_W",~ag["frozen_thermal__pore_full_rib_Dirichlet"],"log₁₀ |local heat residual / W|")):
        for region,name in ((ag["pore_gdl"],"GDL"),(ag["pore_groove"],"Groove")):
            vals=abs(ag[field][mask&region]);positive=vals[vals>0]
            if len(positive):axes[1,col].hist(np.log10(positive),bins=30,histtype="step",label=name+f"; zeros={np.count_nonzero(vals==0)}")
        axes[1,col].set(xlabel=label,ylabel="Pore count");axes[1,col].legend(fontsize=7)
    save(fig,10,"G2d | Independent mass and frozen-coefficient energy conservation", "Signed sources, outlets, wall exchanges and Dirichlet reactions; no flux rescaling. Exact zeros are excluded from log bins. No complete multiphase energy balance is claimed.")

    fine=experiment["fine"];pair=(primary,fine);ns=[30,60];fig,axes=plt.subplots(2,2,figsize=(12,8.4),layout="constrained")
    axes[0,0].plot(ns,[r["summary"]["groove_outlet_mol_per_s"]*1e9 for r in pair],"o-");axes[0,0].set(xlabel="Segments / groove",ylabel="Net groove outlet / nmol s⁻¹",xticks=ns)
    for key,label in (("under_rib_RH_volume_mean","Mean under-rib RH"),("GDL_RH_max","Max GDL RH"),("GDL_T_max_K","Max GDL temperature rise")):
        v0,v1=(r["summary"][key] for r in pair);scale=abs(v1-tref) if key.endswith("_K") else abs(v1)
        axes[0,1].plot(ns,[100*(v0-v1)/scale,0],"o-",label=label)
    axes[0,1].set(xlabel="Segments / groove",ylabel="Difference vs 60 / reference scale [%]",xticks=ns);axes[0,1].legend(fontsize=7)
    for r,n in zip(pair,ns):
        ps=_profile(r,0);axes[1,0].plot([p["y_m"]*1e6 for p in ps],[(p["temperature_K"]-tref)*1e3 for p in ps],".-",label=f"{n} segments")
        for gid in (0,1):
            ps=_profile(r,gid);axes[1,1].plot([p["y_m"]*1e6 for p in ps],[p["gas_RH"] for p in ps],ls="-" if gid==0 else "--",label=f"{n} segments G{gid+1}")
    axes[1,0].set(xlabel="y / µm",ylabel="Groove 1 T − T_rib / mK");axes[1,1].set(xlabel="y / µm",ylabel="Solved groove gas RH")
    for ax in axes[1]:ax.legend(fontsize=7)
    for ax in axes.flat:ax.grid(alpha=.2)
    save(fig,11,"G2d | Actual dry nonisothermal 30 / 60 segmentation comparison", "Same original GDL; profiles use physical y coordinates. Temperature-error scales use rise above T_rib, not the approximately 350 K absolute offset.")
    return paths
