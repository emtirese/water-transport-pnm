"""Stage 7e-2 figures from solved snapshots and throat rates only."""
from pathlib import Path
from uuid import uuid4

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Colormap, Normalize, ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from .shared_field_style import (
    SEQUENTIAL_BLUE_RED, DIVERGING_BLUE_WHITE_RED,
    _relative_humidity_colorbar_mappable, _relative_humidity_colorbar_ticks,
)


class _MaskedSharedColormap(Colormap):
    """Keep shared finite-value colors while honoring masked 2D gas cells."""
    def __init__(self, shared):
        super().__init__(shared.name, N=shared.N)
        self.shared = shared

    def __call__(self, X, alpha=None, bytes=False):
        rgba=np.array(self.shared(X,alpha=alpha,bytes=bytes),copy=True)
        missing=np.ma.getmaskarray(X)
        if np.any(missing):
            bad=np.array(self._rgba_bad)
            if bytes:bad=np.round(bad*255).astype(np.uint8)
            rgba[missing]=bad
        return rgba


def _decorate(ax,fields):
    g=fields["meta"]["geometry"]
    ly=(g["channel_width_m"]+g["rib_width_m"])*1e6
    lz=g["gdl_thickness_m"]*1e6
    start=g["channel_left_width_m"]*1e6
    end=start+g["rib_width_m"]*1e6
    for left,right,color,label in ((0,start,"#2878b5","1/2 channel"),(start,end,"#555555","Rib"),(end,ly,"#2878b5","1/2 channel")):
        ax.plot([left,right],[lz+7,lz+7],color=color,lw=5,solid_capstyle="butt")
        ax.text((left+right)/2,lz+15,f"{label} ({right-left:g} µm)",ha="center",va="bottom",fontsize=8)
    ax.plot([0,ly],[0,0],color="#c73030",lw=1.5)
    ax.axvline(0,color="gray",ls="--",lw=.8)
    ax.axvline(ly,color="gray",ls="--",lw=.8)
    for boundary in (start,end):
        ax.plot([boundary,boundary],[0,lz],color="black",ls="--",lw=.7,alpha=.55)
    ax.set(xlim=(-8,ly+8),ylim=(-5,lz+42),xlabel="Lateral y [µm]",ylabel="Through-plane z [µm]")
    ax.set_xticks([0,start,end,ly],labels=[f"{value:g}" for value in (0,start,end,ly)])
    ax.set_aspect("equal",adjustable="box")
    ax.tick_params(labelsize=8)


def _norm(values,signed=False,rh=False):
    values=np.asarray(values)
    valid=values[np.isfinite(values)]
    lo,hi=(float(valid.min()),float(valid.max())) if valid.size else (0.,1.)
    if signed:
        bound=max(abs(lo),abs(hi)) or 1.
        return Normalize(vmin=-bound,vmax=bound),DIVERGING_BLUE_WHITE_RED
    upper=hi if hi>lo else lo+max(abs(lo)*.01,1e-12)
    if rh:
        # The shared RH map reserves magenta for RH > 1. Keep a finite
        # sub-saturation display interval even for an entirely wet field.
        lower=min(lo,np.nextafter(1.,0.)) if upper>1 else lo
        mappable=_relative_humidity_colorbar_mappable(lower,upper)
        cmap=mappable.cmap
        if cmap.name=="relative_humidity_blue_red_magenta":
            cmap=_MaskedSharedColormap(cmap)
        return mappable.norm,cmap
    return Normalize(lo,upper),SEQUENTIAL_BLUE_RED


def _colorbar(fig,artist,**kwargs):
    bar=fig.colorbar(artist,**kwargs)
    if isinstance(artist.norm,BoundaryNorm) and np.array_equal(artist.norm.boundaries,[-.5,.5,1.5]):
        bar.set_ticks([0,1],labels=["0: No site","1: Nucleation site"])
    elif artist.get_cmap().name=="relative_humidity_blue_red_magenta":
        bar.set_ticks(_relative_humidity_colorbar_ticks(artist.norm.vmin,artist.norm.vmax,bar.get_ticks()))
        bar.ax.set_title("RH > 1: magenta",fontsize=7,pad=8)
    return bar


def _masked_rh_legend(ax):
    ax.legend(handles=[Patch(facecolor="#e5e5e5",edgecolor="#aaaaaa",
        label="Internal wet pore: numerical anchor; gas RH not displayed")],
        loc="upper center",bbox_to_anchor=(.5,-.28),frameon=False,fontsize=8)


def _save_figure(fig,path):
    """Render completely before replacing an existing Windows preview file."""
    path=Path(path)
    temporary=path.parent/(".render_"+uuid4().hex[:8]+".png")
    try:
        fig.savefig(temporary,dpi=300,bbox_inches="tight")
        temporary.replace(path)
    finally:
        plt.close(fig)
        if temporary.is_file():temporary.unlink()


def _draw(ax,fields,values,style,norm,cmap,*,mask=None,contour=None):
    coords=fields["network"]["pore.coords"]*1e6
    values=np.asarray(values)
    valid=np.isfinite(values)
    if mask is not None:
        valid &= mask
    if style=="a":
        # All exact simulated pore positions; excluded sparse values are gray.
        ax.scatter(coords[:,1],coords[:,2],c="#e5e5e5",s=12,linewidths=0)
        artist=ax.scatter(coords[valid,1],coords[valid,2],c=values[valid],s=18,norm=norm,cmap=cmap,linewidths=0)
    else:
        meta=fields["meta"]; g=meta["resolved_geometry"]
        matrix=np.ma.masked_all((meta["Nz"],meta["Ny"]))
        matrix[meta["Iz"][valid],meta["Iy"][valid]]=values[valid]
        y=np.arange(meta["Ny"]+1)*g["dy_m"]*1e6
        z=np.arange(meta["Nz"]+1)*g["dz_m"]*1e6
        # Use the same explicit neutral color as the pore view, not white
        # (which could be confused with the physical zero of signed maps).
        if mask is not None:
            cmap=cmap.copy()
            cmap.set_bad("#e5e5e5")
        artist=ax.pcolormesh(y,z,matrix,cmap=cmap,norm=norm,shading="flat")
    if contour is not None:
        meta=fields["meta"]
        matrix=np.zeros((meta["Nz"],meta["Ny"]))
        matrix[meta["Iz"],meta["Iy"]]=contour
        if matrix.min()<1<matrix.max():
            ax.contour(np.unique(coords[:,1]),np.unique(coords[:,2]),matrix,levels=[1],colors="black",linewidths=.7)
    _decorate(ax,fields)
    return artist


def plot_reference(bundle,fields,folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    paths=[]
    def save(fig,name):
        path=folder/name;_save_figure(fig,path);paths.append(str(path))
    rib=np.asarray(fields["network"]["pore.rib"],dtype=bool)
    categorical=ListedColormap(["#8ecae6","#888888"])
    for style in ("a","b"):
        fig,ax=plt.subplots(figsize=(10.5,4.7))
        _draw(ax,fields,rib.astype(int),style,BoundaryNorm([-.5,.5,1.5],2),categorical)
        ax.text(.02,-.24,"Bottom: external CL/GDL H2O j/(2F) and heat jη\nTop 1/2 channels: vapor composition; thermally no-flux\nTop rib: T = T_rib; vapor no-flux. Side edges: symmetry/no-flux.",
                transform=ax.transAxes,fontsize=9,va="top")
        ax.set_title("01 | GDL geometry and physical boundaries\ny lateral, z through-plane; x = one 40 µm strip",fontsize=11,pad=22)
        fig.tight_layout()
        save(fig,f"01{style}_Model_Geometry_and_Boundary_Conditions.png")
    dry,wet,final=(fields[k] for k in ("dry","wet","final"))
    temps=np.r_[dry["temperature_k"],final["temperature_k"]]
    rhs=np.r_[dry["relative_humidity"],wet["relative_humidity"],final["relative_humidity"]]
    rates=np.r_[wet["eq17_liquid_phase_change_rate_mol_per_s"],final["eq17_liquid_phase_change_rate_mol_per_s"]]
    norm_T,cmap_T=_norm(temps)
    norm_RH,cmap_RH=_norm(rhs,rh=True)
    norm_rate,cmap_rate=_norm(rates,signed=True)
    gas_valid=~wet["eq16_nucleation_site_mask"] | wet["eq17_interface_mask"]
    stages=[
        ("02","Initial_Temperature",dry["temperature_k"],"Predictor T⁽⁰⁾ [K]",norm_T,cmap_T,None,None),
        ("03","Dry_H2O_Vapor_Mole_Fraction",dry["h2o_mole_fraction"],"Dry H2O mole fraction [–]",*_norm(dry["h2o_mole_fraction"]),None,None),
        ("04","Dry_Relative_Humidity",dry["relative_humidity"],"Dry predictor RH [–]",norm_RH,cmap_RH,None,dry["relative_humidity"]),
        ("05","Eq16_Nucleation_Sites",wet["eq16_nucleation_site_mask"].astype(int),"Eq.16 accepted site [0/1]",BoundaryNorm([-.5,.5,1.5],2),ListedColormap(["#d5d5d5","#d7191c"]),None,dry["relative_humidity"]),
        ("06","Post_Nucleation_Relative_Humidity",wet["relative_humidity"],"Post-nucleation RH at T⁽⁰⁾ [–]",norm_RH,cmap_RH,gas_valid,None),
        ("07","Interfacial_Phase_Change_Rate_initial",wet["eq17_liquid_phase_change_rate_mol_per_s"],"Initial Eq.17 liquid rate [mol/s]; + condensation",norm_rate,cmap_rate,wet["eq17_interface_mask"],None),
        ("08","Latent_Heat_Temperature_Effect",fields["delta_T"],"Latent correction ΔT = T⁽¹⁾ − T⁽⁰⁾ [K]",*_norm(fields["delta_T"],signed=True),None,None),
        ("09","Corrected_Temperature",final["temperature_k"],"Corrected T⁽¹⁾ [K]",norm_T,cmap_T,None,None),
        ("10","Corrected_Relative_Humidity",final["relative_humidity"],"Corrected RH at T⁽¹⁾ [–]",norm_RH,cmap_RH,gas_valid,None),
        ("11","Interfacial_Phase_Change_Rate_final",final["eq17_liquid_phase_change_rate_mol_per_s"],"Corrected Eq.17 liquid rate [mol/s]; + condensation",norm_rate,cmap_rate,final["eq17_interface_mask"],None)]
    for number,name,values,label,norm,cmap,mask,contour in stages:
        for style in ("a","b"):
            fig,ax=plt.subplots(figsize=(10.5,4.5))
            artist=_draw(ax,fields,values,style,norm,cmap,mask=mask,contour=contour)
            suffix="Exact pore values" if style=="a" else "Discrete cell overview (no interpolation)"
            if number in ("06","10"):
                suffix+="; internal wet gas anchors masked"
                _masked_rh_legend(ax)
            ax.set_title(f"{number} | {label}\n{suffix}",fontsize=10,pad=24)
            _colorbar(fig,artist,ax=ax,shrink=.72,pad=.025,label=label)
            fig.tight_layout()
            filename="Eq16_Nucleation_Distribution" if number=="05" and style=="b" else name
            save(fig,f"{number}{style}_{filename}.png")
    # Only actual throat rates enter the two vector maps. Arrow length and
    # color both represent magnitude, with signed direction along each conduit.
    for number,name,key,unit in (("02","Initial_Heat_Flow","heat_rate","W"),("03","Dry_H2O_Vapor_Flow","vapor_rate","mol/s")):
        fig,ax=plt.subplots(figsize=(10.5,4.5))
        pn=fields["network"];coords=pn["pore.coords"]
        conns=pn["throat.conns"]
        delta=coords[conns[:,1]]-coords[conns[:,0]]
        direction=delta/np.linalg.norm(delta,axis=1)[:,None]
        flow=fields[key];maximum=max(float(np.max(np.abs(flow))),1e-30)
        vectors=direction*(flow/maximum)[:,None]*26.
        midpoint=fields["midpoint"]*1e6
        ax.scatter(coords[:,1]*1e6,coords[:,2]*1e6,s=3,c="#bbbbbb")
        arrows=ax.quiver(midpoint[:,1],midpoint[:,2],vectors[:,1],vectors[:,2],np.abs(flow),
            angles="xy",scale_units="xy",scale=1,cmap=SEQUENTIAL_BLUE_RED,width=.002,pivot="mid")
        _decorate(ax,fields)
        ax.set_title(f"{number}c | Predictor throat flow direction and magnitude\nLongest arrow = {maximum:.3e} {unit}; exact conduit rates",fontsize=10,pad=24)
        _colorbar(fig,arrows,ax=ax,shrink=.72,pad=.025,label=f"Absolute throat rate [{unit}]")
        fig.tight_layout();save(fig,f"{number}c_{name}.png")
    from .reduced_liquid_state import plot_reduced_liquid_state, load_reduced_liquid_state_exports
    state_bundle = bundle
    if state_bundle is None and (folder/"reduced_liquid_cluster_state_summary.json").is_file():
        state_bundle = load_reduced_liquid_state_exports(folder)
    if state_bundle is not None and state_bundle.get("reduced_liquid_state") is not None:
        paths.extend(str(path) for path in plot_reduced_liquid_state(state_bundle, folder))
    return paths


def plot_response(runs,folder,kind):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    if kind=="current":
        specs=[("a_Current_Density_Response_Dry_RH.png","dry","relative_humidity","Dry RH [–]",False,True),
               ("b_Current_Density_Response_Eq16.png","wet","eq16_nucleation_site_mask","Eq.16 accepted site [0/1]",False,False),
               ("c_Current_Density_Response_Phase_Change.png","final","eq17_liquid_phase_change_rate_mol_per_s","Corrected Eq.17 rate [mol/s]",True,False)]
    else:
        specs=[("a_In_Plane_Conductivity_Temperature.png","dry","temperature_k","Predictor temperature [K]",False,False),
               ("b_In_Plane_Conductivity_RH.png","dry","relative_humidity","Dry RH [–]",False,True),
               ("c_In_Plane_Conductivity_Phase_Change.png","final","eq17_liquid_phase_change_rate_mol_per_s","Corrected Eq.17 rate [mol/s]",True,False)]
    paths=[]
    for filename,state,key,label,signed,rh in specs:
        values=np.concatenate([r["fields"][state][key].astype(float) for r in runs])
        norm,cmap=_norm(values,signed=signed,rh=rh)
        if key=="eq16_nucleation_site_mask":
            norm,cmap=BoundaryNorm([-.5,.5,1.5],2),ListedColormap(["#d5d5d5","#d7191c"])
        fig,axes=plt.subplots(len(runs),1,figsize=(10,9.5),layout="constrained")
        for ax,run in zip(axes,runs):
            fields=run["fields"]
            mask=fields[state]["eq17_interface_mask"] if signed else None
            artist=_draw(ax,fields,fields[state][key].astype(float),"b",norm,cmap,mask=mask,
                         contour=fields["dry"]["relative_humidity"] if rh else None)
            parameter=f"j = {run['parameter']:g} A/m²" if kind=="current" else f"k_in_plane = {run['parameter']:g} W/(m K)"
            ax.set_title(parameter,fontsize=10,pad=24)
        fig.suptitle(label+" | discrete cell views; same scale across cases",fontsize=12)
        _colorbar(fig,artist,ax=list(axes),shrink=.8,pad=.02,label=label)
        path=folder/filename;_save_figure(fig,path);paths.append(str(path))
    return paths


def replot_saved_results(output_dir):
    """Regenerate the complete 2D plot set from CSVs; no physics/solver calls."""
    import csv
    import json
    output=Path(output_dir).resolve()
    summary=json.loads((output/"physical_response_summary_2d.json").read_text(encoding="utf-8"))

    def load_fields(folder):
        config=json.loads((folder/"config_snapshot.json").read_text(encoding="utf-8"))
        with (folder/"pores.csv").open(encoding="utf-8",newline="") as stream:
            pores=list(csv.DictReader(stream))
        with (folder/"throats.csv").open(encoding="utf-8",newline="") as stream:
            throats=list(csv.DictReader(stream))
        def p(name):return np.array([float(row[name]) for row in pores])
        def t(name):return np.array([float(row[name]) for row in throats])
        def mask(name):return np.array([row[name].lower() in {"true","1"} for row in pores])
        y,z=p("lateral_y_m"),p("z_m")
        coords=np.column_stack([np.full(len(y),summary["geometry"]["dx_m"]/2),y,z])
        conns=np.column_stack([t("pore_i"),t("pore_j")]).astype(int)
        network={"pore.coords":coords,"throat.conns":conns,"pore.rib":np.array([r["region"]=="rib" for r in pores])}
        meta={"geometry":config["geometry"],"resolved_geometry":summary["geometry"],
              "Ny":len(np.unique(y)),"Nz":len(np.unique(z)),
              "Iy":np.searchsorted(np.unique(y),y),"Iz":np.searchsorted(np.unique(z),z)}
        dry={"temperature_k":p("T_predictor_k"),"h2o_mole_fraction":p("x_H2O_dry"),"relative_humidity":p("RH_dry")}
        wet={"relative_humidity":p("RH_post_nucleation"),"eq16_nucleation_site_mask":mask("eq16_nucleation"),
             "eq17_interface_mask":mask("eq17_interface"),"eq17_liquid_phase_change_rate_mol_per_s":p("eq17_rate_predictor_mol_per_s")}
        final={"temperature_k":p("T_corrected_k"),"relative_humidity":p("RH_corrected"),
               "eq17_interface_mask":mask("eq17_interface"),"eq17_liquid_phase_change_rate_mol_per_s":p("eq17_rate_corrected_mol_per_s")}
        return {"network":network,"meta":meta,"dry":dry,"wet":wet,"final":final,
                "delta_T":p("delta_T_latent_k"),"heat_rate":t("heat_rate_i_to_j_w"),
                "vapor_rate":t("vapor_rate_i_to_j_mol_per_s"),"midpoint":coords[conns].mean(axis=1)}

    reference=load_fields(output/"reference")
    paths=plot_reference(None,reference,output/"reference")
    checks={row["check"]:row for row in summary["checks"]}
    j0=summary["boundary_conditions"]["current_density_a_per_m2"]
    config=json.loads((output/"reference"/"config_snapshot.json").read_text(encoding="utf-8"))
    k0=config["thermal"]["effective_thermal_conductivity_in_plane_w_per_m_k"]
    for kind,check,folder,parameter,base,prefix in (
        ("current","current_density_response","current_density_response","current_density_a_per_m2",j0,"j"),
        ("conductivity","in_plane_conductivity_response","in_plane_conductivity_response","in_plane_k_w_per_m_k",k0,"k")):
        runs=[]
        for metric in checks[check]["quantitative_metric"]:
            value=metric[parameter]
            fields=reference if value==base else load_fields(output/folder/f"{prefix}_{value:g}")
            runs.append({"parameter":value,"fields":fields})
        paths.extend(plot_response(runs,output/folder,kind))
    (output/"plot_color_style_2d.json").write_text(json.dumps({
        "color_style_source":"openpnm_project.plotting.main_figures (shared with 3D physics plots)",
        "sequential":SEQUENTIAL_BLUE_RED.name,"signed":DIVERGING_BLUE_WHITE_RED.name,
        "RH":"blue to red up to RH=1; magenta for RH>1",
        "numerical_limits":"2D-data ranges; a/b identical, shared predictor/corrected and response-panel scales",
        "data_source":"existing pore and throat CSVs; no solver calls", "plots":paths},indent=2),encoding="utf-8")
    return paths
