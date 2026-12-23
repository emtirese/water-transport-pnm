"""G1 geometry figures: blue existing GDL, red added *geometric* cavities."""
from pathlib import Path
from uuid import uuid4

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np

BLUE="#174f90"
RED="#cf2525"
ORANGE="#c88426"


def _save(fig,path):
    temporary=path.with_name(".g1_"+uuid4().hex+".png")
    try:
        fig.savefig(temporary,dpi=300,bbox_inches="tight",facecolor="white")
        temporary.replace(path)
    finally:
        plt.close(fig)
        if temporary.is_file():
            temporary.unlink()


def plot_microgroove_geometry_and_boundary_locations(bundle,output_dir):
    """Reference-style sections, with BC *locations* explicitly future-only.

    Render actual GDL diameters from the unchanged GDL-only snapshot, not the
    undefined equivalent diameters of the added rectangular cavity volumes.
    """
    from .shared_field_style import _add_physical_pore_circles, _modeled_pore_diameters_um

    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    data=bundle["microgrooves"]
    geometry=bundle["meta"]["geometry"]
    resolved=bundle["meta"]["resolved_geometry"]
    gdl=bundle["gdl_bundle"]["network"]
    xyz=gdl["pore.coords"]*1e6
    diameter=_modeled_pore_diameters_um(gdl)
    lx,ly,top=[resolved[k]*1e6 for k in ("lx_m","ly_m","lz_m")]
    y0=geometry["channel_left_width_m"]*1e6
    y1=y0+geometry["rib_width_m"]*1e6
    height=data["settings"]["groove_depth_m"]*1e6
    envelope=max(geometry["rib_height_m"]*1e6,geometry["channel_height_m"]*1e6,height+20)
    roof=top+height
    upper=top+envelope
    fig,(yz,xz)=plt.subplots(1,2,figsize=(15,6.6),
        gridspec_kw={"width_ratios":[ly,lx],"wspace":.15})
    fig.subplots_adjust(left=.055,right=.985,bottom=.24,top=.82)
    colors={"gdl":"#c0dfb9","channel":"#9bcdf2","bpp":"#e8ac7e","pore":"#3e443e"}
    for ax,length in ((yz,ly),(xz,lx)):
        ax.add_patch(Rectangle((0,0),length,top,facecolor=colors["gdl"],edgecolor="black",lw=1))
        ax.set(xlim=(0,length),ylim=(-85,upper+22),ylabel="z / µm (through-plane)")
        ax.set_aspect("equal",adjustable="box")
        ax.set_yticks([0,100,200,top,roof])
        ax.tick_params(labelsize=8)
        ax.annotate("External source location*\n"+r"$\dot n''_{\mathrm{H_2O}}=j/(2F),\quad q''=j\eta$",
            xy=(length/2,0),xytext=(length/2,-63),ha="center",va="center",fontsize=8,
            arrowprops={"arrowstyle":"->","color":"black"})
    # y-z section at the centre of groove 1; groove 2 has the same cavity section.
    for a,b in ((0,y0),(y1,ly)):
        yz.add_patch(Rectangle((a,top),b-a,envelope,facecolor=colors["channel"],edgecolor="black",lw=1))
        yz.text((a+b)/2,top+envelope*.53,"1/2 main channel\nVapor Dirichlet location*",
                ha="center",va="center",fontsize=8)
    yz.add_patch(Rectangle((y0,top),y1-y0,envelope,facecolor=colors["bpp"],edgecolor="black",lw=1))
    yz.add_patch(Rectangle((y0,top),y1-y0,height,facecolor="white",edgecolor=RED,lw=1.4))
    yz.text((y0+y1)/2,top+height*.82,f"Groove gas cavity: {height:g} µm deep",ha="center",fontsize=8)
    yz.text((y0+y1)/2,(roof+upper)/2,"BPP roof: future "+r"$T_{\rm rib}$"+"*",ha="center",va="center",fontsize=7)
    x_section=data["grooves"][0]["x_center_m"]*1e6
    nearest_x=np.unique(xyz[:,0])[np.argmin(abs(np.unique(xyz[:,0])-x_section))]
    mask=np.isclose(xyz[:,0],nearest_x,rtol=0,atol=1e-8)
    _add_physical_pore_circles(yz,xyz,diameter,mask,facecolor=colors["pore"],edgecolor="white",alpha=.95)
    segment_coords=np.array([s["coords_m"] for s in data["segments"] if s["groove_id"]==0])*1e6
    yz.plot(segment_coords[:,1],segment_coords[:,2],"o-",color=RED,ms=3,lw=1,zorder=5)
    yz.set_xticks([0,y0,y1,ly]);yz.set_xlabel("y / µm (1/2 channel | rib | 1/2 channel)",fontsize=9)
    yz.set_title(f"A | y–z through groove 1, x = {x_section:g} µm\nGroove 2 has the same cross-section",fontsize=10,pad=12)
    # x-z section beneath the rib, necessary to distinguish two finite-width
    # cavities from a fictitious continuous gap along the main channels.
    xz.add_patch(Rectangle((0,top),lx,envelope,facecolor=colors["bpp"],edgecolor="black",lw=1))
    for g in data["grooves"]:
        a,b=g["x_start_m"]*1e6,g["x_end_m"]*1e6
        xz.add_patch(Rectangle((a,top),b-a,height,facecolor="white",edgecolor=RED,lw=1.4))
        xz.text((a+b)/2,top+height*.5,f"G{g['groove_id']+1}",ha="center",va="center",fontsize=7,color=RED)
    xz.text(lx/2,(roof+upper)/2,"BPP",ha="center",va="center",fontsize=7)
    y_section=(y0+y1)/2
    nearest_y=np.unique(xyz[:,1])[np.argmin(abs(np.unique(xyz[:,1])-y_section))]
    xz_coords=xyz.copy();xz_coords[:,1]=xyz[:,0]
    mask=np.isclose(xyz[:,1],nearest_y,rtol=0,atol=1e-8)
    _add_physical_pore_circles(xz,xz_coords,diameter,mask,facecolor=colors["pore"],edgecolor="white",alpha=.95)
    edges=np.cumsum([0]+data["axial_layout_m"])*1e6
    xz.set_xticks(edges,labels=[f"{v:g}" for v in edges],rotation=60)
    xz.set_xlabel("x / µm (along main channels)",fontsize=9)
    xz.set_title(f"B | x–z at rib midline\ny = {y_section:g} µm",fontsize=10,pad=12)
    xz.set_ylabel("");xz.tick_params(labelleft=False)
    fig.suptitle("BPP Microgroove Model Geometry and Boundary-Condition Locations\n"
                 "G1 geometry only — no boundary conditions applied",fontsize=14,y=.97)
    fig.text(.5,.145,"* Future coupling locations only: channel vapor composition; BPP roof/sidewalls at rib temperature; bottom water/heat input.",ha="center",fontsize=9)
    fig.text(.5,.105,"GDL thickness and pore sizes are unchanged. Pores shown from the nearest existing GDL layer; red markers are geometric groove CVs, not liquid.",ha="center",fontsize=8)
    fig.text(.5,.065,f"Two transverse grooves: {data['settings']['groove_width_m']*1e6:g} × {height:g} × {y1-y0:g} µm; "
                         "no vapor, thermal, capillary or liquid calculation in G1. Orange region is a schematic BPP envelope, not a solid network.",ha="center",fontsize=8)
    path=folder/"01_Model_Geometry_and_Boundary_Conditions.png"
    _save(fig,path)
    return path


def _draw_geometry_3d(ax,bundle):
    """One shared camera, GDL rendering and physical frame for both geometries."""
    data=bundle.get("microgrooves",{})
    grooved=data.get("enabled",False)
    gdl=bundle["gdl_bundle"]["network"] if grooved else bundle["network"]
    pn=bundle["network"]
    geometry=bundle["meta"]["geometry"]
    resolved=bundle["meta"]["resolved_geometry"]
    lx,ly,top=[resolved[k]*1e6 for k in ("lx_m","ly_m","lz_m")]
    height=(data["settings"] if grooved else bundle["g1_settings"])["groove_depth_m"]*1e6
    y0=geometry["channel_left_width_m"]*1e6;y1=y0+geometry["rib_width_m"]*1e6
    xyz=gdl["pore.coords"]*1e6
    ax.add_collection3d(Line3DCollection(xyz[gdl["throat.conns"]],colors=BLUE,linewidths=.4,alpha=.13))
    diam=np.asarray(gdl["pore.diameter"],dtype=float)
    if diam.shape != (gdl.Np,) or not np.all(np.isfinite(diam)) or np.any(diam <= 0):
        raise ValueError("GDL pore diameters must be positive and finite")
    # 3D markers use display units; only their relative diameters are physical.
    ax.scatter(*xyz.T,s=8*(diam/np.median(diam))**2,c="#3e443e",alpha=.65,depthshade=False)
    if grooved:
        xyz_all=pn["pore.coords"]*1e6
        conns=pn["throat.conns"]
        for label,color,width in (("groove_axial",RED,2.3),("groove_channel_mouth",RED,2.3),("gdl_groove_interface",ORANGE,.75)):
            ax.add_collection3d(Line3DCollection(xyz_all[conns[pn["throat."+label]]],colors=color,linewidths=width,alpha=.85))
        ax.scatter(*xyz_all[pn["pore.microgroove"]].T,s=20,c=RED,depthshade=False)
        ax.scatter(*xyz_all[pn["pore.channel_mouth"]].T,s=45,marker="s",c=RED,depthshade=False)
        for g in data["grooves"]:
            xa,xb=g["x_start_m"]*1e6,g["x_end_m"]*1e6
            corners=np.array([[xa,y0,top],[xb,y0,top],[xb,y1,top],[xa,y1,top],
                              [xa,y0,top+height],[xb,y0,top+height],[xb,y1,top+height],[xa,y1,top+height]])
            edges=[(i,(i+1)%4) for i in range(4)]+[(i+4,(i+1)%4+4) for i in range(4)]+[(i,i+4) for i in range(4)]
            ax.add_collection3d(Line3DCollection(corners[np.array(edges)],colors=RED,linewidths=.65,alpha=.5))
    for ya,yb in ((0,y0),(y1,ly)):
        verts=[[0,ya,top],[lx,ya,top],[lx,yb,top],[0,yb,top]]
        ax.add_collection3d(Poly3DCollection([verts],facecolor="#79bce5",edgecolor="#3581b5",alpha=.14))
        ax.text(lx/2,(ya+yb)/2,top+height+15,"1/2 main gas channel",ha="center",fontsize=9,color=BLUE)
    ax.set(xlabel="x [µm]",ylabel="y [µm]",zlabel="z [µm]",
           xlim=(0,lx),ylim=(0,ly),zlim=(0,top+height+40))
    ax.xaxis.labelpad=10;ax.yaxis.labelpad=10;ax.zaxis.labelpad=8
    ax.set_yticks([0,y0,y1,ly]);ax.set_xticks([0,lx/2,lx]);ax.set_zticks([0,top/2,top,top+height])
    ax.set_box_aspect((lx,ly,top+height+40))
    ax.view_init(elev=27,azim=-38)
    return ax


def plot_flat_rib_geometry(bundle,output_dir):
    """Local flat reference only; no imaginary zero-volume groove nodes."""
    from ..geometry.gdl_groove_interface import structured_top_control_areas
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(13,8));ax=fig.add_subplot(projection="3d")
    _draw_geometry_3d(ax,bundle)
    ax.set_title("G1.1 | Flat-rib reference: unchanged local 3D GDL\nNo additional groove pores or interface connections",pad=12,fontsize=11)
    fig.subplots_adjust(top=.9,bottom=.24,left=.02,right=.96)
    fig.legend(handles=[Line2D([],[],color=BLUE,marker="o",markersize=4,label="Existing GDL pores / throats")],
               loc="lower center",bbox_to_anchor=(.5,.09),frameon=False,fontsize=9)
    fig.text(.5,.045,"Same local GDL realization used by the paired grooved case. Geometry only; no BC or transport solve.",ha="center",fontsize=9)
    path=folder/"00a_flat_rib_3d.png";_save(fig,path)
    paths=[str(path)]
    geometry=bundle["meta"]["geometry"];resolved=bundle["meta"]["resolved_geometry"]
    lx,ly=resolved["lx_m"]*1e6,resolved["ly_m"]*1e6
    y0=geometry["channel_left_width_m"]*1e6;y1=y0+geometry["rib_width_m"]*1e6
    fig,ax=plt.subplots(figsize=(7,11))
    for a,b,color,label in ((0,y0,"#d8edf9","1/2 main gas channel"),
                           (y0,y1,"#ededed","Flat BPP rib"),(y1,ly,"#d8edf9","1/2 main gas channel")):
        ax.add_patch(Rectangle((0,a),lx,b-a,facecolor=color,edgecolor="#555555"))
        ax.text(lx/2,(a+b)/2,f"{label}\n{b-a:g} µm",ha="center",va="center",fontsize=10)
    _,boxes=structured_top_control_areas(bundle)
    for a,b,c,d in boxes*1e6:
        ax.add_patch(Rectangle((a,c),b-a,d-c,fill=False,edgecolor="#999999",linewidth=.35))
    ax.set(xlim=(-15,lx+15),ylim=(-15,ly+15),xlabel="x: along main channels [µm]",ylabel="y: across channels / rib [µm]")
    ax.set_xticks([0,lx/2,lx]);ax.set_yticks([0,y0,y1,ly]);ax.set_aspect("equal")
    ax.set_title(f"G1.1 | Flat-rib reference top view\n{lx:g} × {ly:g} µm projected domain",pad=14)
    fig.text(.5,.03,"Entire projected rib footprint is flat contact; groove area and added groove volume are zero.\nGray grid: existing GDL surface control areas. Geometry only; no BCs applied.",ha="center",fontsize=8)
    path=folder/"00b_flat_rib_top_view.png";_save(fig,path);paths.append(str(path))
    return paths


def plot_paired_microgroove_geometry(pair,output_dir):
    """Identical base geometry, markers, camera and limits in the two panels."""
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(figsize=(18,8))
    for i,key in enumerate(("flat","grooved"),1):
        ax=fig.add_subplot(1,2,i,projection="3d")
        _draw_geometry_3d(ax,pair[key])
        ax.tick_params(labelsize=8)
        ax.xaxis.labelpad=2;ax.yaxis.labelpad=2;ax.zaxis.labelpad=4
        # Matplotlib's tight 3D bounding box can omit the outer z-axis label.
        # Keep an identical, explicit label inside each panel instead.
        ax.set_zlabel("")
        ax.text2D(.98,.84,"z [µm]",transform=ax.transAxes,ha="right",va="center",fontsize=9)
        ax.set_title("A | Flat-rib reference" if key=="flat" else "B | Same GDL + two transverse BPP grooves",fontsize=11,pad=12)
    fig.subplots_adjust(left=.07,right=.96,top=.88,bottom=.2,wspace=.12)
    fig.suptitle("G1.1 | Paired local geometry — one common GDL realization",fontsize=15,y=.97)
    fig.legend(handles=[Line2D([],[],color=BLUE,marker="o",markersize=4,label="Identical original GDL"),
                        Line2D([],[],color=RED,marker="o",markersize=4,label="Added geometric groove network"),
                        Line2D([],[],color=ORANGE,label="Geometric GDL–groove overlaps")],
               loc="lower center",bbox_to_anchor=(.5,.085),ncol=3,frameon=False,fontsize=9)
    fig.text(.5,.045,"Identical camera. GDL marker areas scale with pore diameter squared; 3D markers are not true-scale spheres.",ha="center",fontsize=9)
    path=folder/"00c_flat_vs_grooved_3d.png";_save(fig,path)
    return path


def plot_microgroove_geometry(bundle,output_dir):
    """Render stored coordinates/control areas only; never compute physics."""
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    pn=bundle["network"];data=bundle["microgrooves"]
    geometry=bundle["meta"]["geometry"]
    xyz=pn["pore.coords"]*1e6
    conns=pn["throat.conns"]
    lx=bundle["meta"]["resolved_geometry"]["lx_m"]*1e6
    ly=bundle["meta"]["resolved_geometry"]["ly_m"]*1e6
    top=geometry["gdl_thickness_m"]*1e6
    y0=geometry["channel_left_width_m"]*1e6
    y1=y0+geometry["rib_width_m"]*1e6
    height=data["settings"]["groove_depth_m"]*1e6
    paths=[]

    fig=plt.figure(figsize=(13,8))
    ax=fig.add_subplot(projection="3d")
    _draw_geometry_3d(ax,bundle)
    ax.set_title("G1 | Existing blue 3D GDL + red transverse BPP cavity network\n"
                 "Two grooves above unchanged GDL; both main channels at the same level",pad=12,fontsize=11)
    fig.subplots_adjust(top=.9,bottom=.24,left=.02,right=.96)
    fig.legend(handles=[Line2D([],[],color=BLUE,marker="o",markersize=4,label="Existing GDL pores / throats"),
                       Line2D([],[],color=RED,marker="o",markersize=5,label="Effective groove control volumes / axial connections"),
                       Line2D([],[],color=ORANGE,label="Geometric GDL–groove overlaps"),
                       Line2D([],[],color=RED,marker="s",linestyle="none",label="Zero-storage channel mouths (no BC)")],
              loc="lower center",bbox_to_anchor=(.5,.085),fontsize=8,frameon=False,ncol=2)
    fig.text(.5,.05,"x: along main channels | y: across channels / rib | z: through-plane",ha="center",fontsize=8)
    fig.text(.5,.025,"Red nodes are geometric control volumes, NOT liquid droplets. No transport, filling or thermal calculation in G1.",ha="center",fontsize=8)
    path=folder/"01a_gdl_bpp_microgroove_3d.png";_save(fig,path);paths.append(str(path))

    fig,ax=plt.subplots(figsize=(7,11))
    for ya,yb in ((0,y0),(y1,ly)):
        ax.add_patch(Rectangle((0,ya),lx,yb-ya,facecolor="#d8edf9",edgecolor=BLUE))
        ax.text(lx/2,(ya+yb)/2,"1/2 main gas channel\n360 µm",ha="center",va="center",color=BLUE,fontsize=10)
        ax.annotate("",xy=(lx-20,(ya+yb)/2-70),xytext=(20,(ya+yb)/2-70),arrowprops={"arrowstyle":"->","color":BLUE})
    ax.add_patch(Rectangle((0,y0),lx,y1-y0,facecolor="#ededed",edgecolor="#555555"))
    mapping=data["mapping"]
    for box in mapping["control_bounds_xy_m"]*1e6:
        ax.add_patch(Rectangle((box[0],box[2]),box[1]-box[0],box[3]-box[2],fill=False,edgecolor="#999999",linewidth=.35))
    for r in mapping["connections"]:
        xa,xb,ya,yb=np.array(r["overlap_bounds_xy_m"])*1e6
        ax.add_patch(Rectangle((xa,ya),xb-xa,yb-ya,facecolor=ORANGE,alpha=.16,edgecolor="none"))
    for g in data["grooves"]:
        xa,xb=g["x_start_m"]*1e6,g["x_end_m"]*1e6
        ax.add_patch(Rectangle((xa,y0),xb-xa,y1-y0,facecolor=RED,alpha=.18,edgecolor=RED,linewidth=2))
        ax.text((xa+xb)/2,(y0+y1)/2,f"Groove {g['groove_id']+1}",rotation=90,ha="center",va="center",color=RED,fontsize=10)
    ax.text(lx/2,(y0+y1)/2,"Flat\nrib",ha="center",va="center",fontsize=9)
    ticks=np.cumsum([0]+data["axial_layout_m"]).astype(float)*1e6
    for i,(a,b) in enumerate(zip(ticks[:-1],ticks[1:])):
        ax.plot([a,b],[-35,-35],color=RED if i in (1,3) else "#555555",lw=3)
        ax.text((a+b)/2,-58,f"{b-a:g}{'G' if i in (1,3) else 'R'}",ha="center",fontsize=8)
    ax.set(xlim=(-15,lx+15),ylim=(-90,ly+15),xlabel="x: along main channels [µm]",ylabel="y: across channels / rib [µm]")
    ax.set_xticks(ticks,labels=[f"{t:g}" for t in ticks],rotation=45,ha="right",fontsize=9);ax.set_yticks([0,y0,y1,ly])
    width=data["settings"]["groove_width_m"]*1e6
    ax.set_aspect("equal");ax.set_title(f"G1 | Exact top-view groove footprints\n{width:g} × {height:g} µm cavities across the {y1-y0:g} µm rib",pad=14)
    layout=" + ".join(f"{v*1e6:g}{'G' if i in (1,3) else 'R'}" for i,v in enumerate(data["axial_layout_m"]))
    fig.text(.5,.025,"Gray grid: existing GDL surface control areas. Orange: projected overlaps, not open-pore areas.\n"
                        f"x: {layout} = {lx:g} µm; y: {y0:g}C + {y1-y0:g}R + {ly-y1:g}C = {ly:g} µm.",ha="center",fontsize=8)
    path=folder/"01b_groove_layout_xy.png";_save(fig,path);paths.append(str(path))

    fig,ax=plt.subplots(figsize=(12,6))
    for g in data["grooves"]:
        group=[s for s in data["segments"] if s["groove_id"]==g["groove_id"]]
        for s in group:
            xa,xb,ya,yb=np.array(s["footprint_xy_m"])*1e6
            ax.add_patch(Rectangle((ya,xa),yb-ya,xb-xa,facecolor="#fbe7e7",edgecolor=RED,linewidth=.5))
        nodes=np.array([s["coords_m"] for s in group])*1e6
        ax.plot(nodes[:,1],nodes[:,0],"o-",c=RED,ms=4,lw=1.5)
        for m in (m for m in data["mouths"] if m["groove_id"]==g["groove_id"]):
            ax.scatter(m["coords_m"][1]*1e6,m["coords_m"][0]*1e6,c=RED,marker="s",s=45)
            end=nodes[0] if m["channel_region"]=="channel_left" else nodes[-1]
            ax.plot([m["coords_m"][1]*1e6,end[1]],[end[0],end[0]],c=RED,lw=1.5)
        ax.text(y1+20,g["x_center_m"]*1e6,f"{len(group)} effective\nsegments",va="center",fontsize=9)
    lines=[]
    for r in mapping["connections"]:
        ij=[r["gdl_pore_id"],r["groove_pore_id"]]
        lines.append(xyz[ij][:,[1,0]])
    ax.add_collection(LineCollection(lines,colors=ORANGE,linewidths=.6,alpha=.5))
    top_ids=mapping["surface_pore_ids"][mapping["area_groove_m2"]>0]
    diam=np.asarray(pn["pore.diameter"])[top_ids]*1e6
    circles=[Circle((xyz[i,1],xyz[i,0]),radius=d/2) for i,d in zip(top_ids,diam)]
    ax.add_collection(PatchCollection(circles,facecolor="#3e443e",edgecolor="white",linewidth=.25,
                                      label="Upper GDL pores (modeled diameters)"))
    ax.axvline(y0,color=BLUE,ls="--");ax.axvline(y1,color=BLUE,ls="--")
    segment=data["segments"][0]
    volume=sum(s["volume_m3"] for s in data["segments"])*1e12
    ax.set(xlim=(y0-45,y1+110),ylim=(25,lx-25),xlabel="y: groove axial direction across rib [µm]",ylabel="x: main-channel direction [µm]")
    ax.set_aspect("equal");ax.legend(loc="upper left",fontsize=8)
    ax.set_title("G1 | Effective rectangular segments (top projection)\n"
                 f"Δy = {segment['segment_length_m']*1e6:g} µm; Vᵢ = w h Δy = {segment['volume_m3']*1e12:g} nL; total = {volume:g} nL",pad=15)
    fig.text(.5,.035,"Rectangles: volume-carrying groove segments. Red squares: zero-storage channel mouths.\n"
                         "Orange: geometric coupling links to blue GDL pores. Added throat storage = 0 (no double counting).",ha="center",fontsize=9)
    path=folder/"01c_groove_network_volume.png";_save(fig,path);paths.append(str(path))
    paths.append(str(plot_microgroove_geometry_and_boundary_locations(bundle,folder)))
    return paths
