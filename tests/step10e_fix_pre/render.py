"""Plot saved diagnostic evidence. No transport routines are called here."""
import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageOps

from step12c_baseline import ROOT,read,sha
from openpnm_project.diagnostics.reduced_step10e import write_json
from replay import OUT,DEST

NAMES=("21pre-a_Natural_3D_Recession_Blocker.png","21pre-b_Mouth_Exposure_Closures.png",
       "21pre-c_Controlled_Dry_2D_Residual.png","21pre-d_Verification_Matrix.png")
INK="#14334b"
GREEN="#397355"
ORANGE="#bc592d"
BLUE="#1b718e"


def save(fig,index):
    file=OUT/NAMES[index]
    fig.savefig(file,dpi=240)
    plt.close(fig)
    return file


def route(ax,data):
    r=data["hit"]
    row=r["gas_entry"]
    points={p["id"]:np.asarray(p["coord_m"])*1e6 for p in data["local_network"]["pores"]}
    path=row["gas_path_pores"]
    for k,j in zip(path,path[1:]):
        ax.plot(*np.stack([points[k],points[j]])[:,1:].T,color=GREEN,linewidth=1.6)
    for edge in data["local_network"]["edges"]:
        if edge["throat"]==r["throat"]:
            ax.plot(*np.stack([points[k] for k in edge["pores"]])[:,1:].T,color=ORANGE,linewidth=3.0)
    for i,tag,color in ((r["source"],"source",BLUE),(r["target"],"target",ORANGE),(row["gas_pore"],"entry side",GREEN)):
        _,y,z=points[i]
        ax.scatter(y,z,color=color,s=42,zorder=3)
        ax.annotate(f"{i} · {tag}",(y,z),xytext=(7,5),textcoords="offset points",fontsize=7)
    ax.set(xlabel="Across channel/rib y [µm]",ylabel="Through-plane z [µm]",title="Archived gas path and liquid throat · YZ projection")
    ax.margins(.13)


def graph(data):
    h=data["hit"]
    s=h["throat_scale"]
    q=data["step11_negative_frontier"]["owners"][0]
    fig,ax=plt.subplots(1,2,figsize=(11,4.0),layout="constrained")
    route(ax[0],data)
    qty=np.array([h["source_volume_before_m3"],h["source_volume_after_trial_m3"],s["volume_m3"]])*1e15
    vals=ax[1].bar([0,1,2],qty,color=[BLUE,ORANGE,GREEN],width=.6)
    ax[1].bar_label(vals,fmt="%.6f",padding=3,fontsize=8)
    ax[1].set_xticks([0,1,2],["Pore 7097\nsaved","Pore 7097\nrejected trial","Throat 6210\nunchanged"])
    ax[1].set(ylabel="Physical liquid [pL]",ylim=(0,.59),
              title=f"Entry throat 6209 · 6210 contact flags {h['endpoint_contacts']}")
    rates="  |  ".join(f"{r['pore']}: {r['mol_per_s']*1e12:+.3f}" for r in q["local_eq17_rates"])
    ax[1].text(.5,.96,f"Local Eq. (17) rates [{rates}] pmol/s\nOwner 7097 net {q['rate']['net_mol_per_s']*1e12:+.3f} pmol/s",
               transform=ax[1].transAxes,ha="center",va="top",fontsize=8,color=INK)
    fig.suptitle("Figure 21pre-a · Natural 3D event 74 · proposed withdrawal was rejected",color=INK)
    return save(fig,0)


def geometry(matrix,data):
    controls=next(r for r in matrix["T3"] if r["angle_deg"]==35 and r["aperture_to_radius"]==.2)
    g=controls["computed"]
    phi=np.deg2rad(35)
    n=np.array([np.cos(phi),np.sin(phi)])
    tangent=np.array([-n[1],n[0]])
    fig,ax=plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    a=ax[0]
    a.add_patch(plt.Circle((0,0),1.,facecolor="#e8f4fa",edgecolor=INK,lw=1.5))
    a.plot([.6,.6],[-.2,.2],color=ORANGE,lw=5)
    a.annotate("Mouth aperture",(.6,.2),xytext=(-.15,.88),arrowprops={"arrowstyle":"->"},fontsize=8)
    for u,label,c in zip(g["projected_bounds_m"][::-1],("First exposure","Complete exposure"),(ORANGE,GREEN)):
        center=u*n
        pts=np.stack([center-1.1*tangent,center+1.1*tangent])
        a.plot(*pts.T,"--",color=c,label=label)
    a.annotate("Gas entry side",xy=1.02*n,xytext=(1.03,1.0),ha="right",
               arrowprops={"arrowstyle":"->","color":BLUE},color=BLUE,fontsize=8)
    a.set(xlim=(-1.12,1.16),ylim=(-1.10,1.17),aspect="equal",xlabel="Local x/R",ylabel="Local y/R",
          title="Controlled oblique front · 35°")
    a.legend(loc="lower left",fontsize=8)
    c=ax[1]
    near=matrix["T1"]["near"]["withdrawal_fraction"][0]*100
    far=matrix["T1"]["far"]["withdrawal_fraction"][0]*100
    actual=next(row for row in data["C2"] if row["variant"]=="circle_on_sphere")
    rows=[["C0","Full-source rule rejected both actual trials."],
          ["C1","Retention conserves inventory.\nNative Level A rejects a partial sole source."],
          ["C2",f"Near / far ideal mouth exposure at {near:.1f} / {far:.1f}% withdrawal.\n"
           f"3D surrogate stays wet until {actual['geometry']['withdrawal_fraction'][0]*100:.2f}%.\n"
           "Gas exposure alone does not determine hydraulic disconnection."]]
    table=c.table(cellText=rows,colLabels=["Closure","Observed diagnostic behavior"],cellLoc="left",
                  colWidths=[.15,.84],bbox=[0,.18,1.,.72])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r,j),cell in table.get_celld().items():
        cell.set_edgecolor("#bac8d0")
        cell.set_facecolor("#e6f0f3" if r==0 else "white")
    c.axis("off")
    c.set_title("Contact retention and directional exposure")
    fig.suptitle("Figure 21pre-b · Exposure thresholds for an ideal sphere and mouth",color=INK)
    return save(fig,1)


def dry(data,merge):
    r=data["hit"]
    scale=r["throat_scale"]
    fig,ax=plt.subplots(1,2,figsize=(11,4.1),layout="constrained")
    route(ax[0],data)
    ax[0].set_title("Controlled RH = 0 · pore 261 and attached throat 811")
    values=[scale["fraction_of_capacity"],scale["activity_threshold_m3"]/scale["capacity_m3"],
            scale["capacity_ulp_m3"]/scale["capacity_m3"]]
    colors=[ORANGE,BLUE,GREEN]
    for i,(v,c) in enumerate(zip(values,colors)):
        ax[1].scatter(v,i,s=72,color=c,zorder=3)
        ax[1].annotate(f"{v:.3g}",(v,i),xytext=(7,-4),textcoords="offset points",fontsize=8)
    ax[1].set_xscale("log")
    ax[1].set(xlim=(1e-17,2e-11),ylim=(-.45,2.52),
              xlabel="Volume divided by throat capacity",title=f"Stored residual ≈ {scale['volume_in_capacity_ulps']:.1f} capacity ULPs")
    ax[1].set_yticks([0,1,2],["Retained 811 liquid","Activity threshold","One capacity ULP"])
    ax[1].grid(axis="x",alpha=.22)
    title=f"Dry control rejected · unchanged 2D reference merged via 851 at {merge['elapsed_s']:.4f} s"
    fig.suptitle(f"Figure 21pre-c · {title}",color=INK)
    return save(fig,2)


def verification(rows,matrix,actuals,replay):
    fig,ax=plt.subplots(1,2,figsize=(12,6.8),width_ratios=(1.45,1.),layout="constrained")
    a,b=ax
    a.axis("off")
    table=a.table(cellText=[[r["test"],r["fixture"],r["diagnostic"]] for r in rows],
                  colLabels=["Test","Independent verification","Result"],cellLoc="left",
                  colWidths=[.13,.66,.17],bbox=[0,.04,1.,.93])
    table.auto_set_font_size(False)
    table.set_fontsize(8.7)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("#bac8d0")
        cell.set_facecolor("#e6f0f3" if r==0 else "#e2f1e7" if c==2 else "white")
    val=[]
    for name,key in (("T11 natural 3D","natural_3d"),("T12 dry 2D","controlled_dry_2d")):
        tier=actuals[key]["interval"]["signed_budget"]
        val.append((name,abs(tier["storage_residual_m3"])/tier["storage_bound_m3"]))
    for label,entry in (("T5 terminal split",matrix["T5"]["native_signed_storage"]),
                        ("T6 interrupted loop",matrix["T6"]["first"])):
        val.append((label,abs(entry["storage_residual_m3"])/entry["storage_bound_m3"]))
    vals=[r[1] for r in val]
    b.barh(np.arange(len(val)),vals,color=BLUE)
    b.scatter(vals,np.arange(len(val)),color=BLUE,s=15)
    for i,v in enumerate(vals):
        b.annotate("exact zero" if v==0 else f"{v:.2g}",(v,i),xytext=(7,-4),textcoords="offset points",fontsize=8)
    b.axvline(1,color=ORANGE,ls="--",label="Numerical bound")
    b.set_xscale("symlog",linthresh=1e-8)
    b.set_xticks([0,1e-6,1e-4,1e-2,1],["0","1e-6","1e-4","1e-2","1"])
    b.set(xlim=(-1e-9,1.7),xlabel="Absolute storage residual / acceptance bound",
          ylim=(-.6,len(val)-.4),title="Signed scratch or native event audit")
    b.set_yticks(np.arange(len(val)),[r[0] for r in val])
    b.legend(fontsize=8,loc="lower right")
    q=max(x["rate_max_abs_difference_mol_s"] for x in replay["compared_immutable_attempts"].values())
    b.text(.01,-.14,f"Independent replay max rate difference: {q:.3g} mol/s\n"
           f"T9 mapped native rate difference: {matrix['T9']['max_abs_rate_difference_mol_s']:.3g} mol/s\n"
           "PASS refers to diagnostic execution. C2 remains unqualified for production.",
           transform=b.transAxes,va="top",fontsize=8)
    fig.suptitle("Figure 21pre-d · Verification matrix and numerical bounds",color=INK)
    return save(fig,3)


def notebook(paths):
    note=ROOT/"docs/STEP10E_FIX_PRE_NOTEBOOK_EVIDENCE.ipynb"
    intro=["# Step 10e-fix-pre — Contact closure diagnostics\n",
           "Evidence views read saved figures and tables. No solver or reference event runs."]
    cells=[{"cell_type":"markdown","id":"about","metadata":{},"source":intro}]
    shown={}
    for i,file in enumerate(paths):
        with Image.open(file) as im:
            assert im.format=="PNG"
            dest=DEST/f"figure_{i+1}_preview.png"
            ImageOps.contain(im,(1120,680)).save(dest)
        shown[file.relative_to(ROOT).as_posix()]=sha(file)
        text=base64.b64encode(dest.read_bytes()).decode()
        cells.append({"cell_type":"code","id":f"saved-figure-{i}","metadata":{},"execution_count":None,
           "source":["from pathlib import Path\n","from IPython.display import display, Image\n",
               "root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'openpnm_project').is_dir())\n",
               f"display(Image(filename=str(root / {file.relative_to(ROOT).as_posix()!r}), width=920))\n"],
           "outputs":[{"output_type":"display_data","data":{"image/png":text},"metadata":{}}]})
    note.write_text(json.dumps({"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python",
                                "name":"python3"}},"nbformat":4,"nbformat_minor":5},indent=1)+"\n",encoding="utf-8")
    shown[note.relative_to(ROOT).as_posix()]=sha(note)
    write_json(DEST/"figures.json",shown)


if __name__=="__main__":
    matrix=read(OUT/"T1_T9_controls.json")
    cases={key:read(OUT/f"{key}.json") for key in ("natural_3d","controlled_dry_2d")}
    paths=[graph(cases["natural_3d"]),geometry(matrix,cases["natural_3d"]),
           dry(cases["controlled_dry_2d"],read(OUT/"natural_2d_merge.json")),
           verification(read(OUT/"test_matrix.json"),matrix,cases,read(OUT/"T10_reproducibility.json"))]
    notebook(paths)
    print("Rendered and verified four diagnostic figures")

