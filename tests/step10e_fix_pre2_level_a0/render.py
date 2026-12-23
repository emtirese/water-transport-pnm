"""Render the five A0 diagnostic views from saved JSON."""
import base64
import json
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image,ImageOps

from step12c_baseline import ROOT,read,sha
from openpnm_project.diagnostics.reduced_step10e import write_json
from entry import DEST,OUT

BLUE="#1e7493"
ORANGE="#b4512d"
GREEN="#397f54"
INK="#18354b"
NAMES=("22pre2-a_Paper_and_A0_Contract.png","22pre2-b_Endpoint_Rate_Sweeps.png",
       "22pre2-c_Controlled_A0_Cycle.png","22pre2-d_Actual_Archive_Refusals.png",
       "22pre2-e_Verification_Matrix.png")


def save(fig,index):
    path=OUT/NAMES[index]
    fig.savefig(path,dpi=240)
    plt.close(fig)
    return path


def schematic():
    fig,ax=plt.subplots(figsize=(11,4.7),layout="constrained")
    ax.axis("off")
    layout={"boxstyle":"round,pad=.55","ec":"#98afbf","fc":"#eaf3f7"}
    boxes=[(.10,.82,"Eq. (17)\nNative nodal exchange"),(.36,.82,"Eq. (18)\nSigned owner sums"),
           (.62,.82,"Capillary priority\nEligible stage"),(.88,.82,"Eq. (19)\nCommon event time")]
    for x,y,label in boxes:
        ax.text(x,y,label,ha="center",va="center",fontsize=11,bbox=layout)
    for x in (.23,.49,.75):
        ax.annotate("",xy=(x+.018,.82),xytext=(x-.018,.82),
                   arrowprops={"arrowstyle":"->","color":BLUE,"lw":1.7})
    line=[("Actual inventory","Credit only stored parcels"),
          ("Physical contact","Explicit mouth support"),
          ("Vapor topology","Admissible nodal projection"),
          ("Pending stage","Outstanding volume and direction")]
    for (x,_,_),(heading,small) in zip(boxes,line):
        ax.text(x,.48,heading+"\n"+small,ha="center",va="center",fontsize=10,color=INK,
                bbox={**layout,"fc":"#eef4eb"})
    ax.text(.5,.63,"A0-C tests completion-discrete persistence under an independent support witness",
            ha="center",color=BLUE,weight="bold")
    ax.text(.5,.19,"Refresh native vapor and ownership at each accepted boundary.\n"
            "Refuse an invalidated interface, missing mouth evidence or ambiguous attribution before positive time.",
            ha="center",fontsize=11,color=INK)
    fig.suptitle("22pre2-a · Paper event sequence and four separate A0-C state records",color=INK)
    return save(fig,0)


def sweeps(data):
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.5),layout="constrained")
    labels=["0","0+\n1 ULP","Near\nzero","25%","50%","Near\nfull","1−\n1 ULP","1"]
    for ax,key,title in zip(axes,data,("Natural 3D throat 6210 · prescribed samples","Controlled loop · directional release")):
        case=data[key]
        a=case["advance"]
        r=case["recede"][::-1]
        xs=np.arange(len(a))
        net=lambda rows:np.array([i["owner"]["net_mol_per_s"] for i in rows])*1e12
        ax.plot(xs,net(a),"-o",color=BLUE,label="Owner net, advancing samples")
        ax.plot(xs,net(r),"--x",color=INK,label="Owner net, receding samples")
        ax.plot(xs,[i["source_eq17"]*1e12 for i in a],":s",color=GREEN,label="Source Eq. (17)")
        ax.plot(xs,[i["target_eq17"]*1e12 for i in a],":^",color=ORANGE,label="Target Eq. (17)")
        ax.axhline(0,color="#7792a5",lw=.8)
        ax.axvspan(5.8,6.2,color=ORANGE,alpha=.1)
        ax.set_xticks(xs,labels)
        ax.set(title=title,xlabel="Throat fill fraction, categorical sampling",ylabel="Signed rate [pmol/s]")
        ax.legend(fontsize=7)
    fig.suptitle("22pre2-b · Native Level A rates at prescribed morphologies · no accepted intervals",color=INK)
    return save(fig,1)


def cycle(data):
    rows=data["events"]
    t=[r["state"]["elapsed_s"] for r in rows]
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    axs[0].plot([0.,*t],[1.,*[r["source_fill"] for r in rows]],"-o",color=BLUE)
    axs[0].set(xlabel="Scratch pseudo-time [s]",ylabel="Source pore fill fraction",
               ylim=(min(r["source_fill"] for r in rows)-.007,1.007),
               title="Witnessed contact retained")
    axs[1].plot(t,[r["owner_q_mol_s"]*1e12 for r in rows],"-o",color=ORANGE)
    axs[1].axhline(0,color="#7792a5",lw=.8)
    axs[1].set(xlabel="Scratch pseudo-time [s]",ylabel="Owner net rate [pmol/s]",title="Prescribed channel composition changed")
    axs[1].margins(y=.16)
    for x,r in zip(t,rows):
        axs[1].annotate(f"{r['prescribed_channel_xb']:.2f}",(x,r["owner_q_mol_s"]*1e12),xytext=(0,8),
                        textcoords="offset points",ha="center",fontsize=8)
    ratios=[abs(r["audit"]["storage_residual_m3"])/r["audit"]["storage_bound_m3"] for r in rows]
    axs[2].bar(np.arange(1,5),ratios,color=GREEN)
    axs[2].axhline(1,color=ORANGE,ls="--",label="Numerical bound")
    axs[2].set(xlabel="Scratch event index",ylabel="Absolute residual / bound",title="Signed storage audit",ylim=(0,1.12))
    axs[2].legend(fontsize=8,loc="center right")
    fig.suptitle("22pre2-c · Controlled retraction and rewetting · source depletion stopped",color=INK)
    return save(fig,2)


def actual(refs):
    fig,axs=plt.subplots(1,2,figsize=(12,4),layout="constrained")
    for ax,(name,r) in zip(axs,refs.items()):
        h=r["hit"]
        u,v,w=h["gas_entry"]["gas_pore"],h["source"],h["target"]
        for x,who,color in zip((.1,.5,.9),(u,v,w),(GREEN,BLUE,ORANGE)):
            ax.scatter(x,.62,s=360,color=color)
            ax.text(x,.73,str(who),ha="center",fontsize=11)
        ax.plot([.1,.5],[.62,.62],color=GREEN,linewidth=2,zorder=0)
        ax.plot([.5,.9],[.62,.62],color=ORANGE,linewidth=3,zorder=0)
        ax.text(.3,.54,f"Gas entry {h['gas_entry']['entry_throat']}",ha="center",fontsize=8)
        ax.text(.7,.54,f"Throat {h['throat']} · {h['endpoint_contacts']}",ha="center",fontsize=8)
        scale=h["throat_scale"]
        q=h["gas_entry"]["owner_net_mol_per_s"]*1e12
        ax.text(.5,.35,f"Owner {h['owner']} · {q:+.4g} pmol/s\n"
                f"Stored throat liquid {scale['volume_m3']:.4g} m³\n"
                "A0-C refused: archived mouth support unavailable.",ha="center",va="center",fontsize=10,color=INK)
        ax.set(xlim=(0,1),ylim=(.12,.91),title="Natural 3D event 74" if name=="natural_3d" else "Controlled 2D · RH = 0")
        ax.axis("off")
    fig.text(.5,.03,"Schematic, not to scale. The separate unchanged 2D case replayed growth and merging at throat 851.",
             ha="center",fontsize=9)
    fig.suptitle("22pre2-d · Archived contact configurations · zero new accepted intervals",color=INK)
    return save(fig,3)


def matrix(rows,repro):
    fig,ax=plt.subplots(figsize=(11,6.2),layout="constrained")
    ax.axis("off")
    text=[[r["test"],r["condition"],textwrap.fill(r["conclusion"],75)] for r in rows]
    tbl=ax.table(cellText=text,colLabels=["ID","Verification","Observed scope and limit"],cellLoc="left",
                colWidths=(.08,.32,.6),bbox=(0,.13,1.,.84))
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (i,j),cell in tbl.get_celld().items():
        cell.set_edgecolor("#b8c5cb")
        cell.set_facecolor("#e8f1f5" if i==0 else "#edf5ee" if j==0 else "white")
    a=repro["archived"]["natural_3d"]
    ax.text(.02,.07,f"Independent controlled A0 repeat: byte-identical. 3D archive Δq max {a['rate_difference_mol_s']:.3g} mol/s.\n"
            "All 12 diagnostics executed. The archive closures remain unresolved.",fontsize=10,color=INK)
    fig.suptitle("22pre2-e · Controlled and reference verification matrix",color=INK)
    return save(fig,4)


def notebook(paths):
    note=ROOT/"docs/STEP10E_FIX_PRE2_LEVEL_A0_NOTEBOOK_EVIDENCE.ipynb"
    cells=[{"cell_type":"markdown","id":"summary","metadata":{},"source":[
        "# Level A0 diagnostic evidence\n","The notebook reads saved figures. It does not run transport or restore checkpoints."]}]
    for n,path in enumerate(paths):
        with Image.open(path) as im:
            assert im.format=="PNG"
            preview=DEST/f"preview_{n+1}.png"
            ImageOps.contain(im,(1120,630)).save(preview)
        cells.append({"cell_type":"code","id":f"saved-figure-{n}","metadata":{},"execution_count":None,
           "source":["from pathlib import Path\n","from IPython.display import display, Image\n",
               "root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'openpnm_project').is_dir())\n",
               f"display(Image(filename=str(root / {path.relative_to(ROOT).as_posix()!r}), width=920))\n"],
           "outputs":[{"output_type":"display_data","data":{"image/png":base64.b64encode(preview.read_bytes()).decode()},"metadata":{}}]})
    note.write_text(json.dumps({"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python",
                                "name":"python3"}},"nbformat":4,"nbformat_minor":5},indent=1)+"\n",encoding="utf-8")
    return note


if __name__=="__main__":
    data=read(OUT/"A0_controlled.json")
    refs={key:read(DEST/"native_replay"/f"{key}.json") for key in ("natural_3d","controlled_dry_2d")}
    rendered=[schematic(),sweeps(read(OUT/"occupancy_sweeps.json")),cycle(data["cycle"]),actual(refs),
              matrix(read(OUT/"test_matrix.json"),read(OUT/"reproducibility.json"))]
    note=notebook(rendered)
    write_json(DEST/"figures.json",{p.relative_to(ROOT).as_posix():sha(p) for p in [*rendered,note]})
    print("Rendered five figures and notebook evidence")

