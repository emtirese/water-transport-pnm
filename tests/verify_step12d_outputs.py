"""Create the controlled competition figure and the reference event tables."""
import csv
import sys

from step12c_baseline import ROOT, REFERENCES, read, write, sha
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from test_step12d_competition import advance, opposing_case

DEST = ROOT/"tmp/step12d"


def render_fixture(path):
    pn,_,before,args = opposing_case()
    _,result,decisions = advance(args)
    after = result["state"]
    coords = pn.coords[:,:2]*1e6
    fig,axes = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    colors = {10:"#156677",12:"#b45309"}
    for index,(ax,state) in enumerate(zip(axes,(before,after))):
        for t,(i,j) in enumerate(pn.conns):
            ax.plot(*coords[[i,j]].T,color="#cad3dc",lw=2,zorder=1)
            owner = state["throat.liquid_owner_id"][t]
            if owner>=0:
                start = state["throat.invasion_source_pore"][t]
                end = state["throat.invasion_target_pore"][t]
                fraction = state["throat.liquid_volume"][t]/state["throat.liquid_capacity"][t]
                extent = coords[start]+fraction*(coords[end]-coords[start])
                ax.plot(*np.stack([coords[start],extent]).T,color=colors[owner],lw=6,zorder=2)
        for p,(x,y) in enumerate(coords):
            owner = state["pore.liquid_owner_id"][p]
            ax.scatter(x,y,s=310,c=colors.get(owner,"#e4e9ef"),edgecolor="#253346",zorder=3)
            ax.text(x,y,str(p),ha="center",va="center",color="white" if owner>=0 else "#253346",zorder=4)
        if index==0:
            for start,end,offset,owner in ((0,2,23,10),(2,0,-23,12)):
                vec = coords[end]-coords[start]
                a = coords[start]+.2*vec+[0,offset]
                b = coords[start]+.8*vec+[0,offset]
                ax.annotate("",xy=b,xytext=a,arrowprops={"arrowstyle":"->","color":colors[owner],"lw":2})
        ax.set(xlim=(-257,456),ylim=(-266,266),aspect="equal",
               title=("Two owners request throat 1","Throat 1 completes and joins the owners")[index],
               xlabel=("Owner 12 arrives earlier · owner 10 takes throat 2", "Owner 10 survives · throat 2 reaches 50% fill")[index])
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#cad3dc")
    fig.suptitle("Figure 19a  |  Controlled capillary competition and liquid contact\n"
                 "Filled circles mark liquid pore bodies. Lines show stored liquid along the schematic throat.",fontsize=13)
    fig.savefig(path,dpi=240)
    plt.close(fig)
    write(DEST/"controlled_fixture.json",{"model":"prescribed verified Step 11 rates","claims":decisions,
          "contacts":result["contacts"],"owner_remap":result["owner_remap"],
          "ledger":result["ledger"],"conservation":result["conservation"],"figure":path.relative_to(ROOT).as_posix()})


def write_timeline(dim,folder):
    reference = read(DEST/f"{dim}_reference.json")
    rows = [{"event":"Step 12c parent","elapsed_s":reference["archived_parent"]["elapsed_s"],
             "interval_s":0.,"completed_pore":reference["archived_parent"]["last_completed"][0],
             "liquid_m3":reference["archived_parent"]["liquid_m3"],"owners":reference["archived_parent"]["owners"],
             "competing_claims":0,"new_contacts":0}]
    for index,event in enumerate(reference["events"],1):
        if event["status"]!="accepted":
            break
        rows.append({"event":f"Step 12d event {index}","elapsed_s":event["elapsed_s"],
             "interval_s":event["dt_s"],"completed_pore":" ".join(str(w["pore_id"]) for w in event["winners"]),
             "liquid_m3":event["inventory_m3"],"owners":event["owners"],
             "competing_claims":len(event["claim_decisions"]),"new_contacts":len(event["contacts"])})
    path = folder/"19b_Level_A_Capillary_Event_Timeline.csv"
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return path


if __name__=="__main__":
    figure_path = REFERENCES["3d"]/"physics/19a_Capillary_Competition_and_Contact.png"
    render_fixture(figure_path)
    with Image.open(figure_path) as image:
        assert image.size==(2400,1008)
        image.thumbnail((1050,500))
        image.save(DEST/"figure_preview.png")
    results = [figure_path,*[write_timeline(dim,folder if dim=="2d" else folder/"physics")
                            for dim,folder in REFERENCES.items()]]
    write(DEST/"outputs.json",{path.relative_to(ROOT).as_posix():sha(path) for path in results})

