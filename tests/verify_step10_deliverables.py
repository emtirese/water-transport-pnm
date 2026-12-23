"""Archive controlled retraction and replay only an existing Step 12d interval."""
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from step12c_baseline import ROOT,REFERENCES,protection,sha,read,write
from verify_step10_entry import DEST
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpnm as op
from PIL import Image

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10 import FOLDER,continue_retraction_once,load_retraction_checkpoint
from openpnm_project.diagnostics.reduced_step12d import continue_competition_once
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_retraction import reconstruct_retraction,withdraw_scratch
from step10_cases import SETTINGS,model,native,rates
from verify_step12d_references import compare

OUT = REFERENCES["3d"]/"diagnostics"/FOLDER


def references():
    """Reproduce the already-committed event 3 using event 2 as its parent."""
    result = {}
    for dim,folder in REFERENCES.items():
        trace = read(ROOT/f"tmp/step12d/{dim}_reference.json")
        a,b = (ROOT/e["path"] for e in trace["events"])
        with d.reference_session(folder) as (inputs,initial):
            c = d.load_checkpoint(folder/d.FOLDER/"event_0001.json",inputs,initial)
            parent = d.load_checkpoint(a,inputs,initial,parent=c)
            preserved = d.load_checkpoint(b,inputs,initial,parent=parent)
            result[dim] = compare(continue_competition_once(inputs,parent),
                                  {"status":"accepted","checkpoint":preserved})
            result[dim].update(sha256=sha(b),body=[row["index"] for row in preserved["transition"]["ledger"]
                                                 if row["limiting"]],elapsed_s=preserved["state"]["elapsed_time_s"])
            print("Growth replay",dim,result[dim],flush=True)
    write(DEST/"growth_replay.json",result)


def plot(parent,child,path):
    before,after = parent["state"],child["state"]
    labels = {0:"Gas channel",1:"Full pore 1",2:"Partial pore 2",4:"Gas pore 4"}
    xy = np.array([[.5,1.8],[-.85,.30],[1.8,.30],[0,0],[-.85,-.85]])
    fig,axes = plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
    try:
        for index,(ax,state) in enumerate(zip(axes,(before,after))):
            for i,j in [(0,2),(0,1),(1,2),(1,4),(0,4)]:
                ax.plot(*xy[[i,j]].T,color="#cbd5df",lw=2,zorder=1)
            ax.plot(*xy[[1,2]].T,color="#206b83" if index==0 else "#bd4b2b",
                    lw=7 if index==0 else 2,ls="-" if index==0 else "--",zorder=2)
            ax.plot(*np.stack([xy[1],xy[1]+.4*(xy[4]-xy[1])]).T,color="#206b83",lw=7,zorder=2)
            for pore,label in labels.items():
                x,y = xy[pore]
                owner = int(state["pore.liquid_owner_id"][pore])
                fill = {10:"#206b83",11:"#6b478d"}.get(owner,"#e8f1f5")
                ax.scatter(x,y,s=320,color=fill,edgecolor="#152b3f",zorder=3)
                txt = f"{label}\nOwner {owner}" if owner>=0 else label
                ax.text(x,y+.21,txt,ha="center",va="bottom",fontsize=9)
            if index==0:
                a = .72*xy[0]+.28*xy[2]
                b = .28*xy[0]+.72*xy[2]
                ax.annotate("Gas access",xy=b,xytext=a+(.2,.08),ha="left",color="#2f7459",
                            arrowprops={"arrowstyle":"->","lw":1.8,"color":"#2f7459"})
            ax.text(.47,.02,("Throat 2 · full · supplier contact at both ends",
                             "Throat 2 · empty · both contacts removed")[index],
                    ha="center",va="top",color="#26364a",fontsize=9)
            ax.set(xlim=(-1.5,2.4),ylim=(-1.16,2.30),aspect="equal",
                   title=("Before · one connected owner","After · two connected components")[index])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#ced7e0")
        row=child["transition"]["ledger"][0]
        fig.suptitle("Figure 20  |  Controlled Level A bridge retraction\n"
                     f"Δt = {child['transition']['interval_s']:.5g} s · {row['stored_withdrawal_m3']*1e15:.3g} pL evaporated",
                     fontsize=13)
        fig.savefig(path,dpi=240)
    finally:
        plt.close(fig)


def controlled():
    OUT.mkdir(parents=True,exist_ok=True)
    artifacts = {}
    for name in ("bridge","loop"):
        inputs,root,settings=native(loop=name=="loop")
        result=continue_retraction_once(inputs,root,drainage=settings)
        assert result["status"]=="accepted",result
        child=result["checkpoint"]
        base=OUT/name
        # The fixture function reconstructs the prescribed network and BCs.
        parent_path=d.save_checkpoint(base/"parent_0000.json",root)
        path=d.save_checkpoint(base/"event_0001.json",child)
        with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError):
            assert d._digest(load_retraction_checkpoint(path,inputs,root))==d._digest(child)
        trace=child["transition"]
        budget=child["rate"]["budget"]
        assert abs(budget["vapor_balance"]["eq18_residual_mol_per_s"])<=budget["vapor_balance"]["tolerance_mol_per_s"]
        write(base/"event_trace.json",d._pack({"ledger":trace,"post_eq18":budget["records"],
                "post_vapor_balance":budget["vapor_balance"],"post_attribution_residuals":budget["attribution_residuals"],
                "post_local_interface_rates_mol_per_s":child["rate"]["vapor"][mb.RATE],
                "input_pressure_pa":110000.,"water_temperature_k":350.15,"displacement_pressure_pa":20000.,
                "water_receding_angle_deg":60.,"porous_mouth_evidence":[2,2],"channel_log_xb":-.05}))
        artifacts[name]={"checkpoint":path.relative_to(ROOT).as_posix(),"sha256":sha(path),
                         "parent":parent_path.relative_to(ROOT).as_posix(),"parent_sha256":sha(parent_path),
                         "elapsed_s":trace["after_s"],"lost_contacts":trace["lost_contacts"],
                         "lineage":trace["lineage"],"vapor_solves":trace["parent_fickian_solves"]+trace["child_fickian_solves"],
                         "conservation":trace["conservation"],"post_vapor_balance":budget["vapor_balance"],
                         "child_q_mol_per_s":[r["net_mol_per_s"] for r in budget["records"]]}
        if name=="bridge":
            curve=REFERENCES["3d"]/"physics/20_Level_A_Liquid_Retraction_and_Splitting.png"
            plot(root,child,curve)
            with Image.open(curve) as im:
                assert im.size==(2400,1008)
                im.thumbnail((1050,465))
                im.save(DEST/"figure_preview.png")
            artifacts["figure"]={"path":curve.relative_to(ROOT).as_posix(),"sha256":sha(curve)}
        op.Workspace().close_project(inputs["network"].project)

    prescribed = {}
    conv=mb.WATER_MOLAR_MASS_KG_PER_MOL/997.
    definitions = [
        ("two_owners_common_time",[[0,1],[0,2]],{"partial":{1:.2,2:.75},"active":[1,2]},
          [0,-.2e-15/conv,-.25e-15/conv]),
        ("complete_owner_depletion",[[0,1]],{"partial":{1:.3},"active":[1]},[0,-1e-9]),
        ("retained_partial_throat",[[1,2],[0,1],[0,2],[0,3]],
         {"pressures":[1000,5000,6000,7000],"full":[2],"partial":{3:.2},
          "throats":{0:(2,1,.6,False)},"active":[2,3]},[0,0,-.2e-16/conv,-.2e-15/conv]),
    ]
    for name,edges,kwargs,q in definitions:
        pn,cap,state,ch=model(edges,**kwargs)
        staged=withdraw_scratch(**rates(pn,cap,state,ch,q),drainage=SETTINGS)
        _,_,_,topology=reconstruct_retraction(pn,cap,state,[],staged)
        prescribed[name]={"kind":"prescribed Eq. (18) rates, no native vapor solve",
                          **{k:v for k,v in staged.items() if k!="inventories"},**topology}
        op.Workspace().close_project(pn.project)
    write(OUT/"prescribed_fixture_ledgers.json",d._pack(prescribed))
    write(DEST/"controlled.json",artifacts)


if __name__=="__main__":
    with patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
         patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError):
        references()
        controlled()

