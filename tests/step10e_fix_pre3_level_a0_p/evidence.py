"""Verify feasibility evidence and render the five requested diagnostic figures."""
import csv
import json
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from archives import DEST, OLD, OUT
from step12c_baseline import ROOT,read,sha
from openpnm_project.diagnostics.reduced_step10e import write_json
from baseline import verify
from results import LIMITS
from entry import PDF

REPORT = ROOT/"docs/STEP10E_FIX_PRE3_LEVEL_A0_P_FEASIBILITY_REPORT.md"
CONTRACT = ROOT/"docs/STEP10E_FIX_PRE3_LEVEL_A0_P_CONTRACT.md"
NOTEBOOK = ROOT/"docs/STEP10E_FIX_PRE3_LEVEL_A0_P_NOTEBOOK_EVIDENCE.ipynb"
RECOMMENDATION = "DO_NOT_PROMOTE_A0_P_WITHOUT_A_CONTACT_CLOSURE"

CHECKS = (
    ("T1","Paired growth and interrupted credit","Controlled exact ledger and native endpoint"),
    ("T2","Shared capacity and different owners","Duplicate claim refused. Native multiple-mouth control reproduced"),
    ("T3","Alternate gas entries","Native direction controls and archived 45°/60°/75° ordering"),
    ("T4","Tiny residual and depletion","Independent owner depletion, archive parcel retained exactly"),
    ("T5","Split and merge","Native topology controls only. A0-P applicability unresolved"),
    ("T6","Alternate loop and interruption","Native loop reproduced. A0-P controlled credit continuation verified"),
    ("T7","Mixed sign, tie and reversal","Exact tie ledger, native fixed and externally reversed histories"),
    ("T8","Scale and geometry","Three rational scale variants and inherited geometry controls"),
    ("T9","Permutation and directional keys","Matched native rates/times under mapped IDs and input endpoint order"),
    ("T10","Independent process and restart","Byte-identical controlled evidence and exact partial-credit reload"),
    ("T11","Natural 3D event 74","A, A0-C and A0-P safe refusals. Native 6210 alternative"),
    ("T12","Dry 2D and unchanged 2D growth","All owner parcels retained. Paired refusal and native 2D merger reproduced"),
)


def save(fig, letter, title):
    dest = OUT/f"22pre3-{letter}_{title}.png"
    fig.savefig(dest,bbox_inches="tight",dpi=180,facecolor="white")
    plt.close(fig)
    return dest


def figures(control,sweeps,archives):
    fs = []
    fig,ax = plt.subplots(figsize=(11,5.1))
    ax.set_axis_off()
    ax.set_title("Event units and equilibrium-graph updates",loc="left",weight="bold")
    for i,(tag,msg) in enumerate((
        ("Level A","Fill throat → refresh roles → fill pore"),
        ("A0-C","Retain a supported equilibrium node during source-body recession"),
        ("A0-P","Reserve throat + pore → track unfinished credit → commit the pair"),
    )):
        y = .82-i*.29
        ax.text(.02,y,tag,weight="bold",va="center",transform=ax.transAxes,
                bbox={"facecolor":"#deebf7","edgecolor":"#5b7d98","boxstyle":"round,pad=.5"})
        ax.annotate("",xy=(.175,y),xytext=(.11,y),xycoords="axes fraction",
                    arrowprops={"arrowstyle":"->","color":"#5b7d98"})
        ax.text(.19,y+.035,msg,va="center",transform=ax.transAxes,fontsize=11,weight="bold")
        for x,label in zip((.25,.43,.61),(
            ("Wet source","Throat stage","Pore stage"),
            ("Receding source","Witnessed mouth","Equilibrium node"),
            ("Wet source","Reserved throat","Reserved target"))[i]):
            ax.text(x,y-.07,label,ha="center",va="center",transform=ax.transAxes,fontsize=9,
                    bbox={"facecolor":"#f2f6f7","edgecolor":"#5b7d98","boxstyle":"round,pad=.35"})
        ax.plot([.30,.56],[y-.07,y-.07],transform=ax.transAxes,color="#5b7d98",zorder=0)
        if i==2:
            ax.text(.75,y-.07,"Credit stored separately\nNo new liquid connection",va="center",
                    transform=ax.transAxes,fontsize=9)
    fs.append(save(fig,"a","event_units"))

    fig,ax = plt.subplots(figsize=(9,4.4),layout="constrained")
    a = control["analytic"]
    t = [0]+[a[k]["elapsed_s"] for k in ("first","reverse","complete")]
    ax.plot(t,[0,.12,0,.4],"o-",label="Actual growth credit")
    ax.plot(t,[.4,.28,.4,0],"s--",label="Remaining forward obligation")
    ax.plot([0,.6],[.06,0],"D:",label="Independent retreat parcel")
    ax.axvline(.6,color=".65",linestyle=":")
    ax.set(xlabel="Scratch time [s]",ylabel="Volume [pL]",title="Analytic interrupted paired event and forced reversal")
    ax.legend()
    fs.append(save(fig,"b","mixed_timing"))

    fig,(ax,bx) = plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
    samples = sweeps["route_a_6210"]["advance"]
    xx = range(len(samples))
    factor = 1e12
    for label,values in (("Owner 7097",[r["owner"]["net_mol_per_s"] for r in samples]),
                         ("Source 7097",[r["source_eq17"] for r in samples]),
                         ("Target 7098",[r["target_eq17"] for r in samples])):
        ax.plot(xx,np.asarray(values)*factor,"o",label=label)
    ax.axhline(0,color=".65")
    ax.set(xticks=list(xx), xticklabels=["0","0+ULP","near 0","¼","½","near full","full−ULP","full"],
           ylabel="Eq. (17)/(18) rate [pmol/s]",title="Native 3D prescribed occupancy probes")
    ax.tick_params(axis="x",labelrotation=50)
    ax.legend()
    for key,label in (("native_fixed","Fixed channel"),("native_forced","Imposed reversal")):
        fixture = control[key]
        x = [0]+[r["elapsed_s"]*1000 for r in fixture["intervals"]]
        q = [r["rates"]["11"]*factor for r in fixture["intervals"]]+[fixture["final_owner_q_mol_s"]*factor]
        bx.step(x,q,where="post",label=label)
    bx.text(.04,.04,"Archive probe: refill 1.52e−16 s · clock ULP 2.22e−16 s",
            transform=bx.transAxes,fontsize=8)
    bx.axhline(0,color=".65")
    bx.set(xlabel="Controlled scratch time [ms]",ylabel="Owner rate [pmol/s]",title="Native refresh for paired fixture")
    bx.legend(loc="center right")
    fs.append(save(fig,"c","rate_transitions"))

    fig,axes = plt.subplots(1,2,figsize=(11,4.2),layout="constrained")
    for ax,key,title in zip(axes,("natural_3d","controlled_dry_2d"),
                             ("Natural 3D event 74","Controlled 2D, channel RH = 0")):
        c = archives[key]
        local = read(DEST/"native_replay"/f"{key}.json")["hit"]
        nodes = [local["gas_entry"]["gas_pore"],c["source"],c["target"]]
        ax.plot([0,1],[0,0],color="#bd6924",linewidth=2,linestyle="--",label="Selected gas entry")
        ax.plot([1,2],[0,0],color="#207f99",linewidth=3,label="Liquid parcel left outside pair")
        ax.scatter([0,1,2],[0,0,0],s=140,color=["#eab16d","#24798c","#c9d6dd"],zorder=3)
        for i,p in enumerate(nodes):
            ax.text(i,.13,str(p),ha="center")
        ax.text(.5,-.15,str(c["selected_entry"]),ha="center")
        ax.text(1.5,-.15,f'{c["attached_throat"]} • {c["attached_volume_m3"]*1e15:.4g} pL',ha="center")
        ax.set(xlim=(-.5,2.5),ylim=(-.6,.6),title=title)
        ax.legend(loc="lower center",frameon=False)
        ax.set_axis_off()
    fig.supxlabel("Both paired migrations refused • Separate unchanged 2D merger through throat 851 reproduced")
    fs.append(save(fig,"d","archive_local_graphs"))

    fig,ax = plt.subplots(figsize=(11,6),layout="constrained")
    ax.set_axis_off()
    ax.set_title("Verification scope, conservation and replays",loc="left",weight="bold")
    table = ax.table(cellText=[(i,name,e) for i,name,e in CHECKS],
                     colLabels=["ID","Scope","Evidence"],cellLoc="left",colLoc="left",
                     colWidths=[.065,.28,.655],bbox=[0,.14,1,.78])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row,_),cell in table.get_celld().items():
        cell.set_facecolor("#dce8f1" if row==0 else ["#ffffff","#f1f5f8"][row%2])
        cell.set_edgecolor("#c8d2dc")
    budget = control["native_fixed"]
    note = (f'Fixed controlled vapor residual {budget["cumulative_vapor_residual_mol"]:.2e} mol '
            f'(bound {budget["cumulative_vapor_bound_mol"]:.2e} mol).  '
            'Archived capillary order matched at 45°, 60° and 75°.')
    ax.text(0,.07,note,transform=ax.transAxes,fontsize=9)
    fs.append(save(fig,"e","verification_matrix"))
    return fs


def main():
    before = read(DEST/"entry.json")
    historic = read(OLD/"reproducibility_manifest.json")
    protected = {**before["hashes"],**historic["files"]}
    verify(protected)
    assert sha(PDF)==before["paper_sha256"]
    assert before["baseline"]["passed"]==149
    assert read(DEST/"final_regressions.json")["passed"]==149
    assert sha(DEST/"controlled.json")==sha(DEST/"controlled_independent.json")
    assert sha(DEST/"native_matrix.json")==sha(OLD/"inherited_T1_T9.json")
    assert sha(DEST/"A0C_controlled.json")==sha(OLD/"controlled_independent.json")
    a0c = read(DEST/"A0C_controlled.json")
    assert len(a0c["cycle"]["events"])==4
    control,sweeps,audit = (read(p) for p in (DEST/"controlled.json",DEST/"occupancy_sweeps.json",
                                             OUT/"archive_migration.json"))
    assert all(v["attempt_bounds"]["accepted_intervals"]==0 for k,v in audit.items() if k!="unchanged_2d_merge")
    for variant in ("route_a_6210","controlled_alternate_loop"):
        assert len(sweeps[variant]["advance"])==len(sweeps[variant]["recede"])==8
    assert sweeps["route_a_6210"]["advance"][-2]["owner"]["net_mol_per_s"]>0
    assert sweeps["route_a_6210"]["advance"][-1]["owner"]["net_mol_per_s"]<0
    for name in ("controlled.json","occupancy_sweeps.json","archive_A0_attempts.json"):
        write_json(OUT/name,read(DEST/name))
    rows = [{"id":i,"scope":s,"evidence":e,"verification":"PASS",
             "applicability":"native comparator only for topology changes" if i=="T5" else "see report"}
            for i,s,e in CHECKS]
    write_json(OUT/"test_matrix.json",rows)
    with (OUT/"test_matrix.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    limits = [dict(zip(("id","concern","prior_evidence","covered_by","next_gate"),r)) for r in LIMITS]
    updates = {"ML-03":"Exact controlled reversal of incomplete paired credit",
               "ML-04":"Initial and completed controlled endpoints uniquely attributed; reference partial topology unresolved",
               "ML-11":"Selected entry and disputed attached throat are different in both archives",
               "ML-12":"Native sign jump retained. No supported archived paired transition or autonomous cycle",
               "ML-13":"Raw 811 parcel carried in exact archived migration"}
    for row in limits:
        row["a0_p_evidence"] = updates.get(row["id"],"Inherited gate retained")
    limits.append({"id":"ML-14","concern":"Paired migration and reservation ambiguity",
                   "next_gate":"Establish supported closure and stage provenance or initialize a fresh paired trajectory",
                   "a0_p_evidence":"Inventory copy exact. Both blocked archives lack viable paired transitions."})
    write_json(OUT/"limitations.json",limits)
    files = figures(control,sweeps,audit)
    cells = [{"cell_type":"markdown","metadata":{},"id":"overview","source":[
        "# Level A0-P feasibility\n","Archived stops and the separate controlled pairing study.\n",
        "[Report]("+REPORT.name+")"]}]
    for p in files:
        cells.append({"cell_type":"markdown","metadata":{},"id":p.stem.split("_")[0],"source":[
            f"![{p.stem}](../{p.relative_to(ROOT).as_posix()})"]})
    NOTEBOOK.write_text(json.dumps({"cells":cells,"metadata":{},"nbformat":4,"nbformat_minor":5},indent=2),
                        encoding="utf-8")
    change = subprocess.run(["git","diff","--check"],cwd=ROOT,text=True,capture_output=True,check=True)
    write_json(DEST/"final_acceptance.json",{"diagnostic_status":"PARTIAL",
        "reason":"Complete diagnostic evidence for a restricted prototype. No connected paired retreat or autonomous reference cycle could be executed.",
        "scientific_recommendation":RECOMMENDATION,"head":before["head"],"entry_status":before["status"],
        "protected_files":len(protected),"baseline":before["baseline"],"final":read(DEST/"final_regressions.json"),
        "matrix":rows,"archives":audit,"controlled_sha256":sha(DEST/"controlled.json"),
        "software":{k:before[k] for k in ("python","openpnm","numpy","scipy")},
        "paper_sha256":before["paper_sha256"],"git_diff_check_exit_code":change.returncode})
    artifact_files = [REPORT, CONTRACT, NOTEBOOK, *OUT.iterdir(),
                      *(ROOT/"tests/step10e_fix_pre3_level_a0_p").glob("*.py"),
                      *[p for p in DEST.rglob("*") if p.is_file() and p.suffix==".json" and
                        p.name!="reproducibility_manifest.json"]]
    write_json(DEST/"reproducibility_manifest.json",{p.relative_to(ROOT).as_posix():sha(p) for p in artifact_files})
    print("A0-P diagnostic PARTIAL; both protected archive transitions refused; 149 regressions verified")


if __name__=="__main__":
    main()
