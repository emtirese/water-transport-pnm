"""Build the R1b evidence package from saved measurements."""
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from r1b_gate import OUT, PREVIOUS, ROOT, WORK, verify_hashes
from step12c_baseline import read, sha, write
from openpnm_project.diagnostics.reduced_step12c import _unpack


def table(path, columns, rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def render(result):
    def save(fig,name):
        fig.savefig(OUT/(name+".png"),dpi=220,bbox_inches="tight")
        plt.close(fig)

    def diagram(title, rows, links, name):
        fig,ax=plt.subplots(figsize=(11,4.6))
        ax.set(xlim=(0,12),ylim=(0,5),title=title)
        ax.axis("off")
        for (x,y,label,color) in rows:
            ax.add_patch(FancyBboxPatch((x-1.28,y-.33),2.56,.66,boxstyle="round,pad=.05",
                                       facecolor=color,edgecolor="#284259"))
            ax.text(x,y,label,ha="center",va="center",fontsize=9)
        for start,end in links:
            ax.annotate("",end,start,arrowprops={"arrowstyle":"->","color":"#284259","lw":1.5})
        save(fig,name)

    diagram("Proposed interface on the existing OpenPNM host • conceptual",
       [(1.6,2.7,"Accepted liquid state\nBound revision","#e6eef7"),
        (4.65,2.7,"Shared OpenPNM network\nVapor assembly and BCs","#d8edf8"),
        (7.7,3.8,"ON • equilibrium constraints\nSigned local exchange","#d8f2e7"),
        (7.7,1.6,"OFF • retained gas mask\nZero liquid rate","#f2f2f2"),
        (10.65,2.7,"Signed rate snapshot\nExisting event controller","#e6eef7")],
       [((2.94,2.7),(3.31,2.7)),((5.75,3.06),(6.45,3.47)),((5.75,2.34),(6.45,1.93)),
        ((8.81,3.47),(9.40,3.06)),((8.81,1.93),(9.40,2.34))],"01_shared_openpnm_workflow")
    diagram("Private trial and accepted-state publication • conceptual",
       [(1.6,2.7,"Accepted revision\nRate already bound","#e6eef7"),
        (4.65,2.7,"Stage private child\nExisting event logic","#e6eef7"),
        (7.7,2.7,"Refresh and audit\nVapor, owners, conservation","#d8edf8"),
        (10.65,3.8,"Pass • publish child\nInvalidate parent rates","#d8f2e7"),
        (10.65,1.6,"Refusal • discard child\nParent and rates retained","#f9e3da")],
       [((2.94,2.7),(3.31,2.7)),((5.99,2.7),(6.36,2.7)),
        ((8.81,3.06),(9.40,3.47)),((8.81,2.34),(9.40,1.93))],"02_transaction_sequence")

    rows=result["B05"]["details"]["toggles"]
    fig,ax=plt.subplots(figsize=(8,4.8),layout="constrained")
    twin=ax.twinx()
    for wet,color,marker,label in ((False,"#315c95","o","Dry parent"),(True,"#a34f35","s","Pre-wet parent")):
        subset=[r for r in rows if r["wet_parent"] is wet]
        index=np.arange(4)+(.04 if wet else -.04)
        ax.scatter(index,[r["rate_mol_s"]*1e12 for r in subset],color=color,marker=marker,label=label+" rate")
        twin.plot(index,[r["volume_m3"]*1e15 for r in subset],":",color=color,label=label+" inventory")
    ax.set(xticks=range(4),xticklabels=["OFF","ON","OFF","ON"],ylim=(-1.5,23),
           ylabel="Net liquid rate [pmol/s]",title="B05 • Phase-change toggles at fixed accepted state")
    twin.set(ylabel="Stored liquid [pL]",ylim=(-.15,.85))
    ax.legend(loc="upper left")
    twin.legend(loc="upper right")
    save(fig,"03_mode_toggle_rate_and_inventory")

    witness=result["B06"]["details"]["free_node_cache_witness"]
    fig,ax=plt.subplots(figsize=(8,4.4),layout="constrained")
    names=["Before update","Default cache","Cache disabled","Analytical"]
    keys=["old_X_B","cached_X_B","fresh_matrix_X_B","analytical_X_B"]
    ax.scatter(names,[witness[k] for k in keys],s=70,color=["#315c95","#a34f35","#27866c","#253e59"])
    ax.axhline(witness["analytical_X_B"],ls="--",color="#253e59")
    ax.set(ylabel="Free middle-pore X_B [dimensionless]",title="B06 • Conductance update and solver assembly")
    save(fig,"04_free_node_cache_witness")

    result8=result["B08"]["details"]
    fig,ax=plt.subplots(figsize=(8,4.4),layout="constrained")
    pores=np.arange(len(result8["before_mol_s"]))
    ax.bar(pores-.17,np.asarray(result8["before_mol_s"])*1e12,.34,label="Before • net +15 pmol/s",color="#315c95")
    ax.bar(pores+.17,np.asarray(result8["after_mol_s"])*1e12,.34,label="After • net +10 pmol/s",color="#27866c")
    ax.axhline(0,color="#253e59",lw=.8)
    ax.set(xticks=pores,xlabel="Pore ID",ylabel="Signed liquid exchange [pmol/s]",
           title=f"B08 • Interface refresh after throat fill at {result8['elapsed_s']:.7f} s")
    ax.legend()
    save(fig,"05_v08_interface_refresh")


def main():
    before,after=(read(WORK/f"regressions_{label}.json") for label in ("before","after"))
    assert before["passed"]==after["passed"]==149
    hashes=read(WORK/"protected_initial.json")
    verify_hashes(hashes)
    raw=read(OUT/"probe_results.json")
    result=_unpack(raw)
    matrix={k:r["status"] for k,r in raw.items()}
    if matrix["B12"]=="PASS":
        same_root = read(OUT/"same_root_refusal_restart.json")
        assert same_root["status"]=="PASS"
        assert same_root["clean_process"]==raw["B12"]["details"]["uninterrupted"]
    equations=[
        ("2–3","Dry vapor conductance","Host","vapor_diffusion.paper_eq2_segment_conductance; paper_eq3_conduit_conductance",
         "T,P,D, segment geometry → dry g","B02/B06","Project Eq. 2–3 and native assembly; size-factor control distinct"),
        ("16","Eligible prospective saturation","Phase-change module","reduced_nucleation.detect_reduced_nucleation; reduced_physical_vapor.solve_physical_vapor_diagnostic",
         "Dry X_B, X_B* and eligibility → proposals","B02/B04","Strict selector and Level A active-set tolerance remain separate"),
        ("17","Signed interface exchange","Phase-change module through native host","vapor_diffusion._run_openpnm_stagnant_film_transport; FickianDiffusion.rate",
         "Gas access and saturation BC → q_i","B02/B03/B05/B06/B08","Project condensation-positive sign"),
        ("18","Owner aggregation","Phase-change module","reduced_cluster_mass_balance.evaluate_cluster_mass_balance",
         "Attributed q_i → q_owner and Q_owner","B08/B10/B11","Project attribution once"),
        ("9","Capillary entry ranking","Event controller","reduced_capillary_pressure.calculate_reduced_capillary_pressure",
         "Geometry, wettability → entry ranking","B07/B09","Existing Approach A; downstream"),
        ("19","Volume/event time","Event controller","reduced_bidirectional_events.plan_signed_interval; stage_signed_interval",
         "Signed Q and remaining capacity → common time and allocation","B03/B07/B08/B09/B12","Existing scheduler; downstream"),
        ("15","Latent power interface","Future thermal recoupling","no R1b call",
         "q_i × molar enthalpy → W","NOT_RUN","Temperature remains fixed")]
    table(OUT/"equation_probe_trace.csv",["equation","responsibility","owner","symbol","inputs_to_outputs","probes","disposition"],equations)
    fields=[
        ("network geometry/order","Host","OpenPNM Network","SI m, integer indices","stable native object","B01"),
        ("T/P, saturation, diffusivity, dry conductance","Host","regenerate_models","K, Pa, X_B, m²/s, mol/s","regenerate before solve","B01/B06/B11"),
        ("channel/CL boundaries","Host","FickianDiffusion.set_value_BC, set_rate_BC","X_B, mol/s","per assembly","B05/B06/B11"),
        ("gas access and active g","Derived from accepted topology","reduced_physical_vapor","bool, mol/s","refresh on topology change","B06/B08"),
        ("phase and algorithm fields","Temporary native host","FickianDiffusion","X_B, mol/s","discard after evaluation","B01/B05"),
        ("inventory, contacts, claims, clock","Event controller","stage_signed_interval","m³, IDs, s","single accepted writer","B01/B07/B09/B12"),
        ("interfaces and prospective IDs","Phase change proposes; controller publishes","reduced_physical_vapor","IDs, bool","per bound revision","B04/B08/B10"),
        ("owner signed rates","Phase-change evaluator","evaluate_cluster_mass_balance","mol/s, m³/s","immutable revision-bound snapshot","B03/B08/B11"),
        ("explicit restart snapshot","Checkpoint writer/restart reader","save_checkpoint, load_signed_checkpoint","versioned serialization","explicit restart","B12")]
    table(OUT/"field_ownership.csv",["field","writer","symbol","unit","lifetime","verification"],fields)
    table(OUT/"mode_matrix.csv",["vapor","phase_change","injection","outlet","status","scope"],[
        ("ON","OFF","OFF","closed",matrix["B05"],"test-only native bypass"),
        ("ON","ON","OFF","closed",matrix["B01"],"test-only adapter to existing Level A"),
        ("optional","OFF","ON","closed","NOT_RUN","future pure liquid invasion"),
        ("ON","ON","ON","closed","NOT_RUN","future combined balance"),
        ("ON","ON","ON","open","NOT_RUN","future discharge")])
    write(OUT/"contract.json",{"prototype":True,"network":"same native OpenPNM Network",
         "snapshot":{"binding":"all rate inputs and accepted revision","mode_epoch":True,"trial_eligible":False,
                     "owners":["identity_kind","identity_id","signed_mol_per_s","signed_m3_per_s"],
                     "exchange_f64":"immutable little-endian bytes in pore order"},
         "external_injection_m3_s":0.0,"external_outlet_m3_s":0.0,"temperature":"fixed in time; local array",
         "rate_sign":"positive condensation; negative evaporation","native_solver":"FickianDiffusion",
         "policy":"fresh phase and algorithm per solve; no ordinary checkpoint handoff"})
    if all(v=="PASS" for v in matrix.values()):
        write(OUT/"vapor_residuals.json",{"B05":[r["vapor_balance"] for r in raw["B05"]["details"]["toggles"]],
              "B08_before":raw["B08"]["details"]["before_balance"],
              "B08_after":raw["B08"]["details"]["after_balance"]})
        write(OUT/"event_and_refusal_trace.json",{k:raw[k]["details"] for k in ("B01","B07","B08","B10","B11")})
        write(OUT/"restart_comparison.json",raw["B12"]["details"])
    historical=(PREVIOUS/"limitations.md").read_text(encoding="utf-8")
    (OUT/"limitations.md").write_text(historical + """
## R1b carry-forward
- ML-14 remains paired migration and reservation ambiguity.
- Proposed ML-15 covers the RH = 1 + 1e-12 discrepancy between strict Eq. (16) and the existing Level A tolerance.
- Natural 3D event 74 and the dry-channel 2D contact blocker remain unresolved and were not rerun here.
- V08 hydraulic flux, V11 ambiguous ownership and V12 clock/contact closure remain unresolved.
- Step 13/14 thermal numbering remains unresolved.
- Step 12e.1 reserves ideal_sink, Step 12e.2 reserves injection and comparison, finite resistance follows thermal recoupling, and coupled_channel belongs with later FlowMEX work.
""",encoding="utf-8")
    if all(v=="PASS" for v in matrix.values()):
        render(result)
    evidence=[p for p in OUT.rglob("*") if p.is_file()]
    for path in evidence:
        if path.suffix==".json":
            read(path)
        elif path.suffix==".csv":
            with path.open(newline="",encoding="utf-8") as stream:
                assert list(csv.reader(stream))
        elif path.suffix==".png":
            assert plt.imread(path).size
    replay=read(OUT/"analytical_replay/comparison_matrix.json")
    count={key:sum(row["checks"][key] for row in replay) for key in ("PASS","FAIL","UNSUPPORTED","BLOCKED")}
    ready=all(v=="PASS" for v in matrix.values()) and not count["FAIL"] and not count["BLOCKED"]
    verify_hashes(hashes)
    write(WORK/"protected_comparison.json",{"files":len(hashes),"changed":[],"status":"PASS"})
    final={"baseline_integrity":"PASS","regressions_before":before,"regressions_after":after,
           "analytical_comparison_counts":count,
           "probe_results":matrix,"protected_hashes":{"checked":len(hashes),"changed":0},"production_changes":False,
           "ON_OFF":{"ON":matrix["B01"],"OFF":matrix["B05"],"production_selector":False},
           "solver_policy":{"fresh_native":matrix["B06"],"default_cache_reuse":"DISQUALIFIED" if matrix["B06"]=="PASS" else "UNVERIFIED"},
           "rollback":matrix["B10"],"restart":matrix["B12"],"full_reference_execution":"NOT_RUN",
           "A0_R_production_execution":"NOT_RUN","scientific_acceptance":"REVIEW_REQUIRED",
           "R1c_readiness":"READY_FOR_R1C_BALANCE_DESIGN" if ready else "PARTIAL",
           "artifacts":{str(p.relative_to(ROOT).as_posix()):sha(p) for p in evidence}}
    write(OUT/"final_acceptance.json",final)
    verify_hashes(final["artifacts"])
    print(final["R1c_readiness"],count,matrix)


if __name__=="__main__":
    main()
