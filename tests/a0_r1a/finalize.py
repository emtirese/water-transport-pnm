"""Publish the scoped inventory and seal evidence after protected checks."""
import csv
import shutil
import subprocess
from pathlib import Path

from gate import OUT,PAPER,ROOT,WORK,baseline,git,verify_hashes
from inventory import tables
from render import render
from step12c_baseline import read,sha,write

LIMITS = """# A0-R1a limitations and roadmap crosswalk

| Existing ID | Type | Current evidence and gate |
|---|---|---|
| ML-01 | Boundary assumption | Reference Approach A ranks capillary entries without applied displacement pressure. Keep the 20 kPa experiment separate. |
| ML-02 | Physical calibration | Water-side 60° remains provisional. Archived ordering controls at 45°, 60° and 75° are evidence about ranking only. |
| ML-03 | Physical and numerical | Directional interrupted withdrawal works in the supported loop. Before a positive interval, refresh ownership/rates if the onset changes gas connectivity. |
| ML-04 | Physical/model closure | Interrupted bridge onset can expose an equilibrium node without unique ownership. Safe refusal is verified, and physical advance is unsupported. |
| ML-05 | Physical/model closure | Multiple gas-entry mouths may be ambiguous. No competing-contact closure selected. |
| ML-06 | Architecture and physics | Concurrent growing/shrinking owners competing at contact are refused without same-time arbitration. |
| ML-07 | Physical/model closure | A full–full remaining gas gap can be blocked by Level A despite residual gas. Level B remains experimental. |
| ML-08 | Deferred policy | Level 0 closed. Planned 12e.1 ideal_sink. Finite resistance after signed heat recoupling, and coupled channel later with FlowMEX. Breakthrough is a connectivity finding, not an outlet-rate calculation. |
| ML-09 | Deferred physics | The signed event driver holds temperature fixed. Upstream reduced predictor/corrector latent heat is already implemented, but does not refresh on accepted capillary events. |
| ML-10 | Physical calibration | Route A geometry and wettability remain uncalibrated. |
| ML-11 | Physical/model closure | Both archived blockers leave an attached liquid parcel on the other side of a withdrawing full-source pore. Preserve current refusal. |
| ML-12 | Numerical/model consequence | V12 reports +208.333 and −125 pmol/s on prescribed endpoint states. A sub-clock refill estimate and sign flip do not verify autonomous cycling. |
| ML-13 | Storage and contact | Positive subthreshold volume is conserved. Its presence does not establish hydraulic support. |

The brief proposed ML-14 for the small activation-tolerance discrepancy. The Step 10e-fix-pre3 register already uses ML-14 for paired migration and reservation ambiguity. Retain both historical meanings separately without consuming a second ID. The A0-R1a activation observation remains **proposed, unassigned**. Strict Eq. (16) flags RH = 1 + 1e−12, while a cold-start complementarity solve leaves the pore inactive at a deficit below the existing X_B tolerance.

The current Step 10 technical handover calls event latent-heat feedback Step 13. The parallel global/groove plan uses Step 13 for verified GDL-only outer coupling and Step 14 for non-isothermal feedback. R1a changes neither numbering scheme. Confirm the controlling roadmap before planning post-12e thermal and finite-resistance work. This does not affect the R1b architecture audit.
"""

CURRENT = """flowchart LR
A[Accepted parent] --> B[Project active set and BC mapping] --> C[Native FickianDiffusion]
C --> D[Owner Eq17/18 ledger] --> E[Select events / common time] --> F[Stage scratch]
F --> G[Audit and refresh]
G -- Pass --> H[Save and validate child checkpoint] --> A
F -- Unsupported --> R[Refuse / keep accepted parent]
G -- Fail --> R
classDef native fill:#d9ebf5
classDef project fill:#deeee3
classDef unresolved fill:#f5ddd9
class C native
class A,B,D,E,F,G,H project
class R unresolved
"""

PROPOSED = """flowchart LR
N[Shared OpenPNM network and phase properties] --> S[Native vapor solve]
S --> O[Project signed Eq16–18 owner ledger] --> T[Project transaction]
T --> A[One accepted state and revision]
A --> S
U[Unresolved directional contact closure] --> T
D[Deferred injection, outlet, thermal refresh] -.-> T
classDef native fill:#d9ebf5
classDef project fill:#deeee3
classDef unresolved fill:#f5ddd9
classDef deferred fill:#e7e9ed
class N,S native
class O,T,A project
class U unresolved
class D deferred
"""


def publish():
    probes = read(OUT/"probe_results.json")
    assert set(probes)=={f"P{i:02}" for i in range(1,7)}
    assert all(x["status"]=="PASS" for x in probes.values())
    counts = tables()
    for name,value in (("limitations.md",LIMITS),("current_level_a_execution.mmd",CURRENT),
                       ("conceptual_shared_workflow.mmd",PROPOSED)):
        with (OUT/name).open("x",encoding="utf-8") as file:
            file.write(value)
    shutil.copyfile(Path(__file__).with_name("render.py"),OUT/"diagram_source.py")
    render()
    for name,count in (("reuse_inventory.csv",31),("equation_test_trace.csv",12),("state_ownership.csv",10)):
        with (OUT/name).open(encoding="utf-8",newline="") as file:
            assert len(list(csv.DictReader(file)))==count
    print(dict(counts),flush=True)


def seal():
    probes = read(OUT/"probe_results.json")
    assert all(x["status"]=="PASS" for x in probes.values())
    before,after = (read(WORK/f"regressions_{label}.json") for label in ("before","after"))
    assert before["tests"]==before["passed"]==after["tests"]==after["passed"]==149
    hashes = read(WORK/"protected_initial.json")
    verify_hashes(hashes)
    asserted = baseline()
    env = read(WORK/"environment.json")
    assert env["head"]==git("rev-parse","HEAD")[0]
    if env["paper_sha256"]:
        assert sha(PAPER)==env["paper_sha256"]
    diff = subprocess.run(["git","diff","--check"],cwd=ROOT,text=True,capture_output=True,check=True)
    write(WORK/"protected_comparison.json",{"count":len(hashes),"changed":[],"diff_check_exit":diff.returncode,
         "initial_manifest_sha256":sha(WORK/"protected_initial.json"),"after_status":git("status","--short","--untracked-files=all")})
    report = ROOT/"docs/A0_R1A_OPENPNM_REUSE_ASSESSMENT.md"
    assert report.is_file()
    with (OUT/"reuse_inventory.csv").open(newline="",encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    from collections import Counter
    files = [report,*[p for p in OUT.rglob("*") if p.is_file() and p!=OUT/"final_acceptance.json"],
             *(ROOT/"tests/a0_r1a").glob("*.*")]
    write(OUT/"final_acceptance.json",{"inventory_complete":True,"inventory_rows":len(rows),
         "dispositions":dict(Counter(row["disposition"] for row in rows)),"baseline":asserted,
         "before":before,"after":after,"probes":{k:x["status"] for k,x in probes.items()},
         "protected_files":len(hashes),"git_diff_check":diff.returncode,
         "outstanding_science":["interrupted source wet-mouth support and unique interface attribution",
                                 "activation tolerance near saturation and short-clock endpoint risk","outlet/thermal roadmap numbering"],
         "R1b":"READY_FOR_ARCHITECTURE_ASSESSMENT","A0-R":"NOT_RUN","production_changes":"NONE",
         "scientific_acceptance":"PENDING","artifacts":{p.relative_to(ROOT).as_posix():sha(p) for p in files}})
    print(f"{len(rows)} inventory rows, 6 probes PASS, 149/149 both runs, {len(hashes)} protected hashes",flush=True)


if __name__=="__main__":
    import sys
    {"publish":publish,"seal":seal}[sys.argv[1]]()
