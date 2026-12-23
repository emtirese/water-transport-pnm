"""Independent final reference/fixture checks and artifact generation."""
import base64
from contextlib import ExitStack
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import openpnm as op
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from PIL import Image

from step11_baseline import BASE, DEST, baseline, check
from step11_cases import budget, four_identity, native
from test_step9e_independent_audit import independent_components
from openpnm_project.diagnostics.reduced_step11 import PREFIX, run_saved_cluster_mass_balance, load_cluster_mass_balance
from openpnm_project.plotting.reduced_cluster_mass_balance import (
    FIGURE_A, FIGURE_B, display_cluster_mass_balance, plot_analytical_balance,
)
from openpnm_project.steps import reduced_cluster_mass_balance as mb

NAMES = ("structured_openpnm_workflow.ipynb","structured_openpnm_2d_diagnostics.ipynb")
SWITCH = "RUN_STEP11_CLUSTER_MASS_BALANCE_DIAGNOSTIC"


def notebooks():
    for name in NAMES:
        path = ROOT/name
        backup = DEST/("before_"+name)
        if not backup.exists():
            backup.write_bytes(path.read_bytes())
        assert hashlib.sha256(backup.read_bytes()).hexdigest()==baseline()[name]
        original = json.loads(backup.read_text(encoding="utf-8"))
        edited = copy.deepcopy(original)
        section = [c for c in edited["cells"] if c.get("metadata",{}).get("step9bc")]
        md, code = section
        md["source"] += ("\n## Step 11 · Cluster-resolved phase-change mass balance\n\n"
            "Optional post-processing of the accepted reference. Figure 16 reports rates for each active nucleus "
            "and the analytical check of Eq. (18). The liquid inventory stays at its initialized value.\n").splitlines(True)
        is_two = "2d_" in name
        targets = "[reference_dir]" if is_two else "[Path(b['output_dir']) for b in main_bundles]"
        figure = "state_dir" if is_two else "state_dir / 'physics'"
        addition = (
            f"\n{SWITCH} = False\n"
            f"if {SWITCH}:\n"
            "    from openpnm_project.diagnostics.reduced_step11 import run_saved_cluster_mass_balance\n"
            "    step11_synthetic = PROJECT_ROOT / 'outputs/structured_main/manual_reference_case/diagnostics/step11/16b_Cluster_Resolved_Phase_Change_Balance.png'\n"
            f"    for state_dir in {targets}:\n"
            f"        step11_budget = run_saved_cluster_mass_balance(state_dir, enabled=True, show=True, figure_dir={figure}, synthetic_figure=step11_synthetic)\n")
        code["source"] += addition.splitlines(True)
        compile("".join(code["source"]),name,"exec")
        for a,b in zip(original["cells"],edited["cells"]):
            if a.get("metadata",{}).get("step9bc"):
                assert b["source"][:len(a["source"])]==a["source"]
                assert all(a[k]==b[k] for k in a if k!="source")
            else:
                assert a==b
        payload = json.dumps(edited,indent=1,ensure_ascii=False)+"\n"
        if path.read_text(encoding="utf-8") != payload:
            assert json.loads(path.read_text(encoding="utf-8"))==original
            path.write_text(payload,encoding="utf-8")


def analytical_evidence(path):
    inputs = four_identity()
    pn,s = inputs["network"],inputs["state"]
    try:
        result = budget(inputs)
        independent = independent_components(pn,s)
        independent_keys = {frozenset(i for kind,i in group if kind=="p") for group in independent}
        finite = [r for r in result["records"] if r["identity_kind"]=="physical_owner"]
        assert {frozenset(row["interface_ids"]) for row in finite}==independent_keys
        q = inputs["vapor"][mb.RATE]
        expected = {42:(10,6,4),13:(3,7,-4),77:(5,5,0),0:(2,0,2)}
        for row in result["records"]:
            local = [q[p] for p in row["interface_ids"]]
            direct = [math.fsum(max(v,0) for v in local),math.fsum(max(-v,0) for v in local),math.fsum(local)]
            np.testing.assert_allclose(np.array(direct)*1e12,expected[row["identity_id"]],atol=1e-14)
        record = {"coords_m":pn.coords.tolist(),"conns":pn.conns.tolist(),"q":q.tolist(),
                  "through_contacts":pn.conns[s["throat.liquid_connected"]].tolist(),
                  "state":{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in s.items()},
                  "attribution":{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in result["attribution"].items()},
                  **{k:result[k] for k in ("records","domain","provenance","coverage","attribution_residuals")}}
        path.write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf-8")
        return {"expected_pmol_per_s":expected,"actual":result["records"],"domain":result["domain"],
                "residuals":result["attribution_residuals"]}
    finally:
        op.Workspace().close_project(pn.project)


def native_evidence():
    rows = []
    for label, inputs in (("condensation",native(-.3)),("evaporation",native(-.1)),
                          ("two_owners",native(-.1,two_owners=True)),
                          ("no_gas_access",native(-.1,inaccessible=True)),("released",native(-.1,empty=True))):
        pn = inputs["network"]
        try:
            result = budget(inputs)
            x,g = inputs["vapor"][mb.X],inputs["vapor"][mb.G]
            by_pore = [[] for _ in x]
            for t,(a,b) in enumerate(pn.conns):
                flux = float(g[t]*(x[a]-x[b]))
                by_pore[a].append(flux)
                by_pore[b].append(-flux)
            node = list(map(math.fsum,by_pore))
            out = math.fsum(node[p] for p in inputs["boundary"]["channel_pores"])
            net = math.fsum(node[p] for p in np.flatnonzero(result["attribution"]["active"]))
            assert abs(out+net) <= result["vapor_balance"]["tolerance_mol_per_s"]
            rows.append({"case":label,"direct_outlet":out,"direct_net":net,"independent_residual":-out-net,
                         "solver_calls":inputs["vapor"]["solver_call_count"],"records":result["records"],
                         "vapor_balance":result["vapor_balance"],"target_rate":float(result["attribution"]["q"][2])})
        finally:
            op.Workspace().close_project(pn.project)
    return rows


def main():
    before = set(op.Workspace())
    native_rows = native_evidence()
    assert before==set(op.Workspace())
    shared = BASE/"diagnostics/step11"
    shared.mkdir(parents=True,exist_ok=True)
    data = shared/"prescribed_cluster_balance.json"
    cells = []
    references = {}
    shell = InteractiveShell.instance()
    shell.enable_gui = lambda *args:None
    with ExitStack() as stack:
        spies = {name:stack.enter_context(patch.object(getattr(op.algorithms,name),"run",
                    side_effect=AssertionError(f"Unexpected {name} invocation")))
                 for name in ("FickianDiffusion","FourierConduction","InvasionPercolation")}
        analytical = analytical_evidence(data)
        fig_b = plot_analytical_balance(json.loads(data.read_text(encoding="utf-8")),shared)
        for dimension, folder, figures, count, rate in (
            ("3d",BASE,BASE/"physics",746,3.1430163066326194e-8),
            ("2d",BASE/"diagnostics_2d/reference",BASE/"diagnostics_2d/reference",30,7.076009716067325e-10),
        ):
            summary, fig_a = run_saved_cluster_mass_balance(folder,enabled=True,figure_dir=figures)
            second, arrays = load_cluster_mass_balance(folder)
            assert second==summary
            with np.load(folder/"reduced_physical_liquid_diagnostic_fields.npz") as old:
                original = old["vapor/"+mb.RATE]
                original_active = old["vapor/"+mb.ACTIVE]
                np.testing.assert_array_equal(original,arrays["q"])
                np.testing.assert_array_equal(original_active,arrays["active"])
                np.testing.assert_array_equal(old["vapor/"+mb.PROSPECTIVE][original_active],arrays["identity_id"][original_active])
            assert summary["active_nucleus_count"]==count and summary["physical_cluster_count"]==0
            assert summary["inventory"]["total_liquid_volume_m3"]==0
            assert abs(math.fsum(original[original_active])-rate)<=summary["aggregation_tolerance_mol_per_s"]
            assert summary["domain"]["net_mol_per_s"]==math.fsum(original[original_active])
            assert all(summary["reference_architecture"][k]==0 for k in ("pending_event_count","claim_count","outward_candidate_count","elapsed_time_s"))
            for row in summary["layers"]:
                mask = original_active & (arrays["coords"][:,2]==row["z_m"])
                assert row["count"]==mask.sum() and row["net_mol_per_s"]==math.fsum(original[mask])
            shell.user_ns.update(summary=summary,figure_a=fig_a,figure_b=fig_b,display_cluster_mass_balance=display_cluster_mass_balance)
            with capture_output(display=True) as captured:
                run = shell.run_cell("display_cluster_mass_balance(summary, figure_a, figure_b)",store_history=False)
            if run.error_in_exec:
                raise run.error_in_exec
            outputs = [{"output_type":"display_data","data":o.data,"metadata":o.metadata} for o in captured.outputs]
            pngs = [o["data"]["image/png"] for o in outputs if "image/png" in o["data"]]
            assert [base64.b64decode(image) for image in pngs]==[p.read_bytes() for p in (fig_a,fig_b)]
            cells.extend([{"cell_type":"markdown","metadata":{},"source":[f"## {dimension.upper()} saved reference\n"]},
                          {"cell_type":"code","metadata":{},"execution_count":len(cells)//2+1,
                           "source":["display_cluster_mass_balance(summary, figure_a, figure_b)\n"],"outputs":outputs}])
            with Image.open(fig_a) as image:
                image.resize((1000,round(image.height*1000/image.width))).save(DEST/f"review_{dimension}.png")
            references[dimension] = {**summary,"figure":str(fig_a.relative_to(ROOT)),
                                     "independent_exact_rate_array_and_layer_sums":True}
        with Image.open(fig_b) as image:
            image.resize((1000,round(image.height*1000/image.width))).save(DEST/"review_16b.png")
    assert before==set(op.Workspace())
    assert all(spy.call_count==0 for spy in spies.values())
    (ROOT/"docs/STEP11_NOTEBOOK_EVIDENCE.ipynb").write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata={},cells=cells),indent=1),encoding="utf-8")
    notebooks()
    record = {"status":"PASS","native_fixtures":native_rows,"analytical":analytical,
              "references":references,"inline_pngs":4,"figure_b":str(fig_b.relative_to(ROOT)),
              "saved_path_solver_calls":{k:v.call_count for k,v in spies.items()},"protected":check()}
    (DEST/"output_verification.json").write_text(json.dumps(record,indent=2,allow_nan=False),encoding="utf-8")
    print("PASS: analytical + native fixtures, both saved references, validated reload, four inline PNGs")
    print(record["protected"])


if __name__=="__main__":
    main()

