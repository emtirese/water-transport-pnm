"""Execute and audit the isolated investigation with guarded native solve counts."""
from collections import Counter
from contextlib import ExitStack
import math
import sys
import time
from unittest.mock import patch

from step12c_pre_baseline import ROOT, DEST, check, write
sys.path.insert(0,str(ROOT))

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import reduced_step12c_pre as diag
from test_step12c_pre import check_sweep


def analytical_sensitivity():
    rows = []
    for partition in ("throat","access"):
        data = diag.load_comparison(diag.OUTPUT/"synthetic/comparison.json")["cases"]
        sweep = [row for row in data if row["label"].startswith(partition+"_+1_")]
        for row in [r for r in data if r["label"].startswith(("access_","throat_"))]:
            check_sweep(row)
        onset, near0, middle, near1, end = [sweep[i] for i in (0,1,5,-2,-1)]
        assert middle["saturation"]==.5
        ri,rt,rj = onset["resistances_source_throat_target_s_per_mol"]
        external = 1/onset["dry_g"][1]
        q_a = onset["models"]["A"]["source_owner_net_mol_per_s"]
        q_b_half = middle["models"]["B"]["source_owner_net_mol_per_s"]
        delta = onset["models"]["A"]["comparison_exchange_potential"]-onset["boundary"]["channel_log_xb"]
        right_onset = delta/(external+rt+rj)
        left_completion = delta/(external+rj)
        t_A = onset["models"]["A"]["forecast"]["seconds"]
        # Isolated comparison only: integral from S=0+ to 1- of
        # V_t*(R_ext + R_j + (1-S)*R_t)/(delta*M/rho).
        capacity = onset["state"]["throat.liquid_capacity"][0]
        factor = onset["molar_mass_kg_per_mol"]/onset["density_kg_per_m3"]
        t_B_integral = capacity*(external+rj+.5*rt)/(delta*factor)
        q_complete = end["models"]["A"]["source_owner_net_mol_per_s"]
        rows.append({"partition":partition,"A_q_mol_per_s":q_a,"B_right_0_mol_per_s":right_onset,
                     "B_near_0_mol_per_s":near0["models"]["B"]["source_owner_net_mol_per_s"],
                     "B_half_mol_per_s":q_b_half,"B_left_1_mol_per_s":left_completion,
                     "B_near_1_mol_per_s":near1["models"]["B"]["source_owner_net_mol_per_s"],
                     "exact_full_mol_per_s":q_complete,"onset_flux_jump_mol_per_s":right_onset-q_a,
                     "completion_flux_jump_mol_per_s":q_complete-left_completion,
                     "A_frozen_entire_stage_s":t_A,"B_analytical_integral_s":t_B_integral,
                     "B_at_half_remaining_stage_forecast_s":middle["models"]["B"]["forecast"]["seconds"]})
    return rows


def main():
    before = set(op.Workspace())
    calls = Counter()
    active = {"model":None}
    original = op.algorithms.FickianDiffusion.run

    def counted(self,*args,**kwargs):
        if active["model"] is None:
            raise AssertionError("Unexpected native solve outside the comparison")
        calls[active["model"]] += 1
        return original(self,*args,**kwargs)

    def label(model, function):
        def run(*a,**kw):
            old = active["model"]
            active["model"] = model
            try:
                return function(*a,**kw)
            finally:
                active["model"] = old
        return run

    start = time.perf_counter()
    with ExitStack() as stack:
        stack.enter_context(patch.object(op.algorithms.FickianDiffusion,"run",counted))
        heat = stack.enter_context(patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError))
        ip = stack.enter_context(patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError))
        stack.enter_context(patch.object(diag,"_original_solution",label("A",diag._original_solution)))
        stack.enter_context(patch.object(diag,"solve_augmented",label("B",diag.solve_augmented)))
        import openpnm_project.diagnostics.reduced_step12ab as previous
        advance = stack.enter_context(patch.object(previous,"advance_initial_liquid_once",side_effect=AssertionError))
        archives = diag.run_comparison(enabled=True)
        measured = dict(calls)
        archive_sensitivity = analytical_sensitivity()
        reports = {}
        for folder,path in archives.items():
            data = diag.load_comparison(path)
            solutions = [s for row in data["cases"] for s in row["models"].values() if s["status"]=="supported"]
            reports[folder] = {
                "path":path.relative_to(ROOT).as_posix(),"cases":len(data["cases"]),"supported_model_rows":len(solutions),
                "blocked":{r["label"]:{k:s["reason"] for k,s in r["models"].items() if s["status"]=="blocked"}
                           for r in data["cases"] if any(s["status"]=="blocked" for s in r["models"].values())},
                "worst_domain_residual_mol_per_s":max((abs(s["audit"]["vapor_residual"]) for s in solutions),default=None),
                "worst_nodal_residual_mol_per_s":max((s["audit"]["max_nodal_residual"] for s in solutions),default=None),
                "minimum_rate_tolerance_mol_per_s":min((s["audit"]["rate_tolerance"] for s in solutions),default=None),
                "worst_identity_residual_mol_per_s":max((abs(s["identity_residual_mol_per_s"]) for s in solutions),default=None),
                "archive_fingerprint":data["fingerprint"],"reference_status":data["metadata"]["reference_status"]}
            if folder.startswith("reference") and data["cases"]:
                input_ref = data["metadata"]
                wanted = (7097,6210,7098,"new_pore_invasion") if folder=="reference_3d" else (
                           301,851,281,"cluster_connection")
                candidate = input_ref["candidate"]
                assert tuple(candidate[k] for k in ("source_pore_id","candidate_throat_id","target_pore_id","event_type"))==wanted
                assert math.isclose(input_ref["archived_dry_g"],input_ref["reconstructed_dry_g"],rel_tol=1e-12)
                reports[folder]["reference"] = {k:v for k,v in input_ref.items() if k not in ("body_obligations_forecasts",)}
        assert dict(calls)==measured and heat.call_count==ip.call_count==advance.call_count==0
    assert set(op.Workspace())==before
    protection = check()
    evidence = {"reports":reports,"synthetic_analytical_sensitivity":archive_sensitivity,
                "solver_calls":{"A":calls["A"],"B_including_thermal":calls["B"],"Fourier":0,"IP":0,"advancement":0,"reload":0},
                "protection":protection,"workspace_clean":True,"seconds":time.perf_counter()-start}
    write(DEST/"numerical_verification.json",evidence)
    print("Verified cases:",{k:v["cases"] for k,v in reports.items()}, "native calls:",dict(calls))
    print("Reference status:",{k:v["reference_status"] for k,v in reports.items() if k.startswith("reference")})
    print("Prescribed endpoint and integral oracles:",archive_sensitivity)


if __name__=="__main__":
    main()

