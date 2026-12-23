"""Execute each accepted reference once and independently audit its results."""
from contextlib import ExitStack
from decimal import Decimal, localcontext
import math
import sys
import time
from unittest.mock import patch

from step12ab_baseline import ROOT, BASE, DEST, check, write, read

sys.path.insert(0,str(ROOT))
import numpy as np
import openpnm as op

from verify_step12a_gate import oracle
from test_step9e_independent_audit import independent_components
from openpnm_project.diagnostics import reduced_step12ab as diag
from openpnm_project.diagnostics.reduced_step12a import initial_timing_inputs
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_event_timing import evaluate_event_timing


def audit_initial(inputs,summary, arrays,dimension):
    s = inputs["state"]
    pq = np.flatnonzero(arrays["active"])
    count = (7200,20220,4260,746,15978) if dimension=="3d" else (600,1150,322,30,1055)
    assert (inputs["network"].Np,inputs["network"].Nt,s["initial_nucleus_count"],len(pq),
            int(s["throat.evolution_eligible"].sum()))==count
    assert (arrays["q"][pq]>0).all() and s["throat.gas_accessible"].all()
    assert np.count_nonzero(s["pore.initial_nucleation_site"] & ~arrays["active"])==count[2]-count[3]
    assert np.count_nonzero(arrays["active"] & ~s["pore.initial_nucleation_site"])==0
    assert s["elapsed_time_s"]==0 and s["physical_cluster_count"]==0
    assert not (s["pore.liquid_volume"].any() or s["throat.liquid_volume"].any() or s["pore.outward_growth_ready"].any())
    totals = (math.fsum(s["pore.liquid_capacity"]),math.fsum(s["throat.liquid_capacity"]),
              math.fsum(s["pore.liquid_capacity"][pq]),math.fsum(arrays["q"][pq]))
    expected = (2.8554133999846134e-11,1.9399455728369385e-11,2.5992527641234403e-12,3.1430163066326194e-8) if dimension=="3d" else (
                9.380745398136670e-13,6.710534555074959e-13,4.690372699068333e-14,7.076009716067325e-10)
    np.testing.assert_allclose(totals,expected,rtol=1e-14,atol=0)
    return dict(pore_count=count[0],throat_count=count[1],initial_nuclei=count[2],active=count[3],
                eligible_throats=count[4],pore_capacity_m3=totals[0],throat_capacity_m3=totals[1],
                active_capacity_m3=totals[2],independent_q_sum_mol_per_s=totals[3])


def check_references():
    records = {}
    saved_projects = set(op.Workspace())
    gate = read(DEST/"step12a_gate.json")
    assert gate["status"]=="PASS" and gate["advancement_module_absent"]
    for dim,folder in (("3d",BASE),("2d",BASE/"diagnostics_2d/reference")):
        start = time.perf_counter()
        counts = {"advance":0,"before_refresh_vapor":0,"refresh_vapor":0,"heat":0,"ip":0}
        phase = {"refresh":False}
        actual_run = op.algorithms.FickianDiffusion.run
        actual_refresh = diag.refresh_first_event
        actual_advance = diag.advance_initial_liquid_once

        def vapor(self,*a,**kw):
            counts["refresh_vapor" if phase["refresh"] else "before_refresh_vapor"] += 1
            if not phase["refresh"]:
                raise AssertionError("Unexpected Fickian solve outside refresh")
            return actual_run(self,*a,**kw)

        def refresh(*a,**kw):
            phase["refresh"] = True
            try:
                return actual_refresh(*a,**kw)
            finally:
                phase["refresh"] = False

        def advance(*a,**kw):
            counts["advance"] += 1
            return actual_advance(*a,**kw)

        with ExitStack() as stack:
            heat = stack.enter_context(patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError))
            ip = stack.enter_context(patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError))
            stack.enter_context(patch.object(op.algorithms.FickianDiffusion,"run",vapor))
            stack.enter_context(patch.object(diag,"refresh_first_event",refresh))
            stack.enter_context(patch.object(diag,"advance_initial_liquid_once",advance))
            result = diag.execute_first_reference_event(folder)
            out = diag.export_first_reference_event(result,folder)
            saved = diag.load_first_reference_event(folder)
            assert counts["advance"]==1 and counts["before_refresh_vapor"]==heat.call_count==ip.call_count==0
        assert saved_projects==set(op.Workspace())
        tx, state, refresh_result = result["transaction"],saved["state"],result["refresh"]
        with initial_timing_inputs(folder) as (inputs,initial,arrays):
            initial_verified = audit_initial(inputs,initial,arrays,dim)
            dt = state["elapsed_time_s"]
            exact = oracle(inputs,arrays,initial)
            smallest = min(exact.values())
            assert float(smallest)==dt==gate["reference_oracle"][dim]["minimum_s"]
            mass_factor = initial["water_molar_mass_kg_per_mol"]/initial["water_density_kg_per_m3"]
            exact_local = np.zeros(inputs["network"].Np)
            with localcontext() as ctx:
                ctx.prec = 100
                for p in exact:
                    exact_local[p] = float(Decimal.from_float(float(arrays["q"][p]*mass_factor))*smallest)
            vol = state["pore.liquid_volume"]
            assert np.array_equal(vol>0,arrays["active"])
            np.testing.assert_allclose(vol,exact_local,rtol=8*np.finfo(float).eps,atol=0)
            assert set(np.flatnonzero(state["pore.full"]))=={p for p,t in exact.items() if t==smallest}
            assert not state["throat.liquid_volume"].any() and not state["throat.endpoint_contact"].any()
            assert np.unique(arrays["coords"][vol>0,2]*1e6).size==1
            assert np.isclose(arrays["coords"][vol>0,2].min()*1e6,60 if dim=="3d" else 24)
            if dim=="2d":
                np.testing.assert_allclose(state["pore.liquid_saturation"][arrays["active"]],
                    arrays["q"][arrays["active"]]/arrays["q"].max(),rtol=8*np.finfo(float).eps,atol=0)
                assert abs(math.fsum(vol)*1e15-28.9293)<1e-4
            groups = independent_components(inputs["network"],state)
            assert len(groups)==len(tx["lineage"]) and all(len(group)==1 for group in groups)
            assert len({c["id"] for c in tx["claims"]})==len(tx["claims"])==tx["unfinished_count"]
            assert len(tx["events"])==len(groups)==tx["completed_count"]+tx["unfinished_count"]
            for e in tx["events"]:
                p = e["target_pore_id"]
                assert e["pore_deficit_m3"]==state["pore.liquid_capacity"][p]-vol[p]
                assert e["owner_id"]==state["pore.liquid_owner_id"][p]
            try:
                evaluate_event_timing(**{**inputs,"state":state})
            except ValueError as exc:
                assert "fingerprint" in str(exc)
            else:
                raise AssertionError("Old rates bound to the committed snapshot")
            if refresh_result["status"]=="converged":
                v = refresh_result["vapor"]
                x = v[mb.X]
                nodes = [[] for _ in x]
                for i,(a,b) in enumerate(result["conns"]):
                    flux = float(v[mb.G][i]*(x[a]-x[b]))
                    nodes[a].append(flux)
                    nodes[b].append(-flux)
                channel = inputs["boundary"]["channel_pores"]
                net = math.fsum(float(q) for q in v[mb.RATE])
                direct = math.fsum((math.fsum(inputs["boundary"]["bottom_rates"]),
                                    -math.fsum(math.fsum(nodes[p]) for p in channel),-net))
                assert abs(direct)<=refresh_result["budget"]["vapor_balance"]["tolerance_mol_per_s"]
                assert counts["refresh_vapor"]==refresh_result["fickian_solves"]
            else:
                direct = None
        records[dim] = {
            "initial_verified":initial_verified,"case":str(folder.relative_to(ROOT)),"export":str(out.relative_to(ROOT)),
            "solver_counts":counts,"duration_s":time.perf_counter()-start,"transaction_id":tx["transaction_id"],
            "dt_s":dt,"completed":tx["completed_count"],"unfinished":tx["unfinished_count"],
            "owners":state["physical_cluster_count"],"claims":len(tx["claims"]),"gas_open":saved["summary"]["gas_open_after"],
            "candidate_count":result["candidate_count"],"independent_local_max_error_m3":float(np.max(np.abs(vol-exact_local))),
            "oracle_volume_m3":math.fsum(exact_local),"ledger":saved["ledger"],"refresh_status":refresh_result["status"],
            "refresh_negative_count":len(refresh_result.get("negative_identities",[])),
            "refresh_independent_residual_mol_per_s":direct,
            "refresh_reason":refresh_result.get("reason"),
            "refresh_budget":refresh_result["budget"]["domain"] if refresh_result["status"]=="converged" else None,
            "next_growth_status":refresh_result["next_growth_status"]}
        print(dim, "one advance",dt,math.fsum(vol),refresh_result["status"],refresh_result.get("reason"),flush=True)
    write(DEST/"reference_verification.json",{"references":records,"protection":check()})
    return 0 if all(r["refresh_status"]=="converged" for r in records.values()) else 1


if __name__=="__main__":
    sys.exit(check_references())

