"""Execute a first-event reference explicitly, then refresh fixed-T rates."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .reduced_step12a import initial_timing_inputs
from ..steps import reduced_cluster_mass_balance as mb
from ..steps.reduced_event_timing import evaluate_event_timing
from ..steps.reduced_event_volume import event_revision as plan_event_revision
from ..steps.reduced_initial_liquid_accumulation import advance_initial_liquid_once, initial_pore_increments, inventory_ledger
from ..steps.reduced_liquid_ownership import interface_ownership, validate_evolution_state, state_revision
from ..steps.reduced_pending_events import pending_from_json, pending_to_json
from ..steps.reduced_physical_vapor import solve_physical_vapor_diagnostic
from ..steps.reduced_invasion_candidates import select_reduced_invasion_candidates


def refresh_first_event(transaction, inputs):
    """Produce a rate-side revision, preserving the committed event revision."""
    pn, cap, parent = (inputs[k] for k in ("network","capillary","vapor"))
    committed = transaction["state"]
    state = copy.deepcopy(committed)
    if not inputs["state"]["throat.gas_accessible"].all():
        raise ValueError("Initial all-gas topology required to recover archived dry conductance")
    dry = parent[mb.G]
    ownership = interface_ownership(pn,state,cap,dry)
    solved = solve_physical_vapor_diagnostic(
        pn,state,dry_conductance=dry,saturation_log_xb=parent[mb.XS],
        initial_active_mask=state[mb.ACTIVE],interface_ownership=ownership,**inputs["boundary"])
    for key in ("pore.temperature_k","pore.pressure_pa"):
        if key in parent:
            solved[key] = parent[key].copy()
    # The vapor active set is a rate-side view. Its revision may differ if a
    # prospective constraint changes; the committed pending claims stay bound
    # to the physical snapshot and are never silently reissued.
    state[mb.ACTIVE] = solved[mb.ACTIVE].copy()
    state["pore.prospective_nucleus_id"] = solved[mb.PROSPECTIVE].copy()
    state["revision"] = state_revision(pn,state)
    provenance = {"kind":"controlled_native","purpose":"post_first_event_fixed_temperature_refresh",
                  "parent_fingerprint":inputs["fingerprint"],"transaction_id":transaction["transaction_id"],
                  "committed_state_revision":committed["revision"],"initial_provenance":inputs["provenance"],
                  "water_density_kg_per_m3":inputs["water_density_kg_per_m3"]}
    fingerprint = mb.snapshot_fingerprint(pn,state,solved,inputs["boundary"],provenance)
    rate = mb.evaluate_cluster_mass_balance(pn,state,solved,cap,boundary=inputs["boundary"],provenance=provenance,
                  fingerprint=fingerprint,water_density_kg_per_m3=inputs["water_density_kg_per_m3"])
    for key in ("pore.liquid_volume","throat.liquid_volume","pore.liquid_owner_id","throat.liquid_owner_id"):
        np.testing.assert_array_equal(state[key],committed[key])
    assert state["elapsed_time_s"]==committed["elapsed_time_s"]
    negative = [r for r in rate["records"] if r["net_mol_per_s"]<0]
    return {"status":"converged","next_growth_status":"blocked_negative_rate" if negative else "requires_later_scheduler",
            "negative_identities":negative,"rate_revision":state["revision"],"fingerprint":fingerprint,
            "state":state,"vapor":solved,"budget":rate,
            "fickian_solves":solved["solver_call_count"],"provenance":provenance}


def execute_first_reference_event(folder):
    """Explicit one-event execution. Archive files remain read-only."""
    with initial_timing_inputs(folder) as (inputs, initial, arrays):
        pn = inputs["network"]
        plan = evaluate_event_timing(**inputs)
        transaction = advance_initial_liquid_once(plan,**inputs)
        claim_text = pending_to_json(transaction["events"])
        before = transaction["state"]["revision"]
        candidates = select_reduced_invasion_candidates(pn,transaction["state"],inputs["capillary"],
                                                        pending_events=transaction["events"])
        try:
            refresh = refresh_first_event(transaction,inputs)
        except (ValueError,RuntimeError) as exc:
            refresh = {"status":"blocked","next_growth_status":"blocked_invalid_refresh",
                       "reason":str(exc),"history":getattr(exc,"history",[])}
        assert transaction["state"]["revision"]==before and pending_to_json(transaction["events"])==claim_text
        return {"plan":plan,"transaction":transaction,"refresh":refresh,"coords":pn.coords.copy(),
                "conns":pn.conns.copy(),"initial":initial,"initial_q":arrays["q"].copy(),
                "source_paths":initial["provenance"]["source_hashes"],
                "candidate_count":candidates["selected_candidate_count"],"candidate_records":candidates["records"]}

PREFIX = "reduced_step12ab"
FOLDER = "step12ab_first_event"


def _write(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path, rows):
    import csv

    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _metadata(bundle):
    return {k:v for k,v in bundle.items() if not isinstance(v,np.ndarray)}


def export_first_reference_event(result, folder):
    """Write a separate namespace for the committed state and refresh evidence."""
    folder = Path(folder)/FOLDER
    folder.mkdir(parents=True,exist_ok=True)
    tx, plan, refresh = (result[k] for k in ("transaction","plan","refresh"))
    state, ledger = tx["state"], tx["ledger"]
    _write(folder/"reduced_event_timing_summary.json",plan)
    _csv(folder/"reduced_event_timing.csv",plan["rows"])
    _write(folder/f"{PREFIX}_state.json",_metadata(state))
    _write(folder/f"{PREFIX}_conservation.json",ledger)
    _csv(folder/f"{PREFIX}_layers.csv",ledger["layers"])
    _csv(folder/f"{PREFIX}_owner_lineage.csv",tx["lineage"])
    (folder/f"{PREFIX}_pending_events.json").write_text(pending_to_json(tx["events"]),encoding="utf-8")
    fields = {"pore.coords":result["coords"],"throat.conns":result["conns"],"initial_q":result["initial_q"],
              **{"state/"+k:v for k,v in state.items() if isinstance(v,np.ndarray)}}
    for element in ("pore","throat"):
        vol, cap = (state[f"{element}.{name}"] for name in ("liquid_volume","liquid_capacity"))
        rows = []
        origins = {item["pore_id"]:item for item in tx["lineage"]} if element=="pore" else {}
        for i in range(len(cap)):
            geometry = (dict(zip(("x_m","y_m","z_m"),result["coords"][i])) if element=="pore" else
                        dict(zip(("pore_i","pore_j"),result["conns"][i])))
            row = {"element_id":i,**geometry,"before_m3":0.0,"after_m3":vol[i],"increment_m3":vol[i],
                   "capacity_m3":cap[i],"remaining_deficit_m3":cap[i]-vol[i],
                   "saturation":state[f"{element}.liquid_saturation"][i],
                   "owner_id":state[f"{element}.liquid_owner_id"][i],"eligible":state[f"{element}.evolution_eligible"][i],
                   "full":state[f"{element}.full"][i]}
            if element=="pore":
                row.update(nucleus_id=origins.get(i,{}).get("nucleus_id"), event_id=origins.get(i,{}).get("event_id"),
                           outward_growth_ready=state["pore.outward_growth_ready"][i])
            else:
                row.update(contact_i=state["throat.endpoint_contact"][i,0],contact_j=state["throat.endpoint_contact"][i,1],
                           gas_accessible=state["throat.gas_accessible"][i])
            rows.append(row)
        _csv(folder/f"{PREFIX}_{element}s.csv",rows)
    refresh_meta = {k:v for k,v in refresh.items() if k not in ("vapor","state","budget")}
    if refresh["status"]=="converged":
        refresh_meta.update(vapor=_metadata(refresh["vapor"]),state=_metadata(refresh["state"]),
                            budget={k:v for k,v in refresh["budget"].items() if k!="attribution"})
        for schema in ("state","vapor"):
            fields.update({"refresh/"+schema+"/"+k:v for k,v in refresh[schema].items() if isinstance(v,np.ndarray)})
    _write(folder/f"{PREFIX}_refreshed_rates.json",refresh_meta)
    np.savez_compressed(folder/f"{PREFIX}_fields.npz",**fields)
    summary = {k:v for k,v in tx.items() if k not in ("state","ledger","lineage","events","claims")}
    summary.update(state_revision=state["revision"],initial_time_s=0.0,elapsed_time_s=state["elapsed_time_s"],
                   physical_cluster_count=state["physical_cluster_count"],claims=tx["claims"],
                   gas_open_before=len(result["conns"]),gas_open_after=int(state["throat.gas_accessible"].sum()),
                   candidate_count=result["candidate_count"],candidate_records=result["candidate_records"],
                   initial_source_hashes=result["source_paths"],refresh_status=refresh["status"],
                   next_growth_status=refresh["next_growth_status"],
                   initial_stationary_solver_calls=result["initial"]["original_solver_calls"],
                   new_solver_calls={"heat":0,"ip":0,"before_refresh_vapor":0,"refresh_vapor":refresh.get("fickian_solves")},
                   files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())
                          if p.is_file() and p.name!=f"{PREFIX}_summary.json"})
    _write(folder/f"{PREFIX}_summary.json",summary)
    return folder


def _assert_same_fields(a,b,keys):
    for key in keys:
        np.testing.assert_array_equal(a[key],b[key],err_msg=key)


def load_first_reference_event(case_dir):
    """Revalidate a saved first interval and optional refreshed rates without solving."""
    folder = Path(case_dir)/FOLDER
    summary = _read(folder/f"{PREFIX}_summary.json")
    for name,digest in summary["files"].items():
        if Path(name).name!=name or hashlib.sha256((folder/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Stale or changed Step 12 export {name}")
    plan = _read(folder/"reduced_event_timing_summary.json")
    state_meta = _read(folder/f"{PREFIX}_state.json")
    refresh = _read(folder/f"{PREFIX}_refreshed_rates.json")
    ledger = _read(folder/f"{PREFIX}_conservation.json")
    with np.load(folder/f"{PREFIX}_fields.npz",allow_pickle=False) as data:
        arrays = {k:data[k] for k in data.files}
    state = {**state_meta,**{k[6:]:v for k,v in arrays.items() if k.startswith("state/")}}
    with initial_timing_inputs(case_dir) as (inputs,initial,initial_arrays):
        pn, cap, parent = (inputs[k] for k in ("network","capillary","state"))
        txid = hashlib.sha256(json.dumps(plan,sort_keys=True,allow_nan=False).encode()).hexdigest()
        if (summary["schema"]!="reduced_initial_liquid_accumulation_v1" or plan!=evaluate_event_timing(**inputs)
            or summary["initial_source_hashes"]!=initial["provenance"]["source_hashes"]
            or summary["parent_rate_fingerprint"]!=inputs["fingerprint"] or txid!=summary["transaction_id"]
            or summary["parent_state_revision"]!=parent["revision"]
            or summary["state_revision"]!=state["revision"] or summary["physical_advancement_count"]!=1
            or summary["elapsed_time_s"]!=state["elapsed_time_s"] or state["elapsed_time_s"]!=plan["authorized_interval_s"]):
            raise ValueError("Invalid parent, time or transaction binding")
        _assert_same_fields(arrays,{"pore.coords":pn.coords,"throat.conns":pn.conns,"initial_q":initial_arrays["q"]},
                            ("pore.coords","throat.conns","initial_q"))
        validate_evolution_state(pn,state,cap)
        _assert_same_fields(state,parent,("pore.liquid_capacity","throat.liquid_capacity","pore.nucleus_id",
                            "pore.initial_nucleation_site","pore.evolution_eligible","throat.evolution_eligible",
                            "throat.liquid_volume","throat.endpoint_contact"))
        increments, adjustments = initial_pore_increments(plan,parent["pore.liquid_capacity"])
        np.testing.assert_array_equal(state["pore.liquid_volume"],increments)
        np.testing.assert_array_equal(state["pore.liquid_owner_id"],np.where(increments>0,np.arange(pn.Np),-1))
        if ledger!=inventory_ledger(plan,state,adjustments,pn.coords):
            raise ValueError("Invalid first-interval ledger")
        events = pending_from_json((folder/f"{PREFIX}_pending_events.json").read_text(encoding="utf-8"),pn,state,cap)
        participating = {r["event_id"]:r for r in plan["rows"] if r["volume_rate_m3_per_s"]>0}
        revision = plan_event_revision(state,cap)
        if (set(participating)!={e["event_id"] for e in events}
            or sorted(summary["claims"],key=lambda c:c["id"])!=sorted((c for e in events for c in e["claims"]),key=lambda c:c["id"])
            or any(e["revision"]!=revision for e in events)):
            raise ValueError("Invalid post-event ownership or claim coverage")
        lineage = []
        for e in events:
            row = participating[e["event_id"]]
            p = row["pore_id"]
            completed = bool(state["pore.full"][p])
            if (e["target_pore_id"]!=p or e["owner_kind"]!="physical" or e["owner_id"]!=p
                or e["status"]!=("completed" if completed else "filling_pore")
                or len(e["claims"])!=(0 if completed else 1)):
                raise ValueError("Invalid promoted self-fill event")
            lineage.append({"nucleus_id":row["identity_id"],"pore_id":p,"physical_owner_id":p,
                            "event_id":e["event_id"],"completed":completed})
        full = int(state["pore.full"].sum())
        if (summary["completed_count"]!=full or summary["unfinished_count"]!=len(events)-full
            or summary["physical_cluster_count"]!=state["physical_cluster_count"]
            or summary["gas_open_after"]!=int(state["throat.gas_accessible"].sum())):
            raise ValueError("Invalid post-event summary counts")
        import csv
        with (folder/f"{PREFIX}_owner_lineage.csv").open(newline="",encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if sorted(rows,key=lambda r:r["event_id"])!=sorted(
            ({k:str(v) for k,v in row.items()} for row in lineage),key=lambda r:r["event_id"]):
            raise ValueError("Forged finite-owner lineage export")
        if summary["refresh_status"]!=refresh["status"]:
            raise ValueError("Refresh status mismatch")
        if refresh["status"]=="converged":
            rs = {**refresh["state"],**{k[14:]:v for k,v in arrays.items() if k.startswith("refresh/state/")}}
            vapor = {**refresh["vapor"],**{k[14:]:v for k,v in arrays.items() if k.startswith("refresh/vapor/")}}
            if (refresh["provenance"]["committed_state_revision"]!=state["revision"]
                or refresh["provenance"]["parent_fingerprint"]!=inputs["fingerprint"]
                or refresh["provenance"]["transaction_id"]!=txid or rs["revision"]!=refresh["rate_revision"]
                or rs["elapsed_time_s"]!=state["elapsed_time_s"]):
                raise ValueError("Stale refreshed rates")
            _assert_same_fields(rs,state,[k for k in state if isinstance(state[k],np.ndarray)
                                and k not in (mb.ACTIVE,"pore.prospective_nucleus_id")])
            _assert_same_fields(vapor,inputs["vapor"],("pore.temperature_k","pore.pressure_pa",mb.XS))
            np.testing.assert_array_equal(vapor[mb.G],inputs["vapor"][mb.G]*state["throat.gas_accessible"])
            budget = mb.evaluate_cluster_mass_balance(pn,rs,vapor,cap,boundary=inputs["boundary"],
                provenance=refresh["provenance"],fingerprint=refresh["fingerprint"],
                water_density_kg_per_m3=inputs["water_density_kg_per_m3"])
            if {k:v for k,v in budget.items() if k!="attribution"}!=refresh["budget"]:
                raise ValueError("Refreshed Eq. (18) budget disagreement")
            negative = [row for row in budget["records"] if row["net_mol_per_s"]<0]
            expected_status = "blocked_negative_rate" if negative else "requires_later_scheduler"
            if (refresh["negative_identities"]!=negative or refresh["next_growth_status"]!=expected_status
                or summary["next_growth_status"]!=expected_status):
                raise ValueError("Refreshed advancement status disagrees with signed Eq. (18) rates")
    return {"summary":summary,"plan":plan,"state":state,"coords":arrays["pore.coords"],
            "conns":arrays["throat.conns"],"ledger":ledger,"refresh":refresh,"events":events,"lineage":lineage}


