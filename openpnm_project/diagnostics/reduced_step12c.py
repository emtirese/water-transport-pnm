"""Local Step 12c Level A reference continuation and validated restart I/O."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from .reduced_step12a import initial_timing_inputs
from .reduced_step12ab import FOLDER as FIRST_FOLDER, load_first_reference_event, refresh_first_event
from ..steps import reduced_cluster_mass_balance as mb
from ..steps.reduced_event_volume import event_revision
from ..steps.reduced_growth_continuation import GrowthBlocked, LIVE, _reserve, apply_growth_plan, plan_growth
from ..steps.reduced_liquid_ownership import validate_evolution_state
from ..steps.reduced_pending_events import pending_from_json, pending_to_json, refresh_pending

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = {"3d":ROOT/"outputs/structured_main/manual_reference_case",
              "2d":ROOT/"outputs/structured_main/manual_reference_case/diagnostics_2d/reference"}
FOLDER = "step12c_level_a"
SCHEMA = "reduced_level_a_growth_checkpoint_v1"


def _pack(value):
    if isinstance(value,np.ndarray):
        return {"$array":value.tolist(),"shape":list(value.shape),"dtype":value.dtype.str}
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,dict):
        return {k:_pack(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [_pack(v) for v in value]
    return value


def _unpack(value):
    if isinstance(value,dict) and set(value)=={"$array","shape","dtype"}:
        dtype = np.dtype(value["dtype"])
        if dtype.kind not in "biufU":
            raise ValueError("Invalid checkpoint array type")
        return np.asarray(value["$array"],dtype=dtype).reshape(value["shape"])
    if isinstance(value,dict):
        return {k:_unpack(v) for k,v in value.items()}
    if isinstance(value,list):
        return [_unpack(v) for v in value]
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(_pack(value),sort_keys=True,allow_nan=False).encode()).hexdigest()


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rate_inputs(inputs,rate):
    return {"vapor":rate["vapor"],"boundary":inputs["boundary"],"provenance":rate["provenance"],
            "fingerprint":rate["fingerprint"],"water_density_kg_per_m3":inputs["water_density_kg_per_m3"]}


def _verify_rate(inputs,state,rate):
    budget = mb.evaluate_cluster_mass_balance(inputs["network"],state,rate["vapor"],inputs["capillary"],
                    boundary=inputs["boundary"],provenance=rate["provenance"],fingerprint=rate["fingerprint"],
                    water_density_kg_per_m3=inputs["water_density_kg_per_m3"])
    summary = {k:v for k,v in budget.items() if k!="attribution"}
    if rate["budget"]!=summary:
        raise ValueError("Restart signed rate summary does not match stored Level A solution")
    for k in ("pore.temperature_k","pore.pressure_pa",mb.XS):
        np.testing.assert_array_equal(rate["vapor"][k],inputs["vapor"][k])
    np.testing.assert_array_equal(rate["vapor"][mb.G],inputs["vapor"][mb.G]*state["throat.gas_accessible"])


@contextmanager
def reference_session(case_dir):
    """Preserve the accepted first event as the provenance root."""
    folder = Path(case_dir).resolve()
    first = load_first_reference_event(folder)
    with initial_timing_inputs(folder) as (inputs, _summary, _arrays):
        anchor = {"first_event_sha256":_sha(folder/FIRST_FOLDER/"reduced_step12ab_summary.json"),
                  "configuration_sha256":_sha(folder/"config_snapshot.json"),
                  "initial_rate_fingerprint":inputs["fingerprint"],
                  "accepted_first_refresh_fingerprint":first["refresh"]["fingerprint"],
                  "first_event_transaction":first["summary"]["transaction_id"],
                  "first_event_physical_revision":first["state"]["revision"]}
        initial = {"schema":SCHEMA,"anchor":anchor,"sequence":0,"state":first["state"],
                   "pending":[e for e in first["events"] if e["status"] in LIVE],
                   "completed_history":[e for e in first["events"] if e["status"]=="completed"],
                   "parent_digest":None,"transition":None,"rate":None}
        yield inputs,initial


def _refresh(inputs,state,pending,parent_digest):
    pn, cap = inputs["network"],inputs["capillary"]
    try:
        result = refresh_first_event({"state":state,"transaction_id":parent_digest},inputs)
    except (ValueError,RuntimeError) as exc:
        raise GrowthBlocked("level_a_refresh_unsupported",message=str(exc),state_revision=state["revision"],
                            full_full_gaps=full_full_gaps(pn,state,pending)) from exc
    revised = result["state"]
    if revised["revision"]!=state["revision"]:
        revision = event_revision(revised,cap)
        pending = [refresh_pending(pn,revised,cap,e,allow_revalidation=True,_validated=True,_revision=revision)
                   for e in pending]
        pending = _reserve(pn,revised,cap,pending)
        if any(e["status"]=="blocked" for e in pending):
            raise GrowthBlocked("active_set_changed_pending_obligations",pending=pending)
    rate = {k:result[k] for k in ("fingerprint","provenance","vapor","fickian_solves")}
    rate["budget"] = {k:v for k,v in result["budget"].items() if k!="attribution"}
    _verify_rate(inputs,revised,rate)
    return revised,pending,rate


def full_full_gaps(network,state,pending):
    conns = network.conns
    mask = np.all(state["pore.full"][conns],axis=1) & ~state["throat.full"]
    mask &= state["pore.liquid_owner_id"][conns[:,0]]!=state["pore.liquid_owner_id"][conns[:,1]]
    by_throat = {}
    for e in pending:
        by_throat.setdefault(e["candidate_throat_id"],[]).append(e["event_id"])
    return [{"throat":int(t),"pores":conns[t].tolist(),"owners":state["pore.liquid_owner_id"][conns[t]].tolist(),
             "pore_components":state["pore.component_label"][conns[t]].tolist(),
             "pore_liquid_m3":state["pore.liquid_volume"][conns[t]].tolist(),
             "throat_component":int(state["throat.component_label"][t]),
             "throat_capacity_m3":float(state["throat.liquid_capacity"][t]),
             "geometry_coords_m":network.coords[conns[t]].tolist(),
             "remaining_m3":float(state["throat.liquid_capacity"][t]-state["throat.liquid_volume"][t]),
             "throat_liquid_m3":float(state["throat.liquid_volume"][t]),
             "endpoint_contact":state["throat.endpoint_contact"][t].tolist(),
             "connected":bool(state["throat.liquid_connected"][t]),
             "gas_accessible":bool(state["throat.gas_accessible"][t]),"event_ids":by_throat.get(int(t),[])}
            for t in np.flatnonzero(mask)]


def next_operation(inputs,checkpoint):
    """Read-only next-plan preview using its already validated Level A rates."""
    state,pending,rate = (checkpoint[k] for k in ("state","pending","rate"))
    if rate is None:
        raise ValueError("A signed Level A rate refresh is required before preview")
    try:
        timing,events = plan_growth(network=inputs["network"],state=state,capillary=inputs["capillary"],
                                     pending=pending,**_rate_inputs(inputs,rate))
        # Detect a representation or topology block without a new solve or commit.
        apply_growth_plan(inputs["network"],state,inputs["capillary"],timing,events)
    except GrowthBlocked as exc:
        return {"status":"blocked","reason":exc.reason,"evidence":exc.evidence}
    return {"status":"ready","timing":timing,"events":events}


def continue_growth_once(inputs,checkpoint, *, arbitration=None,contact_policy=None):
    """Resume one event. A blocked candidate leaves the input checkpoint unchanged."""
    parent_digest = _digest(checkpoint)
    pre_solve_count = 0
    candidate = None
    try:
        state,pending,parent_rate = _refresh(inputs,checkpoint["state"],checkpoint["pending"],parent_digest)
        pre_solve_count = parent_rate["fickian_solves"]
        timing,events = plan_growth(network=inputs["network"],state=state,capillary=inputs["capillary"],
                                     pending=pending,arbitration=arbitration,**_rate_inputs(inputs,parent_rate))
        candidate = apply_growth_plan(inputs["network"],state,inputs["capillary"],timing,events,
                                      contact_policy=contact_policy)
        child_state,child_pending,child_rate = _refresh(inputs,candidate["state"],candidate["pending"],parent_digest)
    except GrowthBlocked as exc:
        return {"status":"blocked","reason":exc.reason,"evidence":exc.evidence,
                "parent_digest":parent_digest,"committed_time_s":checkpoint["state"]["elapsed_time_s"],
                "committed_revision":checkpoint["state"]["revision"],"committed_liquid_m3":
                checkpoint["state"]["inventory_audit"]["total_liquid_volume_m3"],
                "parent_fickian_solves":pre_solve_count,
                "rejected_candidate_ledger":None if candidate is None else candidate["ledger"]}
    trace = {k:v for k,v in candidate.items() if k not in ("state","pending","completed")}
    trace.update(timing=timing,parent_rate_fingerprint=parent_rate["fingerprint"],
                 parent_fickian_solves=pre_solve_count,child_fickian_solves=child_rate["fickian_solves"],
                 full_full_gaps=full_full_gaps(inputs["network"],child_state,child_pending))
    return {"status":"accepted","checkpoint":{"schema":SCHEMA,"anchor":checkpoint["anchor"],
              "sequence":checkpoint["sequence"]+1,"parent_digest":parent_digest,"state":child_state,
              "rate":child_rate,"pending":child_pending,"completed_history":[*checkpoint["completed_history"],*candidate["completed"]],
              "transition":trace}}


def save_checkpoint(path,checkpoint):
    """Write a single complete JSON artifact. Identical reruns are idempotent."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    pack = {"checkpoint":_pack(checkpoint),"sha256":_digest(checkpoint)}
    payload = json.dumps(pack,indent=2,allow_nan=False,sort_keys=True)+"\n"
    if path.exists():
        if path.read_text(encoding="utf-8")!=payload:
            raise FileExistsError(f"Different checkpoint already exists: {path}")
        return path
    with tempfile.NamedTemporaryFile("w",encoding="utf-8",newline="\n",dir=path.parent,delete=False) as out:
        out.write(payload)
        temp = Path(out.name)
    try:
        # Windows rename is exclusive when the destination already exists.
        temp.rename(path)
    finally:
        if temp.exists():
            temp.unlink()
    return path


def load_checkpoint(path,inputs,root_checkpoint, *, parent=None):
    """Verify all restart bindings and saved rates without running transport."""
    envelope = json.loads(Path(path).read_text(encoding="utf-8"))
    checkpoint = _unpack(envelope["checkpoint"])
    if envelope["sha256"]!=_digest(checkpoint) or checkpoint["schema"]!=SCHEMA:
        raise ValueError("Invalid Step 12c checkpoint fingerprint")
    if checkpoint["anchor"]!=root_checkpoint["anchor"]:
        raise ValueError("Step 12c checkpoint belongs to a different accepted archived parent")
    previous = root_checkpoint if parent is None else parent
    if checkpoint["parent_digest"]!=_digest(previous) or checkpoint["sequence"]!=previous["sequence"]+1:
        raise ValueError("Step 12c restart parent or sequence mismatch")
    state, rate = checkpoint["state"],checkpoint["rate"]
    pn, cap = inputs["network"],inputs["capillary"]
    audit = validate_evolution_state(pn,state,cap)
    if audit!=state["inventory_audit"]:
        raise ValueError("Saved physical inventory audit is inconsistent")
    for key in ("pore.liquid_capacity","throat.liquid_capacity","pore.nucleus_id","pore.initial_nucleation_site"):
        np.testing.assert_array_equal(state[key],root_checkpoint["state"][key])
    revision = event_revision(state,cap)
    if any(e["revision"]!=revision for e in checkpoint["pending"]):
        raise ValueError("Step 12c restart includes stale live claims")
    if pending_from_json(pending_to_json(checkpoint["pending"]),pn,state,cap)!=checkpoint["pending"]:
        raise ValueError("Invalid Step 12c restart event/claim ensemble")
    if rate["provenance"]["transaction_id"]!=checkpoint["parent_digest"]:
        raise ValueError("Post-event rate checkpoint binding is stale")
    _verify_rate(inputs,state,rate)
    transition = checkpoint["transition"]
    if transition["after_s"]!=state["elapsed_time_s"] or transition["before_s"]!=previous["state"]["elapsed_time_s"]:
        raise ValueError("Restart time ledger disagrees with snapshots")
    for element in ("throat","pore"):
        expected = previous["state"][element+".liquid_volume"].copy()
        seen = set()
        for row in transition["ledger"]:
            if row["element"]!=element:
                continue
            idx = row["index"]
            if not 0<=idx<len(expected) or idx in seen or expected[idx]!=row["before_m3"]:
                raise ValueError("Restart element credits are duplicated or stale")
            expected[idx] = row["after_m3"]
            seen.add(idx)
        np.testing.assert_array_equal(expected,state[element+".liquid_volume"])
    return checkpoint

