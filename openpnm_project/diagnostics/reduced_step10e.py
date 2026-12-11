"""Bounded restart orchestration and audits over the accepted Step 10d scheduler."""
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np

from . import reduced_step12c as d
from .reduced_step10d import continue_signed_once,load_signed_checkpoint
from ..steps.reduced_event_timing import exact_time
from ..steps.reduced_retraction import Drainage,select_retraction
from ..steps.reduced_physical_liquid_state import STEP9A_TOL

FOLDER = "step10e_level_a"
DRAINAGE = Drainage(water_receding_angle_deg=60.,mode="capillary_priority")


def write_json(path,value):
    """Replace a diagnostic record atomically. Checkpoints use the accepted writer."""
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile("w",encoding="utf-8",dir=path.parent,delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(d._pack(value),allow_nan=False,indent=2)+"\n",encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def configuration(inputs,parent_path,parent):
    cap = inputs["capillary"]
    return {"schema":"step10e_continuation_v1","track":"A","geometry_route":"A","thermal":"prescribed",
            "vapor_closure":"Level A","liquid_outlet":"Level 0 closed",
            "drainage":d._pack(asdict(DRAINAGE)),"receding_angle_status":"provisional uncalibrated uniform assumption",
            "surface_tension_n_per_m":np.unique(cap["throat.surface_tension"]).tolist(),
            "unchanged_water_growth_angle_deg":np.unique(cap["throat.contact_angle"]).tolist(),
            "water_density_kg_per_m3":inputs["water_density_kg_per_m3"],
            "gas_pressure_range_pa":[float(np.min(inputs["vapor"]["pore.pressure_pa"])),
                                     float(np.max(inputs["vapor"]["pore.pressure_pa"]))],
            "parent_checkpoint":str(Path(parent_path).resolve()),"parent_file_sha256":d._sha(parent_path),
            "parent_digest":d._digest(parent),"archived_case_anchor":parent["anchor"]}


def sign_counts(checkpoint):
    rows = (r for r in checkpoint["rate"]["budget"]["records"] if r["identity_kind"]=="physical_owner")
    counts = Counter(r["tendency"] for r in rows)
    return {key:counts[key] for key in ("positive","negative","numerically_balanced")}


def _lineage(state,owner):
    return state["lineage"].get(str(owner),[owner])


def sensitivity(network,state,capillary,rates,dry_conductance, *, drainage=DRAINAGE):
    """Repeat the real selector over a common geometry, without a pressure gate."""
    records = []
    order = None
    for theta in (45.,60.,75.):
        cfg = Drainage(theta,open_throat_mouths=drainage.open_throat_mouths,mode="capillary_priority")
        data = select_retraction(network=network,state=state,capillary=capillary,drainage=cfg,
                                 dry_conductance=dry_conductance,**rates)
        rows = [r for r in data["candidates"] if r["reason"]=="admissible"]
        rows.sort(key=lambda r:(r["owner_id"],r["threshold_pa"],r["entry_throat"],r["element"],r["index"],r["gas_pore"]))
        keys = [{k:r[k] for k in ("owner_id","element","index","entry_throat","gas_pore")} for r in rows]
        for row in rows:
            i = row["entry_throat"]
            expected = 4*capillary["throat.surface_tension"][i]*math.cos(math.radians(theta))/capillary["throat.diameter"][i]
            if not math.isclose(row["threshold_pa"],expected,rel_tol=1e-14):
                raise ValueError("Air-entry threshold disagrees with local Washburn inputs")
        order = keys if order is None else order
        records.append({"angle_deg":theta,"gas_over_liquid_pressure_pa":None,
                        "same_order_as_45_deg":order==keys,"ordered_candidates":rows,
                        "selected":data["selected"]})
    return records


def negative_frontier(inputs, checkpoint):
    net,cap,state = (inputs["network"],inputs["capillary"],checkpoint["state"])
    rate = checkpoint["rate"]
    negative = [row for row in rate["budget"]["records"] if row["identity_kind"]=="physical_owner" and
                row["tendency"]=="negative"]
    if not negative:
        return None
    dry = inputs["vapor"][d.mb.G]
    rates = d._rate_inputs(inputs,rate)
    frontier = select_retraction(network=net,state=state,capillary=cap,drainage=DRAINAGE,
                                 dry_conductance=dry,**rates)
    options = []
    for row in negative:
        owner = row["identity_id"]
        targets = [i for i in frontier["selected"] if i["owner_id"]==owner]
        item = {"rate":row,"owner_id":owner,"lineage":_lineage(state,owner),
                "local_eq17_rates":[{"pore":p,"mol_per_s":float(rate["vapor"][d.mb.RATE][p])} for p in row["interface_ids"]],
                "candidates":[i for i in frontier["candidates"] if i["owner_id"]==owner],
                "selected":targets,"withdrawal_time_s":None if not targets else float(exact_time(
                    targets[0]["inventory_m3"],-row["net_m3_per_s"]))}
        for kind in ("pore","throat"):
            ids = np.flatnonzero(state[kind+".liquid_owner_id"]==owner)
            item[kind+"s"] = [{"id":int(p),"volume_m3":float(state[kind+".liquid_volume"][p]),
                               "fill_fraction":float(state[kind+".liquid_saturation"][p])} for p in ids]
        options.append(item)
    return {"elapsed_s":state["elapsed_time_s"],"revision":state["revision"],"sequence":checkpoint["sequence"],
            "owners":options,"sensitivity":sensitivity(net,state,cap,rates,dry)}


def summarize_state(inputs,checkpoint):
    state = checkpoint["state"]
    budget = checkpoint["rate"]["budget"]
    masses=budget["domain"]
    return {"sequence":checkpoint["sequence"],"elapsed_s":state["elapsed_time_s"],
            "liquid_m3":state["inventory_audit"]["total_liquid_volume_m3"],
            "owners":state["physical_cluster_count"],"signs":sign_counts(checkpoint),
            "pending_events":len(checkpoint["pending"]),
            "live_claims":sum(len(e["claims"]) for e in checkpoint["pending"]),
            "local_condensation_mol_s":masses["condensation_mol_per_s"],
            "local_evaporation_mol_s":masses["evaporation_mol_per_s"],
            "vapor_residual_mol_s":budget["vapor_balance"]["eq18_residual_mol_per_s"],
            "vapor_bound_mol_s":budget["vapor_balance"]["tolerance_mol_per_s"],
            "attribution_residuals_mol_s":budget["attribution_residuals"],
            "full_full_gas_gaps":d.full_full_gaps(inputs["network"],state,checkpoint["pending"]),
            "isolated_wet_throats":np.flatnonzero(state["throat.isolated"] & (state["throat.liquid_volume"]>0)).tolist()}


def summarize_event(inputs,previous,child):
    state = summarize_state(inputs,child)
    t = child["transition"]
    c = t["signed_conservation"]
    v = c["initial_vapor_balance"]
    dt = t["interval_s"]
    scale = inputs["water_density_kg_per_m3"]/d.mb.WATER_MOLAR_MASS_KG_PER_MOL
    ids = lambda x: set(map(int,x["state"]["inventory_audit"]["owner_inventory"]))
    onset = t["onset"] or {}
    aliases = {old:new for old,new in t["growth_owner_remap"].items() if int(old)!=new}
    split = [r for r in [*onset.get("lineage",[]),*t["retraction_lineage"]] if r["status"]=="split"]
    known = ids(previous)
    new = ids(child)
    return {**state,"interval_s":dt,"growth_m3":c["growth_requested_m3"],"withdrawal_m3":c["withdrawal_requested_m3"],
            "stored_change_m3":c["net_stored_m3"],"storage_residual_m3":c["storage_residual_m3"],
            "storage_bound_m3":c["storage_bound_m3"],"signed_owner_phase_mol":c["net_requested_m3"]*scale,
            "generated_mol":v[d.mb.GEN]*dt,"vapor_outlet_mol":v[d.mb.OUT]*dt,
            "stored_liquid_change_mol":c["net_stored_m3"]*scale,"vapor_integral_residual_mol":c["integrated_vapor_residual_mol"],
            "vapor_integral_bound_mol":v["tolerance_mol_per_s"]*dt+c["storage_bound_m3"]*scale,
            "new_owners":sorted(new-known),"retired_owners":sorted(known-new),
            "grown_contacts":t["growth_contacts"],"lost_contacts":[*onset.get("lost_contacts",[]),*t["lost_contacts"]],
            "merged_owners":aliases,"split_owners":split,
            "limiting_stages":[{k:r[k] for k in ("direction","owner_id","element","index","before_m3","after_m3")}
                               for r in t["ledger"] if r["limiting"]]}


@dataclass(frozen=True)
class Limits:
    accepted_events: int
    runtime_s: float
    pseudo_time_s: float | None = None

    def __post_init__(self):
        if not 0<self.accepted_events<=100 or not math.isfinite(self.runtime_s) or self.runtime_s<=0:
            raise ValueError("A finite positive Step 10e event and runtime limit is required")
        if self.pseudo_time_s is not None and not math.isfinite(self.pseudo_time_s):
            raise ValueError("Finite pseudo-time limit required")


class Continuation:
    """One writer for a case folder, with durable per-event state and attempt records."""

    def __init__(self, inputs, initial, parent_path, parent, folder):
        self.inputs,self.initial,self.parent = inputs,initial,parent
        self.origin_path,self.current_path = Path(parent_path),Path(parent_path)
        self.current = parent
        self.folder = Path(folder)
        self.config = configuration(inputs,parent_path,parent)
        self.binding = d._digest(self.config)
        self.history = []
        self.first_negative = None
        self.terminal = None
        cfg = self.folder/"continuation_config.json"
        if cfg.exists():
            if json.loads(cfg.read_text(encoding="utf-8"))!=self.config:
                raise ValueError("Existing Step 10e folder has different continuation provenance")
        else:
            write_json(cfg,self.config)
        for path in sorted(self.folder.glob("event_*.json")):
            child = self.load(path,self.current_path,self.current)
            self._remember(path,child)
        if self.first_negative is None and (self.folder/"first_negative.json").exists():
            raise ValueError("Unbound negative-frontier evidence")

    def load(self, path, previous_path, previous):
        child = load_signed_checkpoint(path,self.inputs,self.initial,parent=previous)
        meta = child["step10e"]
        if (meta["configuration_sha256"]!=self.binding or
                meta["parent_file_sha256"]!=d._sha(previous_path)):
            raise ValueError("Invalid Step 10e configuration or parent-file hash")
        return child

    def _remember(self,path,child):
        row = summarize_event(self.inputs,self.current,child)
        row.update(checkpoint=str(path.resolve()),sha256=d._sha(path),solver_calls=child["step10e"]["solver_calls"],
                   attempt_seconds=child["step10e"]["attempt_seconds"])
        self.history.append(row)
        self.current_path,self.current = path,child
        if row["signs"]["negative"] and self.first_negative is None:
            self.first_negative = negative_frontier(self.inputs,child)
            write_json(self.folder/"first_negative.json",self.first_negative)

    def advance(self,limits, *, run_event=continue_signed_once, counter=None, clock=time.monotonic):
        start = clock()
        batch = len(list((self.folder/"batches").glob("batch_*.json")))+1
        limit_path = self.folder/"batches"/f"batch_{batch:02}.json"
        record = {"started_from_count":len(self.history),"limits":asdict(limits),"status":"started"}
        write_json(limit_path,record)
        stop = "configured_event_limit"
        try:
            while len(self.history)<limits.accepted_events:
                if clock()-start>=limits.runtime_s:
                    stop = "configured_batch_runtime_limit"
                    break
                before_count = counter() if counter else None
                attempt_start = clock()
                attempts = self.folder/"attempts"
                serial = len(list(attempts.glob("attempt_*.json")))+1
                path = attempts/f"attempt_{serial:04}.json"
                info = {"batch":batch,"parent_sequence":self.current["sequence"],
                        "parent_digest":d._digest(self.current),"status":"started"}
                write_json(path,info)
                trial = run_event(self.inputs,self.current,drainage=DRAINAGE)
                calls = None if counter is None else counter()-before_count
                spent = clock()-attempt_start
                if trial["status"]!="accepted":
                    stop = trial["reason"]
                    self.terminal = trial
                    write_json(path,{**info,"status":"blocked","native_calls":calls,"elapsed_runtime_s":spent,"result":trial})
                    break
                child = trial["checkpoint"]
                trace = child["transition"]
                calls_expected = trace["parent_fickian_solves"]+trace["child_fickian_solves"]+(trace["onset"] or {}).get("refresh_fickian_solves",0)
                if calls is not None and calls!=calls_expected:
                    raise ValueError("Measured native solves differ from signed driver trace")
                if limits.pseudo_time_s is not None and child["state"]["elapsed_time_s"]>limits.pseudo_time_s:
                    stop = "configured_pseudo_time_limit"
                    write_json(path,{**info,"status":"budget_rejected","native_calls":calls,"elapsed_runtime_s":spent,
                                     "trial_event_s":child["state"]["elapsed_time_s"],"reason":stop})
                    break
                child["step10e"] = {"configuration_sha256":self.binding,"parent_file_sha256":d._sha(self.current_path),
                                    "solver_calls":calls_expected,"attempt_seconds":spent}
                target = self.folder/f"event_{child['sequence']:04}.json"
                # Candidate has already passed the scheduler's physical audits.
                # Verify readback after its atomic publication and before it can serve as parent.
                d.save_checkpoint(target,child)
                saved = self.load(target,self.current_path,self.current)
                if d._digest(saved)!=d._digest(child):
                    raise ValueError("Step 10e committed checkpoint differs on readback")
                self._remember(target,saved)
                write_json(path,{**info,"status":"accepted","native_calls":calls_expected,"elapsed_runtime_s":spent,
                                 "child_sequence":saved["sequence"],"child_sha256":self.history[-1]["sha256"]})
                row = self.history[-1]
                print(self.folder.parent.name,row["sequence"],f"{row['elapsed_s']:.10g} s",row["signs"],
                      "limits",row["limiting_stages"],flush=True)
        except KeyboardInterrupt:
            stop = "user_cancellation"
        except Exception as exc:
            write_json(limit_path,{**record,"status":"exception","message":str(exc),"accepted_count":len(self.history)})
            raise
        write_json(limit_path,{**record,"status":stop,"accepted_count":len(self.history),"runtime_s":clock()-start})
        return stop

