"""Step 12a. Exact comparisons of stored SI deficit and volumetric rate pairs."""
from fractions import Fraction
import math

import numpy as np

from .reduced_cluster_mass_balance import evaluate_cluster_mass_balance
from .reduced_event_volume import event_revision, self_filling_events
from .reduced_pending_events import detect_capacity_conflicts, pending_from_json, pending_to_json


def exact_time(deficit_m3, rate_m3_per_s):
    return Fraction(deficit_m3) / Fraction(rate_m3_per_s)


def evaluate_event_timing(*, network, state, capillary, vapor, boundary, provenance,
                          fingerprint, water_density_kg_per_m3, pending=(), delegate_retraction=False):
    """Revalidate the Step 11 inputs before joining identity rates to geometry."""
    budget = evaluate_cluster_mass_balance(
        network, state, vapor, capillary, boundary=boundary, provenance=provenance,
        fingerprint=fingerprint, water_density_kg_per_m3=water_density_kg_per_m3,
    )
    revision = event_revision(state, capillary)
    elapsed = float(state["elapsed_time_s"])
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid snapshot time")
    pending = list(pending)
    if any(event["revision"] != revision for event in pending):
        raise ValueError("Stale pending event revision")
    if pending_from_json(pending_to_json(pending), network, state, capillary) != pending:
        raise ValueError("Inconsistent pending events")
    live = [event for event in pending if event["status"] not in ("completed", "cancelled")]
    claims = [claim for event in live for claim in event["claims"]]
    conflicts = detect_capacity_conflicts(live, claims)

    proposals = {}
    nucleus_proposals = {}
    for event in self_filling_events(network, state, capillary):
        if event["event_type"] == "nucleus_self_fill":
            nucleus_proposals[event["target_pore_id"]] = event
    for event in live:
        key = (event["owner_kind"], event["owner_id"])
        proposals.setdefault(key, []).append(event)

    rows, ratios = [], []
    blocks = ["conflicting_capacity_claims"] if conflicts else []
    resource_users = {}
    for event in live:
        for resource in event["resources"]:
            resource_users.setdefault((resource["kind"],resource["id"]),set()).add(event["event_id"])
    budget_keys = {("nucleus" if r["identity_kind"] == "independent_nucleus" else "physical",
                    r["identity_id"]) for r in budget["records"]}
    if set(proposals) - budget_keys:
        blocks.append("pending_identity_missing_from_rate_bundle")

    for rate in budget["records"]:
        kind, identity = rate["identity_kind"], rate["identity_id"]
        nucleus = kind == "independent_nucleus"
        key = ("nucleus" if nucleus else "physical", identity)
        candidate_pore = rate["interface_ids"][0] if nucleus else None
        events = proposals.get(key, [])
        event = events[0] if len(events) == 1 else None
        if nucleus and not events:
            event = nucleus_proposals.get(candidate_pore)
        if nucleus and event is not None and (event["target_pore_id"] != candidate_pore or event["owner_id"] != identity):
            raise ValueError("Self-fill event does not match Step 11 nucleus")
        q, volume_rate = rate["net_mol_per_s"], rate["net_m3_per_s"]
        pore = event["target_pore_id"] if event is not None else candidate_pore
        throat = event["candidate_throat_id"] if event else None
        deficit = event["current_sub_event_deficit_m3"] if event else None
        row = dict(identity_kind=kind, identity_id=identity, pore_id=pore, throat_id=throat,
                   event_id=(event.get("event_id") if event else None) or (f"nucleus-self-fill:{identity}" if nucleus else None),
                   event_type=event["event_type"] if event else None, stage=event["stage"] if event else None,
                   current_stage_deficit_m3=deficit, total_event_deficit_m3=event["total_event_deficit_m3"] if event else None,
                   pore_capacity_m3=float(state["pore.liquid_capacity"][pore]) if pore is not None else None,
                   molar_rate_mol_per_s=q, volume_rate_m3_per_s=volume_rate, completion_time_s=None,
                   tendency=rate["tendency"], limiting=False, near_tie=False)
        if not math.isfinite(q) or not math.isfinite(volume_rate):
            reason = "nonfinite_rate"
        elif q < 0:
            reason = "delegated_retraction" if delegate_retraction else "negative_rate_requires_depletion_policy"
        elif q == 0:
            reason = "zero_rate"
        elif volume_rate <= 0:
            reason = "positive_rate_not_representable_in_volume_units"
        elif len(events) > 1:
            reason = "ambiguous_owner_stage"
        elif event is None:
            reason = "positive_rate_without_admissible_storage"
        elif nucleus and not events and resource_users.get(("pore",candidate_pore)):
            reason = "independent_body_already_claimed_or_proposed"
        elif event["status"] == "blocked" or event.get("requires_contact_revalidation") or event.get("requires_rate_revalidation"):
            reason = "blocked_or_unresolved_stage"
        elif not deficit or deficit <= 0:
            reason = "stage_complete_or_zero_deficit"
        elif (not nucleus or events) and { (r["kind"], r["id"]) for r in event["resources"] } != {
            (r["kind"], r["id"]) for r in event["claims"]
        }:
            reason = "missing_exclusive_capacity_claim"
        else:
            ratio = exact_time(deficit, volume_rate)
            try:
                dt = float(ratio)
            except OverflowError:
                dt = math.inf
            if math.isfinite(dt) and dt > 0:
                row["completion_time_s"] = dt
                ratios.append((ratio, row))
                reason = "admissible_positive_growth"
            else:
                reason = "event_time_not_representable"
        row["reason"] = reason
        if reason not in ("zero_rate", "admissible_positive_growth", "delegated_retraction"):
            blocks.append(f"{kind}:{identity}:{reason}")
        rows.append(row)

    minimum = min((ratio for ratio, _ in ratios), default=None)
    winners = []
    if minimum is not None:
        represented = float(minimum)
        near_window = 8 * Fraction(math.ulp(represented))
        for ratio, row in ratios:
            row["limiting"] = ratio == minimum
            row["near_tie"] = 0 < ratio - minimum <= near_window
            if row["limiting"]:
                winners.append(row["event_id"])
    valid_times = [row["completion_time_s"] for _, row in ratios]
    stats = (dict(zip(("min","q05","median","q95","max"),
                      np.quantile(valid_times,[0,.05,.5,.95,1]).tolist())) if valid_times else {})
    status = "blocked" if blocks else "ready" if winners else "quiescent"
    return {"schema":"reduced_event_timing_v1", "status":status, "blocks":sorted(set(blocks)),
            "rows":rows, "minimizer_event_ids":winners, "exact_tie_count":len(winners),
            "near_tie_ids":[r["event_id"] for r in rows if r["near_tie"]], "near_tie_window_ulps":8,
            "minimum_s":float(minimum) if minimum is not None else None,
            "authorized_interval_s":float(minimum) if status == "ready" else None,
            "time_statistics_s":stats, "zero_rate_count":sum(r["reason"]=="zero_rate" for r in rows),
            "blocked_count":sum(r["reason"] not in ("zero_rate","admissible_positive_growth","delegated_retraction") for r in rows),
            "source_fingerprint":fingerprint, "initial_state_revision":state["revision"],
            "event_revision":revision, "elapsed_time_s":elapsed,
            "units":{"time":"s","volume":"m^3","volume_rate":"m^3/s","molar_rate":"mol/s"},
            "initial_vapor_balance":budget["vapor_balance"],
            "initial_attribution_residuals":budget["attribution_residuals"],
            "initial_excluded_absolute_rate_mol_per_s":budget["excluded_absolute_rate_mol_per_s"],
            "water_density_kg_per_m3":budget["water_density_kg_per_m3"],
            "water_molar_mass_kg_per_mol":budget["water_molar_mass_kg_per_mol"]}

