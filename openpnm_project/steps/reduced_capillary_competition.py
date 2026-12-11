"""Step 12d policy for frozen-rate competition and physical-contact claims."""
from collections import defaultdict, deque
import heapq
import math

from .reduced_event_timing import exact_time
from .reduced_growth_continuation import GrowthBlocked, LIVE, _reserve
from .reduced_pending_events import make_pending_event


def resources(event):
    return [(item["kind"], item["id"]) for item in event["resources"]]


def capillary_key(event):
    return (event["entry_pressure_pa"] or 0., event["candidate_throat_id"]
            if event["candidate_throat_id"] is not None else -1,
            event["source_pore_id"] if event["source_pore_id"] is not None else -1,
            event["target_pore_id"],event["event_id"])


def commitment(event):
    return (not bool(event["claims"]), not bool(event["initiated"]))


def claim_decision(event, reason, occupied=()):
    return {"event_id":event["event_id"],"owner_id":event["owner_id"],"reason":reason,
            "resources":event["resources"],"blocking_events":sorted(occupied)}


def select_exclusive(candidates, volume_rates, *, reserved=None):
    """Offer one capillary-priority candidate per owner; retry losers on their next frontier."""
    held = dict(reserved or {})
    by_owner = defaultdict(list)
    for event in candidates:
        by_owner[event["owner_id"]].append(event)
    queues = {owner:deque(sorted(events,key=lambda e:(commitment(e),capillary_key(e))))
              for owner,events in by_owner.items()}
    active = []
    accepted = []
    decisions = []

    def offer(owner):
        if not queues[owner]:
            return
        event = queues[owner].popleft()
        q = volume_rates.get(owner,0.)
        deficit = event["current_sub_event_deficit_m3"]
        arrival = exact_time(deficit,q) if deficit and q>0 else math.inf
        heapq.heappush(active,(commitment(event),arrival,capillary_key(event),owner,event))

    for owner in queues:
        offer(owner)
    while active:
        _,arrival,_,owner,event = heapq.heappop(active)
        clashes = {held[key] for key in resources(event) if key in held and held[key]!=event["event_id"]}
        if clashes:
            row = claim_decision(event,"exclusive_throat_or_target_claim",clashes)
            row["forecast_s"] = float(arrival) if arrival!=math.inf else None
            decisions.append(row)
            offer(owner)
            continue
        accepted.append(event)
        held.update((key,event["event_id"]) for key in resources(event))
        for alternative in queues[owner]:
            if alternative["claims"] or alternative["initiated"]:
                decisions.append(claim_decision(alternative,"owner_obligation_deferred_inventory_retained",
                                                [event["event_id"]]))
    return sorted(accepted,key=lambda e:e["event_id"]),decisions


def arbitrate(network, state, capillary, pending, selected, budget, decisions):
    """Revalidate current obligations and conserve every supported positive rate."""
    positive = {r["identity_id"]:r["net_m3_per_s"] for r in budget["records"]
                if r["identity_kind"]=="physical_owner" and r["net_mol_per_s"]>0}
    live = [e for e in pending if e["status"] in LIVE]
    for event in live:
        if event["status"]=="blocked" or event["requires_contact_revalidation"]:
            raise GrowthBlocked("unsupported_incumbent_obligation",events=[claim_decision(event,event["reason"])])
    held = {e["owner_id"] for e in live if e["owner_kind"]=="physical"}
    preferred = [r for r in selected["records"] if r.get("continuation_available") and
                 r["physical_cluster_id"] not in held and r["physical_cluster_id"] in positive]
    for record in preferred:
        if record.get("requires_contact_revalidation") or record["status"] in ("completed","blocked"):
            raise GrowthBlocked("unsupported_prior_contact_or_inventory", candidate=record)
    candidates = [*live]
    for record in [*preferred,*selected["frontier"]]:
        owner = record["owner_id"]
        if owner in held or owner not in positive:
            continue
        pore,throat = record["target_pore_id"],record["candidate_throat_id"]
        candidates.append(make_pending_event(network,state,capillary,record,
            event_id=f"growth:{owner}:{throat}:{pore}:{state['revision'][:16]}"))
    # Independent nuclei have their own positive inventory contribution in
    # Step 12a. The existing self-fill source remains implicit in timing.
    nuclei = {r["interface_ids"][0]:f"nucleus-self-fill:{r['identity_id']}" for r in budget["records"]
              if r["identity_kind"]=="independent_nucleus" and r["net_mol_per_s"]>0}
    winners,decision_rows = select_exclusive(candidates,positive,
                                              reserved={("pore",p):eid for p,eid in nuclei.items()})
    decisions.extend(decision_rows)
    missing = sorted(positive.keys()-{e["owner_id"] for e in winners if e["owner_kind"]=="physical"})
    if missing:
        raise GrowthBlocked("positive_owner_has_no_exclusive_storage",owners=missing,claim_decisions=decision_rows)
    return _reserve(network,state,capillary,winners)


def reconcile_after_contact(network, state, capillary, refreshed, previous, decisions):
    """Reacquire claims on the merged revision. Preserve a surviving incumbent."""
    incumbent = {e["event_id"]:set(resources(e)) for e in previous}
    handled = []
    held = {}
    ordered = sorted(refreshed,key=lambda e:(
        not bool(set(resources(e)) & incumbent.get(e["event_id"],set())),
        not bool(e["initiated"]),capillary_key(e)))
    for event in ordered:
        if event["status"] in ("completed","cancelled"):
            handled.append(event)
            continue
        clashes = {held[key] for key in resources(event) if key in held}
        if clashes:
            reason = "contact_revalidated_duplicate_capacity_inventory_retained"
            decisions.append(claim_decision(event,reason,clashes))
            handled.append({**event,"status":"cancelled","reason":reason,"claims":[],
                            "history":[*event["history"],{"action":"step12d_claim_cancelled","reason":reason}]})
            continue
        held.update((key,event["event_id"]) for key in resources(event))
        handled.append(event)
    cancelled = [e for e in handled if e["status"]=="cancelled"]
    return _reserve(network,state,capillary,[e for e in handled if e["status"]!="cancelled"])+cancelled

