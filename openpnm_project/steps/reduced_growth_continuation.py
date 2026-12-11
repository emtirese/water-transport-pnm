"""Step 12c. One validated Level A positive-growth transaction."""
from collections import defaultdict
from fractions import Fraction
import math

import numpy as np

from . import reduced_cluster_mass_balance as mb
from .reduced_event_timing import evaluate_event_timing, exact_time
from .reduced_event_volume import event_revision
from .reduced_invasion_candidates import select_reduced_invasion_candidates
from .reduced_liquid_ownership import build_evolution_state, validate_evolution_state
from .reduced_pending_events import (
    detect_capacity_conflicts, make_pending_event, pending_from_json, pending_to_json,
    refresh_pending, reserve_pending_events,
)

LIVE = {"proposed", "reserved", "filling_pore", "filling_throat", "at_target", "blocked"}


class GrowthBlocked(ValueError):
    def __init__(self, reason, **evidence):
        super().__init__(reason)
        self.reason = reason
        self.evidence = evidence


def _reserve(network, state, capillary, events):
    claims = [claim for event in events for claim in event["claims"]]
    conflicts = detect_capacity_conflicts(events,claims)
    if conflicts:
        raise GrowthBlocked("competing_capacity_requires_step12d",conflicts=conflicts)
    reservation = reserve_pending_events(network,state,capillary,events,claims=claims)
    if reservation["blocked"] or reservation["conflicts"]:
        raise GrowthBlocked("competing_capacity_requires_step12d",reservation=reservation)
    # The pending refresh can produce a NumPy bool for a newly attached
    # front. The persisted Step 9 event contract uses JSON booleans.
    return [{**event,"initiated":bool(event["initiated"])} for event in reservation["events"]]


def plan_growth(*, network, state, capillary, pending, arbitration=None, delegate_retraction=False, **rates):
    """Continue existing obligations first, then select per-owner capillary stages."""
    validate_evolution_state(network,state,capillary)
    if not state["evolution_compatible"] or np.any(state["throat.isolated"] & (state["throat.liquid_volume"]>0)):
        raise GrowthBlocked("unresolved_or_isolated_inventory")
    revision = event_revision(state,capillary)
    if any(e["revision"]!=revision for e in pending):
        raise ValueError("Stale growth claim")
    if pending_from_json(pending_to_json(pending),network,state,capillary)!=list(pending):
        raise ValueError("Invalid pending growth ensemble")
    budget = mb.evaluate_cluster_mass_balance(network,state,rates["vapor"],capillary,
        boundary=rates["boundary"],provenance=rates["provenance"],fingerprint=rates["fingerprint"],
        water_density_kg_per_m3=rates["water_density_kg_per_m3"])
    negative = [row for row in budget["records"] if row["net_mol_per_s"]<0]
    if negative and not delegate_retraction:
        raise GrowthBlocked("signed_rate_requires_retraction",owners=negative)
    selected = select_reduced_invasion_candidates(network,state,capillary,pending_events=pending)
    if arbitration is not None:
        live = arbitration(network,state,capillary,pending,selected,budget)
        timing = evaluate_event_timing(network=network,state=state,capillary=capillary,pending=live,
                                       delegate_retraction=delegate_retraction,**rates)
        if timing["status"]!="ready":
            raise GrowthBlocked("no_positive_growth_event" if timing["status"]=="quiescent" else "timing_not_authorized",
                                blocks=timing["blocks"],minimum_s=timing["minimum_s"])
        return timing,live
    live = [e for e in pending if e["status"] in LIVE]
    for owner in {e["owner_id"] for e in live if e["owner_kind"]=="physical"}:
        if sum(e["owner_kind"]=="physical" and e["owner_id"]==owner for e in live)>1:
            raise GrowthBlocked("owner_has_competing_obligations",owner=owner)
    held = {e["owner_id"] for e in live if e["owner_kind"]=="physical"}
    positive = {r["identity_id"] for r in budget["records"]
                if r["identity_kind"]=="physical_owner" and r["net_mol_per_s"]>0}
    for record in selected["records"]:
        owner = record["physical_cluster_id"]
        if owner in held or owner not in positive:
            continue
        if not (record.get("candidate_available") or record.get("continuation_available")):
            raise GrowthBlocked("positive_owner_has_no_supported_storage",owner=owner,candidate=record)
        if record.get("requires_contact_revalidation"):
            raise GrowthBlocked("contact_requires_step12d",candidate=record)
        p,t = record["target_pore_id"],record["candidate_throat_id"]
        live.append(make_pending_event(network,state,capillary,record,
            event_id=f"growth:{owner}:{t}:{p}:{state['revision'][:16]}"))
    if any(e["status"]=="blocked" for e in live):
        raise GrowthBlocked("blocked_incumbent_pending_event",events=[e for e in live if e["status"]=="blocked"])
    live = _reserve(network,state,capillary,live)
    timing = evaluate_event_timing(network=network,state=state,capillary=capillary,pending=live,**rates)
    if timing["status"]!="ready":
        raise GrowthBlocked("no_positive_growth_event" if timing["status"]=="quiescent" else "timing_not_authorized",
                            blocks=timing["blocks"],minimum_s=timing["minimum_s"])
    return timing,live


def _storage_value(old, cap, rate, interval, limiting, *, element, index):
    desired = Fraction(old)+Fraction(rate)*interval
    if not limiting and desired>=Fraction(cap):
        raise GrowthBlocked("exact_capacity_mismatch",element=element,index=index)
    stored = cap if limiting else float(desired)
    if stored<=old or (not limiting and stored>=cap):
        raise GrowthBlocked("unrepresentable_local_increment",element=element,index=index,
                            old_m3=old,proposed_m3=stored,capacity_m3=cap,
                            expected_increment_m3=float(Fraction(rate)*interval))
    error = float(Fraction(stored)-desired)
    bound = math.ulp(stored)
    if abs(error)>bound:
        raise GrowthBlocked("local_storage_roundoff_exceeds_ulp",element=element,index=index,error_m3=error,bound_m3=bound)
    return stored,error,bound


def apply_growth_plan(network, state, capillary, timing, events, *, contact_policy=None, shared_interval=None):
    """Stage growth on a copy. Caller must validate the post-event vapor before publication."""
    if timing["event_revision"]!=event_revision(state,capillary) or timing["elapsed_time_s"]!=state["elapsed_time_s"]:
        raise ValueError("Stale growth plan")
    eligible = [r for r in timing["rows"] if r["reason"]=="admissible_positive_growth"]
    leaders = [r for r in eligible if r["limiting"]]
    dt = timing["authorized_interval_s"]
    if timing["status"]!="ready" or not leaders or dt is None:
        raise GrowthBlocked("no_authorized_growth_plan")
    interval = exact_time(leaders[0]["current_stage_deficit_m3"],leaders[0]["volume_rate_m3_per_s"])
    if shared_interval is not None:
        if not 0<shared_interval<=interval:
            raise ValueError("Shared event interval exceeds the nearest growth transition")
        interval = shared_interval
        dt = float(interval)
        eligible = [{**row,"limiting":exact_time(row["current_stage_deficit_m3"],row["volume_rate_m3_per_s"])==interval}
                    for row in eligible]
    t0 = state["elapsed_time_s"]
    elapsed = float(Fraction(t0)+interval)
    if not math.isfinite(elapsed) or elapsed<=t0:
        raise GrowthBlocked("positive_interval_below_elapsed_time_resolution",
                            time_s=t0,step_s=dt,time_ulp_s=math.ulp(t0),limiting_rows=leaders)

    pv,tv,po,to,src,dst,contact = [state[key].copy() for key in ("pore.liquid_volume","throat.liquid_volume",
         "pore.liquid_owner_id","throat.liquid_owner_id","throat.invasion_source_pore","throat.invasion_target_pore",
         "throat.endpoint_contact")]
    lookup = {e["event_id"]:e for e in events}
    claims = set()
    new_owner = max(network.Np,int(np.max(po,initial=-1))+1,int(np.max(to,initial=-1))+1,
                    state.get("owner_id_high_watermark",-1)+1)
    ledger = []
    for row in eligible:
        event = lookup.get(row["event_id"])
        p,t = row["pore_id"],row["throat_id"]
        is_throat = row["stage"]=="filling_throat"
        element,index = ("throat",t) if is_throat else ("pore",p)
        if (element,index) in claims:
            raise GrowthBlocked("competing_stage_resource_requires_step12d",element=element,index=index)
        claims.add((element,index))
        volume = tv if is_throat else pv
        before = float(volume[index])
        capacity = float(state[element+".liquid_capacity"][index])
        stored,error,bound = _storage_value(before,capacity,row["volume_rate_m3_per_s"],interval,row["limiting"],
                                          element=element,index=index)
        volume[index] = stored
        owner = row["identity_id"]
        if row["identity_kind"]=="independent_nucleus":
            if is_throat or before>0 or po[p]>=0:
                raise ValueError("Independent nucleus cannot accumulate into existing inventory")
            owner = new_owner
            new_owner += 1
            po[p] = owner
        elif is_throat:
            source = event["source_pore_id"]
            to[t],src[t],dst[t] = owner,source,p
            contact[t,int(network.conns[t,1]==source)] = True
        else:
            if po[p] not in (-1,owner):
                raise GrowthBlocked("target_independently_owned",pore=p,owner=owner,target_owner=int(po[p]))
            po[p] = owner
            if t is not None:
                if not state["throat.full"][t] or to[t]!=owner:
                    raise ValueError("Target-body filling requires an existing full supplying throat")
                contact[t,int(network.conns[t,1]==p)] = True
        ledger.append({"event_id":row["event_id"],"identity_kind":row["identity_kind"],"identity_id":row["identity_id"],
            "owner_id":owner,"pore_id":p,"throat_id":t,"element":element,"index":index,"limiting":row["limiting"],
            "before_m3":before,"after_m3":stored,"capacity_m3":capacity,"remaining_m3":capacity-stored,
            "q_mol_per_s":row["molar_rate_mol_per_s"],"credited_m3":float(Fraction(row["volume_rate_m3_per_s"])*interval),
            "stored_delta_m3":stored-before,"roundoff_m3":error,"local_roundoff_bound_m3":bound})

    established = []
    for e in ledger:
        if e["element"]!="throat" or not e["limiting"]:
            continue
        t,p,owner = e["throat_id"],e["pore_id"],e["owner_id"]
        if po[p]>=0 and po[p]!=owner and contact_policy is None:
            raise GrowthBlocked("full_throat_arrival_requires_step12d_contact",
                                stage=e,target_owner=int(po[p]),target_liquid_m3=float(pv[p]),
                                endpoint_contact=contact[t].tolist(),time_s=elapsed)
        if pv[p]>0:
            contact[t,int(network.conns[t,1]==p)] = True
            established.append({"throat":t,"source":int(src[t]),"target":p,"owners":[owner,int(po[p])]})

    child = build_evolution_state(network,{**state,"pore.liquid_volume":pv,"throat.liquid_volume":tv,
                                  "elapsed_time_s":elapsed},capillary,pore_owner=po,throat_owner=to,
                endpoint_contact=contact,source_pore=src,target_pore=dst,isolated=state["throat.isolated"],
                active_equilibrium_mask=state[mb.ACTIVE],prospective_nucleus_ids=state["pore.prospective_nucleus_id"],
                _prescribed_join=contact_policy is not None)
    if "owner_id_high_watermark" in state:
        child["owner_id_high_watermark"] = new_owner-1
    if contact_policy is not None and established:
        # Contact can relabel ownership only. Every volume must already be
        # explained by the timed storage ledger before the graph is joined.
        np.testing.assert_array_equal(child["pore.liquid_volume"],pv)
        np.testing.assert_array_equal(child["throat.liquid_volume"],tv)
    decisions = []
    closed, next_events = pending_after_growth(network,state,child,capillary,events,ledger,
                                               reconcile=contact_policy,decisions=decisions)
    audit = conservation(state,child,timing,ledger,dt)
    result = {"state":child,"pending":next_events,"completed":closed,"ledger":ledger,"conservation":audit,
            "interval_s":dt,"elapsed_clock_increment_s":elapsed-t0,"before_s":t0,"after_s":elapsed}
    if contact_policy is not None:
        result.update(contacts=established,owner_lineage=child["lineage"], contact_claim_decisions=decisions,
                      owner_remap=child["owner_remap"])
    return result


def pending_after_growth(network, parent, child, capillary, events, ledger, *, reconcile=None, decisions=None):
    """Revalidate stage obligations on the candidate geometry."""
    by_id = {row["event_id"]:row for row in ledger}
    old_ids = {e["event_id"] for e in events}
    current = []
    revision = event_revision(child,capillary)
    validate_evolution_state(network,child,capillary)
    for event in events:
        row = by_id.get(event["event_id"])
        if row and row["element"]=="throat" and row["limiting"]:
            # The next stage is derived from the completed geometry. This
            # rebuilt record is published only after a successful rate refresh.
            proposal = event
            if reconcile is not None:
                proposal = {**event,"owner_id":child["owner_remap"].get(str(event["owner_id"]),event["owner_id"])}
            fresh = make_pending_event(network,child,capillary,proposal,event_id=event["event_id"],
                                       initiation_key=event["initiation_key"])
            fresh["history"] = [*event["history"],{"action":"throat_stage_completed","previous_revision":event["revision"]}]
        else:
            fresh = refresh_pending(network,child,capillary,event,allow_revalidation=True,
                                    _validated=True,_revision=revision)
        current.append(fresh)
    for row in ledger:
        if row["event_id"] not in old_ids:
            fresh = make_pending_event(network,child,capillary,{"target_pore_id":row["pore_id"]},event_id=row["event_id"])
            fresh["history"].append({"action":"independent_nucleus_promoted","nucleus_id":row["identity_id"],
                                     "owner_id":row["owner_id"],"parent_state_revision":parent["revision"]})
            current.append(fresh)
    if any(e["status"]=="blocked" or e.get("requires_contact_revalidation") for e in current):
        raise GrowthBlocked("post_event_obligation_requires_revalidation",
                            events=[e for e in current if e["status"]=="blocked" or e.get("requires_contact_revalidation")])
    if reconcile is None:
        current = _reserve(network,child,capillary,current)
    else:
        current = reconcile(network,child,capillary,current,events,decisions)
    closed = [e for e in current if e["status"] in ("completed","cancelled")]
    live = [e for e in current if e["status"] not in ("completed","cancelled")]
    if pending_from_json(pending_to_json(live),network,child,capillary)!=live:
        raise ValueError("Post-event live claims fail round-trip validation")
    return closed,live


def conservation(parent,child,timing,ledger,dt):
    amount = math.fsum(r["credited_m3"] for r in ledger)
    delta = math.fsum(r["stored_delta_m3"] for r in ledger)
    residual = delta-amount
    bound = math.fsum(r["local_roundoff_bound_m3"] for r in ledger)+32*np.finfo(float).eps*amount
    if abs(residual)>bound:
        raise ValueError("Unaccounted common-interval storage residual")
    parent_audit,child_audit = (s["inventory_audit"] for s in (parent,child))
    inventory_delta = child_audit["total_liquid_volume_m3"]-parent_audit["total_liquid_volume_m3"]
    inventory_bound = parent_audit["tolerance_m3"]+child_audit["tolerance_m3"]+bound
    per_owner = defaultdict(list)
    remap = child["owner_remap"]
    for row in ledger:
        per_owner[remap.get(str(row["owner_id"]),row["owner_id"])].append(row["stored_delta_m3"])
    old_by_survivor = defaultdict(list)
    for owner,record in parent_audit["owner_inventory"].items():
        old_by_survivor[remap.get(owner,int(owner))].append(record["liquid_volume_m3"])
    owner_checks = []
    for owner in sorted(set(old_by_survivor)|{int(k) for k in child_audit["owner_inventory"]}):
        a = math.fsum(old_by_survivor[owner])
        b = child_audit["owner_inventory"].get(str(owner),{}).get("liquid_volume_m3",0.)
        change = math.fsum(per_owner[owner])
        if abs(b-a-change)>64*np.finfo(float).eps*max(a,b,abs(change)):
            raise ValueError("Per-owner credited liquid does not reconcile to physical inventory")
        owner_checks.append({"owner_id":int(owner),"before_m3":a,"after_m3":b,"element_delta_m3":change,
                             "residual_m3":(b-a)-change})
    if abs(inventory_delta-delta)>inventory_bound:
        raise ValueError("Aggregate child inventory disagrees with element changes")
    vapor = timing["initial_vapor_balance"]
    ratio = timing["water_density_kg_per_m3"]/timing["water_molar_mass_kg_per_mol"]
    vapor_integral = None
    if vapor is not None:
        net_input = (vapor[mb.GEN]-vapor[mb.OUT])*dt
        vapor_integral = net_input-delta*ratio
        allowed = vapor["tolerance_mol_per_s"]*dt+bound*ratio
        if abs(vapor_integral)>allowed:
            raise ValueError("Integrated signed vapor balance does not reconcile to liquid update")
    return {"integrated_owner_growth_m3":amount,"actual_element_change_m3":delta,
            "audited_total_difference_m3":inventory_delta,"storage_residual_m3":residual,
            "relative_storage_residual":residual/amount,"storage_bound_m3":bound,
            "signed_element_roundoff_m3":math.fsum(r["roundoff_m3"] for r in ledger),
            "initial_vapor_balance":vapor,"integrated_vapor_residual_mol":vapor_integral,"owners":owner_checks}

