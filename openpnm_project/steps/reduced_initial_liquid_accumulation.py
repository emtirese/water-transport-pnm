"""Step 12b. One synchronized first interval on an independent-nucleus state."""
from fractions import Fraction
import hashlib
import json
import math

import numpy as np

from .reduced_event_timing import evaluate_event_timing, exact_time
from .reduced_event_volume import event_revision
from .reduced_cluster_mass_balance import snapshot_fingerprint
from .reduced_liquid_ownership import build_evolution_state, validate_evolution_state, state_revision
from .reduced_pending_events import make_pending_event, reserve_pending_events, pending_to_json, pending_from_json


def initial_pore_increments(plan, capacities):
    """Derive first-interval numbers without publishing or mutating a state."""
    dt = plan["authorized_interval_s"]
    participants = [r for r in plan["rows"] if r["reason"] == "admissible_positive_growth"]
    limits = [r for r in participants if r["limiting"]]
    if not limits or dt is None:
        raise ValueError("No authorized first interval")
    exact_dt = exact_time(limits[0]["current_stage_deficit_m3"], limits[0]["volume_rate_m3_per_s"])
    increments = np.zeros(len(capacities))
    adjustments = []
    for row in participants:
        p = row["pore_id"]
        rate = row["volume_rate_m3_per_s"]
        capacity = float(capacities[p])
        if increments[p] != 0 or row["current_stage_deficit_m3"] != capacity:
            raise ValueError("Duplicate or incompatible dry pore capacity")
        mathematical = exact_dt * Fraction(rate)
        raw = rate * dt
        if mathematical > Fraction(capacity) or bool(mathematical == capacity) != row["limiting"]:
            raise ValueError("Event minimum and local capacity disagree")
        represented = capacity if row["limiting"] else raw
        reason = "exact_limiting_completion"
        if not row["limiting"] and represented >= capacity:
            represented = float(mathematical)
            reason = "nonlimiting_exact_product_rounding"
        if not math.isfinite(represented) or not 0 < represented <= capacity:
            raise ValueError(f"Unrepresentable positive liquid increment at pore {p}")
        if not row["limiting"] and represented == capacity:
            raise ValueError(f"Nonlimiting pore {p} cannot be represented as partial")
        local_bound = 4 * math.ulp(represented)
        if abs(Fraction(represented)-mathematical) > Fraction(local_bound) or abs(represented-raw) > local_bound:
            raise ValueError(f"Local multiplication/representation error at pore {p}")
        if represented != raw:
            adjustments.append({"pore_id":p,"reason":reason,"raw_m3":raw,"stored_m3":represented,
                                "signed_adjustment_m3":represented-raw,"local_bound_m3":local_bound})
        increments[p] = represented
    return increments, adjustments


def inventory_ledger(plan, state, adjustments, coords):
    volume = math.fsum(state["pore.liquid_volume"]) + math.fsum(state["throat.liquid_volume"])
    density, molar_mass = plan["water_density_kg_per_m3"], plan["water_molar_mass_kg_per_mol"]
    dt = plan["authorized_interval_s"]
    summed_rate = math.fsum(r["volume_rate_m3_per_s"] for r in plan["rows"])
    signed_adjustment = math.fsum(r["signed_adjustment_m3"] for r in adjustments)
    expected = dt * summed_rate
    residual = volume-expected
    arithmetic = 32*np.finfo(float).eps*max(volume, expected)
    allowed = arithmetic + math.fsum(abs(r["signed_adjustment_m3"]) for r in adjustments)
    if abs(residual-signed_adjustment)>arithmetic or abs(residual)>allowed:
        raise ValueError("First-event stored volume fails integrated rate balance")
    owner_volume = math.fsum(row["liquid_volume_m3"] for row in state["inventory_audit"]["owner_inventory"].values())
    if abs(owner_volume-volume)>arithmetic:
        raise ValueError("Owner inventory fails exact-once volume audit")

    z = coords[:,2]
    pore_volume = state["pore.liquid_volume"]
    capacities = state["pore.liquid_capacity"]
    layers = []
    for level in sorted(set(z)):
        layer = z==level
        cap = math.fsum(capacities[layer])
        pv = math.fsum(pore_volume[layer])
        layers.append({"z_m":float(level),"liquid_m3":pv,"pore_capacity_m3":cap,
                       "pore_body_saturation":pv/cap if cap else None})
    if abs(math.fsum(row["liquid_m3"] for row in layers)-volume)>arithmetic:
        raise ValueError("Through-plane inventory does not reconcile")

    stored_moles = density/molar_mass * volume
    vapor = plan["initial_vapor_balance"]
    integrated = None
    if vapor is not None:
        source_outlet = math.fsum((vapor["generated_water_rate_mol_per_s"],-vapor["vapor_outlet_rate_mol_per_s"]))
        r_step = math.fsum((source_outlet*dt,-stored_moles))
        initial_integral = vapor["eq18_residual_mol_per_s"]*dt
        relation = r_step - (initial_integral - density/molar_mass*residual)
        mole_arithmetic = 64*np.finfo(float).eps*max(stored_moles,abs(source_outlet*dt))
        tol = dt*vapor["tolerance_mol_per_s"] + density/molar_mass*allowed + mole_arithmetic
        if abs(relation)>mole_arithmetic or abs(r_step)>tol:
            raise ValueError("Integrated vapor and stored-liquid balance does not reconcile")
        integrated = {"initial_vapor":vapor,"initial_attribution_residuals_mol_per_s":plan["initial_attribution_residuals"],
                      "initial_excluded_absolute_rate_mol_per_s":plan["initial_excluded_absolute_rate_mol_per_s"],
                      "initial_eq18_residual_integral_mol":initial_integral,"source_minus_outlet_integral_mol":source_outlet*dt,
                      "integrated_residual_mol":r_step,"residual_relation_error_mol":relation,
                      "mole_arithmetic_bound_mol":mole_arithmetic,"integrated_tolerance_mol":tol}
    pore_capacity = math.fsum(capacities)
    throat_capacity = math.fsum(state["throat.liquid_capacity"])
    return {"actual_m3":volume,"expected_m3":expected,"actual_kg":volume*density,
            "expected_kg":expected*density,"actual_mol":stored_moles,"expected_mol":expected*density/molar_mass,
            "volume_residual_m3":residual,"mass_residual_kg":residual*density,"inventory_residual_mol":residual*density/molar_mass,
            "owner_volume_m3":owner_volume,"signed_adjustment_m3":signed_adjustment,
            "arithmetic_bound_m3":arithmetic,"inventory_tolerance_m3":allowed,"adjustments":adjustments,
            "pore_capacity_m3":pore_capacity,"throat_capacity_m3":throat_capacity,
            "domain_saturation":volume/(pore_capacity+throat_capacity),"pore_body_saturation":volume/pore_capacity,
            "layers":layers,"integrated_vapor":integrated}


def advance_initial_liquid_once(plan, *, network, state, capillary, pending=(), **rate_inputs):
    """Publish a validated child copy for precisely one supported dry-state event."""
    if (state["elapsed_time_s"] != 0 or state["pore.liquid_volume"].any() or state["throat.liquid_volume"].any()
        or state["physical_cluster_count"] or state["throat.endpoint_contact"].any()
        or not state["evolution_compatible"] or pending):
        raise ValueError("First interval requires dry zero-time state without prior pending events")
    actual = evaluate_event_timing(network=network,state=state,capillary=capillary,pending=pending,**rate_inputs)
    if plan != actual:
        raise ValueError("Stale or forged first-event plan")
    if plan["status"] != "ready":
        raise ValueError(f"Cannot advance initial plan ({plan['status']}): {plan['blocks']}")
    if any(r["identity_kind"]!="independent_nucleus" or r["throat_id"] is not None for r in plan["rows"]):
        raise ValueError("Only independent self-fill is authorized")

    increments, adjustments = initial_pore_increments(plan,state["pore.liquid_capacity"])
    positive = increments>0
    owners = np.where(positive,np.arange(network.Np),-1)
    child = build_evolution_state(network,{**state,"pore.liquid_volume":increments,
        "elapsed_time_s":plan["authorized_interval_s"]},capillary,pore_owner=owners,
        endpoint_contact=state["throat.endpoint_contact"],
        active_equilibrium_mask=state["pore.active_equilibrium_interface"],
        prospective_nucleus_ids=state["pore.prospective_nucleus_id"])
    if child["physical_cluster_count"]!=int(positive.sum()):
        raise ValueError("First-event physical owners are not independent")
    validate_evolution_state(network,child,capillary)
    geometry, lineage = [], []
    for row in plan["rows"]:
        p = row["pore_id"]
        if not positive[p]:
            continue
        event = make_pending_event(network,child,capillary,{"target_pore_id":p},event_id=row["event_id"])
        if event["owner_kind"]!="physical" or event["owner_id"]!=int(owners[p]):
            raise ValueError("Pending promotion did not recover physical owner")
        origin = {"nucleus_id":row["identity_id"],"pore_id":p,"physical_owner_id":int(owners[p]),
                  "event_id":row["event_id"],"completed":bool(child["pore.full"][p])}
        event["history"].append({"action":"independent_nucleus_promoted","parent_event_revision":plan["event_revision"],**origin})
        geometry.append(event)
        lineage.append(origin)
    reservations = reserve_pending_events(network,child,capillary,geometry)
    events = reservations["events"]
    if reservations["blocked"] or reservations["conflicts"]:
        raise ValueError("First-interval independent events have conflicting capacity claims")
    if pending_from_json(pending_to_json(events),network,child,capillary)!=events:
        raise ValueError("Post-event ensemble fails validated round trip")
    completed = [e for e in events if e["status"]=="completed"]
    live = [e for e in events if e["status"]!="completed"]
    if ({e["event_id"] for e in completed}!=set(plan["minimizer_event_ids"])
        or any(e["status"]!="filling_pore" or len(e["claims"])!=1 for e in live)
        or any(e["claims"] for e in completed)):
        raise ValueError("Unexpected pending obligations after first-event promotion")
    ledger = inventory_ledger(plan,child,adjustments,network.coords)
    if (state["elapsed_time_s"]!=0 or pending
        or state_revision(network,state)!=plan["initial_state_revision"]
        or event_revision(state,capillary)!=plan["event_revision"]
        or snapshot_fingerprint(network,state,rate_inputs["vapor"],rate_inputs["boundary"],
                                rate_inputs["provenance"])!=plan["source_fingerprint"]):
        raise ValueError("Initial state or rate binding changed before first-event commit")
    transaction = hashlib.sha256(json.dumps(plan,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return {"schema":"reduced_initial_liquid_accumulation_v1","transaction_id":transaction,
            "parent_state_revision":state["revision"],"parent_rate_fingerprint":plan["source_fingerprint"],
            "state":child,"ledger":ledger,"lineage":lineage,"events":events,"claims":reservations["claims"],
            "completed_count":len(completed),"unfinished_count":len(live),"physical_advancement_count":1}

