"""Step 10d common clock for physically supported signed owner stages."""
from collections import defaultdict
from functools import partial
import math

import numpy as np

from . import reduced_cluster_mass_balance as mb
from .reduced_capillary_competition import arbitrate, reconcile_after_contact
from .reduced_event_timing import exact_time
from .reduced_event_volume import event_revision
from .reduced_growth_continuation import GrowthBlocked, apply_growth_plan, plan_growth
from .reduced_retraction import apply_withdrawal, reconstruct_retraction, select_retraction, withdrawal_stages


def plan_signed_interval(network, state, capillary, pending, rates, drainage, dry_conductance):
    retreat = select_retraction(network=network,state=state,capillary=capillary,drainage=drainage,
                                dry_conductance=dry_conductance,**rates)
    records = retreat["budget"]["records"]
    positive = any(r["net_mol_per_s"]>0 for r in records)
    negative = any(r["net_mol_per_s"]<0 for r in records)
    if not (positive or negative):
        raise GrowthBlocked("no_signed_event")
    stages = withdrawal_stages(retreat,shared_clock=True) if negative else []
    decisions = []
    timing,events = (plan_growth(network=network,state=state,capillary=capillary,pending=pending,
                          arbitration=partial(arbitrate,decisions=decisions),delegate_retraction=negative,**rates)
                     if positive else (None,[]))
    times = [stage[3] for stage in stages]
    if timing is not None:
        times.extend(exact_time(row["current_stage_deficit_m3"],row["volume_rate_m3_per_s"])
                     for row in timing["rows"] if row["limiting"])
    return {"interval":min(times),"timing":timing,"growth_events":events,"growth_claim_decisions":decisions,
            "retreat":retreat,"withdrawal_stages":stages,"revision":event_revision(state,capillary)}


def interrupted_full_throats(state, plan):
    """Candidates whose full-throat endpoint motion precedes the timed horizon."""
    interruptions = []
    for candidate,_rate,magnitude,emptying_time in plan["withdrawal_stages"]:
        t = candidate["index"]
        if candidate["element"]=="throat" and state["throat.full"][t] and emptying_time>plan["interval"]:
            requested = float(magnitude*plan["interval"])
            interruptions.append({**candidate,"proposed_interval_s":float(plan["interval"]),
                                  "requested_withdrawal_m3":requested,
                                  "proposed_remaining_m3":candidate["inventory_m3"]-requested})
    return interruptions


def release_interrupted_contacts(network, capillary, state, pending, drainage, plan, interruptions):
    """Apply a zero-volume-change onset on a disposable snapshot."""
    pairs = []
    for row in interruptions:
        throat,target = row["index"],row["gas_pore"]
        declared = {p for t,p in drainage.open_throat_mouths if t==throat}
        if (drainage.mode!="capillary_priority" or declared!={target} or
                not state["throat.endpoint_contact"][throat].all() or
                state["throat.invasion_target_pore"][throat]!=target or
                not 0<state["pore.liquid_volume"][target]<state["pore.liquid_capacity"][target]):
            raise GrowthBlocked("ambiguous_or_unsupported_directional_recession_onset",interruption=row,
                                declared_mouths=sorted(declared))
        pairs.append((throat,target))
    empty_ledger = {"revision":plan["revision"],"ledger":[],"after_s":state["elapsed_time_s"],
                    "inventories":{k:state[k+".liquid_volume"] for k in ("pore","throat")}}
    return reconstruct_retraction(network,capillary,state,pending,empty_ledger,onset=pairs)


def stage_signed_interval(network, state, capillary, pending, plan, *, opened_full_throats=()):
    if plan["revision"]!=event_revision(state,capillary):
        raise GrowthBlocked("stale_signed_event_plan")
    interval = plan["interval"]
    timing,stages = plan["timing"],plan["withdrawal_stages"]
    before = state
    events,closed = pending,[]
    if timing is not None:
        growth_timing = {**timing,"initial_vapor_balance":None} if stages else timing
        growth = apply_growth_plan(network,state,capillary,growth_timing,plan["growth_events"],
                                   contact_policy=reconcile_after_contact,shared_interval=interval)
        state,events,closed = (growth[k] for k in ("state","pending","completed"))
        growth_rows = [{**r,"direction":"growth","requested_signed_m3":r["credited_m3"],
                        "stored_signed_m3":r["stored_delta_m3"],"roundoff_bound_m3":r["local_roundoff_bound_m3"]}
                       for r in growth["ledger"]]
    else:
        growth,growth_rows = None,[]
    if stages:
        retreat = apply_withdrawal(before,plan["retreat"],stages,interval,shared_clock=True)
        _check_cross_sign_dependencies(network,before,growth,retreat["ledger"])
        combined = {k:state[k+".liquid_volume"].copy() for k in ("pore","throat")}
        for row in retreat["ledger"]:
            combined[row["element"]][row["index"]] = row["after_m3"]
        event = {**retreat,"inventories":combined,"revision":event_revision(state,capillary)}
        child,pending,cancelled,topology = reconstruct_retraction(network,capillary,state,events,event,
                                                  opened_full_throats=opened_full_throats)
        closed = [*closed,*cancelled]
        retreat_rows = [{**r,"direction":"retraction","requested_signed_m3":-r["requested_withdrawal_m3"],
                         "stored_signed_m3":r["signed_storage_change_m3"],"roundoff_bound_m3":r["local_bound_m3"]}
                        for r in retreat["ledger"]]
    else:
        child,pending,topology,retreat_rows = state,events,{"lost_contacts":[],"lineage":[]},[]
    ledger = growth_rows+retreat_rows
    return {"state":child,"pending":pending,"completed":closed,
            "trace":{"ledger":ledger,"before_s":before["elapsed_time_s"],"after_s":child["elapsed_time_s"],
            "interval_s":float(interval),"exact_interval":[str(interval.numerator),str(interval.denominator)],
            "growth_contacts":[] if growth is None else growth["contacts"],
            "growth_owner_remap":{} if growth is None else growth["owner_remap"],
            "growth_claim_decisions":plan["growth_claim_decisions"],
            "post_growth_claim_decisions":[] if growth is None else growth["contact_claim_decisions"],
            "retraction_lineage":topology["lineage"],"lost_contacts":topology["lost_contacts"],
            "signed_conservation":audit_signed_interval(before,child,plan["retreat"]["budget"],ledger,float(interval))}}


def _check_cross_sign_dependencies(network,parent,growth,withdrawal):
    if growth is None:
        return
    withdrawing = {r["owner_id"] for r in withdrawal}
    joins = [c for c in growth["contacts"] if withdrawing.intersection(c["owners"])]
    if joins:
        raise GrowthBlocked("cross_sign_contact_requires_same_time_arbitration",contacts=joins,withdrawals=withdrawal)
    for retreat in withdrawal:
        path = retreat["gas_path_pores"]
        open_edges = {tuple(sorted(pair)) for pair in zip(path,path[1:])}
        for advance in growth["ledger"]:
            kind,index = advance["element"],advance["index"]
            shares_storage = kind==retreat["element"] and index==retreat["index"]
            gas_route = (index in path if kind=="pore" else
                         index==retreat["entry_throat"] or tuple(sorted(network.conns[index])) in open_edges)
            changed_source = (kind=="throat" and retreat["element"]=="pore" and
                              parent["throat.invasion_source_pore"][index]==retreat["index"])
            if shares_storage or gas_route or changed_source:
                raise GrowthBlocked("cross_sign_capacity_or_gas_access_conflict",growth=advance,retraction=retreat)


def audit_signed_interval(before,after,budget,ledger,dt):
    identities = [(r.get("identity_kind","physical_owner"),r.get("identity_id",r["owner_id"])) for r in ledger]
    expected = {(r["identity_kind"],r["identity_id"]):r["net_mol_per_s"] for r in budget["records"]
                if r["net_mol_per_s"]!=0}
    if len(identities)!=len(set(identities)) or dict(zip(identities,(r["q_mol_per_s"] for r in ledger)))!=expected:
        raise ValueError("Signed allocation does not match each nonzero Eq. (18) identity exactly once")
    positive = math.fsum(r["requested_signed_m3"] for r in ledger if r["direction"]=="growth")
    negative = -math.fsum(r["requested_signed_m3"] for r in ledger if r["direction"]=="retraction")
    gross = positive+negative
    signed = math.fsum((positive,-negative))
    stored = math.fsum(r["stored_signed_m3"] for r in ledger)
    changes = defaultdict(list)
    for row in ledger:
        changes[row["element"]].append(row["index"])
    for kind in ("pore","throat"):
        delta = after[kind+".liquid_volume"]-before[kind+".liquid_volume"]
        if set(np.flatnonzero(delta))!=set(changes[kind]) or len(set(changes[kind]))!=len(changes[kind]):
            raise ValueError("Unlogged or repeated volume change in signed transaction")
        if any(delta[row["index"]]!=row["stored_signed_m3"] for row in ledger if row["element"]==kind):
            raise ValueError("Stored signed change disagrees with element inventory")
    bound = math.fsum(r["roundoff_bound_m3"] for r in ledger)+64*np.finfo(float).eps*gross
    residual = stored-signed
    if abs(residual)>bound:
        raise ValueError("Signed storage residual exceeds bound")
    ratio = budget["water_density_kg_per_m3"]/budget["water_molar_mass_kg_per_mol"]
    vapor = budget["vapor_balance"]
    vapor_residual = None if vapor is None else (vapor[mb.GEN]-vapor[mb.OUT])*dt-stored*ratio
    if vapor_residual is not None and abs(vapor_residual)>vapor["tolerance_mol_per_s"]*dt+bound*ratio:
        raise ValueError("Integrated signed vapor residual exceeds bound")
    return {"growth_requested_m3":positive,"withdrawal_requested_m3":negative,"net_requested_m3":signed,
            "net_stored_m3":stored,"storage_residual_m3":residual,"storage_bound_m3":bound,
            "storage_residual_scaled_by_gross":residual/gross,"integrated_vapor_residual_mol":vapor_residual,
            "initial_vapor_balance":vapor}

