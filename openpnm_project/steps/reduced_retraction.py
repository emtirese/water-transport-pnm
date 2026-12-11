"""Step 10a–c fixed-temperature Level A liquid retraction."""
from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from . import reduced_cluster_mass_balance as mb
from .reduced_event_timing import exact_time
from .reduced_event_volume import event_revision
from .reduced_growth_continuation import GrowthBlocked, _reserve
from .reduced_liquid_ownership import _components, build_evolution_state, validate_evolution_state
from .reduced_pending_events import pending_from_json, pending_to_json, refresh_pending


@dataclass(frozen=True)
class Drainage:
    """Explicit local inputs. A mouth is a (throat ID, partial gas-side pore ID)."""

    water_receding_angle_deg: float | None = None
    gas_over_liquid_pressure_pa: float | None = None
    open_throat_mouths: tuple = ()
    mode: str = "pressure_gated"


def _dry_access(network, state, capillary, dry_conductance, channel):
    """Gas may transit only channel-connected, wholly empty conduits and pores."""
    conns = network.conns
    empty_pores = (state["pore.liquid_volume"]==0) & ~capillary["pore.domain_excluded"]
    open_throats = ((dry_conductance>0) & state["throat.gas_accessible"] &
                    (state["throat.liquid_volume"]==0) & ~capillary["throat.domain_excluded"])
    neighbors = defaultdict(list)
    for throat in np.flatnonzero(open_throats):
        i,j = map(int,conns[throat])
        neighbors[i].append((j,int(throat)))
        neighbors[j].append((i,int(throat)))
    reachable = {int(p):None for p in channel if empty_pores[p]}
    queue = deque(sorted(reachable))
    while queue:
        pore = queue.popleft()
        for other,throat in neighbors[pore]:
            if empty_pores[other] and other not in reachable:
                reachable[other] = (pore,throat)
                queue.append(other)
    return neighbors,reachable


def _access_path(reachable, gas_pore):
    path = [gas_pore]
    while reachable[gas_pore] is not None:
        gas_pore,_ = reachable[gas_pore]
        path.append(gas_pore)
    return path[::-1]


def _drainage_parameters(network, drainage):
    angle,pressure = drainage.water_receding_angle_deg,drainage.gas_over_liquid_pressure_pa
    if drainage.mode not in ("pressure_gated","capillary_priority"):
        raise ValueError("Unsupported drainage mode")
    if drainage.mode=="capillary_priority" and pressure is not None:
        raise ValueError("Capillary-priority drainage takes no displacement pressure")
    if angle is not None and (not math.isfinite(angle) or not 0<angle<180):
        raise ValueError("Receding water-side angle must be between 0 and 180 degrees")
    if pressure is not None and not math.isfinite(pressure):
        raise ValueError("Gas-over-liquid displacement pressure must be finite")
    for throat,pore in drainage.open_throat_mouths:
        if not 0<=throat<network.Nt or pore not in network.conns[throat]:
            raise ValueError("Prescribed open mouth must identify an incident pore and throat")
    return angle,pressure


def select_retraction(*, network, state, capillary, vapor, boundary, provenance, fingerprint,
                      water_density_kg_per_m3, drainage=Drainage(), dry_conductance=None):
    """Read-only gas-access and Washburn gate applied to validated Eq. (18) rates."""
    validate_evolution_state(network,state,capillary)
    budget = mb.evaluate_cluster_mass_balance(network,state,vapor,capillary,boundary=boundary,
                 provenance=provenance,fingerprint=fingerprint,water_density_kg_per_m3=water_density_kg_per_m3)
    angle,drive = _drainage_parameters(network,drainage)
    g = np.asarray(vapor[mb.G] if dry_conductance is None else dry_conductance,float)
    if g.shape!=(network.Nt,) or np.any(~np.isfinite(g)) or np.any(g<0):
        raise ValueError("Invalid dry conductance for gas access")
    np.testing.assert_array_equal(g*state["throat.gas_accessible"],vapor[mb.G])
    neighbors,reachable = _dry_access(network,state,capillary,g,boundary["channel_pores"])
    revision = event_revision(state,capillary)
    candidates,selected,owners = [],[],[]
    for rate in budget["records"]:
        owner = rate["identity_id"]
        if rate["identity_kind"]!="physical_owner" or rate["tendency"]!="negative":
            continue
        options = []

        def record(element,index,entry,gas,access,reason,action):
            volume = float(state[element+".liquid_volume"][index])
            threshold = None
            if reason is None:
                if angle is None or (drainage.mode=="pressure_gated" and drive is None):
                    reason = ("missing_explicit_receding_angle" if drainage.mode=="capillary_priority" else
                              "missing_explicit_receding_angle_or_displacement_pressure")
                else:
                    # Washburn for the invading gas, with theta_gas = 180° - theta_water.
                    threshold = (4*float(capillary["throat.surface_tension"][entry])*
                                 math.cos(math.radians(angle))/float(capillary["throat.diameter"][entry]))
                    reason = ("admissible" if drainage.mode=="capillary_priority" or drive>=threshold else
                              "insufficient_gas_over_liquid_pressure")
            row = {"element":element,"index":index,"owner_id":owner,"inventory_m3":volume,
                   "entry_throat":entry,"gas_pore":gas,"gas_path_pores":access,"threshold_pa":threshold,
                   "applied_gas_over_liquid_pressure_pa":drive,"action":action,"reason":reason,
                   "owner_net_mol_per_s":rate["net_mol_per_s"],"revision":revision,
                   "endpoint_contact":state["throat.endpoint_contact"][index].tolist() if element=="throat" else None}
            options.append(row)

        def admissible_entry(throat):
            return bool(capillary["throat.capillary_valid"][throat] and
                        not capillary["throat.domain_excluded"][throat])

        for pore in map(int,np.flatnonzero(state["pore.liquid_owner_id"]==owner)):
            access = [(gas,t) for gas,t in neighbors[pore] if gas in reachable and admissible_entry(t)]
            if not access:
                record("pore",pore,None,None,[],"no_channel_connected_dry_access","drain_pore_body")
            for gas,t in access:
                record("pore",pore,t,gas,_access_path(reachable,gas)+[pore],None,"drain_pore_body")
        for throat in map(int,np.flatnonzero(state["throat.liquid_owner_id"]==owner)):
            contact = state["throat.endpoint_contact"][throat]
            terminal = int(state["throat.invasion_target_pore"][throat])
            access = []
            action = "drain_attached_throat"
            reason = None
            mouth_access = []
            if (throat,terminal) in drainage.open_throat_mouths and 0<state["pore.liquid_volume"][terminal] < state["pore.liquid_capacity"][terminal]:
                available = [(gas,t) for gas,t in neighbors[terminal] if gas in reachable]
                if available:
                    gas,_ = min(available)
                    mouth_access = _access_path(reachable,gas)+[terminal]
            if not state["throat.liquid_attached"][throat] or not admissible_entry(throat):
                reason = "unsupported_orphan_or_ineligible_throat"
            elif state["throat.full"][throat]:
                action = "drain_full_throat"
                if mouth_access:
                    access = mouth_access
                elif terminal in reachable and not np.all(contact):
                    access = _access_path(reachable,terminal)
                if not access:
                    reason = "full_throat_without_proven_open_gas_mouth"
            elif terminal in reachable and g[throat]>0 and state["throat.gas_accessible"][throat] and not np.all(contact):
                access = _access_path(reachable,terminal)
            elif (drainage.mode=="capillary_priority" and mouth_access and g[throat]>0 and
                  state["throat.gas_accessible"][throat] and contact.sum()==1):
                access = mouth_access
            else:
                reason = "partial_throat_without_channel_connected_gas_end"
            record("throat",throat,throat,terminal if access else None,access,reason,action)
        eligible = [r for r in options if r["reason"]=="admissible"]
        if eligible:
            selected.append(min(eligible,key=lambda r:(r["threshold_pa"],r["entry_throat"],r["element"],
                                                       r["index"],r["gas_pore"])))
        owners.append({"owner_id":owner,"eligible_count":len(eligible),
                       "status":"ready" if eligible else "no_admissible_retreat"})
        candidates.extend(options)
    return {"revision":revision,"rate_fingerprint":fingerprint,"candidates":candidates,
            "drainage_mode":drainage.mode,"displacement_pressure_pa":drive,
            "selected":selected,"owners":owners,"budget":budget}


def withdraw_scratch(*, proposal=None, **inputs):
    """Spend one common negative-rate interval on a copy of the inventories."""
    plan = select_retraction(**inputs)
    if proposal is not None and (proposal["revision"]!=plan["revision"] or proposal not in plan["selected"]):
        raise GrowthBlocked("stale_or_ineligible_retraction_candidate")
    stages = withdrawal_stages(plan)
    return apply_withdrawal(inputs["state"],plan,stages,min(stage[3] for stage in stages))


def withdrawal_stages(plan, *, shared_clock=False):
    budget = plan["budget"]
    signed = [r for r in budget["records"] if r["net_mol_per_s"]!=0.]
    if not signed:
        raise GrowthBlocked("no_signed_retraction_rate")
    if any(r["net_mol_per_s"]>0 for r in signed) and not shared_clock:
        raise GrowthBlocked("mixed_growth_and_retraction_requires_step10d" if any(
            r["net_mol_per_s"]<0 for r in signed) else "positive_growth_use_step12d",rates=signed)
    signed = [r for r in signed if r["net_mol_per_s"]<0]
    if any(r["tendency"]!="negative" or r["identity_kind"]!="physical_owner" for r in signed):
        raise GrowthBlocked("subtolerance_or_unassigned_signed_rate",rates=signed)
    rates = {r["identity_id"]:r for r in signed}
    missing = rates.keys()-{r["owner_id"] for r in plan["selected"]}
    if missing:
        raise GrowthBlocked("negative_owner_has_no_admissible_retreat",
                            owners=sorted(missing),candidates=plan["candidates"])
    stages = []
    for candidate in plan["selected"]:
        rate = rates[candidate["owner_id"]]
        magnitude = -rate["net_m3_per_s"]
        if not math.isfinite(magnitude) or magnitude<=0:
            raise GrowthBlocked("unrepresentable_withdrawal_rate",owner=candidate["owner_id"])
        stages.append((candidate,rate,magnitude,exact_time(candidate["inventory_m3"],magnitude)))
    return stages


def apply_withdrawal(state, plan, stages, interval, *, shared_clock=False):
    if not stages or not 0<interval<=min(stage[3] for stage in stages):
        raise ValueError("Withdrawal interval exceeds the nearest retreat transition")
    budget = plan["budget"]
    try:
        dt = float(interval)
    except OverflowError as exc:
        raise GrowthBlocked("unrepresentable_retraction_interval") from exc
    before_s = state["elapsed_time_s"]
    after_s = float(Fraction(before_s)+interval) if shared_clock else before_s+dt
    if dt<=0 or not math.isfinite(after_s) or after_s<=before_s:
        raise GrowthBlocked("positive_interval_below_elapsed_time_resolution",
                            before_s=before_s,interval_s=dt,time_ulp_s=math.ulp(before_s))
    inventories = {kind:state[kind+".liquid_volume"].copy() for kind in ("pore","throat")}
    ledger = []
    for candidate,rate,magnitude,time in stages:
        kind,index = candidate["element"],candidate["index"]
        before = candidate["inventory_m3"]
        requested = Fraction(magnitude)*interval
        desired = Fraction(before)-requested
        exhausted = time==interval
        stored = 0. if exhausted else float(desired)
        if stored>=before or stored<0 or (stored==0 and not exhausted):
            raise GrowthBlocked("unrepresentable_local_withdrawal",candidate=candidate,
                                requested_m3=float(requested),rounded_after_m3=stored)
        inventories[kind][index] = stored
        ledger.append({**candidate,"before_m3":before,"after_m3":stored,"limiting":exhausted,
                       "withdrawal_rate_m3_per_s":magnitude,"requested_withdrawal_m3":float(requested),
                       "stored_withdrawal_m3":before-stored,"signed_storage_change_m3":stored-before,
                       "roundoff_m3":float(Fraction(stored)-desired),"local_bound_m3":math.ulp(stored),
                       "q_mol_per_s":rate["net_mol_per_s"],
                       "transition_reason":"element_exhausted" if exhausted else "partial_withdrawal"})
    requested = math.fsum(-row["requested_withdrawal_m3"] for row in ledger)
    change = math.fsum(row["signed_storage_change_m3"] for row in ledger)
    residual = change-requested
    limit = math.fsum(row["local_bound_m3"] for row in ledger)+32*np.finfo(float).eps*abs(requested)
    if abs(residual)>limit:
        raise ValueError("Withdrawal storage residual exceeds numerical bound")
    vapor = None if shared_clock else budget["vapor_balance"]
    integrated_residual = None
    if vapor is not None:
        scale = budget["water_density_kg_per_m3"]/budget["water_molar_mass_kg_per_mol"]
        integrated_residual = (vapor[mb.GEN]-vapor[mb.OUT])*dt-change*scale
        if abs(integrated_residual)>vapor["tolerance_mol_per_s"]*dt+limit*scale:
            raise ValueError("Integrated signed vapor balance failed")
    return {"revision":plan["revision"],"rate_fingerprint":plan["rate_fingerprint"],
            "before_s":before_s,"after_s":after_s,"interval_s":dt,"inventories":inventories,"ledger":ledger,
            "conservation":{"requested_signed_storage_m3":requested,"actual_signed_storage_m3":change,
                            "storage_residual_m3":residual,"storage_bound_m3":limit,
                            "relative_storage_residual":residual/abs(requested),
                            "initial_vapor_balance":vapor,"integrated_vapor_residual_mol":integrated_residual}}


def reconstruct_retraction(network, capillary, state, pending, withdrawal, *, opened_full_throats=(), onset=()):
    """Rebuild the accepted liquid graph over the already accounted scratch storage."""
    if withdrawal["revision"]!=event_revision(state,capillary):
        raise GrowthBlocked("stale_retraction_inventory_transaction")
    if pending_from_json(pending_to_json(pending),network,state,capillary)!=list(pending):
        raise GrowthBlocked("stale_retraction_pending_claims")
    pv,tv = (withdrawal["inventories"][kind] for kind in ("pore","throat"))
    _audit_storage_transition(state,pv,tv,withdrawal)
    po,to,contact,source,target,isolated = [state[key].copy() for key in ("pore.liquid_owner_id",
        "throat.liquid_owner_id","throat.endpoint_contact","throat.invasion_source_pore",
        "throat.invasion_target_pore","throat.isolated")]
    conns = network.conns
    was_full, now_full = state["throat.full"], tv==state["throat.liquid_capacity"]
    interrupted = was_full & (tv>0) & ~now_full
    unproven = interrupted & (~np.isin(np.arange(network.Nt),opened_full_throats) | (contact.sum(axis=1)!=1))
    if np.any(unproven):
        raise GrowthBlocked("full_throat_partial_withdrawal_requires_earlier_interface_update",
                            throats=np.flatnonzero(unproven).tolist(),
                            withdrawals=[row for row in withdrawal["ledger"] if row["element"]=="throat" and
                                         unproven[row["index"]]])
    contact &= (tv>0)[:,None] & (pv[conns]>0)
    for throat,pore in onset:
        which = conns[throat]==pore
        if not (was_full[throat] and now_full[throat] and contact[throat].all() and
                target[throat]==pore and which.sum()==1):
            raise GrowthBlocked("unsupported_directional_contact_onset",throat=throat,pore=pore)
        contact[throat,which] = False
    po[pv==0] = -1
    to[tv==0] = -1
    pore_full = (pv>0) & (pv==state["pore.liquid_capacity"])
    for t,(i,j) in enumerate(conns):
        if tv[t]==0 or not np.any(contact[t]):
            isolated[t] = tv[t]>0
            source[t] = target[t] = -1
            continue
        supported = conns[t][contact[t] & pore_full[conns[t]]]
        if not len(supported):
            raise GrowthBlocked("remaining_contact_has_no_supported_full_source",throat=t)
        if source[t] not in supported:
            source[t] = supported.min()
            target[t] = j if source[t]==i else i
    split,high_water = _split_components(network,state,pv,tv,po,to,contact)
    ancestry = {k:list(v) for k,v in state["lineage"].items()}
    for item in split:
        old = item["previous_owner_id"]
        for component in item["children"]:
            son = component["owner_id"]
            if son!=old:
                ancestry[str(son)] = sorted({old,son,*ancestry.get(str(old),[])})
    child = build_evolution_state(network,{**state,"pore.liquid_volume":pv,"throat.liquid_volume":tv,
                "lineage":ancestry,"elapsed_time_s":withdrawal["after_s"]},capillary,pore_owner=po,throat_owner=to,
                endpoint_contact=contact,source_pore=source,target_pore=target,isolated=isolated,
                active_equilibrium_mask=state[mb.ACTIVE],prospective_nucleus_ids=state["pore.prospective_nucleus_id"])
    child["owner_id_high_watermark"] = high_water
    for kind,inventory in (("pore",pv),("throat",tv)):
        np.testing.assert_array_equal(child[kind+".liquid_volume"],inventory)
    _audit_lineage(state,split,withdrawal["ledger"])
    valid,invalid = _revalidate_retraction_claims(network,capillary,child,pending)
    lost = [{"throat":int(t),"pore":int(conns[t,edge])} for t,edge in
            np.argwhere(state["throat.endpoint_contact"] & ~contact)]
    return child,valid,invalid,{"lost_contacts":lost,"lineage":split}


def _audit_storage_transition(parent,pv,tv,withdrawal):
    proposed = {"pore":pv,"throat":tv}
    expected = {kind:parent[kind+".liquid_volume"].copy() for kind in proposed}
    seen = set()
    for row in withdrawal["ledger"]:
        kind,index,owner = row["element"],row["index"],row["owner_id"]
        if (owner in seen or expected[kind][index]!=row["before_m3"] or
                owner!=parent[kind+".liquid_owner_id"][index] or
                not 0<=row["after_m3"]<row["before_m3"] or
                row["signed_storage_change_m3"]!=row["after_m3"]-row["before_m3"] or
                row["q_mol_per_s"]>=0):
            raise ValueError("Invalid signed retraction allocation")
        expected[kind][index] = row["after_m3"]
        seen.add(owner)
    if any(not np.array_equal(expected[k],proposed[k]) for k in proposed):
        raise ValueError("Unlogged change to physical liquid")


def _split_components(network, parent, pv, tv, po, to, contact):
    labels, positive = _components(network,{"pore.liquid_volume":pv,"throat.liquid_volume":tv,
                                           "throat.endpoint_contact":contact})
    previous = np.concatenate((po,to))
    volume = np.r_[pv,tv]
    groups = defaultdict(lambda:defaultdict(list))
    for node in map(int,np.flatnonzero(positive)):
        if previous[node]<0:
            raise GrowthBlocked("unsupported_unowned_surviving_liquid",node=node)
        groups[int(previous[node])][labels[node]].append(node)
    high_water = max(network.Np-1,parent.get("owner_id_high_watermark",-1),
                     *(int(key) for key in parent["inventory_audit"]["owner_inventory"]),
                     *(i for entry in parent["lineage"].values() for i in entry))
    lineage = []
    for owner in sorted(map(int,parent["inventory_audit"]["owner_inventory"])):
        partitions = sorted(groups[owner].values(),key=lambda members:members[0])
        children = []
        for index,members in enumerate(partitions):
            if index>0:
                high_water += 1
            child_owner = owner if index==0 else high_water
            pores = [node for node in members if node<network.Np]
            throats = [node-network.Np for node in members if node>=network.Np]
            po[pores],to[throats] = child_owner,child_owner
            children.append({"owner_id":child_owner,"pores":pores,"throats":throats,
                             "inherited_liquid_m3":math.fsum(volume[members])})
        lineage.append({"previous_owner_id":owner,"children":children,
                         "status":"depleted" if not children else "split" if len(children)>1 else "retained"})
    return lineage,high_water


def _audit_lineage(parent, lineage, ledger):
    storage = {row["owner_id"]:row["signed_storage_change_m3"] for row in ledger}
    for item in lineage:
        old = item["previous_owner_id"]
        before = parent["inventory_audit"]["owner_inventory"][str(old)]["liquid_volume_m3"]
        after = math.fsum(r["inherited_liquid_m3"] for r in item["children"])
        change = storage.get(old,0.)
        residual = math.fsum((after,-before,-change))
        bound = 64*np.finfo(float).eps*max(before,after,abs(change))
        if abs(residual)>bound:
            raise ValueError("Owner lineage does not reconcile to signed ledger")
        item.update(before_m3=before,after_m3=after,signed_storage_change_m3=change,
                    residual_m3=residual,tolerance_m3=bound)


def _revalidate_retraction_claims(network, capillary, child, pending):
    current,cancelled = [],[]
    rev = event_revision(child,capillary)
    for event in pending:
        p = event["source_pore_id"]
        if p is None:
            p = event["target_pore_id"]
        physical_owner = int(child["pore.liquid_owner_id"][p])
        if physical_owner<0 and event["owner_kind"]=="physical":
            fresh,reason = event,"physical_claim_anchor_depleted"
        else:
            proposal = {**event,"owner_id":physical_owner} if physical_owner>=0 else event
            fresh = refresh_pending(network,child,capillary,proposal,allow_revalidation=True,
                                    _validated=True,_revision=rev)
            reason = fresh["reason"] if fresh["status"] in ("blocked","completed") else None
        if reason is None:
            current.append(fresh)
        else:
            cancelled.append({**fresh,"status":"cancelled","reason":reason,"claims":[],
                              "history":[*fresh["history"],{"action":"retraction_claim_invalidated",
                                                         "reason":reason,"state_revision":rev}]})
    return _reserve(network,child,capillary,current),cancelled

