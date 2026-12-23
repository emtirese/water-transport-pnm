"""Default-off, controlled A0-C evaluator; physical inventory is never a solver proxy."""
from dataclasses import dataclass
from fractions import Fraction
import math

import numpy as np

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.steps.reduced_bidirectional_events import audit_signed_interval
from openpnm_project.steps.reduced_event_timing import exact_time
from openpnm_project.steps.reduced_growth_continuation import GrowthBlocked
from replay import snapshot


@dataclass(frozen=True)
class Support:
    """Independently prescribed shape in a controlled case, not an archived inference."""
    source: int
    throat: int
    target: int
    owner: int
    description: str


def initial(checkpoint):
    base=checkpoint["state"]
    return {"schema":"diagnostic_A0_C_v1","anchor_revision":base["revision"],"elapsed_s":base["elapsed_time_s"],
            "pore_volume_m3":base["pore.liquid_volume"].copy(),"throat_volume_m3":base["throat.liquid_volume"].copy(),
            "contacts":base["throat.endpoint_contact"].copy(),"claims":[]}


def _transport_projection(inputs, base, current, witness):
    if current["anchor_revision"]!=base["revision"]:
        raise GrowthBlocked("stale_diagnostic_support")
    pn=inputs["network"]
    pv,tv=(current[k] for k in ("pore_volume_m3","throat_volume_m3"))
    contacts=current["contacts"]
    if (not np.array_equal(tv,base["throat.liquid_volume"]) or
        not np.array_equal(contacts,base["throat.endpoint_contact"])):
        raise GrowthBlocked("changed_throat_or_contact_requires_new_topology")
    for volume,kind in ((pv,"pore"),(tv,"throat")):
        if np.any(~np.isfinite(volume)) or np.any(volume<0) or np.any(volume>base[kind+".liquid_capacity"]):
            raise GrowthBlocked("invalid_physical_capacity")
    proxy=pv.copy()
    for t in np.flatnonzero(contacts.any(axis=1)):
        source=int(base["throat.invasion_source_pore"][t])
        if pv[source]==base["pore.liquid_capacity"][source]:
            continue
        target=int(base["throat.invasion_target_pore"][t])
        owner=int(base["throat.liquid_owner_id"][t])
        if pv[source]==0:
            raise GrowthBlocked("orphan_inventory_at_source_depletion",source=source,throat=int(t),remaining_m3=float(tv[t]))
        if (witness is None or (witness.source,witness.throat,witness.target,witness.owner)!=(source,t,target,owner)):
            raise GrowthBlocked("missing_archived_wet_mouth_support",source=source,throat=int(t),owner=owner)
        if not (base["pore.full"][source] and base["throat.full"][t] and
                np.count_nonzero(contacts[t])==1 and pv[target]==0):
            raise GrowthBlocked("unsupported_controlled_witness_geometry",throat=int(t))
        # A stipulated sealed, wetted path justifies these discrete vapor roles
        # only for this controlled test. This proxy never enters the water ledger.
        proxy[source]=base["pore.liquid_capacity"][source]
    return snapshot(inputs,base,proxy,tv)


def _refresh(inputs,base,current,witness):
    projected=_transport_projection(inputs,base,current,witness)
    revised,_,rate=d._refresh(inputs,projected,[],d._digest(current))
    return revised,rate


def advance(inputs, root, current, locations, *, horizon, witness=None, topology_limit=None):
    """Advance previously owned pore-body obligations only, after validating native rates."""
    digest=d._digest(current)
    base=root["state"]
    nsolves=0
    proposal=[]
    try:
        if not math.isfinite(horizon) or horizon<=0:
            raise GrowthBlocked("invalid_diagnostic_horizon")
        if topology_limit is not None and (not math.isfinite(topology_limit) or topology_limit<=0.):
            raise GrowthBlocked("zero_time_topology_requires_refresh_before_positive_time")
        _,rate=_refresh(inputs,base,current,witness)
        nsolves=rate["fickian_solves"]
        budget=rate["budget"]
        pv=current["pore_volume_m3"]
        active=[r for r in budget["records"] if r["net_mol_per_s"]!=0.]
        times=[]
        used=set()
        for row in active:
            owner=row["identity_id"]
            if row["identity_kind"]!="physical_owner" or owner not in locations or row["tendency"]=="numerically_balanced":
                raise GrowthBlocked("unsupported_identity_or_numerical_rate",identity=row)
            p=locations[owner]
            if p in used or base["pore.liquid_owner_id"][p]!=owner or pv[p]<=0.:
                raise GrowthBlocked("invalid_diagnostic_claim",owner=owner,pore=p)
            used.add(p)
            vdot=row["net_m3_per_s"]
            capacity=float(base["pore.liquid_capacity"][p])
            initial_volume=float(pv[p])
            goal=capacity if vdot>0 else 0.
            remaining=abs(goal-initial_volume)
            if not remaining:
                raise GrowthBlocked("no_body_storage_for_selected_direction",owner=owner,pore=p)
            times.append((exact_time(remaining,abs(vdot)),owner,p,vdot,goal,row["net_mol_per_s"],capacity))
        if not times:
            raise GrowthBlocked("zero_owner_rate")
        interval=min(Fraction(horizon),*(t[0] for t in times))
        if topology_limit is not None and Fraction(topology_limit)<=interval:
            raise GrowthBlocked("unresolved_contact_event_precedes_horizon",contact_time_s=topology_limit,
                                competing_storage_or_horizon_s=float(interval))
        elapsed=float(Fraction(current["elapsed_s"])+interval)
        if elapsed<=current["elapsed_s"]:
            raise GrowthBlocked("positive_interval_below_elapsed_time_resolution")
        after=pv.copy()
        claims=[]
        for time,owner,p,v,target,q,capacity in times:
            before=float(pv[p])
            ideal=Fraction(before)+Fraction(v)*interval
            stored=target if time==interval else float(ideal)
            if (stored-before)*v<=0 or (stored==target and time!=interval) or not 0<=stored<=capacity:
                raise GrowthBlocked("unrepresentable_local_increment",owner=owner,pore=p)
            after[p]=stored
            delta=stored-before
            proposal.append({"element":"pore","index":p,"owner_id":owner,"direction":"growth" if q>0 else "retraction",
                    "q_mol_per_s":q,"before_m3":before,"after_m3":stored,"capacity_m3":capacity,
                    "requested_signed_m3":float(Fraction(v)*interval),"stored_signed_m3":delta,
                    "roundoff_bound_m3":math.ulp(stored),"limiting":time==interval})
            if time!=interval:
                claims.append({"owner":owner,"body":p,"direction":"growth" if q>0 else "retraction",
                               "remaining_m3":abs(target-stored)})
        child={**current,"pore_volume_m3":after,"elapsed_s":elapsed,"claims":claims}
        state,post=_refresh(inputs,base,child,witness)
        nsolves+=post["fickian_solves"]
        t_volume=current["throat_volume_m3"]
        audit=audit_signed_interval({"pore.liquid_volume":pv,"throat.liquid_volume":t_volume},
                {"pore.liquid_volume":after,"throat.liquid_volume":t_volume},budget,proposal,float(interval))
        assert np.array_equal(child["contacts"],current["contacts"])
    except (ValueError,RuntimeError) as exc:
        return {"status":"refused","reason":exc.reason if isinstance(exc,GrowthBlocked) else str(exc),
                "details":exc.evidence if isinstance(exc,GrowthBlocked) else {},
                "parent_digest":digest,"elapsed_s":current["elapsed_s"],"uncommitted_rows":proposal,"vapor_solves":nsolves}
    return {"status":"accepted_scratch_only","parent_digest":digest,"state":child,"dt_s":float(interval),
            "exact_dt":[str(interval.numerator),str(interval.denominator)],"signed_ledger":proposal,"audit":audit,
            "parent_eq18":budget["records"],"post_eq18":post["budget"]["records"],
            "post_vapor":post["budget"]["vapor_balance"],"projection_revision":state["revision"],
            "rate_fingerprint":post["fingerprint"],"vapor_solves":nsolves,
            "claims_fingerprint":d._digest(claims)}

