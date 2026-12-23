"""Restricted feasibility ledger. This module does not supply a contact law."""
import math
from dataclasses import dataclass, replace
from fractions import Fraction


class Unsupported(ValueError):
    """The transaction needs a topology or ownership decision outside its contract."""


@dataclass(frozen=True)
class Stage:
    owner: int
    elements: tuple
    initial: tuple
    capacities: tuple
    direction: int = 1
    progress: Fraction = Fraction()

    def __post_init__(self):
        if (len(self.elements) != len(self.initial) or
                len(self.initial) != len(self.capacities) or
                not self.elements or self.direction not in (-1, 1) or
                any(not 0 <= v <= c or not math.isfinite(c)
                    for v, c in zip(self.initial, self.capacities)) or
                not 0 <= self.progress <= self.obligation):
            raise Unsupported("invalid_stage_capacity_or_credit")

    @property
    def obligation(self):
        if self.direction == 1:
            return sum(Fraction(c)-Fraction(v) for v, c in zip(self.initial, self.capacities))
        return sum(map(Fraction, self.initial))

    @property
    def stored(self):
        return sum(map(Fraction, self.initial)) + self.direction*self.progress

    def remaining(self, rate):
        return self.obligation-self.progress if rate*self.direction > 0 else self.progress


def advance(stages, rates, clock, horizon, *, topology_bound=None):
    """Propose an immutable signed interval; caller must resolve terminal roles atomically."""
    owners = {s.owner for s in stages}
    elements = [key for s in stages for key in s.elements]
    if len(owners) != len(stages) or len(elements) != len(set(elements)):
        raise Unsupported("competing_owner_or_capacity_reservation")
    if set(rates) != owners or any(not math.isfinite(r) for r in rates.values()):
        raise Unsupported("unassigned_or_nonfinite_rate_identity")
    limits = {}
    for stage in stages:
        rate = rates[stage.owner]
        if rate:
            limits[stage.owner] = stage.remaining(rate)/abs(Fraction(rate))
    if not limits:
        raise Unsupported("no_signed_progress")
    dt = min(Fraction(horizon), *limits.values())
    if topology_bound is not None and Fraction(topology_bound) <= dt:
        raise Unsupported("earlier_or_simultaneous_unresolved_topology")
    if dt <= 0 or clock+float(dt) == clock:
        raise Unsupported("zero_or_subclock_transition_requires_refresh")
    children = tuple(replace(s, progress=s.progress+dt*Fraction(rates[s.owner])*s.direction)
                     for s in stages)
    requested = sum(Fraction(r)*dt for r in rates.values())
    storage = sum(b.stored-a.stored for a,b in zip(stages,children))
    assert storage == requested
    return children, {
        "dt_s": float(dt), "elapsed_s": clock+float(dt), "storage_residual_m3": float(storage-requested),
        "gross_m3": float(sum(abs(Fraction(r))*dt for r in rates.values())),
        "net_m3": float(storage),
        "endpoint_owners": sorted(owner for owner, limit in limits.items() if dt == limit),
        "progress_m3": {s.owner: float(s.progress) for s in children},
        "stored_m3": {s.owner: float(s.stored) for s in children},
        "remaining_forward_m3": {s.owner: float(s.obligation-s.progress) for s in children},
        "remaining_to_reverse_m3": {s.owner: float(s.progress) for s in children},
    }


def pack(stages):
    return [{"owner": s.owner, "elements": s.elements, "initial": s.initial,
             "capacities": s.capacities, "direction": s.direction,
             "progress": [s.progress.numerator, s.progress.denominator]} for s in stages]


def unpack(rows):
    return tuple(Stage(r["owner"], tuple(map(tuple,r["elements"])), tuple(r["initial"]),
                       tuple(r["capacities"]), r["direction"], Fraction(*r["progress"]))
                 for r in rows)


def check_archived_pair(state, conns, hit):
    """Reject the selected source retreat if grouping leaves an unresolved connection."""
    entry, source = int(hit["gas_entry"]["entry_throat"]), int(hit["source"])
    attached = [i for i,(edge,flags) in enumerate(zip(conns,state["throat.endpoint_contact"]))
                if any(int(p)==source and bool(f) for p,f in zip(edge,flags))]
    outside = [i for i in attached if i != entry]
    if outside:
        raise Unsupported("selected_gas_entry_pair_leaves_attached_liquid_outside_obligation")
    raise Unsupported("legacy_transition_has_no_validated_paired_contact_history")
