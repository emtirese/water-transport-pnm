from __future__ import annotations

"""Conservative cluster-event primitives used by the future Step-7.4 loop."""

from copy import deepcopy
from typing import Any

import numpy as np

from .cluster_state import VOLUME_TOLERANCE_M3, refresh_cluster_state
from ..numerical_tolerances import NUMERICAL_TOLERANCES


def _growth_candidates(
    *,
    conns: np.ndarray,
    entry_pressure: np.ndarray,
    pore_ids: np.ndarray,
    throat_ids: np.ndarray,
    pore_liquid: np.ndarray,
    throat_liquid: np.ndarray,
    pore_capacity: np.ndarray,
    throat_capacity: np.ndarray,
    cluster_id: int,
) -> list[tuple[float, int, str, int, float]]:
    """Return the next local IP fill element(s) for one persistent cluster."""
    candidates: list[tuple[float, int, str, int, float]] = []
    for throat, (p0, p1) in enumerate(conns):
        liquid0 = pore_liquid[p0] > VOLUME_TOLERANCE_M3
        liquid1 = pore_liquid[p1] > VOLUME_TOLERANCE_M3
        if liquid0 == liquid1:
            continue
        liquid_pore, gas_pore = (int(p0), int(p1)) if liquid0 else (int(p1), int(p0))
        if int(pore_ids[liquid_pore]) != cluster_id:
            continue
        pressure = float(entry_pressure[throat])
        if throat_ids[throat] != cluster_id or throat_liquid[throat] < throat_capacity[throat] - VOLUME_TOLERANCE_M3:
            remaining = float(throat_capacity[throat] - throat_liquid[throat])
            if remaining > VOLUME_TOLERANCE_M3:
                candidates.append((pressure, 0, "throat", int(throat), remaining))
        else:
            remaining = float(pore_capacity[gas_pore] - pore_liquid[gas_pore])
            if remaining > VOLUME_TOLERANCE_M3:
                candidates.append((pressure, 1, "pore", gas_pore, remaining))
    return sorted(candidates)


def next_cluster_growth_event(
    state: dict[str, Any], case_bundle: dict[str, Any], *, cluster_id: int
) -> dict[str, Any] | None:
    """Report the volume required for the next local capillary-growth event."""
    pn = case_bundle["network"]
    water = case_bundle["water"]
    candidates = _growth_candidates(
        conns=np.asarray(pn["throat.conns"], dtype=int),
        entry_pressure=np.asarray(water["throat.entry_pressure"], dtype=float),
        pore_ids=np.asarray(state["pore_cluster_id"], dtype=int),
        throat_ids=np.asarray(state["throat_cluster_id"], dtype=int),
        pore_liquid=np.asarray(state["pore_liquid_volume_m3"], dtype=float),
        throat_liquid=np.asarray(state["throat_liquid_volume_m3"], dtype=float),
        pore_capacity=np.asarray(pn["pore.volume"], dtype=float),
        throat_capacity=np.asarray(pn["throat.volume"], dtype=float),
        cluster_id=int(cluster_id),
    )
    if not candidates:
        return None
    pressure, _, kind, index, volume = candidates[0]
    return {"element_type": kind, "element_id": index, "volume_m3": volume, "entry_pressure_pa": pressure}


def grow_cluster_liquid(
    state: dict[str, Any],
    case_bundle: dict[str, Any],
    *,
    cluster_id: int,
    requested_volume_m3: float,
) -> dict[str, Any]:
    """Add water through exactly one minimum-entry-pressure growth event."""
    if requested_volume_m3 < 0.0:
        raise ValueError("requested condensation volume must be non-negative")
    result = deepcopy(state)
    event = next_cluster_growth_event(result, case_bundle, cluster_id=int(cluster_id))
    if event is None:
        return {"state": refresh_cluster_state(result, case_bundle), "added_volume_m3": 0.0, "unserved_volume_m3": float(requested_volume_m3), "event": None}
    added = min(float(requested_volume_m3), float(event["volume_m3"]))
    if event["element_type"] == "throat":
        index = int(event["element_id"])
        result["throat_liquid_volume_m3"][index] += added
        result["throat_cluster_id"][index] = int(cluster_id)
    else:
        index = int(event["element_id"])
        result["pore_liquid_volume_m3"][index] += added
        result["pore_cluster_id"][index] = int(cluster_id)
    refreshed = refresh_cluster_state(
        result,
        case_bundle,
        event={
            "type": "capillary_condensation_growth",
            "cluster_id": int(cluster_id),
            "added_volume_m3": float(added),
            "unserved_volume_m3": float(max(requested_volume_m3 - added, 0.0)),
            **event,
        },
    )
    return {"state": refreshed, "added_volume_m3": float(added), "unserved_volume_m3": float(max(requested_volume_m3 - added, 0.0)), "event": event}


def merge_touching_clusters(state: dict[str, Any], case_bundle: dict[str, Any]) -> dict[str, Any]:
    """Merge liquid clusters that become connected through a common throat.

    The lowest current ID is retained as the stable ID.  The source IDs remain
    in ``parent_cluster_ids`` so later B7 diagnostics can reconstruct mergers.
    No liquid volume is created, removed, or redistributed.
    """
    result = deepcopy(state)
    pn = case_bundle["network"]
    conns = np.asarray(pn["throat.conns"], dtype=int)
    pore_ids = np.asarray(result["pore_cluster_id"], dtype=int)
    pore_liquid = np.asarray(result["pore_liquid_volume_m3"], dtype=float)
    parent: dict[int, int] = {}

    def find(cluster_id: int) -> int:
        parent.setdefault(cluster_id, cluster_id)
        while parent[cluster_id] != cluster_id:
            parent[cluster_id] = parent[parent[cluster_id]]
            cluster_id = parent[cluster_id]
        return cluster_id

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[max(left, right)] = min(left, right)

    for p0, p1 in conns:
        left, right = int(pore_ids[p0]), int(pore_ids[p1])
        if left >= 0 and right >= 0 and left != right and pore_liquid[p0] > VOLUME_TOLERANCE_M3 and pore_liquid[p1] > VOLUME_TOLERANCE_M3:
            union(left, right)

    merged_groups: dict[int, list[int]] = {}
    active_ids = sorted(set(int(value) for value in pore_ids if value >= 0) | set(int(value) for value in result["throat_cluster_id"] if value >= 0))
    for cluster_id in active_ids:
        merged_groups.setdefault(find(cluster_id), []).append(cluster_id)
    changed_groups = {root: members for root, members in merged_groups.items() if len(members) > 1}
    if not changed_groups:
        return refresh_cluster_state(result, case_bundle)

    old_records = {int(record["cluster_id"]): record for record in result["clusters"]}
    throat_ids = np.asarray(result["throat_cluster_id"], dtype=int)
    for root, members in changed_groups.items():
        for source_id in members:
            pore_ids[pore_ids == source_id] = root
            throat_ids[throat_ids == source_id] = root
        parent_ids: list[int] = []
        history: list[dict[str, Any]] = []
        for source_id in members:
            record = old_records.get(source_id, {})
            parent_ids.extend(int(value) for value in record.get("parent_cluster_ids", [source_id]))
            history.extend(record.get("allocation_history", []))
        old_records[root] = {
            "cluster_id": root,
            "parent_cluster_ids": sorted(set(parent_ids)),
            "allocation_history": history,
        }
        for source_id in members:
            if source_id != root:
                old_records.pop(source_id, None)
    result["pore_cluster_id"] = pore_ids
    result["throat_cluster_id"] = throat_ids
    result["clusters"] = list(old_records.values())
    return refresh_cluster_state(
        result,
        case_bundle,
        event={"type": "merge", "merged_groups": {str(root): members for root, members in changed_groups.items()}},
    )


def withdraw_partial_interface_liquid(
    state: dict[str, Any],
    case_bundle: dict[str, Any],
    *,
    cluster_id: int,
    requested_volume_m3: float,
    capillary_release_condition_met: bool,
) -> dict[str, Any]:
    """Withdraw only already partial interface volume during evaporation.

    This is the physically safe P2b core.  It intentionally refuses to empty
    fully saturated pores or throats until a calibrated receding-capillary
    threshold is supplied in B7.  The returned ``unserved_volume_m3`` signals
    that additional evaporation cannot be represented yet without that model.
    """
    if requested_volume_m3 < 0.0:
        raise ValueError("requested evaporation volume must be non-negative")
    result = deepcopy(state)
    if not capillary_release_condition_met:
        return {"state": refresh_cluster_state(result, case_bundle), "removed_volume_m3": 0.0, "unserved_volume_m3": float(requested_volume_m3)}
    pn = case_bundle["network"]
    pore_capacity = np.asarray(pn["pore.volume"], dtype=float)
    throat_capacity = np.asarray(pn["throat.volume"], dtype=float)
    pore_ids = np.asarray(result["pore_cluster_id"], dtype=int)
    throat_ids = np.asarray(result["throat_cluster_id"], dtype=int)
    pore_liquid = np.asarray(result["pore_liquid_volume_m3"], dtype=float)
    throat_liquid = np.asarray(result["throat_liquid_volume_m3"], dtype=float)
    candidates: list[tuple[float, str, int]] = []
    for pore in np.flatnonzero((pore_ids == cluster_id) & (pore_liquid > VOLUME_TOLERANCE_M3) & (pore_liquid < pore_capacity - VOLUME_TOLERANCE_M3)):
        candidates.append((float(pore_liquid[pore]), "pore", int(pore)))
    for throat in np.flatnonzero((throat_ids == cluster_id) & (throat_liquid > VOLUME_TOLERANCE_M3) & (throat_liquid < throat_capacity - VOLUME_TOLERANCE_M3)):
        candidates.append((float(throat_liquid[throat]), "throat", int(throat)))
    remaining = float(requested_volume_m3)
    removed = 0.0
    for available, kind, index in sorted(candidates):
        take = min(remaining, available)
        if kind == "pore":
            pore_liquid[index] -= take
            if pore_liquid[index] <= VOLUME_TOLERANCE_M3:
                pore_liquid[index] = 0.0
                pore_ids[index] = -1
        else:
            throat_liquid[index] -= take
            if throat_liquid[index] <= VOLUME_TOLERANCE_M3:
                throat_liquid[index] = 0.0
                throat_ids[index] = -1
        removed += take
        remaining -= take
        if remaining <= VOLUME_TOLERANCE_M3:
            break
    result["pore_liquid_volume_m3"] = pore_liquid
    result["throat_liquid_volume_m3"] = throat_liquid
    result["pore_cluster_id"] = pore_ids
    result["throat_cluster_id"] = throat_ids
    refreshed = refresh_cluster_state(
        result,
        case_bundle,
        event={"type": "partial_interface_evaporation", "cluster_id": int(cluster_id), "removed_volume_m3": float(removed)},
    )
    return {"state": refreshed, "removed_volume_m3": float(removed), "unserved_volume_m3": float(max(remaining, 0.0))}


def _receding_entry_pressure_pa(case_bundle: dict[str, Any], receding_contact_angle_deg: float) -> np.ndarray:
    """Return positive gas-invasion thresholds from a receding contact angle.

    The input is deliberately explicit: advancing and receding angles are not
    interchangeable.  A later material calibration can replace this Washburn
    closure with measured drainage/imbibition curves without changing the
    state-update algorithm.
    """
    if not 0.0 <= float(receding_contact_angle_deg) <= 180.0:
        raise ValueError("receding_contact_angle_deg must lie between 0 and 180 degrees")
    pn = case_bundle["network"]
    water = case_bundle["water"]
    radius = 0.5 * np.asarray(pn["throat.diameter"], dtype=float)
    sigma_values = np.asarray(water.get("throat.surface_tension", np.full(pn.Nt, 0.072)), dtype=float)
    pressure = -2.0 * sigma_values * np.cos(np.radians(float(receding_contact_angle_deg))) / np.maximum(radius, NUMERICAL_TOLERANCES.positive_denominator)
    # The event handler uses the magnitude of p_g - p_l as its driving force.
    return np.abs(np.asarray(pressure, dtype=float))


def _retraction_candidates(
    *,
    conns: np.ndarray,
    pore_ids: np.ndarray,
    throat_ids: np.ndarray,
    pore_liquid: np.ndarray,
    throat_liquid: np.ndarray,
    receding_pressure: np.ndarray,
    cluster_id: int,
) -> list[tuple[float, int, str, int]]:
    """Find gas-accessible outermost liquid elements of one cluster.

    A pore is eligible only at a gas-accessible outer leaf: it may retain at
    most one liquid-filled throat to the rest of its cluster.  Once the pore
    empties, that throat becomes a gas-accessible meniscus and is removed in
    the next sub-event.  This avoids deleting an internal bridge while still
    allowing complete retreat of a tree-like cluster.
    """
    candidates: list[tuple[float, int, str, int]] = []
    gas_pore = pore_liquid <= VOLUME_TOLERANCE_M3
    for throat, (p0, p1) in enumerate(conns):
        if throat_ids[throat] != cluster_id or throat_liquid[throat] <= VOLUME_TOLERANCE_M3:
            continue
        if gas_pore[p0] or gas_pore[p1]:
            candidates.append((float(receding_pressure[throat]), 0, "throat", int(throat)))

    for pore in np.flatnonzero((pore_ids == cluster_id) & (pore_liquid > VOLUME_TOLERANCE_M3)):
        incident = np.flatnonzero((conns[:, 0] == pore) | (conns[:, 1] == pore))
        liquid_incident = incident[throat_liquid[incident] > VOLUME_TOLERANCE_M3]
        if incident.size == 0 or liquid_incident.size > 1:
            continue
        gas_links = []
        for throat in incident:
            p0, p1 = conns[throat]
            neighbour = int(p1 if p0 == pore else p0)
            if gas_pore[neighbour]:
                gas_links.append(float(receding_pressure[throat]))
        if gas_links:
            candidates.append((min(gas_links), 1, "pore", int(pore)))
    return sorted(candidates)


def next_cluster_retraction_event(
    state: dict[str, Any],
    case_bundle: dict[str, Any],
    *,
    cluster_id: int,
    gas_liquid_pressure_difference_pa: float,
    receding_contact_angle_deg: float,
) -> dict[str, Any] | None:
    """Report the next capillary-admissible receding event, if one exists."""
    if gas_liquid_pressure_difference_pa < 0.0:
        raise ValueError("gas_liquid_pressure_difference_pa must be non-negative")
    pn = case_bundle["network"]
    candidates = _retraction_candidates(
        conns=np.asarray(pn["throat.conns"], dtype=int),
        pore_ids=np.asarray(state["pore_cluster_id"], dtype=int),
        throat_ids=np.asarray(state["throat_cluster_id"], dtype=int),
        pore_liquid=np.asarray(state["pore_liquid_volume_m3"], dtype=float),
        throat_liquid=np.asarray(state["throat_liquid_volume_m3"], dtype=float),
        receding_pressure=_receding_entry_pressure_pa(case_bundle, receding_contact_angle_deg),
        cluster_id=int(cluster_id),
    )
    if not candidates:
        return None
    threshold, _, kind, index = candidates[0]
    if gas_liquid_pressure_difference_pa + NUMERICAL_TOLERANCES.capillary_pressure_comparison_pa < threshold:
        return None
    volume = float(
        state["throat_liquid_volume_m3"][index] if kind == "throat" else state["pore_liquid_volume_m3"][index]
    )
    return {"element_type": kind, "element_id": index, "volume_m3": volume, "receding_entry_pressure_pa": float(threshold)}


def withdraw_cluster_liquid(
    state: dict[str, Any],
    case_bundle: dict[str, Any],
    *,
    cluster_id: int,
    requested_volume_m3: float,
    gas_liquid_pressure_difference_pa: float,
    receding_contact_angle_deg: float,
) -> dict[str, Any]:
    """Perform the complete Step-7.2 receding event for one evaporating cluster.

    Water is withdrawn only through a gas-accessible cluster boundary.  The
    gas-side capillary driving force must exceed the local receding threshold
    ``|2 sigma cos(theta_rec) / r_t|``.  The least-resistant accessible
    element is selected at each sub-event; a partly filled element is drained
    first and fully filled throats/pores can subsequently be emptied.  The
    routine is conservative: it returns unserved volume instead of deleting
    protected liquid when the capillary condition or access constraint fails.
    """
    if requested_volume_m3 < 0.0:
        raise ValueError("requested evaporation volume must be non-negative")
    if gas_liquid_pressure_difference_pa < 0.0:
        raise ValueError("gas_liquid_pressure_difference_pa must be non-negative")

    result = deepcopy(state)
    pn = case_bundle["network"]
    conns = np.asarray(pn["throat.conns"], dtype=int)
    pore_ids = np.asarray(result["pore_cluster_id"], dtype=int)
    throat_ids = np.asarray(result["throat_cluster_id"], dtype=int)
    pore_liquid = np.asarray(result["pore_liquid_volume_m3"], dtype=float)
    throat_liquid = np.asarray(result["throat_liquid_volume_m3"], dtype=float)
    receding_pressure = _receding_entry_pressure_pa(case_bundle, receding_contact_angle_deg)

    remaining = float(requested_volume_m3)
    removed = 0.0
    removed_elements: list[dict[str, Any]] = []
    blocked_by_capillary = False
    while remaining > VOLUME_TOLERANCE_M3:
        candidates = _retraction_candidates(
            conns=conns,
            pore_ids=pore_ids,
            throat_ids=throat_ids,
            pore_liquid=pore_liquid,
            throat_liquid=throat_liquid,
            receding_pressure=receding_pressure,
            cluster_id=int(cluster_id),
        )
        if not candidates:
            break
        threshold, _, kind, index = candidates[0]
        if gas_liquid_pressure_difference_pa + NUMERICAL_TOLERANCES.capillary_pressure_comparison_pa < threshold:
            blocked_by_capillary = True
            break
        volume = float(throat_liquid[index] if kind == "throat" else pore_liquid[index])
        take = min(remaining, volume)
        if kind == "throat":
            throat_liquid[index] = max(volume - take, 0.0)
            if throat_liquid[index] <= VOLUME_TOLERANCE_M3:
                throat_liquid[index] = 0.0
                throat_ids[index] = -1
        else:
            pore_liquid[index] = max(volume - take, 0.0)
            if pore_liquid[index] <= VOLUME_TOLERANCE_M3:
                pore_liquid[index] = 0.0
                pore_ids[index] = -1
        removed += take
        remaining -= take
        removed_elements.append(
            {
                "element_type": kind,
                "element_id": int(index),
                "removed_volume_m3": float(take),
                "receding_entry_pressure_pa": float(threshold),
            }
        )

    result["pore_cluster_id"] = pore_ids
    result["throat_cluster_id"] = throat_ids
    result["pore_liquid_volume_m3"] = pore_liquid
    result["throat_liquid_volume_m3"] = throat_liquid
    refreshed = refresh_cluster_state(
        result,
        case_bundle,
        event={
            "type": "receding_evaporation",
            "cluster_id": int(cluster_id),
            "requested_volume_m3": float(requested_volume_m3),
            "removed_volume_m3": float(removed),
            "unserved_volume_m3": float(max(remaining, 0.0)),
            "gas_liquid_pressure_difference_pa": float(gas_liquid_pressure_difference_pa),
            "receding_contact_angle_deg": float(receding_contact_angle_deg),
            "blocked_by_capillary_threshold": bool(blocked_by_capillary),
            "removed_elements": removed_elements,
        },
    )
    return {
        "state": refreshed,
        "removed_volume_m3": float(removed),
        "unserved_volume_m3": float(max(remaining, 0.0)),
        "removed_element_count": len(removed_elements),
        "cluster_deleted": bool(int(cluster_id) not in {int(record["cluster_id"]) for record in refreshed["clusters"]}),
        "blocked_by_capillary_threshold": bool(blocked_by_capillary),
        "receding_entry_pressure_pa": receding_pressure,
    }
