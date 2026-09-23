from __future__ import annotations

"""Persistent, conservative state representation for reversible water clusters.

The state is deliberately independent of a particular transport solve.  B6
creates its initial state; B7 will later evolve the same object through growth,
evaporation, merger, and channel-outlet events.
"""

from typing import Any

import numpy as np

from ..numerical_tolerances import NUMERICAL_TOLERANCES


STATE_SCHEMA = "reversible_cluster_state_v1"
VOLUME_TOLERANCE_M3 = NUMERICAL_TOLERANCES.liquid_volume_activity_m3


def _cluster_ids(values: np.ndarray) -> np.ndarray:
    return np.asarray(sorted(int(value) for value in np.unique(values) if value >= 0), dtype=int)


def _cluster_connects_boundaries(
    cluster_id: int,
    *,
    pore_cluster_id: np.ndarray,
    throat_cluster_id: np.ndarray,
    pore_liquid_volume: np.ndarray,
    throat_liquid_volume: np.ndarray,
    conns: np.ndarray,
    bottom_cl: set[int],
    top_channel: set[int],
) -> bool:
    """Test graph connectivity of a liquid cluster between CL and channel.

    A common cluster ID at the two boundaries is insufficient: traversal is
    allowed only through liquid-filled throats whose two end pores belong to
    the same cluster. This makes the reported breakthrough a genuine path.
    """
    members = np.flatnonzero((pore_cluster_id == cluster_id) & (pore_liquid_volume > VOLUME_TOLERANCE_M3))
    starts = [int(pore) for pore in members if int(pore) in bottom_cl]
    targets = {int(pore) for pore in members if int(pore) in top_channel}
    if not starts or not targets:
        return False
    adjacency: dict[int, list[int]] = {}
    for throat, (left, right) in enumerate(conns):
        if throat_cluster_id[throat] != cluster_id or throat_liquid_volume[throat] <= VOLUME_TOLERANCE_M3:
            continue
        if (
            pore_cluster_id[left] != cluster_id
            or pore_cluster_id[right] != cluster_id
            or pore_liquid_volume[left] <= VOLUME_TOLERANCE_M3
            or pore_liquid_volume[right] <= VOLUME_TOLERANCE_M3
        ):
            continue
        adjacency.setdefault(int(left), []).append(int(right))
        adjacency.setdefault(int(right), []).append(int(left))
    seen = set(starts)
    frontier = list(starts)
    while frontier:
        pore = frontier.pop()
        if pore in targets:
            return True
        for neighbour in adjacency.get(pore, []):
            if neighbour not in seen:
                seen.add(neighbour)
                frontier.append(neighbour)
    return False


def _front_candidates(
    *,
    conns: np.ndarray,
    entry_pressure: np.ndarray,
    pore_cluster_id: np.ndarray,
    pore_liquid_volume: np.ndarray,
) -> dict[int, list[dict[str, Any]]]:
    """Return all current liquid-to-gas capillary fronts, sorted by entry pressure."""
    fronts: dict[int, list[dict[str, Any]]] = {}
    for throat, (p0, p1) in enumerate(conns):
        c0, c1 = int(pore_cluster_id[p0]), int(pore_cluster_id[p1])
        liquid0, liquid1 = pore_liquid_volume[p0] > VOLUME_TOLERANCE_M3, pore_liquid_volume[p1] > VOLUME_TOLERANCE_M3
        if liquid0 == liquid1:
            continue
        liquid_pore, gas_pore = (int(p0), int(p1)) if liquid0 else (int(p1), int(p0))
        cluster_id = int(pore_cluster_id[liquid_pore])
        if cluster_id < 0:
            continue
        fronts.setdefault(cluster_id, []).append(
            {
                "throat_id": int(throat),
                "liquid_pore_id": liquid_pore,
                "gas_pore_id": gas_pore,
                "entry_pressure_pa": float(entry_pressure[throat]),
            }
        )
    for candidates in fronts.values():
        candidates.sort(key=lambda item: (item["entry_pressure_pa"], item["throat_id"]))
    return fronts


def validate_cluster_state(state: dict[str, Any], case_bundle: dict[str, Any]) -> dict[str, Any]:
    """Check conservation and exclusive ownership invariants for a cluster state."""
    pn = case_bundle["network"]
    pore_volume = np.asarray(pn["pore.volume"], dtype=float)
    throat_volume = np.asarray(pn["throat.volume"], dtype=float)
    pore_liquid = np.asarray(state["pore_liquid_volume_m3"], dtype=float)
    throat_liquid = np.asarray(state["throat_liquid_volume_m3"], dtype=float)
    pore_ids = np.asarray(state["pore_cluster_id"], dtype=int)
    throat_ids = np.asarray(state["throat_cluster_id"], dtype=int)
    if pore_liquid.shape != (pn.Np,) or throat_liquid.shape != (pn.Nt,):
        raise ValueError("Persistent cluster state has incompatible pore or throat volume fields")
    if pore_ids.shape != (pn.Np,) or throat_ids.shape != (pn.Nt,):
        raise ValueError("Persistent cluster state has incompatible cluster-ID fields")
    if np.any(pore_liquid < -VOLUME_TOLERANCE_M3) or np.any(throat_liquid < -VOLUME_TOLERANCE_M3):
        raise ValueError("Persistent cluster state contains negative liquid volume")
    if np.any(pore_liquid - pore_volume > VOLUME_TOLERANCE_M3):
        raise ValueError("Persistent cluster state overfills at least one pore")
    if np.any(throat_liquid - throat_volume > VOLUME_TOLERANCE_M3):
        raise ValueError("Persistent cluster state overfills at least one throat")
    if np.any((pore_liquid > VOLUME_TOLERANCE_M3) != (pore_ids >= 0)):
        raise ValueError("Persistent cluster pore ownership and liquid-volume masks disagree")
    if np.any((throat_liquid > VOLUME_TOLERANCE_M3) != (throat_ids >= 0)):
        raise ValueError("Persistent cluster throat ownership and liquid-volume masks disagree")

    records = list(state["clusters"])
    record_ids = {int(record["cluster_id"]) for record in records}
    assigned_ids = set(_cluster_ids(pore_ids).tolist()) | set(_cluster_ids(throat_ids).tolist())
    if record_ids != assigned_ids:
        raise ValueError("Persistent cluster records do not match assigned pore/throat cluster IDs")
    max_residual = 0.0
    for record in records:
        cluster_id = int(record["cluster_id"])
        assigned = float(np.sum(pore_liquid[pore_ids == cluster_id]) + np.sum(throat_liquid[throat_ids == cluster_id]))
        inventory = float(record["inventory_volume_m3"])
        residual = inventory - assigned
        max_residual = max(max_residual, abs(residual))
        if abs(residual) > VOLUME_TOLERANCE_M3:
            raise ValueError(f"Cluster {cluster_id} inventory does not equal allocated liquid volume")
    total_inventory = float(sum(float(record["inventory_volume_m3"]) for record in records))
    total_allocated = float(np.sum(pore_liquid) + np.sum(throat_liquid))
    total_residual = total_inventory - total_allocated
    if abs(total_residual) > VOLUME_TOLERANCE_M3:
        raise ValueError("Persistent cluster state violates global liquid-volume conservation")
    return {
        "passed": True,
        "cluster_count": len(records),
        "inventory_volume_m3": total_inventory,
        "allocated_volume_m3": total_allocated,
        "global_volume_residual_m3": float(total_residual),
        "max_cluster_volume_residual_m3": float(max_residual),
        "exclusive_pore_ownership": True,
        "exclusive_throat_ownership": True,
    }


def initialize_cluster_state(case_bundle: dict[str, Any], cluster_bundle: dict[str, Any]) -> dict[str, Any]:
    """Freeze the B6 allocation as the persistent initial state for B7.

    No cluster is evolved here.  The returned state is the single source of
    truth that subsequent pseudo-time event handlers must update in place (or
    copy transactionally) while preserving the checked invariants.
    """
    pn = case_bundle["network"]
    water = case_bundle["water"]
    conns = np.asarray(pn["throat.conns"], dtype=int)
    entry_pressure = np.asarray(water["throat.entry_pressure"], dtype=float)
    pore_liquid = np.asarray(cluster_bundle["pore_liquid_volume_m3"], dtype=float).copy()
    throat_liquid = np.asarray(cluster_bundle["throat_liquid_volume_m3"], dtype=float).copy()
    pore_ids = np.asarray(cluster_bundle["pore_cluster_id"], dtype=int).copy()
    throat_ids = np.asarray(cluster_bundle["throat_cluster_id"], dtype=int).copy()
    top_channel = set(np.asarray(case_bundle["meta"]["top_channel"], dtype=int).tolist())
    bottom_cl = set(np.asarray(case_bundle["meta"]["bottom_face"], dtype=int).tolist())
    fronts = _front_candidates(
        conns=conns,
        entry_pressure=entry_pressure,
        pore_cluster_id=pore_ids,
        pore_liquid_volume=pore_liquid,
    )
    initial_rows = {int(row["cluster_id"]): row for row in cluster_bundle.get("cluster_summary", [])}
    records: list[dict[str, Any]] = []
    cluster_ids = np.asarray(sorted(set(_cluster_ids(pore_ids).tolist()) | set(_cluster_ids(throat_ids).tolist())), dtype=int)
    for cluster_id in cluster_ids:
        pore_ids_for_cluster = np.flatnonzero(pore_ids == cluster_id)
        throat_ids_for_cluster = np.flatnonzero(throat_ids == cluster_id)
        interface = [item["throat_id"] for item in fronts.get(int(cluster_id), [])]
        records.append(
            {
                "cluster_id": int(cluster_id),
                "parent_cluster_ids": [int(cluster_id)],
                "inventory_volume_m3": float(
                    np.sum(pore_liquid[pore_ids == cluster_id]) + np.sum(throat_liquid[throat_ids == cluster_id])
                ),
                "pore_ids": pore_ids_for_cluster.astype(int),
                "throat_ids": throat_ids_for_cluster.astype(int),
                "gas_liquid_interface_throat_ids": np.asarray(interface, dtype=int),
                "front_candidates": fronts.get(int(cluster_id), []),
                "allocation_history": list(initial_rows.get(int(cluster_id), {}).get("allocation_history", [])),
                "channel_connected": bool(any(int(pore) in top_channel for pore in pore_ids_for_cluster)),
                "cl_connected": bool(any(int(pore) in bottom_cl for pore in pore_ids_for_cluster)),
                "through_plane_connected": _cluster_connects_boundaries(
                    int(cluster_id),
                    pore_cluster_id=pore_ids,
                    throat_cluster_id=throat_ids,
                    pore_liquid_volume=pore_liquid,
                    throat_liquid_volume=throat_liquid,
                    conns=conns,
                    bottom_cl=bottom_cl,
                    top_channel=top_channel,
                ),
                "status": (
                    "through_plane_breakthrough"
                    if _cluster_connects_boundaries(
                        int(cluster_id),
                        pore_cluster_id=pore_ids,
                        throat_cluster_id=throat_ids,
                        pore_liquid_volume=pore_liquid,
                        throat_liquid_volume=throat_liquid,
                        conns=conns,
                        bottom_cl=bottom_cl,
                        top_channel=top_channel,
                    )
                    else "channel_connected"
                    if any(int(pore) in top_channel for pore in pore_ids_for_cluster)
                    else "active"
                ),
            }
        )
    state = {
        "schema": STATE_SCHEMA,
        "time_s": 0.0,
        "step_index": 0,
        "pore_cluster_id": pore_ids,
        "throat_cluster_id": throat_ids,
        "pore_liquid_volume_m3": pore_liquid,
        "throat_liquid_volume_m3": throat_liquid,
        "clusters": records,
        "event_history": [],
        "description": (
            "Persistent B6 cluster state. B7 must evolve this state rather than re-seeding clusters from scratch; "
            "no growth, shrinkage, merger, or channel-outlet removal is performed during initialization."
        ),
    }
    state["invariants"] = validate_cluster_state(state, case_bundle)
    return state


def refresh_cluster_state(state: dict[str, Any], case_bundle: dict[str, Any], *, event: dict[str, Any] | None = None) -> dict[str, Any]:
    """Rebuild derived cluster records after a conservative state mutation."""
    pn = case_bundle["network"]
    water = case_bundle["water"]
    conns = np.asarray(pn["throat.conns"], dtype=int)
    entry_pressure = np.asarray(water["throat.entry_pressure"], dtype=float)
    pore_ids = np.asarray(state["pore_cluster_id"], dtype=int)
    throat_ids = np.asarray(state["throat_cluster_id"], dtype=int)
    pore_liquid = np.asarray(state["pore_liquid_volume_m3"], dtype=float)
    throat_liquid = np.asarray(state["throat_liquid_volume_m3"], dtype=float)
    old_records = {int(record["cluster_id"]): record for record in state.get("clusters", [])}
    top_channel = set(np.asarray(case_bundle["meta"]["top_channel"], dtype=int).tolist())
    bottom_cl = set(np.asarray(case_bundle["meta"]["bottom_face"], dtype=int).tolist())
    fronts = _front_candidates(
        conns=conns,
        entry_pressure=entry_pressure,
        pore_cluster_id=pore_ids,
        pore_liquid_volume=pore_liquid,
    )
    all_ids = np.asarray(sorted(set(_cluster_ids(pore_ids).tolist()) | set(_cluster_ids(throat_ids).tolist())), dtype=int)
    records: list[dict[str, Any]] = []
    for cluster_id in all_ids:
        pore_members = np.flatnonzero(pore_ids == cluster_id)
        throat_members = np.flatnonzero(throat_ids == cluster_id)
        old = old_records.get(int(cluster_id), {})
        connected = bool(any(int(pore) in top_channel for pore in pore_members))
        cl_connected = bool(any(int(pore) in bottom_cl for pore in pore_members))
        through_plane_connected = _cluster_connects_boundaries(
            int(cluster_id),
            pore_cluster_id=pore_ids,
            throat_cluster_id=throat_ids,
            pore_liquid_volume=pore_liquid,
            throat_liquid_volume=throat_liquid,
            conns=conns,
            bottom_cl=bottom_cl,
            top_channel=top_channel,
        )
        records.append(
            {
                "cluster_id": int(cluster_id),
                "parent_cluster_ids": list(old.get("parent_cluster_ids", [int(cluster_id)])),
                "inventory_volume_m3": float(
                    np.sum(pore_liquid[pore_ids == cluster_id]) + np.sum(throat_liquid[throat_ids == cluster_id])
                ),
                "pore_ids": pore_members.astype(int),
                "throat_ids": throat_members.astype(int),
                "gas_liquid_interface_throat_ids": np.asarray(
                    [item["throat_id"] for item in fronts.get(int(cluster_id), [])], dtype=int
                ),
                "front_candidates": fronts.get(int(cluster_id), []),
                "allocation_history": list(old.get("allocation_history", [])),
                "channel_connected": connected,
                "cl_connected": cl_connected,
                "through_plane_connected": through_plane_connected,
                "status": "through_plane_breakthrough" if through_plane_connected else "channel_connected" if connected else "active",
            }
        )
    state["clusters"] = records
    if event is not None:
        state.setdefault("event_history", []).append(dict(event))
    state["invariants"] = validate_cluster_state(state, case_bundle)
    return state
