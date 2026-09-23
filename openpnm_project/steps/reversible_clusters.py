from __future__ import annotations

"""Cluster inventory balance with a local invasion-percolation growth rule."""

import heapq
from typing import Any

import numpy as np

from ..numerical_tolerances import NUMERICAL_TOLERANCES

from .cluster_state import initialize_cluster_state


def _components(pore_mask: np.ndarray, conns: np.ndarray) -> list[np.ndarray]:
    """Return connected liquid-pore components using liquid--liquid throats."""
    neighbors: dict[int, list[int]] = {int(p): [] for p in np.flatnonzero(pore_mask)}
    for p0, p1 in conns:
        if pore_mask[p0] and pore_mask[p1]:
            neighbors[int(p0)].append(int(p1))
            neighbors[int(p1)].append(int(p0))
    remaining = set(neighbors)
    result: list[np.ndarray] = []
    while remaining:
        start = remaining.pop()
        stack = [start]
        group = [start]
        while stack:
            pore = stack.pop()
            for neighbor in neighbors[pore]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
                    group.append(neighbor)
        result.append(np.asarray(sorted(group), dtype=int))
    return result


def _append_front_candidates(
    candidates: list[tuple[float, int, int]],
    *,
    pore: int,
    accepted_pores: np.ndarray,
    claimed_throats: np.ndarray,
    adjacency: list[list[tuple[float, int, int]]],
) -> None:
    for pressure, throat, neighbor in adjacency[pore]:
        if not accepted_pores[neighbor] and not claimed_throats[throat]:
            heapq.heappush(candidates, (pressure, throat, neighbor))


def update_reversible_clusters(
    case_bundle: dict[str, Any],
    phase_state: dict[str, Any],
    interfacial_phase_change: dict[str, Any],
) -> dict[str, Any]:
    """Allocate each cluster inventory along its lowest-entry-pressure front.

    This is the first B6 version: the cluster inventory comes exclusively from
    the explicit B5 phase-change step.  The algorithm never creates liquid
    volume; it packs the available inventory through the capillary front.  If
    the inventory decreases in a later time step, reallocation naturally
    retracts the highest-entry-pressure, last-accessed elements first.
    """
    pn = case_bundle["network"]
    water = case_bundle["water"]
    conns = np.asarray(pn["throat.conns"], dtype=int)
    pore_volume = np.asarray(pn["pore.volume"], dtype=float)
    throat_volume = np.asarray(pn["throat.volume"], dtype=float)
    entry_pressure = np.asarray(water["throat.entry_pressure"], dtype=float)
    adjacency: list[list[tuple[float, int, int]]] = [[] for _ in range(pn.Np)]
    for throat, (p0, p1) in enumerate(conns):
        pressure = float(entry_pressure[throat])
        adjacency[int(p0)].append((pressure, int(throat), int(p1)))
        adjacency[int(p1)].append((pressure, int(throat), int(p0)))
    liquid_seed_mask = np.asarray(phase_state["pore_liquid_mask"], dtype=bool)
    inventory_pore_volume = np.asarray(
        interfacial_phase_change["pore_cluster_inventory_volume_m3_after_explicit_step"], dtype=float
    )
    if inventory_pore_volume.shape != pore_volume.shape:
        raise ValueError("Cluster update requires one liquid-inventory volume per pore")

    pore_liquid_volume = np.zeros(pn.Np, dtype=float)
    throat_liquid_volume = np.zeros(pn.Nt, dtype=float)
    pore_cluster_id = np.full(pn.Np, -1, dtype=int)
    throat_cluster_id = np.full(pn.Nt, -1, dtype=int)
    cluster_rows: list[dict[str, Any]] = []
    components = _components(liquid_seed_mask, conns)
    # Reserve every initial nucleus before any cluster grows. Otherwise an
    # early cluster could consume a later cluster's seed and overwrite its
    # inventory when that cluster is processed.
    globally_claimed_pores = liquid_seed_mask.copy()
    globally_claimed_throats = np.zeros(pn.Nt, dtype=bool)

    for cluster_id, seeds in enumerate(components):
        # The quantity to distribute is the cluster inventory after B5, not a
        # target saturation or a prescribed IP volume.
        available = float(np.sum(inventory_pore_volume[seeds]))
        initial_inventory = available
        # Earlier clusters are unavailable to this front. This prevents two
        # clusters from overwriting the same pore inventory in one update.
        accepted = globally_claimed_pores.copy()
        accepted[seeds] = True
        globally_claimed_pores[seeds] = True
        pore_cluster_id[seeds] = cluster_id
        allocation_history: list[dict[str, Any]] = []

        # Fill the existing nuclei first. This permits a partially filled
        # nucleus and gives a reversible path to zero volume under evaporation.
        for pore in seeds[np.argsort(-inventory_pore_volume[seeds], kind="stable")]:
            fill = min(available, float(pore_volume[pore]))
            pore_liquid_volume[pore] = fill
            available -= fill
            if fill > 0.0:
                allocation_history.append({"element_type": "pore", "element_id": int(pore), "volume_m3": float(fill), "entry_pressure_pa": None})
            if available <= NUMERICAL_TOLERANCES.positive_denominator:
                break

        candidates: list[tuple[float, int, int]] = []
        for pore in seeds:
            _append_front_candidates(
                candidates,
                pore=int(pore),
                accepted_pores=accepted,
                claimed_throats=globally_claimed_throats,
                adjacency=adjacency,
            )
        invaded_throats = 0
        while available > NUMERICAL_TOLERANCES.positive_denominator and candidates:
            pressure, throat, next_pore = heapq.heappop(candidates)
            if accepted[next_pore]:
                continue
            throat_fill = min(available, float(throat_volume[throat]))
            throat_liquid_volume[throat] = throat_fill
            throat_cluster_id[throat] = cluster_id
            globally_claimed_throats[throat] = True
            available -= throat_fill
            if throat_fill > 0.0:
                allocation_history.append({"element_type": "throat", "element_id": int(throat), "volume_m3": float(throat_fill), "entry_pressure_pa": float(pressure)})
            if throat_fill < throat_volume[throat] - NUMERICAL_TOLERANCES.positive_denominator:
                break
            pore_fill = min(available, float(pore_volume[next_pore]))
            pore_liquid_volume[next_pore] = pore_fill
            pore_cluster_id[next_pore] = cluster_id
            available -= pore_fill
            if pore_fill > 0.0:
                allocation_history.append({"element_type": "pore", "element_id": int(next_pore), "volume_m3": float(pore_fill), "entry_pressure_pa": float(pressure)})
            accepted[next_pore] = True
            globally_claimed_pores[next_pore] = True
            invaded_throats += 1
            if pore_fill < pore_volume[next_pore] - NUMERICAL_TOLERANCES.positive_denominator:
                break
            _append_front_candidates(
                candidates,
                pore=next_pore,
                accepted_pores=accepted,
                claimed_throats=globally_claimed_throats,
                adjacency=adjacency,
            )

        cluster_rows.append(
            {
                "cluster_id": int(cluster_id),
                "seed_pore_count": int(seeds.size),
                "inventory_volume_m3": initial_inventory,
                "allocated_pore_volume_m3": float(np.sum(pore_liquid_volume[pore_cluster_id == cluster_id])),
                "allocated_throat_volume_m3": float(np.sum(throat_liquid_volume[throat_cluster_id == cluster_id])),
                "unallocated_volume_m3": float(available),
                "invaded_front_throat_count": int(invaded_throats),
                "allocation_history": allocation_history,
            }
        )

    pore_mask = pore_liquid_volume > NUMERICAL_TOLERANCES.positive_denominator
    throat_mask = throat_liquid_volume > NUMERICAL_TOLERANCES.positive_denominator
    gas_mask = ~pore_mask
    interface_throat_mask = np.logical_xor(pore_mask[conns[:, 0]], pore_mask[conns[:, 1]])
    gas_interface_mask = np.zeros(pn.Np, dtype=bool)
    liquid_interface_mask = np.zeros(pn.Np, dtype=bool)
    for throat in np.flatnonzero(interface_throat_mask):
        p0, p1 = conns[throat]
        gas_interface_mask[p0 if gas_mask[p0] else p1] = True
        liquid_interface_mask[p0 if pore_mask[p0] else p1] = True

    allocated_total = float(np.sum(pore_liquid_volume) + np.sum(throat_liquid_volume))
    inventory_total = float(np.sum(inventory_pore_volume))
    result = {
        "cluster_balance_equation": "V_l,c^(n+1) = V_l,c^n + n_dot_pc,c * dt * M_H2O / rho_l",
        "capillary_growth_rule": "At each cluster front, invade the reachable throat with minimum entry pressure.",
        "cluster_count": int(len(components)),
        "cluster_summary": cluster_rows,
        "pore_liquid_volume_m3": pore_liquid_volume,
        "throat_liquid_volume_m3": throat_liquid_volume,
        "pore_liquid_saturation": pore_liquid_volume / np.maximum(
            pore_volume, NUMERICAL_TOLERANCES.positive_denominator
        ),
        "pore_liquid_mask": pore_mask,
        "throat_liquid_mask": throat_mask,
        "pore_cluster_id": pore_cluster_id,
        "throat_cluster_id": throat_cluster_id,
        "pore_gas_mask": gas_mask,
        "throat_gas_liquid_interface_mask": interface_throat_mask,
        "pore_gas_liquid_interface_mask": gas_interface_mask,
        "pore_liquid_interface_mask": liquid_interface_mask,
        "initial_cluster_inventory_volume_m3": inventory_total,
        "allocated_cluster_liquid_volume_m3": allocated_total,
        "cluster_volume_balance_error_m3": float(inventory_total - allocated_total),
        "description": (
            "B6 reversible cluster inventory allocation. The B5 phase-change inventory determines available water; "
            "a local minimum-entry-pressure invasion rule determines its spatial growth path."
        ),
    }
    result["persistent_cluster_state"] = initialize_cluster_state(case_bundle, result)
    result["persistent_state_invariants"] = result["persistent_cluster_state"]["invariants"]
    result["description"] += " The allocation is frozen as a persistent initial state for the future B7 pseudo-time loop."
    return result
