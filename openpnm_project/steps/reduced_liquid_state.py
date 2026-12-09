"""Step 8: stored seed-cluster topology, with no physical liquid inventory.

Wet--wet throats are topology connections although their vapor conductance is
zero. Domain eligibility filters cluster membership only; it never changes the
accepted Eq.16 seeds, Eq.17 interfaces, transport BCs or physical occupancy.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _mask(value, size, name, default=True):
    if value is None:
        return np.full(size, default, dtype=bool)
    array = np.asarray(value)
    if array.shape != (size,) or array.dtype != np.dtype(bool):
        raise ValueError(f"{name} must be a boolean array of shape ({size},)")
    return array.copy()


def initialize_reduced_liquid_state(
    network, reduced_nucleation_bundle, vapor_bundle, *,
    pore_eligible=None, throat_eligible=None, liquid_connection_mask=None,
):
    """Initialize once from authoritative Eq.16/Eq.17 outputs, without mutation.

    Optional eligibility defaults to network liquid_eligible fields, otherwise
    all elements. An explicit connection mask can exclude wet--wet connections;
    true entries must join two accepted wet seeds. Eligibility cannot enable a
    dry--wet connection. No identity updates/merge/split events are implemented.
    """
    n, m = network.Np, network.Nt
    conns = np.asarray(network["throat.conns"], dtype=int)
    seeds = _mask(reduced_nucleation_bundle["pore.nucleation_site"], n, "nucleation sites")
    wet = _mask(vapor_bundle["wet_pore_mask"], n, "wet_pore_mask")
    if not np.array_equal(seeds, wet):
        raise ValueError("Step 8 initialization requires the existing wet mask to equal Eq.16 seeds")
    pe = _mask(network.get("pore.liquid_eligible") if pore_eligible is None else pore_eligible, n, "pore eligibility")
    te = _mask(network.get("throat.liquid_eligible") if throat_eligible is None else throat_eligible, m, "throat eligibility")
    wet_wet = wet[conns[:, 0]] & wet[conns[:, 1]]
    requested = wet_wet.copy() if liquid_connection_mask is None else _mask(liquid_connection_mask, m, "liquid connections")
    if np.any(requested & ~wet_wet):
        raise ValueError("Liquid-topology connections must join two wet seed pores")
    connections = requested & te & pe[conns[:, 0]] & pe[conns[:, 1]]
    members = seeds & pe

    # OpenPNM 3.6.1 topotools.find_clusters selects site vs bond by mask length;
    # Np == Nt is ambiguous, and bond utilities remove isolated seed nodes.
    # SciPy explicitly supports an edge-filtered graph AND isolated seeds.
    edges = conns[connections]
    graph = coo_matrix((np.ones(len(edges), dtype=bool), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    _, labels = connected_components(graph, directed=False, return_labels=True)
    groups = [np.flatnonzero(members & (labels == label)) for label in np.unique(labels[members])]
    groups.sort(key=lambda indices: int(indices[0]))
    pore_ids = np.full(n, -1, dtype=int)
    for cluster_id, indices in enumerate(groups):
        pore_ids[indices] = cluster_id
    throat_ids = np.full(m, -1, dtype=int)
    throat_ids[connections] = pore_ids[conns[connections, 0]]

    # Same dry-neighbour rule as _apply_reduced_wet_topology, independent of
    # cluster-domain exclusions and of zero wet--wet VAPOR conductance.
    interface_throats = wet[conns[:, 0]] ^ wet[conns[:, 1]]
    interface = np.zeros(n, dtype=bool)
    touched = conns[interface_throats].ravel()
    interface[touched] = wet[touched]
    expected = np.zeros(n, dtype=bool)
    expected[np.asarray(vapor_bundle["interface_pores"], dtype=int)] = True
    if not np.array_equal(interface, expected):
        raise ValueError("Step 8 derived interfaces do not match the existing Eq.17 interface mask")
    internal = wet & ~interface
    expected_internal = np.zeros(n, dtype=bool)
    expected_internal[np.asarray(vapor_bundle["internal_wet_pores"], dtype=int)] = True
    if not np.array_equal(internal, expected_internal):
        raise ValueError("Step 8 internal wet pores do not match the vapor topology")
    records = []
    for cluster_id, indices in enumerate(groups):
        associated = np.flatnonzero(throat_ids == cluster_id)
        boundary = np.flatnonzero(interface_throats & ((pore_ids[conns[:, 0]] == cluster_id) | (pore_ids[conns[:, 1]] == cluster_id)))
        records.append({"cluster_id": cluster_id, "seed_pore_ids": indices.tolist(),
                        "associated_throat_ids": associated.tolist(),
                        "interface_pore_ids": indices[interface[indices]].tolist(),
                        "interface_throat_ids": boundary.tolist(),
                        "pore_count": len(indices), "throat_count": len(associated)})
    return {
        "schema": "reduced_nucleation_seed_clusters", "version": 1,
        "initialized": True, "state_kind": "nucleation-seeded topology; not physical liquid saturation",
        "identity_policy": "Initialization IDs ordered by minimum seed pore; next_cluster_id reserved for future updates",
        "next_cluster_id": len(records),
        "pore.liquid_seed": seeds, "pore.cluster_seed": members,
        "pore.liquid_eligible": pe, "throat.liquid_eligible": te,
        "pore.liquid_cluster_id": pore_ids, "throat.liquid_cluster_id": throat_ids,
        "throat.liquid_seed_connection": connections,
        "pore.gas_liquid_interface": interface, "throat.gas_liquid_interface": interface_throats,
        "pore.internal_wet": internal, "clusters": records,
        "cluster_to_pores": {r["cluster_id"]: r["seed_pore_ids"] for r in records},
        "cluster_to_throats": {r["cluster_id"]: r["associated_throat_ids"] for r in records},
        "diagnostics": {
            "seed_count": int(seeds.sum()), "cluster_seed_count": int(members.sum()),
            "cluster_count": len(records), "cluster_sizes": [r["pore_count"] for r in records],
            "seed_connection_throat_count": int(connections.sum()),
            "interface_pore_count": int(interface.sum()), "interface_throat_count": int(interface_throats.sum()),
            "internal_wet_pore_count": int(internal.sum()),
            "excluded_pore_count": int((~pe).sum()), "excluded_throat_count": int((~te).sum()),
            "excluded_seed_count": int((seeds & ~pe).sum()), "eq17_interface_mask_verified": True,
            "eligibility_definition": "Explicit topology-domain masks; default all GDL. Independent of nucleation eligibility and physical BCs; Eq.17 masks remain unfiltered.",
            "connection_definition": "Wet--wet network throat, explicitly allowed and eligible at both ends; unrelated to vapor conductance",
            "component_api": "scipy.sparse.csgraph.connected_components(directed=False)",
            "physical_occupied_pore_count": 0, "physical_occupied_throat_count": 0,
            "liquid_inventory_active": False, "growth_active": False, "retraction_active": False,
            "capillary_invasion_active": False, "pseudotime_active": False,
            "pseudo_time_elapsed_s": 0.0,
        },
    }


def export_reduced_liquid_state(result, output_dir):
    """Write reconstructible topology tables without exporting invented inventory."""
    state = result["reduced_liquid_state"]
    network = result["case_bundle"]["network"]
    coords = np.asarray(network["pore.coords"])
    conns = np.asarray(network["throat.conns"])
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"schema": state["schema"], "version": state["version"], "initialized": True,
               "state_kind": state["state_kind"], "model_route": result["config"]["liquid_model"]["active_mode"],
               "geometry": result["geometry"], "network_shape": [result["setup"][f"n{a}"] for a in "xyz"],
               "pore_count": network.Np, "throat_count": network.Nt,
               "operating_point": result["operating_point_input"],
               "identity_policy": state["identity_policy"], "next_cluster_id": state["next_cluster_id"],
               **state["diagnostics"], "clusters": state["clusters"]}
    import openpnm as op
    config = result["config"]
    configured_seed = config.get("network", {}).get("rng_seed")
    uses_rng = result.get("geometry_uses_configured_rng")
    summary["provenance"] = {
        "source_configuration_path": result.get("source_config_path"),
        "resolved_configuration_snapshot_path": str(Path(result["output_dir"])/"config_snapshot.json") if result.get("output_dir") else None,
        "resolved_configuration_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest(),
        "configuration_hash_serialization": "Complete resolved config, JSON sort_keys=True, compact separators, UTF-8",
        "network_spacing_m": {a: result["setup"].get(f"d{a}_m") for a in "xyz"},
        "configured_rng_seed": configured_seed,
        "effective_rng_seed": configured_seed if uses_rng else None,
        "geometry_uses_configured_rng": uses_rng,
        "geometry_generation_policy": result.get("geometry_generation_policy", "Not supplied by caller"),
        "openpnm_version": op.__version__, "component_identification_algorithm": state["diagnostics"]["component_api"],
        "state_schema_version": state["version"],
        "seed_connection_rule": state["diagnostics"]["connection_definition"],
        "domain_eligibility_definition": state["diagnostics"]["eligibility_definition"],
        "interpretation": "Provisional seed connectivity is not physical liquid connectivity; inventory inactive",
    }
    paths = [folder / "reduced_liquid_cluster_state_summary.json",
             folder / "reduced_liquid_cluster_pores.csv", folder / "reduced_liquid_cluster_throats.csv"]
    paths[0].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    def write(path, columns):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(zip(*columns.values()))
    pore_fields = [key for key in state if key.startswith("pore.")]
    throat_fields = [key for key in state if key.startswith("throat.")]
    write(paths[1], {"pore_index": np.arange(network.Np), "x_m": coords[:, 0], "y_m": coords[:, 1], "z_m": coords[:, 2],
                     "diameter_m": network["pore.diameter"], **{key: state[key] for key in pore_fields}})
    write(paths[2], {"throat_index": np.arange(network.Nt), "pore_i": conns[:, 0], "pore_j": conns[:, 1],
                     "diameter_m": network["throat.diameter"], **{key: state[key] for key in throat_fields}})
    return paths
