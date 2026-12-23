from __future__ import annotations

"""Initial liquid-state and gas--liquid interface construction for phase change.

This module intentionally does *not* transfer mass or heat.  It establishes the
state variables that a later Eq. (17) interfacial-flux solver must consume.
"""

from typing import Any

import numpy as np

from ..numerical_tolerances import NUMERICAL_TOLERANCES


def _settings(config: dict[str, Any]) -> dict[str, Any]:
    raw = dict(config.get("phase_state", {}))
    return {
        "enabled": bool(raw.get("enabled", True)),
        "nucleation_rh_excess": float(raw.get("nucleation_rh_excess", 0.02)),
        "max_seed_count": int(raw.get("max_seed_count", 32)),
        "minimum_seed_count": int(raw.get("minimum_seed_count", 0)),
        "initial_seed_saturation": float(raw.get("initial_seed_saturation", 0.02)),
        "liquid_occupancy_threshold": float(raw.get("liquid_occupancy_threshold", NUMERICAL_TOLERANCES.saturation_occupancy)),
    }


def initialize_phase_state(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    relative_humidity_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Create a bounded nucleation state and its gas--liquid interface set.

    Nucleation is an explicit, configurable *first test model* of paper Eq. (16),
    not a calibrated nucleation law.  A pore may seed only if it is locally
    supersaturated.  Among eligible pores, smaller pores are selected first as a
    transparent hydrophilic/capillary preference until material-specific
    wettability data are available.
    """
    settings = _settings(config)
    network = case_bundle["network"]
    rh = np.asarray(relative_humidity_bundle["pore_relative_humidity"], dtype=float)
    pore_volume = np.asarray(network["pore.volume"], dtype=float)
    pore_diameter = np.asarray(network["pore.diameter"], dtype=float)
    conns = np.asarray(network["throat.conns"], dtype=int)
    if rh.shape != pore_volume.shape:
        raise ValueError("Relative-humidity and pore-volume arrays must have the same length")

    eligible = rh >= 1.0 + settings["nucleation_rh_excess"]
    candidates = np.flatnonzero(eligible)
    # Deterministic ordering: smaller pores first, then larger supersaturation.
    ordered = candidates[np.lexsort((-rh[candidates], pore_diameter[candidates]))]
    if settings["enabled"]:
        count = min(len(ordered), max(settings["max_seed_count"], 0))
        if len(ordered) > 0:
            count = max(count, min(settings["minimum_seed_count"], len(ordered)))
        seed_pores = ordered[:count]
    else:
        seed_pores = np.empty(0, dtype=int)

    saturation = np.zeros(network.Np, dtype=float)
    saturation[seed_pores] = settings["initial_seed_saturation"]
    liquid_volume = saturation * pore_volume
    liquid_mask = saturation > settings["liquid_occupancy_threshold"]
    gas_mask = ~liquid_mask

    throat_liquid_gas = np.logical_xor(liquid_mask[conns[:, 0]], liquid_mask[conns[:, 1]])
    interface_throats = np.flatnonzero(throat_liquid_gas)
    gas_interface_pores = np.zeros(network.Np, dtype=bool)
    liquid_interface_pores = np.zeros(network.Np, dtype=bool)
    if interface_throats.size:
        interface_conns = conns[interface_throats]
        for endpoint in (0, 1):
            pores = interface_conns[:, endpoint]
            gas_interface_pores[pores[gas_mask[pores]]] = True
            liquid_interface_pores[pores[liquid_mask[pores]]] = True

    return {
        "enabled": settings["enabled"],
        "settings": settings,
        "pore_liquid_saturation": saturation,
        "pore_liquid_volume_m3": liquid_volume,
        "pore_liquid_mask": liquid_mask,
        "pore_gas_mask": gas_mask,
        "pore_gas_liquid_interface_mask": gas_interface_pores,
        "pore_liquid_interface_mask": liquid_interface_pores,
        "throat_gas_liquid_interface_mask": throat_liquid_gas,
        "nucleation_candidate_mask": eligible,
        "nucleation_seed_mask": liquid_mask,
        "nucleation_candidate_count": int(candidates.size),
        "nucleation_seed_count": int(seed_pores.size),
        "gas_liquid_interface_pore_count": int(np.count_nonzero(gas_interface_pores)),
        "gas_liquid_interface_throat_count": int(interface_throats.size),
        "initial_liquid_volume_m3": float(np.sum(liquid_volume)),
        "description": (
            "Step 5a only: bounded, RH-eligible initial nuclei and the derived gas-liquid "
            "interface set. No phase-change mass rate or latent-heat term is applied."
        ),
    }
