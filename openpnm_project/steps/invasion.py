from __future__ import annotations

from typing import Any

import numpy as np
import openpnm as op


def run_invasion(
    case_bundle: dict[str, Any],
    *,
    inlet_pores: np.ndarray | None = None,
    seed_mode: str = "cl_side",
    sequence_source: str = "openpnm_invasion_percolation",
) -> dict[str, Any]:
    pn = case_bundle["network"]
    water = case_bundle["water"]
    meta = case_bundle["meta"]
    inlet = np.asarray(meta["bottom_face"] if inlet_pores is None else inlet_pores, dtype=int)

    ip = op.algorithms.InvasionPercolation(network=pn, phase=water)
    ip.set_inlet_BC(pores=inlet)
    ip.set_outlet_BC(pores=meta["top_channel"])
    ip.run()

    invaded = np.asarray(ip["throat.invasion_sequence"] >= 0, dtype=bool)
    pressures = np.asarray(water["throat.entry_pressure"][invaded], dtype=float)
    sample_pressure = float(np.median(pressures)) if pressures.size else 0.0

    return {
        **case_bundle,
        "invasion": ip,
        "sample_pressure_pa": sample_pressure,
        "ip_seed_mode": str(seed_mode),
        "ip_sequence_source": str(sequence_source),
        "ip_seed_count": int(inlet.size),
        "ip_valid_invaded_pore_count": int(np.count_nonzero(np.asarray(ip["pore.invasion_sequence"], dtype=float) >= 0.0)),
        "ip_valid_invaded_throat_count": int(np.count_nonzero(np.asarray(ip["throat.invasion_sequence"], dtype=float) >= 0.0)),
        "description": "Water invasion upward from the CL/GDL side toward the channel side.",
    }
