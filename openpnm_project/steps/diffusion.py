from __future__ import annotations

from typing import Any

import numpy as np

from .oxygen_diffusion import solve_oxygen_diffusion


def occupancy_at_pressure(case_bundle: dict[str, Any], pc_pa: float) -> tuple[np.ndarray, np.ndarray]:
    invasion = case_bundle["invasion"]
    if "throat.invasion_pressure" in invasion.keys():
        throat_occ = np.asarray(invasion["throat.invasion_pressure"] <= pc_pa, dtype=bool)
    else:
        throat_occ = np.asarray(case_bundle["water"]["throat.entry_pressure"] <= pc_pa, dtype=bool)

    if "pore.invasion_pressure" in invasion.keys():
        pore_occ = np.asarray(invasion["pore.invasion_pressure"] <= pc_pa, dtype=bool)
    else:
        conns = case_bundle["network"]["throat.conns"][throat_occ]
        pore_occ = np.zeros(case_bundle["network"].Np, dtype=bool)
        if conns.size:
            pore_occ[np.unique(conns)] = True
    return pore_occ.astype(np.uint8), throat_occ.astype(np.uint8)


def run_diffusion(case_bundle: dict[str, Any], pc_pa: float | None = None) -> dict[str, Any]:
    pc = float(case_bundle["sample_pressure_pa"] if pc_pa is None else pc_pa)

    if pc_pa is None and "selected_pore_occupancy" in case_bundle and "selected_throat_occupancy" in case_bundle:
        pore_occ = np.asarray(case_bundle["selected_pore_occupancy"], dtype=np.uint8)
        throat_occ = np.asarray(case_bundle["selected_throat_occupancy"], dtype=np.uint8)
    else:
        pore_occ, throat_occ = occupancy_at_pressure(case_bundle, pc)
    oxygen_bundle = solve_oxygen_diffusion(
        case_bundle,
        pore_occupancy=pore_occ,
        throat_occupancy=throat_occ,
        pc_pa=pc,
    )
    return {
        **case_bundle,
        **oxygen_bundle,
    }
