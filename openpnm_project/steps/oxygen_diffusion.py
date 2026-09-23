from __future__ import annotations

from typing import Any

import numpy as np
import openpnm as op

from ..numerical_tolerances import NUMERICAL_TOLERANCES


def solve_oxygen_diffusion(
    case_bundle: dict[str, Any],
    *,
    pore_occupancy: np.ndarray,
    throat_occupancy: np.ndarray,
    pc_pa: float,
) -> dict[str, Any]:
    pn = case_bundle["network"]
    air = case_bundle["air"]
    meta = case_bundle["meta"]
    geometry = meta["geometry"]
    settings = case_bundle.get("operating_point_generation", {})
    transport_model = str(
        settings.get(
            "blocked_throat_transport_model",
            settings.get("oxygen_blocked_throat_transport_mode", "liquid_diffusion_physical"),
        )
    ).strip().lower()
    heuristic_reduction_factor = float(settings.get("gas_conductance_reduction_factor", 1e-6))
    oxygen_diffusivity_liquid = float(settings.get("oxygen_diffusivity_liquid_m2_per_s", 2.0e-9))
    oxygen_henry_cc = float(settings.get("oxygen_henry_dimensionless_cc", 0.03))
    absolute_solver_floor = float(
        settings.get("absolute_solver_conductance_floor", NUMERICAL_TOLERANCES.absolute_solver_conductance)
    )

    g_base = np.asarray(air["throat.diffusive_conductance"]).copy()
    gas_diffusivity = float(np.nanmean(np.asarray(air["throat.diffusivity"], dtype=float)))
    if not np.isfinite(gas_diffusivity) or gas_diffusivity <= 0.0:
        gas_diffusivity = float(np.nanmean(np.asarray(air["pore.diffusivity"], dtype=float)))
    if transport_model == "liquid_diffusion_physical":
        reduction_factor = oxygen_henry_cc * oxygen_diffusivity_liquid / max(
            gas_diffusivity, NUMERICAL_TOLERANCES.positive_denominator
        )
        reduction_factor_source = "Henry partitioning times liquid/gas O2 diffusivity ratio"
    elif transport_model == "impermeable_blocked":
        reduction_factor = 0.0
        reduction_factor_source = "impermeable limiting case; only solver floor keeps matrix solvable"
    elif transport_model == "heuristic_reduced":
        reduction_factor = heuristic_reduction_factor
        reduction_factor_source = "configured heuristic reduction factor"
    else:
        raise ValueError(
            "Unsupported blocked_throat_transport_model="
            f"{transport_model!r}. Expected 'liquid_diffusion_physical', "
            "'heuristic_reduced', or 'impermeable_blocked'."
        )

    positive = g_base[g_base > 0.0]
    g_solver_floor = (
        max(float(positive.min()) * NUMERICAL_TOLERANCES.solver_conductance_relative, absolute_solver_floor)
        if positive.size
        else absolute_solver_floor
    )
    g_eff = g_base.copy()
    blocked_mask = np.asarray(throat_occupancy, dtype=bool)
    configured_blocked = reduction_factor * g_base
    floor_applied_mask = blocked_mask & (configured_blocked < g_solver_floor)
    g_eff[blocked_mask] = np.maximum(configured_blocked[blocked_mask], g_solver_floor)
    air["throat.diffusive_conductance_eff"] = g_eff

    c_in = float(case_bundle["oxygen_concentration_inlet"])
    c_out = float(case_bundle["oxygen_concentration_outlet"])

    fd = op.algorithms.FickianDiffusion(network=pn, phase=air)
    fd.settings["quantity"] = "pore.concentration"
    fd.settings["conductance"] = "throat.diffusive_conductance_eff"
    fd.set_value_BC(pores=meta["top_channel"], values=c_in, mode="overwrite")
    fd.set_value_BC(pores=meta["bottom_face"], values=c_out, mode="overwrite")
    fd.run()

    delta_c = c_in - c_out
    area = geometry["channel_width_m"] * geometry["channel_length_m"]
    flux = abs(float(fd.rate(pores=meta["bottom_face"]).sum()))
    d_eff = flux * geometry["gdl_thickness_m"] / (area * delta_c)

    return {
        "selected_pressure_pa": pc_pa,
        "pore_occupancy": pore_occupancy,
        "throat_occupancy": throat_occupancy,
        "concentration": fd["pore.concentration"].copy(),
        "effective_diffusivity_m2_per_s": d_eff,
        "air_pore_diffusivity_m2_per_s": float(np.asarray(air["pore.diffusivity"], dtype=float).mean()),
        "air_throat_diffusivity_m2_per_s": float(np.asarray(air["throat.diffusivity"], dtype=float).mean()),
        "diffusivity_source": "OpenPNM_Air",
        "diffusivity_field_assumption": "uniform_mean_from_OpenPNM_Air",
        "O2_conductance_before_blockage_sum": float(np.sum(g_base)),
        "O2_conductance_after_blockage_sum": float(np.sum(g_eff)),
        "blocked_throat_transport_model": transport_model,
        "gas_conductance_reduction_factor": float(reduction_factor),
        "configured_heuristic_gas_conductance_reduction_factor": float(heuristic_reduction_factor),
        "gas_conductance_reduction_factor_source": reduction_factor_source,
        "oxygen_diffusivity_liquid_m2_per_s": float(oxygen_diffusivity_liquid),
        "oxygen_henry_dimensionless_cc": float(oxygen_henry_cc),
        "solver_absolute_conductance_floor": float(g_solver_floor),
        "absolute_solver_conductance_floor": float(absolute_solver_floor),
        "absolute_solver_floor_used": bool(np.any(floor_applied_mask)),
        "solver_floor_applied": bool(np.any(floor_applied_mask)),
        "solver_floor_applied_blocked_throat_count": int(np.count_nonzero(floor_applied_mask)),
        "blocked_throat_count": int(np.count_nonzero(blocked_mask)),
        "blocked_conductance_model": transport_model,
        "description": "OpenPNM Fickian oxygen diffusion through the current water-blocked pore network.",
    }
