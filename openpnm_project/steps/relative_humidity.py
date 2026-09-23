from __future__ import annotations

from typing import Any

import numpy as np

from ..constants import GAS_CONSTANT_J_PER_MOL_K
from ..numerical_tolerances import NUMERICAL_TOLERANCES
from .operating_point_boundary_conditions import water_saturation_pressure_pa
from .reduced_saturation_pressure import (
    SATURATION_PRESSURE_MODEL,
    SATURATION_PRESSURE_PROPERTY,
    ensure_reduced_antoine_saturation_pressure,
)


def compute_relative_humidity(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    vapor_bundle: dict[str, Any],
    heat_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute RH from c_H2O and the local saturation concentration c_sat(T)."""
    c_h2o = np.asarray(vapor_bundle["pore_water_vapor_concentration_mol_per_m3"], dtype=float)
    if heat_bundle is not None and "pore_temperature_k" in heat_bundle:
        pore_temperature_k = np.asarray(heat_bundle["pore_temperature_k"], dtype=float)
    elif "pore_temperature_k" in vapor_bundle:
        pore_temperature_k = np.asarray(vapor_bundle["pore_temperature_k"], dtype=float)
    else:
        pore_temperature_k = np.full_like(c_h2o, float(boundary_conditions["temperature_k"]), dtype=float)
    if pore_temperature_k.shape != c_h2o.shape or np.any(pore_temperature_k <= 0.0):
        raise ValueError("pore temperature field must be positive and match the vapor-concentration field")

    reduced_route = str(case_bundle.get("model_route", {}).get("active_mode", "")).strip() == "reduced_aghighi_2017"
    if reduced_route:
        p_sat = ensure_reduced_antoine_saturation_pressure(case_bundle, temperature_k=pore_temperature_k)
    else:
        p_sat = np.asarray([water_saturation_pressure_pa(value) for value in pore_temperature_k], dtype=float)
    pore_c_sat = p_sat / (GAS_CONSTANT_J_PER_MOL_K * pore_temperature_k)
    rh = c_h2o / np.maximum(pore_c_sat, NUMERICAL_TOLERANCES.concentration_floor_mol_per_m3)
    return {
        "pore_temperature_k": pore_temperature_k,
        "pore_water_vapor_concentration_mol_per_m3": c_h2o,
        "pore_relative_humidity": rh,
        "pore_water_vapor_saturation_concentration_mol_per_m3": pore_c_sat,
        "pore_water_saturation_pressure_pa": p_sat,
        "relative_humidity_min": float(rh.min()),
        "relative_humidity_max": float(rh.max()),
        "description": "Relative humidity reconstructed from the vapor concentration field and local c_sat(T).",
        **(
            {
                "saturation_pressure_model": SATURATION_PRESSURE_MODEL,
                "saturation_pressure_property": SATURATION_PRESSURE_PROPERTY,
                "saturation_pressure_temperature_source": "local Fourier pore.temperature",
                "saturation_pressure_units": "Pa",
            }
            if reduced_route
            else {}
        ),
    }
