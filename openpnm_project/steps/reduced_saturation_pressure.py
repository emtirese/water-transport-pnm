"""Authoritative OpenPNM Antoine saturation pressure for the reduced route."""

from __future__ import annotations

from typing import Any

import numpy as np
import openpnm as op


SATURATION_PRESSURE_PROPERTY = "pore.water_saturation_pressure"
SATURATION_PRESSURE_MODEL = "openpnm.models.phase.vapor_pressure.liquid_pure_antoine"


def ensure_reduced_antoine_saturation_pressure(
    case_bundle: dict[str, Any], *, temperature_k: np.ndarray | None = None
) -> np.ndarray:
    """Regenerate the single reduced-route Antoine property on ``water``.

    OpenPNM 3.6.1's ``liquid_pure_antoine`` accepts temperature in K and
    returns vapor pressure in Pa.  The water phase is the sole owner of the
    model; air only consumes the resulting equilibrium property indirectly.
    """
    network = case_bundle["network"]
    water = case_bundle.get("water")
    if water is None:
        # Small deterministic unit-network fixtures predate the shared water
        # phase.  Attach the same OpenPNM Water phase/model rather than
        # falling back to the retired project correlation.
        water = op.phase.Water(network=network)
        case_bundle["water"] = water
    if temperature_k is None:
        temperature_k = np.asarray(
            case_bundle.get("latest_fourier_temperature_field_k", water.get("pore.temperature", np.nan)), dtype=float
        )
    temperature = np.asarray(temperature_k, dtype=float)
    if temperature.shape != (network.Np,) or np.any(~np.isfinite(temperature)) or np.any(temperature <= 0.0):
        raise ValueError("Reduced Antoine saturation pressure requires one finite positive local Fourier temperature per pore")
    water["pore.temperature"] = temperature
    if SATURATION_PRESSURE_PROPERTY not in water.models:
        water.add_model(
            propname=SATURATION_PRESSURE_PROPERTY,
            model=op.models.phase.vapor_pressure.liquid_pure_antoine,
            T="pore.temperature",
        )
    water.regenerate_models(propnames=[SATURATION_PRESSURE_PROPERTY])
    pressure = np.asarray(water[SATURATION_PRESSURE_PROPERTY], dtype=float)
    if pressure.shape != (network.Np,) or np.any(~np.isfinite(pressure)) or np.any(pressure <= 0.0):
        raise ValueError("OpenPNM Antoine saturation pressure must be finite and strictly positive in Pa")
    return pressure


def reduced_antoine_saturation_pressure(case_bundle: dict[str, Any]) -> np.ndarray:
    """Return the already-synchronized reduced Antoine pressure property."""
    water = case_bundle["water"]
    if SATURATION_PRESSURE_PROPERTY not in water:
        return ensure_reduced_antoine_saturation_pressure(case_bundle)
    pressure = np.asarray(water[SATURATION_PRESSURE_PROPERTY], dtype=float)
    if np.any(~np.isfinite(pressure)) or np.any(pressure <= 0.0):
        raise ValueError("OpenPNM Antoine saturation pressure must be finite and strictly positive in Pa")
    return pressure


def reduced_antoine_saturation_pressure_at_temperature(temperature_k: float) -> float:
    """Evaluate the authoritative reduced-route Antoine property at ``T``.

    Operating-point boundary conditions are derived before the physical GDL
    network and its shared water phase exist.  This tiny one-pore OpenPNM
    fixture deliberately evaluates the *same* ``Water`` phase property and
    model used later in the GDL; it is not a second Antoine correlation.
    """
    temperature = float(temperature_k)
    network = op.network.Cubic(shape=[1, 1, 1], spacing=1.0)
    pressure = ensure_reduced_antoine_saturation_pressure(
        {"network": network}, temperature_k=np.asarray([temperature], dtype=float)
    )
    return float(pressure[0])
