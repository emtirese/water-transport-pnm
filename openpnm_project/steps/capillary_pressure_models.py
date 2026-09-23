from __future__ import annotations

from typing import Any

import numpy as np

from ..numerical_tolerances import NUMERICAL_TOLERANCES
import openpnm as op

from ..config import resolve_liquid_distribution_settings


def _derive_toroid_geometry(pn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    conns = np.asarray(pn["throat.conns"], dtype=int)
    throat_radius = 0.5 * np.asarray(pn["throat.diameter"], dtype=float)
    pore_radius_1 = 0.5 * np.asarray(pn["pore.diameter"][conns[:, 0]], dtype=float)
    pore_radius_2 = 0.5 * np.asarray(pn["pore.diameter"][conns[:, 1]], dtype=float)
    neighbor_radius = np.minimum(pore_radius_1, pore_radius_2)
    r_toroid = np.maximum(neighbor_radius, throat_radius * 1.05)
    scale_a = np.maximum(0.5 * np.asarray(pn["throat.length"], dtype=float), throat_radius)
    scale_b = np.maximum(neighbor_radius - throat_radius, throat_radius * 0.25)
    return r_toroid, scale_a, scale_b


def assign_capillary_entry_pressure(
    config: dict[str, Any],
    network_bundle: dict[str, Any],
    water,
) -> dict[str, Any]:
    pn = network_bundle["network"]
    fluid = config["fluid"]
    gdl = config["gdl"]
    liquid_cfg = resolve_liquid_distribution_settings(config)
    requested_model = str(liquid_cfg["capillary_pressure_model"]).strip().lower()

    sigma = float(fluid["surface_tension_n_per_m"])
    theta_deg = float(gdl["contact_angle_deg"])
    theta = theta_deg * np.ones(pn.Nt, dtype=float)
    sigma_arr = sigma * np.ones(pn.Nt, dtype=float)

    pn["throat.contact_angle_deg"] = theta
    pn["throat.contact_angle"] = theta
    pn["throat.surface_tension"] = sigma_arr
    water["throat.contact_angle"] = theta
    water["throat.surface_tension"] = sigma_arr

    throat_diameter = np.asarray(pn["throat.diameter"], dtype=float)
    throat_radius = 0.5 * throat_diameter
    touch_length = np.asarray(pn.get("throat.length", throat_diameter), dtype=float)
    pn["throat.touch_length"] = touch_length
    water["throat.touch_length"] = touch_length
    pn["pore.contact_angle"] = float(theta_deg) * np.ones(pn.Np, dtype=float)
    pn["pore.surface_tension"] = sigma * np.ones(pn.Np, dtype=float)
    water["pore.contact_angle"] = float(theta_deg) * np.ones(pn.Np, dtype=float)
    water["pore.surface_tension"] = sigma * np.ones(pn.Np, dtype=float)

    r_toroid, scale_a, scale_b = _derive_toroid_geometry(pn)
    pn["throat.r_toroid"] = r_toroid
    pn["throat.scale_a"] = scale_a
    pn["throat.scale_b"] = scale_b
    water["throat.r_toroid"] = r_toroid
    water["throat.scale_a"] = scale_a
    water["throat.scale_b"] = scale_b

    fallback_used = False
    fallback_reason = None
    active_model = requested_model

    if requested_model == "washburn":
        entry_pressure = -2.0 * sigma * np.cos(np.radians(theta_deg)) / np.maximum(
            throat_radius, NUMERICAL_TOLERANCES.positive_denominator
        )
        water["throat.entry_pressure"] = np.asarray(entry_pressure, dtype=float)
        pn["throat.entry_pressure"] = np.asarray(entry_pressure, dtype=float)
        active_model = "washburn"
    else:
        try:
            if requested_model == "purcell":
                model = op.models.physics.meniscus.purcell
                water.add_model(
                    propname="throat.entry_pressure",
                    model=model,
                    mode="max",
                    r_toroid="throat.r_toroid",
                    surface_tension="throat.surface_tension",
                    contact_angle="throat.contact_angle",
                    throat_diameter="throat.diameter",
                    touch_length="throat.touch_length",
                )
            elif requested_model == "sinusoidal_toroidal":
                model = op.models.physics.meniscus.general_toroidal
                water.add_model(
                    propname="throat.entry_pressure",
                    model=model,
                    profile_equation="sinusoidal",
                    mode="max",
                    throat_scale_a="throat.scale_a",
                    throat_scale_b="throat.scale_b",
                    surface_tension="throat.surface_tension",
                    contact_angle="throat.contact_angle",
                    throat_diameter="throat.diameter",
                    touch_length="throat.touch_length",
                )
            else:
                raise ValueError(f"Unsupported capillary model: {requested_model!r}")
            water.regenerate_models()
            pn["throat.entry_pressure"] = np.asarray(water["throat.entry_pressure"], dtype=float)
            active_model = requested_model
        except Exception as exc:  # pragma: no cover - guarded fallback path
            fallback_used = True
            fallback_reason = f"{requested_model} fallback to washburn: {exc}"
            entry_pressure = -2.0 * sigma * np.cos(np.radians(theta_deg)) / np.maximum(
                throat_radius, NUMERICAL_TOLERANCES.positive_denominator
            )
            water["throat.entry_pressure"] = np.asarray(entry_pressure, dtype=float)
            pn["throat.entry_pressure"] = np.asarray(entry_pressure, dtype=float)
            active_model = "washburn"

    return {
        "capillary_pressure_model": requested_model,
        "capillary_pressure_model_active": active_model,
        "capillary_pressure_model_fallback_used": bool(fallback_used),
        "capillary_pressure_model_fallback_reason": fallback_reason,
    }
