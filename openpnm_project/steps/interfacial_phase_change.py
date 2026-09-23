from __future__ import annotations

"""One explicit, mass-conservative gas--liquid interfacial phase-change update."""

from typing import Any

import numpy as np

from ..constants import WATER_MOLAR_MASS_KG_PER_MOL
from ..numerical_tolerances import NUMERICAL_TOLERANCES


def _settings(config: dict[str, Any]) -> dict[str, float | bool]:
    raw = dict(config.get("interfacial_phase_change", {}))
    values: dict[str, float | bool] = {
        "enabled": bool(raw.get("enabled", True)),
        "pseudo_time_s": float(raw.get("pseudo_time_s", 1.0)),
        "water_density_kg_per_m3": float(raw.get("water_density_kg_per_m3", 997.0)),
        "latent_heat_vaporization_j_per_mol": float(raw.get("latent_heat_vaporization_j_per_mol", 40_650.0)),
    }
    if values["pseudo_time_s"] <= 0.0 or values["water_density_kg_per_m3"] <= 0.0:
        raise ValueError("interfacial_phase_change pseudo time and water density must be positive")
    if values["latent_heat_vaporization_j_per_mol"] <= 0.0:
        raise ValueError("interfacial_phase_change latent heat must be positive")
    return values


def _map_interface_rates_to_gas_vapor_source(
    *,
    n_pores: int,
    interface_mask: np.ndarray,
    gas_pore_for_throat: np.ndarray,
    interface_rate_mol_per_s: np.ndarray,
) -> dict[str, Any]:
    """Map interface rates to gas pores with the vapor-solver sign convention.

    Interfacial rates are positive for condensation into liquid.  The vapor
    species balance therefore receives their negative: condensation is a vapor
    sink and evaporation is a vapor source.  ``np.add.at`` preserves the
    contribution of every interface throat when several throats share one gas
    pore.
    """
    interface = np.asarray(interface_mask, dtype=bool)
    gas_pores = np.asarray(gas_pore_for_throat, dtype=int)
    interface_rates = np.asarray(interface_rate_mol_per_s, dtype=float)
    if gas_pores.shape != interface.shape or interface_rates.shape != interface.shape:
        raise ValueError("Interface mapping arrays must contain exactly one value per throat")

    active_throats = np.flatnonzero(interface)
    active_gas_pores = gas_pores[active_throats]
    if np.any(active_gas_pores < 0) or np.any(active_gas_pores >= n_pores):
        raise ValueError("Every gas-liquid interface throat must map to exactly one gas-side pore")

    throat_vapor_source = np.zeros_like(interface_rates, dtype=float)
    throat_vapor_source[active_throats] = -interface_rates[active_throats]
    pore_vapor_source = np.zeros(n_pores, dtype=float)
    np.add.at(pore_vapor_source, active_gas_pores, throat_vapor_source[active_throats])

    total_interface_rate = float(np.sum(interface_rates[active_throats]))
    total_pore_vapor_source = float(np.sum(pore_vapor_source))
    conservation_error = total_pore_vapor_source + total_interface_rate
    tolerance = max(
        NUMERICAL_TOLERANCES.phase_change_mass_balance_mol_per_s,
        NUMERICAL_TOLERANCES.phase_change_mass_balance_relative * abs(total_interface_rate),
    )
    return {
        "throat_vapor_phase_change_source_mol_per_s": throat_vapor_source,
        "pore_vapor_phase_change_source_mol_per_s": pore_vapor_source,
        "total_vapor_phase_change_source_rate_mol_per_s": total_pore_vapor_source,
        "vapor_phase_change_mapping_error_mol_per_s": float(conservation_error),
        "vapor_phase_change_mapping_tolerance_mol_per_s": float(tolerance),
        "vapor_phase_change_mapping_within_tolerance": bool(abs(conservation_error) <= tolerance),
    }


def apply_interfacial_phase_change(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    relative_humidity_bundle: dict[str, Any],
    phase_state: dict[str, Any],
) -> dict[str, Any]:
    """Apply Eq. (17) on existing gas--liquid interface throats only.

    For each interface throat, its OpenPNM gas diffusive conductance is used as
    ``g_Gamma`` and the flux is ``n_dot = g_Gamma (c_g - c_sat(T))``. Positive
    flux is added to the connected cluster inventory; B6 subsequently places
    that inventory on the capillary front. Evaporation is limited so the local
    inventory cannot become negative.
    """
    settings = _settings(config)
    network = case_bundle["network"]
    air = case_bundle["air"]
    n_pores = network.Np
    conns = np.asarray(network["throat.conns"], dtype=int)
    interface = np.asarray(phase_state["throat_gas_liquid_interface_mask"], dtype=bool)
    liquid = np.asarray(phase_state["pore_liquid_mask"], dtype=bool)
    c_gas = np.asarray(relative_humidity_bundle.get("pore_water_vapor_concentration_mol_per_m3"), dtype=float)
    c_sat = np.asarray(relative_humidity_bundle["pore_water_vapor_saturation_concentration_mol_per_m3"], dtype=float)
    liquid_volume_old = np.asarray(phase_state["pore_liquid_volume_m3"], dtype=float)
    pore_volume = np.asarray(network["pore.volume"], dtype=float)
    if c_gas.shape != (n_pores,) or c_sat.shape != (n_pores,):
        raise ValueError("Interfacial phase change requires one vapor and saturation concentration per pore")

    rate_at_gas_pore = np.zeros(n_pores, dtype=float)
    rate_into_liquid_pore = np.zeros(n_pores, dtype=float)
    rate_per_throat = np.zeros(network.Nt, dtype=float)
    liquid_pore_for_throat = np.full(network.Nt, -1, dtype=int)
    gas_pore_for_throat = np.full(network.Nt, -1, dtype=int)
    for throat in np.flatnonzero(interface):
        p0, p1 = conns[throat]
        if liquid[p0] == liquid[p1]:
            raise ValueError("Each gas-liquid interface throat must connect one gas pore and one liquid pore")
        gas_pore, liquid_pore = (p0, p1) if liquid[p1] else (p1, p0)
        liquid_pore_for_throat[throat] = liquid_pore
        gas_pore_for_throat[throat] = gas_pore
    if bool(settings["enabled"]):
        conductance_key = (
            "throat.h2o_vapor_diffusive_conductance"
            if "throat.h2o_vapor_diffusive_conductance" in air.keys()
            else "throat.diffusive_conductance"
        )
        conductance = np.asarray(air[conductance_key], dtype=float)
        dt = float(settings["pseudo_time_s"])
        molar_volume = WATER_MOLAR_MASS_KG_PER_MOL / float(settings["water_density_kg_per_m3"])
        raw_rate_per_throat = np.zeros(network.Nt, dtype=float)
        for throat in np.flatnonzero(interface):
            gas_pore = gas_pore_for_throat[throat]
            raw_rate = max(float(conductance[throat]), 0.0) * (c_gas[gas_pore] - c_sat[gas_pore])
            raw_rate_per_throat[throat] = raw_rate

        # Evaporation limits must be applied to the *sum* of all interface
        # flows out of one current liquid pore. Condensation is deliberately
        # not limited by that pore's capacity; it is cluster inventory for B6.
        for liquid_pore in np.unique(liquid_pore_for_throat[liquid_pore_for_throat >= 0]):
            throats = np.flatnonzero(liquid_pore_for_throat == liquid_pore)
            positive = throats[raw_rate_per_throat[throats] > 0.0]
            negative = throats[raw_rate_per_throat[throats] < 0.0]
            # Condensation belongs to the connected liquid *cluster*, not to a
            # single pore capacity. B6 will place its accumulated inventory on
            # the capillary invasion front. Do not discard excess condensation
            # merely because the currently interfacial pore becomes full.
            if negative.size:
                available = liquid_volume_old[liquid_pore] / (molar_volume * dt)
                total_evaporation = float(-np.sum(raw_rate_per_throat[negative]))
                if total_evaporation > available:
                    raw_rate_per_throat[negative] *= available / total_evaporation

        rate_per_throat = raw_rate_per_throat
        for throat in np.flatnonzero(interface):
            rate = rate_per_throat[throat]
            rate_at_gas_pore[gas_pore_for_throat[throat]] += rate
            rate_into_liquid_pore[liquid_pore_for_throat[throat]] += rate

    vapor_mapping = _map_interface_rates_to_gas_vapor_source(
        n_pores=n_pores,
        interface_mask=interface,
        gas_pore_for_throat=gas_pore_for_throat,
        interface_rate_mol_per_s=rate_per_throat,
    )

    cluster_inventory_volume_new = liquid_volume_old + rate_into_liquid_pore * float(settings["pseudo_time_s"]) * (
        WATER_MOLAR_MASS_KG_PER_MOL / float(settings["water_density_kg_per_m3"])
    )
    cluster_inventory_volume_new = np.clip(cluster_inventory_volume_new, 0.0, None)
    latent_heat_rate = rate_into_liquid_pore * float(settings["latent_heat_vaporization_j_per_mol"])
    total_rate = float(np.sum(rate_per_throat))
    return {
        "enabled": bool(settings["enabled"]),
        "settings": settings,
        "phase_change_equation": "n_dot_pc = g_Gamma * (c_H2O - c_sat(T)); positive n_dot_pc is condensation",
        "pore_interfacial_phase_change_rate_mol_per_s": rate_at_gas_pore,
        "pore_liquid_inventory_rate_mol_per_s": rate_into_liquid_pore,
        "throat_interfacial_phase_change_rate_mol_per_s": rate_per_throat,
        "throat_gas_pore_index": gas_pore_for_throat,
        **vapor_mapping,
        "pore_latent_heat_rate_w": latent_heat_rate,
        "pore_cluster_inventory_volume_m3_after_explicit_step": cluster_inventory_volume_new,
        "total_interfacial_phase_change_rate_mol_per_s": total_rate,
        "total_condensation_rate_mol_per_s": float(np.sum(np.clip(rate_per_throat, 0.0, None))),
        "total_evaporation_rate_mol_per_s": float(-np.sum(np.clip(rate_per_throat, None, 0.0))),
        "total_latent_heat_rate_w": float(np.sum(latent_heat_rate)),
        "phase_change_mass_balance_error_mol_per_s": float(total_rate - np.sum(rate_into_liquid_pore)),
        "active_interface_throat_count": int(np.count_nonzero(np.abs(rate_per_throat) > 0.0)),
        "description": (
            "Single explicit Step-5 update on existing gas-liquid interfaces only. "
            "It is mass-conservative between vapor and liquid inventory; positive condensation is mapped as a "
            "negative gas-side vapor source. Global pseudo-time iteration is Step 7."
        ),
    }
