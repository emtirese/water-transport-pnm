"""Independent water conservation ledger for transient liquid accounting."""
from __future__ import annotations

from typing import Any
from ..constants import WATER_MOLAR_MASS_KG_PER_MOL
from ..numerical_tolerances import NUMERICAL_TOLERANCES


def _water_balance_diagnostics(
    *,
    vapor: dict[str, Any],
    phase_change: dict[str, Any],
    storage_before_m3: float,
    storage_after_m3: float,
    dt_s: float,
    density_kg_per_m3: float,
    liquid_outlet: dict[str, Any] | None,
    vapor_storage_before_mol: float | None = None,
    vapor_storage_after_mol: float | None = None,
    absolute_tolerance_mol_per_s: float = NUMERICAL_TOLERANCES.phase_change_mass_balance_mol_per_s,
    relative_tolerance: float = NUMERICAL_TOLERANCES.mass_balance_relative,
) -> dict[str, Any]:
    """Report the global pseudo-time-step water conservation residual.

    Positive storage denotes accumulation. Condensation and evaporation are
    internal vapor--liquid transfers, so they cancel from the global residual.
    The present Fickian solve is steady state; therefore vapor storage is zero
    unless a future transient vapor model supplies both inventories.
    """
    generation = float(vapor.get("generated_water_rate_mol_per_s") or 0.0)
    vapor_outlet = float(vapor.get("vapor_outlet_rate_mol_per_s") or 0.0)
    condensation = float(phase_change.get("total_condensation_rate_mol_per_s") or 0.0)
    evaporation = float(phase_change.get("total_evaporation_rate_mol_per_s") or 0.0)
    removed_volume = float((liquid_outlet or {}).get("removed_volume_m3", 0.0))
    molar_volume = WATER_MOLAR_MASS_KG_PER_MOL / density_kg_per_m3
    storage_change = float(storage_after_m3 - storage_before_m3)
    if dt_s > 0.0:
        storage_rate = storage_change / dt_s / molar_volume
        liquid_outlet_rate = removed_volume / dt_s / molar_volume
    else:
        storage_rate = 0.0
        liquid_outlet_rate = 0.0
    vapor_storage_applicable = vapor_storage_before_mol is not None and vapor_storage_after_mol is not None
    vapor_storage_change = (
        float(vapor_storage_after_mol) - float(vapor_storage_before_mol)
        if vapor_storage_applicable
        else 0.0
    )
    vapor_storage_rate = vapor_storage_change / dt_s if vapor_storage_applicable and dt_s > 0.0 else 0.0
    vapor_residual = generation - vapor_outlet - condensation + evaporation
    liquid_residual = condensation - evaporation - storage_rate - liquid_outlet_rate
    total_residual = generation - vapor_outlet - liquid_outlet_rate - storage_rate - vapor_storage_rate
    normalization_rate = max(
        abs(generation),
        abs(vapor_outlet),
        abs(liquid_outlet_rate),
        abs(storage_rate),
        abs(vapor_storage_rate),
        NUMERICAL_TOLERANCES.positive_denominator,
    )
    normalized_residual = abs(total_residual) / normalization_rate
    conservation_tolerance = max(
        float(absolute_tolerance_mol_per_s), float(relative_tolerance) * normalization_rate
    )
    return {
        "water_generation_rate_mol_per_s": generation,
        "vapor_outlet_rate_mol_per_s": vapor_outlet,
        "condensation_rate_mol_per_s": condensation,
        "evaporation_rate_mol_per_s": evaporation,
        "liquid_storage_change_m3": storage_change,
        "liquid_storage_rate_mol_per_s": storage_rate,
        "liquid_outlet_volume_m3": removed_volume,
        "liquid_outlet_rate_mol_per_s": liquid_outlet_rate,
        "vapor_storage_applicable": vapor_storage_applicable,
        "vapor_storage_change_mol": vapor_storage_change,
        "vapor_storage_rate_mol_per_s": vapor_storage_rate,
        "vapor_phase_residual_mol_per_s": vapor_residual,
        "liquid_phase_residual_mol_per_s": liquid_residual,
        "total_water_residual_mol_per_s": total_residual,
        "global_water_conservation_residual_mol_per_s": total_residual,
        "global_water_conservation_residual_normalized": normalized_residual,
        "global_water_conservation_tolerance_mol_per_s": conservation_tolerance,
        "global_water_conservation_within_tolerance": bool(abs(total_residual) <= conservation_tolerance),
    }


