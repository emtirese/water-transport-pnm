"""Central numerical safeguards and default convergence thresholds.

These values are numerical definitions, not material parameters.  Case-specific
criteria remain configurable in ``main_simulation_config.json``; this module is
the single source for their fallback values and for non-physical safeguards
such as zero-denominator floors.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class NumericalTolerances:
    """Numerical thresholds used by the active OpenPNM workflow."""

    # State ownership and finite-volume arithmetic
    liquid_volume_activity_m3: float = 1.0e-24
    positive_denominator: float = 1.0e-30
    concentration_floor_mol_per_m3: float = 1.0e-12
    saturation_occupancy: float = 1.0e-6
    length_normalization_m: float = 1.0e-12
    rate_relative_scale: float = 1.0e-12

    # Discrete capillary events and geometry consistency
    capillary_pressure_comparison_pa: float = 1.0e-12
    coordinate_direction_m: float = 1.0e-15
    geometry_area_relative: float = 1.0e-12
    geometry_area_absolute_m2: float = 1.0e-20

    # Solver/balance acceptance safeguards
    energy_balance_relative: float = 1.0e-8
    energy_balance_absolute_w: float = 1.0e-12
    absolute_solver_conductance: float = 1.0e-20
    solver_conductance_relative: float = 1.0e-12

    # Configurable convergence criteria: these are fallback values only.
    minimum_cluster_rate_mol_per_s: float = 1.0e-24
    temperature_absolute_k: float = 1.0e-3
    relative_humidity: float = 1.0e-4
    liquid_saturation: float = 1.0e-4
    phase_change_mass_balance_relative: float = 1.0e-8
    phase_change_mass_balance_mol_per_s: float = 1.0e-12
    phase_change_field_relative: float = 1.0e-4
    vapor_concentration_relative: float = 1.0e-4
    mass_balance_relative: float = 1.0e-6
    condensation_rate_activity_fraction: float = 1.0e-3
    transport_response_relative: float = 1.0e-4

    # Result and regression comparisons
    result_comparison_relative: float = 1.0e-9
    result_comparison_absolute: float = 1.0e-15
    regression_relative: float = 1.0e-10
    regression_absolute: float = 1.0e-18


NUMERICAL_TOLERANCES = NumericalTolerances()
