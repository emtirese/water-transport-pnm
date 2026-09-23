"""Controlled conservation checks for one pseudo-time water-balance row."""

from __future__ import annotations

import unittest

from openpnm_project.constants import WATER_MOLAR_MASS_KG_PER_MOL
from openpnm_project.steps.global_pseudotime import _water_balance_diagnostics


class TestGlobalWaterConservation(unittest.TestCase):
    _density = 997.0
    _dt = 2.0

    def _diagnostics(self, liquid_storage_rate: float):
        molar_volume = WATER_MOLAR_MASS_KG_PER_MOL / self._density
        return _water_balance_diagnostics(
            vapor={
                "generated_water_rate_mol_per_s": 10.0,
                "vapor_outlet_rate_mol_per_s": 3.0,
            },
            phase_change={"total_condensation_rate_mol_per_s": 0.0, "total_evaporation_rate_mol_per_s": 0.0},
            storage_before_m3=0.0,
            storage_after_m3=liquid_storage_rate * self._dt * molar_volume,
            dt_s=self._dt,
            density_kg_per_m3=self._density,
            liquid_outlet={"removed_volume_m3": 1.0 * self._dt * molar_volume},
            absolute_tolerance_mol_per_s=1.0e-12,
            relative_tolerance=1.0e-10,
        )

    def test_balanced_toy_step_passes_global_conservation(self):
        # 10 generation = 3 vapor outlet + 1 liquid outlet + 6 liquid storage.
        diagnostics = self._diagnostics(liquid_storage_rate=6.0)

        self.assertAlmostEqual(diagnostics["global_water_conservation_residual_mol_per_s"], 0.0)
        self.assertAlmostEqual(diagnostics["global_water_conservation_residual_normalized"], 0.0)
        self.assertTrue(diagnostics["global_water_conservation_within_tolerance"])
        self.assertFalse(diagnostics["vapor_storage_applicable"])
        self.assertEqual(diagnostics["vapor_storage_rate_mol_per_s"], 0.0)

    def test_imbalanced_toy_step_is_flagged_beyond_tolerance(self):
        # The missing 1 mol/s storage must not be hidden by the diagnostics.
        diagnostics = self._diagnostics(liquid_storage_rate=5.0)

        self.assertAlmostEqual(diagnostics["global_water_conservation_residual_mol_per_s"], 1.0)
        self.assertAlmostEqual(diagnostics["global_water_conservation_residual_normalized"], 0.1)
        self.assertFalse(diagnostics["global_water_conservation_within_tolerance"])

