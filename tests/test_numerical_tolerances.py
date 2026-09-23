"""Guard the centralized numerical defaults used by the reference workflow."""

from __future__ import annotations

import unittest

from openpnm_project.numerical_tolerances import NUMERICAL_TOLERANCES


class TestNumericalTolerances(unittest.TestCase):
    def test_current_numerical_values_are_preserved(self):
        self.assertEqual(NUMERICAL_TOLERANCES.liquid_volume_activity_m3, 1.0e-24)
        self.assertEqual(NUMERICAL_TOLERANCES.positive_denominator, 1.0e-30)
        self.assertEqual(NUMERICAL_TOLERANCES.saturation_occupancy, 1.0e-6)
        self.assertEqual(NUMERICAL_TOLERANCES.minimum_cluster_rate_mol_per_s, 1.0e-24)
        self.assertEqual(NUMERICAL_TOLERANCES.temperature_absolute_k, 1.0e-3)
        self.assertEqual(NUMERICAL_TOLERANCES.relative_humidity, 1.0e-4)
        self.assertEqual(NUMERICAL_TOLERANCES.liquid_saturation, 1.0e-4)
        self.assertEqual(NUMERICAL_TOLERANCES.phase_change_mass_balance_relative, 1.0e-8)
        self.assertEqual(NUMERICAL_TOLERANCES.phase_change_mass_balance_mol_per_s, 1.0e-12)
