"""Diagnostics-only snapshots of the existing reduced predictor/corrector run."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from openpnm_project.pipeline import run_main_case_stepwise


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


class TestReducedStateSnapshots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = run_main_case_stepwise(
            CONFIG,
            config_overrides={"output": {"directory": str(ROOT / "tmp" / "reduced_state_snapshots_test")}, "plotting": {"fast_diagnostics_only": True}},
            enable_case_plots=False,
        )
        cls.states = cls.bundle["reduced_diagnostic_states"]

    def test_all_states_and_metadata_are_present(self):
        for name in ("dry_predictor", "saturated_predictor", "latent_corrected"):
            self.assertIn(name, self.states)
            self.assertEqual(self.states[name]["state_name"], name)
        self.assertTrue(self.states["dry_predictor"]["is_predictor_temperature"])
        self.assertFalse(self.states["dry_predictor"]["saturated_interface_active"])
        self.assertFalse(self.states["dry_predictor"]["eq17_rate_available"])
        self.assertTrue(self.states["saturated_predictor"]["eq17_rate_available"])
        self.assertTrue(self.states["latent_corrected"]["latent_heat_applied"])

    def test_predictor_temperature_is_identical_before_and_after_interface_enforcement(self):
        np.testing.assert_array_equal(
            self.states["dry_predictor"]["temperature_k"], self.states["saturated_predictor"]["temperature_k"]
        )
        self.assertNotIn("eq17_liquid_phase_change_rate_mol_per_s", self.states["dry_predictor"])

    def test_snapshots_are_copies_and_match_authoritative_outputs(self):
        saturated = self.states["saturated_predictor"]
        corrected = self.states["latent_corrected"]
        heat = self.bundle["heat_bundle"]
        vapor = self.bundle["vapor_bundle"]
        nucleation = self.bundle["reduced_nucleation_bundle"]
        self.assertFalse(np.shares_memory(corrected["temperature_k"], heat["pore_temperature_k"]))
        self.assertFalse(np.shares_memory(corrected["eq17_liquid_phase_change_rate_mol_per_s"], vapor["pore.liquid_phase_change_rate_mol_per_s"]))
        np.testing.assert_array_equal(corrected["temperature_k"], heat["pore_temperature_k"])
        np.testing.assert_array_equal(corrected["eq17_liquid_phase_change_rate_mol_per_s"], vapor["pore.liquid_phase_change_rate_mol_per_s"])
        np.testing.assert_array_equal(saturated["eq16_nucleation_site_mask"], nucleation["pore.nucleation_site"])
        np.testing.assert_array_equal(saturated["eq16_nucleation_candidate_mask"], nucleation["pore.nucleation_candidate"])

    def test_derived_differences_and_solver_sequence_are_diagnostic_only(self):
        dry, saturated, corrected = (self.states[name] for name in ("dry_predictor", "saturated_predictor", "latent_corrected"))
        delta = self.states["derived_differences"]
        np.testing.assert_allclose(delta["delta_temperature_latent_k"], corrected["temperature_k"] - saturated["temperature_k"])
        np.testing.assert_allclose(delta["delta_rh_due_to_latent"], corrected["relative_humidity"] - saturated["relative_humidity"])
        np.testing.assert_allclose(delta["delta_eq17_rate_due_to_latent"], corrected["eq17_liquid_phase_change_rate_mol_per_s"] - saturated["eq17_liquid_phase_change_rate_mol_per_s"])
        np.testing.assert_allclose(delta["delta_rh_due_to_interface"], saturated["relative_humidity"] - dry["relative_humidity"])
        self.assertEqual(self.states["solver_call_count"], {"heat": 2, "vapor": 3})
        self.assertEqual(self.bundle["summary"]["reduced_diagnostic_states"]["solver_call_count"], {"heat": 2, "vapor": 3})
