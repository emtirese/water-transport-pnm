"""One-pass Eq.-17 latent-heat coupling coverage for the reduced route."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.steps.reduced_latent_heat import reduced_latent_heat_source


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"
_DELTA_H = 40_620.0


class TestReducedLatentHeat(unittest.TestCase):
    def test_signed_local_source_and_total_are_exact(self):
        result = reduced_latent_heat_source(
            {"interfacial_phase_change": {"latent_heat_vaporization_j_per_mol": _DELTA_H}},
            np.asarray([2.0e-9, -1.0e-9, 0.0]), n_pores=3,
        )
        np.testing.assert_allclose(result["pore.latent_heat_source_w"], [2.0e-9 * _DELTA_H, -1.0e-9 * _DELTA_H, 0.0])
        self.assertGreater(result["pore.latent_heat_source_w"][0], 0.0)  # condensation releases heat
        self.assertLess(result["pore.latent_heat_source_w"][1], 0.0)  # evaporation absorbs heat
        self.assertEqual(result["pore.latent_heat_source_w"][2], 0.0)
        self.assertAlmostEqual(result["total_latent_heat_source_w"], np.sum([2.0e-9, -1.0e-9, 0.0]) * _DELTA_H)
        self.assertAlmostEqual(result["total_condensation_rate_mol_per_s"], 2.0e-9)
        self.assertAlmostEqual(result["total_evaporation_rate_mol_per_s"], 1.0e-9)

    def test_reduced_pipeline_applies_one_latent_corrector_without_advanced_loop(self):
        bundle = run_main_case_stepwise(
            CONFIG,
            config_overrides={
                "output": {"directory": str(ROOT / "tmp" / "reduced_latent_heat_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        latent, heat, vapor = bundle["reduced_latent_heat_bundle"], bundle["heat_bundle"], bundle["vapor_bundle"]
        source = np.asarray(latent["pore.latent_heat_source_w"], dtype=float)
        self.assertEqual(latent["coupling"], "single_predictor_corrector")
        self.assertTrue(latent["corrected_temperature_re_solve_performed"])
        np.testing.assert_allclose(
            source.sum(),
            latent["total_liquid_phase_change_rate_mol_per_s"] * latent["delta_h_vap_j_per_mol"],
            rtol=1.0e-12, atol=1.0e-18,
        )
        self.assertAlmostEqual(
            heat["total_heat_input_w"], heat["applied_heat_rate_w"] + heat["latent_heat_rate_w"], delta=1.0e-15
        )
        self.assertAlmostEqual(heat["latent_heat_rate_w"], latent["total_latent_heat_source_w"], delta=1.0e-15)
        np.testing.assert_allclose(
            bundle["case_bundle"]["latest_fourier_temperature_field_k"], heat["pore_temperature_k"], rtol=0.0, atol=0.0
        )
        self.assertEqual(vapor["transport_property_metadata"]["saturation_pressure_temperature_source"], "local Fourier pore.temperature")
        self.assertAlmostEqual(
            latent["corrected_total_liquid_phase_change_rate_mol_per_s"],
            vapor["total_liquid_phase_change_rate_mol_per_s"],
            delta=1.0e-18,
        )
        self.assertFalse(bundle["pseudotime_bundle"]["enabled"])
        self.assertFalse(heat["channel_convection_active"])
        self.assertFalse(heat["gdl_bpp_contact_resistance_active"])
        self.assertLess(abs(heat["energy_balance_residual_w"]), heat["energy_balance_tolerance_w"])

    def test_active_interface_mapping_is_local_and_preserves_the_eq17_sign(self):
        bundle = run_main_case_stepwise(
            CONFIG,
            config_overrides={
                "output": {"directory": str(ROOT / "tmp" / "reduced_latent_heat_mapping_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        latent = bundle["reduced_latent_heat_bundle"]
        predictor = bundle["reduced_diagnostic_states"]["saturated_predictor"]
        heat = bundle["heat_bundle"]
        mask = np.asarray(predictor["eq17_interface_mask"], dtype=bool)
        rate = np.asarray(predictor["eq17_liquid_phase_change_rate_mol_per_s"], dtype=float)
        source = np.asarray(predictor["latent_heat_source_w"], dtype=float)
        np.testing.assert_allclose(source[mask], rate[mask] * latent["delta_h_vap_j_per_mol"], rtol=1e-12, atol=1e-18)
        self.assertEqual(latent["latent_heat_mapping"]["local_sign_mismatch_count"], 0)
        self.assertEqual(latent["latent_heat_mapping"]["non_interface_nonzero_rate_count"], 0)
        self.assertAlmostEqual(
            latent["latent_heat_mapping"]["global_balance_residual_w"], 0.0, delta=1e-18
        )
        thermal_mapping = heat["latent_heat_source_mapping"]
        self.assertAlmostEqual(thermal_mapping["mapping_residual_w"], 0.0, delta=1e-18)
        self.assertEqual(thermal_mapping["input_nonzero_source_pore_count"], int(np.count_nonzero(source != 0.0)))
        self.assertLessEqual(
            thermal_mapping["thermal_nonzero_source_pore_count"],
            thermal_mapping["input_nonzero_source_pore_count"],
        )
        self.assertLessEqual(
            thermal_mapping["input_nonzero_source_pore_count"] - thermal_mapping["thermal_nonzero_source_pore_count"],
            thermal_mapping["dirichlet_rib_relocation_count"],
        )
        delta_t = bundle["reduced_diagnostic_states"]["derived_differences"]["delta_temperature_latent_k"]
        np.testing.assert_allclose(
            delta_t,
            bundle["reduced_diagnostic_states"]["latent_corrected"]["temperature_k"]
            - predictor["temperature_k"],
        )
