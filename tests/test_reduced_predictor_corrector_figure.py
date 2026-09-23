"""Post-processing tests for the reduced Step-7d report figure."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.plotting.reduced_predictor_corrector import (
    generate_reduced_predictor_corrector_figure,
    prepare_reduced_predictor_corrector_data,
    project_reduced_fields_yz,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


class TestReducedPredictorCorrectorFigure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = run_main_case_stepwise(
            CONFIG,
            config_overrides={"output": {"directory": str(ROOT / "tmp" / "reduced_predictor_corrector_test")}, "plotting": {"fast_diagnostics_only": True}},
            enable_case_plots=False,
        )

    def test_preparation_uses_stored_predictor_and_corrected_fields(self):
        data = prepare_reduced_predictor_corrector_data(self.bundle)
        latent = self.bundle["reduced_latent_heat_bundle"]
        np.testing.assert_array_equal(data["T_predictor"], latent["pore.predictor_temperature_k"])
        np.testing.assert_array_equal(data["RH_predictor"], latent["pore.predictor_relative_humidity"])
        np.testing.assert_array_equal(data["n_dot_liq_predictor"], latent["predictor_phase_change_rate_mol_per_s"])
        np.testing.assert_allclose(data["delta_temperature"], data["T_corrected"] - data["T_predictor"])
        np.testing.assert_allclose(data["delta_liquid_rate"], data["n_dot_liq_corrected"] - data["n_dot_liq_predictor"])
        self.assertFalse(np.array_equal(data["T_predictor"], data["T_corrected"]))
        self.assertFalse(np.array_equal(data["n_dot_liq_predictor"], data["n_dot_liq_corrected"]))

    def test_markers_and_projection_are_existing_and_deterministic(self):
        data = prepare_reduced_predictor_corrector_data(self.bundle)
        nucleation = self.bundle["reduced_nucleation_bundle"]
        np.testing.assert_array_equal(data["nucleation_site"], nucleation["pore.nucleation_site"])
        projection = project_reduced_fields_yz(data)
        self.assertEqual(projection["T_predictor"].shape, (len(projection["z_mm"]), len(projection["y_mm"])))
        self.assertTrue(np.all(np.diff(projection["y_mm"]) > 0.0))
        self.assertTrue(np.all(np.diff(projection["z_mm"]) > 0.0))
        self.assertEqual(projection["x_reduction"], "mean for temperature/RH; logical OR for masks; sum for additive Eq. 17 rates")
        self.assertFalse(any("saturation" in key or "cluster" in key for key in data))

    def test_figure_generation_is_non_mutating_and_writes_png_and_pdf(self):
        latent = self.bundle["reduced_latent_heat_bundle"]
        predictor_before = np.asarray(latent["pore.predictor_temperature_k"], dtype=float).copy()
        corrected_before = np.asarray(self.bundle["heat_bundle"]["pore_temperature_k"], dtype=float).copy()
        output = ROOT / "tmp" / "reduced_predictor_corrector_figure"
        result = generate_reduced_predictor_corrector_figure(self.bundle, output_dir=output)
        self.assertTrue(result["png"].is_file())
        self.assertTrue(result["pdf"].is_file())
        self.assertGreater(result["png"].stat().st_size, 0)
        self.assertGreater(result["pdf"].stat().st_size, 0)
        np.testing.assert_array_equal(latent["pore.predictor_temperature_k"], predictor_before)
        np.testing.assert_array_equal(self.bundle["heat_bundle"]["pore_temperature_k"], corrected_before)
