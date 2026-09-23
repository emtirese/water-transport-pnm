"""Tests for plot-only pore-level reduced diagnostic scatter plots."""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.plotting.reduced_parameter_diagnostics import (
    plot_reduced_parameter_diagnostics,
    prepare_reduced_parameter_diagnostics,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


class TestReducedParameterDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_main_case_stepwise(
            CONFIG,
            config_overrides={"output": {"directory": str(ROOT / "tmp" / "reduced_parameter_diagnostics_test")}},
            enable_case_plots=False,
        )

    def test_snapshot_fields_and_interface_masks_are_used(self):
        data = prepare_reduced_parameter_diagnostics(self.result)
        states = self.result["reduced_diagnostic_states"]
        dry, predictor, corrected, difference = (
            states["dry_predictor"], states["saturated_predictor"], states["latent_corrected"], states["derived_differences"]
        )
        mask_predictor = np.asarray(predictor["eq17_interface_mask"], dtype=bool)
        mask_common = mask_predictor & np.asarray(corrected["eq17_interface_mask"], dtype=bool)
        expected_x, expected_y = (dry["relative_humidity"] - 1.0)[mask_predictor], predictor["eq17_liquid_phase_change_rate_mol_per_s"][mask_predictor]
        finite = np.isfinite(expected_x) & np.isfinite(expected_y)
        np.testing.assert_allclose(data["supersaturation_vs_eq17_rate"][0], expected_x[finite])
        np.testing.assert_allclose(data["supersaturation_vs_eq17_rate"][1], expected_y[finite])
        expected_x, expected_y = predictor["eq17_liquid_phase_change_rate_mol_per_s"][mask_common], corrected["eq17_liquid_phase_change_rate_mol_per_s"][mask_common]
        finite = np.isfinite(expected_x) & np.isfinite(expected_y)
        np.testing.assert_allclose(data["eq17_predictor_vs_corrected_rate"][0], expected_x[finite])
        np.testing.assert_allclose(data["eq17_predictor_vs_corrected_rate"][1], expected_y[finite])
        np.testing.assert_allclose(data["latent_deltaT_vs_deltaRH"][0], difference["delta_temperature_latent_k"])
        np.testing.assert_allclose(data["latent_deltaT_vs_deltaRH"][1], difference["delta_rh_due_to_latent"])

    def test_plotting_calls_no_solver_writes_pngs_and_does_not_mutate(self):
        states = self.result["reduced_diagnostic_states"]
        coordinate_before = np.asarray(self.result["network_bundle"]["network"]["pore.coords"], dtype=float).copy()
        rh_before = states["dry_predictor"]["relative_humidity"].copy()
        output = ROOT / "tmp" / "reduced_parameter_diagnostic_figures"
        with patch("openpnm_project.pipeline.solve_heat_transfer") as heat, patch("openpnm_project.pipeline.solve_vapor_diffusion") as vapor:
            paths = plot_reduced_parameter_diagnostics(self.result, output_dir=output)
        heat.assert_not_called()
        vapor.assert_not_called()
        self.assertEqual(set(paths), {
            "supersaturation_vs_eq17_rate", "dry_rh_vs_saturated_rh", "latent_deltaT_vs_deltaRH",
            "eq17_predictor_vs_corrected_rate", "dry_rh_vs_interface_deltaRH",
        })
        for path in paths.values():
            self.assertEqual(path.suffix, ".png")
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)
        np.testing.assert_array_equal(self.result["network_bundle"]["network"]["pore.coords"], coordinate_before)
        np.testing.assert_array_equal(states["dry_predictor"]["relative_humidity"], rh_before)
