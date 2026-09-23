"""Plot-only profile reporting tests for stored reduced diagnostic snapshots."""

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.plotting.reduced_diagnostic_profiles import (
    plot_reduced_diagnostic_profiles,
    prepare_reduced_diagnostic_profiles,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


class TestReducedDiagnosticProfiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_main_case_stepwise(
            CONFIG,
            config_overrides={"output": {"directory": str(ROOT / "tmp" / "reduced_diagnostic_profiles_test")}, "plotting": {"fast_diagnostics_only": True}},
            enable_case_plots=False,
        )

    def test_profile_fields_are_derived_from_stored_states_and_depth_is_ordered(self):
        profiles = prepare_reduced_diagnostic_profiles(self.result)
        states = self.result["reduced_diagnostic_states"]
        zeta = profiles["layers"]["normalized_depth_zeta"]
        self.assertEqual(profiles["metadata"]["through_plane_axis"], "z")
        self.assertTrue(np.all(np.diff(zeta) > 0.0))
        self.assertAlmostEqual(zeta[0], 0.0)
        self.assertAlmostEqual(zeta[-1], 1.0)
        self.assertEqual(profiles["metadata"]["eq17_aggregation"], "sum of additive local liquid phase-change rates per through-plane layer")
        self.assertFalse(profiles["metadata"]["regional_profiles_implemented"])
        coords = np.asarray(self.result["network_bundle"]["network"]["pore.coords"], dtype=float)
        layers = np.unique(coords[:, 2])
        expected_dry = np.asarray([np.mean(states["dry_predictor"]["relative_humidity"][coords[:, 2] == z]) for z in layers])
        np.testing.assert_allclose(profiles["relative_humidity"]["dry_predictor"]["mean"], expected_dry)
        np.testing.assert_allclose(
            profiles["differences"]["delta_temperature_latent_k"]["mean"],
            [np.mean(states["derived_differences"]["delta_temperature_latent_k"][coords[:, 2] == z]) for z in layers],
        )
        for family in ("relative_humidity", "temperature", "differences"):
            for statistics in profiles[family].values():
                for name in ("mean", "std", "min", "max"):
                    self.assertTrue(np.all(np.isfinite(statistics[name])))

    def test_eq17_and_difference_profiles_use_authoritative_snapshot_fields(self):
        profiles = prepare_reduced_diagnostic_profiles(self.result)
        states = self.result["reduced_diagnostic_states"]
        coords = np.asarray(self.result["network_bundle"]["network"]["pore.coords"], dtype=float)
        layers = np.unique(coords[:, 2])
        predictor = states["saturated_predictor"]
        corrected = states["latent_corrected"]
        expected_predictor = np.asarray([
            np.sum(predictor["eq17_liquid_phase_change_rate_mol_per_s"][(coords[:, 2] == z) & predictor["eq17_interface_mask"]])
            for z in layers
        ])
        expected_corrected = np.asarray([
            np.sum(corrected["eq17_liquid_phase_change_rate_mol_per_s"][(coords[:, 2] == z) & corrected["eq17_interface_mask"]])
            for z in layers
        ])
        np.testing.assert_allclose(profiles["eq17"]["predictor"]["sum_rate_mol_per_s"], expected_predictor)
        np.testing.assert_allclose(profiles["eq17"]["latent_corrected"]["sum_rate_mol_per_s"], expected_corrected)
        np.testing.assert_allclose(
            profiles["differences"]["delta_rh_latent"]["mean"],
            [np.mean(states["derived_differences"]["delta_rh_due_to_latent"][coords[:, 2] == z]) for z in layers],
        )
        np.testing.assert_allclose(
            profiles["differences"]["delta_rh_interface"]["mean"],
            [np.mean(states["derived_differences"]["delta_rh_due_to_interface"][coords[:, 2] == z]) for z in layers],
        )

    def test_plotting_does_not_call_solver_or_mutate_result_and_writes_outputs(self):
        states = self.result["reduced_diagnostic_states"]
        coords_before = np.asarray(self.result["network_bundle"]["network"]["pore.coords"], dtype=float).copy()
        rh_before = states["dry_predictor"]["relative_humidity"].copy()
        with patch("openpnm_project.pipeline.solve_heat_transfer") as heat, patch("openpnm_project.pipeline.solve_vapor_diffusion") as vapor:
            output = ROOT / "tmp" / "reduced_diagnostic_profile_figures"
            generated = plot_reduced_diagnostic_profiles(self.result, output_dir=output)
            heat.assert_not_called(); vapor.assert_not_called()
        for group in generated["paths"].values():
            self.assertTrue(group["png"].is_file())
            self.assertTrue(group["pdf"].is_file())
            self.assertGreater(group["png"].stat().st_size, 0)
        np.testing.assert_array_equal(self.result["network_bundle"]["network"]["pore.coords"], coords_before)
        np.testing.assert_array_equal(states["dry_predictor"]["relative_humidity"], rh_before)
