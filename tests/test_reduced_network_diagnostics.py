"""Network-exact visualization tests using stored reduced diagnostic states."""

from __future__ import annotations

from pathlib import Path
import inspect
import unittest
from unittest.mock import patch

import numpy as np

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.plotting import reduced_network_diagnostics as plotting


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


class TestReducedNetworkDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_main_case_stepwise(
            CONFIG,
            config_overrides={"output": {"directory": str(ROOT / "tmp" / "reduced_network_diagnostics_test")}},
            enable_case_plots=False,
        )

    def test_network_entities_fields_ranges_and_masks_are_exact(self):
        data = plotting.prepare_reduced_network_diagnostics(self.result)
        states = self.result["reduced_diagnostic_states"]
        network = self.result["network_bundle"]["network"]
        coords, conns = np.asarray(network["pore.coords"]), np.asarray(network["throat.conns"])
        self.assertEqual(data["metadata"]["pore_count"], network.Np)
        self.assertEqual(data["metadata"]["throat_count"], network.Nt)
        np.testing.assert_array_equal(data["coords_m"], coords)
        np.testing.assert_array_equal(data["throat_conns"], conns)
        np.testing.assert_array_equal(data["coords_m"][data["throat_conns"]], coords[conns])
        rh = states["latent_corrected"]["relative_humidity"]
        corrected = states["latent_corrected"]["temperature_k"]
        predictor = states["saturated_predictor"]["temperature_k"]
        np.testing.assert_allclose(data["corrected_relative_humidity"], rh)
        np.testing.assert_allclose(data["corrected_temperature_k"], corrected)
        np.testing.assert_allclose(data["delta_temperature_k"], corrected - predictor)
        self.assertEqual(data["metadata"]["relative_humidity_range"], (float(np.min(rh)), float(np.max(rh))))
        self.assertEqual(data["metadata"]["corrected_temperature_range_k"], (float(np.min(corrected)), float(np.max(corrected))))
        self.assertAlmostEqual(plotting._delta_normalization(data["delta_temperature_k"]).vcenter, 0.0)
        np.testing.assert_array_equal(data["nucleation_site_mask"], states["latent_corrected"]["eq16_nucleation_site_mask"])
        np.testing.assert_array_equal(data["interface_mask"], states["latent_corrected"]["eq17_interface_mask"])
        rate = states["latent_corrected"]["eq17_liquid_phase_change_rate_mol_per_s"]
        np.testing.assert_array_equal(data["condensation_interface_mask"], data["interface_mask"] & (rate > 0.0))
        np.testing.assert_array_equal(data["evaporation_interface_mask"], data["interface_mask"] & (rate < 0.0))

    def test_renderer_is_post_processing_only_and_writes_pngs(self):
        states = self.result["reduced_diagnostic_states"]
        coords_before = np.asarray(self.result["network_bundle"]["network"]["pore.coords"]).copy()
        temperature_before = states["latent_corrected"]["temperature_k"].copy()
        output = ROOT / "tmp" / "reduced_network_diagnostic_figures"
        with patch("openpnm_project.pipeline.solve_heat_transfer") as heat, patch("openpnm_project.pipeline.solve_vapor_diffusion") as vapor:
            rendered = plotting.plot_reduced_network_diagnostics(self.result, output_dir=output)
        heat.assert_not_called(); vapor.assert_not_called()
        self.assertEqual(set(rendered["paths"]), {
            "condensation_interface_locations", "latent_heat_temperature_effect", "corrected_temperature_distribution",
        })
        for path in rendered["paths"].values():
            self.assertEqual(path.suffix, ".png")
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)
        np.testing.assert_array_equal(self.result["network_bundle"]["network"]["pore.coords"], coords_before)
        np.testing.assert_array_equal(states["latent_corrected"]["temperature_k"], temperature_before)

    def test_no_grid_or_interpolation_helper_is_present(self):
        source = inspect.getsource(plotting)
        for prohibited in ("griddata(", "imshow(", "contour(", "gaussian_filter", "voronoi"):
            self.assertNotIn(prohibited, source.lower())
