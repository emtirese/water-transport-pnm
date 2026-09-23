"""Verification-only coverage for the reduced Step-7c Eq.-(2)--(3) benchmark."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from openpnm_project.config import load_main_config
from openpnm_project.pipeline import run_step7c_conductance_benchmark
from openpnm_project.steps.vapor_diffusion import (
    paper_eq2_segment_conductance,
    paper_eq3_conduit_conductance,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


class TestStep7cPaperConductanceBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_step7c_conductance_benchmark(
            CONFIG, output_dir=ROOT / "tmp" / "step7c_test_benchmark", save_plots=True
        )

    def test_eq2_analytical_segment_conductance(self):
        cD, radius, length = 2.5, 3.0, 4.0
        self.assertAlmostEqual(paper_eq2_segment_conductance(cD, radius, length), cD * (2.0 * radius) ** 2 / length)

    def test_eq3_analytical_series_resistance(self):
        actual = paper_eq3_conduit_conductance(np.asarray([2.0]), np.asarray([3.0]), np.asarray([6.0]))[0]
        self.assertAlmostEqual(actual, 1.0 / (1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 6.0))

    def test_positive_finite_conductances_and_local_transport_dependence(self):
        g = paper_eq2_segment_conductance(np.asarray([1.0, 2.0]), np.asarray([1.0, 1.0]), np.asarray([1.0, 1.0]))
        self.assertTrue(np.all(np.isfinite(g)))
        self.assertTrue(np.all(g > 0.0))
        self.assertGreater(g[1], g[0])
        ratio = self.result["summary"]["conductance_ratio_paper_over_openpnm"]
        self.assertGreater(ratio["min"], 0.0)

    def test_paper_eq2_eq3_is_reference_and_benchmark_uses_same_openpnm_solver(self):
        config = load_main_config(CONFIG)
        self.assertEqual(config["reduced_vapor_transport"]["conductance_model"], "paper_eq2_eq3")
        self.assertEqual(self.result["summary"]["reference_conductance_model"], "paper_eq2_eq3")
        self.assertEqual(self.result["summary"]["comparison_conductance_model"], "openpnm_size_factors")
        self.assertEqual(self.result["summary"]["shared_solver"], "openpnm.algorithms.FickianDiffusion")
        self.assertEqual(
            self.result["openpnm_bundle"]["vapor_bundle"]["transport_property_metadata"]["conductance_model"],
            "openpnm_size_factors",
        )
        self.assertEqual(
            self.result["paper_bundle"]["vapor_bundle"]["transport_property_metadata"]["conductance_model"],
            "paper_eq2_eq3",
        )

    def test_eq16_eq17_and_vapor_balance_follow_selected_conductance(self):
        summary = self.result["summary"]
        self.assertGreater(summary["eq16_rate_difference_paper_minus_openpnm"]["max_abs"], 0.0)
        net = summary["eq17_phase_change_rates_mol_per_s"]["total_liquid_phase_change_rate_mol_per_s"]
        self.assertNotEqual(net["openpnm_size_factors"], net["paper_eq2_eq3"])
        residuals = summary["vapor_mass_balance_residual_mol_per_s"]
        self.assertLess(abs(residuals["openpnm_size_factors"]), 1.0e-18)
        self.assertLess(abs(residuals["paper_eq2_eq3"]), 1.0e-18)
        self.assertTrue(Path(self.result["summary_path"]).is_file())
