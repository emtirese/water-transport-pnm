"""Thermal-boundary selection coverage for the reduced model route."""

from __future__ import annotations

import copy
from pathlib import Path
import unittest

import numpy as np

from openpnm_project.config import load_main_config
from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.steps.heat_transfer import _thermal_settings


ROOT = Path(__file__).resolve().parents[1]
REDUCED_CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"
BASE_CONFIG = ROOT / "configs" / "main_simulation_config.json"


class TestReducedThermalBoundary(unittest.TestCase):
    def test_reduced_route_ignores_engineering_heat_transfer_inputs(self):
        config = load_main_config(REDUCED_CONFIG)
        bc = {"temperature_k": float(config["fluid"]["temperature_k"])}
        reference = _thermal_settings(config, bc)

        altered = copy.deepcopy(config)
        # Alter both accepted engineering spellings, including deliberately
        # invalid values.  A reduced Dirichlet-rib solve must not read them.
        altered["thermal"].update(
            {
                "channel_heat_transfer_coefficient": -1.0,
                "channel_heat_transfer_coefficient_w_per_m2_k": -2.0,
                "contact_resistance_m2K_per_W": 0.0,
                "rib_contact_resistance_m2_k_per_w": -3.0,
            }
        )
        settings = _thermal_settings(altered, bc)

        self.assertEqual(settings["boundary_model"], "paper_rib_dirichlet")
        self.assertEqual(settings["rib_plate_temperature_k"], altered["thermal"]["rib_temperature_K"])
        self.assertIsNone(settings["channel_heat_transfer_coefficient_w_per_m2_k"])
        self.assertIsNone(settings["rib_contact_resistance_m2_k_per_w"])
        self.assertFalse(settings["channel_convection_active"])
        self.assertFalse(settings["gdl_bpp_contact_resistance_active"])
        self.assertEqual(settings, reference)

    def test_reduced_temperature_solution_is_independent_of_engineering_inputs(self):
        common_overrides = {
            "output": {"directory": str(ROOT / "tmp" / "reduced_thermal_boundary_test")},
            "plotting": {"fast_diagnostics_only": True},
        }
        reference = run_main_case_stepwise(
            REDUCED_CONFIG, config_overrides=common_overrides, enable_case_plots=False
        )
        altered_overrides = copy.deepcopy(common_overrides)
        altered_overrides["thermal"] = {
            "channel_heat_transfer_coefficient": -1.0,
            "channel_heat_transfer_coefficient_w_per_m2_k": -2.0,
            "contact_resistance_m2K_per_W": 0.0,
            "rib_contact_resistance_m2_k_per_w": -3.0,
        }
        altered = run_main_case_stepwise(
            REDUCED_CONFIG, config_overrides=altered_overrides, enable_case_plots=False
        )

        np.testing.assert_allclose(
            reference["heat_bundle"]["pore_temperature_k"],
            altered["heat_bundle"]["pore_temperature_k"],
            rtol=1.0e-14,
            atol=1.0e-12,
        )
        self.assertFalse(altered["heat_bundle"]["channel_convection_active"])
        self.assertFalse(altered["heat_bundle"]["gdl_bpp_contact_resistance_active"])

    def test_engineering_mode_still_resolves_and_uses_both_parameters(self):
        config = load_main_config(BASE_CONFIG)
        # Exercise the independent engineering boundary helper without
        # selecting a retired production liquid route.
        config["liquid_model"]["active_mode"] = "thermal_diagnostic"
        config["thermal"].update(
            {
                "boundary_model": "robin_channel_contact_rib",
                "channel_heat_transfer_coefficient": 123.0,
                "contact_resistance_m2K_per_W": 2.5e-4,
            }
        )
        settings = _thermal_settings(config, {"temperature_k": float(config["fluid"]["temperature_k"])})

        self.assertEqual(settings["boundary_model"], "robin_channel_contact_rib")
        self.assertEqual(settings["channel_heat_transfer_coefficient_w_per_m2_k"], 123.0)
        self.assertEqual(settings["rib_contact_resistance_m2_k_per_w"], 2.5e-4)
        self.assertTrue(settings["channel_convection_active"])
        self.assertTrue(settings["gdl_bpp_contact_resistance_active"])
