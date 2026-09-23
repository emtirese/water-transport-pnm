"""Coverage for the reduced-versus-advanced model-routing boundary."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from openpnm_project.config import load_main_config, resolve_active_liquid_model
from openpnm_project.pipeline import run_main_case_stepwise


ROOT = Path(__file__).resolve().parents[1]
ADVANCED_CONFIG = ROOT / "configs" / "main_simulation_config.json"
REDUCED_CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


class TestModelRouting(unittest.TestCase):
    def test_both_routes_are_independently_selectable(self):
        advanced = json.loads(ADVANCED_CONFIG.read_text(encoding="utf-8"))
        reduced = load_main_config(REDUCED_CONFIG)

        self.assertEqual(resolve_active_liquid_model(advanced)["active_mode"], "advanced_persistent_legacy")
        self.assertEqual(resolve_active_liquid_model(reduced)["active_mode"], "reduced_aghighi_2017")

    def test_reduced_route_disables_advanced_features_and_dispatches_to_placeholder(self):
        config = load_main_config(REDUCED_CONFIG)
        self.assertFalse(config["model_choices"]["oxygen_diffusion"]["enabled"])
        self.assertFalse(config["model_choices"]["electrochemistry"]["enabled"])
        self.assertFalse(config["oxygen_diagnostic"]["enabled"])
        self.assertFalse(config["phase_state"]["enabled"])
        self.assertFalse(config["interfacial_phase_change"]["enabled"])
        self.assertFalse(config["reversible_clusters"]["enabled"])
        self.assertFalse(config["global_pseudotime"]["enabled"])
        self.assertEqual(config["thermal"]["boundary_model"], "paper_rib_dirichlet")

        bundle = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "output": {"directory": str(ROOT / "tmp" / "reduced_route_test_output")},
                "plotting": {
                    "fast_diagnostics_only": True,
                    "save_core_single_case_plots": False,
                    "save_debug_geometry_plots": False,
                    "save_paper_analog_plots": False,
                    "save_interface_proxy_plots": False,
                    "save_voltage_sweep_plot": False,
                    "save_animation": False,
                    "save_sweep_summary_plots": False,
                    "save_all_case_spatial_plots_in_sweep": False,
                    "save_fig6b_style_plots": False,
                    "save_fig8_analog_plots": False,
                    "save_vtk_fields": False,
                },
            },
            enable_case_plots=False,
        )
        self.assertEqual(bundle["summary"]["model_route"]["active_mode"], "reduced_aghighi_2017")
        self.assertEqual(bundle["liquid_bundle"]["water_map_source"], "reduced_aghighi_2017_placeholder")
        self.assertFalse(bundle["pseudotime_bundle"]["enabled"])
        self.assertFalse(bundle["diffusion_bundle"]["oxygen_diagnostic"]["enabled"])

