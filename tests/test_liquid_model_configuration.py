"""Validation coverage for the authoritative liquid-model selector."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from openpnm_project.config import resolve_active_liquid_model


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "main_simulation_config.json"


class TestLiquidModelConfiguration(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def test_reference_case_uses_the_labeled_advanced_persistent_route(self):
        self.assertEqual(resolve_active_liquid_model(self.config)["active_mode"], "advanced_persistent_legacy")

    def test_legacy_placement_selector_conflicts_with_persistent_model(self):
        config = copy.deepcopy(self.config)
        config["liquid_distribution"]["placement_model"] = "condensation_nucleated_ip"
        with self.assertRaisesRegex(ValueError, "conflicts"):
            resolve_active_liquid_model(config)

    def test_deprecated_final_water_map_is_rejected(self):
        config = copy.deepcopy(self.config)
        config["final_water_map"] = {"mode": "persistent_global_pseudotime"}
        with self.assertRaisesRegex(ValueError, "deprecated"):
            resolve_active_liquid_model(config)

    def test_legacy_fallback_requires_explicit_ip_selector_and_disabled_pseudotime(self):
        config = copy.deepcopy(self.config)
        config["liquid_model"]["active_mode"] = "legacy_ip_fallback"
        with self.assertRaisesRegex(ValueError, "requires liquid_distribution.placement_model"):
            resolve_active_liquid_model(config)
        config["liquid_distribution"]["placement_model"] = "condensation_nucleated_ip"
        with self.assertRaisesRegex(ValueError, "requires global_pseudotime.enabled = false"):
            resolve_active_liquid_model(config)
        config["global_pseudotime"]["enabled"] = False
        self.assertEqual(resolve_active_liquid_model(config)["active_mode"], "legacy_ip_fallback")
