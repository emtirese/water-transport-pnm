"""Keep physical and fast-development run profiles explicitly separated."""

from __future__ import annotations

from pathlib import Path
import unittest

from openpnm_project.config import load_main_config


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


class TestRunProfiles(unittest.TestCase):
    def test_development_profile_keeps_the_fast_three_event_limit(self):
        config = load_main_config(CONFIG_DIR / "main_simulation_development_config.json")
        self.assertEqual(config["global_pseudotime"]["max_events"], 3)

    def test_physical_profile_preserves_operating_point_and_has_large_safety_limit(self):
        development = load_main_config(CONFIG_DIR / "main_simulation_development_config.json")
        physical = load_main_config(CONFIG_DIR / "main_simulation_physical_config.json")
        self.assertEqual(physical["global_pseudotime"]["max_events"], 128)
        self.assertEqual(physical["global_pseudotime"]["breakthrough_termination_mode"], "paper_stop")
        self.assertEqual(physical["manual_operating_point"], development["manual_operating_point"])
        self.assertEqual(physical["operating_point"], development["operating_point"])
