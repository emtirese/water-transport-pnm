"""Configuration coverage for decoupled O2 diagnostic post-processing."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import unittest

from openpnm_project.config import resolve_oxygen_diagnostic


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "main_simulation_config.json"


class TestOxygenDiagnosticConfiguration(unittest.TestCase):
    def setUp(self):
        self.config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def test_main_coupled_simulation_keeps_oxygen_disabled(self):
        diagnostic = resolve_oxygen_diagnostic(self.config)
        self.assertFalse(self.config["model_choices"]["oxygen_diffusion"]["enabled"])
        self.assertFalse(diagnostic["enabled"])
        self.assertEqual(diagnostic["mode"], "postprocess_fickian")

    def test_oxygen_diagnostic_can_be_explicitly_enabled(self):
        config = copy.deepcopy(self.config)
        config["oxygen_diagnostic"]["enabled"] = True
        diagnostic = resolve_oxygen_diagnostic(config)
        self.assertTrue(diagnostic["enabled"])

    def test_main_coupled_oxygen_switch_is_rejected(self):
        config = copy.deepcopy(self.config)
        config["model_choices"]["oxygen_diffusion"]["enabled"] = True
        with self.assertRaisesRegex(ValueError, "post-processing"):
            resolve_oxygen_diagnostic(config)
