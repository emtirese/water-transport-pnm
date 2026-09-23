"""Configuration and arithmetic tests for fixed-topology under-relaxation."""

from __future__ import annotations

import unittest

import numpy as np

from openpnm_project.steps.global_pseudotime import _settings, _under_relax


class TestFixedTopologyRelaxation(unittest.TestCase):
    def test_default_relaxations_are_unity_and_preserve_raw_field(self):
        settings = _settings({"global_pseudotime": {"enabled": True, "max_events": 1}})
        for key in (
            "fixed_topology_vapor_concentration_relaxation",
            "fixed_topology_temperature_relaxation",
            "fixed_topology_phase_change_rate_relaxation",
        ):
            self.assertEqual(settings[key], 1.0)
        np.testing.assert_allclose(_under_relax(np.array([4.0]), np.array([1.0]), 1.0), [4.0])

    def test_each_field_can_be_under_relaxed_independently(self):
        settings = _settings(
            {
                "global_pseudotime": {
                    "enabled": True,
                    "max_events": 1,
                    "fixed_topology_vapor_concentration_relaxation": 0.25,
                    "fixed_topology_temperature_relaxation": 0.5,
                    "fixed_topology_phase_change_rate_relaxation": 0.75,
                }
            }
        )
        self.assertEqual(settings["fixed_topology_vapor_concentration_relaxation"], 0.25)
        self.assertEqual(settings["fixed_topology_temperature_relaxation"], 0.5)
        self.assertEqual(settings["fixed_topology_phase_change_rate_relaxation"], 0.75)
        np.testing.assert_allclose(_under_relax(np.array([4.0]), np.array([0.0]), 0.25), [1.0])
        np.testing.assert_allclose(_under_relax(np.array([4.0]), np.array([0.0]), 0.5), [2.0])
        np.testing.assert_allclose(_under_relax(np.array([4.0]), np.array([0.0]), 0.75), [3.0])

    def test_invalid_relaxation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must lie in \\(0, 1\\]"):
            _settings(
                {
                    "global_pseudotime": {
                        "enabled": True,
                        "max_events": 1,
                        "fixed_topology_temperature_relaxation": 0.0,
                    }
                }
            )

