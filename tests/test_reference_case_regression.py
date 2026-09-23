"""Deterministic scalar regression coverage for the seeded main reference case."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from openpnm_project.pipeline import run_main_case_stepwise


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "main_simulation_development_config.json"
BASELINE_PATH = Path(__file__).with_name("reference_case_regression.json")


def _reference_scalars(bundle: dict) -> dict[str, float | int | str]:
    """Return only the scalar observables defining the reference regression."""
    pseudotime = bundle["pseudotime_bundle"]
    heat = bundle["heat_bundle"]
    relative_humidity = bundle["relative_humidity_bundle"]
    phase_change = pseudotime["interfacial_phase_change"]
    cluster_ids = np.concatenate(
        [
            np.asarray(pseudotime["persistent_cluster_state"]["pore_cluster_id"], dtype=int),
            np.asarray(pseudotime["persistent_cluster_state"]["throat_cluster_id"], dtype=int),
        ]
    )
    cluster_count = int(np.unique(cluster_ids[cluster_ids >= 0]).size)
    breakthrough_state = "reached" if pseudotime["breakthrough"]["final_cluster_ids"] else "not_reached"
    return {
        "total_liquid_volume_m3": float(bundle["final_state"]["selected_total_liquid_volume_m3"]),
        "mean_saturation": float(bundle["final_state"]["mean_liquid_saturation"]),
        "cluster_count": cluster_count,
        "breakthrough_state": breakthrough_state,
        "temperature_min_k": float(np.min(heat["pore_temperature_k"])),
        "temperature_max_k": float(np.max(heat["pore_temperature_k"])),
        "relative_humidity_min": float(np.min(relative_humidity["pore_relative_humidity"])),
        "relative_humidity_max": float(np.max(relative_humidity["pore_relative_humidity"])),
        "total_phase_change_rate_mol_per_s": float(
            phase_change["total_interfacial_phase_change_rate_mol_per_s"]
        ),
        "event_count": int(pseudotime["event_count"]),
    }


class TestSeededMainReferenceCaseRegression(unittest.TestCase):
    def test_matches_scalar_regression_baseline(self):
        """Keep the present reference prediction reproducible without storing fields."""
        expected = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
        # Do not use the system temporary folder here: the local OpenPNM
        # interpreter can inherit restrictive ACLs for newly-created folders.
        output_root = PROJECT_ROOT / "tmp" / "reference_case_regression_test_output"
        output_root.mkdir(parents=True, exist_ok=True)
        bundle = run_main_case_stepwise(
            CONFIG_PATH,
            config_overrides={
                "project": {"case_name": "reference_regression"},
                "output": {"directory": str(output_root)},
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
        actual = _reference_scalars(bundle)

        expected_balance_keys = {
            "water_generation_rate_mol_per_s",
            "vapor_outlet_rate_mol_per_s",
            "condensation_rate_mol_per_s",
            "evaporation_rate_mol_per_s",
            "liquid_storage_change_m3",
            "liquid_storage_rate_mol_per_s",
            "liquid_outlet_volume_m3",
            "liquid_outlet_rate_mol_per_s",
            "vapor_storage_applicable",
            "vapor_storage_change_mol",
            "vapor_storage_rate_mol_per_s",
            "vapor_phase_residual_mol_per_s",
            "liquid_phase_residual_mol_per_s",
            "total_water_residual_mol_per_s",
            "global_water_conservation_residual_mol_per_s",
            "global_water_conservation_residual_normalized",
            "global_water_conservation_tolerance_mol_per_s",
            "global_water_conservation_within_tolerance",
        }
        self.assertTrue(expected_balance_keys.issubset(bundle["summary"]["water_balance"]))
        self.assertTrue(bundle["pseudotime_bundle"]["event_history"])
        fixed_topology = bundle["pseudotime_bundle"]["fixed_topology_coupling"]
        self.assertTrue(fixed_topology["converged"])
        self.assertTrue(fixed_topology["history"][-1]["all_checks_passed"])
        self.assertEqual(
            set(fixed_topology["history"][-1]["checks"]),
            {"vapor_concentration", "temperature", "phase_change_rate"},
        )
        accepted_phase_change = fixed_topology["interfacial_phase_change"]
        latent_heat = float(bundle["config"]["interfacial_phase_change"]["latent_heat_vaporization_j_per_mol"])
        np.testing.assert_allclose(
            accepted_phase_change["pore_latent_heat_rate_w"],
            np.asarray(accepted_phase_change["pore_liquid_inventory_rate_mol_per_s"]) * latent_heat,
        )
        for event in bundle["pseudotime_bundle"]["event_history"]:
            self.assertEqual(set(event["water_balance"]), expected_balance_keys)

        self.assertEqual(actual["cluster_count"], expected["cluster_count"])
        self.assertEqual(actual["breakthrough_state"], expected["breakthrough_state"])
        self.assertEqual(actual["event_count"], expected["event_count"])
        for name in (
            "total_liquid_volume_m3",
            "mean_saturation",
            "temperature_min_k",
            "temperature_max_k",
            "relative_humidity_min",
            "relative_humidity_max",
            "total_phase_change_rate_mol_per_s",
        ):
            self.assertTrue(
                np.isclose(actual[name], expected[name], rtol=1.0e-10, atol=1.0e-18),
                f"{name}: actual={actual[name]!r}, expected={expected[name]!r}",
            )
