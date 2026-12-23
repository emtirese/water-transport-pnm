"""Step 8 integration: initialization is an observation of solved state only."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.steps.reduced_liquid_state import initialize_reduced_liquid_state
from openpnm_project.diagnostics.coupled_physics_2d import solve_case

ROOT = Path(__file__).resolve().parents[1]


class TestReducedLiquidStateReference(unittest.TestCase):
    def test_both_reference_dimensions_use_existing_fields_without_mutation(self):
        observations = []
        def checked_initialize(network, nucleation, vapor):
            old_nucleation, old_vapor = deepcopy(nucleation), deepcopy(vapor)
            old_network = {k: v.copy() for k, v in network.items() if isinstance(v, np.ndarray)}
            result = initialize_reduced_liquid_state(network, nucleation, vapor)
            for old, current in ((old_nucleation, nucleation), (old_vapor, vapor), (old_network, network)):
                for key, value in old.items():
                    if isinstance(value, np.ndarray): np.testing.assert_array_equal(current[key], value)
            observations.append(result)
            return result
        with patch("openpnm_project.pipeline.initialize_reduced_liquid_state", side_effect=checked_initialize):
            three = run_main_case_stepwise(ROOT/"configs/reduced_aghighi_2017_development_config.json",
                config_overrides={"output": {"directory": str(ROOT/"tmp/step8_reference_tests/3d")}}, enable_case_plots=False)
            two = solve_case(output_root=ROOT/"tmp/step8_reference_tests/2d")
        self.assertEqual(len(observations), 2)
        for b, shape in ((three, [30, 30, 8]), (two, [1, 30, 20])):
            state = b["reduced_liquid_state"]
            self.assertEqual([b["setup"][f"n{a}"] for a in "xyz"], shape)
            self.assertEqual(b["reduced_diagnostic_states"]["solver_call_count"], {"heat": 2, "vapor": 3})
            self.assertIs(state, observations[0] if b is three else observations[1])
            np.testing.assert_array_equal(state["pore.liquid_seed"], b["reduced_nucleation_bundle"]["pore.nucleation_site"])
            np.testing.assert_array_equal(state["pore.gas_liquid_interface"], b["reduced_diagnostic_states"]["latent_corrected"]["eq17_interface_mask"])
            self.assertEqual(sum(state["diagnostics"]["cluster_sizes"]), state["diagnostics"]["seed_count"])
            self.assertEqual(b["final_state"]["selected_total_liquid_volume_m3"], 0)
            self.assertEqual(b["final_state"]["mean_liquid_saturation"], 0)
            self.assertFalse(b["pseudotime_bundle"]["enabled"])
            self.assertLess(abs(b["vapor_bundle"]["vapor_mass_balance_error_mol_per_s"]), 1e-18)
            self.assertTrue(b["heat_bundle"]["energy_balance_converged"])
            self.assertEqual(len(b["reduced_liquid_state_output_paths"]), 3)


if __name__ == "__main__": unittest.main()
