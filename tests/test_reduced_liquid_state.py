"""Step 8 topology and eligibility checks; no physical liquid inventory."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import openpnm as op

from openpnm_project.steps.reduced_liquid_state import initialize_reduced_liquid_state, export_reduced_liquid_state
from openpnm_project.plotting.reduced_liquid_state import plot_reduced_liquid_state

ROOT = Path(__file__).resolve().parents[1]


def bundles(pn, seeds):
    wet = np.zeros(pn.Np, dtype=bool)
    wet[seeds] = True
    conns = pn["throat.conns"]
    dry_wet = wet[conns[:, 0]] ^ wet[conns[:, 1]]
    interface = np.zeros(pn.Np, dtype=bool)
    touched = conns[dry_wet].ravel()
    interface[touched] = wet[touched]
    return {"pore.nucleation_site": wet.copy()}, {
        "wet_pore_mask": wet, "interface_pores": np.flatnonzero(interface),
        "internal_wet_pores": np.flatnonzero(wet & ~interface),
        "pore.liquid_phase_change_rate_mol_per_s": np.arange(pn.Np)*1e-12,
    }


class TestReducedLiquidState(unittest.TestCase):
    def setUp(self):
        self.pn = op.network.Cubic(shape=[1, 1, 5], spacing=40e-6)

    def state(self, seeds, **kwargs):
        return initialize_reduced_liquid_state(self.pn, *bundles(self.pn, seeds), **kwargs)

    def test_empty_and_single_seed(self):
        empty = self.state([])
        self.assertEqual(empty["diagnostics"]["cluster_count"], 0)
        self.assertTrue(np.all(empty["pore.liquid_cluster_id"] == -1))
        self.assertTrue(np.all(empty["throat.liquid_cluster_id"] == -1))
        single = self.state([2])
        self.assertEqual(single["clusters"][0]["seed_pore_ids"], [2])
        self.assertEqual(single["diagnostics"]["cluster_sizes"], [1])

    def test_disconnected_seeds_deterministic_minimum_pore_ids(self):
        for _ in range(2):
            state = self.state([3, 1])
            np.testing.assert_array_equal(state["pore.liquid_cluster_id"], [-1, 0, -1, 1, -1])
            self.assertEqual(state["next_cluster_id"], 2)

    def test_connected_seeds_and_explicitly_nonconnected_throat(self):
        state = self.state([1, 2])
        self.assertEqual(state["diagnostics"]["cluster_sizes"], [2])
        self.assertEqual(state["diagnostics"]["seed_connection_throat_count"], 1)
        disconnected = self.state([1, 2], liquid_connection_mask=np.zeros(self.pn.Nt, dtype=bool))
        self.assertEqual(disconnected["diagnostics"]["cluster_sizes"], [1, 1])

    def test_interface_throats_pores_and_internal_wet(self):
        state = self.state([1, 2, 3])
        np.testing.assert_array_equal(state["pore.gas_liquid_interface"], [False, True, False, True, False])
        np.testing.assert_array_equal(state["pore.internal_wet"], [False, False, True, False, False])
        np.testing.assert_array_equal(state["throat.gas_liquid_interface"], [True, False, False, True])
        np.testing.assert_array_equal(state["throat.liquid_cluster_id"], [-1, 0, 0, -1])
        self.assertEqual(state["clusters"][0]["interface_throat_ids"], [0, 3])

    def test_all_wet_is_internal_and_independent_of_zero_vapor_conductance(self):
        state = self.state(list(range(5)))
        self.assertEqual(state["diagnostics"]["cluster_sizes"], [5])
        self.assertTrue(state["pore.internal_wet"].all())
        self.assertEqual(state["diagnostics"]["interface_pore_count"], 0)

    def test_pore_eligibility_filters_membership_without_changing_eq16_eq17(self):
        eligible = np.ones(5, dtype=bool); eligible[2] = False
        nuc, vapor = bundles(self.pn, [1, 2, 3])
        before = deepcopy((nuc, vapor))
        state = initialize_reduced_liquid_state(self.pn, nuc, vapor, pore_eligible=eligible)
        np.testing.assert_array_equal(state["pore.liquid_cluster_id"], [-1, 0, -1, 1, -1])
        self.assertTrue(state["pore.liquid_seed"][2])
        self.assertFalse(state["pore.cluster_seed"][2])
        self.assertEqual(state["diagnostics"]["excluded_seed_count"], 1)
        for old, current in zip(before, (nuc, vapor)):
            for key in old: np.testing.assert_array_equal(old[key], current[key])

    def test_throat_eligibility_and_network_field_defaults(self):
        allowed = np.ones(4, dtype=bool); allowed[1] = False
        state = self.state([1, 2], throat_eligible=allowed)
        self.assertEqual(state["diagnostics"]["cluster_sizes"], [1, 1])
        self.pn["throat.liquid_eligible"] = allowed
        np.testing.assert_array_equal(self.state([1, 2])["pore.liquid_cluster_id"], state["pore.liquid_cluster_id"])

    def test_optional_all_masks_reproduce_default_and_bc_exclusion_is_distinct(self):
        default = self.state([1, 2])
        explicit = self.state([1, 2], pore_eligible=np.ones(5, bool), throat_eligible=np.ones(4, bool))
        for key in default:
            if isinstance(default[key], np.ndarray): np.testing.assert_array_equal(default[key], explicit[key])
        self.assertTrue(default["pore.liquid_eligible"][0])  # Not a seed does not mean ineligible domain.
        self.assertEqual(default["pore.liquid_cluster_id"][0], -1)

    def test_invalid_mask_shape_type_and_connections_fail(self):
        for kwargs in ({"pore_eligible": np.ones(4, bool)}, {"throat_eligible": np.ones(5, bool)},
                       {"pore_eligible": np.ones(5, int)}, {"liquid_connection_mask": np.ones(4, bool)}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError): self.state([1, 2], **kwargs)

    def test_inconsistent_vapor_interfaces_or_wet_mask_fail_explicitly(self):
        nuc, vapor = bundles(self.pn, [2])
        vapor["interface_pores"] = np.array([], int)
        with self.assertRaisesRegex(ValueError, "Eq.17"): initialize_reduced_liquid_state(self.pn, nuc, vapor)
        nuc, vapor = bundles(self.pn, [2]); vapor["wet_pore_mask"][1] = True
        with self.assertRaisesRegex(ValueError, "Eq.16"): initialize_reduced_liquid_state(self.pn, nuc, vapor)

    def test_no_physical_inventory_or_evolution(self):
        state = self.state([1, 2])
        for key in ("liquid_inventory_active", "growth_active", "retraction_active", "capillary_invasion_active", "pseudotime_active"):
            self.assertIs(state["diagnostics"][key], False)
        self.assertEqual(state["diagnostics"]["physical_occupied_pore_count"], 0)
        self.assertEqual(state["diagnostics"]["physical_occupied_throat_count"], 0)
        self.assertFalse(any("saturation" in key or "volume" in key for key in state))

    def test_three_and_two_dimensional_array_sizes(self):
        for shape in ([3, 3, 3], [1, 3, 3]):
            pn = op.network.Cubic(shape=shape)
            state = initialize_reduced_liquid_state(pn, *bundles(pn, [2, 3]))
            for key, value in state.items():
                if key.startswith("pore."): self.assertEqual(value.shape, (pn.Np,))
                if key.startswith("throat."): self.assertEqual(value.shape, (pn.Nt,))

    def test_figures_and_exports_reconstruct_state_without_solvers_or_mutation(self):
        for shape, seeds in (([3, 3, 3], [1, 2, 3]), ([1, 3, 3], [1, 2, 3]), ([1, 3, 3], []), ([3, 3, 3], [])):
            pn = op.network.Cubic(shape=shape, spacing=40e-6)
            pn["pore.diameter"] = 15e-6; pn["throat.diameter"] = 6e-6
            geometry = {"channel_length_m": shape[0]*40e-6, "channel_width_m": 80e-6,
                        "channel_left_width_m": 40e-6, "channel_right_width_m": 40e-6,
                        "rib_width_m": 40e-6, "gdl_thickness_m": 120e-6}
            state = initialize_reduced_liquid_state(pn, *bundles(pn, seeds))
            b = {"reduced_liquid_state": state, "case_bundle": {"network": pn, "meta": {"geometry": geometry,
                 "resolved_geometry": {"dy_m": 40e-6, "dz_m": 40e-6}}}, "geometry": geometry,
                 "config": {"liquid_model": {"active_mode": "reduced_aghighi_2017"}},
                 "setup": dict(zip(("nx", "ny", "nz"), shape)), "operating_point_input": {"current_density_a_per_m2": 10000}}
            folder = ROOT/"tmp"/"step8_tests"/str(shape[0])
            before = deepcopy(state)
            with patch.object(op.algorithms, "FickianDiffusion", side_effect=AssertionError("No solver")), \
                 patch.object(op.algorithms, "FourierConduction", side_effect=AssertionError("No solver")):
                paths = plot_reduced_liquid_state(b, folder) + export_reduced_liquid_state(b, folder)
            nplots = 3 if shape[0] > 1 else 1
            self.assertEqual(len(paths), nplots + 3)
            self.assertTrue(all(path.is_file() for path in paths))
            summary = json.loads(paths[nplots].read_text())
            self.assertEqual(summary["cluster_sizes"], state["diagnostics"]["cluster_sizes"])
            with paths[nplots+1].open() as stream:
                rows = list(csv.DictReader(stream))
            np.testing.assert_array_equal([int(row["pore.liquid_cluster_id"]) for row in rows], state["pore.liquid_cluster_id"])
            for key in state:
                if isinstance(state[key], np.ndarray): np.testing.assert_array_equal(state[key], before[key])


if __name__ == "__main__": unittest.main()
