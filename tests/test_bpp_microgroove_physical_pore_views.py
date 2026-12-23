"""Plot-only checks on pore-size representation, without solving physics."""
import json
import unittest
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

from openpnm_project.plotting.bpp_microgroove_g2d import _plan, _yz
from openpnm_project.plotting.bpp_microgroove_physical_pore_views import CASES, DEFAULT_SOURCE, selected_slice, sha256


class TestPhysicalPoreViews(unittest.TestCase):
    def test_top_view_uses_physical_diameters_without_channel_labels(self):
        arrays = {"coords": np.array([[20e-6, 20e-6, 300e-6], [60e-6, 20e-6, 300e-6]]),
                  "pore_gdl": np.array([True, True]), "pore_top": np.array([True, True]),
                  "pore_diameter_m": np.array([10e-6, 24e-6])}
        fig, ax = plt.subplots()
        collection = _plan(ax, {"arrays": arrays}, np.array([.8, .9]), Normalize(0, 1), "viridis")
        np.testing.assert_allclose([p.get_extents().width for p in collection.get_paths()], [10, 24])
        self.assertEqual(len(ax.texts), 0)
        plt.close(fig)

    def test_section_circles_use_data_coordinate_diameter(self):
        arrays = {"coords": np.array([[90e-6, 20e-6, 20e-6], [90e-6, 60e-6, 20e-6]]),
                  "pore_gdl": np.array([True, True]), "pore_diameter_m": np.array([10e-6, 24e-6])}
        fig, ax = plt.subplots()
        collection = _yz(ax, {"arrays": arrays}, np.array([.8, .9]), Normalize(0, 1), "viridis")
        paths = collection.get_paths()
        self.assertEqual(len(paths), 2)
        np.testing.assert_allclose([p.get_extents().width for p in paths], [10, 24])
        plt.close(fig)

    def test_selected_x_slice_uses_only_nearest_plane(self):
        case = {"coords": np.array([[20e-6, 0, 0], [100e-6, 0, 0], [100e-6, 1, 0]])}
        _, mask, x = selected_slice(case)
        self.assertEqual(x, 100)
        np.testing.assert_array_equal(mask, [False, True, True])

    def test_saved_outputs_preserve_source_hashes(self):
        folder = DEFAULT_SOURCE / "physical_pore_views"
        manifest = json.loads((folder / "manifest.json").read_text())
        self.assertEqual(manifest["physics_solver_calls"], 0)
        self.assertEqual(len(manifest["figures"]), 4)
        for name in CASES:
            self.assertEqual(manifest["source_sha256"][name], sha256(DEFAULT_SOURCE / f"{name}_coupled_dry_solution.npz"))
        for name in manifest["figures"]:
            self.assertGreater((folder / name).stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
