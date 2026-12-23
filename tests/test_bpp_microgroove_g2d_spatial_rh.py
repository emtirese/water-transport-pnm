"""G2d-S numerical and saved-data checks. No transport solution is permitted."""
import ast
from contextlib import ExitStack
import importlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from openpnm_project.plotting import bpp_microgroove_g2d_spatial_rh as s


class TestSpatialNumerics(unittest.TestCase):
    def test_uniform_field(self):
        v = s.weighted_statistics([1.2, 1.2, 1.2], [1, 2, 9])
        self.assertAlmostEqual(v["mean_RH_dimensionless"], 1.2)
        self.assertEqual(v["supersaturated_volume_fraction_dimensionless"], 1)

    def test_volume_weighting_and_strict_threshold(self):
        v = s.weighted_statistics([.5, 1, 1.5], [1, 2, 3])
        self.assertAlmostEqual(v["mean_RH_dimensionless"], 7/6)
        self.assertEqual(v["supersaturated_volume_fraction_dimensionless"], .5)

    def test_identical_fields_have_zero_difference(self):
        a = s.weighted_statistics([.7, 1.3], [2, 5])
        b = s.weighted_statistics([.7, 1.3], [2, 5])
        self.assertEqual(a, b)

    def test_partial_overlap_even_with_centres_outside(self):
        # Both centres x=.5 and 1.5 lie outside [.75,1.25].
        f = s.footprint_fractions([[0, 1, 0, 1], [1, 2, 0, 1]], [[.75, 1.25, 0, 1]], [0, 1])
        np.testing.assert_array_equal(f["groove_fraction"], [.25, .25])
        np.testing.assert_array_equal(f["solid_fraction"], [.75, .75])

    def test_fractional_volume_reconstruction(self):
        rh, v, f = np.array([.8, 1.4]), np.array([2., 7.]), np.array([.25, .5])
        direct = s.weighted_statistics(rh, v)
        parts = [s.weighted_statistics(rh, v*f), s.weighted_statistics(rh, v*(1-f))]
        reconstructed = sum(p["mean_RH_dimensionless"] * p["effective_pore_volume_m3"] for p in parts) / v.sum()
        self.assertAlmostEqual(direct["mean_RH_dimensionless"], reconstructed)
        # Heterogeneous volume does not have to equal a projected-area fraction.
        self.assertNotAlmostEqual(float(np.sum(v*f)/v.sum()), float(f.mean()))

    def test_edge_touch_has_zero_overlap(self):
        np.testing.assert_array_equal(s.overlap_area([[0, 1, 0, 1]], [1, 2, 0, 1]), [0])

    def test_duplicate_footprints_rejected(self):
        with self.assertRaises(ValueError):
            s.footprint_fractions([[0, 1, 0, 1]], [[0, 1, 0, 1]]*2, [0, 1])

    def test_invalid_weights_rejected(self):
        for weights in ([0, 0], [-1, 2], [np.nan, 1]):
            with self.assertRaises(ValueError):
                s.weighted_statistics([1, 2], weights)

    def test_indexing_mismatch_rejected(self):
        a = {k: np.array([1, 2]) for k in ("original_pore_index", "coords", "pore_volume_m3", "pore_under_rib", "pore_top", "pore_bottom_source")}
        b = {k: v.copy() for k, v in a.items()}
        b["original_pore_index"] = b["original_pore_index"][::-1]
        with self.assertRaisesRegex(ValueError, "indexing/geometry"):
            s.verify_identity(a, b)

    def test_no_activation_prints_help_without_running(self):
        with patch.object(s, "run_spatial_rh_analysis", side_effect=AssertionError("Unrequested analysis")), patch("sys.stdout", new_callable=io.StringIO) as stdout:
            self.assertEqual(s.main([]), 0)
            self.assertIn("--run-once", stdout.getvalue())

    def test_static_no_solver_or_geometry_builder_dependencies(self):
        tree = ast.parse(Path(s.__file__).read_text(encoding="utf-8"))
        forbidden = {"run", "run_experiment", "create_network", "build_geometry", "add_bpp_microgrooves", "build_transport_pair", "solve_vapor_diffusion", "solve_heat_transfer"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                self.assertNotIn(name, forbidden)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports = [a.name for a in node.names] + [getattr(node, "module", "") or ""]
                self.assertFalse(any("openpnm" in name or "diagnostics" in name for name in imports))


class TestSavedSpatialFields(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="g2ds_")
        cls.addClassCleanup(cls.temp.cleanup)
        import openpnm as op
        cls.calls = []

        def reject(name):
            def stop(*args, **kwargs):
                cls.calls.append(name)
                raise AssertionError("Forbidden physics/geometry call: " + name)
            return stop

        # Patch native solvers AND builders while exercising the full analysis.
        with ExitStack() as guards:
            for name in ("FickianDiffusion", "FourierConduction", "InvasionPercolation", "StokesFlow", "Drainage"):
                guards.enter_context(patch.object(getattr(op.algorithms, name), "run", reject(name)))
            guards.enter_context(patch.object(op.network.Network, "__init__", reject("Network")))
            guards.enter_context(patch.object(op.topotools, "extend", reject("extend")))
            for module_name, names in (
                ("openpnm_project.steps.network_creation", ("create_network",)),
                ("openpnm_project.geometry.bpp_microgrooves", ("add_bpp_microgrooves", "build_microgroove_geometry", "build_paired_microgroove_geometry")),
            ):
                module = importlib.import_module(module_name)
                for name in names:
                    guards.enter_context(patch.object(module, name, reject(name)))
            cls.result = s.run_spatial_rh_analysis(output_dir=Path(cls.temp.name) / "analysis")

    def test_guarded_execution_has_no_solver_calls(self):
        self.assertEqual(self.calls, [])
        self.assertTrue(all(self.result["verification"]["checks"].values()))

    def test_outputs_complete(self):
        folder = self.result["output_dir"]
        self.assertEqual(len(list(folder.iterdir())), 11)
        rows = s._csv_rows(folder / "channel_rib_channel_delta_RH_pp.csv")
        self.assertEqual(len(rows), 60)
        for row in rows:
            self.assertAlmostEqual(float(row["delta_RH_pp"]), 100 * (float(row["grooved_RH"]) - float(row["flat_RH"])))
        self.assertTrue(all((folder / filename).stat().st_size > 1000 for filename in s.FIGURES))

    def test_saved_means_reproduced(self):
        r = self.result["regional_summary"][0]
        self.assertAlmostEqual(r["flat_mean_RH_dimensionless"], s.REFERENCE_RH["C0_Flat"], places=14)
        self.assertAlmostEqual(r["grooved_mean_RH_dimensionless"], s.REFERENCE_RH["C3_Open50"], places=14)

    def test_layer_profiles_and_reconstruction(self):
        r = self.result
        self.assertEqual(len(r["through_plane_profiles"]), 2*8*6)
        self.assertEqual(len(r["channel_rib_channel_profiles"]), 2*2*30)
        self.assertTrue(all(x["x_positions_averaged"] == 8 for x in r["channel_rib_channel_profiles"]))

    def test_fractional_weights_and_hash_manifest(self):
        folder = self.result["output_dir"]
        rows = s._csv_rows(folder / "spatial_footprint_weights.csv")
        self.assertEqual(len(rows), 1920)
        self.assertTrue(any(0 < float(r["groove_fraction_of_rib_dimensionless"]) < 1 for r in rows))
        manifest = json.loads((folder / "spatial_rh_source_manifest.json").read_text())
        for source in manifest["source_files"]:
            self.assertEqual(s.sha256(source["path"]), source["sha256"])
        self.assertTrue(self.result["verification"]["checks"]["V10_protected_files_unchanged"])

    def test_existing_results_not_overwritten(self):
        with self.assertRaises(FileExistsError):
            s.run_spatial_rh_analysis(output_dir=self.result["output_dir"])


if __name__ == "__main__":
    unittest.main()
