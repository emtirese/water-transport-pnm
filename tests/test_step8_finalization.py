"""Post-processing-only Step 8 finalization acceptance checks."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import matplotlib.pyplot as plt
import openpnm as op

from openpnm_project.plotting.reduced_liquid_state import (
    load_reduced_liquid_state_exports, reduced_liquid_layer_statistics, plot_reduced_liquid_state,
)
from openpnm_project.plotting.notebook_display import reduced_physics_figure_paths, display_reduced_physics_figures

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT/"outputs/structured_main/manual_reference_case"


class TestStep8Finalization(unittest.TestCase):
    def test_exact_layer_and_regional_statistics_from_exports(self):
        b = load_reduced_liquid_state_exports(REFERENCE)
        records = reduced_liquid_layer_statistics(b)
        layers = records["layers"]
        np.testing.assert_allclose([r["z_um"] for r in layers], np.arange(20, 301, 40), atol=1e-10)
        self.assertEqual([r["pore_count"] for r in layers], [900]*8)
        for key, expected in (("seed_count", 4260), ("interface_count", 1612), ("internal_count", 2648)):
            self.assertEqual(sum(r[key] for r in layers), expected)
            self.assertEqual(sum(r[key] for r in records["regions"].values()), expected)
            for layer in layers: self.assertEqual(sum(r[key] for r in layer["regions"].values()), layer[key])
        self.assertEqual(layers[0]["seed_count"], 0)
        self.assertEqual(b["reduced_liquid_state"]["diagnostics"]["physical_occupied_pore_count"], 0)

    def test_3d_views_have_distinct_roles_and_all_exported_layer_points(self):
        b = load_reduced_liquid_state_exports(REFERENCE)
        before = deepcopy(b["reduced_liquid_state"])
        captured = []
        original_save = plt.Figure.savefig
        def capture(fig, path, *args, **kwargs):
            if Path(path).name.startswith("12c"):
                self.assertEqual(len(fig.axes), 1)
                self.assertEqual(len(fig.axes[0].patches), 24)
            elif Path(path).name.startswith("12b"):
                axes = [ax for ax in fig.axes if ax.get_visible()]
                self.assertEqual(len(axes), 8)
                total = 0
                xyz = b["case_bundle"]["network"]["pore.coords"] * 1e6
                for ax, z in zip(axes, np.unique(xyz[:, 2])):
                    points = np.vstack([np.asarray(c.get_offsets()) for c in ax.collections])
                    self.assertEqual(len(points), 900)
                    self.assertEqual(len(np.unique(points, axis=0)), 900)
                    expected = xyz[xyz[:, 2] == z, :2]
                    np.testing.assert_array_equal(points[np.lexsort(points.T)], expected[np.lexsort(expected.T)])
                    total += len(points)
                    self.assertIn("z =", ax.get_title())
                self.assertEqual(total, 7200)
            else:
                self.assertEqual(len(fig.axes), 2)
                self.assertEqual(fig.axes[0].name, "3d")
                self.assertIn("Explicit subset", fig.axes[1].get_title())
                # The detail lines must be actual exported wet--wet connections.
                self.assertTrue(any(len(c.get_segments()) > 0 for c in fig.axes[1].collections if hasattr(c, "get_segments")))
            captured.append(Path(path).name)
            return original_save(fig, path, *args, **kwargs)
        with patch.object(plt.Figure, "savefig", capture), \
             patch.object(op.algorithms, "FickianDiffusion", side_effect=AssertionError("No solver")), \
             patch.object(op.algorithms, "FourierConduction", side_effect=AssertionError("No solver")):
            plot_reduced_liquid_state(b, ROOT/"tmp/step8_finalization/test_figures")
        self.assertEqual(len(captured), 3)
        for k, v in before.items():
            if isinstance(v, np.ndarray): np.testing.assert_array_equal(v, b["reduced_liquid_state"][k])

    def test_notebook_display_has_no_cap_duplicates_or_solver_calls(self):
        paths = reduced_physics_figure_paths(REFERENCE)
        self.assertEqual(len(paths), 24)
        self.assertTrue(paths[-4].name.startswith("11b_"))
        self.assertEqual(paths[-2].name, "12b_Liquid_Cluster_State_Overview.png")
        self.assertEqual(paths[-1].name, "12c_Through_Plane_Seed_Distribution.png")
        self.assertEqual(len(set(paths)), len(paths))
        with patch("IPython.display.display") as display, \
             patch.object(op.algorithms, "FickianDiffusion", side_effect=AssertionError("No solver")), \
             patch.object(op.algorithms, "FourierConduction", side_effect=AssertionError("No solver")):
            shown = display_reduced_physics_figures({"output_dir": REFERENCE})
        self.assertEqual(shown, paths)
        self.assertEqual(display.call_count, 48)

    def test_both_notebooks_dispatch_stage_12_through_shared_modules(self):
        main = json.loads((ROOT/"structured_openpnm_workflow.ipynb").read_text(encoding="utf-8"))
        source = "\n".join("".join(c.get("source", [])) for c in main["cells"])
        self.assertIn("display_reduced_physics_figures(bundle", source)
        two = json.loads((ROOT/"structured_openpnm_2d_diagnostics.ipynb").read_text(encoding="utf-8"))
        code = ["".join(c.get("source", [])).strip() for c in two["cells"] if c["cell_type"] == "code"]
        self.assertLess(code.index("show_stage(11)"), code.index("show_stage(12)"))

    def test_reference_provenance_records_actual_geometry_policies(self):
        import hashlib
        for folder, shape, seed in ((REFERENCE, [30,30,8], 42), (REFERENCE/"diagnostics_2d/reference", [1,30,20], None)):
            data = json.loads((folder/"reduced_liquid_cluster_state_summary.json").read_text())
            p = data["provenance"]
            self.assertEqual(data["network_shape"], shape)
            self.assertEqual(p["configured_rng_seed"], 42)
            self.assertEqual(p["effective_rng_seed"], seed)
            self.assertEqual(p["state_schema_version"], 1)
            self.assertEqual(p["openpnm_version"], op.__version__)
            self.assertTrue(all(v > 0 for v in p["network_spacing_m"].values()))
            self.assertIn("uniform_diagnostic_network" if seed is None else "create_network", p["geometry_generation_policy"])
            if p.get("resolved_configuration_snapshot_path"):
                config = json.loads(Path(p["resolved_configuration_snapshot_path"]).read_text())
                expected = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()
                self.assertEqual(p["resolved_configuration_sha256"], expected)


if __name__ == "__main__": unittest.main()
