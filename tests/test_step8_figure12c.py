"""Figure 12c verifies pore-number statistics using stored state only."""
from copy import deepcopy
from pathlib import Path
import json
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import numpy as np
import openpnm as op

from openpnm_project.plotting.reduced_liquid_state import (
    PORE_CLASS_COLORS, load_reduced_liquid_state_exports, through_plane_seed_distribution_data,
    plot_reduced_through_plane_seed_distribution, plot_reduced_liquid_state,
)
from openpnm_project.plotting.notebook_display import reduced_physics_figure_paths

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/"outputs/structured_main/manual_reference_case"


class TestStep8Figure12c(unittest.TestCase):
    def test_reference_layer_counts_and_normalized_fractions(self):
        rows=through_plane_seed_distribution_data(load_reduced_liquid_state_exports(REFERENCE))
        self.assertEqual(len(rows),8)
        np.testing.assert_allclose([r["z_um"] for r in rows],np.arange(20,301,40),atol=1e-10)
        expected_internal=[0,0,898,583,383,308,250,226]
        expected_interface=[0,900,2,315,200,75,60,60]
        expected_nonseeded=[900,0,0,2,317,517,590,614]
        for key,expected in (("internal_count",expected_internal),("interface_count",expected_interface),("nonseeded_count",expected_nonseeded)):
            self.assertEqual([r[key] for r in rows],expected)
        self.assertEqual([r["pore_count"] for r in rows],[900]*8)
        self.assertEqual(sum(r["internal_count"] for r in rows),2648)
        self.assertEqual(sum(r["interface_count"] for r in rows),1612)
        self.assertEqual(sum(r["nonseeded_count"] for r in rows),2940)
        for row in rows:
            self.assertAlmostEqual(row["f_internal"]+row["f_interface"]+row["f_nonseeded"],100,places=12)
            self.assertAlmostEqual(row["f_seed"],100*(row["internal_count"]+row["interface_count"])/row["pore_count"],places=12)
        self.assertEqual(rows[2]["f_seed"],100)
        self.assertLess(rows[2]["f_interface"],1)  # Label is total seeds, not interface fraction.

    def test_coordinate_grouping_tolerates_roundoff_without_mutating_positions(self):
        b=load_reduced_liquid_state_exports(REFERENCE)
        baseline=through_plane_seed_distribution_data(b)
        xyz=b["case_bundle"]["network"]["pore.coords"]
        xyz[:,2]+=np.linspace(-1,1,len(xyz))*1e-18
        before=xyz.copy()
        rows=through_plane_seed_distribution_data(b)
        self.assertEqual([r["pore_count"] for r in rows],[900]*8)
        for a,c in zip(rows,baseline):
            for key in ("internal_count","interface_count","nonseeded_count","f_seed"):
                self.assertEqual(a[key],c[key])
        np.testing.assert_array_equal(xyz,before)

    def test_actual_stacking_colors_positions_and_total_seed_column_without_solvers(self):
        b=load_reduced_liquid_state_exports(REFERENCE);before=deepcopy(b["reduced_liquid_state"])
        rows=through_plane_seed_distribution_data(b)
        save=plt.Figure.savefig
        def capture(fig,path,*args,**kwargs):
            ax=fig.axes[0]
            self.assertEqual(ax.get_xlim(),(0,100))
            self.assertEqual(ax.get_ylim(),(0,320))
            np.testing.assert_allclose(ax.get_yticks(),[r["z_um"] for r in rows])
            left=np.zeros(8)
            self.assertEqual(len(ax.containers),3)
            for key,container in zip(("internal","interface","nonseeded"),ax.containers):
                widths=[r[f"f_{key}"] for r in rows]
                np.testing.assert_allclose([p.get_width() for p in container.patches],widths)
                np.testing.assert_allclose([p.get_x() for p in container.patches],left)
                np.testing.assert_allclose([p.get_y()+p.get_height()/2 for p in container.patches],[r["z_um"] for r in rows])
                color=PORE_CLASS_COLORS["non_seeded" if key=="nonseeded" else key]
                for p in container.patches:self.assertEqual(p.get_facecolor(),to_rgba(color))
                left+=widths
            np.testing.assert_allclose(left,100)
            labels=[t.get_text() for t in ax.texts if t.get_text().endswith("%")]
            self.assertEqual(labels,[f"{r['f_seed']:.1f}%" for r in rows])
            self.assertIn("Pore-number fractions, not volumetric liquid saturation.",[t.get_text() for t in fig.texts])
            self.assertEqual(len(fig.legends),1)
            self.assertEqual(len(fig.legends[0].legend_handles),3)
            for h,key in zip(fig.legends[0].legend_handles,("non_seeded","interface","internal")):
                self.assertEqual(to_rgba(h.get_markerfacecolor()),to_rgba(PORE_CLASS_COLORS[key]))
            fig.canvas.draw();renderer=fig.canvas.get_renderer()
            for text in ax.texts:
                box=text.get_window_extent(renderer)
                self.assertGreaterEqual(box.x0,0);self.assertLessEqual(box.x1,fig.bbox.width)
            return save(fig,path,*args,**kwargs)
        with patch.object(plt.Figure,"savefig",capture), \
             patch.object(op.algorithms,"FickianDiffusion",side_effect=AssertionError("No solver")), \
             patch.object(op.algorithms,"FourierConduction",side_effect=AssertionError("No solver")), \
             patch.object(op.algorithms,"InvasionPercolation",side_effect=AssertionError("No IP")):
            path=plot_reduced_through_plane_seed_distribution(b,ROOT/"tmp/step8_figure12c/unit")
        self.assertTrue(path.is_file())
        for key,value in before.items():
            if isinstance(value,np.ndarray):np.testing.assert_array_equal(value,b["reduced_liquid_state"][key])

    def test_global_display_order_24_and_no_2d_chart(self):
        paths=reduced_physics_figure_paths(REFERENCE)
        self.assertEqual(len(paths),24)
        self.assertEqual([p.name[:3] for p in paths[-3:]],["12a","12b","12c"])
        b=load_reduced_liquid_state_exports(REFERENCE/"diagnostics_2d/reference")
        with self.assertRaisesRegex(ValueError,"3D"):
            plot_reduced_through_plane_seed_distribution(b,ROOT/"tmp/step8_figure12c/no_2d")
        self.assertEqual(len(plot_reduced_liquid_state(b,ROOT/"tmp/step8_figure12c/2d")),1)
        self.assertFalse((REFERENCE/"diagnostics_2d/reference/12c_Through_Plane_Seed_Distribution.png").exists())


if __name__=="__main__":unittest.main()
