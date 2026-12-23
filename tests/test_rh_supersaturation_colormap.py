"""Plotting-only RH color mapping checks; no network or solver is created."""
import unittest
import json
import hashlib
from pathlib import Path
import tempfile
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from openpnm_project.plotting.main_figures import SEQUENTIAL_BLUE_RED, _relative_humidity_colorbar_mappable
from openpnm_project.plotting.bpp_microgroove_g2d import _circles
from openpnm_project.plotting.rh_colormap_revision import CASE, DEFAULT_SOURCE, DEST


class TestRHColormap(unittest.TestCase):
    def test_dense_old_colors_preserved_for_each_context(self):
        values=[]
        for name in ("C0_Flat", "C3_Open50"):
            with np.load(DEFAULT_SOURCE/f"{name}_coupled_dry_solution.npz") as saved:
                values.append(saved["relative_humidity"].copy())
        gdl=np.concatenate(values)
        for vmin, vmax in ((.7906171018879915, 1.0683726016021673), (float(gdl.min()),float(gdl.max()))):
            values=np.linspace(max(vmin, .8), .999999, 10001)
            old=SEQUENTIAL_BLUE_RED(Normalize(vmin,1,clip=True)(values))
            m=_relative_humidity_colorbar_mappable(vmin,vmax)
            np.testing.assert_allclose(m.to_rgba(values),old,atol=1e-14,rtol=0)

    def test_threshold_and_distinct_darkening(self):
        m=_relative_humidity_colorbar_mappable(.79,1.3)
        np.testing.assert_allclose(m.to_rgba(1.0),SEQUENTIAL_BLUE_RED(1.0),atol=1e-14)
        self.assertFalse(np.allclose(m.to_rgba(.999999),m.to_rgba(1.000001)))
        colors=m.to_rgba([1.01,1.1,1.2,1.3])
        self.assertEqual(len(np.unique(colors,axis=0)),4)
        luminance=colors[:,:3]@np.array([.2126,.7152,.0722])
        self.assertTrue(np.all(np.diff(luminance)<0),luminance)

    def test_pore_and_colorbar_mapping_are_identical_without_mutation(self):
        values=np.array([.8,.99,1,1.01,1.1,1.3,1.4]); original=values.copy()
        m=_relative_humidity_colorbar_mappable(.79,1.4)
        np.testing.assert_allclose(m.to_rgba(values),m.cmap(m.norm(values)))
        np.testing.assert_array_equal(values,original)
        self.assertLess(m.norm.vmax,values[-1])
        self.assertTrue(np.allclose(m.to_rgba(1.4),m.to_rgba(1.35)))

    def test_actual_pore_collection_agrees_with_colorbar(self):
        vals=np.array([.8,.95,1.,1.1,1.3]); xyz=np.column_stack((np.zeros(5),np.arange(5)*40,np.zeros(5)))
        fig,ax=plt.subplots()
        artist=_circles(ax,xyz,np.full(5,10.),np.ones(5,bool),vals,Normalize(.79,1.32),"coolwarm",rh=True)
        fig.canvas.draw()
        np.testing.assert_allclose(artist.get_facecolors(),artist.cmap(artist.norm(vals)),rtol=0,atol=1e-14)
        plt.close(fig)

    def test_numerical_and_unrelated_figures_unchanged(self):
        report=json.loads((DEST/"revision_manifest.json").read_text())
        sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
        for path, expected in report["numerical_sha256_before"].items():
            self.assertEqual(sha(path),expected)
        for name, expected in report["original_g2d_png_sha256"].items():
            self.assertEqual(sha(DEFAULT_SOURCE/name),expected)
        for name, expected in report["original_physics_png_sha256"].items():
            if name == "10b_Relative_Humidity_final.png":
                self.assertEqual(sha(DEST/("original_"+name)),expected)
            else:
                self.assertEqual(sha(CASE/"physics"/name),expected)

    def test_revision_script_contains_no_solver_or_network_calls(self):
        import ast
        import openpnm_project.plotting.rh_colormap_revision as revision
        tree=ast.parse(Path(revision.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                name=node.func.attr if isinstance(node.func,ast.Attribute) else getattr(node.func,"id","")
                self.assertNotIn(name,{"run_experiment","create_network","build_geometry","solve_heat_transfer","solve_vapor_diffusion","run_invasion"})

    def test_saved_field_preview_with_solver_guards(self):
        import openpnm as op
        import openpnm_project.plotting.rh_colormap_revision as revision
        def forbidden(*args, **kwargs):
            raise AssertionError("Physics solver or network creation invoked")
        with tempfile.TemporaryDirectory(prefix="rh_colors_") as folder, ExitStack() as stack:
            for name in ("FickianDiffusion","FourierConduction","InvasionPercolation","StokesFlow","Drainage"):
                stack.enter_context(patch.object(getattr(op.algorithms,name),"run",forbidden))
            stack.enter_context(patch.object(op.network.Network,"__init__",forbidden))
            stack.enter_context(patch.object(op.topotools,"extend",forbidden))
            stack.enter_context(patch.object(revision,"DEST",Path(folder)/"revision"))
            destination=revision.prepare()
            self.assertTrue((destination/"03_flat_vs_grooved_RH_xy.png").is_file())
            self.assertTrue((destination/"preview_10b_Relative_Humidity_final.png").is_file())


if __name__ == "__main__": unittest.main()
