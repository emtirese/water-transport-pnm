"""Read-only scientific-rendering checks; no physical simulation fixtures."""
from copy import deepcopy
from pathlib import Path
import json
import shutil
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.collections import PathCollection, LineCollection
from matplotlib.markers import MarkerStyle
import numpy as np
import openpnm as op

from openpnm_project.plotting.reduced_liquid_state import (
    PORE_CLASS_COLORS, SEED_CONNECTION_COLOR, load_reduced_liquid_state_exports,
    plot_reduced_liquid_state, _stored_classes,
)

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/"outputs/structured_main/manual_reference_case"


class TestStep8VisualStandardization(unittest.TestCase):
    def test_exact_common_palette_and_stored_mask_meaning(self):
        self.assertEqual(PORE_CLASS_COLORS, {"non_seeded":"#BFC4CA","interface":"#E69F00","internal":"#0072B2"})
        self.assertEqual(SEED_CONNECTION_COLOR,"#666666")
        for folder,counts in ((REFERENCE,(2940,1612,2648)),(REFERENCE/"diagnostics_2d/reference",(278,68,254))):
            b=load_reduced_liquid_state_exports(folder);state=b["reduced_liquid_state"]
            masks=_stored_classes(state)
            self.assertEqual(tuple(int(masks[k].sum()) for k in ("non_seeded","interface","internal")),counts)
            np.testing.assert_array_equal(masks["non_seeded"],~state["pore.liquid_seed"])
            self.assertTrue(np.all(sum(m.astype(int) for m in masks.values())==1))

    def test_actual_markers_legend_colors_layer_classes_and_slice_connections(self):
        snapshots=[]
        circle=MarkerStyle("o");circle_path=circle.get_path().transformed(circle.get_transform())
        save=plt.Figure.savefig
        def capture(fig,path,*args,**kwargs):
            fig.canvas.draw()
            renderer=fig.canvas.get_renderer()
            summary=next((t for t in fig.texts if "seeds |" in t.get_text()),None)
            if summary is not None:
                self.assertFalse(fig._suptitle.get_window_extent(renderer).overlaps(summary.get_window_extent(renderer)))
            self.assertEqual(len(fig.legends),1)
            legend=fig.legends[0];handles=legend.legend_handles
            for artist in (fig._suptitle,legend)+((summary,) if summary is not None else ()):
                box=artist.get_window_extent(renderer)
                self.assertGreaterEqual(box.x0,0)
                self.assertGreaterEqual(box.y0,0)
                self.assertLessEqual(box.x1,fig.bbox.width)
                self.assertLessEqual(box.y1,fig.bbox.height)
            self.assertEqual([t.get_text() for t in legend.get_texts()][:3],
                             ["Non-seeded pore","Gas-accessible interface seed","Internal seed"])
            for h,key in zip(handles,("non_seeded","interface","internal")):
                self.assertEqual(h.get_marker(),"o")
                self.assertEqual(to_rgba(h.get_markerfacecolor()),to_rgba(PORE_CLASS_COLORS[key]))
                self.assertEqual(h.get_markeredgecolor(),"none")
            self.assertTrue(all(t.get_fontsize()>=14 for t in legend.get_texts()))
            if Path(path).name.startswith("12c"):
                self.assertEqual(len(fig.axes[0].patches),24)
                snapshots.append(str(path))
                return save(fig,path,*args,**kwargs)
            classes=("non_seeded","internal","interface")
            for ax in fig.axes:
                pores=[c for c in ax.collections if isinstance(c,PathCollection)]
                self.assertEqual(len(pores),3)
                for artist,key in zip(pores,classes):
                    np.testing.assert_array_equal(artist.get_paths()[0].vertices,circle_path.vertices)
                    self.assertTrue(np.allclose(artist.get_facecolors(),to_rgba(PORE_CLASS_COLORS[key])))
                    self.assertEqual(len(artist.get_edgecolors()),0)
                    if hasattr(artist,"get_depthshade"):self.assertFalse(artist.get_depthshade())
                if ax.name=="3d":self.assertEqual(sum(len(c._offsets3d[0]) for c in pores),7200)
                if "z = 60 µm" in ax.get_title():self.assertEqual([len(c.get_offsets()) for c in pores],[0,0,900])
                if "z = 100 µm" in ax.get_title():self.assertEqual([len(c.get_offsets()) for c in pores],[0,898,2])
                if "Explicit subset" in ax.get_title():
                    self.assertIn("620 µm",ax.get_title())
                    self.assertEqual(sum(len(c.get_offsets()) for c in pores),240)
                    lines=[c for c in ax.collections if isinstance(c,LineCollection)]
                    self.assertEqual(len(lines[0].get_segments()),245)
                    self.assertTrue(np.allclose(lines[0].get_colors(),to_rgba(SEED_CONNECTION_COLOR)))
                    self.assertLess(lines[0].get_zorder(),pores[0].get_zorder())
            snapshots.append(str(path))
            return save(fig,path,*args,**kwargs)
        with patch.object(plt.Figure,"savefig",capture), \
             patch.object(op.algorithms,"FickianDiffusion",side_effect=AssertionError("No solver")), \
             patch.object(op.algorithms,"FourierConduction",side_effect=AssertionError("No solver")):
            for sub in (Path(),Path("diagnostics_2d/reference")):
                b=load_reduced_liquid_state_exports(REFERENCE/sub)
                before=deepcopy(b["reduced_liquid_state"])
                plot_reduced_liquid_state(b,ROOT/"tmp/step8_standardization/unit_figures"/sub)
                for key,value in before.items():
                    if isinstance(value,np.ndarray):np.testing.assert_array_equal(value,b["reduced_liquid_state"][key])
        self.assertEqual(len(snapshots),4)

    def test_only_active_obsolete_2d_file_is_removed(self):
        folder=ROOT/"tmp/step8_standardization/stale_test";folder.mkdir(parents=True,exist_ok=True)
        name="12b_Liquid_Cluster_State_Distribution.png"
        (folder/name).write_bytes(b"obsolete active")
        archive=folder/"archive";archive.mkdir(exist_ok=True)
        (archive/name).write_bytes(b"historical archive")
        b=load_reduced_liquid_state_exports(REFERENCE/"diagnostics_2d/reference")
        paths=plot_reduced_liquid_state(b,folder)
        self.assertEqual(len(paths),1)
        self.assertFalse((folder/name).exists())
        self.assertEqual((archive/name).read_bytes(),b"historical archive")

    def test_full_export_only_2d_workflow_produces_31_total_and_25_reference_pngs(self):
        from openpnm_project.plotting.coupled_physics_2d import replot_saved_results
        source=REFERENCE/"diagnostics_2d"
        scratch=ROOT/"tmp/step8_standardization/export_only_2d"
        for file in source.rglob("*"):
            if file.is_file() and file.suffix in (".json",".csv"):
                dest=scratch/file.relative_to(source);dest.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(file,dest)
        with patch.object(op.algorithms,"FickianDiffusion",side_effect=AssertionError("No solver")), \
             patch.object(op.algorithms,"FourierConduction",side_effect=AssertionError("No solver")), \
             patch.object(op.algorithms,"InvasionPercolation",side_effect=AssertionError("No IP")):
            paths=replot_saved_results(scratch)
        self.assertEqual(len(paths),31)
        self.assertEqual(len(list((scratch/"reference").glob("*.png"))),25)
        self.assertEqual([p.name for p in (scratch/"reference").glob("12*.png")],["12a_Liquid_Cluster_State_Pore_Level.png"])

    def test_notebook_stage12_output_contains_only_one_2d_image(self):
        notebook=json.loads((ROOT/"structured_openpnm_2d_diagnostics.ipynb").read_text(encoding="utf-8"))
        cell=next(c for c in notebook["cells"] if "".join(c.get("source",[])).strip()=="show_stage(12)")
        images=[o for o in cell["outputs"] if "image/png" in o.get("data",{})]
        self.assertEqual(len(images),1)
        self.assertEqual(images[0]["metadata"]["image/png"]["width"],1000)
        self.assertFalse((REFERENCE/"diagnostics_2d/reference/12b_Liquid_Cluster_State_Distribution.png").exists())


if __name__=="__main__":unittest.main()
