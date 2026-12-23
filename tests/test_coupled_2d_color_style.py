"""Plot-only checks of the shared 3D/2D color conventions; no solves."""
import unittest
from unittest.mock import patch

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba, BoundaryNorm, ListedColormap

from openpnm_project.plotting.coupled_physics_2d import (
    _norm, _draw, _colorbar, _masked_rh_legend, plot_response,
)
from openpnm_project.plotting.main_figures import (
    SEQUENTIAL_BLUE_RED, DIVERGING_BLUE_WHITE_RED,
    RH_SUPERSATURATED_COLOR, _relative_humidity_colorbar_mappable,
)


class TestCoupled2DColorStyle(unittest.TestCase):
    def test_binary_colorbar_labels_categories_not_bin_edges(self):
        fig,ax=plt.subplots()
        artist=ax.scatter([0,1],[0,1],c=[0,1],
            norm=BoundaryNorm([-.5,.5,1.5],2),cmap=ListedColormap(["#d5d5d5","#d7191c"]))
        bar=_colorbar(fig,artist,ax=ax)
        np.testing.assert_array_equal(bar.get_ticks(),[0,1])
        self.assertEqual([t.get_text() for t in bar.ax.get_yticklabels()],
                         ["0: No site","1: Nucleation site"])
        plt.close(fig)

    def test_RH_colorbar_explicitly_identifies_supersaturation(self):
        fig,ax=plt.subplots()
        norm,cmap=_norm([.8,1.15],rh=True)
        artist=ax.scatter([0,1],[0,1],c=[.8,1.15],norm=norm,cmap=cmap)
        bar=_colorbar(fig,artist,ax=ax)
        self.assertIn(1.,bar.get_ticks())
        self.assertEqual(bar.ax.get_title(),"RH > 1: magenta")
        _masked_rh_legend(ax)
        self.assertIn("gas RH not displayed",ax.get_legend().get_texts()[0].get_text())
        plt.close(fig)

    def test_temperature_composition_and_magnitude_use_shared_sequential_map(self):
        norm,cmap=_norm(np.array([350.,351.,352.]))
        self.assertIs(cmap,SEQUENTIAL_BLUE_RED)
        np.testing.assert_allclose(cmap(norm([350.,352.])),SEQUENTIAL_BLUE_RED([0.,1.]))

    def test_signed_fields_have_shared_white_zero_and_symmetric_bounds(self):
        norm,cmap=_norm(np.array([-.1,.4]),signed=True)
        self.assertIs(cmap,DIVERGING_BLUE_WHITE_RED)
        self.assertEqual((norm.vmin,norm.vmax),(-.4,.4))
        self.assertEqual(float(norm(0.)),.5)

    def test_RH_uses_the_exact_shared_piecewise_colors_and_magenta_above_one(self):
        values=np.array([.8,.9,1.,1.05,1.2])
        norm,cmap=_norm(values,rh=True)
        shared=_relative_humidity_colorbar_mappable(.8,1.2)
        np.testing.assert_array_equal(cmap(norm(values)),shared.to_rgba(values))
        np.testing.assert_array_equal(cmap(norm(values[3:])),np.tile(to_rgba(RH_SUPERSATURATED_COLOR),(2,1)))

    def test_all_supersaturated_RH_has_finite_colors(self):
        norm,cmap=_norm(np.array([1.1,1.2]),rh=True)
        colors=cmap(norm([1.1,1.2]))
        self.assertTrue(np.all(np.isfinite(colors)))
        np.testing.assert_array_equal(colors,np.tile(to_rgba(RH_SUPERSATURATED_COLOR),(2,1)))

    def test_shared_RH_colors_keep_internal_wet_cells_masked(self):
        norm,cmap=_norm(np.array([.8,1.2]),rh=True)
        values=np.ma.array([.8,1.1,1.2],mask=[False,True,False])
        colors=cmap(norm(values))
        self.assertEqual(colors[1,3],0.)
        np.testing.assert_array_equal(colors[2],to_rgba(RH_SUPERSATURATED_COLOR))

    def test_pore_and_cell_views_share_RH_colors_without_mutating_fields(self):
        values=np.array([.8,.95,1.,1.1])
        original=values.copy()
        fields={"network":{"pore.coords":np.array([[0,1e-5,1e-5],[0,1e-5,3e-5],[0,3e-5,1e-5],[0,3e-5,3e-5]])},
                "meta":{"Nz":2,"Ny":2,"Iz":np.array([0,1,0,1]),"Iy":np.array([0,0,1,1]),
                "resolved_geometry":{"dy_m":2e-5,"dz_m":2e-5},
                "geometry":{"channel_width_m":2e-5,"rib_width_m":2e-5,"gdl_thickness_m":4e-5,"channel_left_width_m":1e-5}}}
        norm,cmap=_norm(values,rh=True)
        colors=[]
        for style in ("a","b"):
            fig,ax=plt.subplots()
            artist=_draw(ax,fields,values,style,norm,cmap)
            colors.append(artist.to_rgba(values))
            plt.close(fig)
        np.testing.assert_array_equal(colors[0],colors[1])
        np.testing.assert_array_equal(values,original)

        # Internal numerical anchors are neutral gray in both representations,
        # without changing shared maps or the stored physical values.
        for style in ("a","b"):
            fig,ax=plt.subplots()
            artist=_draw(ax,fields,values,style,norm,cmap,mask=np.array([True,False,True,True]))
            if style=="b":
                np.testing.assert_array_equal(artist.cmap(np.ma.array([.5],mask=[True]))[0],to_rgba("#e5e5e5"))
            else:
                np.testing.assert_array_equal(ax.collections[0].get_facecolors()[0],to_rgba("#e5e5e5"))
            plt.close(fig)
        self.assertEqual(cmap(np.ma.array([.5],mask=[True]))[0,3],0.)
        np.testing.assert_array_equal(values,original)

    def test_current_sweep_uses_shared_binary_and_RH_colorbar_rules(self):
        fields={"dry":{"relative_humidity":np.array([.8,1.1])},
                "wet":{"eq16_nucleation_site_mask":np.array([False,True])},
                "final":{"eq17_liquid_phase_change_rate_mol_per_s":np.array([-1e-10,2e-10]),
                         "eq17_interface_mask":np.array([True,True])}}
        runs=[{"parameter":j,"fields":fields} for j in (2500,10000,15000)]
        captured=[]
        def draw(ax,fields,values,style,norm,cmap,**kwargs):
            return ax.scatter([0,1],[0,1],c=values,norm=norm,cmap=cmap)
        def save(fig,path):
            bar_ax=fig.axes[-1]
            captured.append((path.name,bar_ax.get_yticks(),[t.get_text() for t in bar_ax.get_yticklabels()],bar_ax.get_title()))
            plt.close(fig)
        with patch("openpnm_project.plotting.coupled_physics_2d._draw",side_effect=draw), \
             patch("openpnm_project.plotting.coupled_physics_2d._save_figure",side_effect=save):
            plot_response(runs,"tmp","current")
        self.assertEqual(len(captured),3)
        self.assertEqual(captured[0][3],"RH > 1: magenta")
        np.testing.assert_array_equal(captured[1][1],[0,1])
        self.assertEqual(captured[1][2],["0: No site","1: Nucleation site"])


if __name__=="__main__":
    unittest.main()
