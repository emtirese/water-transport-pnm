"""G1 optional geometry: no transport, phases, capillary physics or solver calls."""
import json
import csv
import unittest
from unittest.mock import patch

import numpy as np

from openpnm_project.config import load_main_config
from openpnm_project.geometry import build_geometry
from openpnm_project.geometry.bpp_microgrooves import (
    ROOT, CONFIG, build_microgroove_geometry, add_bpp_microgrooves, groove_layout,
    build_paired_microgroove_geometry,
)
from openpnm_project.geometry.gdl_groove_interface import (
    rectangle_overlap, map_gdl_groove_interfaces,
)
from openpnm_project.steps.network_creation import create_network
from openpnm_project.steps.numerical_setup import numerical_setup
from openpnm_project.diagnostics.bpp_microgroove_geometry import (
    verify_microgroove_geometry, geometry_variation_checks, export_geometry,
    verify_flat_rib_geometry, verify_paired_geometry, run_geometry_workflow,
)


class TestBPPMicrogrooveGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle=build_microgroove_geometry(enabled=True)
        cls.data=cls.bundle["microgrooves"]
        cls.base=cls.bundle["gdl_bundle"]
        cls.report=verify_microgroove_geometry(cls.bundle)

    def test_reference_geometry_all_independent_checks_pass(self):
        self.assertEqual(self.report["status"],"PASS",self.report["checks"])
        self.assertTrue(all(v=="PASS" for v in self.report["checks"].values()))
        self.assertEqual((self.report["GDL_pores"],self.report["GDL_throats"]),(1920,5216))
        self.assertEqual(self.report["groove_pores"],60)
        self.assertEqual(self.report["groove_axial_throats"],58)
        self.assertEqual(self.report["channel_mouth_connectors"],4)
        self.assertEqual(self.report["groove_mouth_throats"],4)
        self.assertEqual(self.report["GDL_groove_interface_throats"],144)
        self.assertEqual(self.report["total_pores"],1984)
        np.testing.assert_allclose(self.report["domain_m"],[320e-6,1200e-6,320e-6],rtol=0,atol=1e-18)
        np.testing.assert_allclose(np.array(self.report["axial_layout_m"])*1e6,[70,40,100,40,70])

    def test_disabled_feature_is_strict_identity_with_no_labels_or_topology_added(self):
        old=self.base["network"]
        keys=list(old.keys());arrays={k:old[k].copy() for k in keys}
        result=add_bpp_microgrooves(self.base,{**self.data["settings"],"enabled":False})
        self.assertIs(result,self.base)
        self.assertEqual(list(old.keys()),keys)
        for k in keys:
            np.testing.assert_array_equal(old[k],arrays[k])

    def test_default_config_disabled_uses_same_local_GDL_generator_without_grooves(self):
        self.assertFalse(json.loads(CONFIG.read_text())["bpp_microgrooves"]["enabled"])
        disabled=build_microgroove_geometry()
        cfg=load_main_config(ROOT/"configs/main_simulation_config.json")
        cfg["geometry"]["channel_length_m"]=320e-6
        cfg["network"]["nx"]=8
        geometry=build_geometry(cfg)
        standard=create_network(cfg,geometry,numerical_setup(cfg,geometry))
        a,b=disabled["network"],standard["network"]
        self.assertEqual((a.Np,a.Nt),(1920,5216))
        self.assertEqual(set(a.keys()),set(b.keys()))
        for key in b.keys():
            np.testing.assert_array_equal(a[key],b[key])
        self.assertFalse(disabled["microgrooves"]["enabled"])
        self.assertNotIn("pore.microgroove",a)
        report=verify_flat_rib_geometry(disabled)
        self.assertEqual(report["status"],"PASS")
        np.testing.assert_allclose(report["domain_m"],[320e-6,1200e-6,320e-6])
        self.assertEqual(report["groove_volume_m3"],0.)

    def test_paired_builder_generates_GDL_once_and_compares_all_original_arrays(self):
        with patch("openpnm_project.geometry.bpp_microgrooves.create_network",wraps=create_network) as generate:
            pair=build_paired_microgroove_geometry()
        self.assertEqual(generate.call_count,1)
        flat,grooved=pair["flat"],pair["grooved"]
        self.assertIs(grooved["gdl_bundle"],flat)
        self.assertIsNot(flat["network"],grooved["network"])
        self.assertTrue(pair["flat_preserved"])
        for key in flat["network"].keys():
            np.testing.assert_array_equal(flat["network"][key],grooved["network"][key][:len(flat["network"][key])])
            self.assertTrue(pair["gdl_array_equality"][key])
        report=verify_paired_geometry(pair)
        self.assertEqual(report["status"],"PASS",report["checks"])
        self.assertEqual((flat["network"].Np,flat["network"].Nt),(1920,5216))
        self.assertEqual((grooved["network"].Np,grooved["network"].Nt),(1984,5422))

    def test_paired_surface_partition_and_local_override_report(self):
        report=verify_paired_geometry(build_paired_microgroove_geometry())
        for key,expected in (("flat",[230400,153600,0]),("grooved",[230400,115200,38400])):
            np.testing.assert_allclose([report[key][f"area_{name}_m2"]*1e12 for name in ("channel","flat_rib","groove")],expected)
            self.assertAlmostEqual(sum(expected),report[key]["area_GDL_top_m2"]*1e12,places=7)
        self.assertEqual(report["flat"]["groove_volume_nl"],0.)
        self.assertAlmostEqual(report["grooved"]["groove_volume_nl"],3.072,places=12)
        self.assertEqual(report["local_domain_overrides"],{"geometry":{"channel_length_m":320e-6},"network":{"nx":8}})
        self.assertTrue(report["main_configuration_unmodified"])

    def test_repeated_pairs_are_deterministic_and_not_shared_mutable_arrays(self):
        first,second=build_paired_microgroove_geometry(),build_paired_microgroove_geometry()
        for branch in ("flat","grooved"):
            for key in first[branch]["network"].keys():
                np.testing.assert_array_equal(first[branch]["network"][key],second[branch]["network"][key])
        for key in ("pore.coords","pore.diameter","throat.conns","throat.diameter"):
            self.assertFalse(np.shares_memory(first["flat"]["network"][key],first["grooved"]["network"][key]))
        before=first["flat"]["network"]["pore.diameter"].copy()
        first["grooved"]["network"]["pore.diameter"][0]*=2
        np.testing.assert_array_equal(first["flat"]["network"]["pore.diameter"],before)
        np.testing.assert_array_equal(second["flat"]["network"]["pore.diameter"],before)

    def test_main_workflow_1200um_and_disabled_extension_remain_independent(self):
        config_path=ROOT/"configs/main_simulation_config.json"
        notebook_path=ROOT/"structured_openpnm_workflow.ipynb"
        original_config,original_notebook=config_path.read_bytes(),notebook_path.read_bytes()
        cfg=load_main_config(config_path);geometry=build_geometry(cfg);setup=numerical_setup(cfg,geometry)
        before=create_network(cfg,geometry,setup)
        build_paired_microgroove_geometry()
        after=create_network(cfg,geometry,setup)
        self.assertAlmostEqual(setup["lx_m"],1200e-6,places=15)
        self.assertEqual((before["network"].Np,before["network"].Nt),(7200,20220))
        for key in before["network"].keys():
            np.testing.assert_array_equal(before["network"][key],after["network"][key])
        disabled=add_bpp_microgrooves(before,{"enabled":False})
        self.assertIs(disabled,before)
        self.assertAlmostEqual(disabled["meta"]["resolved_geometry"]["lx_m"],1200e-6,places=15)
        self.assertEqual(config_path.read_bytes(),original_config)
        self.assertEqual(notebook_path.read_bytes(),original_notebook)

    def test_three_workflow_modes_route_plots_without_inventing_flat_grooves(self):
        plotting="openpnm_project.plotting.bpp_microgroove_geometry."
        from pathlib import Path
        with patch(plotting+"plot_flat_rib_geometry",return_value=["flat-a.png","flat-b.png"]) as flat_plot, \
             patch(plotting+"plot_microgroove_geometry",return_value=["grooved.png"]) as groove_plot, \
             patch(plotting+"plot_paired_microgroove_geometry",return_value=Path("paired.png")) as pair_plot:
            flat=run_geometry_workflow(mode="flat")
            self.assertEqual(flat["figure_paths"],["flat-a.png","flat-b.png"])
            self.assertFalse(flat["enabled"]);groove_plot.assert_not_called();pair_plot.assert_not_called()
            flat_plot.reset_mock()
            grooved=run_geometry_workflow(mode="grooved")
            self.assertEqual(grooved["figure_paths"],["grooved.png"])
            flat_plot.assert_not_called();pair_plot.assert_not_called()
            paired=run_geometry_workflow(mode="paired")
            self.assertEqual(paired["figure_paths"],["flat-a.png","flat-b.png","grooved.png","paired.png"])
            self.assertEqual(paired["paired_report"]["status"],"PASS")
        with self.assertRaises(ValueError):
            run_geometry_workflow(mode="invalid")
        with self.assertRaises(ValueError):
            run_geometry_workflow(mode="paired",enabled=False)

    def test_paired_3d_plot_has_identical_cameras_markers_and_limits(self):
        import matplotlib.pyplot as plt
        from openpnm_project.plotting.bpp_microgroove_geometry import plot_paired_microgroove_geometry
        pair=build_paired_microgroove_geometry()
        before={k:pair["flat"]["network"][k].copy() for k in pair["flat"]["network"].keys()}
        def inspect(fig,path):
            a,b=fig.axes
            self.assertEqual((a.elev,a.azim),(b.elev,b.azim))
            self.assertEqual(a.get_xlim(),b.get_xlim());self.assertEqual(a.get_ylim(),b.get_ylim());self.assertEqual(a.get_zlim(),b.get_zlim())
            np.testing.assert_array_equal(a.get_box_aspect(),b.get_box_aspect())
            # Both use the first shared GDL scatter collection after its throat lines.
            for left,right in zip(a.collections[1]._offsets3d,b.collections[1]._offsets3d):
                np.testing.assert_array_equal(left,right)
            np.testing.assert_array_equal(a.collections[1].get_sizes(),b.collections[1].get_sizes())
            np.testing.assert_array_equal(a.collections[1].get_facecolors(),b.collections[1].get_facecolors())
            self.assertEqual(a.collections[1].get_alpha(),b.collections[1].get_alpha())
            self.assertEqual(path.name,"00c_flat_vs_grooved_3d.png")
            plt.close(fig)
        with patch("openpnm_project.plotting.bpp_microgroove_geometry._save",side_effect=inspect):
            plot_paired_microgroove_geometry(pair,ROOT/"outputs/structured_main/manual_reference_case/micro_groove")
        for key,array in before.items():
            np.testing.assert_array_equal(pair["flat"]["network"][key],array)

    def test_original_GDL_arrays_and_input_bundle_are_never_modified(self):
        old=self.base["network"];pn=self.bundle["network"]
        self.assertIsNot(old,pn)
        self.assertEqual((old.Np,old.Nt),(1920,5216))
        for key in old.keys():
            np.testing.assert_array_equal(pn[key][:len(old[key])],old[key])
        again=create_network(self.bundle["gdl_config"],self.base["meta"]["geometry"],
            numerical_setup(self.bundle["gdl_config"],self.base["meta"]["geometry"]))
        for key in old.keys():
            np.testing.assert_array_equal(old[key],again["network"][key])

    def test_exact_rectangular_volume_and_no_throat_or_mouth_storage(self):
        self.assertAlmostEqual(self.report["groove_volume_nl"],3.072,places=12)
        np.testing.assert_allclose(self.report["volume_per_groove_nl"],[1.536,1.536])
        np.testing.assert_allclose([s["volume_m3"]*1e12 for s in self.data["segments"]],.0512)
        pn=self.bundle["network"]
        self.assertTrue(np.all(pn["throat.volume"][self.base["network"].Nt:]==0))
        self.assertTrue(np.all(pn["pore.volume"][pn["pore.channel_mouth"]]==0))

    def test_exact_volume_and_area_for_size_variations(self):
        rows=geometry_variation_checks(self.bundle)
        for row,volume,area,layout in zip(rows[:3],[3.072,6.912,12.288],[115200,96000,76800],
                 [[70,40,100,40,70],[50,60,100,60,50],[30,80,100,80,30]]):
            self.assertEqual(row["status"],"PASS")
            self.assertAlmostEqual(row["volume_nl"],volume,places=11)
            self.assertAlmostEqual(row["flat_rib_area_um2"],area,places=7)
            np.testing.assert_allclose(row["axial_layout_um"],layout)

    def test_segment_refinement_preserves_volume_footprint_and_mouth_positions(self):
        rows=geometry_variation_checks(self.bundle)[3:]
        reference=rows[0]
        for row,n in zip(rows,[15,30,60]):
            self.assertEqual(row["status"],"PASS")
            self.assertEqual(row["actual_segments_per_groove"],n)
            self.assertAlmostEqual(row["volume_nl"],3.072,places=11)
            self.assertEqual(row["footprint_m2"],reference["footprint_m2"])
            np.testing.assert_array_equal(row["mouth_coordinates_m"],reference["mouth_coordinates_m"])

    def test_projected_surface_partition_and_multiple_segment_overlap(self):
        m=self.data["mapping"]
        np.testing.assert_allclose(m["area_channel_m2"]+m["area_flat_rib_m2"]+m["area_groove_m2"],m["area_total_m2"],rtol=1e-12,atol=1e-20)
        pairs=[(r["gdl_pore_id"],r["groove_pore_id"]) for r in m["connections"]]
        self.assertEqual(len(pairs),len(set(pairs)))
        counts=np.unique([p[0] for p in pairs],return_counts=True)[1]
        self.assertGreater(counts.max(),1)
        self.assertAlmostEqual(self.report["area_GDL_top_m2"]*1e12,384000,places=7)
        self.assertAlmostEqual(self.report["area_channel_m2"]*1e12,230400,places=7)
        self.assertAlmostEqual(self.report["area_groove_m2"]*1e12,38400,places=7)
        self.assertAlmostEqual(self.report["area_roof_m2"]*1e12,38400,places=7)
        self.assertAlmostEqual(self.report["area_sidewalls_m2"]*1e12,153600,places=7)

    def test_interface_kernel_accepts_external_control_rectangles_not_diameter(self):
        segments=[{"pore_id":8,"groove_id":0,"segment_index":0,"footprint_xy_m":[0,1,0,.5]},
                  {"pore_id":9,"groove_id":0,"segment_index":1,"footprint_xy_m":[0,1,.5,1]}]
        result=map_gdl_groove_interfaces([42],[[0,1,0,1]],segments,rib_start_m=0,rib_end_m=1)
        self.assertEqual(len(result["connections"]),2)
        self.assertEqual(sum(r["overlap_area_m2"] for r in result["connections"]),1.)
        _,areas=rectangle_overlap([[0,1,0,1]],[1,2,0,1])
        self.assertEqual(areas[0],0.)

    def test_physical_channel_mouths_and_z_position(self):
        for gid in (0,1):
            mouths=[m for m in self.data["mouths"] if m["groove_id"]==gid]
            self.assertEqual([m["channel_region"] for m in mouths],["channel_left","channel_right"])
            np.testing.assert_allclose(np.array([m["coords_m"] for m in mouths])[:,1:]*1e6,[[360,360],[840,360]])
        self.assertTrue(np.all(self.bundle["network"]["pore.coords"][self.bundle["network"]["pore.microgroove"],2]>320e-6))

    def test_invalid_geometry_rejected_and_material_constraint_explicit(self):
        geometry=self.base["meta"]["geometry"]
        for change in ({"angle_deg":45},{"groove_count":3},{"groove_width_m":120e-6},
                       {"groove_depth_m":-1},{"target_segment_length_m":0},
                       {"groove_width_m":float("nan")},{"connect_both_channels":False},
                       {"bpp_material_depth_m":60e-6}):
            with self.subTest(change=change),self.assertRaises(ValueError):
                groove_layout({**self.data["settings"],**change},geometry)
        self.assertTrue(any("machining thickness" in s for s in self.report["warnings"]))
        trial=add_bpp_microgrooves(self.base,{**self.data["settings"],"groove_depth_m":120e-6})
        self.assertTrue(any("exceeds nominal rib_height" in s for s in verify_microgroove_geometry(trial)["warnings"]))

    def test_no_phases_new_models_or_transport_assumptions(self):
        pn=self.bundle["network"]
        self.assertFalse(pn.project.phases);self.assertFalse(pn.project.algorithms)
        # OpenPNM Network installs these two deferred topology helpers itself.
        self.assertEqual(set(pn.models),{"pore.coordination_number@all","throat.spacing@all"})
        for name in pn.keys():
            self.assertNotIn("conductance",name)
            self.assertNotIn("occupancy",name)
            self.assertNotIn("entry_pressure",name)
        self.assertTrue(np.all(np.isnan(pn["pore.diameter"][self.base["network"].Np:])))
        self.assertTrue(np.all(np.isnan(pn["throat.diameter"][self.base["network"].Nt:])))

    def test_verification_detects_duplicate_connection(self):
        trial=add_bpp_microgrooves(self.base,self.data["settings"])
        pn=trial["network"]
        pn["throat.conns"][-1]=pn["throat.conns"][-2]
        report=verify_microgroove_geometry(trial)
        self.assertEqual(report["checks"]["no_duplicate_connections"],"FAIL")
        self.assertEqual(report["status"],"FAIL")

    def test_notebook_only_calls_optional_geometry_entry_point(self):
        notebook=json.loads((ROOT/"structured_bpp_microgroove_workflow.ipynb").read_text(encoding="utf-8"))
        code="\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="code")
        compile(code,"G1 notebook","exec")
        self.assertIn("run_geometry_workflow",code)
        for forbidden in ("run_main_case", "solve_heat", "solve_vapor", "InvasionPercolation", "setup_case"):
            self.assertNotIn(forbidden,code)

    def test_exported_geometry_matches_actual_nodes_connections_and_areas(self):
        exported=export_geometry(self.bundle)
        folder=exported["output_dir"]
        self.assertEqual(folder,ROOT/"outputs/structured_main/manual_reference_case/micro_groove")
        def rows(name):
            with (folder/name).open(encoding="utf-8",newline="") as stream:
                return list(csv.DictReader(stream))
        pores=rows("groove_pores.csv")
        interfaces=rows("gdl_groove_interface.csv")
        connections=rows("groove_connections.csv")
        mouths=rows("channel_mouths.csv")
        self.assertEqual((len(pores),len(interfaces),len(connections),len(mouths)),(60,144,206,4))
        self.assertAlmostEqual(sum(float(r["volume_m3"]) for r in pores)*1e12,3.072,places=11)
        self.assertAlmostEqual(sum(float(r["overlap_area_m2"]) for r in interfaces)*1e12,38400,places=7)
        for row in pores+mouths:
            np.testing.assert_array_equal([float(row[k]) for k in ("x_m","y_m","z_m")],
                                          self.bundle["network"]["pore.coords"][int(row["pore_id"])])
        for row in connections:
            np.testing.assert_array_equal([int(row["pore_i"]),int(row["pore_j"])],
                                          self.bundle["network"]["throat.conns"][int(row["throat_id"])])
        self.assertEqual(json.loads((folder/"geometry_verification.json").read_text())["status"],"PASS")

    def test_reference_style_sections_are_plot_only_with_future_BC_labels(self):
        import matplotlib.pyplot as plt
        from openpnm_project.plotting.bpp_microgroove_geometry import plot_microgroove_geometry_and_boundary_locations
        pn=self.bundle["network"]
        before={k:pn[k].copy() for k in pn.keys()}
        captured=[]
        def inspect(fig,path):
            a,b=fig.axes
            np.testing.assert_allclose(a.get_xlim(),[0,1200])
            np.testing.assert_allclose(b.get_xlim(),[0,320])
            np.testing.assert_allclose(a.get_ylim(),b.get_ylim())
            # GDL, two channels, BPP, and the added open cavity (y-z).
            self.assertEqual(len(a.patches),5)
            np.testing.assert_allclose([a.patches[-1].get_x(),a.patches[-1].get_y(),
                a.patches[-1].get_width(),a.patches[-1].get_height()],[360,320,480,80])
            # GDL, BPP, and both finite-width cavities (x-z).
            self.assertEqual(len(b.patches),4)
            np.testing.assert_allclose([[p.get_x(),p.get_width(),p.get_height()] for p in b.patches[-2:]],
                                       [[70,40,80],[210,40,80]])
            self.assertIn("no boundary conditions applied",fig._suptitle.get_text())
            self.assertTrue(any("Future coupling locations only" in t.get_text() for t in fig.texts))
            captured.append(path.name)
            plt.close(fig)
        with patch("openpnm_project.plotting.bpp_microgroove_geometry._save",side_effect=inspect):
            path=plot_microgroove_geometry_and_boundary_locations(self.bundle,
                ROOT/"outputs/structured_main/manual_reference_case/micro_groove")
        self.assertEqual(captured,["01_Model_Geometry_and_Boundary_Conditions.png"])
        self.assertEqual(path.name,captured[0])
        for key,array in before.items():
            np.testing.assert_array_equal(pn[key],array)


if __name__=="__main__":
    unittest.main()
