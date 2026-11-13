"""G1.2 tests: geometry/specification only; all OpenPNM .run methods forbidden."""
from contextlib import ExitStack
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import openpnm as op

from openpnm_project.geometry.bpp_microgrooves import ROOT, OUTPUT_RELATIVE, build_paired_microgroove_geometry, groove_layout
from openpnm_project.diagnostics.bpp_microgroove_geometry import run_geometry_workflow
from openpnm_project.diagnostics.bpp_microgroove_readiness import (
    READINESS_RELATIVE, PRODUCTION_FILES, run_microgroove_readiness, validate_mouth_geometry,
    bpp_feasibility, validate_interface_geometry, connection_inventory, physics_eligibility,
    require_physics_eligibility, require_transport_ready, validate_transport_readiness,
    surface_fractions, g2_mode_contract, g2_validation_plan, verify_saved_regressions,
)


class TestBPPMicrogrooveReadiness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack=ExitStack()
        cls.addClassCleanup(cls.stack.close)
        cls.forbidden=[]
        for name in ("FickianDiffusion","FourierConduction","StokesFlow","InvasionPercolation","Drainage"):
            cls.forbidden.append(cls.stack.enter_context(patch.object(getattr(op.algorithms,name),"run",
                side_effect=AssertionError(f"{name}.run forbidden in G1.2"))))
        cls.pair=build_paired_microgroove_geometry()
        cls.b=cls.pair["grooved"]
        cls.result=run_microgroove_readiness(pair=cls.pair,write_outputs=False)

    def test_all_55_acceptance_checks_have_explicit_status_and_no_G2_claim(self):
        summary=self.result["summary"]
        self.assertEqual(len(summary["checks"]),55)
        for category in "BCDEF":
            self.assertEqual(summary["categories"][category]["status"],"PASS")
        for category in "CDEF":
            self.assertEqual(summary["categories"][category]["transport_validation"],"PENDING_G2")
        self.assertFalse(summary["transport_ready"])
        self.assertFalse(summary["G2_transport_validated"])
        self.assertFalse(summary["solvers_executed"])
        expected=self.result["summary"]["regression_evidence"]["status"]=="PASS"
        self.assertEqual(summary["G2_IMPLEMENTATION_READY"],expected)

    def test_paired_identity_and_projected_source_area_do_not_include_walls(self):
        self.assertTrue(all(self.result["paired_identity"]["GDL_array_equality"].values()))
        self.assertEqual(len(self.result["paired_identity"]["GDL_array_equality"]),len(self.pair["flat"]["network"].keys()))
        rows=self.result["summary"]["checks"]["A06 CL_projected_area_identical"]["details"]
        for row in rows:
            for key in ("water_projected_area_m2","heat_projected_area_m2","bottom_control_area_sum_m2"):
                self.assertAlmostEqual(row[key],320e-6*1200e-6,places=19)
            self.assertEqual(row["bottom_pore_count"],240)

    def test_all_three_mouth_sizes_use_actual_channel_height(self):
        rows=self.result["mouth_rows"]
        for row,internal,exposed in zip(rows[::4],[3200,7200,12800],[3200,6000,8000]):
            self.assertAlmostEqual(row["internal_cross_section_area_m2"]*1e12,internal,places=8)
            self.assertAlmostEqual(row["exposed_opening_area_m2"]*1e12,exposed,places=8)
            self.assertEqual(row["channel_height_m"],self.b["meta"]["geometry"]["channel_height_m"])
        geometry={**self.b["meta"]["geometry"],"channel_height_m":60e-6}
        other=validate_mouth_geometry(self.b["microgrooves"]["grooves"],geometry)
        self.assertAlmostEqual(other[0]["exposed_opening_area_m2"]*1e12,2400,places=8)
        self.assertEqual(other[0]["exposure"],"partially_exposed")

    def test_mouth_full_centroid_preserved_separate_exposed_centroid(self):
        row=self.result["mouth_rows"][4]
        self.assertAlmostEqual(row["connector_z_m"]*1e6,380.)
        self.assertAlmostEqual(row["exposed_centroid_z_m"]*1e6,370.)
        for m in self.b["microgrooves"]["mouths"]:
            np.testing.assert_array_equal(self.b["network"]["pore.coords"][m["pore_id"]],m["coords_m"])
        with self.assertRaisesRegex(ValueError,"non-aligned"):
            validate_mouth_geometry(self.b["microgrooves"]["grooves"],self.b["meta"]["geometry"],channel_bottom_z_m=321e-6)

    def test_material_and_required_roof_are_not_invented(self):
        settings=self.b["microgrooves"]["settings"]
        unknown=bpp_feasibility(settings)
        self.assertEqual(unknown["status"],"NOT_VERIFIED")
        self.assertIsNone(unknown["available_BPP_material_depth_m"])
        self.assertIsNone(unknown["required_remaining_roof_thickness_m"])
        enough=bpp_feasibility({**settings,"bpp_material_depth_m":120e-6,"minimum_roof_thickness_m":30e-6})
        self.assertEqual(enough["status"],"PASS")
        self.assertEqual(bpp_feasibility({**settings,"bpp_material_depth_m":100e-6,"minimum_roof_thickness_m":30e-6})["status"],"FAIL")
        self.assertEqual(bpp_feasibility({**settings,"bpp_material_depth_m":120e-6})["status"],"NOT_VERIFIED")
        with self.assertRaises(ValueError):bpp_feasibility({**settings,"minimum_roof_thickness_m":-1})

    def test_effective_open_area_unresolved_is_not_zero_or_ideal_open(self):
        r=self.result["interface"]
        self.assertEqual((r["overlap_connection_count"],r["distinct_GDL_surface_pores"]),(144,48))
        self.assertAlmostEqual(r["total_projected_overlap_area_m2"]*1e12,38400,places=8)
        self.assertIsNone(r["total_effective_gas_open_area_m2"])
        self.assertTrue(all(row["effective_gas_open_area_m2"] is None and row["gas_open_area_status"]=="unresolved" for row in r["rows"]))
        self.assertIn(1.,r["G2_sensitivity_candidates"]["fractions"])

    def test_explicit_effective_fraction_scalar_array_and_ideal_upper_bound(self):
        for fraction in (0.,.25,1.,np.linspace(0,1,144)):
            r=validate_interface_geometry(self.b,open_fraction=fraction,assumption_label="G2 sensitivity assumption; not measured")
            self.assertTrue(all(check["status"]=="PASS" for check in r["checks"].values()))
            for row,f in zip(r["rows"],np.broadcast_to(fraction,(144,))):
                self.assertAlmostEqual(row["effective_gas_open_area_m2"],f*row["geometric_overlap_area_m2"],places=22)
                self.assertEqual(row["gas_open_area_status"],"assumed_effective_parameter")
        for fraction in (-.1,1.01,float("nan"),[.5,.5]):
            with self.assertRaises(ValueError):
                validate_interface_geometry(self.b,open_fraction=fraction,assumption_label="test")
        with self.assertRaises(ValueError):validate_interface_geometry(self.b,open_fraction=.5)

    def test_duplicated_overlap_fails_budget_instead_of_counting_twice(self):
        b={**self.b,"microgrooves":deepcopy(self.b["microgrooves"])}
        b["microgrooves"]["mapping"]["connections"].append(deepcopy(b["microgrooves"]["mapping"]["connections"][0]))
        r=validate_interface_geometry(b)
        for code in ("C02 overlap_area_not_duplicated","C03 total_groove_footprint_conserved",
                     "C04 per_GDL_pore_area_budget_valid","C05 per_groove_segment_area_budget_valid"):
            self.assertEqual(r["checks"][code]["status"],"FAIL")

    def test_open_area_budget_is_invariant_under_segment_refinement(self):
        for count in (15,30,60):
            pair=build_paired_microgroove_geometry(overrides={"target_segment_length_m":480e-6/count})
            r=validate_interface_geometry(pair["grooved"],open_fraction=.4,assumption_label="refinement sensitivity only")
            self.assertTrue(all(v["status"]=="PASS" for v in r["checks"].values()))
            self.assertAlmostEqual(r["total_projected_overlap_area_m2"]*1e12,38400,places=8)
            self.assertAlmostEqual(r["total_effective_gas_open_area_m2"]*1e12,15360,places=8)

    def test_connection_inventory_complete_disjoint_and_endpoint_consistent(self):
        inventory=self.result["inventory"]
        self.assertTrue(inventory["complete"] and inventory["disjoint"] and inventory["endpoints_consistent"])
        self.assertEqual([r["throat_count"] for r in inventory["rows"]],[5216,58,144,4])
        pn=self.b["network"]
        with patch.dict(pn,{"throat.gdl":np.ones(pn.Nt,dtype=bool)}):
            self.assertFalse(connection_inventory(self.b)["disjoint"])
            self.assertFalse(connection_inventory(self.b)["endpoints_consistent"])

    def test_G1_transport_guard_for_all_requested_calculations(self):
        for mode in ("vapor","thermal","coupled"):
            self.assertFalse(validate_transport_readiness(self.b,mode)["transport_ready"])
            with self.assertRaisesRegex(RuntimeError,"transport_ready=false"):
                require_transport_ready(self.b,mode)
        with self.assertRaisesRegex(RuntimeError,"G2 is not installed"):
            run_geometry_workflow(mode="grooved",requested_calculation="vapor")
        with self.assertRaisesRegex(RuntimeError,"G2 is not installed"):
            run_geometry_workflow(mode="flat",requested_calculation="thermal")

    def test_added_nodes_excluded_from_every_GDL_physics_region(self):
        n=self.b["microgrooves"]["original_gdl_pore_count"]
        masks=physics_eligibility(self.b)
        self.assertEqual(masks["CL_water_source"].sum(),240)
        for name,mask in masks.items():
            self.assertFalse(mask[n:].any())
            with self.assertRaises(ValueError):require_physics_eligibility(self.b,[n],name)
            allowed=np.flatnonzero(mask)
            self.assertTrue(require_physics_eligibility(self.b,[int(allowed[0])],name))
        for bad in ([.5],[-1],[self.b["network"].Np],[float("nan")]):
            with self.assertRaises(ValueError):require_physics_eligibility(self.b,bad,"GDL_latent_heat")

    def test_partial_thermal_cells_are_not_full_Dirichlet(self):
        result=self.result["thermal"]
        classes=result["surface_fractions"]["class_counts"]
        self.assertEqual(classes,{"fully_flat_rib":48,"partially_flat_rib":48,"fully_groove_exposed":0,"channel_facing":144,"mixed_channel_groove":0})
        for row in result["surface_fractions"]["rows"]:
            self.assertAlmostEqual(row["flat_rib_fraction"]+row["groove_fraction"]+row["channel_fraction"],1.)
            if row["classification"]=="partially_flat_rib":self.assertFalse(row["full_pore_rib_Dirichlet_eligible"])
        self.assertIn("Never use",result["mixed_boundary_strategy"]["temperature_is_not_area_scaled"])
        self.assertEqual(result["wall_area_geometry"]["sidewall_to_roof_ratio"],4.)
        self.assertFalse(result["groove_temperature_assigned"])
        self.assertFalse(result["thermal_reservoirs_installed"])

    def test_explicit_reduced_mode_and_engineering_Robin_are_never_mixed(self):
        contract=g2_mode_contract(self.pair)
        self.assertEqual(contract["selected_modes"],{"physics_route":"reduced_aghighi_2017","vapor_formulation":"stagnant_film_log_xb",
            "GDL_conductance":"paper_eq2_eq3","thermal_BC_mode":"paper_rib_dirichlet","vapor_channel_BC_mode":"paper_dirichlet","groove_liquid_evolution":"disabled"})
        self.assertFalse(contract["contact_resistance_active"]);self.assertFalse(contract["channel_thermal_convection_active"])
        self.assertFalse(contract["configuration_applied_to_network"])
        optional=g2_mode_contract(self.pair,selection={"vapor_channel_BC_mode":"engineering_robin"})
        self.assertEqual(optional["selected_modes"]["vapor_channel_BC_mode"],"engineering_robin")
        for bad in ({"thermal_BC_mode":"robin_channel_contact_rib"},{"physics_route":"advanced_persistent_legacy"},
                    {"vapor_formulation":"concentration"},{"unknown":True}):
            with self.assertRaises(ValueError):g2_mode_contract(self.pair,selection=bad)

    def test_future_T_and_V_tests_are_only_specifications(self):
        plan=g2_validation_plan()
        self.assertEqual([r["id"] for r in plan["tests"]],[f"T{i}" for i in range(1,7)]+[f"V{i}" for i in range(1,8)])
        self.assertTrue(all(r["status"]=="PENDING_G2" and r["executed"] is False for r in plan["tests"]))

    def test_missing_regression_artifacts_never_become_PASS(self):
        missing=ROOT/READINESS_RELATIVE/"nonexistent_regression_root"
        r=verify_saved_regressions(missing)
        self.assertEqual(r["status"],"NOT_VERIFIED")
        self.assertFalse(r["solvers_reexecuted"])
        self.assertTrue(all(c["status"]=="NOT_VERIFIED" for c in r["cases"]))

    def test_failed_or_unverified_preflight_cannot_enable_G2_implementation(self):
        failed=run_microgroove_readiness(pair=self.pair,write_outputs=False,
            options={"bpp_material_depth_m":90e-6,"minimum_roof_thickness_m":20e-6})
        self.assertEqual(failed["summary"]["status"],"FAIL")
        self.assertFalse(failed["summary"]["G2_IMPLEMENTATION_READY"])
        self.assertEqual(failed["summary"]["BPP_material_feasibility"][0]["status"],"FAIL")
        with patch("openpnm_project.diagnostics.bpp_microgroove_readiness.verify_saved_regressions",
                   return_value={"status":"NOT_VERIFIED","cases":[],"solvers_reexecuted":False}):
            unknown=run_microgroove_readiness(pair=self.pair,write_outputs=False)
        self.assertEqual(unknown["summary"]["status"],"NOT_VERIFIED")
        self.assertFalse(unknown["summary"]["G2_IMPLEMENTATION_READY"])

    def test_preserves_network_and_existing_G1_files_and_produces_all_outputs(self):
        output=ROOT/OUTPUT_RELATIVE
        old={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}
        before={k:self.b["network"][k].copy() for k in self.b["network"].keys()}
        protected={name:(ROOT/name).read_bytes() for name in PRODUCTION_FILES}
        r=run_microgroove_readiness(pair=self.pair)
        self.assertEqual(r["output_dir"],ROOT/READINESS_RELATIVE)
        names={"readiness_summary.json","paired_gdl_identity.json","groove_mouth_validation.csv","interface_geometry_check.csv",
            "transport_connection_inventory.csv","thermal_boundary_contract.json","vapor_boundary_contract.json","g2_validation_plan.json",
            "implementation_readiness_report.md","02_interface_and_BC_regions.png"}
        self.assertTrue(names.issubset({p.name for p in r["output_dir"].iterdir()}))
        for path,digest in old.items():self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(),digest)
        for key,array in before.items():np.testing.assert_array_equal(self.b["network"][key],array)
        for name,payload in protected.items():self.assertEqual((ROOT/name).read_bytes(),payload)
        summary=json.loads((r["output_dir"]/"readiness_summary.json").read_text(encoding="utf-8"))
        self.assertFalse(summary["transport_ready"]);self.assertFalse(summary["solvers_executed"])
        with (r["output_dir"]/"interface_geometry_check.csv").open(encoding="utf-8",newline="") as stream:
            rows=list(csv.DictReader(stream))
        self.assertTrue(all(row["effective_gas_open_area_m2"]=="" and row["gas_open_area_status"]=="unresolved" for row in rows))
        for run in self.forbidden:run.assert_not_called()

    def test_all_solver_methods_remain_uncalled_and_notebook_has_readiness_entry(self):
        for run in self.forbidden:run.assert_not_called()
        nb=json.loads((ROOT/"structured_bpp_microgroove_workflow.ipynb").read_text(encoding="utf-8"))
        cells=["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for code in cells:compile(code,"G1.2 notebook","exec")
        self.assertTrue(any("RUN_G1_2_READINESS" in code and "run_microgroove_readiness" in code for code in cells))


if __name__=="__main__":unittest.main()
