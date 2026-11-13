"""G2c T01–T22, on actual native Fourier solutions; no forbidden physics."""
from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import bpp_microgroove_g2c as d
from openpnm_project.plotting.bpp_microgroove_g2c import plot_g2c, FIGURES


class TestMicrogrooveG2c(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.projects=set(op.Workspace());cls.counts={}
        cls.guard=d.thermal_only(cls.counts);cls.guard.__enter__()
        cls.addClassCleanup(cls.guard.__exit__,None,None,None)
        cls.e=d.run_experiment();cls.r=cls.e["results"];cls.v=cls.e["verification"]

    @classmethod
    def tearDownClass(cls):
        for name in list(op.Workspace()):
            if name not in cls.projects:op.Workspace().close_project(op.Workspace()[name])

    def test_T01_production_full_field_rise_and_BCs(self):
        p=self.v["production_reference"]
        self.assertEqual(p["status"],"PASS");self.assertEqual(p["pore_count"],1920)
        self.assertTrue(all(p["checks"].values()))
        self.assertEqual(p["temperature_comparison"]["max_absolute_temperature_difference_K"],0.)

    def test_T02_array_exact_original_5216_GDL_conductances(self):
        a=self.r["H0_Flat"]["arrays"]
        self.assertEqual(a["thermal_conductance_W_per_K"].size,5216)
        for r in self.e["all_results"]:
            b=r["arrays"];np.testing.assert_array_equal(a["thermal_conductance_W_per_K"],b["thermal_conductance_W_per_K"][b["throat_gdl"]])
            np.testing.assert_array_equal(a["coords"],b["coords"][b["pore_gdl"]])
            np.testing.assert_array_equal(a["pore_volume_m3"],b["pore_volume_m3"][b["pore_gdl"]])

    def test_T03_240_bottom_sources_and_shared_j_eta(self):
        for r in self.r.values():
            a=r["arrays"];mask=a["pore_bottom_source"];s=r["summary"];p=r["metadata"]["operating_point"]
            self.assertEqual(mask.sum(),240)
            self.assertTrue(np.all(a["pore_heat_input_W"][~mask]==0))
            self.assertTrue(np.all(a["pore_heat_input_W"][mask]>0))
            expected=p["current_density_a_per_m2"]*p["overpotential_v"]*s["CL_area_m2"]
            self.assertAlmostEqual(s["heat_input_W"],expected,delta=d.TOL.energy_balance_absolute_w)
            np.testing.assert_allclose(a["pore_heat_input_W"][mask],expected/240,rtol=d.TOL.regression_relative)

    def test_T04_full_partial_classification_and_area_budget(self):
        for name,r in self.r.items():
            audit=r["contact_audit"];a=r["arrays"]
            self.assertEqual((audit["full_rib_pore_count"],audit["partial_rib_pore_count"]),(96,0) if name=="H0_Flat" else (48,48))
            self.assertTrue(audit["area_budget_pass"]);self.assertTrue(audit["partial_conductance_formula_array_exact"])
            if name!="H0_Flat":
                np.testing.assert_allclose([audit["rib_area_m2"],audit["groove_projected_area_m2"],audit["remaining_flat_area_m2"]],
                    [1.536e-7,3.84e-8,1.152e-7],rtol=d.TOL.geometry_area_relative,atol=d.TOL.geometry_area_absolute_m2)
                self.assertFalse(np.any(a["pore_full_rib_Dirichlet"]&a["pore_partial_flat_contact"]))

    def test_T05_no_conflicting_BCs_or_channel_mouth_temperature(self):
        for r in self.e["all_results"]:
            a=r["arrays"];value=np.isfinite(a["pore_value_BC_K"]);rate=np.isfinite(a["pore_rate_BC_W"])
            reservoirs=sum(a[k+"_conductance_W_per_K"] for k in ("g2a_roof","g2a_sidewalls","g2a_partial_flat"))>0
            self.assertFalse(np.any(value&rate));self.assertFalse(np.any(reservoirs&(value|rate)))
            self.assertFalse(np.any(value&(a["pore_groove"]|a["pore_channel_mouth"]|a["pore_channel_GDL"])))
            self.assertFalse(np.any(reservoirs&(a["pore_channel_mouth"]|a["pore_channel_GDL"])))

    def test_T06_global_signed_external_energy_balance(self):
        for r in self.e["all_results"]:
            s=r["summary"];res=s["heat_input_W"]-s["full_rib_removal_W"]-s["partial_flat_removal_W"]-s["roof_removal_W"]-s["sidewalls_removal_W"]
            self.assertEqual(s["energy_residual_W"],res)
            self.assertLessEqual(abs(res),d.energy_tolerance(s["heat_input_W"]))
            self.assertEqual(s["energy_residual_normalized"],abs(res)/max(abs(s["heat_input_W"]),d.TOL.energy_balance_absolute_w))

    def test_T07_independent_groove_conservation_and_adiabatic_mouths(self):
        for r in self.e["all_results"]:
            for b in r["groove_budgets"]:
                res=b["GDL_to_groove_W"]-b["roof_W"]-b["sidewalls_W"]-b["left_mouth_outward_W"]-b["right_mouth_outward_W"]
                self.assertEqual(res,b["energy_residual_W"])
                self.assertLessEqual(abs(res),r["summary"]["energy_tolerance_W"])
                self.assertLessEqual(abs(b["left_mouth_outward_W"]),d.TOL.energy_balance_absolute_w)
                self.assertLessEqual(abs(b["right_mouth_outward_W"]),d.TOL.energy_balance_absolute_w)

    def test_T08_exact_closed_interface_does_not_restore_flat_contact(self):
        a=self.r["H1_NoInterface"]["arrays"];mask=a["throat_gdl_groove_interface"]
        self.assertTrue(np.all(a["thermal_conductance_W_per_K"][mask]==0))
        self.assertTrue(np.all(a["signed_throat_heat_0_to_1_W"][mask]==0))
        self.assertEqual(a["pore_full_rib_Dirichlet"].sum(),48)
        self.assertGreater(a["g2a_roof_conductance_W_per_K"].sum(),0)
        self.assertGreater(a["g2a_sidewalls_conductance_W_per_K"].sum(),0)
        self.assertTrue(all(self.v["negative_control"].values()))

    def test_T09_only_interface_conductance_changes_with_thermal_fraction(self):
        primary=self.r["H4_Thermal100"]["arrays"];mask=primary["throat_gdl_groove_interface"]
        for name,r in list(self.r.items())[1:]:
            a=r["arrays"];fraction=r["summary"]["thermal_interface_area_fraction"]
            np.testing.assert_allclose(a["thermal_conductance_W_per_K"][mask],primary["thermal_conductance_W_per_K"][mask]*fraction,rtol=d.TOL.geometry_area_relative)
            np.testing.assert_array_equal(a["thermal_conductance_W_per_K"][~mask],primary["thermal_conductance_W_per_K"][~mask])
            np.testing.assert_array_equal(a["vapor_conductance_prepared_inactive"],primary["vapor_conductance_prepared_inactive"])
            self.assertTrue(all(self.v["thermal_fraction_isolation"][name].values()))

    def test_T10_wall_disjoint_volume_allocation_and_physical_area_limits(self):
        for beta,r in self.e["partitions"].items():
            self.assertTrue(self.v["wall_geometry_checks"][str(beta)])
            self.assertEqual(r["metadata"]["parameters"]["wall_status"],"ASSUMED")
            for w in r["metadata"]["wall_rows"]:
                self.assertAlmostEqual((w["roof_allocated_volume_m3"]+w["sidewalls_allocated_volume_m3"])/w["groove_volume_m3"],1.,delta=d.TOL.geometry_area_relative)
                self.assertLessEqual(w["roof_effective_conduction_area_m2"],w["roof_area_m2"]+d.TOL.geometry_area_absolute_m2)
                self.assertLessEqual(w["sidewalls_effective_conduction_area_m2"],w["sidewalls_area_m2"]+d.TOL.geometry_area_absolute_m2)

    def test_T11_face_normal_formula_isolation_and_conservation(self):
        n=self.e["normal"];a=n["arrays"];mask=a["throat_gdl_groove_interface"];conns=a["conns"][mask]
        dz=n["metadata"]["grooves"][0]["z_bottom_m"]-a["coords"][conns[:,0],2]
        kz=n["metadata"]["settings"]["effective_thermal_conductivity_through_plane_w_per_m_k"]
        kg=a["gas_thermal_conductivity_W_per_m_K"][conns[:,1]]
        expected=a["interface_area_m2"][mask]/(dz/kz+a["connection_length_j_m"][mask]/kg)
        np.testing.assert_allclose(a["thermal_conductance_W_per_K"][mask],expected,rtol=d.TOL.geometry_area_relative)
        self.assertTrue(all(self.v["access_model_isolation"].values()))
        self.assertTrue(n["checks"]["global_energy_balance"]);self.assertTrue(n["checks"]["groove_energy_balance"])

    def test_T12_zero_source_both_geometries_uniform_without_clipping(self):
        for key,check in self.v["zero_source_equilibrium"].items():
            self.assertTrue(check["pass"])
            r=self.e["equilibrium"][key];a=r["arrays"]
            self.assertEqual(a["pore_heat_input_W"].sum(),0.)
            self.assertLessEqual(abs(a["signed_throat_heat_0_to_1_W"]).max(),d.TOL.energy_balance_absolute_w)
            self.assertLessEqual(abs(r["summary"]["roof_removal_W"]),d.TOL.energy_balance_absolute_w)
            self.assertLessEqual(abs(r["summary"]["sidewalls_removal_W"]),d.TOL.energy_balance_absolute_w)

    def test_T13_actual_native_isolated_chain_and_raw_heat_sign(self):
        self.assertEqual([r["segments"] for r in self.v["isolated_chain_checks"]],[15,30,60])
        for r in self.v["isolated_chain_checks"]:
            self.assertEqual(r["status"],"PASS");self.assertGreater(r["raw_left_rate_W"],0);self.assertLess(r["raw_right_rate_W"],0)
            self.assertTrue(r["temperature_comparison"]["within_tolerance"])
        self.assertEqual(self.v["partial_reservoir_analytical_check"]["status"],"PASS")

    def test_T14_linear_heat_source_scaling_relative_to_rise_not_350K(self):
        r=self.v["source_linearity"]
        self.assertTrue(r["within_tolerance"]);self.assertTrue(r["external_rates_double"])
        self.assertLess(r["temperature_rise_scale_K"],10.)
        self.assertLessEqual(r["normalized_to_rise_error"],d.TOL.regression_relative)

    def test_T15_actual_15_30_60_solutions_and_rise_normalized_profiles(self):
        self.assertEqual(set(self.e["refinements"]),{15,30,60});self.assertEqual(self.v["refinement"]["status"],"PASS")
        for n,r in self.e["refinements"].items():self.assertEqual(r["arrays"]["pore_groove"].sum(),2*n)
        for r in self.v["refinement"]["comparisons"]:
            self.assertTrue(r["within_tolerance"])
            if r["quantity"].endswith("_K"):self.assertEqual(r["normalization"],"temperature rise above rib")
        for r in self.v["refinement"]["profiles"]:
            self.assertLess(r["temperature_rise_scale_K"],1.)
            self.assertLessEqual(r["maximum_error_relative_to_rise"],.05)

    def test_T16_local_energy_balance_includes_sources_reservoirs_and_reactions(self):
        for r in self.e["all_results"]:
            a=r["arrays"]
            res=a["pore_heat_input_W"]-a["pore_internal_heat_outflow_W"]-a["g2a_roof_removal_W"]-a["g2a_sidewalls_removal_W"]-a["g2a_partial_flat_removal_W"]-a["pore_Dirichlet_removal_W"]
            np.testing.assert_allclose(res,a["pore_residual_W"],rtol=0,atol=d.TOL.energy_balance_absolute_w)
            self.assertLessEqual(abs(res).max(),r["summary"]["energy_tolerance_W"])
            np.testing.assert_allclose(a["pore_raw_OpenPNM_rate_W"],a["pore_internal_heat_outflow_W"],rtol=d.TOL.result_comparison_relative,atol=d.TOL.energy_balance_absolute_w)

    def test_T17_exact_repeatability(self):
        self.assertTrue(all(self.v["repeatability"].values()))

    def test_T18_only_19_Fourier_calls_and_no_other_physics(self):
        self.assertEqual(self.counts["FourierConduction.run"],19)
        self.assertTrue(all(n==0 for key,n in self.counts.items() if key!="FourierConduction.run"))
        for r in self.e["all_results"]:
            self.assertFalse(r["metadata"]["gas_open_fraction_active"])
            self.assertFalse(r["metadata"]["conductivity_iteration_active"])
            self.assertFalse(r["metadata"]["latent_heat_active"])
            self.assertFalse(r["metadata"]["settings"]["channel_convection_active"])
            self.assertFalse(r["metadata"]["settings"]["gdl_bpp_contact_resistance_active"])

    def test_T19_completed_existing_G2a_G2b_regressions(self):
        evidence=d.regression_evidence()
        for name in ("g2a_regression_results.txt","g2b_regression_results.txt","g2b_case_labels_regression_results.txt"):
            self.assertEqual(evidence[name]["status"],"PASS",name)
        self.assertEqual(evidence["g2a_regression_results.txt"]["test_count"],11)
        self.assertEqual(evidence["g2b_regression_results.txt"]["test_count"],17)

    def test_T20_completed_network_reduced_and_advanced_regressions(self):
        evidence=d.regression_evidence()
        for name,count in (("network_regression_results.txt",7),("advanced_regression_results.txt",1)):
            self.assertEqual(evidence[name]["status"],"PASS");self.assertEqual(evidence[name]["test_count"],count)

    def test_T21_production_main_config_and_all_previous_outputs_unchanged(self):
        baseline=json.loads((d.OUTPUT/"pre_implementation_SHA256.json").read_text(encoding="utf-8"))
        allowed={"structured_bpp_microgroove_workflow.ipynb","tests\\test_bpp_microgroove_g2a.py"}
        for rel,expected in baseline.items():
            if rel in allowed:continue
            self.assertEqual(hashlib.sha256((d.ROOT/rel).read_bytes()).hexdigest(),expected,rel)
        nb=json.loads((d.ROOT/"structured_bpp_microgroove_workflow.ipynb").read_text(encoding="utf-8"))
        old=json.loads((d.OUTPUT/"original_notebook_snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(old["cells"],nb["cells"][:len(old["cells"])])
        self.assertEqual(old["metadata"],nb["metadata"])
        code="\n".join("".join(c["source"]) for c in nb["cells"][len(old["cells"]):] if c["cell_type"]=="code")
        self.assertIn("RUN_G2C_THERMAL = False",code)
        self.assertIn("if RUN_G2C_THERMAL:",code)

    def test_T22_export_validity_and_solver_free_nonmutating_plotting(self):
        scratch=d.ROOT/"tmp"/"g2c_export_tests"/uuid4().hex;scratch.mkdir(parents=True)
        before={f"{r['name']}/{k}":hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for r in self.e["all_results"] for k,v in r["arrays"].items()}
        summaries=deepcopy([r["summary"] for r in self.e["all_results"]])
        try:
            d.export_results(self.e,scratch)
            with patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError("Plotting called heat solver")):
                paths=plot_g2c(self.e,scratch)
            self.assertEqual([p.name for p in paths],list(FIGURES))
            for p in paths:self.assertEqual(p.read_bytes()[:8],b"\x89PNG\r\n\x1a\n")
            for name in self.r:
                with np.load(scratch/(name+"_thermal_solution.npz"),allow_pickle=False) as archive:
                    for key,value in self.r[name]["arrays"].items():np.testing.assert_array_equal(value,archive[key])
                    metadata=json.loads(str(archive["metadata_json"]));self.assertIn("units",metadata);self.assertEqual(metadata["summary"]["case"],name)
            for filename in ("g2c_case_summary.csv","g2c_energy_balance.csv","g2c_groove_energy_balance.csv","g2c_boundary_heat_fluxes.csv","g2c_local_residuals.csv",
                "g2c_thermal_interface_sensitivity.csv","g2c_wall_partition_sensitivity.csv","g2c_interface_access_model_comparison.csv","g2c_segmentation_convergence.csv",
                "g2c_contact_area_audit.json","g2c_assumptions.json","g2c_production_reference_comparison.json"):
                self.assertTrue((scratch/filename).is_file(),filename)
        finally:
            for p in scratch.iterdir():p.unlink()
            scratch.rmdir()
        self.assertEqual(before,{f"{r['name']}/{k}":hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for r in self.e["all_results"] for k,v in r["arrays"].items()})
        self.assertEqual(summaries,[r["summary"] for r in self.e["all_results"]])


if __name__=="__main__":unittest.main()
