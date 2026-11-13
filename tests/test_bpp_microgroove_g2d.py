"""G2d D01–D34: actual dry native solves, immutable heat ownership and exports."""
from copy import deepcopy
import hashlib
import json
import runpy
from types import SimpleNamespace
import unittest
import warnings
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import bpp_microgroove_g2d as d
from openpnm_project.plotting.bpp_microgroove_g2d import FIGURES, plot_g2d


class TestMicrogrooveG2d(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.projects=set(op.Workspace());cls.counts={};cls.trace=[]
        cls.guard=d.dry_only(cls.counts,cls.trace);cls.guard.__enter__()
        cls.addClassCleanup(cls.guard.__exit__,None,None,None)
        cls.e=d.run_experiment();cls.r=cls.e["results"];cls.v=cls.e["verification"]

    @classmethod
    def tearDownClass(cls):
        for name in list(op.Workspace()):
            if name not in cls.projects:op.Workspace().close_project(op.Workspace()[name])

    def test_D01_existing_builders_models_and_native_algorithms_reused(self):
        self.assertEqual(d.build_transport_pair.__module__,"openpnm_project.geometry.bpp_microgroove_transport_properties")
        self.assertEqual(d.heat_stage.__name__,"openpnm_project.diagnostics.bpp_microgroove_g2c")
        self.assertEqual(d.vapor_stage.__name__,"openpnm_project.diagnostics.bpp_microgroove_g2b")
        self.assertEqual([t["algorithm"] for t in self.trace[:10]],["FourierConduction","FickianDiffusion"]*5)
        for r in self.e["all_coupled"]:
            settings=r["vapor"]["metadata"]["solver_settings"]
            self.assertEqual(settings["quantity"],"pore.stagnant_gas_log_mole_fraction")
            self.assertEqual(settings["conductance"],d.VAPOR)
            self.assertEqual(r["vapor"]["metadata"]["GDL_conductance_model"],"paper_eq2_eq3")

    def test_D02_same_original_GDL_realization_everywhere(self):
        self.assertTrue(all(all(c.values()) for c in self.v["GDL_geometry_identity"].values()))
        self.assertTrue(all(self.v["prior_G2b_geometry_identity"].values()))
        for name,r in self.r.items():
            a=r["arrays"]
            self.assertEqual(a["pore_gdl"].sum(),1920);self.assertEqual(a["throat_gdl"].sum(),5216)
            self.assertEqual(len(a["coords"]),1920 if name=="C0_Flat" else 1984)
            self.assertEqual(len(a["conns"]),5216 if name=="C0_Flat" else 5422)
            old=self.e["saved_isothermal"][name]["arrays"]
            for key,mask in (("coords","pore_gdl"),("pore_volume_m3","pore_gdl"),("conns","throat_gdl")):
                np.testing.assert_array_equal(a[key][a[mask]],old[key][old[mask]])

    def test_D03_flat_Fourier_reproduces_saved_H0(self):
        ref=self.v["thermal_reference_reproduction"]["C0_Flat"]
        self.assertEqual(ref["status"],"PASS");self.assertTrue(all(ref["array_identity"].values()))
        self.assertEqual(ref["rise_comparison"]["max_absolute_temperature_difference_K"],0.)

    def test_D04_grooved_Fourier_reproduces_saved_H4(self):
        ref=self.v["thermal_reference_reproduction"]["C3_Open50"]
        self.assertEqual(ref["status"],"PASS");self.assertTrue(all(ref["array_identity"].values()))
        self.assertTrue(ref["individual_groove_budgets_match"])
        self.assertEqual(ref["individual_groove_budget_array_exact"],{"0":True,"1":True})
        self.assertEqual(ref["rise_comparison"]["max_absolute_temperature_difference_K"],0.)

    def test_D05_complete_thermal_snapshot_is_readonly_and_owner_unchanged(self):
        for r in self.e["all_coupled"]:
            t=r["thermal"]
            self.assertTrue(r["checks"]["frozen_thermal_owner_unchanged"])
            self.assertTrue(r["checks"]["frozen_energy_balance_unchanged"])
            self.assertEqual(t["owner_SHA256"],d._array_hashes(t["frozen_owner_fields"]))
            for data in (t["arrays"],t["frozen_owner_fields"]):
                self.assertTrue(all(not v.flags.writeable for v in data.values()))
            np.testing.assert_array_equal(t["arrays"]["thermal_conductance_W_per_K"],t["frozen_owner_fields"]["phase__throat.thermal_conductance"])
            # Property evaluation remains frozen at G2c reference T; solved T is nonuniform.
            self.assertEqual(np.ptp(t["arrays"]["property_evaluation_temperature_K"]),0.)
            self.assertGreater(np.ptp(r["arrays"]["vapor_temperature_K"]),0.)

    def test_D06_thermal_BCs_partial_contact_and_wall_reservoirs(self):
        for name,r in self.r.items():
            a=r["thermal"]["arrays"]
            self.assertEqual(a["pore_bottom_source"].sum(),240)
            self.assertEqual((a["pore_full_rib_Dirichlet"].sum(),a["pore_partial_flat_contact"].sum()),(96,0) if name=="C0_Flat" else (48,48))
            value=np.isfinite(a["pore_value_BC_K"]);rate=np.isfinite(a["pore_rate_BC_W"])
            self.assertFalse(np.any(value&rate))
            self.assertFalse(np.any(value&(a["pore_channel_mouth"]|a["pore_channel_GDL"]|a["pore_groove"])))
            if name!="C0_Flat":
                self.assertGreater(a["g2a_partial_flat_conductance_W_per_K"].sum(),0)
                self.assertGreater(a["g2a_roof_conductance_W_per_K"].sum(),0)
                self.assertGreater(a["g2a_sidewalls_conductance_W_per_K"].sum(),0)
                self.assertEqual(r["summary"]["wall_roof_fraction"],1/3)

    def test_D07_full_Fourier_temperature_transferred_and_invalid_input_rejected(self):
        for r in self.e["all_coupled"]:
            np.testing.assert_array_equal(r["arrays"]["fourier_temperature_K"],r["arrays"]["vapor_temperature_K"])
        for bad in ([350.], [350.,np.nan], [350.,0.], [350.,-1.]):
            with self.assertRaisesRegex(ValueError,"positive finite Fourier"):
                d.solve_vapor_case({"network":SimpleNamespace(Np=2)},"invalid",bad)

    def test_D08_shared_local_diffusivity_and_conductance_refresh(self):
        self.assertTrue(all(self.v["property_reproduction"].values()))
        for r in self.e["all_coupled"]:
            a=r["arrays"]
            for key in ("pore_h2o_diffusivity_m2_per_s","throat_h2o_diffusivity_m2_per_s","pore_stagnant_film_coefficient_mol_per_m_s","throat_stagnant_film_coefficient_mol_per_m_s"):
                self.assertTrue(np.all(np.isfinite(a[key])&(a[key]>0)),key)
            np.testing.assert_allclose(a["pore_stagnant_film_coefficient_mol_per_m_s"],a["pressure_Pa"]/(d.R*a["vapor_temperature_K"])*a["pore_h2o_diffusivity_m2_per_s"],rtol=d.TOL.regression_relative,atol=d.TOL.regression_absolute)
            self.assertTrue(np.all(np.isfinite(a["vapor_conductance_mol_per_s"])&(a["vapor_conductance_mol_per_s"]>=0)))

    def test_D09_fresh_isothermal_solves_reproduce_G2b(self):
        self.assertEqual(set(self.e["isothermal"]),{"C0_Flat","C1_BlockedGas","C3_Open50"})
        for value in self.v["isothermal_reference_reproduction"].values():
            self.assertEqual(value["status"],"PASS");self.assertTrue(all(c["within_tolerance"] for c in value["comparisons"].values()))

    def test_D10_flat_matches_actual_dry_production_heat_vapor_RH(self):
        value=self.v["flat_production_reference"]
        self.assertEqual(value["status"],"PASS");self.assertEqual(value["phase_change_mode"],"disabled");self.assertEqual(value["interface_count"],0)
        self.assertTrue(all(c["within_tolerance"] for c in value["comparisons"].values()))

    def test_D11_channel_composition_independent_of_solved_local_T(self):
        for name,r in self.r.items():
            a=r["arrays"];m=a["pore_channel_GDL"]|a["pore_channel_mouth"]
            old=self.e["saved_isothermal"][name]["arrays"]
            np.testing.assert_array_equal(a["X_B"][m],old["X_B"][m])
            self.assertGreater(np.ptp(a["vapor_temperature_K"][m]),0.)
            self.assertTrue(r["checks"]["channel_reservoir_unchanged"])
            self.assertFalse(np.any(np.isfinite(a["pore_vapor_value_BC_XB"])&a["pore_groove"]))

    def test_D12_original_bottom_heat_and_water_sources_unchanged(self):
        flat=self.r["C0_Flat"]
        for name,r in self.r.items():
            a=r["arrays"];m=a["pore_gdl"]
            np.testing.assert_array_equal(a["pore_water_generation_mol_per_s"][m],flat["arrays"]["pore_water_generation_mol_per_s"])
            np.testing.assert_array_equal(a["frozen_thermal__pore_heat_input_W"][m],flat["arrays"]["frozen_thermal__pore_heat_input_W"])
            np.testing.assert_array_equal(a["pore_water_generation_mol_per_s"],self.e["saved_isothermal"][name]["arrays"]["pore_generation_mol_per_s"])
            self.assertEqual(np.count_nonzero(a["pore_water_generation_mol_per_s"]),240)
            self.assertFalse(np.any(a["pore_water_generation_mol_per_s"][~a["pore_bottom_source"]]))

    def test_D13_signed_global_vapor_balance(self):
        for r in self.e["all_coupled"]:
            s=r["summary"];res=s["generation_mol_per_s"]-s["conventional_outlet_mol_per_s"]-s["groove_outlet_mol_per_s"]
            self.assertEqual(res,s["mass_residual_mol_per_s"]);self.assertLessEqual(abs(res),s["mass_tolerance_mol_per_s"])

    def test_D14_each_groove_independently_conserves_vapor(self):
        for r in self.e["all_coupled"]:
            for b in r["vapor"]["groove_budgets"]:
                self.assertEqual(b["residual_mol_per_s"],b["GDL_influx_mol_per_s"]-b["left_outward_mol_per_s"]-b["right_outward_mol_per_s"])
                self.assertLessEqual(abs(b["residual_mol_per_s"]),r["summary"]["mass_tolerance_mol_per_s"])

    def test_D15_signed_global_frozen_conductive_heat_balance(self):
        for r in self.e["all_coupled"]:
            s=r["summary"];res=s["heat_input_W"]-s["full_rib_removal_W"]-s["partial_flat_removal_W"]-s["roof_removal_W"]-s["sidewalls_removal_W"]
            self.assertEqual(res,s["energy_residual_W"]);self.assertLessEqual(abs(res),s["energy_tolerance_W"])

    def test_D16_each_groove_conserves_heat_with_adiabatic_mouths(self):
        for r in self.e["all_coupled"]:
            for b in r["thermal"]["groove_budgets"]:
                self.assertLessEqual(abs(b["energy_residual_W"]),r["summary"]["energy_tolerance_W"])
                for key in ("left_mouth_outward_W","right_mouth_outward_W"):
                    self.assertLessEqual(abs(b[key]),d.TOL.energy_balance_absolute_w)

    def test_D17_local_balances_include_sources_and_boundary_reactions(self):
        for r in self.e["all_coupled"]:
            a=r["arrays"];t=r["thermal"]["arrays"]
            residual=a["pore_water_generation_mol_per_s"]-a["pore_vapor_internal_outward_mol_per_s"]-a["pore_vapor_reservoir_outward_mol_per_s"]
            np.testing.assert_array_equal(residual,a["pore_vapor_residual_mol_per_s"])
            self.assertLessEqual(abs(residual).max(),r["summary"]["mass_tolerance_mol_per_s"])
            heat=t["pore_heat_input_W"]-t["pore_internal_heat_outflow_W"]-t["g2a_roof_removal_W"]-t["g2a_sidewalls_removal_W"]-t["g2a_partial_flat_removal_W"]-t["pore_Dirichlet_removal_W"]
            np.testing.assert_allclose(heat,t["pore_residual_W"],rtol=0,atol=d.TOL.energy_balance_absolute_w)
            self.assertLessEqual(abs(heat).max(),r["summary"]["energy_tolerance_W"])

    def test_D18_raw_admissibility_checked_before_bounded_conversion(self):
        for r in self.e["all_coupled"]:
            a=r["arrays"];self.assertTrue(np.isfinite(a["X_B"]).all());self.assertTrue(np.all(a["X_B"]<=0))
            np.testing.assert_allclose(a["h2o_mole_fraction"],1-np.exp(a["X_B"]),rtol=d.TOL.regression_relative,atol=d.TOL.regression_absolute)
        for bad in (np.array([np.nan]),np.array([.01]),np.array([-1000.])):
            with self.assertRaises((ValueError,AssertionError)):d.vapor_stage.raw_admissibility(bad)

    def test_D19_vector_Antoine_matches_authoritative_shared_OpenPNM_model(self):
        for name in ("C0_Flat","C3_Open50"):
            a=self.r[name]["arrays"];pn=op.network.Network(coords=a["coords"],conns=a["conns"])
            case={"network":pn}
            expected=d.ensure_reduced_antoine_saturation_pressure(case,temperature_k=a["fourier_temperature_K"])
            np.testing.assert_array_equal(expected,a["water_saturation_pressure_pa"])
            self.assertGreater(np.ptp(expected[a["pore_gdl"]]),0.)
            self.assertEqual(self.r[name]["vapor"]["metadata"]["saturation_pressure_property"],d.SATURATION_PRESSURE_PROPERTY)

    def test_D20_RH_pressure_and_existing_concentration_forms_agree(self):
        for r in self.e["all_coupled"]:
            a=r["arrays"]
            np.testing.assert_array_equal(a["relative_humidity"],a["h2o_mole_fraction"]*a["pressure_Pa"]/a["water_saturation_pressure_pa"])
            np.testing.assert_array_equal(a["relative_humidity_concentration_form"],a["h2o_concentration_mol_per_m3"]/a["h2o_saturation_concentration_mol_per_m3"])
            np.testing.assert_allclose(a["relative_humidity"],a["relative_humidity_concentration_form"],rtol=d.TOL.regression_relative,atol=d.TOL.result_comparison_absolute)

    def test_D21_unclipped_supersaturation_without_liquid_state(self):
        for r in self.r.values():
            a=r["arrays"];m=a["pore_gdl"];v=a["pore_volume_m3"];rh=a["relative_humidity"]
            self.assertGreater(rh[m].max(),1.)
            self.assertEqual(r["summary"]["GDL_supersaturated_volume_fraction"],v[m&(rh>1)].sum()/v[m].sum())
            self.assertEqual(r["summary"]["GDL_supersaturated_pore_count"],np.count_nonzero(m&(rh>1)))
            self.assertFalse(any(any(word in k for word in ("occupancy","liquid_volume","saturation_water","nucleation_site")) for k in a))
            self.assertFalse(r["vapor"]["metadata"]["wet_physics_active"])

    def test_D22_exact_per_pore_RH_decomposition_and_isothermal_increment(self):
        dec=self.e["decomposition"];f=self.r["C0_Flat"]["arrays"];g=self.r["C3_Open50"]["arrays"];m=g["pore_gdl"]
        np.testing.assert_array_equal(dec["RH_cross_xG_TF"],g["h2o_mole_fraction"][m]*f["pressure_Pa"]/f["water_saturation_pressure_pa"])
        np.testing.assert_allclose(dec["delta_RH_total"],dec["delta_RH_composition_associated"]+dec["delta_RH_temperature_associated"],rtol=d.TOL.regression_relative,atol=d.TOL.result_comparison_absolute)
        np.testing.assert_array_equal(dec["delta_RH_increment_nonisothermal"],dec["delta_RH_total"]-dec["delta_RH_paired_isothermal"])
        self.assertTrue(dec["pass"])

    def test_D23_gas_accessibility_does_not_feed_back_into_heat(self):
        self.assertTrue(all(self.v["grooved_thermal_identity"].values()))
        a=self.r["C0_Flat"]["arrays"];g=self.r["C3_Open50"]["arrays"]
        self.assertFalse(np.array_equal(a["vapor_conductance_mol_per_s"],g["vapor_conductance_mol_per_s"][g["throat_gdl"]]))

    def test_D24_blocked_gas_interface_is_exact_zero_no_leakage(self):
        self.assertTrue(all(self.v["blocked_gas_control"].values()))
        a=self.r["C1_BlockedGas"]["arrays"];m=a["throat_gdl_groove_interface"]
        self.assertTrue(np.all(a["vapor_conductance_mol_per_s"][m]==0))
        self.assertTrue(np.all(a["signed_throat_vapor_0_to_1_mol_per_s"][m]==0))

    def test_D25_common_temperature_blocked_matches_flat_GDL(self):
        v=self.v["common_temperature_blocked_control"]
        self.assertTrue(v["XB_matches_flat"]);self.assertTrue(v["GDL_vapor_conductance_array_exact"])

    def test_D26_wall_reference_uses_prescribed_rib_temperature_only(self):
        for r in self.r.values():
            a=r["arrays"];m=a["pore_groove"]
            for key in ("groove_roof_reference_RH","groove_sidewall_reference_RH","wall_reference_temperature_K"):
                self.assertTrue(np.isnan(a[key][~m]).all())
            if not m.any():continue
            np.testing.assert_array_equal(a["wall_reference_temperature_K"][m],np.full(m.sum(),r["thermal"]["summary"]["rib_temperature_K"]))
            np.testing.assert_array_equal(a["groove_roof_reference_RH"][m],a["water_partial_pressure_pa"][m]/a["wall_reference_saturation_pressure_Pa"][m])
            np.testing.assert_array_equal(a["groove_roof_reference_RH"],a["groove_sidewall_reference_RH"])
            self.assertTrue(np.all(a["water_saturation_pressure_pa"][m]>=a["wall_reference_saturation_pressure_Pa"][m]))
            for row in r["thermal"]["metadata"]["wall_rows"]:
                self.assertGreater(row["roof_area_m2"],0);self.assertGreater(row["sidewalls_area_m2"],0)

    def test_D27_all_gas_fractions_are_assumed_and_geometry_unchanged(self):
        self.assertEqual([r["summary"]["gas_open_fraction"] for r in self.r.values()],[None,0.,.25,.5,1.])
        for name,r in self.r.items():
            p=r["vapor"]["metadata"]["parameters"]
            self.assertIn("ASSUMED",p["gas_open_assumption"])
            if name!="C0_Flat":self.assertEqual(r["summary"]["thermal_interface_fraction"],1.)
        self.assertTrue(self.v["G2D_ACCESSIBILITY_SENSITIVITY_COMPLETED"])

    def test_D28_actual_nonisothermal_30_60_validation(self):
        v=self.v["refinement"];self.assertEqual(v["status"],"PASS")
        self.assertEqual(self.e["fine"]["arrays"]["pore_groove"].sum(),120)
        self.assertTrue(all(c["within_tolerance"] for c in v["comparisons"]))
        for p in v["profiles"]:
            self.assertLessEqual(p["relative_max_difference"],.05)
            if p["quantity"]=="temperature_K":self.assertEqual(p["normalization"],"temperature rise")

    def test_D29_deterministic_primary_repeat_is_array_exact(self):
        self.assertTrue(all(self.v["repeatability"].values()))

    def test_D30_only_native_heat_and_H2O_solvers_execute(self):
        self.assertEqual(self.counts["FourierConduction.run"],11)
        self.assertEqual(self.counts["FickianDiffusion.run"],15)
        self.assertTrue(all(n==0 for key,n in self.counts.items() if key not in ("FourierConduction.run","FickianDiffusion.run")))
        for r in self.e["all_coupled"]:
            s=r["thermal"]["metadata"]["settings"]
            self.assertFalse(s["channel_convection_active"]);self.assertFalse(s["gdl_bpp_contact_resistance_active"])
            self.assertFalse(r["thermal"]["metadata"]["latent_heat_active"])

    def test_D31_completed_earlier_suites_and_production_regressions(self):
        evidence=d.regression_evidence()
        for name,count in (("g2a",11),("g2b",17),("g2b_case_labels",10),("g2c",22),("network",7),("advanced",1)):
            v=evidence[name+"_regression_results.txt"]
            self.assertEqual(v["status"],"PASS",name);self.assertEqual(v["test_count"],count)

    def test_D32_production_and_previous_outputs_unchanged_prior_cells_preserved(self):
        baseline=json.loads((d.OUTPUT/"pre_implementation_SHA256.json").read_text(encoding="utf-8"))
        for rel,expected in baseline.items():
            if rel=="structured_bpp_microgroove_workflow.ipynb":continue
            self.assertEqual(hashlib.sha256((d.ROOT/rel).read_bytes()).hexdigest(),expected,rel)
        old=json.loads((d.OUTPUT/"original_notebook_snapshot.json").read_text(encoding="utf-8"))
        nb=json.loads((d.ROOT/"structured_bpp_microgroove_workflow.ipynb").read_text(encoding="utf-8"))
        self.assertEqual(nb["cells"][:len(old["cells"])],old["cells"]);self.assertEqual(nb["metadata"],old["metadata"])
        code="\n".join("".join(c["source"]) for c in nb["cells"][len(old["cells"]):] if c["cell_type"]=="code")
        self.assertIn("RUN_G2D_COUPLED_DRY = False",code);self.assertIn("if RUN_G2D_COUPLED_DRY:",code)

    def test_D33_exports_and_all_12_figures_do_not_solve_or_mutate_state(self):
        scratch=d.ROOT/"tmp"/"g2d_export_tests"/uuid4().hex;scratch.mkdir(parents=True)
        before={r["name"]:d._array_hashes(r["arrays"]) for r in self.e["all_coupled"]}
        decomposition={k:v.copy() for k,v in self.e["decomposition"].items() if isinstance(v,np.ndarray)}
        summaries=deepcopy([r["summary"] for r in self.e["all_coupled"]])
        try:
            d.export_results(self.e,scratch)
            with patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError("Plotting called heat solver")),patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError("Plotting called vapor solver")):
                paths=plot_g2d(self.e,scratch)
            self.assertEqual([p.name for p in paths],list(FIGURES))
            for p in paths:self.assertEqual(p.read_bytes()[:8],b"\x89PNG\r\n\x1a\n")
            for name,r in self.r.items():
                with np.load(scratch/(name+"_coupled_dry_solution.npz"),allow_pickle=False) as archive:
                    metadata=json.loads(str(archive["metadata_json"]))
                    self.assertEqual(set(metadata["units"]),set(r["arrays"]))
                    for k,v in r["arrays"].items():np.testing.assert_array_equal(archive[k],v)
            for stem in ("case_summary","mass_balance","energy_balance","individual_groove_balances","boundary_fluxes","local_residuals","RH_decomposition","isothermal_vs_nonisothermal","gas_open_sensitivity","thermal_sensitivity","segmentation_convergence","groove_axial_profiles","wall_RH_diagnostic"):
                self.assertTrue((scratch/("g2d_"+stem+".csv")).is_file(),stem)
        finally:
            for p in scratch.iterdir():p.unlink()
            scratch.rmdir()
        self.assertEqual(before,{r["name"]:d._array_hashes(r["arrays"]) for r in self.e["all_coupled"]})
        self.assertEqual(summaries,[r["summary"] for r in self.e["all_coupled"]])
        for k,v in decomposition.items():np.testing.assert_array_equal(v,self.e["decomposition"][k])

    def test_D34_entry_point_is_inactive_without_explicit_flag(self):
        before=dict(self.counts)
        with warnings.catch_warnings(),patch("sys.argv",["bpp_microgroove_g2d"]),patch("openpnm_project.geometry.bpp_microgroove_transport_properties.build_transport_pair",side_effect=AssertionError("Inactive CLI executed workflow")) as build,patch("builtins.print") as output:
            warnings.simplefilter("ignore",RuntimeWarning)
            runpy.run_module(d.__name__,run_name="__main__")
            build.assert_not_called()
            self.assertIn("G2d inactive",output.call_args.args[0])
        self.assertEqual(before,self.counts)


if __name__=="__main__":unittest.main()
