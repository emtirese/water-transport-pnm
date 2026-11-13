"""G2b V1–V14: actual native-FD solutions, isolated from later physics."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import bpp_microgroove_g2b as d
from openpnm_project.plotting.bpp_microgroove_g2b import plot_g2b, FIGURES


def digest_arrays(experiment):
    return {f"{name}/{key}":hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for name,r in experiment["results"].items() for key,v in r["arrays"].items()}


class TestMicrogrooveG2b(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.projects=set(op.Workspace())
        cls.counts={}
        with d.vapor_only(cls.counts):cls.experiment=d.run_experiment()
        cls.results=cls.experiment["results"];cls.v=cls.experiment["verification"]

    @classmethod
    def tearDownClass(cls):
        for name in list(op.Workspace()):
            if name not in cls.projects:op.Workspace().close_project(op.Workspace()[name])

    def test_V01_complete_production_flat_fields_and_rates(self):
        v=self.v["production_reference"]
        self.assertEqual(v["status"],"PASS");self.assertEqual(v["complete_pore_field_count"],1920)
        self.assertEqual(v["phase_change_mode"],"disabled")
        self.assertTrue(all(r["within_tolerance"] for r in v["comparison"].values()))
        for key in ("X_B","h2o_mole_fraction","h2o_concentration_mol_per_m3"):
            self.assertEqual(v["comparison"][key]["max_absolute_difference"],0)

    def test_V02_blocked_exact_zero_interface_and_no_leakage(self):
        v=self.v["blocked_control"]
        self.assertTrue(v["GDL_field_matches"]);self.assertTrue(v["interface_flux_exactly_zero"])
        self.assertTrue(v["no_artificial_mouth_flux"])
        a=self.results["V1_Blocked"]["arrays"]
        self.assertTrue(np.all(a["vapor_conductance_mol_per_s"][a["throat_gdl_groove_interface"]]==0))
        self.assertLessEqual(abs(v["net_mouth_flux_mol_per_s"]),d.RATE_ATOL)

    def test_V03_uniform_equilibrium_zero_source(self):
        self.assertEqual(self.v["equilibrium"]["status"],"PASS")
        r=self.experiment["equilibrium_solution"]
        self.assertEqual(r["summary"]["generation_mol_per_s"],0)
        self.assertLessEqual(self.v["equilibrium"]["maximum_absolute_throat_flux_mol_per_s"],d.RATE_ATOL)

    def test_V04_actual_isolated_native_solver_chain_and_rate_sign(self):
        for r in self.v["analytical_chain"]:
            self.assertEqual(r["status"],"PASS");self.assertIn(r["segments"],(15,30,60))
            self.assertGreater(r["native_right_outward_mol_per_s"],0)
            self.assertGreater(r["native_left_inward_mol_per_s"],0)
            self.assertLess(r["relative_flux_error"],d.FIELD_RTOL)

    def test_V05_global_external_mass_conservation(self):
        for r in self.results.values():
            s=r["summary"]
            self.assertLess(s["mass_balance_normalized"],.001)
            self.assertAlmostEqual(s["mass_balance_residual_mol_per_s"],
                s["generation_mol_per_s"]-s["conventional_channel_outward_mol_per_s"]-s["groove_mouth_net_outward_mol_per_s"],delta=d.RATE_ATOL)
            self.assertAlmostEqual(s["groove_removal_fraction"]+s["conventional_removal_fraction"],1,delta=d.BALANCE_RTOL)

    def test_V06_individual_groove_conservation_and_bidirectional_profiles(self):
        for r in self.results.values():
            for g in r["groove_balances"]:
                self.assertLessEqual(abs(g["residual_mol_per_s"]),r["summary"]["mass_balance_tolerance_mol_per_s"])
                self.assertAlmostEqual(g["net_mouth_outward_mol_per_s"],g["left_outward_mol_per_s"]+g["right_outward_mol_per_s"],delta=d.RATE_ATOL)
        rates=[p["axial_H2O_plus_y_mol_per_s"] for p in self.results["V3_Open50"]["profiles"] if p["record"]=="connection"]
        self.assertLess(min(rates),0);self.assertGreater(max(rates),0)

    def test_V07_local_pore_balance_including_sources_and_reactions(self):
        for r in self.results.values():
            a=r["arrays"]
            self.assertLessEqual(abs(a["pore_residual_mol_per_s"]).max(),r["summary"]["mass_balance_tolerance_mol_per_s"])
            np.testing.assert_allclose(a["raw_OpenPNM_pore_rate_mol_per_s"],-a["pore_water_outflow_mol_per_s"],rtol=d.FIELD_RTOL,atol=d.RATE_ATOL)
            self.assertTrue(np.all(a["external_reservoir_outward_mol_per_s"][a["internal_pore"]]==0))

    def test_V08_shared_state_conversions_raw_admissibility_and_unclipped_RH(self):
        for r in self.results.values():
            a=r["arrays"];d.raw_admissibility(a["X_B"])
            np.testing.assert_allclose(a["h2o_mole_fraction"],1-np.exp(a["X_B"]),rtol=d.FIELD_RTOL,atol=d.FIELD_ATOL)
            np.testing.assert_allclose(a["water_partial_pressure_pa"],a["pressure_input_Pa"]*a["h2o_mole_fraction"])
            np.testing.assert_allclose(a["relative_humidity"],a["water_partial_pressure_pa"]/a["water_saturation_pressure_pa"])
            expected=d.h2o_mole_fraction_to_concentration(a["h2o_mole_fraction"],temperature_k=a["temperature_input_K"],pressure_pa=a["pressure_input_Pa"])
            np.testing.assert_array_equal(a["h2o_concentration_mol_per_m3"],expected)
            self.assertGreater(a["relative_humidity"].max(),1)
        for invalid in ([np.nan],[np.inf],[.01],[-1000.]):
            with self.assertRaises(ValueError):d.raw_admissibility(invalid)

    def test_V09_only_original_240_bottom_source_pores(self):
        for r in self.results.values():
            a=r["arrays"];bottom=a["pore_bottom_source"]
            self.assertEqual(bottom.sum(),240)
            self.assertTrue(np.all(a["pore_generation_mol_per_s"][bottom]>0))
            self.assertTrue(np.all(a["pore_generation_mol_per_s"][~bottom]==0))
            self.assertFalse(np.any(bottom & (a["pore_groove"] | a["pore_channel_mouth"])))
            self.assertAlmostEqual(r["summary"]["CL_area_m2"],3.84e-7,delta=1e-20)

    def test_V10_sensitivity_same_GDL_and_unmodified_conductances(self):
        self.assertEqual([r["summary"]["gas_open_fraction"] for n,r in self.results.items() if n!="V0_Flat"],[0,.25,.5,1.])
        flat=self.results["V0_Flat"]["arrays"]
        for name,r in self.results.items():
            a=r["arrays"]
            self.assertTrue(all(r["checks"].values()))
            np.testing.assert_array_equal(a["coords"][a["pore_gdl"]],flat["coords"])
            np.testing.assert_array_equal(a["vapor_conductance_mol_per_s"][a["throat_gdl"]],flat["vapor_conductance_mol_per_s"])
            if name!="V0_Flat":
                self.assertEqual(r["metadata"]["parameters"]["gas_open_status"],"ASSUMED")
                self.assertAlmostEqual(r["summary"]["effective_gas_interface_area_m2"],38400e-12*r["summary"]["gas_open_fraction"],delta=1e-20)

    def test_V11_solved_15_30_60_refinement_and_profiles(self):
        self.assertEqual(set(self.experiment["refinements"]),{15,30,60})
        self.assertEqual(self.v["refinement"]["status"],"PASS")
        self.assertEqual(len(self.v["refinement"]["comparisons"]),8)
        self.assertEqual(len(self.v["refinement"]["profile_comparisons"]),4)
        flat=self.results["V0_Flat"]["arrays"]
        for n,r in self.experiment["refinements"].items():
            self.assertEqual(r["arrays"]["pore_groove"].sum(),2*n)
            np.testing.assert_array_equal(r["arrays"]["coords"][r["arrays"]["pore_gdl"]],flat["coords"])
            self.assertTrue(all(r["checks"].values()))

    def test_V12_actual_production_regression_evidence_recorded(self):
        """Existing network/reduced and advanced tests run separately, outside dry guard."""
        evidence=d.regression_evidence()
        self.assertEqual(evidence["network_regression_results.txt"]["test_count"],7)
        self.assertEqual(evidence["advanced_regression_results.txt"]["test_count"],1)
        self.assertTrue(all(r["status"]=="PASS" for r in evidence.values()))

    def test_V13_no_forbidden_physics_and_native_FD_only(self):
        self.assertEqual(self.counts["FickianDiffusion.run"],13)
        self.assertTrue(all(n==0 for key,n in self.counts.items() if key!="FickianDiffusion.run"))
        for r in self.results.values():
            self.assertFalse(r["metadata"]["thermal_parameters_active"])
            self.assertFalse(r["metadata"]["phase_change_active"])
            self.assertEqual(r["metadata"]["solver_settings"]["quantity"],d.QUANTITY)
            self.assertEqual(r["metadata"]["solver_settings"]["conductance"],d.VAPOR)
            self.assertTrue(np.all(r["arrays"]["temperature_input_K"]==r["summary"]["temperature_K"]))
        for flag in ("G2C_THERMAL_SOLVE_VALIDATED","G2D_COUPLED_SOLVE_VALIDATED","G2B_INTERFACE_PHYSICALLY_CALIBRATED","G2B_QUANTITATIVE_PREDICTION_READY"):
            self.assertFalse(self.v[flag])

    def test_V14_repeatability_exact_fields_and_fluxes(self):
        self.assertTrue(self.v["repeatability"]["fields_array_equal"])
        self.assertEqual(self.v["repeatability"]["mouth_flux_difference_mol_per_s"],0)
        self.assertEqual(self.v["status"],"PASS")

    def test_region_flux_orientation_does_not_depend_on_endpoint_order(self):
        conns=np.array([[0,1],[2,1]]);flux=np.array([2.,-3.])
        _,q=d.oriented_flux(conns,flux,np.ones(2,bool),np.array([1,0,1],bool),np.array([0,1,0],bool))
        np.testing.assert_array_equal(q,[2.,-3.])
        _,reversed_q=d.oriented_flux(conns[:,::-1],-flux,np.ones(2,bool),np.array([1,0,1],bool),np.array([0,1,0],bool))
        np.testing.assert_array_equal(q,reversed_q)
        with self.assertRaises(ValueError):d.oriented_flux(conns,flux,np.ones(2,bool),np.ones(3,bool),np.ones(3,bool))

    def test_plotting_all_nine_pngs_without_solve_or_mutation(self):
        before=digest_arrays(self.experiment);summaries=deepcopy([r["summary"] for r in self.results.values()])
        scratch=d.ROOT/"tmp"/"g2b_plot_tests";scratch.mkdir(parents=True,exist_ok=True)
        # Python's mode-0700 temporary directories can have inaccessible ACLs
        # in the Windows managed workspace. Use a normal private test folder.
        tmp=scratch/uuid4().hex;tmp.mkdir()
        try:
            with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError("Plot invoked solver")):
                paths=plot_g2b(self.experiment,tmp)
            self.assertEqual([p.name for p in paths],list(FIGURES))
            for path in paths:
                self.assertGreater(path.stat().st_size,10000)
                self.assertEqual(path.read_bytes()[:8],b"\x89PNG\r\n\x1a\n")
        finally:
            for path in tmp.iterdir():path.unlink()
            tmp.rmdir()
        self.assertEqual(before,digest_arrays(self.experiment))
        self.assertEqual(summaries,[r["summary"] for r in self.results.values()])

    def test_notebook_existing_sections_preserved_and_g2b_disabled(self):
        notebook=json.loads((d.ROOT/"structured_bpp_microgroove_workflow.ipynb").read_text(encoding="utf-8"))
        # Prefix fingerprint was recorded before adding the G2b section.
        prefix=json.dumps(notebook["cells"][:13],sort_keys=True,ensure_ascii=True).encode()
        self.assertEqual(hashlib.sha256(prefix).hexdigest(),"ebf223123d5472413edf93b2952e20b2de184d2ee16566ae65a4fc87a751557d")
        added="\n".join("".join(c["source"]) for c in notebook["cells"][13:])
        self.assertIn("RUN_G2B_VAPOR = False",added)
        self.assertIn("if RUN_G2B_VAPOR:",added)


if __name__=="__main__":unittest.main()
