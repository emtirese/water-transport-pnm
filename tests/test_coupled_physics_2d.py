"""Stage 7e-2: shared production coupling on a true uniform yz network."""
from copy import deepcopy
import csv
from pathlib import Path
import unittest

import numpy as np

from openpnm_project.config import load_main_config
from openpnm_project.geometry import build_geometry
from openpnm_project.steps.numerical_setup import numerical_setup
from openpnm_project.diagnostics.coupled_physics_2d import (
    CONFIG, ROOT, run_diagnostics, uniform_diagnostic_network, reference_fields,
)


class TestCoupledPhysics2D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result=run_diagnostics(output_dir=ROOT/"tmp"/"coupled_physics_2d_tests",make_plots=True)
        cls.bundle=cls.result["reference"]
        cls.fields=cls.result["fields"]

    def test_geometry_resolution_thickness_and_directional_uniformity(self):
        f=self.fields;pn=f["network"];meta=f["meta"]
        self.assertEqual([meta[k] for k in ("Nx","Ny","Nz")],[1,30,20])
        self.assertEqual((pn.Np,pn.Nt),(600,1150))
        self.assertEqual(np.unique(pn["pore.coords"][:,0]).size,1)
        self.assertEqual(np.unique(pn["pore.coords"][:,1]).size,30)
        self.assertEqual(np.unique(pn["pore.coords"][:,2]).size,20)
        self.assertEqual(set(f["axis"].tolist()),{1,2})
        self.assertAlmostEqual(meta["resolved_geometry"]["lz_m"],320e-6)
        self.assertAlmostEqual(meta["resolved_geometry"]["dz_m"],16e-6)
        self.assertEqual(np.unique(pn["pore.diameter"]).size,1)
        for axis in (1,2):
            self.assertEqual(np.unique(pn["throat.diameter"][f["axis"]==axis]).size,1)
        self.assertFalse(any("seed" in name for name in pn.models))

    def test_uniform_geometry_and_shared_labels_are_deterministic(self):
        cfg=load_main_config(CONFIG);geometry=build_geometry(cfg);setup=numerical_setup(cfg,geometry)
        second=uniform_diagnostic_network(cfg,geometry,setup)
        for key in ("pore.coords","pore.diameter","throat.diameter","throat.conns","pore.rib","pore.channel"):
            np.testing.assert_array_equal(self.fields["network"][key],second["network"][key])
        m=second["meta"]
        self.assertEqual([len(m[k]) for k in ("top_channel_left","top_rib","top_channel_right")],[9,12,9])
        self.assertEqual(len(m["bottom_face"]),30)

    def test_existing_bc_logic_and_physical_area_are_preserved(self):
        b=self.bundle;heat=b["heat_bundle"]
        self.assertEqual(heat["thermal_boundary_model"],"paper_rib_dirichlet")
        self.assertFalse(heat["channel_convection_active"])
        self.assertFalse(heat["gdl_bpp_contact_resistance_active"])
        self.assertEqual(b["vapor_bundle"]["vapor_flux_summary"]["channel_boundary_model"],"dirichlet")
        area=40e-6*1200e-6
        self.assertAlmostEqual(b["vapor_bundle"]["generated_water_rate_mol_per_s"],b["boundary_conditions"]["water_generation_molar_flux_mol_per_m2_s"]*area,delta=1e-22)
        self.assertAlmostEqual(heat["applied_heat_rate_w"],b["boundary_conditions"]["heat_flux_w_per_m2"]*area,delta=1e-18)
        np.testing.assert_allclose(self.fields["dry"]["temperature_k"][self.fields["meta"]["top_rib"]],350.15,rtol=0,atol=1e-9)

    def test_actual_lateral_heat_and_vapor_flows_have_physical_direction(self):
        rows={r["check"]:r for r in self.result["summary"]["checks"]}
        self.assertGreater(rows["lateral_heat_redistribution"]["quantitative_metric"]["net_channel_to_rib_w"],0)
        self.assertGreater(rows["lateral_vapor_redistribution"]["quantitative_metric"]["net_rib_to_channel_mol_per_s"],0)
        self.assertGreater(np.max(np.abs(self.fields["heat_rate"][self.fields["axis"]==1])),0)
        self.assertGreater(np.max(np.abs(self.fields["vapor_rate"][self.fields["axis"]==1])),0)

    def test_dry_RH_and_spatial_nucleation_use_actual_predictor_fields(self):
        f=self.fields;dry=f["dry"];wet=f["wet"]
        pressure=self.bundle["boundary_conditions"]["total_pressure_pa"]
        np.testing.assert_allclose(dry["relative_humidity"],dry["h2o_mole_fraction"]*pressure/dry["saturation_pressure_pa"],atol=1e-9,rtol=0)
        eligible=np.ones(600,dtype=bool)
        eligible[np.union1d(f["meta"]["bottom_face"],f["meta"]["top_channel"])]=False
        np.testing.assert_array_equal(wet["eq16_nucleation_site_mask"],(dry["relative_humidity"]>1)&eligible)
        rate=wet["eq17_liquid_phase_change_rate_mol_per_s"]
        self.assertTrue(np.any(rate>0));self.assertTrue(np.any(rate<0))
        self.assertTrue(np.all(rate[~wet["eq17_interface_mask"]]==0))
        np.testing.assert_allclose(wet["relative_humidity"][wet["eq17_interface_mask"]],1,atol=1e-9,rtol=0)

    def test_one_pass_latent_correction_and_final_fields(self):
        f=self.fields;wet=f["wet"];final=f["final"]
        self.assertEqual(self.bundle["reduced_diagnostic_states"]["solver_call_count"],{"heat":2,"vapor":3})
        self.assertFalse(self.bundle["pseudotime_bundle"]["enabled"])
        self.assertEqual(self.bundle["reduced_latent_heat_bundle"]["coupling"],"single_predictor_corrector")
        delta_h=self.bundle["reduced_latent_heat_bundle"]["delta_h_vap_j_per_mol"]
        np.testing.assert_allclose(wet["latent_heat_source_w"],wet["eq17_liquid_phase_change_rate_mol_per_s"]*delta_h,rtol=1e-12,atol=1e-22)
        positive=wet["eq17_liquid_phase_change_rate_mol_per_s"]>0
        self.assertTrue(np.all(wet["latent_heat_source_w"][positive]>0))
        self.assertTrue(np.all(f["delta_T"][positive]>0))
        np.testing.assert_array_equal(final["temperature_k"],self.bundle["heat_bundle"]["pore_temperature_k"])
        np.testing.assert_array_equal(final["eq17_liquid_phase_change_rate_mol_per_s"],self.bundle["vapor_bundle"]["pore.liquid_phase_change_rate_mol_per_s"])
        np.testing.assert_allclose(final["relative_humidity"],final["h2o_mole_fraction"]*self.bundle["boundary_conditions"]["total_pressure_pa"]/final["saturation_pressure_pa"],atol=1e-9,rtol=0)
        self.assertTrue(np.any(final["eq17_liquid_phase_change_rate_mol_per_s"]!=wet["eq17_liquid_phase_change_rate_mol_per_s"]))

    def test_conservation_in_all_stored_states_and_response_cases(self):
        c=self.result["summary"]["conservation"]
        for name in ("dry","wet","final"):
            self.assertLess(abs(c[name]["residual_mol_per_s"]),1e-18)
        self.assertLess(abs(c["heat_predictor"]["residual_w"]),1e-12)
        self.assertLess(abs(c["heat_corrected"]["energy_balance_residual_w"]),1e-12)
        for run in self.result["current"]+self.result["conductivity"]:
            self.assertLess(abs(run["bundle"]["vapor_bundle"]["vapor_mass_balance_error_mol_per_s"]),1e-18)
            self.assertTrue(run["bundle"]["heat_bundle"]["energy_balance_converged"])

    def test_current_and_lateral_conductivity_responses(self):
        j=self.result["current"];k=self.result["conductivity"]
        for key in ("max_dry_RH","nucleation_count","predictor_condensation_mol_per_s"):
            self.assertTrue(np.all(np.diff([r["metrics"][key] for r in j])>0))
        self.assertTrue(np.all(np.diff([r["metrics"]["lateral_temperature_contrast_k"] for r in k])<0))
        fixed=self.bundle["config"]["thermal"]["effective_thermal_conductivity_through_plane_w_per_m_k"]
        for run in k:
            self.assertEqual(run["bundle"]["config"]["thermal"]["effective_thermal_conductivity_through_plane_w_per_m_k"],fixed)
            np.testing.assert_array_equal(run["fields"]["network"]["pore.diameter"],self.fields["network"]["pore.diameter"])
        self.assertTrue(self.result["summary"]["all_physical_checks_passed"])

    def test_rate_reconstruction_preserves_returned_production_state(self):
        air=self.bundle["case_bundle"]["air"]
        before={key:np.asarray(value).copy() for key,value in air.items() if isinstance(value,np.ndarray)}
        latest=self.bundle["case_bundle"]["latest_fourier_temperature_field_k"].copy()
        reference_fields(self.bundle)
        for key,value in before.items():np.testing.assert_array_equal(air[key],value)
        np.testing.assert_array_equal(latest,self.bundle["case_bundle"]["latest_fourier_temperature_field_k"])

    def test_reference_figures_csv_and_only_two_flow_maps(self):
        paths=self.result["summary"]["plots"]
        self.assertEqual(len(paths),31)
        self.assertTrue(all(Path(path).is_file() for path in paths))
        ref=Path(self.bundle["output_dir"])
        self.assertEqual(len(list(ref.glob("*.png"))),25)
        self.assertEqual(sorted(p.name for p in ref.glob("??c_*.png")),["02c_Initial_Heat_Flow.png","03c_Dry_H2O_Vapor_Flow.png"])
        for number in range(1,12):
            for style in ("a","b"):
                self.assertEqual(len(list(ref.glob(f"{number:02}{style}_*.png"))),1)
        for name,count in (("pores.csv",600),("throats.csv",1150)):
            with (ref/name).open(encoding="utf-8") as stream:self.assertEqual(len(list(csv.DictReader(stream))),count)


if __name__=="__main__":
    unittest.main()
