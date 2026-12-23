"""Stage 7e-1: independent 1D checks through shared project physics modules."""
from copy import deepcopy
import csv
from pathlib import Path
import unittest

import numpy as np

from openpnm_project.diagnostics.equation_verification_1d import (
    CONFIG, make_column, channel_vapor_diagnostic, rib_thermal_diagnostic, run_diagnostics,
)
from openpnm_project.diagnostics.physical_response_1d import physical_responses
from openpnm_project.steps.reduced_nucleation import detect_reduced_nucleation
from openpnm_project.steps.vapor_diffusion import (
    h2o_mole_fraction_to_concentration, h2o_concentration_to_mole_fraction,
    log_variable_to_stagnant_mole_fraction, stagnant_mole_fraction_to_log_variable,
)


class TestEquationVerification1D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vapor = channel_vapor_diagnostic()
        cls.heat = rib_thermal_diagnostic()
        cls.response = physical_responses(cls.vapor, cls.heat, CONFIG)

    def test_all_eight_physical_response_checks_pass(self):
        rows=self.response["checks"]
        self.assertEqual(len(rows),8)
        self.assertEqual({r["pass_fail"] for r in rows},{"PASS"},str(rows))

    def test_source_response_ordering_and_unchanged_reservoir(self):
        runs=self.response["source"]
        profiles=np.asarray([r["rh"]["pore_relative_humidity"] for r in runs])
        self.assertTrue(np.all(np.diff(profiles[:,:-1],axis=0)>0))
        np.testing.assert_allclose(profiles[:,-1],profiles[0,-1],rtol=1e-12)
        self.assertEqual(len({r["bc"]["channel_water_vapor_partial_pressure_pa"] for r in runs}),1)

    def test_temperature_response_is_at_fixed_vapor_composition(self):
        runs=self.response["temperature"]
        for r in runs:
            np.testing.assert_array_equal(r["mole_fraction"],self.vapor["dry"]["pore.h2o_vapor_mole_fraction"])
        self.assertTrue(np.all(np.diff([r["rh"]["pore_relative_humidity"] for r in runs],axis=0)<0))

    def test_only_one_throat_is_perturbed_and_dominates_drop(self):
        r=self.response["resistance"]
        np.testing.assert_array_equal(np.flatnonzero(r["modified_diameters"]!=r["original_diameters"]),[9])
        np.testing.assert_array_equal(r["pore_diameters"],self.vapor["case"]["network"]["pore.diameter"])
        self.assertEqual(int(np.argmax(np.abs(np.diff(r["vapor"]["pore.stagnant_gas_log_mole_fraction"])))),9)

    def test_eq16_threshold_and_eq17_response_use_actual_shared_results(self):
        threshold=self.response["threshold"]
        self.assertEqual([np.count_nonzero(r["nucleation"]["pore.nucleation_site"]) for r in threshold],[0,0,18])
        for r in threshold:
            sites=r["nucleation"]["pore.nucleation_site"]
            self.assertFalse(sites[0] or sites[-1])
            np.testing.assert_array_equal(sites[1:-1],r["rh"]["pore_relative_humidity"][1:-1]>1.)
        rates=[r["rate"] for r in self.response["interface"]]
        self.assertTrue(rates[0]<rates[1]<0 and 0<rates[3]<rates[4])
        self.assertLess(abs(rates[2]),1e-20)
        for r in self.response["interface"]:
            np.testing.assert_array_equal(r["vapor"]["interface_pores"],[10])
            self.assertEqual(r["bc"]["current_density_a_per_m2"],0.)

    def test_thermal_and_latent_input_response_is_monotonic_symmetric(self):
        q=[r["heat"]["pore_temperature_k"] for r in self.response["heat_source"]]
        k=[r["heat"]["pore_temperature_k"] for r in self.response["conductivity"]]
        self.assertTrue(np.all(np.diff(q,axis=0)[:,:-1]>0))
        self.assertTrue(np.all(np.diff(k,axis=0)[:,:-1]<0))
        latent=self.response["latent"]
        self.assertEqual(len(latent),5)
        for first,last in zip(latent,latent[::-1]):
            np.testing.assert_allclose(first["delta_temperature"],-last["delta_temperature"],atol=1e-10,rtol=0)
        self.assertTrue(np.all(np.diff([r["delta_temperature"] for r in latent],axis=0)[:,:-1]>0))

    def test_geometry_uniform_deterministic_twenty_pore_chain(self):
        _, other, _ = make_column("channel")
        case = self.vapor["case"]
        pn, pn2 = case["network"], other["network"]
        self.assertEqual((pn.Np, pn.Nt), (20,19))
        self.assertEqual([case["meta"][k] for k in ("Nx","Ny","Nz")], [1,1,20])
        self.assertAlmostEqual(case["meta"]["resolved_geometry"]["lz_m"], 320e-6)
        self.assertAlmostEqual(case["meta"]["resolved_geometry"]["dz_m"], 16e-6)
        for name in ("pore.diameter", "throat.diameter"):
            self.assertEqual(np.unique(pn[name]).size, 1)
            np.testing.assert_array_equal(pn[name], pn2[name])
        np.testing.assert_array_equal(pn["pore.coords"], pn2["pore.coords"])
        delta = pn["pore.coords"][pn.conns[:,1]]-pn["pore.coords"][pn.conns[:,0]]
        np.testing.assert_array_equal(delta[:,:2], 0.)
        np.testing.assert_allclose(delta[:,2], 16e-6, rtol=1e-13)

    def test_shared_eq2_eq3_and_constant_analytical_flux(self):
        v = self.vapor
        self.assertTrue(np.all(np.isfinite(v["conductance"]) & (v["conductance"]>0)))
        np.testing.assert_allclose(v["conductance"], v["analytical_conductance"], rtol=1e-13)
        np.testing.assert_allclose(v["conductance"], v["conductance"][0], rtol=1e-12)
        np.testing.assert_allclose(v["dry"]["pore.stagnant_gas_log_mole_fraction"], v["analytical_xb"], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(v["edge_rate"], v["dry"]["generated_water_rate_mol_per_s"], rtol=1e-11, atol=1e-22)
        self.assertEqual(v["dry"]["transport_property_metadata"]["conductance_model"], "paper_eq2_eq3")

    def test_conversion_diffusivity_and_RH(self):
        v = self.vapor
        d = v["case"]["air"]["pore.h2o_vapor_diffusivity"]
        self.assertTrue(np.all(np.isfinite(d) & (d>0)))
        xb = v["dry"]["pore.stagnant_gas_log_mole_fraction"]
        x = v["dry"]["pore.h2o_vapor_mole_fraction"]
        np.testing.assert_allclose(x, 1-np.exp(xb), rtol=1e-13)
        np.testing.assert_allclose(stagnant_mole_fraction_to_log_variable(log_variable_to_stagnant_mole_fraction(xb)), xb)
        concentration = h2o_mole_fraction_to_concentration(x, temperature_k=v["bc"]["temperature_k"], pressure_pa=v["bc"]["total_pressure_pa"])
        np.testing.assert_allclose(concentration, v["dry"]["pore_water_vapor_concentration_mol_per_m3"])
        np.testing.assert_allclose(h2o_concentration_to_mole_fraction(concentration, temperature_k=v["bc"]["temperature_k"], pressure_pa=v["bc"]["total_pressure_pa"]), x)
        np.testing.assert_allclose(v["dry_rh"]["pore_relative_humidity"], concentration/v["dry_rh"]["pore_water_vapor_saturation_concentration_mol_per_m3"])

    def test_h2o_fsg_value_matches_independent_correlation_reference(self):
        # Analytical property oracle; never supplied to the transport solve.
        v=self.vapor
        air=v["case"]["air"]
        ma,mb=air.params["h2o_vapor_binary_molecular_weights_g_per_mol"]
        va,vb=air.params["h2o_vapor_binary_diffusion_volumes"]
        reduced_mass=2/(1/ma+1/mb)
        expected=0.00143*v["bc"]["temperature_k"]**1.75 / (
            (v["bc"]["total_pressure_pa"]/101325)*np.sqrt(reduced_mass)*(va**(1/3)+vb**(1/3))**2)*1e-4
        np.testing.assert_allclose(air["pore.h2o_vapor_diffusivity"],expected,rtol=1e-13)

    def test_nucleation_exact_threshold_and_constrained_boundaries(self):
        v = self.vapor
        state = deepcopy(v["dry_rh"])
        rh = np.ones(20)
        rh[[0,1,4,19]]=1.+1e-8
        rh[2]=.999
        state["pore_relative_humidity"] = rh
        n = detect_reduced_nucleation(v["case"], state, v["dry"])
        np.testing.assert_array_equal(np.flatnonzero(n["pore.nucleation_site"]), [1,4])
        self.assertEqual(n["supersaturated_bottom_source_boundary_pore_count"], 1)
        self.assertEqual(n["supersaturated_channel_boundary_pore_count"], 1)
        self.assertFalse(n["physical_liquid_volume_or_occupancy_created"])

    def test_eq17_sign_equilibrium_and_mass_conservation(self):
        v = self.vapor
        signs = v["sign_cases"]
        self.assertGreater(signs["condensation"]["vapor"]["total_liquid_phase_change_rate_mol_per_s"], 0)
        self.assertLess(signs["evaporation"]["vapor"]["total_liquid_phase_change_rate_mol_per_s"], 0)
        self.assertLess(abs(signs["equilibrium"]["vapor"]["total_liquid_phase_change_rate_mol_per_s"]), 1e-20)
        for value in [v["dry"],v["wet"],*[s["vapor"] for s in signs.values()]]:
            self.assertLess(abs(value["vapor_mass_balance_error_mol_per_s"]), 1e-20)
        for data in signs.values():
            interface = data["vapor"]["interface_pores"]
            np.testing.assert_allclose(data["rh"]["pore_relative_humidity"][interface], 1., rtol=1e-10)
            self.assertAlmostEqual(data["vapor"]["total_liquid_phase_change_rate_mol_per_s"], data["analytical_rate_mol_per_s"], delta=1e-20)
        self.assertFalse(np.any(v["nucleation"]["pore.nucleation_site"]))
        cold=v["cold_nucleation"]
        self.assertEqual(np.count_nonzero(cold["nucleation"]["pore.nucleation_site"]),18)
        np.testing.assert_allclose(cold["post_rh"]["pore_relative_humidity"][1:-1],1.,rtol=1e-10)
        self.assertGreater(cold["wet"]["total_liquid_phase_change_rate_mol_per_s"],0.)
        self.assertLess(abs(cold["wet"]["vapor_mass_balance_error_mol_per_s"]),1e-20)

    def test_fourier_analytical_profile_sources_energy_and_latent_response(self):
        h = self.heat
        base=h["base"]["pore_temperature_k"]
        np.testing.assert_allclose(base, h["analytical_temperature"], atol=1e-9, rtol=0)
        self.assertTrue(np.all(np.diff(base)<0))
        resolved=h["case"]["meta"]["resolved_geometry"]
        expected_g=h["config"]["thermal"]["effective_thermal_conductivity_through_plane_w_per_m_k"]*resolved["dx_m"]*resolved["dy_m"]/resolved["dz_m"]
        np.testing.assert_allclose(h["conductance"], expected_g, rtol=1e-13)
        self.assertAlmostEqual(h["external_source"].sum(), h["bc"]["heat_flux_w_per_m2"]*resolved["dx_m"]*resolved["dy_m"], delta=1e-18)
        for run in h["latent_runs"].values():
            np.testing.assert_allclose(run["latent"]["pore.latent_heat_source_w"], run["rate"]*run["latent"]["delta_h_vap_j_per_mol"], rtol=1e-14)
            np.testing.assert_allclose(run["heat"]["pore_temperature_k"], run["analytical_temperature"], atol=1e-9, rtol=0)
            self.assertLess(abs(run["heat"]["energy_balance_residual_w"]), 1e-13)
        self.assertGreater(h["latent_runs"]["condensation"]["heat"]["pore_temperature_k"][0], base[0])
        self.assertLess(h["latent_runs"]["evaporation"]["heat"]["pore_temperature_k"][0], base[0])
        np.testing.assert_allclose(h["latent_runs"]["zero"]["heat"]["pore_temperature_k"], base, atol=1e-10, rtol=0)
        self.assertLess(abs(h["base"]["energy_balance_residual_w"]), 1e-13)
        self.assertEqual(h["case"]["meta"]["top_channel"].size, 0)

    def test_saved_values_cover_twenty_pores_nineteen_throats_and_pngs(self):
        directory=Path(__file__).resolve().parents[1]/"tmp"/"equation_verification_1d_test"
        result=run_diagnostics(output_dir=directory)
        for region in ("channel_vapor", "rib_thermal"):
            for name, count in (("pores.csv",20),("throats.csv",19)):
                with (directory/region/name).open(encoding="utf-8") as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), count)
        self.assertEqual(len(result["summary"]["plots"]),7)
        self.assertTrue(all(Path(p).is_file() for p in result["summary"]["plots"]))
        self.assertTrue(all("physical_response" in p for p in result["summary"]["plots"]))
        for region,counts in (("channel_vapor",{"source_pores.csv":60,"temperature_pores.csv":60,"threshold_pores.csv":60}),
                              ("rib_thermal",{"heat_source_pores.csv":60,"conductivity_pores.csv":60,"latent_pores.csv":100})):
            for name,count in counts.items():
                with (directory/region/"physical_response"/name).open(encoding="utf-8") as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))),count)
        with (directory/"physical_response_summary.csv").open(encoding="utf-8") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))),8)


if __name__ == "__main__":
    unittest.main()
