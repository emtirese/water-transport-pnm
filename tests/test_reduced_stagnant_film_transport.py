"""Step-4 tests for the reduced Aghighi--Gostick stagnant-film variable."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import openpnm as op

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.steps.case_setup import _add_reduced_h2o_vapor_transport_properties
from openpnm_project.steps.vapor_diffusion import (
    _UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K,
    _run_openpnm_stagnant_film_transport,
    h2o_concentration_to_mole_fraction,
    h2o_mole_fraction_to_concentration,
    h2o_mole_fraction_to_stagnant_mole_fraction,
    log_variable_to_stagnant_mole_fraction,
    stagnant_mole_fraction_to_h2o_mole_fraction,
    stagnant_mole_fraction_to_log_variable,
)


ROOT = Path(__file__).resolve().parents[1]
REDUCED_CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


def _small_stagnant_film_case():
    pn = op.network.Cubic(shape=[3, 1, 1], spacing=1.0e-5)
    pn["pore.diameter"] = np.full(pn.Np, 5.0e-6)
    pn["throat.diameter"] = np.full(pn.Nt, 3.0e-6)
    pn.add_model(
        propname="throat.diffusive_size_factors",
        model=op.models.geometry.diffusive_size_factors.spheres_and_cylinders,
        pore_diameter="pore.diameter",
        throat_diameter="throat.diameter",
    )
    air = op.phase.Phase(network=pn)
    air["pore.temperature"] = 350.0
    air["pore.pressure"] = 110000.0
    _add_reduced_h2o_vapor_transport_properties(air, pn)
    pn.regenerate_models()
    air.regenerate_models()
    return pn, air


class TestReducedStagnantFilmTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "output": {"directory": str(ROOT / "tmp" / "reduced_stagnant_film_transport_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )

    def test_fourier_temperature_is_synchronized_before_reduced_vapor_solve(self):
        air_temperature = np.asarray(self.bundle["case_bundle"]["air"]["pore.temperature"], dtype=float)
        fourier_temperature = np.asarray(self.bundle["heat_bundle"]["pore_temperature_k"], dtype=float)
        metadata = self.bundle["vapor_bundle"]["transport_property_metadata"]
        np.testing.assert_allclose(air_temperature, fourier_temperature)
        self.assertEqual(self.bundle["vapor_bundle"]["mode"], "openpnm_fickian_stagnant_film_log_xb")
        self.assertEqual(metadata["solver_quantity"], "pore.stagnant_gas_log_mole_fraction")
        self.assertGreater(metadata["h2o_vapor_diffusivity_max_m2_per_s"], metadata["h2o_vapor_diffusivity_min_m2_per_s"])

    def test_concentration_fickian_remains_an_explicit_reduced_comparison_mode(self):
        comparison = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "reduced_vapor_transport": {"formulation": "concentration_fickian"},
                "output": {"directory": str(ROOT / "tmp" / "reduced_concentration_comparison_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        self.assertEqual(comparison["vapor_bundle"]["mode"], "openpnm_fickian")

    def test_uniform_temperature_pressure_conductance_matches_c_total_times_molecular_conductance(self):
        _, air = _small_stagnant_film_case()
        molecular = np.asarray(air["throat.h2o_vapor_diffusive_conductance"], dtype=float)
        transformed = np.asarray(air["throat.stagnant_film_diffusive_conductance"], dtype=float)
        c_total = 110000.0 / (_UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * 350.0)
        np.testing.assert_allclose(transformed, c_total * molecular)

    def test_nonuniform_temperature_conductance_uses_openpnm_local_series_resistance(self):
        pn, air = _small_stagnant_film_case()
        air["pore.temperature"] = np.asarray([330.0, 350.0, 370.0])
        air.regenerate_models(
            propnames=[
                "pore.h2o_vapor_diffusivity",
                "throat.h2o_vapor_diffusivity",
                "throat.h2o_vapor_diffusive_conductance",
                "pore.stagnant_film_transport_coefficient",
                "throat.stagnant_film_transport_coefficient",
                "throat.stagnant_film_diffusive_conductance",
            ]
        )
        conns = np.asarray(pn["throat.conns"], dtype=int)
        size_factors = np.asarray(pn["throat.diffusive_size_factors"], dtype=float)
        pore_coefficient = np.asarray(air["pore.stagnant_film_transport_coefficient"], dtype=float)
        throat_coefficient = np.asarray(air["throat.stagnant_film_transport_coefficient"], dtype=float)
        expected = 1.0 / (
            1.0 / (size_factors[:, 0] * pore_coefficient[conns[:, 0]])
            + 1.0 / (size_factors[:, 1] * throat_coefficient)
            + 1.0 / (size_factors[:, 2] * pore_coefficient[conns[:, 1]])
        )
        np.testing.assert_allclose(air["throat.stagnant_film_diffusive_conductance"], expected)

    def test_prescribed_channel_composition_is_independent_of_adjacent_gdl_temperature(self):
        cool_rib = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "thermal": {"rib_temperature_K": 335.0},
                "output": {"directory": str(ROOT / "tmp" / "reduced_stagnant_film_cool_rib_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        warm_rib = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "thermal": {"rib_temperature_K": 365.0},
                "output": {"directory": str(ROOT / "tmp" / "reduced_stagnant_film_warm_rib_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        cool_meta = cool_rib["vapor_bundle"]["transport_property_metadata"]
        warm_meta = warm_rib["vapor_bundle"]["transport_property_metadata"]
        self.assertNotEqual(
            float(np.mean(cool_rib["heat_bundle"]["pore_temperature_k"])),
            float(np.mean(warm_rib["heat_bundle"]["pore_temperature_k"])),
        )
        self.assertEqual(cool_meta["channel_h2o_mole_fraction"], warm_meta["channel_h2o_mole_fraction"])
        self.assertEqual(cool_meta["channel_log_stagnant_mole_fraction"], warm_meta["channel_log_stagnant_mole_fraction"])

    def test_paper_dirichlet_default_is_independent_of_channel_mass_transfer_coefficient(self):
        low_km = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "vapor_boundary": {"channel_mass_transfer_coefficient_m_per_s": 1.0e-4},
                "output": {"directory": str(ROOT / "tmp" / "reduced_stagnant_film_low_km_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        high_km = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "vapor_boundary": {"channel_mass_transfer_coefficient_m_per_s": 100.0},
                "output": {"directory": str(ROOT / "tmp" / "reduced_stagnant_film_high_km_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        np.testing.assert_allclose(
            low_km["vapor_bundle"]["pore.h2o_vapor_concentration"],
            high_km["vapor_bundle"]["pore.h2o_vapor_concentration"],
        )

    def test_conversion_helpers_are_forward_backward_consistent(self):
        temperature = np.asarray([330.0, 350.0, 370.0])
        pressure = np.asarray([90000.0, 110000.0, 150000.0])
        x_h2o = np.asarray([0.0, 0.10, 0.35])
        concentration = h2o_mole_fraction_to_concentration(x_h2o, temperature_k=temperature, pressure_pa=pressure)
        recovered_x_h2o = h2o_concentration_to_mole_fraction(
            concentration, temperature_k=temperature, pressure_pa=pressure
        )
        x_b = h2o_mole_fraction_to_stagnant_mole_fraction(recovered_x_h2o)
        log_x_b = stagnant_mole_fraction_to_log_variable(x_b)
        recovered_x_b = log_variable_to_stagnant_mole_fraction(log_x_b)
        np.testing.assert_allclose(recovered_x_h2o, x_h2o)
        np.testing.assert_allclose(recovered_x_b, x_b)
        np.testing.assert_allclose(stagnant_mole_fraction_to_h2o_mole_fraction(recovered_x_b), x_h2o)

    def test_transform_is_finite_over_operating_relative_humidity_range(self):
        # At PEMFC operating conditions x_H2O remains below one over RH=0..1.
        rh = np.linspace(0.0, 1.0, 11)
        x_h2o = rh * 0.40
        x_b = h2o_mole_fraction_to_stagnant_mole_fraction(x_h2o)
        log_x_b = stagnant_mole_fraction_to_log_variable(x_b)
        self.assertTrue(np.all(np.isfinite(log_x_b)))
        self.assertTrue(np.all(log_x_b <= 0.0))

    def test_equal_compositions_produce_zero_flux(self):
        pn, air = _small_stagnant_film_case()
        x_b_channel = 0.85
        fd, log_x_b = _run_openpnm_stagnant_film_transport(
            pn,
            air,
            top_channel=np.asarray([pn.Np - 1]),
            bottom=np.asarray([0]),
            channel_log_stagnant_mole_fraction=float(np.log(x_b_channel)),
            bottom_rates=np.asarray([0.0]),
            channel_boundary_model="dirichlet",
            channel_transformed_conductance_mol_per_s=np.zeros(pn.Np),
        )
        self.assertAlmostEqual(float(np.sum(fd.rate(pores=[pn.Np - 1]))), 0.0, delta=1.0e-20)
        np.testing.assert_allclose(log_x_b, np.log(x_b_channel))

    def test_positive_h2o_source_has_correct_transformed_flux_sign_and_is_conservative(self):
        pn, air = _small_stagnant_film_case()
        source_rate = 1.0e-12
        channel_x_b = 0.90
        fd, log_x_b = _run_openpnm_stagnant_film_transport(
            pn,
            air,
            top_channel=np.asarray([pn.Np - 1]),
            bottom=np.asarray([0]),
            channel_log_stagnant_mole_fraction=float(np.log(channel_x_b)),
            bottom_rates=np.asarray([source_rate]),
            channel_boundary_model="dirichlet",
            channel_transformed_conductance_mol_per_s=np.zeros(pn.Np),
        )
        outlet_rate = abs(float(np.sum(fd.rate(pores=[pn.Np - 1]))))
        # Water generation lowers x_B at the source; therefore the physical
        # H2O flux toward the channel has X_B,channel > X_B,source.
        self.assertGreater(log_x_b[pn.Np - 1], log_x_b[0])
        self.assertAlmostEqual(outlet_rate, source_rate, delta=source_rate * 1.0e-12)
