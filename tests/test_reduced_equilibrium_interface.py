"""Step-5 equilibrium-interface Dirichlet tests for the reduced route."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import openpnm as op

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.steps.case_setup import _add_reduced_h2o_vapor_transport_properties
from openpnm_project.steps.reduced_saturation_pressure import ensure_reduced_antoine_saturation_pressure
from openpnm_project.steps.vapor_diffusion import (
    _UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K,
    _openpnm_stagnant_film_vapor_diffusion,
    aggregate_liquid_phase_change_rates,
    log_variable_to_stagnant_mole_fraction,
    stagnant_mole_fraction_to_h2o_mole_fraction,
)


ROOT = Path(__file__).resolve().parents[1]
REDUCED_CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


def _interface_case(n_pores: int = 3, temperatures_k: np.ndarray | None = None):
    pn = op.network.Cubic(shape=[n_pores, 1, 1], spacing=1.0e-5)
    pn["pore.diameter"] = np.full(pn.Np, 5.0e-6)
    pn["throat.diameter"] = np.full(pn.Nt, 3.0e-6)
    pn.add_model(
        propname="throat.diffusive_size_factors",
        model=op.models.geometry.diffusive_size_factors.spheres_and_cylinders,
        pore_diameter="pore.diameter",
        throat_diameter="throat.diameter",
    )
    air = op.phase.Phase(network=pn)
    air["pore.temperature"] = 350.0 if temperatures_k is None else np.asarray(temperatures_k, dtype=float)
    air["pore.pressure"] = 110000.0
    _add_reduced_h2o_vapor_transport_properties(air, pn)
    pn.regenerate_models()
    air.regenerate_models()
    return {
        "network": pn,
        "air": air,
        "model_route": {"active_mode": "reduced_aghighi_2017"},
        "latest_fourier_temperature_field_k": np.asarray(air["pore.temperature"], dtype=float).copy(),
        "meta": {
            "bottom_face": np.asarray([0]),
            "top_channel": np.asarray([pn.Np - 1]),
            "top_rib": np.asarray([], dtype=int),
            "geometry": {"channel_length_m": 1.0e-5, "channel_width_m": 1.0e-5, "rib_width_m": 0.0},
        },
    }


def _config() -> dict:
    return {
        # This deliberately minimal synthetic network has no unambiguous
        # OpenPNM conduit-length model.  Use the explicitly supported
        # comparison conductance so these Eq.-17/Step-6 tests stay focused on
        # interface bookkeeping rather than paper Eq. (2)-(3) geometry.
        "reduced_vapor_transport": {
            "channel_boundary_mode": "paper_dirichlet",
            "conductance_model": "openpnm_size_factors",
        },
        "water_generation_model": {"generation_area_mode": "channel_rib_projected_area"},
    }


def _boundary_conditions(*, channel_rh_factor: float, generation_flux: float = 0.0, temperature_k: float = 350.0):
    pressure_pa = 110000.0
    pn = op.network.Cubic(shape=[1, 1, 1], spacing=1.0)
    p_sat = float(ensure_reduced_antoine_saturation_pressure({"network": pn}, temperature_k=np.asarray([temperature_k]))[0])
    p_channel = channel_rh_factor * p_sat
    return {
        "water_vapor_concentration_channel_mol_per_m3": p_channel / (_UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * temperature_k),
        "water_vapor_saturation_concentration_mol_per_m3": p_sat / (_UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * temperature_k),
        "channel_water_vapor_partial_pressure_pa": p_channel,
        "total_pressure_pa": pressure_pa,
        "temperature_k": temperature_k,
        "water_generation_molar_flux_mol_per_m2_s": generation_flux,
    }


class TestReducedEquilibriumInterface(unittest.TestCase):
    def _solve(self, *, channel_rh_factor: float, generation_flux: float = 0.0):
        return _openpnm_stagnant_film_vapor_diffusion(
            _config(),
            _interface_case(),
            _boundary_conditions(channel_rh_factor=channel_rh_factor, generation_flux=generation_flux),
            interface_pores=np.asarray([1]),
        )

    def test_interface_xb_star_is_exact_local_saturation_state(self):
        result = self._solve(channel_rh_factor=0.8)
        x_b_star = log_variable_to_stagnant_mole_fraction(result["interface_equilibrium_log_stagnant_mole_fraction"])[0]
        x_h2o_star = stagnant_mole_fraction_to_h2o_mole_fraction(x_b_star)
        expected = float(result["interface_saturation_pressure_pa"][0]) / 110000.0
        self.assertAlmostEqual(float(x_h2o_star), expected, places=14)

    def test_supersaturated_gas_condenses_with_positive_liquid_rate(self):
        result = self._solve(channel_rh_factor=1.2)
        self.assertGreater(result["pore.liquid_phase_change_rate_mol_per_s"][1], 0.0)
        self.assertGreater(result["pore.raw_openpnm_interface_rate_mol_per_s"][1], 0.0)
        self.assertGreater(result["total_condensation_rate_mol_per_s"], 0.0)
        self.assertEqual(result["total_evaporation_rate_mol_per_s"], 0.0)
        self.assertEqual(result["total_condensation_rate_mol_per_s"], result["total_liquid_phase_change_rate_mol_per_s"])

    def test_undersaturated_gas_evaporates_with_negative_liquid_rate(self):
        result = self._solve(channel_rh_factor=0.8)
        self.assertLess(result["pore.liquid_phase_change_rate_mol_per_s"][1], 0.0)
        self.assertLess(result["pore.raw_openpnm_interface_rate_mol_per_s"][1], 0.0)
        self.assertEqual(result["total_condensation_rate_mol_per_s"], 0.0)
        self.assertGreater(result["total_evaporation_rate_mol_per_s"], 0.0)
        self.assertLess(result["total_liquid_phase_change_rate_mol_per_s"], 0.0)

    def test_mixed_interface_rate_aggregation_keeps_condensation_and_evaporation_separate(self):
        scale = 3.0e-12
        result = aggregate_liquid_phase_change_rates(np.asarray([2.0, -1.0]) * scale)
        self.assertEqual(result["total_condensation_rate_mol_per_s"], 2.0 * scale)
        self.assertEqual(result["total_evaporation_rate_mol_per_s"], 1.0 * scale)
        self.assertEqual(result["total_liquid_phase_change_rate_mol_per_s"], 1.0 * scale)

    def test_exact_equilibrium_has_zero_interface_rate(self):
        result = self._solve(channel_rh_factor=1.0)
        self.assertAlmostEqual(result["pore.liquid_phase_change_rate_mol_per_s"][1], 0.0, delta=1.0e-20)

    def test_channel_interface_generation_rates_obey_signed_vapor_balance(self):
        result = self._solve(channel_rh_factor=0.8, generation_flux=0.01)
        residual = (
            result["generated_water_rate_mol_per_s"]
            - result["vapor_outlet_rate_mol_per_s"]
            - np.sum(result["pore.liquid_phase_change_rate_mol_per_s"])
        )
        self.assertAlmostEqual(residual, 0.0, delta=1.0e-20)
        self.assertAlmostEqual(result["vapor_mass_balance_error_mol_per_s"], 0.0, delta=1.0e-20)
        self.assertEqual(
            result["total_liquid_phase_change_rate_mol_per_s"],
            result["total_condensation_rate_mol_per_s"] - result["total_evaporation_rate_mol_per_s"],
        )

    def test_different_interface_temperatures_create_different_dirichlet_values(self):
        temperatures = np.asarray([350.0, 330.0, 350.0, 370.0, 350.0])
        result = _openpnm_stagnant_film_vapor_diffusion(
            _config(),
            _interface_case(n_pores=5, temperatures_k=temperatures),
            _boundary_conditions(channel_rh_factor=0.8),
            interface_pores=np.asarray([1, 3]),
        )
        values = result["interface_equilibrium_log_stagnant_mole_fraction"]
        self.assertNotEqual(values[0], values[1])
        self.assertGreater(values[0], values[1])  # lower T gives lower p_sat and thus larger x_B*

    def test_default_reduced_pipeline_remains_dry_without_interface_mask(self):
        bundle = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "operating_point": {"current_density_a_per_m2": 0.0, "relative_humidity_cathode": 0.5},
                "output": {"directory": str(ROOT / "tmp" / "reduced_step5_default_dry_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        vapor = bundle["vapor_bundle"]
        self.assertEqual(len(vapor["interface_pores"]), 0)
        self.assertEqual(vapor["phase_change_mode"], "disabled")
        self.assertEqual(vapor["vapor_flux_summary"]["phase_change_mode"], "disabled")
        self.assertTrue(np.all(vapor["pore.liquid_phase_change_rate_mol_per_s"] == 0.0))
        self.assertEqual(bundle["liquid_bundle"]["water_map_source"], "reduced_aghighi_2017_placeholder")

    def test_active_interface_reports_equilibrium_interface_mode(self):
        result = self._solve(channel_rh_factor=1.0)
        self.assertEqual(result["phase_change_mode"], "equilibrium_interface")
        self.assertEqual(result["vapor_flux_summary"]["phase_change_mode"], "equilibrium_interface")
