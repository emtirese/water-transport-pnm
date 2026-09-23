"""Step-6 synthetic wet-mask topology tests for reduced stagnant-film vapor."""

from __future__ import annotations

import unittest

import numpy as np

from tests.test_reduced_equilibrium_interface import _boundary_conditions, _config, _interface_case
from openpnm_project.steps.vapor_diffusion import _openpnm_stagnant_film_vapor_diffusion


def _solve_with_mask(mask: np.ndarray, *, generation_flux: float = 0.0, temperatures: np.ndarray | None = None):
    case = _interface_case(n_pores=len(mask), temperatures_k=temperatures)
    return _openpnm_stagnant_film_vapor_diffusion(
        _config(),
        case,
        _boundary_conditions(channel_rh_factor=0.8, generation_flux=generation_flux),
        wet_pore_mask=np.asarray(mask, dtype=bool),
    )


class TestReducedWetTopology(unittest.TestCase):
    def test_dry_dry_conductance_equals_preserved_dry_property(self):
        result = _solve_with_mask(np.asarray([False, False, False]))
        np.testing.assert_allclose(
            result["throat.stagnant_film_diffusive_conductance"],
            result["throat.stagnant_film_diffusive_conductance_dry"],
        )

    def test_dry_wet_throats_remain_active(self):
        result = _solve_with_mask(np.asarray([False, True, False]))
        np.testing.assert_allclose(
            result["throat.stagnant_film_diffusive_conductance"],
            result["throat.stagnant_film_diffusive_conductance_dry"],
        )
        np.testing.assert_array_equal(result["interface_pores"], np.asarray([1]))

    def test_wet_wet_throat_is_exactly_zero(self):
        result = _solve_with_mask(np.asarray([False, True, True, False]))
        active = result["throat.stagnant_film_diffusive_conductance"]
        dry = result["throat.stagnant_film_diffusive_conductance_dry"]
        self.assertEqual(active[1], 0.0)
        self.assertGreater(dry[1], 0.0)
        self.assertGreater(active[0], 0.0)
        self.assertGreater(active[2], 0.0)

    def test_adjacent_wet_pores_at_different_temperatures_have_no_direct_vapor_flux(self):
        result = _solve_with_mask(
            np.asarray([False, True, True, False]), temperatures=np.asarray([350.0, 330.0, 370.0, 350.0])
        )
        self.assertEqual(result["throat.stagnant_film_diffusive_conductance"][1], 0.0)
        self.assertNotEqual(
            result["interface_equilibrium_log_stagnant_mole_fraction"][0],
            result["interface_equilibrium_log_stagnant_mole_fraction"][1],
        )

    def test_only_gas_side_wet_pores_receive_eq17_rates_and_internal_wet_pore_is_excluded(self):
        result = _solve_with_mask(np.asarray([False, True, True, True, False]), generation_flux=0.01)
        np.testing.assert_array_equal(result["interface_pores"], np.asarray([1, 3]))
        np.testing.assert_array_equal(result["internal_wet_pores"], np.asarray([2]))
        self.assertEqual(result["pore.liquid_phase_change_rate_mol_per_s"][2], 0.0)
        self.assertEqual(result["pore.raw_openpnm_interface_rate_mol_per_s"][2], 0.0)

    def test_resetting_mask_restores_original_dry_conductance(self):
        case = _interface_case(n_pores=4)
        _openpnm_stagnant_film_vapor_diffusion(
            _config(), case, _boundary_conditions(channel_rh_factor=0.8), wet_pore_mask=np.asarray([False, True, True, False])
        )
        reset = _openpnm_stagnant_film_vapor_diffusion(
            _config(), case, _boundary_conditions(channel_rh_factor=0.8), wet_pore_mask=np.zeros(4, dtype=bool)
        )
        np.testing.assert_allclose(
            reset["throat.stagnant_film_diffusive_conductance"],
            reset["throat.stagnant_film_diffusive_conductance_dry"],
        )

    def test_global_vapor_balance_remains_conservative(self):
        result = _solve_with_mask(np.asarray([False, True, False]), generation_flux=0.01)
        residual = (
            result["generated_water_rate_mol_per_s"]
            - result["vapor_outlet_rate_mol_per_s"]
            - result["total_liquid_phase_change_rate_mol_per_s"]
        )
        self.assertAlmostEqual(residual, 0.0, delta=1.0e-20)

