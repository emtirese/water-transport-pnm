"""Tests for conservative mapping of interface rates into the vapor balance."""

from __future__ import annotations

import unittest

import numpy as np
import openpnm as op

from openpnm_project.steps.interfacial_phase_change import apply_interfacial_phase_change


def _case(shape: list[int], conductance: list[float]) -> dict:
    network = op.network.Cubic(shape=shape)
    network["pore.volume"] = np.full(network.Np, 1.0e-12)
    air = op.phase.Phase(network=network)
    air["throat.h2o_vapor_diffusive_conductance"] = np.asarray(conductance, dtype=float)
    return {"network": network, "air": air}


def _config() -> dict:
    return {
        "interfacial_phase_change": {
            "enabled": True,
            "pseudo_time_s": 1.0,
            "water_density_kg_per_m3": 997.0,
            "latent_heat_vaporization_j_per_mol": 40_650.0,
        }
    }


class TestInterfacialPhaseChangeVaporMapping(unittest.TestCase):
    def test_one_interface_maps_condensation_to_its_gas_pore_sink(self):
        case = _case([2, 1, 1], [2.0])
        result = apply_interfacial_phase_change(
            _config(),
            case,
            {
                "pore_water_vapor_concentration_mol_per_m3": np.array([3.0, 0.0]),
                "pore_water_vapor_saturation_concentration_mol_per_m3": np.array([1.0, 1.0]),
            },
            {
                "throat_gas_liquid_interface_mask": np.array([True]),
                "pore_liquid_mask": np.array([False, True]),
                "pore_liquid_volume_m3": np.array([0.0, 1.0e-12]),
            },
        )

        np.testing.assert_array_equal(result["throat_gas_pore_index"], np.array([0]))
        np.testing.assert_allclose(result["throat_interfacial_phase_change_rate_mol_per_s"], [4.0])
        np.testing.assert_allclose(result["pore_vapor_phase_change_source_mol_per_s"], [-4.0, 0.0])
        self.assertTrue(result["vapor_phase_change_mapping_within_tolerance"])
        self.assertAlmostEqual(result["vapor_phase_change_mapping_error_mol_per_s"], 0.0)

    def test_multiple_interfaces_preserve_each_contribution_and_total(self):
        case = _case([3, 1, 1], [2.0, 3.0])
        result = apply_interfacial_phase_change(
            _config(),
            case,
            {
                "pore_water_vapor_concentration_mol_per_m3": np.array([2.0, 0.0, 2.0]),
                "pore_water_vapor_saturation_concentration_mol_per_m3": np.ones(3),
            },
            {
                "throat_gas_liquid_interface_mask": np.array([True, True]),
                "pore_liquid_mask": np.array([False, True, False]),
                "pore_liquid_volume_m3": np.array([0.0, 1.0e-12, 0.0]),
            },
        )

        np.testing.assert_array_equal(result["throat_gas_pore_index"], np.array([0, 2]))
        np.testing.assert_allclose(result["throat_interfacial_phase_change_rate_mol_per_s"], [2.0, 3.0])
        np.testing.assert_allclose(result["pore_vapor_phase_change_source_mol_per_s"], [-2.0, 0.0, -3.0])
        self.assertAlmostEqual(
            result["total_vapor_phase_change_source_rate_mol_per_s"],
            -result["total_interfacial_phase_change_rate_mol_per_s"],
        )
        self.assertTrue(result["vapor_phase_change_mapping_within_tolerance"])

