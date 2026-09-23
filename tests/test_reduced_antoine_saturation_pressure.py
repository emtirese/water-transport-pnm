"""Reduced-route saturation pressure must use one OpenPNM Antoine property."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import openpnm as op

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.steps.reduced_saturation_pressure import (
    SATURATION_PRESSURE_MODEL,
    SATURATION_PRESSURE_PROPERTY,
    ensure_reduced_antoine_saturation_pressure,
    reduced_antoine_saturation_pressure_at_temperature,
)
from openpnm_project.steps.operating_point_boundary_conditions import (
    derive_boundary_conditions,
    water_saturation_pressure_pa,
)
from openpnm_project.steps.vapor_diffusion import _reduced_equilibrium_interface_log_xb


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


class TestReducedAntoineSaturationPressure(unittest.TestCase):
    def test_openpnm_antoine_pressure_is_positive_finite_monotonic_and_pa(self):
        temperatures = np.asarray([320., 330., 340., 350., 360., 370.])
        pn = op.network.Cubic(shape=[temperatures.size, 1, 1], spacing=1.0)
        pressure = ensure_reduced_antoine_saturation_pressure({"network": pn}, temperature_k=temperatures)
        self.assertTrue(np.all(np.isfinite(pressure)))
        self.assertTrue(np.all(pressure > 0.0))
        self.assertTrue(np.all(np.diff(pressure) > 0.0))
        # Water's vapor pressure is ~4.16e4 Pa at 350 K, confirming Pa rather than bar/kPa.
        self.assertGreater(pressure[3], 4.0e4)
        self.assertLess(pressure[3], 5.0e4)

    def test_reduced_pipeline_rh_eq16_and_eq17_share_the_antoine_property(self):
        bundle = run_main_case_stepwise(
            CONFIG,
            config_overrides={"output": {"directory": str(ROOT / "tmp" / "reduced_antoine_test")}, "plotting": {"fast_diagnostics_only": True}},
            enable_case_plots=False,
        )
        water = bundle["case_bundle"]["water"]
        self.assertIn(SATURATION_PRESSURE_PROPERTY, water)
        vapor = bundle["vapor_bundle"]
        rh = bundle["relative_humidity_bundle"]
        nucleation = bundle["reduced_nucleation_bundle"]
        self.assertEqual(vapor["transport_property_metadata"]["saturation_pressure_model"], SATURATION_PRESSURE_MODEL)
        np.testing.assert_allclose(rh["pore_water_saturation_pressure_pa"], water[SATURATION_PRESSURE_PROPERTY])
        sites = np.asarray(nucleation["pore.nucleation_site"], dtype=bool)
        self.assertTrue(np.any(sites))
        np.testing.assert_allclose(rh["pore_relative_humidity"][sites], 1.0, atol=1.0e-10)
        pressure = np.asarray(bundle["case_bundle"]["air"]["pore.pressure"], dtype=float)
        interface = np.asarray(vapor["interface_pores"], dtype=int)
        expected_xb = np.log(1.0 - np.asarray(water[SATURATION_PRESSURE_PROPERTY])[interface] / pressure[interface])
        np.testing.assert_allclose(vapor["interface_equilibrium_log_stagnant_mole_fraction"], expected_xb)

    def test_psat_at_or_above_total_pressure_is_rejected(self):
        pn = op.network.Cubic(shape=[2, 1, 1], spacing=1.0)
        air = op.phase.Air(network=pn)
        air["pore.temperature"] = np.asarray([370.0, 370.0])
        air["pore.pressure"] = np.asarray([5.0e4, 5.0e4])
        case = {"network": pn, "air": air, "latest_fourier_temperature_field_k": air["pore.temperature"]}
        ensure_reduced_antoine_saturation_pressure(case, temperature_k=air["pore.temperature"])
        with self.assertRaises(ValueError):
            _reduced_equilibrium_interface_log_xb(case, np.asarray([0]))

    def test_temperature_change_changes_equilibrium_xb(self):
        pn = op.network.Cubic(shape=[2, 1, 1], spacing=1.0)
        air = op.phase.Air(network=pn)
        air["pore.temperature"] = np.asarray([330.0, 370.0])
        air["pore.pressure"] = np.asarray([110000.0, 110000.0])
        case = {"network": pn, "air": air, "latest_fourier_temperature_field_k": air["pore.temperature"]}
        psat = ensure_reduced_antoine_saturation_pressure(case, temperature_k=air["pore.temperature"])
        xb, _ = _reduced_equilibrium_interface_log_xb(case, np.asarray([0, 1]))
        self.assertGreater(psat[1], psat[0])
        self.assertLess(xb[1], xb[0])

    def test_reduced_channel_reservoir_uses_antoine_at_prescribed_channel_temperature(self):
        temperature_k = 350.0
        channel_rh = 0.80
        config = {
            "project": {"case_name": "channel_antoine"},
            "liquid_model": {"active_mode": "reduced_aghighi_2017"},
            "validation": {"allow_relative_humidity_above_one": False},
            "electrode": {},
            "water_source": {"mode": "current_density"},
            "fluid": {
                "temperature_k": temperature_k,
                "total_pressure_pa": 110000.0,
                "oxygen_mole_fraction_dry_air": 0.21,
            },
            "operating_point": {
                "relative_humidity_cathode": channel_rh,
                "relative_humidity_anode": 1.0,
                "current_density_a_per_m2": 0.0,
                "cell_voltage_v": None,
                "overpotential_v": None,
                "oxygen_utilization": 0.30,
            },
        }
        bc = derive_boundary_conditions(config)
        expected_psat = reduced_antoine_saturation_pressure_at_temperature(temperature_k)
        expected_partial_pressure = channel_rh * expected_psat
        self.assertEqual(bc["water_saturation_pressure_model"], SATURATION_PRESSURE_MODEL)
        self.assertEqual(bc["water_saturation_pressure_temperature_source"], "prescribed channel temperature_k")
        self.assertAlmostEqual(bc["channel_water_vapor_partial_pressure_pa"], expected_partial_pressure, places=11)
        expected_xb = np.log(1.0 - expected_partial_pressure / float(bc["total_pressure_pa"]))
        actual_xb = np.log(1.0 - bc["channel_water_vapor_partial_pressure_pa"] / bc["total_pressure_pa"])
        self.assertAlmostEqual(actual_xb, expected_xb, places=14)

    def test_legacy_channel_reservoir_retains_buck_saturation_pressure(self):
        temperature_k = 350.0
        config = {
            "project": {"case_name": "legacy_channel"},
            "liquid_model": {"active_mode": "advanced_persistent_legacy"},
            "validation": {"allow_relative_humidity_above_one": False},
            "electrode": {},
            "water_source": {"mode": "current_density"},
            "fluid": {"temperature_k": temperature_k, "total_pressure_pa": 110000.0, "oxygen_mole_fraction_dry_air": 0.21},
            "operating_point": {
                "relative_humidity_cathode": 0.8, "relative_humidity_anode": 1.0,
                "current_density_a_per_m2": 0.0, "cell_voltage_v": None,
                "overpotential_v": None, "oxygen_utilization": 0.30,
            },
        }
        bc = derive_boundary_conditions(config)
        self.assertEqual(bc["water_saturation_pressure_model"], "project Buck equation")
        self.assertAlmostEqual(bc["water_saturation_pressure_pa"], water_saturation_pressure_pa(temperature_k), places=11)
