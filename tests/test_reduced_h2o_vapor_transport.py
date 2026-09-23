"""Focused coverage for Step 3 reduced H2O vapor transport properties."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import openpnm as op

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.steps.case_setup import _add_reduced_h2o_vapor_transport_properties


ROOT = Path(__file__).resolve().parents[1]
REDUCED_CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


def _small_h2o_phase(*, temperature_k: float, pressure_pa: float):
    """Create a dry three-pore OpenPNM case using the production H2O property."""
    pn = op.network.Cubic(shape=[3, 1, 1], spacing=1.0e-5)
    pn["pore.diameter"] = np.full(pn.Np, 5.0e-6)
    pn["throat.diameter"] = np.full(pn.Nt, 3.0e-6)
    pn.add_model(
        propname="throat.diffusive_size_factors",
        model=op.models.geometry.diffusive_size_factors.spheres_and_cylinders,
        pore_diameter="pore.diameter",
        throat_diameter="throat.diameter",
    )
    phase = op.phase.Phase(network=pn)
    phase["pore.temperature"] = float(temperature_k)
    phase["pore.pressure"] = float(pressure_pa)
    _add_reduced_h2o_vapor_transport_properties(phase, pn)
    pn.regenerate_models()
    phase.regenerate_models()
    return pn, phase


class TestReducedH2OVaporTransport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reduced_bundle = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "output": {"directory": str(ROOT / "tmp" / "reduced_h2o_vapor_transport_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )

    def test_reduced_route_uses_positive_finite_explicit_h2o_property(self):
        air = self.reduced_bundle["case_bundle"]["air"]
        vapor = self.reduced_bundle["vapor_bundle"]
        metadata = vapor["transport_property_metadata"]
        h2o_diffusivity = np.asarray(air["pore.h2o_vapor_diffusivity"], dtype=float)

        self.assertTrue(np.all(np.isfinite(h2o_diffusivity)))
        self.assertTrue(np.all(h2o_diffusivity > 0.0))
        self.assertEqual(metadata["diffusivity_property"], "pore.h2o_vapor_diffusivity")
        self.assertEqual(metadata["conductance_property"], "throat.h2o_vapor_diffusive_conductance")
        self.assertIn("H2O vapor", metadata["species_pair_or_mixture_interpretation"])
        self.assertIn("gas_mixture_fesg", metadata["diffusivity_model"])
        # The generic Air property is retained on the phase for legacy routes,
        # but this reduced solve must have selected the distinct H2O property.
        self.assertFalse(np.allclose(h2o_diffusivity, np.asarray(air["pore.diffusivity"], dtype=float)))

    def test_fuller_h2o_diffusivity_increases_with_temperature(self):
        _, low_temperature = _small_h2o_phase(temperature_k=320.0, pressure_pa=110000.0)
        _, high_temperature = _small_h2o_phase(temperature_k=360.0, pressure_pa=110000.0)
        self.assertGreater(
            float(np.mean(high_temperature["pore.h2o_vapor_diffusivity"])),
            float(np.mean(low_temperature["pore.h2o_vapor_diffusivity"])),
        )

    def test_fuller_h2o_diffusivity_decreases_with_pressure(self):
        _, low_pressure = _small_h2o_phase(temperature_k=350.0, pressure_pa=90000.0)
        _, high_pressure = _small_h2o_phase(temperature_k=350.0, pressure_pa=150000.0)
        self.assertGreater(
            float(np.mean(low_pressure["pore.h2o_vapor_diffusivity"])),
            float(np.mean(high_pressure["pore.h2o_vapor_diffusivity"])),
        )

    def test_dry_openpnm_fickian_case_is_finite_and_conservative(self):
        pn, phase = _small_h2o_phase(temperature_k=350.0, pressure_pa=110000.0)
        algorithm = op.algorithms.FickianDiffusion(network=pn, phase=phase)
        algorithm.settings["quantity"] = "pore.h2o_vapor_concentration"
        algorithm.settings["conductance"] = "throat.h2o_vapor_diffusive_conductance"
        algorithm.set_value_BC(pores=[0], values=3.0)
        algorithm.set_value_BC(pores=[pn.Np - 1], values=1.0)
        algorithm.run()

        flux_left = float(np.sum(algorithm.rate(pores=[0])))
        flux_right = float(np.sum(algorithm.rate(pores=[pn.Np - 1])))
        self.assertTrue(np.isfinite(flux_left))
        self.assertTrue(np.isfinite(flux_right))
        self.assertGreater(abs(flux_left), 0.0)
        self.assertAlmostEqual(flux_left + flux_right, 0.0, delta=abs(flux_left) * 1.0e-12)

    def test_reduced_dry_pipeline_flux_is_finite_and_conservative(self):
        vapor = self.reduced_bundle["vapor_bundle"]
        outlet = float(vapor["vapor_outlet_rate_mol_per_s"])
        residual = float(vapor["vapor_mass_balance_error_mol_per_s"])
        source = float(vapor["net_vapor_source_rate_mol_per_s"])
        self.assertIn(vapor["mode"], {"openpnm_fickian", "openpnm_fickian_stagnant_film_log_xb"})
        self.assertTrue(np.isfinite(outlet))
        self.assertAlmostEqual(residual, 0.0, delta=max(abs(source) * 1.0e-12, 1.0e-18))
