"""Focused post-processing tests for the reduced validation dashboard."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from openpnm_project.diagnostics import run_validation_dashboard


ROOT = Path(__file__).resolve().parents[1]


class _Network(dict):
    Np = 4
    Nt = 3


def _bundle(*, sites: bool) -> dict:
    network = _Network(
        {
            "pore.coords": np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]]),
            "throat.conns": np.asarray([[0, 1], [1, 2], [2, 3]]),
            "pore.diameter": np.full(4, 10.0e-6),
            "throat.diameter": np.full(3, 5.0e-6),
            "throat.length": np.full(3, 20.0e-6),
        }
    )
    dry_xb = np.asarray([-0.10, -0.12, -0.15, -0.20])
    site_mask = np.asarray([False, sites, False, False])
    return {
        "config": {"liquid_model": {"active_mode": "reduced_aghighi_2017"}, "thermal": {"rib_temperature_K": 350.15}},
        "summary": {"model_route": {"active_mode": "reduced_aghighi_2017"}},
        "network_bundle": {"network": network},
        "case_bundle": {"meta": {"bottom_face": np.asarray([0]), "top_rib": np.asarray([3]), "top_channel": np.asarray([2])}, "air": {"pore.pressure": np.full(4, 101325.0), "pore.h2o_vapor_diffusivity": np.full(4, 2.5e-5)}},
        "heat_bundle": {"pore_temperature_k": np.asarray([352.0, 351.0, 350.5, 350.15]), "energy_balance_note": "not available from current results"},
        "vapor_bundle": {
            "pore.stagnant_gas_log_mole_fraction": dry_xb + (0.01 if sites else 0.0),
            "pore.h2o_vapor_mole_fraction": 1.0 - np.exp(dry_xb + (0.01 if sites else 0.0)),
            "wet_pore_mask": site_mask,
            "interface_pores": np.flatnonzero(site_mask),
            "pore.liquid_phase_change_rate_mol_per_s": np.asarray([0.0, 2e-12 if sites else 0.0, 0.0, 0.0]),
            "throat.stagnant_film_diffusive_conductance_dry": np.full(3, 1e-12),
            "vapor_mass_balance_error_mol_per_s": 0.0,
            "total_condensation_rate_mol_per_s": 2e-12 if sites else 0.0,
            "total_evaporation_rate_mol_per_s": 0.0,
            "total_liquid_phase_change_rate_mol_per_s": 2e-12 if sites else 0.0,
            "transport_property_metadata": {"conductance_formula": "Aghighi-Gostick Eq. (2)/(3)"},
        },
        "relative_humidity_bundle": {"pore_relative_humidity": np.asarray([0.8, 1.0 if sites else 0.9, 0.8, 0.7])},
        "reduced_nucleation_bundle": {
            "pre_nucleation_log_stagnant_mole_fraction": dry_xb,
            "pre_nucleation_h2o_mole_fraction": 1.0 - np.exp(dry_xb),
            "pre_nucleation_relative_humidity": np.asarray([0.8, 1.1 if sites else 0.9, 0.8, 0.7]),
            "pore.nucleation_candidate": site_mask,
            "pore.nucleation_site": site_mask,
            "pore.eq16_r1_mol_per_s": np.asarray([0.0, -1e-12 if sites else 0.0, 0.0, 0.0]),
            "pore.eq16_r2_mol_per_s": np.asarray([0.0, -2e-12 if sites else 0.0, 0.0, 0.0]),
            "pore.eq16_paper_rate_change_mol_per_s": np.asarray([0.0, -1e-12 if sites else 0.0, 0.0, 0.0]),
            "nucleation_site_equilibrium_log_stagnant_mole_fraction": np.asarray([-0.11]) if sites else np.asarray([]),
        },
        "boundary_conditions": {},
        "output_dir": Path("unused"),
    }


class TestValidationDashboard(unittest.TestCase):
    def test_disabled_dashboard_writes_nothing(self):
        bundle = _bundle(sites=False)
        original = bundle["vapor_bundle"]["pore.stagnant_gas_log_mole_fraction"].copy()
        result = run_validation_dashboard(bundle, enabled=False)
        self.assertFalse(result["enabled"])
        np.testing.assert_array_equal(bundle["vapor_bundle"]["pore.stagnant_gas_log_mole_fraction"], original)

    def test_dashboard_handles_no_sites_and_saves_postprocessing(self):
        directory = ROOT / "tmp" / "validation_dashboard_test_no_sites"
        result = run_validation_dashboard(_bundle(sites=False), show_plots=False, save_plots=True, output_dir=directory)
        self.assertTrue(Path(result["summary_path"]).is_file())
        self.assertTrue((directory / "00_network_geometry.png").is_file())
        self.assertTrue((directory / "04_RH_field.png").is_file())
        self.assertIn("6: PASS | Eq. (17)", Path(result["summary_path"]).read_text(encoding="utf-8"))

    def test_dashboard_handles_an_eq16_eq17_site_without_resolving(self):
        bundle = _bundle(sites=True)
        before = bundle["vapor_bundle"]["pore.stagnant_gas_log_mole_fraction"].copy()
        directory = ROOT / "tmp" / "validation_dashboard_test_site"
        result = run_validation_dashboard(bundle, show_plots=False, save_plots=True, output_dir=directory)
        self.assertTrue((directory / "05_eq16_example_pore.png").is_file())
        self.assertTrue((directory / "06_eq17_rates.png").is_file())
        self.assertEqual(result["rows"][5]["status"], "PASS")
        np.testing.assert_array_equal(bundle["vapor_bundle"]["pore.stagnant_gas_log_mole_fraction"], before)
