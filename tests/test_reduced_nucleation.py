"""Step-7 strict Eq.-16 nucleation tests for the reduced route."""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np

from openpnm_project.pipeline import run_main_case_stepwise
from openpnm_project.steps.reduced_nucleation import (
    _compute_eq16_nucleation_rates,
    detect_reduced_nucleation,
    finalize_reduced_nucleation,
)

from tests.test_reduced_equilibrium_interface import _interface_case


ROOT = Path(__file__).resolve().parents[1]
REDUCED_CONFIG = ROOT / "configs" / "reduced_aghighi_2017_development_config.json"


def _detect_for_rh(values: np.ndarray):
    case = _interface_case(n_pores=len(values))
    vapor = {
        "pore.h2o_vapor_mole_fraction": np.full(len(values), 0.1),
        "pore.stagnant_gas_log_mole_fraction": np.full(len(values), np.log(0.9)),
        "throat.stagnant_film_diffusive_conductance_dry": np.asarray(
            case["air"]["throat.stagnant_film_diffusive_conductance"], dtype=float
        ).copy(),
    }
    rh = {
        "pore_relative_humidity": np.asarray(values, dtype=float),
        "pore_temperature_k": np.full(len(values), 350.0),
    }
    return detect_reduced_nucleation(case, rh, vapor)


class TestReducedNucleation(unittest.TestCase):
    def test_rh_below_or_at_one_does_not_nucleate(self):
        result = _detect_for_rh(np.asarray([0.9, 1.0, 0.95]))
        self.assertFalse(np.any(result["pore.nucleation_candidate"]))
        self.assertFalse(np.any(result["pore.nucleation_site"]))

    def test_strict_rh_above_one_in_eligible_dry_pore_nucleates_without_102_threshold(self):
        result = _detect_for_rh(np.asarray([0.9, 1.0000001, 0.9]))
        self.assertTrue(result["pore.nucleation_candidate"][1])
        self.assertTrue(result["pore.nucleation_site"][1])
        self.assertEqual(result["criterion"], "RH_p > 1.0 (strict)")

    def test_all_eligible_supersaturated_pores_are_selected_without_size_or_count_truncation(self):
        result = _detect_for_rh(np.asarray([0.9, 1.01, 1.20, 1.00001, 0.9]))
        np.testing.assert_array_equal(np.flatnonzero(result["pore.nucleation_site"]), np.asarray([1, 2, 3]))
        self.assertEqual(result["supersaturated_unconstrained_eligible_pore_count"], 3)

    def test_selection_is_independent_of_pore_diameter(self):
        rh_values = np.asarray([0.9, 1.01, 1.20, 0.9])
        first_case = _interface_case(n_pores=4)
        second_case = _interface_case(n_pores=4)
        second_case["network"]["pore.diameter"] = np.asarray([1.0e-6, 50.0e-6, 2.0e-6, 80.0e-6])
        first_vapor = {
            "pore.h2o_vapor_mole_fraction": np.full(4, 0.1),
            "pore.stagnant_gas_log_mole_fraction": np.full(4, np.log(0.9)),
            "throat.stagnant_film_diffusive_conductance_dry": np.asarray(
                first_case["air"]["throat.stagnant_film_diffusive_conductance"], dtype=float
            ).copy(),
        }
        second_vapor = {
            "pore.h2o_vapor_mole_fraction": np.full(4, 0.1),
            "pore.stagnant_gas_log_mole_fraction": np.full(4, np.log(0.9)),
            "throat.stagnant_film_diffusive_conductance_dry": np.asarray(
                second_case["air"]["throat.stagnant_film_diffusive_conductance"], dtype=float
            ).copy(),
        }
        rh = {"pore_relative_humidity": rh_values, "pore_temperature_k": np.full(4, 350.0)}
        first = detect_reduced_nucleation(first_case, rh, first_vapor)
        second = detect_reduced_nucleation(second_case, rh, second_vapor)
        np.testing.assert_array_equal(first["pore.nucleation_site"], second["pore.nucleation_site"])

    def test_constrained_supersaturation_is_reported_but_not_converted_to_site(self):
        result = _detect_for_rh(np.asarray([1.1, 1.1, 1.1]))
        self.assertTrue(result["pore.nucleation_candidate"][0])
        self.assertTrue(result["pore.nucleation_candidate"][2])
        self.assertFalse(result["pore.nucleation_site"][0])
        self.assertFalse(result["pore.nucleation_site"][2])
        self.assertEqual(result["supersaturated_bottom_source_boundary_pore_count"], 1)
        self.assertEqual(result["supersaturated_channel_boundary_pore_count"], 1)


    def test_eq16_uses_dry_local_balance_and_positive_project_condensation_sign(self):
        case = _interface_case(n_pores=3)
        g = np.asarray([2.0, 3.0])
        # Choose the dry centre value so its source-free dry balance is exactly zero.
        x_left = -0.12
        x_right = -0.08
        x_center = (g[0] * x_left + g[1] * x_right) / np.sum(g)
        dry_x = np.asarray([x_left, x_center, x_right])
        x_sat_center = x_center + 0.01  # supersaturated water means dry X_B is below X_B*.
        result = _compute_eq16_nucleation_rates(
            case["network"],
            site_mask=np.asarray([False, True, False]),
            dry_log_xb=dry_x,
            dry_throat_conductance_mol_per_s=g,
            saturation_log_xb_at_sites=np.asarray([x_sat_center]),
        )
        self.assertAlmostEqual(result["pore.eq16_r1_mol_per_s"][1], 0.0, delta=1.0e-15)
        expected_r2 = g[0] * (x_left - x_sat_center) + g[1] * (x_right - x_sat_center)
        self.assertAlmostEqual(result["pore.eq16_r2_mol_per_s"][1], expected_r2, delta=1.0e-15)
        self.assertLess(result["pore.eq16_paper_rate_change_mol_per_s"][1], 0.0)
        self.assertGreater(result["pore.eq16_nucleation_rate_change_mol_per_s"][1], 0.0)
        self.assertAlmostEqual(
            result["pore.eq16_nucleation_rate_change_mol_per_s"][1],
            -result["pore.eq16_paper_rate_change_mol_per_s"][1],
            delta=1.0e-15,
        )

    def test_finalize_keeps_dry_eq16_distinct_from_post_resolve_eq17(self):
        nucleation = {
            "pore.nucleation_site": np.asarray([False, True, True, False]),
            "pre_nucleation_relative_humidity": np.asarray([0.8, 1.1, 1.2, 0.8]),
            "pore.eq16_r1_mol_per_s": np.asarray([0.0, 0.0, 0.0, 0.0]),
            "pore.eq16_r2_mol_per_s": np.asarray([0.0, -2.0, -3.0, 0.0]),
            "pore.eq16_paper_rate_change_mol_per_s": np.asarray([0.0, -2.0, -3.0, 0.0]),
            "pore.eq16_nucleation_rate_change_mol_per_s": np.asarray([0.0, 2.0, 3.0, 0.0]),
        }
        eq17 = np.asarray([0.0, 0.6, 1.4, 0.0])
        finalized = finalize_reduced_nucleation(
            nucleation,
            {"pore.liquid_phase_change_rate_mol_per_s": eq17},
            {"pore_relative_humidity": np.asarray([0.8, 1.0, 1.0, 0.8])},
        )
        np.testing.assert_array_equal(
            finalized["pore.eq16_nucleation_rate_change_mol_per_s"], np.asarray([0.0, 2.0, 3.0, 0.0])
        )
        np.testing.assert_array_equal(finalized["pore.nucleation_site_eq17_rate_mol_per_s"], eq17)
        self.assertFalse(
            np.allclose(
                finalized["pore.eq16_nucleation_rate_change_mol_per_s"],
                finalized["pore.nucleation_site_eq17_rate_mol_per_s"],
            )
        )

    def test_pipeline_resolves_nucleated_sites_to_local_equilibrium_without_liquid_volume(self):
        bundle = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "output": {"directory": str(ROOT / "tmp" / "reduced_step7_nucleation_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        nucleation = bundle["reduced_nucleation_bundle"]
        sites = np.asarray(nucleation["pore.nucleation_site"], dtype=bool)
        rh_after = np.asarray(nucleation["post_nucleation_relative_humidity"], dtype=float)
        vapor = bundle["vapor_bundle"]
        self.assertGreater(np.count_nonzero(sites), 0)
        np.testing.assert_allclose(rh_after[sites], 1.0, atol=1.0e-10)
        self.assertTrue(np.all(np.isfinite(vapor["pore.liquid_phase_change_rate_mol_per_s"][sites])))
        np.testing.assert_allclose(
            vapor["pore.condensation_rate_mol_per_s"],
            np.maximum(vapor["pore.liquid_phase_change_rate_mol_per_s"], 0.0),
        )
        np.testing.assert_allclose(
            vapor["pore.evaporation_rate_mol_per_s"],
            np.maximum(-vapor["pore.liquid_phase_change_rate_mol_per_s"], 0.0),
        )
        self.assertEqual(bundle["liquid_bundle"]["water_map_source"], "reduced_aghighi_2017_placeholder")
        self.assertTrue(np.all(vapor["pore.condensed_water_mol"] == 0.0))
        self.assertAlmostEqual(vapor["vapor_mass_balance_error_mol_per_s"], 0.0, delta=1.0e-18)

    def test_subsaturated_default_like_case_remains_dry(self):
        bundle = run_main_case_stepwise(
            REDUCED_CONFIG,
            config_overrides={
                "operating_point": {"current_density_a_per_m2": 0.0, "relative_humidity_cathode": 0.5},
                "output": {"directory": str(ROOT / "tmp" / "reduced_step7_dry_test")},
                "plotting": {"fast_diagnostics_only": True},
            },
            enable_case_plots=False,
        )
        nucleation = bundle["reduced_nucleation_bundle"]
        self.assertFalse(np.any(nucleation["pore.nucleation_site"]))
        self.assertEqual(bundle["vapor_bundle"]["phase_change_mode"], "disabled")
