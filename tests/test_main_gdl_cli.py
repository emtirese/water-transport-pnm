"""CLI routing and presentation tests. No simulation or output writes."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import run_main_openpnm_case as runner
from openpnm_project.config import load_main_config, resolve_model_route


ROOT = Path(__file__).resolve().parents[1]


class MainGDLCLI(unittest.TestCase):
    def invoke(self, args):
        with patch("sys.argv",["run_main_openpnm_case.py",*args]), \
             patch.object(runner,"run_main_cases",return_value=[]) as cases, \
             redirect_stdout(StringIO()):
            runner.main()
        return cases.call_args

    def test_default_and_explicit_config_override(self):
        default = self.invoke([])
        self.assertEqual(default.args[0],runner.default_config_path())
        self.assertEqual(resolve_model_route(load_main_config(default.args[0]))["active_mode"],
                         "reduced_aghighi_2017")
        legacy = ROOT/"configs/main_simulation_development_config.json"
        explicit = self.invoke(["--config",str(legacy),"--input-mode","manual","--heat-transfer","false"])
        self.assertEqual(explicit.args[0],legacy)
        self.assertEqual(explicit.kwargs["input_mode"],"manual")
        self.assertEqual(explicit.kwargs["model_choice_overrides"],{"heat_transfer":{"enabled":False}})
        self.assertEqual(resolve_model_route(load_main_config(legacy))["active_mode"],"reduced_aghighi_2017")

    def test_default_profile_only_changes_output_root(self):
        config = load_main_config(runner.default_config_path())
        reference = load_main_config(ROOT/"configs/reduced_aghighi_2017_development_config.json")
        self.assertNotEqual(config["output"]["directory"],reference["output"]["directory"])
        config["output"]["directory"] = reference["output"]["directory"]
        self.assertEqual(config,reference)
        self.assertEqual([config["network"][axis] for axis in ("nx","ny","nz")],[30,30,8])
        geometry = config["geometry"]
        self.assertEqual([geometry[key] for key in ("channel_left_width_m","rib_width_m",
                         "channel_right_width_m","gdl_thickness_m","channel_length_m")],
                         [.00036,.00048,.00036,.00032,.0012])
        self.assertEqual(config["thermal"]["boundary_model"],"paper_rib_dirichlet")
        self.assertEqual(config["reduced_vapor_transport"]["conductance_model"],"paper_eq2_eq3")
        self.assertEqual(config["reduced_vapor_transport"]["formulation"],"stagnant_film_log_xb")
        self.assertFalse(config["oxygen_diagnostic"]["enabled"])
        self.assertFalse(config["global_pseudotime"]["enabled"])

    def test_optional_numbers_distinguish_zero_missing_and_nonfinite(self):
        fmt = runner._format_optional_number
        self.assertEqual(fmt(None,".2f","s"),"N/A")
        self.assertEqual(fmt(False,".2f"),"False")
        self.assertEqual(fmt(0,".2f","s"),"0.00 s")
        self.assertEqual(fmt(-.25,".6e","mol/s"),"-2.500000e-01 mol/s")
        self.assertEqual(fmt(float("nan"),".2f"),"nan (non-finite)")
        self.assertEqual(fmt(float("inf"),".2f"),"inf (non-finite)")
        with self.assertRaises(TypeError):
            fmt("0.0",".2f")

    def test_optional_generation_summary(self):
        output = StringIO()
        with redirect_stdout(output):
            runner._print_operating_point_generation(
                {"current_density_a_per_m2":0, "phase_change_converged":False,
                 "total_condensation_rate_mol_per_s":0},
                pseudo_time_disabled=True,
            )
        report = output.getvalue()
        self.assertIn("0.00 A/m2",report)
        self.assertIn("N/A (legacy pseudo-time disabled)",report)
        self.assertIn("0.000000e+00 mol/s",report)
        self.assertIn("False",report)
        self.assertNotIn("None",report)

    def test_reduced_placeholder_and_genuine_rate_reporting(self):
        bundle = {
            "summary":{"model_route":{"active_mode":"reduced_aghighi_2017"},
                       "oxygen_diagnostic":{"enabled":False},
                       "effective_diffusivity_m2_per_s":None,
                       "mean_liquid_saturation":0.0},
            "final_state":{"water_map_source":"reduced_aghighi_2017_placeholder"},
            "vapor_bundle":{"phase_change_mode":"equilibrium_interface",
                            "total_condensation_rate_mol_per_s":2e-7,
                            "total_evaporation_rate_mol_per_s":3e-7,
                            "total_liquid_phase_change_rate_mol_per_s":-1e-7,
                            "vapor_mass_balance_error_mol_per_s":0.0},
        }
        original = deepcopy(bundle)
        output = StringIO()
        with redirect_stdout(output):
            runner._print_liquid_diagnostics(bundle)
        report = output.getvalue()
        self.assertIn("N/A (O2 diagnostic disabled)",report)
        self.assertIn("not yet evolved in this workflow",report)
        self.assertIn("-1.000000e-07 mol/s",report)
        self.assertEqual(bundle,original)

    def test_cli_propagates_solver_and_required_summary_failures(self):
        with patch("sys.argv",["run_main_openpnm_case.py"]), redirect_stdout(StringIO()):
            with patch.object(runner,"run_main_cases",side_effect=RuntimeError("solver failed")):
                with self.assertRaisesRegex(RuntimeError,"solver failed"):
                    runner.main()
            with patch.object(runner,"run_main_cases",return_value=[{}]):
                with self.assertRaises(KeyError):
                    runner.main()


if __name__=="__main__":
    unittest.main()
