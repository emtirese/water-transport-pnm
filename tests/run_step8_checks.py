"""Dependency-scoped Step 8 checks, with the 2D reference only (no sweeps).

Run from the repository root: python -B tests/run_step8_checks.py
All existing test assertions are retained. The selected 2D tests receive the
same reference-only solve used by their normal fixture, without response runs.
"""
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/"tests"))

patterns = [
    "test_reduced_liquid_state.py", "test_reduced_liquid_state_reference.py",
    "test_network_geometry.py", "test_reduced_nucleation.py",
    "test_reduced_equilibrium_interface.py", "test_reduced_wet_topology.py",
    "test_reduced_latent_heat.py", "test_reduced_state_snapshots.py",
    "test_reduced_antoine_saturation_pressure.py",
    "test_step7c_paper_conductance_benchmark.py",
    "test_model_routing.py", "test_reduced_step7_plotting.py",
    "test_step8_finalization.py",
    "test_step8_visual_standardization.py",
    "test_step8_figure12c.py",
]


def main():
    suite = unittest.TestSuite()
    for pattern in patterns:
        suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/"tests"), pattern=pattern))
    from test_coupled_physics_2d import TestCoupledPhysics2D
    from openpnm_project.diagnostics.coupled_physics_2d import solve_case, reference_fields, reference_checks, conservation_metrics

    class ReferenceOnly(TestCoupledPhysics2D):
        @classmethod
        def setUpClass(cls):
            cls.bundle = solve_case(output_root=ROOT/"tmp/step8_2d_reference_checks")
            cls.fields = reference_fields(cls.bundle)
            cls.result = {"summary": {"checks": reference_checks(cls.bundle, cls.fields)}}

        def test_reference_only_conservation(self):
            c = conservation_metrics(self.bundle, self.fields)
            for name in ("dry", "wet", "final"):
                self.assertLess(abs(c[name]["residual_mol_per_s"]), 1e-18)
            self.assertLess(abs(c["heat_predictor"]["residual_w"]), 1e-12)
            self.assertLess(abs(c["heat_corrected"]["energy_balance_residual_w"]), 1e-12)

    for name in (
        "test_geometry_resolution_thickness_and_directional_uniformity",
        "test_uniform_geometry_and_shared_labels_are_deterministic",
        "test_existing_bc_logic_and_physical_area_are_preserved",
        "test_actual_lateral_heat_and_vapor_flows_have_physical_direction",
        "test_dry_RH_and_spatial_nucleation_use_actual_predictor_fields",
        "test_one_pass_latent_correction_and_final_fields",
        "test_rate_reconstruction_preserves_returned_production_state",
        "test_reference_only_conservation",
    ):
        suite.addTest(ReferenceOnly(name))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    folder = ROOT/"tmp/step8_evidence"
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"test_results.json").write_text(json.dumps({
        "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
        "skipped": len(result.skipped), "patterns": patterns, "selected_2d_reference_checks": 8,
        "success": result.wasSuccessful()}, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__": sys.exit(main())
