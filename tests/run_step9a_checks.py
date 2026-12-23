"""Existing scoped Step-8 suite plus new Step-9a checks; no historical edits."""
import json,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
import run_step8_checks as previous


def main():
    suite=unittest.TestSuite()
    patterns=previous.patterns+['test_reduced_physical_liquid_state.py','test_step9a_outputs.py']
    for pattern in patterns:suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    from test_coupled_physics_2d import TestCoupledPhysics2D
    from openpnm_project.diagnostics.coupled_physics_2d import solve_case,reference_fields,reference_checks
    class ReferenceOnly(TestCoupledPhysics2D):
        @classmethod
        def setUpClass(cls):
            cls.bundle=solve_case(output_root=ROOT/'tmp/step9a/scoped_2d_reference')
            cls.fields=reference_fields(cls.bundle)
            cls.result={'summary':{'checks':reference_checks(cls.bundle,cls.fields)}}
    for name in ('test_geometry_resolution_thickness_and_directional_uniformity',
        'test_uniform_geometry_and_shared_labels_are_deterministic',
        'test_existing_bc_logic_and_physical_area_are_preserved',
        'test_actual_lateral_heat_and_vapor_flows_have_physical_direction',
        'test_dry_RH_and_spatial_nucleation_use_actual_predictor_fields',
        'test_one_pass_latent_correction_and_final_fields',
        'test_rate_reconstruction_preserves_returned_production_state'):
        suite.addTest(ReferenceOnly(name))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    counts=dict(tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        skipped=len(result.skipped),failure_tests=[str(t) for t,_ in result.failures],
        error_tests=[str(t) for t,_ in result.errors],patterns=patterns)
    (ROOT/'tmp/step9a/test_results.json').write_text(json.dumps(counts,indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':sys.exit(main())
