"""Cumulative reduced dependency checks. Prior evidence/assertions remain untouched."""
import sys,json,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
import openpnm as op
import run_step8_checks as previous


def main():
    suite=unittest.TestSuite()
    patterns=previous.patterns+['test_reduced_physical_liquid_state.py','test_step9a_outputs.py',
        'test_reduced_capillary_pressure.py','test_reduced_invasion_candidates.py','test_step9bc_outputs.py']
    for pattern in patterns:suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    from test_coupled_physics_2d import TestCoupledPhysics2D
    from openpnm_project.diagnostics.coupled_physics_2d import solve_case,reference_fields,reference_checks
    class ReferenceOnly(TestCoupledPhysics2D):
        @classmethod
        def setUpClass(cls):
            cls.bundle=solve_case(output_root=ROOT/'tmp/step9bc/scoped_2d_reference')
            cls.fields=reference_fields(cls.bundle)
            cls.result={'summary':{'checks':reference_checks(cls.bundle,cls.fields)}}
    for name in ('test_geometry_resolution_thickness_and_directional_uniformity',
        'test_uniform_geometry_and_shared_labels_are_deterministic','test_existing_bc_logic_and_physical_area_are_preserved',
        'test_actual_lateral_heat_and_vapor_flows_have_physical_direction','test_dry_RH_and_spatial_nucleation_use_actual_predictor_fields',
        'test_one_pass_latent_correction_and_final_fields','test_rate_reconstruction_preserves_returned_production_state'):
        suite.addTest(ReferenceOnly(name))
    calls={'regression_test_fourier_runs':0,'regression_test_fickian_runs':0,'regression_test_native_ip_runs':0}
    def counted(kind,original):
        def run(self,*args,**kwargs):
            calls[kind]+=1;return original(self,*args,**kwargs)
        return run
    with patch.object(op.algorithms.FourierConduction,'run',counted('regression_test_fourier_runs',op.algorithms.FourierConduction.run)),patch.object(op.algorithms.FickianDiffusion,'run',counted('regression_test_fickian_runs',op.algorithms.FickianDiffusion.run)),patch.object(op.algorithms.InvasionPercolation,'run',counted('regression_test_native_ip_runs',op.algorithms.InvasionPercolation.run)):
        result=unittest.TextTestRunner(verbosity=2).run(suite)
    summary={'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),
        'failure_tests':[str(t) for t,_ in result.failures],'error_tests':[str(t) for t,_ in result.errors],
        'patterns':patterns,'observed_solver_calls_in_regression_tests_only':calls,
        'note':'These existing/test-fixture prerequisite solves are separate from zero new 9b/9c reference transport solves.'}
    (ROOT/'tmp/step9bc/test_results.json').write_text(json.dumps(summary,indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':sys.exit(main())
