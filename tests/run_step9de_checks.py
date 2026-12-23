"""Final cumulative checks; unchanged historic assertions and honest exit code."""
import sys,json,time,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
import openpnm as op
import run_step8_checks as previous
from verify_step9d_gate import protection


def main():
    start=time.perf_counter();suite=unittest.TestSuite()
    patterns=previous.patterns+['test_reduced_physical_liquid_state.py','test_step9a_outputs.py',
        'test_reduced_capillary_pressure.py','test_reduced_invasion_candidates.py','test_step9bc_outputs.py',
        'test_reduced_event_architecture.py','test_step9e_independent_audit.py','test_step9de_outputs.py']
    for pattern in patterns:suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    from test_coupled_physics_2d import TestCoupledPhysics2D
    from openpnm_project.diagnostics.coupled_physics_2d import solve_case,reference_fields,reference_checks
    class ReferenceOnly(TestCoupledPhysics2D):
        @classmethod
        def setUpClass(cls):
            cls.bundle=solve_case(output_root=ROOT/'tmp/step9de/scoped_2d_reference')
            cls.fields=reference_fields(cls.bundle)
            cls.result={'summary':{'checks':reference_checks(cls.bundle,cls.fields)}}
    for name in ('test_geometry_resolution_thickness_and_directional_uniformity',
        'test_uniform_geometry_and_shared_labels_are_deterministic','test_existing_bc_logic_and_physical_area_are_preserved',
        'test_actual_lateral_heat_and_vapor_flows_have_physical_direction','test_dry_RH_and_spatial_nucleation_use_actual_predictor_fields',
        'test_one_pass_latent_correction_and_final_fields','test_rate_reconstruction_preserves_returned_production_state'):
        suite.addTest(ReferenceOnly(name))
    calls={'new_controlled_vapor':0,'regression_vapor':0,'regression_heat':0,'regression_native_ip':0};current={'new':False}
    class Result(unittest.TextTestResult):
        def startTest(self,test):
            current['new']=test.__class__.__module__=='test_reduced_event_architecture';super().startTest(test)
    def counted(kind,original):
        def run(self,*a,**k):
            key='new_controlled_vapor' if kind=='regression_vapor' and current['new'] else kind
            calls[key]+=1;return original(self,*a,**k)
        return run
    with patch.object(op.algorithms.FickianDiffusion,'run',counted('regression_vapor',op.algorithms.FickianDiffusion.run)),patch.object(op.algorithms.FourierConduction,'run',counted('regression_heat',op.algorithms.FourierConduction.run)),patch.object(op.algorithms.InvasionPercolation,'run',counted('regression_native_ip',op.algorithms.InvasionPercolation.run)):
        result=unittest.TextTestRunner(verbosity=2,resultclass=Result).run(suite)
    failure_names=[str(t) for t,_ in result.failures]
    historic=('test_b_series_is_postprocessed_from_the_same_stored_fields','test_relative_humidity_piecewise_colors_preserve_full_data_range')
    unexpected=[s for s in failure_names if not any(h in s for h in historic)]
    guard=protection()
    summary={'tests_run':result.testsRun,'passed':result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
        'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),
        'failure_tests':failure_names,'error_tests':[str(t) for t,_ in result.errors],
        'unexpected_failures':unexpected,'mandatory_new_checks_pass':not unexpected and not result.errors,
        'patterns':patterns,'solver_calls':calls,'protection':guard,'seconds':time.perf_counter()-start,
        'raw_test_exit_code':0 if result.wasSuccessful() else 1}
    (ROOT/'tmp/step9de/test_results.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary))
    return summary['raw_test_exit_code']


if __name__=='__main__':sys.exit(main())
