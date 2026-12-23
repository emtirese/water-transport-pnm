"""9d mandatory gate; no integrated 9e diagnostics before this passes."""
import sys,json,hashlib,unittest,difflib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
import openpnm as op
from unittest.mock import patch

ALLOWED={'openpnm_project/steps/reduced_physical_vapor.py','openpnm_project/steps/reduced_invasion_candidates.py'}


def protection():
    unchanged=0;changes=[];authorized=[]
    for filename in ('protected_outputs_before.json','sources_before.json'):
        manifest=json.loads((ROOT/'tmp/step9de'/filename).read_text(encoding='utf-8-sig'))
        for name,expected in manifest.items():
            path=Path('\\\\?\\'+str((ROOT/name).resolve()))
            actual=hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            if actual==expected:unchanged+=1
            elif name.replace('\\','/') in ALLOWED:
                original=ROOT/'tmp/step9de/before'/Path(name).name
                assert hashlib.sha256(original.read_bytes()).hexdigest()==expected
                authorized.append({'path':name,'before_sha256':expected,'after_sha256':actual})
            else:changes.append(name)
    return {'unchanged':unchanged,'authorized_source_changes':authorized,'unexpected_changes':changes}


def main():
    suite=unittest.TestSuite()
    patterns=['test_reduced_event_architecture.py','test_reduced_physical_liquid_state.py','test_step9a_outputs.py',
        'test_reduced_capillary_pressure.py','test_reduced_invasion_candidates.py','test_step9bc_outputs.py']
    for pattern in patterns:suite.addTests(unittest.defaultTestLoader.discover(str(ROOT/'tests'),pattern=pattern))
    current={'new_controlled_vapor':0,'other_vapor':0,'native_ip':0,'heat':0}
    tag={'new':False}
    class Runner(unittest.TextTestResult):
        def startTest(self,test):tag['new']=test.__class__.__module__=='test_reduced_event_architecture';super().startTest(test)
    original=op.algorithms.FickianDiffusion.run;original_ip=op.algorithms.InvasionPercolation.run
    def vapor(self,*a,**k):current['new_controlled_vapor' if tag['new'] else 'other_vapor']+=1;return original(self,*a,**k)
    def ip(self,*a,**k):current['native_ip']+=1;return original_ip(self,*a,**k)
    with patch.object(op.algorithms.FickianDiffusion,'run',vapor),patch.object(op.algorithms.InvasionPercolation,'run',ip):
        result=unittest.TextTestRunner(verbosity=2,resultclass=Runner).run(suite)
    guard=protection();assert not guard['unexpected_changes'],guard
    evidence={'gate':'PASS' if result.wasSuccessful() else 'FAIL','tests_run':result.testsRun,
        'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),
        'failure_tests':[str(t) for t,_ in result.failures],'error_tests':[str(t) for t,_ in result.errors],
        'patterns':patterns,'solver_calls':current,'protection':guard,
        'step9e_module_present_at_gate':(ROOT/'openpnm_project/diagnostics/reduced_step9de.py').exists()}
    (ROOT/'tmp/step9de/step9d_gate.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':sys.exit(main())
