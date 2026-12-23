import json,tempfile,unittest,copy,math
from pathlib import Path
from unittest.mock import patch
import numpy as np
import openpnm as op
from openpnm_project.diagnostics.reduced_step9de import evaluate_saved_architecture,export_architecture,load_architecture,run_saved_architecture_diagnostics
from openpnm_project.plotting.reduced_step9de import FILENAMES,plot_architecture_verification
from verify_step9d_gate import protection

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/structured_main/manual_reference_case'


class TestStep9deOutputs(unittest.TestCase):
    def test_saved_references_capacity_oracle_and_no_solver_calls(self):
        workspace=set(op.Workspace().keys())
        with patch.object(op.algorithms.FickianDiffusion,'run',side_effect=AssertionError),patch.object(op.algorithms.FourierConduction,'run',side_effect=AssertionError),patch.object(op.algorithms.InvasionPercolation,'run',side_effect=AssertionError):
            for path,active in [(BASE,746),(BASE/'diagnostics_2d/reference',30)]:
                result=evaluate_saved_architecture(path,enabled=True);s=result['state'];summary=result['summary']
                expected=s['pore.liquid_capacity'][s['pore.active_equilibrium_interface'] & s['pore.evolution_eligible']]
                self.assertEqual(len(expected),active);self.assertEqual(summary['self_fill_proposal_count'],active)
                np.testing.assert_allclose(summary['self_fill_deficit_sum_m3'],math.fsum(expected),rtol=1e-13,atol=0)
                self.assertEqual(summary['physical_cluster_count'],0);self.assertEqual(summary['audit']['total_liquid_volume_m3'],0)
                self.assertFalse(s['throat.liquid_attached'].any());self.assertEqual(summary['claim_count'],0)
        self.assertEqual(workspace,set(op.Workspace().keys()))

    def test_export_reload_exact_and_header_only_no_candidate_tables(self):
        result=evaluate_saved_architecture(BASE/'diagnostics_2d/reference',enabled=True)
        before=copy.deepcopy(result)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp/step9de') as folder:
            paths=export_architecture(result,folder);loaded=load_architecture(folder)
            self.assertEqual(len(paths),10)
            for k,v in result['state'].items():
                if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,loaded['state'][k])
            for k,v in result['interface_ownership'].items():
                if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,loaded['interface_ownership'][k])
                else:self.assertEqual(v,loaded['interface_ownership'][k])
            for name in ('reduced_outward_event_deficits.csv','reduced_pending_events.csv','reduced_event_conflicts.csv'):
                self.assertEqual(len((Path(folder)/name).read_text().splitlines()),1)
            with np.load(Path(folder)/'reduced_step9de_fields.npz') as data:
                self.assertIn('interface/pore.interface_owner_id',data.files)
        for k,v in result['state'].items():
            if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,before['state'][k])

    def test_figures_regenerate_from_export_without_mutating_inputs(self):
        stored=json.loads((BASE/'diagnostics/step9de/prescribed_architecture_inputs_and_evaluations.json').read_text())
        before=copy.deepcopy(stored)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp/step9de') as folder,patch.object(op.algorithms.FickianDiffusion,'run',side_effect=AssertionError):
            paths=plot_architecture_verification(stored,folder)
            self.assertEqual([p.name for p in paths],list(FILENAMES));self.assertTrue(all(p.stat().st_size>10000 for p in paths))
        self.assertEqual(stored,before)

    def test_opt_in_notebook_old_prefix_outputs_and_actual_inline_evidence(self):
        self.assertIsNone(run_saved_architecture_diagnostics('missing',enabled=False))
        with self.assertRaises(FileNotFoundError):run_saved_architecture_diagnostics(ROOT/'tmp/step9de/no_reference',enabled=True)
        for name in ('structured_openpnm_workflow.ipynb','structured_openpnm_2d_diagnostics.ipynb'):
            old=json.loads((ROOT/'tmp/step9de/before'/name).read_text(encoding='utf-8'));new=json.loads((ROOT/name).read_text(encoding='utf-8'))
            self.assertEqual(len(old['cells']),len(new['cells']))
            for a,b in zip(old['cells'],new['cells']):
                if a.get('metadata',{}).get('step9bc'):
                    self.assertEqual(a['source'],b['source'][:len(a['source'])])
                    self.assertEqual({k:v for k,v in a.items() if k!='source'},{k:v for k,v in b.items() if k!='source'})
                else:self.assertEqual(a,b)
            self.assertTrue(any('RUN_STEP9DE_ARCHITECTURE_DIAGNOSTIC = False' in ''.join(c['source']) for c in new['cells']))
        evidence=json.loads((ROOT/'docs/STEP9DE_NOTEBOOK_EVIDENCE.ipynb').read_text())
        self.assertEqual(sum('image/png' in o.get('data',{}) for c in evidence['cells'] for o in c.get('outputs',[])),4)
        self.assertFalse(any(o.get('output_type')=='error' for c in evidence['cells'] for o in c.get('outputs',[])))
        self.assertFalse(protection()['unexpected_changes'])


if __name__=='__main__':unittest.main()
