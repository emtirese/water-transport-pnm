import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import openpnm as op
from openpnm_project.diagnostics.reduced_capillary import load_capillary_pressure
from openpnm_project.diagnostics.reduced_invasion import evaluate_saved_invasion_candidates,run_saved_capillary_candidate_diagnostics
from openpnm_project.plotting.reduced_capillary import CAPILLARY_FILENAMES

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'outputs/structured_main/manual_reference_case'


class TestStep9bcOutputs(unittest.TestCase):
    def test_both_real_references_have_zero_candidates_without_any_solver(self):
        workspace=set(op.Workspace().keys())
        with patch('openpnm.algorithms.FickianDiffusion.run',side_effect=AssertionError),patch('openpnm.algorithms.FourierConduction.run',side_effect=AssertionError),patch('openpnm.algorithms.InvasionPercolation.run',side_effect=AssertionError):
            for path,seeds,active in [(BASE,4260,746),(BASE/'diagnostics_2d/reference',322,30)]:
                result=evaluate_saved_invasion_candidates(path,enabled=True)
                self.assertEqual(result['initial_nucleus_count'],seeds);self.assertEqual(result['active_equilibrium_count'],active)
                self.assertEqual(result['physical_cluster_count'],0);self.assertEqual(result['selected_candidate_count'],0)
                self.assertEqual(result['growth_ready_pore_count'],0)
        self.assertEqual(workspace,set(op.Workspace().keys()))

    def test_pressure_exports_geometry_units_masks_and_four_figures(self):
        for path in (BASE,BASE/'diagnostics_2d/reference'):
            field=load_capillary_pressure(path)
            expected=-4*.072*np.cos(np.deg2rad(98))/field['throat.diameter']
            np.testing.assert_allclose(field['throat.entry_pressure'],expected,rtol=1e-13,atol=1e-9)
            self.assertTrue(field['throat.capillary_valid'].all())
            self.assertFalse(np.any(field['throat.invasion_eligible'] & field['throat.boundary_incident']))
            figures=path/'physics' if path==BASE else path
            self.assertTrue(all((figures/name).is_file() for name in CAPILLARY_FILENAMES))
            self.assertEqual(len((path/'reduced_invasion_candidates.csv').read_text().splitlines()),1)

    def test_optional_disabled_mode_and_notebook_order_preserve_old_cells(self):
        with patch('openpnm.models.physics.capillary_pressure.washburn',side_effect=AssertionError):
            self.assertIsNone(run_saved_capillary_candidate_diagnostics('missing',enabled=False))
        with self.assertRaisesRegex(FileNotFoundError,'validated Step 9a exports'):
            run_saved_capillary_candidate_diagnostics(ROOT/'tmp/step9bc/missing_prerequisite',enabled=True)
        for name in ('structured_openpnm_workflow.ipynb','structured_openpnm_2d_diagnostics.ipynb'):
            nb=json.loads((ROOT/name).read_text(encoding='utf-8'))
            old=json.loads((ROOT/'tmp/step9bc/notebooks_before'/name).read_text(encoding='utf-8'))
            self.assertEqual([c for c in nb['cells'] if not c.get('metadata',{}).get('step9bc')],old['cells'])
            positions=[i for i,c in enumerate(nb['cells']) if c.get('metadata',{}).get('step9bc')]
            previous=[i for i,c in enumerate(nb['cells']) if c.get('metadata',{}).get('step9a')]
            self.assertEqual(len(positions),2);self.assertGreater(min(positions),max(previous))
            self.assertIn('RUN_STEP9BC_CAPILLARY_DIAGNOSTIC = False',''.join(nb['cells'][positions[-1]]['source']))

    def test_actual_inline_evidence_and_native_benchmark_records(self):
        nb=json.loads((ROOT/'docs/STEP9BC_NOTEBOOK_EVIDENCE.ipynb').read_text())
        png=sum('image/png' in o.get('data',{}) for c in nb['cells'] for o in c.get('outputs',[]))
        self.assertEqual(png,6)
        data=json.loads((ROOT/'tmp/step9bc/native_ip_benchmarks.json').read_text())
        self.assertEqual(sum(r['matched_steps'] for r in data),10)
        self.assertTrue(all(r['native_throat_order']==r['adapter_throat_order'] for r in data))


if __name__=='__main__':unittest.main()
