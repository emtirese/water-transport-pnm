"""Lightweight export-only rendering, state immutability and notebook routing."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import numpy as np
from test_reduced_physical_liquid_state import chain,state,solve
from openpnm_project.diagnostics.reduced_physical_liquid import export_physical_liquid_diagnostic,run_reduced_physical_liquid_diagnostic
from openpnm_project.plotting.reduced_physical_liquid_state import load_physical_liquid_diagnostic,plot_physical_liquid_diagnostic,STEP9A_FILENAMES

ROOT=Path(__file__).resolve().parents[1]


class TestStep9aOutputs(unittest.TestCase):
    def test_optional_disabled_requires_no_solver_or_result(self):
        with patch('openpnm.algorithms.FickianDiffusion.run',side_effect=AssertionError):
            self.assertIsNone(run_reduced_physical_liquid_diagnostic({}))
        with self.assertRaises(ValueError):run_reduced_physical_liquid_diagnostic({},enabled='true')
        with self.assertRaises(ValueError):run_reduced_physical_liquid_diagnostic({'config':{'liquid_model':{'active_mode':'advanced_persistent_legacy'}}},enabled=True)

    def test_export_render_is_readonly_no_solver(self):
        pn=chain(3); st=state(pn,[False,True,False]); d=solve(pn,st,xc=-.3)
        d['pore.latent_heat_source_w']=d['pore.liquid_phase_change_rate_mol_per_s']*40620
        data={'state':st,'vapor':d,'provenance':{'test':True},'pore.coords':pn.coords.copy(),
            'throat.conns':pn.conns.copy(),'pore.diameter':np.full(3,1e-6),'throat.diameter':np.full(2,1e-7),
            'pore.provisional_step8_cluster_id':np.array([-1,0,-1]),
            'pore.stationary_eq17_rate_mol_per_s':np.array([0,.1,0]),'throat.stationary_gas_blocked':np.zeros(2,bool)}
        before=copy.deepcopy(data)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as tmp:
            with patch('openpnm.algorithms.FickianDiffusion.run',side_effect=AssertionError('plot-side solve')):
                paths=export_physical_liquid_diagnostic(data,tmp)
                loaded=load_physical_liquid_diagnostic(tmp)
                images=plot_physical_liquid_diagnostic(loaded,Path(tmp)/'figures')
            self.assertEqual([p.name for p in images],list(STEP9A_FILENAMES))
            self.assertTrue(all(p.is_file() for p in paths+images))
            for key in ('pore.liquid_volume','throat.liquid_saturation','pore.nucleus_id'):
                np.testing.assert_array_equal(loaded['state'][key],st[key])
            q=loaded['vapor']['pore.liquid_phase_change_rate_mol_per_s']
            np.testing.assert_array_equal(loaded['vapor']['pore.latent_heat_source_w'],q*40620)
        for section in ('state','vapor'):
            for k,v in data[section].items():
                if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,before[section][k])

    def test_notebook_optin_after_step8(self):
        for name in ('structured_openpnm_workflow.ipynb','structured_openpnm_2d_diagnostics.ipynb'):
            nb=json.loads((ROOT/name).read_text(encoding='utf-8'))
            cells=[(i,''.join(c['source'])) for i,c in enumerate(nb['cells']) if c.get('metadata',{}).get('step9a')]
            self.assertEqual(len(cells),2)
            source=cells[-1][1]
            self.assertIn('RUN_STEP9A_PHYSICAL_DIAGNOSTIC = False',source)
            self.assertIn('enabled=True',source)
            self.assertIn('display_physical_liquid_figures',source)
            if '2d_' in name:
                old12=next(i for i,c in enumerate(nb['cells']) if 'show_stage(12)' in ''.join(c['source']))
                self.assertGreater(cells[0][0],old12)


if __name__=='__main__':unittest.main()
