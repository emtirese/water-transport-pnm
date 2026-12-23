import copy,unittest,json,tempfile
from pathlib import Path
import numpy as np
import openpnm as op
from openpnm_project.steps.reduced_capillary_pressure import calculate_reduced_capillary_pressure as calculate
from openpnm_project.steps.reduced_capillary_pressure import resolve_capillary_materials,resolve_invasion_eligibility


def network():
    pn=op.network.Cubic(shape=[4,1,1],spacing=40e-6)
    pn['throat.diameter']=np.array([5,10,20])*1e-6
    return pn


def calc(pn,**kwargs):
    return calculate(pn,{'fluid':{'surface_tension_n_per_m':.063},'gdl':{'contact_angle_deg':120}},
                     source_pores=[],channel_pores=[],**kwargs)


class TestReducedCapillaryPressure(unittest.TestCase):
    def test_native_formula_numerical_example_sign_and_units(self):
        pn=network();f=calc(pn)
        np.testing.assert_allclose(f['throat.entry_pressure'],[25200,12600,6300],rtol=1e-13,atol=1e-10)
        np.testing.assert_allclose(f['throat.entry_pressure'],-4*.063*np.cos(np.deg2rad(120))/pn['throat.diameter'],rtol=1e-13)
        self.assertIn('openpnm.models.physics.capillary_pressure.washburn',f['native_model'])
        self.assertEqual(f['units']['entry_pressure'],'Pa')

    def test_material_dependence_and_arrays(self):
        pn=network();a=calc(pn);b=calc(pn,material_overrides={'surface_tension_n_per_m':.126})
        np.testing.assert_allclose(b['throat.entry_pressure'],2*a['throat.entry_pressure'],rtol=1e-13)
        c=calc(pn,material_overrides={'contact_angle_deg':[100,120,150]})
        np.testing.assert_allclose(c['throat.entry_pressure'],-4*.063*np.cos(np.deg2rad([100,120,150]))/pn['throat.diameter'],rtol=1e-13)

    def test_existing_material_resolution_and_missing_only_fallback(self):
        sigma,theta,meta=resolve_capillary_materials({'fluid':{'surface_tension_n_per_m':.072},'gdl':{'contact_angle_deg':98}},3)
        np.testing.assert_array_equal(sigma,[.072]*3);np.testing.assert_array_equal(theta,[98]*3)
        self.assertEqual(meta['provisional_properties'],[])
        s,t,m=resolve_capillary_materials({'gdl':{'contact_angle_deg':98}},3)
        np.testing.assert_array_equal(s,[.063]*3);np.testing.assert_array_equal(t,[98]*3)
        self.assertEqual(m['provisional_properties'],['surface_tension_n_per_m'])

    def test_invalid_eligible_geometry(self):
        for value in (0,-1,np.nan,np.inf):
            pn=network();pn['throat.diameter'][1]=value
            with self.assertRaisesRegex(ValueError,'Invalid eligible'):calc(pn)

    def test_invalid_material_and_conflicting_models(self):
        pn=network()
        for sigma in (0,-1,np.nan,np.inf):
            with self.assertRaises(ValueError):calc(pn,material_overrides={'surface_tension_n_per_m':sigma})
        for theta in (90,80,181,np.nan,np.inf):
            with self.assertRaises(ValueError):calc(pn,material_overrides={'contact_angle_deg':theta})
        with self.assertRaises(ValueError):calc(pn,material_overrides={'contact_angle_deg':[120,120]})
        with self.assertRaises(ValueError):resolve_capillary_materials({'fluid':{'surface_tension_n_per_m':.072},'materials':{'surface_tension_n_per_m':.06}},3)

    def test_eligibility_separate_from_seeds_and_boundary_mask(self):
        pn=network();pn['pore.nucleation_eligible']=False;pn['pore.rib']=[False,True,True,False]
        f=calculate(pn,{},source_pores=[0],channel_pores=[3])
        np.testing.assert_array_equal(f['pore.invasion_eligible'],[False,True,True,False])
        np.testing.assert_array_equal(f['throat.invasion_eligible'],[False,True,False])
        self.assertTrue(f['throat.capillary_valid'].all())
        self.assertTrue(np.all(f['throat.entry_pressure']>0))

    def test_invalid_excluded_not_zero_pressure_or_valid_path(self):
        pn=network();pn['throat.diameter'][0]=0
        f=calculate(pn,{},source_pores=[0],channel_pores=[])
        self.assertTrue(np.isnan(f['throat.entry_pressure'][0]))
        self.assertFalse(f['throat.capillary_valid'][0]);self.assertFalse(f['throat.invasion_eligible'][0])
        from openpnm_project.diagnostics.reduced_capillary import export_capillary_pressure
        f=calculate(pn,{},source_pores=[0],channel_pores=[],material_overrides={'surface_tension_n_per_m':[np.inf,.063,.063]})
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'tmp') as tmp:
            paths=export_capillary_pressure(f,tmp)
            meta=json.loads(paths[0].read_text())
            self.assertEqual(meta['material_ranges']['throat.surface_tension'],[.063,.063])
            self.assertEqual(meta['statistics']['valid']['count'],2)

    def test_unsupported_eligibility_rejected(self):
        pn=network()
        for kwargs in ({'pore_domain_mask':[True]}, {'throat_domain_mask':[1,1,1]}):
            with self.assertRaises(ValueError):calc(pn,**kwargs)
        with self.assertRaises(ValueError):resolve_invasion_eligibility(pn,source_pores=[99],channel_pores=[])

    def test_original_network_project_and_config_unchanged(self):
        pn=network();before={k:pn[k].copy() for k in pn};members=[id(o) for o in pn.project]
        workspace=set(op.Workspace().keys());f=calc(pn,temperature_k=np.full(4,350.15))
        for key,val in before.items():np.testing.assert_array_equal(val,pn[key])
        self.assertEqual(members,[id(o) for o in pn.project]);self.assertEqual(workspace,set(op.Workspace().keys()))
        self.assertEqual(f['additional_heat_solves']+f['additional_vapor_solves'],0)


if __name__=='__main__':unittest.main()
