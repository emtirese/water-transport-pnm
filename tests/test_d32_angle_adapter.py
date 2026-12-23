"""Regression proof for restored frozen sources and isolated A840 hooks."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from openpnm_project.diagnostics import bpp_microgroove_angle_840um_adapter as adapter
from openpnm_project.diagnostics.bpp_microgroove_angle_840um import build_flat,CONFIGURATION,OUTPUT
from openpnm_project.geometry.bpp_microgroove_angle_840um import augment
from openpnm_project.diagnostics import bpp_microgroove_g2d as g


class AngleAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.counts={};cls.comparisons={};cfg=json.loads(CONFIGURATION.read_text())
        flat=build_flat(cfg);cls.bindings=(g.refresh_transport_properties,g.heat_stage.summarize_solution)
        with adapter.angle_study_transport_context(),g.dry_only(cls.counts):
            for name,angle in (('F0_Flat',None),('F1_90deg',90),('F2_60deg',60),('F3_45deg',45)):
                bundle=augment(flat,angle or 90,cfg)
                setup=g.build_transport_pair(g.assumed_test_parameters(),pair={'flat':flat,'grooved':bundle})
                actual=flat if angle is None else bundle
                result=g.solve_coupled_case(setup,name,bundle=actual)
                with np.load(OUTPUT/(name+'.npz'),allow_pickle=False) as saved:
                    cls.comparisons[name]=g._compare_fields(result['arrays'],saved,[(k,k) for k in ('fourier_temperature_K','h2o_mole_fraction','relative_humidity','vapor_conductance_mol_per_s','pore_vapor_reservoir_outward_mol_per_s')])
                    np.testing.assert_allclose(result['arrays']['frozen_thermal_conductance_W_per_K'],saved['frozen_thermal_conductance_W_per_K'],rtol=g.TOL.regression_relative,atol=g.TOL.regression_absolute)
                if not all(result['checks'].values()):raise AssertionError(result['checks'])
                if angle==45:
                    cls.case=g.prepared_case(setup,bundle=bundle)
                    cls.thermal=result['thermal']

    def test_four_cases_reproduce_saved_fields(self):
        self.assertTrue(all(v['status']=='PASS' for v in self.comparisons.values()),self.comparisons)

    def test_context_restored_and_legacy_domain_not_selected(self):
        self.assertIs(g.refresh_transport_properties,self.bindings[0])
        self.assertIs(g.heat_stage.summarize_solution,self.bindings[1])
        self.assertFalse(adapter.is_angle_domain({'meta':{'resolved_geometry':{'lx_m':320e-6}}}))

    def test_non_count_failures_are_not_overridden(self):
        failed=deepcopy(self.thermal)
        failed['checks']['global_energy_balance']=False
        with patch.object(adapter,'ORIGINAL_SUMMARY',return_value=failed):
            result=adapter.summarize(self.case,'synthetic_energy_failure')
        self.assertFalse(result['checks']['global_energy_balance'])
        self.assertEqual(result['summary']['status'],'FAIL')

    def test_bindings_restored_on_exception(self):
        with self.assertRaisesRegex(RuntimeError,'scope test'):
            with adapter.angle_study_transport_context():raise RuntimeError('scope test')
        self.assertIs(g.refresh_transport_properties,self.bindings[0])
        self.assertIs(g.heat_stage.summarize_solution,self.bindings[1])

    def test_dry_solvers_only(self):
        self.assertEqual(self.counts['FourierConduction.run'],4)
        self.assertEqual(self.counts['FickianDiffusion.run'],4)
        self.assertEqual(self.counts['InvasionPercolation.run'],0)
        self.assertEqual(self.counts['StokesFlow.run'],0)
        self.assertEqual(self.counts['Drainage.run'],0)
