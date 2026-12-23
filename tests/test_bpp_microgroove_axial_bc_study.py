"""Axial seam geometry, native transport law, regeneration and saved gates."""
import inspect
import json
from pathlib import Path
import unittest
import numpy as np
import openpnm as op
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from openpnm_project.geometry.bpp_microgroove_axial_pbc import axial_boundary_bundle,install_wrapped_spacing
from openpnm_project.diagnostics import bpp_microgroove_axial_bc_study as s
from openpnm_project.plotting.bpp_microgroove_axial_bc_analysis import load_case
from openpnm_project.plotting.bpp_microgroove_g2d_realization_robustness import read


class AxialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=json.loads(s.CONFIGURATION.read_text());cls.base=s.build_flat(cls.cfg)
        cls.periodic=axial_boundary_bundle(cls.base,'periodic')

    def test_default_is_no_flux_and_no_mutation(self):
        self.assertEqual(inspect.signature(s.run_axial_bc_study).parameters['mode'].default,'no_flux')
        p=axial_boundary_bundle(self.base)['network'];old=self.base['network']
        self.assertEqual(p.Nt,14082);self.assertFalse(p['throat.periodic_x'].any())
        for k,v in old.items():np.testing.assert_array_equal(p[k],v)
        self.assertEqual(old.Nt,14082)

    def test_bijection_no_duplicates_and_idempotence(self):
        p=self.periodic['network'];mask=p['throat.periodic_x'];pairs=p.conns[mask]
        self.assertEqual(p.Np,5040);self.assertEqual(p.Nt,14322);self.assertEqual(mask.sum(),240)
        np.testing.assert_array_equal(p.coords[pairs[:,0],1:],p.coords[pairs[:,1],1:])
        self.assertEqual(len(np.unique(pairs[:,0])),240);self.assertEqual(len(np.unique(pairs[:,1])),240)
        self.assertEqual(len(np.unique(np.sort(p.conns,axis=1),axis=0)),p.Nt)
        repeated=axial_boundary_bundle(self.periodic,'periodic')['network']
        self.assertEqual(repeated.Nt,p.Nt);np.testing.assert_array_equal(repeated.conns,p.conns)
        repeated.regenerate_models()
        np.testing.assert_allclose(repeated['throat.spacing'][mask],40e-6,rtol=1e-12,atol=1e-15)
        i,j=p.conns.T;graph=coo_matrix((np.ones(p.Nt),(i,j)),shape=(p.Np,p.Np));self.assertEqual(connected_components(graph,directed=False)[0],1)

    def test_native_endpoint_geometry_and_wrapped_regeneration(self):
        p=self.periodic['network'];mask=p['throat.periodic_x'];i,j=p.conns[mask].T
        expected=.5*np.minimum(p['pore.diameter'][i],p['pore.diameter'][j])
        np.testing.assert_array_equal(p['throat.diameter'][mask],expected)
        length=p['throat.conduit_lengths'][mask]
        np.testing.assert_allclose(length[:,0],.5*np.sqrt(p['pore.diameter'][i]**2-expected**2),rtol=1e-12)
        np.testing.assert_allclose(length[:,2],.5*np.sqrt(p['pore.diameter'][j]**2-expected**2),rtol=1e-12)
        np.testing.assert_allclose(length.sum(axis=1),40e-6,rtol=1e-12)
        before=p['throat.spacing'].copy();p.regenerate_models();np.testing.assert_array_equal(p['throat.spacing'],before)

    def test_manufactured_periodic_ring_and_uniform_fields(self):
        x=(np.arange(21)+.5)*40e-6
        pn=op.network.Network(coords=np.column_stack((x,np.zeros((21,2)))),conns=np.vstack((np.column_stack((np.arange(20),np.arange(1,21))),[0,20])))
        pn['throat.periodic_x']=np.arange(21)==20;install_wrapped_spacing(pn)
        old=self.base['network'];mask=np.isclose(old.coords[:,1],20e-6)&np.isclose(old.coords[:,2],20e-6)
        pn['pore.diameter']=old['pore.diameter'][mask]
        i,j=pn.conns.T;pn['throat.diameter']=.5*np.minimum(pn['pore.diameter'][i],pn['pore.diameter'][j])
        L=op.models.geometry.conduit_lengths.spheres_and_cylinders(pn);K=.001
        expected=1/(L[:,0]/(K*pn['pore.diameter'][i]**2)+L[:,1]/(K*pn['throat.diameter']**2)+L[:,2]/(K*pn['pore.diameter'][j]**2))
        phase=op.phase.Phase(network=pn);phase['throat.audit_g']=expected
        for manufactured in (np.full(21,-.7),-.7+.02*np.sin(2*np.pi*x/840e-6)):
            q=expected*(manufactured[i]-manufactured[j]);rhs=np.zeros(21);np.add.at(rhs,i,q);np.add.at(rhs,j,-q)
            fd=op.algorithms.FickianDiffusion(network=pn,phase=phase);fd.settings['quantity']=s.g.vapor_stage.QUANTITY;fd.settings['conductance']='throat.audit_g'
            fd.set_value_BC(pores=[0],values=manufactured[0]);fd.set_rate_BC(pores=np.arange(1,21),rates=rhs[1:]);fd.run()
            field=fd[s.g.vapor_stage.QUANTITY];np.testing.assert_allclose(field,manufactured,rtol=s.g.TOL.regression_relative,atol=s.g.TOL.regression_absolute)
            actual=expected*(field[i]-field[j]);residual=np.zeros(21);np.add.at(residual,i,actual);np.add.at(residual,j,-actual)
            np.testing.assert_allclose(residual,rhs,rtol=s.g.TOL.regression_relative,atol=s.g.TOL.regression_absolute)
            np.testing.assert_allclose(fd.rate(pores=np.arange(21),mode='single'),rhs,rtol=s.g.TOL.regression_relative,atol=s.g.TOL.regression_absolute)
            self.assertAlmostEqual(actual[-1],q[-1],places=18)
        self.assertEqual(float(expected[-1]*(350.15-350.15)),0)

    def test_all_no_flux_replays_and_periodic_balances(self):
        verification=json.loads((s.DEFAULT_OUTPUT/'verification.json').read_text())
        self.assertEqual(verification['status'],'PASS');self.assertEqual(len(verification['no_flux_replay']),4)
        self.assertTrue(all(v['status']=='PASS' for v in verification['no_flux_replay'].values()))
        for mode in ('no_flux','periodic'):
            for name in s.CASES:
                gate=verification['case_gates'][mode+'/'+name];self.assertTrue(all(gate['checks'].values()))
                a=load_case(s.DEFAULT_OUTPUT,mode,name)
                self.assertEqual(int(a['throat_periodic_x'].sum()),240 if mode=='periodic' else 0)
                self.assertEqual(int(a['throat_gdl'].sum()),14322 if mode=='periodic' else 14082)
                self.assertEqual(int(a['pore_channel_mouth'].sum()),0 if name==s.CASES[0] else 4)
                self.assertTrue(np.isfinite(a['vapor_conductance_mol_per_s']).all())
                self.assertTrue((a['vapor_conductance_mol_per_s']>0).all())
                self.assertTrue((a['frozen_thermal_conductance_W_per_K']>0).all())
                self.assertAlmostEqual(float(a['pore_water_generation_mol_per_s'].sum()),5.22359190694e-8,places=17)
        for row in read(s.DEFAULT_OUTPUT/'comparison/conservation_report.csv'):
            self.assertLessEqual(abs(float(row['mass_residual_mol_per_s'])),float(row['mass_tolerance_mol_per_s']))
            self.assertLessEqual(abs(float(row['energy_residual_W'])),float(row['energy_tolerance_W']))

    def test_temperature_dependent_seam_vapor_and_effective_heat_laws(self):
        L=self.periodic['network']['throat.conduit_lengths']
        for name in s.CASES:
            a=load_case(s.DEFAULT_OUTPUT,'periodic',name);mask=a['throat_periodic_x'];t=np.flatnonzero(mask);i,j=a['conns'][mask].T
            cD=a['pore_stagnant_film_coefficient_mol_per_m_s'];kt=a['throat_stagnant_film_coefficient_mol_per_m_s'][mask]
            np.testing.assert_allclose(kt,(cD[i]+cD[j])/2,rtol=1e-12)
            np.testing.assert_allclose(cD,a['pressure_Pa']/(s.g.R*a['fourier_temperature_K'])*a['pore_h2o_diffusivity_m2_per_s'],rtol=s.g.TOL.regression_relative)
            dp=a['pore_diameter_m'];dt=a['throat_diameter_m'][mask]
            expected=1/(L[t,0]/(cD[i]*dp[i]**2)+L[t,1]/(kt*dt**2)+L[t,2]/(cD[j]*dp[j]**2))
            np.testing.assert_allclose(a['vapor_conductance_mol_per_s'][mask],expected,rtol=s.g.TOL.regression_relative,atol=s.g.TOL.regression_absolute)
            np.testing.assert_allclose(a['signed_throat_vapor_0_to_1_mol_per_s'][mask],expected*(a['X_B'][j]-a['X_B'][i]),rtol=s.g.TOL.regression_relative,atol=s.g.TOL.regression_absolute)
            meta=json.loads((s.DEFAULT_OUTPUT/'periodic'/('case_'+name)/'metadata.json').read_text())
            k=meta['model_metadata']['thermal']['settings']['effective_thermal_conductivity_in_plane_w_per_m_k']
            np.testing.assert_allclose(a['frozen_thermal_conductance_W_per_K'][mask],k*40e-6*40e-6/40e-6,rtol=1e-12)

    def test_matched_pair_metrics_profiles_and_preservation(self):
        rows=read(s.DEFAULT_OUTPUT/'comparison/paired_metrics.csv')
        for row in rows:
            self.assertAlmostEqual(float(row['BC_shift_pp']),float(row['periodic_RH_percent'])-float(row['no_flux_RH_percent']))
            for mode in ('no_flux','periodic'):
                flat=float(rows[0][mode+'_RH_percent'])
                self.assertAlmostEqual(float(row[mode+'_groove_benefit_pp']),flat-float(row[mode+'_RH_percent']))
        for mode in ('no_flux','periodic'):
            for name in s.CASES:
                a=load_case(s.DEFAULT_OUTPUT,mode,name)
                for other in ('coords','pore_diameter_m','pore_volume_m3','pore_water_generation_mol_per_s','pore_vapor_value_BC_XB'):
                    np.testing.assert_array_equal(a[other],load_case(s.DEFAULT_OUTPUT,'no_flux',name)[other])
        for row in read(s.DEFAULT_OUTPUT/'comparison/upper_half_RH_vs_y.csv'):
            self.assertEqual(int(row['original_GDL_pore_count']),84);self.assertAlmostEqual(float(row['normalized_weight_sum']),1)
        protected=json.loads((s.DEFAULT_OUTPUT/'preserved_legacy_sha256.json').read_text())
        self.assertTrue(all(s.digest(path)==expected for path,expected in protected.items()))

    def test_repeat_is_verified_and_explicit_mode_not_inferred(self):
        result=s.run_axial_bc_study('compare',s.DEFAULT_OUTPUT)
        self.assertTrue(result['reused_verified_outputs'])
        with self.assertRaises(ValueError):s.run_axial_bc_study('invalid',s.DEFAULT_OUTPUT)
        with self.assertRaises(FileExistsError):s.run_axial_bc_study('periodic',s.DEFAULT_OUTPUT)

    def test_all_four_figures_exist(self):
        folder=s.DEFAULT_OUTPUT/'comparison/figures'
        self.assertEqual(len(list(folder.glob('Fig*.png'))),4);self.assertEqual(len(list(folder.glob('Fig*.svg'))),4)
