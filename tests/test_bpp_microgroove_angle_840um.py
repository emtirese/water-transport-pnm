"""A840 analytical geometry, saved-field and conservation verification."""
import json
import unittest
import numpy as np
from openpnm_project.diagnostics.bpp_microgroove_angle_840um import OUTPUT,CONFIGURATION,build_flat
from openpnm_project.geometry.bpp_microgroove_angle_840um import augment,intersection,area_centroid,transport_geometry
from openpnm_project.diagnostics import bpp_microgroove_g2d as g
from openpnm_project.plotting.bpp_microgroove_g2d_spatial_rh import sha256


class AngleTests(unittest.TestCase):
    def test_polygon_kernel(self):
        p=np.array([[0.,0.],[2,0],[3,1],[1,1]])
        self.assertAlmostEqual(area_centroid(p)[0],2)
        self.assertAlmostEqual(area_centroid(intersection(p,[0,3,0,.5]))[0],1)
        self.assertEqual(area_centroid(intersection(p,[4,5,0,1]))[0],0)

    def test_geometries(self):
        cfg=json.loads(CONFIGURATION.read_text());flat=build_flat(cfg)
        self.assertEqual(flat['network'].Np,5040)
        target=40e-6/np.sin(np.pi/4)*480e-6
        for angle,count in ((90,30),(60,35),(45,43)):
            b=augment(flat,angle,cfg);d=b['microgrooves']
            for key in flat['network'].keys():
                np.testing.assert_array_equal(b['network'][key][:len(flat['network'][key])],flat['network'][key])
            for gr in d['grooves']:
                self.assertEqual(gr['segment_count'],count)
                seg=[s for s in d['segments'] if s['groove_id']==gr['groove_id']]
                self.assertAlmostEqual(sum(s['volume_m3'] for s in seg)/target/80e-6,1,places=10)
            self.assertAlmostEqual(sum(d['mapping']['area_groove_m2'])/(2*target),1,places=10)
            for mouth in d['mouths']:self.assertAlmostEqual(mouth['opening_area_m2']/(target/480e-6*80e-6),1,places=10)
            geom,_,_=transport_geometry(b,{'gas_open_fraction':.5,'thermal_interface_area_fraction':1.})
            for c in d['connections']:
                if c['kind']=='groove_channel_mouth':
                    gr=d['grooves'][c['groove_id']];t=c['throat_id']
                    self.assertAlmostEqual(geom['area_vapor_m2'][t]/(gr['width_m']*gr['depth_m']),1)
                    self.assertGreater(geom['length_i_m'][t],0)

    def test_saved_validation_and_preservation(self):
        v=json.loads((OUTPUT/'verification.json').read_text());self.assertEqual(v['numerical_status'],'PASS')
        for name in ('F0_Flat','F1_90deg','F2_60deg','F3_45deg'):self.assertTrue(all(v['checks'][name].values()))
        for name in ('C0_Flat','C3_Open50'):self.assertEqual(v['checks']['reference_'+name]['status'],'PASS')
        p=json.loads((OUTPUT/'provenance.json').read_text());self.assertTrue(p['protected_outputs_unchanged'])
        self.assertTrue(all(sha256(path)==h for path,h in p['protected_sha256'].items()))
        self.assertEqual(len(list(OUTPUT.glob('Fig*.png'))),10)
        self.assertEqual(len(list(OUTPUT.glob('Fig*.svg'))),10)

    def test_metrics_reconstruct(self):
        names=('F0_Flat','F1_90deg','F2_60deg','F3_45deg');base=None
        for name in names:
            with np.load(OUTPUT/(name+'.npz')) as a:
                s=json.loads(a['metadata_json'].item())['summary'];m=a['pore_under_rib'];v=a['pore_volume_m3'];rh=a['relative_humidity']
                self.assertAlmostEqual(s['under_rib_RH_volume_mean'],np.average(rh[m],weights=v[m]))
                self.assertAlmostEqual(s['under_rib_supersaturated_volume_fraction'],v[m&(rh>1)].sum()/v[m].sum())
                self.assertLessEqual(abs(s['mass_residual_mol_per_s']),s['mass_tolerance_mol_per_s'])
                self.assertLessEqual(abs(s['energy_residual_W']),s['energy_tolerance_W'])
                if base is None:base={k:a[k][a['pore_gdl']].copy() for k in ('coords','pore_diameter_m','pore_volume_m3','pore_bottom_source')}
                else:
                    for k,b in base.items():np.testing.assert_array_equal(a[k][a['pore_gdl']],b)

    def test_sources_boundaries_and_conductances(self):
        from openpnm_project.plotting.bpp_microgroove_g2d_realization_robustness import read
        names=('F0_Flat','F1_90deg','F2_60deg','F3_45deg')
        source=None;heat=None
        for name in names:
            with np.load(OUTPUT/(name+'.npz')) as a:
                np.testing.assert_allclose(a['pressure_Pa'],110000,rtol=0,atol=0)
                m=a['pore_bottom_source'];self.assertEqual(int(m.sum()),630)
                np.testing.assert_allclose(a['wall_reference_temperature_K'][a['pore_groove']],350.15)
                if source is None:source=a['pore_water_generation_mol_per_s'][m].copy()
                else:np.testing.assert_array_equal(a['pore_water_generation_mol_per_s'][m],source)
                self.assertEqual(int(a['pore_channel_mouth'].sum()),0 if name==names[0] else 4)
                if name!=names[0]:
                    rows=read(OUTPUT/(name+'_connection_geometry.csv'))
                    for row in rows:
                        self.assertGreater(float(row['vapor_conductance_mol_per_s']),0)
                        self.assertGreater(float(row['thermal_conductance_W_per_K']),0)
                        self.assertGreater(float(row['length_i_m']),0)
                        if row['kind']=='gdl_groove_interface':self.assertAlmostEqual(float(row['area_vapor_m2'])/float(row['overlap_area_m2']),.5)
