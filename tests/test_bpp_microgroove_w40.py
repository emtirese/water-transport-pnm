"""Focused W40 saved geometry, periodic topology and heat/vapor checks only."""
import csv
import json
from pathlib import Path
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'outputs/structured_main/manual_reference_case/micro_groove/g2d_a840_w40_angle_comparison_pbc'
NAMES=('F0_Flat','F1_90deg_W40','F2_60deg_W40','F3_45deg_W40')


class W40Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a={};cls.m={}
        for name in NAMES:
            folder=STUDY/'cases'/name
            with np.load(folder/'fields.npz',allow_pickle=False) as saved:cls.a[name]={k:saved[k].copy() for k in saved.files}
            cls.m[name]=json.loads((folder/'metadata.json').read_text())

    def test_actual_width_coverage_volume_and_mouths(self):
        for name,angle in zip(NAMES[1:],(90,60,45)):
            geometry=json.loads((STUDY/'cases'/name/'geometry.json').read_text())
            self.assertEqual(len(geometry['grooves']),2)
            for gr,xc in zip(geometry['grooves'],(350e-6,490e-6)):
                width,depth,length=gr['width_m'],gr['depth_m'],gr['length_m']
                np.testing.assert_allclose([width,depth,length],[40e-6,80e-6,480e-6/np.sin(np.deg2rad(angle))],atol=1e-15,rtol=1e-12)
                np.testing.assert_allclose(np.mean(np.asarray(gr['polygon_xy_m']),axis=0),[xc,600e-6],atol=1e-15,rtol=0)
                segments=[s for s in geometry['segments'] if s['groove_id']==gr['groove_id']]
                np.testing.assert_allclose(sum(s['volume_m3'] for s in segments),width*depth*length,rtol=1e-11)
            for mouth in geometry['mouths']:
                np.testing.assert_allclose(mouth['opening_area_m2'],40e-6*80e-6/np.sin(np.deg2rad(angle)),rtol=1e-11)
                self.assertEqual(mouth['storage_volume_m3'],0)
        with (STUDY/'diagnostics/geometry_metrics.csv').open() as f:rows=list(csv.DictReader(f))
        coverage=[float(r['total_projected_rib_coverage_percent']) for r in rows[::2]]
        self.assertTrue(coverage[0]<coverage[1]<coverage[2])

    def test_common_original_GDL_and_sources(self):
        ref=self.a[NAMES[0]]
        for a in self.a.values():
            for key in ('coords','pore_diameter_m','pore_volume_m3','pore_water_generation_mol_per_s','frozen_thermal__pore_heat_input_W'):
                np.testing.assert_array_equal(a[key][:5040],ref[key][:5040])
            self.assertEqual(int(a['pore_gdl'].sum()),5040)

    def test_periodic_pairs_lengths_and_counts(self):
        for a in self.a.values():
            mask=a['throat_periodic_x'];conns=a['conns'][mask]
            self.assertEqual(int(mask.sum()),240);self.assertEqual(int(a['throat_gdl'].sum()),14322)
            np.testing.assert_array_equal(a['coords'][conns[:,0],1:],a['coords'][conns[:,1],1:])
            np.testing.assert_allclose(np.linalg.norm(a['minimum_image_displacement_m'][mask],axis=1),40e-6,atol=1e-15,rtol=0)
            self.assertEqual(len(np.unique(np.sort(a['conns'],axis=1),axis=0)),len(a['conns']))

    def test_flat_and_45_saved_fields_are_exact_reference_copies(self):
        ref=STUDY.parent/'g2d_a840_axial_bc_study/periodic'
        for name,old in ((NAMES[0],'F0_Flat'),(NAMES[3],'F3_45deg')):
            with np.load(ref/('case_'+old)/'fields.npz',allow_pickle=False) as saved:
                self.assertEqual(set(saved.files),set(self.a[name]))
                for key in saved.files:np.testing.assert_array_equal(self.a[name][key],saved[key])

    def test_conservation_and_discharge(self):
        for name,a in self.a.items():
            s=self.m[name]['summary'];self.assertTrue(all(self.m[name]['checks'].values()))
            self.assertLessEqual(abs(s['mass_residual_mol_per_s']),s['mass_tolerance_mol_per_s'])
            self.assertLessEqual(abs(s['energy_residual_W']),s['energy_tolerance_W'])
            rate=a['pore_vapor_reservoir_outward_mol_per_s'][a['pore_channel_mouth']].sum()
            np.testing.assert_allclose(rate/a['pore_water_generation_mol_per_s'].sum(),s['groove_removal_fraction'],rtol=1e-12,atol=1e-15)
        p=json.loads((STUDY/'provenance.json').read_text())
        self.assertEqual(p['solver_counts']['FourierConduction.run'],2)
        self.assertEqual(p['solver_counts']['FickianDiffusion.run'],2)
        self.assertTrue(all(v==0 for k,v in p['solver_counts'].items() if k not in ('FourierConduction.run','FickianDiffusion.run')))

    def test_poster_signed_D2_and_inventory(self):
        with (STUDY/'poster/data/D2_signed_axial_vapor_rate.csv').open() as f:rows=list(csv.DictReader(f))
        for row in rows:
            a=self.a[row['case']];t=int(row['throat_id']);i,j=a['conns'][t]
            expected=a['signed_throat_vapor_0_to_1_mol_per_s'][t]*np.sign(a['coords'][j,1]-a['coords'][i,1])*1e9
            np.testing.assert_allclose(float(row['signed_increasing_s_nmol_per_s']),expected,atol=1e-18,rtol=1e-12)
        values=[float(r['signed_increasing_s_nmol_per_s']) for r in rows]
        self.assertLess(min(values),0);self.assertGreater(max(values),0)
        figures=STUDY/'poster/figures'
        self.assertEqual(len(list(figures.glob('*.png'))),17);self.assertEqual(len(list(figures.glob('*.svg'))),17)
        self.assertFalse((figures/'E7_PBC_Robustness.png').exists())

    def test_notebook_control_panel_and_valid_code_cells(self):
        import nbformat
        nb=nbformat.read(ROOT/'structured_g2d_a840_w40_workflow.ipynb',as_version=4);nbformat.validate(nb)
        source='\n'.join(c.source for c in nb.cells if c.cell_type=='code')
        self.assertIn('AXIAL_BC_MODE = "periodic"',source)
        self.assertIn('run_and_plot',source);self.assertIn('plot_only',source)
        for i,cell in enumerate(nb.cells):
            if cell.cell_type=='code':compile(cell.source,f'notebook_cell_{i}','exec')


if __name__=='__main__':unittest.main()
