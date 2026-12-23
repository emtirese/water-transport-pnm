import json
from pathlib import Path
import subprocess
import shutil
import tempfile
import sys
import unittest
import numpy as np
from pnm_visualization import Field, FieldRegistry, FieldSpec, Geometry, Snapshot, Unavailable, load_snapshot, validate_snapshot

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT/'outputs/structured_main/manual_reference_case'

class SnapshotTests(unittest.TestCase):
    def geometry(self, coords=None, conns=None):
        c = np.asarray(coords if coords is not None else [[0,0,0],[1,0,0],[1,1,1]],float)
        t = np.asarray(conns if conns is not None else [[0,1],[1,2]],int)
        return Geometry(c,t,np.arange(len(c)),np.arange(len(t)),pore_diameter=np.arange(len(c))+1)

    def test_dimensionality_orientation_heterogeneity(self):
        for c in ([[0,0,0],[0,2,0],[0,4,0]], [[0,0,0],[1,0,1],[1,1,1]], [[0,0,0],[1,2,3],[2,4,9]]):
            g=self.geometry(c); self.assertEqual(g.coords.shape,(3,3));self.assertEqual(g.pore_diameter.tolist(),[1,2,3])

    def test_validation(self):
        with self.assertRaises(ValueError): Geometry([[0,1]],np.empty((0,2),int),[0],[])
        with self.assertRaises(ValueError): self.geometry(conns=[[0,3]])
        with self.assertRaises(ValueError): Geometry([[0,0,0],[1,0,0]],[[0,1]],[0,0],[0])
        with self.assertRaises(ValueError): Field([1,np.nan], 'pore','K',[True,True],'src','final')
        f=Field([1,np.nan,2], 'pore','K',[True,False,True],'src','final')
        with self.assertRaises(ValueError): Snapshot(self.geometry(),{'T':f},{'stage':'dry'})
        with self.assertRaises(ValueError): Snapshot(self.geometry(),{'T':Field([1], 'pore','K',[True],'src','final')},{'stage':'final'})

    def test_read_only_and_missing(self):
        raw=np.array([1.,2.,3.]); meta={'stage':'final','nested':{'x':[1]}}
        s=Snapshot(self.geometry(),{'T':Field(raw,'pore','K',[True]*3,'src','final')},meta)
        raw[0]=99; meta['nested']['x'][0]=99
        self.assertEqual(s.field('T').values[0],1); self.assertEqual(s.metadata['nested']['x'][0],1)
        with self.assertRaises(ValueError): s.field('T').values.setflags(write=True)
        with self.assertRaises(TypeError): s.metadata['stage']='dry'
        self.assertIsInstance(s.field('missing'),Unavailable); self.assertTrue(validate_snapshot(s).valid)

    def test_reference_stages_and_values(self):
        s=load_snapshot(CASE,stage='final'); dry=load_snapshot(CASE,stage='dry_predictor')
        with np.load(CASE/'diagnostic_fields.npz',allow_pickle=False) as d:
            np.testing.assert_array_equal(s.field('temperature').values,d['temperature_k'])
            np.testing.assert_array_equal(s.field('relative_humidity').values,d['post_eq17_relative_humidity'])
            np.testing.assert_array_equal(dry.field('relative_humidity').values,d['pre_nucleation_relative_humidity'])
        self.assertIsInstance(dry.field('temperature'),Unavailable)
        self.assertEqual(s.geometry.conns.shape,(20220,2)); self.assertEqual(len(s.geometry.coords),7200)
        with self.assertRaises(ValueError): load_snapshot(CASE,stage='future')

    def test_missing_geometry_and_misaligned_topology(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            with self.assertRaises(FileNotFoundError): load_snapshot(folder,stage='final')
            for name in ('diagnostic_fields.npz','reduced_physical_liquid_diagnostic_fields.npz','fig8_final_fields.vtk','02d_vapor_diffusion_summary.json','02e_relative_humidity_summary.json'):
                shutil.copyfile(CASE/name,folder/name)
            path=folder/'02e_relative_humidity_summary.json'
            data=json.loads(path.read_text());data['pore_relative_humidity'][0]+=0.01;path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'disagrees'): load_snapshot(folder,stage='final')
            shutil.copyfile(CASE/'02e_relative_humidity_summary.json',path)
            vtk=folder/'fig8_final_fields.vtk'; lines=vtk.read_text().splitlines(); j=next(i for i,line in enumerate(lines) if line.startswith('LINES ')); lines[j+1]='2 0 2'; vtk.write_text('\n'.join(lines)+'\n')
            with self.assertRaisesRegex(ValueError,'not aligned'): load_snapshot(folder,stage='final')

    def test_wrong_association_and_missing_unit(self):
        with self.assertRaises(ValueError): Field([1], 'cluster','1',[True],'src','final')
        with self.assertRaises(ValueError): Field([1], 'pore','',[True],'src','final')
        with self.assertRaises(ValueError): Snapshot(self.geometry(),{'T':Field([1,2], 'pore','K',[True,True],'src','final')},{'stage':'final'})

    def test_clean_process_import(self):
        script="import sys,pnm_visualization; print(','.join(x for x in sys.modules if x=='openpnm_project' or x.startswith(('openpnm.','matplotlib','pyvista','vtk'))))"
        result=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,text=True,capture_output=True,check=True)
        self.assertEqual(result.stdout.strip(),'')

class RegistryTests(unittest.TestCase):
    def test_registration_and_invalid_operations(self):
        r=FieldRegistry(); spec=FieldSpec('arbitrary','x','X','A new scalar','K','pore','continuous','intensive',('final',),'fixture',aggregations=('weighted_mean',))
        r.register(spec); self.assertTrue(r.validate_operation('arbitrary','weighted_mean'))
        with self.assertRaises(ValueError): r.validate_operation('arbitrary','sum')
        with self.assertRaises(ValueError): r.register(spec)
        with self.assertRaises(ValueError): FieldSpec('cluster','x','ID','identifier','1','pore','categorical','identifier',('final',),'fixture',aggregations=('mean',))

if __name__ == '__main__': unittest.main()
