import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from pnm_visualization import Geometry, Snapshot, Field, FieldRegistry, FieldSpec
from pnm_visualization.geometry import Selection, select_entities, boundary_sheet_selection
from pnm_visualization.config import VisualizationConfig
from pnm_visualization.style import rh_scale
from pnm_visualization.network_3d import render_network, prepare_render_data, physical_throat_mesh
from pnm_visualization.render_export import export_render

class RenderingTests(unittest.TestCase):
    def setUp(self):
        g=Geometry([[0,0,0],[1,0,0],[2,1,1]],[[0,1],[1,2]],[3,4,5],[6,7],[.3,.4,.5],[.1,.2])
        self.s=Snapshot(g,{'custom':Field([1,2,3],'pore','1',[True]*3,'synthetic','final'),
                           'flux':Field([-2,3],'throat','mol/s',[True]*2,'synthetic','final'),
                           'category':Field([4,8,4],'pore','1',[True]*3,'synthetic','final'),
                           'occupied':Field([True,False,True],'pore','1',[True]*3,'synthetic','final')},{'stage':'final','case_id':'synthetic'})
        self.reg=FieldRegistry()
        for id,assoc,unit,kind,physical in [('custom','pore','1','continuous','intensive'),('flux','throat','mol/s','continuous','signed_rate'),('category','pore','1','categorical','identifier'),('occupied','pore','1','boolean','categorical')]:
            self.reg.register(FieldSpec(id,id,id,id,unit,assoc,kind,physical,('final',),'synthetic'))
    def test_selection_and_periodic(self):
        p,t=select_entities(self.s,Selection(bounds=[[-1,1.5],[-1,2],[-1,2]],periodic_throats=np.array([True,False])))
        np.testing.assert_array_equal(p,[0,1]);self.assertEqual(len(t),0);self.assertEqual(len(self.s.geometry.conns),2)
    def test_boundary_sheet_preset(self):
        sel=boundary_sheet_selection(self.s,faces=((0,'min'),),sheet_axis=1)
        p,t=select_entities(self.s,sel); self.assertIn(0,p); self.assertEqual(len(sel.exterior_mask),3)
        np.testing.assert_array_equal(self.s.geometry.conns,[[0,1],[1,2]])
    def test_rh_scales(self):
        for vals in ([.7,.9],[.7,1.6],[1.1,1.6]):
            cmap,norm=rh_scale(vals);self.assertEqual(norm.vmax,max(vals));self.assertFalse(np.allclose(cmap(norm(vals[0])),cmap(norm(vals[-1]))))
    def test_physical_throat_mesh(self):
        g=self.s.geometry;p,f=physical_throat_mesh(g.coords,g.conns,g.throat_diameter,scale=2,sides=8)
        self.assertEqual(p.shape,(32,3));self.assertEqual(f.shape,(32,4))
        for i in range(2):
            pts=p[i*16:(i+1)*16];a,b=g.coords[g.conns[i]]
            np.testing.assert_allclose(pts[:8].mean(axis=0),a,atol=1e-14);np.testing.assert_allclose(pts[8:].mean(axis=0),b,atol=1e-14)
            np.testing.assert_allclose(np.linalg.norm(pts[:8]-a,axis=1),g.throat_diameter[i],atol=1e-14)
    def test_registry_association_and_types(self):
        d=prepare_render_data(self.s,'flux',registry=self.reg);self.assertEqual(d['limits'],(-3,3));self.assertEqual(d['manifest']['association'],'throat')
        self.assertEqual(d['manifest'],prepare_render_data(self.s,'flux',registry=self.reg)['manifest'])
        self.assertEqual(prepare_render_data(self.s,'custom',registry=self.reg)['manifest']['field_source'],'synthetic')
        with self.assertRaises(ValueError):prepare_render_data(self.s,'category',style=VisualizationConfig(edge_coloring='endpoint_mean'),registry=self.reg)
        with self.assertRaises(ValueError):prepare_render_data(self.s,'absent',registry=self.reg)
        with self.assertRaises(ValueError):prepare_render_data(self.s,'custom')
        bad=Snapshot(self.s.geometry,{'custom':Field([1,2,3],'pore','1',[True]*3,'s','dry')},{'stage':'dry'})
        with self.assertRaises(ValueError):prepare_render_data(bad,'custom',registry=self.reg)
    def test_offscreen_fields_and_metadata(self):
        for name in ('custom','flux','category','occupied'):
            img,m=render_network(self.s,name,style=VisualizationConfig(window_size=(300,300),anti_aliasing=False),registry=self.reg)
            self.assertEqual(img.shape,(300,300,3));self.assertEqual(m['throat_ids'],[6,7]);self.assertEqual(m['original_property'],name)
            if name=='category':self.assertEqual(m['categories'],[4,8])
            if name=='occupied':self.assertEqual(m['categories'],[False,True])
            self.assertEqual(m['pore_scale'],1.0);self.assertEqual(m['throat_scale'],1.0)
        _, axes_meta=render_network(self.s,'custom',style=VisualizationConfig(window_size=(300,300),anti_aliasing=False,show_orientation_axes=True),registry=self.reg)
        self.assertTrue(axes_meta['config']['show_orientation_axes'])
        self.assertIn('vtk_version',axes_meta)
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'fig.png';b=Path(tmp)/'manifest.json';export_render(img,m,a,b)
            self.assertEqual(json.loads(b.read_text())['field'],'occupied')
            with self.assertRaises(FileExistsError):export_render(img,m,a,b)
            self.assertTrue(a.exists())
    def test_geometry_missing_throat_diameters(self):
        g=Geometry([[0,0,0],[1,0,0]],[[0,1]],[0,1],[0],[.2,.3]);s=Snapshot(g,{}, {'stage':'final'})
        with self.assertRaisesRegex(ValueError,'throat diameters'):prepare_render_data(s)
        self.assertEqual(len(prepare_render_data(s,style=VisualizationConfig(show_throats=False))['pore_indices']),2)

if __name__=='__main__':unittest.main()
