import unittest
import numpy as np
from pnm_visualization import Geometry, Snapshot
from pnm_visualization.geometry import visibility_preset, select_entities
from pnm_visualization.network_3d import prepare_render_data
from pnm_visualization.scale_bar import ScaleBarConfig, orthographic_scale_pixels, scale_bar_label, domain_dimensions_label

class VisibilityTests(unittest.TestCase):
 def setUp(self):
  coords=np.array([(x,y,z) for x in range(3) for y in range(3) for z in range(3)],float)
  edges=np.array([[i,j] for i,a in enumerate(coords) for j,b in enumerate(coords) if j>i and np.abs(a-b).sum()==1],int)
  self.s=Snapshot(Geometry(coords,edges,np.arange(27),np.arange(len(edges)),np.ones(27),np.ones(len(edges))),{}, {'stage':'final','region_masks':{'boundary':np.arange(27)%2==0}})
 def test_camera_faces_and_complete(self):
  sel=visibility_preset(self.s,'complete',elevation=30,azimuth=-45)
  p,t=select_entities(self.s,sel); self.assertEqual(len(p),27)
  c=sel.classifications; self.assertEqual(c['physical_exterior'].sum(),26)
  self.assertFalse(c['camera_facing_exterior'][6]); self.assertTrue(c['camera_facing_exterior'][2])
  self.assertLess(sel.exterior_mask.sum(),27); self.assertTrue(c['remaining_interior'][13])
  self.assertTrue(self.s.metadata['region_masks']['boundary'][0]);self.assertEqual(len(t),len(self.s.geometry.conns))
  reverse=visibility_preset(self.s,'camera_facing',elevation=-30,azimuth=135)
  self.assertFalse(np.array_equal(reverse.exterior_mask,sel.exterior_mask))
 def test_sheet_cut_section_and_no_mutation(self):
  before=self.s.geometry.coords.copy(); b=[[-.1,1.1],[-.1,2.1],[-.1,2.1]]
  sel=visibility_preset(self.s,'open_cutaway',bounds=b,elevation=30,azimuth=-45,sheet_axis=1)
  self.assertTrue(sel.classifications['cutaway_surface'][13]);p,t=select_entities(self.s,sel)
  self.assertTrue(np.all(np.isin(self.s.geometry.conns[t],p)));np.testing.assert_array_equal(before,self.s.geometry.coords)
  sec=visibility_preset(self.s,'thin_section',sheet_axis=1,sheet_coordinate=1,section_width=.1)
  self.assertEqual(len(select_entities(self.s,sec)[0]),9)
  for preset in ('camera_facing','camera_sheet','pores_only','roi'):
   kw={'sheet_axis':0} if preset in ('camera_sheet','pores_only') else ({'bounds':b} if preset=='roi' else {})
   ids,edges=select_entities(self.s,visibility_preset(self.s,preset,**kw));self.assertGreater(len(ids),0)
   if preset=='pores_only':self.assertEqual(len(edges),0)
 def test_unstructured_rejected(self):
  s=Snapshot(Geometry([[0,0,0],[1,1,1],[3,0,0]],[[0,1],[1,2]],[0,1,2],[0,1]),{}, {'stage':'final'})
  with self.assertRaisesRegex(ValueError,'explicit masks'):visibility_preset(s,'complete')
 def test_default_no_exterior(self):
  self.assertFalse(prepare_render_data(self.s,style=__import__('pnm_visualization.config',fromlist=['VisualizationConfig']).VisualizationConfig(show_pores=False,show_throats=False))['exterior'].any())
 def test_scale_bar(self):
  self.assertAlmostEqual(orthographic_scale_pixels(.2,1000,1),100)
  self.assertEqual(scale_bar_label(ScaleBarConfig(length_m=.0002)), '200 µm')
  with self.assertRaises(ValueError):orthographic_scale_pixels(1,1000,1,orthographic=False)
  with self.assertRaisesRegex(ValueError,'unavailable'):domain_dimensions_label({},ScaleBarConfig(domain_dimensions=True))
  self.assertEqual(domain_dimensions_label({'domain_dimensions_m':[.001,.002,.003]},ScaleBarConfig(domain_dimensions=True,unit='mm')),'1 × 2 × 3 mm')

 def test_scale_against_vtk_projection(self):
  import pyvista as pv
  plot=pv.Plotter(off_screen=True,window_size=(600,400))
  try:
   plot.camera_position=[(0,0,10),(0,0,0),(0,1,0)];plot.enable_parallel_projection();plot.camera.parallel_scale=1
   plot.screenshot(return_img=True)
   ren=plot.renderer
   def point(x):
    ren.SetWorldPoint(x,0,0,1);ren.WorldToDisplay();return ren.GetDisplayPoint()
   pixels=abs(point(.2)[0]-point(0)[0])
   self.assertAlmostEqual(pixels,orthographic_scale_pixels(.2,400,plot.camera.parallel_scale),places=6)
  finally:plot.close()

if __name__=='__main__':unittest.main()
