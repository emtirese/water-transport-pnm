import json
import unittest
import numpy as np
from pnm_visualization import Geometry, Field, Snapshot, FieldRegistry, FieldSpec
from pnm_visualization.field_maps import MapSelection, prepare_field_map, plot_field_map, map_metadata, selection_from_configuration


def fixture(kind='continuous', physical='signed_rate'):
    xyz=np.array([[0,0,-1],[2,0,1],[0,2,0],[2,2,0],[0,3,1]],float)*1e-6
    conns=np.array([[0,1],[2,3],[1,4],[0,4]])
    g=Geometry(xyz,conns,np.arange(10,15),np.arange(20,24))
    vals=np.array([-2.,1.,3.,np.nan]); valid=np.array([1,1,1,0],bool)
    if kind=='boolean': vals=np.array([True,False,True,False]); valid[:]=True
    if kind=='categorical': vals=np.array([2,4,2,4]); valid[:]=True
    f=Field(vals,'throat','1',valid,'synthetic:throat.value','final')
    s=Snapshot(g,{'q':f},{'case_id':'synthetic','stage':'final','throat_region_masks':{'r':[True,True,False,True]}})
    r=FieldRegistry();r.register(FieldSpec('q','throat.value','Synthetic field','test','1','throat',kind,physical,('final',),'synthetic',('maps',)))
    return s,r


class ThroatTests(unittest.TestCase):
    def test_selection_semantics_and_endpoints(self):
        s,r=fixture()
        d=prepare_field_map(s,'q',MapSelection('xy',position_m=0,throat_selection='intersects'),r,method='segments')
        np.testing.assert_array_equal(d['ids'],[20,21,23]); np.testing.assert_array_equal(d['endpoint_ids'][0],[10,11])
        np.testing.assert_allclose(d['coords_m'][0],[1e-6,0]); self.assertEqual(d['representation'],'plane_intersection_markers')
        d=prepare_field_map(s,'q',MapSelection('xy',position_m=0,throat_selection='endpoints'),r,method='segments')
        np.testing.assert_array_equal(d['ids'],[21]); np.testing.assert_array_equal(d['endpoints_m'][0],s.geometry.coords[[2,3]])
        d=prepare_field_map(s,'q',MapSelection('xy',position_m=0,throat_selection='centers'),r,method='segments')
        np.testing.assert_array_equal(d['ids'],[20,21,23]); self.assertEqual(d['representation'],'throat_center_markers')

    def test_masks_region_bounds_and_periodic(self):
        s,r=fixture(); mask=np.array([1,1,1,1],bool); seam=np.array([1,0,0,0],bool)
        sel=MapSelection('xy',throat_selection='explicit',throat_mask=mask,periodic_throats=seam,region='r')
        d=prepare_field_map(s,'q',sel,r,method='segments');np.testing.assert_array_equal(d['ids'],[21,23])
        self.assertEqual(d['representation'],'projected_segments');self.assertFalse(d['valid'][-1])
        with self.assertRaisesRegex(ValueError,'throat mask'): prepare_field_map(s,'q',MapSelection('xy',throat_selection='explicit'),r,method='segments')
        with self.assertRaisesRegex(ValueError,'Unknown throat region'): prepare_field_map(s,'q',MapSelection('xy',throat_selection='explicit',throat_mask=mask,region='absent'),r,method='segments')
        np.testing.assert_array_equal(s.geometry.conns,[[0,1],[2,3],[1,4],[0,4]])

    def test_colors_types_and_reproducibility(self):
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for kind,physical in [('continuous','signed_rate'),('categorical','identifier'),('boolean','categorical')]:
            s,r=fixture(kind,physical); sel=MapSelection('xy',throat_selection='explicit',throat_mask=[True,True,True,False],periodic_throats=[False,False,True,False])
            fig,ax,d=plot_field_map(s,'q',sel,r,method='segments'); meta=map_metadata(s,'q',sel,d,registry=r,figure=fig)
            cfg=json.loads(json.dumps(meta))['configuration']; reconstructed=selection_from_configuration(cfg)
            again=prepare_field_map(s,'q',reconstructed,r,method=cfg['method'])
            np.testing.assert_array_equal(d['ids'],again['ids']);np.testing.assert_array_equal(d['values'],again['values'])
            self.assertEqual(cfg['limits'],d['limits']);self.assertEqual(cfg['selection']['throat_selection'],'explicit')
            fig2,ax2,d2=plot_field_map(s,'q',reconstructed,r,method=cfg['method'],limits=cfg['limits'])
            self.assertEqual(d2['limits'],d['limits']);plt.close(fig2)
            if kind=='continuous': self.assertEqual(d['limits'],[-2.,2.])
            self.assertEqual(meta['association'],'throat');self.assertIn('periodic_throats',meta['mask_sha256']);plt.close(fig)

    def test_intersection_does_not_draw_projected_crossing(self):
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        s,r=fixture();sel=MapSelection('xy',position_m=0,throat_selection='intersects',periodic_throats=[False,False,False,True])
        fig,ax,d=plot_field_map(s,'q',sel,r,method='segments')
        self.assertFalse(any(isinstance(c,LineCollection) for c in ax.collections));plt.close(fig)

    def test_solver_independent_import(self):
        import subprocess,sys
        code="import sys; import pnm_visualization.field_maps; assert 'openpnm' not in sys.modules; assert 'pyvista' not in sys.modules; assert 'openpnm_project' not in sys.modules"
        subprocess.run([sys.executable,'-B','-c',code],check=True)

if __name__=='__main__': unittest.main()
