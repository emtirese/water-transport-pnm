import unittest
import numpy as np
from pnm_visualization import Geometry, Field, Snapshot, FieldSpec, FieldRegistry
from pnm_visualization.field_maps import MapSelection, prepare_field_map, plot_field_map


def example():
    coords = np.array([(x,y,z) for x in (0.,2.,5.) for y in (0.,4.) for z in (0.,3.)]) * 1e-6
    geom = Geometry(coords, np.empty((0,2),dtype=int), np.arange(len(coords)), np.array([],dtype=int))
    vals = np.arange(len(coords),dtype=float); valid = np.ones(len(vals),bool); valid[0] = False
    snap = Snapshot(geom, {'temperature': Field(vals,'pore','K',valid,'fixture','final')}, {'stage':'final'})
    return snap


class FieldMapTests(unittest.TestCase):
    def test_surface_and_holes(self):
        s=example(); mask=np.ones(len(s.geometry.coords),bool); mask[2]=False
        d=prepare_field_map(s,'temperature',MapSelection('xy',surface='min',pore_mask=mask))
        self.assertEqual(d['normal_axis'],'z'); self.assertEqual(d['actual_position_m'],0)
        self.assertEqual(d['grid'].count(),4); self.assertTrue(d['grid'].mask[0,0]); self.assertTrue(d['grid'].mask[1,0])
        np.testing.assert_array_equal(d['values'],s.field('temperature').values[d['indices']])
        np.testing.assert_allclose(d['x_edges_m'],np.array([-1,1,3.5,6.5])*1e-6)

    def test_sections_and_no_implicit_aggregation(self):
        s=example(); d=prepare_field_map(s,'temperature',MapSelection('yz',position_m=2.1e-6))
        self.assertAlmostEqual(d['actual_position_m'],2e-6); self.assertAlmostEqual(d['requested_position_m'],2.1e-6)
        with self.assertRaisesRegex(ValueError,'exactly one layer'):
            prepare_field_map(s,'temperature',MapSelection('yz',position_m=2e-6,thickness_m=10e-6))
        with self.assertRaisesRegex(ValueError,'outside geometry'):
            prepare_field_map(s,'temperature',MapSelection('yz',position_m=9e-6))
        d=prepare_field_map(s,'temperature',MapSelection('xy',surface='top',through_plane_axis='z',top_direction=-1))
        self.assertEqual(d['actual_position_m'],0.)
        with self.assertRaisesRegex(ValueError,'requires matching'):
            prepare_field_map(s,'temperature',MapSelection('xy',surface='top'))

    def test_missing_and_irregular(self):
        s=example()
        with self.assertRaises((KeyError,ValueError)): prepare_field_map(s,'missing',MapSelection('xy',surface='min'))
        g=s.geometry; irregular=Geometry(g.coords[:-1],g.conns,g.pore_ids[:-1],g.throat_ids)
        f=s.field('temperature'); s2=Snapshot(irregular,{'temperature':Field(f.values[:-1],'pore','K',f.valid[:-1],'fixture','final')},{'stage':'final'})
        with self.assertRaisesRegex(ValueError,'Irregular'): prepare_field_map(s2,'temperature',MapSelection('xy',surface='min'))
        d=prepare_field_map(s2,'temperature',MapSelection('xy',surface='min',pore_mask=np.ones(len(irregular.coords),bool)),method='scatter')
        self.assertGreater(len(d['ids']),0)
        grid=[np.unique(g.coords[:,i]) for i in range(3)]
        d=prepare_field_map(s2,'temperature',MapSelection('xy',surface='max',grid_axes_m=grid))
        self.assertTrue(d['grid'].mask[-1,-1])

    def test_explicit_region_and_2d_and_1d_scatter(self):
        s=example(); region=np.arange(len(s.geometry.coords))%2==0
        s=Snapshot(s.geometry,dict(s.fields),{'stage':'final','region_masks':{'r':region}})
        d=prepare_field_map(s,'temperature',MapSelection('xy',surface='min',region='r'))
        self.assertTrue(region[d['indices']].all())
        with self.assertRaisesRegex(ValueError,'Unknown physical region'):
            prepare_field_map(s,'temperature',MapSelection('xy',surface='min',region='bad'))
        coords=np.array([[0,0,0],[1,0,0],[2,0,0]],float)
        g=Geometry(coords,np.empty((0,2),int),np.arange(3),np.array([],int))
        q=Snapshot(g,{'temperature':Field(np.arange(3.),'pore','K',np.ones(3,bool),'1d','final')},{'stage':'final'})
        self.assertEqual(len(prepare_field_map(q,'temperature',MapSelection('xy',surface='min'),method='scatter')['ids']),3)
        with self.assertRaisesRegex(ValueError,'at least two centers'):
            prepare_field_map(q,'temperature',MapSelection('xy',surface='min'))

    def test_new_categorical_field_and_plot(self):
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        s=example(); vals=np.arange(len(s.geometry.coords))%3
        s=Snapshot(s.geometry,{'class':Field(vals,'pore','1',np.ones(len(vals),bool),'fixture','final')},{'stage':'final'})
        r=FieldRegistry(); r.register(FieldSpec('class','class','Class','Fixture','1','pore','categorical','identifier',('final',),'fixture',('maps',)))
        fig,ax,d=plot_field_map(s,'class',MapSelection('xy',surface='min'),r)
        self.assertEqual(ax.get_aspect(),1.0); self.assertEqual(d['value_kind'],'categorical'); plt.close(fig)

    def test_boolean_and_wrong_association_or_stage(self):
        s=example(); n=len(s.geometry.coords); b=np.arange(n)%2==0
        s=Snapshot(s.geometry,{'occupancy':Field(b,'pore','1',np.ones(n,bool),'test','final')},{'stage':'final'})
        r=FieldRegistry(); r.register(FieldSpec('occupancy','occ','Occupancy','Test','1','pore','boolean','categorical',('final',),'test',('maps',)))
        d=prepare_field_map(s,'occupancy',MapSelection('xz',surface='max'),r)
        self.assertEqual(d['grid'].dtype.kind,'b')
        r2=FieldRegistry(); r2.register(FieldSpec('occupancy','occ','Occupancy','Test','1','throat','boolean','categorical',('final',),'test',('maps',)))
        with self.assertRaisesRegex(ValueError,'pore-associated'): prepare_field_map(s,'occupancy',MapSelection('xz',surface='max'),r2)
        r3=FieldRegistry(); r3.register(FieldSpec('occupancy','occ','Occupancy','Test','1','pore','boolean','categorical',('other',),'test',('maps',)))
        with self.assertRaisesRegex(ValueError,'stage'): prepare_field_map(s,'occupancy',MapSelection('xz',surface='max'),r3)

    def test_rh_scale_and_reference_values(self):
        from pathlib import Path
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from pnm_visualization import load_snapshot
        from pnm_visualization.style import rh_scale
        case=Path('outputs/structured_main/manual_reference_case')
        if not case.exists(): self.skipTest('Reference case not present')
        s=load_snapshot(case,stage='final')
        f=s.field('relative_humidity'); limits=(float(f.values.min()),float(f.values.max()))
        fig,ax,d=plot_field_map(s,'relative_humidity',MapSelection('xy',surface='max'),limits=limits)
        cmap,norm=rh_scale(f.values,limits)
        np.testing.assert_allclose(ax.collections[0].cmap(norm([.9,1,1.05])),cmap(norm([.9,1,1.05])))
        with np.load(case/'diagnostic_fields.npz',allow_pickle=False) as original:
            np.testing.assert_array_equal(d['values'],original['post_eq17_relative_humidity'][d['indices']])
        self.assertIn(1.,fig.axes[-1].get_yticks()); plt.close(fig)

    def test_rotated_2d_and_configuration_metadata(self):
        import json
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from pnm_visualization.field_maps import map_metadata, selection_from_configuration
        coords=np.array([(5.,y,z) for y in (0.,4.,9.) for z in (0.,2.)])*1e-6
        g=Geometry(coords,np.empty((0,2),int),np.arange(6),np.array([],int))
        f=Field(np.arange(6.),'pore','K',np.ones(6,bool),'synthetic:temperature','final')
        s=Snapshot(g,{'temperature':f},{'case_id':'2d','stage':'final','sources':{'input':'hash'}})
        for sel in (MapSelection('yz',surface='min'),MapSelection('yz',normalized_position=.5,pore_mask=[True,False,True,True,True,True])):
            fig,ax,d=plot_field_map(s,'temperature',sel,limits=(0,5))
            meta=map_metadata(s,'temperature',sel,d,figure=fig,dpi=240)
            cfg=json.loads(json.dumps(meta))['configuration']
            new=prepare_field_map(s,'temperature',selection_from_configuration(cfg),method=cfg['method'])
            np.testing.assert_array_equal(new['ids'],d['ids']);np.testing.assert_array_equal(new['values'],d['values'])
            self.assertEqual(cfg['limits'],[0.,5.]);self.assertEqual(meta['coordinate_orientation'],'yz')
            self.assertEqual(meta['sources'],{'input':'hash'}); self.assertEqual(meta['dpi'],240)
            self.assertEqual(meta['original_property'],'temperature_k');self.assertEqual(meta['association'],'pore')
            self.assertEqual(meta['actual_position_m'],d['actual_position_m'])
            fig2,ax2,d2=plot_field_map(s,'temperature',selection_from_configuration(cfg),method=cfg['method'],limits=cfg['limits'])
            self.assertEqual(d2['limits'],d['limits']);plt.close(fig2);plt.close(fig)

if __name__ == '__main__': unittest.main()
