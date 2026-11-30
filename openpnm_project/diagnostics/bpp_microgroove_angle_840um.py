"""Opt-in independent 840 um stationary dry angle comparison."""
import argparse
import json
from pathlib import Path
import tempfile
import numpy as np
from . import bpp_microgroove_g2d as g
from .bpp_microgroove_g2d_realization_robustness import preflight, build_pair
from ..geometry.bpp_microgrooves import build_microgroove_geometry, CONFIG
from ..geometry.bpp_microgroove_angle_840um import augment
from ..plotting.bpp_microgroove_g2d_spatial_rh import sha256
from .bpp_microgroove_angle_840um_adapter import angle_study_transport_context

CONFIGURATION=g.ROOT/'configs/bpp_microgroove_angle_840um.json'
OUTPUT=g.OUTPUT.parent/'g2d_angle_comparison_840um'


def build_flat(cfg):
    reference=json.loads(CONFIG.read_text())
    reference['gdl_config']=str((CONFIG.parent/reference['gdl_config']).resolve())
    with tempfile.TemporaryDirectory() as temp:
        p=Path(temp)/'groove.json';p.write_text(json.dumps(reference))
        return build_microgroove_geometry(p,enabled=False,overrides={'domain_x_m':cfg['domain_x_m']})


@angle_study_transport_context()
def run():
    if OUTPUT.exists():raise FileExistsError(OUTPUT)
    cfg=json.loads(CONFIGURATION.read_text())
    protected={str(p):sha256(p) for p in g.OUTPUT.parent.rglob('*') if p.is_file()}
    OUTPUT.mkdir(parents=True)
    checks={};counts={};metrics=[];geometries=[]
    try:
        preflight()
        # Reproduce both original porewise solutions before using the new adapter.
        original=build_pair(42);setup=g.build_transport_pair(g.assumed_test_parameters(),pair=original)
        with g.dry_only(counts):
            for name,side in (('C0_Flat','flat'),('C3_Open50','grooved')):
                result=g.solve_coupled_case(setup,name,bundle=original[side])
                with np.load(g.OUTPUT/(name+'_coupled_dry_solution.npz')) as saved:
                    comparison=g._compare_fields(result['arrays'],saved,[(k,k) for k in ('fourier_temperature_K','h2o_mole_fraction','relative_humidity')])
                checks['reference_'+name]=comparison
                if comparison['status']!='PASS':raise AssertionError('Legacy reference replay failed')
            flat=build_flat(cfg)
            assert flat['network'].Np==5040
            bundles={'F0_Flat':flat}
            bundles.update({f'F{i}_{angle}deg':augment(flat,angle,cfg) for i,angle in enumerate(cfg['angles_deg'],1)})
            results={}
            for name,bundle in bundles.items():
                if name=='F0_Flat':other=bundles['F1_90deg']
                else:other=bundle
                pair={'flat':flat,'grooved':other}
                setup=g.build_transport_pair(g.assumed_test_parameters(),pair=pair)
                result=g.solve_coupled_case(setup,name,bundle=bundle)
                results[name]=result
                checks[name]=result['checks']
                if not all(result['checks'].values()):raise AssertionError(f'{name} numerical failure')
                meta={'summary':result['summary'],**result['metadata']}
                np.savez_compressed(OUTPUT/(name+'.npz'),**result['arrays'],metadata_json=np.array(json.dumps(g.vapor_stage._jsonable(meta))))
                data=bundle['microgrooves']
                geometry={k:data.get(k,[]) for k in ('grooves','segments','mouths','connections')}
                if data['enabled']:geometry['mapping']=data['mapping']
                g._json(OUTPUT/(name+'_geometry.json'),geometry)
                if data['enabled']:
                    g._csv(OUTPUT/(name+'_overlap_mapping.csv'),data['mapping']['connections'])
                    from ..geometry.bpp_microgroove_angle_840um import transport_geometry
                    cg,_,_=transport_geometry(bundle,{'gas_open_fraction':.5,'thermal_interface_area_fraction':1.})
                    g._csv(OUTPUT/(name+'_connection_geometry.csv'),[{'throat_id':c['throat_id'],'kind':c['kind'],**{k:float(v[c['throat_id']]) for k,v in cg.items()},'vapor_conductance_mol_per_s':result['arrays']['vapor_conductance_mol_per_s'][c['throat_id']],'thermal_conductance_W_per_K':result['arrays']['frozen_thermal_conductance_W_per_K'][c['throat_id']]} for c in data['connections']])
                    for gr in data['grooves']:
                        seg=[s for s in data['segments'] if s['groove_id']==gr['groove_id']]
                        geometries.append({'case':name,**gr,'projected_area_m2':sum(s['gdl_facing_area_m2'] for s in seg),'volume_m3':sum(s['volume_m3'] for s in seg),'mouth_area_m2':data['mouths'][0]['opening_area_m2'],'normal_axial_area_m2':gr['width_m']*gr['depth_m']})
                    g._csv(OUTPUT/(name+'_mouth_fluxes.csv'),result['vapor']['groove_budgets'])
                a=result['arrays'];s=result['summary'];base=results['F0_Flat']['summary']
                metrics.append({**s,'delta_under_rib_RH_pp':100*(s['under_rib_RH_volume_mean']-base['under_rib_RH_volume_mean']),
                                'delta_supersaturated_volume_pp':100*(s['under_rib_supersaturated_volume_fraction']-base['under_rib_supersaturated_volume_fraction']),
                                'groove_discharge_percent':100*s['groove_removal_fraction']})
                # Every plotted point is exported; masks/weights are original GDL fields.
                rows=[]
                for z in np.unique(a['coords'][a['pore_gdl'],2]):
                    for region,mask in (('rib',a['pore_under_rib']),('channels',a['pore_gdl']&~a['pore_under_rib'])):
                        m=mask&np.isclose(a['coords'][:,2],z,rtol=0,atol=1e-15)
                        rows.append({'region':region,'z_over_delta_GDL':z/320e-6,'RH_percent':100*np.average(a['relative_humidity'][m],weights=a['pore_volume_m3'][m])})
                g._csv(OUTPUT/(name+'_through_plane.csv'),rows)
                rows=[]
                for z in (20e-6,300e-6):
                    for y in np.unique(a['coords'][a['pore_gdl'],1]):
                        m=a['pore_gdl']&np.isclose(a['coords'][:,2],z,atol=1e-15,rtol=0)&np.isclose(a['coords'][:,1],y,atol=1e-15,rtol=0)
                        rows.append({'z_m':z,'y_m':y,'RH_percent':100*np.average(a['relative_humidity'][m],weights=a['pore_volume_m3'][m])})
                g._csv(OUTPUT/(name+'_lateral.csv'),rows)
            g._csv(OUTPUT/'case_metrics.csv',metrics);g._csv(OUTPUT/'geometry_summary.csv',geometries)
            with np.load(g.OUTPUT/'C0_Flat_coupled_dry_solution.npz') as saved:base=json.loads(saved['metadata_json'].item())['summary']
            np.testing.assert_allclose(metrics[0]['generation_mol_per_s']/base['generation_mol_per_s'],2.625,rtol=1e-10)
            np.testing.assert_allclose(metrics[0]['heat_input_W']/base['heat_input_W'],2.625,rtol=1e-10)
        from ..plotting.bpp_microgroove_angle_840um import plot
        plot(OUTPUT)
        status='NUMERICAL_PASS_REGRESSION_REVIEW_REQUIRED'
    except Exception as exc:
        g._json(OUTPUT/'verification.json',{'status':'FAIL','error':str(exc),'checks':checks,'solver_counts':counts})
        raise
    finally:
        unchanged=all(sha256(p)==h for p,h in protected.items())
        g._json(OUTPUT/'provenance.json',{'config':cfg,'protected_sha256':protected,'protected_outputs_unchanged':unchanged})
    g._json(OUTPUT/'verification.json',{'status':status,'numerical_status':'PASS','checks':checks,'solver_counts':counts,'validation_note':'Shared adapters require legacy frozen-source hash review; numerical passing is not full study validation.'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','plot']);args=p.parse_args()
    if args.action=='run':run()
    else:
        from ..plotting.bpp_microgroove_angle_840um import plot
        plot(OUTPUT)
