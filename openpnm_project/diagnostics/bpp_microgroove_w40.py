"""Independent constant-normal-width A840 dry study with corrected axial PBC."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import shutil

import numpy as np
import openpnm as op

from . import bpp_microgroove_g2d as g
from .bpp_microgroove_angle_840um import CONFIGURATION, build_flat
from .bpp_microgroove_axial_bc_study import axial_transport_context
from ..geometry.bpp_microgroove_angle_840um import augment, area_centroid
from ..geometry.bpp_microgroove_axial_pbc import axial_boundary_bundle, minimum_image_displacements, verify_grooves_inside
from ..plotting.bpp_microgroove_axial_bc_analysis import metric, write_csv

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / 'outputs/structured_main/manual_reference_case/micro_groove/g2d_a840_axial_bc_study/periodic'
OUTPUT = REFERENCE.parent.parent / 'g2d_a840_w40_angle_comparison_pbc'
CASES = ('F0_Flat', 'F1_90deg_W40', 'F2_60deg_W40', 'F3_45deg_W40')


def build_w40(flat, angle, config):
    """Feed a constant normal width to the existing equal-mouth-width builder.

    That builder sets w = normal_width_45 / sin(45) * sin(angle).
    Inverting this input convention changes geometry only, not constitutive laws.
    """
    cfg = deepcopy(config)
    cfg['normal_width_45_m'] = 40e-6 if angle == 45 else 40e-6 * np.sin(np.pi/4) / np.sin(np.deg2rad(angle))
    return augment(flat, angle, cfg)


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-24, equal_nan=True)


def verify_reuse(setup, bundle, reference_name, new_name, reference_folder=None):
    """Verify prepared operators/BCs and stored solutions without calling run()."""
    folder = Path(reference_folder) if reference_folder is not None else REFERENCE / ('case_' + reference_name)
    with np.load(folder / 'fields.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    old = json.loads((folder / 'metadata.json').read_text())
    if old['axial_bc_mode'] != 'periodic' or not all(old['checks'].values()):
        raise ValueError('Reference is not a passing final periodic state')
    case = g.prepared_case(setup, bundle=bundle)
    pn = case['network']
    for prop, key in (('pore.coords','coords'),('throat.conns','conns'),('pore.volume','pore_volume_m3'),
                      ('pore.diameter','pore_diameter_m'),('throat.diameter','throat_diameter_m'),
                      ('throat.periodic_x','throat_periodic_x')):
        assert_close(pn[prop], arrays[key])
    for key in ('grooves',):
        if json.dumps(g.vapor_stage._jsonable(bundle['microgrooves'].get(key,[])), sort_keys=True) != json.dumps(old['model_metadata']['vapor'][key], sort_keys=True):
            raise ValueError('Reference groove geometry differs')
    if case['reference']['thermal_settings'] != old['model_metadata']['thermal']['settings']:
        raise ValueError('Thermal inputs differ from reference')
    if case['reference']['config']['operating_point'] != old['model_metadata']['vapor']['operating_point']:
        raise ValueError('Operating-point inputs differ from reference')
    for key, value in case['parameters'].items():
        if value != old['model_metadata']['vapor']['parameters'][key]:
            raise ValueError(f'Reference parameter differs: {key}')
    assert_close(case['thermal'][g.THERMAL], arrays['frozen_thermal_conductance_W_per_K'])
    for short in ('value','rate'):
        assert_close(case['thermal_algorithm']['pore.bc.'+short], arrays['frozen_thermal__pore_'+short+'_BC_K' if short=='value' else 'frozen_thermal__pore_rate_BC_W'])
        assert_close(case['vapor_algorithm']['pore.bc.'+short], arrays['pore_vapor_'+short+'_BC_XB' if short=='value' else 'pore_vapor_rate_BC_mol_per_s'])
    for key, values in case['reservoir_conductances'].items():
        assert_close(values, arrays['frozen_thermal__'+key+'_conductance_W_per_K'])
    for key, saved in (('length_i_m','connection_length_i_m'),('length_j_m','connection_length_j_m'),('area_thermal_m2','interface_area_m2')):
        assert_close(case['connection_geometry'][key], arrays['frozen_thermal__'+saved])
    case['thermal_algorithm']['pore.temperature'] = arrays['fourier_temperature_K'].copy()
    heat = g.heat_stage.summarize_solution(case, new_name)
    if not all(heat['checks'].values()):
        raise ValueError(f'Reused heat field residual check failed: {heat["checks"]}')
    g.refresh_transport_properties(case, arrays['fourier_temperature_K'])
    assert_close(case['air'][g.VAPOR], arrays['vapor_conductance_mol_per_s'])
    assert_close(case['air']['pore.pressure'], arrays['pressure_Pa'])
    case['vapor_algorithm'][g.vapor_stage.QUANTITY] = arrays['X_B'].copy()
    vapor = g.summarize_vapor(case, new_name)
    if not all(vapor['checks'].values()):
        raise ValueError('Reused vapor field residual check failed')
    for key in ('relative_humidity','signed_throat_vapor_0_to_1_mol_per_s','pore_vapor_reservoir_outward_mol_per_s'):
        assert_close(vapor['arrays'][key], arrays[key])
    for key in ('under_rib_RH_volume_mean','groove_outlet_mol_per_s','generation_mol_per_s'):
        assert_close(vapor['summary'][key], old['summary'][key])
    metadata = deepcopy(old)
    metadata['summary']['case'] = new_name
    metadata['reuse'] = {'source':str(folder), 'operator_BC_geometry_and_saved_solution_checks':'PASS', 'solver_runs':0}
    return arrays, metadata


def geometry_rows(name, bundle):
    rows=[]; data=bundle['microgrooves']; rib_area=840e-6*480e-6
    for gr in data.get('grooves',[]):
        gid=gr['groove_id']; width=gr['width_m']; length=gr['length_m']; depth=gr['depth_m']
        area,_=area_centroid(np.asarray(gr['polygon_xy_m']))
        segments=[s for s in data['segments'] if s['groove_id']==gid]
        mouths=[m for m in data['mouths'] if m['groove_id']==gid]
        assert_close(width,40e-6);assert_close(depth,80e-6)
        assert_close(area,width*length)
        assert_close(sum(s['volume_m3'] for s in segments),width*length*depth)
        for mouth in mouths:
            assert_close(mouth['opening_area_m2'],width/np.sin(np.deg2rad(gr['angle_deg']))*depth)
            assert_close(mouth['normal_axial_area_m2'],width*depth)
        rows.append({'case':name,'groove':gid+1,'angle_deg':gr['angle_deg'],'normal_width_um':width*1e6,
            'depth_um':depth*1e6,'length_um':length*1e6,'segment_count':len(segments),
            'footprint_area_m2':area,'cavity_volume_m3':sum(s['volume_m3'] for s in segments),
            'channel_mouth_opening_area_m2':mouths[0]['opening_area_m2'],'axial_cross_section_m2':width*depth,
            'total_projected_rib_coverage_percent':2*area/rib_area*100})
    if rows:
        assert_close(sum(r['footprint_area_m2'] for r in rows),data['mapping']['area_groove_m2'].sum())
    return rows


def run_study(output=OUTPUT, axial_bc_mode='periodic'):
    if axial_bc_mode != 'periodic':
        raise ValueError('W40 study supports corrected periodic only; no no-flux fallback')
    output=Path(output).resolve()
    previous_execution={};previous_counts={}
    if output.exists():
        if (output/'provenance.json').is_file() and json.loads((output/'provenance.json').read_text()).get('status')=='PASS':
            verify_saved(output)
            return output
        if not (output/'diagnostics/failure.json').is_file():
            raise FileExistsError(f'Partial or incompatible study exists; use a fresh output directory: {output}')
        prior=json.loads((output/'diagnostics/failure.json').read_text())
        previous_execution={r['case']:r for r in prior.get('completed_cases',[])}
        previous_counts=prior.get('solver_counts',{})
    output.mkdir(parents=True,exist_ok=True);(output/'cases').mkdir(exist_ok=True);(output/'diagnostics').mkdir(exist_ok=True)
    cfg=json.loads(CONFIGURATION.read_text());counts={};execution=[];geometries=[];metrics=[]
    try:
        base=build_flat(cfg)
        flat=axial_boundary_bundle(base,'periodic')
        bundles={CASES[0]:flat,**{name:build_w40(flat,angle,cfg) for name,angle in zip(CASES[1:],(90,60,45))}}
        with axial_transport_context(),g.dry_only(counts):
            for name,bundle in bundles.items():
                print(f'W40: preparing {name}',flush=True)
                verify_grooves_inside(bundle);geometries.extend(geometry_rows(name,bundle))
                setup=g.build_transport_pair(g.assumed_test_parameters(),pair={'flat':flat,'grooved':bundles[CASES[1]] if name==CASES[0] else bundle})
                reference_name={'F0_Flat':'F0_Flat','F3_45deg_W40':'F3_45deg'}.get(name)
                folder=output/'cases'/name
                resume_saved=(folder/'fields.npz').is_file() and (folder/'metadata.json').is_file()
                if resume_saved:
                    arrays,metadata=verify_reuse(setup,bundle,None,name,reference_folder=folder)
                    status=previous_execution.get(name,{}).get('execution','existing_W40_state_verified_without_resolve')
                elif reference_name:
                    arrays,metadata=verify_reuse(setup,bundle,reference_name,name)
                    status='reused_after_verification'
                else:
                    result=g.solve_coupled_case(setup,name,bundle=bundle)
                    if not all(result['checks'].values()):raise ValueError(result['checks'])
                    arrays=result['arrays'];pn=bundle['network']
                    arrays.update(throat_periodic_x=pn['throat.periodic_x'].copy(),minimum_image_displacement_m=minimum_image_displacements(pn))
                    metadata={'summary':result['summary'],'checks':result['checks'],'model_metadata':result['metadata'],'axial_bc_mode':'periodic'}
                    status='newly_solved'
                metadata['study']='constant normal width 40 um; depth 80 um; coverage intentionally angle dependent'
                pn=bundle['network']; seam=np.asarray(pn['throat.periodic_x'],bool)
                assert int(seam.sum())==240 and int(arrays['throat_gdl'].sum())==14322
                assert_close(np.linalg.norm(arrays['minimum_image_displacement_m'][seam],axis=1),np.full(240,40e-6))
                assert_close(arrays['coords'][:5040],flat['network'].coords)
                assert_close(arrays['pore_volume_m3'][:5040],flat['network']['pore.volume'])
                folder.mkdir(exist_ok=True)
                if resume_saved:pass
                elif reference_name:shutil.copy2(REFERENCE/('case_'+reference_name)/'fields.npz',folder/'fields.npz')
                else:np.savez_compressed(folder/'fields.npz',**arrays)
                g._json(folder/'metadata.json',metadata)
                g._json(folder/'geometry.json',{key:bundle['microgrooves'].get(key,[]) for key in ('grooves','segments','mouths','connections','mapping')})
                if bundles[name]['microgrooves']['enabled']:
                    write_csv(folder/'overlap_mapping.csv',bundle['microgrooves']['mapping']['connections'])
                s=metadata['summary'];f=metrics[0]['mean_under_rib_RH'] if metrics else s['under_rib_RH_volume_mean']
                metrics.append(metric({'arrays':arrays,'summary':s},'periodic',name,f))
                execution.append({'case':name,'execution':status,'source_case':reference_name,'checks':'PASS'})
                print(f'W40: {name}: {status}; RH={s["under_rib_RH_volume_mean"]*100:.6f}%; discharge={s["groove_removal_fraction"]*100:.6f}%',flush=True)
        counts={key:value+previous_counts.get(key,0) for key,value in counts.items()}
        write_csv(output/'diagnostics/geometry_metrics.csv',geometries)
        write_csv(output/'diagnostics/case_metrics.csv',metrics)
        g._json(output/'diagnostics/execution_and_checks.json',{'status':'PASS','cases':execution,'solver_counts':counts})
        g._json(output/'provenance.json',{'status':'PASS','created_utc':datetime.now(timezone.utc).isoformat(),
            'study':'equal_width_W40','axial_bc_mode':'periodic','normal_width_m':40e-6,'depth_m':80e-6,
            'base_angle_configuration':cfg,'seed':cfg['seed'],'gas_open_fraction':.5,'cases':execution,
            'reference_dataset':str(REFERENCE),'Python':platform.python_version(),'OpenPNM':op.__version__,'numpy':np.__version__,
            'solver_counts':counts,'no_equal_coverage_or_legacy_outputs_modified':True})
        verify_saved(output)
        failure=output/'diagnostics/failure.json'
        if failure.exists():
            target=output/'diagnostics/recovered_preparation_failure.json'
            if not target.exists():failure.rename(target)
        return output
    except Exception as exc:
        g._json(output/'diagnostics/failure.json',{'status':'FAIL','error':str(exc),'completed_cases':execution,'solver_counts':counts})
        raise


def verify_saved(output=OUTPUT):
    """Focused saved-array geometry/PBC/source and conservation checks only."""
    reference=None;rows=[]
    for name in CASES:
        folder=Path(output)/'cases'/name
        with np.load(folder/'fields.npz',allow_pickle=False) as data:a={k:data[k].copy() for k in data.files}
        meta=json.loads((folder/'metadata.json').read_text());s=meta['summary']
        if meta['axial_bc_mode']!='periodic' or not all(meta['checks'].values()):raise ValueError('Case gates failed')
        if reference is None:reference=a
        for key in ('coords','pore_volume_m3','pore_diameter_m','pore_water_generation_mol_per_s','frozen_thermal__pore_heat_input_W'):
            assert_close(a[key][:5040],reference[key][:5040])
        assert int(a['pore_gdl'].sum())==5040 and int(a['throat_periodic_x'].sum())==240
        if abs(s['mass_residual_mol_per_s'])>s['mass_tolerance_mol_per_s'] or abs(s['energy_residual_W'])>s['energy_tolerance_W']:
            raise ValueError('Saved conservation gate failed')
        i,j=a['conns'].T;q=a['signed_throat_vapor_0_to_1_mol_per_s'];out=np.zeros(len(a['coords']))
        np.add.at(out,i,q);np.add.at(out,j,-q)
        local=a['pore_water_generation_mol_per_s']-out-a['pore_vapor_reservoir_outward_mol_per_s']
        assert np.max(abs(local))<=s['mass_tolerance_mol_per_s']
        rows.append({'case':name,'mass_residual_mol_per_s':s['mass_residual_mol_per_s'],
                     'mass_relative_residual':s['mass_residual_normalized'],'energy_residual_W':s['energy_residual_W'],
                     'energy_relative_residual':s['energy_residual_normalized'],'max_vapor_pore_residual_mol_per_s':np.max(abs(local)),
                     'heat_input_W':s['heat_input_W'],'generation_mol_per_s':s['generation_mol_per_s'],
                     'seam_count':240,'checks_passed':True})
    write_csv(Path(output)/'diagnostics/conservation.csv',rows)
    return rows
