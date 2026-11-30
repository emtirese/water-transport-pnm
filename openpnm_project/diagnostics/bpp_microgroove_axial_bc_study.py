"""Explicit opt-in axial GDL BC study, with immutable legacy references."""
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from unittest.mock import patch

import numpy as np
import openpnm as op
from . import bpp_microgroove_g2d as g
from .bpp_microgroove_angle_840um import OUTPUT as SOURCE,CONFIGURATION,build_flat
from .bpp_microgroove_angle_840um_adapter import angle_study_transport_context
from ..geometry import bpp_microgroove_transport_properties as transport
from ..geometry.bpp_microgroove_angle_840um import augment
from ..geometry.bpp_microgroove_axial_pbc import (
    axial_boundary_bundle,install_wrapped_spacing,minimum_image_displacements,verify_grooves_inside,MODES,
)
from ..plotting.bpp_microgroove_axial_bc_analysis import metric,write_csv,profiles
from ..plotting.bpp_microgroove_angle_840um_upper_half import CASES

CONFIG=g.ROOT/'configs/bpp_microgroove_a840_axial_bc.json'
DEFAULT_OUTPUT=g.ROOT/json.loads(CONFIG.read_text())['output_directory']


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def axial_transport_context():
    """Private clones retain a regeneration-safe minimum-image spacing model."""
    original=transport.clone_network
    def clone(pn):
        copied=original(pn)
        if np.any(copied.get('throat.periodic_x',False)):
            install_wrapped_spacing(copied)
        return copied
    with angle_study_transport_context(),patch.object(transport,'clone_network',clone):
        yield


def fingerprint(mode):
    files=[Path(__file__),g.ROOT/'openpnm_project/geometry/bpp_microgroove_axial_pbc.py',CONFIG,CONFIGURATION,
           Path(g.__file__),Path(g.heat_stage.__file__),Path(transport.__file__),
           g.ROOT/'openpnm_project/diagnostics/bpp_microgroove_angle_840um_adapter.py',
           g.ROOT/'openpnm_project/geometry/bpp_microgroove_angle_840um.py',
           g.ROOT/'openpnm_project/steps/vapor_diffusion.py',g.ROOT/'openpnm_project/steps/heat_transfer.py',
           g.ROOT/'configs/main_simulation_config.json',g.ROOT/'configs/reduced_aghighi_2017_development_config.json']
    files.extend(SOURCE/(name+'.npz') for name in CASES)
    for path in files:
        if not path.exists():raise FileNotFoundError(f'Required axial study input missing: {path}')
    hashes={str(p.relative_to(g.ROOT)):digest(p) for p in files}
    return {'mode':mode,'critical_input_sha256':hashes}


def run_axial_bc_study(mode='no_flux',output_dir=None):
    """Explicit mode; verified repeat calls reuse results, never mutate them."""
    if mode not in MODES:raise ValueError(f'axial_bc_mode must be one of {MODES}')
    folder=Path(output_dir).resolve() if output_dir else DEFAULT_OUTPUT
    identity=fingerprint(mode)
    manifest_path=folder/'manifest.json'
    if folder.exists():
        if manifest_path.is_file():
            old=json.loads(manifest_path.read_text())
            if old.get('status')=='PASS' and old.get('identity')==identity:
                for rel,expected in old['artifact_sha256'].items():
                    if not (folder/rel).is_file() or digest(folder/rel)!=expected:raise RuntimeError(f'Study artifact changed: {rel}')
                return {'status':'PASS','mode':mode,'output_dir':folder,'reused_verified_outputs':True}
        raise FileExistsError(f'Output exists with different inputs, mode or failed gate; use a fresh output_dir: {folder}')
    folder.mkdir(parents=True);(folder/'logs').mkdir()
    previous={str(p):digest(p) for p in SOURCE.parent.rglob('*') if p.is_file() and DEFAULT_OUTPUT not in p.parents and folder not in p.parents}
    for root in (g.ROOT/'configs',g.ROOT/'openpnm_project'):
        previous.update({str(p):digest(p) for p in root.rglob('*') if p.is_file() and p.suffix in ('.py','.json')})
    checks={};counts={};allmetrics=[];seamrows=[];mouthrows=[];replay={}
    cfg=json.loads(CONFIGURATION.read_text());modes=('no_flux','periodic') if mode=='compare' else (mode,)
    try:
        base=build_flat(cfg)
        np.testing.assert_equal(base['network'].Np,5040);np.testing.assert_equal(base['network'].Nt,14082)
        expected_grooves={name:augment(base,angle,cfg) for name,angle in zip(CASES[1:],(90,60,45))}
        with axial_transport_context(),g.dry_only(counts):
            for bc in modes:
                flat=axial_boundary_bundle(base,bc)
                bundles={CASES[0]:flat,**{n:augment(flat,angle,cfg) for n,angle in zip(CASES[1:],(90,60,45))}}
                mode_metrics=[];flat_rh=None
                for name,bundle in bundles.items():
                    verify_grooves_inside(bundle)
                    if name!=CASES[0]:
                        expected=expected_grooves[name]['microgrooves'];actual=bundle['microgrooves']
                        for key in ('grooves','segments','mouths'):
                            if json.dumps(g.vapor_stage._jsonable(actual[key]),sort_keys=True)!=json.dumps(g.vapor_stage._jsonable(expected[key]),sort_keys=True):raise AssertionError('Groove geometry or mouth changed')
                        for key in ('area_total_m2','area_channel_m2','area_flat_rib_m2','area_groove_m2'):
                            np.testing.assert_array_equal(actual['mapping'][key],expected['mapping'][key])
                        strip=lambda rows:[{k:v for k,v in r.items() if k!='throat_id'} for r in rows]
                        if json.dumps(strip(actual['mapping']['connections']),sort_keys=True)!=json.dumps(strip(expected['mapping']['connections']),sort_keys=True):raise AssertionError('Interface mapping changed')
                    other=bundles[CASES[1]] if name==CASES[0] else bundle
                    setup=g.build_transport_pair(g.assumed_test_parameters(),pair={'flat':flat,'grooved':other})
                    # Regenerating the GDL reference must not undo minimum-image lengths.
                    ref=setup['reference']['case']['network'];sm=ref.get('throat.periodic_x',np.zeros(ref.Nt,bool))
                    if bc=='periodic':
                        before=ref['throat.conduit_lengths'].copy();ref.regenerate_models()
                        np.testing.assert_array_equal(ref['throat.conduit_lengths'],before)
                        np.testing.assert_allclose(ref['throat.spacing'][sm],40e-6,rtol=1e-12,atol=1e-15)
                    result=g.solve_coupled_case(setup,name,bundle=bundle)
                    if not all(result['checks'].values()):raise AssertionError(result['checks'])
                    a=result['arrays'];pn=bundle['network'];seam=np.asarray(pn['throat.periodic_x'],bool)
                    a.update(throat_periodic_x=seam.copy(),minimum_image_displacement_m=minimum_image_displacements(pn))
                    np.testing.assert_equal(seam.sum(),240 if bc=='periodic' else 0)
                    np.testing.assert_equal(a['throat_gdl'].sum(),14322 if bc=='periodic' else 14082)
                    with np.load(SOURCE/(name+'.npz'),allow_pickle=False) as accepted:
                        for key in ('coords','pore_diameter_m','pore_volume_m3','pore_bottom_source','pore_channel_GDL'):
                            np.testing.assert_array_equal(a[key],accepted[key])
                        np.testing.assert_array_equal(a['conns'][:14082],accepted['conns'][:14082])
                        np.testing.assert_array_equal(a['pore_vapor_value_BC_XB'],accepted['pore_vapor_value_BC_XB'])
                        np.testing.assert_array_equal(a['pore_water_generation_mol_per_s'],accepted['pore_water_generation_mol_per_s'])
                        if bc=='no_flux':
                            gate=g._compare_fields(a,accepted,[(k,k) for k in ('fourier_temperature_K','h2o_mole_fraction','relative_humidity','pore_vapor_reservoir_outward_mol_per_s','vapor_conductance_mol_per_s','frozen_thermal_conductance_W_per_K')])
                            if gate['status']!='PASS':raise AssertionError(f'Gate 0 no_flux replay failed: {gate}')
                            saved_meta=json.loads(accepted['metadata_json'].item())['summary']
                            for key in ('under_rib_RH_volume_mean','groove_outlet_mol_per_s','conventional_outlet_mol_per_s'):
                                np.testing.assert_allclose(result['summary'][key],saved_meta[key],rtol=g.TOL.regression_relative,atol=g.vapor_stage.RATE_ATOL if 'mol_per_s' in key else g.TOL.regression_absolute)
                            replay[name]=gate
                    if flat_rh is None:flat_rh=result['summary']['under_rib_RH_volume_mean']
                    row=metric(result,bc,name,flat_rh);mode_metrics.append(row);allmetrics.append(row)
                    case_dir=folder/bc/('case_'+name);case_dir.mkdir(parents=True)
                    np.savez_compressed(case_dir/'fields.npz',**a)
                    g._json(case_dir/'metadata.json',{'summary':result['summary'],'checks':result['checks'],'model_metadata':result['metadata'],'axial_bc_mode':bc,'original_GDL_seam_is_internal':True})
                    heat_flux=result['thermal']['arrays']['signed_throat_heat_0_to_1_W']
                    for t in np.flatnonzero(seam):
                        i,j=a['conns'][t];length=np.linalg.norm(a['minimum_image_displacement_m'][t])
                        seamrows.append({'mode':bc,'case':name,'throat_id':int(t),'pore_i':int(i),'pore_j':int(j),'y_um':a['coords'][i,1]*1e6,'z_um':a['coords'][i,2]*1e6,
                                         'wrapped_length_m':length,'unwrapped_length_m':float(np.linalg.norm(a['coords'][j]-a['coords'][i])),
                                         'wrapped_dx_m':a['minimum_image_displacement_m'][t,0],'throat_diameter_m':pn['throat.diameter'][t],
                                         'throat_area_m2':pn['throat.cross_sectional_area'][t],'thermal_control_face_area_m2':40e-6*40e-6,
                                         'vapor_conductance_mol_per_s':a['vapor_conductance_mol_per_s'][t],
                                         'thermal_conductance_W_per_K':a['frozen_thermal_conductance_W_per_K'][t],
                                         'signed_vapor_i_to_j_mol_per_s':a['signed_throat_vapor_0_to_1_mol_per_s'][t],
                                         'signed_heat_i_to_j_W':heat_flux[t]})
                    mouthrows.extend({'mode':bc,'case':name,'pore_id':int(i),'signed_outward_mol_per_s':a['pore_vapor_reservoir_outward_mol_per_s'][i]} for i in np.flatnonzero(a['pore_channel_mouth']))
                    checks[bc+'/'+name]={'status':'PASS','checks':result['checks'],'seam_count':int(seam.sum()),'GDL_throat_count':int(a['throat_gdl'].sum())}
                write_csv(folder/bc/'case_metrics.csv',mode_metrics)
        target=folder/'comparison';target.mkdir(exist_ok=True)
        paired=[]
        for name in CASES:
            group=[r for r in allmetrics if r['case']==name]
            if mode=='compare':
                n,p=group
                paired.append({'case':name,'no_flux_RH_percent':n['mean_under_rib_RH_percent'],'periodic_RH_percent':p['mean_under_rib_RH_percent'],
                               'BC_shift_pp':p['mean_under_rib_RH_percent']-n['mean_under_rib_RH_percent'],
                               'no_flux_groove_benefit_pp':n['groove_benefit_pp'],'periodic_groove_benefit_pp':p['groove_benefit_pp'],
                               'no_flux_groove_exit_percent':n['groove_exit_percent'],'periodic_groove_exit_percent':p['groove_exit_percent']})
        if paired:write_csv(target/'paired_metrics.csv',paired)
        if seamrows:write_csv(target/'seam_connection_audit.csv',seamrows)
        if mouthrows:write_csv(target/'individual_mouth_fluxes.csv',mouthrows)
        write_csv(target/'conservation_report.csv',allmetrics)
        profiles(folder,modes)
        if mode=='compare':
            from ..plotting.bpp_microgroove_axial_bc_study import plot
            plot(folder)
        unchanged=all(Path(p).is_file() and digest(p)==value for p,value in previous.items())
        if not unchanged:raise AssertionError('Protected legacy output/configuration/source changed')
        g._json(folder/'verification.json',{'status':'PASS','case_gates':checks,'no_flux_replay':replay,'solver_counts':counts,'protected_files_unchanged':True,'D32_status':'Separate pre-existing plotting source hash mismatch; not rebaselined or closed.'})
        g._json(folder/'preserved_legacy_sha256.json',previous)
        reports(folder,mode,allmetrics,paired)
        git=subprocess.run(['git','rev-parse','HEAD'],cwd=g.ROOT,capture_output=True,text=True)
        artifacts={str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file() and p!=manifest_path}
        g._json(manifest_path,{'status':'PASS','identity':identity,'created_utc':datetime.now(timezone.utc).isoformat(),
                              'python':platform.python_version(),'OpenPNM':op.__version__,'numpy':np.__version__,'git_commit':git.stdout.strip(),
                              'seed':cfg['seed'],'angle_configuration':cfg,'artifact_sha256':artifacts})
        return {'status':'PASS','mode':mode,'output_dir':folder,'reused_verified_outputs':False}
    except Exception as exc:
        g._json(folder/'verification.json',{'status':'BLOCKED','failed_check':str(exc),'completed_gates':checks,'no_flux_replay':replay,'solver_counts':counts})
        (folder/'AXIAL_PBC_IMPLEMENTATION_REPORT.md').write_text('# BLOCKED\n\n'+str(exc)+'\nNo baseline was corrected or reapproved.\n',encoding='utf-8')
        raise


def reports(folder,mode,rows,paired):
    lines=['# A840 axial GDL boundary study','',f'Numerical study status: PASS; explicitly selected mode: {mode}.',
           'The separate D32 plotting-source integrity issue remains open; no historical baseline changed.','',
           'Only original GDL x-face links change. Periodic mode adds exactly 240 bijective seam throats with 40 um wrapped spacing; there are no new pores and no groove seam links.',
           'Native OpenPNM Network defaults include an unwrapped throat.spacing model. Each periodic private clone explicitly replaces that model with minimum-image spacing; regeneration is checked not to overwrite conduit lengths.',
           'Pore sizes are frozen. Native spheres-and-cylinders throat.max_size=min(endpoint diameters), throat.diameter=0.5*throat.max_size, conduit lengths and size factors are reused. No RNG draw is added.',
           'Vapor retains local cD and the existing Eq. (2)-(3) serial pore/throat/pore law. Heat retains effective Cartesian GDL conductivity times control-face area divided by pitch. The raw x endpoint separation still identifies the correct Cartesian axis; its magnitude is not used as the thermal path length.',
           'Source density, total generation/heat, reservoirs, groove polygons, cavity volumes, fractional interface areas and mouth locations remain unchanged. Geometry manifests retain the nonuniform two-groove placement; no new pitch is imposed.',
           'Seams are internal links. Signed heat follows the existing heat i-to-j law; signed vapor follows the existing transformed-potential convention g*(X_j-X_i). Internal endpoint contributions cancel. No seam term is counted as an external outlet.',
           'No pressure gradient, convection, oxygen, phase change, latent feedback, IP, liquid water, new groove geometry or larger domain is introduced. All simulation fields are saved separately from accepted references.','',
           'Case and source/conservation metrics: comparison/conservation_report.csv. Seam geometry, vapor and heat conductances/fluxes: comparison/seam_connection_audit.csv (when periodic). Fields and BC arrays: each case_*/fields.npz. Figures and source CSVs can be regenerated without solving.', '',
           'No-flux gate compares full temperature, vapor composition, RH, conductance and reservoir-flux arrays to the saved A840 reference at existing tolerances. Single periodic mode still uses identical baseline inputs and geometry but does not claim a fresh no-flux replay in that invocation; compare mode supplies that gate.', '',
           'A field need not have equal first/last center values: these centers are separated by one physical lattice step across the seam. Wrapped displacement is exported explicitly so downstream tools do not interpret a seam as an 800 um throat. No geometry-only VTK with ambiguous unwrapped edge lengths is produced.']
    (folder/'AXIAL_PBC_IMPLEMENTATION_REPORT.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
    scientific=['# Axial boundary sensitivity: stationary dry model','',
                'RH>1 is dry-model supersaturation, not liquid saturation. Groove exit fraction is a share of prescribed generated vapor, not an RH reduction. Benefits always use the flat case at the SAME boundary mode.']
    if paired:
        scientific+=['','| Case | no_flux RH [%] | periodic RH [%] | BC shift [pp] | no_flux benefit [pp] | periodic benefit [pp] |','|---|---:|---:|---:|---:|---:|']
        scientific += [f'| {r["case"]} | {r["no_flux_RH_percent"]:.6f} | {r["periodic_RH_percent"]:.6f} | {r["BC_shift_pp"]:+.6f} | {r["no_flux_groove_benefit_pp"]:.6f} | {r["periodic_groove_benefit_pp"]:.6f} |' for r in paired]
        for bc in ('no_flux','periodic'):
            ordered=sorted((r for r in rows if r['mode']==bc and r['case']!=CASES[0]),key=lambda r:r['mean_under_rib_RH'])
            scientific.append(f'{bc} lower-to-higher under-rib RH ordering: '+', '.join(r['case'] for r in ordered)+'.')
        scientific.append('The changes quantify only the axial cut-connectivity assumption. They must not be attributed to channel gas flow, liquid drainage or different groove coverage. The repeated unit cell retains 140 um internal center distance and a 700 um gap to the next repeated pair. This is not a uniform-pitch groove optimization.')
    scientific.append('This is one frozen stochastic realization and one stationary dry operating point. Generality across materials, realizations, wet regimes and geometry resolution is not established. See exported local x-profile shifts for the largest local BC response and its original pore-center location.')
    (folder/'AXIAL_PBC_SCIENTIFIC_INTERPRETATION.md').write_text('\n\n'.join(scientific)+'\n',encoding='utf-8')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=MODES,default='no_flux');p.add_argument('--output-dir',type=Path)
    args=p.parse_args();result=run_axial_bc_study(args.mode,args.output_dir);print(result)
