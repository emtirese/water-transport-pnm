"""Opt-in fixed-temperature conductance interventions; unchanged G2d equations."""
import argparse
import json
from pathlib import Path
import numpy as np
import openpnm as op
from . import bpp_microgroove_g2d as g
from .bpp_microgroove_angle_840um import OUTPUT as SOURCE, CONFIGURATION, build_flat
from ..geometry.bpp_microgroove_angle_840um import augment, transport_geometry
from ..plotting.bpp_microgroove_g2d_spatial_rh import sha256
from .bpp_microgroove_angle_840um_adapter import angle_study_transport_context

OUTPUT=SOURCE.parent/'g2d_resistance_audit_840um'
GROUPS={'R1_GDL':'throat.gdl','R2_INTERFACE':'throat.gdl_groove_interface',
        'R3_GROOVE_AXIAL':'throat.groove_axial','R4_MOUTH':'throat.groove_channel_mouth'}
MULTIPLIERS=(.5,1.,2.,10.)


def load(name,folder=SOURCE):
    with np.load(folder/(name+'.npz'),allow_pickle=False) as f:
        return {k:f[k].copy() for k in f.files if k!='metadata_json'},json.loads(f['metadata_json'].item())


def classify(network):
    groups={name:np.asarray(network[label],bool).copy() for name,label in GROUPS.items()}
    if not np.all(np.sum(list(groups.values()),axis=0)==1):raise AssertionError('Missing or duplicate throat categories')
    i,j=network.conns.T;gd=network['pore.gdl'];gr=network.get('pore.microgroove',np.zeros(network.Np,bool));mouth=network.get('pore.channel_mouth',np.zeros(network.Np,bool))
    expected={'R1_GDL':gd[i]&gd[j],'R2_INTERFACE':(gd[i]&gr[j])|(gr[i]&gd[j]),
              'R3_GROOVE_AXIAL':gr[i]&gr[j],'R4_MOUTH':(gr[i]&mouth[j])|(mouth[i]&gr[j])}
    for name in groups:np.testing.assert_array_equal(groups[name],expected[name])
    return groups


def benchmark():
    rows=[]
    for name,angle in (('F1_90deg',90),('F2_60deg',60),('F3_45deg',45)):
        a,_=load(name);data=json.loads((SOURCE/(name+'_geometry.json')).read_text())
        gr=data['grooves'][0];segments=[s for s in data['segments'] if s['groove_id']==0]
        D=float(a['pore_h2o_diffusivity_m2_per_s'][a['pore_groove']][0]);K=float(a['pore_stagnant_film_coefficient_mol_per_m_s'][a['pore_groove']][0])
        # The same uniform coefficient is used for every angle and segment.
        if angle==90:Dref,Kref=D,K
        area=gr['width_m']*gr['depth_m'];length=gr['length_m'];segment_length=length/len(segments)
        for inclusive in (False,True):
            from ..plotting.bpp_microgroove_g2d_realization_robustness import read
            selected={c['throat_id'] for c in data['connections'] if c['groove_id']==0 and (c['kind']=='groove_axial' or (inclusive and c['kind']=='groove_channel_mouth'))}
            saved_geometry=[r for r in read(SOURCE/(name+'_connection_geometry.csv')) if int(r['throat_id']) in selected]
            lengths=np.array([float(r['length_i_m'])+float(r['length_j_m']) for r in saved_geometry])
            areas=np.array([float(r['area_vapor_m2']) for r in saved_geometry])
            np.testing.assert_allclose(areas,area,rtol=g.TOL.geometry_area_relative,atol=g.TOL.geometry_area_absolute_m2)
            np.testing.assert_allclose(lengths.sum(),length if inclusive else length-segment_length,rtol=g.TOL.geometry_area_relative)
            n=len(lengths)+1;coords=np.column_stack((np.r_[0,np.cumsum(lengths)],np.zeros((n,2))))
            pn=op.network.Network(coords=coords,conns=np.column_stack((np.arange(n-1),np.arange(1,n))))
            phase=op.phase.Phase(network=pn);phase['throat.audit_conductance']=Kref*areas/lengths
            fd=op.algorithms.FickianDiffusion(network=pn,phase=phase)
            fd.settings['quantity']=g.vapor_stage.QUANTITY;fd.settings['conductance']='throat.audit_conductance'
            fd.set_value_BC(pores=[0,n-1],values=[1.,0.]);fd.run()
            actual=abs(float(fd.rate(pores=[0])[0]));expected=Kref*area/lengths.sum()
            np.testing.assert_allclose(actual,expected,rtol=g.TOL.regression_relative,atol=g.TOL.regression_absolute)
            np.savez_compressed(OUTPUT/(f'benchmark_{angle}_'+('terminal_inclusive' if inclusive else 'axial_only')+'.npz'),coords=coords,conns=pn.conns.copy(),lengths_m=lengths,normal_areas_m2=areas,conductance_mol_per_s=phase['throat.audit_conductance'].copy(),unit_potential=fd[g.vapor_stage.QUANTITY].copy())
            rows.append({'angle_deg':angle,'terminal_inclusive':inclusive,'segment_count':len(segments),'normal_area_m2':area,
                         'channel_face_area_m2':data['mouths'][0]['opening_area_m2'],'full_length_m':length,'tested_length_m':float(lengths.sum()),
                         'D_ref_m2_per_s':Dref,'K_ref_mol_per_m_s':Kref,'c_ref_mol_per_m3':Kref/Dref,
                         'analytical_conductance_mol_per_s':expected,'assembled_conductance_mol_per_s':actual,
                         'concentration_form_DA_over_L_m3_per_s':Dref*area/lengths.sum(),'resistance_s_per_mol':1/actual})
    for row in rows:
        ref=next(r for r in rows if r['angle_deg']==90 and r['terminal_inclusive']==row['terminal_inclusive'])
        row['assembled_ratio']=row['assembled_conductance_mol_per_s']/ref['assembled_conductance_mol_per_s']
        row['analytical_ratio']=row['analytical_conductance_mol_per_s']/ref['analytical_conductance_mol_per_s']
        if row['terminal_inclusive']:np.testing.assert_allclose(row['assembled_ratio'],{90:1,60:.75,45:.5}[row['angle_deg']],rtol=g.TOL.regression_relative)
    return rows


def indicators(result,flat,group,multiplier,reused=False):
    a=result['arrays'];s=result['summary'];b=flat['summary'];mask=a['pore_under_rib'];weights=a['pore_volume_m3'][mask]
    return {'group':group,'multiplier':multiplier,'reused_reference':reused,'matched_flat':group+'_flat_g'+str(multiplier).replace('.','p') if group=='R1_GDL' and not reused else 'F0_Flat',
            'under_rib_mean_RH':s['under_rib_RH_volume_mean'],'delta_RH_pp':100*(s['under_rib_RH_volume_mean']-b['under_rib_RH_volume_mean']),
            'groove_discharge_percent':100*s['groove_removal_fraction'],'supersaturated_volume_fraction':s['under_rib_supersaturated_volume_fraction'],
            'delta_supersaturated_volume_pp':100*(s['under_rib_supersaturated_volume_fraction']-b['under_rib_supersaturated_volume_fraction']),
            'continuous_exceedance':float(np.average(np.maximum(a['relative_humidity'][mask]-1,0),weights=weights)),
            'conventional_discharge_mol_per_s':s['conventional_outlet_mol_per_s'],'generation_mol_per_s':s['generation_mol_per_s'],
            'mass_residual_mol_per_s':s['mass_residual_mol_per_s'],'mass_tolerance_mol_per_s':s['mass_tolerance_mol_per_s'],
            'local_residual_max_mol_per_s':s['vapor_local_residual_max_mol_per_s'],
            'matched_flat_mean_RH':b['under_rib_RH_volume_mean']}


def intervention(setup,bundle,saved,group,multiplier,name):
    case=g.prepared_case(setup,bundle=bundle)
    g.refresh_transport_properties(case,saved['fourier_temperature_K'])
    # Restore the complete solved thermal owner, including linear-source coefficients.
    for key,value in saved.items():
        if key.startswith('frozen_thermal_owner__'):
            owner,prop=key[len('frozen_thermal_owner__'):].split('__',1)
            target={'phase':case['thermal'],'algorithm':case['thermal_algorithm'],'reservoir':case['reservoir_conductances']}[owner]
            target[prop]=value.copy()
    thermal=g._array_hashes(g.thermal_owner_fields(case))
    fd=case['vapor_algorithm'];air=case['air'];groups=classify(case['network'])
    original=air[g.VAPOR].copy()
    np.testing.assert_allclose(original,saved['vapor_conductance_mol_per_s'],rtol=g.TOL.regression_relative,atol=g.TOL.regression_absolute)
    intended=original.copy();intended[groups[group]]*=multiplier;air[g.VAPOR]=intended
    bc={k:fd[k].copy() for k in ('pore.bc.value','pore.bc.rate')}
    fd.run();result=g.summarize_vapor(case,name)
    np.testing.assert_array_equal(air[g.VAPOR],intended)
    for k,v in bc.items():np.testing.assert_array_equal(fd[k],v)
    assert thermal==g._array_hashes(g.thermal_owner_fields(case))
    np.testing.assert_array_equal(case['temperature_input_k'],saved['fourier_temperature_K'])
    if not all(result['checks'].values()):raise AssertionError(result['checks'])
    arrays={**result['arrays'],**{k:v for k,v in saved.items() if k.startswith('frozen_thermal') or k.startswith('fourier_')}}
    np.savez_compressed(OUTPUT/(name+'.npz'),**arrays,metadata_json=np.array(json.dumps(g.vapor_stage._jsonable({'summary':result['summary'],'checks':result['checks'],'group':group,'multiplier':multiplier,'thermal_owner_unchanged':True,'BCs_unchanged':True}))))
    result['arrays']=arrays
    return result


@angle_study_transport_context()
def run():
    if OUTPUT.exists():raise FileExistsError(f'Refusing overwrite: {OUTPUT}')
    OUTPUT.mkdir(parents=True)
    protected={str(p):sha256(p) for p in SOURCE.parent.rglob('*') if p.is_file() and OUTPUT not in p.parents}
    checks={};counts={};rows=[];mouth_rows=[]
    try:
        cfg=json.loads(CONFIGURATION.read_text());flat=build_flat(cfg);grooved=augment(flat,90,cfg)
        pair={'flat':flat,'grooved':grooved};setup=g.build_transport_pair(g.assumed_test_parameters(),pair=pair)
        baseline={};saved={}
        with g.dry_only(counts):
            for name,bundle in (('F0_Flat',flat),('F1_90deg',grooved)):
                result=g.solve_coupled_case(setup,name,bundle=bundle);a,meta=load(name);saved[name]=a
                comparison=g._compare_fields(result['arrays'],a,[(k,k) for k in ('fourier_temperature_K','h2o_mole_fraction','relative_humidity','pore_vapor_reservoir_outward_mol_per_s','vapor_conductance_mol_per_s')])
                checks[name+'_baseline_replay']=comparison
                if comparison['status']!='PASS':raise AssertionError('Baseline mismatch; stopped before sensitivity')
                baseline[name]={'arrays':a,'summary':meta['summary']}
                np.savez_compressed(OUTPUT/(name+'_reference.npz'),**a,metadata_json=np.array(json.dumps(meta)))
        g._json(OUTPUT/'baseline_replay.json',checks)
        groups=classify(grooved['network']);a=saved['F1_90deg'];geometry,_,_=transport_geometry(grooved,{'gas_open_fraction':.5,'thermal_interface_area_fraction':1.})
        export=[];interfaces=[]
        for group,mask in groups.items():
            for t in np.flatnonzero(mask):
                if group=='R1_GDL':
                    length=float(grooved['network']['throat.length'][t]);area=float(np.pi*grooved['network']['throat.diameter'][t]**2/4);effective=np.nan;overlap=np.nan
                else:
                    length=geometry['length_i_m'][t]+geometry['length_j_m'][t];area=geometry['overlap_area_m2'][t] if group=='R2_INTERFACE' else geometry['area_vapor_m2'][t];effective=geometry['area_vapor_m2'][t];overlap=geometry['overlap_area_m2'][t]
                i,j=a['conns'][t]
                export.append({'group':group,'throat_id':int(t),'pore_i':int(i),'pore_j':int(j),'length_m':length,'physical_area_m2':area,'effective_area_m2':effective,'overlap_area_m2':overlap,'vapor_conductance_mol_per_s':a['vapor_conductance_mol_per_s'][t],'signed_flux_0_to_1_mol_per_s':a['signed_throat_vapor_0_to_1_mol_per_s'][t],'i_Dirichlet':bool(np.isfinite(a['pore_vapor_value_BC_XB'][i])),'j_Dirichlet':bool(np.isfinite(a['pore_vapor_value_BC_XB'][j])),'area_definition':'geometric throat area; paper-model GDL conductance retained' if group=='R1_GDL' else 'overlap' if group=='R2_INTERFACE' else 'normal axial cross-section','channel_face_area_m2':grooved['microgrooves']['mouths'][0]['opening_area_m2'] if group=='R4_MOUTH' else np.nan})
        for row in grooved['microgrooves']['mapping']['connections']:
            t=row['throat_id'];ratio=geometry['area_vapor_m2'][t]/row['overlap_area_m2'];np.testing.assert_allclose(ratio,.5,rtol=g.TOL.geometry_area_relative)
            interfaces.append({**row,'gas_area_m2':geometry['area_vapor_m2'][t],'f_open':ratio})
        g._csv(OUTPUT/'conductance_groups.csv',export);g._csv(OUTPUT/'interface_area_audit.csv',interfaces)
        statistics=[]
        for group in GROUPS:
            values=np.array([row['vapor_conductance_mol_per_s'] for row in export if row['group']==group])
            statistics.append({'group':group,'count':len(values),'min_mol_per_s':values.min(),'median_mol_per_s':np.median(values),'mean_mol_per_s':values.mean(),'std_mol_per_s':values.std(),'q05_mol_per_s':np.quantile(values,.05),'q95_mol_per_s':np.quantile(values,.95),'max_mol_per_s':values.max()})
        g._csv(OUTPUT/'conductance_group_statistics.csv',statistics)
        bench=benchmark();g._csv(OUTPUT/'isolated_groove_benchmark.csv',bench)
        checks['isolated_benchmark']='PASS'
        checks['classification_counts']={k:int(v.sum()) for k,v in groups.items()}
        # Benchmark uses its own native chain solves; sensitivity guard starts fresh.
        sensitivity_counts={}
        with g.dry_only(sensitivity_counts):
            for group in GROUPS:
                for multiplier in MULTIPLIERS:
                    name=group+'_g'+str(multiplier).replace('.','p')
                    if multiplier==1:
                        result=baseline['F1_90deg'];matched=baseline['F0_Flat']
                    else:
                        matched=intervention(setup,flat,saved['F0_Flat'],'R1_GDL',multiplier,group+'_flat_g'+str(multiplier).replace('.','p')) if group=='R1_GDL' else baseline['F0_Flat']
                        result=intervention(setup,grooved,saved['F1_90deg'],group,multiplier,name)
                    rows.append(indicators(result,matched,group,multiplier,multiplier==1))
                    ma=result['arrays'];mask=ma['pore_channel_mouth']
                    mouth_rows.extend({'group':group,'multiplier':multiplier,'pore_id':int(i),'outward_mol_per_s':float(ma['pore_vapor_reservoir_outward_mol_per_s'][i])} for i in np.flatnonzero(mask))
        g._csv(OUTPUT/'sensitivity_cases.csv',rows);g._csv(OUTPUT/'individual_mouth_fluxes.csv',mouth_rows)
        ranking=[]
        for group in GROUPS:
            by={r['multiplier']:r for r in rows if r['group']==group}
            for metric,unit in (('under_rib_mean_RH','RH [-]'),('delta_RH_pp','pp'),('groove_discharge_percent','percentage points of generated vapor'),('supersaturated_volume_fraction','fraction [-]'),('continuous_exceedance','RH exceedance [-]')):
                ranking.append({'group':group,'metric':metric,'sensitivity_per_ln_multiplier':(by[2][metric]-by[.5][metric])/np.log(4),'units':unit,'change_1_to_2':by[2][metric]-by[1][metric],'change_2_to_10':by[10][metric]-by[2][metric],'slope_1_to_2':(by[2][metric]-by[1][metric])/np.log(2),'slope_2_to_10':(by[10][metric]-by[2][metric])/np.log(5)})
        for metric in {r['metric'] for r in ranking}:
            selected=sorted((r for r in ranking if r['metric']==metric),key=lambda r:abs(r['sensitivity_per_ln_multiplier']),reverse=True)
            for i,r in enumerate(selected,1):r['response_magnitude_rank']=i
        g._csv(OUTPUT/'sensitivity_ranking.csv',ranking)
        from ..plotting.bpp_microgroove_resistance_audit_840um import plot
        plot(OUTPUT)
        write_report(rows,ranking)
        checks.update(status='PASS',sensitivity_solver_counts=sensitivity_counts,baseline_solver_counts=counts,upstream_integrity_warning='A840 legacy D32 frozen G2c source hash fails; no frozen hashes/tests changed. Audit numerical checks do not resolve upstream integrity review.')
    except Exception as exc:
        checks.update(status='FAIL',error=str(exc));raise
    finally:
        unchanged=all(sha256(p)==h for p,h in protected.items())
        checks['protected_outputs_unchanged']=unchanged
        g._json(OUTPUT/'verification.json',checks);g._json(OUTPUT/'provenance.json',{'protected_sha256':protected,'protected_outputs_unchanged':unchanged,'source':str(SOURCE),'fixed_f_open':.5})
        if not unchanged:raise RuntimeError('Protected output modified')


def write_report(rows,ranking):
    """Generate a data-dependent run summary; detailed test logs are separate."""
    winners={metric:min((r for r in ranking if r['metric']==metric),key=lambda r:r['response_magnitude_rank'])['group'] for metric in ('under_rib_mean_RH','groove_discharge_percent')}
    selected=next(r for r in rows if r['group']=='R3_GROOVE_AXIAL' and r['multiplier']==10)
    baseline=next(r for r in rows if r['multiplier']==1)
    lines=['# A840-R resistance audit', '',
           'Scope: stationary dry-vapor diagnostic only. No production equations, geometries, f_open or historical integrity baselines changed.', '',
           '## Verification and seven audit questions', '',
           '1. All vapor throats are partitioned by original labels and endpoint domains; see conductance_groups.csv. Sources and conventional channel Dirichlet values are node conditions, not resistance groups. GDL throats attached to those nodes remain in R1.',
           '2. Native isolated-chain solves use saved lengths and normal areas. Full terminal-inclusive ratios reproduce 1, 0.75 and 0.5. Axial-only paths omit the two terminal half-segments. K_ref=c_ref D_ref is used with the existing dimensionless potential; both K_ref A/L and concentration-form D_ref A/L are exported.',
           f'3. Largest absolute local mean-RH response: {winners["under_rib_mean_RH"]}.',
           f'4. Largest absolute local groove-discharge response: {winners["groove_discharge_percent"]}. Signed responses are in the ranking table; larger groove discharge is not synonymous with lower RH.',
           f'5. R3 at 10 times conductance changes mean RH from {baseline["under_rib_mean_RH"]:.10f} to {selected["under_rib_mean_RH"]:.10f}; discharge changes from {baseline["groove_discharge_percent"]:.8f}% to {selected["groove_discharge_percent"]:.8f}%. No significance threshold is imposed.',
           '6. Compare group sensitivities, including matched-flat R1 responses. Distributed sources, interface access and parallel channel routes prevent attribution to one series chain; this is not a four-way percentage decomposition. Angle changes also affect overlap maps and thermal states, which this fixed-temperature intervention does not separate.',
           '7. Interface accessibility, GDL conductances, wall/mouth closures, realization sensitivity, discretization and wet-model extensions remain uncertain. The upstream D32 G2c frozen-source hash failure remains unresolved; no historical test or hash was repaired.', '',
           '## Actual local sensitivities', '', '| Group | Metric | S per ln multiplier | Units | Rank |', '|---|---|---:|---|---:|']
    lines.extend(f'| {r["group"]} | {r["metric"]} | {r["sensitivity_per_ln_multiplier"]:.9g} | {r["units"]} | {r["response_magnitude_rank"]} |' for r in ranking)
    lines.extend(['', 'S=[M(2)-M(0.5)]/ln(4). Both 1-to-2 and 2-to-10 logarithmic slopes are exported for diminishing-return comparisons. Thresholded RH>1 volume fraction and continuous weighted max(RH-1,0) are not liquid saturation.', '',
                  f'Maximum absolute mass residual: {max(abs(r["mass_residual_mol_per_s"]) for r in rows):.9g} mol/s. Local residuals and thresholds are in sensitivity_cases.csv and NPZ fields. Baseline mass/energy verification precedes interventions; thermal owners, sources and BCs are frozen thereafter.', '',
                  '## Execution and files', '',
                  'New isolated modules: diagnostics/bpp_microgroove_resistance_audit_840um.py, plotting/bpp_microgroove_resistance_audit_840um.py and tests/test_bpp_microgroove_resistance_audit_840um.py. CSV files contain all figure sources. Reference/intervention/isolated-chain NPZs contain the numerical fields. verification.json records gates and solver counts; provenance.json records protected output hashes. Run focused tests separately and retain focused_test_log.txt.', '',
                  'Use python -m openpnm_project.diagnostics.bpp_microgroove_resistance_audit_840um run (refuses existing output), or plot (CSV-only, no solvers). No G3/G4/G5, liquid or convection work is included.'])
    (OUTPUT/'RESISTANCE_AUDIT_REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['run','plot']);args=p.parse_args()
    if args.action=='run':run()
    else:
        from ..plotting.bpp_microgroove_resistance_audit_840um import plot
        plot(OUTPUT)
