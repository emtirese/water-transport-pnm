"""W40 poster adapter reusing the saved-field poster functions without solvers."""
import csv
import json
from pathlib import Path
import runpy
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=next(p for p in Path(__file__).resolve().parents if (p/'configs/main_simulation_config.json').is_file())
BASE=ROOT/'outputs/structured_main/manual_reference_case/micro_groove'
DEFAULT=BASE/'g2d_a840_w40_angle_comparison_pbc'
ALIASES=('F0_Flat','F1_90deg','F2_60deg','F3_45deg')
NAMES=('F0_Flat','F1_90deg_W40','F2_60deg_W40','F3_45deg_W40')


def read(path):
    with path.open(newline='',encoding='utf-8') as handle:return list(csv.DictReader(handle))


def build_package(output=None):
    output=Path(output or DEFAULT).resolve()
    provenance=json.loads((output/'provenance.json').read_text())
    if provenance['status']!='PASS' or provenance['study']!='equal_width_W40' or provenance['axial_bc_mode']!='periodic':
        raise ValueError('A passing constant-width periodic study is required')
    package=output/'poster';figdir=package/'figures';datadir=package/'data';codedir=package/'code'
    for directory in (figdir,datadir,codedir):directory.mkdir(parents=True,exist_ok=True)
    original_code=BASE/'g2d_a840_pbc_poster_figures/code'
    for src,dest in ((original_code/'build_poster_package.py',codedir/'base_poster.py'),
                     (original_code/'reanalysis_helpers.py',codedir/'reanalysis_helpers.py')):
        if not dest.exists():shutil.copy2(src,dest)
    if Path(__file__).resolve()!=(codedir/'build_w40_poster.py').resolve():
        shutil.copy2(__file__,codedir/'build_w40_poster.py')
    funcs=runpy.run_path(str(codedir/'base_poster.py'))
    env=funcs['main'].__globals__
    helper=runpy.run_path(str(codedir/'reanalysis_helpers.py'))
    entries=[];name_map=dict(zip(ALIASES,NAMES))
    def csv_out(name,rows):
        rows=[{k:name_map.get(v,v) if k in ('case','reference') else v for k,v in r.items()} for r in rows]
        helper['write_csv'](datadir/(name+'.csv'),rows)
    def save(fig,name,description,original='New W40 figure',bc='periodic'):
        name={'E8_Geometry_Interface_Connections':'E9_Geometry_Interface_Connections','E9_Combined_GDL_RH_Profiles':'E10_Combined_GDL_RH_Profiles'}.get(name,name)
        for ext in ('png','svg'):fig.savefig(figdir/(name+'.'+ext),dpi=300)
        plt.close(fig)
        entries.append({'figure':name,'source':str(output/'cases'),'boundary_condition':bc,'description':description,'reference_family':original})
        print('W40 poster:',name,flush=True)
    env.update(PACKAGE=package,FIG=figdir,DATA=datadir,csv_out=csv_out,save=save)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':13,'axes.labelsize':12,
                         'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.facecolor':'white'})
    arrays={};meta={}
    for alias,name in zip(ALIASES,NAMES):
        folder=output/'cases'/name
        with np.load(folder/'fields.npz',allow_pickle=False) as saved:arrays[alias]={k:saved[k].copy() for k in saved.files}
        meta[alias]=json.loads((folder/'metadata.json').read_text())
        if meta[alias]['axial_bc_mode']!='periodic':raise ValueError('Nonperiodic case in poster')
        a=arrays[alias]
        np.testing.assert_allclose(a['relative_humidity'],a['water_partial_pressure_pa']/a['water_saturation_pressure_pa'],rtol=1e-12)
        for key in ('coords','pore_volume_m3','pore_diameter_m'):
            np.testing.assert_array_equal(a[key][:5040],arrays[ALIASES[0]][key][:5040])
    profiles,interface,axial,mouths,budgets,peaks=helper['groove_analysis'](arrays,meta)
    for name,rows in (('groove_RH_profiles',profiles),('signed_interface_rates',interface),('signed_axial_rates',axial),
                       ('per_mouth_discharge',mouths),('per_groove_balance',budgets),('groove_RH_peaks',peaks)):
        csv_out(name,rows)
    funcs['geometry'](arrays,meta)
    rows=funcs['gdl_profiles'](arrays)
    funcs['profile_figure'](rows,('CL_side','BPP_side'),'B1_GDL_RH_Profiles','W40 equivalent of original layer profiles')
    funcs['profile_figure'](rows,('upper_half',),'B2_UpperHalf_RH','W40 upper-half profile')
    stats=funcs['local_maps'](arrays,meta,False,'C1_Local_RH_BPP')+funcs['local_maps'](arrays,meta,True,'C2_Local_RH_UpperHalf')
    colors=env['COLORS'];labels=env['LABELS'];grooves=env['grooves']
    scale=[];reference=grooves(meta['F1_90deg'])[0]
    r90=reference['length_m']/(reference['width_m']*reference['depth_m'])
    for alias in ALIASES[1:]:
        gr=grooves(meta[alias])[0]
        scale.append({'case':alias,'length_um':gr['length_m']*1e6,'width_um':gr['width_m']*1e6,
                      'isolated_axial_R_over_R90':gr['length_m']/(gr['width_m']*gr['depth_m'])/r90})
    csv_out('D1_ideal_isolated_axial_resistance',scale)
    fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained',sharex=True,sharey=True)
    for gid,ax in enumerate(axes,1):
        for alias in ALIASES[1:]:
            selected=[r for r in profiles if r['case']==alias and r['groove']==gid]
            peak=next(r for r in peaks if r['case']==alias and r['groove']==gid)
            ax.plot([r['s_over_L'] for r in selected],[r['groove_gas_RH_percent'] for r in selected],color=colors[alias],lw=2,
                    label=labels[alias]+f" | peak {peak['max_groove_gas_RH_percent']:.2f}%")
            ax.plot(peak['s_over_L_at_max'],peak['max_groove_gas_RH_percent'],'o',color=colors[alias],ms=5)
        ax.set(xlim=(0,1),title=f'Groove {gid}',xlabel='Normalized position along groove, s/L [-]',ylabel='Relative humidity, RH [%]')
        ax.legend(loc='lower center',fontsize=10)
    fig.suptitle('W40 | Relative humidity inside the microgrooves (gas phase)',fontsize=16)
    fig.supxlabel('s/L = 0: mouth at y=360 $\\mu$m; s/L = 1: mouth at y=840 $\\mu$m.\nIdeal isolated axial R/R90 = '+ ' : '.join(f"{r['isolated_axial_R_over_R90']:.3f}" for r in scale)+' (same D; not full GDL-groove resistance).',fontsize=10)
    save(fig,'D1_Groove_RH','Gas-phase groove segment RH only; peaks and geometry-derived constant-width isolated resistance scaling.')
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),layout='constrained',sharex=True,sharey=True)
    exported=[]
    for gid,ax in enumerate(axes,1):
        for alias in ALIASES[1:]:
            selected=sorted([r for r in axial if r['case']==alias and r['groove']==gid and r['connection_type']=='internal_axial'],key=lambda r:r['s_over_L'])
            for row in selected:
                t=row['throat_id'];i,j=arrays[alias]['conns'][t]
                raw=arrays[alias]['signed_throat_vapor_0_to_1_mol_per_s'][t]
                oriented=raw*np.sign(arrays[alias]['coords'][j,1]-arrays[alias]['coords'][i,1])
                np.testing.assert_allclose(oriented,row['signed_toward_y840_mol_per_s'],atol=1e-25,rtol=1e-12)
                exported.append({**row,'raw_saved_0_to_1_mol_per_s':raw,'signed_increasing_s_nmol_per_s':oriented*1e9})
            ax.plot([r['s_over_L'] for r in selected],[r['signed_toward_y840_mol_per_s']*1e9 for r in selected],'.-',color=colors[alias],lw=2,label=labels[alias])
        ax.axhline(0,color='.4',lw=.9)
        ax.set(xlim=(0,1),title=f'Groove {gid}',xlabel='Normalized position along groove, s/L [-]',ylabel=r'Signed axial H$_2$O vapor diffusion rate [nmol/s]')
        ax.legend(fontsize=10)
    fig.suptitle('W40 | Signed molecular vapor diffusion toward the channel mouths',fontsize=16)
    fig.supxlabel(r'Negative: toward y=360 $\mu$m; positive: toward y=840 $\mu$m. Internal groove throats only; not gas convection.',fontsize=10)
    csv_out('D2_signed_axial_vapor_rate',exported)
    save(fig,'D2_Groove_Axial_Vapor_Rate','Signed internal axial molar rates; no absolute-value transformation.')
    discharge=[]
    for alias in ALIASES:
        a=arrays[alias];source=float(a['pore_water_generation_mol_per_s'].sum())
        rate=float(a['pore_vapor_reservoir_outward_mol_per_s'][a['pore_channel_mouth']].sum())
        if source<=0:raise ValueError('D3 requires positive prescribed water generation')
        fraction=100*rate/source
        np.testing.assert_allclose(fraction,100*meta[alias]['summary']['groove_removal_fraction'],rtol=1e-12,atol=1e-12)
        discharge.append({'case':alias,'CL_generation_mol_per_s':source,'net_groove_mouth_outward_mol_per_s':rate,'groove_discharge_percent':fraction})
    csv_out('D3_groove_discharge_fraction',discharge)
    fig,ax=plt.subplots(figsize=(8,5.5),layout='constrained')
    bars=ax.bar(np.arange(4),[r['groove_discharge_percent'] for r in discharge],color=[colors[n] for n in ALIASES])
    ax.bar_label(bars,labels=[f"{r['groove_discharge_percent']:.3f}%" for r in discharge],padding=5)
    ax.set_xticks(np.arange(4),[labels[n] for n in ALIASES])
    ax.set(ylabel='Net groove-mouth vapor discharge\n[% of prescribed CL vapor]',title='W40 | Net groove-mouth vapor discharge',ylim=(0,max(r['groove_discharge_percent'] for r in discharge)*1.20))
    save(fig,'D3_Groove_Vapor_Discharge_Percent','100 x net outward mouth rate / prescribed CL molar generation; flat has no groove mouths.')
    funcs['through_plane'](arrays);funcs['absolute_fields'](arrays,meta)
    # Optional cross-study comparison is explicit; it is never a no-flux surrogate.
    comparison=[]
    reference_dir=Path(provenance['reference_dataset'])
    for alias in ALIASES:
        ref=json.loads((reference_dir/('case_'+alias)/'metadata.json').read_text())['summary']
        current=meta[alias]['summary']
        for study,s in (('equal_width_40um',current),('equal_projected_coverage',ref)):
            comparison.append({'case':alias,'study':study,'mean_under_rib_RH_percent':100*s['under_rib_RH_volume_mean'],
                               'groove_discharge_percent':100*s['groove_removal_fraction']})
    csv_out('E8_equal_width_vs_equal_coverage',comparison)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for offset,study,color in ((-.18,'equal_width_40um','#275675'),(.18,'equal_projected_coverage','#bd9566')):
        selected=[r for r in comparison if r['study']==study]
        for ax,key in zip(axes,('mean_under_rib_RH_percent','groove_discharge_percent')):
            ax.bar(np.arange(4)+offset,[r[key] for r in selected],width=.36,color=color,label=study.replace('_',' '))
    for ax in axes:ax.set_xticks(np.arange(4),[labels[n] for n in ALIASES]);ax.legend(fontsize=9)
    axes[0].set(ylabel='Mean under-rib RH [%]');axes[1].set(ylabel='Groove discharge of CL vapor [%]')
    fig.suptitle('Two distinct PBC studies | equal normal width versus equal projected coverage',fontsize=15)
    save(fig,'E8_EqualWidth_vs_EqualCoverage','Explicit cross-study PBC comparison; width/coverage differ. No no-flux data used.')
    funcs['geometry'](arrays,meta,connections=True)
    funcs['profile_figure'](rows,('CL_side','BPP_side','upper_half'),'E9_Combined_GDL_RH_Profiles','W40 complete original three-column profile family')
    table=read(output/'diagnostics/case_metrics.csv');geometry=read(output/'diagnostics/geometry_metrics.csv')
    report(output,provenance,entries,table,geometry,stats,peaks,discharge,comparison)
    assert len(list(figdir.glob('*.png')))==len(entries)==len(list(figdir.glob('*.svg')))
    (datadir/'plotting_checks.json').write_text(json.dumps({'status':'PASS','figure_count':len(entries),'solver_runs_during_plotting':0,
        'source_study':'equal_width_W40','primary_BC':'periodic','E7_status':'SKIPPED: matching W40 no_flux 90/60 cases unavailable',
        'per_groove_balances':budgets,'case_aliases':name_map},indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x),encoding='utf-8')
    return package


def report(output,provenance,entries,table,geometry,stats,peaks,discharge,comparison):
    package=output/'poster'
    manifest=['# W40 figure manifest','','All figures are PNG at 300 dpi and SVG, generated from this study cases/. A1-D3 is the main storyline; E-series is supplementary. No equal-coverage numerical data are used for primary figures. E8 alone explicitly compares both PBC studies.','',
        '| Figure | Source / meaning |','|---|---|']
    manifest += [f"| {r['figure']} | {r['description']} |" for r in entries]
    manifest += ['', '## Explicit omission', '', 'E7_PBC_Robustness is skipped because matching W40 no-flux 90/60 results do not exist. Old equal-coverage no-flux cases are not substituted.', '',
        '## Original figure families', '',
        'Original Fig1_90/60/45 through-plane families map to E1/E3/E4. Original Fig4_90/60/45 absolute-field families map to E2/E5/E6. Original Fig5b geometry maps to A1; Fig5 with connections maps to E9. Original Fig2 A/B layer profiles map to B1; standalone Fig2C maps to B2; the full three-column Fig2 maps to E10. C1/C2 and D1/D2 are W40 versions of local analysis figures; D3 is new.', '',
        '## Data and conventions', '',
        'B1/B2 subtract matched flat; C1/C2 subtract W40 90 degrees. All original-GDL averages use saved pore volumes, excluding groove and mouth nodes. Upper-half z centers are 180/220/260/300 um. C2 preserves x and y. D1 uses gas-filled groove segments only. D2 is signed toward increasing physical s (y=360 to 840 um) and includes internal axial throats only. Raw endpoint-signed and reoriented rates, interface rates, each mouth rate, geometry and plot values are exported to data/. Original fields and the previous poster package are not modified.', '',
        'Plotting aliases F1_90deg/F2_60deg/F3_45deg mean W40 cases in this package; exported CSV case IDs include _W40. Every primary dataset uses corrected x-PBC (240 additional GDL seams); no no_flux fallback is performed.', '',
        'Reproduce plotting without solving: `python poster/code/build_w40_poster.py <study_directory>`. The copied base_poster.py and reanalysis_helpers.py supply shared saved-field mapping/plotting logic. The W40 adapter supplies signed D2, new D3, true W40 scaling and this study-specific manifest.']
    (package/'FIGURE_MANIFEST.md').write_text('\n'.join(manifest)+'\n',encoding='utf-8')
    (package/'POSTER_FIGURE_SELECTION.md').write_text('''# W40 poster selection

A1 establishes constant 40 um normal width and angle-dependent coverage. B1/B2 show GDL vapor benefit versus matched flat. C1/C2 reveal local redistribution relative to W40 90 degrees. D1 shows groove gas RH; D2 shows signed molecular axial diffusion; D3 measures net removal of prescribed CL vapor through all four groove mouths.

For limited space, prioritize A1, B1, C1, D1 and D3; use D2 to explain the two outward diffusion directions. B2/C2 document upper-half persistence. E1-E6 are supporting regional/field views; E8 explicitly contrasts equal-width and equal-coverage studies, E9 shows interface connectivity, and E10 can replace B1+B2 in a wide format. E7 is unavailable and not fabricated.

No figure predicts liquid saturation, condensation, hydraulic drainage or gas convection.
''',encoding='utf-8')
    lines=['# Constant-width W40 scientific summary','','Normal width is 40 um and depth 80 um at all angles. Unlike the earlier equal-coverage study, coverage, cavity volume, and channel-face mouth opening vary intentionally with angle. Axial transport uses the normal cross-section; an oblique mouth face is not substituted as axial area.','',
        '| Case | Mean under-rib RH [%] | RH benefit vs flat [pp] | Groove discharge / CL source [%] |','|---|---:|---:|---:|']
    for row in table:lines.append(f"| {row['case']} | {float(row['mean_under_rib_RH_percent']):.6f} | {float(row['groove_benefit_pp']):.6f} | {float(row['groove_exit_percent']):.6f} |")
    lines += ['', '## Geometry actually simulated', '', '| Case | Width [um] | Length [um] | Coverage [%] | Per-groove volume [m3] | Mouth face area [m2] |','|---|---:|---:|---:|---:|---:|']
    for row in geometry[::2]:lines.append(f"| {row['case']} | {float(row['normal_width_um']):.3f} | {float(row['length_um']):.3f} | {float(row['total_projected_rib_coverage_percent']):.4f} | {float(row['cavity_volume_m3']):.6e} | {float(row['channel_mouth_opening_area_m2']):.6e} |")
    lines += ['', '## Groove RH versus net vapor removal', '']
    for alias in ALIASES[1:]:
        peak=max(r['max_groove_gas_RH_percent'] for r in peaks if r['case']==alias)
        percent=next(r['groove_discharge_percent'] for r in discharge if r['case']==alias)
        lines.append(f"- {alias.replace('deg','deg_W40')}: peak groove-gas RH={peak:.4f}%; net mouth discharge={percent:.4f}% of prescribed CL vapor.")
    peak_order=sorted(ALIASES[1:],key=lambda n:max(r['max_groove_gas_RH_percent'] for r in peaks if r['case']==n))
    flow_order=sorted(ALIASES[1:],key=lambda n:next(r['groove_discharge_percent'] for r in discharge if r['case']==n))
    lines += ['', 'Increasing peak groove RH order: '+', '.join(peak_order)+'. Increasing total groove discharge order: '+', '.join(flow_order)+'.', '',
        'Higher interior RH must not by itself be interpreted as greater removal. At constant cross-section and common D, isolated axial resistance scales with length: R/R90 = 1.000, 1.155, 1.414. The actual coupled transport also includes distributed interface exchange, changed coverage/mouth openings, local temperature and GDL resistance. Therefore angle effects here cannot be isolated from the intentional coverage/volume changes, nor interpreted as a universally superior orientation.', '',
        'RH above 100% is dry-vapor supersaturation, not liquid saturation. This is stationary, diffusion-only gas transport after Fourier heat conduction. No condensation, liquid drainage, pressure-driven gas convection or oxygen transport is calculated. Results concern one shared GDL realization and one prescribed operating point.']
    (package/'POSTER_SCIENTIFIC_SUMMARY.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    study=['# Independent G2d-A840-W40 study','','## Execution and verification','']
    study += [f"- {r['case']}: {r['execution']}; reference={r['source_case']}." for r in provenance['cases']]
    study += ['', 'Reuse was accepted only after matching fresh geometry, all prepared BC arrays, fixed thermal conductances, wall reservoir coefficients, source settings, and temperature-refreshed vapor conductances. The saved temperature and vapor solution were evaluated against the prepared operators without solver runs; conservation and case checks passed. New cases used the existing one-way G2d Fourier -> temperature-dependent vapor -> RH path and corrected periodic clone adapter.', '',
        'Focused checks: 5040 original pores; identical original pore geometry, volumes and source arrays; 240 seams of 40 um effective spacing; no groove crosses x cuts; exact 40x80 um normal cross-section; polygon overlap and rectangular cavity volume budgets; actual oblique mouth area; positive/finite transport and existing complete heat/vapor/local and groove budgets. See diagnostics/conservation.csv and execution_and_checks.json. No unrelated legacy tests or source-integrity checks were run.', '',
        'Solver counts: '+json.dumps(provenance['solver_counts'])+'.', '',
        f'Poster inventory: {len(entries)} PNG/SVG pairs. E7 skipped for missing matching W40 no-flux cases; E8 is an explicitly labeled equal-width/equal-coverage PBC comparison. Detailed geometry and every figure value are in diagnostics/ and poster/data/.', '',
        '## Commands','', '`python run_g2d_a840_w40.py --mode run_and_plot --axial-bc-mode periodic`', '',
        '`python run_g2d_a840_w40.py --mode plot_only --axial-bc-mode periodic`', '',
        'Notebook: structured_g2d_a840_w40_workflow.ipynb. AXIAL_BC_MODE="periodic"; EXECUTION_MODE="run_and_plot" or "plot_only". Re-running a completed study checks its saved numerical fields and reuses them instead of re-solving. Existing reference data and configs are never overwritten.', '',
        '## Scientific conclusions','', *lines[2:]]
    log=output/'diagnostics/focused_W40_test_log.txt'
    if log.exists():
        content=log.read_text(encoding='utf-8-sig')
        passed='Ran 7 tests' in content and content.rstrip().endswith('OK')
        study += ['', '## Focused software checks', '',
                  'Command: `python -m unittest discover -s tests -p test_bpp_microgroove_w40.py -v`.', '',
                  'Result: '+('7/7 PASS' if passed else 'See focused_W40_test_log.txt; full PASS not established')+'.', '',
                  'The notebook JSON/schema and Python cells were validated. A live Jupyter-kernel execution was not performed. Shared runner functions and both terminal execution modes are used by the notebook; no core model logic is duplicated there.']
    (output/'STUDY_REPORT.md').write_text('\n'.join(study)+'\n',encoding='utf-8')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study_directory',nargs='?',type=Path,default=DEFAULT)
    print(build_package(parser.parse_args().study_directory))
