"""Opt-in paired stochastic microstructure study of the unchanged G2d solver."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from . import bpp_microgroove_g2d as g
from ..geometry.bpp_microgrooves import CONFIG, build_paired_microgroove_geometry
from ..plotting import bpp_microgroove_g2d_spatial_rh as spatial

OUTPUT = g.OUTPUT.parent / 'g2d_realization_robustness'


def config_inputs():
    groove = json.loads(CONFIG.read_text(encoding='utf-8'))
    main_path = (CONFIG.parent / groove['gdl_config']).resolve()
    return groove, json.loads(main_path.read_text(encoding='utf-8'))


def build_pair(seed):
    groove, main = config_inputs()
    main['network']['rng_seed'] = seed
    with tempfile.TemporaryDirectory(prefix='g2dr_') as temp:
        folder = Path(temp)
        path = folder / 'main.json'
        path.write_text(json.dumps(main), encoding='utf-8')
        groove['gdl_config'] = str(path)
        path = folder / 'groove.json'
        path.write_text(json.dumps(groove), encoding='utf-8')
        return build_paired_microgroove_geometry(path)


def statistics(values):
    return {'mean_m': float(np.mean(values)), 'median_m': float(np.median(values)),
            'std_m': float(np.std(values)), **{f'q{q}_m': float(np.percentile(values, q)) for q in (5, 25, 75, 95)}}


def preflight():
    g.prerequisites()
    _, main = config_inputs()
    seed = int(main['network'].get('rng_seed', 42))
    pair = build_pair(seed)
    with np.load(g.OUTPUT / 'C0_Flat_coupled_dry_solution.npz') as saved:
        pn = pair['flat']['network']
        comparisons = {k: bool(np.array_equal(pn[p], saved[k])) for p, k in
                       (('pore.coords', 'coords'), ('throat.conns', 'conns'),
                        ('pore.diameter', 'pore_diameter_m'), ('pore.volume', 'pore_volume_m3'))}
    repeat = build_pair(seed)
    comparisons['seed_reproducible'] = bool(np.array_equal(pn['pore.diameter'], repeat['flat']['network']['pore.diameter']))
    report = {'reference_seed': seed, 'reference_geometry_checks': comparisons,
              'network_settings': main['network'], 'study_type': 'microstructural realization; fixed cubic topology',
              'sampling_note': 'Initial configured sampling is subsequently overwritten by spheres_and_cylinders regeneration: pore.seed=random([0.2,0.7],seed); pore.diameter=pore.max_size*pore.seed; throat.diameter=0.5*throat.max_size. Volumes, areas and size factors follow these final sizes. Existing behavior preserved.',
              'model_ambiguity_warning': 'Configured Weibull/lognormal and directional throat settings are not the final diameter definitions after regeneration; no production behavior changed.'}
    if not all(comparisons.values()):
        raise RuntimeError(f'Reference preflight failed: {report}')
    return report


def run():
    if OUTPUT.exists():
        raise FileExistsError(f'Refusing to overwrite study: {OUTPUT}')
    report = preflight()
    seeds = [report['reference_seed'], 101, 202]
    if len(set(seeds)) != 3:
        raise ValueError('Study requires three distinct seeds')
    OUTPUT.mkdir(parents=True)
    paths = set(g.OUTPUT.parent.rglob('*'))
    for folder in (g.ROOT/'openpnm_project', g.ROOT/'configs', g.OUTPUT.parents[1]/'physics'):
        paths.update(folder.rglob('*'))
    paths.update(g.ROOT.glob('*.ipynb'))
    paths.update(g.OUTPUT.parents[1].glob('*'))
    protected = {str(p): spatial.sha256(p) for p in paths if p.is_file() and OUTPUT not in p.parents and '__pycache__' not in p.parts}
    metrics, stats, profiles, replay, verification = [], [], [], {}, {}
    reference_network = None
    counts = {}
    try:
        with g.dry_only(counts):
            for index, seed in enumerate(seeds):
                rid = f'R{index}'
                pair = build_pair(seed)
                pn = pair['flat']['network']
                if not all(pair['gdl_array_equality'].values()):
                    raise AssertionError('Pair changed GDL arrays')
                current = {k: pn[k].copy() for k in ('pore.coords', 'throat.conns', 'pore.diameter')}
                if reference_network is not None:
                    for key in ('pore.coords', 'throat.conns'):
                        np.testing.assert_array_equal(current[key], reference_network[key])
                    if np.array_equal(current['pore.diameter'], reference_network['pore.diameter']):
                        raise AssertionError('Realizations did not change pore sizes')
                else:
                    reference_network = current
                for key in ('pore.diameter', 'throat.diameter'):
                    stats.append({'realization': rid, 'seed': seed, 'property': key, **statistics(pn[key])})
                setup = g.build_transport_pair(g.assumed_test_parameters(), pair=pair)
                results = {}
                for name, bundle in (('C0_Flat', pair['flat']), ('C3_Open50', pair['grooved'])):
                    result = g.solve_coupled_case(setup, name, bundle=bundle)
                    verification[rid+'_'+name] = result['checks']
                    if not all(result['checks'].values()):
                        raise AssertionError(f'{rid}/{name} failed numerical checks')
                    if index == 0:
                        with np.load(g.OUTPUT / (name+'_coupled_dry_solution.npz')) as saved:
                            comparison = g._compare_fields(result['arrays'], saved, [(k,k) for k in ('fourier_temperature_K','h2o_mole_fraction','relative_humidity')])
                        replay[name] = comparison
                        g._json(OUTPUT/'baseline_replay_comparison.json', replay)
                        if comparison['status'] != 'PASS':
                            raise AssertionError('R0 field replay failed; study stopped')
                    meta = {'summary': result['summary'], 'checks': result['checks'], **result['metadata']}
                    np.savez_compressed(OUTPUT/(rid+'_'+name+'.npz'), **result['arrays'], metadata_json=np.array(json.dumps(g.vapor_stage._jsonable(meta))))
                    results[name] = result
                cases = {n: spatial.load_saved_case(OUTPUT/(rid+'_'+n+'.npz')) for n in results}
                weights = spatial.build_spatial_weights(spatial.load_saved_case(OUTPUT/(rid+'_C3_Open50.npz')), g.OUTPUT.parent/'gdl_top_control_areas.csv')
                _, lateral, regional = spatial.evaluate(cases, weights)
                row = regional[0]
                metrics.append({'realization':rid,'seed':seed,'M1_groove_removal_percent':100*results['C3_Open50']['summary']['groove_removal_fraction'],
                                'M2_delta_RH_pp':row['delta_RH_percentage_points'],'M3_delta_supersaturated_volume_pp':row['delta_supersaturated_volume_fraction_percentage_points']})
                profiles.extend({'realization':rid,'seed':seed,**r} for r in spatial.paired_lateral_differences(lateral))
        g._csv(OUTPUT/'paired_metrics_by_seed.csv',metrics)
        g._csv(OUTPUT/'GDL_realization_statistics.csv',stats)
        g._csv(OUTPUT/'delta_RH_y_by_seed.csv',profiles)
        ensemble = []
        for layer in ('CL_side','Top_GDL'):
            for y in sorted({r['y_um'] for r in profiles}):
                rows = [r for r in profiles if r['layer']==layer and r['y_um']==y]
                values = [r['delta_RH_pp'] for r in rows]
                ensemble.append({'layer':layer,'y_um':y,'z_um':rows[0]['z_um'],'mean_delta_RH_pp':float(np.mean(values)),'min_delta_RH_pp':min(values),'max_delta_RH_pp':max(values)})
        g._csv(OUTPUT/'delta_RH_y_ensemble_summary.csv',ensemble)
        from ..plotting.bpp_microgroove_g2d_realization_robustness import rebuild
        rebuild(OUTPUT)
        status = 'PASS'
    except Exception:
        g._json(OUTPUT/'verification.json',{'status':'FAIL','checks':verification,'solver_counts':counts})
        raise
    finally:
        unchanged = all(spatial.sha256(Path(p))==h for p,h in protected.items())
        g._json(OUTPUT/'provenance.json',{'preflight':report,'protected_sha256':protected,'protected_files_unchanged':unchanged})
        if not unchanged: raise RuntimeError('Protected output changed')
    g._json(OUTPUT/'verification.json',{'status':status,'checks':verification,'solver_counts':counts})
    (OUTPUT/'implementation_report.md').write_text('# G2d-R\n\nFixed cubic topology, stochastic pore-size realizations. Existing G2d solvers and G2d-S weighting reused. Three realizations are preliminary, not statistically converged uncertainty. Steady dry pre-condensation transport only; no liquid drainage.\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['preflight','run','plot'])
    args = parser.parse_args()
    if args.action == 'preflight': print(json.dumps(preflight(), indent=2))
    elif args.action == 'run': run()
    else:
        from ..plotting.bpp_microgroove_g2d_realization_robustness import rebuild
        rebuild(OUTPUT)
