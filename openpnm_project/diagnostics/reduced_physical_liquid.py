"""Step-9a explicit post-stationary diagnostic entry point and separate exports."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import openpnm as op

from ..constants import WATER_MOLAR_MASS_KG_PER_MOL
from ..steps.case_setup import _add_reduced_h2o_vapor_transport_properties
from ..steps.vapor_diffusion import _apply_reduced_stagnant_film_conductance_model
from ..steps.reduced_saturation_pressure import reduced_antoine_saturation_pressure
from ..steps.reduced_physical_liquid_state import build_physical_liquid_state, liquid_volume_rate
from ..steps.reduced_physical_vapor import solve_physical_vapor_diagnostic, _remove_diagnostic_object


def run_reduced_physical_liquid_diagnostic(result, *, enabled=False):
    """Explicit opt-in only. Does not alter the stationary result or its arrays.

    The current global reference has a uniform bottom source; retain that
    prescription and its exact generated total. No source relocation occurs.
    """
    if not isinstance(enabled, bool): raise ValueError('enabled must be a boolean')
    if not enabled: return None
    config = result['config']
    if config['liquid_model']['active_mode'] != 'reduced_aghighi_2017':
        raise ValueError('Step 9a diagnostic is reduced-only')
    transport = config['reduced_vapor_transport']
    if transport.get('formulation', 'stagnant_film_log_xb') != 'stagnant_film_log_xb':
        raise ValueError('Step 9a requires the reduced stagnant-film formulation')
    if transport.get('channel_boundary_mode', 'paper_dirichlet') != 'paper_dirichlet':
        raise ValueError('Step 9a currently requires the paper channel Dirichlet BC')
    case = result['case_bundle']; pn = case['network']; meta = case['meta']
    initial = np.asarray(result['reduced_nucleation_bundle']['pore.nucleation_site'], bool).copy()
    eligible = np.ones(pn.Np, bool)
    eligible[meta['top_channel']] = False; eligible[meta['bottom_face']] = False
    state = build_physical_liquid_state(pn, initial, eligible_mask=eligible)
    # Regenerate the shared property models at accepted corrected T on an
    # independent phase. Never regenerate/mutate the production final air.
    air = op.phase.Phase(network=pn)
    temperature = np.asarray(case['latest_fourier_temperature_field_k']).copy()
    pressure = np.asarray(case['air']['pore.pressure']).copy()
    air['pore.temperature'] = temperature; air['pore.pressure'] = pressure
    try:
        _add_reduced_h2o_vapor_transport_properties(air, pn)
        air.regenerate_models()
        _apply_reduced_stagnant_film_conductance_model(config, {**case, 'air': air})
        dry_g = np.asarray(air['throat.stagnant_film_diffusive_conductance']).copy()
    finally: _remove_diagnostic_object(pn, air)
    saturation = reduced_antoine_saturation_pressure(case).copy()
    if np.any(saturation >= pressure) or np.any(saturation <= 0):
        raise ValueError('Require 0 < Antoine p_sat(T) < prescribed P')
    xs = np.log1p(-saturation/pressure)
    bc = result['boundary_conditions']
    xc = float(bc['channel_water_vapor_partial_pressure_pa']/bc['total_pressure_pa'])
    total = float(result['vapor_bundle']['generated_water_rate_mol_per_s'])
    bottom = np.asarray(meta['bottom_face'], int)
    diagnostic = solve_physical_vapor_diagnostic(pn, state, dry_conductance=dry_g,
        saturation_log_xb=xs, channel_pores=meta['top_channel'], channel_log_xb=np.log1p(-xc),
        bottom_pores=bottom, bottom_rates=np.full(bottom.size, total/bottom.size))
    q = diagnostic['pore.liquid_phase_change_rate_mol_per_s']
    density = float(config.get('interfacial_phase_change', {}).get('water_density_kg_per_m3', 997.0))
    dh = float(result['reduced_latent_heat_bundle']['delta_h_vap_j_per_mol'])
    diagnostic.update({'pore.temperature_k': temperature, 'pore.pressure_pa': pressure,
        'pore.relative_humidity': diagnostic['pore.h2o_mole_fraction']*pressure/saturation,
        'pore.liquid_volume_rate_m3_per_s': liquid_volume_rate(q,
            water_molar_mass_kg_per_mol=WATER_MOLAR_MASS_KG_PER_MOL, water_density_kg_per_m3=density),
        'pore.latent_heat_source_w': q*dh,
        'water_density_kg_per_m3': density, 'water_molar_mass_kg_per_mol': WATER_MOLAR_MASS_KG_PER_MOL,
        'delta_h_vap_j_per_mol': dh, 'total_latent_heat_diagnostic_w': float(q.sum()*dh),
        'latent_heat_feedback_active': False, 'bottom_source_distribution': 'unchanged uniform pore weights',
        'stationary_solver_call_count': dict(result['reduced_diagnostic_states']['solver_call_count'])})
    return {'state': state, 'vapor': diagnostic,
        'pore.coords': np.asarray(pn['pore.coords']).copy(), 'throat.conns': np.asarray(pn['throat.conns']).copy(),
        'pore.diameter': np.asarray(pn['pore.diameter']).copy(), 'throat.diameter': np.asarray(pn['throat.diameter']).copy(),
        'pore.provisional_step8_cluster_id': result['reduced_liquid_state']['pore.liquid_cluster_id'].copy(),
        'pore.stationary_eq17_rate_mol_per_s': result['vapor_bundle']['pore.liquid_phase_change_rate_mol_per_s'].copy(),
        'throat.stationary_gas_blocked': np.all(initial[np.asarray(pn['throat.conns'])], axis=1),
        'provenance': _provenance(result)}


def _provenance(result):
    cfg = result['config']; path = result.get('source_config_path')
    source = Path(path) if path else None
    return {'source_configuration_path': str(path),
        'source_configuration_sha256': hashlib.sha256(source.read_bytes()).hexdigest() if source and source.is_file() else None,
        'resolved_configuration_sha256': hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        'model_route': cfg['liquid_model']['active_mode'], 'openpnm_version': op.__version__,
        'geometry_generation_policy': result.get('geometry_generation_policy'),
        'configured_rng_seed': cfg['network'].get('rng_seed'),
        'effective_rng_seed': cfg['network'].get('rng_seed') if result.get('geometry_uses_configured_rng') else None,
        'resolved_geometry': result['case_bundle']['meta']['resolved_geometry'],
        'source_schema': 'Step 9a initial independent nuclei + separate prospective diagnostic snapshot'}


def _metadata(bundle):
    return {key: value for key, value in bundle.items() if not isinstance(value, np.ndarray)}


def export_physical_liquid_diagnostic(bundle, output_dir):
    """New filenames only; historical Step-8 exports/plots are never touched."""
    folder = Path(output_dir); folder.mkdir(parents=True, exist_ok=True)
    state, diagnostic = bundle['state'], bundle['vapor']
    summary = {**_metadata(state), 'provenance': bundle['provenance'],
        'physical_liquid_volume_m3': float(state['pore.liquid_volume'].sum()+state['throat.liquid_volume'].sum()),
        'occupied_pore_count': int(state['pore.inventory_active'].sum()),
        'occupied_throat_count': int(state['throat.inventory_active'].sum()),
        'gas_open_throat_count': int(state['throat.gas_accessible'].sum()),
        'stationary_seed_blocked_throat_count': int(bundle['throat.stationary_gas_blocked'].sum()),
        'initial_identity_snapshot': True, 'active_equilibrium_count_in_diagnostic': int(diagnostic['pore.active_equilibrium_interface'].sum()),
        'new_prospective_candidate_count': int(diagnostic['pore.new_diagnostic_candidate'].sum()),
        'units': {'liquid_capacity': 'm^3', 'liquid_volume': 'm^3', 'liquid_saturation': '1',
                  'liquid_phase_change_rate_mol_per_s': 'mol/s', 'latent_heat_source_w': 'W'}}
    paths = [folder/'reduced_physical_liquid_state_summary.json', folder/'reduced_physical_liquid_vapor_diagnostic.json']
    paths[0].write_text(json.dumps(summary, indent=2), encoding='utf-8')
    paths[1].write_text(json.dumps({**_metadata(diagnostic), 'provenance': bundle['provenance']}, indent=2), encoding='utf-8')
    for element in ('pore', 'throat'):
        columns = {key: value for key, value in state.items() if key.startswith(element+'.') and isinstance(value, np.ndarray)}
        columns.update({'diagnostic.'+key: value for key, value in diagnostic.items() if key.startswith(element+'.') and isinstance(value, np.ndarray)})
        if element == 'pore':
            columns.update({axis+'_m': bundle['pore.coords'][:, i] for i, axis in enumerate('xyz')})
            columns['pore.provisional_step8_cluster_id'] = bundle['pore.provisional_step8_cluster_id']
            columns['pore.stationary_eq17_rate_mol_per_s'] = bundle['pore.stationary_eq17_rate_mol_per_s']
        else:
            columns.update({'pore_i': bundle['throat.conns'][:, 0], 'pore_j': bundle['throat.conns'][:, 1]})
        columns[element+'_index'] = np.arange(len(bundle[element+'.diameter']))
        columns[element+'.diameter_m'] = bundle[element+'.diameter']
        path = folder/('reduced_physical_liquid_'+element+'s.csv')
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.writer(stream); writer.writerow(columns); writer.writerows(zip(*columns.values()))
        paths.append(path)
    arrays = {key: value for key, value in bundle.items() if isinstance(value, np.ndarray)}
    for prefix, section in (('state/', state), ('vapor/', diagnostic)):
        arrays.update({prefix+key: value for key, value in section.items() if isinstance(value, np.ndarray)})
    path = folder/'reduced_physical_liquid_diagnostic_fields.npz'
    np.savez_compressed(path, **arrays); paths.append(path)
    return paths
