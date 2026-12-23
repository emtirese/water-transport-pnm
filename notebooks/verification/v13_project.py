"""V13 project/OpenPNM pathway, separate from the independent scalar branch."""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import openpnm as op


def project_root():
    for path in (Path.cwd(), *Path.cwd().parents):
        if (path / 'openpnm_project/__init__.py').is_file() and (path / 'tests/a0_r1_0/adapters.py').is_file():
            return path
    raise FileNotFoundError('Start Jupyter inside the repository with the local A0 fixture modules available.')


ROOT = project_root()
for path in (ROOT, ROOT/'tests', ROOT/'tests/a0_r1_0', ROOT/'tests/step10e_fix_pre'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import adapters as fixture
from step10d_cases import root_inputs
from openpnm_project.constants import WATER_MOLAR_MASS_KG_PER_MOL
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE
from openpnm_project.steps import vapor_diffusion as vd
from openpnm_project.steps.case_setup import (_stagnant_film_transport_coefficient,
    _H2O_MOLECULAR_WEIGHT_G_PER_MOL, _CATHODE_DRY_GAS_MOLECULAR_WEIGHT_G_PER_MOL,
    _H2O_FULLER_DIFFUSION_VOLUME, _CATHODE_DRY_GAS_FULLER_DIFFUSION_VOLUME)
from openpnm_project.steps.reduced_bidirectional_events import plan_signed_interval, stage_signed_interval
from openpnm_project.steps.reduced_capillary_pressure import calculate_reduced_capillary_pressure
from openpnm_project.steps.reduced_saturation_pressure import ensure_reduced_antoine_saturation_pressure
from openpnm_project.steps.reduced_physical_liquid_state import build_physical_liquid_state, liquid_volume_rate
from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state


def validate(p):
    if p['scenario'] not in ('condensation', 'evaporation', 'equilibrium'):
        raise ValueError('scenario must be condensation, evaporation, or equilibrium.')
    if p['pore_shape'] != 'sphere' or p['initial_wet'] is not True:
        raise ValueError('This fixture supports a spherical pore with an initially wet interface only.')
    for key in ('temperature_k','pressure_pa','pore_diameter_m','boundary_diameter_m','throat_diameter_m','center_distance_m',
                'water_density_kg_m3','water_molar_mass_kg_mol','duration_s','throat_capacity_m3','surface_tension_n_m'):
        if not np.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f'{key} must be finite and positive.')
    if not 273.2 <= p['temperature_k'] <= 473.2:
        raise ValueError('Temperature must be within the water AntoinePoling range 273.2–473.2 K.')
    if not np.isfinite(p['reservoir_rh']) or p['reservoir_rh'] < 0:
        raise ValueError('reservoir_rh must be a finite nonnegative dimensionless value.')
    if p['water_molar_mass_kg_mol'] != WATER_MOLAR_MASS_KG_PER_MOL:
        raise ValueError('The signed owner pathway uses the project water molar mass; keep its prescribed value.')
    if not np.isfinite(p['contact_angle_deg']) or not 0 <= p['contact_angle_deg'] <= 180:
        raise ValueError('contact_angle_deg must be finite and between 0 and 180 degrees.')
    if p['throat_diameter_m'] > min(p['pore_diameter_m'],p['boundary_diameter_m'])/np.sqrt(2):
        raise ValueError('Use throat diameter <= both pore diameters / sqrt(2), as required by the capacity audit.')
    if p['center_distance_m'] < (p['pore_diameter_m']+p['boundary_diameter_m'])/2:
        raise ValueError('Use nonoverlapping spheres: center distance >= sum of radii.')
    cap = np.pi*p['pore_diameter_m']**3/6
    if not np.isfinite(p['initial_liquid_volume_m3']) or not 0 < p['initial_liquid_volume_m3'] < cap:
        raise ValueError('Initial liquid volume must be strictly between zero and the spherical pore capacity.')


def calculate(p):
    validate(p)
    ws = op.Workspace(); before = set(ws.keys())
    try:
        diameter, boundary, throat, dist = p['pore_diameter_m'], p['boundary_diameter_m'], p['throat_diameter_m'], p['center_distance_m']
        pn = fixture.network([[0,1]])
        pn['pore.coords'] = np.array([[0.,0.,0.],[dist,0.,0.]])
        pn['pore.diameter'] = np.array([boundary,diameter])
        pn['throat.diameter'] = throat
        pn.add_model(propname='pore.volume',model=op.models.geometry.pore_volume.sphere)
        pn.add_model(propname='throat.conduit_lengths',model=op.models.geometry.conduit_lengths.spheres_and_cylinders)
        pn.add_model(propname='pore.cross_sectional_area',model=op.models.geometry.pore_cross_sectional_area.sphere)
        pn.add_model(propname='throat.cross_sectional_area',model=op.models.geometry.throat_cross_sectional_area.cylinder)
        capvol = float(pn['pore.volume'][1]); lengths = np.asarray(pn['throat.conduit_lengths'])[0]
        temperature = np.full(2,p['temperature_k']); pressure = p['pressure_pa']
        sat = float(ensure_reduced_antoine_saturation_pressure({'network':pn},temperature_k=temperature)[1])
        partial = p['reservoir_rh']*sat
        if not (0 <= partial < pressure and 0 < sat < pressure):
            raise ValueError('RH and saturation pressure must give vapor partial pressures below total pressure.')
        xb = float(vd.stagnant_mole_fraction_to_log_variable(vd.h2o_mole_fraction_to_stagnant_mole_fraction(partial/pressure)))
        xs = float(vd.stagnant_mole_fraction_to_log_variable(vd.h2o_mole_fraction_to_stagnant_mole_fraction(sat/pressure)))
        phase = op.phase.Phase(network=pn); phase['pore.temperature'] = temperature; phase['pore.pressure'] = pressure
        phase.params['v13_molecular_weights'] = np.array([_H2O_MOLECULAR_WEIGHT_G_PER_MOL,_CATHODE_DRY_GAS_MOLECULAR_WEIGHT_G_PER_MOL])
        phase.params['v13_diffusion_volumes'] = np.array([_H2O_FULLER_DIFFUSION_VOLUME,_CATHODE_DRY_GAS_FULLER_DIFFUSION_VOLUME])
        diffusion = float(np.asarray(op.models.phase.diffusivity.gas_mixture_fesg(phase,T='pore.temperature',P='pore.pressure',
                   MWs='param.v13_molecular_weights',Vdms='param.v13_diffusion_volumes'))[0])
        phase['pore.h2o_vapor_diffusivity'] = diffusion
        cd = float(_stagnant_film_transport_coefficient(phase)[0]); total = pressure/(8.31446261815324*p['temperature_k'])
        gi = float(vd.paper_eq2_segment_conductance(cd,boundary/2,lengths[0]))
        gt = float(vd.paper_eq2_segment_conductance(cd,throat/2,lengths[1]))
        gj = float(vd.paper_eq2_segment_conductance(cd,diameter/2,lengths[2]))
        conductance = float(vd.paper_eq3_conduit_conductance(np.array([gi]),np.array([gt]),np.array([gj]))[0])
        cap = calculate_reduced_capillary_pressure(pn,{'fluid':{'surface_tension_n_per_m':p['surface_tension_n_m']},'gdl':{'contact_angle_deg':p['contact_angle_deg']}},source_pores=[],channel_pores=[0])
        state = build_physical_liquid_state(pn,np.zeros(2,bool),pore_capacity=np.asarray(pn['pore.volume']).copy(),
            throat_capacity=np.array([p['throat_capacity_m3']]),pore_liquid_volume=np.array([0.,p['initial_liquid_volume_m3']]),
            throat_liquid_volume=np.zeros(1),eligible_mask=np.array([False,True]))
        state = build_evolution_state(pn,state,cap,pore_owner=np.array([-1,11]),throat_owner=np.array([-1]),
            endpoint_contact=np.zeros((1,2),bool),source_pore=np.array([-1]),target_pore=np.array([-1]))
        inputs,parent = root_inputs(pn,cap,state,[0],[xs,xs],'V13',xch=xb)
        inputs['water_density_kg_per_m3']=p['water_density_kg_m3']
        inputs['vapor'][d.mb.G][:]=conductance
        inputs['vapor']['pore.temperature_k'][:]=p['temperature_k'];inputs['vapor']['pore.pressure_pa'][:]=pressure
        state,pending,rate = d._refresh(inputs,parent['state'],parent['pending'],d._digest(parent))
        q=float(rate['budget']['records'][0]['net_mol_per_s']); vap=rate['vapor']; residual=float(rate['budget']['vapor_balance']['vapor_residual_mol_per_s'])
        horizon=None;final=float(state['pore.liquid_volume'][1]);integrated=0.; event='equilibrium: no signed interval' if q==0 else 'fixed duration before event'
        if q != 0:
            plan=plan_signed_interval(pn,state,cap,pending,d._rate_inputs(inputs,rate),DRAINAGE,inputs['vapor'][d.mb.G])
            horizon=float(plan['interval'])
            if p['duration_s'] >= horizon:
                raise ValueError(f'Requested duration reaches the first event at {horizon:.9g} s; choose a shorter duration.')
            moved=stage_signed_interval(pn,state,cap,pending,{**plan,'interval':Fraction(p['duration_s'])})
            final=float(moved['state']['pore.liquid_volume'][1]);integrated=float(moved['trace']['signed_conservation']['integrated_vapor_residual_mol'])
        delta=final-p['initial_liquid_volume_m3']
        return {'saturation_pressure_pa':sat,'reservoir_partial_pressure_pa':partial,'pore_equilibrium_partial_pressure_pa':sat,
                'reservoir_water_mole_fraction':partial/pressure,'pore_equilibrium_water_mole_fraction':sat/pressure,
                'reservoir_rh':p['reservoir_rh'],'pore_rh':1.,
                'reservoir_potential':xb,'pore_potential':xs,'diffusivity_m2_s':diffusion,'total_concentration_mol_m3':total,
                'reservoir_concentration_mol_m3':float(vd.h2o_mole_fraction_to_concentration(partial/pressure,temperature_k=p['temperature_k'],pressure_pa=pressure)),
                'transport_coefficient':cd,'boundary_segment_length_m':float(lengths[0]),'pore_segment_length_m':float(lengths[2]),'throat_segment_length_m':float(lengths[1]),
                'boundary_geometric_area_m2':float(pn['pore.cross_sectional_area'][0]),
                'pore_geometric_area_m2':float(pn['pore.cross_sectional_area'][1]),
                'throat_geometric_area_m2':float(pn['throat.cross_sectional_area'][0]),
                'boundary_factor_m2':boundary**2,'pore_factor_m2':diameter**2,'throat_factor_m2':throat**2,
                'capillary_entry_pressure_pa':float(cap['throat.entry_pressure'][0]),'boundary_segment_g':gi,'pore_segment_g':gj,'throat_segment_g':gt,
                'boundary_segment_resistance':1/gi,'pore_segment_resistance':1/gj,'throat_segment_resistance':1/gt,
                'effective_g':conductance,'reservoir_solved_potential':float(vap['pore.log_stagnant_gas_mole_fraction'][0]),
                'wet_solved_potential':float(vap['pore.log_stagnant_gas_mole_fraction'][1]),'edge_flux_mol_s':float(vap[d.mb.RATE][1]),
                'owner_rate_mol_s':q,'water_mass_rate_kg_s':q*WATER_MOLAR_MASS_KG_PER_MOL,
                'liquid_volume_rate_m3_s':float(liquid_volume_rate(q,water_molar_mass_kg_per_mol=WATER_MOLAR_MASS_KG_PER_MOL,water_density_kg_per_m3=p['water_density_kg_m3'])),
                'initial_liquid_volume_m3':p['initial_liquid_volume_m3'],'pore_capacity_m3':capvol,'initial_saturation':p['initial_liquid_volume_m3']/capvol,
                'duration_s':p['duration_s'],'final_liquid_volume_m3':final,'final_saturation':final/capvol,'water_mass_change_kg':delta*p['water_density_kg_m3'],
                'vapor_balance_residual_mol_s':residual,'liquid_balance_residual_m3':delta-q*WATER_MOLAR_MASS_KG_PER_MOL/p['water_density_kg_m3']*p['duration_s'],
                'time_to_event_s':horizon,'integrated_vapor_residual_mol':integrated,'event_description':event,
                'project_vapor_tolerance_mol_s':float(rate['budget']['vapor_balance']['tolerance_mol_per_s'])}
    finally:
        for key in set(ws.keys())-before:
            ws.close_project(ws[key])
