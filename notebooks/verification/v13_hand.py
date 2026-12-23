"""Independent scalar V13 calculation; deliberately uses no project imports."""
import math


def calculate(p, *, prescribed_diffusivity_m2_s=None):
    t, pressure, rh = p['temperature_k'], p['pressure_pa'], p['reservoir_rh']
    diameter, boundary, throat, distance = p['pore_diameter_m'], p['boundary_diameter_m'], p['throat_diameter_m'], p['center_distance_m']
    mass, density, seconds = p['water_molar_mass_kg_mol'], p['water_density_kg_m3'], p['duration_s']
    # OpenPNM Water AntoinePoling constants and OpenPNM FESG formulation.
    psat = 10.0 ** (10.11564 - 1687.537 / (t - 42.98))
    pv = rh * psat
    if not (0 <= pv < pressure and 0 < psat < pressure):
        raise ValueError('RH and saturation pressure must give vapor partial pressures below total pressure.')
    xb, xs = math.log1p(-pv / pressure), math.log1p(-psat / pressure)
    mab = 2.0 / (1.0 / 18.01528 + 1.0 / 28.97)
    diffusion = .00143 * t**1.75 / ((pressure / 101325.0) * math.sqrt(mab) * (13.1**(1/3) + 20.1**(1/3))**2) * 1e-4
    if prescribed_diffusivity_m2_s is not None:
        diffusion = float(prescribed_diffusivity_m2_s)
        if not math.isfinite(diffusion) or diffusion <= 0:
            raise ValueError('Paper-mode prescribed binary diffusivity must be finite and positive.')
    ctotal = pressure / (8.31446261815324 * t)
    cd = ctotal * diffusion
    li = .5 * math.sqrt(boundary**2 - throat**2)
    lp = .5 * math.sqrt(diameter**2 - throat**2)
    lt = distance - li - lp
    gi, gt, gj = cd * boundary**2 / li, cd * throat**2 / lt, cd * diameter**2 / lp
    conductance = 1.0 / (1.0/gi + 1.0/gt + 1.0/gj)
    q = conductance * (xs-xb)
    cap = math.pi * diameter**3/6.0
    v0 = p['initial_liquid_volume_m3']
    dv_rate = q*mass/density
    horizon = ((cap-v0)/dv_rate if dv_rate > 0 else -v0/dv_rate if dv_rate < 0 else None)
    if horizon is not None and seconds >= horizon:
        raise ValueError('Requested duration reaches a topology/capacity event; reduce duration below the displayed time-to-event or use the event controller separately.')
    final = v0 + dv_rate*seconds
    return {'saturation_pressure_pa':psat,'reservoir_partial_pressure_pa':pv,'pore_equilibrium_partial_pressure_pa':psat,
            'reservoir_water_mole_fraction':pv/pressure,'pore_equilibrium_water_mole_fraction':psat/pressure,
            'reservoir_rh':rh,'pore_rh':1.0,'reservoir_potential':xb,'pore_potential':xs,
            'diffusivity_m2_s':diffusion,'total_concentration_mol_m3':ctotal,
            'reservoir_concentration_mol_m3':pv/(8.31446261815324*t),'transport_coefficient':cd,
            'boundary_segment_length_m':li,'pore_segment_length_m':lp,'throat_segment_length_m':lt,
            'boundary_geometric_area_m2':math.pi*boundary**2/4,
            'pore_geometric_area_m2':math.pi*diameter**2/4,'throat_geometric_area_m2':math.pi*throat**2/4,
            'boundary_factor_m2':boundary**2,'pore_factor_m2':diameter**2,'throat_factor_m2':throat**2,
            'capillary_entry_pressure_pa':-4*p['surface_tension_n_m']*math.cos(math.radians(p['contact_angle_deg']))/throat,
            'boundary_segment_g':gi,'pore_segment_g':gj,'throat_segment_g':gt,
            'boundary_segment_resistance':1/gi,'pore_segment_resistance':1/gj,'throat_segment_resistance':1/gt,
            'effective_g':conductance,'reservoir_solved_potential':xb,'wet_solved_potential':xs,
            'edge_flux_mol_s':q,'owner_rate_mol_s':q,'water_mass_rate_kg_s':q*mass,
            'liquid_volume_rate_m3_s':dv_rate,'initial_liquid_volume_m3':v0,'pore_capacity_m3':cap,
            'initial_saturation':v0/cap,'duration_s':seconds,'final_liquid_volume_m3':final,
            'final_saturation':final/cap,'water_mass_change_kg':(final-v0)*density,
            'vapor_balance_residual_mol_s':0.0,'liquid_balance_residual_m3':0.0,'time_to_event_s':horizon}
