"""Step 9b: native Washburn thresholds, independent of transport/inventory.

Thresholds are not a solved liquid pressure and do not authorize an event.
All native model evaluation occurs on a disposable network/phase.
"""
from __future__ import annotations

import numpy as np
import openpnm as op
from .reduced_physical_liquid_state import _array


def _property(value, size, name):
    a=np.asarray(value,dtype=float)
    if a.ndim==0:a=np.full(size,float(a))
    if a.shape!=(size,):raise ValueError(f'{name} requires a scalar or {size} throat values')
    return a.copy()


def resolve_capillary_materials(config, n_throats, *, overrides=None):
    """Use explicit accepted constants; fallback only for missing properties.

    The accepted reference is 98 deg / 0.072 N/m. It is an effective,
    uncalibrated uniform reference, not a measured advancing-angle calibration.
    Temperature-dependent models require their own documented future contract.
    """
    overrides={} if overrides is None else dict(overrides)
    unknown=set(overrides)-{'contact_angle_deg','surface_tension_n_per_m'}
    if unknown:raise ValueError('Unsupported capillary override: '+', '.join(sorted(unknown)))
    cfg=config or {}; fluid=cfg.get('fluid',{});gdl=cfg.get('gdl',{});materials=cfg.get('materials',{})
    values={};sources={};provisional=[]
    for key,section,field,default in (
            ('contact_angle_deg',gdl,'gdl',120.),
            ('surface_tension_n_per_m',fluid,'fluid',.063)):
        if key in overrides:values[key]=overrides[key];sources[key]='explicit diagnostic override';provisional.append(key)
        elif key in section:values[key]=section[key];sources[key]=field+'.'+key
        else:values[key]=default;sources[key]='authorized provisional fallback (missing property)';provisional.append(key)
    if 'surface_tension_n_per_m' not in overrides and 'surface_tension_n_per_m' in fluid:
        if materials.get('surface_tension_model','constant')!='constant':
            raise ValueError('Existing nonconstant surface tension requires a documented compatible evaluation contract')
        if 'surface_tension_n_per_m' in materials and not np.array_equal(
                np.asarray(materials['surface_tension_n_per_m']),np.asarray(fluid['surface_tension_n_per_m'])):
            raise ValueError('Conflicting accepted surface-tension inputs')
    if 'contact_angle_deg' not in overrides and gdl.get('contact_angle_mode','uniform')!='uniform':
        raise ValueError('Unsupported accepted wettability convention; do not silently substitute hydrophobic angles')
    sigma=_property(values['surface_tension_n_per_m'],n_throats,'surface tension [N/m]')
    theta=_property(values['contact_angle_deg'],n_throats,'water-side angle [deg]')
    return sigma,theta,{'sources':sources,'provisional_properties':provisional,
        'status':'provisional_diagnostic' if provisional else 'existing_uncalibrated_reference',
        'surface_tension_model':'explicit constant/per-throat array; no implicit Water default',
        'temperature_policy':'constant-property reference approximation; no new thermal solve or interpolation',
        'angle_convention':'effective water-side drainage angle, degrees; not independently calibrated advancing angle',
        'reference_note':gdl.get('microstructure_note','No material calibration supplied')}


def resolve_invasion_eligibility(network, *, source_pores, channel_pores,
        pore_domain_mask=None, throat_domain_mask=None):
    """Explicit conservative physical-invasion policy, independent of seeds/RH."""
    n,m=network.Np,network.Nt
    conns=np.asarray(network['throat.conns'])
    if conns.shape!=(m,2) or conns.dtype.kind not in 'iu' or np.any(conns<0) or np.any(conns>=n) or np.any(conns[:,0]==conns[:,1]):
        raise ValueError('Invalid network throat connectivity')
    pore_domain_mask=network.get('pore.liquid_eligible',np.ones(n,bool)) if pore_domain_mask is None else pore_domain_mask
    throat_domain_mask=network.get('throat.liquid_eligible',np.ones(m,bool)) if throat_domain_mask is None else throat_domain_mask
    pd=_array(pore_domain_mask,n,'pore invasion domain',bool)
    td=_array(throat_domain_mask,m,'throat invasion domain',bool)
    source=np.zeros(n,bool);channel=np.zeros(n,bool)
    for values,mask,name in ((source_pores,source,'source'),(channel_pores,channel,'channel')):
        ids=np.asarray(values)
        if ids.size==0:continue
        if ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=n):raise ValueError('Invalid '+name+' pore IDs')
        mask[ids]=True
    if np.any(source & channel):raise ValueError('Incompatible overlapping source/channel boundaries')
    pe=pd & ~source & ~channel
    boundary=source|channel
    return {'pore.invasion_eligible':pe,'throat.invasion_eligible':td & np.all(pe[conns],axis=1),
        'pore.source_boundary':source,'pore.channel_boundary':channel,'pore.domain_excluded':~pd,
        'throat.source_boundary_incident':np.any(source[conns],axis=1),
        'throat.channel_boundary_incident':np.any(channel[conns],axis=1),
        'throat.domain_excluded':~td|np.any((~pd)[conns],axis=1),
        'throat.boundary_incident':np.any(boundary[conns],axis=1),
        'boundary_policy':'exclude source/channel pores and all incident invasion throats; vapor paths unchanged'}


def calculate_reduced_capillary_pressure(network, config, *, source_pores, channel_pores,
        pore_domain_mask=None, throat_domain_mask=None, material_overrides=None, temperature_k=None):
    """Return native Washburn field without changing network/project/state."""
    eligibility=resolve_invasion_eligibility(network,source_pores=source_pores,channel_pores=channel_pores,
        pore_domain_mask=pore_domain_mask,throat_domain_mask=throat_domain_mask)
    diameter=np.asarray(network['throat.diameter'],float).copy()
    if diameter.shape!=(network.Nt,):raise ValueError('One SI diameter per throat required')
    sigma,theta,material=resolve_capillary_materials(config,network.Nt,overrides=material_overrides)
    geometry_valid=np.isfinite(diameter)&(diameter>0)
    material_valid=np.isfinite(sigma)&(sigma>0)&np.isfinite(theta)&(theta>90)&(theta<=180)
    valid=geometry_valid & material_valid
    if np.any(eligibility['throat.invasion_eligible'] & ~valid):
        raise ValueError('Invalid eligible diameter/surface tension/hydrophobic contact angle')
    # Native washburn converts infinity to zero. Prevalidate instead. Safe
    # placeholders are allowed ONLY on excluded-invalid throats of this copy;
    # their exported pressure remains NaN and never becomes a candidate.
    pn=op.network.Network(coords=np.asarray(network['pore.coords']).copy(),conns=np.asarray(network['throat.conns']).copy())
    try:
        pn['throat.diameter']=np.where(valid,diameter,1e-6)
        water=op.phase.Phase(network=pn,name='diagnostic_washburn_water')
        water['throat.surface_tension']=np.where(valid,sigma,.063)
        water['throat.contact_angle']=np.where(valid,theta,120.)
        water.add_model(propname='throat.entry_pressure',model=op.models.physics.capillary_pressure.washburn,
            surface_tension='throat.surface_tension',contact_angle='throat.contact_angle',diameter='throat.diameter')
        water.regenerate_models(propnames=['throat.entry_pressure'])
        pressure=np.asarray(water['throat.entry_pressure']).copy()
    finally:op.Workspace().close_project(pn.project)
    pressure[~valid]=np.nan
    if np.any(~np.isfinite(pressure[valid])) or np.any(pressure[valid]<=0):
        raise ValueError('Native Washburn returned nonpositive/nonfinite valid pressure')
    coords=np.asarray(network['pore.coords']).copy();conns=np.asarray(network['throat.conns']).copy()
    delta=coords[conns[:,1]]-coords[conns[:,0]]
    axis=np.argmax(np.abs(delta),axis=1)
    nonaxis=np.count_nonzero(np.abs(delta)>1e-15,axis=1)!=1
    axis[nonaxis]=-1
    temperature_metadata=None
    if temperature_k is not None:
        t=_array(temperature_k,network.Np,'fixed corrected T')
        if np.any(t<=0):raise ValueError('Positive fixed temperature required')
        temperature_metadata=[float(t.min()),float(t.max())]
    return {**eligibility,'schema':'reduced_capillary_pressure_v1',
        'pore.coords':coords,'throat.conns':conns,'throat.diameter':diameter,
        'throat.surface_tension':sigma,'throat.contact_angle':theta,'throat.entry_pressure':pressure,
        'throat.capillary_valid':valid,'throat.invalid_geometry':~geometry_valid,
        'throat.invalid_material':~material_valid,'throat.axis':axis,
        'material':material,'fixed_temperature_range_k':temperature_metadata,
        'native_model':'openpnm.models.physics.capillary_pressure.washburn',
        'units':{'entry_pressure':'Pa','diameter':'m','surface_tension':'N/m','contact_angle':'degrees'},
        'pressure_convention':'p_liquid - p_gas; positive hydrophobic drainage threshold, not solved pressure',
        'additional_heat_solves':0,'additional_vapor_solves':0,'physical_state_mutated':False}


def capillary_statistics(field):
    pressure=field['throat.entry_pressure']
    stats={}
    for label,mask in [('valid',field['throat.capillary_valid']),('eligible',field['throat.invasion_eligible'])]:
        values=pressure[mask]
        stats[label]={'count':int(mask.sum()),'min_pa':float(values.min()) if values.size else None,
            'max_pa':float(values.max()) if values.size else None,'mean_pa':float(values.mean()) if values.size else None,
            'median_pa':float(np.median(values)) if values.size else None,
            'quantiles_pa':dict(zip(['q05','q25','q75','q95'],map(float,np.quantile(values,[.05,.25,.75,.95])))) if values.size else {},
            'axis_counts':{name:int(np.count_nonzero(mask & (field['throat.axis']==i))) for i,name in [(-1,'oblique'),(0,'x'),(1,'y'),(2,'z')]}}
    return stats
