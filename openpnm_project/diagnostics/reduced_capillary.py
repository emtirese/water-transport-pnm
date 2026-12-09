"""Saved-state Step 9b diagnostic and new-file exports; no heat/vapor solves."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
import openpnm as op
from ..plotting.reduced_physical_liquid_state import load_physical_liquid_diagnostic
from ..steps.network_creation import label_structured_network
from ..steps.reduced_capillary_pressure import calculate_reduced_capillary_pressure,capillary_statistics


def load_saved_physical_case(folder):
    """Reconstruct a disposable network using saved geometry, not new sampling."""
    folder=Path(folder)
    required=('reduced_physical_liquid_diagnostic_fields.npz','reduced_physical_liquid_state_summary.json',
        'reduced_physical_liquid_vapor_diagnostic.json','config_snapshot.json','reduced_liquid_cluster_state_summary.json')
    missing=[name for name in required if not (folder/name).is_file()]
    if missing:raise FileNotFoundError('Steps 9b/9c require existing validated Step 9a exports at '+str(folder)+'; missing: '+', '.join(missing))
    data=load_physical_liquid_diagnostic(folder)
    state=data['state']
    if state['schema']!='reduced_physical_liquid_state_v1':raise ValueError('Validated Step 9a snapshot required')
    if data['vapor'].get('converged') is not True:raise ValueError('A converged accepted Step 9a diagnostic snapshot is required')
    config=json.loads((folder/'config_snapshot.json').read_text(encoding='utf-8'))
    if config['liquid_model']['active_mode']!='reduced_aghighi_2017':raise ValueError('Reduced route required')
    step8=json.loads((folder/'reduced_liquid_cluster_state_summary.json').read_text(encoding='utf-8'))
    setup=state['provenance']['resolved_geometry']
    pn=op.network.Network(coords=data['pore.coords'].copy(),conns=data['throat.conns'].copy())
    try:
        pn['pore.diameter']=data['pore.diameter'].copy();pn['throat.diameter']=data['throat.diameter'].copy()
        z=pn['pore.coords'][:,2]
        pn['pore.bottom']=z==z.min();pn['pore.top']=z==z.max()
        meta=label_structured_network(pn,step8['geometry'],{**setup,'resolved_geometry':setup})['meta']
    except Exception:
        op.Workspace().close_project(pn.project);raise
    return {'network':pn,'meta':meta,'config':config,'physical':data,'source_dir':folder}


def evaluate_saved_capillary(folder, *, enabled=False, material_overrides=None):
    if not isinstance(enabled,bool):raise ValueError('enabled must be boolean')
    if not enabled:return None
    case=load_saved_physical_case(folder)
    try:
        pn=case['network'];meta=case['meta'];data=case['physical']
        field=calculate_reduced_capillary_pressure(pn,case['config'],source_pores=meta['bottom_face'],
            channel_pores=meta['top_channel'],temperature_k=data['vapor']['pore.temperature_k'],
            material_overrides=material_overrides)
        field.update({'geometry':meta['geometry'],'resolved_geometry':meta['resolved_geometry'],
            'model_route':'reduced_aghighi_2017','provenance':data['state']['provenance'],
            'source_snapshot_sha256':hashlib.sha256((Path(folder)/'reduced_physical_liquid_diagnostic_fields.npz').read_bytes()).hexdigest(),
            'initial_nucleus_count':data['state']['initial_nucleus_count'],
            'active_equilibrium_count':int(data['vapor']['pore.active_equilibrium_interface'].sum())})
        return field
    finally:op.Workspace().close_project(case['network'].project)


def export_capillary_pressure(field, output_dir):
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    summary={k:v for k,v in field.items() if not isinstance(v,np.ndarray)}
    def finite_range(values):
        values=np.asarray(values);values=values[np.isfinite(values)]
        return [float(values.min()),float(values.max())] if values.size else [None,None]
    summary.update({'statistics':capillary_statistics(field),
        'pore_count':len(field['pore.coords']),'throat_count':len(field['throat.conns']),
        'excluded_reason_counts':{k:int(v.sum()) for k,v in field.items() if isinstance(v,np.ndarray) and
            k in ('pore.source_boundary','pore.channel_boundary','pore.domain_excluded','throat.boundary_incident',
                   'throat.source_boundary_incident','throat.channel_boundary_incident','throat.domain_excluded',
                   'throat.invalid_geometry','throat.invalid_material')},
        'material_ranges':{k:finite_range(field[k]) for k in ('throat.surface_tension','throat.contact_angle')},
        'undefined_pressure':'NaN only on invalid excluded elements; validity mask is authoritative'})
    paths=[folder/'reduced_capillary_pressure_summary.json',folder/'reduced_capillary_pressure_throats.csv',
           folder/'reduced_capillary_pressure_fields.npz',folder/'reduced_capillary_pressure_pores.csv']
    paths[0].write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    conns=field['throat.conns'];coords=field['pore.coords']
    columns={'throat_id':np.arange(len(conns)),'pore_i':conns[:,0],'pore_j':conns[:,1]}
    for endpoint,index in [('i',0),('j',1)]:
        for axis,a in enumerate('xyz'):columns[f'{a}_{endpoint}_m']=coords[conns[:,index],axis]
    columns.update({k:v for k,v in field.items() if isinstance(v,np.ndarray) and k.startswith('throat.') and v.ndim==1})
    for path,cols in [(paths[1],columns),(paths[3],{'pore_id':np.arange(len(coords)),
            **{a+'_m':coords[:,i] for i,a in enumerate('xyz')},
            **{k:v for k,v in field.items() if isinstance(v,np.ndarray) and k.startswith('pore.') and v.ndim==1}})]:
        with path.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.writer(stream);writer.writerow(cols);writer.writerows(zip(*cols.values()))
    np.savez_compressed(paths[2],**{k:v for k,v in field.items() if isinstance(v,np.ndarray)})
    return paths


def load_capillary_pressure(folder):
    folder=Path(folder)
    summary=json.loads((folder/'reduced_capillary_pressure_summary.json').read_text())
    with np.load(folder/'reduced_capillary_pressure_fields.npz') as data:
        return {**summary,**{k:data[k].copy() for k in data.files}}
