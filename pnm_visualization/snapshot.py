"""Read-only snapshots of explicitly identified saved states, without solver imports."""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
import hashlib
import json
import numpy as np


def _frozen_array(value, dtype=None):
    arr = np.ascontiguousarray(np.asarray(value, dtype=dtype))
    return np.frombuffer(arr.tobytes(), dtype=arr.dtype).reshape(arr.shape)


def _freeze(value):
    if isinstance(value, dict): return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)): return tuple(_freeze(v) for v in value)
    if isinstance(value, np.ndarray): return _frozen_array(value)
    return value

@dataclass(frozen=True)
class Unavailable:
    reason: str
    source: str = ''

@dataclass(frozen=True)
class Field:
    values: np.ndarray
    association: str
    unit: str
    valid: np.ndarray
    source: str
    stage: str

    def __post_init__(self):
        if self.association not in ('pore', 'throat') or not self.unit or not self.source or not self.stage:
            raise ValueError('Field requires association, unit, source and stage')
        values = _frozen_array(self.values)
        valid = np.asarray(self.valid)
        if valid.dtype.kind != 'b' or valid.shape != values.shape or values.ndim != 1:
            raise ValueError('Field values and boolean validity mask must be aligned 1D arrays')
        if values.dtype.kind not in 'biuf' or not np.isfinite(values[valid]).all():
            raise ValueError('Valid field entries must be finite numeric values')
        object.__setattr__(self, 'values', values)
        object.__setattr__(self, 'valid', _frozen_array(valid))

@dataclass(frozen=True)
class Geometry:
    coords: np.ndarray
    conns: np.ndarray
    pore_ids: np.ndarray
    throat_ids: np.ndarray
    pore_diameter: object = None
    throat_diameter: object = None
    pore_volume: object = None
    throat_volume: object = None

    def __post_init__(self):
        coords = np.asarray(self.coords)
        conns = np.asarray(self.conns)
        if coords.ndim != 2 or coords.shape[1] != 3 or not np.isfinite(coords).all():
            raise ValueError('Coordinates must be finite (Np,3)')
        if conns.ndim != 2 or conns.shape[1] != 2 or conns.dtype.kind not in 'iu':
            raise ValueError('Connections must be integer (Nt,2)')
        if conns.size and (conns.min() < 0 or conns.max() >= len(coords) or np.any(conns[:,0] == conns[:,1])):
            raise ValueError('Invalid throat endpoints')
        for name, count in (('pore_ids',len(coords)),('throat_ids',len(conns))):
            ids = np.asarray(getattr(self,name))
            if ids.shape != (count,) or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != count:
                raise ValueError(name + ' must contain unique integer identifiers')
            object.__setattr__(self,name,_frozen_array(ids))
        object.__setattr__(self,'coords',_frozen_array(coords, float))
        object.__setattr__(self,'conns',_frozen_array(conns))
        for name, count in (('pore_diameter',len(coords)),('throat_diameter',len(conns)),('pore_volume',len(coords)),('throat_volume',len(conns))):
            value = getattr(self,name)
            if value is not None:
                a = np.asarray(value, dtype=float)
                if a.shape != (count,) or np.any(a[np.isfinite(a)] < 0): raise ValueError('Invalid '+name)
                object.__setattr__(self,name,_frozen_array(a))

@dataclass(frozen=True)
class Snapshot:
    geometry: Geometry
    fields: object
    metadata: object

    def __post_init__(self):
        fields = dict(self.fields)
        for name, field in fields.items():
            if not isinstance(field, Field): raise ValueError('Invalid field '+name)
            count = len(self.geometry.coords) if field.association == 'pore' else len(self.geometry.conns)
            if field.values.shape != (count,): raise ValueError('Misaligned field '+name)
            if field.stage != self.metadata.get('stage'): raise ValueError('Field stage mismatch: '+name)
        object.__setattr__(self,'fields',MappingProxyType(fields))
        object.__setattr__(self,'metadata',_freeze(dict(self.metadata)))

    def field(self, field_id):
        return self.fields.get(field_id, Unavailable('Field is not available in this snapshot', field_id))

@dataclass(frozen=True)
class ValidationReport:
    valid: bool
    warnings: tuple = ()


def validate_snapshot(snapshot):
    if not isinstance(snapshot, Snapshot): raise TypeError('Expected Snapshot')
    return ValidationReport(True, tuple(snapshot.metadata.get('warnings', ())))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _vtk_geometry(path):
    # Strictly parse the saved ASCII POLYDATA writer used by this reference.
    lines = path.read_text(encoding='ascii').splitlines()
    if 'ASCII' not in lines[:4] or 'DATASET POLYDATA' not in lines[:5]:
        raise ValueError('Unsupported VTK format')
    i = next(i for i, line in enumerate(lines) if line.startswith('POINTS '))
    n = int(lines[i].split()[1]); j = i + n + 1
    xyz = np.asarray([[float(x) for x in line.split()] for line in lines[i+1:j]])
    if not lines[j].startswith('LINES '): raise ValueError('Missing VTK lines')
    m = int(lines[j].split()[1]); edges = [list(map(int, x.split())) for x in lines[j+1:j+1+m]]
    if len(edges) != m or any(len(e) != 3 or e[0] != 2 for e in edges): raise ValueError('Invalid VTK connections')
    mask = None
    for k, line in enumerate(lines):
        if line.startswith('SCALARS top_channel_boundary '):
            mask = np.asarray([int(x) for x in lines[k+2:k+2+n]], dtype=bool)
            break
    return xyz, np.asarray([e[1:] for e in edges], dtype=int).reshape((-1,2)), mask


def load_snapshot(case_dir, *, stage, state_id=None):
    """Load only verified global Step-7 fields or the distinct dry predictor RH.

    Geometry is joined after checking ordered VTK connectivity and coordinates.
    No initial physical-liquid state is joined to the vapor state.
    """
    if stage not in ('final', 'dry_predictor'): raise ValueError('Unsupported saved stage: '+str(stage))
    if state_id is not None: raise ValueError('This adapter does not support a state_id')
    folder = Path(case_dir)
    diagnostic = folder/'diagnostic_fields.npz'; physical = folder/'reduced_physical_liquid_diagnostic_fields.npz'
    vtk = folder/'fig8_final_fields.vtk'; vapor = folder/'02d_vapor_diffusion_summary.json'; rh = folder/'02e_relative_humidity_summary.json'
    required = (diagnostic, physical, vtk, vapor, rh)
    for path in required:
        if not path.is_file(): raise FileNotFoundError('Required saved artifact: '+str(path))
    v = json.loads(vapor.read_text(encoding='utf-8-sig')); h = json.loads(rh.read_text(encoding='utf-8-sig'))
    with np.load(diagnostic, allow_pickle=False) as d, np.load(physical, allow_pickle=False) as p:
        coords = np.asarray(p['pore.coords']); conns = np.asarray(p['throat.conns'])
        dc = np.column_stack([d[k] for k in ('x_user','y_user','z_user')])
        vc, ve, top_channel = _vtk_geometry(vtk)
        if not np.array_equal(dc, coords) or not np.array_equal(ve, conns) or not np.allclose(vc,coords,rtol=1e-9,atol=1e-15):
            raise ValueError('Saved geometry artifacts are not aligned')
        geometry = Geometry(coords, conns, np.arange(len(coords)), np.arange(len(conns)),
                            p['pore.diameter'], p['throat.diameter'], p['state/pore.liquid_capacity'], p['state/throat.liquid_capacity'])
        fields = {}
        mappings = [('temperature','temperature_k','K',h,'pore_temperature_k'),
                    ('h2o_mole_fraction','h2o_vapor_mole_fraction','1',v,'pore.h2o_vapor_mole_fraction'),
                    ('h2o_concentration','h2o_vapor_concentration_mol_per_m3','mol/m3',v,'pore.h2o_vapor_concentration'),
                    ('relative_humidity','post_eq17_relative_humidity','1',h,'pore_relative_humidity')]
        if stage == 'dry_predictor': mappings = [('relative_humidity','pre_nucleation_relative_humidity','1',v.get('reduced_nucleation', {}),'pre_nucleation_relative_humidity')]
        for name, key, unit, summary, skey in mappings:
            if key not in d or (summary is not None and skey not in summary):
                continue
            values = np.asarray(d[key])
            if not np.isfinite(values).all():
                continue
            if summary is not None and (skey not in summary or not np.array_equal(values,np.asarray(summary[skey]))):
                raise ValueError('Summary disagrees with saved field '+key)
            fields[name] = Field(values,'pore',unit,np.ones(values.shape, dtype=bool),str(diagnostic)+':'+key,stage)
    metadata = {'case_id':folder.name,'stage':stage,'state_id':None,'time_kind':'unknown','time_s':None,
                'frame':'source coordinates; orientation not inferred', 'domain_dimensions_m':None, 'random_seed':None, 'convergence':None, 'boundary_conditions':None, 'operating_conditions':None, 'dimensionality':int(np.linalg.matrix_rank(coords-coords[0])) if len(coords) else 0, 'region_masks':({'top_channel':top_channel} if top_channel is not None else {}), 'sources':{str(x):_sha(x) for x in required},
                'warnings':['Geometry identity checked, physical-liquid state not joined', 'Solver convergence not independently verified']}
    return Snapshot(geometry,fields,metadata)
