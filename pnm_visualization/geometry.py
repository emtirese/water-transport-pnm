"""Deterministic display-only spatial selections."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Selection:
    bounds: object = None
    periodic_throats: object = None
    pore_mask: object = None
    exterior_mask: object = None
    classifications: object = None
    preset: str = 'explicit'


def select_entities(snapshot, selection=None):
    selection=selection or Selection(); xyz=snapshot.geometry.coords; conns=snapshot.geometry.conns
    selected=np.ones(len(xyz),dtype=bool)
    if selection.bounds is not None:
        bounds=np.asarray(selection.bounds,dtype=float)
        if bounds.shape != (3,2) or not np.isfinite(bounds).all() or np.any(bounds[:,0]>bounds[:,1]): raise ValueError('bounds must be finite (3,2)')
        selected=np.all((xyz>=bounds[:,0]) & (xyz<=bounds[:,1]),axis=1)
    if selection.pore_mask is not None:
        mask=np.asarray(selection.pore_mask)
        if mask.dtype.kind!='b' or mask.shape!=(len(xyz),): raise ValueError('Invalid pore mask')
        selected &= mask
    edge=selected[conns].all(axis=1)
    if selection.preset == 'pores_only': edge[:]=False
    if selection.periodic_throats is not None:
        periodic=np.asarray(selection.periodic_throats)
        if periodic.dtype.kind!='b' or periodic.shape != (len(conns),): raise ValueError('Invalid periodic mask')
        edge &= ~periodic
    return np.flatnonzero(selected),np.flatnonzero(edge)

def boundary_sheet_selection(snapshot, faces, *, sheet_axis=None, tolerance=1e-12, periodic_throats=None):
    """Select coordinate-boundary faces and optionally a central coordinate sheet.

    This is a geometric display preset, not an unstructured-surface detector.
    Caller chooses semantic axes; no geometry or physical network is modified.
    """
    xyz=snapshot.geometry.coords
    if not len(xyz) or tolerance<0: raise ValueError('Nonempty geometry and nonnegative tolerance required')
    mask=np.zeros(len(xyz),dtype=bool)
    for axis,side in faces:
        if axis not in (0,1,2) or side not in ('min','max'):raise ValueError('Invalid face')
        target=xyz[:,axis].min() if side=='min' else xyz[:,axis].max()
        mask |= np.abs(xyz[:,axis]-target)<=tolerance
    exterior=mask.copy()
    if sheet_axis is not None:
        if sheet_axis not in (0,1,2):raise ValueError('Invalid sheet axis')
        levels=np.unique(xyz[:,sheet_axis]);target=levels[len(levels)//2]
        mask |= np.abs(xyz[:,sheet_axis]-target)<=tolerance
    return Selection(periodic_throats=periodic_throats,pore_mask=mask,exterior_mask=exterior)


def visibility_preset(snapshot, preset, *, elevation=25.0, azimuth=-58.0, bounds=None,
                      sheet_axis=None, sheet_coordinate=None, section_width=None,
                      periodic_throats=None, tolerance=1e-12):
    """Classify structured coordinate layers for display, not physical BCs.

    Supported structured networks must form a complete Cartesian product of
    coordinate levels. For unstructured geometries use explicit Selection masks.
    A camera-facing original face has outward normal toward the camera. Newly
    exposed faces arise only where an explicit clipping bound cuts the domain.
    """
    xyz=np.asarray(snapshot.geometry.coords); n=len(xyz)
    if n==0 or tolerance<0: raise ValueError('Nonempty geometry and nonnegative tolerance required')
    levels=[np.unique(xyz[:,i]) for i in range(3)]
    if np.prod([len(x) for x in levels])!=n or len(np.unique(xyz,axis=0))!=n:
        raise ValueError('Visibility preset needs a structured Cartesian network; supply explicit masks for irregular geometry')
    lo=xyz.min(axis=0);hi=xyz.max(axis=0);varying=(hi-lo)>tolerance
    physical=np.zeros(n,bool);facing=np.zeros(n,bool);cut=np.zeros(n,bool);sheet=np.zeros(n,bool)
    el=np.deg2rad(elevation);az=np.deg2rad(azimuth); direction=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
    inside=np.ones(n,bool)
    if bounds is not None:
        b=np.asarray(bounds,float)
        if b.shape!=(3,2) or not np.isfinite(b).all() or np.any(b[:,0]>b[:,1]):raise ValueError('bounds must be finite (3,2)')
        inside=np.all((xyz>=b[:,0]-tolerance)&(xyz<=b[:,1]+tolerance),axis=1)
        if not inside.any():raise ValueError('Clipping excludes all pores')
    elif preset in ('open_cutaway','roi'):raise ValueError('Explicit bounds required')
    selected_coords=xyz[inside]
    for i in range(3):
        if not varying[i]:continue
        lower=np.abs(xyz[:,i]-lo[i])<=tolerance;upper=np.abs(xyz[:,i]-hi[i])<=tolerance
        physical |= lower|upper
        if abs(direction[i])>1e-12:facing |= upper if direction[i]>0 else lower
        if bounds is not None:
            sl=selected_coords[:,i].min();sh=selected_coords[:,i].max()
            if sl>lo[i]+tolerance:cut |= inside & (np.abs(xyz[:,i]-sl)<=tolerance)
            if sh<hi[i]-tolerance:cut |= inside & (np.abs(xyz[:,i]-sh)<=tolerance)
    if sheet_axis is not None:
        if sheet_axis not in (0,1,2):raise ValueError('Invalid sheet axis')
        target=levels[sheet_axis][len(levels[sheet_axis])//2] if sheet_coordinate is None else float(sheet_coordinate)
        if section_width is not None:
            if section_width<=0:raise ValueError('Section width must be positive')
            sheet=np.abs(xyz[:,sheet_axis]-target)<=section_width/2+tolerance
        else:sheet=np.abs(xyz[:,sheet_axis]-target)<=tolerance
        if not sheet.any():raise ValueError('Sheet selects no pore centers')
    if preset in ('complete','roi'):visible=inside
    elif preset=='camera_facing':visible=inside&facing
    elif preset in ('camera_sheet','pores_only'):
        if sheet_axis is None:raise ValueError('sheet_axis required')
        visible=inside&(facing|sheet)
    elif preset=='open_cutaway':visible=inside&(facing|cut|sheet)
    elif preset=='thin_section':
        if sheet_axis is None or section_width is None:raise ValueError('sheet_axis and section_width required')
        visible=inside&sheet
    else:raise ValueError('Unknown visibility preset')
    classes={'physical_exterior':physical,'camera_facing_exterior':facing&physical,
             'cutaway_surface':cut,'interior_sheet':sheet&~physical,
             'remaining_interior':~(physical|cut|sheet)}
    # Visibility classification affects opacity only; it is not a boundary condition.
    emphasized=visible&((facing&physical)|cut)
    return Selection(bounds=bounds,periodic_throats=periodic_throats,pore_mask=visible,
                     exterior_mask=emphasized,classifications=classes,preset=preset)
