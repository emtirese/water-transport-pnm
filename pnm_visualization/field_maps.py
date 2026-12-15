"""Pore-associated planar maps; cell extents are visualization reconstructions."""
from dataclasses import dataclass
import numpy as np
from .snapshot import Unavailable
from .registry import default_registry
from .style import rh_scale


@dataclass(frozen=True)
class MapSelection:
    plane: str
    position_m: float | None = None
    normalized_position: float | None = None
    surface: str | None = None
    through_plane_axis: str | None = None
    top_direction: int | None = None
    thickness_m: float = 0.0
    pore_mask: object = None
    bounds_m: object = None
    region: str | None = None
    grid_axes_m: object = None
    throat_mask: object = None
    periodic_throats: object = None
    throat_selection: str = 'centers'
    tolerance_m: float = 0.0
    show_pores: bool = False


def _edges(c):
    c = np.asarray(c, float)
    if len(c) < 2:
        raise ValueError('Cell reconstruction requires at least two centers along each displayed axis')
    m = (c[:-1] + c[1:]) / 2
    return np.r_[c[0] - (m[0] - c[0]), m, c[-1] + (c[-1] - m[-1])]


def prepare_field_map(snapshot, field_id, selection, registry=None, method='cells'):
    """Select one actual coordinate layer; never average layers or interpolate.

    ``cells`` is allowed only for a Cartesian product in the original network;
    holes caused by an explicit selection remain masked. For irregular networks
    choose ``scatter`` and supply an explicit pore mask.
    """
    registry = registry or default_registry()
    spec = registry.get(field_id)
    field = snapshot.field(field_id)
    if isinstance(field, Unavailable): raise ValueError('Field unavailable: ' + field_id)
    if field.association == 'throat':
        return _prepare_throat_map(snapshot, field_id, selection, registry, method)
    if field.association != 'pore' or spec.association != 'pore': raise ValueError('Maps require a pore-associated field')
    if selection.throat_mask is not None or selection.periodic_throats is not None:
        raise ValueError('Throat masks apply only to throat-associated maps')
    if field.unit != spec.unit or field.stage not in spec.stages or 'maps' not in spec.methods:
        raise ValueError('Field metadata, stage, or registered map operation incompatible')
    plane = selection.plane.lower()
    if plane not in ('xy', 'xz', 'yz'): raise ValueError('Plane must be xy, xz, or yz')
    dims = ['xyz'.index(c) for c in plane]
    normal = ({0, 1, 2} - set(dims)).pop()
    xyz = snapshot.geometry.coords
    axes = [np.unique(xyz[:, i]) for i in range(3)]
    full_grid = np.prod([len(a) for a in axes]) == len(xyz) and len(np.unique(xyz, axis=0)) == len(xyz)
    if selection.grid_axes_m is not None:
        if len(selection.grid_axes_m) != 3: raise ValueError('Expected three explicit grid axes')
        grid = [np.asarray(a, float) for a in selection.grid_axes_m]
        if any(a.ndim != 1 or len(a) == 0 or not np.isfinite(a).all() or np.any(np.diff(a) <= 0) for a in grid):
            raise ValueError('Explicit grid axes must be finite and strictly increasing')
        if len(np.unique(xyz, axis=0)) != len(xyz) or any(not np.isin(xyz[:, i], grid[i]).all() for i in range(3)):
            raise ValueError('Network coordinates do not match explicit grid')
        axes = grid; full_grid = True
    if method not in ('cells', 'scatter'): raise ValueError('Method must be cells or scatter')
    if not full_grid and (method != 'scatter' or selection.pore_mask is None):
        raise ValueError('Irregular geometry requires scatter and an explicit pore mask')
    if sum(x is not None for x in (selection.position_m, selection.normalized_position, selection.surface)) != 1:
        raise ValueError('Specify exactly one position, normalized position, or min/max surface')
    if selection.thickness_m < 0: raise ValueError('Thickness must be nonnegative')
    levels = axes[normal]
    if selection.surface is not None:
        surface = selection.surface
        if surface in ('top', 'bottom'):
            if selection.through_plane_axis != 'xyz'[normal] or selection.top_direction not in (-1, 1):
                raise ValueError('Physical top/bottom requires matching through-plane axis and top direction (+1 or -1)')
            surface = 'max' if (surface == 'top') == (selection.top_direction == 1) else 'min'
        if surface not in ('min', 'max'): raise ValueError('Surface must be min, max, top, or bottom')
        requested = levels[0] if surface == 'min' else levels[-1]
    elif selection.normalized_position is not None:
        if not 0 <= selection.normalized_position <= 1: raise ValueError('Normalized position outside [0,1]')
        requested = levels[0] + selection.normalized_position * (levels[-1] - levels[0])
    else: requested = float(selection.position_m)
    if not np.isfinite(requested) or requested < levels[0] or requested > levels[-1]: raise ValueError('Requested section outside geometry')
    if selection.thickness_m:
        chosen = levels[np.abs(levels - requested) <= selection.thickness_m / 2]
        if len(chosen) != 1: raise ValueError('Section must select exactly one layer; multilayer aggregation is not defined')
        actual = chosen[0]
    else: actual = levels[np.argmin(np.abs(levels - requested))]
    mask = xyz[:, normal] == actual
    if selection.region is not None:
        regions = snapshot.metadata.get('region_masks', {})
        if selection.region not in regions: raise ValueError('Unknown physical region: ' + selection.region)
        region = np.asarray(regions[selection.region])
        if region.dtype.kind != 'b' or region.shape != mask.shape: raise ValueError('Invalid physical region mask')
        mask &= region
    if selection.pore_mask is not None:
        pm = np.asarray(selection.pore_mask)
        if pm.dtype.kind != 'b' or pm.shape != mask.shape: raise ValueError('Invalid pore mask')
        mask &= pm
    if selection.bounds_m is not None:
        b = np.asarray(selection.bounds_m, float)
        if b.shape != (3, 2) or np.any(b[:, 0] > b[:, 1]): raise ValueError('Expected ordered (3,2) bounds')
        mask &= np.all((xyz >= b[:, 0]) & (xyz <= b[:, 1]), axis=1)
    if not mask.any(): raise ValueError('No pores selected')
    ids = np.flatnonzero(mask)
    result = {'ids': snapshot.geometry.pore_ids[ids], 'indices': ids, 'coords_m': xyz[ids][:, dims],
              'values': field.values[ids], 'valid': field.valid[ids], 'plane': plane,
              'normal_axis': 'xyz'[normal], 'requested_position_m': float(requested),
              'actual_position_m': float(actual), 'requested_thickness_m': float(selection.thickness_m),
              'actual_thickness_m': 0.0, 'field_id': field_id, 'unit': field.unit,
              'stage': field.stage, 'source': field.source, 'method': method,
              'surface': selection.surface, 'normalized_position': selection.normalized_position,
              'bounds_m': selection.bounds_m, 'region': selection.region,
              'cell_note': 'Midpoint visualization cells, not physical pore volumes', 'value_kind': spec.value_kind}
    if method == 'cells':
        u, v = axes[dims[0]], axes[dims[1]]
        data = np.ma.masked_all((len(v), len(u)), dtype=field.values.dtype)
        ii = np.searchsorted(u, xyz[ids, dims[0]]); jj = np.searchsorted(v, xyz[ids, dims[1]])
        data[jj, ii] = np.ma.array(field.values[ids], mask=~field.valid[ids])
        result.update({'grid': data, 'x_edges_m': _edges(u), 'y_edges_m': _edges(v)})
    return result


def plot_field_map(snapshot, field_id, selection, registry=None, method='cells', limits=None, ax=None):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
    registry = registry or default_registry(); spec = registry.get(field_id)
    data = prepare_field_map(snapshot, field_id, selection, registry, method)
    valid = data['values'][data['valid']]
    if not len(valid): raise ValueError('No valid selected values')
    if spec.value_kind in ('categorical', 'boolean'):
        categories = np.unique(snapshot.field(field_id).values[snapshot.field(field_id).valid])
        cmap = ListedColormap(plt.get_cmap('tab20')(np.linspace(0, 1, max(2, len(categories)))))
        bounds = np.r_[categories[0]-.5, (categories[:-1]+categories[1:])/2, categories[-1]+.5]
        norm = BoundaryNorm(bounds, cmap.N); ticks = categories
    else:
        lo, hi = limits if limits is not None else (float(valid.min()), float(valid.max()))
        if limits is None and spec.physical_kind == 'signed_rate':
            extent=max(abs(lo),abs(hi)); lo,hi=-extent,extent
        if hi <= lo: hi = lo + max(1e-12, abs(lo)*1e-12)
        if spec.colormap == 'rh': cmap, norm = rh_scale(valid, (lo, hi))
        else: cmap, norm = plt.get_cmap(spec.colormap), Normalize(lo, hi)
        ticks = None
    if ax is None: fig, ax = plt.subplots()
    else: fig = ax.figure
    if data.get('association') == 'throat':
        from matplotlib.collections import LineCollection
        good = data['valid']
        if data['representation'] == 'projected_segments':
            artist = LineCollection(data['endpoints_m'][good][:,:,data['dims']]*1e6, cmap=cmap, norm=norm, linewidths=2)
            artist.set_array(data['values'][good].astype(float)); ax.add_collection(artist); ax.autoscale_view()
        else:
            artist = ax.scatter(data['coords_m'][good,0]*1e6, data['coords_m'][good,1]*1e6, c=data['values'][good], cmap=cmap, norm=norm)
        if selection.show_pores:
            xyz = snapshot.geometry.coords[:, data['dims']]*1e6
            ax.scatter(xyz[:,0],xyz[:,1],s=5,color='0.7',alpha=.4,zorder=0)
    elif method == 'cells':
        artist = ax.pcolormesh(data['x_edges_m']*1e6, data['y_edges_m']*1e6, data['grid'], cmap=cmap, norm=norm, shading='flat')
    else:
        good = data['valid']; artist = ax.scatter(data['coords_m'][good,0]*1e6, data['coords_m'][good,1]*1e6, c=data['values'][good], cmap=cmap, norm=norm)
    ax.set_aspect('equal'); ax.set_xlabel(f'{data["plane"][0]} [µm]'); ax.set_ylabel(f'{data["plane"][1]} [µm]')
    cb = fig.colorbar(artist, ax=ax, ticks=ticks); cb.set_label(f'{spec.display_name} [{spec.unit}]')
    if spec.colormap == 'rh' and norm.vmin < 1 < norm.vmax:
        cb.set_ticks(sorted(set([float(t) for t in cb.get_ticks() if norm.vmin <= t <= norm.vmax] + [1.])))
    data['limits'] = [float(norm.vmin), float(norm.vmax)]
    return fig, ax, data


def map_configuration(selection, field_id, method, limits=None):
    """Return a JSON-compatible configuration preserving masks and selection intent."""
    from dataclasses import fields
    def plain(v):
        if isinstance(v,np.ndarray): return v.tolist()
        if isinstance(v,np.generic): return v.item()
        if isinstance(v,(list,tuple)): return [plain(x) for x in v]
        return v
    result={}
    for f in fields(selection):
        v=getattr(selection,f.name)
        result[f.name]=plain(v)
    return {'selection':result,'field_id':field_id,'method':method,'limits':list(limits) if limits is not None else None}


def selection_from_configuration(configuration):
    """Recreate the exact selection, including masks, from exported JSON."""
    return MapSelection(**configuration['selection'])


def map_metadata(snapshot, field_id, selection, data, *, registry=None, figure=None, dpi=300):
    """Build JSON-compatible provenance; data files and masks retain their identity."""
    import hashlib, platform
    import matplotlib
    spec=(registry or default_registry()).get(field_id)
    cfg=map_configuration(selection,field_id,data['method'],data.get('limits'))
    hashes={}
    for key in ('pore_mask','throat_mask','periodic_throats'):
        value=getattr(selection,key)
        if value is not None: hashes[key]=hashlib.sha256(np.asarray(value,dtype=np.bool_).tobytes()).hexdigest()
    return {'case':snapshot.metadata.get('case_id'),'stage':snapshot.metadata.get('stage'),
            'sources':dict(snapshot.metadata.get('sources',{})),'field_id':field_id,'original_property':spec.original_name,
            'field_source':data['source'],'association':spec.association,'unit':data['unit'],
            'configuration':cfg,'mask_sha256':hashes,'selected_ids':data['ids'].tolist(),
            'requested_position_m':data['requested_position_m'],'actual_position_m':data['actual_position_m'],
            'actual_thickness_m':data['actual_thickness_m'],'coordinate_orientation':data['plane'],
            'coordinate_unit':'µm','construction':data.get('representation',data.get('cell_note')),
            'colormap':'tab20' if spec.value_kind in ('categorical','boolean') else spec.colormap,
            'limits':data.get('limits'),'invalid_values':'masked and omitted',
            'figure_size_inches':list(map(float,figure.get_size_inches())) if figure is not None else None,
            'dpi':dpi,'software':{'python':platform.python_version(),'numpy':np.__version__,'matplotlib':matplotlib.__version__}}


def _prepare_throat_map(snapshot, field_id, selection, registry, method):
    """Use actual endpoints; centers/endpoints are slab tests, intersections are plane tests.

    Center and intersection modes draw point markers. Endpoints and explicit
    modes draw projected segments and are labelled as projections in metadata.
    Periodic seam throats are omitted when the verified mask is provided.
    """
    spec=registry.get(field_id); field=snapshot.field(field_id); g=snapshot.geometry
    if spec.association != 'throat' or field.unit != spec.unit or field.stage not in spec.stages or 'maps' not in spec.methods:
        raise ValueError('Field association, unit, stage, or registered map operation incompatible')
    if method not in ('segments','scatter'): raise ValueError('Throat maps require segments or scatter')
    plane=selection.plane.lower()
    if plane not in ('xy','xz','yz'): raise ValueError('Plane must be xy, xz, or yz')
    dims=['xyz'.index(c) for c in plane]; normal=({0,1,2}-set(dims)).pop()
    if not len(g.conns): raise ValueError('No throats in geometry')
    end=g.coords[g.conns]; center=end.mean(axis=1); n=len(end)
    mode=selection.throat_selection
    if mode not in ('centers','endpoints','intersects','explicit'): raise ValueError('Unknown throat selection')
    tol=float(selection.tolerance_m); width=float(selection.thickness_m)
    if not np.isfinite(tol) or tol<0 or not np.isfinite(width) or width<0: raise ValueError('Nonnegative finite thickness and tolerance required')
    if mode == 'explicit':
        if selection.throat_mask is None: raise ValueError('Explicit selection requires a throat mask')
        if any(x is not None for x in (selection.position_m,selection.normalized_position,selection.surface)):
            raise ValueError('Explicit selection does not use a plane position')
        requested=actual=None; mask=np.ones(n,bool)
    else:
        if sum(x is not None for x in (selection.position_m,selection.normalized_position,selection.surface)) != 1:
            raise ValueError('Specify exactly one plane position')
        lo=float(g.coords[:,normal].min()); hi=float(g.coords[:,normal].max())
        if selection.surface is not None:
            side=selection.surface
            if side in ('top','bottom'):
                if selection.through_plane_axis != 'xyz'[normal] or selection.top_direction not in (-1,1): raise ValueError('Explicit physical orientation required')
                side='max' if (side=='top') == (selection.top_direction==1) else 'min'
            if side not in ('min','max'): raise ValueError('Unknown surface')
            requested=lo if side=='min' else hi
        elif selection.normalized_position is not None:
            if not 0<=selection.normalized_position<=1: raise ValueError('Normalized position outside [0,1]')
            requested=lo+selection.normalized_position*(hi-lo)
        else: requested=float(selection.position_m)
        if not np.isfinite(requested) or requested<lo or requested>hi: raise ValueError('Requested section outside geometry')
        actual=requested; distances=end[:,:,normal]-actual
        if mode=='centers': mask=np.abs(center[:,normal]-actual)<=width/2+tol
        elif mode=='endpoints': mask=np.all(np.abs(distances)<=width/2+tol,axis=1)
        else:
            if width: raise ValueError('Intersection selection is a plane; thickness must be zero')
            mask=(distances.min(axis=1)<=tol)&(distances.max(axis=1)>=-tol)
    if selection.throat_mask is not None:
        m=np.asarray(selection.throat_mask)
        if m.dtype.kind!='b' or m.shape!=(n,): raise ValueError('Invalid throat mask')
        mask &= m
    if selection.periodic_throats is not None:
        p=np.asarray(selection.periodic_throats)
        if p.dtype.kind!='b' or p.shape!=(n,): raise ValueError('Invalid periodic mask')
        mask &= ~p
    if selection.pore_mask is not None:
        p=np.asarray(selection.pore_mask)
        if p.dtype.kind!='b' or p.shape!=(len(g.coords),): raise ValueError('Invalid pore mask')
        mask &= p[g.conns].all(axis=1)
    if selection.region is not None:
        regions=snapshot.metadata.get('throat_region_masks',{})
        if selection.region not in regions: raise ValueError('Unknown throat region: '+selection.region)
        p=np.asarray(regions[selection.region])
        if p.dtype.kind!='b' or p.shape!=(n,): raise ValueError('Invalid throat region mask')
        mask &= p
    if selection.bounds_m is not None:
        b=np.asarray(selection.bounds_m,float)
        if b.shape!=(3,2) or not np.isfinite(b).all() or np.any(b[:,0]>b[:,1]): raise ValueError('Expected finite ordered (3,2) bounds')
        mask &= np.all((center>=b[:,0])&(center<=b[:,1]),axis=1)
    idx=np.flatnonzero(mask)
    if not len(idx): raise ValueError('No throats selected')
    points=center[idx].copy()
    if mode=='intersects':
        a=end[idx,0]; delta=end[idx,1]-a; denom=delta[:,normal]
        t=np.full(len(idx),.5); nonzero=denom!=0
        t[nonzero]=np.clip((actual-a[nonzero,normal])/denom[nonzero],0,1)
        points=a+t[:,None]*delta
    representation='projected_segments' if mode in ('endpoints','explicit') and method=='segments' else ('plane_intersection_markers' if mode=='intersects' else 'throat_center_markers')
    return {'association':'throat','ids':g.throat_ids[idx],'indices':idx,'values':field.values[idx],
            'valid':field.valid[idx],'coords_m':points[:,dims], 'endpoints_m':end[idx], 'endpoint_ids':g.pore_ids[g.conns[idx]],
            'dims':dims,'plane':plane,'normal_axis':'xyz'[normal],'requested_position_m':requested,'actual_position_m':actual,
            'requested_thickness_m':width,'actual_thickness_m':width,'field_id':field_id,'unit':field.unit,'stage':field.stage,
            'source':field.source,'method':method,'representation':representation,'throat_selection':mode,'value_kind':spec.value_kind}
