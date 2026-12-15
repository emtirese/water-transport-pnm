"""Generic, solver-independent preparation and optional PyVista rendering."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import numpy as np
from .config import VisualizationConfig
from .geometry import Selection, select_entities
from .registry import default_registry
from .snapshot import Unavailable


def physical_throat_mesh(coords, conns, diameter, scale=1.0, sides=8):
    """Return cylinder vertices/faces in metres, in the same order as conns."""
    coords=np.asarray(coords,float); conns=np.asarray(conns,int); d=np.asarray(diameter,float)
    if d.shape!=(len(conns),) or not np.isfinite(d).all() or np.any(d<=0): raise ValueError('Physical throat diameters unavailable')
    if sides<3 or scale<=0: raise ValueError('Invalid tube settings')
    a=coords[conns[:,0]]; b=coords[conns[:,1]]; axis=b-a
    length=np.linalg.norm(axis,axis=1)
    if np.any(length<=0): raise ValueError('Zero length throat')
    axis=axis/length[:,None]
    ref=np.zeros_like(axis); ref[np.arange(len(axis)),np.argmin(np.abs(axis),axis=1)]=1
    u=np.cross(axis,ref);u/=np.linalg.norm(u,axis=1)[:,None];v=np.cross(axis,u)
    theta=np.arange(sides)*2*np.pi/sides
    radial=(u[:,None,:]*np.cos(theta)[None,:,None]+v[:,None,:]*np.sin(theta)[None,:,None])*(d[:,None,None]*scale/2)
    pts=np.concatenate((a[:,None,:]+radial,b[:,None,:]+radial),axis=1).reshape(-1,3)
    faces=[]
    for i in range(len(conns)):
        k=i*2*sides
        for j in range(sides):
            q=(j+1)%sides;faces.extend(((3,k+j,k+q,k+sides+q),(3,k+j,k+sides+q,k+sides+j)))
    return pts,np.asarray(faces,dtype=np.int64).reshape(-1,4)


def prepare_render_data(snapshot,field=None,selection=None,style=None,registry=None):
    cfg=style or VisualizationConfig();sel=selection or Selection();pids,tids=select_entities(snapshot,sel);g=snapshot.geometry
    if not len(pids): raise ValueError('Selection has no pores')
    value=None if field is None else snapshot.field(field);spec=None
    if isinstance(value,Unavailable): raise ValueError(value.reason+': '+str(field))
    if value is not None:
        r=registry or default_registry()
        try: spec=r.get(field)
        except KeyError as exc: raise ValueError('Field is not registered: '+str(field)) from exc
        if spec.association!=value.association or spec.unit!=value.unit or 'network' not in spec.methods or value.stage not in spec.stages:
            raise ValueError('Field metadata, association, units or stage do not match registry')
        if cfg.edge_coloring=='endpoint_mean' and (spec.value_kind!='continuous' or spec.physical_kind=='identifier'):
            raise ValueError('Endpoint means require a continuous scalar')
        ids=pids if value.association=='pore' else tids
        if not value.valid[ids].all(): raise ValueError('Selected field contains invalid values')
    if cfg.show_pores and (g.pore_diameter is None or not np.isfinite(g.pore_diameter[pids]).all() or np.any(g.pore_diameter[pids]<=0)):
        raise ValueError('Physical pore diameters unavailable')
    if cfg.show_throats and len(tids) and g.throat_diameter is None: raise ValueError('Physical throat diameters unavailable')
    if sel.exterior_mask is not None:
        ext=np.asarray(sel.exterior_mask)
        if ext.dtype.kind!='b' or ext.shape!=(len(g.coords),):raise ValueError('Invalid exterior mask')
    else: ext=np.zeros(len(g.coords),dtype=bool)
    if sel.classifications is not None:
        for name, mask in sel.classifications.items():
            candidate=np.asarray(mask)
            if candidate.dtype.kind!='b' or candidate.shape!=(len(g.coords),):raise ValueError('Invalid visibility classification: '+str(name))
    val=None if value is None else value.values[value.valid]
    limits=None
    if val is not None:
        if not len(val):raise ValueError('Field has no valid values')
        limits=tuple(cfg.color_limits) if cfg.color_limits is not None else (float(val.min()),float(val.max()))
        if spec.physical_kind=='signed_rate' and cfg.color_limits is None:
            z=max(abs(limits[0]),abs(limits[1]));limits=(-z,z)
        if limits[0]==limits[1]:limits=(limits[0]-1e-12,limits[1]+1e-12)
    manifest={'case':snapshot.metadata.get('case_id'),'stage':snapshot.metadata.get('stage'),'sources':dict(snapshot.metadata.get('sources',{})),
        'field':field,'original_property':None if spec is None else (value.source.rsplit(':',1)[-1] if ':' in value.source else spec.original_name),'display_name':None if spec is None else spec.display_name,
        'association':None if value is None else value.association,'unit':None if value is None else value.unit,
        'field_source':None if value is None else value.source,'value_kind':None if spec is None else spec.value_kind,
        'field_range':None if val is None else [float(val.min()),float(val.max())], 'limits':limits,
        'pore_ids':g.pore_ids[pids].tolist(),'throat_ids':g.throat_ids[tids].tolist(),
        'exterior_pore_ids':g.pore_ids[pids[ext[pids]]].tolist(),'edge_coloring':cfg.edge_coloring,
        'edge_derivation':'endpoint arithmetic mean (display only)' if value is not None and value.association=='pore' and cfg.edge_coloring=='endpoint_mean' else None,
        'pore_scale':cfg.pore_scale,'throat_scale':cfg.throat_scale,'throat_representation':'physical diameter cylinders',
        'clipping_bounds':None if sel.bounds is None else np.asarray(sel.bounds).tolist(),
        'visibility_preset':sel.preset, 'visibility_classes':({} if sel.classifications is None else {name:g.pore_ids[pids[np.asarray(mask,dtype=bool)[pids]]].tolist() for name,mask in sel.classifications.items()}),
        'periodic_omission':sel.periodic_throats is not None, 'periodic_throat_ids':([] if sel.periodic_throats is None else g.throat_ids[np.asarray(sel.periodic_throats)].tolist()), 'config':asdict(cfg)}
    return {'pore_indices':pids,'throat_indices':tids,'exterior':ext,'field':value,'spec':spec,'limits':limits,'manifest':manifest}


def render_network(snapshot,field=None,selection=None,style=None,registry=None):
    try: import pyvista as pv
    except ImportError as exc: raise ImportError('3D rendering requires optional pyvista and vtk packages') from exc
    cfg=style or VisualizationConfig();data=prepare_render_data(snapshot,field,selection,cfg,registry)
    pids=data['pore_indices'];tids=data['throat_indices'];g=snapshot.geometry;values=data['field'];spec=data['spec'];ext=data['exterior'];clim=data['limits']
    cmap=cfg.colormap or (spec.colormap if spec is not None else 'coolwarm')
    if cmap=='rh':
        from .style import rh_scale
        cmap,_=rh_scale(values.values[values.valid],clim)
    categories=None; render_values=None
    if spec is not None and spec.value_kind in ('categorical','boolean'):
        from matplotlib.colors import ListedColormap
        categories=np.unique(values.values[values.valid]); render_values=np.searchsorted(categories,values.values)
        palette=['#4477aa','#ee6677','#228833','#ccbb44','#66ccee','#aa3377','#bbbbbb']
        
        if len(categories)>len(palette):
            from matplotlib import colormaps
            cmap=colormaps['turbo'].resampled(len(categories))
        else: cmap=ListedColormap(palette[:len(categories)])
        clim=(-0.5,len(categories)-0.5)
        data['manifest']['categories']=[x.item() for x in categories]
    elif values is not None: render_values=values.values
    plot=pv.Plotter(off_screen=True,window_size=cfg.window_size,lighting='light kit');plot.set_background(cfg.background)
    try:
        for outside in (False,True):
            ids=pids[ext[pids]==outside]
            if cfg.show_pores and len(ids):
                cloud=pv.PolyData(g.coords[ids]); cloud['radius']=g.pore_diameter[ids]*cfg.pore_scale/2
                if values is not None and values.association=='pore':cloud['field']=render_values[ids]
                glyph=cloud.glyph(orient=False,scale='radius',geom=pv.Sphere(radius=1,theta_resolution=20,phi_resolution=16))
                kw=dict(smooth_shading=True,ambient=.38,diffuse=.68,specular=.16,specular_power=24,opacity=cfg.pore_opacity if outside else cfg.interior_pore_opacity)
                if values is not None and values.association=='pore':kw.update(scalars='field',cmap=cmap,clim=clim,show_scalar_bar=cfg.show_scalar_bar and (outside or not np.any(ext[pids])),scalar_bar_args={'title':spec.display_name+' ['+values.unit+']','fmt':'%.3g'},categories=False)
                else:kw.update(color='#92b1c8',show_scalar_bar=False)
                if categories is not None and 'scalars' in kw:
                    kw['annotations']={float(i):str(x.item()) for i,x in enumerate(categories)}
                    kw['scalar_bar_args']['n_labels']=0
                plot.add_mesh(glyph,**kw)
            if cfg.show_throats and len(tids):
                is_external=ext[g.conns[tids]].all(axis=1); sub=tids[is_external==outside]
                if len(sub):
                    pts,faces=physical_throat_mesh(g.coords,g.conns[sub],g.throat_diameter[sub],cfg.throat_scale,cfg.throat_sides)
                    mesh=pv.PolyData(pts,faces.ravel()); kw=dict(opacity=cfg.throat_opacity if outside else cfg.interior_throat_opacity,smooth_shading=True)
                    scalar=None
                    if values is not None and values.association=='throat':scalar=render_values[sub]
                    elif values is not None and cfg.edge_coloring=='endpoint_mean':scalar=values.values[g.conns[sub]].mean(axis=1)
                    if scalar is not None:
                        mesh.cell_data['field']=np.repeat(scalar,2*cfg.throat_sides)
                        kw.update(scalars='field',cmap=cmap,clim=clim,show_scalar_bar=cfg.show_scalar_bar and (outside or not np.any(ext[pids])) and values.association=='throat',scalar_bar_args={'title':spec.display_name+' ['+values.unit+']','fmt':'%.3g'},categories=False)
                    else: kw.update(color='#536476',show_scalar_bar=False)
                    if categories is not None and 'scalars' in kw:
                        kw['annotations']={float(i):str(x.item()) for i,x in enumerate(categories)}
                        kw['scalar_bar_args']['n_labels']=0
                    plot.add_mesh(mesh,**kw)
        framing=g.coords if cfg.frame_full_geometry else g.coords[pids]
        center=(framing.min(axis=0)+framing.max(axis=0))/2;span=max(float(np.ptp(framing,axis=0).max()),1e-12)
        el=np.deg2rad(cfg.elevation);az=np.deg2rad(cfg.azimuth);direction=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
        up=(0,1,0) if abs(direction[2]) > .99 else (0,0,1)
        plot.camera_position=[center+3*span*direction,center,up]
        if cfg.orthographic: plot.enable_parallel_projection()
        if cfg.show_orientation_axes: plot.add_axes()
        if cfg.frame_full_geometry:
            lo=framing.min(axis=0);hi=framing.max(axis=0);margin=max(float(np.ptp(framing,axis=0).max())*.02,1e-15)
            plot.reset_camera(bounds=(lo[0]-margin,hi[0]+margin,lo[1]-margin,hi[1]+margin,lo[2]-margin,hi[2]+margin))
        else: plot.reset_camera()
        if cfg.anti_aliasing: plot.enable_anti_aliasing('ssaa')
        img=plot.screenshot(return_img=True)
        data['manifest']['camera_position']=[list(x) for x in plot.camera_position]
        data['manifest']['parallel_scale']=float(plot.camera.parallel_scale)
        data['manifest']['pyvista_version']=pv.__version__
        data['manifest']['vtk_version']='.'.join(map(str,pv.vtk_version_info))
        package=Path(__file__).parent
        data['manifest']['renderer_source_sha256']={name:hashlib.sha256((package/name).read_bytes()).hexdigest() for name in ('network_3d.py','config.py','geometry.py','style.py','registry.py','snapshot.py')}
        data['manifest']['colormap']=cfg.colormap or (spec.colormap if spec else None)
        return img,data['manifest']
    finally: plot.close()
