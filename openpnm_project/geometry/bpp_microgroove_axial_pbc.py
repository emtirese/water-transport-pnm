"""GDL-only minimum-image x seam on a frozen A840 microstructure."""
import numpy as np
import openpnm as op
from .bpp_microgroove_transport_properties import clone_network

MODES=('no_flux','periodic','compare')


def minimum_image_displacements(network):
    delta=network.coords[network.conns[:,1]]-network.coords[network.conns[:,0]]
    seam=np.asarray(network.get('throat.periodic_x',np.zeros(network.Nt,bool)),bool)
    delta[seam,0]-=840e-6*np.rint(delta[seam,0]/840e-6)
    return delta


def wrapped_spacing(network):
    return np.linalg.norm(minimum_image_displacements(network),axis=1)


def install_wrapped_spacing(network):
    network.add_model(propname='throat.spacing',model=wrapped_spacing)


def pair_x_faces(pn):
    xyz=pn.coords
    xs=np.unique(xyz[:,0])
    if len(xs)!=21:raise ValueError('A840 requires 21 x layers')
    left=np.flatnonzero(np.isclose(xyz[:,0],xs[0],rtol=0,atol=1e-15))
    right=np.flatnonzero(np.isclose(xyz[:,0],xs[-1],rtol=0,atol=1e-15))
    left=left[np.lexsort((xyz[left,2],xyz[left,1]))]
    right=right[np.lexsort((xyz[right,2],xyz[right,1]))]
    if len(left)!=240 or len(right)!=240:raise ValueError('Expected 240 pores on each x face')
    np.testing.assert_array_equal(xyz[left,1:],xyz[right,1:])
    return np.column_stack((right,left))


def axial_boundary_bundle(flat,mode='no_flux'):
    """Fresh frozen-size snapshot; never draw new pore sizes or mutate flat."""
    if mode not in MODES[:2]:raise ValueError('Connectivity mode must be no_flux or periodic')
    pn=clone_network(flat['network']);result={**flat,'network':pn,'axial_bc_mode':mode}
    existing=np.asarray(pn.get('throat.periodic_x',np.zeros(pn.Nt,bool)),bool)
    if existing.any():
        if mode!='periodic' or existing.sum()!=240:raise ValueError('Incompatible existing seam')
        install_wrapped_spacing(pn)
        return result
    pn['throat.periodic_x']=False
    if mode=='no_flux':return result
    if pn.Np!=5040 or pn.Nt!=14082:raise ValueError('Expected the original A840 GDL before extension')
    before={k:v.copy() for k,v in pn.items()}
    pairs=pair_x_faces(pn);old=pn.Nt
    if set(map(tuple,np.sort(pairs,axis=1))) & set(map(tuple,np.sort(pn.conns,axis=1))):
        raise ValueError('Duplicate seam connection')
    op.topotools.extend(pn,conns=pairs)
    seam=np.arange(pn.Nt)>=old
    pn['throat.periodic_x']=seam
    install_wrapped_spacing(pn)
    # Reuse installed native models, but evaluate only endpoint-derived throat
    # properties. No pore model or RNG is regenerated on this frozen network.
    for key,spec in op.models.collections.geometry.spheres_and_cylinders.items():
        if not key.startswith('throat.'):continue
        value=np.asarray(spec['model'](pn,**{k:v for k,v in spec.items() if k!='model'}))
        pn[key][seam]=value[seam]
    pn['throat.conduit_lengths']=op.models.geometry.conduit_lengths.spheres_and_cylinders(pn)
    np.testing.assert_allclose(pn['throat.conduit_lengths'][seam].sum(axis=1),40e-6,rtol=1e-12,atol=1e-15)
    np.testing.assert_allclose(pn['throat.diameter'][seam],.5*np.min(pn['pore.diameter'][pairs],axis=1),rtol=0,atol=0)
    for key,value in before.items():
        if key=='throat.periodic_x':continue
        np.testing.assert_array_equal(pn[key][:len(value)],value)
    if len(np.unique(np.sort(pn.conns,axis=1),axis=0))!=pn.Nt:raise ValueError('Duplicate network connections')
    return result


def verify_grooves_inside(bundle):
    for groove in bundle['microgrooves'].get('grooves',[]):
        xs=np.array(groove['polygon_xy_m'])[:,0]
        if not (np.all(xs>0) and np.all(xs<840e-6)):
            raise ValueError('Groove intersects x cut; groove-PBC is not supported in this study')
