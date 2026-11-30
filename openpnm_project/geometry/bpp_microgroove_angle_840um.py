"""Isolated inclined polygon cavities; no transport solves or model tuning."""
from copy import deepcopy
import numpy as np
import openpnm as op
from .gdl_groove_interface import structured_top_control_areas


def clip(poly, axis, value, lower):
    """Sutherland-Hodgman clipping against one axis-aligned half-plane."""
    out=[]
    for a,b in zip(poly, np.roll(poly,-1,axis=0)):
        ia=(a[axis]>=value) if lower else (a[axis]<=value)
        ib=(b[axis]>=value) if lower else (b[axis]<=value)
        if ia:out.append(a)
        if ia != ib:
            out.append(a+(b-a)*(value-a[axis])/(b[axis]-a[axis]))
    return np.asarray(out).reshape(-1,2)


def intersection(poly, box):
    p=np.asarray(poly,float)
    for axis,value,lower in ((0,box[0],True),(0,box[1],False),(1,box[2],True),(1,box[3],False)):
        if not len(p):break
        p=clip(p,axis,value,lower)
    return p


def area_centroid(poly):
    if len(poly)<3:return 0.,np.zeros(2)
    p=np.asarray(poly);q=np.roll(p,-1,axis=0)
    cross=p[:,0]*q[:,1]-q[:,0]*p[:,1];signed=cross.sum()/2
    if abs(signed)<1e-25:return 0.,np.zeros(2)
    return abs(float(signed)),np.sum((p+q)*cross[:,None],axis=0)/(6*signed)


def augment(flat, angle, config):
    old=flat['network'];np0,nt0=old.Np,old.Nt
    geom=flat['meta']['geometry'];z=geom['gdl_thickness_m'];y0=geom['channel_left_width_m'];y1=y0+geom['rib_width_m']
    theta=np.deg2rad(angle);sin=np.sin(theta);cot=np.cos(theta)/sin
    mouth_width=config['normal_width_45_m']/np.sin(np.pi/4)
    w=mouth_width*sin;h=config['depth_m'];length=(y1-y0)/sin
    n=int(np.ceil(np.nextafter(length/config['segment_target_m'],-np.inf)))
    ids,boxes=structured_top_control_areas(flat)
    total=(boxes[:,1]-boxes[:,0])*(boxes[:,3]-boxes[:,2]);rib=np.maximum(0,np.minimum(boxes[:,3],y1)-np.maximum(boxes[:,2],y0))*(boxes[:,1]-boxes[:,0])
    mapping={'surface_pore_ids':ids,'control_bounds_xy_m':boxes,'area_total_m2':total,'area_channel_m2':total-rib,'area_groove_m2':np.zeros(len(ids)),'connections':[]}
    grooves=[];segments=[];mouths=[];connections=[]
    for gid,xc in enumerate(config['midline_x_m']):
        def polygon(a,b):
            xa=xc+(a-(y0+y1)/2)*cot;xb=xc+(b-(y0+y1)/2)*cot
            return np.array([[xa-mouth_width/2,a],[xa+mouth_width/2,a],[xb+mouth_width/2,b],[xb-mouth_width/2,b]])
        footprint=polygon(y0,y1)
        if footprint[:,0].min()<0 or footprint[:,0].max()>config['domain_x_m']:raise ValueError('Cavity exceeds domain')
        g={'groove_id':gid,'width_m':w,'depth_m':h,'length_m':length,'z_bottom_m':z,'z_center_m':z+h/2,'z_roof_m':z+h,'segment_count':n,'angle_deg':angle,'polygon_xy_m':footprint.tolist()}
        grooves.append(g);chain=[]
        edges=np.linspace(y0,y1,n+1)
        for j,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
            poly=polygon(a,b);area,center=area_centroid(poly);pid=np0+len(segments);chain.append(pid)
            seg={'pore_id':pid,'groove_id':gid,'segment_index':j,'coords_m':[center[0],center[1],z+h/2],'polygon_xy_m':poly.tolist(),'segment_length_m':(b-a)/sin,'volume_m3':area*h,'roof_area_m2':area,'sidewalls_area_m2':2*h*(b-a)/sin,'gdl_facing_area_m2':area}
            segments.append(seg)
            for k,box in enumerate(boxes):
                if box[1]<=poly[:,0].min() or box[0]>=poly[:,0].max() or box[3]<=a or box[2]>=b:continue
                cut=intersection(poly,box);overlap,c=area_centroid(cut)
                if overlap<=1e-24:continue
                mapping['area_groove_m2'][k]+=overlap
                mapping['connections'].append({'gdl_pore_id':int(ids[k]),'groove_pore_id':pid,'groove_id':gid,'segment_index':j,'overlap_area_m2':overlap,'overlap_centroid_xy_m':c.tolist(),'overlap_polygon_xy_m':cut.tolist(),'overlap_bounds_xy_m':[cut[:,0].min(),cut[:,0].max(),cut[:,1].min(),cut[:,1].max()]})
        for i,j in zip(chain[:-1],chain[1:]):connections.append({'pore_i':i,'pore_j':j,'kind':'groove_axial','groove_id':gid})
        for side,y,endpoint in (('left',y0,chain[0]),('right',y1,chain[-1])):
            mouths.append({'groove_id':gid,'channel_region':'channel_'+side,'mouth_id':f'{gid}_{side}','coords_m':[xc+(y-(y0+y1)/2)*cot,y,z+h/2],'opening_area_m2':mouth_width*h,'normal_axial_area_m2':w*h,'terminal_pore_id':endpoint,'storage_volume_m3':0.})
    for i,m in enumerate(mouths):
        m['pore_id']=np0+len(segments)+i
        connections.append({'pore_i':m['terminal_pore_id'],'pore_j':m['pore_id'],'kind':'groove_channel_mouth','groove_id':m['groove_id']})
    for row in mapping['connections']:
        row['throat_id']=nt0+len(connections)
        connections.append({'pore_i':row['gdl_pore_id'],'pore_j':row['groove_pore_id'],'kind':'gdl_groove_interface','groove_id':row['groove_id']})
    for i,c in enumerate(connections):c['throat_id']=nt0+i
    mapping['area_flat_rib_m2']=rib-mapping['area_groove_m2']
    if np.min(mapping['area_flat_rib_m2']) < -1e-20:raise ValueError('Double-counted overlap')
    mapping['area_flat_rib_m2']=np.maximum(0,mapping['area_flat_rib_m2'])
    np.testing.assert_allclose(mapping['area_groove_m2'].sum(),2*mouth_width*(y1-y0),rtol=1e-10,atol=1e-20)
    pn=op.network.Network(coords=old.coords.copy(),conns=old.conns.copy())
    for k in old.keys():pn[k]=old[k].copy()
    op.topotools.extend(pn,coords=[s['coords_m'] for s in segments+mouths])
    op.topotools.extend(pn,conns=[[c['pore_i'],c['pore_j']] for c in connections])
    pn['pore.gdl']=np.arange(pn.Np)<np0;pn['throat.gdl']=np.arange(pn.Nt)<nt0
    pn['pore.microgroove']=False;pn['pore.microgroove'][np0:np0+len(segments)]=True
    pn['pore.channel_mouth']=False;pn['pore.channel_mouth'][np0+len(segments):]=True
    for side in ('left','right'):
        pn['pore.groove_mouth_'+side]=False
        pn['pore.groove_mouth_'+side][[m['pore_id'] for m in mouths if m['channel_region']=='channel_'+side]]=True
    for kind in ('groove_axial','groove_channel_mouth','gdl_groove_interface'):
        pn['throat.'+kind]=False;pn['throat.'+kind][[c['throat_id'] for c in connections if c['kind']==kind]]=True
    pn['pore.volume'][np0:]=0;pn['throat.volume'][nt0:]=0
    for prop,key in (('geometric_groove_volume_m3','volume_m3'),('groove_segment_length_m','segment_length_m'),('bpp_roof_area_m2','roof_area_m2'),('bpp_sidewalls_area_m2','sidewalls_area_m2'),('gdl_facing_area_m2','gdl_facing_area_m2')):
        pn['pore.'+prop]=0.;pn['pore.'+prop][np0:np0+len(segments)]=[s[key] for s in segments]
    pn['pore.volume'][np0:np0+len(segments)]=[s['volume_m3'] for s in segments]
    pn['pore.groove_id']=np.full(pn.Np,-1)
    for s in segments+mouths:pn['pore.groove_id'][s['pore_id']]=s['groove_id']
    for name in ('total','channel','flat_rib','groove'):
        pn['pore.top_control_area_'+name+'_m2']=0.;pn['pore.top_control_area_'+name+'_m2'][ids]=mapping['area_'+name+'_m2']
    pn['throat.gdl_groove_overlap_area_m2']=0.
    for row in mapping['connections']:pn['throat.gdl_groove_overlap_area_m2'][row['throat_id']]=row['overlap_area_m2']
    for key in old.keys():np.testing.assert_array_equal(pn[key][:len(old[key])],old[key])
    return {**flat,'network':pn,'microgrooves':{'enabled':True,'grooves':grooves,'segments':segments,'mouths':mouths,'connections':connections,'mapping':mapping,'settings':{**deepcopy(flat['g1_settings']),'groove_width_m':w},'original_gdl_pore_count':np0,'original_gdl_throat_count':nt0},'transport_geometry_builder':transport_geometry}


def transport_geometry(bundle,p):
    pn=bundle['network'];data=bundle['microgrooves'];g={k:np.zeros(pn.Nt) for k in ('length_i_m','length_j_m','area_vapor_m2','area_thermal_m2','overlap_area_m2')}
    segments={s['pore_id']:s for s in data['segments']};grooves={s['groove_id']:s for s in data['grooves']};mouths={m['pore_id']:m for m in data['mouths']}
    for c in data['connections']:
        t,i,j=c['throat_id'],c['pore_i'],c['pore_j'];gr=grooves[c['groove_id']]
        if c['kind']=='groove_axial':
            g['length_i_m'][t]=segments[i]['segment_length_m']/2;g['length_j_m'][t]=segments[j]['segment_length_m']/2
            g['area_vapor_m2'][t]=g['area_thermal_m2'][t]=gr['width_m']*gr['depth_m']
        elif c['kind']=='groove_channel_mouth':
            g['length_i_m'][t]=np.linalg.norm(pn.coords[i]-pn.coords[j])
            # Axial path uses normal area, NOT the oblique channel-face area.
            g['area_vapor_m2'][t]=g['area_thermal_m2'][t]=mouths[j]['normal_axial_area_m2']
    for row in data['mapping']['connections']:
        t,i,j=row['throat_id'],row['gdl_pore_id'],row['groove_pore_id'];face=np.r_[row['overlap_centroid_xy_m'],grooves[row['groove_id']]['z_bottom_m']]
        g['length_i_m'][t]=np.linalg.norm(pn.coords[i]-face);g['length_j_m'][t]=np.linalg.norm(pn.coords[j]-face)
        g['area_vapor_m2'][t]=p['gas_open_fraction']*row['overlap_area_m2'];g['area_thermal_m2'][t]=p['thermal_interface_area_fraction']*row['overlap_area_m2'];g['overlap_area_m2'][t]=row['overlap_area_m2']
    return g,list(mouths.values()),{'status':'PASS','closure':'clipped polygon fractional overlap; normal axial area / axial terminal length'}
