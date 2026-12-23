"""Eight A840 poster figures, reconstructed exclusively from saved fields."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from .bpp_microgroove_g2d_realization_robustness import read
from .shared_field_style import _relative_humidity_colorbar_mappable, _add_physical_pore_circles


def plot(folder):
    folder=Path(folder);names=['F0_Flat','F1_90deg','F2_60deg','F3_45deg'];colors=['#275675','#C66336','#14837B','#8D4E72']
    arrays={};geometry={}
    for n in names:
        with np.load(folder/(n+'.npz')) as f:arrays[n]={k:f[k].copy() for k in f.files if k!='metadata_json'}
        geometry[n]=json.loads((folder/(n+'_geometry.json')).read_text())
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(folder/(name+'.'+ext),dpi=300)
        plt.close(fig)
    tp={n:read(folder/(n+'_through_plane.csv')) for n in names}
    rhlims=[min(float(r['RH_percent']) for v in tp.values() for r in v)-2,max(float(r['RH_percent']) for v in tp.values() for r in v)+2]
    for n,angle in zip(names[1:],(90,60,45)):
        fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
        for region,color in (('rib','#275675'),('channels','#BA6C26')):
            for case,style in ((names[0],'--'),(n,'-')):
                rows=[r for r in tp[case] if r['region']==region]
                ax.plot([float(r['z_over_delta_GDL']) for r in rows],[float(r['RH_percent']) for r in rows],color=color,ls=style,marker='o',ms=3,label=case+' / under '+region)
        ax.axhline(100,color='.5',ls=':');ax.set(xlim=(0,1),ylim=rhlims,xlabel=r'$z/\delta_{\mathrm{GDL}}$ [-]',ylabel='Volume-weighted RH [%]',title=f'840 µm GDL: flat vs {angle}° grooves');ax.legend(fontsize=8)
        save(fig,f'Fig1_{angle}deg_through_plane_RH')
    lateral={n:read(folder/(n+'_lateral.csv')) for n in names}
    fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained',gridspec_kw={'height_ratios':[3,1]},sharex='col')
    difference=[];limit=0
    for col,z in enumerate((20e-6,300e-6)):
        base=np.array([float(r['RH_percent']) for r in lateral[names[0]] if float(r['z_m'])==z])
        for n,color in zip(names,colors):
            rows=[r for r in lateral[n] if float(r['z_m'])==z];y=np.array([float(r['y_m'])*1e6 for r in rows]);rh=np.array([float(r['RH_percent']) for r in rows])
            axes[0,col].plot(y,rh,color=color,ls='--' if n==names[0] else '-',marker='o',ms=3,label=n)
            if n!=names[0]:
                delta=rh-base;limit=max(limit,float(abs(delta).max()));axes[1,col].plot(y,delta,color=color,marker='o',ms=3,label=n+' − flat')
                difference.extend({'case':n,'z_m':z,'y_m':yy*1e-6,'delta_RH_pp':dd} for yy,dd in zip(y,delta))
        for ax in axes[:,col]:
            ax.axvspan(360,840,color='#EDF1F4',zorder=0)
            for edge in (360,840):ax.axvline(edge,color='.5',ls='--',lw=.8)
            ax.set(xlim=(0,1200));ax.set_xticks(np.arange(0,1201,120))
        axes[0,col].axhline(100,color='.5',ls=':');axes[0,col].set(ylabel='Volume-weighted RH [%]',title=f'z/δGDL = {z/320e-6:.4f} [-]');axes[0,col].legend(fontsize=8)
        axes[1,col].axhline(0,color='.5');axes[1,col].set(xlabel='y [µm]',ylabel='ΔRH [pp]')
    for ax in axes[1]:ax.set_ylim(-limit*1.1,limit*1.1)
    from ..diagnostics.bpp_microgroove_g2d import _csv
    for n,a in arrays.items():
        _csv(folder/(n+'_field_plot_data.csv'),[{'pore_id':i,'x_m':a['coords'][i,0],'y_m':a['coords'][i,1],'z_m':a['coords'][i,2],'GDL':bool(a['pore_gdl'][i]),'groove':bool(a['pore_groove'][i]),'mouth':bool(a['pore_channel_mouth'][i]),'diameter_m':a['pore_diameter_m'][i],'RH':a['relative_humidity'][i],'temperature_K':a['fourier_temperature_K'][i]} for i in range(len(a['coords']))])
    _csv(folder/'Fig2_delta_RH_profiles.csv',difference)
    save(fig,'Fig2_all_angles_channel_rib_channel_RH')
    from .bpp_microgroove_angle_840um_upper_half import plot_figure2
    plot_figure2(folder)
    values=np.concatenate([a['relative_humidity'] for a in arrays.values()]);mappable=_relative_humidity_colorbar_mappable(values.min(),values.max())
    def nodes(ax,a,mask,top=False):
        xyz=a['coords'].copy()*1e6
        if top:xyz[:,2]=xyz[:,0]
        _add_physical_pore_circles(ax,xyz,a['pore_diameter_m']*1e6,mask,values=a['relative_humidity'],norm=mappable.norm,cmap=mappable.cmap,edgecolor='#232323')
    for n,angle in zip(names[1:],(90,60,45)):
        fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained')
        for col,case in enumerate((names[0],n)):
            a=arrays[case];xyz=a['coords']*1e6;top=a['pore_gdl']&a['pore_top'];nodes(axes[0,col],a,top,True)
            groove=a['pore_groove'];axes[0,col].scatter(xyz[groove,1],xyz[groove,0],c=a['relative_humidity'][groove],norm=mappable.norm,cmap=mappable.cmap,s=12,marker='s',edgecolors='black',linewidths=.3)
            axes[0,col].set(xlim=(0,1200),ylim=(0,840),xlabel='y [µm]',ylabel='x [µm]',title=case+' / top GDL + projected groove nodes')
            xs=np.unique(xyz[a['pore_gdl'],0]);x=xs[np.argmin(abs(xs-350))];nodes(axes[1,col],a,a['pore_gdl']&np.isclose(xyz[:,0],x))
            for gr in geometry[case]['grooves']:
                polygon=np.array(gr['polygon_xy_m'])*1e6;ys=[]
                for p,q in zip(polygon,np.roll(polygon,-1,axis=0)):
                    if min(p[0],q[0])<=x<=max(p[0],q[0]) and abs(q[0]-p[0])>1e-9:ys.append(p[1]+(q[1]-p[1])*(x-p[0])/(q[0]-p[0]))
                if len(ys)>=2:axes[1,col].add_patch(Rectangle((min(ys),320),max(ys)-min(ys),80,facecolor='none',edgecolor='#ad1f6d'))
            for lo,hi,label in ((0,360,'Channel'),(360,840,'Rib / cavity section'),(840,1200,'Channel')):
                axes[1,col].text((lo+hi)/2,410,label,ha='center',va='center',fontsize=7)
            for boundary in (360,840):
                axes[0,col].axvline(boundary,color='.6',ls='--',lw=.7)
                axes[1,col].axvline(boundary,color='.6',ls='--',lw=.7)
            axes[1,col].set(xlim=(0,1200),ylim=(0,420),xlabel='y [µm]',ylabel='z [µm]',title=f'Actual GDL section x={x:g} µm; cavity intersection')
            for ax in axes[:,col]:ax.set_aspect('equal')
        fig.colorbar(mappable,ax=list(axes.flat),label='RH [-] (dry pre-condensation model)',shrink=.8)
        save(fig,f'Fig4_{angle}deg_RH_fields')
    fig=plt.figure(figsize=(17,5.5),layout='constrained')
    connection_artists=[]
    for index,n in enumerate(names):
        ax=fig.add_subplot(1,4,index+1,projection='3d');a=arrays[n];xyz=a['coords']*1e6;m=a['pore_gdl']
        ax.scatter(*xyz[m].T,s=1,color='#3573a5',alpha=.3)
        connections=a['conns'][~a['throat_gdl']]
        artist=Line3DCollection(xyz[connections],colors='#c58c40',linewidths=.4)
        ax.add_collection3d(artist);connection_artists.append(artist)
        gm=a['pore_groove'];mouth=a['pore_channel_mouth'];ax.scatter(*xyz[gm].T,s=5,color='#b22222');ax.scatter(*xyz[mouth].T,s=20,marker='s',color='black')
        for gr in geometry[n]['grooves']:
            poly=np.array(gr['polygon_xy_m'])*1e6
            for z in (320,400):
                line=np.column_stack((np.vstack((poly,poly[0])),np.full(5,z)));ax.plot(*line.T,color='#ad1f6d',lw=.6)
            for x,y in poly:ax.plot([x,x],[y,y],[320,400],color='#ad1f6d',lw=.6)
        for y in (360,840):ax.plot([0,840],[y,y],[320,320],color='black',ls='--')
        for lo,hi,label in ((0,360,'Channel'),(360,840,'Rib'),(840,1200,'Channel')):
            height=400 if label=='Rib' else 320
            face=[(0,lo,height),(840,lo,height),(840,hi,height),(0,hi,height)]
            ax.add_collection3d(Poly3DCollection([face],facecolors='#e8ac7e' if label=='Rib' else '#9bcdf2',alpha=.12,edgecolors='none'))
            ax.text(420,(lo+hi)/2,415,label,fontsize=7,ha='center')
        title=n if not geometry[n]['grooves'] else n+f"\nw={geometry[n]['grooves'][0]['width_m']*1e6:.2f} µm"
        ax.set(xlim=(0,840),ylim=(0,1200),zlim=(0,420),xlabel='x [µm]',ylabel='y [µm]',zlabel='z [µm]',title=title)
        ax.set_xticks([0,420,840]);ax.set_yticks([0,600,1200]);ax.set_zticks([0,160,320,400])
        ax.tick_params(labelsize=7,pad=0);ax.view_init(24,-48);ax.set_box_aspect((840,1200,420),zoom=.75)
    save(fig,'Fig5_all_four_geometries_3D')
    for artist in connection_artists:
        artist.set_visible(False)
    save(fig,'Fig5b_all_four_geometries_3D_no_connections')
