"""Export-only native Washburn Figure 14. Thresholds, never occupancy."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection

CAPILLARY_FILENAMES=('14a_Capillary_Entry_Pressure_Throat_Level.png','14b_Capillary_Entry_Pressure_Distribution.png')
ORIENTATION_COLORS={0:'#0072B2',1:'#D55E00',2:'#009E73',-1:'#9467BD'}


def common_capillary_pressure_range(fields):
    values=np.concatenate([f['throat.entry_pressure'][f['throat.capillary_valid']] for f in fields])/1000
    if not values.size:raise ValueError('No valid pressure to plot')
    lo,hi=float(values.min()),float(values.max())
    return (lo,hi) if lo<hi else (lo*.99,hi*1.01)


def _material_label(field):
    sigma=field['throat.surface_tension'];theta=field['throat.contact_angle']
    span=lambda a:f'{a.min():g}' if a.min()==a.max() else f'{a.min():g}–{a.max():g}'
    status='PROVISIONAL DIAGNOSTIC VALUES' if field['material']['provisional_properties'] else 'uncalibrated reference values'
    return f"σ = {span(sigma)} N/m; θ = {span(theta)}°; {status}"


def _boundaries(ax,field):
    coords=field['pore.coords']*1e6;geo=field['geometry']
    left=geo['channel_left_width_m']*1e6;right=left+geo['rib_width_m']*1e6
    top=coords[:,2].max();bottom=coords[:,2].min();width=field['resolved_geometry']['ly_m']*1e6
    for bound in (left,right):ax.axvline(bound,color='.4',ls=':',lw=1)
    for x,label in ((left/2,'½ channel'),((left+right)/2,'rib'),((right+width)/2,'½ channel')):
        ax.text(x,top+24,label,ha='center',fontsize=10)
    ax.axhline(bottom,color='#B2182B',ls='--',lw=1)
    ax.set_ylim(bottom-18,top+45);ax.set_xlim(0,width)
    ax.set_xlabel('Lateral y [µm]');ax.set_ylabel('Through-plane z [µm]');ax.set_aspect('equal')


def plot_reduced_capillary_pressure(field, output_dir, *, pressure_range_kpa=None):
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    coords=field['pore.coords']*1e6;conns=field['throat.conns'];segments=coords[conns]
    eligible=field['throat.invasion_eligible'];valid=field['throat.capillary_valid']
    pressure=field['throat.entry_pressure']/1000
    bounds=common_capillary_pressure_range([field]) if pressure_range_kpa is None else pressure_range_kpa
    if np.min(pressure[valid])<bounds[0] or np.max(pressure[valid])>bounds[1]:raise ValueError('Pressure color range would clip valid data')
    norm=Normalize(*bounds);cmap=plt.get_cmap('viridis')
    is3=len(np.unique(coords[:,0]))>1
    fig=plt.figure(figsize=(13,6.6) if is3 else (12,5))
    if is3:
        ax=fig.add_subplot(121,projection='3d')
        ax.add_collection3d(Line3DCollection(segments[eligible],colors=cmap(norm(pressure[eligible])),linewidths=.6,alpha=.55))
        ax.add_collection3d(Line3DCollection(segments[~eligible],colors='.65',linewidths=.5,linestyles='dashed',alpha=.25))
        for i,setter in enumerate((ax.set_xlim,ax.set_ylim,ax.set_zlim)):setter(coords[:,i].min(),coords[:,i].max())
        ax.set_xlabel('Channel depth x [µm]',labelpad=8);ax.set_ylabel('Lateral y [µm]',labelpad=8);ax.set_zlabel('z [µm]')
        ax.set_box_aspect((1,1,.35));ax.view_init(elev=25,azim=-55);ax.set_title('Actual full 3D throat network',fontsize=11)
        ax=fig.add_subplot(122)
        center=np.unique(coords[:,0])[len(np.unique(coords[:,0]))//2]
        section=np.all(coords[conns,0]==center,axis=1);pores=coords[:,0]==center
        ax.set_title(f'Actual in-plane y–z slice: x = {center:g} µm',fontsize=11)
    else:
        ax=fig.add_subplot(111);section=np.ones(len(conns),bool);pores=np.ones(len(coords),bool)
        ax.set_title('Full actual 2D y–z network; source pores shown by red dashed line',fontsize=11)
    ax.add_collection(LineCollection(segments[section & eligible][:,:,1:],colors=cmap(norm(pressure[section & eligible])),linewidths=2))
    ax.add_collection(LineCollection(segments[section & ~eligible][:,:,1:],colors='.65',linestyles='dashed',linewidths=1))
    ax.scatter(coords[pores,1],coords[pores,2],c='.55',s=6,zorder=3)
    _boundaries(ax,field)
    fig.suptitle('14a · Native Washburn throat entry thresholds',fontsize=15)
    fig.text(.5,.905,_material_label(field),ha='center',fontsize=10)
    fig.subplots_adjust(left=.06,right=.96,bottom=.29,top=.81,wspace=.25)
    cax=fig.add_axes([.23,.17,.55,.027]);fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',label='Capillary entry pressure [kPa]')
    fig.text(.5,.025,'Colored: invasion-eligible throats. Grey dashed: excluded from invasion (not removed from vapor transport).\n'
             'Entry threshold only — no liquid pressure solve, filling, discharge or event time.',ha='center',fontsize=10)
    a=folder/CAPILLARY_FILENAMES[0];fig.savefig(a,dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(13,5.6))
    for axis in (0,1,2,-1):
        label='oblique' if axis<0 else 'xyz'[axis]
        for selected,style,marker,text in ((eligible,'-','o','eligible'),(~eligible & valid,'--','x','excluded')):
            mask=selected & valid & (field['throat.axis']==axis)
            if not np.any(mask):continue
            vals=np.sort(pressure[mask]);n=len(vals)
            axes[0].step(vals,np.arange(1,n+1)/n,where='post',color=ORIENTATION_COLORS[axis],ls=style,
                         label=f'{label}: {text} (n={n})')
            # Raw tied values remain tied: no smoothing/jitter or fake density.
            axes[1].scatter(field['throat.diameter'][mask]*1e6,pressure[mask],color=ORIENTATION_COLORS[axis],
                            marker=marker,s=16,alpha=.55)
    axes[0].set_xlabel('Entry pressure [kPa]');axes[0].set_ylabel('Empirical cumulative fraction')
    axes[0].set_title('Orientation-resolved ECDF; solid eligible / dashed excluded',fontsize=10)
    axes[0].legend(fontsize=8,loc='lower right')
    axes[1].set_xlabel('Actual throat diameter [µm]');axes[1].set_ylabel('Entry pressure [kPa]')
    axes[1].set_title('Actual discrete values: circles eligible; crosses excluded',fontsize=10)
    for ax in axes:ax.grid(alpha=.18)
    fig.suptitle('14b · Washburn distribution and geometric dependence',fontsize=15)
    fig.text(.5,.895,_material_label(field),ha='center',fontsize=10)
    fig.text(.5,.025,f"Valid throats: {int(valid.sum()):,}; eligible: {int(eligible.sum()):,}; excluded: {int((~eligible).sum()):,}. "
             'Direction colors: x blue, y orange, z green. No physical invasion.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.08,1,.86));b=folder/CAPILLARY_FILENAMES[1];fig.savefig(b,dpi=180);plt.close(fig)
    return [a,b]


def display_capillary_figures(output_dir):
    from IPython.display import display,Image,Markdown
    paths=[Path(output_dir)/n for n in CAPILLARY_FILENAMES]
    for path in paths:display(Markdown('### '+path.stem));display(Image(filename=str(path),width=1000))
    return paths
