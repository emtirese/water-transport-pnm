"""Solver-free A840 axial boundary figures from saved CSVs."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
from .bpp_microgroove_g2d_realization_robustness import read
from .bpp_microgroove_angle_840um_upper_half import CASES,COLORS
from .bpp_microgroove_axial_bc_analysis import write_csv
from .shared_field_style import _relative_humidity_colorbar_mappable


def plot(folder):
    folder=Path(folder);source=folder/'comparison';dest=source/'figures';dest.mkdir(exist_ok=True)
    paired=read(source/'paired_metrics.csv')
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(dest/(name+'.'+ext),dpi=300)
        plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(16,5.5),layout='constrained');x=np.arange(4)
    for offset,bc,color in ((-.18,'no_flux','#275675'),(.18,'periodic','#C66336')):
        axes[0].bar(x+offset,[float(r[bc+'_RH_percent']) for r in paired],width=.34,label=bc,color=color)
        axes[1].bar(x[1:]+offset,[float(r[bc+'_groove_benefit_pp']) for r in paired[1:]],width=.34,label=bc,color=color)
        axes[2].bar(x[1:]+offset,[float(r[bc+'_groove_exit_percent']) for r in paired[1:]],width=.34,label=bc,color=color)
    labels=['Flat','90°','60°','45°']
    for ax in axes:ax.legend(fontsize=8)
    axes[0].set(xticks=x,xticklabels=labels,ylabel='Mean under-rib RH [%]',title='Absolute RH: no_flux vs periodic')
    axes[1].set(xticks=x[1:],xticklabels=labels[1:],ylabel='Matched-flat RH benefit [pp]',title='100 × (flat − angle) at the same BC')
    axes[2].set(xticks=x[1:],xticklabels=labels[1:],ylabel='Groove vapor exit [% of generated vapor]',title='Vapor removal route share')
    note=[]
    for bc in ('no_flux','periodic'):
        diff=float(paired[3][bc+'_RH_percent'])-float(paired[1][bc+'_RH_percent'])
        note.append(f'{bc}: 45° − 90° RH = {diff:+.4f} pp')
    fig.supxlabel('; '.join(note),fontsize=10)
    save(fig,'Fig01_AxialBC_Mean_RH_and_Groove_Benefit')

    maps=read(source/'top_GDL_RH_maps.csv');lookup={(r['mode'],r['case'],int(r['pore_id'])):r for r in maps}
    absvalues=np.array([float(r['RH_percent'])/100 for r in maps]);mappable=_relative_humidity_colorbar_mappable(absvalues.min(),absvalues.max())
    diffs=[float(lookup['periodic',r['case'],int(r['pore_id'])]['RH_percent'])-float(r['RH_percent']) for r in maps if r['mode']=='no_flux']
    extent=max(max(abs(v) for v in diffs),1e-12);dnorm=TwoSlopeNorm(vmin=-extent,vcenter=0,vmax=extent)
    fig,axes=plt.subplots(4,3,figsize=(13.5,18),layout='constrained')
    for row,name in enumerate(CASES):
        reference=[r for r in maps if r['mode']=='no_flux' and r['case']==name]
        xs=sorted({float(r['x_um']) for r in reference});ys=sorted({float(r['y_um']) for r in reference})
        xi={v:i for i,v in enumerate(xs)};yi={v:i for i,v in enumerate(ys)}
        grids={bc:np.empty((len(ys),len(xs))) for bc in ('no_flux','periodic')}
        for bc in grids:
            for r in (r for r in maps if r['mode']==bc and r['case']==name):grids[bc][yi[float(r['y_um'])],xi[float(r['x_um'])]]=float(r['RH_percent'])
        for col,bc in enumerate(('no_flux','periodic','periodic − no_flux')):
            ax=axes[row,col]
            if col<2:ax.pcolormesh(np.r_[np.array(xs)-20,xs[-1]+20],np.r_[np.array(ys)-20,ys[-1]+20],grids[bc]/100,cmap=mappable.cmap,norm=mappable.norm,shading='flat')
            else:delta_artist=ax.pcolormesh(np.r_[np.array(xs)-20,xs[-1]+20],np.r_[np.array(ys)-20,ys[-1]+20],grids['periodic']-grids['no_flux'],cmap='RdBu_r',norm=dnorm,shading='flat')
            for edge in (360,840):ax.axhline(edge,color='black',ls='--',lw=.7)
            for edge in (0,800):ax.axvspan(edge,edge+40,facecolor='none',edgecolor='black',lw=.7)
            ax.set(xlim=(0,840),ylim=(0,1200),xlabel='x [µm]',ylabel='y [µm]',title=name+' / '+bc);ax.set_aspect('equal')
    cb=fig.colorbar(mappable,ax=list(axes[:,:2].flat),shrink=.65,label='Top GDL RH [%]');cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v,pos:f'{100*v:g}'))
    fig.colorbar(delta_artist,ax=list(axes[:,2]),shrink=.65,label='PBC − no_flux RH [pp]')
    fig.suptitle('Original top GDL at z=300 µm; 40 µm cells; outlined cut-adjacent columns')
    save(fig,'Fig02_AxialBC_RH_XY_Maps_and_PBCminusNoFlux')

    rows=read(source/'under_rib_RH_vs_x.csv');shift=read(source/'under_rib_local_BC_shifts.csv')
    fig,axes=plt.subplots(2,4,figsize=(17,7),layout='constrained',sharex='col')
    rhlow=min(float(r['RH_percent']) for r in rows);rhhigh=max(float(r['RH_percent']) for r in rows)
    maximum=max(abs(float(r['BC_shift_pp'])) for r in shift);maximum=max(maximum,1e-12)
    extrema=[]
    for col,(name,color) in enumerate(zip(CASES,COLORS)):
        for bc,style in (('no_flux','--'),('periodic','-')):
            selected=[r for r in rows if r['mode']==bc and r['case']==name]
            axes[0,col].plot([float(r['x_um']) for r in selected],[float(r['RH_percent']) for r in selected],color=color,ls=style,marker='o',ms=3,label=bc)
        selected=[r for r in shift if r['case']==name];extreme=max(selected,key=lambda r:abs(float(r['BC_shift_pp'])))
        extrema.append({'case':name,'x_um_at_max_absolute_shift':float(extreme['x_um']),'signed_shift_pp':float(extreme['BC_shift_pp']),'max_absolute_shift_pp':abs(float(extreme['BC_shift_pp']))})
        axes[1,col].plot([float(r['x_um']) for r in selected],[float(r['BC_shift_pp']) for r in selected],color=color,marker='o',ms=3)
        axes[1,col].axhline(0,color='.5',lw=.8)
        axes[0,col].set(title=name,ylabel='Under-rib mean RH [%]',ylim=(rhlow-.3,rhhigh+.3));axes[0,col].legend(fontsize=8)
        axes[1,col].set(xlabel='x center [µm]',ylabel='PBC − no_flux RH [pp]',ylim=(-maximum*1.1,maximum*1.1))
        axes[1,col].set_title(f'Max |Δ|={abs(float(extreme["BC_shift_pp"])):.4f} pp\nat x={float(extreme["x_um"]):g} µm',fontsize=9)
        for ax in axes[:,col]:ax.set_xlim(0,840)
    fig.suptitle('Original under-rib GDL, volume-weighted across y and all z layers')
    write_csv(source/'x_profile_shift_extrema.csv',extrema)
    save(fig,'Fig03_AxialBC_UnderRib_RH_vs_X')

    rows=read(source/'upper_half_RH_vs_y.csv');fig,axes=plt.subplots(2,2,figsize=(13,8),layout='constrained',sharex='col',gridspec_kw={'height_ratios':[3,1]})
    low=min(float(r['mean_RH_percent']) for r in rows);high=max(float(r['mean_RH_percent']) for r in rows)
    limit=max(abs(float(r['delta_RH_pp'])) for r in rows)*1.1
    for col,bc in enumerate(('no_flux','periodic')):
        for name,color in zip(CASES,COLORS):
            selected=[r for r in rows if r['mode']==bc and r['case']==name];y=[float(r['y_um']) for r in selected]
            axes[0,col].plot(y,[float(r['mean_RH_percent']) for r in selected],color=color,ls='--' if name==CASES[0] else '-',marker='o',ms=3,label=name)
            if name!=CASES[0]:axes[1,col].plot(y,[float(r['delta_RH_pp']) for r in selected],color=color,marker='o',ms=3)
        for ax in axes[:,col]:
            ax.axvspan(360,840,color='#EDF1F4',zorder=0)
            for edge in (360,840):ax.axvline(edge,color='.5',ls='--',lw=.8)
            ax.set_xlim(0,1200);ax.set_xticks(np.arange(0,1201,120))
        axes[0,col].axhline(100,color='.5',ls=':');axes[0,col].set(title=bc+' / upper-half GDL',ylabel='Volume-weighted RH [%]',ylim=(low-1,high+1));axes[0,col].legend(fontsize=8)
        axes[1,col].axhline(0,color='.5');axes[1,col].set(xlabel='y [µm]',ylabel='Angle − matched flat ΔRH [pp]',ylim=(-limit,limit))
    fig.suptitle('RH averaged directly over 84 original GDL pores per y (x and z=180,220,260,300 µm)')
    save(fig,'Fig04_AxialBC_CH_RIB_CH_UpperHalf_Profiles')


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);plot(p.parse_args().folder)
