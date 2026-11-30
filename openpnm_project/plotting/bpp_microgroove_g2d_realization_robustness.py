"""Solver-free plots from G2d-R exported numerical tables."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def rebuild(folder):
    folder = Path(folder)
    metrics = read(folder/'paired_metrics_by_seed.csv')
    fig, axes = plt.subplots(1,3,figsize=(14,4.8),layout='constrained')
    for ax,key,label in zip(axes,('M1_groove_removal_percent','M2_delta_RH_pp','M3_delta_supersaturated_volume_pp'),
                           ('A  Groove vapor removal [%]','B  Under-rib mean ΔRH [pp]','C  Change in supersaturated under-rib\nGDL pore-volume fraction [pp]')):
        values = np.array([float(r[key]) for r in metrics])
        for i,(r,v) in enumerate(zip(metrics,values)):
            ax.scatter(i,v,marker='D' if i==0 else 'o',s=55,label=r['realization']+(' reference' if i==0 else ''),zorder=3)
        ax.errorbar(3.3,values.mean(),yerr=[[values.mean()-values.min()],[values.max()-values.mean()]],fmt='ks',capsize=6,label='Mean / observed range')
        ax.set(xticks=[0,1,2,3.3],xticklabels=['R0','R1','R2','Mean'],ylabel=label)
        if key!='M1_groove_removal_percent': ax.axhline(0,color='.5',ls=':',lw=1)
    axes[0].legend(fontsize=8)
    fig.suptitle('G2d-R: steady dry pre-condensation model; three realizations, preliminary assessment')
    for suffix in ('png','svg'): fig.savefig(folder/('01_three_indicators_by_GDL_realization.'+suffix),dpi=300)
    plt.close(fig)
    rows = read(folder/'delta_RH_y_by_seed.csv')
    fig,axes = plt.subplots(1,2,figsize=(12,4.7),layout='constrained',sharey=True)
    limit=max(abs(float(r['delta_RH_pp'])) for r in rows)*1.1
    for ax,layer,title in zip(axes,('CL_side','Top_GDL'),('CL-side GDL: z = 20 µm','Top GDL: z = 300 µm')):
        curves=[]
        for rid in ('R0','R1','R2'):
            selected=sorted((r for r in rows if r['realization']==rid and r['layer']==layer),key=lambda r:float(r['y_um']))
            ys=[float(r['y_um']) for r in selected]; values=[float(r['delta_RH_pp']) for r in selected];curves.append(values)
            ax.plot(ys,values,marker='o',ms=3,lw=1,label=rid)
        ax.plot(ys,np.mean(curves,axis=0),color='black',lw=2.5,label='Ensemble mean')
        ax.fill_between(ys,np.min(curves,axis=0),np.max(curves,axis=0),color='.7',alpha=.25)
        for y in (360,840):ax.axvline(y,color='.6',ls='--')
        ax.axhline(0,color='.5',lw=1)
        ax.set(xlim=(0,1200),ylim=(-limit,limit),xlabel='y [µm]',ylabel='C3 − C0: ΔRH [pp]',title=title)
        ax.legend(fontsize=8)
    for suffix in ('png','svg'):fig.savefig(folder/('02_delta_RH_y_realization_overlay.'+suffix),dpi=300)
    plt.close(fig)
