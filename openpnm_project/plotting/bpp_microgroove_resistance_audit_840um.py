"""Resistance audit plots from exported CSVs, without transport execution."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .bpp_microgroove_g2d_realization_robustness import read


def plot(folder):
    folder=Path(folder);rows=read(folder/'sensitivity_cases.csv');groups=list(dict.fromkeys(r['group'] for r in rows))
    colors=('#275675','#C66336','#14837B','#8D4E72')
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(folder/(name+'.'+ext),dpi=300)
        plt.close(fig)
    for key,label,name in (('under_rib_mean_RH','Under-rib volume-weighted RH [-]','Figure_A_under_rib_RH_sensitivity'),('groove_discharge_percent','Groove-mouth discharge [% of generated vapor]','Figure_B_groove_discharge_sensitivity')):
        fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
        for group,color in zip(groups,colors):
            selected=sorted((r for r in rows if r['group']==group),key=lambda r:float(r['multiplier']))
            ax.plot([float(r['multiplier']) for r in selected],[float(r[key]) for r in selected],color=color,marker='o',label=group)
        base=next(float(r[key]) for r in rows if float(r['multiplier'])==1)
        ax.axvline(1,color='.5',ls=':');ax.axhline(base,color='.5',ls=':',label='Original reference')
        ax.set(xscale='log',xlabel='Vapor conductance multiplier [-]',ylabel=label,title='A840: fixed-temperature conductance intervention');ax.set_xticks([.5,1,2,10],labels=['0.5','1','2','10']);ax.legend(fontsize=8)
        save(fig,name)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,key,label in zip(axes,('supersaturated_volume_fraction','continuous_exceedance'),('Under-rib supersaturated pore-volume fraction [-]','Volume-weighted max(RH − 1, 0) [-]')):
        for group,color in zip(groups,colors):
            selected=sorted((r for r in rows if r['group']==group),key=lambda r:float(r['multiplier']))
            ax.plot([float(r['multiplier']) for r in selected],[float(r[key]) for r in selected],color=color,marker='o',label=group)
        ax.axvline(1,color='.5',ls=':');ax.set(xscale='log',xlabel='Vapor conductance multiplier [-]',ylabel=label);ax.set_xticks([.5,1,2,10],labels=['0.5','1','2','10']);ax.legend(fontsize=8)
    fig.suptitle('Dry-model supersaturation diagnostics, not liquid saturation')
    save(fig,'Figure_C_supersaturation_sensitivity')
    rows=read(folder/'isolated_groove_benchmark.csv');fig,axes=plt.subplots(1,2,figsize=(11,4.8),layout='constrained',sharey=True)
    for ax,inclusive,title in zip(axes,('False','True'),('Axial connections only (between end-node centers)','Axial + finite mouth half-segments')):
        selected=[r for r in rows if r['terminal_inclusive']==inclusive];x=np.arange(len(selected))
        ax.bar(x-.18,[float(r['analytical_ratio']) for r in selected],width=.36,label='Analytical geometry',color='#275675')
        ax.bar(x+.18,[float(r['assembled_ratio']) for r in selected],width=.36,label='Native isolated solve',color='#C66336')
        ax.set(xticks=x,xticklabels=[r['angle_deg']+'°' for r in selected],ylabel='Conductance / 90° conductance [-]',title=title);ax.legend(fontsize=8)
    save(fig,'Figure_D_axial_conductance_verification')
