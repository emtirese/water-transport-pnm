"""Export-only Step-9a figures. No model evaluation or mutation."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

STEP9A_FILENAMES = ('13a_Independent_Nucleation_Initialization.png',
                    '13b_Nucleation_Vapor_Accessibility.png')
GREY, ORANGE = '#BFC4CA', '#E69F00'


def load_physical_liquid_diagnostic(folder):
    folder=Path(folder)
    with np.load(folder/'reduced_physical_liquid_diagnostic_fields.npz') as data:
        arrays={key:data[key].copy() for key in data.files}
    state={key[6:]:value for key,value in arrays.items() if key.startswith('state/')}
    vapor={key[6:]:value for key,value in arrays.items() if key.startswith('vapor/')}
    state.update(json.loads((folder/'reduced_physical_liquid_state_summary.json').read_text(encoding='utf-8')))
    vapor.update(json.loads((folder/'reduced_physical_liquid_vapor_diagnostic.json').read_text(encoding='utf-8')))
    return {**{k:v for k,v in arrays.items() if not k.startswith(('state/','vapor/'))}, 'state':state,'vapor':vapor}


def _section(coords):
    xs=np.unique(coords[:,0]); x=xs[len(xs)//2]
    return coords[:,0]==x, x


def _axes(ax, coords):
    ax.set_xlabel('Lateral y [µm]'); ax.set_ylabel('Through-plane z [µm]')
    ax.set_aspect('equal',adjustable='box')
    ax.grid(alpha=.15)


def _legend(ax, labels):
    ax.legend(handles=[Line2D([],[],marker='o',ls='',color=color,label=label) for color,label in labels],
              loc='upper center',bbox_to_anchor=(.5,-.24),fontsize=9,frameon=False)


def plot_physical_liquid_diagnostic(bundle, output_dir):
    """Render only stored arrays, with independent identity/constraint semantics."""
    folder=Path(output_dir); folder.mkdir(parents=True,exist_ok=True)
    c=np.asarray(bundle['pore.coords'])*1e6
    st,v=bundle['state'],bundle['vapor']
    if np.any(st['pore.liquid_volume']) or np.any(st['throat.liquid_volume']):
        raise ValueError('Figure 13a is an initialization-only diagnostic; use the prescribed-state renderer for finite inventory')
    seeds=st['pore.initial_nucleation_site']; section,x=_section(c)
    is_2d=len(np.unique(c[:,0]))==1
    section_note='2D reference' if is_2d else f'3D reference: actual x = {x:g} µm section'
    fig,axes=plt.subplots(1,2,figsize=(13,5.6))
    colors=np.where(seeds,ORANGE,GREY)
    axes[0].scatter(c[section,1],c[section,2],c=colors[section],s=22)
    axes[0].set_title(section_note);_axes(axes[0],c)
    _legend(axes[0],[(ORANGE,'Initial independent nucleus identity'),(GREY,'No initial nucleus')])
    selected=np.flatnonzero(section & seeds)
    if selected.size:
        center=c[selected[len(selected)//2]]
        layers_y=np.unique(c[:,1]);layers_z=np.unique(c[:,2])
        dy=np.min(np.diff(layers_y)) if len(layers_y)>1 else 40
        dz=np.min(np.diff(layers_z)) if len(layers_z)>1 else 40
        local=section & (np.abs(c[:,1]-center[1])<=2.1*dy) & (np.abs(c[:,2]-center[2])<=1.1*dz)
        axes[1].scatter(c[local,1],c[local,2],c=colors[local],s=65)
        for i in np.flatnonzero(local & seeds):
            axes[1].annotate(str(st['pore.nucleus_id'][i]),(c[i,1],c[i,2]),xytext=(0,8),
                             textcoords='offset points',ha='center',fontsize=9)
        axes[1].margins(x=.18,y=.5)
    else: axes[1].text(.5,.5,'No initial nuclei',transform=axes[1].transAxes,ha='center')
    _axes(axes[1],c);axes[1].set_title('Real local detail: labels are independent nucleus IDs')
    fig.suptitle(f"13a · Independent nucleation initialization — {st['initial_nucleus_count']:,} identities",fontsize=15)
    fig.text(.5,.025,'Classification markers are NOT liquid-filled pore bodies. No physical liquid links are drawn.\n'
        f"Physical clusters: {st['physical_cluster_count']}  |  occupied pores/throats: 0/0  |  physical volume: 0 m³  |  elapsed time: 0 s",
        ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.13,1,.93));path_a=folder/STEP9A_FILENAMES[0]
    fig.savefig(path_a,dpi=180);plt.close(fig)

    old=np.asarray(bundle['pore.stationary_eq17_rate_mol_per_s'])
    new=np.asarray(v['pore.liquid_phase_change_rate_mol_per_s'])
    scale=max(float(np.max(np.abs(old),initial=0)),float(np.max(np.abs(new),initial=0)),np.finfo(float).tiny)*1e12
    norm=Normalize(-scale,scale)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,rate,title in ((axes[0,0],old,'Protected stationary Eq. 17: seed wet–wet blocking'),
                          (axes[0,1],new,'Step 9a: gas-open empty seeds + constrained solution')):
        ax.scatter(c[section,1],c[section,2],c=GREY,s=16)
        visible=section & (rate!=0)
        im=ax.scatter(c[visible,1],c[visible,2],c=rate[visible]*1e12,s=26,cmap='coolwarm',norm=norm)
        ax.set_title(title,fontsize=11);_axes(ax,c)
        fig.colorbar(im,ax=ax,orientation='horizontal',pad=.19,shrink=.9,label='Signed liquid rate [pmol/s]: + condensation; − evaporation')
    ax=axes[1,0];active=v['pore.active_equilibrium_interface'];newsites=v['pore.new_diagnostic_candidate']
    # This legend is explicitly the diagnostic constraint classification, not
    # the Step-8 internal/interface wet topology or physical occupancy.
    category=np.full(len(c),GREY,dtype='<U7'); category[seeds & ~active]='#9467BD'
    category[active]=ORANGE;category[newsites]='#009E73'
    ax.scatter(c[section,1],c[section,2],c=category[section],s=24)
    ax.set_title('Current numerical constraints (actual y–z section)',fontsize=11);_axes(ax,c)
    _legend(ax,[(ORANGE,'Active equilibrium'),('#9467BD','Initial nucleus, released'),
                ('#009E73','New diagnostic candidate'),(GREY,'Other gas pore')])
    ax=axes[1,1];ax.axis('off')
    gross=lambda rate:(np.maximum(rate,0).sum(),np.maximum(-rate,0).sum(),rate.sum())
    oc,oe,on=gross(old);nc,ne,nn=gross(new)
    lines=[f"Initial independent identities: {st['initial_nucleus_count']:,}",
        f"Active equilibrium sites: {int(active.sum()):,}",f"New prospective candidates: {int(newsites.sum()):,}",
        f"Gas-open throats: {int(st['throat.gas_accessible'].sum()):,} / {len(bundle['throat.conns']):,}",
        f"Old seed-blocked throats now gas-open: {int(bundle['throat.stationary_gas_blocked'].sum()):,}",
        '', 'Domain rates [mol/s]: protected old | new diagnostic',
        f'Condensation:     {oc:.3e}  |  {nc:.3e}',
        f'Evaporation:       {oe:.3e}  |  {ne:.3e}',
        f'Net liquid gain:  {on:.3e}  |  {nn:.3e}',
        '',f"Vapor residual: {v['vapor_mass_balance_residual_mol_per_s']:.3e} mol/s",
        f"Active-set vapor solves: {v['solver_call_count']}",
        'Zero physical volume; fixed corrected Fourier T.',
        'New implied latent heat is diagnostic only.',
        'No evolved saturation or coupled thermal convergence.']
    ax.text(0,1,'\n'.join(lines),va='top',fontsize=10,linespacing=1.5)
    fig.suptitle('13b · Evolution-compatible vapor-accessibility diagnostic',fontsize=15)
    fig.text(.5,.012,'Rate maps: grey = zero local phase-change rate; both maps use the same signed color scale. No liquid inventory has evolved.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.96));path_b=folder/STEP9A_FILENAMES[1]
    fig.savefig(path_b,dpi=180);plt.close(fig)
    return [path_a,path_b]


def display_physical_liquid_figures(output_dir):
    """Saved image display only, after Step 8; no solver or renderer calls."""
    from IPython.display import display,Image,Markdown
    paths=[Path(output_dir)/name for name in STEP9A_FILENAMES]
    for path in paths:
        if not path.is_file():raise FileNotFoundError(path)
        display(Markdown('### '+path.stem));display(Image(filename=str(path),width=1000))
    return paths


def plot_prescribed_inventory_examples(examples, output_dir):
    """Plot externally supplied synthetic states; no initializer/solver calls."""
    fig,axes=plt.subplots(len(examples),1,figsize=(11,2.1*len(examples)))
    for ax,(name,state,conns) in zip(np.atleast_1d(axes),examples):
        saturation=state['pore.liquid_saturation']; x=np.arange(len(saturation))
        for t,(i,j) in enumerate(conns):
            connected=state['throat.liquid_connected'][t]
            gas=state['throat.gas_accessible'][t]
            ax.plot([x[i],x[j]],[0,0],color='#009E73' if gas else '#555555',lw=3)
            label=f"S_t={state['throat.liquid_saturation'][t]:g}; "+('gas open' if gas else 'gas blocked')+(' / liquid link' if connected else ' / no liquid link')
            ax.text((i+j)/2,-.33,label,ha='center',fontsize=8)
        colors=np.where(saturation==0,GREY,np.where(saturation==1,ORANGE,'#0072B2'))
        ax.scatter(x,np.zeros_like(x),c=colors,s=160,zorder=3)
        for i,s in enumerate(saturation):ax.text(i,.25,f'S={s:g}; nucleus ID={state["pore.nucleus_id"][i]}',ha='center',fontsize=9)
        ax.set_title(name,loc='left',fontsize=11)
        ax.set_ylim(-.6,.6);ax.set_xlim(-.35,len(x)-.65);ax.axis('off')
    fig.suptitle('Synthetic prescribed snapshots — no growth or time advancement',fontsize=14)
    fig.text(.5,.015,'Physical-state legend: grey = empty; blue = partial inventory; orange = full pore capacity.\n'
             'Green throat = gas-accessible; a liquid through-link requires a full connecting throat and positive endpoint inventories.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.06,1,.96))
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'step9a_prescribed_inventory_and_accessibility.png';fig.savefig(path,dpi=180);plt.close(fig)
    return path
