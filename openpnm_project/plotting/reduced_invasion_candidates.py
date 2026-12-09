"""Post-processing-only Step 9c prescribed-snapshot diagram and display."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_invasion_candidate_verification(coords,conns,pressure_pa,panels,output_dir):
    coords=np.asarray(coords)*1e6;conns=np.asarray(conns)
    fig,axes=plt.subplots(1,len(panels),figsize=(15,5.5))
    for ax,panel in zip(np.atleast_1d(axes),panels):
        state=panel['state'];result=panel['selection']
        chosen={r['candidate_throat_id'] for r in result['records'] if r['candidate_available']}
        for t,(i,j) in enumerate(conns):
            xy=coords[[i,j],:2];full=state['throat.full'][t]
            ax.plot(xy[:,0],xy[:,1],color='#0072B2' if full else '#BFC4CA',lw=5 if full else 2,zorder=1)
            if t in chosen:ax.plot(xy[:,0],xy[:,1],color='#B2182B',lw=2.5,ls='--',zorder=2)
            mid=xy.mean(axis=0);d=xy[1]-xy[0];perp=np.array([-d[1],d[0]])/np.linalg.norm(d)
            if perp[1]<0:perp=-perp
            ax.text(*(mid+perp*30),f't{t}: {pressure_pa[t]/1000:g} kPa',ha='center',va='center',fontsize=10,
                bbox={'facecolor':'white','alpha':.88,'edgecolor':'none','pad':1.5})
        colors=np.where(state['pore.full'],'#E69F00',np.where(state['pore.partial'],'#0072B2','#BFC4CA'))
        ax.scatter(coords[:,0],coords[:,1],c=colors,s=200,edgecolors='white',linewidths=1,zorder=3)
        for i in range(len(coords)):
            ax.text(coords[i,0],coords[i,1]-38,f'p{i}; owner {state["pore.physical_cluster_id"][i]}',ha='center',fontsize=10)
        selected=[r for r in result['records'] if r['candidate_available']]
        text='\n'.join(f"Candidate t{r['candidate_throat_id']}: {r['entry_pressure_pa']/1000:g} kPa\n{r['event_type']}" for r in selected)
        ax.set_title(panel['title'],fontsize=10,pad=14);ax.text(.5,-.05,text,transform=ax.transAxes,ha='center',fontsize=10,color='#8B0000')
        ax.set_aspect('equal');ax.margins(x=.18,y=.3);ax.axis('off')
    fig.suptitle('Step 9c · Synthetic prescribed capillary-priority verification',fontsize=15)
    legend=[Line2D([],[],marker='o',ls='',color=c,markersize=9,label=label) for c,label in
        [('#BFC4CA','Empty pore'),('#0072B2','Partial inventory'),('#E69F00','Full pore / growth-ready')]]
    legend += [Line2D([],[],color='#0072B2',lw=4,label='Prescribed full throat'),Line2D([],[],color='#B2182B',ls='--',lw=2,label='Selected candidate, NOT invaded')]
    fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.07),ncol=3,fontsize=9,frameon=False)
    fig.text(.5,.015,'Independent prescribed test snapshots — no computed event time, filling deficit, inventory advancement or mass-authorized evolution.\n'
             'Drawing uses actual synthetic x–y node positions; it is not a global GDL water map.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.23,1,.93))
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    path=folder/'step9c_invasion_candidate_verification.png';fig.savefig(path,dpi=180);plt.close(fig)
    return path


def display_invasion_candidate_summary(result, *, synthetic_figure=None):
    from IPython.display import display,Image,Markdown
    rows=[('Physical clusters',result['physical_cluster_count']),('Growth-ready pores',result['growth_ready_pore_count']),
          ('Selected candidates',result['selected_candidate_count']),('Unsupported continuations',result['unsupported_continuation_count'])]
    display(Markdown('### Step 9c: read-only candidate summary\n\n| Quantity | Value |\n|---|---:|\n'+'\n'.join(f'| {k} | {v} |' for k,v in rows)+
        '\n\nNo liquid volume or elapsed time was changed.'))
    if synthetic_figure is not None:
        path=Path(synthetic_figure)
        if not path.is_file():raise FileNotFoundError('Synthetic verification artifact missing; run the Step 9bc output verifier: '+str(path))
        display(Markdown('### Synthetic verification only — prescribed snapshots'))
        display(Image(filename=str(path),width=1000))
