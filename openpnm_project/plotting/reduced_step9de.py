"""Figure 15: stored prescribed inputs/evaluations only; no model/solver calls."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

FILENAMES=('15a_Physical_Liquid_Inventory_and_Continuation.png','15b_Pending_Events_and_Competing_Targets.png')
GREY='#BFC4CA';BLUE='#0072B2';ORANGE='#E69F00';PURPLE='#9467BD'


def _node(ax,x,y,p,state):
    volume=float(state['pore.liquid_volume'][p]);full=bool(state['pore.full'][p]);owner=int(state['pore.liquid_owner_id'][p])
    ax.add_patch(Circle((x,y),.065,facecolor=ORANGE if full else BLUE if volume>0 else GREY,edgecolor='white',zorder=4))
    ax.text(x,y+.105,f'p{p}; owner {owner if owner>=0 else "none"}',ha='center',fontsize=10)
    ax.text(x,y-.15,f'V = {volume/1e-15:g} pL',ha='center',fontsize=10)


def _front(ax,record):
    state=record['state'];t=record.get('display_throat_id',1);p,q=record.get('display_pore_ids',[0,2])
    ax.plot([.2,.8],[.62,.62],color=GREY,lw=6,zorder=1)
    fraction=float(state['throat.liquid_saturation'][t]);attached=bool(state['throat.liquid_attached'][t])
    if fraction>0:
        left=.2 if attached else .5-.3*fraction
        ax.plot([left,left+.6*fraction],[.62,.62],color=BLUE,lw=7,zorder=2)
    _node(ax,.14,.62,p,state);_node(ax,.86,.62,q,state)
    owner=int(state['throat.liquid_owner_id'][t])
    ax.text(.5,.8,f't{t}; V = {float(state["throat.liquid_volume"][t])/1e-15:g} pL; owner {owner if owner>=0 else "none"}',ha='center',fontsize=10)
    contact=np.asarray(state['throat.endpoint_contact'])[t]
    ax.text(.5,.34,f'Endpoint contacts: {contact.astype(int).tolist()}\nThrough-contact: {bool(state["throat.liquid_connected"][t])}',ha='center',fontsize=10)
    ax.set_xlim(0,1);ax.set_ylim(-.15,1);ax.axis('off')


def plot_architecture_verification(data,output_dir):
    folder=Path(output_dir);folder.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(3,2,figsize=(13,11))
    for ax,record in zip(axes.ravel(),data['inventory_cases']):
        _front(ax,record);ax.set_title(record['name'],fontsize=12,pad=8)
        event=record['event'];audit=record['state']['inventory_audit']
        if event is not None:
            text=f"Remaining: {event['total_event_deficit_m3']/1e-15:g} pL"
            if event['throat_deficit_m3']:
                text+=f" (throat {event['throat_deficit_m3']/1e-15:g} pL first)"
            if event['post_contact_body_deficit_m3']:
                text+=f"\nBody obligation after contact: {event['post_contact_body_deficit_m3']/1e-15:g} pL"
            if 'loop' in record['name'].lower():text+='\nSame owner via other prescribed full throats.'
        else:text='Isolated inventory conserved; no outward event\nExchange/reconnection unsupported in this stage.'
        ax.text(.5,.08,text,ha='center',fontsize=10)
        ax.text(.5,-.075,f"Total actual inventory: {audit['total_liquid_volume_m3']/1e-15:g} pL",ha='center',fontsize=10)
    fig.suptitle('15a · Physical inventory and continuation — prescribed snapshots',fontsize=16)
    fig.text(.5,.025,'Grey: empty; blue: partial/attached liquid; orange: full body. Contacts are explicit, not inferred from adjacency.\n'
        'Throat plugs are inventory schematics. Partial throats remain gas-open in the accepted nodal approximation.\n'
        'Stored liquid and remaining capacity are distinct. No computed filling, mass advancement or event time.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.105,1,.95),h_pad=2.8,w_pad=2)
    a=folder/FILENAMES[0];fig.savefig(a,dpi=180);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(13,10))
    for number,(ax,record) in enumerate(zip(axes.ravel(),data['competition_cases'])):
        state=record['state'];ax.axis('off');ax.set_xlim(0,1);ax.set_ylim(0,1)
        ax.set_title(record['name'],fontsize=12,pad=10)
        if number in (0,2,3):
            _front(ax,{'state':state,'display_throat_id':1,'display_pore_ids':[0,2]})
        else:
            _node(ax,.12,.62,0,state);_node(ax,.5,.62,2,state);_node(ax,.88,.62,5,state)
            ax.plot([.2,.43],[.62,.62],ls='--',color=PURPLE,lw=3)
            ax.plot([.57,.8],[.62,.62],ls='--',color=PURPLE,lw=3)
            ax.text(.31,.8,'t1 proposal',ha='center',fontsize=10);ax.text(.69,.8,'t4 proposal',ha='center',fontsize=10)
            capacity=state['pore.liquid_capacity'][2]/1e-15
            ax.text(.5,.34,f'One shared target body: {capacity:g} pL capacity\nTwo proposals do not create two allocations.',ha='center',fontsize=10)
        reservation=record['reservation'];claims=reservation['claims'];events=reservation['events']
        if number==0:
            ax.plot([.24,.76],[.69,.69],color=PURPLE,ls='--',lw=2)
            text='Opposite proposals; one throat claim.\nPrescribed claim order; no physical merge.'
        elif number==1:text='One target-body claim; losing proposal blocked.\nDistinct throat capacities; no arrival time calculated.'
        elif number==2:
            e=events[0];volume=state['pore.liquid_volume'][2]/1e-15
            text=f"Reclassified as connection: {e['total_event_deficit_m3']/1e-15:g} pL left in throat\nIndependent target retains {volume:g} pL; body claim released."
        else:
            before=record['before_state']['inventory_audit']['total_liquid_volume_m3']/1e-15
            after=state['inventory_audit']['total_liquid_volume_m3']/1e-15
            owner=int(state['pore.liquid_owner_id'][0]);lineage=state['lineage'][str(owner)]
            deficit=events[0]['pore_deficit_m3']/1e-15
            text=f'Contact metadata remap only: {before:g} → {after:g} pL\nOwner {owner}; lineage {lineage}; body deficit {deficit:g} pL.'
        ax.text(.5,.08,text,ha='center',fontsize=10)
        claim_text='Claims: '+', '.join(f"{c['kind']} {c['id']} ({c['event_id']})" for c in claims)
        status_text='; '.join(f"{e['event_id']}: {e['status']}" for e in events)
        ax.text(.5,-.08,claim_text+'\n'+status_text,ha='center',fontsize=9,color=PURPLE)
    fig.suptitle('15b · Pending events and competing capacity claims',fontsize=16)
    fig.text(.5,.025,'Dashed purple: proposal/reservation, never actual water. Blue/orange describe actual prescribed inventory.\n'
        'Panels are independently prescribed snapshots. Contact-completed metadata conserves its own before/after inventory.\n'
        'Exclusive reservations do not transfer ownership or execute an event; no time advancement or Eq. 19.',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.13,1,.95),h_pad=3,w_pad=2)
    b=folder/FILENAMES[1];fig.savefig(b,dpi=180);plt.close(fig)
    return [a,b]


def display_architecture(summary,synthetic_dir):
    from IPython.display import display,Image,Markdown
    rows=[('Historical initial nuclei',summary['original_nucleus_count']),('Current active sites',summary['active_equilibrium_count']),
        ('Released initial sites',summary['released_initial_count']),('Physical clusters',summary['physical_cluster_count']),
        ('Outward candidates',summary['outward_candidate_count']),('Actual liquid [m³]',summary['audit']['total_liquid_volume_m3']),
        ('Unresolved liquid [m³]',summary['audit']['unresolved_liquid_volume_m3']),('Self-fill proposals',summary['self_fill_proposal_count']),
        ('Self-fill requirement [m³]',f"{summary['self_fill_deficit_sum_m3']:.9e}"),('Pending claims',summary['claim_count'])]
    display(Markdown('### Step 9d/e — saved reference initialization\n\n| Quantity | Value |\n|---|---:|\n'+'\n'.join(f'| {k} | {v} |' for k,v in rows)+
        '\n\nSelf-fill capacity is a requirement, not stored liquid or physical outward invasion.'))
    if synthetic_dir is None:raise FileNotFoundError('Shared Figure 15 directory must be provided explicitly')
    paths=[Path(synthetic_dir)/name for name in FILENAMES]
    for path in paths:
        if not path.is_file():raise FileNotFoundError('Missing Step 9d/e verification figure: '+str(path))
        display(Markdown('### '+path.stem));display(Image(filename=str(path),width=1000))
    return paths
