"""Integrated prescribed-state oracles; created only after the 9d gate."""
import copy
import numpy as np
import openpnm as op
from step9d_cases import case,outward
from step9c_verification_cases import fixture,snapshot
from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state,remap_prescribed_contact
from openpnm_project.steps.reduced_event_volume import evaluate_event
from openpnm_project.steps.reduced_pending_events import make_pending_event,reserve_pending_events,refresh_pending


def integrated_cases():
    result=[]
    for label,kwargs,proposal,oracle in (
            ('Partial nucleus',{'partial':{0:.4}}, {'target_pore_id':0,'candidate_throat_id':None},.6e-15),
            ('Attached partial throat',{'full':[0],'throat_partial':{1:.4},'attach':[(1,0,2,False)]},outward(),1.06e-15),
            ('Full attached throat / empty target',{'full':[0],'throat_full':[1],'attach':[(1,0,2,False)]},outward(),1e-15),
            ('Isolated throat inventory',{'throat_partial':{1:.4},'isolated':[1]},None,None),
            ('Independent partial target',{'full':[0],'partial':{2:.5},'throat_partial':{1:.4},'attach':[(1,0,2,False)]},outward(),.06e-15)):
        pn,cap,s=case(**kwargs)
        e=evaluate_event(pn,s,cap,proposal) if proposal else None
        result.append({'name':label,'network':pn,'capillary':cap,'state':s,'event':e,'expected_deficit_m3':oracle,
            'display_throat_id':1,'display_pore_ids':[0,2]})
    pn,cap=fixture(conns=[[0,1],[0,2],[1,2]],coords=np.array([[0,0,0],[1,0,0],[0,1,0]])*200e-6,pressures=[8000,3000,5000])
    old=snapshot(pn,full=[0,1,2],throat_full=[0,1])
    s=build_evolution_state(pn,old,cap,pore_owner=np.array([77]*3),throat_owner=np.array([77,77,-1]),
        endpoint_contact=np.array([[True,True],[True,True],[False,False]]),source_pore=np.array([0,0,-1]),target_pore=np.array([1,2,-1]))
    e=evaluate_event(pn,s,cap,{'source_pore_id':1,'target_pore_id':2,'candidate_throat_id':2})
    result.append({'name':'Same-owner loop closure','network':pn,'capillary':cap,'state':s,'event':e,'expected_deficit_m3':.1e-15,
        'display_throat_id':2,'display_pore_ids':[1,2]})
    return result


def competition_cases():
    result=[]
    for shared,kwargs in [(True,{'full':[0,2]}),(False,{'full':[0,5]})]:
        pn,cap,s=case(**kwargs)
        a=make_pending_event(pn,s,cap,outward(),event_id='first',initiation_key=0)
        b=make_pending_event(pn,s,cap,outward(2,0,1) if shared else outward(5,2,4),event_id='second',initiation_key=1)
        reservation=reserve_pending_events(pn,s,cap,[a,b],prescribed_order=['first','second'])
        result.append({'name':'Same throat, opposite proposals' if shared else 'Different throats, shared target',
            'network':pn,'capillary':cap,'state':s,'events':[a,b],'reservation':reservation})
    pn,cap,before=case(full=[0],throat_partial={1:.4},attach=[(1,0,2,False)])
    pending=make_pending_event(pn,before,cap,outward(),event_id='ongoing')
    op.Workspace().close_project(pn.project)
    pn2,cap2,changed=case(full=[0],partial={2:.5},throat_partial={1:.4},attach=[(1,0,2,False)])
    reclassified=refresh_pending(pn2,changed,cap2,pending,allow_revalidation=True)
    result.append({'name':'Independent target appeared','network':pn2,'capillary':cap2,'state':changed,'events':[reclassified],
        'reservation':reserve_pending_events(pn2,changed,cap2,[reclassified]),'previous_event':pending})
    pn,cap,contact_before=case(full=[0],partial={2:.5},throat_full=[1],attach=[(1,0,2,False)])
    contacts=contact_before['throat.endpoint_contact'].copy();contacts[1]=True
    joined=remap_prescribed_contact(pn,contact_before,cap,contacts)
    event=make_pending_event(pn,joined,cap,outward(),event_id='body_after_contact')
    result.append({'name':'Prescribed completed contact','network':pn,'capillary':cap,'state':joined,'before_state':contact_before,
        'events':[event],'reservation':reserve_pending_events(pn,joined,cap,[event])})
    return result
