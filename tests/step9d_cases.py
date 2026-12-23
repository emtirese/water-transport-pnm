"""Prescribed metadata/volume fixtures only, never condensation-driven growth."""
import numpy as np
from step9c_verification_cases import fixture,snapshot
from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state


def case(*,full=(),partial=None,throat_full=(),throat_partial=None,attach=(),isolated=(),active=(),owners=None,allow_unresolved=False):
    pn,cap=fixture();seeds=np.zeros(pn.Np,bool);seeds[[0,2]]=True
    static=snapshot(pn,full=full,partial=partial,throat_full=throat_full,throat_partial=throat_partial,seeds=seeds)
    po=np.full(pn.Np,-1,int);to=np.full(pn.Nt,-1,int);source=to.copy();target=to.copy()
    contacts=np.zeros((pn.Nt,2),bool);iso=np.zeros(pn.Nt,bool)
    for p in np.flatnonzero(static['pore.liquid_volume']>0):po[p]=(owners or {}).get(int(p),int(p)+10)
    for t,s,p,both in attach:
        source[t]=s;target[t]=p;to[t]=po[s]
        contacts[t,np.flatnonzero(pn.conns[t]==s)[0]]=True
        if both:contacts[t,:]=True
    for t in isolated:iso[t]=True;to[t]=100+int(t)
    mask=np.zeros(pn.Np,bool);mask[list(active)]=True
    state=build_evolution_state(pn,static,cap,pore_owner=po,throat_owner=to,endpoint_contact=contacts,
        source_pore=source,target_pore=target,isolated=iso,active_equilibrium_mask=mask,allow_unresolved=allow_unresolved)
    return pn,cap,state


def outward(s=0,p=2,t=1):return {'source_pore_id':s,'target_pore_id':p,'candidate_throat_id':t}
