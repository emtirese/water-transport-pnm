"""Controlled networks for drainage, with explicit SI capacities and BCs."""
import numpy as np

from step9c_verification_cases import fixture, snapshot
from step11_cases import analytical
from openpnm_project.diagnostics.reduced_step12c import SCHEMA,_reserve
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state
from openpnm_project.steps.reduced_pending_events import make_pending_event
from openpnm_project.steps.reduced_retraction import Drainage

SETTINGS = Drainage(water_receding_angle_deg=60.,gas_over_liquid_pressure_pa=20000.)


def model(edges, *, pressures=None, full=(), partial=None, throats=None, active=(), owners=None, channel=(0,)):
    n = max(max(edge) for edge in edges)+1
    pn, cap = fixture(edges, np.array([(p,p%2,0.) for p in range(n)])*1e-4,
                      np.array(pressures if pressures is not None else [3000]*len(edges)))
    throats = throats or {}
    static = snapshot(pn,full,partial,[t for t,(_,_,fraction,_) in throats.items() if fraction==1],
               {t:fraction for t,(_,_,fraction,_) in throats.items() if fraction<1})
    po = np.full(n,-1,int)
    for p in np.flatnonzero(static["pore.liquid_volume"]>0):
        po[p]=(owners or {}).get(p,10+int(p))
    to = np.full(pn.Nt,-1,int)
    source,target = to.copy(),to.copy()
    contact = np.zeros((pn.Nt,2),bool)
    for t,(i,j,_,both) in throats.items():
        to[t],source[t],target[t] = po[i],i,j
        contact[t] = np.full(2,True) if both else pn.conns[t]==i
    state = build_evolution_state(pn,static,cap,pore_owner=po,throat_owner=to,
                source_pore=source,target_pore=target,endpoint_contact=contact,
                active_equilibrium_mask=np.isin(np.arange(n),active))
    return pn,cap,state,np.asarray(channel,int)


def rates(pn,cap,state,channel,values, *, zero_g=()):
    conductance = state["throat.gas_accessible"].astype(float)
    conductance[list(zero_g)] = 0.
    return {**analytical(pn,cap,state,values,channel=channel,g=conductance),"water_density_kg_per_m3":997.}


def bridge(*,loop=False):
    edges = [[0,2],[0,1],[1,2],[1,4],[0,4]]
    pressures = [5000,6000,1000,5500,7000]
    throats = {2:(1,2,1.,True),3:(1,4,.4,False)}
    full = [1]
    if loop:
        edges += [[1,3],[2,3]]
        pressures += [4000,4000]
        throats.update({5:(1,3,1.,True),6:(3,2,1.,True)})
        full.append(3)
    else:
        edges.append([0,3])  # give the unused dry node a valid channel reference
        pressures.append(8000)
    return model(edges,pressures=pressures,full=full,partial={2:.5},throats=throats,
                 owners={1:10,2:10,3:10},active=[1,2])


def native(*, loop=False):
    pn,cap,state,ch = bridge(loop=loop)
    dry = build_evolution_state(pn,snapshot(pn),cap)
    settings=Drainage(60.,20000.,((2,2),))
    inputs = {"network":pn,"capillary":cap,"state":dry,"water_density_kg_per_m3":997.,
              "vapor":{mb.G:np.full(pn.Nt,1e-8),mb.XS:np.full(pn.Np,-.2),
                       "pore.temperature_k":np.full(pn.Np,350.15),"pore.pressure_pa":np.full(pn.Np,110000.)},
              "boundary":{"channel_pores":ch,"channel_log_xb":-.05,"bottom_pores":np.array([],int),
                          "bottom_rates":np.array([],float)},
              "fingerprint":"controlled-dry-transport-input","provenance":{"kind":"controlled_geometry_and_boundaries"}}
    pending = _reserve(pn,state,cap,[make_pending_event(pn,state,cap,{"target_pore_id":2},event_id="body-2")])
    root = {"schema":SCHEMA,"anchor":{"fixture":"loop" if loop else "gas_exposed_bridge",
                                      "inputs":"fixed_T_dry_channel_minus_0.05"},
            "sequence":0,"state":state,"pending":pending,"completed_history":[],
            "parent_digest":None,"transition":None,"rate":None}
    return inputs,root,settings

