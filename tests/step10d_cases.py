"""Prescribed-rate and native mixed-sign fixtures for Step 10d."""
import numpy as np

from step9c_verification_cases import snapshot
from step10_cases import model,rates
from openpnm_project.diagnostics.reduced_step12c import SCHEMA
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_capillary_pressure import calculate_reduced_capillary_pressure
from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state


def mixed_prescribed(growing,shrinking, *, elapsed=0.):
    pn,cap,state,ch = model([[0,1],[0,2]],partial={1:growing,2:shrinking},active=[1,2])
    state["elapsed_time_s"] = elapsed
    q=.25e-15*997./mb.WATER_MOLAR_MASS_KG_PER_MOL
    bound=rates(pn,cap,state,ch,[0,q,-q])
    for key in ("network","capillary","state"):
        del bound[key]
    return pn,cap,state,bound


def root_inputs(pn,cap,state,ch,xs,name, *, xch=-.15):
    dry = build_evolution_state(pn,snapshot(pn),cap)
    conventional = {"network":pn,"capillary":cap,"state":dry,"water_density_kg_per_m3":997.,
                   "vapor":{mb.G:np.full(pn.Nt,1e-8),mb.XS:np.array(xs,float),
                            "pore.temperature_k":np.full(pn.Np,350.15),"pore.pressure_pa":np.full(pn.Np,110000.)},
                   "boundary":{"channel_pores":ch,"channel_log_xb":xch,"bottom_pores":np.array([],int),
                               "bottom_rates":np.array([],float)},
                   "fingerprint":"step10d-controlled-dry-transport-"+name,"provenance":{"kind":"controlled_geometry_and_boundaries"}}
    root = {"schema":SCHEMA,"anchor":{"fixture":name,"inputs":list(xs),"xch":xch},
            "sequence":0,"state":state,"pending":[],"completed_history":[],
            "parent_digest":None,"transition":None,"rate":None}
    return conventional,root


def native_mixed(*, growth=.9, withdrawal=.6):
    pn,cap,state,ch = model([[0,1],[0,2]],partial={1:growth,2:withdrawal},active=[1,2])
    return root_inputs(pn,cap,state,ch,[-.17,-.1,-.2],"mixed_two_owners")


def interrupted_bridge(*, loop):
    edges = [[0,2],[0,1],[1,2],[1,4],[0,4],[0,5],[5,6],[0,6]]
    pressures = [5000,6000,1000,5500,7000,8000,4000,7500]
    throats = {2:(1,2,1.,True),3:(1,4,.4,False)}
    full = [1]
    if loop:
        edges += [[1,3],[2,3]]
        pressures += [4000,4000]
        throats.update({8:(1,3,1.,True),9:(3,2,1.,True)})
        full.append(3)
    else:
        edges.append([0,3])
        pressures.append(8000)
    pn,_,state,ch = model(edges,pressures=pressures,full=full,partial={2:.5,5:.98},throats=throats,
                 owners={1:10,2:10,3:10,5:20},active=[1,2,5])
    cap = calculate_reduced_capillary_pressure(pn,{"fluid":{"surface_tension_n_per_m":.063},
                          "gdl":{"contact_angle_deg":120}},source_pores=[],channel_pores=ch)
    # Rebuild metadata using the same actual channel eligibility that the
    # positive Step 12 branch will see after body 5 completes.
    state = build_evolution_state(pn,state,cap,pore_owner=state["pore.liquid_owner_id"],
             throat_owner=state["throat.liquid_owner_id"],endpoint_contact=state["throat.endpoint_contact"],
             source_pore=state["throat.invasion_source_pore"],target_pore=state["throat.invasion_target_pore"],
             active_equilibrium_mask=state[mb.ACTIVE])
    xs = [-.2,-.2,-.2,-.2,-.25,-.1,-.3]
    return root_inputs(pn,cap,state,ch,xs,"interrupted_loop" if loop else "interrupted_bridge")

