"""Disposable Step 11 fixtures with explicitly prescribed states."""
import numpy as np

from step9d_cases import case
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_liquid_ownership import interface_ownership, state_revision
from openpnm_project.steps.reduced_physical_vapor import solve_physical_vapor_diagnostic


def arguments(pn, state, vapor, cap, boundary, kind, **metadata):
    provenance = {"kind": kind, "water_density_kg_per_m3":997.0,
                  "material_source":"accepted constant-density convention applied in synthetic fixture",
                  **metadata}
    return dict(network=pn, state=state, vapor=vapor, capillary=cap, boundary=boundary,
                provenance=provenance, fingerprint=mb.snapshot_fingerprint(pn, state, vapor, boundary, provenance))


def native(xc, *, two_owners=False, inaccessible=False, empty=False):
    if empty:
        pn, cap, state = case(active=[0])
        channel = [1, 3, 4, 5]
    elif two_owners:
        pn, cap, state = case(full=[0, 5], throat_full=[1], attach=[(1, 0, 2, False)])
        channel = [1, 3, 4]
    else:
        pn, cap, state = case(full=[0], throat_full=[1], attach=[(1, 0, 2, False)])
        channel = [1, 3, 4, 5]
    g = np.ones(pn.Nt)
    if inaccessible:
        g[4] = 0
    xs = np.full(pn.Np, -.2)
    if two_owners:
        xs[5] = -.05
    boundary = dict(channel_pores=np.array(channel), channel_log_xb=xc,
                    bottom_pores=np.array([], int), bottom_rates=np.array([], float))
    vapor = solve_physical_vapor_diagnostic(pn, state, dry_conductance=g, saturation_log_xb=xs,
        interface_ownership=interface_ownership(pn, state, cap, g), **boundary)
    state[mb.ACTIVE] = vapor[mb.ACTIVE].copy()
    state["pore.prospective_nucleus_id"] = vapor[mb.PROSPECTIVE].copy()
    state["revision"] = state_revision(pn, state)
    return arguments(pn, state, vapor, cap, boundary, "controlled_native", temperature_k=350.15,
                     pressure_pa=110000, fixture="prescribed equilibrium potentials and conductances")


def analytical(pn, cap, state, rates, *, channel=(), bottom=(), g=None):
    if g is None:
        g = state["throat.gas_accessible"].astype(float)
    vapor = {mb.RATE: np.asarray(rates, float), mb.ACTIVE: state[mb.ACTIVE].copy(),
             mb.PROSPECTIVE: state["pore.prospective_nucleus_id"].copy(), mb.G: g}
    boundary = dict(channel_pores=np.array(channel, int), bottom_pores=np.array(bottom, int))
    return arguments(pn, state, vapor, cap, boundary, "analytical_fixture")

def four_identity():
    from step9c_verification_cases import fixture, snapshot
    from openpnm_project.steps.reduced_liquid_ownership import build_evolution_state

    physical = {42: [0,1,2,3,4], 13: [5,6], 77: [7,8]}
    contact_edges = [(i,j) for group in physical.values() for i,j in zip(group,group[1:])]
    gas_edges = [(p,10+p) for p in range(10)]
    coords = np.array([(p%5,p//5,1) for p in range(10)] +
                      [(p%5,p//5,0) for p in range(10)], float)*40e-6
    edges = contact_edges + gas_edges
    pn, cap = fixture(edges, coords, np.linspace(3000,8000,len(edges)))
    m = len(contact_edges)
    seeds = np.zeros(pn.Np,bool)
    seeds[9] = True
    static = snapshot(pn, full=list(range(9)), throat_full=list(range(m)), seeds=seeds)
    po = np.full(pn.Np,-1,int)
    for owner, pores in physical.items():
        po[pores] = owner
    to = np.full(pn.Nt,-1,int)
    to[:m] = po[np.asarray(contact_edges)[:,0]]
    contact = np.zeros((pn.Nt,2),bool)
    contact[:m] = True
    source = np.full(pn.Nt,-1,int)
    target = source.copy()
    source[:m], target[:m] = np.asarray(contact_edges).T
    active = np.arange(pn.Np) < 10
    state = build_evolution_state(pn,static,cap,pore_owner=po,throat_owner=to,endpoint_contact=contact,
        source_pore=source,target_pore=target,active_equilibrium_mask=active)
    rates = np.array([5,3,2,-2,-4,3,-7,5,-5,2] + [0]*10)*1e-12
    return analytical(pn,cap,state,rates)


def budget(inputs):
    return mb.evaluate_cluster_mass_balance(
        **inputs, water_density_kg_per_m3=inputs["provenance"]["water_density_kg_per_m3"])


