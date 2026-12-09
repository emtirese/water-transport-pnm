"""Step 9a: independent nuclei and validated static physical inventories.

No volume advancement, capillary event, cluster merge event or pseudo-time.
The Step-8 seed graph is deliberately not a physical liquid connection graph.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class PhysicalStateTolerances:
    # Relative to each void capacity, never relative to a lattice cell volume.
    inventory_relative: float = 1e-12
    potential_absolute: float = 1e-11
    rate_relative: float = 1e-10
    rate_roundoff_multiplier: float = 256.0
    max_active_set_iterations: int = 256


STEP9A_TOL = PhysicalStateTolerances()


def _array(values, size, name, dtype=float):
    if dtype is bool and np.asarray(values).dtype.kind != 'b':
        raise ValueError(f'{name} must be a boolean mask')
    a = np.asarray(values, dtype=dtype).copy()
    if a.shape != (size,) or (dtype is float and np.any(~np.isfinite(a))):
        raise ValueError(f"{name} requires {size} finite values")
    return a


def audit_void_capacities(network):
    """Reuse OpenPNM sphere volumes and cylinder-minus-end-lens volumes.

    Verify the installed geometric partition rather than substituting lattice
    control volumes. Axis-aligned, nonoverlapping spherical bodies and disjoint
    cylindrical openings are required for this initial structured convention.
    Arbitrary extracted geometries need their own validated volume partition.
    """
    npore, nt = network.Np, network.Nt
    pv = _array(network['pore.volume'], npore, 'pore.volume')
    tv = _array(network['throat.volume'], nt, 'throat.volume')
    if np.any(pv < 0) or np.any(tv < 0):
        raise ValueError('Void capacities must be nonnegative SI m^3')
    conns = np.asarray(network['throat.conns'], int)
    diam = np.asarray(network['pore.diameter'], float)
    td = np.asarray(network['throat.diameter'], float)
    delta = np.diff(np.asarray(network['pore.coords'])[conns], axis=1)[:, 0]
    distance = np.linalg.norm(delta, axis=1)
    if np.any(distance < .5 * diam[conns].sum(axis=1)):
        raise ValueError('Overlapping pore spheres require a separately audited volume partition')
    if np.any(np.count_nonzero(np.abs(delta) > 1e-15, axis=1) != 1):
        raise ValueError('Step 9a capacity audit currently supports axis-aligned structured conduits only')
    if np.any(td[:, None] > diam[conns] / np.sqrt(2)):
        raise ValueError('Potential overlap of orthogonal throat openings requires geometric review')
    if not np.allclose(pv, np.pi * diam**3 / 6, rtol=1e-12, atol=0):
        raise ValueError('pore.volume is not the expected OpenPNM sphere capacity')
    if 'throat.total_volume' not in network or 'throat.lens_volume' not in network:
        raise ValueError('Missing explicit OpenPNM cylinder/lens volume partition')
    if not np.allclose(tv, network['throat.total_volume']-network['throat.lens_volume'], rtol=1e-12, atol=0):
        raise ValueError('throat.volume is not the expected cylinder-minus-lens capacity')
    return pv.copy(), tv.copy(), {
        'convention': 'OpenPNM sphere; cylinder minus spherical end lenses',
        'units': 'm^3', 'lattice_control_volume_used': False,
        'pore_capacity_total_m3': float(pv.sum()), 'throat_capacity_total_m3': float(tv.sum()),
        'pore_capacity_range_m3': [float(pv.min()), float(pv.max())],
        'throat_capacity_range_m3': [float(tv.min()), float(tv.max())],
        'review_limit': 'Structured nonoverlapping spheres/disjoint axis-aligned openings; not an XRM volume-partition proof',
    }


def build_physical_liquid_state(network, initial_seed_mask, *, eligible_mask=None,
        pore_capacity=None, throat_capacity=None, pore_liquid_volume=None,
        throat_liquid_volume=None, tolerances=STEP9A_TOL):
    """Initialize independent identities or validate a prescribed static inventory."""
    n, m = network.Np, network.Nt
    seeds = _array(initial_seed_mask, n, 'initial seeds', bool)
    eligible = np.ones(n, bool) if eligible_mask is None else _array(eligible_mask, n, 'eligibility', bool)
    if np.any(seeds & ~eligible):
        raise ValueError('Initial seeds cannot lie on ineligible boundaries')
    audit = None
    if pore_capacity is None or throat_capacity is None:
        pc, tc, audit = audit_void_capacities(network)
    else:
        pc, tc = pore_capacity, throat_capacity
    state = {}
    for element, size, capacity, volume in (
            ('pore', n, pc, pore_liquid_volume), ('throat', m, tc, throat_liquid_volume)):
        cap = _array(capacity, size, element+' capacity')
        vol = np.zeros(size) if volume is None else _array(volume, size, element+' liquid volume')
        if np.any(cap < 0) or np.any(vol < 0) or np.any(vol > cap):
            raise ValueError('Invalid negative capacity/inventory or over-capacity inventory')
        usable = cap > 0
        active = usable & (vol > tolerances.inventory_relative * cap)
        full = usable & (vol == cap)  # Readiness is strict full capacity, not an arbitrary S threshold.
        sat = np.divide(vol, cap, out=np.zeros(size), where=usable)
        state.update({element+'.liquid_capacity': cap, element+'.liquid_volume': vol,
            element+'.liquid_saturation': sat, element+'.inventory_active': active,
            element+'.empty': ~active, element+'.partial': active & ~full,
            element+'.full': full, element+'.capacity_usable': usable})
    conns = np.asarray(network['throat.conns'], int)
    # A full throat can connect two positive inventories in a prescribed snapshot.
    # Partial throats have no established through-liquid connection in this closure.
    connected = state['throat.full'] & np.all(state['pore.inventory_active'][conns], axis=1)
    gas = ~state['throat.full'] & ~np.all(state['pore.full'][conns], axis=1)
    ids = np.full(n, -1, int)
    active_p = np.flatnonzero(state['pore.inventory_active'])
    if active_p.size:
        edges = conns[connected]
        graph = coo_matrix((np.ones(2*len(edges)),
            (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])), shape=(n, n)).tocsr()
        _, labels = connected_components(graph, directed=False)
        groups = sorted((active_p[labels[active_p] == lab] for lab in np.unique(labels[active_p])), key=lambda x: int(x.min()))
        for i, group in enumerate(groups): ids[group] = i
    tid = np.full(m, -1, int)
    tid[connected] = ids[conns[connected, 0]]
    # Positive isolated throat inventory is an independent physical component too.
    next_id = int(ids.max()+1)
    isolated_t = np.flatnonzero(state['throat.inventory_active'] & ~connected)
    tid[isolated_t] = np.arange(next_id, next_id+isolated_t.size)
    nuclei = np.full(n, -1, int)
    nuclei[seeds] = np.arange(np.count_nonzero(seeds))
    state.update({'schema': 'reduced_physical_liquid_state_v1',
        'pore.initial_nucleation_site': seeds, 'pore.nucleus_candidate': seeds.copy(),
        'pore.nucleation_eligible': eligible, 'pore.nucleus_id': nuclei,
        'pore.nucleus_active': state['pore.inventory_active'].copy(),
        'pore.active_equilibrium_interface': np.zeros(n, bool),
        'pore.physical_cluster_id': ids, 'throat.physical_cluster_id': tid,
        'pore.outward_growth_ready': state['pore.full'].copy(),
        'throat.gas_accessible': gas, 'throat.liquid_connected': connected,
        'capacity_audit': audit, 'elapsed_time_s': 0.0,
        'inventory_evolution_active': False, 'growth_or_retraction_active': False,
        'initial_nucleus_count': int(seeds.sum()),
        'physical_cluster_count': int(len(np.unique(np.r_[ids[ids >= 0], tid[tid >= 0]]))),
        'closure': 'independent_zero_volume_nuclei_full_capacity_readiness_binary_gas_access_v1'})
    return state


def liquid_volume_rate(liquid_molar_rate, *, water_molar_mass_kg_per_mol, water_density_kg_per_m3):
    """Unit conversion only: m^3/s = (kg/mol)/(kg/m^3) * mol/s."""
    mass, density = float(water_molar_mass_kg_per_mol), float(water_density_kg_per_m3)
    if not np.isfinite(mass*density) or min(mass, density) <= 0:
        raise ValueError('Positive finite water molar mass and density required')
    rate = np.asarray(liquid_molar_rate, float)
    if np.any(~np.isfinite(rate)): raise ValueError('Nonfinite liquid rate')
    return rate * mass / density
