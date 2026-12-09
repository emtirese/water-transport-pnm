"""Opt-in, fixed-T Step-9a complementarity diagnostic, not an evolution loop.

Reuses the production OpenPNM transformed-variable solve. Empty equilibrium
constraints are released if they evaporate; rates are never clipped to solve
the balance. Full pore bodies are terminal interfaces, not gas transit nodes.
"""
from __future__ import annotations

from dataclasses import asdict
import numpy as np
import openpnm as op
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .reduced_physical_liquid_state import STEP9A_TOL, _array
from .vapor_diffusion import _run_openpnm_stagnant_film_transport, aggregate_liquid_phase_change_rates


class PhysicalVaporConvergenceError(RuntimeError):
    def __init__(self, message, history):
        super().__init__(message)
        self.history = history


def _remove_diagnostic_object(network, obj):
    # Project is a list in OpenPNM 3.6.1. Use identity, avoiding dictionary
    # equality comparisons between different array-bearing OpenPNM objects.
    for index, member in enumerate(network.project):
        if member is obj:
            network.project.pop(index)
            break


def solve_physical_vapor_diagnostic(network, state, *, dry_conductance,
        saturation_log_xb, channel_pores, channel_log_xb, bottom_pores,
        bottom_rates, initial_active_mask=None, tolerances=STEP9A_TOL, interface_ownership=None):
    """Solve 0 <= q perpendicular X-Xsat >= 0 on eligible empty gas pores.

    All rates use mol/s; q = OpenPNM.rate(single) is positive condensation.
    Full inaccessible pore anchors have zero conductance and zero interface
    rate. The network/physical state and all production phase arrays are read-only.
    """
    n, m = network.Np, network.Nt
    g0 = _array(dry_conductance, m, 'dry conductance')
    if np.any(g0 < 0): raise ValueError('Negative dry conductance')
    xs = _array(saturation_log_xb, n, 'saturation log X_B')
    if np.any(xs >= 0): raise ValueError('Require 0 < p_sat < P and Xsat < 0')
    channel, bottom = np.asarray(channel_pores, int), np.asarray(bottom_pores, int)
    source = _array(bottom_rates, bottom.size, 'bottom rates')
    if channel.size == 0 or np.intersect1d(channel, bottom).size:
        raise ValueError('Channel reference required; channel and source BCs must be disjoint')
    if not np.isfinite(channel_log_xb) or channel_log_xb > 0:
        raise ValueError('Invalid channel composition')
    if np.any(source < 0): raise ValueError('Bottom H2O generation must be nonnegative')
    conns = np.asarray(network['throat.conns'], int)
    gas = _array(state['throat.gas_accessible'], m, 'gas access', bool)
    g = g0 * gas
    incident = np.zeros(n, bool)
    incident[np.unique(conns[g > 0])] = True
    full = state['pore.full']
    finite_inventory = state['pore.inventory_active']
    supplied_interface=np.zeros(n,bool)
    if interface_ownership is not None:
        from .reduced_liquid_ownership import interface_ownership as validated_interface_ownership
        expected_ownership=validated_interface_ownership(network,state,None,g0)
        if interface_ownership.get('state_revision')!=state['revision'] or not np.array_equal(
                interface_ownership['pore.interface_owner_id'],expected_ownership['pore.interface_owner_id']):
            raise ValueError('Stale or inconsistent physical interface owner mapping')
        if not interface_ownership['executable'] or not expected_ownership['executable']:
            raise ValueError('Unsupported or ambiguous physical interface ownership')
        owner_ids=np.asarray(interface_ownership['pore.interface_owner_id'])
        if owner_ids.shape!=(n,) or owner_ids.dtype.kind not in 'iu':raise ValueError('Invalid interface owner map')
        supplied_interface=owner_ids>=0
        finite_inventory=finite_inventory|supplied_interface
    boundary = np.zeros(n, bool); boundary[channel] = True; boundary[bottom] = True
    if np.any(finite_inventory & boundary):
        raise ValueError('Positive inventory on a prescribed vapor BC requires later combined BC semantics')
    # Full accessible pores are equilibrium terminals. Inaccessible full pores
    # have a numerical Xsat anchor only and no gas-side rate.
    fixed_inventory = finite_inventory & incident & ~boundary
    internal_full = (full|supplied_interface) & ~incident
    empty_eligible = state['pore.nucleation_eligible'] & ~finite_inventory & ~full & incident & ~boundary
    trial = state['pore.initial_nucleation_site'] if initial_active_mask is None else _array(initial_active_mask, n, 'trial active mask', bool)
    active = trial.copy() & empty_eligible
    discovered = np.zeros(n, bool)
    original_objects = {id(obj) for obj in network.project}
    phase = op.phase.Phase(network=network)
    phase['throat.stagnant_film_diffusive_conductance'] = g.copy()
    history, seen = [], set()
    # Scale-aware local rate accuracy: characteristic conduit rate, not a
    # global 1e-12 mol/s threshold that could hide individual pore fluxes.
    rate_scale = max(float(np.max(g0, initial=0))*max(float(np.max(np.abs(xs), initial=0)), abs(float(channel_log_xb))),
                     float(np.max(source, initial=0)), np.finfo(float).tiny)
    rate_tol = max(tolerances.rate_relative*rate_scale,
                   tolerances.rate_roundoff_multiplier*np.finfo(float).eps*rate_scale)
    positive = conns[g > 0]
    graph = coo_matrix((np.ones(2*len(positive)), (np.r_[positive[:, 0], positive[:, 1]],
            np.r_[positive[:, 1], positive[:, 0]])), shape=(n, n)).tocsr()
    _, labels = connected_components(graph, directed=False)
    try:
        for iteration in range(tolerances.max_active_set_iterations):
            key = active.tobytes()
            if key in seen: raise PhysicalVaporConvergenceError('Step 9a active-set cycling', history)
            seen.add(key)
            interfaces = active | fixed_inventory
            anchors = interfaces | internal_full
            reference = anchors.copy(); reference[channel] = True
            if np.setdiff1d(np.unique(labels), np.unique(labels[reference])).size:
                raise ValueError('Gas component has no valid channel reference or equilibrium constraint')
            ids = np.flatnonzero(anchors)
            fd = None
            try:
                # The exact existing production FickianDiffusion kernel; no
                # new matrix assembly, linear solver or leakage conductance.
                fd, x = _run_openpnm_stagnant_film_transport(network, phase,
                    top_channel=channel, bottom=bottom,
                    channel_log_stagnant_mole_fraction=float(channel_log_xb), bottom_rates=source,
                    channel_boundary_model='dirichlet', channel_transformed_conductance_mol_per_s=np.zeros(n),
                    interface_pores=ids, interface_log_stagnant_mole_fraction=xs[ids])
                x = x.copy()
                raw_nodal_rate = np.asarray(fd.rate(pores=np.arange(n), mode='single')).reshape(-1)
                q = np.zeros(n)
                interface_ids = np.flatnonzero(interfaces)
                if interface_ids.size:
                    q[interface_ids] = np.asarray(fd.rate(pores=interface_ids, mode='single')).reshape(-1)
                outlet = float(np.sum(fd.rate(pores=channel)))
            finally:
                if fd is not None: _remove_diagnostic_object(network, fd)
            if np.any(~np.isfinite(x)) or np.any(~np.isfinite(q)):
                raise PhysicalVaporConvergenceError('Nonfinite Step 9a solution', history)
            release = active & (q < -rate_tol)
            activate = empty_eligible & ~active & (x < xs-tolerances.potential_absolute)
            discovered |= activate & ~state['pore.initial_nucleation_site']
            residual = float(source.sum()-outlet-q.sum())
            nodal_residual = raw_nodal_rate.copy()
            nodal_residual[bottom] += source
            nodal_residual[channel] = 0.0  # prescribed reservoir, not a free balance
            nodal_residual[interfaces] -= q[interfaces]
            nodal_residual[internal_full] = 0.0  # isolated numerical anchors
            max_nodal_residual = float(np.max(np.abs(nodal_residual), initial=0))
            history.append({'iteration': iteration+1, 'active_empty_pores': int(active.sum()),
                'released': int(release.sum()), 'activated': int(activate.sum()),
                'minimum_empty_active_rate_mol_per_s': float(q[active].min()) if np.any(active) else 0.0,
                'max_inactive_potential_violation': float(np.max((xs-x)[empty_eligible & ~active], initial=0)),
                'mass_balance_residual_mol_per_s': residual,
                'max_nodal_balance_residual_mol_per_s': max_nodal_residual})
            if not np.any(release | activate): break
            active = (active & ~release) | activate
        else: raise PhysicalVaporConvergenceError('Step 9a active-set iteration limit', history)
        potential_gap = x-xs
        residual_scale = max(abs(float(source.sum())), abs(outlet), float(np.abs(q).sum()), rate_scale)
        balance_tol = tolerances.rate_relative * residual_scale
        if abs(residual) > balance_tol:
            raise PhysicalVaporConvergenceError('Step 9a vapor conservation failed', history)
        if max_nodal_residual > rate_tol:
            raise PhysicalVaporConvergenceError('Step 9a local vapor conservation failed', history)
        # No clipping: tiny negative roundoff is exported together with its bound.
        diagnostic_ids = state['pore.nucleus_id'].copy()
        new_ids = np.flatnonzero(discovered & (diagnostic_ids < 0))
        diagnostic_ids[new_ids] = state['initial_nucleus_count'] + np.arange(new_ids.size)
        result = {'schema': 'reduced_physical_vapor_diagnostic_v1', 'converged': True,
            'thermal_status': 'fixed accepted corrected Fourier T; no new coupled thermal convergence',
            'solver': 'openpnm.algorithms.FickianDiffusion', 'solver_call_count': len(history),
            'history': history, 'tolerances': {**asdict(tolerances), 'effective_rate_tolerance_mol_per_s': rate_tol},
            'pore.log_stagnant_gas_mole_fraction': x, 'pore.h2o_mole_fraction': -np.expm1(x),
            'pore.saturation_log_xb': xs, 'pore.active_equilibrium_interface': interfaces,
            'pore.empty_equilibrium_active': active, 'pore.empty_complementarity_eligible': empty_eligible,
            'pore.internal_full_numerical_anchor': internal_full,
            'pore.new_diagnostic_candidate': discovered, 'pore.diagnostic_prospective_nucleus_id': diagnostic_ids,
            'pore.liquid_phase_change_rate_mol_per_s': q,
            'pore.vapor_nodal_balance_residual_mol_per_s': nodal_residual,
            'pore.condensation_rate_mol_per_s': np.maximum(q, 0),
            'pore.evaporation_rate_mol_per_s': np.maximum(-q, 0),
            'throat.active_vapor_conductance': g, 'throat.gas_accessible': gas,
            'generated_water_rate_mol_per_s': float(source.sum()), 'vapor_outlet_rate_mol_per_s': outlet,
            **aggregate_liquid_phase_change_rates(q), 'vapor_mass_balance_residual_mol_per_s': residual,
            'vapor_mass_balance_normalized_residual': residual/residual_scale,
            'max_nodal_balance_residual_mol_per_s': max_nodal_residual,
            'minimum_empty_interface_rate_mol_per_s': float(q[active].min()) if np.any(active) else 0.0,
            'max_free_potential_violation': float(np.max(-potential_gap[empty_eligible & ~active], initial=0)),
            'max_equilibrium_potential_residual': float(np.max(np.abs(potential_gap[interfaces]), initial=0)),
            'max_complementarity_product_mol_per_s': float(np.max(np.abs(q[empty_eligible]*potential_gap[empty_eligible]), initial=0)),
        }
        if interface_ownership is not None:
            result['pore.interface_owner_id']=owner_ids.copy()
            result['pore.supplied_empty_interface']=interface_ownership['pore.supplied_empty_interface'].copy()
        return result
    finally:
        # If the shared kernel raises during fd.run(), it cannot return its
        # algorithm object. Remove that diagnostic-owned object on failure too.
        for obj in list(network.project):
            if id(obj) not in original_objects and isinstance(obj, op.algorithms.FickianDiffusion):
                _remove_diagnostic_object(network, obj)
        _remove_diagnostic_object(network, phase)
