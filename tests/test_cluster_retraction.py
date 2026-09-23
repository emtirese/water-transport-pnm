from __future__ import annotations

import numpy as np
import openpnm as op

from openpnm_project.steps.cluster_events import withdraw_cluster_liquid
from openpnm_project.steps.cluster_state import refresh_cluster_state


def _case_and_leaf_cluster_state():
    """A two-pore liquid leaf connected to a gas pore."""
    pn = op.network.Cubic(shape=[3, 1, 1], spacing=1.0e-5, connectivity=6)
    pn["pore.volume"] = np.full(pn.Np, 1.0e-18)
    pn["throat.volume"] = np.full(pn.Nt, 2.0e-19)
    pn["throat.diameter"] = np.full(pn.Nt, 1.0e-5)
    case = {
        "network": pn,
        "water": {
            "throat.entry_pressure": np.full(pn.Nt, 3.0e3),
            "throat.surface_tension": np.full(pn.Nt, 0.072),
        },
        "meta": {
            "bottom_face": np.asarray([], dtype=int),
            "top_channel": np.asarray([], dtype=int),
        },
    }
    state = {
        "schema": "reversible_cluster_state_v1",
        "time_s": 0.0,
        "step_index": 0,
        "pore_cluster_id": np.asarray([0, 0, -1]),
        "throat_cluster_id": np.asarray([0, -1]),
        "pore_liquid_volume_m3": np.asarray([1.0e-18, 1.0e-18, 0.0]),
        "throat_liquid_volume_m3": np.asarray([2.0e-19, 0.0]),
        "clusters": [{"cluster_id": 0, "parent_cluster_ids": [0], "allocation_history": []}],
        "event_history": [],
    }
    return case, refresh_cluster_state(state, case)


def test_complete_receding_event_deletes_a_gas_accessible_cluster():
    case, state = _case_and_leaf_cluster_state()
    initial = state["invariants"]["inventory_volume_m3"]
    result = withdraw_cluster_liquid(
        state,
        case,
        cluster_id=0,
        requested_volume_m3=initial,
        gas_liquid_pressure_difference_pa=1.0e5,
        receding_contact_angle_deg=95.0,
    )
    assert result["unserved_volume_m3"] == 0.0
    assert result["removed_volume_m3"] == initial
    assert result["cluster_deleted"] is True
    assert result["state"]["invariants"]["passed"] is True
    assert result["state"]["invariants"]["inventory_volume_m3"] == 0.0


def test_receding_event_preserves_water_below_the_threshold():
    case, state = _case_and_leaf_cluster_state()
    initial = state["invariants"]["inventory_volume_m3"]
    result = withdraw_cluster_liquid(
        state,
        case,
        cluster_id=0,
        requested_volume_m3=initial,
        gas_liquid_pressure_difference_pa=0.0,
        receding_contact_angle_deg=95.0,
    )
    assert result["removed_volume_m3"] == 0.0
    assert result["unserved_volume_m3"] == initial
    assert result["blocked_by_capillary_threshold"] is True
    assert result["state"]["invariants"]["inventory_volume_m3"] == initial
