"""Disposable R1b interface on the existing Level A and native OpenPNM kernels."""
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
from pickle import dumps

import numpy as np
import openpnm as op
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE
from openpnm_project.steps.reduced_bidirectional_events import (
    interrupted_full_throats, plan_signed_interval, stage_signed_interval,
)
from openpnm_project.steps.reduced_physical_vapor import _remove_diagnostic_object
from openpnm_project.steps.reduced_physical_liquid_state import STEP9A_TOL
from openpnm_project.steps.vapor_diffusion import _run_openpnm_stagnant_film_transport


class Refused(ValueError):
    """The experiment cannot proceed with the given inputs."""


def fingerprint(*values):
    # Local binding only. This digest is neither a restart format nor a wire protocol.
    return sha256(dumps(values, protocol=5)).hexdigest()


def project_state(pn):
    return tuple((id(obj), obj.name, fingerprint(dict(obj))) for obj in pn.project)


@dataclass(frozen=True)
class Snapshot:
    binding: str
    mode: str
    revision: int
    trial_only: bool
    owners: tuple
    # Copied immutable bytes. The event consumer gets a separate detached native view.
    exchange_f64: bytes


class Host:
    def __init__(self, inputs, parent):
        self.inputs = inputs
        self.parent = deepcopy(parent)
        self.network = inputs["network"]
        self.mode = "ON"
        self.revision = 0

    def switch(self, mode):
        if mode not in ("ON", "OFF"):
            raise Refused("unknown phase-change mode")
        if self.mode != mode:
            self.mode = mode
            self.revision += 1

    def binding(self, parent):
        data = {k:v for k,v in self.inputs.items() if k != "network"}
        return fingerprint(id(self.network), dict(self.network), data, parent, self.mode, self.revision)

    def evaluate(self, parent=None):
        trial = parent is not None
        parent = self.parent if parent is None else parent
        pn = self.network
        if self.inputs["network"] is not pn:
            raise Refused("native network substitution")
        persistent = project_state(pn)
        binding = self.binding(parent)
        try:
            if self.mode == "ON":
                state, pending, rate = d._refresh(self.inputs, parent["state"], parent["pending"], d._digest(parent))
            else:
                state, pending = deepcopy((parent["state"], parent["pending"]))
                rate = self._bypass(state)
        finally:
            assert project_state(pn) == persistent, "persistent network or phase changed"
            assert self.binding(parent) == binding, "accepted inputs changed during evaluation"
        owners = tuple((r["identity_kind"], r["identity_id"], r["net_mol_per_s"], r["net_m3_per_s"])
                       for r in rate["budget"]["records"])
        snapshot = Snapshot(binding, self.mode, self.revision, trial, owners,
                            np.asarray(rate["vapor"][d.mb.RATE], dtype="<f8").tobytes())
        return snapshot, deepcopy((state, pending, rate))

    def _bypass(self, state):
        pn = self.network
        boundary = self.inputs["boundary"]
        ch = np.asarray(boundary["channel_pores"], dtype=int)
        bottom = np.asarray(boundary["bottom_pores"], dtype=int)
        source = np.asarray(boundary["bottom_rates"], dtype=float)
        g = self.inputs["vapor"][d.mb.G] * state["throat.gas_accessible"]
        a, b = pn.conns[g > 0].T
        graph = coo_matrix((np.ones(a.size), (a,b)), shape=(pn.Np,pn.Np)).tocsr()
        _, labels = connected_components(graph, directed=False)
        if np.setdiff1d(labels, labels[ch]).size:
            raise Refused("OFF gas component has no channel reference")
        existing = {id(obj) for obj in pn.project}
        phase = op.phase.Phase(network=pn)
        try:
            phase["throat.stagnant_film_diffusive_conductance"] = g.copy()
            fd, x = _run_openpnm_stagnant_film_transport(
                pn, phase, top_channel=ch, bottom=bottom,
                channel_log_stagnant_mole_fraction=boundary["channel_log_xb"], bottom_rates=source,
                channel_boundary_model="dirichlet", channel_transformed_conductance_mol_per_s=np.zeros(pn.Np))
            outlet = float(np.sum(fd.rate(pores=ch)))
            q = np.zeros(pn.Np)
            residual = float(source.sum()-outlet)
            tol = max(np.max(g, initial=0), abs(outlet), abs(source.sum())) * STEP9A_TOL.rate_relative
            nodal = np.asarray(fd.rate(pores=np.arange(pn.Np),mode="single")).reshape(-1)
            nodal[bottom] += source
            nodal[ch] = 0.0
            local = float(np.max(np.abs(nodal), initial=0))
            if not np.all(np.isfinite(x)) or max(abs(residual), local) > tol:
                raise Refused("OFF vapor balance failed")
            vapor = {d.mb.G:g, d.mb.RATE:q, "pore.log_stagnant_gas_mole_fraction":x.copy()}
            balance = {d.mb.OUT:outlet,"generation_mol_per_s":float(source.sum()),
                       "residual_mol_per_s":residual,"max_nodal_residual_mol_per_s":local,
                       "tolerance_mol_per_s":tol}
            return {"vapor":vapor,"budget":{"records":[],"vapor_balance":balance},
                    "fickian_solves":1,"active_set_history":[],"latent_source_w":0.0}
        finally:
            for obj in reversed(list(pn.project)):
                if id(obj) not in existing:
                    _remove_diagnostic_object(pn,obj)

    def consume(self, snapshot, *, accept=True):
        if snapshot.trial_only or snapshot.binding != self.binding(self.parent):
            raise Refused("stale, foreign or trial-only rate snapshot")
        fresh, (state,pending,rate) = self.evaluate()
        if snapshot != fresh:
            raise Refused("snapshot payload does not match repeat evaluation")
        if self.mode == "OFF":
            return {"status":"no_phase_change_event","interval_s":None}
        inputs, parent, net = self.inputs, self.parent, self.network
        cap = inputs["capillary"]
        plan = plan_signed_interval(net,state,cap,pending,d._rate_inputs(inputs,rate),
                                    DRAINAGE,inputs["vapor"][d.mb.G])
        if interrupted_full_throats(state,plan):
            raise Refused("directional onset remains with the existing controller")
        candidate = stage_signed_interval(net,state,cap,pending,plan)
        child = {**parent,"sequence":parent["sequence"]+1,"parent_digest":d._digest(parent),
                 "state":candidate["state"],"pending":candidate["pending"],"rate":None,
                 "completed_history":[*parent["completed_history"],*candidate["completed"]],
                 "transition":candidate["trace"]}
        trial_snapshot, (child_state,child_pending,child_rate) = self.evaluate(child)
        if not accept:
            return {"status":"discarded","trial_snapshot":trial_snapshot}
        self.parent = {**child,"state":child_state,"pending":child_pending,"rate":child_rate}
        return {"status":"accepted","interval_s":float(plan["interval"]),
                "trace":candidate["trace"],"post":child_rate["budget"],"trial_snapshot":trial_snapshot}
