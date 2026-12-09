"""Step 11 fixed-snapshot attribution and Eq. (18), in project liquid-gain sign."""
from dataclasses import asdict
import hashlib
import json
import math

import numpy as np

from ..constants import WATER_MOLAR_MASS_KG_PER_MOL
from .reduced_liquid_ownership import interface_ownership
from .reduced_physical_liquid_state import STEP9A_TOL


RATE = "pore.liquid_phase_change_rate_mol_per_s"
ACTIVE = "pore.active_equilibrium_interface"
PROSPECTIVE = "pore.diagnostic_prospective_nucleus_id"
G = "throat.active_vapor_conductance"
X = "pore.log_stagnant_gas_mole_fraction"
XS = "pore.saturation_log_xb"
GEN = "generated_water_rate_mol_per_s"
OUT = "vapor_outlet_rate_mol_per_s"
RES = "vapor_mass_balance_residual_mol_per_s"


class AttributionError(ValueError):
    """An unsupported physical attribution, retaining its raw audit evidence."""

    def __init__(self, message, *, inventory, ownership, rates):
        super().__init__(message)
        self.inventory = inventory
        self.ownership = ownership
        self.rates = rates.copy()


def snapshot_fingerprint(network, state, vapor, boundary, provenance):
    """Seal producer inputs/outputs together at capture, before later evaluation."""
    digest = hashlib.sha256()

    def update(value):
        if isinstance(value, dict):
            for key, item in sorted(value.items()):
                update(key)
                update(item)
        elif isinstance(value, np.ndarray):
            update((value.dtype.str, value.shape))
            digest.update(value.tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True, allow_nan=False).encode())
        digest.update(b"\0")

    for item in (network.coords, network.conns, state["revision"], state["pore.nucleation_eligible"],
                 vapor, boundary, provenance):
        update(item)
    return digest.hexdigest()


def _field(data, key, size, kind):
    value = np.asarray(data[key])
    if value.shape != (size,) or value.dtype.kind not in kind or not np.isfinite(value).all():
        raise ValueError(f"Invalid original-index field {key}")
    return value


def _boundaries(boundary, size):
    groups = []
    for key in ("channel_pores", "bottom_pores"):
        values = np.asarray(boundary[key])
        if values.ndim != 1 or values.dtype.kind not in "iu" or np.any((values < 0) | (values >= size)):
            raise ValueError(f"Invalid boundary IDs: {key}")
        groups.append(values)
    ids = np.concatenate(groups)
    if np.unique(ids).size != ids.size:
        raise ValueError("Duplicate or overlapping boundary IDs")
    return groups


def attribute_interface_rates(network, state, vapor, capillary, *, boundary, provenance, fingerprint):
    """Check capture binding and build one auditable record per original pore.

    The analytical fixture mode has an explicit provenance kind and no vapor
    conservation certification. Saved and native data require converged fields.
    """
    if fingerprint != snapshot_fingerprint(network, state, vapor, boundary, provenance):
        raise ValueError("Stale or misaligned vapor snapshot fingerprint")
    kind = provenance["kind"]
    if kind not in {"accepted_saved_9a_9de", "controlled_native", "analytical_fixture"}:
        raise ValueError("Unsupported snapshot provenance")
    analytical = kind == "analytical_fixture"
    if not analytical and (vapor.get("converged") is not True
                           or vapor.get("solver") != "openpnm.algorithms.FickianDiffusion"):
        raise ValueError("Expected converged native Eq. (17) snapshot")
    n, m = network.Np, network.Nt
    q = _field(vapor, RATE, n, "f")
    active = _field(vapor, ACTIVE, n, "b")
    ids = _field(vapor, PROSPECTIVE, n, "iu")
    g = _field(vapor, G, m, "f")
    channel, bottom = _boundaries(boundary, n)
    constrained = np.zeros(n, bool)
    constrained[np.r_[channel, bottom]] = True
    if np.any(g[~state["throat.gas_accessible"]] != 0):
        raise ValueError("Blocked throat has nonzero vapor conductance")
    ownership = interface_ownership(network, state, capillary, g)
    if not ownership["executable"]:
        raise AttributionError("Unsupported or ambiguous physical interface ownership",
                               inventory=state["inventory_audit"], ownership=ownership, rates=q)
    owner = ownership["pore.interface_owner_id"]
    supplied = ownership["pore.supplied_empty_interface"]
    incident = np.zeros(n, bool)
    incident[np.unique(network.conns[g > 0])] = True
    finite = owner >= 0
    independent = active & ~finite
    if (np.any(active & (constrained | ~incident))
        or not np.array_equal(active & finite, finite & incident)
        or np.any(independent & (~state["pore.nucleation_eligible"] | (ids < 0)))
        or not np.array_equal(active, state[ACTIVE])
        or not np.array_equal(ids, state["pore.prospective_nucleus_id"])):
        raise ValueError("Inconsistent active set, gas access or nucleus identity")
    historical = state["pore.nucleus_id"]
    historical_active = independent & (historical >= 0)
    if (np.unique(ids[independent]).size != independent.sum()
        or np.any(ids[historical_active] != historical[historical_active])
        or np.any(ids[independent & (historical < 0)] < state["initial_nucleus_count"])):
        raise ValueError("Forged or duplicate current nucleus identity")

    if analytical:
        local_scale = float(np.max(np.abs(q), initial=0))
    else:
        x = _field(vapor, X, n, "f")
        xs = _field(vapor, XS, n, "f")
        xc = float(boundary["channel_log_xb"])
        production = _field(boundary, "bottom_rates", len(bottom), "f")
        local_scale = max(float(g.max(initial=0)) * max(float(np.max(np.abs(xs), initial=0)), abs(xc)),
                          float(production.max(initial=0)), np.finfo(float).tiny)
        if not np.all(x[channel] == xc) or not np.all(x[active] == xs[active]):
            # Native linear solves can leave roundoff on imposed values.
            if (np.any(np.abs(x[channel] - xc) > STEP9A_TOL.potential_absolute)
                or np.any(np.abs(x[active] - xs[active]) > STEP9A_TOL.potential_absolute)):
                raise ValueError("Converged field does not match prescribed BC/equilibrium potentials")
    tol = max(STEP9A_TOL.rate_relative, STEP9A_TOL.rate_roundoff_multiplier * np.finfo(float).eps) * local_scale
    if np.any(np.abs(q[~active]) > tol) or np.any(q[independent] < -tol):
        raise ValueError("Inadmissible Eq. (17) contribution outside active set or empty-nucleus complementarity")
    if np.any(q[finite & ~incident] != 0):
        raise ValueError("Inaccessible finite interface must have exactly zero exchange")

    kinds = np.full(n, "none", dtype="<U20")
    kinds[finite] = "physical_owner"
    kinds[independent] = "independent_nucleus"
    identities = np.where(finite, owner, np.where(independent, ids, -1))
    if "pore.rate_identity_kind" in state:
        old_kind = np.where(independent, "independent_nucleus", "none")
        old_id = np.where(independent, ids, -1)
        if not np.array_equal(old_kind, state["pore.rate_identity_kind"]) or not np.array_equal(old_id, state["pore.rate_identity_id"]):
            raise ValueError("Saved Step 9de identity fields disagree")
    for key in ("pore.interface_owner_id", "pore.supplied_empty_interface"):
        if key in vapor and not np.array_equal(vapor[key], ownership[key]):
            raise ValueError(f"Forged native interface ownership field {key}")

    native = None
    if not analytical:
        a, b = network.conns.T
        edge = g * (x[a] - x[b])
        flux = np.zeros(n)
        np.add.at(flux, a, edge)
        np.add.at(flux, b, -edge)
        expected = np.where(active, q, 0)
        expected[bottom] = -production
        delta = np.abs(flux - expected)
        delta[channel] = 0
        actual_generation = math.fsum(production)
        actual_outlet = math.fsum(flux[channel])
        if (delta.max(initial=0) > tol
            or abs(actual_generation - float(vapor[GEN])) > tol
            or abs(actual_outlet - float(vapor[OUT])) > tol * max(1, len(channel))):
            raise ValueError("Rate snapshot fails independent Eq. (17) edge/BC reconciliation")
        native = {"edge_generation_mol_per_s": actual_generation,
                  "edge_outlet_mol_per_s": actual_outlet,
                  "edge_max_nodal_residual_mol_per_s": float(delta.max(initial=0))}
    return {"q": q.copy(), "active": active.copy(), "identity_kind": kinds, "identity_id": identities,
            "supplied_empty": supplied.copy(), "gas_accessible": incident,
            "boundary": constrained, "local_tolerance_mol_per_s": float(tol),
            "native_reconstruction": native, "fingerprint": fingerprint}

def _rate_totals(values):
    cond = math.fsum(q for q in values if q > 0)
    evap = math.fsum(-q for q in values if q < 0)
    return {"condensation_mol_per_s": cond, "evaporation_mol_per_s": evap,
            "net_mol_per_s": math.fsum(values)}


def _roundoff(scale):
    # fsum rounds each reduction once; grouped subtraction introduces at
    # most a handful of further roundings, scaled by gross contributions.
    return 32 * np.finfo(float).eps * scale


def evaluate_cluster_mass_balance(network, state, vapor, capillary, *, boundary, provenance,
                                  fingerprint, water_density_kg_per_m3):
    """Return read-only local→identity→domain rates on one fixed snapshot."""
    attr = attribute_interface_rates(network, state, vapor, capillary, boundary=boundary,
                                     provenance=provenance, fingerprint=fingerprint)
    density = float(water_density_kg_per_m3)
    molar_mass = WATER_MOLAR_MASS_KG_PER_MOL
    if not math.isfinite(density) or density <= 0 or not math.isfinite(molar_mass) or molar_mass <= 0:
        raise ValueError("Invalid water material properties")
    if provenance["kind"] == "accepted_saved_9a_9de":
        if density != vapor["water_density_kg_per_m3"] or molar_mass != vapor["water_molar_mass_kg_per_mol"]:
            raise ValueError("Saved water properties disagree with accepted material path")
    elif density != provenance.get("water_density_kg_per_m3"):
        raise ValueError("Controlled fixture requires explicit density provenance")

    groups = {}
    inventories = {}
    for element in ("pore", "throat"):
        for volume, owner in zip(state[element + ".liquid_volume"], state[element + ".liquid_owner_id"]):
            if volume > 0:
                key = ("physical_owner", int(owner))
                groups.setdefault(key, [])
                inventories.setdefault(key, {"pore": [], "throat": []})[element].append(float(volume))
    q = attr["q"]
    excluded = q[~attr["active"]]
    tol = attr["local_tolerance_mol_per_s"]
    if math.fsum(abs(float(rate)) for rate in excluded) > tol:
        raise ValueError("Excluded rates collectively exceed the accepted local residual tolerance")
    for p in np.flatnonzero(attr["active"]):
        key = (str(attr["identity_kind"][p]), int(attr["identity_id"][p]))
        groups.setdefault(key, []).append(int(p))
    inaccessible = {}
    for p in np.flatnonzero((attr["identity_kind"] == "physical_owner") & ~attr["gas_accessible"]):
        owner = int(attr["identity_id"][p])
        inaccessible[owner] = inaccessible.get(owner, 0) + 1

    def derived(totals):
        return {**totals, "net_kg_per_s": molar_mass * totals["net_mol_per_s"],
                "net_m3_per_s": molar_mass / density * totals["net_mol_per_s"]}

    rows = []
    for (kind, identity), pores in sorted(groups.items()):
        rates = q[pores].tolist()
        totals = _rate_totals(rates)
        cond, evap, net = totals.values()
        residual = net - (cond - evap)
        if abs(residual) > _roundoff(cond + evap):
            raise ValueError("Identity gross and signed rate sums disagree")
        inventory = inventories.get((kind, identity), {"pore": [], "throat": []})
        pv, tv = math.fsum(inventory["pore"]), math.fsum(inventory["throat"])
        rows.append({"identity_kind": kind, "identity_id": identity, "interface_ids": pores,
                     "interface_count": len(pores), "supplied_empty_count": int(attr["supplied_empty"][pores].sum()),
                     "inaccessible_interface_count": inaccessible.get(identity, 0) if kind == "physical_owner" else 0,
                     "exchange_status": "accessible" if pores else "no_accessible_interface",
                     "positive_count": sum(r > 0 for r in rates), "negative_count": sum(r < 0 for r in rates),
                     "exact_zero_count": sum(r == 0 for r in rates),
                     "numerically_zero_count": sum(abs(r) <= tol for r in rates),
                     "pore_liquid_m3": pv, "throat_liquid_m3": tv,
                     "liquid_m3": math.fsum((pv, tv)), "liquid_kg": density * math.fsum((pv, tv)),
                     **derived(totals), "gross_consistency_residual_mol_per_s": residual,
                     "tendency": "positive" if net > tol else "negative" if net < -tol else "numerically_balanced",
                     "downstream_status": ("retraction_deferred" if net < -tol else
                                           "separate_geometric_admissibility_required" if net > tol else
                                           "rate_within_numerical_tolerance")})
    included = np.flatnonzero(attr["active"]).tolist()
    covered = sorted(p for row in rows for p in row["interface_ids"])
    if included != covered:
        raise ValueError("Missing or repeated local Eq. (17) attribution")
    local = _rate_totals(q[included].tolist())
    grouped = {kind: {k: math.fsum(row[k] for row in rows if row["identity_kind"] == kind) for k in local}
               for kind in ("physical_owner", "independent_nucleus")}
    c, e, net = local.values()
    scale = c + e
    bounds = _roundoff(scale)
    attr_residuals = {k: math.fsum((v, *(-section[k] for section in grouped.values()))) for k, v in local.items()}
    if any(abs(v) > bounds for v in attr_residuals.values()):
        raise ValueError("Local and grouped Eq. (18) totals disagree")
    inventory = state["inventory_audit"]
    if abs(math.fsum(row["liquid_m3"] for row in rows) - inventory["total_liquid_volume_m3"]) > inventory["tolerance_m3"]:
        raise ValueError("Grouped physical inventories disagree")
    vapor_audit = None
    if attr["native_reconstruction"] is not None:
        generation, outlet, saved = (float(vapor[k]) for k in (GEN, OUT, RES))
        grouped_net = math.fsum(section["net_mol_per_s"] for section in grouped.values())
        residual = math.fsum((generation, -outlet, -net))
        result18 = math.fsum((generation, -outlet, -grouped_net))
        vapor_scale = max(abs(generation), abs(outlet), scale)
        vapor_tol = max(STEP9A_TOL.rate_relative * vapor_scale, tol)
        if max(abs(residual), abs(result18), abs(saved)) > vapor_tol:
            raise ValueError("Vapor / Eq. (18) conservation residual exceeds the accepted bound")
        if (abs(result18 - (residual + attr_residuals["net_mol_per_s"])) > _roundoff(vapor_scale)
            or abs(residual - saved) > _roundoff(vapor_scale) + math.fsum(abs(float(v)) for v in excluded)):
            raise ValueError("Vapor residual does not reconcile to saved residual and attribution")
        vapor_audit = {GEN: generation, OUT: outlet, "saved_residual_mol_per_s": saved,
                       "vapor_residual_mol_per_s": residual, "eq18_residual_mol_per_s": result18,
                       "scale_mol_per_s": vapor_scale, "tolerance_mol_per_s": vapor_tol,
                       **attr["native_reconstruction"]}
    return {"schema": "reduced_cluster_mass_balance_v1", "attribution": attr, "records": rows,
            "inventory": inventory, "domain": derived(local),
            "by_kind": {kind: derived(totals) for kind, totals in grouped.items()},
            "attribution_residuals": attr_residuals, "aggregation_scale_mol_per_s": scale,
            "aggregation_tolerance_mol_per_s": bounds, "vapor_balance": vapor_audit,
            "excluded_absolute_rate_mol_per_s": math.fsum(abs(float(v)) for v in excluded),
            "coverage": {"included": len(included), "missing": 0, "duplicate": 0, "unassigned": 0},
            "empty_nucleus_negative_residual_mol_per_s": math.fsum(
                -q[i] for i in included if attr["identity_kind"][i] == "independent_nucleus" and q[i] < 0),
            "water_density_kg_per_m3": density, "water_molar_mass_kg_per_mol": molar_mass,
            "units": {"rate": "mol/s", "mass_rate": "kg/s", "volume_rate": "m^3/s", "inventory": "m^3"},
            "provenance": provenance, "state_revision": state["revision"]}


