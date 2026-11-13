"""G1.3 disposable IP experiment. Importing this module performs no experiment.

This is filling, not drainage. Rectangular-cavity entry pressures are assumed,
not calibrated meniscus models. No production dispatch imports this module.
"""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import openpnm as op

from ..geometry.bpp_microgrooves import (
    ROOT, CONFIG, OUTPUT_RELATIVE, build_paired_microgroove_geometry, add_bpp_microgrooves,
)
from ..steps.capillary_pressure_models import assign_capillary_entry_pressure

OUTPUT = ROOT / OUTPUT_RELATIVE / "g1_3_ip_diagnostic"
EVENT_NAMES = (
    "first_GDL_groove_interface_invasion", "first_groove_volume_node_invaded",
    "first_groove_axial_throat_invaded", "first_left_groove_mouth_breakthrough",
    "first_right_groove_mouth_breakthrough", "first_direct_GDL_channel_breakthrough",
    "first_any_channel_breakthrough",
)
FORBIDDEN = {
    "heat_transfer": "solve_heat_transfer", "vapor_diffusion": "solve_vapor_diffusion",
    "reduced_nucleation": "detect_reduced_nucleation",
    "interfacial_phase_change": "apply_interfacial_phase_change",
    "operating_point_generation": "run_operating_point_generation",
    "global_pseudotime": "run_global_pseudotime",
}


def diagnostic_config():
    """Explicit, preselected assumptions; never written into production configs."""
    return {
        "ideal_interface_factor": 0.05, "ideal_axial_factor": 0.05, "ideal_mouth_factor": 0.05,
        "interface_factors": [0.25, 1.0, 4.0],
        "groove_axial_entry_pressure_factor": 0.5, "mouth_entry_pressure_factor": 1.0,
        "primary_interface_factor": 1.0,
        "matched_added_volume_fractions": [0.05, 0.15, 0.30, 0.50],
        "primary_added_volume_fraction": 0.30, "refinement_segments": [15, 30, 60],
    }


def validate_config(settings):
    allowed = diagnostic_config()
    if set(settings) != set(allowed):
        raise ValueError("Unsupported/missing G1.3 diagnostic setting")
    factors = [settings[k] for k in allowed if k.endswith("factor")]
    factors += list(settings["interface_factors"])
    if not factors or not np.all(np.isfinite(factors)) or min(factors) < 0:
        raise ValueError("Entry-pressure factors must be finite and non-negative")
    if settings["primary_interface_factor"] not in settings["interface_factors"]:
        raise ValueError("Primary interface factor must be a member of the explicit sweep")
    fractions = list(settings["matched_added_volume_fractions"])
    if (not fractions or not np.all(np.isfinite(fractions)) or min(fractions) <= 0
            or max(fractions) > 1 or settings["primary_added_volume_fraction"] not in fractions):
        raise ValueError("Matched-volume fractions must lie in (0, 1] and include the primary fraction")
    if list(settings["refinement_segments"]) != [15, 30, 60]:
        raise ValueError("G1.3 refinement must explicitly use 15, 30 and 60 segments")


def clone_network(network):
    """Own project, copied arrays, no sphere/cylinder regeneration on cavities."""
    pn = op.network.Network(coords=network.coords.copy(), conns=network.conns.copy())
    for key in network.keys():
        pn[key] = network[key].copy()
    return pn


def original_capillary_pressures(flat):
    pn = clone_network(flat["network"])
    water = op.phase.Phase(network=pn, name="g13_gdl_water")
    config = flat["gdl_config"]
    temperature = float(config["fluid"]["temperature_k"])
    water["pore.temperature"] = temperature
    model = assign_capillary_entry_pressure(config, {"network": pn}, water)
    pressures = np.asarray(water["throat.entry_pressure"]).copy()
    if not np.all(np.isfinite(pressures)):
        raise ValueError("The configured GDL capillary model produced nonfinite pressures")
    positive = pressures[pressures > 0]
    if not positive.size:
        raise ValueError("No positive GDL entry pressure: a positive reference cannot be defined; no abs/clipping fallback")
    return pressures, float(np.median(positive)), {
        **model, "temperature_k": temperature,
        "surface_tension_n_per_m": float(config["fluid"]["surface_tension_n_per_m"]),
        "contact_angle_deg": float(config["gdl"]["contact_angle_deg"]),
        "reference_definition": "median of finite strictly positive original GDL throat entry pressures",
        "reference_pressure_pa": float(np.median(positive)),
        "nonpositive_original_pressure_count": int(np.count_nonzero(pressures <= 0)),
    }


def pressure_priority(physical_pressure, original_ids):
    """Order-preserving rank for IP, with exact ties resolved by original ID.

    OpenPNM's default np.argsort has unstable ties. This dimensionless priority
    is NOT a pressure: all reports/envelopes use unchanged physical Pa values.
    It only specifies a reproducible lexicographic tie policy through IP's
    public entry_pressure setting, without replacing the OpenPNM algorithm.
    """
    order = np.lexsort((original_ids, physical_pressure))
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(len(order))
    return ranks


def _label(pn, key, count):
    return np.asarray(pn.get(key, np.zeros(count, dtype=bool)), dtype=bool).copy()


def connected_path(case, step, target_pores, *, gdl_only=False):
    """Independent graph reconstruction/witness, not an invasion solver."""
    ps, ts = case["pore_sequence"], case["throat_sequence"]
    occupied_p = (ps >= 0) & (ps <= step)
    occupied_t = (ts >= 0) & (ts <= step)
    if gdl_only:
        occupied_t &= case["throat_gdl"]
    adj = [[] for _ in range(len(ps))]
    for t in np.flatnonzero(occupied_t):
        i, j = case["conns"][t]
        if not occupied_p[i] or not occupied_p[j]:
            raise AssertionError("Invaded throat has an uninvaded endpoint")
        adj[i].append((j, int(t))); adj[j].append((i, int(t)))
    parents = {int(i): (None, None) for i in case["inlets"] if occupied_p[i]}
    queue = deque(parents)
    targets = set(map(int, target_pores))
    while queue:
        i = queue.popleft()
        if i in targets:
            path, throats = [i], []
            while parents[i][0] is not None:
                i, t = parents[i]
                path.append(i); throats.append(t)
            return {"pores": list(map(int, path[::-1])), "throats": list(map(int, throats[::-1]))}
        for j, t in adj[i]:
            if j not in parents:
                parents[j] = (i, t); queue.append(j)
    return None


def _progress(case):
    ps, ts = case["pore_sequence"], case["throat_sequence"]
    last = int(max(ps.max(), ts.max()))
    steps = np.arange(last + 1)
    def cumulative(seq, weights):
        use = seq >= 0
        return np.cumsum(np.bincount(seq[use], weights=weights[use], minlength=last + 1))
    gp, gt = case["pore_gdl"], case["throat_gdl"]
    pv, tv = case["pore_volume_m3"], case["throat_volume_m3"]
    vgdl = cumulative(ps, pv * gp) + cumulative(ts, tv * gt)
    vgroove = cumulative(ps, pv * case["pore_groove"])
    # Under-rib storage: pores by y; throat volume at its conduit midpoint.
    yrib = case["rib_y_bounds_m"]
    pr = gp & (case["coords"][:, 1] >= yrib[0]) & (case["coords"][:, 1] <= yrib[1])
    ty = case["coords"][case["conns"], 1].mean(axis=1)
    tr = gt & (ty >= yrib[0]) & (ty <= yrib[1])
    gdl_void, groove_void = float(pv[gp].sum() + tv[gt].sum()), float(pv[case["pore_groove"]].sum())
    initial = float(pv[case["inlets"]].sum())
    pressure = np.zeros(last + 1)
    invaded = ts >= 0
    # Preserve negative physical pressures if ever configured; step 0 has no barrier.
    pressure[1:] = -np.inf
    np.maximum.at(pressure, ts[invaded], case["entry_pressure_pa"][invaded])
    pressure[1:] = np.maximum.accumulate(pressure[1:])
    data = {
        "step": steps, "gdl_liquid_volume_m3": vgdl, "groove_liquid_volume_m3": vgroove,
        "total_liquid_volume_m3": vgdl + vgroove,
        "added_invaded_volume_m3": vgdl + vgroove - initial,
        "initial_seed_volume_m3": np.full(last + 1, initial),
        "gdl_saturation": vgdl / gdl_void,
        "groove_saturation": vgroove / groove_void if groove_void else np.zeros(last + 1),
        "under_rib_gdl_saturation": (cumulative(ps, pv * pr) + cumulative(ts, tv * tr)) / (pv[pr].sum() + tv[tr].sum()),
        "invaded_gdl_pore_count": cumulative(ps, gp.astype(float)).astype(int),
        "pressure_envelope_pa": pressure, "removed_liquid_volume_m3": np.zeros(last + 1),
    }
    for gid in (0, 1):
        mask = case["pore_groove"] & (case["groove_id"] == gid)
        data[f"groove_{gid+1}_saturation"] = cumulative(ps, pv * mask) / pv[mask].sum() if mask.any() else np.zeros(last + 1)
    case.update(progress=data, gdl_void_volume_m3=gdl_void, groove_void_volume_m3=groove_void,
                initial_seed_volume_m3=initial)
    if not np.allclose(data["added_invaded_volume_m3"][0], 0, rtol=0, atol=1e-25):
        raise AssertionError("Initial inlet inventory must be recorded separately")


def stage(case, step):
    return {k: v[int(step)].item() for k, v in case["progress"].items()}


def _events(case):
    ps, ts = case["pore_sequence"], case["throat_sequence"]
    def first(seq, mask):
        hits = seq[mask & (seq >= 0)]
        return int(hits.min()) if hits.size else None
    specs = {
        EVENT_NAMES[0]: (first(ts, case["throat_interface"]), "throat_interface", False),
        EVENT_NAMES[1]: (first(ps, case["pore_groove"]), "pore_groove", False),
        EVENT_NAMES[2]: (first(ts, case["throat_axial"]), "throat_axial", False),
        EVENT_NAMES[3]: (first(ps, case["mouth_left"]), "mouth_left", False),
        EVENT_NAMES[4]: (first(ps, case["mouth_right"]), "mouth_right", False),
    }
    # A top-channel pore may first be reached through a groove. Test the
    # GDL-only invaded graph independently, rather than using its pore time.
    direct = None
    top = case["top_channel"]
    parent = np.arange(len(ps))
    has_inlet, has_top = np.zeros(len(ps), bool), np.zeros(len(ps), bool)
    has_inlet[case["inlets"]] = True; has_top[top] = True
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    edges = np.flatnonzero(case["throat_gdl"] & (ts >= 0))
    for t in edges[np.argsort(ts[edges])]:
        i, j = (root(int(p)) for p in case["conns"][t])
        if i != j:
            parent[j] = i
            has_inlet[i] |= has_inlet[j]; has_top[i] |= has_top[j]
        if has_inlet[i] and has_top[i]:
            direct = int(ts[t]); break
    specs[EVENT_NAMES[5]] = (direct, "top_channel", True)
    # Any-channel also includes a top-channel GDL pore reached indirectly
    # through a groove, even before the first GDL-only witness is completed.
    channels = case["mouth_left"] | case["mouth_right"]
    channels[top] = True
    any_step = first(ps, channels)
    specs[EVENT_NAMES[6]] = (any_step, "all_channels", False)
    events = {}
    for name, (s, target, gdl_only) in specs.items():
        event = {"case": case["name"], "event": name, "status": "NOT_REACHED" if s is None else "REACHED"}
        if s is not None:
            if target.startswith("throat_"):
                tids = np.flatnonzero(case[target] & (ts == s))
                targets = case["conns"][tids].ravel()
                if target == "throat_interface":
                    targets = targets[case["pore_groove"][targets]]
                elif target == "throat_axial":
                    targets = targets[ps[targets] == ps[targets].max()]
            elif target == "top_channel":
                targets = top
            elif target == "all_channels":
                targets = np.r_[top, np.flatnonzero(case["mouth_left"] | case["mouth_right"])]
            else:
                targets = np.flatnonzero(case[target] & (ps == s))
            witness = connected_path(case, s, targets, gdl_only=gdl_only)
            if not witness:
                raise AssertionError(f"Unconnected event: {name}")
            event.update(stage(case, s), witness_path=witness)
            if target.startswith("throat_"):
                event["event_throat_ids"] = tids.tolist()
        events[name] = event
    case["events"] = events


def run_ip_case(bundle, flat, physical_gdl_pressures, reference_pressure, *, name,
                interface_factor=0, axial_factor=0, mouth_factor=0, blocked=False):
    pn = clone_network(bundle["network"])
    pn["throat.original_id"] = np.arange(pn.Nt)
    n0, t0 = flat["network"].Np, flat["network"].Nt
    pn["pore.gdl"] = np.arange(pn.Np) < n0
    pn["throat.gdl"] = np.arange(pn.Nt) < t0
    if blocked:
        op.topotools.trim(network=pn, throats=np.flatnonzero(pn["throat.gdl_groove_interface"]))
    pc = np.full(pn.Nt, np.nan)
    gdl = pn["throat.gdl"]
    pc[gdl] = physical_gdl_pressures[pn["throat.original_id"][gdl]]
    for key, factor in (("gdl_groove_interface", interface_factor), ("groove_axial", axial_factor),
                        ("groove_channel_mouth", mouth_factor)):
        if not np.isfinite(factor) or factor < 0:
            raise ValueError("Entry-pressure factors must be finite and non-negative")
        pc[_label(pn, "throat." + key, pn.Nt)] = float(factor) * reference_pressure
    if not np.all(np.isfinite(pc)):
        raise ValueError("Every active throat must have finite physical entry pressure")
    phase = op.phase.Phase(network=pn, name="g13_ip_water")
    phase["pore.temperature"] = float(flat["gdl_config"]["fluid"]["temperature_k"])
    phase["throat.entry_pressure"] = pc
    phase["throat.ip_diagnostic_order_rank"] = pressure_priority(pc, pn["throat.original_id"])
    ip = op.algorithms.InvasionPercolation(network=pn, phase=phase)
    ip.settings["entry_pressure"] = "throat.ip_diagnostic_order_rank"
    inlets = np.asarray(flat["meta"]["bottom_face"], dtype=int)
    ip.set_inlet_BC(pores=inlets)
    # No outlet BC, trapping, pressure sink, residual phase or pc_curve().
    ip.run()
    case = {
        "name": name, "coords": pn.coords.copy(), "conns": pn.conns.copy(),
        "original_throat_id": pn["throat.original_id"].copy(),
        "pore_sequence": ip["pore.invasion_sequence"].copy(),
        "throat_sequence": ip["throat.invasion_sequence"].copy(),
        "pore_volume_m3": pn["pore.volume"].copy(), "throat_volume_m3": pn["throat.volume"].copy(),
        "entry_pressure_pa": pc.copy(), "ip_order_rank": phase["throat.ip_diagnostic_order_rank"].copy(),
        "pore_gdl": pn["pore.gdl"].copy(), "throat_gdl": gdl.copy(), "inlets": inlets.copy(),
        "top_channel": np.asarray(flat["meta"]["top_channel"], dtype=int).copy(),
        "groove_id": np.asarray(pn.get("pore.groove_id", np.full(pn.Np, -1)), dtype=int).copy(),
        "interface_factor": float(interface_factor), "axial_factor": float(axial_factor), "mouth_factor": float(mouth_factor),
        "groove_geometry": deepcopy(bundle["microgrooves"].get("grooves", [])),
        "segments": deepcopy(bundle["microgrooves"].get("segments", [])),
        "rib_y_bounds_m": [flat["meta"]["geometry"]["channel_left_width_m"],
                            flat["meta"]["geometry"]["channel_left_width_m"] + flat["meta"]["geometry"]["rib_width_m"]],
    }
    for out, prop in (("pore_groove", "pore.microgroove"), ("mouth_left", "pore.groove_mouth_left"),
                      ("mouth_right", "pore.groove_mouth_right"), ("throat_interface", "throat.gdl_groove_interface"),
                      ("throat_axial", "throat.groove_axial"), ("throat_mouth", "throat.groove_channel_mouth")):
        case[out] = _label(pn, prop, pn.Np if prop.startswith("pore.") else pn.Nt)
    case["original_gdl_arrays_identical"] = all(
        np.array_equal(pn[k][:len(flat["network"][k])], flat["network"][k], equal_nan=True)
        for k in flat["network"].keys())
    case["gdl_entry_pressures_identical"] = bool(np.array_equal(pc[gdl], physical_gdl_pressures))
    _progress(case)
    _events(case)
    return case


def verify_case(case):
    """Check every event increment, including loops and disconnected B0 nodes."""
    ps, ts = case["pore_sequence"], case["throat_sequence"]
    reachable = ps == 0
    connectivity = True
    # This checks chronological reachability independently of IP's heap.
    for t in np.flatnonzero(ts >= 0)[np.argsort(ts[ts >= 0])]:
        i, j = case["conns"][t]
        s = ts[t]
        if not (reachable[i] or reachable[j]):
            connectivity = False; break
        reachable[[i, j]] = True
        if ps[i] > s or ps[j] > s:
            connectivity = False; break
    p = case["progress"]
    checks = {
        "original_gdl_arrays_identical": case["original_gdl_arrays_identical"],
        "gdl_entry_pressures_identical": case["gdl_entry_pressures_identical"],
        "finite_entry_pressures": bool(np.isfinite(case["entry_pressure_pa"]).all()),
        "correct_inlets": bool(np.array_equal(np.flatnonzero(ps == 0), case["inlets"]) and case["pore_gdl"][case["inlets"]].all()),
        "all_invaded_nodes_connected_at_invasion": bool(connectivity and np.array_equal(reachable, ps >= 0)),
        "storage_identity_all_steps": bool(np.allclose(p["total_liquid_volume_m3"], p["gdl_liquid_volume_m3"] + p["groove_liquid_volume_m3"], rtol=1e-13, atol=1e-27)),
        "monotone_added_volume": bool(np.all(np.diff(p["added_invaded_volume_m3"]) >= -1e-26)),
        "no_liquid_removal": bool(np.all(p["removed_liquid_volume_m3"] == 0)),
    }
    return checks


def evaluate_experiment(settings=None):
    """In-memory experiment. Caller owns lifetime; CLI closes all own projects."""
    cfg = diagnostic_config() if settings is None else deepcopy(settings)
    validate_config(cfg)
    pair = build_paired_microgroove_geometry(CONFIG)
    flat, grooved = pair["flat"], pair["grooved"]
    pc, reference, capillary = original_capillary_pressures(flat)
    cases = []
    def add(bundle, name, **kw):
        case = run_ip_case(bundle, flat, pc, reference, name=name, **kw)
        cases.append(case)
        return case
    add(flat, "A_flat")
    add(grooved, "B0_blocked", blocked=True,
        axial_factor=cfg["groove_axial_entry_pressure_factor"], mouth_factor=cfg["mouth_entry_pressure_factor"])
    add(grooved, "B1_ideal", interface_factor=cfg["ideal_interface_factor"],
        axial_factor=cfg["ideal_axial_factor"], mouth_factor=cfg["ideal_mouth_factor"])
    for factor in cfg["interface_factors"]:
        add(grooved, f"B2_interface_{factor:g}", interface_factor=factor,
            axial_factor=cfg["groove_axial_entry_pressure_factor"], mouth_factor=cfg["mouth_entry_pressure_factor"])
    primary = next(c for c in cases if c["name"] == f'B2_interface_{cfg["primary_interface_factor"]:g}')
    refinements = []
    for n in cfg["refinement_segments"]:
        if n == 30:
            case = primary
        else:
            settings_n = {**flat["g1_settings"], "enabled": True,
                          "target_segment_length_m": flat["meta"]["geometry"]["rib_width_m"] / n}
            bundle = add_bpp_microgrooves(flat, settings_n)
            case = run_ip_case(bundle, flat, pc, reference, name=f"refinement_{n}",
                               interface_factor=cfg["primary_interface_factor"],
                               axial_factor=cfg["groove_axial_entry_pressure_factor"], mouth_factor=cfg["mouth_entry_pressure_factor"])
        refinements.append({"segments_per_groove": n, "case": case})
    common = min(c["progress"]["added_invaded_volume_m3"][-1] for c in cases)
    comparisons = []
    for fraction in cfg["matched_added_volume_fractions"]:
        target = fraction * common
        for case in cases:
            index = int(np.argmin(abs(case["progress"]["added_invaded_volume_m3"] - target)))
            comparisons.append({"case": case["name"], "comparison": "matched_added_volume", "fraction": fraction,
                                "target_added_volume_m3": target, **stage(case, index),
                                "volume_mismatch_m3": float(case["progress"]["added_invaded_volume_m3"][index] - target),
                                "channel_breakthrough": _breakthrough(case, index)})
    for case in cases:
        any_event = case["events"][EVENT_NAMES[-1]]
        mouth_events = [case["events"][k] for k in EVENT_NAMES[3:5] if case["events"][k]["status"] == "REACHED"]
        milestones = []
        if any_event["status"] == "REACHED":
            milestones += [("before_first_breakthrough", max(0, any_event["step"] - 1)),
                           ("first_any_breakthrough", any_event["step"])]
        if mouth_events:
            milestones.append(("first_groove_mouth_breakthrough", min(e["step"] for e in mouth_events)))
        for label, index in milestones:
            comparisons.append({"case": case["name"], "comparison": label + "_NOT_equal_volume",
                                **stage(case, index), "channel_breakthrough": _breakthrough(case, index)})
    a, b = cases[:2]
    blocked_checks = {
        "gdl_pore_sequences_exact": bool(np.array_equal(a["pore_sequence"], b["pore_sequence"][b["pore_gdl"]])),
        "gdl_throat_sequences_exact": bool(np.array_equal(a["throat_sequence"], b["throat_sequence"][b["throat_gdl"]])),
        "disconnected_grooves_uninvaded": bool(np.all(b["pore_sequence"][~b["pore_gdl"]] < 0)),
        "interfaces_actually_removed": bool(not b["throat_interface"].any()),
    }
    all_cases = cases + [r["case"] for r in refinements if r["case"] is not primary]
    verification = {"cases": {c["name"]: verify_case(c) for c in all_cases}, "blocked_control": blocked_checks,
                    "paired_gdl_array_equality": pair["gdl_array_equality"],
                    "refinement_same_gdl_and_groove_volume": bool(all(
                        c["original_gdl_arrays_identical"] and c["gdl_entry_pressures_identical"]
                        and np.isclose(c["groove_void_volume_m3"], primary["groove_void_volume_m3"], rtol=1e-13, atol=0)
                        for c in (r["case"] for r in refinements)))}
    reference_event = _first_mouth_event(primary)
    verification["refinement_summary"] = []
    for r in refinements:
        c = r["case"]; mouth = _first_mouth_event(c)
        verification["refinement_summary"].append({
            "segments_per_groove": r["segments_per_groove"],
            "groove_volume_m3": c["groove_void_volume_m3"],
            "first_any_channel": c["events"][EVENT_NAMES[-1]], "first_groove_mouth": mouth,
            "mouth_added_volume_difference_from_30_m3": (mouth["added_invaded_volume_m3"] - reference_event["added_invaded_volume_m3"])
                if mouth["status"] == reference_event["status"] == "REACHED" else None})
    verification["status"] = "PASS" if (all(all(v.values()) for v in verification["cases"].values())
        and all(blocked_checks.values()) and all(pair["gdl_array_equality"].values())
        and verification["refinement_same_gdl_and_groove_volume"]) else "FAIL"
    if verification["status"] != "PASS":
        raise AssertionError(f"G1.3 verification failed: {verification}")
    return {"config": cfg, "cases": cases, "refinements": refinements, "primary": primary,
            "comparisons": comparisons, "verification": verification, "capillary": capillary,
            "gdl_configuration": deepcopy(flat["gdl_config"]), "groove_configuration": deepcopy(grooved["g1_settings"]),
            "common_reachable_added_volume_m3": float(common)}


def _breakthrough(case, step):
    event = case["events"][EVENT_NAMES[-1]]
    return event["status"] == "REACHED" and step >= event["step"]


def _first_mouth_event(case):
    mouths = [case["events"][k] for k in EVENT_NAMES[3:5] if case["events"][k]["status"] == "REACHED"]
    return min(mouths, key=lambda e: e["step"]) if mouths else {"status": "NOT_REACHED"}


def matched_stage(experiment, case):
    return next(r for r in experiment["comparisons"] if r["case"] == case["name"]
                and r["comparison"] == "matched_added_volume"
                and r["fraction"] == experiment["config"]["primary_added_volume_fraction"])


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys); writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})


def export_experiment(experiment, folder):
    cfg, cases = experiment["config"], experiment["cases"]
    assumptions = {
        "status": "UNCALIBRATED TEST-ONLY THRESHOLDS; not G2 transport or a rectangular-meniscus model",
        "formula": "P_interface=alpha_i*P_ref; P_axial=alpha_g*P_ref; P_mouth=alpha_m*P_ref",
        **experiment["capillary"], "explicit_parameters": cfg,
        "tie_handling": "OpenPNM IP on dimensionless rank ordered by (physical entry pressure, original throat ID); no pressure perturbation. All reported pressures in physical Pa, never rank.",
        "trapping": False, "outlet_BC": False, "liquid_removal_volume_m3": 0,
        "seed_inventory": "Original bottom pores filled at step 0; counted in total liquid, excluded from added-volume proxy",
        "under_rib_storage": "GDL pore y and GDL throat midpoint y within [360,840] um; original void denominator",
        "continuous_drainage": False,
    }
    _json(folder / "ip_test_config.json", cfg)
    _json(folder / "ip_assumptions.json", assumptions)
    _json(folder / "ip_verification.json", experiment["verification"])
    all_cases = cases + [r["case"] for r in experiment["refinements"] if r["case"] is not experiment["primary"]]
    summaries, events, balances = [], [], []
    for c in all_cases:
        summaries.append({"case": c["name"], "Np": len(c["coords"]), "Nt": len(c["conns"]),
                          "inlet_count": len(c["inlets"]), "interface_factor": c["interface_factor"],
                          "axial_factor": c["axial_factor"], "mouth_factor": c["mouth_factor"],
                          "gdl_void_volume_m3": c["gdl_void_volume_m3"], "groove_void_volume_m3": c["groove_void_volume_m3"],
                          **stage(c, -1)})
        events.extend(c["events"].values())
        for i in range(len(c["progress"]["step"])):
            row = {"case": c["name"], **stage(c, i)}
            row["storage_residual_m3"] = row["total_liquid_volume_m3"] - row["gdl_liquid_volume_m3"] - row["groove_liquid_volume_m3"]
            balances.append(row)
        arrays = {k: v for k, v in c.items() if isinstance(v, np.ndarray)}
        arrays.update({"progress__" + k: v for k, v in c["progress"].items()})
        # Geometry, event witnesses, parameters and match state accompany arrays.
        metadata = {k: v for k, v in c.items() if not isinstance(v, np.ndarray) and k != "progress"}
        metadata["comparison_stages"] = [r for r in experiment["comparisons"] if r["case"] == c["name"]]
        arrays["metadata_json"] = np.array(json.dumps(metadata, allow_nan=False))
        np.savez_compressed(folder / (c["name"] + "_invasion.npz"), **arrays)
    _csv(folder / "ip_case_summary.csv", summaries)
    _csv(folder / "ip_invasion_events.csv", events)
    _csv(folder / "ip_breakthroughs.csv", [e for e in events if "breakthrough" in e["event"]])
    _csv(folder / "ip_volume_balance.csv", balances)
    _csv(folder / "ip_comparison_stages.csv", experiment["comparisons"])
    write_report(experiment, folder)


def write_report(experiment, folder):
    cap = experiment["capillary"]
    lines = ["# G1.3 — test-only invasion percolation", "",
        "Standalone, manually invoked filling experiment. No condensation, vapor/thermal solve or continuous liquid drainage.", "",
        "## Methods and isolation", "",
        "A single existing G1.1 paired builder generates the 320 × 1200 × 320 µm GDL. Each IP case uses a disposable copied network. "
        "The configured GDL capillary model is evaluated once on a GDL-only copy. No diameter model is applied to rectangular cavities. "
        "B0 physically removes the 144 interface edges. OpenPNM InvasionPercolation uses inlet BC only, without trapping or an outlet pressure sink.", "",
        f"GDL model: {cap['capillary_pressure_model_active']}; T={cap['temperature_k']} K; "
        f"sigma={cap['surface_tension_n_per_m']} N/m; theta={cap['contact_angle_deg']}°. "
        f"P_ref={cap['reference_pressure_pa']:.9g} Pa, median of strictly positive finite original GDL entries.", "",
        "Exact pressure ties are resolved by original throat ID via an order-preserving dimensionless priority property passed to IP. "
        "Physical entry pressures are unchanged. Pressure envelopes are maxima of the physical entries over the entire preceding invasion history, not medians or the last edge.", "",
        "## Equal added-volume comparison", "",
        "The inlet pores already contain liquid at step 0. The x-axis is additional invaded pore-plus-throat storage after subtracting that initial inventory; "
        "it is not a time-dependent injection rate. Common targets are fixed fractions of the maximum added volume reachable in every case. "
        "Nearest events produce the explicit mismatches below. Milestones in the CSV are separately marked NOT_equal_volume.", "",
        "| Case | Added target/actual [nL] | Mismatch [nL] | S_GDL | S_under-rib | Groove [nL] | S_groove | Channel reached | P envelope [Pa] |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    for c in experiment["cases"]:
        s = matched_stage(experiment, c)
        lines.append(f"| {c['name']} | {s['target_added_volume_m3']*1e12:.5g}/{s['added_invaded_volume_m3']*1e12:.5g} | "
            f"{s['volume_mismatch_m3']*1e12:.4g} | {s['gdl_saturation']:.5f} | {s['under_rib_gdl_saturation']:.5f} | "
            f"{s['groove_liquid_volume_m3']*1e12:.5g} | {s['groove_saturation']:.5f} | {s['channel_breakthrough']} | {s['pressure_envelope_pa']:.7g} |")
    lines += ["", "## Breakthrough and axial refinement", "",
              "All reached events have a connected inlet witness in ip_invasion_events.csv. Direct GDL breakthrough is checked on GDL edges only, "
              "so a channel-facing GDL pore reached through a groove does not falsely count as a direct path. Left/right mouths are distinguished.", "",
              "| Case | First any: added [nL] / envelope [Pa] | First mouth: added [nL] / envelope [Pa] |",
              "|---|---|---|"]
    def event_text(e):
        return "NOT_REACHED" if e["status"] != "REACHED" else f"{e['added_invaded_volume_m3']*1e12:.6g} / {e['pressure_envelope_pa']:.8g}"
    for c in experiment["cases"] + [r["case"] for r in experiment["refinements"] if r["case"] is not experiment["primary"]]:
        mouths = [c["events"][k] for k in EVENT_NAMES[3:5] if c["events"][k]["status"] == "REACHED"]
        mouth = min(mouths, key=lambda e: e["step"]) if mouths else {"status": "NOT_REACHED"}
        lines.append(f"| {c['name']} | {event_text(c['events'][EVENT_NAMES[-1]])} | {event_text(mouth)} |")
    lines += ["", "15/30/60 segment cases preserve the original GDL and total groove volume. Their event counts and breakthrough volumes may differ; "
              "this is discretization sensitivity, not an expectation of identical invasion sequences. "
              f"Assumed interface factors {experiment['config']['interface_factors']} span explicit barriers; "
              "axial and mouth factors remain separately fixed. No factor was selected to force a favorable result.", "",
              "| Segments/groove | First-mouth added volume difference from 30 segments [nL] |",
              "|---:|---:|"]
    for r in experiment["verification"]["refinement_summary"]:
        value = r["mouth_added_volume_difference_from_30_m3"]
        lines.append(f"| {r['segments_per_groove']} | {'NOT_REACHED' if value is None else format(value*1e12, '.8g')} |")
    lines += ["",
              "## Scientific interpretation", "",
              "**Q1 — Entry:** the blocked control never enters the disconnected grooves. All finite, accessible groove cases eventually enter "
              "in an unrestricted complete IP run. Early entry at matched storage is the useful distinction:", "",
              "| Case | First groove entry: added volume [nL] | History pressure envelope [Pa] |",
              "|---|---:|---:|"]
    for c in experiment["cases"]:
        ev = c["events"][EVENT_NAMES[0]]
        lines.append(f"| {c['name']} | " + ("NOT_REACHED | NOT_REACHED |" if ev["status"] != "REACHED"
                     else f"{ev['added_invaded_volume_m3']*1e12:.7g} | {ev['pressure_envelope_pa']:.8g} |"))
    target = matched_stage(experiment, experiment["primary"])["target_added_volume_m3"]
    occupied_names = [c["name"] for c in experiment["cases"] if matched_stage(experiment,c)["groove_liquid_volume_m3"] > 0]
    lines += ["", f"At the preselected {target*1e12:.7g} nL added-volume target, occupied-groove cases are: "
              f"{', '.join(occupied_names) if occupied_names else 'none'}. No thresholds were adjusted after this observation.", "",
              "**Q2 — Path to channel:** axial invasion and the mouth witnesses establish a connected capillary filling path for every "
              "unblocked case under the stated assumptions. The blocked case never reaches a mouth. "
              "These witnesses do not establish pressure-driven flow or a liquid discharge rate.", ""]
    later_mouth = all(_first_mouth_event(c)["status"] == "REACHED"
                     and _first_mouth_event(c)["step"] > c["events"][EVENT_NAMES[5]].get("step", np.inf)
                     for c in experiment["cases"][2:])
    if later_mouth:
        lines += ["For all tested unblocked cases, direct GDL-to-channel breakthrough precedes groove-mouth breakthrough. "
                  "This realization and these assumed barriers therefore do not demonstrate earlier first channel access through a groove.", ""]
    lines += [
              "**Q3 — Drainage improvement:** cannot be answered. Removed water is exactly zero. Lower GDL occupancy at equal added volume can be "
              "partly or entirely caused by extra groove storage. There is no transient liquid flow, outlet removal, steady-state flooding prediction or performance prediction.", "",
              "## Verification and reproduction", "",
              f"Numerical geometry/connectivity/storage checks: **{experiment['verification']['status']}**; see ip_verification.json. "
              "The rank tie policy gives exact flat/blocked GDL histories. All active physical entry pressures are finite. "
              "Per-case NPZ files include original IDs, geometry, pressure, labels, sequences, progress and event metadata.", "",
              "Run manually: `python scripts/run_microgroove_ip_test.py --run-once`. Without --run-once nothing runs. "
              "The process closes only its own OpenPNM projects in finally; run_manifest.json records monitored forbidden calls and before/after source hashes. "
              "No persistent setting is introduced; G1.2 transport_ready remains false. Main regressions are run separately from the IP-only experiment.", "",
              "No G2a or production liquid-water implementation is introduced."]
    regression_file = folder / "main_regression_test_results.json"
    if regression_file.is_file():
        records = json.loads(regression_file.read_text(encoding="utf-8"))
        lines += ["", "Separate existing regression executions (not part of the IP experiment):"]
        lines += [f"- `{r['test']}`: {'PASS' if r['returncode'] == 0 else 'FAIL'}; unchanged baseline." for r in records]
    (folder / "g1_3_implementation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def protected_hashes():
    """Check existing production sources/configs/notebooks and prior G1 outputs."""
    paths = []
    for sub in ("openpnm_project", "configs", "benchmark"):
        paths.extend(p for p in (ROOT / sub).rglob("*") if p.suffix in (".py", ".json", ".md", ".ipynb")
                     and "__pycache__" not in p.parts and "_runtime_validation_configs" not in p.parts)
    paths.extend(ROOT.glob("*.ipynb"))
    paths.extend(p for p in (ROOT / OUTPUT_RELATIVE).rglob("*") if p.is_file() and OUTPUT not in p.parents)
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


@contextmanager
def monitor_forbidden_calls(counts):
    """Actual call interception, not self-declared false manifest flags."""
    def reject(name):
        def fail(*args, **kwargs):
            counts[name] += 1
            raise RuntimeError("Forbidden solver/physics called in G1.3: " + name)
        return fail
    with ExitStack() as stack:
        for cls in (op.algorithms.FickianDiffusion, op.algorithms.FourierConduction,
                    op.algorithms.StokesFlow, op.algorithms.Drainage):
            name = cls.__name__ + ".run"
            counts[name] = 0
            stack.enter_context(patch.object(cls, "run", reject(name)))
        for module, attr in FORBIDDEN.items():
            target = importlib.import_module("openpnm_project.steps." + module)
            name = module + "." + attr
            counts[name] = 0
            stack.enter_context(patch.object(target, attr, reject(name)))
        yield


def run_once(settings=None, *, make_plots=True):
    """Called only by the explicit CLI. Failures propagate after checked cleanup."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    before = protected_hashes()
    workspace = op.Workspace()
    initial_projects = set(workspace.keys())
    counters = {}
    ip_calls = 0
    original_ip_run = op.algorithms.InvasionPercolation.run
    def counted_ip_run(algorithm, *args, **kwargs):
        nonlocal ip_calls
        ip_calls += 1
        return original_ip_run(algorithm, *args, **kwargs)
    manifest = {"test_name": "G1.3 isolated liquid IP", "test_only": True, "one_shot_execution": True,
        "pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat(), "run_status": "RUNNING",
        "output_directory": str(OUTPUT), "source_hashes_before": before, "automatic_test_deactivation": False,
        "test_specific_entry_assumptions": diagnostic_config() if settings is None else settings}
    error = None
    try:
        with monitor_forbidden_calls(counters), patch.object(op.algorithms.InvasionPercolation, "run", counted_ip_run):
            experiment = evaluate_experiment(settings)
            export_experiment(experiment, OUTPUT)
            if make_plots:
                from ..plotting.bpp_microgroove_ip_diagnostic import plot_experiment
                manifest["plots"] = [p.name for p in plot_experiment(experiment, OUTPUT)]
            manifest.update(gdl_configuration=experiment["gdl_configuration"],
                groove_configuration=experiment["groove_configuration"],
                inlet_definition={"source": "original meta.bottom_face", "count": len(experiment["cases"][0]["inlets"]),
                                  "pores": experiment["cases"][0]["inlets"].tolist()},
                capillary_pressure_model=experiment["capillary"], run_status="PASS")
    except BaseException as exc:
        error = exc
        manifest.update(run_status="FAIL", error_type=type(exc).__name__, error=str(exc))
    finally:
        for name in list(workspace.keys()):
            if name not in initial_projects:
                workspace.close_project(workspace[name])
        after = protected_hashes()
        changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        manifest.update(completed_at=datetime.now(timezone.utc).isoformat(), source_hashes_after=after,
            changed_protected_files=changed, production_files_modified=bool(changed),
            invasion_percolation_run_count=ip_calls,
            persistent_configuration_changed=any(k.startswith("configs/") or k.startswith("configs\\") for k in changed),
            forbidden_call_counts=counters,
            fourier_conduction_executed=bool(counters.get("FourierConduction.run", 0)),
            fickian_diffusion_executed=bool(counters.get("FickianDiffusion.run", 0)),
            stokes_flow_executed=bool(counters.get("StokesFlow.run", 0)),
            condensation_executed=any(v for k, v in counters.items() if "nucleation" in k or "phase_change" in k),
            automatic_test_deactivation=set(workspace.keys()) == initial_projects,
            lifetime="Own projects closed; subprocess exits after returning. No persistent activation setting exists.")
        if changed or not manifest["automatic_test_deactivation"] or any(counters.values()):
            manifest["run_status"] = "FAIL"
            error = error or RuntimeError("Isolation checks failed; see run_manifest.json")
        _json(OUTPUT / "run_manifest.json", manifest)
    if error is not None:
        raise error
    return manifest
