"""Notebook presentation of the existing A0-R1.0 verification cases.

All physics and assertions are provided by the original runner and oracle.
"""
from __future__ import annotations

import copy
import sys
import tempfile
import traceback
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openpnm as op
import pandas as pd
from IPython.display import display
from matplotlib.patches import FancyArrowPatch

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", None)


def find_root():
    for path in (Path.cwd(), *Path.cwd().parents):
        if (path / "tests/a0_r1_0/run.py").is_file():
            if not (path / "openpnm_project" / "__init__.py").is_file():
                raise FileNotFoundError(f"Repository root {path} is missing the openpnm_project package.")
            return path
    raise FileNotFoundError("Open this notebook within the repository containing tests/a0_r1_0.")


ROOT = find_root()
for path in (ROOT, ROOT / "tests", ROOT / "tests/a0_r1_0", ROOT / "tests/step10e_fix_pre",
             ROOT / "tests/step10e_fix_pre2_level_a0"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run as runner
import oracle

SCRATCH = ROOT / "tmp" / ("a0_notebook_" + uuid.uuid4().hex[:12])
SCRATCH.mkdir(parents=True, exist_ok=False)
# The original V11/V12 checkpoint controls use TemporaryDirectory. This
# unique, per-session directory keeps them away from accepted results.
tempfile.tempdir = str(SCRATCH.resolve())
RESULTS = {}

REFERENCE_INPUTS = {
    "V01": {"edges": [[0, 1], [1, 2]], "reservoir_XB": -.22, "wet_XB": -.20,
            "g_mol_s": [1e-9, 2e-9], "geometry_diameters_um": [40, 20, 60], "spacing_um": 100},
    "V02": {"edges": [[0, 1]], "reservoir_XB": -.22, "wet_XB": -.20, "g_mol_s": 1e-9, "initial_pL": .5, "control_s": 1},
    "V03": {"edges": [[0, 1]], "reservoir_XB": -.18, "wet_XB": -.20, "g_mol_s": 1e-9, "initial_pL": .5, "control_s": 1},
    "V04": {"edges": [[0, 1]], "reservoir_XB": -.20, "wet_XB": -.20, "g_mol_s": 1e-9, "initial_pL": .5, "control_s": 1},
    "V05": {"edges": [[0, 1]], "relative_humidity": [.99, 1., 1.+1e-12, 1.01], "g_mol_s": 1e-9, "initial_pL": 0},
    "V06": {"edges": [[0, 1], [1, 2], [1, 3], [1, 4]], "diameters_um": [35, 20, 10, 5], "growth_angle_deg": 98},
    "V07": {"edges": [[0, 1], [1, 2], [1, 3], [1, 4]], "throat_capacity_pL": .2, "target_capacity_pL": .8, "owner_pore_pL": 1},
    "V08": {"edges": [[0, 1], [1, 2], [2, 3], [3, 4]], "channels": [0, 4], "initial_owner": 11, "initial_pores_pL": [1, 1], "throat_capacity_pL": .1},
    "V09": {"edges": [[0, 1]], "initial_pL": .5, "receding_angle_deg": 60, "diameter_um": 20, "reservoir_XB": -.18},
    "V10": {"edges": [[0, 1], [0, 2]], "initial_pL": [.875, .4], "signed_rates_pL_s": [.25, -.1], "reservoir_XB": -.25},
    "V11": {"merge_edges": [[0, 1], [1, 2], [2, 3]], "initial_pL": [1, .5], "bridge_fill_fraction": .9, "additional": "terminal bridge, alternate loop and refusal fixtures"},
    "V12": {"edges": [[0, 1], [1, 2], [0, 2]], "g_mol_s": [1e-9, 1e-9, 2e-9], "saturation_XB": [-.25, -.125, -.375], "fractions": [0, 1e-18, 8.81e-14, .5, "previous float", 1]},
}


def reference_parameters(case):
    """Show immutable reference targets and common inputs from the independent oracle."""
    return {"case": case, "temperature_K": str(oracle.T), "pressure_Pa": str(oracle.P),
            "water_density_kg_m3": str(oracle.RHO), "water_molar_mass_kg_mol": str(oracle.MW),
            "fixture_inputs": copy.deepcopy(REFERENCE_INPUTS[case]),
            "hand_targets": copy.deepcopy(runner.TARGETS[case])}


def _fixtures(value, prefix="result", parent=None):
    if isinstance(value, dict):
        if {"edges", "inventory", "boundary"}.issubset(value):
            yield prefix, value, parent
            return
        for key, child in value.items():
            yield from _fixtures(child, f"{prefix}.{key}", value)
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            yield from _fixtures(child, f"{prefix}[{i}]", value)


def _draw_fixture(label, fixture, state=None, flux=None, case=None):
    edges = np.asarray(fixture["edges"], dtype=int)
    inv = fixture["inventory"]
    volume = np.asarray((state or inv)["pore.liquid_volume"], dtype=float) * 1e15
    cap = np.asarray(inv["pore.liquid_capacity"], dtype=float) * 1e15
    tv = np.asarray((state or inv)["throat.liquid_volume"], dtype=float) * 1e15
    tc = np.asarray(inv["throat.liquid_capacity"], dtype=float) * 1e15
    diameter = np.asarray(fixture["diameter_m"], dtype=float) * 1e6
    conductance = np.asarray(fixture["prescribed_g"], dtype=float)
    channels = set(np.asarray(fixture["boundary"]["channel_pores"], dtype=int).tolist())
    xs = np.asarray(fixture["xs"], dtype=float)
    n = len(volume)
    fig, ax = plt.subplots(figsize=(max(8, n * 1.65), 3.8))
    pos = np.arange(n, dtype=float)
    for tid, (i, j) in enumerate(edges):
        rad = 0.18 if abs(i-j) > 1 else 0.0
        edge = FancyArrowPatch((pos[i], 0), (pos[j], 0), arrowstyle="-", mutation_scale=10,
                               connectionstyle=f"arc3,rad={rad}", linewidth=2,
                               color="#176a9b" if tv[tid] > 0 else "#888888")
        ax.add_patch(edge)
        y = -0.5 if tid % 2 == 0 else 0.38
        flux_label = "" if flux is None else f"\nJ={flux[tid]*1e12:+.3g} pmol/s"
        if case in {"V06", "V07", "V09", "V11"}:
            angle = 120 if case == "V09" else 98
            flux_label += f"\nhand Pc={oracle.entry(diameter[tid], angle):.4g} Pa"
        ax.text((pos[i]+pos[j])/2, y,
                f"t{tid}: d={diameter[tid]:.3g} µm\ng={conductance[tid]:.3g} mol/s\n{tv[tid]:.3g}/{tc[tid]:.3g} pL{flux_label}",
                ha="center", va="center", fontsize=7, bbox={"facecolor":"white","alpha":.82,"edgecolor":"none"})
    colors = ["#e7a840" if i in channels else "#3184b4" if volume[i] > 0 else "#e3e3e3" for i in range(n)]
    ax.scatter(pos, np.zeros(n), s=850, c=colors, edgecolors="#222222", zorder=4)
    for i in range(n):
        tag = "reservoir" if i in channels else "wet" if volume[i] > 0 else "dry"
        potential = (f"XB={float(fixture['boundary']['channel_log_xb']):.4g}"
                     if i in channels else f"Xs={xs[i]:.4g}")
        ax.text(pos[i], .04, f"p{i}", ha="center", va="center", fontsize=9, zorder=5)
        ax.text(pos[i], 1.02, f"{tag}\n{volume[i]:.3g}/{cap[i]:.3g} pL\n{potential}",
                ha="center", va="top", fontsize=7)
    ax.set_title(label + " — node IDs, modeled capacity and initial inventory")
    ax.set_xlim(-.7,max(.7,n-.3)); ax.set_ylim(-1.05,1.35); ax.axis("off")
    fig.tight_layout(); display(fig); plt.close(fig)


def _find_after(value, pore_count):
    if isinstance(value, dict):
        state = value.get("state")
        if isinstance(state, dict) and "pore.liquid_volume" in state and "throat.liquid_volume" in state:
            if len(state["pore.liquid_volume"]) == pore_count:
                return state
        for key, child in value.items():
            if key in {"fixture", "level", "native", "initial"}:
                continue
            found = _find_after(child, pore_count)
            if found is not None:
                return found
    elif isinstance(value, (list, tuple)):
        for child in value:
            found = _find_after(child, pore_count)
            if found is not None:
                return found
    return None


def _inventory_plot(case, result):
    initial = .5
    q = float(runner.TARGETS[case]["q"])
    hand = lambda seconds: initial + float(oracle.volume(q, seconds) / oracle.PL)
    xs = np.array([0., 1., float(runner.TARGETS[case]["depletion_s"])]) if case == "V03" else np.array([0., 1.])
    ys = np.array([hand(x) for x in xs])
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(xs, ys, "--", label="independent hand calculation")
    if case in ("V02", "V03"):
        value = result["one_second"]["post"]["state"]["pore.liquid_volume"][1] * 1e15
    else:
        value = initial
    observed_times, observed_volumes = [0, 1], [initial, value]
    if case == "V03":
        terminal = result["depletion"]["post"]["state"]
        observed_times.append(float(terminal["elapsed_time_s"]))
        observed_volumes.append(float(terminal["pore.liquid_volume"][1]) * 1e15)
    ax.scatter(observed_times, observed_volumes, label="actual initial / 1 s / terminal controls" if case == "V03" else "actual initial / 1 s control", zorder=3)
    ax.set(xlabel="physical time [s]", ylabel="pore liquid inventory [pL]", title=case + " one-second control")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); display(fig); plt.close(fig)


def run_case(case, parameters):
    if parameters != reference_parameters(case):
        raise ValueError("Reference settings are fixed by the original runner. Exploratory edits are not supported.")
    idx = int(case[1:]) - 1
    recorder = runner.Case(case)
    workspace = op.Workspace()
    existing = set(workspace.keys())
    try:
        result = runner.CASES[idx](recorder)
        table = pd.DataFrame(recorder.rows)
        counts = table["status"].value_counts().to_dict()
        RESULTS[case] = {"counts": counts, "rows": recorder.rows}
        print(case, counts, "- fresh calculation using the original fixture and oracle")
        display(table[["check", "model", "manual", "actual", "units", "absolute_error", "relative_error", "tolerance", "status"]])
        fixtures = list(_fixtures(result))
        if fixtures:
            if case == "V05":
                # The accumulation event belongs to the 1.01 RH fixture;
                # do not display it as the after-state of the 0.99 fixture.
                label, fixture, parent = "result.1.01.fixture", result["1.01"]["fixture"], result["1.01"]
            else:
                label, fixture, parent = fixtures[0]
            level = parent.get("level", parent.get("initial")) if isinstance(parent, dict) else None
            flux = level.get("signed_water_a_to_b") if isinstance(level, dict) else None
            if flux is not None and len(flux) != len(fixture["edges"]):
                flux = None
            _draw_fixture(label, fixture, flux=flux, case=case)
            after = _find_after(result, len(fixture["inventory"]["pore.liquid_volume"]))
            if after is not None and len(after["throat.liquid_volume"]) == len(fixture["edges"]):
                _draw_fixture(label + " — first available computed state", fixture, after, case=case)
            if len(fixtures) > 1:
                print(f"Representative graph shown; all {len(fixtures)} returned fixture variants were executed by the original case.")
            if case == "V12":
                for endpoint in result["endpoint_probes"][-2:]:
                    _draw_fixture("V12 prescribed " + endpoint["label"] + " (not an autonomous transition)",
                                  endpoint["fixture"], flux=endpoint["level"]["signed_water_a_to_b"])
        else:
            print("No graph-shaped fixture was returned; inspect the original result and comparison table.")
        if case in ("V02", "V03", "V04"):
            _inventory_plot(case, result)
        return result
    except Exception:
        RESULTS[case] = {"counts": {"BLOCKED": 1}, "rows": recorder.rows}
        print(case, "BLOCKED — exception from the original case or notebook display:")
        traceback.print_exc()
        return None
    finally:
        for name in set(workspace.keys()) - existing:
            workspace.close_project(workspace[name])


def show_matrix():
    rows=[]
    for i in range(1,13):
        case=f"V{i:02}"; counts=RESULTS.get(case, {}).get("counts", {})
        rows.append({"case":case, **{k:counts.get(k,0) for k in ("PASS","FAIL","UNSUPPORTED","BLOCKED")},
                     "run":case in RESULTS})
    table=pd.DataFrame(rows); display(table)
    totals={k:int(table[k].sum()) for k in ("PASS","FAIL","UNSUPPORTED","BLOCKED")}
    print("Fresh totals:",totals,"; accepted benchmark: 191 PASS, 0 FAIL, 3 UNSUPPORTED")
    expected_pass = [23,7,9,6,23,11,12,22,7,8,14,49]
    expected_unsupported = [0,0,0,0,0,0,0,1,0,0,1,1]
    if (not table["run"].all() or totals != {"PASS":191,"FAIL":0,"UNSUPPORTED":3,"BLOCKED":0}
            or table["PASS"].tolist() != expected_pass or table["UNSUPPORTED"].tolist() != expected_unsupported):
        raise AssertionError("Fresh results do not reconcile with the accepted case counts; inspect the table.")
