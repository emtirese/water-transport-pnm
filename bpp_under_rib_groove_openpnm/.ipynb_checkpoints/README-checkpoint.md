# BPP Under-Rib Groove OpenPNM Benchmark

This project is a reduced OpenPNM benchmark for comparing under-rib groove
orientations against the screening model in
`bpp_groove_water_transport.py`.

It is intentionally simpler than a full PEMFC GDL + BPP model. The goal is to
isolate the cross-rib drainage effect and compare `0`, `30`, `45`, and
`90 deg` groove concepts using one consistent network setup.

## Folder Layout

- `config/groove_openpnm_case.json`
  Main user-editable configuration.

- `src/groove_openpnm_case.py`
  Reusable OpenPNM helper functions for building the network, assigning groove
  properties, running invasion, estimating post-invasion liquid transport, and
  plotting the comparison.

- `notebooks/run_bpp_groove_openpnm_case.ipynb`
  Main notebook to run the benchmark and inspect results interactively.

- `outputs/`
  Target folder for figures and CSV outputs.

## Environment

Use the OpenPNM Jupyter environment registered on this machine as `pnm_env`.

Interpreter path:

`C:\Users\s.erdogan\AppData\Local\miniconda3\envs\pnm_env\python.exe`

If the notebook opens with a different kernel, switch it manually to `pnm_env`
before running the cells.

## What This Benchmark Does

For each configured groove angle, the model:

1. Builds a thin cubic network representing a reduced under-rib drainage layer.
2. Marks throats inside one representative groove corridor with the target angle.
   In the reduced benchmark, oblique grooves are represented as a stepped
   preferential band across the cubic network.
3. Assigns groove throats a different diameter and contact angle than the background.
4. Runs `InvasionPercolation` from the rib side toward the channel edge.
5. Identifies the invaded connected path that reaches the outlet.
6. Runs `StokesFlow` on the invaded liquid path as a proxy for drainage capacity.
7. Converts the resulting flow rate into a relative drainage time.
8. Compares the OpenPNM trend to the theoretical `1 / sin^2(beta)` trend.

## Physical Interpretation

This is still a screening benchmark, not a validated predictive PEMFC model.

It is useful for answering:

- Does the OpenPNM trend rank `90 deg > 45 deg > 30 deg >> 0 deg`?
- How sensitive is that trend to throat size, contact angle, and groove density?
- Does a direct connected groove pathway appear only when the orientation points toward the channel edge?

It is not yet a full representation of:

- detailed BPP surface micro-topography
- film flow
- dynamic contact-angle hysteresis
- coupled GDL/BPP interface mechanics
- full PEMFC operating conditions

## Suggested Next Step

If this reduced benchmark behaves sensibly, the next extension is to embed the
groove layer as a special top region on top of a GDL-like bulk network and
reuse your existing GDL invasion workflow.
