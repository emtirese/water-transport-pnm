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

## Transport Constraints

The reduced benchmark uses a dedicated `transport_constraints` section in
`config/groove_openpnm_case.json` to control how strictly the lateral
under-rib drainage concept is enforced.

- `inlet_band_fraction_of_rib`
  Recommended `0.10 to 0.30`. Smaller values localize the water source more
  strongly around the under-rib center.

- `channel_capture_rows`
  Recommended `1 to 2`. Larger values make it easier for the invaded path to
  reach the channel-side outlet.

- `inactive_entry_pressure_pa`
  Recommended `1e7 to 1e10 Pa`. Larger values suppress invasion through
  non-preferred throats more strongly.

- `inactive_conductance_scale`
  Recommended `1e-12 to 1e-8`. Smaller values suppress post-breakthrough flow
  bypass through non-preferred throats more strongly.

- `gif_n_frames`
  Recommended `12 to 24`. This changes only the smoothness of the time
  evolution GIF and does not affect the physics.

These are reduced-model tuning parameters, not direct PEMFC material
constants. They should be varied carefully and checked with the notebook
sensitivity section before drawing conclusions from the ranking.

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
