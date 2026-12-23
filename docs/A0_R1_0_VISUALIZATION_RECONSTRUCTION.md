# Reconstructing the V01–V12 micro-network figures

The case numbers refer to the analytical A0-R1.0 verification cases. They are separate physical fixtures or test scenarios, rather than versions of a single render. Their authoritative source is `outputs/structured_main/manual_reference_case/diagnostics/a0_r1_0/V01.json` through `V12.json`. The available reference images are seven grouped diagnostic figures. Some cases appear only in the original comparison matrix. The [case mapping](../outputs/reconstructed_visualizations/reconstruction_summary.md) records the source image, data and plot method for every case.

V01–V10 were reconstructed from their saved numerical fields. Some original JSONs omit point coordinates and pore diameters. For these cases the reconstruction reads the spacing and diameter settings from the hash-verified original fixture constructor and uses the saved indexed connectivity and throat diameters. The one V01 conduit calculation supplies its own measured fixture dimensions. V11 and V12 combine original saved data with separate replays of the original bridge, loop and forced-rewet fixtures. The spatial replay files contain reconstructed coordinates and transport fields and record the original result hashes. The terminal split lineage and throat volumes, and the forced-rewet volumes and contact flags, agree with the accepted numerical evidence.

The plots use the fixture's original XY view at equal axis scale. The topology can overlap in projection because several analytical branch fixtures are physically collinear. All links remain in the VTP, and the edge table identifies coincident links. Pore outline diameter is true scale by default. Throats are centerlines with explicit diameter data because most fixtures do not export physical conduit segment lengths. No solid mesh or meniscus surfaces are inferred. Blue identifies positive liquid inventory, including positive parcels below the activity threshold. The VTP retains the precise volume and saturation even for a parcel too small to resolve visually.

## Reproduce the figures

Run from the repository root in PowerShell. Use a fresh output directory so the command preserves any existing render.

```powershell
$pnmPython = (Get-Command python).Source

# Saved original result and the exact fixture geometry
& $pnmPython -B -m pnm_visualization.reconstruct --case v01 --validate --output tmp/reconstruction_v01
& $pnmPython -B -m pnm_visualization.reconstruct --case v01 v02 v03 --output tmp/reconstruction_selected

# Optional standalone recreation of the V11/V12 missing spatial states
$env:PYTHONPATH = '.;tests;tests/a0_r1_0'
& $pnmPython -B tests/replay_a0_reconstruction.py --output tmp/reconstruction_replayed_states

# All twelve, including the replayed states, with the 4 × 3 overview
& $pnmPython -B -m pnm_visualization.reconstruct --all --validate --overview `
    --regenerated tmp/reconstruction_replayed_states --output tmp/reconstruction_all
```

`--source` selects a directory holding copies of the original case JSON and reference PNG files. The loader requires case JSON hashes to match the accepted manifest. `--resolution` controls the minimum longest dimension and accepts a value of at least 3000 pixels. `--config` accepts JSON with a `resolution` value and `scale` object containing `pore` and `throat`. Both factors default to 1. The pore factor scales the plotted outline in coordinate units. The throat factor scales the displayed centerline stroke only. Neither factor changes the VTP geometry or data. If a separate replay is unavailable, the original portions of V11/V12 still render and the status records the missing spatial coverage.

The geometry adapter also accepts explicit NPZ mappings with `pore.coords`, `throat.conns`, and optional diameter arrays, a pair of SI CSV coordinate/connectivity tables, legacy ASCII POLYDATA VTK, ASCII VTP, and a network object exposing those mappings. None of those formats is substituted for the accepted V01–V12 JSON in this run. The available renderer uses Matplotlib and the editable ASCII VTP writer. PyVista/VTK Python packages were absent in the installed environment.

## Evidence and files

- [4 × 3 overview](../outputs/reconstructed_visualizations/overview/v01_v12_overview.png)
- [Case mapping and limitations](../outputs/reconstructed_visualizations/reconstruction_summary.md)
- [Aggregate numerical validation](../outputs/reconstructed_visualizations/validation/reconstruction_report.json)
- [Example per-stage validation](../outputs/reconstructed_visualizations/v12/v12_validation.json)
- [Independent spatial replay for V11](../outputs/reconstructed_visualizations/regenerated/v11_spatial_replay.json) and [V12](../outputs/reconstructed_visualizations/regenerated/v12_spatial_replay.json)

New source files are `pnm_visualization/reconstruct.py`, `reconstruction_data.py`, `reconstruction_export.py`, and `reconstruction_render.py` in the same package, plus `tests/replay_a0_reconstruction.py` and `tests/test_reconstruction_a0.py`. Each case directory contains a PNG, a VTP for each displayed state, a rendering config, metadata, numerical checks, and a side-by-side reference comparison. Production physics, original results and reference figures were preserved.
