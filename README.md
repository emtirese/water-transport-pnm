# water_transport_pnm

`water_transport_pnm` is a structured OpenPNM-based PEMFC GDL water-transport workflow for qualitative operating-point and parametric-sweep studies.

## Purpose

The current workflow takes externally supplied operating points and estimates how generated liquid water is distributed in a representative GDL pore network. It is designed for reproducible single-case runs, synthetic sweeps, notebook-driven studies, and optional post-run sweep comparison.

## Current modelling scope

- operating-point-driven rather than fully polarization-solved
- current density drives water generation through Faraday's law
- overpotential drives heat flux through `q_dot = current_density * overpotential`
- generated liquid amount is constrained by a water mass balance with pseudo-time scaling
- liquid placement follows invasion/percolation order in the OpenPNM network
- oxygen diffusion is solved with OpenPNM Fickian diffusion through the water-blocked network
- vapor diffusion can use either a heuristic field or an OpenPNM Fickian diffusion solve, depending on model choices
- heat transfer is still a uniform-temperature approximation
- condensation/phase-change coupling is available in staged forms, but heat-transfer and evaporation coupling are still incomplete

## Network geometry

The current reference case uses `network.geometry_mode = "structured_cubic"`.
Its physical GDL dimensions plus `nx`, `ny`, and `nz` are the only grid inputs:
`dx = Lx/nx`, `dy = Ly/ny`, and `dz = Lz/nz`.  These spacings define regular
thermal control volumes; they are never derived from gas-pore or throat radii.
Those radii remain exclusively part of the vapor conduit geometry.

`geometry_mode = "xrm"` is reserved for a future imported image-derived
network.  It will use each coordinate connection's `L_ij` and orientation
`n_ij`, then `k_eff,ij = n_ij^T K n_ij`.  Its thermal conductance additionally
requires an imported/defined effective interface area; the code intentionally
refuses to substitute a throat area.

## Reduced predictor/corrector diagnostic states

Completed `reduced_aghighi_2017` cases expose lightweight copied snapshots in
`result["reduced_diagnostic_states"]`. `dry_predictor` is the dry vapor/RH
solution before Eq. 16 interface enforcement. `saturated_predictor` uses the
same predictor temperature with the Eq. 16/Eq. 17 saturated-interface vapor
re-solve. `latent_corrected` uses the same interface topology after the
existing one-pass latent-heat temperature correction. By construction,
`T_dry_predictor == T_saturated_predictor`; temperature changes only between
the second and third state. These are diagnostics, not additional solves.

## Main entry points

- Main script: [run_main_openpnm_case.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/run_main_openpnm_case.py)
- Main notebook: [structured_openpnm_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_openpnm_workflow.ipynb)
- Main config: [configs/main_simulation_config.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/configs/main_simulation_config.json)

Auxiliary workflows still kept separately:
- Base benchmark notebook: [base_invasion_diffusion_test_case.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/base_invasion_diffusion_test_case.ipynb)
- Groove workflow notebook: [structured_groove_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_groove_workflow.ipynb)

## Groove workflow additions

The separate groove workflow now supports:
- a flat-rib / no-groove baseline case
- an optional groove-density sweep at one fixed groove angle
- liquid-water saturation outputs for the GDL

Enable the no-groove baseline or density sweep in:
- [configs/groove_analysis_config.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/configs/groove_analysis_config.json)

Example:

```json
"groove_density_sweep": {
  "enabled": true,
  "fixed_angle_deg": 45,
  "include_no_groove_baseline": true,
  "cases": [
    { "name": "no_groove", "groove_count": 0 },
    { "name": "low_density", "groove_count": 1 },
    { "name": "medium_density", "groove_count": 3 },
    { "name": "high_density", "groove_count": 5 }
  ]
}
```

The saturation outputs use the preferred term `liquid-water saturation` or `water-filled pore fraction`.
For each case, the groove workflow now reports:
- `S_total_GDL`
- `S_under_rib`
- `S_under_groove`
- `S_under_channel`

If pore volumes are available, these are volume-weighted.
If pore volumes are missing, the workflow falls back to an unweighted water-filled pore fraction and logs the fallback.

The new groove-water plots include:
- `water_saturation_xy_<case>.png`
- `water_saturation_z_profile_vs_groove_angle.png`
- `water_saturation_z_profile_vs_groove_density.png`
- `water_saturation_summary_vs_groove_angle.png`
- `water_saturation_summary_vs_groove_density.png`

Additional baseline-vs-grooved comparison outputs include:
- `baseline_vs_grooved_saturation_summary.png`
- `baseline_vs_grooved_breakthrough.png`
- `baseline_vs_grooved_xy_maps.png`

## Run from terminal

From the project root:

```powershell
python run_main_openpnm_case.py --config configs/main_simulation_config.json
```

Examples:

```powershell
python run_main_openpnm_case.py --config configs/main_simulation_config.json --input-mode manual
python run_main_openpnm_case.py --config configs/main_simulation_config.json --input-mode synthetic_sweep
python run_main_openpnm_case.py --config configs/main_simulation_config.json --input-mode experimental_csv --experimental-csv data/operating_points.csv
```

## Run from notebook

Open [structured_openpnm_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_openpnm_workflow.ipynb) with the `pnm_env` kernel.

The notebook remains a front-end only. It:
- loads `configs/main_simulation_config.json`
- builds a runtime override config
- writes [configs/_notebook_runtime_config.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/configs/_notebook_runtime_config.json)
- calls the same shared `run_main_cases(...)` pipeline used by the script
- displays case summaries, figures, sweep outputs, and optional sweep comparisons

## Single-case workflow

Use one of these modes:
- `manual`: use the operating point already stored in the main JSON config
- `notebook_override`: supply one operating point directly in the notebook
- `experimental_csv`: later load one or multiple operating points from CSV

Per-case traceability files include:
- `operating_point_input.json`
- `model_choices.json`
- `derived_boundary_conditions.json`
- `config_snapshot.json`
- case summary JSON files

## Synthetic sweep workflow

Use `input_mode = synthetic_sweep` and a sweep block with `sweep_mode = cartesian_product` when you want Fig. 6b-style trends.

Current main config keeps safe defaults:
- `synthetic_sweep.enabled = false`
- `synthetic_sweep.sweep_mode = cartesian_product`
- sweep arrays are usually supplied from the notebook runtime config

Synthetic sweep outputs include:
- `sweep_summary_table.csv`
- `sweep_summary_table.json`
- sweep manifest files
- aggregate sweep plots
- Fig. 6b-style grouped plots when enabled

## Fig. 6b-style plots

The shared plotting pipeline can write these automatically when sweep summaries are available:
- `fig6b_saturation_vs_current_density_by_rh.png`
- `fig6b_under_rib_saturation_vs_current_density_by_rh.png`
- `fig6b_under_channel_saturation_vs_current_density_by_rh.png`
- `fig6b_under_rib_channel_ratio_vs_current_density_by_rh.png`

The main notebook also contains a fallback plotting cell that regenerates them from `sweep_summary_table.csv` if needed.

These figures are diagnostic trend plots and not direct reproductions of the paper because the current vapor and heat models are still simplified.

## Sweep-to-sweep comparison

Completed sweeps can be compared without rerunning simulations through:
- [openpnm_project/plotting/sweep_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/plotting/sweep_comparison.py)

The main notebook exposes:
- `RUN_SWEEP_COMPARISON`
- `SWEEP_COMPARISON_PATHS`

This produces combined tables, line plots, scatter plots, optional heatmaps, and a sweep comparison manifest.

## Output structure

Main outputs are written under:
- [outputs/structured_main](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main)

Validation and comparison outputs are written under:
- [outputs/comparison_panels](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/comparison_panels)

Typical per-case outputs:
- operating-point input JSON
- model-choice JSON
- derived boundary-condition JSON
- config snapshot
- step summaries
- case summaries
- selected liquid distribution plot
- diffusion and RH diagnostic plots
- optional sweep summary outputs

## Validation suite

Validation-folder generation is available through:
- [run_validation_suite.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/run_validation_suite.py)

Examples:

```powershell
python run_validation_suite.py --model-comparison internal_B2_three_case --core-only
python run_validation_suite.py --validation Tranter2020_capillary_relative_diffusivity
python run_validation_suite.py --validation all --supplementary
python run_validation_suite.py --validation all --diagnostics
```

The validation configs live under:
- [configs/validation](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/configs/validation)

The validation framework keeps:
- per-case simulation outputs under `outputs/structured_main/<placement_model>/<case_name>`
- cross-case comparison plots and manifests under `outputs/comparison_panels/<validation_folder>`

Each validation folder writes:
- `README.md`
- `validation_config_snapshot.json`
- `validation_summary.csv`
- `validation_summary.json`
- `validation_manifest.json`
- `plot_manifest.json`

Plot categories are tracked through:
- [docs/plot_inventory.md](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/docs/plot_inventory.md)
- [outputs/comparison_panels/plot_inventory.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/comparison_panels/plot_inventory.json)

## Current physical limitations

The current model is:
- operating-point-driven
- mass-balance-constrained for liquid amount
- invasion/percolation-based for liquid placement
- OpenPNM Fickian for oxygen diffusion
- heuristic for vapor transport
- uniform for heat transfer
- not yet a fully coupled phase-change PEMFC pore-network model

Additional factual notes:
- B2 validation uses OpenPNM Fickian vapor diffusion when that mode is selected.
- evaporation is not active.
- current/RH sweeps are independent steady or pseudo-steady cases, not transient simulations.
- paper-linked validation folders may be direct, surrogate, qualitative, or internal depending on available data and active models.

For a fuller description of the present architecture, formulas, supported modes, and model limitations, see [docs/model_status_and_usage.md](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/docs/model_status_and_usage.md).
