# Model status and usage

This document records the current implementation state of `water_transport_pnm` after the recent operating-point, sweep, Fig. 6b, XRM-comparison, and notebook consolidation steps.

## Workflow structure

Main user-facing entry points:
- [run_main_openpnm_case.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/run_main_openpnm_case.py)
- [structured_openpnm_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_openpnm_workflow.ipynb)
- [configs/main_simulation_config.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/configs/main_simulation_config.json)

Shared pipeline modules:
- [openpnm_project/pipeline.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/pipeline.py)
- [openpnm_project/config.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/config.py)
- [openpnm_project/analysis.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/analysis.py)
- [openpnm_project/visualization.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/visualization.py)
- [openpnm_project/plotting/main_figures.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/plotting/main_figures.py)
- [openpnm_project/plotting/sweep_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/plotting/sweep_comparison.py)

Important step modules:
- `operating_point_inputs.py`
- `operating_point_boundary_conditions.py`
- `operating_point_generation.py`
- `network_creation.py`
- `case_setup.py`
- `invasion.py`
- `diffusion.py`
- `oxygen_diffusion.py`
- `vapor_diffusion.py`
- `heat_transfer.py`
- `relative_humidity.py`
- `condensation_detection.py`
- `liquid_distribution.py`
- `xrm_comparison.py`

## Shared execution path

The script and notebook both call the same pipeline through `run_main_cases(...)`.

Current per-case sequence:
1. load base config
2. resolve runtime overrides and input mode
3. load operating points
4. apply one resolved operating point to the working config
5. resolve model choices and dependencies
6. build geometry
7. create numerical setup and OpenPNM network
8. derive operating-point boundary conditions
9. run enabled support-field models for heat, vapor, and RH
10. generate a liquid state through invasion/percolation-based selection
11. run OpenPNM Fickian oxygen diffusion through the selected liquid state
12. write summaries, traceability JSON files, and plots

## Operating-point input modes

Implemented in [openpnm_project/steps/operating_point_inputs.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_inputs.py).

Supported input modes:
- `manual`
- `synthetic_sweep`
- `notebook_override`
- `experimental_csv`

Important sweep behavior:
- `zip` / `broadcast` / `paired` modes expect compatible array lengths
- `cartesian_product` creates the full RH × current-density grid needed for Fig. 6b-style curves

## Boundary-condition formulas

Implemented in [openpnm_project/steps/operating_point_boundary_conditions.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_boundary_conditions.py).

Water generation:
```python
water_generation_molar_flux_mol_per_m2_s = current_density_a_per_m2 / (2.0 * FARADAY_CONSTANT_C_PER_MOL)
water_generation_mass_flux_kg_per_m2_s = water_generation_molar_flux_mol_per_m2_s * WATER_MOLAR_MASS_KG_PER_MOL
```

Heat generation:
```python
heat_flux_w_per_m2 = current_density_a_per_m2 * overpotential_v
```

Saturation pressure:
- `water_saturation_pressure_pa(temperature_k)`
- Buck equation over liquid water

Derived gas and vapor terms:
```python
p_h2o_channel_pa = relative_humidity_cathode * water_saturation_pressure_pa(temperature_k)
p_dry_pa = total_pressure_pa - p_h2o_channel_pa
p_o2_channel_pa = oxygen_mole_fraction_dry_air * p_dry_pa
c_o2_channel_mol_per_m3 = p_o2_channel_pa / (GAS_CONSTANT_J_PER_MOL_K * temperature_k)
c_o2_cl_side_estimate_mol_per_m3 = c_o2_channel_mol_per_m3 * (1.0 - oxygen_utilization)
c_h2o_channel_mol_per_m3 = p_h2o_channel_pa / (GAS_CONSTANT_J_PER_MOL_K * temperature_k)
c_h2o_sat_mol_per_m3 = water_saturation_pressure_pa(temperature_k) / (GAS_CONSTANT_J_PER_MOL_K * temperature_k)
```

## Liquid-generation model status

Current generated liquid amount is based on a mass balance in [openpnm_project/steps/operating_point_generation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_generation.py).

Current logic:
```python
generated_water_mol = water_generation_molar_flux_mol_per_m2_s * generation_area_m2 * pseudo_time_s
generated_water_kg = generated_water_mol * WATER_MOLAR_MASS_KG_PER_MOL
generated_water_volume_m3 = generated_water_kg / water_density_kg_per_m3
```

That generated liquid volume is then mapped onto the invasion/percolation order until the selected invaded volume matches the required liquid volume as closely as possible.

This means the current model is:
- operating-point-driven
- mass-balance-constrained for liquid amount
- invasion/percolation-based for liquid placement
- not a transient phase-change solver

## Current OpenPNM usage

Direct OpenPNM algorithms currently used:
- `openpnm.network.Cubic(...)`
- `openpnm.phase.Water(...)`
- `openpnm.phase.Air(...)`
- `openpnm.algorithms.InvasionPercolation(...)`
- `openpnm.algorithms.FickianDiffusion(...)`

Current physical meaning of those steps:
- invasion order defines capillary-accessible liquid placement order
- selected liquid occupancy modifies gas transport paths
- oxygen diffusion is solved on the current water-blocked network using OpenPNM Fickian diffusion

## What is still simplified

These parts are still first-order approximations:
- artificial geometry is still the default geometry source
- vapor diffusion is heuristic rather than a full OpenPNM vapor-transport solve
- heat transfer is uniform temperature rather than a spatial thermal field solve
- RH is reconstructed from heuristic vapor and saturation concentration
- condensation detection is a threshold/proxy criterion rather than a full coupled condensation/evaporation model
- XRM comparison is optional postprocessing and does not alter simulation physics

## Model choices and optional layers

Runtime model switches are configured in `model_choices` and validated in [openpnm_project/config.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/config.py).

Current default modes correspond to the currently implemented workflow:
- oxygen diffusion: `fickian`
- water source: `operating_point_flux`
- vapor diffusion: `heuristic`
- heat transfer: `uniform`
- relative humidity: `from_vapor_and_temperature`
- condensation detection: `rh_greater_than_one`
- liquid distribution: `invasion_percolation_surrogate`
- electrochemistry: `external_operating_point`
- XRM comparison: `disabled`

Optional XRM comparison is implemented in [openpnm_project/steps/xrm_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/xrm_comparison.py) and currently supports:
- `npy`
- `csv_profile`

## Notebook runtime philosophy

The main notebook should remain a front-end only.

It currently:
- loads the base JSON config
- exposes runtime choices as editable variables
- writes `configs/_notebook_runtime_config.json`
- calls the same `run_main_cases(...)` pipeline as the main script
- displays the returned bundle summaries and saved figures
- optionally regenerates Fig. 6b-style sweep plots from `sweep_summary_table.csv`
- optionally compares already completed sweeps through `sweep_comparison.py`

## Output traceability

Per-case output folders currently store:
- `operating_point_input.json`
- `model_choices.json`
- `derived_boundary_conditions.json`
- `config_snapshot.json`
- step summaries
- case summary JSON
- selected liquid distribution plots
- oxygen diffusion plots
- RH diagnostic plots

Synthetic sweeps additionally write:
- `sweep_summary_table.csv`
- `sweep_summary_table.json`
- sweep summary plots
- Fig. 6b-style grouped plots when enabled
- sweep manifests and optional comparison outputs

## Recommended use right now

Use the current project for:
- qualitative single-case operating-point studies
- RH / current-density trend studies
- comparative sweeps where one main design parameter changes
- generating reproducible traceability files for each case
- optional simple XRM metric comparison after a run

Do not interpret the present workflow as:
- a fully coupled PEMFC electrochemistry model
- a quantitative phase-change solver
- a validated thermal or vapor-transport model
- a direct replacement for full experimental image-based liquid-transport validation
