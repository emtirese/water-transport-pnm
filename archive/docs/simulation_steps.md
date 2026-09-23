# Structured OpenPNM workflow summary

This note describes the current execution structure, model formulas, and file
responsibilities in `water_transport_pnm`.

## Entry points

- Main script:
  [run_main_openpnm_case.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/run_main_openpnm_case.py)
- Main notebook:
  [structured_openpnm_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_openpnm_workflow.ipynb)
- Permanent simple benchmark:
  [base_invasion_diffusion_test_case.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/base_invasion_diffusion_test_case.ipynb)

The script and notebook both use:

- `openpnm_project.pipeline.run_main_cases(...)`

The per-case execution path is:

- `openpnm_project.pipeline.run_main_case_stepwise(...)`

## Workflow order

1. Load config and validate inputs
2. Load operating-point cases
3. Resolve model choices and validate dependencies
4. Apply one resolved operating point to the working config
5. Build geometry
6. Create numerical setup
7. Create OpenPNM network
8. Set phases and transport properties
9. Derive operating-point boundary conditions
10. Run enabled support fields for heat, vapor, and RH
11. Run enabled liquid-distribution model
12. Run enabled oxygen diffusion through the current liquid state
13. Write summaries, figures, and derived boundary-condition outputs

## Input modes

Implemented in:

- [openpnm_project/steps/operating_point_inputs.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_inputs.py)

Supported modes:

- `manual`
- `synthetic_sweep`
- `notebook_override`
- `experimental_csv`

Current mode behavior:

- `manual` reads `manual_operating_point`
- `synthetic_sweep` reads arrays from `synthetic_sweep`
- `notebook_override` accepts one operating-point dictionary from the notebook
- `experimental_csv` reads a CSV when enabled

## Model-choice switches

Resolved in:

- [openpnm_project/config.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/config.py)

Applied in:

- [openpnm_project/pipeline.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/pipeline.py)

Current switch set:

- `oxygen_diffusion`
- `water_source`
- `vapor_diffusion`
- `heat_transfer`
- `relative_humidity`
- `condensation_detection`
- `liquid_distribution`
- `electrochemistry`
- `xrm_comparison`

Current default behavior remains unchanged because the default config enables
the currently implemented workflow modes.

For the default `electrochemistry.external_operating_point` mode, the selected
operating-point `current_density_a_per_m2` remains the source of truth for:

- water-generation flux
- heat flux together with `overpotential_v`
- the operating-point-driven liquid surrogate

`cell_voltage_v` is currently retained for traceability and plotting. It does
not recalculate current density unless an explicit future surrogate
electrochemistry mode is enabled.

If a model is disabled:

- the pipeline skips that step cleanly
- the corresponding step summary contains `"skipped": true`
- later enabled models may still raise a dependency error if they need the
  skipped output

Current dependency checks include:

- `relative_humidity` requires `vapor_diffusion` for the current RH mode
- `condensation_detection` requires `relative_humidity`
- `liquid_distribution` currently requires `water_source`
- `oxygen_diffusion` currently requires `liquid_distribution`
- `xrm_comparison` requires an XRM input path when enabled

## Optional XRM comparison

Implemented in:

- [openpnm_project/steps/xrm_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/xrm_comparison.py)

Purpose:

- compute simulation-side liquid metrics even without XRM data
- optionally load simple XRM validation inputs
- compare simple saturation metrics without changing the simulation physics

Current supported XRM input types:

- `none`
- `npy`
- `csv_profile`

Current outputs:

- `xrm_comparison_summary.json`
- `xrm_comparison_metrics.csv` when comparison runs
- `xrm_through_plane_profile_comparison.png` when both simulation and XRM profiles are available

## Boundary-condition formulas

Implemented in:

- [openpnm_project/steps/operating_point_boundary_conditions.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_boundary_conditions.py)

Standardized function:

- `derive_boundary_conditions_from_operating_point(config, operating_point)`

Backward-compatible wrapper:

- `derive_boundary_conditions(...)`

Water generation:

```python
water_generation_molar_flux_mol_per_m2_s = current_density_a_per_m2 / (2.0 * FARADAY_CONSTANT_C_PER_MOL)
water_generation_mass_flux_kg_per_m2_s = (
    water_generation_molar_flux_mol_per_m2_s * WATER_MOLAR_MASS_KG_PER_MOL
)
```

Heat generation:

```python
heat_flux_w_per_m2 = current_density_a_per_m2 * overpotential_v
```

Saturation pressure:

```python
water_saturation_pressure_pa(temperature_k)
```

Current formula:

- Buck equation over liquid water

Gas and vapor quantities:

```python
p_h2o_channel_pa = relative_humidity_cathode * water_saturation_pressure_pa(temperature_k)
p_dry_pa = total_pressure_pa - p_h2o_channel_pa
p_o2_channel_pa = oxygen_mole_fraction_dry_air * p_dry_pa
c_o2_channel_mol_per_m3 = p_o2_channel_pa / (GAS_CONSTANT_J_PER_MOL_K * temperature_k)
c_o2_cl_side_estimate_mol_per_m3 = c_o2_channel_mol_per_m3 * (1.0 - oxygen_utilization)
c_h2o_channel_mol_per_m3 = p_h2o_channel_pa / (GAS_CONSTANT_J_PER_MOL_K * temperature_k)
c_h2o_sat_mol_per_m3 = water_saturation_pressure_pa(temperature_k) / (
    GAS_CONSTANT_J_PER_MOL_K * temperature_k
)
```

## Module-by-module summary

- [openpnm_project/config.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/config.py)
  Loads config and validates geometry, fluid, GDL, input mode, operating-point
  defaults, and model-choice dependencies.

- [openpnm_project/geometry/__init__.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/geometry/__init__.py)
  Selects artificial or future TIFF geometry.

- [openpnm_project/geometry/artificial_geometry.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/geometry/artificial_geometry.py)
  Returns current artificial GDL/channel/rib geometry dimensions.

- [openpnm_project/geometry/tiff_geometry.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/geometry/tiff_geometry.py)
  Placeholder for future TIFF/XRM import.

- [openpnm_project/steps/numerical_setup.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/numerical_setup.py)
  Converts geometry lengths into numerical grid shape and spacing.

- [openpnm_project/steps/network_creation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/network_creation.py)
  Creates the cubic network and labels channel/rib regions.

- [openpnm_project/steps/case_setup.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/case_setup.py)
  Builds OpenPNM `Water` and `Air` phases and diffusive properties.

- [openpnm_project/steps/operating_point_inputs.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_inputs.py)
  Loads operating points and injects one selected point into the active config.

- [openpnm_project/steps/operating_point_boundary_conditions.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_boundary_conditions.py)
  Converts operating inputs into oxygen, vapor, and heat boundary conditions.

- [openpnm_project/steps/heat_transfer.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/heat_transfer.py)
  Current uniform-temperature heat approximation.

- [openpnm_project/steps/vapor_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/vapor_diffusion.py)
  Current first-order vapor concentration field.

- [openpnm_project/steps/relative_humidity.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/relative_humidity.py)
  Converts vapor concentration into RH.

- [openpnm_project/steps/condensation_detection.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/condensation_detection.py)
  Creates RH-driven condensation candidates using a first-order criterion.

- [openpnm_project/steps/invasion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/invasion.py)
  Runs OpenPNM invasion percolation for the baseline liquid path.

- [openpnm_project/steps/operating_point_generation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_generation.py)
  Uses the derived operating-point conditions plus invasion logic to estimate a
  connected liquid state. In the default mode it uses the selected
  operating-point current density directly; voltage is stored for traceability.

- [openpnm_project/steps/liquid_distribution.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/liquid_distribution.py)
  Selects `bottom_invasion` or `operating_point_generation`.

- [openpnm_project/steps/oxygen_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/oxygen_diffusion.py)
  Uses `openpnm.algorithms.FickianDiffusion` with BC values from the boundary
  condition module.

- [openpnm_project/steps/diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/diffusion.py)
  Wraps occupancy selection and the oxygen-diffusion solve.

- [openpnm_project/steps/xrm_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/xrm_comparison.py)
  Computes simulation-side liquid metrics, loads optional XRM inputs, and
  performs simple comparison metrics and plotting.

- [openpnm_project/analysis.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/analysis.py)
  Writes step summaries and case summaries.

- [openpnm_project/visualization.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/visualization.py)
  Writes geometry, invasion, diffusion, and GIF outputs.

- [openpnm_project/plotting/main_figures.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/plotting/main_figures.py)
  Writes the restored interpretation figures.

## Current OpenPNM usage

Direct OpenPNM algorithms currently used:

- `openpnm.network.Cubic(...)`
- `openpnm.phase.Water(...)`
- `openpnm.phase.Air(...)`
- `openpnm.algorithms.InvasionPercolation(...)`
- `openpnm.algorithms.FickianDiffusion(...)`

What derived BCs are used for now:

- oxygen concentration is used directly as OpenPNM diffusion BCs
- water-generation flux is used indirectly in the operating-point surrogate
- heat flux is stored and passed into a uniform-temperature model
- vapor concentration is used in a heuristic vapor field
- RH is reconstructed from that vapor field

## Outputs

Per-case outputs currently include:

- `01_numerical_setup_summary.json`
- `01b_geometry_summary.json`
- `operating_point_input.json`
- `model_choices.json`
- `02g_xrm_comparison_summary.json`
- `xrm_comparison_summary.json`
- `02_boundary_conditions_summary.json`
- `02c_heat_transfer_summary.json`
- `02d_vapor_diffusion_summary.json`
- `02e_relative_humidity_summary.json`
- `02f_operating_point_generation_summary.json`
- `03_case_summary_summary.json`
- `config_snapshot.json`
- `derived_boundary_conditions.json`
- step figures
- restored high-level figures

## What is still simplified

The current model is still a first-order structured workflow:

- artificial geometry is still default
- heat transfer is uniform temperature
- vapor diffusion is heuristic
- RH is reconstructed rather than fully solved
- condensation is RH-threshold-based
- liquid distribution still relies on invasion/surrogate logic
- model-choice switches only control workflow selection and traceability
- XRM comparison is currently a simple validation placeholder for global and
  through-plane metrics only
