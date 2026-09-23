# Codebase Audit

## 1. Scope

The intended project is a structured OpenPNM-based PEMFC GDL water-transport workflow that takes externally supplied operating points and predicts qualitative liquid-water distribution in a representative GDL volume as a function of pressure, temperature, cathode RH, current density, overpotential, contact angle, and artificial or future XRM-derived geometry.

Current status: **partially supports this target**. The architecture, input modes, BC equations, diffusion/invasion workflow, model switches, and optional XRM comparison are in place. The biggest mismatch is that the main operating-point liquid workflow in [operating_point_generation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_generation.py) still recalculates current density from `cell_voltage_v` via `current_density_from_voltage(...)` when voltage is present. So the current logic is not purely `external current density -> water production`; it is effectively `voltage -> surrogate current density -> water production` in the default structured path.

## 2. Structure

Present and classified:
- [run_main_openpnm_case.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/run_main_openpnm_case.py): pipeline/orchestration
- [structured_openpnm_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_openpnm_workflow.ipynb): notebook/front-end only
- [configs/main_simulation_config.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/configs/main_simulation_config.json): input/config handling
- [openpnm_project/pipeline.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/pipeline.py): pipeline/orchestration
- [openpnm_project/config.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/config.py): input/config handling
- [openpnm_project/analysis.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/analysis.py): analysis
- [openpnm_project/visualization.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/visualization.py): plotting/visualization
- [openpnm_project/geometry/artificial_geometry.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/geometry/artificial_geometry.py): core model logic
- [openpnm_project/steps/numerical_setup.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/numerical_setup.py): core model logic
- [openpnm_project/steps/network_creation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/network_creation.py): core model logic
- [openpnm_project/steps/case_setup.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/case_setup.py): core model logic
- [openpnm_project/steps/operating_point_inputs.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_inputs.py): input/config handling
- [openpnm_project/steps/operating_point_boundary_conditions.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_boundary_conditions.py): core model logic
- [openpnm_project/steps/oxygen_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/oxygen_diffusion.py): core model logic
- [openpnm_project/steps/vapor_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/vapor_diffusion.py): core model logic
- [openpnm_project/steps/heat_transfer.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/heat_transfer.py): core model logic
- [openpnm_project/steps/relative_humidity.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/relative_humidity.py): core model logic
- [openpnm_project/steps/condensation_detection.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/condensation_detection.py): core model logic
- [openpnm_project/steps/liquid_distribution.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/liquid_distribution.py): core model logic
- [openpnm_project/steps/invasion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/invasion.py): core model logic
- [openpnm_project/steps/diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/diffusion.py): core model logic
- [openpnm_project/steps/xrm_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/xrm_comparison.py): core model logic
- [openpnm_project/plotting/main_figures.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/plotting/main_figures.py): plotting/visualization

Potential confusion:
- [run_groove_openpnm_case.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/run_groove_openpnm_case.py), [structured_groove_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_groove_workflow.ipynb), and [groove_bridge.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/groove_bridge.py) are adjacent but not part of the main GDL run path.
- `.ipynb_checkpoints`, `__pycache__`, and old output folders like `main_reference_case` / `notebook_preview` are legacy/generated noise, not core code.
- [analysis.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/analysis.py) has unused imports from the BC module.

## 3. Main execution path

Default command:
`python run_main_openpnm_case.py --config configs/main_simulation_config.json`

Actual flow:
```text
run_main_openpnm_case.py
-> openpnm_project.run_main_cases(...)
-> load_main_config(...)
-> load_operating_points(...)
-> for each operating point:
   -> run_main_case_stepwise(...)
   -> apply_operating_point_to_config(...)
   -> apply_xrm_overrides(...)
   -> apply_model_choice_overrides(...)
   -> ensure_supported_model_choices(...)
   -> resolved_operating_point_from_config(...)
   -> resolve_output_dir(...)
   -> build_geometry(...)
   -> numerical_setup(...)
   -> create_network(...)
   -> derive_boundary_conditions(...)
   -> setup_case(...)
   -> optional solve_heat_transfer(...)
   -> optional solve_vapor_diffusion(...)
   -> optional compute_relative_humidity(...)
   -> run_liquid_distribution(...)
      -> run_operating_point_generation(...) or run_invasion(...)
   -> optional run_diffusion(...)
      -> solve_oxygen_diffusion(...)
   -> summarize_case(...)
   -> compute_simulation_liquid_metrics(...)
   -> optional load_xrm_data(...)
   -> optional compare_simulation_to_xrm(...)
   -> write_xrm_outputs(...)
   -> save_geometry_views(...)
   -> save_invasion_view(...)
   -> save_diffusion_view(...)
   -> save_invasion_progress_gif(...)
   -> generate_main_figures(...)
   -> write_step_summary(...)
   -> write per-case JSON outputs
-> optional generate_sweep_summary_outputs(...)
```

Bundles passed between steps include `config`, `geometry`, `setup`, `network_bundle`, `case_bundle`, `boundary_conditions`, `heat_bundle`, `vapor_bundle`, `relative_humidity_bundle`, `liquid_bundle`, `diffusion_bundle`, `simulation_liquid_metrics`, `xrm_data`, `xrm_comparison`, and `summary`.

## 4. Operating-point input modes

- `manual`: **implemented**
  - config: `manual_operating_point`
  - main runner: yes
  - notebook: yes
  - writes `operating_point_input.json`: yes
  - writes `derived_boundary_conditions.json`: yes
  - one output folder per case: yes
- `synthetic_sweep`: **implemented, partially convenient**
  - config: `synthetic_sweep`
  - main runner: yes, but only if `synthetic_sweep.enabled = true` in config
  - notebook: yes, same caveat
  - CLI override for source: yes
  - per-case outputs: yes
  - sweep logic: **broadcasted arrays**; length-1 arrays are broadcast to the longest array length, not Cartesian product
- `notebook_override`: **implemented**
  - config/API: passed as `notebook_operating_point`
  - main runner CLI: no
  - notebook: yes
  - per-case outputs: yes
- `experimental_csv`: **implemented, partially convenient**
  - config: `experimental_csv`
  - main runner: yes, but only if `experimental_csv.enabled = true` in config
  - notebook: yes, same caveat
  - CLI path override: yes
  - per-case outputs: yes when enabled

`operating_point_input.json` exists and contains the resolved input case fields correctly, for example [operating_point_input.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main/manual_reference_case/operating_point_input.json).

Important nuance: `operating_point_input.json` preserves the selected input point, but in the default structured workflow the downstream BCs can diverge because `run_operating_point_generation(...)` recomputes current density from voltage.

## 5. Boundary-condition equations

Centralized in [operating_point_boundary_conditions.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_boundary_conditions.py):
- `derive_boundary_conditions_from_operating_point(config, operating_point)`
- compatibility wrapper: `derive_boundary_conditions(...)`

Present exactly once in core code:
- `water_generation_molar_flux_mol_per_m2_s = current_density / (2F)`
- `water_generation_mass_flux_kg_per_m2_s = n_dot * M_H2O`
- `heat_flux_w_per_m2 = current_density * overpotential`
- `water_saturation_pressure_pa(T)` using **Buck equation**
- `p_h2o_channel_pa = RH_cathode * p_sat(T)`
- `p_dry_pa = p_total - p_h2o_channel_pa`
- `p_o2_channel_pa = x_o2_dry * p_dry_pa`
- `c_o2_channel = p_o2 / RT`
- `c_o2_cl_side_estimate = c_o2_channel * (1 - oxygen_utilization)`
- `c_h2o_channel = p_h2o_channel / RT`
- `c_h2o_sat = p_sat / RT`

They are not duplicated in the notebook. A wrapper is retained for backward compatibility.

Answer to the explicit logic question:
- `current density -> water production`: **yes in the BC module, but only partially in the full workflow**, because the default operating-point generation step can replace the user-input current density with `current_density_from_voltage(...)`.
- `overpotential -> heat flux`: **yes**

`derived_boundary_conditions.json` is written per case, for example [derived_boundary_conditions.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main/manual_reference_case/derived_boundary_conditions.json).

## 6. Validation

Implemented:
- `temperature_k > 0`
- `total_pressure_pa > 0`
- `current_density_a_per_m2 >= 0`
- `overpotential_v >= 0`
- `0 <= oxygen_mole_fraction_dry_air <= 1` in BC module, `(0,1]` in config for fluid default
- RH bounds with optional supersaturation
- `p_dry_pa > 0`
- contact angle `0..180`
- geometry positive
- network spacing positive
- connectivity positive
- model-choice structure and dependencies
- XRM input path required when enabled
- XRM input type validated

Inconsistency:
- [config.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/config.py) allows `0 <= oxygen_utilization <= 1`
- [operating_point_boundary_conditions.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_boundary_conditions.py) requires `0 <= oxygen_utilization < 1`

## 7. Model-choice switches

Implemented in config and runtime.
Defaults:
- oxygen diffusion: on, `fickian`
- water source: on, `operating_point_flux`
- vapor diffusion: on, `heuristic`
- heat transfer: on, `uniform`
- RH: on, `from_vapor_and_temperature`
- condensation: on, `rh_greater_than_one`
- liquid distribution: on, `invasion_percolation_surrogate`
- electrochemistry: off, `external_operating_point`
- XRM: off, `disabled`

What works:
- resolved choices are written to [model_choices.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main/manual_reference_case/model_choices.json)
- choices appear in terminal summary and in [03_case_summary_summary.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main/manual_reference_case/03_case_summary_summary.json)
- disabled heat/vapor/RH/liquid/O2 steps skip cleanly with `"skipped": true`
- unsupported enabled modes raise clear `NotImplementedError`
- CLI control exists via flags like `--vapor-diffusion false`, `--heat-transfer uniform`, `--xrm-comparison true`
- notebook passes `MODEL_CHOICES` into the same `run_main_cases(...)` pipeline

Limitations:
- `water_source.enabled` is mostly structural; the real branch is still driven by `config["water_source"]["mode"]`
- `electrochemistry` switch is **not truly controlling the surrogate voltage->current logic**. `current_density_from_voltage(...)` is still used in [operating_point_generation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_generation.py) even when `model_choices.electrochemistry.enabled = false`

## 8. Optional XRM comparison

Module exists: [xrm_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/xrm_comparison.py)

Status: **implemented, but partial**
- disabled by default: yes
- default run requires no XRM file: yes
- disabled run writes small skipped summary: yes, [xrm_comparison_summary.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main/manual_reference_case/xrm_comparison_summary.json)
- missing XRM file when enabled: clear `FileNotFoundError`
- supported input types: `none`, `npy`, `csv_profile`
- unsupported types: clear `ValueError`
- `.npy` loading: works
- `csv_profile` loading: works

Implemented functions:
- `compute_simulation_liquid_metrics(bundle)`
- `load_xrm_data(config)`
- `compare_simulation_to_xrm(simulation_metrics, xrm_data, config)`

Simulation-only metrics are computed even when XRM is off:
- mean saturation
- under-rib saturation
- under-channel saturation
- under-rib/channel ratio
- through-plane profile
- in-plane YZ saturation map
- effective diffusivity
- normalized effective diffusivity when dry reference exists
- condensation candidate fraction if available

Limitations:
- `coordinate_mapping`, `voxel_size_m`, and most `metrics` switches are currently placeholders and unused
- `cluster_size_distribution` and `connected_path_to_channel` are not implemented
- no spatial registration yet beyond simple metric comparison

Verified enabled outputs:
- [xrm_npy_test_case](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main/xrm_npy_test_case)
- [xrm_csv_test_case](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main/xrm_csv_test_case)

## 9. OpenPNM integration

Implemented as physical OpenPNM solve:
- cubic network creation in [network_creation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/network_creation.py)
- invasion percolation in [invasion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/invasion.py)
- oxygen diffusion in [oxygen_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/oxygen_diffusion.py) using `openpnm.algorithms.FickianDiffusion`

Implemented as heuristic/surrogate:
- vapor diffusion in [vapor_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/vapor_diffusion.py)
- heat transfer in [heat_transfer.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/heat_transfer.py)
- RH reconstruction in [relative_humidity.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/relative_humidity.py)
- condensation detection as `RH > 1` in [condensation_detection.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/condensation_detection.py)
- operating-point liquid distribution in [operating_point_generation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_generation.py)

Stored or used indirectly:
- water-generation flux is not applied as a direct OpenPNM source term; it is used indirectly in the operating-point surrogate
- heat flux is stored and passed into a uniform-temperature approximation
- vapor concentration is not solved by an OpenPNM vapor algorithm

Yes:
- oxygen BCs come from the derived BC module and are applied at `top_channel` / `bottom_face`
- liquid occupancy modifies gas conductance via `throat.diffusive_conductance_eff`
- effective diffusivity is calculated after liquid blockage

## 10. Plotting and outputs

Default manual run writes:
- core single-case plots:
  - `step_geometry_yz.png`
  - `step_invasion_yz.png`
  - `step_diffusion_yz.png`
  - `figure_9_through_plane_slice.png`
  - `through_plane_saturation_profile.png`
  - `under_rib_vs_under_channel_saturation_summary.png`
- debug plots:
  - `step_geometry_xy.png` only if enabled
  - `invasion_percolation_progress.gif` only if enabled
- paper-analog plots:
  - `graphical_abstract_geometry_exact_from_code.png`
  - `saturation_vs_pressure.png`
  - `figure_7b_effective_diffusivity_vs_saturation.png`
  - `paper_fig10_bottom_interface_proxy.png`
  - `paper_fig10_bottom_interface_proxy_layer_1.png`
  - `in_plane_cathode_saturation_voltage_sweep.png`
- sweep summary plots:
  - in [synthetic_sweep_summary](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main/synthetic_sweep_summary)

Plot control is via `plotting` config, not model choices. GIF generation is off by default. Sweep plotting is throttled: not every sweep case gets all spatial plots when `save_all_case_spatial_plots_in_sweep = false`. Misleading CL/MEM naming has been renamed to `bottom_interface_proxy`.

Traceability files currently present:
- `operating_point_input.json`
- `derived_boundary_conditions.json`
- `model_choices.json`
- `xrm_comparison_summary.json`
- case summary JSON
- config snapshot
- sweep summary CSV/JSON for sweeps
- figures

## 11. Notebook integration

[structured_openpnm_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_openpnm_workflow.ipynb):
- same pipeline as script: yes, `run_main_cases(...)`
- duplicates core logic: no
- input mode selectable: yes
- notebook override operating point: yes
- model choices selectable: yes, `MODEL_CHOICES`
- XRM toggle selectable: yes, `USE_XRM_COMPARISON`, `XRM_INPUT_PATH`, `XRM_INPUT_TYPE`
- displays operating-point input: yes
- displays derived BCs: yes
- displays model choices: yes
- displays XRM comparison status: yes
- multiple cases: shows a summary table for all bundles, but then sets `bundle = bundles[0]`; there is **no interactive case selector**

## 12. Smoke tests

Executed in this audit pass:
- default manual run: **passed**
- manual run with `--xrm-comparison false`: **passed**
- experimental CSV missing-file check: **did not reach missing-file stage**; failed earlier with `ValueError: experimental_csv input mode selected, but experimental_csv.enabled is false`
- XRM missing-file check: **failed clearly as intended** with `FileNotFoundError`
- XRM `.npy` comparison: **passed**
- XRM `csv_profile` comparison: **passed**

Not rerun in this pass:
- synthetic sweep, because enabling it from the default config would require editing config or creating a temporary config file, which conflicts with the requested no-modify audit constraint. Static inspection and existing output folders `sweep_0000..0002` plus [synthetic_sweep_summary](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/outputs/structured_main/synthetic_sweep_summary) show that it has been exercised previously.

## 13. Roadmap comparison

Implemented now:
- modular structure
- manual input
- synthetic sweep infrastructure
- notebook override
- optional experimental CSV infrastructure
- centralized BC equations
- per-case `operating_point_input.json`
- per-case `derived_boundary_conditions.json`
- model-choice switches
- per-case `model_choices.json`
- optional XRM comparison module
- simulation-only liquid metrics

Partially implemented:
- intended external-operating-point-only logic, because current density is still recomputed from voltage in the default structured path
- optional experimental CSV end-to-end convenience from the default config
- XRM comparison metrics, because only simple global/profile metrics are active
- future TIFF/XRM geometry import, because [tiff_geometry.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/geometry/tiff_geometry.py) is still a placeholder

Not implemented yet:
- real OpenPNM vapor diffusion solve
- real heat-transfer solve
- local `T -> p_sat(T)` coupling beyond uniform temperature
- RH-driven condensation/evaporation rates
- pseudo-transient phase-change loop
- latent heat feedback
- physical liquid placement loop beyond invasion/surrogate
- XRM-based geometry import
- validated XRM registration/comparison workflow
- advanced wettability sensitivity framework
- optional full electrochemistry/polarization model

## 14. Status table

| Feature | Status | File(s) | Notes |
|---|---|---|---|
| Modular structure | Done | [openpnm_project](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project) | Clean split by module |
| Main `.py` runner | Done | [run_main_openpnm_case.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/run_main_openpnm_case.py) | Terminal runnable |
| Notebook front-end only | Done | [structured_openpnm_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_openpnm_workflow.ipynb) | Uses shared pipeline |
| Manual input mode | Done | [operating_point_inputs.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_inputs.py) | Writes per-case input JSON |
| Synthetic sweep mode | Done | same | Broadcasted sweep, not Cartesian |
| Notebook override mode | Done | same | Notebook/API only |
| Experimental CSV mode | Partial | same | Implemented, but default config has it disabled |
| Operating-point input JSON | Done | [pipeline.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/pipeline.py) | Preserves selected input point |
| Boundary-condition equations | Done | [operating_point_boundary_conditions.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_boundary_conditions.py) | Centralized |
| Current density → water production | Partial | same, [operating_point_generation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_generation.py) | BC module yes; default workflow recomputes current from voltage |
| Overpotential → heat flux | Done | [operating_point_boundary_conditions.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_boundary_conditions.py) | Implemented directly |
| Derived boundary-condition JSON | Done | [pipeline.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/pipeline.py) | Written per case |
| Model-choice switches | Done | [config.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/config.py), [pipeline.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/pipeline.py) | Dependency-validated |
| Model-choice JSON | Done | [pipeline.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/pipeline.py) | Written per case |
| CLI model-choice control | Done | [run_main_openpnm_case.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/run_main_openpnm_case.py) | Multiple flags |
| Notebook model-choice control | Done | [structured_openpnm_workflow.ipynb](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/structured_openpnm_workflow.ipynb) | `MODEL_CHOICES` |
| Oxygen diffusion with derived BCs | Done | [oxygen_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/oxygen_diffusion.py) | True OpenPNM Fickian solve |
| Water-vapor model | Heuristic | [vapor_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/vapor_diffusion.py) | Not OpenPNM transport |
| Heat-transfer model | Uniform | [heat_transfer.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/heat_transfer.py) | No spatial heat solve |
| RH field calculation | Done | [relative_humidity.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/relative_humidity.py) | From vapor and saturation concentration |
| Condensation candidate detection | Done | [condensation_detection.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/condensation_detection.py) | `RH > 1` criterion |
| Liquid distribution model | Surrogate | [liquid_distribution.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/liquid_distribution.py), [operating_point_generation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_generation.py) | Invasion-selected surrogate |
| Effective diffusivity output | Done | [oxygen_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/oxygen_diffusion.py) | After liquid blockage |
| XRM comparison optional switch | Done | [config.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/config.py), [xrm_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/xrm_comparison.py) | Optional |
| XRM comparison disabled by default | Done | [main_simulation_config.json](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/configs/main_simulation_config.json) | Default safe |
| XRM `.npy` input support | Done | [xrm_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/xrm_comparison.py) | Verified |
| XRM CSV profile support | Done | same | Verified |
| Simulation-only XRM metrics | Done | same | Computed even when disabled |
| Sweep summary plots | Done | [main_figures.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/plotting/main_figures.py) | Existing outputs present |
| XRM-derived geometry import | Partial | [tiff_geometry.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/geometry/tiff_geometry.py) | Placeholder only |
| Full vapor diffusion solve | Missing | [vapor_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/vapor_diffusion.py) | Planned later |
| Full heat-transfer solve | Missing | [heat_transfer.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/heat_transfer.py) | Planned later |
| Pseudo-transient phase-change loop | Missing | n/a | Planned later |
| Electrochemistry / polarization model | Partial | [operating_point_generation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_generation.py) | Surrogate `current_density_from_voltage`, not a full electrochem model |

## 15. Next smallest safe implementation step

Implement **removal of the internal `current_density_from_voltage(...)` override from the default structured liquid-generation path**, so the selected operating point remains the actual operating point used by the simulation.

Files to modify:
- [openpnm_project/steps/operating_point_generation.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/operating_point_generation.py)
- possibly [README.md](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/README.md)
- possibly [docs/simulation_steps.md](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/docs/simulation_steps.md)

Files not to touch:
- [oxygen_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/oxygen_diffusion.py)
- [vapor_diffusion.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/vapor_diffusion.py)
- [heat_transfer.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/heat_transfer.py)
- [xrm_comparison.py](D:/Datenverarbeitung/_Python_General/Interface/water_transport_pnm/openpnm_project/steps/xrm_comparison.py)

Acceptance criteria:
- manual/sweep/notebook/CSV selected `current_density_a_per_m2` is the same current density used in BC derivation and water production
- `operating_point_input.json` and `derived_boundary_conditions.json` agree on current density for the same case
- default run still passes
- voltage can remain an input for traceability, but not silently recalculate current density unless a future explicit electrochemistry mode is enabled

Risks:
- low code risk
- moderate interpretation risk if some current plots relied on the surrogate voltage-current remapping

Expected benefit:
- aligns the code with the stated project scope
- fixes the biggest current traceability inconsistency
- makes later validation against XRM and experiments much cleaner
