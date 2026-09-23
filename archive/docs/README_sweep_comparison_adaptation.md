# Sweep comparison adaptation

This package contains the files needed to compare multiple completed synthetic-sweep or experimental-CSV runs.

## Files

- `openpnm_project/plotting/sweep_comparison.py`
  - New postprocessing module.
  - Reads existing `sweep_summary_table.csv` or `.json` files.
  - Creates combined summary tables and sweep-to-sweep comparison plots.
  - Does not rerun simulations and does not change simulation physics.

- `notebooks/structured_openpnm_workflow_adapted.ipynb`
  - Adapted notebook with a visible control panel for input mode, operating point, sweep settings, model choices, water-generation options, geometry/network overrides, plotting options, XRM options, running, result inspection, and sweep comparison.
  - Writes a temporary `configs/_notebook_runtime_config.json` instead of overwriting the base JSON config.

- `configs/main_simulation_config_with_sweep_comparison.json`
  - Optional config example with plotting defaults, water-generation defaults, and a disabled `sweep_comparison` section.

## How to install the adaptation

Copy the new module into your project:

```text
openpnm_project/plotting/sweep_comparison.py
```

Copy or replace the notebook as desired:

```text
structured_openpnm_workflow_adapted.ipynb
```

The config file is optional. The adapted notebook can work with your existing `configs/main_simulation_config.json` because it writes runtime overrides to a temporary config.

## How to compare sweeps

1. Run one synthetic sweep, for example a baseline contact angle.
2. Run another synthetic sweep with one changed design parameter, for example another contact angle or groove design.
3. Set the paths in the notebook:

```python
SWEEP_COMPARISON_PATHS = {
    "theta_110": "outputs/.../theta_110_synthetic_sweep_summary/sweep_summary_table.csv",
    "theta_120": "outputs/.../theta_120_synthetic_sweep_summary/sweep_summary_table.csv",
}
```

4. Run the sweep-comparison cell.

Generated outputs include:

- `combined_sweep_summary.csv`
- `combined_sweep_summary.json`
- `mean_saturation_vs_current_density_by_sweep.png`
- `under_rib_saturation_vs_current_density_by_sweep.png`
- `under_channel_saturation_vs_current_density_by_sweep.png`
- `under_rib_channel_ratio_vs_current_density_by_sweep.png`
- `effective_diffusivity_vs_saturation_by_sweep.png`
- heatmaps and delta heatmaps if all sweeps share the same current-density/RH grid.

## Interpretation guidance

For a clean comparison, vary only one main design parameter between sweep groups while keeping the operating-point grid identical.

Good examples:

- same operating-point grid, different GDL contact angle,
- same operating-point grid, flat rib vs structured rib,
- same operating-point grid, coarse vs medium grid resolution.

Avoid comparing sweeps where operating points, geometry, contact angle, pseudo-time, and model settings all change simultaneously.
