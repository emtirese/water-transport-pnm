# Validation raw-data and plot-generation workflow

The validation workflow is split into two stages to reduce memory pressure.

## 1. Raw-data generation

Use this mode when you want to run the simulations and write the per-case outputs and validation summaries, but not create the final figures yet.

Notebook setting:

```python
RUN_VALIDATION_SUITE = True
VALIDATION_EXECUTION_MODE = "raw_only"
```

CLI:

```powershell
python run_validation_suite.py --validation all --execution-mode raw_only --no-supplementary --no-diagnostics
```

This writes raw case folders under:

```text
outputs/structured_main/sweeps/<validation_folder>/<case_name>/
```

and summary/metadata files under:

```text
outputs/comparison_panels/<validation_folder>/
```

Typical generated files include:

```text
validation_summary.csv
validation_summary.json
generated_parameter_table.csv
generated_parameter_table.json
parameter_audit.json
plot_manifest.json
validation_manifest.json
```

No final comparison figures are generated in this mode.

## 2. Plot generation from existing raw data

Use this mode after `raw_only` has completed successfully.

Notebook setting:

```python
RUN_VALIDATION_SUITE = True
VALIDATION_EXECUTION_MODE = "plot_only"
```

CLI:

```powershell
python run_validation_suite.py --validation all --execution-mode plot_only --core --no-supplementary --no-diagnostics
```

This reads the existing validation summaries and case-output folders, then writes figures under:

```text
outputs/comparison_panels/<validation_folder>/core/
outputs/comparison_panels/<validation_folder>/supplementary/
outputs/comparison_panels/<validation_folder>/diagnostics/
```

## 3. Combined mode

The combined mode still exists:

```python
VALIDATION_EXECUTION_MODE = "run_and_plot"
```

or:

```powershell
python run_validation_suite.py --validation all --execution-mode run_and_plot
```

This runs simulations and generates plots in one pass. It is convenient but can require more memory because simulation bundles and plotting data may be alive in memory at the same time.

## Recommended usage on memory-limited machines

Use two separate notebook/kernel runs:

1. Restart kernel and run with `VALIDATION_EXECUTION_MODE = "raw_only"`.
2. Restart kernel again and run with `VALIDATION_EXECUTION_MODE = "plot_only"`.

This releases OpenPNM objects between simulation and plotting.

## Output interpretation

`outputs/structured_main/sweeps` is the raw simulation layer.

`outputs/comparison_panels` is the aggregated validation/plot layer.

Do not delete `structured_main/sweeps` before running `plot_only`, because the plotting stage can use the saved case summaries and diagnostic fields.
