# Notebook usage patterns

This notebook is an overview and execution front-end. It should not duplicate backend validation logic. Use it to select a workflow, adjust configuration values when needed, run the existing pipeline functions, and inspect generated output folders.

## Workflow switches

| Switch | Purpose | Main output location | Typical use |
|---|---|---|---|
| `RUN_MAIN_CASE` | Run one ordinary main pipeline case. | `outputs/structured_main/...` | Debug or inspect one operating point. |
| `RUN_MAIN_SYNTHETIC_SWEEP` | Run the main pipeline over a project-specific synthetic operating-point grid. | `outputs/structured_main/...` | Explore model response outside the structured validation suite. |
| `RUN_VALIDATION_SUITE` | Run the non-transient validation suite: capillary, relative diffusivity, visual water maps, operating current/RH, and two-case checks. | `outputs/comparison_panels/validation_.../` plus raw sweep cases under `outputs/structured_main/sweeps/...` | Standard validation workflow. |
| `RUN_MODEL_COMPARISON` | Run the internal B2 A/B/C implementation comparison. | `outputs/comparison_panels/model_implementation_comparison/internal_B2_three_case/` | Compare placement/model implementations. Not part of `--validation all`. |
| `RUN_SWEEP_COMPARISON` | Compare already completed synthetic sweeps without rerunning simulations. | `outputs/comparison_panels/...` | Advanced post-processing of existing sweep outputs. |

## Plot-generation controls

These controls are used by validation and model-comparison workflows. They decide which plots are generated and saved.

| Switch | Meaning |
|---|---|
| `core_analysis_enabled` | Generate publication-core validation/model-comparison plots. |
| `supplementary_analysis_enabled` | Generate supplementary validation/model-comparison plots. |
| `diagnostics_enabled` | Generate diagnostic validation/model-comparison plots. |

Recommended default for normal validation runs:

```python
core_analysis_enabled = True
supplementary_analysis_enabled = False
diagnostics_enabled = False
```

Enable supplementary or diagnostic plots only when investigating implementation details or unexpected behavior.

## Notebook display controls

These controls do not generate simulation output. They only decide what the notebook displays after outputs already exist.

| Switch | Meaning |
|---|---|
| `SHOW_OUTPUT_TABLES` | Display generated tables such as `validation_summary.csv` and `generated_parameter_table.csv`. |
| `SHOW_OUTPUT_FIGURES` | Display PNG figures from output folders. |
| `MAX_FIGURES_TO_SHOW_PER_FOLDER` | Limit the number of displayed figures per folder. |

## Recommended usage patterns

### 1. Normal validation workflow

Use this when you want the structured validation suite.

```python
RUN_MAIN_CASE = False
RUN_MAIN_SYNTHETIC_SWEEP = False
RUN_VALIDATION_SUITE = True
RUN_MODEL_COMPARISON = False
RUN_SWEEP_COMPARISON = False
```

### 2. Debug one main case

Use this when you want to test the main pipeline for one operating point.

```python
RUN_MAIN_CASE = True
RUN_MAIN_SYNTHETIC_SWEEP = False
RUN_VALIDATION_SUITE = False
RUN_MODEL_COMPARISON = False
RUN_SWEEP_COMPARISON = False
```

### 3. Explore operating points outside validation

Use this when you want a custom project-specific synthetic sweep, not a validation-track sweep.

```python
RUN_MAIN_CASE = False
RUN_MAIN_SYNTHETIC_SWEEP = True
RUN_VALIDATION_SUITE = False
RUN_MODEL_COMPARISON = False
RUN_SWEEP_COMPARISON = False
```

### 4. Run internal B2 implementation comparison

Use this when you want the A/B/C model comparison across placement models.

```python
RUN_MAIN_CASE = False
RUN_MAIN_SYNTHETIC_SWEEP = False
RUN_VALIDATION_SUITE = False
RUN_MODEL_COMPARISON = True
RUN_SWEEP_COMPARISON = False
```

### 5. Compare already completed sweeps

Use this only after synthetic sweeps already exist and you want post-processing/comparison without rerunning.

```python
RUN_MAIN_CASE = False
RUN_MAIN_SYNTHETIC_SWEEP = False
RUN_VALIDATION_SUITE = False
RUN_MODEL_COMPARISON = False
RUN_SWEEP_COMPARISON = True
```

## Important distinction

`RUN_MAIN_SYNTHETIC_SWEEP` and the validation-suite current/RH sweep can both vary operating parameters, but they are not the same workflow.

`RUN_MAIN_SYNTHETIC_SWEEP` is for project-specific exploration and writes ordinary main-pipeline outputs. `RUN_VALIDATION_SUITE` is for structured validation tracks and writes aggregated validation plots, summaries, manifests, and audit files.
