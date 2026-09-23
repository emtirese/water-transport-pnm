# Validation track folder structure

Validation outputs are grouped by track number and comparison type under:

```text
outputs/comparison_panels/
```

The raw per-case sweep data remain under:

```text
outputs/structured_main/sweeps/<track_folder>/<case_name>/
```

This separation keeps the final comparison figures easy to inspect while preserving the raw case outputs needed for traceability and plot-only regeneration.

## Track folders

| Track folder | Purpose | Reference relevance |
|---|---|---|
| `track_0_internal_B2_model_comparison` | Internal B2/B2.2 model-implementation comparison | Internal regression only; not a direct paper reproduction. Tests A/B/C water-source scaling, RH effect, mass balance, liquid-volume accounting, throat blockage, and O2 transport response. |
| `track_1_Pc_S_curves` | Capillary pressure-saturation curves | Gostick et al. 2008/2009 are the reference basis for classical water-air-GDL capillary pressure and wettability behaviour. Core model-comparison curves use the same contact angle and surface tension; Washburn-only theta and sigma sweeps are kept separate. |
| `track_2_relative_diffusivity_saturation` | Relative diffusivity versus liquid saturation | Garcia-Salaberri et al. 2015/2019 and related Zenyuk/Webers/Gostick work motivate normalized `D_eff/D_dry` versus liquid saturation and local transport heterogeneity. |
| `track_3_visual_water_distribution` | Visual water-distribution and morphology maps | Tranter et al. 2020 motivates projected water maps, capillary invasion morphology, patterned-wettability logic, and relative-diffusivity validation structure. |
| `track_5_qualitative_phase_change_validation` | Qualitative phase-change validation | Aghighi and Gostick 2017 motivates the qualitative chain `vapor/RH -> condensation -> selected liquid -> O2 transport consequence`. Current/RH operating-map plots are currently generated here because they provide the operating states for the qualitative phase-change comparison. |
| `track_6_two_case_targeted_checks` | Two-case targeted checks | Internal pairwise regression checks for isolated effects such as RH, current density, placement model, or capillary model. |

## README files

Every track folder receives a `README.md` when the validation runner creates the folder. The README explains:

- track number and title,
- comparison type,
- relevance to the selected reference paper(s),
- implementation stage,
- active model assumptions,
- expected core, supplementary, and diagnostic plots,
- limitations and acceptance criteria.

## Recommended execution

For memory-limited runs, execute validation in two passes:

```powershell
python run_validation_suite.py --validation all --execution-mode raw_only
```

Restart the Python process or notebook kernel, then run:

```powershell
python run_validation_suite.py --validation all --execution-mode plot_only --core --no-supplementary --no-diagnostics
```

Do not delete `outputs/structured_main/sweeps/` before the `plot_only` pass, because the plot stage may read raw case summaries and diagnostic field files from those folders.
