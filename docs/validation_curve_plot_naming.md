# Validation curve plot naming and axis policy

This project now uses explicit plot names for the capillary and diffusivity validation tracks.

## Track 1: Pc-S / pressure-saturation curves

Use pressure on the x-axis and saturation on the y-axis.

Active filenames:

- `pressure_vs_saturation.png`
- `pressure_vs_saturation_Gostick2008_2009.png`
- `contact_angle_sensitivity_pressure_vs_saturation.png`
- `surface_tension_sensitivity_pressure_vs_saturation.png`
- `saturation_at_fixed_pressure_comparison.png`

Do not generate the older ambiguous filename `capillary_pressure_vs_saturation.png` from active validation configs.

## Track 2: relative diffusivity versus saturation

Use saturation on the x-axis and relative diffusivity on the y-axis.

The y-axis must be:

`D_eff / D_dry`

Active filename:

- `relative_diffusivity_vs_saturation.png`

This curve is generated from pressure-sequence states so it contains many saturation points. It must not be reduced to one point per geometry or one point per validation case.

Do not generate the older ambiguous filename `normalized_effective_diffusivity_vs_saturation.png` from active validation configs.

## Capillary model defaults

`washburn` is the standard/default capillary-pressure model. The validation code no longer uses `existing` as an active capillary-pressure model.
