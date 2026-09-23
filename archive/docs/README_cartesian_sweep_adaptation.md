# Cartesian synthetic sweep adaptation

This adaptation fixes the sweep error:

```text
ValueError: synthetic_sweep arrays must either have length 1 or share the same sweep length
```

## What changed

### `openpnm_project/steps/operating_point_inputs.py`

The synthetic sweep loader now supports:

- `sweep_mode = "zip"` or `"broadcast"`
  - old behavior;
  - arrays must have length 1 or the same non-singleton length.

- `sweep_mode = "cartesian_product"`
  - new behavior;
  - every value of every sweep array is combined;
  - this is the correct mode for Fig. 6b-style plots with RH curves versus current density.

Supported aliases:

```text
zip, zipped, broadcast, paired
cartesian, cartesian_product, product, full_factorial
```

## Fig. 6b-style sweep example

Use this structure in the JSON or notebook runtime config:

```json
"synthetic_sweep": {
  "enabled": true,
  "sweep_mode": "cartesian_product",
  "temperature_k": [353.15],
  "total_pressure_pa": [101325.0],
  "relative_humidity_cathode": [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
  "relative_humidity_anode": [1.0],
  "current_density_a_per_m2": [0.0, 2500.0, 5000.0, 7500.0, 10000.0, 12500.0, 15000.0, 17500.0, 20000.0],
  "cell_voltage_v": [0.5],
  "overpotential_v": [0.25],
  "oxygen_utilization": [0.3],
  "oxygen_mole_fraction_dry_air": [0.21]
}
```

This creates:

```text
7 RH values × 9 current-density values = 63 cases
```

## Files

Copy:

```text
cartesian_sweep_adaptation/openpnm_project/steps/operating_point_inputs.py
```

to:

```text
your_project/openpnm_project/steps/operating_point_inputs.py
```

Optional example config:

```text
cartesian_sweep_adaptation/configs/main_simulation_config_fig6b_cartesian_sweep.json
```

Optional notebook:

```text
cartesian_sweep_adaptation/notebooks/structured_openpnm_workflow_cartesian_sweep.ipynb
```

## Run

Terminal:

```bash
python run_main_openpnm_case.py --config configs/main_simulation_config_fig6b_cartesian_sweep.json --input-mode synthetic_sweep
```

Notebook:

Set:

```python
INPUT_MODE = "synthetic_sweep"
SYNTHETIC_SWEEP_OVERRIDE["sweep_mode"] = "cartesian_product"
```
