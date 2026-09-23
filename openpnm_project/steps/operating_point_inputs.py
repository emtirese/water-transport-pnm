from __future__ import annotations

import copy
import csv
from itertools import product
from pathlib import Path
from typing import Any


OPERATING_POINT_FIELDS = [
    "temperature_k",
    "total_pressure_pa",
    "relative_humidity_cathode",
    "relative_humidity_anode",
    "current_density_a_per_m2",
    "cell_voltage_v",
    "overpotential_v",
    "oxygen_utilization",
    "oxygen_mole_fraction_dry_air",
]


def _allow_supersaturation(config: dict[str, Any]) -> bool:
    return bool(config.get("validation", {}).get("allow_relative_humidity_above_one", False))


def _validate_operating_point(point: dict[str, Any], *, allow_supersaturation: bool) -> None:
    if float(point["temperature_k"]) <= 0.0:
        raise ValueError(f"Operating point {point['case_id']!r}: temperature_k must be positive")
    if float(point["total_pressure_pa"]) <= 0.0:
        raise ValueError(f"Operating point {point['case_id']!r}: total_pressure_pa must be positive")
    if float(point["current_density_a_per_m2"]) < 0.0:
        raise ValueError(f"Operating point {point['case_id']!r}: current_density_a_per_m2 must be non-negative")
    if float(point["overpotential_v"]) < 0.0:
        raise ValueError(f"Operating point {point['case_id']!r}: overpotential_v must be non-negative")
    oxygen_fraction = float(point["oxygen_mole_fraction_dry_air"])
    if not 0.0 <= oxygen_fraction <= 1.0:
        raise ValueError(
            f"Operating point {point['case_id']!r}: oxygen_mole_fraction_dry_air must be between 0 and 1"
        )
    rh_upper = 10.0 if allow_supersaturation else 1.0
    for key in ("relative_humidity_cathode", "relative_humidity_anode"):
        rh = float(point[key])
        if not 0.0 <= rh <= rh_upper:
            raise ValueError(
                f"Operating point {point['case_id']!r}: {key} must be between 0 and {rh_upper}"
            )


def _base_operating_point_from_config(config: dict[str, Any]) -> dict[str, Any]:
    manual = config.get("manual_operating_point", {})
    fluid = config["fluid"]
    op = config["operating_point"]
    return {
        "case_id": manual.get("case_id", config["project"]["case_name"]),
        "source": "manual",
        "temperature_k": float(manual.get("temperature_k", fluid["temperature_k"])),
        "total_pressure_pa": float(manual.get("total_pressure_pa", fluid["total_pressure_pa"])),
        "relative_humidity_cathode": float(
            manual.get("relative_humidity_cathode", op["relative_humidity_cathode"])
        ),
        "relative_humidity_anode": float(manual.get("relative_humidity_anode", op.get("relative_humidity_anode", 1.0))),
        "current_density_a_per_m2": float(manual.get("current_density_a_per_m2", op["current_density_a_per_m2"])),
        "cell_voltage_v": float(manual.get("cell_voltage_v", op["cell_voltage_v"])),
        "overpotential_v": float(manual.get("overpotential_v", op["overpotential_v"])),
        "oxygen_utilization": float(manual.get("oxygen_utilization", op.get("oxygen_utilization", 0.30))),
        "oxygen_mole_fraction_dry_air": float(
            manual.get("oxygen_mole_fraction_dry_air", fluid.get("oxygen_mole_fraction_dry_air", 0.21))
        ),
    }


def _manual_operating_points(config: dict[str, Any]) -> list[dict[str, Any]]:
    point = _base_operating_point_from_config(config)
    _validate_operating_point(point, allow_supersaturation=_allow_supersaturation(config))
    return [point]


def _as_sweep_list(value: Any) -> list[Any]:
    """Return *value* as a list for synthetic-sweep expansion.

    Strings are treated as scalar values, not iterables. This helper allows the
    JSON config to use either scalars or arrays for each sweep field.
    """
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _format_sweep_case_id(index: int, point: dict[str, Any]) -> str:
    """Create a readable, deterministic case id for synthetic sweep cases."""
    rh = float(point["relative_humidity_cathode"])
    current_density = float(point["current_density_a_per_m2"])
    temperature_c = float(point["temperature_k"]) - 273.15
    return f"sweep_{index:04d}_RH{rh:.2f}_i{current_density:.0f}_T{temperature_c:.0f}C"


def _synthetic_sweep_operating_points(config: dict[str, Any]) -> list[dict[str, Any]]:
    sweep = config.get("synthetic_sweep", {})
    if not bool(sweep.get("enabled", False)):
        raise ValueError("synthetic_sweep input mode selected, but synthetic_sweep.enabled is false")

    base = _base_operating_point_from_config(config)
    fields = {
        "temperature_k": _as_sweep_list(sweep.get("temperature_k", [base["temperature_k"]])),
        "total_pressure_pa": _as_sweep_list(sweep.get("total_pressure_pa", [base["total_pressure_pa"]])),
        "relative_humidity_cathode": _as_sweep_list(
            sweep.get("relative_humidity_cathode", [base["relative_humidity_cathode"]])
        ),
        "relative_humidity_anode": _as_sweep_list(
            sweep.get("relative_humidity_anode", [base["relative_humidity_anode"]])
        ),
        "current_density_a_per_m2": _as_sweep_list(
            sweep.get("current_density_a_per_m2", [base["current_density_a_per_m2"]])
        ),
        "cell_voltage_v": _as_sweep_list(sweep.get("cell_voltage_v", [base["cell_voltage_v"]])),
        "overpotential_v": _as_sweep_list(sweep.get("overpotential_v", [base["overpotential_v"]])),
        "oxygen_utilization": _as_sweep_list(sweep.get("oxygen_utilization", [base["oxygen_utilization"]])),
        "oxygen_mole_fraction_dry_air": _as_sweep_list(
            sweep.get("oxygen_mole_fraction_dry_air", [base["oxygen_mole_fraction_dry_air"]])
        ),
    }

    empty_fields = [key for key, values in fields.items() if len(values) == 0]
    if empty_fields:
        raise ValueError("synthetic_sweep fields must not be empty: " + ", ".join(empty_fields))

    sweep_mode = str(sweep.get("sweep_mode", "zip")).strip().lower()
    keys = list(fields.keys())
    points: list[dict[str, Any]] = []

    if sweep_mode in {"cartesian", "cartesian_product", "product", "full_factorial"}:
        for idx, values in enumerate(product(*(fields[key] for key in keys)), start=1):
            point = {**base, "source": "synthetic_sweep"}
            for key, value in zip(keys, values, strict=True):
                point[key] = float(value)
            point["case_id"] = _format_sweep_case_id(idx, point)
            _validate_operating_point(point, allow_supersaturation=_allow_supersaturation(config))
            points.append(point)
        return points

    if sweep_mode in {"zip", "zipped", "broadcast", "paired"}:
        lengths = [len(fields[key]) for key in keys]
        target_length = max(lengths)
        for key, values in fields.items():
            if len(values) not in {1, target_length}:
                raise ValueError(
                    "synthetic_sweep arrays must either have length 1 or share the same sweep length; "
                    f"field {key!r} has length {len(values)} while target length is {target_length}. "
                    "For Fig. 6b-style RH x current-density grids, set "
                    "synthetic_sweep.sweep_mode = 'cartesian_product'."
                )

        for idx in range(target_length):
            point = {**base, "source": "synthetic_sweep"}
            for key in keys:
                values = fields[key]
                value = values[0] if len(values) == 1 else values[idx]
                point[key] = float(value)
            point["case_id"] = _format_sweep_case_id(idx + 1, point)
            _validate_operating_point(point, allow_supersaturation=_allow_supersaturation(config))
            points.append(point)
        return points

    raise ValueError(
        "synthetic_sweep.sweep_mode must be one of 'zip', 'broadcast', "
        "'cartesian_product', 'product', or 'full_factorial', got "
        f"{sweep.get('sweep_mode')!r}"
    )

def _notebook_override_operating_points(
    config: dict[str, Any],
    notebook_operating_point: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    if notebook_operating_point is None:
        raise ValueError("notebook_override mode selected, but notebook_operating_point was not provided")
    base = _base_operating_point_from_config(config)
    point = {**base, **notebook_operating_point}
    point["case_id"] = str(point.get("case_id", "notebook_override_case"))
    point["source"] = "notebook_override"
    for key in OPERATING_POINT_FIELDS:
        point[key] = float(point[key])
    _validate_operating_point(point, allow_supersaturation=_allow_supersaturation(config))
    return [point]


def _experimental_csv_operating_points(
    config: dict[str, Any],
    *,
    experimental_csv_path: str | Path | None,
) -> list[dict[str, Any]]:
    csv_cfg = config.get("experimental_csv", {})
    if not bool(csv_cfg.get("enabled", False)):
        raise ValueError("experimental_csv input mode selected, but experimental_csv.enabled is false")

    project_root = Path(config.get("_project_root", Path.cwd()))
    raw_path = experimental_csv_path if experimental_csv_path is not None else csv_cfg.get("csv_path")
    if not raw_path:
        raise ValueError("experimental_csv input mode selected, but no CSV path was provided")
    csv_path = Path(raw_path)
    if not csv_path.is_absolute():
        csv_path = (project_root / csv_path).resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"Experimental operating-point CSV not found: {csv_path}")

    case_id_column = str(csv_cfg.get("case_id_column", "case_id"))
    column_map = dict(csv_cfg.get("columns", {}))
    points: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            point = {
                "case_id": str(row.get(case_id_column) or f"csv_case_{idx:04d}"),
                "source": "experimental_csv",
            }
            for key in OPERATING_POINT_FIELDS:
                column_name = column_map.get(key, key)
                if column_name not in row or row[column_name] in (None, ""):
                    raise ValueError(
                        f"Experimental CSV is missing required value for {key!r} in row {idx}"
                    )
                point[key] = float(row[column_name])
            _validate_operating_point(point, allow_supersaturation=_allow_supersaturation(config))
            points.append(point)
    return points


def load_operating_points(
    config: dict[str, Any],
    input_mode: str | None = None,
    notebook_operating_point: dict[str, Any] | None = None,
    experimental_csv_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    selected_mode = str(input_mode or config.get("input_mode", {}).get("source", "manual")).strip().lower()

    if selected_mode == "manual":
        return _manual_operating_points(config)
    if selected_mode == "synthetic_sweep":
        return _synthetic_sweep_operating_points(config)
    if selected_mode == "notebook_override":
        return _notebook_override_operating_points(config, notebook_operating_point)
    if selected_mode == "experimental_csv":
        return _experimental_csv_operating_points(config, experimental_csv_path=experimental_csv_path)
    raise ValueError(f"Unsupported operating-point input mode: {selected_mode!r}")


def apply_operating_point_to_config(config: dict[str, Any], operating_point: dict[str, Any]) -> dict[str, Any]:
    updated = copy.deepcopy(config)
    updated["project"]["case_name"] = str(operating_point["case_id"])
    updated["fluid"]["temperature_k"] = float(operating_point["temperature_k"])
    updated["fluid"]["total_pressure_pa"] = float(operating_point["total_pressure_pa"])
    updated["fluid"]["oxygen_mole_fraction_dry_air"] = float(operating_point["oxygen_mole_fraction_dry_air"])
    updated["operating_point"]["relative_humidity_cathode"] = float(operating_point["relative_humidity_cathode"])
    updated["operating_point"]["relative_humidity_anode"] = float(operating_point["relative_humidity_anode"])
    updated["operating_point"]["current_density_a_per_m2"] = float(operating_point["current_density_a_per_m2"])
    updated["operating_point"]["cell_voltage_v"] = float(operating_point["cell_voltage_v"])
    updated["operating_point"]["overpotential_v"] = float(operating_point["overpotential_v"])
    updated["operating_point"]["oxygen_utilization"] = float(operating_point["oxygen_utilization"])
    updated["active_operating_point"] = dict(operating_point)
    return updated


def resolved_operating_point_from_config(config: dict[str, Any]) -> dict[str, Any]:
    point = dict(config.get("active_operating_point", {}))
    if point:
        return point
    return _base_operating_point_from_config(config)
