from __future__ import annotations

from typing import Any

import numpy as np

from ..constants import FARADAY_CONSTANT_C_PER_MOL, GAS_CONSTANT_J_PER_MOL_K, WATER_MOLAR_MASS_KG_PER_MOL
from .reduced_saturation_pressure import (
    SATURATION_PRESSURE_MODEL,
    reduced_antoine_saturation_pressure_at_temperature,
)


def water_saturation_pressure_pa(temperature_k: float) -> float:
    """Return water saturation vapor pressure in Pa using the Buck equation.

    The implementation uses the Buck correlation over liquid water with
    temperature in degree Celsius:

        p_sat = 611.21 * exp((18.678 - T_c / 234.5) * (T_c / (257.14 + T_c)))

    This is used here as a compact first-order saturation-pressure relation for
    PEMFC operating-point boundary-condition calculations.
    """
    temperature_c = float(temperature_k) - 273.15
    return float(611.21 * np.exp((18.678 - temperature_c / 234.5) * (temperature_c / (257.14 + temperature_c))))


def _validate_boundary_condition_inputs(
    *,
    total_pressure_pa: float,
    temperature_k: float,
    relative_humidity_cathode: float,
    relative_humidity_anode: float,
    current_density_a_per_m2: float,
    cell_voltage_v: float | None,
    overpotential_v: float | None,
    oxygen_mole_fraction_dry_air: float,
    oxygen_utilization: float,
    allow_supersaturation: bool,
) -> None:
    if total_pressure_pa <= 0.0:
        raise ValueError(f"total pressure must be positive, got {total_pressure_pa!r}")
    if temperature_k <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature_k!r}")
    rh_upper = 10.0 if allow_supersaturation else 1.0
    if not 0.0 <= relative_humidity_cathode <= rh_upper:
        raise ValueError(
            f"cathode relative humidity must be between 0 and {rh_upper}, got {relative_humidity_cathode!r}"
        )
    if not 0.0 <= relative_humidity_anode <= rh_upper:
        raise ValueError(
            f"anode relative humidity must be between 0 and {rh_upper}, got {relative_humidity_anode!r}"
        )
    if current_density_a_per_m2 < 0.0:
        raise ValueError(f"current density must be non-negative, got {current_density_a_per_m2!r}")
    if cell_voltage_v is not None and cell_voltage_v <= 0.0:
        raise ValueError(f"cell voltage must be positive when provided, got {cell_voltage_v!r}")
    if overpotential_v is not None and overpotential_v < 0.0:
        raise ValueError(f"overpotential must be non-negative when provided, got {overpotential_v!r}")
    if not 0.0 <= oxygen_mole_fraction_dry_air <= 1.0:
        raise ValueError(
            "oxygen mole fraction in dry air must be between 0 and 1, "
            f"got {oxygen_mole_fraction_dry_air!r}"
        )
    if not 0.0 <= oxygen_utilization < 1.0:
        raise ValueError(f"oxygen utilization must be between 0 and less than 1, got {oxygen_utilization!r}")


def derive_boundary_conditions_from_operating_point(
    config: dict[str, Any],
    operating_point: dict[str, Any],
) -> dict[str, float | str | None]:
    allow_supersaturation = bool(config.get("validation", {}).get("allow_relative_humidity_above_one", False))
    case_id = str(operating_point.get("case_id", config["project"]["case_name"]))
    source = str(operating_point.get("source", config.get("input_mode", {}).get("source", "manual")))
    temperature_k_value = float(operating_point["temperature_k"])
    total_pressure_pa = float(operating_point["total_pressure_pa"])
    rh_cathode = float(operating_point["relative_humidity_cathode"])
    rh_anode = float(operating_point.get("relative_humidity_anode", 1.0))
    current_density = float(operating_point["current_density_a_per_m2"])
    cell_voltage_value = float(operating_point["cell_voltage_v"]) if operating_point.get("cell_voltage_v") is not None else None
    overpotential = float(operating_point["overpotential_v"]) if operating_point.get("overpotential_v") is not None else None
    oxygen_utilization = float(operating_point.get("oxygen_utilization", 0.30))
    oxygen_fraction = float(operating_point["oxygen_mole_fraction_dry_air"])
    active_area_m2 = config.get("electrode", {}).get("active_area_m2")

    _validate_boundary_condition_inputs(
        total_pressure_pa=total_pressure_pa,
        temperature_k=temperature_k_value,
        relative_humidity_cathode=rh_cathode,
        relative_humidity_anode=rh_anode,
        current_density_a_per_m2=current_density,
        cell_voltage_v=cell_voltage_value,
        overpotential_v=overpotential,
        oxygen_mole_fraction_dry_air=oxygen_fraction,
        oxygen_utilization=oxygen_utilization,
        allow_supersaturation=allow_supersaturation,
    )

    reduced_route = str(config.get("liquid_model", {}).get("active_mode", "")).strip().lower() == "reduced_aghighi_2017"
    if reduced_route:
        # The channel is an external reservoir: use its prescribed temperature,
        # never the subsequently solved GDL Fourier field.
        p_sat = reduced_antoine_saturation_pressure_at_temperature(temperature_k_value)
        saturation_pressure_model = SATURATION_PRESSURE_MODEL
    else:
        p_sat = water_saturation_pressure_pa(temperature_k_value)
        saturation_pressure_model = "project Buck equation"
    p_h2o_channel_pa = rh_cathode * p_sat
    if p_h2o_channel_pa >= total_pressure_pa:
        raise ValueError(
            "dry gas pressure becomes nonphysical because channel water vapor partial pressure "
            f"is not below total pressure; got p_H2O={p_h2o_channel_pa:.3f} Pa and p_total={total_pressure_pa:.3f} Pa"
        )
    p_dry_pa = total_pressure_pa - p_h2o_channel_pa
    if p_dry_pa <= 0.0:
        raise ValueError(f"dry gas pressure must stay positive, got {p_dry_pa!r}")
    p_o2_channel_pa = oxygen_fraction * p_dry_pa
    c_o2_channel_mol_per_m3 = p_o2_channel_pa / (GAS_CONSTANT_J_PER_MOL_K * temperature_k_value)
    c_o2_cl_side_estimate_mol_per_m3 = c_o2_channel_mol_per_m3 * (1.0 - oxygen_utilization)
    c_h2o_channel_mol_per_m3 = p_h2o_channel_pa / (GAS_CONSTANT_J_PER_MOL_K * temperature_k_value)
    c_h2o_sat_mol_per_m3 = p_sat / (GAS_CONSTANT_J_PER_MOL_K * temperature_k_value)
    water_generation_molar_flux_mol_per_m2_s = current_density / (2.0 * FARADAY_CONSTANT_C_PER_MOL)
    water_generation_mass_flux_kg_per_m2_s = (
        water_generation_molar_flux_mol_per_m2_s * WATER_MOLAR_MASS_KG_PER_MOL
    )
    heat_flux_w_per_m2 = current_density * overpotential if overpotential is not None else None

    return {
        "case_id": case_id,
        "source": source,
        "temperature_k": temperature_k_value,
        "total_pressure_pa": total_pressure_pa,
        "relative_humidity_cathode": rh_cathode,
        "relative_humidity_anode": rh_anode,
        "current_density_a_per_m2": current_density,
        "cell_voltage_v": cell_voltage_value,
        "overpotential_v": overpotential,
        "oxygen_utilization": oxygen_utilization,
        "oxygen_mole_fraction_dry_air": oxygen_fraction,
        "active_area_m2": None if active_area_m2 is None else float(active_area_m2),
        "water_generation_molar_flux_mol_per_m2_s": water_generation_molar_flux_mol_per_m2_s,
        "water_generation_mass_flux_kg_per_m2_s": water_generation_mass_flux_kg_per_m2_s,
        "heat_flux_w_per_m2": heat_flux_w_per_m2,
        "water_saturation_pressure_pa": p_sat,
        "water_saturation_pressure_model": saturation_pressure_model,
        "water_saturation_pressure_temperature_source": "prescribed channel temperature_k",
        "channel_water_vapor_partial_pressure_pa": p_h2o_channel_pa,
        "dry_gas_pressure_pa": p_dry_pa,
        "oxygen_partial_pressure_pa": p_o2_channel_pa,
        "oxygen_concentration_channel_mol_per_m3": c_o2_channel_mol_per_m3,
        "oxygen_concentration_cl_side_estimate_mol_per_m3": c_o2_cl_side_estimate_mol_per_m3,
        "water_vapor_concentration_channel_mol_per_m3": c_h2o_channel_mol_per_m3,
        "water_vapor_saturation_concentration_mol_per_m3": c_h2o_sat_mol_per_m3,
        # Compatibility aliases for existing downstream code.
        "water_vapor_partial_pressure_channel_pa": p_h2o_channel_pa,
        "oxygen_concentration_inlet_mol_per_m3": c_o2_channel_mol_per_m3,
        "oxygen_concentration_outlet_mol_per_m3": c_o2_cl_side_estimate_mol_per_m3,
        "water_vapor_channel_concentration_mol_per_m3": c_h2o_channel_mol_per_m3,
        "water_source_mode": config["water_source"]["mode"],
        "description": (
            "Operating-point-derived PEMFC GDL boundary conditions for oxygen, "
            "water-vapor, and heat source terms."
        ),
    }


def derive_boundary_conditions(
    config: dict[str, Any],
    *,
    current_density_a_per_m2: float | None = None,
    relative_humidity_cathode: float | None = None,
    temperature_k: float | None = None,
    cell_voltage_v: float | None = None,
) -> dict[str, float | str | None]:
    operating_point = dict(config.get("active_operating_point", {}))
    if not operating_point:
        operating_point = {
            "case_id": config["project"]["case_name"],
            "source": config.get("input_mode", {}).get("source", "manual"),
            "temperature_k": config["fluid"]["temperature_k"],
            "total_pressure_pa": config["fluid"]["total_pressure_pa"],
            "relative_humidity_cathode": config["operating_point"]["relative_humidity_cathode"],
            "relative_humidity_anode": config["operating_point"].get("relative_humidity_anode", 1.0),
            "current_density_a_per_m2": config["operating_point"]["current_density_a_per_m2"],
            "cell_voltage_v": config["operating_point"].get("cell_voltage_v"),
            "overpotential_v": config["operating_point"].get("overpotential_v"),
            "oxygen_utilization": config["operating_point"].get("oxygen_utilization", 0.30),
            "oxygen_mole_fraction_dry_air": config["fluid"].get("oxygen_mole_fraction_dry_air", 0.21),
        }
    if current_density_a_per_m2 is not None:
        operating_point["current_density_a_per_m2"] = float(current_density_a_per_m2)
    if relative_humidity_cathode is not None:
        operating_point["relative_humidity_cathode"] = float(relative_humidity_cathode)
    if temperature_k is not None:
        operating_point["temperature_k"] = float(temperature_k)
    if cell_voltage_v is not None:
        operating_point["cell_voltage_v"] = float(cell_voltage_v)
    return derive_boundary_conditions_from_operating_point(config, operating_point)
