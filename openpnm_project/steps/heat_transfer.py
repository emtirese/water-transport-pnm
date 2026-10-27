from __future__ import annotations

from typing import Any

import numpy as np
import openpnm as op
from openpnm.models.physics import source_terms

from ..geometry import directional_effective_conductivity, xrm_connection_geometry
from ..numerical_tolerances import NUMERICAL_TOLERANCES


def _thermal_settings(config: dict[str, Any], boundary_conditions: dict[str, Any]) -> dict[str, Any]:
    """Resolve effective GDL properties and the selected external thermal BCs.

    ``reduced_aghighi_2017`` deliberately uses the paper-style upper-rib
    Dirichlet condition.  Its result therefore has no dependency on the
    engineering channel-film coefficient or GDL/BPP contact resistance.
    Those quantities remain mandatory for the optional engineering boundary.
    """
    thermal = dict(config.get("thermal", {}))
    reference_temperature = float(boundary_conditions["temperature_k"])
    liquid_mode = str(config.get("liquid_model", {}).get("active_mode", "")).strip().lower()
    reduced_model = liquid_mode == "reduced_aghighi_2017"
    legacy_conductivity = float(thermal.get("solid_thermal_conductivity_w_per_m_k", 1.0))
    values = {
        "boundary_model": str(thermal.get("boundary_model", "robin_channel_contact_rib")).strip().lower(),
        "effective_thermal_conductivity_in_plane_w_per_m_k": float(
            thermal.get("effective_thermal_conductivity_in_plane_w_per_m_k", legacy_conductivity)
        ),
        "effective_thermal_conductivity_through_plane_w_per_m_k": float(
            thermal.get("effective_thermal_conductivity_through_plane_w_per_m_k", legacy_conductivity)
        ),
        "channel_gas_temperature_k": float(
            thermal.get("channel_gas_temperature_k", thermal.get("channel_temperature_k", reference_temperature))
        ),
        # ``rib_temperature_K`` is the explicit reduced-model input.  Retain
        # the established engineering spelling as a compatible fallback.
        "rib_plate_temperature_k": float(
            thermal.get("rib_temperature_K", thermal.get("rib_plate_temperature_k", reference_temperature))
        ),
        "reduced_model": reduced_model,
    }
    if (
        values["effective_thermal_conductivity_in_plane_w_per_m_k"] <= 0.0
        or values["effective_thermal_conductivity_through_plane_w_per_m_k"] <= 0.0
    ):
        raise ValueError("effective GDL thermal conductivities must be positive")
    if values["channel_gas_temperature_k"] <= 0.0 or values["rib_plate_temperature_k"] <= 0.0:
        raise ValueError("thermal boundary temperatures must be positive")
    if values["boundary_model"] not in {"robin_channel_contact_rib", "paper_rib_dirichlet"}:
        raise ValueError("thermal.boundary_model must be 'robin_channel_contact_rib' or 'paper_rib_dirichlet'")
    if reduced_model:
        if values["boundary_model"] != "paper_rib_dirichlet":
            raise ValueError(
                "reduced_aghighi_2017 requires thermal.boundary_model='paper_rib_dirichlet'"
            )
        # Do not parse or validate engineering-only inputs in the reduced
        # route: inherited or deliberately invalid values cannot influence
        # the Dirichlet-rib thermal solution.
        values["channel_heat_transfer_coefficient_w_per_m2_k"] = None
        values["rib_contact_resistance_m2_k_per_w"] = None
        values["channel_convection_active"] = False
        values["gdl_bpp_contact_resistance_active"] = False
    else:
        # The concise spellings are accepted for engineering studies while
        # preserving the existing configuration keys and numerical behavior.
        values["channel_heat_transfer_coefficient_w_per_m2_k"] = float(
            thermal.get(
                "channel_heat_transfer_coefficient",
                thermal.get("channel_heat_transfer_coefficient_w_per_m2_k", 80.0),
            )
        )
        values["rib_contact_resistance_m2_k_per_w"] = float(
            thermal.get(
                "contact_resistance_m2K_per_W",
                thermal.get("rib_contact_resistance_m2_k_per_w", 1e-4),
            )
        )
        if values["channel_heat_transfer_coefficient_w_per_m2_k"] <= 0.0:
            raise ValueError("thermal.channel_heat_transfer_coefficient_w_per_m2_k must be positive")
        if values["rib_contact_resistance_m2_k_per_w"] <= 0.0:
            raise ValueError("thermal.rib_contact_resistance_m2_k_per_w must be positive")
        values["channel_convection_active"] = values["boundary_model"] == "robin_channel_contact_rib"
        values["gdl_bpp_contact_resistance_active"] = values["boundary_model"] == "robin_channel_contact_rib"
    return values


def _projected_active_area_m2(case_bundle: dict[str, Any]) -> float:
    geometry = case_bundle["meta"]["geometry"]
    return float(geometry["channel_length_m"]) * float(geometry["channel_width_m"] + geometry["rib_width_m"])


def _effective_lattice_thermal_conductance(
    pn: Any, settings: dict[str, Any], *, geometry_mode: str, resolved_geometry: dict[str, Any] | None = None
) -> np.ndarray:
    """Return finite-volume conductances for the resolved Cartesian GDL volume.

    The pore/throat radii describe gas void space and therefore must *not* be
    used as the cross-section of the solid heat path.  Instead, the thermal
    network is the consistent finite-volume discretization of an effective GDL
    conductivity tensor on the same grid.  This avoids treating a pore throat
    as an artificial carbon-fibre heat bridge.
    """
    k = np.asarray(
        [
            settings["effective_thermal_conductivity_in_plane_w_per_m_k"],
            settings["effective_thermal_conductivity_in_plane_w_per_m_k"],
            settings["effective_thermal_conductivity_through_plane_w_per_m_k"],
        ],
        dtype=float,
    )
    mode = str(geometry_mode).strip().lower()
    coords = np.asarray(pn["pore.coords"], dtype=float)
    conns = np.asarray(pn["throat.conns"], dtype=int)
    if mode == "xrm":
        # XRM needs a physically defined Voronoi/control-volume interface area.
        # Never substitute the gas-throat cross-section here.
        area_property = None if resolved_geometry is None else resolved_geometry.get("effective_thermal_interface_area_property")
        if not area_property or area_property not in pn:
            raise ValueError(
                "XRM thermal geometry requires an effective connection/interface area. "
                "L_ij and directional anisotropic conductivity are available, but A_eff,ij has not been defined."
            )
        length, unit = xrm_connection_geometry(coords, conns)
        k_eff = directional_effective_conductivity(unit, *k)
        area = np.asarray(pn[area_property], dtype=float)
        if area.shape != (pn.Nt,) or not np.all(np.isfinite(area)) or np.any(area <= 0.0):
            raise ValueError("The supplied XRM effective thermal interface-area property must be finite and positive per throat")
        return k_eff * area / length
    if mode != "structured_cubic" or resolved_geometry is None:
        raise ValueError("Structured thermal conductance requires resolved structured_cubic geometry")
    spacing = np.asarray([resolved_geometry["dx_m"], resolved_geometry["dy_m"], resolved_geometry["dz_m"]], dtype=float)
    delta = np.abs(coords[conns[:, 1]] - coords[conns[:, 0]])
    axis = np.argmax(delta, axis=1)
    if np.any(spacing <= 0.0) or np.any(np.count_nonzero(delta > NUMERICAL_TOLERANCES.coordinate_direction_m, axis=1) != 1):
        raise ValueError("openpnm_fourier currently requires a 6-connected Cartesian GDL network")
    # Singleton axes have no connections from which to infer spacing; their
    # control-volume width remains the explicitly resolved domain width.
    inferred = np.asarray([
        np.min(np.diff(values)) if values.size > 1 else spacing[direction]
        for direction in range(3)
        for values in [np.unique(coords[:, direction])]
    ], dtype=float)
    if not np.allclose(inferred, spacing, rtol=1e-10, atol=NUMERICAL_TOLERANCES.coordinate_direction_m):
        raise ValueError("Structured pore-coordinate spacing is inconsistent with the resolved geometry")
    face_area = np.asarray(
        [spacing[1] * spacing[2], spacing[0] * spacing[2], spacing[0] * spacing[1]], dtype=float
    )
    return k[axis] * face_area[axis] / spacing[axis]


def _top_pore_area_m2(case_bundle: dict[str, Any]) -> float:
    """Area represented by one upper Cartesian control-volume face."""
    meta = case_bundle["meta"]
    geometry = meta["geometry"]
    resolved = meta["resolved_geometry"]
    if resolved["geometry_mode"] != "structured_cubic":
        raise ValueError("Top control-volume face area is only defined for structured_cubic geometry")
    dx, dy = float(resolved["dx_m"]), float(resolved["dy_m"])
    expected_area = float(geometry["channel_length_m"]) * (
        float(geometry["channel_width_m"]) + float(geometry["rib_width_m"])
    )
    face_count = len(case_bundle["meta"]["top_face"])
    # The numerical grid is constructed from the specified projected area.  The
    # equality check catches accidental mismatch of geometry and grid spacing.
    if not np.isclose(
        dx * dy * face_count,
        expected_area,
        rtol=NUMERICAL_TOLERANCES.geometry_area_relative,
        atol=NUMERICAL_TOLERANCES.geometry_area_absolute_m2,
    ):
        raise ValueError("Top-face control-volume area is inconsistent with the configured projected GDL area")
    return float(dx * dy)


def _add_linear_reservoir(
    solid: Any,
    *,
    name: str,
    conductance_w_per_k: np.ndarray,
    reservoir_temperature_k: float,
) -> str:
    """Add q = G(T_reservoir - T_pore) as an OpenPNM linear source term."""
    a1_name = f"pore.{name}_a1"
    a2_name = f"pore.{name}_a2"
    source_name = f"pore.{name}_heat_exchange"
    solid[a1_name] = -np.asarray(conductance_w_per_k, dtype=float)
    solid[a2_name] = np.asarray(conductance_w_per_k, dtype=float) * float(reservoir_temperature_k)
    solid.add_model(
        propname=source_name,
        model=source_terms.linear,
        X="pore.temperature",
        A1=a1_name,
        A2=a2_name,
    )
    return source_name


def _add_constant_heat_source(solid: Any, *, name: str, heat_rate_w: np.ndarray) -> str:
    """Add a prescribed pore heat rate; positive values heat the GDL."""
    a1_name = f"pore.{name}_a1"
    a2_name = f"pore.{name}_a2"
    source_name = f"pore.{name}_heat_source"
    solid[a1_name] = np.zeros_like(heat_rate_w, dtype=float)
    solid[a2_name] = np.asarray(heat_rate_w, dtype=float)
    solid.add_model(propname=source_name, model=source_terms.linear, X="pore.temperature", A1=a1_name, A2=a2_name)
    return source_name


def _solve_uniform(case_bundle: dict[str, Any], boundary_conditions: dict[str, Any]) -> dict[str, Any]:
    n_pores = case_bundle["network"].Np
    temperature_k = float(boundary_conditions["temperature_k"])
    pore_temperature = np.full(n_pores, temperature_k, dtype=float)
    return {
        "mode": "uniform",
        "pore_temperature_k": pore_temperature,
        "temperature_min_k": float(pore_temperature.min()),
        "temperature_max_k": float(pore_temperature.max()),
        "heat_flux_w_per_m2": boundary_conditions.get("heat_flux_w_per_m2"),
        "energy_balance_available": False,
        "energy_balance_note": "Uniform-temperature compatibility mode; no conductive energy balance is solved.",
        "description": "Uniform pore temperature from the operating-point input.",
    }


def _solve_openpnm_fourier(
    config: dict[str, Any], case_bundle: dict[str, Any], boundary_conditions: dict[str, Any], *, pore_heat_source_w: np.ndarray | None = None
) -> dict[str, Any]:
    pn = case_bundle["network"]
    meta = case_bundle["meta"]
    settings = _thermal_settings(config, boundary_conditions)
    heat_flux = boundary_conditions.get("heat_flux_w_per_m2")
    if heat_flux is None:
        raise ValueError("openpnm_fourier heat transfer requires operating_point.overpotential_v")
    heat_flux = float(heat_flux)
    if heat_flux < 0.0:
        raise ValueError("heat flux j*eta must be non-negative")

    bottom = np.asarray(meta["bottom_face"], dtype=int)
    top_channel = np.asarray(meta["top_channel"], dtype=int)
    top_rib = np.asarray(meta["top_rib"], dtype=int)
    if bottom.size == 0 or top_rib.size == 0 or (
        settings["boundary_model"] == "robin_channel_contact_rib" and top_channel.size == 0
    ):
        raise ValueError("The thermal model requires bottom and top-rib pores; engineering Robin mode also requires top-channel pores")

    # A separate solid phase uses the existing GDL topology with calibrated,
    # direction-dependent effective conductances.  A resolved fibre network
    # and gas/solid interfacial heat transfer remain later extensions.
    solid = op.phase.Phase(network=pn)
    resolved_geometry = dict(meta["resolved_geometry"])
    solid["throat.thermal_conductance"] = _effective_lattice_thermal_conductance(
        pn, settings, geometry_mode=resolved_geometry["geometry_mode"], resolved_geometry=resolved_geometry
    )
    solid["pore.temperature"] = np.full(pn.Np, float(boundary_conditions["temperature_k"]), dtype=float)
    top_area = _top_pore_area_m2(case_bundle)
    channel_g = np.zeros(pn.Np, dtype=float)
    rib_g = np.zeros(pn.Np, dtype=float)
    channel_source = None
    rib_source = None
    if settings["boundary_model"] == "robin_channel_contact_rib":
        channel_g[top_channel] = settings["channel_heat_transfer_coefficient_w_per_m2_k"] * top_area
        rib_g[top_rib] = top_area / settings["rib_contact_resistance_m2_k_per_w"]
        channel_source = _add_linear_reservoir(
            solid,
            name="channel",
            conductance_w_per_k=channel_g,
            reservoir_temperature_k=settings["channel_gas_temperature_k"],
        )
        rib_source = _add_linear_reservoir(
            solid,
            name="rib",
            conductance_w_per_k=rib_g,
            reservoir_temperature_k=settings["rib_plate_temperature_k"],
        )
    latent_source = None
    latent_heat_rate_w = np.zeros(pn.Np, dtype=float) if pore_heat_source_w is None else np.asarray(pore_heat_source_w, dtype=float)
    if latent_heat_rate_w.shape != (pn.Np,):
        raise ValueError("pore_heat_source_w must contain one heat rate per pore")
    latent_internal_heat_rate_w = latent_heat_rate_w.copy()
    latent_relocations: list[dict[str, float | int]] = []
    if settings["boundary_model"] == "paper_rib_dirichlet":
        # A Dirichlet pore cannot also carry an OpenPNM source term.  Preserve
        # the local energy by assigning a possible interfacial latent term at
        # the prescribed-temperature rib pore to its nearest GDL neighbour.
        conns = np.asarray(pn["throat.conns"], dtype=int)
        top_rib_set = set(top_rib.tolist())
        for pore in top_rib:
            rate = latent_internal_heat_rate_w[pore]
            if rate == 0.0:
                continue
            neighbours = conns[conns[:, 0] == pore, 1].tolist() + conns[conns[:, 1] == pore, 0].tolist()
            recipient = next((idx for idx in neighbours if idx not in top_rib_set), None)
            if recipient is None:
                raise ValueError(
                    "A nonzero latent source on a Dirichlet-rib pore requires a neighbouring non-Dirichlet GDL pore"
                )
            latent_internal_heat_rate_w[recipient] += rate
            latent_internal_heat_rate_w[pore] = 0.0
            latent_relocations.append(
                {"from_pore": int(pore), "to_pore": int(recipient), "heat_rate_w": float(rate)}
            )
    if np.any(latent_internal_heat_rate_w != 0.0):
        latent_source = _add_constant_heat_source(solid, name="latent", heat_rate_w=latent_internal_heat_rate_w)
    solid.regenerate_models()

    algorithm = op.algorithms.FourierConduction(network=pn, phase=solid)
    algorithm.settings["conductance"] = "throat.thermal_conductance"
    if settings["boundary_model"] == "paper_rib_dirichlet":
        algorithm.set_value_BC(pores=top_rib, values=settings["rib_plate_temperature_k"])
    else:
        algorithm.set_source(pores=top_channel, propname=channel_source)
        algorithm.set_source(pores=top_rib, propname=rib_source)
    # OpenPNM forbids a source term and a rate BC on the same pore.  Latent
    # heat at the CL/GDL boundary is therefore added directly to that boundary
    # rate; all other latent heat remains a local source term.
    boundary_pores = bottom if settings["boundary_model"] != "paper_rib_dirichlet" else np.union1d(bottom, top_rib)
    latent_source_pores = np.setdiff1d(np.flatnonzero(latent_internal_heat_rate_w != 0.0), boundary_pores, assume_unique=False)
    if latent_source is not None and latent_source_pores.size:
        algorithm.set_source(pores=latent_source_pores, propname=latent_source)
    applied_heat_rate = heat_flux * _projected_active_area_m2(case_bundle)
    algorithm.set_rate_BC(
        pores=bottom,
        rates=np.full(bottom.size, applied_heat_rate / bottom.size) + latent_heat_rate_w[bottom],
    )
    algorithm.run()
    pore_temperature = np.asarray(algorithm["pore.temperature"], dtype=float)

    # Positive values are heat removed from the GDL by the external reservoirs.
    if settings["boundary_model"] == "paper_rib_dirichlet":
        channel_rate_raw = 0.0
        rib_rate_raw = abs(float(np.sum(algorithm.rate(pores=top_rib))))
    else:
        channel_rate_raw = float(np.sum(channel_g[top_channel] * (pore_temperature[top_channel] - settings["channel_gas_temperature_k"])))
        rib_rate_raw = float(np.sum(rib_g[top_rib] * (pore_temperature[top_rib] - settings["rib_plate_temperature_k"])))
    top_outlet_rate = channel_rate_raw + rib_rate_raw
    total_latent_heat_rate = float(np.sum(latent_heat_rate_w))
    total_heat_input = applied_heat_rate + total_latent_heat_rate
    energy_residual = total_heat_input - top_outlet_rate
    relative_residual = abs(energy_residual) / max(
        abs(total_heat_input), NUMERICAL_TOLERANCES.positive_denominator
    )
    energy_tolerance_w = max(
        abs(total_heat_input) * NUMERICAL_TOLERANCES.energy_balance_relative,
        NUMERICAL_TOLERANCES.energy_balance_absolute_w,
    )
    return {
        "mode": "openpnm_fourier",
        "pore_temperature_k": pore_temperature,
        "temperature_min_k": float(np.min(pore_temperature)),
        "temperature_max_k": float(np.max(pore_temperature)),
        "heat_flux_w_per_m2": heat_flux,
        "effective_thermal_conductivity_in_plane_w_per_m_k": settings[
            "effective_thermal_conductivity_in_plane_w_per_m_k"
        ],
        "effective_thermal_conductivity_through_plane_w_per_m_k": settings[
            "effective_thermal_conductivity_through_plane_w_per_m_k"
        ],
        "channel_gas_temperature_k": settings["channel_gas_temperature_k"],
        "rib_plate_temperature_k": settings["rib_plate_temperature_k"],
        "thermal_boundary_model": settings["boundary_model"],
        "channel_heat_transfer_coefficient_w_per_m2_k": settings["channel_heat_transfer_coefficient_w_per_m2_k"],
        "rib_contact_resistance_m2_k_per_w": settings["rib_contact_resistance_m2_k_per_w"],
        "channel_convection_active": settings["channel_convection_active"],
        "gdl_bpp_contact_resistance_active": settings["gdl_bpp_contact_resistance_active"],
        "applied_heat_rate_w": applied_heat_rate,
        "latent_heat_rate_w": total_latent_heat_rate,
        "latent_heat_source_mapping": {
            "method": (
                "porewise OpenPNM constant source; bottom-boundary sources are added to the local rate BC; "
                "a Dirichlet-rib source is transferred only to its nearest non-Dirichlet GDL neighbour"
            ),
            "input_nonzero_source_pore_count": int(np.count_nonzero(latent_heat_rate_w != 0.0)),
            "thermal_nonzero_source_pore_count": int(np.count_nonzero(latent_internal_heat_rate_w != 0.0)),
            "dirichlet_rib_relocation_count": int(len(latent_relocations)),
            "dirichlet_rib_relocated_power_w": float(sum(item["heat_rate_w"] for item in latent_relocations)),
            "dirichlet_rib_relocation_examples": latent_relocations[:3],
            "input_total_w": total_latent_heat_rate,
            "mapped_total_w": float(np.sum(latent_internal_heat_rate_w)),
            "mapping_residual_w": float(np.sum(latent_internal_heat_rate_w) - total_latent_heat_rate),
        },
        "total_heat_input_w": total_heat_input,
        "channel_heat_rate_raw_w": channel_rate_raw,
        "rib_heat_rate_raw_w": rib_rate_raw,
        "top_heat_removal_rate_w": top_outlet_rate,
        "energy_balance_residual_w": energy_residual,
        "energy_balance_relative_residual": relative_residual,
        "energy_balance_available": True,
        "energy_balance_tolerance_w": energy_tolerance_w,
        "energy_balance_converged": bool(abs(energy_residual) <= energy_tolerance_w),
        "energy_balance_note": (
            "Conductive solid-GDL balance with prescribed CL/GDL heat flux and a prescribed upper-rib temperature; "
            "any supplied phase-change latent heat is included."
            if settings["boundary_model"] == "paper_rib_dirichlet"
            else "Conductive solid-GDL balance with prescribed CL/GDL heat flux, channel-gas Robin heat transfer, "
            "and a rib/BPP thermal-contact resistance; any supplied phase-change latent heat is included."
        ),
        # Delta T is the conducting-network response to the local heat field.
        # It must not be interpreted as a second local phase-change source map:
        # its porewise sign need not equal the Eq.-17 or latent-source sign.
        "description": (
            "OpenPNM FourierConduction: q''_irr = j*eta at CL/GDL; prescribed temperature at the upper rib; channel top adiabatic."
            if settings["boundary_model"] == "paper_rib_dirichlet"
            else "OpenPNM FourierConduction: q''_irr = j*eta at CL/GDL; heat leaves through the channel-gas film and rib/BPP contact."
        ),
    }


def solve_heat_transfer(
    config: dict[str, Any], case_bundle: dict[str, Any], boundary_conditions: dict[str, Any], *, pore_heat_source_w: np.ndarray | None = None
) -> dict[str, Any]:
    mode = str(config.get("model_choices", {}).get("heat_transfer", {}).get("mode", "uniform")).strip().lower()
    if mode == "uniform":
        return _solve_uniform(case_bundle, boundary_conditions)
    if mode == "openpnm_fourier":
        return _solve_openpnm_fourier(config, case_bundle, boundary_conditions, pore_heat_source_w=pore_heat_source_w)
    raise NotImplementedError(f"Unsupported heat_transfer mode: {mode!r}")
