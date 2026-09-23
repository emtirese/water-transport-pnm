from __future__ import annotations

from typing import Any

import numpy as np
import openpnm as op
from openpnm.models.physics import diffusive_conductance

from .capillary_pressure_models import assign_capillary_entry_pressure
from .reduced_saturation_pressure import ensure_reduced_antoine_saturation_pressure


# Fuller--Schettler--Giddings inputs for the explicit reduced-model binary
# pair.  The cathode dry gas is represented as one air-equivalent stagnant
# pseudo-component (principally N2/O2), rather than treating the default
# OpenPNM Air O2--N2 value as a water-vapor diffusivity.
_H2O_MOLECULAR_WEIGHT_G_PER_MOL = 18.01528
_H2O_FULLER_DIFFUSION_VOLUME = 13.1
_CATHODE_DRY_GAS_MOLECULAR_WEIGHT_G_PER_MOL = 28.97
_CATHODE_DRY_GAS_FULLER_DIFFUSION_VOLUME = 20.1
_UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K = 8.31446261815324


def _stagnant_film_transport_coefficient(
    phase: Any,
    *,
    temperature: str = "pore.temperature",
    pressure: str = "pore.pressure",
    diffusivity: str = "pore.h2o_vapor_diffusivity",
) -> np.ndarray:
    """Return the local Aghighi--Gostick coefficient ``c_total * D_H2O``."""
    return (
        np.asarray(phase[pressure], dtype=float)
        / (_UNIVERSAL_GAS_CONSTANT_J_PER_MOL_K * np.asarray(phase[temperature], dtype=float))
        * np.asarray(phase[diffusivity], dtype=float)
    )


def _add_reduced_h2o_vapor_transport_properties(air: Any, pn: Any) -> dict[str, str]:
    """Attach explicit H2O/cathode-dry-gas transport properties to ``air``.

    The OpenPNM Fuller--Schettler--Giddings property model supplies the
    binary molecular diffusivity.  OpenPNM's generic pore--throat--pore
    conductance model then applies the existing geometric size factors.
    """
    # These pair constants are phase parameters, not pore fields.  The
    # installed OpenPNM FSG model accepts these two-item arrays directly.
    air.params["h2o_vapor_binary_molecular_weights_g_per_mol"] = np.asarray(
        [_H2O_MOLECULAR_WEIGHT_G_PER_MOL, _CATHODE_DRY_GAS_MOLECULAR_WEIGHT_G_PER_MOL], dtype=float
    )
    air.params["h2o_vapor_binary_diffusion_volumes"] = np.asarray(
        [_H2O_FULLER_DIFFUSION_VOLUME, _CATHODE_DRY_GAS_FULLER_DIFFUSION_VOLUME], dtype=float
    )
    air.add_model(
        propname="pore.h2o_vapor_diffusivity",
        model=op.models.phase.diffusivity.gas_mixture_fesg,
        T="pore.temperature",
        P="pore.pressure",
        MWs="param.h2o_vapor_binary_molecular_weights_g_per_mol",
        Vdms="param.h2o_vapor_binary_diffusion_volumes",
    )
    air.add_model(
        propname="throat.h2o_vapor_diffusivity",
        model=op.models.misc.from_neighbor_pores,
        prop="pore.h2o_vapor_diffusivity",
        mode="mean",
    )
    air.add_model(
        propname="throat.h2o_vapor_diffusive_conductance",
        model=diffusive_conductance.generic_diffusive,
        pore_diffusivity="pore.h2o_vapor_diffusivity",
        throat_diffusivity="throat.h2o_vapor_diffusivity",
        size_factors="throat.diffusive_size_factors",
    )
    air.add_model(
        propname="pore.stagnant_film_transport_coefficient",
        model=_stagnant_film_transport_coefficient,
        temperature="pore.temperature",
        pressure="pore.pressure",
        diffusivity="pore.h2o_vapor_diffusivity",
    )
    air.add_model(
        propname="throat.stagnant_film_transport_coefficient",
        model=op.models.misc.from_neighbor_pores,
        prop="pore.stagnant_film_transport_coefficient",
        mode="mean",
    )
    air.add_model(
        propname="throat.stagnant_film_diffusive_conductance",
        model=diffusive_conductance.generic_diffusive,
        pore_diffusivity="pore.stagnant_film_transport_coefficient",
        throat_diffusivity="throat.stagnant_film_transport_coefficient",
        size_factors="throat.diffusive_size_factors",
    )
    return {
        "diffusivity_property": "pore.h2o_vapor_diffusivity",
        "conductance_property": "throat.h2o_vapor_diffusive_conductance",
        "stagnant_film_conductance_property": "throat.stagnant_film_diffusive_conductance",
        "formulation": "OpenPNM gas_mixture_fesg (Fuller-Schettler-Giddings binary gas correlation)",
        "species_pair": "H2O vapor / air-equivalent cathode dry stagnant gas (N2/O2 reference pseudo-component)",
    }


def _add_paper_eq2_eq3_conduit_lengths(pn: Any) -> None:
    """Attach OpenPNM's exact spheres-and-cylinders conduit segment lengths.

    This property is only needed by the verification-only Eq. (2)--(3)
    conductance benchmark.  It derives the i-pore half, throat, and j-pore
    half directly from the existing network diameters and coordinates.
    """
    pn.add_model(
        propname="throat.conduit_lengths",
        model=op.models.geometry.conduit_lengths.spheres_and_cylinders,
        pore_diameter="pore.diameter",
        throat_diameter="throat.diameter",
    )


def setup_case(config: dict[str, Any], network_bundle: dict[str, Any]) -> dict[str, Any]:
    pn = network_bundle["network"]
    fluid = config["fluid"]
    gdl = config["gdl"]

    water = op.phase.Water(network=pn)
    air = op.phase.Air(network=pn)
    air["pore.temperature"] = float(fluid["temperature_k"])
    air["pore.pressure"] = float(fluid["total_pressure_pa"])
    air.regenerate_models()

    d_ab = float(np.asarray(air["pore.diffusivity"]).mean())
    air["pore.diffusivity"] = d_ab
    air["throat.diffusivity"] = d_ab * np.ones(pn.Nt)

    capillary_summary = assign_capillary_entry_pressure(config, network_bundle, water)

    pn.add_model(
        propname="throat.diffusive_size_factors",
        model=op.models.geometry.diffusive_size_factors.spheres_and_cylinders,
        pore_diameter="pore.diameter",
        throat_diameter="throat.diameter",
    )
    air.add_model(
        propname="throat.diffusive_conductance",
        model=diffusive_conductance.generic_diffusive,
        pore_diffusivity="pore.diffusivity",
        throat_diffusivity="throat.diffusivity",
        size_factors="throat.diffusive_size_factors",
    )
    h2o_vapor_transport = None
    if str(config.get("liquid_model", {}).get("active_mode", "")).strip().lower() == "reduced_aghighi_2017":
        h2o_vapor_transport = _add_reduced_h2o_vapor_transport_properties(air, pn)
        ensure_reduced_antoine_saturation_pressure(
            {"network": pn, "water": water}, temperature_k=np.full(pn.Np, float(fluid["temperature_k"]))
        )
        conductance_model = str(
            config.get("reduced_vapor_transport", {}).get("conductance_model", "paper_eq2_eq3")
        ).strip().lower()
        if conductance_model == "paper_eq2_eq3":
            _add_paper_eq2_eq3_conduit_lengths(pn)
    pn.regenerate_models()
    air.regenerate_models()

    return {
        "network": pn,
        "meta": network_bundle["meta"],
        "water": water,
        "air": air,
        "h2o_vapor_transport": h2o_vapor_transport,
        "capillary_pressure": capillary_summary,
    }
