from __future__ import annotations

import math
from typing import Any

import numpy as np
import openpnm as op


def create_network(config: dict[str, Any], geometry: dict[str, float], setup: dict[str, Any]) -> dict[str, Any]:
    pn = op.network.Cubic(
        shape=[setup["nx"], setup["ny"], setup["nz"]],
        spacing=[setup["dx_m"], setup["dy_m"], setup["dz_m"]],
        connectivity=setup["connectivity"],
    )

    pore_cfg = config["network"]
    rng_seed = int(pore_cfg.get("rng_seed", 42))
    rng = np.random.default_rng(rng_seed)
    pore_size_model = str(pore_cfg.get("pore_size_model", "lognormal_diameter")).strip().lower()
    d_max = float(pore_cfg["max_diameter_fraction_of_min_spacing"]) * min(setup["dx_m"], setup["dy_m"], setup["dz_m"])
    if pore_size_model == "truncated_weibull_radius":
        lam = float(pore_cfg["weibull_lambda_m"])
        kappa = float(pore_cfg["weibull_kappa"])
        b_min = float(pore_cfg["weibull_b_min_m"])
        chi_max = float(pore_cfg["weibull_chi_max"])
        if min(lam, kappa, b_min, chi_max) <= 0.0 or chi_max >= 1.0:
            raise ValueError("Invalid truncated Weibull pore-size parameters")
        chi = rng.uniform(0.0, 1.0, pn.Np)
        pore_radius = lam * (-np.log(1.0 - chi * chi_max)) ** (-1.0 / kappa) + b_min
        pn["pore.diameter"] = np.minimum(2.0 * pore_radius, d_max)
    elif pore_size_model == "lognormal_diameter":
        mu_log = math.log(float(pore_cfg["mu_log_m"]))
        sigma_log = float(pore_cfg["sigma_log"])
        min_d = float(pore_cfg["min_diameter_m"])
        raw = rng.lognormal(mu_log, sigma_log, pn.Np)
        pn["pore.diameter"] = np.clip(raw, min_d, d_max)
    else:
        raise ValueError(f"Unsupported network.pore_size_model={pore_size_model!r}")

    p1, p2 = pn.conns[:, 0], pn.conns[:, 1]
    delta = np.abs(pn["pore.coords"][p2] - pn["pore.coords"][p1])
    axis = np.argmax(delta, axis=1)
    axis_factors = np.asarray(pore_cfg.get("throat_diameter_factors_by_axis", [1.0, 1.0, 1.0]), dtype=float)
    if axis_factors.shape != (3,) or np.any(axis_factors <= 0.0):
        raise ValueError("network.throat_diameter_factors_by_axis must contain three positive values")
    pn["throat.diameter"] = float(pore_cfg["throat_diameter_factor"]) * axis_factors[axis] * np.minimum(pn["pore.diameter"][p1], pn["pore.diameter"][p2])

    geometry_collection = op.models.collections.geometry.spheres_and_cylinders
    pn.add_model_collection(geometry_collection, domain="all")
    # ``spheres_and_cylinders`` adds OpenPNM's ``pore.seed`` model with a
    # default seed of ``None``.  Bind it to the configured network seed so
    # regeneration cannot introduce a second, process-dependent geometry.
    pn.models["pore.seed@all"]["seed"] = rng_seed
    pn.regenerate_models()

    return label_structured_network(pn, geometry, setup)


def label_structured_network(pn: Any, geometry: dict[str, Any], setup: dict[str, Any]) -> dict[str, Any]:
    """Apply the shared physical boundary labels independently of size sampling."""
    coords = pn["pore.coords"]
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]
    ix = np.floor(x / setup["dx_m"]).astype(int)
    iy = np.floor(y / setup["dy_m"]).astype(int)
    iz = np.floor(z / setup["dz_m"]).astype(int)

    layout = str(geometry.get("layout", "single_channel_rib"))
    if layout == "channel_rib_channel":
        rib_start = float(geometry["channel_left_width_m"])
        rib_end = rib_start + float(geometry["rib_width_m"])
        pn["pore.channel_left"] = y < rib_start
        pn["pore.rib"] = (y >= rib_start) & (y < rib_end)
        pn["pore.channel_right"] = y >= rib_end
        pn["pore.channel"] = pn["pore.channel_left"] | pn["pore.channel_right"]
    else:
        channel_split = geometry["channel_width_m"]
        pn["pore.channel"] = y < channel_split
        pn["pore.rib"] = y >= channel_split

    meta = {
        "x_user": x,
        "y_user": y,
        "z_user": z,
        "Ix": ix,
        "Iy": iy,
        "Iz": iz,
        "Nx": setup["nx"],
        "Ny": setup["ny"],
        "Nz": setup["nz"],
        "bottom_face": pn.pores("bottom"),
        "top_face": pn.pores("top"),
        "top_channel": np.intersect1d(pn.pores("top"), pn.pores("channel")),
        "top_channel_left": np.intersect1d(pn.pores("top"), pn.pores("channel_left")) if layout == "channel_rib_channel" else np.array([], dtype=int),
        "top_channel_right": np.intersect1d(pn.pores("top"), pn.pores("channel_right")) if layout == "channel_rib_channel" else np.array([], dtype=int),
        "top_rib": np.intersect1d(pn.pores("top"), pn.pores("rib")),
        "geometry": geometry,
        "resolved_geometry": dict(setup["resolved_geometry"]),
    }
    return {"network": pn, "meta": meta}
