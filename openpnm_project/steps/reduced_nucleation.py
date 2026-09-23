"""Reduced Aghighi--Gostick Eq. 16 initial-nucleation diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

from .reduced_saturation_pressure import ensure_reduced_antoine_saturation_pressure


def _equilibrium_log_xb_at_pores(
    saturation_pressure_pa: np.ndarray,
    pressure_pa: np.ndarray,
    pores: np.ndarray,
) -> np.ndarray:
    """Return local saturated ``X_B* = ln(1 - p_sat/P)`` for selected pores."""
    pores = np.asarray(pores, dtype=int)
    if pores.size == 0:
        return np.asarray([], dtype=float)
    saturation_pressure = np.asarray(saturation_pressure_pa, dtype=float)[pores]
    pressure = np.asarray(pressure_pa, dtype=float)[pores]
    if np.any(saturation_pressure >= pressure):
        bad = pores[np.flatnonzero(saturation_pressure >= pressure)]
        raise ValueError(
            "Eq. 16 equilibrium state is nonphysical because p_sat(T) >= P at pores "
            + ", ".join(map(str, bad))
        )
    x_b_star = 1.0 - saturation_pressure / pressure
    if np.any(x_b_star <= 0.0) or np.any(x_b_star > 1.0):
        raise ValueError("Eq. 16 equilibrium stagnant-gas mole fraction must lie in (0, 1]")
    return np.log(x_b_star)


def _compute_eq16_nucleation_rates(
    network: Any,
    *,
    site_mask: np.ndarray,
    dry_log_xb: np.ndarray,
    dry_throat_conductance_mol_per_s: np.ndarray,
    saturation_log_xb_at_sites: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate Aghighi--Gostick Eq. 16 from the *dry* pre-nucleation field.

    The paper defines

    ``r1 = sum_k g_kp (X_B,k - X_B,p)``
    ``r2 = sum_k g_kp (X_B,k - X_B,p*)``
    ``r_c,p = r2 - r1``.

    With ``X_B = ln(x_B)``, a supersaturated water-vapor pore has
    ``X_B,p < X_B,p*``.  Hence the paper-signed ``r_c,p`` is negative for
    condensation.  The project convention is positive liquid gain, so the
    project Eq.-16 condensation rate is ``-(r2-r1) = r1-r2``.

    All neighbours and conductances are taken from the original dry solution;
    no globally re-solved wet field enters this calculation.
    """
    site_mask = np.asarray(site_mask, dtype=bool)
    dry_log_xb = np.asarray(dry_log_xb, dtype=float)
    conductance = np.asarray(dry_throat_conductance_mol_per_s, dtype=float)
    site_pores = np.flatnonzero(site_mask)
    saturation_values = np.asarray(saturation_log_xb_at_sites, dtype=float)

    if site_mask.shape != (network.Np,):
        raise ValueError("site_mask must contain one boolean per pore")
    if dry_log_xb.shape != (network.Np,):
        raise ValueError("dry_log_xb must contain one value per pore")
    if conductance.shape != (network.Nt,):
        raise ValueError("dry_throat_conductance_mol_per_s must contain one value per throat")
    if saturation_values.shape != (site_pores.size,):
        raise ValueError("saturation_log_xb_at_sites must contain one value per nucleation site")
    if not np.all(np.isfinite(dry_log_xb)) or not np.all(np.isfinite(conductance)):
        raise ValueError("Eq. 16 dry field and conductance must be finite")
    if np.any(conductance < 0.0):
        raise ValueError("Eq. 16 dry throat conductance must be non-negative")

    r1 = np.zeros(network.Np, dtype=float)
    r2 = np.zeros(network.Np, dtype=float)
    if site_pores.size == 0:
        return {
            "pore.eq16_r1_mol_per_s": r1,
            "pore.eq16_r2_mol_per_s": r2,
            "pore.eq16_paper_rate_change_mol_per_s": np.zeros(network.Np, dtype=float),
            "pore.eq16_nucleation_rate_change_mol_per_s": np.zeros(network.Np, dtype=float),
        }

    saturation_log_xb = np.full(network.Np, np.nan, dtype=float)
    saturation_log_xb[site_pores] = saturation_values
    conns = np.asarray(network["throat.conns"], dtype=int)

    left_site = site_mask[conns[:, 0]]
    if np.any(left_site):
        p = conns[left_site, 0]
        k = conns[left_site, 1]
        g = conductance[left_site]
        np.add.at(r1, p, g * (dry_log_xb[k] - dry_log_xb[p]))
        np.add.at(r2, p, g * (dry_log_xb[k] - saturation_log_xb[p]))

    right_site = site_mask[conns[:, 1]]
    if np.any(right_site):
        p = conns[right_site, 1]
        k = conns[right_site, 0]
        g = conductance[right_site]
        np.add.at(r1, p, g * (dry_log_xb[k] - dry_log_xb[p]))
        np.add.at(r2, p, g * (dry_log_xb[k] - saturation_log_xb[p]))

    paper_rate_change = r2 - r1
    project_condensation_rate = -paper_rate_change
    return {
        "pore.eq16_r1_mol_per_s": r1,
        "pore.eq16_r2_mol_per_s": r2,
        "pore.eq16_paper_rate_change_mol_per_s": paper_rate_change,
        "pore.eq16_nucleation_rate_change_mol_per_s": project_condensation_rate,
    }


def detect_reduced_nucleation(
    case_bundle: dict[str, Any], relative_humidity_bundle: dict[str, Any], vapor_bundle: dict[str, Any]
) -> dict[str, Any]:
    """Select currently dry, unconstrained pores satisfying the strict rule RH > 1."""
    pn = case_bundle["network"]
    meta = case_bundle["meta"]
    rh = np.asarray(relative_humidity_bundle["pore_relative_humidity"], dtype=float)
    temperature = np.asarray(relative_humidity_bundle["pore_temperature_k"], dtype=float)
    pressure = np.asarray(case_bundle["air"]["pore.pressure"], dtype=float)
    x_h2o = np.asarray(vapor_bundle["pore.h2o_vapor_mole_fraction"], dtype=float)
    x_b_log = np.asarray(vapor_bundle["pore.stagnant_gas_log_mole_fraction"], dtype=float)
    channel = np.asarray(meta["top_channel"], dtype=int)
    bottom = np.asarray(meta["bottom_face"], dtype=int)
    constrained = np.zeros(pn.Np, dtype=bool)
    constrained[channel] = True
    constrained[bottom] = True
    candidate = rh > 1.0  # Paper rule: strict supersaturation, no added physical threshold.
    site = candidate & ~constrained
    site_pores = np.flatnonzero(site)

    # Eq. 16 is an initial-nucleation diagnostic and therefore must use the
    # original dry field.  The first reduced solve stores this conductance
    # explicitly; the active property is accepted as a compatibility fallback
    # only when the topology is still entirely dry.
    dry_conductance = vapor_bundle.get("throat.stagnant_film_diffusive_conductance_dry")
    if dry_conductance is None:
        dry_conductance = vapor_bundle.get("throat.stagnant_film_diffusive_conductance")
    if site_pores.size and dry_conductance is None:
        raise KeyError("Eq. 16 nucleation requires the dry stagnant-film throat conductance")

    saturation_pressure = ensure_reduced_antoine_saturation_pressure(case_bundle, temperature_k=temperature)
    saturation_log_xb_at_sites = _equilibrium_log_xb_at_pores(saturation_pressure, pressure, site_pores)
    if dry_conductance is None:
        eq16 = {
            "pore.eq16_r1_mol_per_s": np.zeros(pn.Np, dtype=float),
            "pore.eq16_r2_mol_per_s": np.zeros(pn.Np, dtype=float),
            "pore.eq16_paper_rate_change_mol_per_s": np.zeros(pn.Np, dtype=float),
            "pore.eq16_nucleation_rate_change_mol_per_s": np.zeros(pn.Np, dtype=float),
        }
    else:
        eq16 = _compute_eq16_nucleation_rates(
            pn,
            site_mask=site,
            dry_log_xb=x_b_log,
            dry_throat_conductance_mol_per_s=np.asarray(dry_conductance, dtype=float),
            saturation_log_xb_at_sites=saturation_log_xb_at_sites,
        )

    unconstrained_count = int(np.count_nonzero(~constrained))
    return {
        "enabled": True,
        "criterion": "RH_p > 1.0 (strict)",
        "pore.nucleation_candidate": candidate,
        "pore.nucleation_site": site,
        "wet_pore_mask_for_vapor": site.copy(),
        "physical_liquid_volume_or_occupancy_created": False,
        "pre_nucleation_relative_humidity": rh.copy(),
        "pre_nucleation_temperature_k": temperature.copy(),
        "pre_nucleation_pressure_pa": pressure.copy(),
        "pre_nucleation_h2o_mole_fraction": x_h2o.copy(),
        "pre_nucleation_log_stagnant_mole_fraction": x_b_log.copy(),
        "nucleation_site_equilibrium_log_stagnant_mole_fraction": saturation_log_xb_at_sites.copy(),
        "eq16_paper_sign_convention": "r_c,p = r2 - r1; negative corresponds to condensation for X_B = ln(x_B)",
        "eq16_project_sign_convention": "positive = liquid condensation; project rate = -(r2 - r1) = r1 - r2",
        **eq16,
        "total_pore_count": int(pn.Np),
        "pre_nucleation_rh_min": float(np.min(rh)),
        "pre_nucleation_rh_mean": float(np.mean(rh)),
        "pre_nucleation_rh_max": float(np.max(rh)),
        "fraction_all_pores_supersaturated": float(np.count_nonzero(candidate) / max(pn.Np, 1)),
        "fraction_unconstrained_pores_supersaturated": float(np.count_nonzero(site) / max(unconstrained_count, 1)),
        "supersaturated_unconstrained_eligible_pore_count": int(np.count_nonzero(site)),
        "supersaturated_channel_boundary_pore_count": int(np.count_nonzero(candidate[channel])),
        "supersaturated_bottom_source_boundary_pore_count": int(np.count_nonzero(candidate[bottom])),
        "nucleation_site_pores": site_pores,
    }


def finalize_reduced_nucleation(
    nucleation: dict[str, Any], vapor_bundle: dict[str, Any], relative_humidity_bundle: dict[str, Any]
) -> dict[str, Any]:
    """Attach post-constraint RH and keep Eq. 16 distinct from Eq. 17 rates."""
    sites = np.asarray(nucleation["pore.nucleation_site"], dtype=bool)
    before = np.asarray(nucleation["pre_nucleation_relative_humidity"], dtype=float)
    after = np.asarray(relative_humidity_bundle["pore_relative_humidity"], dtype=float)
    eq17_rate = np.asarray(vapor_bundle["pore.liquid_phase_change_rate_mol_per_s"], dtype=float)
    return {
        **nucleation,
        "post_nucleation_relative_humidity": after.copy(),
        "post_nucleation_relative_humidity_at_sites": after[sites].copy(),
        "pre_nucleation_relative_humidity_at_sites": before[sites].copy(),
        # Eq. 16 was already computed from the dry field in detect_reduced_nucleation.
        # The post-re-solve Eq. 17 rate is deliberately stored separately.
        "pore.nucleation_site_eq17_rate_mol_per_s": eq17_rate.copy(),
    }
