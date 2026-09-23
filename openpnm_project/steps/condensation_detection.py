from __future__ import annotations

from typing import Any

import numpy as np

from ..numerical_tolerances import NUMERICAL_TOLERANCES


def detect_condensation(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    relative_humidity_bundle: dict[str, Any],
    *,
    evaluation_pores: np.ndarray | None = None,
) -> dict[str, Any]:
    saturation_model = config.get("water_generation_model", {})
    condensation_excess_for_full = float(saturation_model.get("condensation_excess_for_full", 0.35))
    rh = np.asarray(relative_humidity_bundle["pore_relative_humidity"], dtype=float)
    condensation_fraction = np.clip(
        (rh - 1.0) / max(condensation_excess_for_full, NUMERICAL_TOLERANCES.relative_humidity), 0.0, 1.0
    )

    if evaluation_pores is None or len(evaluation_pores) == 0:
        condensation_fraction_mean = float(np.mean(condensation_fraction))
    else:
        condensation_fraction_mean = float(np.mean(condensation_fraction[np.asarray(evaluation_pores, dtype=int)]))

    return {
        "pore_condensation_fraction": condensation_fraction,
        "condensation_fraction_mean": condensation_fraction_mean,
        "condensation_fraction_max": float(condensation_fraction.max()),
        "description": "Condensation detection from RH > 1 using the current first-order supersaturation criterion.",
    }
