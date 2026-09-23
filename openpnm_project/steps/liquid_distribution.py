from __future__ import annotations

from typing import Any

from .invasion import run_invasion
from .operating_point_generation import run_operating_point_generation


def run_liquid_distribution(
    config: dict[str, Any],
    case_bundle: dict[str, Any],
    boundary_conditions: dict[str, Any],
    phase_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    water_mode = str(config["water_source"]["mode"]).strip().lower()
    if water_mode == "operating_point_generation":
        result = run_operating_point_generation(config, case_bundle)
        if phase_state is not None:
            result["phase_state"] = phase_state
        return result
    invasion_bundle = run_invasion(case_bundle)
    return {
        **invasion_bundle,
        "boundary_conditions": boundary_conditions,
        "phase_state": phase_state,
        "description": "Bottom-face invasion-percolation liquid distribution for the baseline benchmark workflow.",
    }
