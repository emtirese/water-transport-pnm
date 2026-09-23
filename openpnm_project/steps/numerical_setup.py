from __future__ import annotations

from typing import Any

from ..geometry import resolve_structured_geometry


def numerical_setup(config: dict[str, Any], geometry: dict[str, float]) -> dict[str, Any]:
    network = config["network"]
    resolved = resolve_structured_geometry(config, geometry)

    return {
        **resolved,
        "connectivity": int(network["connectivity"]),
        "y_total_m": resolved["ly_m"],
        "resolved_geometry": dict(resolved),
        "description": f"Numerical setup created from {geometry.get('layout', 'single_channel_rib')} GDL geometry.",
    }
