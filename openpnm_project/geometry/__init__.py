from __future__ import annotations

from pathlib import Path
from typing import Any

from .artificial_geometry import build_artificial_geometry
from .network_geometry import directional_effective_conductivity, resolve_structured_geometry, xrm_connection_geometry
from .tiff_geometry import build_tiff_geometry


def build_geometry(config: dict[str, Any], *, project_root: Path | None = None) -> dict[str, Any]:
    mode = str(config.get("geometry_source", {}).get("mode", "artificial")).strip().lower()
    if mode in {"artificial", "paper_informed_channel_rib_channel"}:
        return build_artificial_geometry(config)
    if mode == "tiff":
        return build_tiff_geometry(config, project_root=project_root)
    raise ValueError(f"Unsupported geometry_source.mode: {mode!r}")


__all__ = ["build_geometry", "resolve_structured_geometry", "xrm_connection_geometry", "directional_effective_conductivity"]
