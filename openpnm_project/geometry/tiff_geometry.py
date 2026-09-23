from __future__ import annotations

from pathlib import Path
from typing import Any


def build_tiff_geometry(config: dict[str, Any], *, project_root: Path | None = None) -> dict[str, float]:
    raise NotImplementedError(
        "TIFF/XRM geometry import is reserved for a later project stage. "
        "Use geometry_source.mode = 'artificial' for the current baseline workflow."
    )
