from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

from .config import load_groove_config


def _resolve_project_root(config_path: Path) -> Path:
    candidates = [config_path.parent, *config_path.parents]
    for candidate in candidates:
        if (candidate / "openpnm_project").exists() and (candidate / "configs").exists():
            return candidate
    if config_path.parent.name == "configs":
        return config_path.parent.parent
    return config_path.parent


def _resolve_groove_benchmark_root(config: dict[str, Any], project_root: Path) -> Path:
    bundled_root = (project_root / "bpp_under_rib_groove_openpnm").resolve()
    if bundled_root.exists():
        return bundled_root

    raw_reference = config.get("reference_paths", {}).get("groove_benchmark_root")
    if raw_reference is None:
        raise FileNotFoundError(
            "Could not resolve groove benchmark root. Expected bundled folder "
            f"{bundled_root} or reference_paths.groove_benchmark_root in the groove config."
        )

    reference_root = Path(raw_reference)
    if not reference_root.is_absolute():
        reference_root = (project_root / reference_root).resolve()
    else:
        reference_root = reference_root.resolve()

    if not reference_root.exists():
        raise FileNotFoundError(
            f"Groove benchmark root does not exist: {reference_root}"
        )
    return reference_root



def run_groove_analysis(config_path: str | Path) -> dict[str, Any]:
    config_path = Path(config_path).resolve()
    config = load_groove_config(config_path)
    project_root = _resolve_project_root(config_path)
    reference_root = _resolve_groove_benchmark_root(config, project_root)
    src_path = reference_root / "src"
    if not src_path.exists():
        raise FileNotFoundError(f"Groove benchmark src folder does not exist: {src_path}")
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    groove_module = importlib.import_module("groove_openpnm_case")
    output_dir = Path(config["output"]["directory"])
    if not output_dir.is_absolute():
        output_dir = (project_root / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    bridge_config = {
        "description": config["project"]["description"],
        "network": config["network"],
        "fluid": config["fluid"],
        "background": config["background"],
        "groove": config["groove"],
        "groove_density_sweep": config.get("groove_density_sweep", {"enabled": False}),
        "angle_sweep": config.get("angle_sweep", {"enabled": False}),
        "plotting": config.get("plotting", {"plot_groups": ["final", "support", "gif"]}),
        "model": config["model"],
        "transport_constraints": config["transport_constraints"],
        "output": {"directory": str(output_dir), "dpi": int(config["output"].get("dpi", 140))},
    }
    # Each invocation retains its own configuration alongside the results.
    # A single shared file under configs could be overwritten by another run.
    runtime_dir = output_dir / "_runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    bridge_path = runtime_dir / f"groove_bridge_{uuid4().hex}.json"
    bridge_path.write_text(json.dumps(bridge_config, indent=2), encoding="utf-8")
    bundle = groove_module.run_benchmark(bridge_path)
    return {
        "config": config,
        "bridge_config": bridge_config,
        "bridge_path": bridge_path,
        "bundle": bundle,
        "reference_root": reference_root,
    }
