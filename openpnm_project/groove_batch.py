from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .config import load_groove_config
from .groove_bridge import run_groove_analysis


def build_groove_runtime_config(
    config_path: str | Path,
    groove_overrides: dict[str, Any] | None = None,
    network_overrides: dict[str, Any] | None = None,
    post_breakthrough_overrides: dict[str, Any] | None = None,
    *,
    animation_enabled: bool,
    z_display_min_um: float,
    runtime_config_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path]:
    cfg = load_groove_config(config_path)
    runtime_cfg = copy.deepcopy(cfg)
    runtime_cfg.setdefault("groove", {}).update(groove_overrides or {})

    network_runtime_overrides = dict(network_overrides or {})
    z_min = network_runtime_overrides.get("z_min_m")
    z_max = network_runtime_overrides.get("z_max_m")
    if z_min is not None and z_max is not None:
        network_runtime_overrides["gdl_slice_thickness_m"] = float(z_max) - float(z_min)
    runtime_cfg.setdefault("network", {}).update(network_runtime_overrides)
    runtime_cfg.setdefault("post_breakthrough_drainage", {}).update(post_breakthrough_overrides or {})

    plot_groups = [
        group
        for group in runtime_cfg.setdefault("plotting", {}).get("plot_groups", ["final", "support", "gif"])
        if group != "gif"
    ]
    if animation_enabled:
        plot_groups.append("gif")
    runtime_cfg["plotting"]["plot_groups"] = plot_groups
    runtime_cfg["plotting"]["z_display_min_um"] = float(z_display_min_um)

    resolved_runtime_path = Path(runtime_config_path) if runtime_config_path is not None else Path(config_path).with_name(
        "_groove_notebook_runtime.json"
    )
    resolved_runtime_path.write_text(json.dumps(runtime_cfg, indent=2), encoding="utf-8")
    return runtime_cfg, resolved_runtime_path


def run_groove_design_batch(
    config_path: str | Path,
    *,
    base_groove_overrides: dict[str, Any] | None = None,
    base_network_overrides: dict[str, Any] | None = None,
    base_post_breakthrough_overrides: dict[str, Any] | None = None,
    design_specs: list[dict[str, Any]],
    animation_enabled: bool,
    z_display_min_um: float,
    runtime_config_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    if not design_specs:
        raise ValueError("design_specs must not be empty")

    config_path = Path(config_path).resolve()
    if runtime_config_dir is None:
        runtime_dir = config_path.parent / "_groove_batch_runtime"
    else:
        runtime_dir = Path(runtime_config_dir).resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for index, spec in enumerate(design_specs, start=1):
        pattern_mode = str(spec["pattern_mode"])
        mirror_flag = bool(spec["mirror_grooves_about_rib_centerline"])
        label = str(spec.get("label", f"{pattern_mode}_{'mirrored' if mirror_flag else 'non_mirrored'}"))

        groove_overrides = dict(base_groove_overrides or {})
        groove_overrides["pattern_mode"] = pattern_mode
        groove_overrides["mirror_grooves_about_rib_centerline"] = mirror_flag
        if "geometry_mode" in spec:
            groove_overrides["geometry_mode"] = spec["geometry_mode"]
        if "two_sided_outlets" in spec:
            groove_overrides["two_sided_outlets"] = bool(spec["two_sided_outlets"])
        if "target_groove_area_fraction" in spec:
            groove_overrides["target_groove_area_fraction"] = spec["target_groove_area_fraction"]
        if "groove_count" in spec:
            groove_overrides["groove_count"] = spec["groove_count"]

        slug = f"{index:02d}_{pattern_mode}_{'mirrored' if mirror_flag else 'non_mirrored'}"
        runtime_path = runtime_dir / f"{slug}.json"
        runtime_cfg, active_config_path = build_groove_runtime_config(
            config_path,
            groove_overrides=groove_overrides,
            network_overrides=base_network_overrides,
            post_breakthrough_overrides=base_post_breakthrough_overrides,
            animation_enabled=animation_enabled,
            z_display_min_um=z_display_min_um,
            runtime_config_path=runtime_path,
        )
        result = run_groove_analysis(active_config_path)
        bundle = result["bundle"]
        results.append(
            {
                "label": label,
                "pattern_mode": pattern_mode,
                "mirror_mode": "mirrored" if mirror_flag else "non_mirrored",
                "runtime_config_path": active_config_path,
                "output_dir": bundle.get("output_dir"),
                "csv_path": bundle.get("csv_path"),
                "angle_comparison_table_csv": bundle.get("angle_comparison_table_csv"),
                "density_csv_path": bundle.get("density_csv_path"),
                "density_json_path": bundle.get("density_json_path"),
                "density_comparison_table_csv": bundle.get("density_comparison_table_csv"),
                "gif_path": bundle.get("gif_path"),
                "bundle": bundle,
                "config": runtime_cfg,
            }
        )
    return results
