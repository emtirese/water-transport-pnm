from __future__ import annotations

from typing import Any


def build_artificial_geometry(config: dict[str, Any]) -> dict[str, Any]:
    geometry = config["geometry"]
    result: dict[str, Any] = {
        "layout": str(geometry.get("layout", "single_channel_rib")),
        "gdl_thickness_m": float(geometry["gdl_thickness_m"]),
        "channel_width_m": float(geometry["channel_width_m"]),
        "rib_width_m": float(geometry["rib_width_m"]),
        "channel_length_m": float(geometry["channel_length_m"]),
        "channel_height_m": float(geometry["channel_height_m"]),
        "rib_height_m": float(geometry["rib_height_m"]),
    }
    if result["layout"] == "channel_rib_channel":
        result["channel_left_width_m"] = float(geometry["channel_left_width_m"])
        result["channel_right_width_m"] = float(geometry["channel_right_width_m"])
        expected_channel_width = result["channel_left_width_m"] + result["channel_right_width_m"]
        if abs(result["channel_width_m"] - expected_channel_width) > 1e-15:
            raise ValueError("channel_width_m must equal the sum of left and right channel widths")
    return result
