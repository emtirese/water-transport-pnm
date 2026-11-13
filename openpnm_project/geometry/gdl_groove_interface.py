"""G1 projected control-area overlaps, not physical pore openings or BCs.

The intersection kernel accepts explicit axis-aligned surface rectangles. A
future XRM adapter must supply physical surface polygons/control areas; pore
diameter alone is not sufficient. No entry diameter or transport is inferred.
"""
from __future__ import annotations

import numpy as np

from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL


def structured_top_control_areas(bundle):
    """Return existing top pore IDs and [xmin,xmax,ymin,ymax] CV faces."""
    pn, meta = bundle["network"], bundle["meta"]
    resolved = meta["resolved_geometry"]
    if resolved["geometry_mode"] != "structured_cubic":
        raise ValueError("Supply explicit physical surface control areas for imported/XRM geometry")
    ids = np.asarray(meta["top_face"], dtype=int)
    xy = pn["pore.coords"][ids, :2]
    dx, dy = resolved["dx_m"], resolved["dy_m"]
    bounds = np.column_stack([xy[:, 0]-dx/2, xy[:, 0]+dx/2,
                              xy[:, 1]-dy/2, xy[:, 1]+dy/2])
    return ids, bounds


def rectangle_overlap(bounds, rectangle):
    """Intersection bounds and non-negative projected areas (m²)."""
    boxes = np.asarray(bounds, dtype=float)
    rect = np.asarray(rectangle, dtype=float)
    overlap = np.column_stack([np.maximum(boxes[:, 0], rect[0]),
                               np.minimum(boxes[:, 1], rect[1]),
                               np.maximum(boxes[:, 2], rect[2]),
                               np.minimum(boxes[:, 3], rect[3])])
    area = np.maximum(overlap[:, 1]-overlap[:, 0], 0)*np.maximum(overlap[:, 3]-overlap[:, 2], 0)
    return overlap, area


def map_gdl_groove_interfaces(surface_pore_ids, control_bounds_xy_m, segments, *, rib_start_m, rib_end_m):
    """Partition CV faces and map every positive segment-footprint overlap.

    Areas are potential geometric coupling areas, never fully open pore areas.
    Multiple segments may overlap one GDL CV; each intersection is stored once.
    """
    ids = np.asarray(surface_pore_ids, dtype=int)
    bounds = np.asarray(control_bounds_xy_m, dtype=float)
    if (bounds.shape != (len(ids), 4) or len(np.unique(ids)) != len(ids)
            or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 1] <= bounds[:, 0]) or np.any(bounds[:, 3] <= bounds[:, 2])):
        raise ValueError("Unique surface IDs and positive finite control rectangles are required")
    total = (bounds[:, 1]-bounds[:, 0])*(bounds[:, 3]-bounds[:, 2])
    # Infinite x bounds mean the physical rib strip, not an arbitrary pore mask.
    _, rib = rectangle_overlap(bounds, [-np.inf, np.inf, rib_start_m, rib_end_m])
    groove = np.zeros(len(ids))
    rows = []
    eps = TOL.coordinate_direction_m
    for segment in segments:
        rect = segment["footprint_xy_m"]
        overlap, area = rectangle_overlap(bounds, rect)
        for k in np.flatnonzero((overlap[:, 1]-overlap[:, 0] > eps)
                                & (overlap[:, 3]-overlap[:, 2] > eps)):
            rows.append({"gdl_pore_id": int(ids[k]), "groove_pore_id": segment["pore_id"],
                         "groove_id": segment["groove_id"], "segment_index": segment["segment_index"],
                         "overlap_area_m2": float(area[k]), "overlap_bounds_xy_m": overlap[k].tolist()})
            groove[k] += area[k]
    flat = rib-groove
    if np.any(flat < -TOL.geometry_area_absolute_m2):
        raise ValueError("Duplicate groove overlap or footprint outside the rib")
    flat = np.maximum(flat, 0.)
    return {"surface_pore_ids": ids, "control_bounds_xy_m": bounds,
            "area_total_m2": total, "area_channel_m2": total-rib,
            "area_flat_rib_m2": flat, "area_groove_m2": groove, "connections": rows}


def groove_channel_mouths(grooves, geometry):
    """Exact mouths at the two rib/channel planes; no channel BC or flow."""
    y0 = geometry["channel_left_width_m"]
    y1 = y0+geometry["rib_width_m"]
    rows = []
    for g in grooves:
        for side, y in (("left", y0), ("right", y1)):
            rows.append({"groove_id": g["groove_id"], "channel_region": "channel_"+side,
                         "mouth_id": f"groove_{g['groove_id']}_{side}",
                         "coords_m": [g["x_center_m"], y, g["z_center_m"]],
                         "opening_area_m2": g["width_m"]*g["depth_m"],
                         "storage_volume_m3": 0.})
    return rows
