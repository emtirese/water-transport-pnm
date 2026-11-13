"""Opt-in G1 BPP cavity topology. No phases, conductances, BCs or solvers.

An isolated geometry snapshot is extended with OpenPNM topotools.extend. It
must not be passed directly to the current Cartesian production solvers.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import openpnm as op

from ..config import load_main_config
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL
from ..steps.network_creation import create_network
from ..steps.numerical_setup import numerical_setup
from . import build_geometry
from .gdl_groove_interface import (
    structured_top_control_areas, map_gdl_groove_interfaces, groove_channel_mouths,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/"configs"/"bpp_microgroove_config.json"
OUTPUT_RELATIVE = Path("outputs/structured_main/manual_reference_case/micro_groove")


def groove_layout(settings, geometry):
    """Two symmetric transverse rectangular cavities, discretized along y."""
    if settings["representation"] != "effective_axial_segments":
        raise ValueError("G1 supports only effective_axial_segments")
    if settings["angle_deg"] != 90:
        raise ValueError("G1 supports transverse 90-degree grooves only")
    if settings["groove_count"] != 2:
        raise ValueError("G1 currently supports exactly two symmetric grooves")
    if settings["connect_both_channels"] is not True:
        raise ValueError("G1 requires both channel mouth connections")
    if geometry["layout"] != "channel_rib_channel":
        raise ValueError("G1 requires channel-rib-channel geometry")
    names = ("domain_x_m", "groove_width_m", "groove_depth_m",
             "central_flat_rib_gap_m", "target_segment_length_m")
    lx, w, h, gap, target = (float(settings[n]) for n in names)
    if not np.all(np.isfinite([lx,w,h,gap,target])) or min(lx,w,h,gap,target) <= 0:
        raise ValueError("Groove dimensions and central flat-rib gap must be positive and finite")
    a = (lx-2*w-gap)/2
    if a < -TOL.coordinate_direction_m:
        raise ValueError("Grooves overlap or extend beyond the axial domain")
    material_depth = settings.get("bpp_material_depth_m")
    if material_depth is not None:
        if not np.isfinite(material_depth) or material_depth <= 0 or h > material_depth:
            raise ValueError("Groove depth exceeds the specified BPP material-depth constraint")
    length = float(geometry["rib_width_m"])
    # Protect exact integer ratios against a one-ulp ceil artefact.
    count = int(np.ceil(np.nextafter(length/target, -np.inf)))
    edges = np.linspace(geometry["channel_left_width_m"],
                        geometry["channel_left_width_m"]+length, count+1)
    grooves, segments = [], []
    for gid, start in enumerate((a, a+w+gap)):
        g = {"groove_id": gid, "x_start_m": start, "x_end_m": start+w,
             "x_center_m": start+w/2, "width_m": w, "depth_m": h,
             "length_m": length, "z_bottom_m": geometry["gdl_thickness_m"],
             "z_center_m": geometry["gdl_thickness_m"]+h/2,
             "z_roof_m": geometry["gdl_thickness_m"]+h,
             "segment_count": count}
        grooves.append(g)
        for j, (y0,y1) in enumerate(zip(edges[:-1],edges[1:])):
            dy = y1-y0
            segments.append({"groove_id": gid, "segment_index": j,
                "coords_m": [g["x_center_m"],(y0+y1)/2,g["z_center_m"]],
                "footprint_xy_m": [start,start+w,float(y0),float(y1)],
                "segment_length_m": float(dy), "volume_m3": float(w*h*dy),
                "roof_area_m2": float(w*dy), "sidewalls_area_m2": float(2*h*dy),
                "gdl_facing_area_m2": float(w*dy)})
    return {"grooves": grooves, "segments": segments, "end_flat_rib_m": a,
            "axial_layout_m": [a,w,gap,w,a]}


def add_bpp_microgrooves(gdl_bundle, settings):
    """Disabled: identity. Enabled: add geometry to a *copy*, retaining all GDL arrays."""
    if not isinstance(settings.get("enabled"), bool):
        raise ValueError("bpp_microgrooves.enabled must be a boolean")
    if not settings["enabled"]:
        return gdl_bundle
    old = gdl_bundle["network"]
    if old.project.phases:
        raise ValueError("G1 expects a geometry-only network before phases/physics are created")
    meta = gdl_bundle["meta"]
    if not np.isclose(meta["resolved_geometry"]["lx_m"],settings["domain_x_m"],
                      rtol=0,atol=TOL.coordinate_direction_m):
        raise ValueError("GDL axial domain must match the optional groove domain")
    layout = groove_layout(settings,meta["geometry"])
    np0, nt0 = old.Np, old.Nt
    for i,s in enumerate(layout["segments"]):
        s["pore_id"] = np0+i
    ids, boxes = structured_top_control_areas(gdl_bundle)
    y0 = meta["geometry"]["channel_left_width_m"]
    mapping = map_gdl_groove_interfaces(ids,boxes,layout["segments"],rib_start_m=y0,
                                      rib_end_m=y0+meta["geometry"]["rib_width_m"])
    mouths = groove_channel_mouths(layout["grooves"],meta["geometry"])
    ng = len(layout["segments"])
    for i,m in enumerate(mouths):
        m["pore_id"] = np0+ng+i
    # Snapshot only: do not carry sphere/cylinder regeneration models into
    # rectangular cavity nodes. All existing computed GDL arrays are copied.
    pn = op.network.Network(coords=old["pore.coords"].copy(),conns=old["throat.conns"].copy())
    for key in old.keys():
        pn[key] = old[key].copy()
    newcoords = [s["coords_m"] for s in layout["segments"]]+[m["coords_m"] for m in mouths]
    op.topotools.extend(pn,coords=newcoords)
    connections = []
    for g in layout["grooves"]:
        chain = [s["pore_id"] for s in layout["segments"] if s["groove_id"]==g["groove_id"]]
        for i,j in zip(chain[:-1],chain[1:]):
            connections.append({"pore_i": i,"pore_j": j,"kind": "groove_axial", "groove_id": g["groove_id"]})
        for m in (m for m in mouths if m["groove_id"]==g["groove_id"]):
            endpoint = chain[0] if m["channel_region"]=="channel_left" else chain[-1]
            connections.append({"pore_i": endpoint,"pore_j": m["pore_id"],"kind": "groove_channel_mouth",
                                "groove_id":g["groove_id"],"mouth_id":m["mouth_id"],
                                "opening_area_m2":m["opening_area_m2"]})
    for r in mapping["connections"]:
        connections.append({"pore_i":r["gdl_pore_id"],"pore_j":r["groove_pore_id"],
                            "kind":"gdl_groove_interface","groove_id":r["groove_id"],
                            "overlap_area_m2":r["overlap_area_m2"]})
        r["throat_id"] = nt0+len(connections)-1
    op.topotools.extend(pn,conns=[[c["pore_i"],c["pore_j"]] for c in connections])
    for i,c in enumerate(connections):
        c["throat_id"] = nt0+i
    pn["pore.gdl"] = np.arange(pn.Np)<np0
    pn["throat.gdl"] = np.arange(pn.Nt)<nt0
    pn["pore.microgroove"] = False
    pn["pore.microgroove"][np0:np0+ng] = True
    pn["pore.channel_mouth"] = False
    pn["pore.channel_mouth"][np0+ng:] = True
    for side in ("left","right"):
        pn["pore.groove_mouth_"+side] = False
        pn["pore.groove_mouth_"+side][[m["pore_id"] for m in mouths if m["channel_region"]=="channel_"+side]] = True
    for kind in ("groove_axial","groove_channel_mouth","gdl_groove_interface"):
        pn["throat."+kind] = False
        pn["throat."+kind][[c["throat_id"] for c in connections if c["kind"]==kind]] = True
    # Geometry-only storage is independent of pre-existing spherical pore volumes.
    # Set new pore.volume/throat.volume explicitly; new diameters/size factors
    # stay NaN (not defined, not sphere/cylinder estimates).
    pn["pore.volume"][np0:] = 0.
    pn["throat.volume"][nt0:] = 0.
    for prop,key in (("geometric_groove_volume_m3","volume_m3"),
                     ("groove_segment_length_m","segment_length_m"),
                     ("bpp_roof_area_m2","roof_area_m2"),
                     ("bpp_sidewalls_area_m2","sidewalls_area_m2"),
                     ("gdl_facing_area_m2","gdl_facing_area_m2")):
        pn["pore."+prop] = 0.
        pn["pore."+prop][np0:np0+ng] = [s[key] for s in layout["segments"]]
    pn["pore.volume"][np0:np0+ng] = pn["pore.geometric_groove_volume_m3"][np0:np0+ng]
    pn["pore.bpp_roof_surface"] = pn["pore.microgroove"].copy()
    pn["pore.bpp_sidewall_surfaces"] = pn["pore.microgroove"].copy()
    pn["pore.groove_id"] = np.full(pn.Np,-1,dtype=int)
    for s in layout["segments"]+mouths:
        pn["pore.groove_id"][s["pore_id"]] = s["groove_id"]
    pn["throat.gdl_groove_overlap_area_m2"] = 0.
    for r in mapping["connections"]:
        pn["throat.gdl_groove_overlap_area_m2"][r["throat_id"]] = r["overlap_area_m2"]
    for name in ("total","channel","flat_rib","groove"):
        pn["pore.top_control_area_"+name+"_m2"] = 0.
        pn["pore.top_control_area_"+name+"_m2"][ids] = mapping["area_"+name+"_m2"]
    return {"network":pn,"meta":deepcopy(meta),"gdl_bundle":gdl_bundle,
            "microgrooves":{"enabled":True,**layout,"settings":deepcopy(settings),"mapping":mapping,
                            "mouths":mouths,"connections":connections,
                            "original_gdl_pore_count":np0,"original_gdl_throat_count":nt0}}


def build_microgroove_geometry(config_path=CONFIG, *, enabled=None, overrides=None):
    """Dedicated opt-in builder using unchanged main GDL generation interfaces.

    Always select the standalone local domain, regardless of groove enablement.
    The topology extension alone is optional. No main config is written.
    """
    path = Path(config_path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    settings = deepcopy(config["bpp_microgrooves"])
    if overrides:
        settings.update(overrides)
    if enabled is not None:
        settings["enabled"] = enabled
    main_path = (path.parent/config["gdl_config"]).resolve()
    digest = hashlib.sha256(main_path.read_bytes()).hexdigest()
    main = load_main_config(main_path)
    original = {"channel_length_m":main["geometry"]["channel_length_m"],"nx":main["network"]["nx"]}
    dx = original["channel_length_m"]/original["nx"]
    domain = float(settings["domain_x_m"])
    ratio = domain/dx
    if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio,round(ratio),rtol=0,atol=TOL.geometry_area_relative):
        raise ValueError("Optional axial domain must contain a whole number of existing GDL cells")
    main["geometry"]["channel_length_m"] = domain
    main["network"]["nx"] = int(round(ratio))
    geometry = build_geometry(main)
    setup = numerical_setup(main,geometry)
    gdl = create_network(main,geometry,setup)
    result = add_bpp_microgrooves(gdl,settings)
    if not settings["enabled"]:
        result = {**result,"microgrooves":{"enabled":False,"settings":deepcopy(settings)}}
    return {**result,"g1_config":config,"gdl_config":main,"g1_settings":settings,
            "local_domain_overrides":{"geometry":{"channel_length_m":domain},"network":{"nx":int(round(ratio))}},
            "main_config_provenance":{"path":str(main_path),"sha256_before":digest,
                "sha256_after":hashlib.sha256(main_path.read_bytes()).hexdigest(),"original_domain":original}}


def build_paired_microgroove_geometry(config_path=CONFIG, *, overrides=None):
    """Generate the GDL exactly once; optional extension never mutates the flat case."""
    flat = build_microgroove_geometry(config_path,enabled=False,overrides=overrides)
    before = {key:flat["network"][key].copy() for key in flat["network"].keys()}
    settings = {**deepcopy(flat["g1_settings"]),"enabled":True}
    extended = add_bpp_microgrooves(flat,settings)
    grooved = {**flat,**extended,"g1_settings":settings}
    equality = {key:bool(np.array_equal(grooved["network"][key][:len(array)],array,equal_nan=True))
                for key,array in before.items()}
    preserved = all(np.array_equal(flat["network"][key],array,equal_nan=True) for key,array in before.items())
    if not preserved or not all(equality.values()):
        raise RuntimeError("Paired geometry changed the original GDL realization")
    return {"flat":flat,"grooved":grooved,"gdl_array_equality":equality,
            "flat_preserved":bool(preserved),"single_GDL_generation":True}
