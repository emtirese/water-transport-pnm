"""G1-only geometry verification and exports; never calls a physical solver."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..geometry.bpp_microgrooves import (
    ROOT, CONFIG, OUTPUT_RELATIVE, build_microgroove_geometry, add_bpp_microgrooves,
    build_paired_microgroove_geometry,
)
from ..geometry.gdl_groove_interface import structured_top_control_areas, map_gdl_groove_interfaces
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL


def verify_microgroove_geometry(bundle):
    """Independent geometry checks, including preservation of all original arrays."""
    pn, data = bundle["network"], bundle["microgrooves"]
    old = bundle["gdl_bundle"]["network"]
    ngdl, ntgdl = old.Np, old.Nt
    settings = data["settings"]
    geometry = bundle["meta"]["geometry"]
    resolved = bundle["meta"]["resolved_geometry"]
    segments, mouths = data["segments"], data["mouths"]
    mapping = data["mapping"]
    coords, conns = pn["pore.coords"], pn["throat.conns"]
    expected_volume = 2*settings["groove_width_m"]*settings["groove_depth_m"]*geometry["rib_width_m"]
    volume = float(pn["pore.geometric_groove_volume_m3"].sum())
    w,h,lg = settings["groove_width_m"],settings["groove_depth_m"],geometry["rib_width_m"]
    footprint = 2*w*lg
    lx = resolved["lx_m"]
    total_area = lx*resolved["ly_m"]
    flat_area = (lx-2*w)*lg
    roof = float(pn["pore.bpp_roof_area_m2"].sum())
    sidewalls = float(pn["pore.bpp_sidewalls_area_m2"].sum())
    floor = float(pn["pore.gdl_facing_area_m2"].sum())
    checks = {}
    def check(name, passed):
        checks[name] = "PASS" if bool(passed) else "FAIL"
    def area_close(a,b):
        return np.allclose(a,b,rtol=TOL.geometry_area_relative,atol=TOL.geometry_area_absolute_m2)
    check("all_original_GDL_arrays_unchanged", all(
        np.array_equal(pn[key][:len(old[key])],old[key],equal_nan=True) for key in old.keys()))
    check("source_GDL_network_not_extended", old.Np==data["original_gdl_pore_count"]
          and old.Nt==data["original_gdl_throat_count"])
    check("indices_valid", np.all((conns>=0)&(conns<pn.Np)))
    check("no_self_connections", np.all(conns[:,0]!=conns[:,1]))
    check("no_duplicate_connections", len(np.unique(np.sort(conns,axis=1),axis=0))==pn.Nt)
    check("two_grooves", len(data["grooves"])==2)
    check("axial_domain_closure", np.isclose(sum(data["axial_layout_m"]),lx,rtol=0,atol=TOL.coordinate_direction_m))
    check("added_void_volume", np.isclose(volume,expected_volume,rtol=TOL.geometry_area_relative,atol=TOL.liquid_volume_activity_m3))
    check("no_duplicate_throat_storage", np.all(pn["throat.volume"][ntgdl:]==0))
    check("new_pore_storage_exact", np.isclose(pn["pore.volume"][ngdl:].sum(),volume,rtol=TOL.geometry_area_relative,atol=TOL.liquid_volume_activity_m3))
    check("mouths_have_zero_storage", all(pn["pore.volume"][m["pore_id"]]==0 for m in mouths))
    check("grooves_above_unchanged_GDL", np.all(coords[pn["pore.microgroove"],2]>geometry["gdl_thickness_m"])
          and np.max(coords[:ngdl,2])<geometry["gdl_thickness_m"])
    expected_cells = data["grooves"][0]["segment_count"]
    graph_counts = []
    for g in data["grooves"]:
        nodes = [s["pore_id"] for s in segments if s["groove_id"]==g["groove_id"]]
        nodes += [m["pore_id"] for m in mouths if m["groove_id"]==g["groove_id"]]
        lookup = {node:i for i,node in enumerate(nodes)}
        edges = [c for c in data["connections"] if c["groove_id"]==g["groove_id"] and c["kind"]!="gdl_groove_interface"]
        ij = np.array([[lookup[c["pore_i"]],lookup[c["pore_j"]]] for c in edges])
        graph = coo_matrix((np.ones(len(ij)),(ij[:,0],ij[:,1])),shape=(len(nodes),len(nodes))).tocsr()
        graph_counts.append(int(connected_components(graph,directed=False,return_labels=False)))
        group = [s for s in segments if s["groove_id"]==g["groove_id"]]
        check(f"groove_{g['groove_id']}_segment_count",len(group)==expected_cells)
        check(f"groove_{g['groove_id']}_orientation_y",np.allclose(coords[[s["pore_id"] for s in group],0],g["x_center_m"],rtol=0,atol=TOL.coordinate_direction_m))
        group_mouths = [m for m in mouths if m["groove_id"]==g["groove_id"]]
        check(f"groove_{g['groove_id']}_both_channel_mouths",{m["channel_region"] for m in group_mouths}=={"channel_left","channel_right"})
        check(f"groove_{g['groove_id']}_exact_mouth_positions",np.allclose(
            [m["coords_m"][1] for m in group_mouths],
            [geometry["channel_left_width_m"],geometry["channel_left_width_m"]+lg],rtol=0,atol=TOL.coordinate_direction_m))
    check("two_connected_axial_chains",graph_counts==[1,1])
    check("area_partition_per_top_control_volume",area_close(mapping["area_channel_m2"]+mapping["area_flat_rib_m2"]+mapping["area_groove_m2"],mapping["area_total_m2"]))
    check("total_GDL_top_area",area_close(mapping["area_total_m2"].sum(),total_area))
    check("exact_groove_footprint",area_close(mapping["area_groove_m2"].sum(),footprint))
    check("exact_flat_rib_contact",area_close(mapping["area_flat_rib_m2"].sum(),flat_area))
    check("interface_area_no_duplication",area_close(sum(r["overlap_area_m2"] for r in mapping["connections"]),footprint))
    check("each_segment_interface_area",all(area_close(sum(r["overlap_area_m2"] for r in mapping["connections"] if r["groove_pore_id"]==s["pore_id"]),s["gdl_facing_area_m2"]) for s in segments))
    check("roof_sidewall_GDL_facing_area",area_close([roof,sidewalls,floor],[footprint,4*h*lg,footprint]))
    check("multiple_GDL_interface_connections",len(mapping["connections"])>len(segments))
    check("no_phases_or_solvers",not pn.project.phases and not pn.project.algorithms)
    warnings = []
    if settings.get("bpp_material_depth_m") is None:
        warnings.append("BPP available machining thickness is unspecified; roof feasibility is not certified. rib_height_m is not assumed to be total BPP material thickness.")
    if h>geometry["rib_height_m"]:
        warnings.append("Groove depth exceeds nominal rib_height_m: verify available BPP material/roof thickness before using this geometry physically.")
    return {"stage":"G1 geometry only","status":"PASS" if all(v=="PASS" for v in checks.values()) else "FAIL",
        "checks":checks,"warnings":warnings,
        "GDL_pores":ngdl,"GDL_throats":ntgdl,"groove_pores":len(segments),"channel_mouth_connectors":len(mouths),
        "total_pores":pn.Np,"total_throats":pn.Nt,
        "groove_axial_throats":int(pn["throat.groove_axial"].sum()),
        "groove_mouth_throats":int(pn["throat.groove_channel_mouth"].sum()),
        "GDL_groove_interface_throats":len(mapping["connections"]),
        "domain_m":[resolved[k] for k in ("lx_m","ly_m","lz_m")],
        "axial_layout_m":data["axial_layout_m"],"groove_volume_m3":volume,"groove_volume_nl":volume*1e12,
        "volume_per_groove_nl":[sum(s["volume_m3"] for s in segments if s["groove_id"]==g["groove_id"])*1e12 for g in data["grooves"]],
        "area_channel_m2":float(mapping["area_channel_m2"].sum()),"area_flat_rib_m2":float(mapping["area_flat_rib_m2"].sum()),
        "area_groove_m2":footprint,"area_GDL_top_m2":total_area,"area_roof_m2":roof,"area_sidewalls_m2":sidewalls,
        "area_GDL_facing_m2":floor,"thermal_BCs_applied":False,"transport_conductances_added":False,
        "interpretation":"Groove nodes are rectangular geometric control volumes, not water droplets or occupied liquid pores; overlaps are projected coupling areas, not open-pore areas.",
        "limitations":["Only two symmetric 90-degree grooves and structured top rectangular CVs supported.",
            "XRM requires externally supplied surface/control-area geometry; no imported-XRM loader added.",
            "Extended snapshot has undefined new gas diameters/size factors; do not regenerate spherical geometry or pass to Cartesian production solvers.",
            "G2 must define cavity transport and geometric GDL-opening/interface coupling without assuming the full control area is open void.",
            "G1 adds no vapor/thermal/capillary/liquid model or boundary condition."]}


def geometry_variation_checks(bundle):
    """Widths/depths and segment refinement, reusing the same existing GDL."""
    base = bundle["microgrooves"]["settings"]
    rows = []
    for w,h in ((40e-6,80e-6),(60e-6,120e-6),(80e-6,160e-6)):
        changed = add_bpp_microgrooves(bundle["gdl_bundle"],{**base,"groove_width_m":w,"groove_depth_m":h})
        report = verify_microgroove_geometry(changed)
        rows.append({"variation":"groove_size","width_um":w*1e6,"depth_um":h*1e6,
                     "axial_layout_um":[v*1e6 for v in report["axial_layout_m"]],
                     "volume_nl":report["groove_volume_nl"],"flat_rib_area_um2":report["area_flat_rib_m2"]*1e12,
                     "status":report["status"],"warnings":report["warnings"]})
    for n in (15,30,60):
        changed = add_bpp_microgrooves(bundle["gdl_bundle"],{**base,"target_segment_length_m":bundle["meta"]["geometry"]["rib_width_m"]/n})
        report = verify_microgroove_geometry(changed)
        rows.append({"variation":"segment_refinement","segments_per_groove":n,
                     "actual_segments_per_groove":changed["microgrooves"]["grooves"][0]["segment_count"],
                     "volume_nl":report["groove_volume_nl"],"footprint_m2":report["area_groove_m2"],
                     "mouth_coordinates_m":[m["coords_m"] for m in changed["microgrooves"]["mouths"]],"status":report["status"]})
    return rows


def export_geometry(bundle, *, project_root=ROOT, variation_checks=True):
    """Write G1 exports only to the dedicated root-relative micro_groove folder."""
    output = Path(project_root).resolve()/OUTPUT_RELATIVE
    output.mkdir(parents=True,exist_ok=True)
    report = verify_microgroove_geometry(bundle)
    if variation_checks:
        report["variations"] = geometry_variation_checks(bundle)
        if any(r["status"]!="PASS" for r in report["variations"]):
            report["status"] = "FAIL"
    report["settings"] = bundle["microgrooves"]["settings"]
    def write_csv(name,rows):
        with (output/name).open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    data=bundle["microgrooves"]
    rows=[]
    for s in data["segments"]:
        rows.append({"groove_id":s["groove_id"],"pore_id":s["pore_id"],"segment_index":s["segment_index"],
            **dict(zip(("x_m","y_m","z_m"),s["coords_m"])),
            **{k:s[k] for k in ("segment_length_m","volume_m3","roof_area_m2","sidewalls_area_m2","gdl_facing_area_m2")}})
    write_csv("groove_pores.csv",rows)
    rows=[]
    for c in data["connections"]:
        rows.append({"throat_id":c["throat_id"],"pore_i":c["pore_i"],"pore_j":c["pore_j"],"groove_id":c["groove_id"],
            "kind":c["kind"],"mouth_id":c.get("mouth_id",""),
            "overlap_area_m2":c.get("overlap_area_m2",0.),"mouth_opening_area_m2":c.get("opening_area_m2",0.),"storage_volume_m3":0.})
    write_csv("groove_connections.csv",rows)
    rows=[]
    for r in data["mapping"]["connections"]:
        rows.append({k:r[k] for k in ("throat_id","gdl_pore_id","groove_pore_id","groove_id","segment_index","overlap_area_m2")} |
                    dict(zip(("xmin_m","xmax_m","ymin_m","ymax_m"),r["overlap_bounds_xy_m"])))
    write_csv("gdl_groove_interface.csv",rows)
    # Extra explicit exports make zero-volume mouth and surface partitions auditable.
    write_csv("channel_mouths.csv",[{k:m[k] for k in ("groove_id","pore_id","mouth_id","channel_region","opening_area_m2","storage_volume_m3")} |
                                   dict(zip(("x_m","y_m","z_m"),m["coords_m"])) for m in data["mouths"]])
    mapping=data["mapping"]
    write_csv("gdl_top_control_areas.csv",[{"pore_id":int(pid),**{name:float(mapping[name][i]) for name in
        ("area_total_m2","area_channel_m2","area_flat_rib_m2","area_groove_m2")}} for i,pid in enumerate(mapping["surface_pore_ids"])])
    report["channel_mouths"] = data["mouths"]
    (output/"geometry_verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return {"output_dir":output,"report":report}


def verify_flat_rib_geometry(bundle):
    """Flat-reference checks without requiring any groove topology to exist."""
    pn,meta=bundle["network"],bundle["meta"]
    resolved,geometry=meta["resolved_geometry"],meta["geometry"]
    ids,boxes=structured_top_control_areas(bundle)
    start=geometry["channel_left_width_m"]
    mapping=map_gdl_groove_interfaces(ids,boxes,[],rib_start_m=start,rib_end_m=start+geometry["rib_width_m"])
    conns=pn["throat.conns"]
    provenance=bundle["main_config_provenance"]
    unmodified=provenance["sha256_before"]==provenance["sha256_after"]==hashlib.sha256(Path(provenance["path"]).read_bytes()).hexdigest()
    checks={
        "grooves_disabled":not bundle["microgrooves"]["enabled"],
        "local_axial_domain":np.isclose(resolved["lx_m"],bundle["g1_settings"]["domain_x_m"],rtol=0,atol=TOL.coordinate_direction_m),
        "original_pore_count":pn.Np==resolved["nx"]*resolved["ny"]*resolved["nz"],
        "no_groove_or_mouth_topology":not any(k in pn for k in ("pore.microgroove","pore.channel_mouth","throat.groove_axial","throat.gdl_groove_interface")),
        "indices_valid":np.all((conns>=0)&(conns<pn.Np)),
        "no_duplicate_connections":len(np.unique(np.sort(conns,axis=1),axis=0))==pn.Nt,
        "surface_partition":np.allclose(mapping["area_channel_m2"]+mapping["area_flat_rib_m2"],mapping["area_total_m2"],rtol=TOL.geometry_area_relative,atol=TOL.geometry_area_absolute_m2),
        "entire_rib_remains_flat_contact":np.isclose(mapping["area_flat_rib_m2"].sum(),resolved["lx_m"]*geometry["rib_width_m"],rtol=TOL.geometry_area_relative,atol=TOL.geometry_area_absolute_m2),
        "zero_groove_area":np.all(mapping["area_groove_m2"]==0),
        "no_phases_or_solvers":not pn.project.phases and not pn.project.algorithms,
        "main_configuration_unchanged":unmodified,
    }
    return {"stage":"G1.1 flat-rib geometry only","status":"PASS" if all(checks.values()) else "FAIL",
        "checks":{k:"PASS" if v else "FAIL" for k,v in checks.items()},
        "domain_m":[resolved[k] for k in ("lx_m","ly_m","lz_m")],
        "resolution":[resolved[k] for k in ("nx","ny","nz")],
        "GDL_pores":pn.Np,"GDL_throats":pn.Nt,"total_pores":pn.Np,"total_throats":pn.Nt,
        "groove_pores":0,"channel_mouth_connectors":0,"groove_volume_m3":0.,"groove_volume_nl":0.,
        **{"area_"+name+"_m2":float(mapping["area_"+name+"_m2"].sum()) for name in ("channel","flat_rib","groove")},
        "area_GDL_top_m2":float(mapping["area_total_m2"].sum()),
        "local_domain_overrides":bundle["local_domain_overrides"],"main_config_provenance":provenance,
        "thermal_BCs_applied":False,"transport_conductances_added":False}


def verify_paired_geometry(pair):
    """Exact all-property/index identity and physically identical domain checks."""
    flat,grooved=pair["flat"],pair["grooved"]
    a,b=flat["network"],grooved["network"]
    flat_report=verify_flat_rib_geometry(flat)
    groove_report=verify_microgroove_geometry(grooved)
    equality={key:bool(np.array_equal(a[key],b[key][:len(a[key])],equal_nan=True)) for key in a.keys()}
    checks={"same_original_GDL_arrays":all(equality.values()),"flat_preserved":pair["flat_preserved"],
        "single_GDL_generation":pair["single_GDL_generation"],
        "common_source_network":grooved["gdl_bundle"]["network"] is a,"separate_extended_network":b is not a,
        "same_domain":flat_report["domain_m"]==groove_report["domain_m"],
        "same_channel_area":np.isclose(flat_report["area_channel_m2"],groove_report["area_channel_m2"],rtol=TOL.geometry_area_relative,atol=TOL.geometry_area_absolute_m2),
        "same_projected_rib_footprint":np.isclose(flat_report["area_flat_rib_m2"],groove_report["area_flat_rib_m2"]+groove_report["area_groove_m2"],rtol=TOL.geometry_area_relative,atol=TOL.geometry_area_absolute_m2),
        "flat_verification":flat_report["status"]=="PASS","groove_verification":groove_report["status"]=="PASS",
        "main_configuration_unchanged":flat_report["checks"]["main_configuration_unchanged"]=="PASS"}
    return {"stage":"G1.1 paired geometry only","status":"PASS" if all(checks.values()) else "FAIL",
        "checks":{k:"PASS" if v else "FAIL" for k,v in checks.items()},"GDL_array_equality":equality,
        "local_domain_m":flat_report["domain_m"],"original_GDL_pores":a.Np,"original_GDL_throats":a.Nt,
        "flat":flat_report,"grooved":groove_report,"local_domain_overrides":flat["local_domain_overrides"],
        "main_configuration_unmodified":checks["main_configuration_unchanged"],
        "main_config_provenance":flat["main_config_provenance"],
        "feature_flags":{"flat":False,"grooved":True},"solvers_called":False}


def run_geometry_workflow(config_path=CONFIG, *, enabled=None, mode=None, requested_calculation="geometry"):
    """Dedicated flat/grooved/paired execution; never changes global defaults.

    Existing ``enabled`` callers remain supported (False -> local flat case).
    Explicit ``mode`` is used by the notebook, with paired as its local default.
    """
    if mode is not None and enabled is not None:
        raise ValueError("Choose mode or enabled, not both")
    if mode is not None and mode not in {"flat","grooved","paired"}:
        raise ValueError("G1 mode must be flat, grooved or paired")
    if requested_calculation not in {"geometry","vapor","thermal","coupled"}:
        raise ValueError("requested_calculation must be geometry, vapor, thermal or coupled")
    pair=build_paired_microgroove_geometry(config_path) if mode=="paired" else None
    bundle=pair["grooved"] if pair else build_microgroove_geometry(config_path,
        enabled=(mode=="grooved") if mode is not None else enabled)
    mode=mode or ("grooved" if bundle["g1_settings"]["enabled"] else "flat")
    if requested_calculation!="geometry":
        from .bpp_microgroove_readiness import require_transport_ready
        require_transport_ready(bundle,requested_calculation)
    from ..plotting.bpp_microgroove_geometry import (
        plot_microgroove_geometry, plot_flat_rib_geometry, plot_paired_microgroove_geometry,
    )
    output=ROOT/OUTPUT_RELATIVE
    output.mkdir(parents=True,exist_ok=True)
    paths=[]
    flat=pair["flat"] if pair else (bundle if mode=="flat" else None)
    flat_report=None
    if flat is not None:
        flat_report=verify_flat_rib_geometry(flat)
        (output/"flat_rib_geometry_verification.json").write_text(json.dumps(flat_report,indent=2),encoding="utf-8")
        paths.extend(plot_flat_rib_geometry(flat,output))
    report=flat_report
    if mode in {"grooved","paired"}:
        report=export_geometry(bundle)["report"]
        paths.extend(plot_microgroove_geometry(bundle,output))
    paired_report=None
    if pair:
        paired_report=verify_paired_geometry(pair)
        (output/"paired_geometry_verification.json").write_text(json.dumps(paired_report,indent=2),encoding="utf-8")
        paths.append(str(plot_paired_microgroove_geometry(pair,output)))
    return {"mode":mode,"bundle":bundle,"enabled":mode!="flat","output_dir":output,"report":report,
            "flat_report":flat_report,"paired_report":paired_report,"pair":pair,"figure_paths":paths}
