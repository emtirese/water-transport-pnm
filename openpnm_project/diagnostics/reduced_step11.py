"""Verified bridge from the accepted archived 9a and 9de outputs to Eq. (18)."""
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import openpnm as op

from .reduced_capillary import load_saved_physical_case, load_capillary_pressure
from .reduced_step9de import load_architecture
from ..steps import reduced_cluster_mass_balance as mb
from ..steps.operating_point_boundary_conditions import derive_boundary_conditions_from_operating_point
from ..steps.vapor_diffusion import _generation_area_m2

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = Path("outputs/structured_main/manual_reference_case")
ARCHIVE_MANIFEST = ROOT / "tmp/step9de/reproducibility_manifest.json"
ARCHIVE_MANIFEST_SHA = "da1c043123863f8a18b049a8ec83feeb4a5ab61530f9c9a79a3e0e95cde044f0"
PREFIX = "reduced_cluster_mass_balance"
INPUTS = (
    "config_snapshot.json", "reduced_physical_liquid_diagnostic_fields.npz",
    "reduced_physical_liquid_state_summary.json", "reduced_physical_liquid_vapor_diagnostic.json",
    "reduced_liquid_cluster_state_summary.json", "reduced_step9de_state.json",
    "reduced_step9de_fields.npz", "reduced_event_volume_summary.json",
    "reduced_interface_ownership.json", "reduced_capillary_pressure_fields.npz",
    "reduced_capillary_pressure_summary.json", "reduced_self_filling_deficits.csv",
    "reduced_outward_event_deficits.csv", "reduced_pending_events.csv", "reduced_event_conflicts.csv",
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _accepted_files(folder):
    archive = ARCHIVE_MANIFEST.read_bytes()
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_MANIFEST_SHA:
        raise ValueError("Step 9de acceptance manifest differs from the reviewed archive")
    entries = json.loads(archive)["entries"]
    actual = {name: _sha(folder / name) for name in INPUTS}
    for ref, config in (
        (REFERENCE, "configs/reduced_aghighi_2017_development_config.json"),
        (REFERENCE / "diagnostics_2d/reference", "configs/reduced_2d_diagnostics_config.json"),
    ):
        if all(digest == entries[(ref / name).as_posix()]["sha256"] for name,digest in actual.items()):
            config_sha = _sha(ROOT / config)
            if config_sha != entries[config]["sha256"]:
                raise ValueError("Reference source configuration changed")
            return actual, config, config_sha
    raise ValueError("Saved inputs do not match one complete accepted Step 9a/9de reference")


def evaluate_saved_cluster_mass_balance(folder, *, enabled=False):
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be boolean")
    if not enabled:
        return None
    start = time.perf_counter()
    folder = Path(folder)
    hashes, config_path, config_sha = _accepted_files(folder)
    projects = set(op.Workspace())
    try:
        case = load_saved_physical_case(folder)
        arch = load_architecture(folder)
        capillary = load_capillary_pressure(folder)
        pn, data, config, meta = (case[k] for k in ("network","physical","config","meta"))
        state, old, vapor = arch["state"], data["state"], data["vapor"]
        if (not np.array_equal(pn.coords,arch["pore.coords"]) or not np.array_equal(pn.conns,arch["throat.conns"])
            or arch["summary"]["source_snapshot_sha256"] != hashes["reduced_physical_liquid_diagnostic_fields.npz"]
            or old["provenance"]["source_configuration_sha256"] != config_sha
            or vapor["provenance"] != old["provenance"]):
            raise ValueError("Step 9a and 9de provenance does not match")
        for key in ("pore.liquid_volume","throat.liquid_volume","pore.liquid_capacity","throat.liquid_capacity",
                    "pore.nucleus_id","pore.initial_nucleation_site","pore.nucleation_eligible","throat.gas_accessible"):
            np.testing.assert_array_equal(state[key],old[key],err_msg=key)
        if (state["pore.liquid_volume"].any() or state["throat.liquid_volume"].any()
            or state["elapsed_time_s"] != 0
            or not np.array_equal(vapor["throat.gas_accessible"],state["throat.gas_accessible"])):
            raise ValueError("Archived bridge requires the accepted dry physical snapshot")
        for key,val in arch["capillary"].items():
            np.testing.assert_array_equal(val,capillary[key],err_msg=key)
        for key in ("pore.interface_owner_id","pore.supplied_empty_interface"):
            if key == "pore.interface_owner_id" and np.any(arch["interface_ownership"][key] != -1):
                raise ValueError("Unexpected finite supplier in dry saved reference")
            if key == "pore.supplied_empty_interface" and np.any(arch["interface_ownership"][key]):
                raise ValueError("Unexpected supplied-empty interface in dry saved reference")
        if arch["interface_ownership"]["state_revision"] != state["revision"]:
            raise ValueError("Saved interface map belongs to a different liquid revision")

        bc = derive_boundary_conditions_from_operating_point(config, config["active_operating_point"])
        _, area = _generation_area_m2(config, {"meta":meta}, bc)
        bottom = np.asarray(meta["bottom_face"],int)
        channel = np.asarray(meta["top_channel"],int)
        boundary = {"channel_pores": channel, "bottom_pores": bottom,
                    "bottom_rates": np.full(len(bottom), bc["water_generation_molar_flux_mol_per_m2_s"]*area/len(bottom)),
                    "channel_log_xb": float(np.log1p(-bc["channel_water_vapor_partial_pressure_pa"]/bc["total_pressure_pa"]))}
        density = float(config["interfacial_phase_change"]["water_density_kg_per_m3"])
        if density != config["materials"]["water_density_kg_per_m3"] or config["materials"]["water_density_model"] != "constant":
            raise ValueError("Conflicting accepted liquid-density definitions")
        provenance = {"kind":"accepted_saved_9a_9de", "source_hashes":hashes, "source_config":config_path,
                      "source_config_sha256":config_sha, "archive_manifest_sha256":ARCHIVE_MANIFEST_SHA,
                      "operating_point":config["active_operating_point"],
                      "material_source":"config_snapshot.json interfacial_phase_change and materials; project constants"}
        # The archived bytes are matched before sealing the validated bridge.
        fingerprint = mb.snapshot_fingerprint(pn,state,vapor,boundary,provenance)
        result = mb.evaluate_cluster_mass_balance(pn,state,vapor,capillary,boundary=boundary,provenance=provenance,
                                                 fingerprint=fingerprint,water_density_kg_per_m3=density)
        result["coords"] = pn.coords.copy()
        result["initial"] = old["pore.initial_nucleation_site"].copy()
        result["original_solver_calls"] = {"stationary":vapor["stationary_solver_call_count"],"physical_vapor":vapor["solver_call_count"]}
        result["new_solver_calls"] = {"heat":0,"vapor":0,"ip":0}
        result["reference_architecture"] = {k:arch["summary"][k] for k in (
            "self_fill_proposal_count","self_fill_deficit_sum_m3","pending_event_count","claim_count",
            "conflict_count","outward_candidate_count","elapsed_time_s","released_initial_count")}
        result["saved_physical_rate_mol_per_s"] = vapor["total_liquid_phase_change_rate_mol_per_s"]
        result["analysis_seconds"] = time.perf_counter()-start
        return result
    finally:
        for key in set(op.Workspace()) - projects:
            op.Workspace().close_project(op.Workspace()[key])


def _table(path, columns, rows):
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _summary(result):
    attr = result["attribution"]
    active = attr["active"]
    q = attr["q"][active]
    z = result["coords"][:,2]
    summary = {k:v for k,v in result.items() if k not in {"coords","initial","attribution","records","analysis_seconds"}}
    summary.update({"fingerprint":attr["fingerprint"],"local_tolerance_mol_per_s":attr["local_tolerance_mol_per_s"],
                    "physical_cluster_count":sum(r["identity_kind"]=="physical_owner" for r in result["records"]),
                    "active_nucleus_count":sum(r["identity_kind"]=="independent_nucleus" for r in result["records"]),
                    "positive_count":int((q>0).sum()),"numerically_zero_count":int((np.abs(q)<=attr["local_tolerance_mol_per_s"]).sum()),
                    "rate_quantiles_mol_per_s":dict(zip(("min","q05","q25","median","q75","q95","max"),
                                                          np.quantile(q,[0,.05,.25,.5,.75,.95,1]).tolist())) if q.size else {},
                    "layers":[{"z_m":float(level),"count":int((active & (z==level)).sum()),
                               "net_mol_per_s":math.fsum(attr["q"][active & (z==level)])} for level in np.unique(z)]})
    if abs(math.fsum(row["net_mol_per_s"] for row in summary["layers"])-result["domain"]["net_mol_per_s"]) > result["aggregation_tolerance_mol_per_s"]:
        raise ValueError("Layer sums do not reconcile to domain")
    return summary


IDENTITY_COLUMNS = ("identity_kind","identity_id","interface_ids","interface_count","supplied_empty_count",
    "inaccessible_interface_count","exchange_status","positive_count","negative_count","exact_zero_count","numerically_zero_count",
    "pore_liquid_m3","throat_liquid_m3","liquid_m3","liquid_kg","condensation_mol_per_s","evaporation_mol_per_s",
    "net_mol_per_s","net_kg_per_s","net_m3_per_s","gross_consistency_residual_mol_per_s","tendency","downstream_status")


def _interface_rows(result):
    attr = result["attribution"]
    for p,(x,y,z) in enumerate(result["coords"]):
        rate = float(attr["q"][p])
        active = bool(attr["active"][p])
        reason = "admissible" if active else ("boundary" if attr["boundary"][p] else
                 "released_initial" if result["initial"][p] else "non_exchanging")
        yield dict(pore_id=p,x_m=x,y_m=y,z_m=z,identity_kind=attr["identity_kind"][p],
                         identity_id=int(attr["identity_id"][p]) if attr["identity_id"][p]>=0 else None,
                         raw_rate_mol_per_s=rate,condensation_mol_per_s=max(rate,0),
                         evaporation_mol_per_s=max(-rate,0),included=active,reason=reason,
                         supplied_empty=bool(attr["supplied_empty"][p]),gas_accessible=bool(attr["gas_accessible"][p]),
                         fingerprint=attr["fingerprint"],state_revision=result["state_revision"])


def export_cluster_mass_balance(result, folder):
    folder = Path(folder)
    attr = result["attribution"]
    paths = {k:folder/f"{PREFIX}_{k}.{ext}" for k,ext in
             (("summary","json"),("fields","npz"),("interfaces","csv"),("clusters","csv"),("nuclei","csv"))}
    summary = {**_summary(result),"analysis_seconds":result["analysis_seconds"]}
    paths["summary"].write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    np.savez_compressed(paths["fields"],coords=result["coords"],initial=result["initial"],
                        pore_id=np.arange(len(attr["q"])),**{k:v for k,v in attr.items() if isinstance(v,np.ndarray)})
    for name,kind in (("clusters","physical_owner"),("nuclei","independent_nucleus")):
        _table(paths[name],IDENTITY_COLUMNS,
               ({**row,"interface_ids":json.dumps(row["interface_ids"])} for row in result["records"] if row["identity_kind"]==kind))
    rows = list(_interface_rows(result))
    _table(paths["interfaces"],tuple(rows[0]),rows)
    return paths


def load_cluster_mass_balance(folder):
    """Validate exported numbers against an independent reread of the sealed reference."""
    folder = Path(folder)
    live = evaluate_saved_cluster_mass_balance(folder,enabled=True)
    summary = json.loads((folder/f"{PREFIX}_summary.json").read_text(encoding="utf-8"))
    summary.pop("analysis_seconds")
    if summary != _summary(live):
        raise ValueError("Exported Eq. (18) summary differs from verified source")
    with np.load(folder/f"{PREFIX}_fields.npz",allow_pickle=False) as npz:
        arrays = {key:npz[key] for key in npz.files}
    expected = {"coords":live["coords"],"initial":live["initial"],"pore_id":np.arange(len(live["coords"])),
                **{k:v for k,v in live["attribution"].items() if isinstance(v,np.ndarray)}}
    if set(expected)!=set(arrays) or any(not np.array_equal(v,arrays[k]) for k,v in expected.items()):
        raise ValueError("Exported Eq. (18) mappings differ from verified source")
    for name,kind in (("clusters","physical_owner"),("nuclei","independent_nucleus")):
        with (folder/f"{PREFIX}_{name}.csv").open(encoding="utf-8",newline="") as stream:
            reader = csv.DictReader(stream)
            expected_rows = [{k:json.dumps(r[k]) if k=="interface_ids" else str(r[k]) for k in IDENTITY_COLUMNS}
                             for r in live["records"] if r["identity_kind"]==kind]
            if tuple(reader.fieldnames) != IDENTITY_COLUMNS or list(reader)!=expected_rows:
                raise ValueError("Exported identity table differs from verified source")
    with (folder/f"{PREFIX}_interfaces.csv").open(encoding="utf-8",newline="") as stream:
        expected_rows = [{k:"" if v is None else str(v) for k,v in row.items()} for row in _interface_rows(live)]
        if list(csv.DictReader(stream)) != expected_rows:
            raise ValueError("Exported local contributions have missing, duplicated or changed pore records")
    return summary, arrays


def run_saved_cluster_mass_balance(folder, *, enabled=False, show=False, figure_dir=None, synthetic_figure=None):
    result = evaluate_saved_cluster_mass_balance(folder, enabled=enabled)
    if result is None:
        return None
    from ..plotting.reduced_cluster_mass_balance import display_cluster_mass_balance, plot_nucleus_rates

    if show and (synthetic_figure is None or not Path(synthetic_figure).is_file()):
        raise FileNotFoundError("Generate the shared Step 11 Figure 16b verification artifact first")
    export_cluster_mass_balance(result, folder)
    summary, arrays = load_cluster_mass_balance(folder)
    figure = plot_nucleus_rates(summary, arrays, figure_dir or folder)
    if show:
        display_cluster_mass_balance(summary, figure, synthetic_figure)
    return summary, figure

