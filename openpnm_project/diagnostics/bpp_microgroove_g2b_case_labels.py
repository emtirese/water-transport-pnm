"""Relabel saved G2b results only. No model, geometry or transport imports.

Run: python -m openpnm_project.diagnostics.bpp_microgroove_g2b_case_labels
Original NPZ/CSV/JSON/PNG files are never rewritten or renamed.
"""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .bpp_microgroove_g2b_case_names import (
    CASE_DEFINITIONS, CANONICAL_CASE_IDS, LEGACY_TO_CANONICAL,
    canonical_case_id, legacy_case_id,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "outputs/structured_main/manual_reference_case/micro_groove/g2b_vapor_transport"
OUTPUT = SOURCE / "case_labels_v2"


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def _read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path, rows):
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader();writer.writerows(rows)


def _relabel(value):
    """Replace exact identifiers only, preserving numerical/status/path values."""
    if isinstance(value, dict):
        return {LEGACY_TO_CANONICAL.get(k,k):_relabel(v) for k,v in value.items()}
    if isinstance(value, list):
        return [_relabel(v) for v in value]
    if isinstance(value, str):
        return LEGACY_TO_CANONICAL.get(value,value)
    return value


def load_saved_g2b_case(identifier, source_dir=SOURCE):
    """Load either canonical or legacy ID without copying/changing source NPZs."""
    canonical=canonical_case_id(identifier);legacy=legacy_case_id(identifier)
    folder=Path(source_dir)
    candidates=[folder/(name+"_vapor_solution.npz") for name in (legacy,canonical)]
    path=next((p for p in candidates if p.is_file()),None)
    if path is None:
        raise FileNotFoundError(f"Missing saved G2b solution for {canonical}; no simulation will be run")
    result=_load_npz(path)
    result.update(name=canonical, legacy_case_id=legacy, source_result_file=path.name)
    result["summary"]["case"]=canonical
    result["metadata"]["name"]=canonical
    result["metadata"]["canonical_case_id"]=canonical
    result["metadata"]["legacy_case_id"]=legacy
    result["metadata"]["source_result_file"]=path.name
    result["metadata"]["summary"]["case"]=canonical
    return result


def load_saved_g2b_csv_case(identifier, *, csv_name="g2b_case_summary.csv", source_dir=SOURCE):
    """Select original CSV rows using either case ID, without rewriting labels."""
    canonical=canonical_case_id(identifier)
    return [row for row in _read_csv(Path(source_dir)/csv_name)
            if LEGACY_TO_CANONICAL.get(row.get("case"),row.get("case"))==canonical]


def _load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        if "metadata_json" not in archive:
            raise ValueError(f"Saved metadata missing in {path.name}; cannot regenerate labels")
        metadata=json.loads(str(archive["metadata_json"]))
        arrays={key:archive[key].copy() for key in archive.files if key!="metadata_json"}
    return {"name":metadata["name"], "arrays":arrays, "metadata":metadata,
            "summary":deepcopy(metadata["summary"]), "profiles":[], "groove_balances":[]}


def _profile_value(value):
    if value in ("True","False"):
        return value=="True"
    if value=="":
        return ""
    try:
        return float(value)
    except ValueError:
        return value


def load_saved_g2b_experiment(source_dir=SOURCE):
    """Reconstruct plotting inputs from existing data, never from a simulation."""
    folder=Path(source_dir)
    verification=json.loads((folder/"g2b_verification.json").read_text(encoding="utf-8"))
    results={name:load_saved_g2b_case(name,folder) for name in CANONICAL_CASE_IDS}
    refinements={30:results["V3_Open50"]}
    for count in (15,60):
        refinements[count]=_load_npz(folder/f"segmentation_{count}_vapor_solution.npz")
    by_name={**results,**{r["name"]:r for n,r in refinements.items() if n!=30}}
    for row in _read_csv(folder/"g2b_groove_flux_profiles.csv"):
        name=LEGACY_TO_CANONICAL.get(row["case"],row["case"])
        typed={key:_profile_value(value) for key,value in row.items()}
        typed["case"]=name
        by_name[name]["profiles"].append(typed)
    for row in _read_csv(folder/"g2b_mass_balance.csv"):
        if row["region"]!="groove":
            continue
        name=LEGACY_TO_CANONICAL.get(row["case"],row["case"])
        typed={key:_profile_value(value) for key,value in row.items() if value!=""}
        typed["case"]=name
        by_name[name]["groove_balances"].append(typed)
    for result in by_name.values():
        result["groove_balances"].sort(key=lambda r:r["groove_id"])
    mapping=[]
    for canonical,legacy,expected,geometry in CASE_DEFINITIONS:
        r=results[canonical];actual=r["summary"]["gas_open_fraction"]
        if actual!=expected:
            raise ValueError(f"Saved fraction {actual!r} disagrees with {canonical}; refusing to relabel")
        mapping.append({"canonical_case_id":canonical,"legacy_case_id":legacy,"geometry_type":geometry,
            "gas_open_fraction":actual,"gas_open_fraction_status":"NOT_APPLICABLE" if actual is None else r["metadata"]["parameters"]["gas_open_status"],
            "source_result_file":r["source_result_file"]})
    return {"results":results,"refinements":refinements,"verification":_relabel(verification),
            "original_verification":verification,"case_mapping":mapping}


def original_file_hashes(source_dir=SOURCE):
    """Include original G2b and independent G1/G2a outputs; ignore new v2 folder."""
    source=Path(source_dir);files=[]
    for path in source.parent.rglob("*"):
        if path.is_file() and "case_labels_v2" not in path.relative_to(source.parent).parts:
            files.append(path)
    for folder in ("openpnm_project","configs","scripts"):
        files.extend(p for p in (ROOT/folder).rglob("*") if p.is_file() and p.suffix in (".py",".json",".ipynb") and "__pycache__" not in p.parts)
    files.extend(ROOT.glob("*.ipynb"))
    return {str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def _canonical_csv_rows(rows):
    updated=[]
    for row in rows:
        copied=dict(row)
        if "case" in copied:
            original=copied["case"]
            copied["case"]=LEGACY_TO_CANONICAL.get(original,original)
            copied["legacy_case_id"]=legacy_case_id(original) if copied["case"] in CANONICAL_CASE_IDS else original
        updated.append(copied)
    return updated


def relabel_saved_g2b(*, source_dir=SOURCE, output_dir=OUTPUT, make_plots=True):
    """Write new labels only; original validation state is inherited verbatim."""
    source=Path(source_dir).resolve();output=Path(output_dir).resolve()
    if output==source or output in source.parents:
        raise ValueError("Relabeling output must not overwrite the original G2b directory")
    before=original_file_hashes(source)
    experiment=load_saved_g2b_experiment(source)
    output.mkdir(parents=True,exist_ok=True)
    mapping={"primary_grooved_reference":"V3_Open50","baseline":"V0_Flat", "cases":experiment["case_mapping"],
             "scope":"G2b vapor only; independent G1.3 liquid/IP identifiers are unchanged",
             "source_directory":str(source),"original_validation_status":experiment["original_verification"]["status"],
             "assumption":"Effective gas-accessible GDL–groove interface fractions, not experimentally validated porosity"}
    _json(output/"case_name_mapping.json",mapping)
    csv_names=("g2b_case_summary","g2b_mass_balance","g2b_interface_sensitivity","g2b_segmentation_convergence",
               "g2b_groove_flux_profiles","g2b_boundary_fluxes","g2b_pore_residuals")
    for stem in csv_names:
        _write_csv(output/(stem+"_canonical.csv"),_canonical_csv_rows(_read_csv(source/(stem+".csv"))))
    _json(output/"g2b_verification_canonical.json",experiment["verification"])
    _json(output/"g2b_assumptions_canonical.json",_relabel(json.loads((source/"g2b_assumptions.json").read_text(encoding="utf-8"))))
    _json(output/"g2b_case_summary_metadata_canonical.json",{
        name:{"canonical_case_id":name,"legacy_case_id":r["legacy_case_id"],"source_result_file":r["source_result_file"],
              "summary":r["summary"],"units":r["metadata"].get("units",{})}
        for name,r in experiment["results"].items()})
    figures=[]
    if make_plots:
        from ..plotting.bpp_microgroove_g2b import plot_g2b
        figures=plot_g2b(experiment,output)
    report=["# G2b standardized vapor-case names", "",
        "Naming and post-processing only: all figures/tables below reuse saved G2b arrays and scalar results. No solver, geometry builder, property refresh or BC calculation was called.","",
        f"Original G2b verification status: **{experiment['original_verification']['status']}**, unchanged. "
        f"Original G2B_VAPOR_SOLVE_VALIDATED: **{experiment['original_verification']['G2B_VAPOR_SOLVE_VALIDATED']}**, unchanged.","",
        "V0_Flat is the baseline; **V3_Open50 is the primary grooved reference**. V0_Flat has no groove interface (null / not applicable); "
        "V1_Blocked has the same grooved geometry as V2–V4 with zero interface exchange. V2–V4 differ only in assumed gas-accessible area, not geometry. "
        "Fractions are assumed effective gas accessibility, not measured porosity.","",
        "| Canonical case | Original saved ID | Geometry | Assumed gas-accessible fraction | Original solution file |",
        "|---|---|---|---:|---|"]
    for row in experiment["case_mapping"]:
        fraction="not applicable" if row["gas_open_fraction"] is None else str(row["gas_open_fraction"])
        report.append(f"| {row['canonical_case_id']} | {row['legacy_case_id']} | {row['geometry_type']} | {fraction} | ../{row['source_result_file']} |")
    report += ["","## Unchanged numerical results","",
        "| Case | Conventional outlet [mol/s] | Groove outlet [mol/s] | Mean under-rib RH | Maximum RH | Original status |",
        "|---|---:|---:|---:|---:|---|"]
    for name,r in experiment["results"].items():
        s=r["summary"]
        report.append(f"| {name} | {s['conventional_channel_outward_mol_per_s']:.10g} | {s['groove_mouth_net_outward_mol_per_s']:.10g} | {s['under_rib_RH_volume_mean']:.10g} | {s['RH_max']:.10g} | {s['status']} |")
    report += ["","## Files and compatibility","",
        "Canonical CSVs retain every original numerical/status cell; only case labels change and a legacy_case_id column is supplied. "
        "Canonical JSONs relabel exact identifiers only; original PASS/FAIL flags, numbers, hashes and source paths are retained. "
        "All original CSV/NPZ/JSON/PNG files remain in the parent folder, byte-for-byte unchanged. No numerical NPZ is duplicated.","",
        "Use load_saved_g2b_case('V3_Open50') or load_saved_g2b_case('grooved_f050') to read the same original solution. "
        "load_saved_g2b_csv_case accepts the same aliases to select original CSV rows. "
        "Future G2b diagnostic runs use canonical IDs; G2a setup keys remain unchanged. Plotting accepts both old and canonical result dictionaries.","",
        "Independent G1.3 definitions A_flat, B0_blocked, B1_ideal, B2_interface_0.25, B2_interface_1, B2_interface_4 remain unchanged. "
        "They describe liquid capillary-entry assumptions, not the G2b gas-accessible fraction.","",
        "Figures: "+", ".join(p.name for p in figures)+".","",
        "Code updated: diagnostics/bpp_microgroove_g2b.py (IDs/report labels only), plotting/bpp_microgroove_g2b.py (labels/aliases only), "
        "tests/test_bpp_microgroove_g2b.py (case-name assertions only), and the dedicated microgroove notebook G2b reporting cells. "
        "Added: diagnostics/bpp_microgroove_g2b_case_names.py, diagnostics/bpp_microgroove_g2b_case_labels.py, tests/test_bpp_microgroove_g2b_case_labels.py. "
        "Production physics, main notebook/configuration, G2a and G1.3 are unchanged.","",
        "G2b physical regressions were not rerun because this task forbids simulation. Naming-only tests verify saved arrays/file hashes, original status flags, aliases and solver-free figure generation. "
        "See case_labels_test_results.txt and case_labels_integrity.json.","",
        "Stop after the G2b case-name update. G2c/G2d have not been run."]
    (output/"g2b_case_labels_report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    after=original_file_hashes(source)
    changed=[key for key in set(before)|set(after) if before.get(key)!=after.get(key)]
    integrity={"status":"PASS" if not changed else "FAIL", "original_validation_status":experiment["original_verification"]["status"],
        "simulation_executed":False,"source_files_compared":len(before),"changed_source_files":changed,
        "source_SHA256_before":before,"source_SHA256_after":after,"figures":[p.name for p in figures]}
    _json(output/"case_labels_integrity.json",integrity)
    if changed:
        raise AssertionError("Case-name update modified protected original files")
    return {"experiment":experiment,"output_dir":output,"figures":figures,"integrity":integrity}


if __name__=="__main__":
    result=relabel_saved_g2b()
    print("Naming update:",result["integrity"]["status"],"Original G2b:",result["integrity"]["original_validation_status"])
    print(result["output_dir"])
