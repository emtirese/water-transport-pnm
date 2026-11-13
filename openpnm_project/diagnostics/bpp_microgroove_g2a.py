"""G2a assembly validation/export, never a grooved transport solution."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import csv
import hashlib
import json
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np
import openpnm as op

from ..geometry.bpp_microgrooves import ROOT, OUTPUT_RELATIVE, build_paired_microgroove_geometry, add_bpp_microgrooves
from ..geometry.bpp_microgroove_transport_properties import (
    CATEGORIES, VAPOR, THERMAL, build_transport_pair, assemble_case, prepare_algorithms,
    validate_algorithm, assumed_test_parameters, refresh_transport_properties,
)
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL
from .bpp_microgroove_readiness import bpp_feasibility

OUTPUT=ROOT/OUTPUT_RELATIVE/"g2a_transport_setup"
READINESS=ROOT/OUTPUT_RELATIVE/"g1_2_readiness"


@contextmanager
def no_transport_runs(counts):
    """Actual call guard; preparation and production regressions stay separate."""
    def forbid(name):
        def stop(*args,**kwargs):
            counts[name]+=1
            raise RuntimeError("G2a must not execute a transport/IP solver: "+name)
        return stop
    with ExitStack() as stack:
        for name in ("FickianDiffusion","FourierConduction","InvasionPercolation","StokesFlow","Drainage"):
            counts[name]=0
            stack.enter_context(patch.object(getattr(op.algorithms,name),"run",forbid(name)))
        yield


def verify_readiness(pair):
    files=("readiness_summary.json","paired_gdl_identity.json","thermal_boundary_contract.json","vapor_boundary_contract.json",
           "g2_validation_plan.json","interface_geometry_check.csv","groove_mouth_validation.csv","transport_connection_inventory.csv",
           "implementation_readiness_report.md")
    for name in files:
        if not (READINESS/name).is_file():raise FileNotFoundError("Missing G1.2 contract: "+name)
    summary=json.loads((READINESS/"readiness_summary.json").read_text(encoding="utf-8"))
    identity=json.loads((READINESS/"paired_gdl_identity.json").read_text(encoding="utf-8"))
    thermal=json.loads((READINESS/"thermal_boundary_contract.json").read_text(encoding="utf-8"))
    vapor=json.loads((READINESS/"vapor_boundary_contract.json").read_text(encoding="utf-8"))
    pn=pair["flat"]["network"]
    modes=vapor["mode_contract"]["selected_modes"]
    if (summary["status"]!="PASS" or not summary["G2_IMPLEMENTATION_READY"] or summary["transport_ready"]
        or summary["G2_transport_validated"] or identity["original_GDL_pores"]!=pn.Np or identity["original_GDL_throats"]!=pn.Nt
        or not all(pair["gdl_array_equality"].values()) or thermal["required_reduced_mode"]!="paper_rib_dirichlet"
        or modes["vapor_formulation"]!="stagnant_film_log_xb" or modes["GDL_conductance"]!="paper_eq2_eq3"):
        raise ValueError("G1.2 readiness contract contradicts current geometry/selected G2a reference")
    m=pair["grooved"]["microgrooves"]["mapping"]
    with (READINESS/"interface_geometry_check.csv").open(encoding="utf-8",newline="") as stream:
        csvrows=list(csv.DictReader(stream))
    # This CSV contains the reference mapping; larger-size metadata belongs
    # to the separate mouth/feasibility tables, not this interface inventory.
    saved={(int(r["gdl_pore_id"]),int(r["groove_pore_id"])):r for r in csvrows}
    if len(saved)!=len(m["connections"]):raise ValueError("Saved G1.2 interface count differs from current reference")
    for row in m["connections"]:
        old=saved.get((row["gdl_pore_id"],row["groove_pore_id"]))
        if old is None or not np.isclose(float(old["geometric_overlap_area_m2"]),row["overlap_area_m2"],rtol=TOL.geometry_area_relative,atol=TOL.geometry_area_absolute_m2):
            raise ValueError("G1.2 interface geometry differs from current reference")
    return {"status":"PASS","saved_G1_2_transport_ready":False,"saved_G1_2_transport_validated":False,
        "contract_files_SHA256":{name:hashlib.sha256((READINESS/name).read_bytes()).hexdigest() for name in files},
        "GDL_geometry_counts":[pn.Np,pn.Nt],"projected_reference_overlap_m2":float(np.sum(m["area_groove_m2"])),
        "interface_CSV_rows_read":len(csvrows),"reference_CSV_rows_identified":len(saved),
        "snapshot_guard_scope":"Existing G1.2 require_transport_ready remains a G1 snapshot guard. Assembled G2a objects use their own property/BC validator; neither status claims a solved field.",
        "discrepancies":[]}


def chain_validation(case):
    pn=case["network"];rows=[];data=case["microgrooves"]
    if not data["enabled"]:return rows
    for geom in data["grooves"]:
        gid=geom["groove_id"]
        tids=np.array([r["throat_id"] for r in data["connections"] if r["groove_id"]==gid and r["kind"] in ("groove_axial","groove_channel_mouth")])
        length=case["connection_geometry"]["length_i_m"][tids]+case["connection_geometry"]["length_j_m"][tids]
        coeff=case["air"]["pore.stagnant_film_transport_coefficient"]
        if not np.allclose(coeff,coeff[0],rtol=TOL.geometry_area_relative,atol=0):raise ValueError("Analytical chain test requires a prescribed uniform property field")
        actual=1/np.sum(1/case["air"][VAPOR][tids])
        expected=coeff[0]*geom["width_m"]*geom["depth_m"]/geom["length_m"]
        rows.append({"groove_id":gid,"segments":geom["segment_count"],"axial_and_two_mouth_length_sum_m":float(length.sum()),
            "length_expected_m":geom["length_m"],"series_conductance_mol_per_s":float(actual),"analytical_conductance_mol_per_s":float(expected),
            "relative_error":float(abs(actual-expected)/expected),
            "status":"PASS" if np.isclose(actual,expected,rtol=TOL.geometry_area_relative,atol=0)
                and np.isclose(length.sum(),geom["length_m"],rtol=TOL.geometry_area_relative,atol=TOL.coordinate_direction_m) else "FAIL"})
    return rows


def verify_setup(setup):
    a,b=setup["flat"],setup["grooved"];pa,pb=a["network"],b["network"]
    identity={"vapor_array_equal":bool(np.array_equal(a["air"][VAPOR],b["air"][VAPOR][pb["throat.gdl"]])),
        "thermal_array_equal":bool(np.array_equal(a["thermal"][THERMAL],b["thermal"][THERMAL][pb["throat.gdl"]])),
        "maximum_vapor_difference_mol_per_s":float(np.max(np.abs(a["air"][VAPOR]-b["air"][VAPOR][pb["throat.gdl"]]))),
        "maximum_thermal_difference_w_per_k":float(np.max(np.abs(a["thermal"][THERMAL]-b["thermal"][THERMAL][pb["throat.gdl"]]))),
        "original_GDL_arrays":{k:bool(np.array_equal(v,pb[k][:len(v)],equal_nan=True)) for k,v in setup["pair"]["flat"]["network"].items()}}
    if not identity["vapor_array_equal"] or not identity["thermal_array_equal"] or not all(identity["original_GDL_arrays"].values()):
        raise AssertionError("Original GDL property identity lost")
    prepared={}
    for name,c in (("flat",a),("grooved",b)):
        prepared[name]={"vapor":validate_algorithm(c["vapor_algorithm"],c["air"]),
            "thermal":validate_algorithm(c["thermal_algorithm"],c["thermal"],reservoirs=c["reservoir_conductances"])}
        if any(r["transport_matrix_assembled"] for r in prepared[name].values()):raise AssertionError("G2a unexpectedly assembled a transport matrix")
    chains=chain_validation(b)
    if not all(r["status"]=="PASS" for r in chains):raise AssertionError("Groove chain resistance validation failed")
    area=b["gas_interface_budget"]
    checks={"GDL_vapor_identity":True,"GDL_thermal_identity":True,"GDL_geometry_preserved":True,
        "gas_area_budget":all(v["status"]=="PASS" for k,v in area["checks"].items() if not k.startswith("C09")),
        "thermal_area_not_gas_area":b["parameters"]["thermal_interface_assumption"] is not None,
        "groove_chain_analytical":True,"native_OpenPNM_preparation":True,
        "wall_volume_partition_no_double_count":all(np.isclose(r["roof_allocated_volume_m3"]+r["sidewalls_allocated_volume_m3"],r["groove_volume_m3"],rtol=TOL.geometry_area_relative,atol=0) for r in b["wall_rows"]),
        "CL_source_area_preserved":a["CL_area_m2"]==b["CL_area_m2"],
        "mouth_no_temperature_Dirichlet":not np.any(np.isfinite(b["thermal_algorithm"]["pore.bc.value"])[pb["pore.channel_mouth"]]),
        "no_partial_pore_temperature_Dirichlet":not np.isfinite(b["thermal_algorithm"]["pore.bc.value"])[b["partial_rib_pores"]].any()}
    if not all(checks.values()):raise AssertionError("G2a verification failed: "+str(checks))
    return {"status":"PASS","checks":checks,"identity":identity,"solver_preparation":prepared,"groove_chain_validation":chains}


def _jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):_jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_jsonable(v) for v in value]
    return value


def _json(path,value):path.write_text(json.dumps(_jsonable(value),indent=2,allow_nan=False)+"\n",encoding="utf-8")


def _csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)


def completed_test_results():
    results={}
    for name in ("g2a_unit_test_results.txt","main_network_regression_results.txt","advanced_regression_results.txt"):
        path=OUTPUT/name
        content=path.read_text(encoding="utf-8-sig",errors="replace") if path.is_file() else ""
        completed=re.search(r"Ran (\d+) tests? in .*?\n\s*\n(OK|FAILED[^\n]*)",content)
        results[name]={"status":"NOT_RECORDED_YET" if completed is None else ("PASS" if completed[2]=="OK" else "FAIL"),
                      "test_count":None if completed is None else int(completed[1]),
                      "log_SHA256":None if not path.is_file() else hashlib.sha256(path.read_bytes()).hexdigest()}
    return results


def export_setup(setup,verification):
    OUTPUT.mkdir(parents=True,exist_ok=True)
    vapor,thermal,vbc,tbc,mouths=[],[],[],[],[];stats={}
    for name,c in (("flat",setup["flat"]),("grooved",setup["grooved"])):
        pn=c["network"];stats[name]={};mapping=c["surface_mapping"];surface_index={int(i):k for k,i in enumerate(mapping["surface_pore_ids"])}
        for kind,key in CATEGORIES.items():
            mask=pn[key];v=c["air"][VAPOR][mask];t=c["thermal"][THERMAL][mask]
            stats[name][kind]={"count":int(mask.sum()),"vapor_mol_per_s":None if not len(v) else {"min":float(v.min()),"max":float(v.max()),"mean":float(v.mean())},
                              "thermal_w_per_k":None if not len(t) else {"min":float(t.min()),"max":float(t.max()),"mean":float(t.mean())}}
            for tid in np.flatnonzero(mask):
                geom=c["connection_geometry"]
                base={"case":name,"throat_id":tid,"category":kind,"pore_i":pn.conns[tid,0],"pore_j":pn.conns[tid,1]}
                vapor.append({**base,"conductance_mol_per_s":c["air"][VAPOR][tid],"property":VAPOR,
                    "area_gas_m2":geom["area_vapor_m2"][tid] if kind!="gdl_gdl" else "shared paper Eq2/3 conduit",
                    "length_i_m":geom["length_i_m"][tid] if kind!="gdl_gdl" else "shared conduit",
                    "length_j_m":geom["length_j_m"][tid] if kind!="gdl_gdl" else "shared conduit"})
                thermal.append({**base,"conductance_w_per_k":c["thermal"][THERMAL][tid],"property":THERMAL,
                    "area_thermal_m2":geom["area_thermal_m2"][tid] if kind!="gdl_gdl" else "shared effective finite-volume face"})
        fd,heat=c["vapor_algorithm"],c["thermal_algorithm"]
        for i in range(pn.Np):
            val,rate=fd["pore.bc.value"][i],fd["pore.bc.rate"][i]
            vbc.append({"case":name,"pore_id":i,"GDL":bool(pn["pore.gdl"][i]),"value_XB":val if np.isfinite(val) else "",
                "rate_XB_mol_per_s":rate if np.isfinite(rate) else "","H2O_source_mol_per_s":-rate if np.isfinite(rate) else 0,
                "role":"channel_reservoir" if np.isfinite(val) else ("bottom_source" if np.isfinite(rate) else "unknown_no_external_source")})
            value,rate=heat["pore.bc.value"][i],heat["pore.bc.rate"][i]
            r={"case":name,"pore_id":i,"value_temperature_K":value if np.isfinite(value) else "","heat_rate_W":rate if np.isfinite(rate) else "",
               **{key+"_W_per_K":array[i] for key,array in c["reservoir_conductances"].items()}}
            if i in surface_index:
                k=surface_index[i]
                r.update({"area_"+region+"_m2":mapping["area_"+region+"_m2"][k] for region in ("flat_rib","groove","channel","total")})
            tbc.append(r)
        mouths.extend({"case":name,**row} for row in c["mouth_geometry"])
    _json(OUTPUT/"gdl_conductance_identity.json",verification["identity"])
    _csv(OUTPUT/"vapor_conductance_inventory.csv",vapor);_csv(OUTPUT/"thermal_conductance_inventory.csv",thermal)
    _csv(OUTPUT/"vapor_boundary_assignment.csv",vbc);_csv(OUTPUT/"thermal_boundary_assignment.csv",tbc)
    _csv(OUTPUT/"mouth_conductance_validation.csv",mouths)
    _json(OUTPUT/"solver_preparation_report.json",verification["solver_preparation"])
    b=setup["grooved"]
    assumptions={"status":"ASSUMED / UNCALIBRATED — assembly readiness is not physical validation",
        "selected_parameters":b["parameters"],"gas_interface_budget":b["gas_interface_budget"],"wall_geometry_and_partition":b["wall_rows"],
        "gas_area_relation":"A_gas=f_open*A_overlap; distinct projected control-area overlaps counted once",
        "thermal_area_relation":"A_thermal=f_thermal*A_overlap, independently specified; not inferred from gas openings or liquid constrictions",
        "access_lengths":"Euclidean distance from each connected CV centre to the overlap-face centroid at the GDL top; only the new surface branch is added",
        "wall_model":"G_roof=k_g*beta*V/(h/2)^2; G_sides=k_g*(1-beta)*V/(w/2)^2. Nonoverlapping ALLOCATED lumped path volumes sum to V; physical wall area bounds checked. Not an exact multidimensional conduction solution.",
        "partial_contact":"G_flat=k_GDL,z*A_flat/(z_face-z_GDLcentre); finite intrinsic GDL half-cell conduction, no engineering contact resistance; full contact retains original pore Dirichlet exactly",
        "material_feasibility":bpp_feasibility(b["microgrooves"]["settings"]),"quantitative_transport_ready":False}
    _json(OUTPUT/"interface_conductance_assumptions.json",assumptions)
    verification.update(conductance_statistics=stats,property_units=b["property_units"],selected_parameters=b["parameters"],
        reference_operating_point=setup["reference"]["config"]["operating_point"],
        reference_fluid_inputs=setup["reference"]["config"]["fluid"],effective_GDL_thermal_settings=setup["reference"]["thermal_settings"],
        gas_property_models={key:{"function":b["air"].models[key+"@all"]["model"].__module__+"."+b["air"].models[key+"@all"]["model"].__name__}
                            for key in ("pore.h2o_vapor_diffusivity","pore.stagnant_film_transport_coefficient","pore.thermal_conductivity")},
        executed_test_results=completed_test_results(),
        selected_modes={"route":"reduced_aghighi_2017","vapor":"stagnant_film_log_xb","GDL_conductance":"paper_eq2_eq3",
                        "vapor_channel_BC":"paper_dirichlet","thermal":"paper_rib_dirichlet with explicit partial-face adapter","thermal_mouth":"adiabatic"},
        CL_area_m2=b["CL_area_m2"],CL_water_source_pores=len(b["meta"]["bottom_face"]),
        water_generation_mol_per_s=b["total_water_generation_mol_per_s"],external_heat_w=b["total_external_heat_w"],channel_XB=b["channel_log_xb"],
        G2A_PROPERTY_ASSEMBLY_READY=True,G2A_VAPOR_CONDUCTANCE_READY=True,G2A_THERMAL_CONDUCTANCE_READY=True,
        G2A_BC_ASSIGNMENT_READY=True,G2A_OPENPNM_SETUP_READY=True,
        G2B_VAPOR_SOLVE_VALIDATED=False,G2C_THERMAL_SOLVE_VALIDATED=False,G2D_COUPLED_SOLVE_VALIDATED=False,
        quantitative_transport_ready=False,
        physics_shared={"GDL_setup":"steps.case_setup.setup_case on GDL-only copy; model definitions safely re-registered, no phase object copying",
            "vapor":"steps.vapor_diffusion._apply_reduced_stagnant_film_conductance_model; existing Eq2/3",
            "thermal":"steps.heat_transfer._effective_lattice_thermal_conductance; existing anisotropy",
            "gas_properties":"existing H2O FSG/cD models and OpenPNM Air thermal-conductivity model",
            "source_BCs":"steps.operating_point_boundary_conditions.derive_boundary_conditions; same Antoine model and j/(2F), j*eta",
            "reservoirs":"steps.heat_transfer._add_linear_reservoir + native source_terms.linear / set_source"})
    _json(OUTPUT/"g2a_verification.json",verification)
    report=["# G2a — Dry geometry-dependent transport setup","",
        "**Property/BC preparation only. No new flat or grooved transport solution was run.** Both cases use the same native OpenPNM FickianDiffusion and FourierConduction classes. No global matrix is assembled or solved.","",
        "## Shared production physics and unchanged GDL","",
        "The existing G1.1 builder generates one seeded 320 × 1200 × 320 µm GDL (1920 pores, 5216 throats). The augmented copy has 1984 pores and 5422 throats. "
        "setup_case runs only on a separate GDL-only reference. Its existing H2O property model definitions and immutable inputs are re-registered on a fresh augmented Air phase; no OpenPNM phase object is copied. "
        "No spherical/cylindrical geometry or capillary model is applied to added elements. The augmented geometry retains its undefined synthetic spherical diameters; they are never used by the new properties.","",
        "Original GDL vapor and thermal conductances match the flat reference **array-exactly**. GDL Eq. (2)–(3), H2O/dry-cathode-gas FSG diffusivity and anisotropic effective Fourier conduction are called from existing modules. "
        "No existing production module, main config or main notebook was edited. This adapter is not wired into the production pipeline. G1 snapshots retain their original guard; assembled G2a objects have a separate preparation validator.","",
        "## Vapor conductances and sources","",
        "X_B = ln(1-x_H2O), K_v=P D_H2O/(RT). New branches use g_v=A/(L_i/K_i+L_j/K_j), in mol/s per dimensionless X_B difference. "
        "Axial lengths are two actual control-volume halves; area is w*h. Each mouth adds just its terminal half segment using the exposed area w*min(h,H_channel). "
        "Both terminal connections plus all internal connections sum to 480 µm. No hydraulic diameter, tortuosity, extra film resistance or zero-resistance mouth is introduced.","",
        "Interface gas area is f_open*A_overlap, with explicit ASSUMED status. Access paths run from the GDL/groove centres to the actual overlap centroid at the GDL top. "
        "The original GDL edges connect interior centres; the newly added surface branch does not repeat an existing centre-to-face boundary edge. The fractional gas aperture is an effective approximation, not a resolved meniscus or calibrated opening.","",
        "Explicitly closed gas interfaces have exactly zero conductance and require the closed-interface opt-in; no leakage is added. Mouths are zero-storage Dirichlet channel reservoir nodes with finite upstream conductance. "
        "Internal groove nodes stay unknown. Channel composition comes from prescribed channel T/P/RH and shared OpenPNM Antoine, independent of local GDL T. Engineering Robin is explicitly rejected as PENDING_G2 for this adapter.","",
        f"CL sources remain on {len(b['meta']['bottom_face'])} original bottom pores, A_CL={b['CL_area_m2']:.8g} m²: n_gen={b['total_water_generation_mol_per_s']:.9g} mol/s; "
        f"Q_external={b['total_external_heat_w']:.9g} W. The shared positive H2O source enters OpenPNM's transformed X_B rate BC with a negative sign. No groove wall adds CL area or an external water source.","",
        "## Thermal conductances and mixed boundaries","",
        "New gas branches use G_T=A/(L_i/k_i+L_j/k_j), in W/K. Groove gas k comes from the installed OpenPNM Air thermal-conductivity model, not carbon-GDL conductivity. "
        "The thermal interface area is separately assumed and is not automatically the gas aperture. The GDL access uses the existing directional conductivity tensor; a single throat conductance makes exchange internally equal and opposite.","",
        "Fully flat-covered upper GDL pores retain the original T=T_rib condition. Partially covered pores instead use G_flat=k_z*A_flat/(z_face-z_pore), "
        "represented through the existing linear reservoir model. This is finite GDL half-cell conduction, with no added GDL/BPP material contact resistance. "
        "The partial-cell discretization differs from the original whole-pore Dirichlet approximation. No temperature is multiplied by an area fraction. Fully groove-exposed cells have no direct flat contact. "
        "The completely flat case remains exactly the existing 96-rib-Dirichlet problem, without a fitted vanishing-width conductance.","",
        "Roof and two longitudinal sidewall reservoirs are at T_rib. A single gas node across the section requires a lumped approximation: "
        "G_roof=k_g*beta*V/(h/2)^2; G_sides=k_g*(1-beta)*V/(w/2)^2. The explicitly assumed volume fractions partition one cavity volume, "
        "so the same allocated conduction volume is not assigned independently to every wall. Effective wall areas are bounded by their distinct physical areas. "
        "This is not an exact 2D conduction shape factor and requires sensitivity/validation. No gas temperature is prescribed at a groove node. "
        "Adiabatic zero-storage mouth terminals remain connected thermal leaf nodes without an external temperature reservoir.","",
        "## Validation and readiness","",
        "G2A property, vapor-conductance, thermal-conductance, BC and OpenPNM-preparation readiness: **PASS under the explicitly listed numerical-test assumptions**. "
        "These flags do not imply physical calibration. G2B vapor, G2C thermal and G2D coupled solve validation remain **false**. Quantitative use remains blocked: "
        "gas opening, thermal exchange area and wall allocation are uncalibrated; BPP machining/roof feasibility is not verified.","",
        "The property refresh accepts a prescribed finite positive temperature per augmented node, reuses the existing local gas property models, "
        "re-evaluates shared GDL Eq. (2)–(3) only on the private GDL reference, then updates geometric branches and wall exchanges. "
        "It never calls FourierConduction, nucleation, Eq.16/17, latent heat or a coupled iteration. Tests cover two uniform fields and nonuniform series coefficients.","",
        "Remaining G2b/G2c work: review/justify effective parameters and material feasibility, then separately validate solved vapor conservation, "
        "thermal equilibrium/energy balance, partial-contact and wall-coupling sensitivity, and refinement of actual transport solutions. "
        "60×120 and 80×160 µm cases remain rejected; geometry-only mouth metadata still reports the correct exposed/internal areas and unresolved contraction/access assumptions.","",
        "Detailed numerical checks, units, model provenance, connectivity anchors and source eligibility are in the companion JSON/CSV files. "
        "Regression tests are executed separately on the original production geometry; they are not new microgroove solves.","",
        "**Stop after G2a. No G2b/G2c/G2d solve, liquid state, IP or groove phase-change model is introduced.**"]
    report += ["","## Executed automated checks (recorded logs)","","| Test log | Status | Test count |","|---|---|---:|"]
    for name,row in verification["executed_test_results"].items():report.append(f"| {name} | {row['status']} | {row['test_count']} |")
    report += ["","NOT_RECORDED_YET means a completed log is not yet available; it is not a passing test."]
    (OUTPUT/"g2a_implementation_report.md").write_text("\n".join(report)+"\n",encoding="utf-8")


def run_g2a(*, parameters=None, pair=None):
    counters={}
    with no_transport_runs(counters):
        pair=build_paired_microgroove_geometry() if pair is None else pair
        readiness=verify_readiness(pair)
        setup=build_transport_pair(parameters,pair=pair)
        verification=verify_setup(setup)
        refinement=[]
        flat=setup["pair"]["flat"]
        for n in (15,30,60):
            if n==30:case=setup["grooved"]
            else:
                settings={**flat["g1_settings"],"enabled":True,"target_segment_length_m":flat["meta"]["geometry"]["rib_width_m"]/n}
                case=assemble_case(add_bpp_microgrooves(flat,settings),setup["reference"],parameters)
            refinement.extend(chain_validation(case))
        if not all(row["status"]=="PASS" for row in refinement):raise AssertionError("15/30/60 analytical chain refinement failed")
        verification["groove_chain_refinement_validation"]=refinement
        verification.update(readiness_input=readiness,solver_run_call_counts=counters)
        export_setup(setup,verification)
    return {"setup":setup,"verification":verification,"output_dir":OUTPUT}


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assumed-test-properties",action="store_true",help="Explicit uncalibrated numerical preparation example")
    args=parser.parse_args()
    result=run_g2a(parameters=assumed_test_parameters() if args.assumed_test_properties else None)
    print(result["verification"]["status"],result["output_dir"],"— no transport solver executed")
