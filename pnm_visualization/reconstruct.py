"""Reconstruct the twelve saved analytical micro-network cases without a solver."""
import argparse
from pathlib import Path

from .reconstruction_data import (ACCEPTANCE,CASES,FIXTURE,ROOT,SOURCE,digest,read,snapshot,
                                  verified_fixture_constants)
from .reconstruction_export import validate_export,validate_physics,write_json,write_vtp
from .reconstruction_render import render,sheets,verify_image

OUTPUT = ROOT/"outputs/reconstructed_visualizations"


def reconstruct(case_id,source,output,settings,regenerated):
    case = CASES[case_id]
    path = source/(case_id.upper()+".json")
    ref = source/("A0_R1_0_"+case.reference+".png")
    report = {"case":case_id,"meaning":case.title,"reference":str(ref) if ref.is_file() else None,
              "source":str(path),"fields":case.fields,"method":case.method,"limitations":case.limitation,
              "status":"BLOCKED","image":None}
    if not path.is_file():
        report["limitations"] = "Missing the original case JSON and its stage/fixture data."
        return report
    before = digest(path)
    expected = read(ACCEPTANCE)["artifacts"][(SOURCE/path.name).relative_to(ROOT).as_posix()]
    if before!=expected:
        raise ValueError(f"{path}: source differs from the original accepted numerical evidence")
    evidence = read(path)["evidence"]
    constants = verified_fixture_constants()
    frames = [snapshot(case_id,evidence,frame,constants,path) for frame in case.frames]
    supplemental = {
        "v11":(("Before bridge removal","split/fixture","split/before"),
               ("Terminal split","split/fixture","split/after"),
               ("Alternate loop remains connected","loop/fixture","loop/after")),
        "v12":(("Forced rewet · restored contact","fixture","rewet/0"),),
    }
    replay_path = regenerated/f"{case_id}_spatial_replay.json"
    use_replay = case_id in supplemental and replay_path.is_file()
    if use_replay:
        replay = read(replay_path)
        if replay["original_sha256"]!=before:
            raise ValueError(f"{replay_path} belongs to a different source")
        frames.extend(snapshot(case_id,replay,frame,constants,replay_path) for frame in supplemental[case_id])
        report["regenerated"] = {"path":str(replay_path),"sha256":digest(replay_path),"checks":replay["checks"]}
        report["limitations"] = ("The ambiguous interrupted bridge remains a rejected trial." if case_id=="v11"
                                 else "The imposed rewet is separately replayed. No autonomous cycle was observed.")
    if case_id=="v12":
        frames.append(snapshot(case_id,evidence,("Rejected trial parent · tiny residual",
            "blocked_attachments/1/fixture",None),constants,path))
    folder = output/case_id
    folder.mkdir(parents=True,exist_ok=True)
    stem = folder/case_id
    image = stem.with_suffix(".png")
    config = {**settings,"projection":"XY, equal axes, original origin","stages":[f.metadata["stage"] for f in frames],
              "throat_geometry":"Original centerlines. Diameter arrays are preserved, no guessed tube lengths."}
    checks = []
    for i,frame in enumerate(frames):
        dest = stem.with_suffix(".vtp") if i==0 else folder/f"{case_id}_stage_{i+1:02}.vtp"
        write_vtp(dest,frame)
        checks.append({"filename":dest.name,"stage":frame.metadata["stage"],
                       "vtk":validate_export(frame,dest),"physics":validate_physics(frame)})
        if frame.metadata["owner_rate_check"]:
            checks[-1]["owner_rate_check"] = dict(frame.metadata["owner_rate_check"])
    draws = render(image,case.title,case_id,frames,evidence,settings["scale"],settings["resolution"])
    for record,draw in zip(checks,draws):
        assert len(draw["drawn_pores"])==record["vtk"]["points"]
        assert len(draw["drawn_throats"])==record["vtk"]["lines"]
        assert set(draw["positive_inventory_throat_ids"]).issubset(draw["drawn_throats"])
        record["rendered_entities"] = draw
    assert digest(path)==before
    status = "REGENERATED" if use_replay else "PARTIAL" if case.limitation else "RECONSTRUCTED"
    validation = {"status":status,"source_sha256":before,"matches_original_acceptance":True,
                  "image":verify_image(image,settings["resolution"]),"stages":checks}
    metadata = {k:v for k,v in report.items() if k!="image"}
    metadata.update(status=status,source_sha256=before,fixture_code=str(FIXTURE),
                    stage_sources=[{**frame.metadata,"owner_rate_check":dict(frame.metadata["owner_rate_check"])
                                    if frame.metadata["owner_rate_check"] else None} for frame in frames],
                    solver_rerun=use_replay,
                    reference_type="Shared suite panel or matrix. No independently saved per-case standalone images.",
                    geometry_notes="Original numbered fixture, SI positions and prescribed diameters. "
                                   "No solid geometry or unsaved throat segment lengths are supplied.")
    for name,value in (("config",config),("metadata",metadata),("validation",validation)):
        write_json(folder/f"{case_id}_{name}.json",value)
    if ref.is_file():
        label = "Original case panel" if case.reference!="g_comparison_matrix" else "Original suite matrix"
        comparison = folder/f"{case_id}_reference_comparison.png"
        sheets(comparison,[(label,ref),("Reconstruction from numerical evidence",image)],2,settings["resolution"])
        verify_image(comparison,settings["resolution"])
    report.update(status=status,image=str(image),source_sha256=before)
    return report


def summary(output,reports):
    columns = ("Case","Physical meaning","Original reference","Simulation source","Required fields",
               "Visualization","Data availability","Status")
    lines = ["# V01–V12 reconstruction summary","",
        "V01–V12 are the numbered A0-R1.0 verification cases. The canonical source is the accepted suite under the global manual reference directory. "
        "These small graphs are the original analytical cases. No larger global or groove network is substituted.","",
        "| "+" | ".join(columns)+" |","|"+" --- |"*len(columns)]
    for r in reports:
        ref = Path(r["reference"]).name if r["reference"] else "Unavailable"
        data = r["limitations"] or "Saved numerical data. Exact constructor geometry recovered where omitted."
        row = (r["case"].upper(),r["meaning"],ref,Path(r["source"]).name,r["fields"],r["method"],data,r["status"])
        lines.append("| "+" | ".join(row)+" |")
    lines += ["","VTP uses original metres, pore point fields and throat line-cell fields. "
        "Invalid entries carry a validity array. PNGs show a true-scale XY view with saved pore sizes. "
        "The edge tables identify overlaps created by projection. Saturation is the ratio of stored volume and capacity. "
        "Liquid placement is not a resolved meniscus, and the fixture capacities need not equal the volumes of the drawn outlines.",
        "","The reference comparisons use the existing seven suite figures. The matrix is the only original figure for V01, V05 and V09. "
        "No standalone image or viewing direction was invented for those cases.",
        "","The original fixture code and per-case evidence were verified against the acceptance manifest. "
        "The verified constructor recovers omitted coordinates and pore diameters. Any supplemental fixture replay is stored separately. "
        "Missing solid geometry and general conduit segment lengths remain unavailable.",""]
    with (output/"reconstruction_summary.md").open("x",encoding="utf-8") as file:
        file.write("\n".join(lines))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--case",nargs="+",type=str.lower,choices=CASES)
    select.add_argument("--all",action="store_true")
    parser.add_argument("--source",type=Path,default=SOURCE)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--resolution",type=int)
    parser.add_argument("--config",type=Path,help="JSON with resolution and scale.pore/scale.throat")
    parser.add_argument("--regenerated",type=Path,default=OUTPUT/"regenerated",
                        help="Directory holding independently replayed spatial exports")
    parser.add_argument("--validate",action="store_true",help="Explicitly request validation (always enabled)")
    parser.add_argument("--overview",action="store_true")
    args = parser.parse_args(argv)
    settings = read(args.config) if args.config else {}
    settings = {"resolution":args.resolution or settings.get("resolution",3300),
                "scale":{"pore":1.,"throat":1.,**settings.get("scale",{})}}
    if settings["resolution"]<3000 or not all(0.<v<=5. for v in settings["scale"].values()):
        parser.error("Use a resolution of at least 3000 and scale factors in (0, 5]")
    settings["true_scale_pore_outline"] = settings["scale"]["pore"]==1.
    output = args.output.resolve()
    source = args.source.resolve()
    if output==source or output in source.parents or source in output.parents:
        parser.error("Output must be separate from numerical source data")
    output.mkdir(parents=True,exist_ok=True)
    ids = list(CASES) if args.all else list(dict.fromkeys(args.case))
    for name in ("reconstruction_summary.md","validation/reconstruction_report.json",
                 *(f"{i}/{i}.vtp" for i in ids)):
        if (output/name).exists():
            parser.error(f"Existing reconstruction artifact at {output/name}; use a fresh output directory")
    reports = [reconstruct(i,source,output,settings,args.regenerated.resolve()) for i in ids]
    (output/"validation").mkdir(exist_ok=True)
    write_json(output/"validation/reconstruction_report.json",reports)
    summary(output,reports)
    if args.overview or args.all:
        (output/"overview").mkdir(exist_ok=True)
        sheet = output/"overview/v01_v12_overview.png"
        sheets(sheet,[(r["case"].upper()+" · "+r["status"],r["image"]) for r in reports],4,settings["resolution"])
        verify_image(sheet,settings["resolution"])
    for r in reports:
        print(r["case"],r["status"],flush=True)
    return int(any(r["status"]=="BLOCKED" for r in reports))


if __name__=="__main__":
    raise SystemExit(main())
