"""Prepare and apply requested RH figures exclusively from saved numeric data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

from .bpp_microgroove_g2d import plot_g2d
from .bpp_microgroove_g2d_spatial_rh import DEFAULT_SOURCE
from .main_figures import (_relative_humidity_colorbar_mappable,
                           _relative_humidity_colorbar_ticks, SEQUENTIAL_BLUE_RED)

ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT / "outputs/structured_main/manual_reference_case"
DEST = DEFAULT_SOURCE / "rh_colormap_revision"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    if (DEST / "revision_manifest.json").exists():
        raise FileExistsError(f"Revision directory already contains files: {DEST}")
    casepaths={name:DEFAULT_SOURCE/f"{name}_coupled_dry_solution.npz" for name in ("C0_Flat","C3_Open50")}
    production=CASE/"diagnostic_fields.npz"
    numerical=[*casepaths.values(),production,CASE/"fig8_final_fields.vtk",DEFAULT_SOURCE/"g2d_RH_decomposition.csv",DEFAULT_SOURCE/"g2d_verification.json"]
    old_g2d={p.name:digest(p) for p in DEFAULT_SOURCE.glob("*.png")}
    old_physics={p.name:digest(p) for p in (CASE/"physics").glob("*.png")}
    hashes={str(p):digest(p) for p in numerical}
    reference=json.loads((CASE/"restored_figure_manifest.json").read_text())
    config=reference["physics_color_ranges"]["relative_humidity_final"]
    results={}
    for name,path in casepaths.items():
        with np.load(path,allow_pickle=False) as saved:
            meta=json.loads(saved["metadata_json"].item())
            arrays={key:saved[key].copy() for key in saved.files if key!="metadata_json"}
        results[name]={"name":name,"arrays":arrays,"metadata":{"vapor":meta["vapor"]}}
    with (DEFAULT_SOURCE/"g2d_RH_decomposition.csv").open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    keys=("delta_RH_total","delta_RH_composition_associated","delta_RH_temperature_associated","decomposition_residual")
    decomposition={k:np.array([float(r[k]) for r in rows]) for k in keys}
    decomposition["max_absolute_residual"]=float(np.max(np.abs(decomposition["decomposition_residual"])))
    with np.load(production,allow_pickle=False) as f:
        ix=f["Ix"]; mask=ix == (int(ix.max())+1)//2
        y=f["y_user"][mask]*1e6;z=f["z_user"][mask]*1e6; rh=f["post_eq17_relative_humidity"][mask].copy()
    if len(rh)!=240 or not np.isclose(rh.min(),config["actual_min"],atol=1e-14) or not np.isclose(rh.max(),config["actual_max"],atol=1e-14):
        raise ValueError("Saved post-Eq17 field does not match the original production figure provenance")
    if reference["physics_field_provenance"]["relative_humidity_final"] != "latent_corrected.relative_humidity (RH_eq^(1))":
        raise ValueError("Original figure provenance is not the final RH field")
    print("Verified final RH: central slice min/max",rh.min(),rh.max())
    DEST.mkdir(parents=True,exist_ok=True)
    for name in ("10a_Relative_Humidity_final.png","10b_Relative_Humidity_final.png"):
        if not (DEST/("original_"+name)).exists():
            shutil.copy2(CASE/"physics"/name,DEST/("original_"+name))
    with tempfile.TemporaryDirectory(prefix="g2d_rh_revision_") as temp:
        figs=plot_g2d({"results":results,"decomposition":decomposition},Path(temp),spatial_only=True)
        candidate=next(p for p in figs if p.name=="03_flat_vs_grooved_RH_xy.png")
        shutil.copy2(candidate,DEST/candidate.name)
    # Original 10b used griddata(method='linear'), 400×104 points. Use the
    # recorded pore-centre domain and a fixed colorbar mapping, not PNG pixels.
    expected=reference["physics_color_ranges"]["relative_humidity_final_interpolated"]
    ya,yb,za,zb=expected["yz_extent_um"]
    gy=np.linspace(ya,yb,expected["grid_ny"]);gz=np.linspace(za,zb,expected["grid_nz"])
    yy,zz=np.meshgrid(gy,gz);field=griddata(np.column_stack((y,z)),rh,(yy,zz),method="linear")
    if not np.isclose(np.nanmin(field),expected["interpolated_actual_min"],atol=1e-12) or not np.isclose(np.nanmax(field),expected["interpolated_actual_max"],atol=1e-12):
        raise ValueError(f"Reconstructed interpolation range does not match saved figure manifest: {np.nanmin(field)}, {np.nanmax(field)}")
    mappable=_relative_humidity_colorbar_mappable(float(rh.min()),float(rh.max()))
    fig,ax=plt.subplots(figsize=(8.4,5.2));fig.subplots_adjust(left=.10,right=.80,bottom=.12,top=.90)
    im=ax.pcolormesh(yy,zz,field,cmap=mappable.cmap,norm=mappable.norm,shading="auto")
    ax.set(xlim=(-20.6,1220.6),ylim=(-1,321),xlabel="y [µm] (channel | rib | channel)",ylabel="z [µm] (CL/GDL to channel)",title="Final Relative Humidity\nInterpolated visualization")
    ax.set_aspect("equal")
    for boundary in (360,840):ax.axvline(boundary,color="0.65",ls="--",lw=.7,alpha=.8,zorder=0)
    from .main_figures import _add_matched_scalar_colorbar
    cb=_add_matched_scalar_colorbar(fig,ax,im,"Relative humidity [-]",extend="max" if rh.max()>1.35 else "neither")
    cb.set_ticks(_relative_humidity_colorbar_ticks(float(rh.min()),float(rh.max()),cb.get_ticks()))
    fig.savefig(DEST/"preview_10b_Relative_Humidity_final.png",dpi=180);plt.close(fig)
    gdlrh=np.concatenate([r["arrays"]["relative_humidity"] for r in results.values()])
    samples=[.80,.85,.90,.95,.99,.999999]
    color_info={}
    for label,low in (("production",float(rh.min())),("g2d",float(gdlrh.min()))):
        old=SEQUENTIAL_BLUE_RED(np.clip((np.array(samples)-low)/(1-low),0,1))
        new=_relative_humidity_colorbar_mappable(low,1.35).to_rgba(samples)
        if not np.allclose(old,new,atol=1e-14,rtol=0):raise ValueError("Sub-saturation color mapping changed")
        color_info[label]={str(v):list(map(float,c)) for v,c in zip(samples,old)}
    if hashes != {str(p):digest(p) for p in numerical}:raise RuntimeError("Numerical input changed")
    report={"status":"preview_ready","numerical_sha256_before":hashes,"original_g2d_png_sha256":old_g2d,
            "original_physics_png_sha256":old_physics,"sub_saturation_original_rgba":color_info,
            "production_final_RH_source":"diagnostic_fields.npz:post_eq17_relative_humidity; central Ix=15; matches latent_corrected provenance and original manifest",
            "production_10a_status":"not regenerated: original 7200-pore diameter field is not present in saved diagnostic NPZ or VTK; no geometry reconstruction permitted",
            "production_10b_status":"preview generated from saved final RH and original recorded interpolation",
            "RH_display_upper":1.35,"RH_above_display_upper":"colorbar extend marker; values above 1.35 use over color",
            "solver_calls":0}
    (DEST/"revision_manifest.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    return DEST


def apply_preview():
    report_path=DEST/"revision_manifest.json";report=json.loads(report_path.read_text(encoding="utf-8"))
    original=CASE/"physics/10b_Relative_Humidity_final.png";preview=DEST/"preview_10b_Relative_Humidity_final.png"
    if digest(original)!=report["original_physics_png_sha256"][original.name]:raise ValueError("Production 10b changed since backup")
    if any(digest(Path(p))!=h for p,h in report["numerical_sha256_before"].items()):raise ValueError("Numerical input changed")
    shutil.copy2(preview,original)
    report["production_10b_status"]="replaced with inspected saved-field preview"
    report["production_10b_revised_sha256"]=digest(original)
    report["status"]="complete_with_10a_blocked_missing_saved_diameters"
    report_path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepare",action="store_true");p.add_argument("--apply-production-10b",action="store_true")
    args=p.parse_args()
    if args.prepare:print(prepare())
    elif args.apply_production_10b:apply_preview();print("Applied production 10b preview")
    else:p.print_help()


if __name__ == "__main__":main()
