"""Refresh G2d figures 1–5 from saved fields, without solving physics."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .bpp_microgroove_g2d import FIGURES, plot_g2d
from .bpp_microgroove_g2d_spatial_rh import DEFAULT_SOURCE


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refresh(source=DEFAULT_SOURCE):
    source=Path(source).resolve()
    paths={name:source/f"{name}_coupled_dry_solution.npz" for name in ("C0_Flat","C3_Open50")}
    csv_path=source/"g2d_RH_decomposition.csv"
    inputs=[*paths.values(),csv_path,source/"g2d_verification.json"]
    before={str(path):_hash(path) for path in inputs}
    results={}
    for name,path in paths.items():
        with np.load(path,allow_pickle=False) as saved:
            metadata=json.loads(saved["metadata_json"].item())
            arrays={key:saved[key].copy() for key in saved.files if key != "metadata_json"}
        results[name]={"name":name,"arrays":arrays,"metadata":{"vapor":metadata["vapor"]}}
    flat=results["C0_Flat"]["arrays"];grooved=results["C3_Open50"]["arrays"]
    for key in ("coords","pore_diameter_m","pore_volume_m3"):
        if not np.array_equal(flat[key][flat["pore_gdl"]],grooved[key][grooved["pore_gdl"]]):
            raise ValueError(f"GDL {key} differs between cases")
    with csv_path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if [int(row["pore_id"]) for row in rows] != list(range(len(flat["coords"]))):
        raise ValueError("Decomposition CSV does not match saved GDL indices")
    fields=("delta_RH_total","delta_RH_composition_associated","delta_RH_temperature_associated","decomposition_residual")
    decomposition={key:np.array([float(row[key]) for row in rows]) for key in fields}
    if not np.allclose(decomposition["delta_RH_total"],grooved["relative_humidity"][grooved["pore_gdl"]]-flat["relative_humidity"],rtol=1e-9,atol=1e-10):
        raise ValueError("Saved RH decomposition does not match the frozen fields")
    decomposition["max_absolute_residual"]=float(np.max(np.abs(decomposition["decomposition_residual"])))
    experiment={"results":results,"decomposition":decomposition}
    backup=source/"figure_backup_before_physical_pores"
    targets=[*FIGURES[:5],"03a_flat_vs_grooved_temperature.png"]
    with tempfile.TemporaryDirectory(prefix="g2d_plot_") as tmp:
        generated=plot_g2d(experiment,Path(tmp),spatial_only=True)
        if {p.name for p in generated} != set(targets):
            raise ValueError("Unexpected figure list")
        if before != {str(path):_hash(path) for path in inputs}:
            raise RuntimeError("A source file changed while plotting")
        backup.mkdir(exist_ok=True)
        for name in targets:
            old=source/name
            if old.exists() and not (backup/name).exists():
                shutil.copy2(old,backup/name)
        for name in targets:
            shutil.copy2(Path(tmp)/name,source/name)
    manifest={"inputs_sha256":before,"figures":targets,"backup":str(backup),
              "solver_calls":0,"3D_markers":"area proportional to physical diameter squared; not true-scale spheres",
              "2D_pores":"circles with radii in micrometre data coordinates"}
    (backup/"physical_pore_refresh_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return [source/name for name in targets]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-once",action="store_true")
    args=parser.parse_args()
    if not args.run_once:
        parser.print_help();return
    for path in refresh(): print(path)


if __name__ == "__main__":
    main()
