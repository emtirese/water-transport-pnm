"""Reference-style physical GDL pore sections from saved G2d data only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np

from .shared_field_style import (
    RH_SUPERSATURATED_COLOR, SEQUENTIAL_BLUE_RED,
    _add_physical_pore_circles, _relative_humidity_colorbar_mappable,
)
from .bpp_microgroove_g2d_spatial_rh import DEFAULT_SOURCE, sha256

CASES = ("C0_Flat", "C1_BlockedGas", "C2_Open25", "C3_Open50", "C4_Open100")
FIELDS = (("fourier_temperature_K", "Temperature [K]", "temperature"),
          ("h2o_mole_fraction", "Water vapor mole fraction [-]", "vapor"),
          ("relative_humidity", "Relative humidity [-]", "rh"))


def selected_slice(case, x_target_um=90.0):
    coords = np.asarray(case["coords"], float) * 1e6
    xs = np.unique(coords[:, 0])
    x = xs[np.argmin(np.abs(xs - x_target_um))]
    mask = np.isclose(coords[:, 0], x, rtol=0, atol=1e-7)
    return coords, mask, float(x)


def make_views(source=DEFAULT_SOURCE, output=None):
    source = Path(source).resolve()
    output = Path(output).resolve() if output else source / "physical_pore_views"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    arrays = {}
    source_hashes = {}
    for name in CASES:
        path = source / f"{name}_coupled_dry_solution.npz"
        source_hashes[name] = sha256(path)
        with np.load(path, allow_pickle=False) as f:
            mask = f["pore_gdl"]
            arrays[name] = {k: f[k][mask].copy() for k in ("coords", "pore_diameter_m", "fourier_temperature_K", "h2o_mole_fraction", "relative_humidity")}
            arrays[name]["metadata"] = json.loads(f["metadata_json"].item())
        diam = arrays[name]["pore_diameter_m"]
        if not np.isfinite(diam).all() or np.any(diam <= 0):
            raise ValueError(f"Invalid pore diameters: {name}")
        if name != CASES[0]:
            for key in ("coords", "pore_diameter_m"):
                if not np.array_equal(arrays[name][key], arrays[CASES[0]][key]):
                    raise ValueError(f"GDL {key} differs in {name}")
    output.mkdir(parents=True, exist_ok=True)
    plots = []
    # Geometry colors follow physics/01_Model_Geometry_and_Boundary_Conditions.png.
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), layout="constrained")
    for ax, name in zip(axes, ("C0_Flat", "C3_Open50")):
        a=arrays[name]; xyz, mask, xpos=selected_slice(a); rib=a["metadata"]["vapor"].get("rib_y_bounds_m", [.00036,.00084]); y0,y1=np.asarray(rib)*1e6
        ax.add_patch(Rectangle((0,0),1200,320,facecolor="#c0dfb9",edgecolor="black"))
        for start,end in ((0,y0),(y1,1200)):
            ax.add_patch(Rectangle((start,320),end-start,100,facecolor="#9bcdf2",edgecolor="black"))
        ax.add_patch(Rectangle((y0,320),y1-y0,100,facecolor="#e8ac7e",edgecolor="black"))
        if name != "C0_Flat":
            ax.add_patch(Rectangle((y0,320),y1-y0,80,facecolor="white",edgecolor="#cf2525"))
        _add_physical_pore_circles(ax,xyz,a["pore_diameter_m"]*1e6,mask,facecolor="#3e443e",edgecolor="white")
        ax.set(xlim=(0,1200),ylim=(0,430),xlabel="y [µm]",ylabel="z [µm]",title=f"{name}: GDL section at x = {xpos:g} µm")
        ax.set_aspect("equal")
    fig.suptitle("Saved GDL pore diameters and groove section")
    path=output/"01_physical_pore_geometry_yz.png";fig.savefig(path,dpi=180);plt.close(fig);plots.append(path)
    for key,label,stem in FIELDS:
        fig, axes = plt.subplots(len(CASES), 1, figsize=(14, 12), layout="constrained", sharex=True)
        selected=[arrays[n][key][selected_slice(arrays[n])[1]] for n in CASES]
        vmin=min(float(v.min()) for v in selected); vmax=max(float(v.max()) for v in selected)
        if vmax <= vmin: vmax=vmin+1e-12
        for ax,name in zip(axes,CASES):
            a=arrays[name];xyz,mask,xpos=selected_slice(a);vals=a[key];diam=a["pore_diameter_m"]*1e6
            if key == "relative_humidity" and vmin < 1 < vmax:
                mappable=_relative_humidity_colorbar_mappable(vmin,vmax)
                artist=_add_physical_pore_circles(ax,xyz,diam,mask,values=vals,cmap=mappable.cmap,norm=mappable.norm)
            else:
                artist=_add_physical_pore_circles(ax,xyz,diam,mask,values=vals,cmap=SEQUENTIAL_BLUE_RED,norm=Normalize(vmin=vmin,vmax=vmax))
            for y in (360,840): ax.axvline(y,color="0.6",ls="--",lw=.7)
            ax.set(xlim=(0,1200),ylim=(0,320),ylabel="z [µm]",title=name)
            ax.set_aspect("equal")
        axes[-1].set_xlabel("y [µm] (channel | rib | channel)")
        fig.colorbar(artist,ax=axes,label=label,shrink=.8,
                     extend="max" if key == "relative_humidity" and vmax > 1.35 else "neither")
        fig.suptitle(f"G2d saved {label}: pore diameters in physical coordinates; x = {xpos:g} µm")
        path=output/f"02_{stem}_physical_pores_yz.png";fig.savefig(path,dpi=180);plt.close(fig);plots.append(path)
    for name in CASES:
        if sha256(source/f"{name}_coupled_dry_solution.npz") != source_hashes[name]:
            raise RuntimeError(f"Saved input changed: {name}")
    (output/"manifest.json").write_text(json.dumps({"source_sha256":source_hashes,"figures":[p.name for p in plots],"pore_size":"modeled pore diameter, data-coordinate circles", "RH_above_one_color":"graded pink to magenta", "physics_solver_calls":0},indent=2)+"\n",encoding="utf-8")
    return plots


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-once",action="store_true")
    args=parser.parse_args()
    if not args.run_once:
        parser.print_help();return
    for path in make_views(): print(path)


if __name__ == "__main__":
    main()
