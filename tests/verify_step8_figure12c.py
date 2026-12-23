"""Exact preservation of all files preceding Figure 12c; no physical solves."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from openpnm_project.plotting.reduced_liquid_state import load_reduced_liquid_state_exports, through_plane_seed_distribution_data
from openpnm_project.plotting.notebook_display import reduced_physics_figure_paths

def main():
    folder=ROOT/"tmp/step8_figure12c";base=ROOT/"outputs/structured_main/manual_reference_case"
    manifest=json.loads((folder/"protected_files_before.json").read_text(encoding="utf-8-sig"))
    def path(name):
        p=base/name
        return Path("\\\\?\\"+str(p)) if os.name=="nt" else p
    changed=[name for name,sha in manifest.items() if not path(name).is_file() or hashlib.sha256(path(name).read_bytes()).hexdigest().lower()!=sha.lower()]
    assert not changed,changed
    files=reduced_physics_figure_paths(base)
    assert len(files)==24
    assert [f.name[:3] for f in files[-3:]]==["12a","12b","12c"]
    notebook=json.loads((ROOT/"structured_openpnm_workflow.ipynb").read_text(encoding="utf-8"))
    images=[o for o in notebook["cells"][15]["outputs"] if "image/png" in o.get("data",{})]
    assert len(images)==24
    for image,p in zip(images,files):assert base64.b64decode(image["data"]["image/png"])==p.read_bytes()
    two=base/"diagnostics_2d/reference"
    assert [p.name for p in two.glob("12*.png")]==["12a_Liquid_Cluster_State_Pore_Level.png"]
    data={"protected_files_unchanged":len(manifest),"main_inline_images":24,"2d_stage12_images":1,
          "physical_solver_calls":0,"layers":through_plane_seed_distribution_data(load_reduced_liquid_state_exports(base))}
    (folder/"acceptance_verification.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    print(f"PASS: {len(manifest)} existing files unchanged (including 12a/b, 2D 12a and all numerical exports); main display 24 images; physical solver calls 0")
if __name__=="__main__":main()
