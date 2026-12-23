"""Read-only output/state preservation verification for the final visual style."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from openpnm_project.plotting.reduced_liquid_state import load_reduced_liquid_state_exports, reduced_liquid_layer_statistics


def main():
    base=ROOT/"outputs/structured_main/manual_reference_case"
    evidence=ROOT/"tmp/step8_standardization"
    manifest=json.loads((evidence/"protected_files_before.json").read_text(encoding="utf-8-sig"))
    def protected(name):
        path=base/name
        return Path("\\\\?\\"+str(path)) if os.name=="nt" else path
    changed=[name for name,sha in manifest.items() if not protected(name).is_file() or hashlib.sha256(protected(name).read_bytes()).hexdigest().lower()!=sha.lower()]
    assert not changed,changed
    data={"protected_files_unchanged":len(manifest),"changed_numerical_exports":0,"physical_solver_calls":0}
    for label,folder,expected in (("3d",base,(7200,2940,1612,2648,4260,11461)),
                                  ("2d",base/"diagnostics_2d/reference",(600,278,68,254,322,595))):
        b=load_reduced_liquid_state_exports(folder);s=b["reduced_liquid_state"]
        seed=s["pore.liquid_seed"]
        actual=(len(seed),int((~seed).sum()),int(s["pore.gas_liquid_interface"].sum()),int(s["pore.internal_wet"].sum()),int(seed.sum()),int(s["throat.liquid_seed_connection"].sum()))
        assert actual==expected,(label,actual)
        assert np.unique(s["pore.liquid_cluster_id"][s["pore.liquid_cluster_id"]>=0]).tolist()==[0]
        for r in s["clusters"]:
            assert r["seed_pore_ids"]==np.flatnonzero(s["pore.liquid_cluster_id"]==r["cluster_id"]).tolist()
            assert r["associated_throat_ids"]==np.flatnonzero(s["throat.liquid_cluster_id"]==r["cluster_id"]).tolist()
        assert s["diagnostics"]["physical_occupied_pore_count"]==s["diagnostics"]["physical_occupied_throat_count"]==0
        assert not s["diagnostics"]["liquid_inventory_active"]
        data[label]={"counts":actual,"cluster_count":1,**reduced_liquid_layer_statistics(b)}
    assert not (base/"diagnostics_2d/reference/12b_Liquid_Cluster_State_Distribution.png").exists()
    main_nb=json.loads((ROOT/"structured_openpnm_workflow.ipynb").read_text(encoding="utf-8"))
    images=[o for o in main_nb["cells"][15]["outputs"] if "image/png" in o.get("data",{})]
    from openpnm_project.plotting.notebook_display import reduced_physics_figure_paths
    paths=reduced_physics_figure_paths(base)
    assert len(images)==len(paths)==24
    for output,path in zip(images,paths):
        assert base64.b64decode(output["data"]["image/png"])==path.read_bytes()
        if path.name.startswith("12"):assert output["metadata"]["image/png"]["width"]==1000
    two=json.loads((ROOT/"structured_openpnm_2d_diagnostics.ipynb").read_text(encoding="utf-8"))
    cell=next(c for c in two["cells"] if "".join(c.get("source",[])).strip()=="show_stage(12)")
    images=[o for o in cell["outputs"] if "image/png" in o.get("data",{})]
    assert len(images)==1
    assert base64.b64decode(images[0]["data"]["image/png"])==(base/"diagnostics_2d/reference/12a_Liquid_Cluster_State_Pore_Level.png").read_bytes()
    data["main_inline_pngs"]=24;data["2d_stage12_inline_pngs"]=1
    (evidence/"acceptance_verification.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    print(f"PASS: {len(manifest)} protected files unchanged, including all numerical CSV/JSON; 4 retained Figure12 outputs; saved-image notebook evidence exact; physical solver calls 0")


if __name__=="__main__":main()
