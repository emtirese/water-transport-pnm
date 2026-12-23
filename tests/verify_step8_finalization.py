"""Export/notebook/integrity acceptance checks, without physical solver calls."""
import ast
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from openpnm_project.plotting.reduced_liquid_state import load_reduced_liquid_state_exports, reduced_liquid_layer_statistics


def main():
    dest=ROOT/"tmp/step8_finalization"
    base=ROOT/"outputs/structured_main/manual_reference_case"
    checks={}
    # Read-only verification: visualization must not rewrite numerical exports.
    for name,folder,snapshot in (
        ("3d",base,ROOT/"tmp/step8_evidence/after/3d/manual_reference_case/config_snapshot.json"),
        ("2d",base/"diagnostics_2d/reference",ROOT/"tmp/step8_evidence/after/2d/reference/config_snapshot.json"),
    ):
        path=folder/"reduced_liquid_cluster_state_summary.json"
        summary=json.loads(path.read_text(encoding="utf-8"))
        config=json.loads(snapshot.read_text(encoding="utf-8"))
        digest=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(",", ":"),default=str).encode()).hexdigest()
        assert digest==summary["provenance"]["resolved_configuration_sha256"],name+" snapshot hash mismatch"
        assert Path(summary["provenance"]["resolved_configuration_snapshot_path"]) == snapshot
        b=load_reduced_liquid_state_exports(folder); state=b["reduced_liquid_state"]
        for record in summary["clusters"]:
            cid=record["cluster_id"]
            assert record["seed_pore_ids"]==np.flatnonzero(state["pore.liquid_cluster_id"]==cid).tolist()
            assert record["associated_throat_ids"]==np.flatnonzero(state["throat.liquid_cluster_id"]==cid).tolist()
        assert summary["seed_count"]==int(state["pore.liquid_seed"].sum())
        assert summary["seed_connection_throat_count"]==int(state["throat.liquid_seed_connection"].sum())
        assert summary["physical_occupied_pore_count"]==summary["physical_occupied_throat_count"]==0
        assert not summary["liquid_inventory_active"]
        checks[name]={"seed_count":summary["seed_count"],"cluster_sizes":summary["cluster_sizes"],
                      "export_consistency":"PASS",**reduced_liquid_layer_statistics(b)}
    manifest=json.loads((dest/"protected_files_before.json").read_text(encoding="utf-8-sig"))
    def protected_path(name):
        path=base/name
        # PowerShell can enumerate/hash historical paths longer than MAX_PATH.
        # Use the Windows extended-length read API rather than misreporting
        # those existing protected files as missing in Python.
        return Path("\\\\?\\"+str(path)) if os.name=="nt" else path
    changed=[name for name,sha in manifest.items() if not protected_path(name).is_file() or hashlib.sha256(protected_path(name).read_bytes()).hexdigest().lower()!=sha.lower()]
    assert not changed,changed
    checks["protected_files_unchanged"]=len(manifest)
    statepath="openpnm_project/steps/reduced_liquid_state.py"
    old=subprocess.check_output(["git","show",f"90477c5:{statepath}"],cwd=ROOT).decode()
    new=(ROOT/statepath).read_text(encoding="utf-8")
    def initializer(source):return ast.dump(next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=="initialize_reduced_liquid_state"))
    assert initializer(old)==initializer(new)
    checks["accepted_topology_initializer_ast_unchanged"]=True
    notebook=json.loads((ROOT/"structured_openpnm_workflow.ipynb").read_text(encoding="utf-8"))
    evidence=json.loads((dest/"notebook_verification.json").read_text())
    paths=[Path(evidence["output_dir"])/"physics"/name for name in evidence["numbered_physics_files"]]
    images=[o["data"]["image/png"] for o in notebook["cells"][15]["outputs"] if "image/png" in o.get("data",{})]
    assert len(images)==len(paths)==24
    for image,path in zip(images,paths):assert base64.b64decode(image)==path.read_bytes(),path
    assert set(p.name for p in paths if p.name.startswith("12"))=={"12a_Liquid_Cluster_State_Pore_Level.png","12b_Liquid_Cluster_State_Overview.png","12c_Through_Plane_Seed_Distribution.png"}
    assert not list((Path(evidence["output_dir"])/"physics").glob("12*Interfacial*"))
    checks["main_inline_images_match_saved_png_bytes"]=24
    two=json.loads((ROOT/"structured_openpnm_2d_diagnostics.ipynb").read_text(encoding="utf-8"))
    cell=next(c for c in two["cells"] if "".join(c.get("source",[])).strip()=="show_stage(12)")
    images=[o["data"]["image/png"] for o in cell["outputs"] if "image/png" in o.get("data",{})]
    paths=sorted((base/"diagnostics_2d/reference").glob("12*.png"))
    assert len(images)==len(paths)==1
    for image,path in zip(images,paths):assert base64.b64decode(image)==path.read_bytes(),path
    checks["2d_inline_images_match_saved_png_bytes"]=1
    checks["normal_workflow_solver_calls"]=evidence["solver_calls"]
    checks["postprocessing_solver_calls"]=0
    (dest/"acceptance_verification.json").write_text(json.dumps(checks,indent=2))
    print("PASS: metadata, CSV/JSON, topology, protected files, fresh numbering and actual notebook image bytes")
    print("Historical files unchanged:",len(manifest))


if __name__=="__main__":main()
