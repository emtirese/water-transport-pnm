"""Audit Step 12d inputs and write only the Step 10 evidence namespace."""
import sys

from step12c_baseline import ROOT, REFERENCES, read, sha, write
sys.path.insert(0,str(ROOT))

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step12d import FOLDER


DEST = ROOT/"tmp/step10abc"


def audit():
    manifest = read(ROOT/"tmp/step12d/reproducibility_manifest.json")["files"]
    snapshots = {name:sha(ROOT/name) for name in manifest}
    assert snapshots==manifest, [name for name in manifest if snapshots[name]!=manifest[name]]
    accepted = read(ROOT/"tmp/step12d/final_acceptance.json")
    assert accepted["status"]=="PASS" and accepted["tests"]["passed"]==122
    refs = {}
    for dim,folder in REFERENCES.items():
        current = read(ROOT/f"tmp/step12d/{dim}_reference.json")
        with d.reference_session(folder) as (inputs,root):
            parent = d.load_checkpoint(folder/d.FOLDER/"event_0001.json",inputs,root)
            for ev in current["events"]:
                path = ROOT/ev["path"]
                assert path.parent.name==FOLDER and sha(path)==ev["sha256"]
                parent = d.load_checkpoint(path,inputs,root,parent=parent)
            rows = parent["rate"]["budget"]["records"]
            refs[dim] = {"checkpoint":str(path),"sha256":sha(path),"anchor":parent["anchor"],
                         "digest":d._digest(parent),"rate_fingerprint":parent["rate"]["fingerprint"],
                         "state_revision":parent["state"]["revision"],"elapsed_s":parent["state"]["elapsed_time_s"],
                         "owner_count":parent["state"]["physical_cluster_count"],"pending_count":len(parent["pending"]),
                         "total_liquid_m3":parent["state"]["inventory_audit"]["total_liquid_volume_m3"],
                         "negative_owner_rates":[r for r in rows if r["net_mol_per_s"]<0],
                         "meaningful_negative":[r["identity_id"] for r in rows if r["tendency"]=="negative"],
                         "last_event":[r["index"] for r in parent["transition"]["ledger"] if r["limiting"]]}
    return {"reference":refs,"protected":snapshots,"step12d_scoped_tests":accepted["tests"]}


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    evidence = audit()
    write(DEST/"entry.json",evidence)
    for dim,ref in evidence["reference"].items():
        print(dim,ref["elapsed_s"],ref["total_liquid_m3"],ref["meaningful_negative"],flush=True)

