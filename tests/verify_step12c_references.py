"""Exercise the local Level A entry point in 3D first, then in 2D."""
from contextlib import ExitStack
from pathlib import Path
import sys
import time
from unittest.mock import patch

from step12c_baseline import ROOT, DEST, REFERENCES, protection, write, sha
sys.path.insert(0,str(ROOT))

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import reduced_step12c as d


def verify(dim):
    start = time.perf_counter()
    folder = REFERENCES[dim]
    existing = set(op.Workspace())
    count = 0
    run = op.algorithms.FickianDiffusion.run

    def counted(self,*a,**kw):
        nonlocal count
        count += 1
        return run(self,*a,**kw)

    with ExitStack() as stack:
        stack.enter_context(patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError))
        stack.enter_context(patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError))
        stack.enter_context(patch.object(op.algorithms.FickianDiffusion,"run",counted))
        with d.reference_session(folder) as (inputs,parent):
            before = d._digest(parent)
            result = d.continue_growth_once(inputs,parent)
            assert d._digest(parent)==before
            if result["status"]=="blocked":
                write(DEST/f"{dim}_reference.json",d._pack({**result,"native_vapor_calls":count}))
                print(dim,result["reason"],result["evidence"],flush=True)
                return {"status":"blocked","reason":result["reason"]}
            child = result["checkpoint"]
            trace = child["transition"]
            assert count==trace["parent_fickian_solves"]+trace["child_fickian_solves"]
            # The payload is new and separately namespaced from upstream archives.
            path = d.save_checkpoint(folder/d.FOLDER/"event_0001.json",child)
            with patch.object(op.algorithms.FickianDiffusion,"run",side_effect=AssertionError):
                reloaded = d.load_checkpoint(path,inputs,parent)
                assert d._digest(reloaded)==d._digest(child)
                memory_next = d.next_operation(inputs,child)
                reload_next = d.next_operation(inputs,reloaded)
                assert d._digest(memory_next)==d._digest(reload_next)
            pvol,tvol = (child["state"][k] for k in ("pore.liquid_volume","throat.liquid_volume"))
            assert all(e["before_m3"]<=e["after_m3"]<=e["capacity_m3"] for e in trace["ledger"])
            post = child["rate"]["budget"]
            summary = {"status":"accepted","case":str(folder),"checkpoint":path.relative_to(ROOT).as_posix(),
                "sha256":sha(path),"root_provenance":child["anchor"],"parent_digest":child["parent_digest"],
                "state_revision":child["state"]["revision"],"rate_fingerprint":child["rate"]["fingerprint"],
                "elapsed_s":child["state"]["elapsed_time_s"],"before_s":trace["before_s"],
                "interval_s":trace["interval_s"],"stored_clock_increment_s":trace["elapsed_clock_increment_s"],
                "owners":child["state"]["physical_cluster_count"],"pending_count":len(child["pending"]),
                "claim_count":sum(len(e["claims"]) for e in child["pending"]),
                "full_pores":int(child["state"]["pore.full"].sum()),"wet_throats":int(np.count_nonzero(tvol)),
                "liquid_m3":child["state"]["inventory_audit"]["total_liquid_volume_m3"],
                "pore_liquid_m3":float(pvol.sum()),"throat_liquid_m3":float(tvol.sum()),
                "winners":[e for e in trace["ledger"] if e["limiting"]],"advanced_stages":len(trace["ledger"]),
                "throat_stages":[e for e in trace["ledger"] if e["element"]=="throat"],
                "conservation":trace["conservation"],"post_vapor_balance":post["vapor_balance"],
                "post_negative_owners":[r for r in post["records"] if r["net_mol_per_s"]<0],
                "full_full_gaps":trace["full_full_gaps"],"next_operation":reload_next,
                "same_memory_and_reload":True,"native_vapor_calls":count,"heat_calls":0,"ip_calls":0}
            if dim=="2d":
                p,t,i = 281,851,301
                summary["trace_301_851_281"] = {"source_owner":int(child["state"]["pore.liquid_owner_id"][i]),
                    "target_owner":int(child["state"]["pore.liquid_owner_id"][p]),
                    "target_parent_deficit_m3":float(parent["state"]["pore.liquid_capacity"][p]-parent["state"]["pore.liquid_volume"][p]),
                    "target_liquid_m3":float(pvol[p]),"throat_liquid_m3":float(tvol[t]),
                    "throat_remaining_m3":float(child["state"]["throat.liquid_capacity"][t]-tvol[t]),
                    "endpoint_contact":child["state"]["throat.endpoint_contact"][t].tolist(),
                    "gas_accessible":bool(child["state"]["throat.gas_accessible"][t])}
            write(DEST/f"{dim}_reference.json",d._pack(summary))
            print(dim,"accepted",summary["elapsed_s"],"liquid",summary["liquid_m3"],
                  "winners",[e["pore_id"] for e in summary["winners"]],
                  "next",reload_next["status"],reload_next.get("reason"),
                  "solves",count,"elapsed seconds",time.perf_counter()-start,flush=True)
    assert set(op.Workspace())==existing
    return {"status":"accepted","ref":dim}


if __name__=="__main__":
    dims = sys.argv[1:] or ["3d","2d"]
    if dims != ["3d","2d"]:
        raise SystemExit("Verify the 3D reference before the 2D reference")
    three = verify("3d")
    if three["status"]!="accepted":
        raise SystemExit("3D gate failed")
    two = verify("2d")
    print("Protected",protection(),"files")
    sys.exit(0 if two["status"]=="accepted" else 1)

