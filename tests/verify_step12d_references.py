"""Exercise bounded Step 12d continuations and readback on local references."""
import sys
from unittest.mock import patch

from step12c_baseline import ROOT, REFERENCES, read, write, sha
sys.path.insert(0,str(ROOT))

import numpy as np
import openpnm as op

from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step12d import FOLDER, continue_competition_once
from openpnm_project.steps import reduced_cluster_mass_balance as mb
from openpnm_project.steps.reduced_physical_liquid_state import STEP9A_TOL


DEST = ROOT/"tmp/step12d"
LIMIT = 2


def compare(left,right):
    assert left["status"]==right["status"]
    if left["status"]=="blocked":
        assert left["reason"]==right["reason"]
        return {"blocked_reason":left["reason"]}
    a,b = (x["checkpoint"] for x in (left,right))
    for k in ("pore.liquid_owner_id","throat.liquid_owner_id","throat.endpoint_contact",
              "pore.full","throat.full","throat.gas_accessible"):
        np.testing.assert_array_equal(a["state"][k],b["state"][k])
    for key in ("pore.liquid_volume","throat.liquid_volume"):
        np.testing.assert_allclose(a["state"][key],b["state"][key],rtol=STEP9A_TOL.rate_relative,atol=0.)
    ta,tb = (x["transition"] for x in (a,b))
    np.testing.assert_allclose([ta["interval_s"],ta["after_s"]],[tb["interval_s"],tb["after_s"]],
                               rtol=STEP9A_TOL.rate_relative,atol=0.)
    basics = ("owner_id","element","index","limiting")
    assert [tuple(row[k] for k in basics) for row in ta["ledger"]]==[tuple(row[k] for k in basics) for row in tb["ledger"]]
    pending_fields = ("owner_id","source_pore_id","target_pore_id","candidate_throat_id","stage","status")
    assert [tuple(e[k] for k in pending_fields) for e in a["pending"]]==[
        tuple(e[k] for k in pending_fields) for e in b["pending"]]
    for key in ("contacts","owner_lineage","owner_remap"):
        assert ta[key]==tb[key]
    # Event IDs bind exact state revisions, so compare the decision semantics.
    for key in ("competition_claim_decisions","contact_claim_decisions"):
        cols = ("owner_id","reason","resources")
        assert [tuple(r[k] for k in cols) for r in ta[key]]==[tuple(r[k] for k in cols) for r in tb[key]]
    x,y = (q["rate"]["vapor"][mb.X] for q in (a,b))
    sx,sy = (q["rate"]["vapor"][mb.RATE] for q in (a,b))
    tol = max(q["rate"]["budget"]["vapor_balance"]["tolerance_mol_per_s"] for q in (a,b))
    np.testing.assert_allclose(x,y,rtol=0.,atol=STEP9A_TOL.potential_absolute)
    np.testing.assert_allclose(sx,sy,rtol=STEP9A_TOL.rate_relative,atol=tol)
    return {"potential_max_abs_delta":float(np.max(np.abs(x-y))),
            "interface_rate_max_abs_delta_mol_per_s":float(np.max(np.abs(sx-sy))),
            "interval_delta_s":ta["interval_s"]-tb["interval_s"]}


def verify(dim, folder):
    original = op.algorithms.FickianDiffusion.run
    native = 0

    def counted(self,*args,**kwargs):
        nonlocal native
        native += 1
        return original(self,*args,**kwargs)

    archived = folder/d.FOLDER/"event_0001.json"
    initial_file = sha(archived)
    acceptance = read(ROOT/"tmp/step12c/final_acceptance.json")["references"][dim]
    assert initial_file==acceptance["checkpoint_sha256"]
    records = []
    with patch.object(op.algorithms.FickianDiffusion,"run",counted), \
         patch.object(op.algorithms.FourierConduction,"run",side_effect=AssertionError), \
         patch.object(op.algorithms.InvasionPercolation,"run",side_effect=AssertionError):
        with d.reference_session(folder) as (inputs, root):
            accepted = d.load_checkpoint(archived, inputs, root)
            upstream = read(ROOT/f"tmp/step12c/{dim}_reference.json")
            initial = {"file":str(archived),"sha256":initial_file,"digest":d._digest(accepted),
                "state_revision":accepted["state"]["revision"],"rate_fingerprint":accepted["rate"]["fingerprint"],
                "elapsed_s":accepted["state"]["elapsed_time_s"],"owners":accepted["state"]["physical_cluster_count"],
                "liquid_m3":accepted["state"]["inventory_audit"]["total_liquid_volume_m3"],
                "pending_events":len(accepted["pending"]),"last_completed":[r["pore_id"] for r in accepted["transition"]["ledger"] if r["limiting"]]}
            for key,expected in (("elapsed_s",upstream["elapsed_s"]),("owners",upstream["owners"]),
                                  ("liquid_m3",upstream["liquid_m3"]),("pending_events",upstream["pending_count"])):
                assert initial[key]==expected
            memory = accepted
            reloaded = accepted
            stop = "configured_verification_event_limit"
            for index in range(LIMIT):
                before = native
                a = continue_competition_once(inputs,memory)
                next_native = native-before
                b = continue_competition_once(inputs,reloaded)
                same = compare(a,b)
                if b["status"]=="blocked":
                    assert d._digest(reloaded)==b["parent_digest"]
                    stop = b["reason"]
                    records.append({"status":"blocked","native_calls":next_native,"replay_calls":native-before-next_native,
                                    "event":b,"replay":same})
                    break
                child = b["checkpoint"]
                trace = child["transition"]
                path = folder/FOLDER/f"event_{child['sequence']:04}.json"
                if path.exists():
                    archived_child = d.load_checkpoint(path,inputs,root,parent=reloaded)
                    compare(b,{"status":"accepted","checkpoint":archived_child})
                    child = archived_child
                else:
                    d.save_checkpoint(path,child)
                saved = d.load_checkpoint(path,inputs,root,parent=reloaded)
                assert d._digest(saved)==d._digest(child)
                memory,reloaded = a["checkpoint"],saved
                balance = child["rate"]["budget"]["vapor_balance"]
                for key in ("vapor_residual_mol_per_s","eq18_residual_mol_per_s"):
                    assert abs(balance[key])<=balance["tolerance_mol_per_s"]
                storage = trace["conservation"]
                assert abs(storage["storage_residual_m3"])<=storage["storage_bound_m3"]
                claims = [(r["kind"],r["id"]) for event in child["pending"] for r in event["claims"]]
                assert len(claims)==len(set(claims))
                records.append({"status":"accepted","path":path.relative_to(ROOT).as_posix(),"sha256":sha(path),
                    "elapsed_s":trace["after_s"],"dt_s":trace["interval_s"],"native_calls":next_native,
                    "replay_calls":native-before-next_native,"claims":len(claims),
                    "winners":[r for r in trace["ledger"] if r["limiting"]],
                    "inventory_m3":child["state"]["inventory_audit"]["total_liquid_volume_m3"],
                    "owners":child["state"]["physical_cluster_count"], "post_rate_fingerprint":child["rate"]["fingerprint"],
                    "owner_net_rates":child["rate"]["budget"]["records"],
                    "local_interface_rates":[{"pore":int(p),"rate_mol_per_s":float(child["rate"]["vapor"][mb.RATE][p])}
                                             for p in np.flatnonzero(child["rate"]["vapor"][mb.ACTIVE])],
                    "conservation":storage,"balance":balance,"contacts":trace["contacts"],
                    "claim_decisions":trace["competition_claim_decisions"]+trace["contact_claim_decisions"],
                    "gaps":trace["full_full_gaps"],"replay":same})
                print(dim,index+1,records[-1]["elapsed_s"],[r["index"] for r in records[-1]["winners"]],
                      len(records[-1]["claim_decisions"]),len(records[-1]["contacts"]),flush=True)
    assert sha(archived)==initial_file
    summary = {"archived_parent":initial,"events":records,"stop":stop,"native_vapor_calls":native,
               "heat_calls":0,"ip_calls":0,"bounded_events":LIMIT}
    write(DEST/f"{dim}_reference.json",d._pack(summary))
    print(dim,stop,"total native calls",native,flush=True)
    return summary


if __name__=="__main__":
    for dim,folder in REFERENCES.items():
        verify(dim,folder)

