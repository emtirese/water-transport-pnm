"""One fixed-temperature negative-rate event using the Step 12 restart format."""
import numpy as np

from . import reduced_step12c as d
from ..steps.reduced_growth_continuation import GrowthBlocked
from ..steps.reduced_retraction import Drainage, reconstruct_retraction, withdraw_scratch

FOLDER = "step10abc_retraction"


def continue_retraction_once(inputs, checkpoint, *, drainage=Drainage()):
    digest = d._digest(checkpoint)
    event = None
    state = checkpoint["state"]
    network,cap = inputs["network"],inputs["capillary"]
    try:
        state,pending,rate = d._refresh(inputs,state,checkpoint["pending"],digest)
        event = withdraw_scratch(network=network,state=state,capillary=cap,drainage=drainage,
                                dry_conductance=inputs["vapor"][d.mb.G],**d._rate_inputs(inputs,rate))
        child,next_pending,cancelled,topology = reconstruct_retraction(network,cap,state,pending,event)
        child,next_pending,post = d._refresh(inputs,child,next_pending,digest)
    except ValueError as exc:
        return {"status":"blocked","reason":exc.reason if isinstance(exc,GrowthBlocked) else "invalid_trial_state",
                "evidence":exc.evidence if isinstance(exc,GrowthBlocked) else {"message":str(exc)},
                "parent_digest":digest,"committed_time_s":checkpoint["state"]["elapsed_time_s"],
                "rejected_ledger":None if event is None else event["ledger"]}
    trace = {k:v for k,v in event.items() if k!="inventories"}
    trace.update(kind="liquid_retraction_v1",**topology,invalidated_claims=cancelled,
                 parent_eq18_records=rate["budget"]["records"],
                 parent_fickian_solves=rate["fickian_solves"],child_fickian_solves=post["fickian_solves"])
    return {"status":"accepted","checkpoint":{"schema":d.SCHEMA,"anchor":checkpoint["anchor"],
            "sequence":checkpoint["sequence"]+1,"parent_digest":digest,"state":child,"rate":post,
            "pending":next_pending,"completed_history":[*checkpoint["completed_history"],*cancelled],
            "transition":trace}}


def load_retraction_checkpoint(path, inputs, root, *, parent=None):
    """Reuse the accepted loader and also verify the retraction-specific topology."""
    previous = root if parent is None else parent
    child = d.load_checkpoint(path,inputs,root,parent=parent)
    trace = child["transition"]
    if trace["kind"]!="liquid_retraction_v1" or trace["interval_s"]<=0:
        raise ValueError("Expected a positive-time retraction checkpoint")
    event = {**trace,"inventories":{k:child["state"][k+".liquid_volume"] for k in ("pore","throat")}}
    original = previous["state"]
    # Physical revision can include a refreshed complementarity active set.
    # The frozen allocation uses the refreshed state; the geometry and pending
    # claims are audited relative to the archived state during readback.
    event["revision"] = d.event_revision(original,inputs["capillary"])
    rebuilt,_,_,topology = reconstruct_retraction(inputs["network"],inputs["capillary"],original,[],event)
    for key in ("pore.liquid_owner_id","throat.liquid_owner_id","throat.endpoint_contact","throat.isolated",
                "throat.invasion_source_pore","throat.invasion_target_pore"):
        np.testing.assert_array_equal(rebuilt[key],child["state"][key])
    for key in ("lineage","owner_id_high_watermark"):
        if rebuilt[key]!=child["state"][key]:
            raise ValueError("Retraction checkpoint changes persistent owner lineage")
    for key,value in topology.items():
        if trace[key]!=value:
            raise ValueError("Retraction checkpoint contact or lineage ledger is inconsistent")
    for row in trace["ledger"]:
        delta = row["before_m3"]-row["after_m3"]
        if delta<=0 or delta!=row["stored_withdrawal_m3"] or row["q_mol_per_s"]>=0:
            raise ValueError("Invalid signed retraction ledger")
    return child

