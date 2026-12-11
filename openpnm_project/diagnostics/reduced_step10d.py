"""Fixed-temperature bidirectional events over the accepted restart format."""
from dataclasses import asdict
from fractions import Fraction

from . import reduced_step12c as d
from ..steps.reduced_bidirectional_events import (audit_signed_interval, interrupted_full_throats,
                 plan_signed_interval, release_interrupted_contacts, stage_signed_interval)
from ..steps.reduced_growth_continuation import GrowthBlocked
from ..steps.reduced_liquid_ownership import interface_ownership
from ..steps.reduced_retraction import Drainage

FOLDER = "step10d_bidirectional"
APPROACH_A = Drainage(mode="capillary_priority")


def continue_signed_once(inputs, checkpoint, *, drainage=APPROACH_A):
    """Publish at most one signed event after native vapor and ownership refresh."""
    digest = d._digest(checkpoint)
    candidate = None
    interruptions,onset,cancelled = [],None,[]
    network,cap = inputs["network"],inputs["capillary"]
    try:
        state,pending,rate = d._refresh(inputs,checkpoint["state"],checkpoint["pending"],digest)
        pre_solves = rate["fickian_solves"]
        plan = plan_signed_interval(network,state,cap,pending,d._rate_inputs(inputs,rate),
                                    drainage,inputs["vapor"][d.mb.G])
        interruptions = interrupted_full_throats(state,plan)
        opened = []
        if interruptions:
            trial,trial_pending,cancelled,topology = release_interrupted_contacts(
                network,cap,state,pending,drainage,plan,interruptions)
            opened = [row["index"] for row in interruptions]
            onset = {**topology,"at_s":state["elapsed_time_s"],"inventory_change_m3":0.,
                     "pre_onset_rate_fingerprint":rate["fingerprint"],"interrupted":interruptions,
                     "pre_onset_interval_s":float(plan["interval"])}
            try:
                state,pending,rate = d._refresh(inputs,trial,trial_pending,digest)
            except GrowthBlocked as exc:
                diagnostic = interface_ownership(network,trial,cap,inputs["vapor"][d.mb.G])
                exc.evidence.update(ambiguous_interfaces=diagnostic["ambiguous"],
                                    unsupported_exchange=diagnostic["unsupported_exchange"])
                raise
            onset.update(refresh_fickian_solves=rate["fickian_solves"],post_onset_rate_fingerprint=rate["fingerprint"],
                         post_onset_eq18_records=rate["budget"]["records"])
            plan = plan_signed_interval(network,state,cap,pending,d._rate_inputs(inputs,rate),
                                        drainage,inputs["vapor"][d.mb.G])
            unresolved = [item for item in interrupted_full_throats(state,plan) if item["index"] not in opened]
            confirmed = {r["index"] for r,*_ in plan["withdrawal_stages"] if r["element"]=="throat"}
            if unresolved or not set(opened)<=confirmed:
                raise GrowthBlocked("replanned_directional_recession_requires_another_onset",
                                    unresolved=unresolved,opened=opened,confirmed=sorted(confirmed))
        candidate = stage_signed_interval(network,state,cap,pending,plan,opened_full_throats=opened)
        child,next_pending,post = d._refresh(inputs,candidate["state"],candidate["pending"],digest)
    except ValueError as exc:
        return {"status":"blocked","reason":exc.reason if isinstance(exc,GrowthBlocked) else "invalid_trial_state",
                "evidence":exc.evidence if isinstance(exc,GrowthBlocked) else {"message":str(exc)},
                "parent_digest":digest,"committed_time_s":checkpoint["state"]["elapsed_time_s"],
                "interrupted_candidates":interruptions,"scratch_onset":onset,
                "rejected_ledger":None if candidate is None else candidate["trace"]["ledger"]}
    trace = candidate["trace"]
    trace.update(kind="bidirectional_level_a_v1",drainage=asdict(drainage),
                 onset=onset,
                 parent_rate_fingerprint=rate["fingerprint"],parent_eq18_records=rate["budget"]["records"],
                 parent_fickian_solves=pre_solves,child_fickian_solves=post["fickian_solves"])
    return {"status":"accepted","checkpoint":{"schema":d.SCHEMA,"anchor":checkpoint["anchor"],
            "sequence":checkpoint["sequence"]+1,"parent_digest":digest,"state":child,"rate":post,
            "pending":next_pending,"completed_history":[*checkpoint["completed_history"],*cancelled,*candidate["completed"]],
            "transition":trace}}


def load_signed_checkpoint(path, inputs, root, *, parent=None):
    child = d.load_checkpoint(path,inputs,root,parent=parent)
    trace = child["transition"]
    previous = root if parent is None else parent
    ratio = Fraction(*map(int,trace["exact_interval"]))
    if (trace["kind"]!="bidirectional_level_a_v1" or not ratio>0 or
        trace["interval_s"]!=float(ratio) or trace["after_s"]!=float(Fraction(trace["before_s"])+ratio)):
        raise ValueError("Expected a positive-time bidirectional Level A checkpoint")
    rates = {(r["identity_kind"],r["identity_id"]):r["net_m3_per_s"] for r in trace["parent_eq18_records"]}
    for row in trace["ledger"]:
        delta = row["after_m3"]-row["before_m3"]
        identity = (row.get("identity_kind","physical_owner"),row.get("identity_id",row["owner_id"]))
        requested = float(Fraction(rates[identity])*ratio)
        if (delta!=row["stored_signed_m3"] or requested!=row["requested_signed_m3"] or
            (delta>0)!=(row["q_mol_per_s"]>0) or delta==0):
            raise ValueError("Saved bidirectional ledger violates the signed allocation")
    conservation = trace["signed_conservation"]
    budget = {"records":trace["parent_eq18_records"],"water_density_kg_per_m3":inputs["water_density_kg_per_m3"],
              "water_molar_mass_kg_per_mol":d.mb.WATER_MOLAR_MASS_KG_PER_MOL,
              "vapor_balance":conservation["initial_vapor_balance"]}
    if audit_signed_interval(previous["state"],child["state"],budget,trace["ledger"],float(ratio))!=conservation:
        raise ValueError("Saved bidirectional conservation audit differs from checkpoint")
    return child

