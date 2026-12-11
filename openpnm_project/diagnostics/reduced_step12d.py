"""Step 12d entry point over the accepted Level A checkpoint schema."""
from functools import partial

from .reduced_step12c import continue_growth_once
from ..steps.reduced_capillary_competition import arbitrate, reconcile_after_contact


FOLDER = "step12d_level_a"


def continue_competition_once(inputs, checkpoint):
    """Advance one validated event or return the last valid checkpoint binding."""
    decisions = []
    result = continue_growth_once(inputs,checkpoint,arbitration=partial(arbitrate,decisions=decisions),
                                  contact_policy=reconcile_after_contact)
    if result["status"]=="accepted":
        result["checkpoint"]["transition"]["competition_claim_decisions"] = decisions
    else:
        result["competition_claim_decisions"] = decisions
    return result

