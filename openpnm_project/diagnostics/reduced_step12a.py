"""Step 12a input bridge for the verified, saved 320 µm reference pair."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import openpnm as op

from .reduced_capillary import load_saved_physical_case
from .reduced_step11 import load_cluster_mass_balance
from .reduced_step9de import load_architecture
from ..steps.operating_point_boundary_conditions import derive_boundary_conditions_from_operating_point
from ..steps.vapor_diffusion import _generation_area_m2
from ..steps.reduced_event_timing import evaluate_event_timing


@contextmanager
def initial_timing_inputs(folder):
    folder = Path(folder)
    summary, arrays = load_cluster_mass_balance(folder)
    existing = set(op.Workspace())
    try:
        archived = load_saved_physical_case(folder)
        arch = load_architecture(folder)
        config, meta = archived["config"], archived["meta"]
        bc = derive_boundary_conditions_from_operating_point(config, config["active_operating_point"])
        _, area = _generation_area_m2(config, {"meta":meta}, bc)
        bottom = np.asarray(meta["bottom_face"], dtype=int)
        boundary = {"channel_pores":np.asarray(meta["top_channel"], dtype=int), "bottom_pores":bottom,
                    "bottom_rates":np.full(bottom.size, bc["water_generation_molar_flux_mol_per_m2_s"]*area/bottom.size),
                    "channel_log_xb":float(np.log1p(-bc["channel_water_vapor_partial_pressure_pa"]/bc["total_pressure_pa"]))}
        if any(arch["summary"][key] for key in ("pending_event_count","claim_count","conflict_count")):
            raise ValueError("Unexpected prior event or claim in archived first-event reference")
        yield (dict(network=archived["network"], state=arch["state"], capillary=arch["capillary"],
                    vapor=archived["physical"]["vapor"], boundary=boundary, provenance=summary["provenance"],
                    fingerprint=summary["fingerprint"], water_density_kg_per_m3=summary["water_density_kg_per_m3"]),
               summary, arrays)
    finally:
        for key in set(op.Workspace())-existing:
            op.Workspace().close_project(op.Workspace()[key])


def evaluate_saved_event_timing(folder):
    with initial_timing_inputs(folder) as (inputs, _, __):
        return evaluate_event_timing(**inputs)

