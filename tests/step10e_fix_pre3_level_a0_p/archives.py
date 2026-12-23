"""Verify archive provenance, migrate storage exactly, and test the selected pairs."""
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from step12c_baseline import ROOT,read,sha
from openpnm_project.diagnostics.reduced_step12c import _digest
from openpnm_project.diagnostics.reduced_step10e import write_json
from replay import unpack
from paired import Unsupported,check_archived_pair

DEST = ROOT/"tmp/step10e_fix_pre3_level_a0_p"
OLD = ROOT/"tmp/step10e_fix_pre2_level_a0"
OUT = ROOT/"outputs/structured_main/manual_reference_case/diagnostics/step10e_fix_pre3_level_a0_p"


def migrate(state):
    parcels,totals = {},defaultdict(Fraction)
    for kind in ("pore","throat"):
        volume,capacity,owner = (state[f"{kind}.{key}"] for key in
                                ("liquid_volume","liquid_capacity","liquid_owner_id"))
        assert np.all((volume>=0)&(volume<=capacity))
        for idx in np.flatnonzero(volume):
            v,c,i = float(volume[idx]),float(capacity[idx]),int(owner[idx])
            assert i>=0
            parcels[kind,int(idx)] = (i,v,c)
            totals[i] += Fraction(v)
    for owner in totals:
        expected = sum(Fraction(float(v)) for kind in ("pore","throat") for v in
                       state[f"{kind}.liquid_volume"][state[f"{kind}.liquid_owner_id"]==owner])
        assert expected==totals[owner]
    original = sum(Fraction(float(v)) for kind in ("pore","throat") for v in state[f"{kind}.liquid_volume"])
    assert sum(totals.values())==original
    return parcels,totals


def audit(name,fingerprint,throat,entry):
    start = time.monotonic()
    data = read(DEST/"native_replay"/f"{name}.json")
    previous = read(OLD/"native_replay"/f"{name}.json")
    path = Path(data["archived_path"])
    assert sha(path)==data["sha256"]==previous["sha256"]==fingerprint
    parent = unpack(path)
    digest = _digest(parent)
    assert digest==data["digest"]
    st,hit = parent["state"], data["hit"]
    parcels,totals = migrate(st)
    assert len(totals)==(746 if name=="natural_3d" else 30)
    assert hit["throat"]==throat and hit["gas_entry"]["entry_throat"]==entry
    assert data["C0"]["reason"]=="remaining_contact_has_no_supported_full_source"
    preflight = read(DEST/"archive_A0_attempts.json")[name]
    assert preflight["reason"]=="missing_archived_wet_mouth_support"
    source,target = hit["source"],hit["target"]
    assert parcels["throat",throat][0]==hit["owner"]
    conns = np.column_stack((st["throat.invasion_source_pore"],st["throat.invasion_target_pore"]))
    # Archive contacts are stored in native canonical endpoint order.
    conns.sort(axis=1)
    valid = np.array([source,target]) if source<target else np.array([target,source])
    np.testing.assert_array_equal(conns[throat],valid)
    try:
        check_archived_pair(st,conns,hit)
    except Unsupported as exc:
        refusal = str(exc)
        assert refusal=="selected_gas_entry_pair_leaves_attached_liquid_outside_obligation"
    else:
        raise AssertionError("an unsupported pair advanced")
    for k in ("elapsed_s","uncommitted_interval_s","temperature_range_k","gas_pressure_range_pa"):
        np.testing.assert_allclose(data[k],previous[k],rtol=1e-10)
    for key in ("q_mol_per_s","after_m3"):
        rows = [np.asarray([r[key] for r in x["interval"]["signed_ledger"]]) for x in (data,previous)]
        np.testing.assert_allclose(*rows,rtol=1e-10,atol=0.)
    assert all(r["same_order_as_45_deg"] for r in data["step11_negative_frontier"]["sensitivity"])
    assert digest==_digest(parent) and sha(path)==fingerprint and time.monotonic()-start<120.
    return {"parent_sha256":fingerprint,"parent_digest":digest,"elapsed_s":data["elapsed_s"],
            "owner_count":len(totals),"owner_volume_m3":{i:float(v) for i,v in totals.items()},
            "raw_partial_parcels":[{"element":k,"index":j,"owner":i,"volume_m3":v,"capacity_m3":c}
                                   for (k,j),(i,v,c) in parcels.items() if v<c],
            "total_m3":float(sum(totals.values())), "inventory_migration_exact":True,
            "stage_history_migratable":False,"selected_entry":entry,"source":source,
            "attached_throat":throat,"target":target,"attached_volume_m3":parcels["throat",throat][1],
            "A":data["C0"]["reason"],"A0-C":preflight["reason"],"A0-P":refusal,
            "trial_budget":data["interval"]["signed_budget"],
            "native_alternative_6210":data.get("alternative_6210"),
            "attempt_bounds":{"preflights":1,"accepted_intervals":0,"clock_advance_s":0.,
                              "candidate_interval_s":data["uncommitted_interval_s"],
                              "native_calls_in_A0P":0,"wall_limit_s":120.},
            "temperature_range_k":data["temperature_range_k"],"gas_pressure_range_pa":data["gas_pressure_range_pa"],
            "archived_claim_count":len(parent["pending"]),"archive_unchanged":True}


def main():
    cases = {"natural_3d":audit("natural_3d","214aa6d5a675a71c94231248ccf2b3b770d8f763689b0f018e6bdf4a6232f1e7",6210,6209),
             "controlled_dry_2d":audit("controlled_dry_2d","9f21273728e18a481b1acfae9e88ff832b0fa4780765b4c7bfdb44f002bfd753",811,248)}
    merge = read(DEST/"native_replay/natural_2d_merge.json")
    prior = read(OLD/"native_replay/natural_2d_merge.json")
    for k in ("before_sha256","after_sha256","elapsed_s","replay","post_contact"):
        assert merge[k]==prior[k]
    write_json(OUT/"archive_migration.json", {**cases,"unchanged_2d_merge":merge})


if __name__=="__main__":
    main()
