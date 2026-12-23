"""Run R1b on controlled fixtures. No reference continuation or production edits."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
import openpnm as op

from adapter import Host, Refused, fingerprint, project_state
import run as cases
from probes import p03
from r1b_gate import OUT, WORK, verify_hashes
from step12c_baseline import read
from step10d_cases import interrupted_bridge
from test_step10d_interrupted import DIRECTIONAL
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import continue_signed_once, load_signed_checkpoint
from openpnm_project.diagnostics.reduced_step10e import write_json

a = cases.a


def eq(actual, expected, scale=1.):
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-10*scale)


def refuses(call, message):
    try:
        call()
    except Refused as exc:
        assert message in str(exc), str(exc)
        return str(exc)
    raise AssertionError(f"Expected refusal: {message}")


def v08_fixture():
    return a.setup([[0,1],[1,2],[2,3],[3,4]],xs=[-.2,-.2,-.23,-.23,-.2],xb=-.22,channels=(0,4),
                   volumes={1:1,2:1},owners={1:11,2:11},attached={1:(1,2,1.,True)})


def b01():
    inputs, root = cases.branch()
    temperatures = np.linspace(349.15,351.15,inputs["network"].Np)
    inputs["vapor"]["pore.temperature_k"] = temperatures
    host = Host(inputs, root)
    pn = host.network
    phase = op.phase.Phase(network=pn)
    phase["pore.test_marker"] = 123.
    inventory = fingerprint(root)
    fields = project_state(pn)
    original_run = op.algorithms.FickianDiffusion.run
    solves = []

    def spy(fd, *args, **kwargs):
        assert fd.network is pn is fd.project.network
        np.testing.assert_array_equal(fd.network.conns,[[0,1],[1,2],[1,3],[1,4]])
        solves.append(fd.name)
        return original_run(fd,*args,**kwargs)

    from unittest.mock import patch
    with patch.object(op.algorithms.FickianDiffusion,"run",spy):
        snap,data = host.evaluate()
        np.testing.assert_array_equal(data[2]["vapor"]["pore.temperature_k"],temperatures)
        _,duplicate = host.evaluate()
        assert d._digest(data) == d._digest(duplicate)
        data[0]["pore.liquid_volume"][1] = 9.
        assert not np.shares_memory(data[0]["pore.liquid_volume"],host.parent["state"]["pore.liquid_volume"])
        discarded = host.consume(snap,accept=False)
        assert discarded["status"]=="discarded"
        assert fingerprint(host.parent)==inventory
        assert fingerprint(root)==inventory
        assert project_state(pn)==fields and host.evaluate()[0]==snap
        rejected = refuses(lambda:host.consume(discarded["trial_snapshot"]),"trial-only")
        child = host.consume(snap)
    assert child["status"]=="accepted" and host.network is pn
    assert project_state(pn)==fields
    return {"same_network_id":id(pn),"native_runs":len(solves),"algorithm_objects_before_after":0,
            "project_objects_before_after":[len(fields),len(pn.project)],"disk_handoffs":0,
            "refused":rejected,"parent_read_only":True,"fixed_nonuniform_T_K":temperatures,
            "accepted_child_sequence":host.parent["sequence"]}


def b05():
    rows = []
    for wet in (False,True):
        inputs, root = a.setup([[0,1],[1,2]],xs=[-.2,-.2,-.2],xb=-.22,channels=(0,),
                               volumes={1:.50} if wet else None)
        host = Host(inputs, root)
        digest = fingerprint(host.parent)
        baseline = project_state(host.network)
        snapshots = []
        for mode in ("OFF","ON","OFF","ON"):
            host.switch(mode)
            snapshot,(state,_,rate) = host.evaluate()
            q = np.frombuffer(snapshot.exchange_f64,dtype="<f8")
            assert not q.flags.writeable
            if mode=="OFF":
                fresh = a.native_diffusion([[0,1],[1,2]],[1e-9,1e-9],{0:-.22})
                eq(rate["vapor"][a.X],fresh["potential"])
                assert not np.any(q) and not snapshot.owners and not rate["active_set_history"]
                assert rate["latent_source_w"]==0 and host.consume(snapshot)["interval_s"] is None
            else:
                _,_,clean = a.refresh(inputs,root)
                eq(q,clean["vapor"][d.mb.RATE],1e-11)
                eq(q[1],2e-11,1e-11)
            for stale in snapshots:
                refuses(lambda:host.consume(stale),"stale")
            np.testing.assert_array_equal(state["pore.liquid_volume"],root["state"]["pore.liquid_volume"])
            assert fingerprint(host.parent)==digest and project_state(host.network)==baseline
            snapshots.append(snapshot)
            rows.append({"wet_parent":wet,"mode":mode,"revision":snapshot.revision,
                         "rate_mol_s":float(q.sum()),"volume_m3":float(state["pore.liquid_volume"].sum()),
                         "project_objects":len(baseline),"X_B":rate["vapor"][a.X],
                         "vapor_balance":rate["budget"]["vapor_balance"]})
    inputs,root = v08_fixture()
    host = Host(inputs,root)
    host.switch("OFF")
    _, (_, _, obstructed) = host.evaluate()
    active = obstructed["vapor"][d.mb.G]
    np.testing.assert_array_equal(active,inputs["vapor"][d.mb.G]*root["state"]["throat.gas_accessible"])
    assert np.count_nonzero(active==0)==1
    inputs,root = a.setup([[0,1],[1,2]],xs=[-.2]*3,xb=-.22)
    inputs["boundary"].update(bottom_pores=np.array([2]),bottom_rates=np.array([1e-12]))
    host = Host(inputs,root)
    host.switch("OFF")
    _, (_, _, sourced) = host.evaluate()
    eq(sourced["vapor"][a.X],[-.22,-.221,-.222])
    eq(sourced["budget"]["vapor_balance"][d.mb.OUT],1e-12,1e-12)
    inputs,root = v08_fixture()
    root["state"]["throat.gas_accessible"][:]=False
    host = Host(inputs,root)
    host.switch("OFF")
    refused = refuses(host.evaluate,"no channel reference")
    return {"toggles":rows,"disconnected_refusal":refused,
            "retained_obstruction":active,"nonzero_external_source":sourced["budget"]["vapor_balance"]}


def b06():
    cache = p03()
    # Actual public properties and assembled matrices are separate caches.
    pn = a.network([[0,1],[1,2],[0,2]])
    pn["pore.diameter"],pn["throat.diameter"] = 40e-6,20e-6
    phase = op.phase.Phase(network=pn)
    phase["pore.diffusivity"] = 2.5e-5
    pn.add_model(propname="throat.diffusive_size_factors",model=op.models.geometry.diffusive_size_factors.spheres_and_cylinders)
    phase.add_model(propname="throat.diffusive_conductance",
                    model=op.models.physics.diffusive_conductance.ordinary_diffusion)
    original = phase["throat.diffusive_conductance"].copy()
    phase["pore.diffusivity"] = 5e-5
    np.testing.assert_array_equal(phase["throat.diffusive_conductance"],original)
    phase.regenerate_models(propnames=["throat.diffusive_conductance"])
    ratio = phase["throat.diffusive_conductance"]/original
    eq(ratio,[2,2,2])
    fd = op.algorithms.FickianDiffusion(network=pn,phase=phase)
    fd.settings.cache = False

    def solve(solver, fixed, source):
        solver.clear_value_BCs()
        solver.clear_rate_BCs()
        solver.set_value_BC(pores=list(fixed),values=list(fixed.values()))
        if source is not None:
            solver.set_rate_BC(pores=[1],rates=[source])
        solver.run()
        return (solver.x.copy(),a.signed(pn.conns,phase["throat.diffusive_conductance"],solver.x),
                solver.rate(pores=[0,1,2],mode="single"))

    states=[]
    for mask,fixed,source in (([1,1,1],{0:-.22,2:-.20},None),
                               ([1,1,0],{0:-.23,1:-.21,2:-.20},None),
                               ([1,1,1],{0:-.22,2:-.20},-2e-12)):
        phase["throat.diffusive_conductance"] = original*ratio*mask
        x,flux,nodal = solve(fd,fixed,source)
        fresh = solve(op.algorithms.FickianDiffusion(network=pn,phase=phase),fixed,source)
        eq(x,fresh[0])
        eq(flux,fresh[1],1e-11)
        eq(nodal,fresh[2],1e-11)
        eq(nodal.sum(),0.,1e-11)
        if source is not None:
            eq(nodal[1],source,1e-12)
        states.append({"mask":mask,"fixed":fixed,"source_X_B_mol_s":source,
                       "X_B":x,"oriented_water_mol_s":flux,"nodal_X_B_outward_mol_s":nodal})
    return {**cache,"property_regeneration_ratio":ratio,"changed_BC_source_and_mask":states}


def b07():
    inputs,root = cases.branch()
    host = Host(inputs,root)
    snap,_ = host.evaluate()
    oracle = cases.accepted(inputs,root)
    trial = host.consume(snap)
    assert trial["interval_s"] == oracle["transition"]["interval_s"]
    assert d._digest(host.parent["state"]) == d._digest(oracle["state"])
    assert d._digest(host.parent["pending"]) == d._digest(oracle["pending"])
    return {"interval_s":trial["interval_s"],"ledger":trial["trace"]["ledger"],
            "stale_parent":refuses(lambda:host.consume(snap),"stale")}


def b08():
    inputs,root = v08_fixture()
    host = Host(inputs,root)
    snapshot,(_,_,rate) = host.evaluate()
    before = np.frombuffer(snapshot.exchange_f64,dtype="<f8")
    trial = host.consume(snapshot)
    after = host.parent["rate"]["vapor"][d.mb.RATE]
    eq(before*1e12,[0,20,-5,0,0],20)
    eq(after*1e12,[0,20,0,-10,0],20)
    eq(trial["interval_s"],float(cases.TARGETS["V08"]["opposing_throat_s"]))
    return {"before_mol_s":before,"after_mol_s":after,"elapsed_s":trial["interval_s"],
            "before_balance":rate["budget"]["vapor_balance"],"after_balance":trial["post"]["vapor_balance"]}


def b10():
    inputs,root = interrupted_bridge(loop=False)
    host = Host(inputs,root)
    phase = op.phase.Phase(network=host.network)
    phase["pore.test_marker"]=7.
    project = project_state(host.network)
    prior = fingerprint(root)
    snap,_ = host.evaluate()
    result = continue_signed_once(inputs,root,drainage=DIRECTIONAL)
    assert result["status"]=="blocked" and result["reason"]=="level_a_refresh_unsupported"
    assert fingerprint(host.parent)==prior==fingerprint(root)
    assert project_state(host.network)==project and host.evaluate()[0]==snap
    return {"native_refusal":result,"objects_before_after":[len(project),len(host.network.project)],
            "unchanged_parent":True,"repeatable":True}


def b11():
    inputs,root = cases.branch()
    host = Host(inputs,root)
    snapshot,_ = host.evaluate()
    rejected = {}
    locations = {"temperature":(inputs["vapor"],"pore.temperature_k"),
                 "pressure":(inputs["vapor"],"pore.pressure_pa"),
                 "conductance":(inputs["vapor"],d.mb.G),
                 "boundary":(inputs["boundary"],"channel_log_xb"),
                 "owner":(host.parent["state"],"pore.liquid_owner_id"),
                 "topology":(host.parent["state"],"throat.gas_accessible"),
                 "time":(host.parent["state"],"elapsed_time_s"),
                 "network_order":(host.network,"throat.conns")}
    for label,(obj,key) in locations.items():
        previous = obj[key]
        if isinstance(previous,np.ndarray):
            altered = previous.copy()
            if label == "network_order":
                altered = altered[::-1].copy()
            else:
                altered.flat[0] = not altered.flat[0] if altered.dtype==bool else altered.flat[0]+1
        else:
            altered = previous+.001
        obj[key] = altered
        try:
            binding = host.binding(host.parent)
            rejected[label] = refuses(lambda:host.consume(snapshot),"stale")
            assert host.binding(host.parent)==binding
        finally:
            obj[key] = previous
    host.switch("OFF")
    rejected["mode"] = refuses(lambda:host.consume(snapshot),"stale")
    host.switch("ON")
    rejected["previous_mode_epoch"] = refuses(lambda:host.consume(snapshot),"stale")
    clean,_ = host.evaluate()
    rejected["forged_payload"] = refuses(lambda:host.consume(replace(clean,owners=())),"payload")
    return rejected


def restart(path):
    inputs,root = interrupted_bridge(loop=True)
    child = load_signed_checkpoint(path,inputs,root)
    return restart_result(inputs,child)


def restart_result(inputs,child):
    nxt = continue_signed_once(inputs,child,drainage=DIRECTIONAL)
    assert nxt["status"]=="accepted"
    record = nxt["checkpoint"]
    return {"child_digest":d._digest(child),"next_digest":d._digest(nxt),
            "next_state_digest":d._digest(record["state"]),"next_interval_s":record["transition"]["interval_s"],
            "directions":[r["direction"] for r in record["transition"]["ledger"]],
            "next_event":[(r["element"],r["index"]) for r in record["transition"]["ledger"]],
            "rate_signs":[int(np.sign(r["net_mol_per_s"])) for r in record["rate"]["budget"]["records"]]}


def b12():
    inputs,root = interrupted_bridge(loop=True)
    first = continue_signed_once(inputs,root,drainage=DIRECTIONAL)
    assert first["status"]=="accepted"
    child = first["checkpoint"]
    uninterrupted = restart_result(inputs,child)
    path = d.save_checkpoint(WORK/"signed_restart.json",child)
    comparison = {}
    for label in ("clean","after_refused_bridge"):
        if label=="after_refused_bridge":
            b10()
            assert restart_result(inputs,child)==uninterrupted
        dest = WORK/f"restart_{label}.json"
        subprocess.run([sys.executable,"-B",__file__,"restart",str(path),str(dest)],check=True)
        comparison[label] = read(dest)
    # Normalize tuples across JSON before exact comparison.
    import json
    target = json.loads(json.dumps(uninterrupted))
    assert all(value==target for value in comparison.values())
    return {"uninterrupted":target,"clean_processes":comparison}


def restart_after_same_root_refusal():
    """Recreate the same parent and refuse a competing mouth before committing."""
    import json
    inputs,root = interrupted_bridge(loop=True)
    before = fingerprint(root)
    project = project_state(inputs["network"])
    declared = replace(DIRECTIONAL,open_throat_mouths=((2,1),(2,2)))
    refused = continue_signed_once(inputs,root,drainage=declared)
    assert refused["reason"]=="ambiguous_or_unsupported_directional_recession_onset"
    assert refused["scratch_onset"] is None
    assert fingerprint(root)==before and project_state(inputs["network"])==project
    accepted = continue_signed_once(inputs,root,drainage=DIRECTIONAL)
    assert accepted["status"]=="accepted"
    checkpoint = d.save_checkpoint(WORK/"signed_after_same_root_refusal.json",accepted["checkpoint"])
    dest = WORK/"restart_after_same_root_refusal.json"
    subprocess.run([sys.executable,"-B",__file__,"restart",str(checkpoint),str(dest)],check=True)
    restored = read(dest)
    assert restored==json.loads(json.dumps(restart_result(inputs,accepted["checkpoint"])))
    assert restored==read(OUT/"probe_results.json")["B12"]["details"]["uninterrupted"]
    write_json(OUT/"same_root_refusal_restart.json",{"status":"PASS","refusal":refused["reason"],
               "parent_preserved":True,"clean_process":restored})


def main():
    assert read(WORK/"regressions_before.json")["passed"]==149
    verify_hashes(read(WORK/"protected_initial.json"))
    OUT.mkdir(parents=True,exist_ok=False)
    replay = OUT/"analytical_replay"
    cases.main(replay,[])
    matrix = {row["case"]:row for row in read(replay/"comparison_matrix.json")}
    methods = [(b01,[]),(None,["V01"]),(None,["V02","V03","V04"]),(None,["V05"]),
               (b05,[]),(b06,[]),(b07,["V06","V07"]),(b08,["V08"]),(None,["V09","V10"]),
               (b10,["V11"]),(b11,["V12"]),(b12,[])]
    results = {}
    for i,(probe,ids) in enumerate(methods,1):
        try:
            assert all(matrix[v]["status"] in ("PASS","PASS_WITH_LIMITS") for v in ids)
            results[f"B{i:02}"]={"status":"PASS","reexecuted_cases":ids,
                                  "details":None if probe is None else probe()}
        except Exception:
            results[f"B{i:02}"]={"status":"FAIL","traceback":traceback.format_exc()}
        print(f"B{i:02}",results[f"B{i:02}"]["status"],flush=True)
        op.Workspace().clear()
    write_json(OUT/"probe_results.json",results)
    return int(any(row["status"]!="PASS" for row in results.values()))


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="restart":
        write_json(Path(sys.argv[3]),restart(Path(sys.argv[2])))
    elif len(sys.argv)>1 and sys.argv[1]=="restart-same-root":
        restart_after_same_root_refusal()
    else:
        status = main()
        if status==0:
            restart_after_same_root_refusal()
        sys.exit(status)
