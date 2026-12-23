"""Disposable native API probes and Level A call traces, with no patched models."""
import inspect
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
import openpnm as op

from adapters import native_diffusion,network,setup,signed_step
from gate import OUT,ROOT,SOURCE,WORK
import run as cases
from step10d_cases import interrupted_bridge
from test_step10d_interrupted import DIRECTIONAL
from step12c_baseline import read,sha
from openpnm_project.diagnostics import reduced_step12c as d
from openpnm_project.diagnostics.reduced_step10d import load_signed_checkpoint
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE,write_json

REF = SOURCE.parents[1]


def eq(observed,expected,*,scale=1.):
    np.testing.assert_allclose(observed,expected,atol=2e-10*scale,rtol=0.)
    return {"actual":observed,"expected":expected,"atol":2e-10*scale,
            "max_abs_error":float(np.max(np.abs(np.asarray(observed)-expected),initial=0.))}


def describe(api):
    return {"api":api.__module__+"."+api.__qualname__,"signature":str(inspect.signature(api)),
            "source":inspect.getsourcefile(api),"line":inspect.getsourcelines(api)[1]}


def p01():
    paths = [REF/name for name in ("config_snapshot.json","step10e_level_a/event_0074.json")]
    before = [sha(p) for p in paths]
    with d.reference_session(REF) as (inputs,initial):
        pn = inputs["network"]
        geom = {"pores":pn.Np,"throats":pn.Nt,"source_count":len(inputs["boundary"]["bottom_pores"]),
                "channel_count":len(inputs["boundary"]["channel_pores"]),
                "min_m":pn.coords.min(axis=0),"max_m":pn.coords.max(axis=0),
                "T_range_K":np.array([inputs["vapor"]["pore.temperature_k"].min(),inputs["vapor"]["pore.temperature_k"].max()]),
                "pressure_range_Pa":np.array([inputs["vapor"]["pore.pressure_pa"].min(),inputs["vapor"]["pore.pressure_pa"].max()]),
                "anchor":initial["anchor"]}
    pn = network([[0,1],[1,2]])
    pn["pore.diameter"],pn["throat.diameter"] = 40e-6,20e-6
    phase = op.phase.Phase(network=pn)
    fd = op.algorithms.FickianDiffusion(network=pn,phase=phase)
    assert pn is phase.network is fd.network is phase.project.network
    np.testing.assert_array_equal(pn.conns,[[0,1],[1,2]])
    assert np.shares_memory(pn.coords,pn["pore.coords"])
    snapshot = pn.coords.copy()
    assert not np.shares_memory(snapshot,pn.coords)
    phase["pore.diffusivity"] = 2.5e-5
    pn.add_model(propname="throat.diffusive_size_factors",model=op.models.geometry.diffusive_size_factors.spheres_and_cylinders)
    phase.add_model(propname="throat.diffusive_conductance",
                    model=op.models.physics.diffusive_conductance.ordinary_diffusion)
    original = phase["throat.diffusive_conductance"].copy()
    phase["pore.diffusivity"] = 5e-5
    np.testing.assert_array_equal(original,phase["throat.diffusive_conductance"])
    phase.regenerate_models(propnames=["throat.diffusive_conductance"])
    regen = eq(phase["throat.diffusive_conductance"]/original,[2,2])
    assert [sha(p) for p in paths]==before
    return {"reference":geom,"reference_files_unchanged":dict(zip(map(str,paths),before)),
            "network_identity_shared":True,"coords_alias_native":True,"coords_snapshot_is_copy":True,
            "prescribed_conductance_model_regeneration_ratio":regen,"native_geometry_not_Eq2":True}


def rerun(label,ids):
    path = OUT/"micro_replays_verified"/label
    assert cases.main(path,ids)==0
    return {"folder":str(path),"cases":read(path/"comparison_matrix.json")}


def p02():
    effects = rerun("transport",["V01","V02","V03","V04","V05"])
    v01 = d._unpack(read(OUT/"micro_replays_verified/transport/V01.json"))["evidence"]
    v05 = d._unpack(read(OUT/"micro_replays_verified/transport/V05.json"))["evidence"]
    close = v05["1.000000000001"]
    assert close["eq16_sites"]==[1] and close["level"]["q"][1]==0.
    return {**effects,"free_series_pmol_s":v01["series"]["level"]["signed_water_a_to_b"]*1e12,
            "activated_series_pmol_s":v01["series_equal_saturation_control"]["level"]["signed_water_a_to_b"]*1e12,
            "near_saturation":{"RH":1.000000000001,"Eq16_sites":[1],"active_set_q_mol_s":0.},
            "sense":"Native pore outward X_B equals incoming water. Native single throat rate is a magnitude."}


def p03():
    i,r = cases.a.setup([[0,1],[1,2],[2,3],[3,4]],xs=[-.2,-.2,-.23,-.23,-.2],xb=-.22,channels=(0,4),
                        volumes={1:1,2:1},owners={1:11,2:11},attached={1:(1,2,1.,True)})
    before = cases.measure(i,r)
    child = cases.accepted(i,r)
    after = cases.a.snapshot(i,child["state"],child["rate"])
    pn = i["network"]
    phase = op.phase.Phase(network=pn)

    def run(fd,fixed):
        fd.clear_value_BCs()
        fd.set_value_BC(pores=list(fixed),values=list(fixed.values()))
        fd.run()
        return fd.x.copy(),fd.rate(pores=[1,2,3],mode="single")

    fd = op.algorithms.FickianDiffusion(network=pn,phase=phase)
    phase["throat.diffusive_conductance"] = before["active_conductance"]
    x1,q1 = run(fd,{0:-.22,1:-.20,2:-.23,4:-.22})
    phase["throat.diffusive_conductance"] = after["active_conductance"]
    fixed = {0:-.22,1:-.20,2:-.23,3:-.23,4:-.22}
    stale_x,stale_q = run(fd,fixed)
    fd.settings.cache = False
    renewed_x,renewed_q = run(fd,fixed)
    fresh_x,fresh_q = run(op.algorithms.FickianDiffusion(network=pn,phase=phase),fixed)
    for q,want in ((q1,[20,-5,0]),(renewed_q,[20,0,-10]),(fresh_q,[20,0,-10])):
        eq(q*1e12,want,scale=20.)
    eq(renewed_x,fresh_x)
    eq([before["owner_records"][0]["net_mol_per_s"]*1e12,after["owner_records"][0]["net_mol_per_s"]*1e12],[15,10])
    net = network([[0,1],[1,2]])
    phase2 = op.phase.Phase(network=net)
    trap = op.algorithms.FickianDiffusion(network=net,phase=phase2)
    phase2["throat.diffusive_conductance"] = [1e-9,2e-9]
    default_x,_ = run_free(trap)
    phase2["throat.diffusive_conductance"] = [3e-9,2e-9]
    cached,_ = run_free(trap)
    trap.settings.cache = False
    updated,_ = run_free(trap)
    expected = (-.22*3-.2*2)/5
    eq(updated[1],expected)
    eq(cached[1],default_x[1])
    assert abs(cached[1]-expected)>1e-3
    return {"V08":{"initial_local_pmol_s":q1*1e12,"initial_X_B":x1,"default_reused_pmol_s":stale_q*1e12,
                   "default_reused_X_B":stale_x,"cache_disabled_pmol_s":renewed_q*1e12,
                   "fresh_pmol_s":fresh_q*1e12,"fresh_X_B":fresh_x,
                   "limitation":"All five post-event potentials are prescribed or numerical anchors; agreement does not prove cache validity."},
            "free_node_cache_witness":{"old_X_B":default_x[1],"cached_X_B":cached[1],
                                       "fresh_matrix_X_B":updated[1],"analytical_X_B":expected},
            "safe_boundary":"Keep phase and network. Rebuild FickianDiffusion or explicitly disable cache and clear and replace BCs."}


def run_free(fd):
    fd.clear_value_BCs()
    fd.set_value_BC(pores=[0,2],values=[-.22,-.20])
    fd.run()
    return fd.x.copy(),fd.rate(pores=[0,2],mode="single")


def p04():
    res = rerun("capillary",["V06","V07","V09"])
    pn = network([[0,1],[0,2],[1,3]])
    pn["pore.volume"],pn["throat.volume"] = 1e-15,1e-16
    phase = op.phase.Phase(network=pn)
    phase["throat.entry_pressure"] = [2000.,2000.,1000.]
    ip = op.algorithms.InvasionPercolation(network=pn,phase=phase)
    ip.set_inlet_BC(pores=[0])
    ip.run()
    order = np.argsort(ip["throat.invasion_sequence"])
    assert order[0] in (0,1) and order[0]!=2
    signature = inspect.signature(ip.run)
    source = inspect.getsource(ip.run)
    assert not signature.parameters and "n_steps = np.inf" in source and "self._run_setup()" in source
    return {**res,"tied_current_sequence":order,"installed_run":describe(op.algorithms.InvasionPercolation.run),
            "native_common_controller":{"status":"UNSUPPORTED",
                "evidence":"run() initializes ranking and uses infinite step count with no owner, rates, dt or per-event callback inputs. Outputs are invasion sequences and pressures."}}


def restart_child():
    inputs,parent = interrupted_bridge(loop=True)
    pivot = load_signed_checkpoint(WORK/"loop_pivot.json",inputs,parent)
    continued = signed_step(inputs,pivot,drainage=DIRECTIONAL)
    assert continued["status"]=="accepted"
    write_json(WORK/"restart_child.json",{"digest":d._digest(continued["checkpoint"]),"pivot":d._digest(pivot)})


def p05():
    res = rerun("signed",["V10","V11","V12"])
    pn = network([[0,1],[1,2],[2,3]])
    labels = op.topotools.find_clusters(pn,mask=np.array([True,False,True]))
    pore_labels = labels.pore_labels
    components = sorted(sorted(np.flatnonzero(pore_labels==val).tolist()) for val in np.unique(pore_labels) if val>=0)
    assert components==[[0,1],[2,3]]
    inputs,root = interrupted_bridge(loop=True)
    pivot = signed_step(inputs,root,drainage=DIRECTIONAL)["checkpoint"]
    expected = d._digest(signed_step(inputs,pivot,drainage=DIRECTIONAL)["checkpoint"])
    d.save_checkpoint(WORK/"loop_pivot.json",pivot)
    subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"restart-child"],cwd=ROOT,check=True)
    match = read(WORK/"restart_child.json")
    assert match=={"digest":expected,"pivot":d._digest(pivot)}
    return {**res,"native_components":components,"native_fields":list(labels._fields),
            "component_only_scope":"Boolean graph cannot carry directional contacts, tiny inventory or persistent owner lineage",
            "clean_process_restart":match,"checkpoint_contains_native_algorithm":False}


TRACE_NAMES = set(("_refresh","refresh_first_event","solve_physical_vapor_diagnostic","_run_openpnm_stagnant_film_transport",
    "evaluate_cluster_mass_balance","attribute_interface_rates","interface_ownership","plan_signed_interval",
    "plan_growth","select_retraction","stage_signed_interval","apply_growth_plan","apply_withdrawal","reconstruct_retraction",
    "audit_signed_interval","continue_signed_once","save_checkpoint","load_signed_checkpoint","run","_build_A","rate"))


def trace_action(action):
    calls = []

    def monitor(frame,event,arg):
        if event!="call" or frame.f_code.co_name not in TRACE_NAMES:
            return
        module = frame.f_globals.get("__name__","")
        if module.startswith(("openpnm.algorithms","openpnm_project")):
            calls.append(f"{module}:{frame.f_code.co_name}")
    prior = sys.getprofile()
    sys.setprofile(monitor)
    try:
        result = action()
    finally:
        sys.setprofile(prior)
    return result,calls


def p06():
    inputs,parent = cases.branch()
    ready,calls = trace_action(lambda:signed_step(inputs,parent))
    child = ready["checkpoint"]
    target = WORK/"v07_first_event.json"
    loaded,io = trace_action(lambda:save_reload(target,inputs,parent,child))
    assert d._digest(loaded)==d._digest(child)
    b,r = setup([[0,1],[1,2],[0,2],[0,3]],xs=[-.25,-.375,-.45,-.125],xb=-.25,
                diam=[40,20,20,20],volumes={1:1,3:.875},attached={1:(1,2,1.,False)})
    fingerprint = d._digest(r)
    refusal,rejected = trace_action(lambda:signed_step(b,r))
    assert refusal["reason"]=="remaining_contact_has_no_supported_full_source" and d._digest(r)==fingerprint
    assert any("audit_signed_interval" in x for x in calls)
    assert not any("invasion_percolation" in x for x in calls+rejected)
    return {"accepted_calls":calls,"restart_io_calls":io,"refused_calls":rejected,
            "refusal":refusal,"parent_unchanged":True,
            "accepted_dt_s":child["transition"]["interval_s"],
            "transport_calls":[x for x in calls if x.startswith("openpnm.algorithms") and x.endswith(":run")]}


def save_reload(path,inputs,parent,child):
    d.save_checkpoint(path,child)
    return load_signed_checkpoint(path,inputs,parent)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    result = {}
    for i,probe in enumerate((p01,p02,p03,p04,p05,p06),1):
        try:
            result[f"P{i:02}"] = {"status":"PASS","evidence":probe()}
        except Exception:
            result[f"P{i:02}"] = {"status":"FAIL","traceback":traceback.format_exc()}
        finally:
            op.Workspace().clear()
        print(f"P{i:02}",result[f"P{i:02}"]["status"],flush=True)
    write_json(OUT/"probe_results.json",result)
    return int(any(x["status"]!="PASS" for x in result.values()))


if __name__=="__main__":
    if "restart-child" in sys.argv:
        restart_child()
    else:
        raise SystemExit(main())
