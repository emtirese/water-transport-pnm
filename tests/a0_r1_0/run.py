"""V01–V12 runners, saved comparison records, and future A0-R interface."""
import argparse
import csv
import inspect
import json
import math
import traceback
from pathlib import Path

import numpy as np
import openpnm as op

import oracle as o
import adapters as a
from openpnm_project.diagnostics.reduced_step10e import DRAINAGE,write_json
from openpnm_project.steps import vapor_diffusion as vd
from openpnm_project.steps.reduced_invasion_candidates import select_reduced_invasion_candidates
from openpnm_project.steps.reduced_nucleation import detect_reduced_nucleation
from openpnm_project.steps.reduced_saturation_pressure import ensure_reduced_antoine_saturation_pressure
from step10d_cases import mixed_prescribed,native_mixed
from matrix import t5,t6,t7

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/"outputs/structured_main/manual_reference_case/diagnostics/a0_r1_0"
TMP = ROOT/"tmp/a0_r1_0"
TARGETS = o.targets()


class Case:
    def __init__(self,test):
        self.test = test
        self.rows = []

    def numeric(self,name,expected,observed,units,*,model="Level A",scale=None):
        expected,observed = float(expected),float(observed)
        # 2e-10 relative exceeds floating arithmetic error on these tiny graphs
        # and matches the scale of native solver balance checks. No global SI floor.
        bound = 2e-10*(abs(expected) if scale is None else scale)
        error = abs(expected-observed)
        self.record(name,model,expected,observed,units,"PASS" if error<=bound else "FAIL",
                    absolute_error=error,relative_error=None if expected==0 else error/abs(expected),
                    tolerance=bound)

    def expect(self,name,expected,observed,*,model="Level A"):
        self.record(name,model,expected,observed,"exact","PASS" if expected==observed else "FAIL")

    def record(self,name,model,expected,observed,units,status,**metrics):
        self.rows.append({"test":self.test,"check":name,"model":model,"manual":expected,"actual":observed,
                          "units":units,"status":status,"evidence_file":f"{self.test}.json",
                          "absolute_error":None,"relative_error":None,"tolerance":None,**metrics})

    def unsupported(self,name,reason,model="Level A"):
        self.record(name,model,None,reason,None,"UNSUPPORTED")


def wet_two(xb,**kwargs):
    return a.setup([[0,1]],xs=[-.20,-.20],xb=xb,volumes={1:.5},**kwargs)


def measure(inputs,root):
    s,_,r = a.refresh(inputs,root)
    return a.snapshot(inputs,s,r)


def accepted(inputs,parent):
    trial = a.signed_step(inputs,parent)
    if trial["status"]!="accepted":
        raise ValueError(f"Native continuation refused: {trial}")
    return trial["checkpoint"]


def report_event(inputs,child):
    return {"event":child["transition"],"pending":child["pending"],"post":a.snapshot(inputs,child["state"],child["rate"])}


def v01(c):
    result = {}
    for label,edges,g,wet,target,x,q in (
        ("direct",[[0,1]],[1e-9],1,None,-.2,2e-11),
        ("series",[[0,1],[1,2]],[1e-9,2e-9],2,1,TARGETS["V01"]["free_x"],TARGETS["V01"]["through_q"]),
    ):
        native = a.native_diffusion(edges,g,{0:-.22,wet:-.2})
        xs = [-.2] if wet==1 else [-.2,-.23]
        inputs,root = a.setup(edges,g=g,xs=[*xs,-.2],xb=-.22,volumes={wet:.5})
        level = measure(inputs,root)
        for key in range(len(edges)):
            c.numeric(f"{label} conduit {key} a→b",q,native["signed_water_a_to_b"][key],"mol/s",model="OpenPNM")
            c.numeric(f"{label} conduit {key} magnitude",q,native["throat_magnitude"][key],"mol/s",model="OpenPNM")
            c.numeric(f"{label} conduit {key} a→b",q,level["signed_water_a_to_b"][key],"mol/s")
        c.numeric(f"{label} native outward wet",q,native["node_outward"][wet],"mol/s",model="OpenPNM")
        c.numeric(f"{label} native outward gas",-float(q),native["node_outward"][0],"mol/s",model="OpenPNM")
        if target is not None:
            c.numeric("series free X_B",x,level["potential"][target],"dimensionless")
            c.numeric("series net free node",0,native["node_outward"][target],"mol/s",model="OpenPNM",scale=float(q))
        result[label] = {"fixture":a.definition(inputs,root),"native":native,"level":level}
    i,r = a.setup([[0,1],[1,2]],g=[1e-9,2e-9],xs=[-.2]*3,xb=-.22,volumes={2:.5})
    active = measure(i,r)
    c.numeric("supersaturated control middle node after activation",-.2,active["potential"][1],"dimensionless")
    c.numeric("supersaturated control local nucleus rate",o.Q,active["q"][1],"mol/s")
    c.numeric("supersaturated control downstream flux",0,active["signed_water_a_to_b"][1],"mol/s",scale=2e-11)
    result["series_equal_saturation_control"] = {"fixture":a.definition(i,r),"level":active}
    pn = a.network([[0,1]])
    pn["pore.diameter"] = [40e-6,60e-6]
    pn["throat.diameter"] = 20e-6
    pn.add_model(propname="throat.conduit_lengths",model=op.models.geometry.conduit_lengths.spheres_and_cylinders)
    phase = op.phase.Phase(network=pn)
    cd = float(o.P/(o.RG*o.T)*o.DIFF)
    phase["pore.stagnant_film_transport_coefficient"] = cd
    phase["throat.stagnant_film_transport_coefficient"] = cd
    vd._apply_reduced_stagnant_film_conductance_model({},{"network":pn,"air":phase})
    formula = phase["throat.stagnant_film_diffusive_conductance"].copy()
    native_lengths = pn["throat.conduit_lengths"].copy()
    for i,correct in enumerate(TARGETS["V01"]["conduit_lengths_m"]):
        c.numeric(f"segment {i} length",correct,native_lengths[0,i],"m",model="OpenPNM")
    c.numeric("geometry Eq. 2–3",TARGETS["V01"]["geometry_g"],formula[0],"mol/s")
    gn = a.native_diffusion([[0,1]],formula,{0:-.22,1:-.20})
    c.numeric("geometry-derived native flux",TARGETS["V01"]["geometry_g"]*o.D(".02"),
              gn["signed_water_a_to_b"][0],"mol/s",model="OpenPNM")
    result["geometry"] = {"lengths_m":native_lengths,"T_K":float(o.T),"P_Pa":float(o.P),"D_m2_s":float(o.DIFF),
                          "diameters_m":[40e-6,20e-6,60e-6],"center_spacing_m":1e-4,"g":formula,"native":gn}
    return result


def sign_case(c,xb,sign):
    inputs,root = wet_two(xb)
    hand = TARGETS[c.test]
    observed = measure(inputs,root)
    native = a.native_diffusion([[0,1]],[1e-9],{0:xb,1:-.2})
    q = float(hand["q"])
    for label,got in (("Eq. (17)",observed["q"][1]),("owner sum",observed["owner_records"][0]["net_mol_per_s"])):
        c.numeric(label,q,got,"mol/s",scale=2e-11)
    c.numeric("wet-node outward rate",q,native["node_outward"][1],"mol/s",model="OpenPNM",scale=2e-11)
    result = {"fixture":a.definition(inputs,root),"level":observed,"native":native}
    if sign:
        moved,post = a.clipped_step(inputs,root,1)
        actual = moved["state"]["pore.liquid_volume"][1]
        change = actual-.5e-15
        c.numeric("1 s store",hand["final_pL"],actual*1e15,"pL")
        c.numeric("1 s signed storage change",hand["delta_volume_m3"],change,"m³")
        c.numeric("1 s signed mass",hand["delta_mass_kg"],997.*change,"kg")
        c.numeric("1 s global vapor residual",0,moved["trace"]["signed_conservation"]["integrated_vapor_residual_mol"],
                  "mol",scale=2e-11)
        result["one_second"] = {"event":moved["trace"],"post":a.snapshot(inputs,moved["state"],post)}
        if sign<0:
            child = accepted(inputs,root)
            c.numeric("depletion clock",hand["depletion_s"],child["state"]["elapsed_time_s"],"s")
            c.expect("terminal pore zero",0.,float(child["state"]["pore.liquid_volume"][1]))
            result["depletion"] = report_event(inputs,child)
    else:
        trial = a.signed_step(inputs,root)
        c.expect("no event", "blocked", trial["status"])
        c.expect("equilibrium inventory",.5e-15,float(root["state"]["pore.liquid_volume"][1]))
        c.expect("no independent nucleus",False,any(r["identity_kind"]=="prospective_nucleus" for r in observed["owner_records"]))
        result["no_event"] = trial
    return result


def v05(c):
    pn = a.network([[0,1]])
    air = op.phase.Phase(network=pn)
    air["pore.pressure"] = float(o.P)
    bundle = {"network":pn,"air":air,"meta":{"top_channel":[0],"bottom_face":[]}}
    temp = np.full(2,float(o.T))
    sat = ensure_reduced_antoine_saturation_pressure(bundle,temperature_k=temp)
    c.numeric("Antoine saturation at 350.15 K",o.saturation(),sat[0],"Pa",model="OpenPNM")
    result = {}
    for h in (".99","1","1.000000000001","1.01"):
        xb,xs = float(o.potential(h)),float(o.potential(1))
        native = a.native_diffusion([[0,1]],[1e-9],{0:xb})
        x = native["potential"]
        # The dry scalar test preserves exact RH=1 by construction.
        rh = np.full(2,float(h))
        eq16 = detect_reduced_nucleation(bundle,{"pore_relative_humidity":rh,"pore_temperature_k":temp},{
            "pore.h2o_vapor_mole_fraction":-np.expm1(x),"pore.stagnant_gas_log_mole_fraction":x,
            "throat.stagnant_film_diffusive_conductance_dry":np.array([1e-9])})
        inputs,root = a.setup([[0,1]],xs=[xs]*2,xb=xb)
        state,pending,rate = a.refresh(inputs,root)
        signed = a.snapshot(inputs,state,rate)
        sites = [1] if float(h)>1 else []
        active = [1] if h=="1.01" else []
        c.numeric(f"{h} free dry X_B",xb,x[1],"dimensionless",model="OpenPNM")
        c.expect(f"{h} strict Eq. (16) and boundary exclusion",sites,eq16["nucleation_site_pores"].tolist())
        c.expect(f"{h} empty active set",active,np.flatnonzero(rate["vapor"]["pore.empty_equilibrium_active"]).tolist())
        c.expect(f"{h} no free storage",0.,float(state["pore.liquid_volume"].sum()))
        if active:
            c.numeric("Eq. (16) condensation sign",TARGETS["V05"]["nucleation_q"],
                      eq16["pore.eq16_nucleation_rate_change_mol_per_s"][1],"mol/s")
            c.numeric("Eq. (17) after activation",TARGETS["V05"]["nucleation_q"],signed["q"][1],"mol/s")
            c.expect("one new rate identity",1,len(signed["owner_records"]))
            c.expect("prospective identity zero",0,int(state["pore.prospective_nucleus_id"][1]))
            child = accepted(inputs,root)
            c.numeric("initial nucleus first real storage",1e-15,child["state"]["pore.liquid_volume"][1],"m³")
            c.numeric("initial nucleus timing",o.time(1,TARGETS["V05"]["nucleation_q"]),
                      child["state"]["elapsed_time_s"],"s")
            result["first_accumulation"] = report_event(inputs,child)
        result[h] = {"fixture":a.definition(inputs,root),"native_dry":native,"eq16_sites":sites,"level":signed}
    return result


def branch():
    return a.setup([[0,1],[1,2],[1,3],[1,4]],xs=[-.2]*5,xb=-.22,volumes={1:1},
                   diam=[35,20,10,5],pcap=[1,1,.8,.9,.95],tcap=[.1,.2,.1,.05])


def v06(c):
    inputs,root = branch()
    selection = select_reduced_invasion_candidates(inputs["network"],root["state"],inputs["capillary"])
    c.expect("branch first eligible",1,selection["records"][0]["candidate_throat_id"])
    pn = a.network([[0,1],[0,2],[0,3]])
    pn["throat.diameter"] = np.asarray([20,10,5])*1e-6
    pn["pore.volume"],pn["throat.volume"] = 1e-15,1e-16
    water = op.phase.Phase(network=pn)
    water["throat.surface_tension"],water["throat.contact_angle"] = .072,98.
    water.add_model(propname="throat.entry_pressure",model=op.models.physics.capillary_pressure.washburn)
    ip = op.algorithms.InvasionPercolation(network=pn,phase=water)
    ip.set_inlet_BC(pores=[0])
    ip.run()
    order = np.argsort(ip["throat.invasion_sequence"]).tolist()
    c.expect("eligible single-cluster order",[0,1,2],order,model="OpenPNM")
    for i,expected in enumerate(TARGETS["V06"]["pressure_pa"]):
        c.numeric(f"entry {i+1}",expected,water["throat.entry_pressure"][i],"Pa",model="OpenPNM")
        c.numeric(f"entry {i+1}",expected,inputs["capillary"]["throat.entry_pressure"][i+1],"Pa")
    checks = []
    for edges,diam,predicted in (
        ([[0,1],[1,2],[1,3],[2,4]],[35,20,10,40],1),
        ([[0,1],[1,2],[1,3],[1,4]],[35,20,20,5],1),
        ([[0,1],[1,3],[1,2],[1,4]],[35,10,20,5],2),
    ):
        i,r = a.setup(edges,diam=diam,xs=[-.2]*5,xb=-.22,volumes={1:1})
        got = select_reduced_invasion_candidates(i["network"],r["state"],i["capillary"])["records"][0]
        c.expect(f"frontier variant {len(checks)+1}",predicted,got["candidate_throat_id"])
        checks.append({"fixture":a.definition(i,r),"choice":got})
    return {"fixture":a.definition(inputs,root),"first":selection,"native_order":order,"extra":checks}


def v07(c):
    inputs,root = branch()
    first = accepted(inputs,root)
    second = accepted(inputs,first)
    h = TARGETS["V07"]
    c.numeric("throat time",h["throat_s"],first["state"]["elapsed_time_s"],"s")
    c.numeric("post-throat owner q",o.Q,first["rate"]["budget"]["records"][0]["net_mol_per_s"],"mol/s")
    c.numeric("target pore timing",h["pore_s"],second["transition"]["interval_s"],"s")
    c.numeric("paired total under unchanged piecewise q",h["total_s"],second["state"]["elapsed_time_s"],"s")
    c.numeric("target pore full",.8,second["state"]["pore.liquid_volume"][2]*1e15,"pL")
    c.numeric("total quantity",2,second["state"]["inventory_audit"]["total_liquid_volume_m3"]*1e15,"pL")
    partial = []
    for seconds in (.5,1,2):
        base = root if seconds<.553 else first
        dt = seconds-base["state"]["elapsed_time_s"]
        moved,post = a.clipped_step(inputs,base,dt)
        p = moved["state"]
        expected = next(row for row in h["fixed_rate_history"] if row["s"]==seconds)
        for element,tid in (("throat",1),("pore",2)):
            volume = p[f"{element}.liquid_volume"][tid]*1e15
            c.numeric(f"{seconds}s {element}",expected[f'{"target" if element=="pore" else "throat"}_pL'],
                      volume,"pL",scale=1)
        partial.append({"requested_elapsed_s":seconds, "event":moved["trace"],"post":a.snapshot(inputs,p,post)})
    return {"fixture":a.definition(inputs,root),"initial":measure(inputs,root),
            "events":[report_event(inputs,x) for x in (first,second)],"partial_probes":partial}


def v08(c):
    output = {}
    for name,xs,q2 in (("single",-.22,0.),("opposing",-.23,-5e-12)):
        edges = [[0,1],[1,2],[2,3],[3,4]]
        inputs,root = a.setup(edges,xs=[-.2,-.2,xs,xs,-.2],xb=-.22,channels=(0,4),
                              volumes={1:1,2:1},owners={1:11,2:11},attached={1:(1,2,1.,True)})
        level = measure(inputs,root)
        native = a.native_diffusion([[0,1],[2,3],[3,4]],[1e-9]*3,{0:-.22,1:-.20,2:xs,4:-.22})
        c.numeric(name+" P1 condensation",o.Q,level["q"][1],"mol/s")
        c.numeric(name+" P2 evaporation",q2,level["q"][2],"mol/s",scale=2e-11)
        c.numeric(name+" P2 native outward",q2,native["node_outward"][2],"mol/s",model="OpenPNM",scale=2e-11)
        c.expect(name+" single owner", [11], [r["identity_id"] for r in level["owner_records"]])
        c.numeric(name+" Eq. (18)",float(o.Q)+q2,level["owner_records"][0]["net_mol_per_s"],"mol/s")
        child = accepted(inputs,root)
        c.numeric(name+" throat time",TARGETS["V08"][name+"_throat_s"],
                  child["state"]["elapsed_time_s"],"s")
        c.numeric(name+" nonlocal throat 2 credit",.1,child["state"]["throat.liquid_volume"][2]*1e15,"pL")
        c.expect(name+" full pores unchanged",[1e-15,1e-15],child["state"]["pore.liquid_volume"][[1,2]].tolist())
        expected_after = float(o.Q)+2*q2
        c.numeric(name+" new nodal boundary after throat fill",expected_after,
                  child["rate"]["budget"]["records"][0]["net_mol_per_s"],"mol/s")
        body = accepted(inputs,child)
        c.numeric(name+" target pore duration after refresh",o.time(1,expected_after),
                  body["transition"]["interval_s"],"s")
        c.numeric(name+" target pore credit",1.,body["state"]["pore.liquid_volume"][3]*1e15,"pL")
        output[name] = {"fixture":a.definition(inputs,root),"level":level,"native":native,
                        "events":[report_event(inputs,k) for k in (child,body)]}
    c.unsupported("Internal hydraulic liquid flux","Quasi-static IP specifies volume placement only")
    return output


def v09(c):
    inputs,root = wet_two(-.18)
    level = measure(inputs,root)
    child = accepted(inputs,root)
    row = child["transition"]["ledger"][0]
    c.expect("selected dry gas path",[0,1],row["gas_path_pores"])
    c.expect("no imposed displacement pressure",None,row["applied_gas_over_liquid_pressure_pa"])
    c.numeric("60 degree gas-entry threshold",TARGETS["V09"]["threshold_pa"],row["threshold_pa"],"Pa")
    c.numeric("owner signed Eq. (18)",-o.Q,level["owner_records"][0]["net_mol_per_s"],"mol/s")
    c.numeric("complete recession",TARGETS["V09"]["depletion_s"],child["state"]["elapsed_time_s"],"s")
    c.numeric("withdrawn body",-0.5,row["stored_signed_m3"]*1e15,"pL")
    c.expect("zero terminal ownership",-1,int(child["state"]["pore.liquid_owner_id"][1]))
    return {"fixture":a.definition(inputs,root),"level":level,"event":report_event(inputs,child)}


def v10(c):
    h = TARGETS["V10"]
    conductance = [float(o.D(str(v))*o.PL*o.RHO/o.MW/o.D(".125")) for v in (.25,.1)]
    inputs,root = a.setup([[0,1],[0,2]],xs=[-.25,-.125,-.375],xb=-.25,
                          volumes={1:.875,2:.4},g=conductance)
    first = accepted(inputs,root)
    row = first["transition"]
    c.numeric("mixed common interval",h["dt_s"],row["interval_s"],"s")
    c.numeric("mixed growing store",h["growth_pL"],row["ledger"][0]["stored_signed_m3"]*1e15,"pL")
    c.numeric("mixed withdrawal store",h["withdrawal_pL"],row["ledger"][1]["stored_signed_m3"]*1e15,"pL")
    c.numeric("remaining evaporating store",h["retreat_pL"],first["state"]["pore.liquid_volume"][2]*1e15,"pL")
    c.numeric("mixed net storage",h["net_pL"],row["signed_conservation"]["net_stored_m3"]*1e15,"pL")
    pn,cap,state,args = mixed_prescribed(.875,.4)
    plan = a.plan_signed_interval(pn,state,cap,[],args,DRAINAGE,np.ones(pn.Nt))
    synthetic = a.stage_signed_interval(pn,state,cap,[],plan)["trace"]
    c.numeric("prescribed equal-magnitude independent clock",.5,synthetic["interval_s"],"s")
    tied_inputs,tied_root = native_mixed(growth=.5,withdrawal=.5)
    tied_inputs["vapor"][a.d.mb.XS][1:] = [-.125,-.375]
    tied_inputs["vapor"][a.d.mb.G][:] = 2.**-26
    tied_inputs["boundary"]["channel_log_xb"] = -.25
    tied = accepted(tied_inputs,tied_root)
    c.expect("exact common tie",[True,True],[r["limiting"] for r in tied["transition"]["ledger"]])
    c.numeric("tie time",o.time(".5",2.**-29),tied["state"]["elapsed_time_s"],"s")
    return {"fixture":a.definition(inputs,root),"level":measure(inputs,root),
            "event":report_event(inputs,first),"prescribed":synthetic,"tie":report_event(tied_inputs,tied)}


def v11(c):
    inputs,root = a.setup([[0,1],[1,2],[2,3]],xs=[-.2]*4,xb=-.22,channels=(0,3),
                          volumes={1:1,2:.5},attached={1:(1,2,.9,False)})
    initial = measure(inputs,root)
    merged = accepted(inputs,root)
    c.expect("two independent owners",[11,12],[r["identity_id"] for r in initial["owner_records"]])
    c.expect("one owner after contact",[11],[r["identity_id"] for r in merged["rate"]["budget"]["records"]])
    c.expect("bridge now has both contacts",[True,True],merged["state"]["throat.endpoint_contact"][1].tolist())
    c.expect("hand-labeled merged graph",[[1,2]],o.component_sets([1,2],[(1,2)]))
    c.numeric("merge fill interval",o.time(".01",o.Q),merged["state"]["elapsed_time_s"],"s")
    c.numeric("merge pore-2 simultaneous credit",.51,merged["state"]["pore.liquid_volume"][2]*1e15,"pL")
    terminal,loop = t5(),t6()
    lineage = terminal["known_terminal_split"][0]["children"]
    c.expect("bridge split owner lineage",[10,11],[r["owner_id"] for r in lineage])
    c.expect("bridge split pore components",TARGETS["V11"]["bridge"],[r["pores"] for r in lineage])
    for row,want in zip(lineage,(1.04,.5)):
        c.numeric("split inherited volume "+str(row["owner_id"]),want,row["inherited_liquid_m3"]*1e15,"pL")
    c.expect("bridge split target claim rebound",11,terminal["rebound_pending"][0]["owner_id"])
    c.expect("loop partial then terminal preserves restart",True,loop["restart_exact"])
    c.expect("alternate loop wet components",TARGETS["V11"]["loop"],
             [r["pores"] for r in loop["zero_time_graph"]["subcomponents"]])
    c.expect("bridge interruption ambiguous node",2,terminal["native_onset"]["evidence"]["ambiguous_interfaces"][0]["pore"])
    c.unsupported("Ambiguous bridge onset","Attribution to the surviving owner is not unique")
    return {"merge_fixture":a.definition(inputs,root),"merge":report_event(inputs,merged),
            "terminal_split":terminal,"alternate_loop":loop}


def v12(c):
    output = {"forced_loop":t7(),"endpoint_probes":[],"blocked_attachments":[]}
    for label,fraction in (("empty",0.),("least_scale",1e-18),("tiny",8.81e-14),("finite",.5),
                           ("previous_float",np.nextafter(1.,0.)),("full",1.)):
        # At full, target P2 is a supplied equilibrium with its own gas path.
        # Below full, P2 is gas and sits between equal-g conductances to P0 and P1.
        inputs,root = a.setup([[0,1],[1,2],[0,2]],xs=[-.25,-.125,-.375],xb=-.25,
                              g=[1e-9,1e-9,2e-9],volumes={1:1},
                              attached={1:(1,2,fraction,False)} if fraction else None)
        if label=="previous_float":
            # Use the actual neighbor of the stored SI throat capacity.
            st = root["state"]
            values = st["throat.liquid_volume"].copy()
            values[1] = np.nextafter(st["throat.liquid_capacity"][1],0.)
            st = a.build_evolution_state(inputs["network"],{**st,"throat.liquid_volume":values},
                inputs["capillary"],pore_owner=st["pore.liquid_owner_id"],throat_owner=st["throat.liquid_owner_id"],
                source_pore=st["throat.invasion_source_pore"],target_pore=st["throat.invasion_target_pore"],
                endpoint_contact=st["throat.endpoint_contact"])
            root = {**root,"state":st}
        level = measure(inputs,root)
        q_expected = TARGETS["V12"][("full" if label=="full" else "partial")+"_q_mol_s"]
        c.numeric(label+" owner rate",q_expected,level["owner_records"][0]["net_mol_per_s"],"mol/s")
        c.numeric(label+" target Eq. (17)",-2.5e-10 if label=="full" else 0.,level["q"][2],"mol/s",scale=2.5e-10)
        c.expect(label+" active conduit",0. if label=="full" else 1e-9,float(level["active_conductance"][1]))
        st = root["state"]
        v = float(st["throat.liquid_volume"][1])
        c.expect(label+" raw volume preserved",v,float(level["state"]["throat.liquid_volume"][1]))
        output["endpoint_probes"].append({"label":label,"fixture":a.definition(inputs,root),"level":level})
        if label=="full":
            trial = a.signed_step(inputs,root)
            c.expect("bounded fixed boundary full morphology refuses","blocked",trial["status"])
            output["fixed_boundary_trial"] = trial
    cap = float(output["endpoint_probes"][-1]["level"]["state"]["throat.liquid_capacity"][1])
    ref = math.ulp(cap)/float(o.volume(TARGETS["V12"]["partial_q_mol_s"]))
    output["clock_probe"] = {"reference_clock_s":1.,"clock_ulp_s":math.ulp(1.),"local_refill_s":ref,
                              "accepted_cycle":False,"prescribed_morphology_only":True}
    for scale in (1.,.1,10.):
        for fraction in (1.,8.81e-14):
            xs = [-.25,-.375,-.45,-.125]
            i,r = a.setup([[0,1],[1,2],[0,2],[0,3]],xs=xs,xb=-.25,g=[1e-9]*4,
                diam=[40,20,20,20],volumes={1:1,3:.875},attached={1:(1,2,fraction,False)},
                tcap=[.1,.1*scale,.1,.1])
            before = a.d._digest(r)
            refusal = a.signed_step(i,r)
            c.expect(f"ML-11/13 {scale:g}:{fraction:g} refusal",
                     "remaining_contact_has_no_supported_full_source",refusal.get("reason"))
            c.expect(f"ML-11/13 {scale:g}:{fraction:g} rollback",before,a.d._digest(r))
            c.numeric(f"ML-13 {scale:g}:{fraction:g} raw parcel",.1e-15*scale*fraction,
                      r["state"]["throat.liquid_volume"][1],"m³")
            c.expect(f"ML-13 {scale:g}:{fraction:g} active flag",fraction==1.,
                     bool(r["state"]["throat.inventory_active"][1]))
            output["blocked_attachments"].append({"fixture":a.definition(i,r),"scale":scale,"fraction":fraction,
                                                   "trial":refusal})
    c.unsupported("Autonomous cycling with the attached-throat endpoint", "No admissible positive-time step at full")
    return output


CASES = (v01,lambda c:sign_case(c,-.22,1),lambda c:sign_case(c,-.18,-1),lambda c:sign_case(c,-.2,0),
         v05,v06,v07,v08,v09,v10,v11,v12)


def main(out, selected):
    out.mkdir(parents=True,exist_ok=True)
    (out/"manual_targets.json").write_text(json.dumps(TARGETS,default=o.default_json,indent=2),encoding="utf-8")
    rows,matrix = [],[]
    for idx,run in enumerate(CASES,1):
        key = f"V{idx:02}"
        if selected and key not in selected:
            continue
        c = Case(key)
        try:
            evidence = run(c)
        except Exception as exc:
            evidence = {"exception":traceback.format_exc()}
            c.record("execution","Level A",None,str(exc),None,"FAIL")
        write_json(out/f"{key}.json",{"comparisons":c.rows,"evidence":evidence,"A0-R":{"status":"NOT_RUN"}})
        rows.extend(c.rows)
        counts = {s:sum(r["status"]==s for r in c.rows) for s in ("PASS","FAIL","UNSUPPORTED","BLOCKED")}
        matrix.append({"case":key,"checks":counts,"A0-R":"NOT_RUN",
                       "status":"FAIL" if counts["FAIL"] else "PASS_WITH_LIMITS" if counts["UNSUPPORTED"] else "PASS"})
        print(key,counts,flush=True)
        op.Workspace().clear()
    write_json(out/"comparison_matrix.json",matrix)
    with (out/"comparisons.csv").open("w",encoding="utf-8",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return int(any(r["status"]=="FAIL" for r in rows))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out",type=Path,default=OUT)
    cli.add_argument("--case",nargs="*")
    args = cli.parse_args()
    raise SystemExit(main(args.out,args.case))
