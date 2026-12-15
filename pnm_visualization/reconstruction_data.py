"""Adapters for the saved A0-R1.0 evidence and explicit geometry sources."""
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .snapshot import Field, Geometry, Snapshot, _vtk_geometry

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"outputs/structured_main/manual_reference_case/diagnostics/a0_r1_0"
ACCEPTANCE = ROOT/"tmp/a0_r1_0/final_acceptance.json"
FIXTURE = ROOT/"tests/a0_r1_0/adapters.py"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    def restore(item):
        if set(item)=={"$array","shape","dtype"}:
            dtype = np.dtype(item["dtype"])
            if dtype.kind not in "biufU":
                raise ValueError(f"Unsupported evidence dtype {dtype}")
            return np.asarray(item["$array"],dtype=dtype).reshape(item["shape"])
        return item
    return json.loads(path.read_text(encoding="utf-8-sig"),object_hook=restore)


def geometry_from_mapping(mapping):
    """Use a read-only OpenPNM network or explicit SI result mapping."""
    xyz,edges = mapping["pore.coords"],mapping["throat.conns"]
    return Geometry(xyz,edges,np.arange(len(xyz)),np.arange(len(edges)),
                    pore_diameter=mapping.get("pore.diameter"),throat_diameter=mapping.get("throat.diameter"))


def load_geometry(path):
    """Read SI geometry from NPZ, a CSV pair, ASCII legacy VTK or exported VTP."""
    if path.suffix==".npz":
        with np.load(path,allow_pickle=False) as data:
            return geometry_from_mapping(data)
    if path.is_dir():
        pores = np.genfromtxt(path/"pores.csv",delimiter=",",names=True,ndmin=1)
        throats = np.genfromtxt(path/"throats.csv",delimiter=",",names=True,ndmin=1)
        mapping = {"pore.coords":np.column_stack([pores[k] for k in ("x_m","y_m","z_m")]),
                   "throat.conns":np.column_stack([throats[k] for k in ("pore_a","pore_b")]).astype(int)}
        for kind,table in (("pore",pores),("throat",throats)):
            if "diameter_m" in table.dtype.names:
                mapping[kind+".diameter"] = table["diameter_m"]
        return geometry_from_mapping(mapping)
    if path.suffix==".vtk":
        xyz,edges,_ = _vtk_geometry(path)
        return geometry_from_mapping({"pore.coords":xyz,"throat.conns":edges})
    if path.suffix==".vtp":
        from .reconstruction_export import read_vtp
        xyz,edges,pore,throat = read_vtp(path)
        return Geometry(xyz,edges,np.arange(len(xyz)),np.arange(len(edges)),
                        pore_diameter=pore.get("pore.diameter"),throat_diameter=throat.get("throat.diameter"))
    raise ValueError(f"Unsupported geometry source {path}")


def verified_fixture_constants():
    """Read the exact coordinate spacing and diameter from the accepted fixture."""
    expected = read(ACCEPTANCE)["artifacts"][FIXTURE.relative_to(ROOT).as_posix()]
    if digest(FIXTURE)!=expected:
        raise ValueError("Original fixture source differs from the accepted version")
    functions = {node.name:node for node in ast.parse(FIXTURE.read_text(encoding="utf-8")).body
                 if isinstance(node,ast.FunctionDef)}
    spacing = next(node.right.value for node in ast.walk(functions["network"])
                   if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Mult)
                   and ast.unparse(node.left)=="np.arange(n)")
    diameter = next(node.value.value for node in ast.walk(functions["setup"])
                    if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])=="pn['pore.diameter']")
    return spacing,diameter,expected


@dataclass(frozen=True)
class Case:
    title: str
    reference: str
    frames: tuple
    method: str
    fields: str
    limitation: str = ""


# Frame tuples are (display name, fixture path, result path). Dictionary keys
# preserve the original saved case and stage, even when the network is shared.
CASES = {
    "v01":Case("Vapor diffusion","g_comparison_matrix",(
        ("Free gas node","series/fixture","series/level"),("Direct flux","direct/fixture","direct/level"),
        ("Middle node activates","series_equal_saturation_control/fixture","series_equal_saturation_control/level"),
        ("Measured conduit fixture","geometry","geometry/native")),
        "conduits and nodal X_B","X_B, signed vapor flux, conduit lengths and conductance"),
    "v02":Case("Condensation","a_two_pore_signs",(
        ("Initial equilibrium interface","fixture","level"),("After 1 s","fixture","one_second/post")),
        "signed rate and stored water","signed pore and edge rates, liquid inventory"),
    "v03":Case("Evaporation","a_two_pore_signs",(
        ("Initial inventory","fixture","level"),("After 1 s","fixture","one_second/post"),
        ("Complete depletion","fixture","depletion/post")),"signed rate and stored water","signed exchange, residual liquid"),
    "v04":Case("Equilibrium","a_two_pore_signs",(("No signed event","fixture","level"),),
        "zero-rate verification","signed rate, unchanged inventory"),
    "v05":Case("Nucleation","g_comparison_matrix",(
        ("RH 0.99",".99/fixture",".99/level"),("RH 1.00","1/fixture","1/level"),
        ("Near numerical threshold","1.000000000001/fixture","1.000000000001/level"),
        ("RH 1.01 · zero-volume nucleus","1.01/fixture","1.01/level"),
        ("First physical credit","1.01/fixture","first_accumulation/post")),
        "boundary RH and active sites","X_B, prospective nucleus ID, phase rate, first storage"),
    "v06":Case("Invasion priority","b_branch_priority_and_time",(("Eligible frontier","fixture",None),),
        "Washburn pressure by eligible throat","pressure, eligible winner, native monotone order"),
    "v07":Case("Condensation-driven invasion","b_branch_priority_and_time",(
        ("Initial source","fixture","initial"),("Throat filled","fixture","events/0/post"),
        ("Target filled","fixture","events/1/post")),
        "staged storage history","pore and throat inventory, time, refreshed owner rate"),
    "v08":Case("Nonlocal redistribution","c_nonlocal_redistribution",(
        ("Single-sided condensation","single/fixture","single/level"),
        ("Opposing exchange","opposing/fixture","opposing/level"),
        ("Throat receives storage","opposing/fixture","opposing/events/0/post"),
        ("Target receives storage","opposing/fixture","opposing/events/1/post")),
        "signed exchanges and nonlocal storage","pore rate, owner rate, liquid storage"),
    "v09":Case("Evaporation-driven recession","g_comparison_matrix",(
        ("Gas-connected retreat","fixture","level"),("Accepted depletion","fixture","event/post")),
        "gas path and stored water","entry pressure, signed rate, terminal inventory"),
    "v10":Case("Mixed signs and common time","d_mixed_owner_clock",(
        ("Two independent owners","fixture","level"),("Common step completed","fixture","event/post")),
        "shared interval and signed storage","per-owner signed rates, pore volumes, ledger"),
    "v11":Case("Merge, split and alternate loop","e_merge_bridge_and_loop",(
        ("Before contact","merge_fixture",None),("Contact completed","merge_fixture","merge/post")),
        "merged network plus saved lineage","contacts, owner IDs, split inheritance and loop inventory",
        "Split and loop are saved as summaries without full spatial fields. Shown as measured lineage and storage, not positioned geometry."),
    "v12":Case("Reversal and interface switching","f_endpoint_and_contact_limits",(
        ("One ULP below full","endpoint_probes/4/fixture","endpoint_probes/4/level"),
        ("Exactly full","endpoint_probes/5/fixture","endpoint_probes/5/level")),
        "fixed-boundary endpoint probes and rollback","signed exchange, throat occupancy, refusal and raw parcel",
        "Forced rewet is saved as a throat history without full per-frame fields. No accepted autonomous cycle."),
}


def get(data,path):
    for key in path.split("/"):
        data = data[int(key)] if isinstance(data,list) else data[key]
    return data


STATE_UNITS = {"liquid_volume":"m³","liquid_capacity":"m³","liquid_owner_id":"1",
               "prospective_nucleus_id":"1"}


def snapshot(case_id,evidence,frame,geometry_constants,source):
    label,fixture_path,state_path = frame
    fixture = get(evidence,fixture_path)
    level = get(evidence,state_path) if state_path else {}
    spacing,pore_diameter,fixture_sha = geometry_constants
    geometry_only = case_id=="v01" and fixture_path=="geometry"
    if "coords_m" in fixture:
        xyz,edges = fixture["coords_m"],fixture["edges"]
        dp,dt = fixture["pore_diameter_m"],fixture["diameter_m"]
    elif geometry_only:
        # Two-pore conduit benchmark, exact saved center spacing and diameters.
        xyz = [[0.,0.,0.],[fixture["center_spacing_m"],0.,0.]]
        edges = np.array([[0,1]])
        dp,dt = np.array(fixture["diameters_m"])[[0,2]],np.array(fixture["diameters_m"])[[1]]
    else:
        edges = fixture["edges"]
        n = 1+int(np.max(edges))
        xyz = np.c_[np.arange(n)*spacing,np.zeros((n,2))]
        dp = np.full(n,pore_diameter)
        dt = fixture["diameter_m"]
    geom = Geometry(xyz,edges,np.arange(len(xyz)),np.arange(len(edges)),dp,dt)
    fields = {}

    def attach(key,data,unit,path):
        values = np.asarray(data)
        association = key.split(".")[0]
        fields[key] = Field(values,association,unit,np.isfinite(values),path,label)

    if geometry_only:
        attach("throat.diffusive_conductance",fixture["g"],"mol/s","geometry/g")
        for i,k in enumerate(("pore_i_length","conduit_length","pore_j_length")):
            attach("throat."+k,fixture["lengths_m"][:,i],"m","geometry/lengths_m")
        for key,value,unit in (("temperature",fixture["T_K"],"K"),("gas_pressure",fixture["P_Pa"],"Pa")):
            attach("pore."+key,np.full(len(xyz),value),unit,"geometry")
    else:
        inventory = level.get("state",fixture["inventory"])
        for k,values in inventory.items():
            if "." in k and k.split(".")[1] in STATE_UNITS:
                attach(k,values,STATE_UNITS[k.split(".")[1]],state_path or fixture_path)
        channels = fixture["boundary"]["channel_pores"]
        attach("pore.channel_boundary",np.isin(geom.pore_ids,channels),"1",fixture_path+"/boundary")
        attach("pore.X_B_saturation",fixture["xs"],"1",fixture_path+"/xs")
        attach("throat.prescribed_conductance",fixture["prescribed_g"],"mol/s",fixture_path+"/prescribed_g")
        contacts = level.get("contacts",inventory.get("throat.endpoint_contact"))
        if contacts is not None:
            for idx in (0,1):
                attach("throat.liquid_contact_"+str(idx),contacts[:,idx],"1",state_path or fixture_path)
        if case_id=="v05":
            # RH is only physical on this case's Antoine inputs.
            saturation = 110000.*(-np.expm1(fixture["xs"]))
            attach("pore.relative_humidity",110000.*(-np.expm1(level["potential"]))/saturation,"1",
                   state_path+" potential / fixture saturation potential")
    for key,source_key,unit in (
        ("pore.X_B","potential","1"),("pore.liquid_phase_change_rate","q","mol/s"),
        ("throat.signed_vapor_flux_a_to_b","signed_water_a_to_b","mol/s"),
        ("throat.active_vapor_conductance","active_conductance","mol/s"),
    ):
        if source_key in level:
            attach(key,level[source_key],unit,state_path+"/"+source_key)
    for kind in ("pore","throat"):
        v = fields.get(kind+".liquid_volume")
        if v is not None:
            cap = fields[kind+".liquid_capacity"].values
            attach(kind+".liquid_saturation",np.divide(v.values,cap,out=np.zeros_like(cap),where=cap>0),
                   "1","saved liquid volume / saved liquid capacity")
    if case_id=="v06":
        pressure = np.full(len(edges),np.nan)
        for row in evidence["first"]["frontier"]:
            pressure[row["candidate_throat_id"]] = row["entry_pressure_pa"]
        attach("throat.entry_pressure",pressure,"Pa","first/candidate_records")
    balance = level.get("balance")
    owner_check = None
    if balance is not None:
        expected = level["q"].sum()
        attributed = sum(row["net_mol_per_s"] for row in level["owner_records"])
        if abs(attributed-expected)>balance["tolerance_mol_per_s"]:
            raise ValueError("Saved owner sum differs from the saved local phase-change rates")
        owner_check = {"net_mol_s":float(attributed),"pore_rate_sum_mol_s":float(expected),
                       "abs_error_mol_s":float(abs(attributed-expected)),
                       "tolerance_mol_s":balance["tolerance_mol_per_s"]}
    return Snapshot(geom,fields,{"stage":label,"source":str(source),"fixture_path":fixture_path,
        "state_path":state_path,"elapsed_s":level.get("state",{}).get("elapsed_time_s"),
        "geometry_provenance":"original fixture replay with explicit coordinates" if "coords_m" in fixture else
            "saved dimensions and exact two-pore constructor" if geometry_only else
            "saved connectivity/throat diameters and verified original fixture coordinate/pore-diameter definitions",
        "constructor_sha256":fixture_sha,"owner_rate_check":owner_check})
