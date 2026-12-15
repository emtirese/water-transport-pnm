"""Editable ASCII VTP and exact round-trip validation."""
import json
import xml.etree.ElementTree as ET

import numpy as np


def write_json(path,value):
    with path.open("x",encoding="utf-8") as file:
        json.dump(value,file,indent=2,allow_nan=False)


def _array(node,name,values,components=1):
    x = np.asarray(values)
    kind = "Float64" if x.dtype.kind=="f" else "Int64"
    values = x if kind=="Float64" else x.astype(np.int64)
    item = ET.SubElement(node,"DataArray",type=kind,Name=name,format="ascii",
                         NumberOfComponents=str(components))
    item.text = " ".join(map(str,values.reshape(-1).tolist()))


def _payload(snapshot):
    g = snapshot.geometry
    pore = {"pore.id":g.pore_ids,"pore.diameter":g.pore_diameter}
    throat = {"throat.id":g.throat_ids,"throat.diameter":g.throat_diameter}
    for k,f in snapshot.fields.items():
        target = pore if f.association=="pore" else throat
        target[k] = f.values
        if not f.valid.all():
            target[k+".valid"] = f.valid
    return pore,throat


def write_vtp(path,snapshot):
    g = snapshot.geometry
    vtk = ET.Element("VTKFile",type="PolyData",version="0.1",byte_order="LittleEndian")
    poly = ET.SubElement(vtk,"PolyData")
    piece = ET.SubElement(poly,"Piece",NumberOfPoints=str(len(g.coords)),NumberOfLines=str(len(g.conns)),
                          NumberOfVerts="0",NumberOfStrips="0",NumberOfPolys="0")
    for name,payload in zip(("PointData","CellData"),_payload(snapshot)):
        e = ET.SubElement(piece,name)
        for k,v in payload.items():
            if v is not None:
                _array(e,k,v)
    _array(ET.SubElement(piece,"Points"),"coordinates",g.coords,3)
    links = ET.SubElement(piece,"Lines")
    _array(links,"connectivity",g.conns)
    _array(links,"offsets",2*np.arange(1,len(g.conns)+1))
    with path.open("xb") as file:
        ET.ElementTree(vtk).write(file,encoding="utf-8",xml_declaration=True)


def read_vtp(path):
    piece = ET.parse(path).find("./PolyData/Piece")
    if piece is None:
        raise ValueError("Expected uncompressed ASCII PolyData")

    def decode(node):
        if node.attrib.get("format","ascii")!="ascii":
            raise ValueError("Only ASCII VTP is supported")
        kind = float if node.attrib["type"].startswith("Float") else np.int64
        return np.fromstring(node.text or "",sep=" ",dtype=kind)

    xyz = decode(piece.find("./Points/DataArray")).reshape(-1,3)
    if len(xyz)!=int(piece.attrib["NumberOfPoints"]):
        raise ValueError("Point count mismatch")
    edges = decode(piece.find("./Lines/DataArray[@Name='connectivity']")).reshape(-1,2)
    offsets = decode(piece.find("./Lines/DataArray[@Name='offsets']"))
    if not np.array_equal(offsets,2*np.arange(1,len(edges)+1)) or len(edges)!=int(piece.attrib["NumberOfLines"]):
        raise ValueError("Expected only two-point throat lines")
    data = [{a.attrib["Name"]:decode(a) for a in piece.findall(f"./{tag}/DataArray")}
            for tag in ("PointData","CellData")]
    return xyz,edges,*data


def validate_export(snapshot,path):
    g = snapshot.geometry
    xyz,edges,*data = read_vtp(path)
    np.testing.assert_array_equal(xyz,g.coords)
    np.testing.assert_array_equal(edges,g.conns)
    for observed,expected in zip(data,_payload(snapshot)):
        for k,v in expected.items():
            if v is not None:
                np.testing.assert_array_equal(observed[k],v)
    return {"vtk_coordinate_unit":"m","exact_geometry_and_arrays":True,
            "points":len(xyz),"lines":len(edges),"minimum_coordinate_m":xyz.min(axis=0).tolist(),
            "maximum_coordinate_m":xyz.max(axis=0).tolist(),
            "pore_diameter_range_m":[float(g.pore_diameter.min()),float(g.pore_diameter.max())],
            "throat_diameter_range_m":[float(g.throat_diameter.min()),float(g.throat_diameter.max())]}


def validate_physics(snapshot):
    fields = snapshot.fields
    edges = snapshot.geometry.conns
    report = {"fields":{},"phases":"gas network and saved liquid inventory; no solid mesh"}
    for k,f in fields.items():
        values = f.values[f.valid]
        report["fields"][k] = {"unit":f.unit,"source_key":f.source,"valid_count":int(f.valid.sum()),
            "range":[float(values.min()),float(values.max())] if len(values) else None}
    q_key,x_key,g_key = "throat.signed_vapor_flux_a_to_b","pore.X_B","throat.active_vapor_conductance"
    if all(k in fields for k in (q_key,x_key,g_key)):
        values = fields[x_key].values
        computed = fields[g_key].values*(values[edges[:,1]]-values[edges[:,0]])
        np.testing.assert_array_equal(fields[q_key].values,computed)
        report["signed_conduit_flux_verified"] = True
    volume_sum = 0.
    for kind in ("pore","throat"):
        volume = fields.get(kind+".liquid_volume")
        if volume is None:
            continue
        cap = fields[kind+".liquid_capacity"].values
        v = volume.values
        if np.any((v<0)|(v>cap)):
            raise ValueError("Saved liquid volume violates capacity")
        volume_sum += float(np.sum(v))
        sat = fields[kind+".liquid_saturation"].values
        report[kind+"_liquid"] = {"positive_inventory_count":int(np.count_nonzero(v)),
            "full_count":int(np.count_nonzero((v==cap)&(cap>0))),
            "total_m3":float(v.sum()),"saturation_range":[float(sat.min()),float(sat.max())]}
    if "pore.liquid_volume" in fields:
        owners = np.unique(np.concatenate([fields[k+".liquid_owner_id"].values for k in ("pore","throat")]))
        xs = fields["pore.liquid_volume"].values
        tv = fields["throat.liquid_volume"].values
        reach = {int(i):{int(i)} for i in np.flatnonzero(xs>0)}
        contact = np.column_stack([fields["throat.liquid_contact_"+str(i)].values for i in (0,1)])
        for (u,v),full_link,size in zip(edges,contact.all(axis=1),tv):
            if full_link and size>0 and u in reach and v in reach:
                group = reach[u]|reach[v]
                for p in group:
                    reach[p] = group
        report.update(liquid_volume_m3=volume_sum,physically_empty=float(volume_sum)==0.,
                      saved_owner_count=int(np.count_nonzero(owners>=0)),
                      connected_wet_pore_components=[list(g) for g in sorted({tuple(sorted(v)) for v in reach.values()})],
                      positive_throats_without_contact=np.flatnonzero((tv>0)&~contact.any(axis=1)).tolist())
    return report
