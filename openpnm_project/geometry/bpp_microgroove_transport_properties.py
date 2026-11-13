"""G2a dry property/BC adapter. No solve, liquid state or production dispatch.

GDL constitutive models are evaluated on a private GDL-only reference through
the shared setup_case and heat/vapor property functions. Rectangular branches
are assigned separate geometry; spherical models never see added elements.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np
import openpnm as op
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..config import load_main_config
from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL
from ..steps.case_setup import setup_case
from ..steps.vapor_diffusion import (
    _apply_reduced_stagnant_film_conductance_model,
    h2o_mole_fraction_to_stagnant_mole_fraction, stagnant_mole_fraction_to_log_variable,
)
from ..steps.heat_transfer import _thermal_settings, _effective_lattice_thermal_conductance, _add_linear_reservoir
from ..steps.operating_point_boundary_conditions import derive_boundary_conditions
from ..geometry import directional_effective_conductivity
from .bpp_microgrooves import ROOT, build_paired_microgroove_geometry
from .gdl_groove_interface import structured_top_control_areas, map_gdl_groove_interfaces
from ..diagnostics.bpp_microgroove_readiness import validate_interface_geometry, validate_mouth_geometry, bpp_feasibility

CATEGORIES = {"gdl_gdl":"throat.gdl", "groove_axial":"throat.groove_axial",
              "gdl_groove_interface":"throat.gdl_groove_interface", "groove_channel_mouth":"throat.groove_channel_mouth"}
VAPOR = "throat.stagnant_film_diffusive_conductance"
THERMAL = "throat.thermal_conductance"
SHARED_GAS_PROPERTIES = ("pore.h2o_vapor_diffusivity", "throat.h2o_vapor_diffusivity",
                         "pore.stagnant_film_transport_coefficient", "throat.stagnant_film_transport_coefficient")


def unresolved_parameters():
    """No hidden physical defaults for unmeasured interface/shape parameters."""
    return {"gas_open_fraction":None, "gas_open_status":"UNRESOLVED", "gas_open_assumption":None,
        "thermal_interface_area_fraction":None, "thermal_interface_status":"UNRESOLVED", "thermal_interface_assumption":None,
        "wall_roof_volume_fraction":None, "wall_status":"UNRESOLVED", "wall_assumption":None,
        "allow_closed_gas_interface":False, "allow_closed_thermal_interface":False,
        "thermal_mouth_mode":"adiabatic", "wall_model":"partitioned_lumped_gas_conduction"}


def assumed_test_parameters():
    """Explicit numerical assembly example, never a calibrated model default."""
    return {**unresolved_parameters(), "gas_open_fraction":.5, "gas_open_status":"ASSUMED",
        "gas_open_assumption":"G2a uncalibrated half-open numerical preparation example; not measured",
        "thermal_interface_area_fraction":1., "thermal_interface_status":"ASSUMED",
        "thermal_interface_assumption":"G2a ideal projected thermal exchange area; independent of gas-opening fraction",
        "wall_roof_volume_fraction":1/3, "wall_status":"ASSUMED",
        "wall_assumption":"Disjoint lumped gas-volume allocation: 1/3 roof, 2/3 combined sidewalls; not an exact 2D shape factor"}


def _parameters(raw, enabled):
    p = unresolved_parameters()
    if raw is not None:
        unknown=set(raw)-set(p)
        if unknown:raise ValueError("Unsupported G2a parameters: "+str(sorted(unknown)))
        p.update(deepcopy(raw))
    if p["thermal_mouth_mode"]!="adiabatic":raise ValueError("G2a paper-reference thermal mouth must remain adiabatic")
    if p["wall_model"]!="partitioned_lumped_gas_conduction":raise ValueError("Unsupported lumped wall model")
    if enabled:
        for value,status,label in (("gas_open_fraction","gas_open_status","gas_open_assumption"),
                                   ("thermal_interface_area_fraction","thermal_interface_status","thermal_interface_assumption"),
                                   ("wall_roof_volume_fraction","wall_status","wall_assumption")):
            if p[value] is None or p[status]!="ASSUMED" or not p[label] or not str(p[label]).strip():
                raise ValueError(f"G2a requires explicit {value}, status=ASSUMED and an assumption label; unresolved is not a physical default")
        b=float(p["wall_roof_volume_fraction"])
        if not np.isfinite(b) or not 0<b<=.5:raise ValueError("wall_roof_volume_fraction must be in (0,0.5] to respect physical wall-area bounds")
    return p


def _fraction(value, size, *, name, closed):
    arr=np.asarray(value,dtype=float)
    if arr.ndim==0:arr=np.full(size,float(arr))
    if arr.shape!=(size,) or not np.isfinite(arr).all() or np.any((arr<0)|(arr>1)):
        raise ValueError(name+" must be finite in [0,1], scalar or one value per interface")
    if np.any(arr==0) and not closed:raise ValueError(name+" contains zero on an open connection; explicitly allow a closed interface")
    return arr


def clone_network(pn):
    copy=op.network.Network(coords=pn.coords.copy(),conns=pn.conns.copy())
    for key in pn.keys():copy[key]=pn[key].copy()
    return copy


def make_reference(pair):
    """All GDL equations/models remain shared; no solver is invoked."""
    config=load_main_config(ROOT/"configs/reduced_aghighi_2017_development_config.json")
    for section,values in pair["flat"]["local_domain_overrides"].items():config[section].update(values)
    config["liquid_model"]["active_mode"]="reduced_aghighi_2017"
    config["reduced_vapor_transport"].update(formulation="stagnant_film_log_xb",conductance_model="paper_eq2_eq3",channel_boundary_mode="paper_dirichlet")
    config["thermal"]["boundary_model"]="paper_rib_dirichlet"
    for section in ("phase_state","interfacial_phase_change","reversible_clusters","global_pseudotime"):
        config.setdefault(section,{})["enabled"]=False
    config["model_choices"]["oxygen_diffusion"].update(enabled=False,mode="disabled")
    config.setdefault("oxygen_diagnostic",{})["enabled"]=False
    original=pair["flat"]
    reference=setup_case(config,{"network":clone_network(original["network"]),"meta":deepcopy(original["meta"])})
    boundary=derive_boundary_conditions(config)
    settings=_thermal_settings(config,boundary)
    _apply_reduced_stagnant_film_conductance_model(config,reference)
    reference["thermal_conductance"]=_effective_lattice_thermal_conductance(reference["network"],settings,
        geometry_mode=original["meta"]["resolved_geometry"]["geometry_mode"],resolved_geometry=original["meta"]["resolved_geometry"])
    return {"case":reference,"config":config,"boundary_conditions":boundary,"thermal_settings":settings,
            "thermal_conductance":reference["thermal_conductance"]}


def _install_shared_gas_models(reference, air):
    """Transfer model DEFINITIONS/parameters, never phase objects or equations.

    The original property builder was already called by setup_case on the
    GDL-only reference. Re-register its four local property models on the new
    phase using OpenPNM add_model. Generic spherical conduit models are omitted.
    """
    source=reference["case"]["air"]
    for key in ("h2o_vapor_binary_molecular_weights_g_per_mol","h2o_vapor_binary_diffusion_volumes"):
        air.params[key]=np.asarray(source.params[key]).copy()
    for key in SHARED_GAS_PROPERTIES:
        air.add_model(propname=key,**deepcopy(dict(source.models[key+"@all"])))


def _mapping(bundle):
    if bundle["microgrooves"]["enabled"]:return bundle["microgrooves"]["mapping"]
    ids,bounds=structured_top_control_areas(bundle);g=bundle["meta"]["geometry"]
    return map_gdl_groove_interfaces(ids,bounds,[],rib_start_m=g["channel_left_width_m"],rib_end_m=g["channel_left_width_m"]+g["rib_width_m"])


def mouth_geometry(bundle):
    if not bundle["microgrooves"]["enabled"]:return []
    records=validate_mouth_geometry(bundle["microgrooves"]["grooves"],bundle["meta"]["geometry"])
    for row,mouth in zip(records,bundle["microgrooves"]["mouths"]):
        row["pore_id"]=mouth["pore_id"]
        row["transport_supported"]=row["exposure"]=="fully_exposed"
        row["contraction_access_model_status"]="not required for aligned fully exposed reference" if row["transport_supported"] else "PENDING_G2; partial-mouth contraction/access resistance unvalidated"
    return records


def _connection_geometry(bundle, p):
    pn=bundle["network"];n=pn.Nt
    g={key:np.zeros(n) for key in ("length_i_m","length_j_m","area_vapor_m2","area_thermal_m2","overlap_area_m2")}
    data=bundle["microgrooves"]
    if not data["enabled"]:return g,[],None
    mouths=mouth_geometry(bundle)
    if (any(not row["transport_supported"] for row in mouths)
        or not np.isclose(data["settings"]["groove_width_m"],40e-6,rtol=0,atol=TOL.coordinate_direction_m)
        or not np.isclose(data["settings"]["groove_depth_m"],80e-6,rtol=0,atol=TOL.coordinate_direction_m)):
        raise ValueError("G2a supports only the 40x80 um reference; larger/partial mouths and BPP feasibility remain PENDING_G2")
    interfaces=data["mapping"]["connections"]
    fg=_fraction(p["gas_open_fraction"],len(interfaces),name="gas_open_fraction",closed=p["allow_closed_gas_interface"])
    ft=_fraction(p["thermal_interface_area_fraction"],len(interfaces),name="thermal_interface_area_fraction",closed=p["allow_closed_thermal_interface"])
    budget=validate_interface_geometry(bundle,open_fraction=fg,assumption_label=p["gas_open_assumption"])
    # C09 checks absence of properties on the G1 snapshot, not this adapter.
    if not all(r["status"]=="PASS" for k,r in budget["checks"].items() if not k.startswith("C09")):
        raise ValueError("G1 projected/open interface area budget violated")
    segments={s["pore_id"]:s for s in data["segments"]}
    by_gid={x["groove_id"]:x for x in data["grooves"]}
    mouth_by_id={m["pore_id"]:r for m,r in zip(data["mouths"],mouths)}
    for conn in data["connections"]:
        t,i,j=conn["throat_id"],conn["pore_i"],conn["pore_j"]
        if conn["kind"]=="groove_axial":
            si,sj=segments[i],segments[j]
            gi=by_gid[si["groove_id"]]
            g["length_i_m"][t]=si["segment_length_m"]/2
            g["length_j_m"][t]=sj["segment_length_m"]/2
            g["area_vapor_m2"][t]=g["area_thermal_m2"][t]=gi["width_m"]*gi["depth_m"]
        elif conn["kind"]=="groove_channel_mouth":
            # Mouth is a boundary point, not another volume-centred half.
            distance=float(np.linalg.norm(pn.coords[i]-pn.coords[j]))
            g["length_i_m"][t]=distance
            g["length_j_m"][t]=0.
            r=mouth_by_id[j]
            g["area_vapor_m2"][t]=g["area_thermal_m2"][t]=r["exposed_opening_area_m2"]
            r.update(throat_id=t,terminal_pore_id=i,terminal_half_length_m=distance)
    for index,row in enumerate(interfaces):
        t,i,j=row["throat_id"],row["gdl_pore_id"],row["groove_pore_id"]
        x0,x1,y0,y1=row["overlap_bounds_xy_m"]
        face=np.array([(x0+x1)/2,(y0+y1)/2,by_gid[row["groove_id"]]["z_bottom_m"]])
        g["length_i_m"][t]=np.linalg.norm(pn.coords[i]-face)
        g["length_j_m"][t]=np.linalg.norm(pn.coords[j]-face)
        area=row["overlap_area_m2"]
        g["area_vapor_m2"][t]=fg[index]*area
        g["area_thermal_m2"][t]=ft[index]*area
        g["overlap_area_m2"][t]=area
    new=~pn["throat.gdl"]
    actual=np.linalg.norm(pn.coords[pn.conns[:,1]]-pn.coords[pn.conns[:,0]],axis=1)
    axial=pn["throat.groove_axial"]|pn["throat.groove_channel_mouth"]
    if not np.allclose((g["length_i_m"]+g["length_j_m"])[axial],actual[axial],rtol=TOL.geometry_area_relative,atol=TOL.coordinate_direction_m):
        raise ValueError("Groove axial/mouth length accounting differs from centre-to-centre geometry")
    if np.any((g["length_i_m"]+g["length_j_m"])[new]<=0):raise ValueError("New connections require positive physical access length")
    return g,mouths,budget


def series_conductance(area, li, lj, ki, kj):
    """Two geometric access resistances; exact zero for explicitly closed area."""
    area,li,lj,ki,kj=np.broadcast_arrays(*[np.asarray(v,float) for v in (area,li,lj,ki,kj)])
    if not all(np.isfinite(v).all() for v in (area,li,lj,ki,kj)) or np.any(area<0) or np.any(li<0) or np.any(lj<0) or np.any(ki<=0) or np.any(kj<=0) or np.any(li+lj<=0):
        raise ValueError("Finite positive coefficients/total access length and nonnegative area are required")
    return area/(li/ki+lj/kj)


def refresh_transport_properties(case, temperature_k):
    """Prescribed-field refresh only; no Fourier solve or coupled iteration."""
    pn,air,ref=case["network"],case["air"],case["reference"]
    temp=np.asarray(temperature_k,float)
    if temp.shape!=(pn.Np,) or not np.isfinite(temp).all() or np.any(temp<=0):raise ValueError("One finite positive temperature per augmented pore is required")
    air["pore.temperature"]=temp.copy()
    # Pressure remains a prescribed gas property. No flow/pressure algorithm.
    air.regenerate_models(propnames=[*SHARED_GAS_PROPERTIES,"pore.thermal_conductivity"])
    n0=ref["case"]["network"].Np
    ref_air=ref["case"]["air"]
    ref_air["pore.temperature"]=temp[:n0].copy()
    ref_air["pore.pressure"]=air["pore.pressure"][:n0].copy()
    ref_air.regenerate_models(propnames=list(SHARED_GAS_PROPERTIES))
    _apply_reduced_stagnant_film_conductance_model(ref["config"],ref["case"])
    gv=np.zeros(pn.Nt);gt=np.zeros(pn.Nt);gdl=pn["throat.gdl"]
    gv[gdl]=ref_air[VAPOR];gt[gdl]=ref["thermal_conductance"]
    new=~gdl;ij=pn.conns[new];geom=case["connection_geometry"]
    kv=air["pore.stagnant_film_transport_coefficient"]
    if new.any():
        gv[new]=series_conductance(geom["area_vapor_m2"][new],geom["length_i_m"][new],geom["length_j_m"][new],kv[ij[:,0]],kv[ij[:,1]])
        k=air["pore.thermal_conductivity"].copy()
        interface=pn["throat.gdl_groove_interface"]
        # Effective anisotropic GDL half-cell path, not gas-throat geometry.
        for t in np.flatnonzero(new):
            i,j=pn.conns[t]
            ki=float(k[i]);kj=float(k[j])
            if interface[t]:
                row=case["interface_rows_by_throat"][int(t)]
                x0,x1,y0,y1=row["overlap_bounds_xy_m"]
                face=np.array([(x0+x1)/2,(y0+y1)/2,case["meta"]["geometry"]["gdl_thickness_m"]])
                direction=(face-pn.coords[i])/geom["length_i_m"][t]
                s=ref["thermal_settings"]
                ki=float(directional_effective_conductivity(direction.reshape(1,3),
                    s["effective_thermal_conductivity_in_plane_w_per_m_k"],s["effective_thermal_conductivity_in_plane_w_per_m_k"],
                    s["effective_thermal_conductivity_through_plane_w_per_m_k"])[0])
            gt[t]=series_conductance(geom["area_thermal_m2"][t],geom["length_i_m"][t],geom["length_j_m"][t],ki,kj)
    air[VAPOR]=gv
    case["thermal"][THERMAL]=gt
    case["thermal"]["pore.temperature"]=temp.copy()
    _wall_and_contact_properties(case)
    case["temperature_input_k"]=temp.copy()
    return case


def _wall_and_contact_properties(case):
    pn,solid,air=case["network"],case["thermal"],case["air"]
    roof,side,flat=(np.zeros(pn.Np) for _ in range(3));rows=[]
    if case["microgrooves"]["enabled"]:
        beta=float(case["parameters"]["wall_roof_volume_fraction"])
        grooves={g["groove_id"]:g for g in case["microgrooves"]["grooves"]}
        for segment in case["microgrooves"]["segments"]:
            i=segment["pore_id"];g=grooves[segment["groove_id"]];vol=segment["volume_m3"]
            lr,ls=g["depth_m"]/2,g["width_m"]/2
            vr,vs=beta*vol,(1-beta)*vol
            ar,aside=vr/lr,vs/ls
            if ar>segment["roof_area_m2"]+TOL.geometry_area_absolute_m2 or aside>segment["sidewalls_area_m2"]+TOL.geometry_area_absolute_m2:
                raise ValueError("Allocated lumped wall path exceeds physical wall area")
            kg=float(air["pore.thermal_conductivity"][i])
            roof[i]=kg*vr/lr**2;side[i]=kg*vs/ls**2
            rows.append({"pore_id":i,"roof_area_m2":segment["roof_area_m2"],"sidewalls_area_m2":segment["sidewalls_area_m2"],
                "roof_allocated_volume_m3":vr,"sidewalls_allocated_volume_m3":vs,"groove_volume_m3":vol,
                "roof_effective_conduction_area_m2":ar,"sidewalls_effective_conduction_area_m2":aside,
                "roof_length_m":lr,"sidewall_length_m":ls,"roof_conductance_w_per_k":roof[i],"sidewall_conductance_w_per_k":side[i]})
    m=case["surface_mapping"];ids=m["surface_pore_ids"]
    fractions=m["area_flat_rib_m2"]/m["area_total_m2"]
    full=ids[fractions>=1-TOL.geometry_area_relative]
    partial=ids[(fractions>TOL.geometry_area_relative)&(fractions<1-TOL.geometry_area_relative)]
    index={int(p):i for i,p in enumerate(ids)}
    for i in partial:
        distance=case["meta"]["geometry"]["gdl_thickness_m"]-pn.coords[i,2]
        flat[i]=case["reference"]["thermal_settings"]["effective_thermal_conductivity_through_plane_w_per_m_k"]*m["area_flat_rib_m2"][index[int(i)]]/distance
    # Full-contact nodes keep the original pore-centred Dirichlet boundary.
    # Partial contact resolves a finite GDL centre-to-face path, NOT an added
    # GDL/BPP material contact resistance and never area-scaled temperature.
    case.update(wall_rows=rows,full_rib_pores=np.asarray(full,int),partial_rib_pores=np.asarray(partial,int))
    case["reservoir_conductances"]={"g2a_roof":roof,"g2a_sidewalls":side,"g2a_partial_flat":flat}
    tref=case["reference"]["thermal_settings"]["rib_plate_temperature_k"]
    case["reservoir_sources"]={name:_add_linear_reservoir(solid,name=name,conductance_w_per_k=value,reservoir_temperature_k=tref)
                               for name,value in case["reservoir_conductances"].items()}


def assemble_case(bundle, reference, parameters=None):
    enabled=bundle["microgrooves"]["enabled"];p=_parameters(parameters,enabled)
    config=reference["config"]
    if config["reduced_vapor_transport"]["channel_boundary_mode"]!="paper_dirichlet":
        raise ValueError("engineering_robin is PENDING_G2 for augmented geometry; choose paper_dirichlet")
    pn=clone_network(bundle["network"]);n0=reference["case"]["network"].Np;t0=reference["case"]["network"].Nt
    pn["pore.gdl"]=np.arange(pn.Np)<n0;pn["throat.gdl"]=np.arange(pn.Nt)<t0
    for key in CATEGORIES.values():
        if key not in pn:pn[key]=False
    if not np.all(np.sum([pn[key] for key in CATEGORIES.values()],axis=0)==1):raise ValueError("Throat connection categories must be complete and disjoint")
    work={**bundle,"network":pn}
    geometry,mouths,budget=_connection_geometry(work,p)
    air=op.phase.Air(network=pn,name="g2a_gas")
    air["pore.temperature"]=float(config["fluid"]["temperature_k"])
    air["pore.pressure"]=float(config["fluid"]["total_pressure_pa"])
    _install_shared_gas_models(reference,air)
    solid=op.phase.Phase(network=pn,name="g2a_effective_thermal")
    case={**work,"air":air,"thermal":solid,"reference":reference,"parameters":p,"connection_geometry":geometry,
        "mouth_geometry":mouths,"gas_interface_budget":budget,"surface_mapping":_mapping(work),
        "interface_rows_by_throat":{r["throat_id"]:r for r in bundle["microgrooves"].get("mapping",{}).get("connections",[])},
        "property_units":{VAPOR:"mol/s (dimensionless X_B)",THERMAL:"W/K"},
        "temperature_field_status":"prescribed property-evaluation input, NOT a Fourier solution",
        "quantitative_transport_ready":False,"G2B_VAPOR_SOLVE_VALIDATED":False,"G2C_THERMAL_SOLVE_VALIDATED":False,"G2D_COUPLED_SOLVE_VALIDATED":False}
    refresh_transport_properties(case,np.full(pn.Np,float(config["fluid"]["temperature_k"])))
    return case


def prepare_algorithms(case):
    """Native OpenPNM algorithms and BC metadata ONLY. Never calls run()."""
    pn=case["network"];boundary=case["reference"]["boundary_conditions"]
    bottom=np.asarray(case["meta"]["bottom_face"],int)
    channel=np.asarray(case["meta"]["top_channel"],int)
    mouths=np.flatnonzero(pn.get("pore.channel_mouth",np.zeros(pn.Np,bool)))
    values=np.union1d(channel,mouths)
    if not pn["pore.gdl"][bottom].all() or np.intersect1d(bottom,values).size:
        raise ValueError("Invalid water-source/Dirichlet regions")
    area=float(case["meta"]["resolved_geometry"]["lx_m"]*case["meta"]["resolved_geometry"]["ly_m"])
    # Shared prescribed source definitions; groove walls add no active area.
    source=float(boundary["water_generation_molar_flux_mol_per_m2_s"])*area
    xb=float(stagnant_mole_fraction_to_log_variable(h2o_mole_fraction_to_stagnant_mole_fraction(
        boundary["channel_water_vapor_partial_pressure_pa"]/boundary["total_pressure_pa"])))
    case["air"]["pore.stagnant_gas_log_mole_fraction"]=xb
    fd=op.algorithms.FickianDiffusion(network=pn,phase=case["air"])
    fd.settings["quantity"]="pore.stagnant_gas_log_mole_fraction";fd.settings["conductance"]=VAPOR
    fd.set_value_BC(pores=values,values=xb)
    fd.set_rate_BC(pores=bottom,rates=np.full(len(bottom),-source/len(bottom)))
    heat=op.algorithms.FourierConduction(network=pn,phase=case["thermal"])
    heat.settings["quantity"]="pore.temperature";heat.settings["conductance"]=THERMAL
    heat.set_value_BC(pores=case["full_rib_pores"],values=case["reference"]["thermal_settings"]["rib_plate_temperature_k"])
    heat.set_rate_BC(pores=bottom,rates=np.full(len(bottom),float(boundary["heat_flux_w_per_m2"])*area/len(bottom)))
    for name,source_name in case["reservoir_sources"].items():
        ids=np.flatnonzero(case["reservoir_conductances"][name]>0)
        if len(ids):heat.set_source(pores=ids,propname=source_name)
    case.update(vapor_algorithm=fd,thermal_algorithm=heat,channel_log_xb=xb,CL_area_m2=area,
                total_water_generation_mol_per_s=source,total_external_heat_w=float(boundary["heat_flux_w_per_m2"])*area)
    return case


def validate_algorithm(algorithm, phase, *, reservoirs=None):
    pn=algorithm.network
    if phase.network is not pn or phase.project is not pn.project or algorithm.project is not pn.project:
        raise ValueError("OpenPNM network/phase/algorithm association mismatch")
    value=np.isfinite(algorithm["pore.bc.value"]);rate=np.isfinite(algorithm["pore.bc.rate"])
    source=np.zeros(pn.Np,bool)
    for key in algorithm.keys():
        if key.startswith("pore.source."):source|=np.asarray(algorithm[key],bool)
    if np.any(value&rate) or np.any(source&(value|rate)):raise ValueError("Incompatible value/rate/source boundary overlap")
    g=np.asarray(phase[algorithm.settings["conductance"]])
    if g.shape!=(pn.Nt,) or not np.isfinite(g).all() or np.any(g<0):raise ValueError("Invalid conductance array")
    ij=pn.conns[g>0]
    # Topological 0/1 adjacency for anchoring checks, never a transport matrix.
    graph=coo_matrix((np.ones(len(ij)),(ij[:,0],ij[:,1])),shape=(pn.Np,pn.Np)).tocsr()
    count,labels=connected_components(graph,directed=False)
    anchors=value.copy()
    if reservoirs is not None:anchors|=np.sum(list(reservoirs.values()),axis=0)>0
    if not all(anchors[labels==i].any() for i in range(count)):raise ValueError("Unanchored positive-conductance component")
    quantity=phase[algorithm.settings["quantity"]]
    if quantity.shape!=(pn.Np,) or not np.isfinite(quantity).all():raise ValueError("Invalid initial property-evaluation field")
    return {"status":"PASS","algorithm":type(algorithm).__name__,"phase_name":phase.name,
        "Np":pn.Np,"Nt":pn.Nt,"component_count":int(count),"value_pores":int(value.sum()),"rate_pores":int(rate.sum()),
        "source_pores":int(source.sum()),"network_phase_association":"PASS","source_BC_conflicts":False,
        "quantity":algorithm.settings["quantity"],"conductance":algorithm.settings["conductance"],
        "run_executed":False,"transport_matrix_assembled":getattr(algorithm,"_A",None) is not None}


def build_transport_pair(parameters=None, *, pair=None):
    pair=build_paired_microgroove_geometry() if pair is None else pair
    # Reject absent assumptions before constructing phases on the grooved case.
    _parameters(parameters,True)
    reference=make_reference(pair)
    flat=prepare_algorithms(assemble_case(pair["flat"],reference))
    grooved=prepare_algorithms(assemble_case(pair["grooved"],reference,parameters))
    return {"pair":pair,"reference":reference,"flat":flat,"grooved":grooved}
