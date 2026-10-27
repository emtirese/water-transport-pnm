"""Input-response experiments for Stage 7e-1; calls shared production modules.

No analytical physics copies: acceptance checks use ordering, sign, locality,
threshold selection and the existing balance diagnostics.
"""
from copy import deepcopy
import json

import numpy as np

from ..numerical_tolerances import NUMERICAL_TOLERANCES as TOL
from ..steps.heat_transfer import solve_heat_transfer
from ..steps.operating_point_boundary_conditions import derive_boundary_conditions_from_operating_point
from ..steps.reduced_latent_heat import reduced_latent_heat_source
from ..steps.reduced_nucleation import detect_reduced_nucleation
from ..steps.relative_humidity import compute_relative_humidity
from ..steps.vapor_diffusion import h2o_mole_fraction_to_concentration


def physical_responses(vapor, heat, config_path):
    from .equation_verification_1d import make_column, _vapor
    cfg = vapor["config"]
    options = cfg["diagnostics_1d"]["physical_response"]
    rows = []

    def record(check, parameter, expected, observed, passed):
        rows.append({"check": check, "controlled_parameter": parameter,
                     "expected_physical_response": expected, "observed_response": observed,
                     "pass_fail": "PASS" if passed else "FAIL"})

    def bc_for(config, **changes):
        point = deepcopy(config["manual_operating_point"])
        point.update(changes)
        return derive_boundary_conditions_from_operating_point(config, point)

    def vapor_balanced(runs):
        return all(abs(run["vapor"]["vapor_mass_balance_error_mol_per_s"]) <= max(
            TOL.regression_absolute, abs(run["vapor"]["generated_water_rate_mol_per_s"])*TOL.mass_balance_relative
        ) for run in runs)

    def heat_balanced(runs):
        return all(run["heat"]["energy_balance_converged"] for run in runs)

    vc, column, _ = make_column("channel", config_path)
    sources = []
    for j in options["current_densities_a_per_m2"]:
        bc = bc_for(vc, current_density_a_per_m2=j)
        v, rh = _vapor(vc, column, bc)
        sources.append({"parameter": j, "bc": bc, "vapor": v, "rh": rh})
    gradients = [float(np.ptp(r["vapor"]["pore.stagnant_gas_log_mole_fraction"])) for r in sources]
    bottom_rh = [float(r["rh"]["pore_relative_humidity"][0]) for r in sources]
    bottom_x = [float(r["vapor"]["pore.h2o_vapor_mole_fraction"][0]) for r in sources]
    fluxes = [r["vapor"]["vapor_outlet_rate_mol_per_s"] for r in sources]
    record("vapor_source", "j [A/m²]", "Increasing j increases flux, |X_B gradient|, CL H2O and RH",
           f"j={options['current_densities_a_per_m2']}; outlet={fluxes}; X_B span={gradients}; bottom RH={bottom_rh}",
           all(np.all(np.diff(values)>0) for values in (gradients,bottom_rh,bottom_x,fluxes)) and vapor_balanced(sources))

    temperatures = []
    x = vapor["dry"]["pore.h2o_vapor_mole_fraction"]
    for offset in options["temperature_offsets_k"]:
        temperature = vapor["bc"]["temperature_k"] + offset
        field = np.full(column["network"].Np, temperature)
        # Frozen composition deliberately isolates the RH thermodynamics.
        # Concentration conversion and saturation/RH still use project APIs.
        state = dict(vapor["dry"])
        state["pore_water_vapor_concentration_mol_per_m3"] = h2o_mole_fraction_to_concentration(
            x, temperature_k=field, pressure_pa=vapor["bc"]["total_pressure_pa"])
        rh = compute_relative_humidity(vc, column, vapor["bc"], state, {"pore_temperature_k": field})
        temperatures.append({"parameter": temperature, "rh": rh, "mole_fraction": x.copy()})
    rh_profiles = np.array([r["rh"]["pore_relative_humidity"] for r in temperatures])
    record("temperature_RH", "prescribed T [K], fixed x_H2O and P", "Increasing T decreases RH at every pore",
           f"T={[r['parameter'] for r in temperatures]}; bottom RH={rh_profiles[:,0].tolist()}",
           np.all(np.diff(rh_profiles,axis=0)<0))

    cc, constricted, cbc = make_column("channel", config_path)
    pn = constricted["network"]
    throat = int(options["constricted_throat_index"])
    diameters = pn["throat.diameter"].copy()
    pn["throat.diameter"][throat] *= float(options["constricted_diameter_factor"])
    pn.regenerate_models()
    modified, modified_rh = _vapor(cc, constricted, cbc)
    base_g = vapor["conductance"]
    modified_g = modified["throat.stagnant_film_diffusive_conductance_dry"]
    drops = np.abs(np.diff(modified["pore.stagnant_gas_log_mole_fraction"]))
    unmodified = np.arange(pn.Nt)!=throat
    resistance = {"vapor": modified, "rh": modified_rh, "throat": throat,
                  "conductance": modified_g.copy(), "original_diameters": diameters,
                  "modified_diameters": pn["throat.diameter"].copy(), "pore_diameters": pn["pore.diameter"].copy(),
                  "bc": cbc}
    record("local_resistance", "one throat diameter", "Smaller throat raises local resistance and produces largest local X_B drop",
           f"throat={throat}; diameter factor={options['constricted_diameter_factor']}; resistance ratio={base_g[throat]/modified_g[throat]:.6g}; largest drop throat={int(np.argmax(drops))}",
           modified_g[throat]<base_g[throat] and np.argmax(drops)==throat and
           np.allclose(modified_g[unmodified],base_g[unmodified],rtol=TOL.result_comparison_relative) and vapor_balanced([resistance]))

    # Controlled gas-state variations use the existing channel value-BC API.
    # Supersaturation is allowed only in this diagnostic configuration copy.
    vc = deepcopy(vc)
    vc.setdefault("validation", {})["allow_relative_humidity_above_one"] = True
    column["latest_fourier_temperature_field_k"] = np.full(pn.Np,vapor["bc"]["temperature_k"])
    threshold = []
    for rh_input in options["eq16_reservoir_rh"]:
        bc = bc_for(vc,current_density_a_per_m2=0.,relative_humidity_cathode=rh_input)
        v,rh = _vapor(vc,column,bc)
        sites = detect_reduced_nucleation(column,rh,v)
        threshold.append({"parameter":rh_input,"bc":bc,"vapor":v,"rh":rh,"nucleation":sites})
    eligible=np.ones(pn.Np,dtype=bool)
    eligible[[0,-1]]=False
    counts=[int(np.count_nonzero(r["nucleation"]["pore.nucleation_site"])) for r in threshold]
    exact_masks=all(np.array_equal(r["nucleation"]["pore.nucleation_site"],(r["rh"]["pore_relative_humidity"]>1.) & eligible) for r in threshold)
    ordered=all((count==0 if r["parameter"]<=1 else count==int(eligible.sum())) for r,count in zip(threshold,counts))
    record("eq16_threshold","reservoir RH, j=0","RH <= 1: no sites; RH > 1: eligible sites; boundary pores excluded",
           f"reservoir RH={options['eq16_reservoir_rh']}; accepted counts={counts}; actual RH ranges={[(float(r['rh']['pore_relative_humidity'].min()),float(r['rh']['pore_relative_humidity'].max())) for r in threshold]}",
           exact_masks and ordered and vapor_balanced(threshold))

    interfaces=[]
    interface=pn.Np//2
    mask=np.zeros(pn.Np,dtype=bool)
    mask[interface]=True
    for rh_input in options["eq17_reservoir_rh"]:
        bc=bc_for(vc,current_density_a_per_m2=0.,relative_humidity_cathode=rh_input)
        v,rh=_vapor(vc,column,bc,mask)
        interfaces.append({"parameter":rh_input,"bc":bc,"vapor":v,"rh":rh,
                           "rate":float(v["pore.liquid_phase_change_rate_mol_per_s"][interface]),
                           "channel_side_neighbor_RH":float(rh["pore_relative_humidity"][interface+1])})
    rates=np.array([r["rate"] for r in interfaces])
    sign_ok=all(r["rate"]<0 if r["parameter"]<1 else r["rate"]>0 if r["parameter"]>1 else abs(r["rate"])<TOL.regression_absolute for r in interfaces)
    record("eq17_response","surrounding-gas reservoir RH, j=0; one interface","Increasing surrounding RH crosses from evaporation to condensation at RH approximately 1",
           f"RH={options['eq17_reservoir_rh']}; liquid rates={rates.tolist()}",
           sign_ok and np.all(np.diff(rates)>0) and vapor_balanced(interfaces))

    hc,rib,hbc=make_column("rib",config_path)
    flux_runs=[]
    for factor in options["heat_flux_factors"]:
        bc=bc_for(hc,overpotential_v=hbc["overpotential_v"]*factor)
        value=solve_heat_transfer(hc,rib,bc)
        flux_runs.append({"parameter":bc["heat_flux_w_per_m2"],"bc":bc,"heat":value})
    profiles=np.array([r["heat"]["pore_temperature_k"] for r in flux_runs])
    record("heat_source","q'' = j*eta [W/m²]","Increasing heat flux raises temperature and gradient; rib T stays fixed",
           f"heat flux={[r['parameter'] for r in flux_runs]}; bottom T={profiles[:,0].tolist()}",
           np.all(np.diff(profiles[:,:-1],axis=0)>0) and np.all(np.diff(np.ptp(profiles,axis=1))>0) and
           np.allclose(profiles[:,-1],hbc["temperature_k"]) and heat_balanced(flux_runs))

    k_runs=[]
    k0=hc["thermal"]["effective_thermal_conductivity_through_plane_w_per_m_k"]
    for factor in options["thermal_conductivity_factors"]:
        varied=deepcopy(hc)
        varied["thermal"]["effective_thermal_conductivity_through_plane_w_per_m_k"]=k0*factor
        value=solve_heat_transfer(varied,rib,hbc)
        k_runs.append({"parameter":k0*factor,"heat":value})
    profiles=np.array([r["heat"]["pore_temperature_k"] for r in k_runs])
    record("thermal_conductivity","effective k_z [W/(m K)]","Increasing k lowers temperature rise and gradient",
           f"k_z={[r['parameter'] for r in k_runs]}; bottom T={profiles[:,0].tolist()}",
           np.all(np.diff(profiles[:,:-1],axis=0)<0) and np.all(np.diff(np.ptp(profiles,axis=1))<0) and heat_balanced(k_runs))

    latent_runs=[]
    for rate in options["latent_rates_mol_per_s"]:
        field=np.zeros(pn.Np)
        field[interface]=rate
        latent=reduced_latent_heat_source(hc,field,n_pores=pn.Np)
        value=solve_heat_transfer(hc,rib,hbc,pore_heat_source_w=latent["pore.latent_heat_source_w"])
        latent_runs.append({"parameter":rate,"latent":latent,"heat":value,
                            "delta_temperature":value["pore_temperature_k"]-heat["base"]["pore_temperature_k"]})
    power=np.array([r["latent"]["total_latent_heat_source_w"] for r in latent_runs])
    delta=np.array([r["delta_temperature"] for r in latent_runs])
    symmetric=all(np.allclose(r["delta_temperature"],-s["delta_temperature"],atol=1e-10,rtol=TOL.result_comparison_relative)
                  for r,s in zip(latent_runs,latent_runs[::-1]))
    record("latent_heat","prescribed local liquid rate [mol/s]","Positive rate heats, negative cools; magnitude monotonic and linear response symmetric",
           f"rates={options['latent_rates_mol_per_s']}; latent W={power.tolist()}; bottom deltaT={delta[:,0].tolist()}",
           np.all(np.diff(power)>0) and np.all(np.diff(delta[:,:-1],axis=0)>0) and symmetric and heat_balanced(latent_runs))
    return {"source":sources,"temperature":temperatures,"resistance":resistance,
            "threshold":threshold,"interface":interfaces,"heat_source":flux_runs,
            "conductivity":k_runs,"latent":latent_runs,"checks":rows,"parameters":deepcopy(options)}


def save_physical_responses(response, vapor, heat, output):
    """Render four high-value 1D topics; retain other results as check data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .equation_verification_1d import _write_csv
    channel=output/"channel_vapor"/"physical_response"
    rib=output/"rib_thermal"/"physical_response"
    for path in (channel,rib):
        path.mkdir(parents=True,exist_ok=True)
    # Preserve existing files at a clearly secondary location. These plots
    # are no longer generated; their numerical checks and CSV paths remain.
    demoted = {
        channel: ("03_source_RH.png", "04_temperature_RH.png", "07_eq16_threshold.png"),
        rib: ("03_latent_power_vs_rate.png", "04_latent_temperature_response.png"),
    }
    for folder, names in demoted.items():
        for name in names:
            previous = folder / name
            if previous.is_file():
                archive = folder.parent / "sanity"
                archive.mkdir(exist_ok=True)
                previous.replace(archive / name)
    z=vapor["case"]["network"]["pore.coords"][:,2]*1e6
    zm=(z[:-1]+z[1:])/2
    paths=[]

    def figure(folder,name,x,series,ylabel,xlabel="Through-plane z [µm]", *, modified=False,zero=False,rhline=False):
        fig,ax=plt.subplots(figsize=(8,4.8))
        for label,values in series.items():
            ax.plot(x,values,"o-",markersize=4,label=label)
        if modified:
            t=response["resistance"]["throat"]
            ax.axvspan(z[t],z[t+1],color="red",alpha=.12,label=f"Constricted throat {t}")
        if zero:
            ax.axhline(0,color="black",lw=.8)
        if rhline:
            ax.axhline(1,color="black",ls=":",label="RH = 1")
        if xlabel == "Prescribed surrounding-gas reservoir RH":
            ax.axvline(1,color="black",ls=":",label="Equilibrium RH = 1")
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path=folder/name
        fig.savefig(path,dpi=300)
        plt.close(fig)
        paths.append(str(path))

    for filename,key,label in (("01_source_X_B.png","pore.stagnant_gas_log_mole_fraction","X_B = ln(x_B)"),
                               ("02_source_H2O.png","pore.h2o_vapor_mole_fraction","H2O mole fraction")):
        figure(channel,filename,z,{f"j = {r['parameter']:g} A/m²":r["vapor"][key] for r in response["source"]},label)
    figure(channel,"05_local_resistance.png",zm,{"Uniform geometry":1/vapor["conductance"],"One smaller throat":1/response["resistance"]["conductance"]},"Conduit resistance [s/mol]",modified=True)
    figure(channel,"06_local_resistance_X_B.png",z,{"Uniform geometry":vapor["dry"]["pore.stagnant_gas_log_mole_fraction"],"One smaller throat":response["resistance"]["vapor"]["pore.stagnant_gas_log_mole_fraction"]},"X_B = ln(x_B)",modified=True)

    figure(channel,"08_eq17_rate_vs_gas_RH.png",[r["parameter"] for r in response["interface"]],
           {"One saturated interface; j = 0":[r["rate"] for r in response["interface"]]},
           "Liquid phase-change rate [mol/s]; + = condensation","Prescribed surrounding-gas reservoir RH",zero=True)
    figure(rib,"01_heat_source_temperature.png",z,{f"q'' = {r['parameter']:g} W/m²":r["heat"]["pore_temperature_k"] for r in response["heat_source"]},"Temperature [K]")
    figure(rib,"02_conductivity_temperature.png",z,{f"k(z) = {r['parameter']:g} W/(m K)":r["heat"]["pore_temperature_k"] for r in response["conductivity"]},"Temperature [K]")

    # Long-form exports: each profile includes exactly 20 raw pore values.
    for kind,folder in (("source",channel),("temperature",channel),("threshold",channel),
                        ("heat_source",rib),("conductivity",rib),("latent",rib)):
        columns={"controlled_parameter":[],"pore_index":[],"z_m":[]}
        for run in response[kind]:
            fields={}
            if "vapor" in run:
                fields.update(X_B=run["vapor"]["pore.stagnant_gas_log_mole_fraction"],
                              x_H2O=run["vapor"]["pore.h2o_vapor_mole_fraction"])
            if "rh" in run: fields["RH"]=run["rh"]["pore_relative_humidity"]
            if "mole_fraction" in run: fields["x_H2O"]=run["mole_fraction"]
            if "nucleation" in run: fields["eq16_site"]=run["nucleation"]["pore.nucleation_site"]
            if "heat" in run: fields["temperature_k"]=run["heat"]["pore_temperature_k"]
            if "latent" in run:
                fields["latent_source_w"]=run["latent"]["pore.latent_heat_source_w"]
                fields["delta_temperature_k"]=run["delta_temperature"]
            columns["controlled_parameter"].extend([run["parameter"]]*len(z))
            columns["pore_index"].extend(range(len(z))); columns["z_m"].extend(z*1e-6)
            for name,values in fields.items(): columns.setdefault(name,[]).extend(values)
        _write_csv(folder/(kind+"_pores.csv"),columns)
    r=response["resistance"]
    _write_csv(channel/"local_resistance_throats.csv",{"throat_index":np.arange(len(zm)),"z_midpoint_m":zm*1e-6,
        "diameter_original_m":r["original_diameters"],"diameter_modified_m":r["modified_diameters"],
        "resistance_original":1/vapor["conductance"],"resistance_modified":1/r["conductance"]})
    _write_csv(channel/"local_resistance_pores.csv",{"pore_index":np.arange(len(z)),"z_m":z*1e-6,
        "X_B_original":vapor["dry"]["pore.stagnant_gas_log_mole_fraction"],
        "X_B_modified":r["vapor"]["pore.stagnant_gas_log_mole_fraction"]})
    _write_csv(channel/"eq17_response.csv",{"reservoir_RH":[r["parameter"] for r in response["interface"]],
        "channel_side_neighbor_RH":[r["channel_side_neighbor_RH"] for r in response["interface"]],
        "liquid_rate_mol_per_s":[r["rate"] for r in response["interface"]],
        "mass_balance_residual_mol_per_s":[r["vapor"]["vapor_mass_balance_error_mol_per_s"] for r in response["interface"]]})
    balances={"vapor_mol_per_s":{kind:[r["vapor"]["vapor_mass_balance_error_mol_per_s"] for r in response[kind]]
                               for kind in ("source","threshold","interface")},
              "thermal_w":{kind:[r["heat"]["energy_balance_residual_w"] for r in response[kind]]
                           for kind in ("heat_source","conductivity","latent")}}
    boundary_records={kind:[r["bc"] for r in response[kind]] for kind in ("source","threshold","interface","heat_source")}
    (output/"physical_response_summary.json").write_text(json.dumps({"checks":response["checks"],"parameters":response["parameters"],
        "balances":balances,"plots":paths,
        "physical_response_topics": ["Eq. 2–3 local resistance", "Stagnant-film vapor transport", "Eq. 17 phase-change response", "Fourier heat conduction"],
        "main_response_check_names": ["local_resistance", "vapor_source", "eq17_response", "heat_source", "thermal_conductivity"],
        "sanity_only_response_check_names": ["temperature_RH", "eq16_threshold", "latent_heat"],
        "interpretation":{
        "temperature":"RH evaluation at identical frozen H2O mole fractions and pressure; no changed heat BC and no transport re-solve",
        "eq17_x_axis":"prescribed external surrounding-gas reservoir RH; actual channel-side neighboring pore RH is separately exported",
        "threshold":"j=0 controlled reservoir-composition cases; existing strict RH>1 selection and boundary exclusions"}},indent=2),encoding="utf-8")
    (output/"physical_response_boundary_conditions.json").write_text(json.dumps(boundary_records,indent=2),encoding="utf-8")
    _write_csv(output/"physical_response_summary.csv",{name:[r[name] for r in response["checks"]] for name in response["checks"][0]})
    return paths
