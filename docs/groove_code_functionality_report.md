# Technical Report: Groove Workflow Code Functionality

## 1. Purpose Of This Report
This report explains the current groove-analysis workflow implemented in the `water_transport_pnm` project. The focus is on:

- what the code does,
- how lateral transport is enforced,
- which reduced physical assumptions are applied,
- which formulas are used,
- which OpenPNM models and algorithms are used,
- how the reported quantities should be interpreted.

The main files are:

- [groove_bridge.py](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\openpnm_project\groove_bridge.py:39)
- [groove_openpnm_case.py](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:327)
- [groove_analysis_config.json](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\configs\groove_analysis_config.json)

## 2. Model Scope And Interpretation
The current groove workflow is a reduced screening model for the comparison of rib-surface microstructures. It is not yet a full representative PEMFC GDL two-phase model.

The model represents:

- a cathode-side GDL segment below a rib,
- a small adjacent channel-side outlet region,
- only a cropped top section of the GDL thickness,
- top-surface lateral drainage rather than full 3D transport through the entire GDL volume.

The model should therefore be interpreted as:

- a reduced capillary-hydraulic comparison tool,
- intended for ranking groove designs,
- focused on local breakthrough behaviour and relative drainage capability.

## 3. Runtime Workflow
The execution flow is:

1. `run_groove_analysis(config_path)` loads the JSON config, resolves the groove benchmark source tree, and writes a bridge runtime config.
2. `groove_openpnm_case.run_benchmark(...)` runs the full groove workflow.
3. `build_base_network(...)` creates the structured OpenPNM network and labels rib/channel/top regions.
4. `assign_groove_case(...)` maps the groove footprint onto the top GDL surface.
5. Transport masks define:
   - groove pores,
   - transport-zone pores,
   - inlet pores,
   - outlet pores,
   - active throats.
6. `make_water_phase(...)` assigns capillary entry pressures.
7. `run_invasion(...)` runs invasion percolation.
8. `breakthrough_metrics(...)` identifies the breakthrough state.
9. `compute_connected_path_length(...)` finds the shortest breakthrough-connected invaded path length.
10. `estimate_liquid_flow(...)` evaluates the hydraulic transport capability of the invaded breakthrough structure using a steady Stokes-flow solve.
11. `drainage_time_s` is computed from a reference liquid volume and the solved flow rate.
12. The workflow writes summaries, plots, VTK exports, and optional GIFs.

See [groove_bridge.py (line 39)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\openpnm_project\groove_bridge.py:39) and [groove_openpnm_case.py (line 4171)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:4171).

## 4. Base Network Geometry
### 4.1 Network Class
The pore network is created as a structured cubic OpenPNM network:

- `op.network.Cubic`
- shape: `[Nx, Ny, Nz]`
- spacing: `[dx, dy, dz]`
- connectivity: `6`

See [groove_openpnm_case.py (line 327)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:327).

### 4.2 Axis Convention
The code uses:

- `x`: along-channel
- `y`: rib-to-channel cross direction
- `z`: through-plane

This convention is stated directly in the file header and followed throughout the geometry and plotting functions.

### 4.3 Physical Meaning
The generated domain is not a full channel-rib-channel PEMFC section with full GDL depth. Instead, it is a reduced local domain containing:

- the full rib width,
- a small neighbouring channel-side outlet region,
- only the top part of the GDL.

This reduction is intentional because the current model focuses on local breakthrough and drainage-path formation rather than full-volume GDL transport.

### 4.4 Pore And Throat Geometry
The code assigns:

- `pn["pore.diameter"] = background.pore_diameter_m`
- `pn["throat.diameter"] = background.throat_diameter_m`

Then OpenPNM geometry models are regenerated using:

- `op.models.collections.geometry.spheres_and_cylinders`

See [groove_openpnm_case.py (line 439)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:439).

## 5. How Lateral Transport Is Enforced
The present workflow deliberately restricts transport to a top-surface lateral transport problem. This is not only a consequence of the plots; it is enforced directly in the code.

### 5.1 Top-Surface Inlet And Outlet
Only top-surface pores are used for the source/inlet and outlet.

Inlet pores are selected from `pn["pore.top"]` near the rib center.

Outlet pores are selected from top channel-side pores.

See [groove_openpnm_case.py (line 1361)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:1361) and [groove_openpnm_case.py (line 1405)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:1405).

### 5.2 Top-Surface Transport Zone
The helper `_symmetric_transport_zone_mask(...)` defines a reduced active pore region that contains:

- top rib pores,
- a shallow set of capture rows in the neighbouring channel region,
- no deeper bulk transport region away from the top surface.

Physically, this means the model is restricted to an interfacial drainage layer rather than the full GDL thickness.

See [groove_openpnm_case.py (line 580)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:580).

### 5.3 Active Throat Restriction
The code does not allow all network throats to participate equally. Instead, active throats are defined by:

`active_throats = transport_zone(end0) & transport_zone(end1) & (end0_groove | end1_groove)`

This means a throat is active only if:

- both end pores lie in the reduced transport zone, and
- at least one end pore belongs to the groove transport footprint.

This is the key mechanism that forces transport to remain in the reduced top-layer groove/channel pathway system.

See [groove_openpnm_case.py (line 1361)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:1361).

### 5.4 Penalty On Inactive Invasion
Non-active throats are strongly suppressed in invasion percolation.

This is done by assigning a very large artificial entry pressure:

- `inactive_entry_pressure_pa`

to inactive throats.

Physically, this means the algorithm is forced away from non-permitted routes even if they exist geometrically in the base network.

See [groove_openpnm_case.py (line 2154)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2154).

### 5.5 Penalty On Inactive Flow
Non-invaded or non-active conduits are also suppressed in the hydraulic evaluation by giving them only a very small floor conductance.

This means the later Stokes-flow solve evaluates the reduced invaded path rather than the full geometric network.

See [groove_openpnm_case.py (line 2293)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2293).

## 6. How Rib Grooves Are Represented
Rib grooves are not built as explicit fluid grooves above the GDL. Instead, they are represented by a top-surface groove transport footprint.

Selected top-surface GDL pores are marked as groove pores according to:

- groove angle,
- groove width,
- pitch or target groove area fraction,
- groove pattern mode,
- optional mirrored or continuous layout,
- rib-center seeding rules.

See [groove_openpnm_case.py (line 1286)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:1286).

The physical meaning is:

- groove pores define where the groove influences the top GDL layer,
- throats connected to these pores form the reduced transport manifold,
- the groove therefore modifies connectivity and accessibility rather than being represented as an explicit open groove void region.

## 7. Capillary Invasion Physics
### 7.1 Physical Meaning
Invasion percolation is used to approximate liquid-water occupancy. It identifies:

- which throats open first under capillary control,
- which pores become invaded,
- when the outlet is first reached,
- what the invaded breakthrough path structure is.

This is a capillary access model, not a full flow model.

### 7.2 Entry Pressure Formula
The throat entry pressure is assigned in `make_water_phase(...)` as:

`p_entry = -4 * sigma * cos(theta) / d_throat`

where:

- `sigma` = surface tension,
- `theta` = throat contact angle,
- `d_throat` = throat diameter.

Physical meaning:

- smaller throats require a larger capillary driving pressure,
- wettability changes the entry condition through `cos(theta)`,
- the invasion path is therefore controlled primarily by throat-scale capillary gates.

See [groove_openpnm_case.py (line 2154)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2154).

### 7.3 OpenPNM Algorithm
The invasion step uses:

- `op.algorithms.InvasionPercolation`

The inlet and outlet boundary conditions are applied with:

- `ip.set_inlet_BC(...)`
- `ip.set_outlet_BC(...)`

See [groove_openpnm_case.py (line 2189)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2189).

### 7.4 What IP Decides
The invasion algorithm decides the breakthrough path structure indirectly through throat entry pressure. It does not ignore throat size. Instead, it ranks accessible throats according to the capillary entry condition.

Therefore:

- throat diameter matters,
- contact angle matters,
- surface tension matters,
- the breakthrough path is a capillary-selected invaded structure.

## 8. Breakthrough Definition
The code defines breakthrough as the first invasion of any outlet pore.

This is implemented as:

`breakthrough_seq = min(ip["pore.invasion_sequence"][outlet_pores])`

The breakthrough pressure is extracted from all throats invaded up to that breakthrough sequence.

Physical meaning:

- breakthrough is not full drainage,
- it is the first capillary connection from inlet region to outlet region,
- all later hydraulic evaluation is performed on that breakthrough-state invaded structure.

See [groove_openpnm_case.py (line 2218)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2218).

## 9. Connected Path Length
The function `compute_connected_path_length(...)` computes the shortest connected path length across all throats invaded up to breakthrough.

Physical meaning:

- this is a geometric connectivity metric,
- it estimates how long the shortest breakthrough path is,
- it is not a time solve and not a hydraulic resistance by itself.

See [groove_openpnm_case.py (line 2247)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2247).

## 10. Hydraulic Evaluation Of The Breakthrough Path
### 10.1 Why A Flow Solve Is Still Needed
Invasion percolation tells the code:

- where liquid can enter,
- which structure is invaded,
- when breakthrough occurs.

It does not tell the code:

- how much liquid can pass through that invaded structure,
- how the pressure field distributes,
- whether one breakthrough path is hydraulically much better than another.

That is why the code applies a simplified hydraulic solve after breakthrough.

### 10.2 Hydraulic Conductance Formula
In `estimate_liquid_flow(...)`, the throat hydraulic conductance is approximated by:

`g = pi * d^4 / (128 * mu * L)`

where:

- `d` = throat diameter,
- `mu` = liquid viscosity,
- `L` = throat length.

Physical meaning:

- wide throats are much more conductive than narrow throats,
- long throats are less conductive,
- more viscous fluids flow less easily,
- the invaded path is therefore not evaluated only by connectivity, but also by hydraulic ease of flow.

See [groove_openpnm_case.py (line 2293)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2293).

### 10.3 OpenPNM Algorithm
The hydraulic evaluation uses:

- `op.algorithms.StokesFlow`
- `op.phase.Water`

Boundary conditions:

- inlet pressure = `flow_pressure_drop_Pa`
- outlet pressure = `0`

The solved quantity is the steady outlet flow rate:

`Q = abs(sum(sf.rate(pores=outlet_pores)))`

This is not a transient drainage simulation. It is a steady hydraulic proxy for the breakthrough liquid path.

See [groove_openpnm_case.py (line 2293)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2293).

## 11. Drainage-Time Proxy
The code converts the solved flow rate into a reported drainage time using:

`drainage_time_s = reference_volume_m3 / liquid_flow_rate_m3_per_s`

if `Q > 0`, otherwise `drainage_time_s = inf`.

Physical meaning:

- this is a reduced throughput-based time proxy,
- it is not a real time-dependent liquid accumulation and drainage simulation,
- it compares how quickly a reference liquid volume could be drained through the breakthrough structure under the imposed pressure drop.

See [groove_openpnm_case.py (line 2368)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2368).

## 12. What The Main Case Function Returns
`run_case_bundle(...)` returns:

- `result`
- `network`
- `meta`
- `masks`
- `pore_occupancy`
- `saturation`
- `ip`

This case bundle contains both scalar summary data and the full solved data needed for plotting, postprocessing, and VTK export.

See [groove_openpnm_case.py (line 2368)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2368).

## 13. OpenPNM Components Used
The following OpenPNM components are used directly in the groove workflow:

- `op.network.Cubic`
  - structured pore network generation
- `op.models.collections.geometry.spheres_and_cylinders`
  - pore and throat geometry models
- `op.phase.Water`
  - liquid phase container for capillary and hydraulic properties
- `op.algorithms.InvasionPercolation`
  - capillary invasion sequence and breakthrough structure
- `op.algorithms.StokesFlow`
  - steady hydraulic evaluation of the invaded path
- `op.io.project_to_vtk`
  - export of solved cases for ParaView

VTK export is implemented in [groove_openpnm_case.py (line 2561)](D:\Datenverarbeitung\_Python_General\Interface\water_transport_pnm\bpp_under_rib_groove_openpnm\src\groove_openpnm_case.py:2561).

## 14. Output Quantities
The case summaries include:

- `breakthrough_sequence`
- `breakthrough_pressure_pa`
- `connected_path_length_m`
- `liquid_flow_rate_m3_per_s`
- `drainage_time_s`
- `S_total_GDL`
- `S_under_rib`
- `S_under_groove`
- `S_under_channel`

These are reduced comparative metrics, not a complete PEMFC transport state.

## 15. What The Current Groove Model Does Not Yet Include
The present workflow does not yet include:

- full 3D representative GDL two-phase transport,
- vapor transport and condensation coupling in this groove module,
- heat transport,
- electrochemical current-voltage coupling,
- explicit groove void pores above the GDL,
- transient drainage physics.

## 16. Recommended Short Technical Description
The following short description is aligned with the current code:

“A reduced pore-network model using OpenPNM is used to represent a cathode-side GDL segment below a rib and a small adjacent channel-side outlet region. Liquid-water transport is restricted to the top interfacial GDL layer, yielding a quasi-2D description of lateral drainage. Rib grooves are modelled as selected top-surface GDL pores and their connecting throats, which provide a connected transport path toward the channel outlet. Liquid-water occupancy and the breakthrough liquid-path structure are identified by capillary invasion, and the hydraulic transport capability of this path is then evaluated using a simplified steady Stokes-flow calculation.”

