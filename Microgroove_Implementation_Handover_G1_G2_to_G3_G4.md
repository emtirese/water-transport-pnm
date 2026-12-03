# SEN / PEMFC Microgroove Implementation Handover

**Version:** 1.0  
**Date:** 3 December 2026  
**Purpose:** Transfer the groove-specific implementation, verified results, model limitations and next implementation requirements into the global implementation conversation.

## 1. Scope and relationship to the global implementation

This handover covers the **BPP microgroove extension** of the existing OpenPNM water-transport model. It is not a replacement for the global GDL implementation.

The governing principle is:

- The **global implementation** remains authoritative for the existing GDL physics, including its validated transport, nucleation, condensation/evaporation and latent-heat formulations.
- The **microgroove implementation** adds optional BPP geometry, GDL–groove coupling, groove gas transport, groove thermal treatment and eventually groove liquid transport/outlet handling.
- Groove-specific code must reuse the global physical models wherever their assumptions apply. It must not create parallel versions of the same GDL physics.

Repository:

`D:\Datenverarbeitung\_Python_General\Interface\water-transport-pnm`

The original 320 µm workflow must remain unchanged in its default behavior. The 840 µm angle-comparison study is a separate, opt-in side workflow.

**Dependency:** G3 should begin only after the global implementation steps 05–11 (or their current equivalent) have been completed, reviewed and frozen in the global implementation conversation. Their completion status must be confirmed there; this groove handover does not assume that they are complete.

## 2. Current implementation status

### G1 — Optional groove geometry: completed

- Optional, isolated microgroove geometry workflow.
- Original GDL y/z geometry and base GDL network are retained.
- Effective groove gas-volume control volumes and groove connections are generated from configuration.
- Groove dimensions, axial segmentation, volume and mouth geometry are calculated from inputs rather than hard-coded case-specific coordinates.
- Paired flat/grooved comparison was established so both cases can use the same underlying GDL realization.
- Geometry checks include pore/throat counts, groove volume, connection inventory, contact-area accounting and segmentation checks.

G1.2 readiness/preflight and G1.3 invasion-percolation diagnostic were also developed historically. **G1.3 is not part of the accepted physical implementation and must not be used as the final liquid-water model.** The user explicitly excluded that diagnostic from the future physical workflow. Its assumed thresholds and artificial invasion setup are not evidence of physical groove drainage.

### G2 — Dry vapor and thermal transport: completed

| Stage | Status | Implemented scope |
|---|---|---|
| G2a | Complete | Geometry-specific vapor/thermal transport-property and BC adapter; native OpenPNM algorithms prepared |
| G2b | Complete | Steady vapor diffusion with native `FickianDiffusion`; outlet budgets and mass conservation |
| G2c | Complete | Steady heat conduction with native `FourierConduction`; groove gas temperature and BPP roof/sidewall thermal coupling |
| G2d | Complete | One-way coupled dry, nonisothermal workflow: heat solution → temperature-dependent vapor properties → vapor diffusion → porewise RH |
| G2d-S | Implemented | Spatial RH, through-plane, CH–RIB–CH and regional under-rib analysis |
| G2d-A840 | Implemented | Separate 840 µm flat/90°/60°/45° dry angle-comparison workflow |
| G2d resistance audit | Implemented | Four-group vapor-conductance audit and 90° one-at-a-time sensitivity screening |

G2a–G2d use native OpenPNM transport algorithms; custom code is primarily for geometry, conductance/property assignment, boundary-condition mapping, case orchestration and diagnostics. Do not duplicate the OpenPNM solver algorithms.

## 3. Geometry configurations and reference assumptions

### 3.1 Original 320 µm reference

- Original domain: 320 × 1200 × 320 µm.
- Original structured GDL realization: 8 × 30 × 8 = 1,920 pores; 5,216 original GDL throats.
- Reference configuration: two transverse 90° grooves, each 40 × 80 × 480 µm in the original setup.
- This model underlies the earlier G1/G2 development and must remain preserved.

Original 320 µm G2d reference results (do not mix with 840 µm results):

- Groove-mouth vapor discharge: approximately 25.60% of generated vapor.
- Under-rib volume-weighted mean RH: 115.09% flat → 103.65% grooved; ΔRH ≈ −11.44 percentage points.
- Under-rib GDL pore volume with RH > 1: 96.36% flat → 58.97% grooved; change ≈ −37.39 percentage points.

### 3.2 Separate 840 µm angle-comparison study

The 840 µm study is an independent configuration and new numerical reference, not an extension that overwrites the 320 µm model.

- Domain: **840 × 1200 × 320 µm**.
- GDL lattice: 21 × 30 × 8 = **5,040 original GDL pores** and 14,082 original GDL throats.
- Channel regions: y = 0–360 µm and 840–1200 µm.
- Rib region: y = 360–840 µm (480 µm wide).
- Four cases: `F0_Flat`, `F1_90deg`, `F2_60deg`, `F3_45deg`.
- Two grooves in each grooved case; depth 80 µm.
- Angle is measured relative to the main-channel x direction; 90° is transverse.
- The two groove centre-lines pass through (x,y) = (350,600) and (490,600) µm at rib midline.
- Use one common GDL realization across all four cases for paired comparison.

### 3.3 Matched groove geometry for 840 µm study

The 45° normal groove width is fixed at 40 µm. Other widths are adjusted to preserve projected GDL-facing area, channel-mouth opening area and groove volume.

Let `M = 40/sin(45°) = 56.5685425 µm`:

- Normal groove width: `w(theta) = M sin(theta)`.
- Centreline length across the 480 µm rib: `L(theta) = 480/sin(theta)`.
- Mouth opening width measured along x: M.
- Depth: 80 µm.

| Parameter (per groove) | 90° | 60° | 45° |
|---|---:|---:|---:|
| Normal width | 56.5685 µm | 48.9898 µm | 40.0000 µm |
| Centreline length | 480.000 µm | 554.256 µm | 678.823 µm |
| x displacement between mouths | 0 µm | 277.128 µm | 480.000 µm |
| Internal groove-normal axial cross-section | 4,525.48 µm² | 3,919.18 µm² | 3,200.00 µm² |
| Projected GDL-facing area | 27,152.90 µm² | 27,152.90 µm² | 27,152.90 µm² |
| Area per channel mouth | 4,525.48 µm² | 4,525.48 µm² | 4,525.48 µm² |
| Cavity volume | 2.172232 nL | 2.172232 nL | 2.172232 nL |

For two grooves: total projected GDL-facing area = 54,305.80 µm²; total four-mouth opening area = 18,101.93 µm²; total cavity volume = 4.344464 nL.

The ideal isolated axial diffusion resistance ratios are 90°:60°:45° = 1:1.333:2; corresponding conductance ratios = 1:0.75:0.50. These are geometric benchmark ratios at equal diffusivity, not the resistance ratios of the complete GDL–groove–channel system.

## 4. G2d physical model and boundary-condition contract

### 4.1 What G2d calculates

G2d is a **stationary, dry, nonisothermal, diffusion-dominated gas model**:

1. Solve heat conduction with native OpenPNM `FourierConduction`.
2. Preserve the solved thermal state and update local temperature-dependent vapor properties.
3. Solve vapor diffusion with native OpenPNM `FickianDiffusion`.
4. Calculate porewise RH from local vapor partial pressure and local saturation pressure (Antoine relation).

It is not a transient time-to-steady-state simulation. RH > 1 is allowed because condensation is not active in G2d.

### 4.2 Vapor and thermal BCs

- Water vapor is generated at the CL-side GDL boundary using the prescribed source density.
- In the 840 µm setup, the CL source is distributed over the original bottom GDL pores (630 for the 21 × 30 in-plane lattice).
- Conventional channel-facing GDL boundaries use prescribed channel vapor composition.
- Each groove has two channel-mouth reservoirs with prescribed channel vapor composition and a finite terminal diffusion resistance. The reservoir connector nodes have zero storage.
- The GDL–groove interface uses finite diffusive connections with a nominal effective gas-accessibility factor `f_open = 0.50`.
- Both mouths have the same prescribed channel composition in the current dry model. There is no channel pressure gradient, imposed gas velocity or groove convection.
- Groove thermal mouths are adiabatic in the current model.
- Groove roof/sidewall thermal exchange uses the existing lumped BPP wall-temperature treatment referenced to `T_rib`; the groove gas temperature is solved rather than simply prescribed as `T_rib`.
- The current model includes geometry-dependent roof/sidewall areas and thermal conductances. Machining/roof-thickness feasibility and detailed local wall temperature distributions are not experimentally calibrated.

### 4.3 Critical terminology

`f_open = 0.50` means an **assumed effective GDL–groove gas-accessibility / vapor-transfer area factor**. It is not:

- 50% groove gas filling;
- 50% GDL porosity;
- intrinsic GDL permeability;
- a measured percentage of open surface pores.

All groove cavities are treated as 100% gas-filled in the dry G2d cases.

“Groove vapor removal” means net water-vapor flux leaving through groove mouths divided by total CL-generated water vapor. It does NOT mean the same percentage of under-rib RH is removed.

“Supersaturated GDL volume fraction” means the fraction of original GDL pore volume with predicted RH > 1. It is NOT liquid-water saturation or condensed-water fraction.

## 5. 840 µm angle-comparison results

The four 840 µm cases were solved with the same physical operating point, same source densities and `f_open = 0.50` only. No additional opening-factor sensitivity was included in this angle study.

Reported results (rounded; exact values are in the angle-study `case_metrics.csv`):

| Metric | Flat | 90° | 60° | 45° |
|---|---:|---:|---:|---:|
| Groove-mouth discharge [% of generation] | 0 | 13.933 | 13.647 | 13.705 |
| Under-rib mean RH [%] | 115.30 | 109.23 | 109.36 | 109.46 |
| Under-rib ΔRH vs flat [pp] | — | −6.066 | −5.939 | −5.835 |
| Under-rib volume with RH > 1 [%] | 96.32 | 84.18 | 84.36 | 85.52 |
| Change in supersaturated volume vs flat [pp] | — | −12.14 | −11.97 | −10.80 |
| Maximum groove-gas RH [%] | — | 87.62 | 89.70 | 93.48 |
| Mean CL temperature increase vs flat [mK] | — | +5.39 | +10.57 | +15.54 |

Interpretation:

- Adding grooves improves dry-model under-rib vapor conditions relative to flat.
- The differences between 90°, 60° and 45° in spatially averaged RH and groove-mouth discharge are small.
- The maximum RH inside the groove increases with inclination (90° → 45°), consistent with greater internal axial diffusion resistance, while the coupled GDL averages remain similar.
- This is not evidence that orientation is irrelevant in wet operation. G2d excludes liquid intrusion, liquid blockage, channel pressure gradients, gas convection and oxygen transport.
- The new 840 µm model has 13.47% projected groove coverage of the rib area, compared with 25% in the original 320 µm setup. Do not compare their absolute performance as if they were the same geometry/domain.

## 6. Poster figure plan for the 840 µm angle study

The requested figure mapping is:

- **Fig. 1:** Three separate through-plane RH plots, one for each 90°, 60° and 45° case, each compared with the common flat reference.
- **Fig. 2:** One combined CH–RIB–CH RH comparison for flat + all three angles, with paired ΔRH profiles. CL-side z=20 µm and top GDL z=300 µm are included.
- **Fig. 2C (proposed addition):** Upper-half GDL plane-averaged RH(y), volume-weighted over x and z=180, 220, 260, 300 µm (84 original GDL pores per y-plane for the current 21 × 8 x-z lattice), plus paired ΔRH. This was proposed as a plotting addendum; implementation status must be checked before claiming it is complete.
- **Fig. 3:** Omitted.
- **Fig. 4:** Three separate flat-versus-angle RH field figures, one per angle. For inclined grooves, fixed-x y-z slices must show only the true geometric intersection; do not draw an artificial full-width transverse groove.
- **Fig. 5:** One combined four-panel 3D geometry comparison: flat, 90°, 60°, 45°.
- **Figs. 6 and 7:** Not required for the 45°/60° angle study. No new opening-factor or stochastic-realization sensitivity plots are required for that poster set.

The current Fig. 5b file supplied was named as a no-connections geometry view. If it is used to explain network coupling, a separate connections visualization may be needed; the geometry-only image should not be presented as evidence that connections are displayed.

## 7. G2d resistance audit — completed, interpretation limits

Four vapor-connection groups were audited:

- R1: GDL–GDL connections.
- R2: GDL–groove interface connections.
- R3: groove axial segment-to-segment connections.
- R4: groove-to-channel terminal mouth connections.

An isolated groove benchmark recovered the expected axial conductance ratios 90°:60°:45° = 1:0.75:0.50.

The 90° one-at-a-time screening used conductance multipliers 0.5, 1, 2 and 10 while freezing the baseline thermal field. Reported local sensitivities:

| Group | Under-rib RH sensitivity [pp per ln(g)] | Groove discharge sensitivity [pp per ln(g)] |
|---|---:|---:|
| R1 — GDL | −26.748 | −3.805 |
| R3 — internal groove | −1.016 | +1.950 |
| R2 — interface | −0.678 | +1.669 |
| R4 — mouth | −0.114 | +0.316 |

Interpretation limits:

- R1 scales the broad GDL network, including paths to conventional channel outlets; it is not a groove-only design parameter.
- The network has distributed sources and parallel/branching paths. R1–R4 are not four resistors in one series circuit and must not be assigned percentages summing to 100%.
- Sensitivities are numerical leverage around the selected dry reference, not calibrated physical resistance shares.
- The audit is a dry-vapor diagnostic. The hierarchy may change under liquid intrusion, gas convection and oxygen transport.
- Do not use the audit to claim that R4 is unimportant for liquid discharge; the current R4 is only the finite vapor-diffusion terminal closure.

## 8. Software integrity and reproducibility status

### T21/D32 integrity

- The original v1 integrity manifests and historical assertions are preserved.
- Two intentional plotting changes were approved under a separate v2 integrity policy: pore-size visualization in `bpp_microgroove_geometry.py` and the graded RH>1 visualization in `main_figures.py`.
- The latest user-confirmed result: **v2 check passes 2/2; T21 PASS; D32 PASS; no files modified during the check.**
- This closes the two integrity checks under v2. Historical v1 hash expectations remain unchanged and are not expected to match the two intentionally modified plotting files.

### A840 clean-build regeneration

Still outstanding as a separate reproducibility gate. The adapter/replay tests do not by themselves prove a fresh reconstruction from configuration and seed without loading saved network states.

Required clean-build test before treating A840 as fully reproducible:

1. Fresh process and clean temporary output directory.
2. Read only the committed A840 configuration, source code and fixed seed.
3. Rebuild GDL, groove geometry, polygon overlap mapping, conductances, BCs and source definitions; do not load saved network/solution NPZ arrays.
4. Re-run the four dry cases.
5. Compare GDL arrays, groove geometry, connection mappings, conductances, T, vapor composition, RH, mouth fluxes and conservation against accepted references using established tolerances.
6. Save provenance and a permanent opt-in regression test.

The 840 µm adapter uses a temporary compatibility context for some legacy interfaces. It has been described as suitable for the current serial diagnostic workflow; do not assume it is safe for concurrent/parallel case execution without redesign or explicit tests.

## 9. Next implementation stages

### G3 — Integrate phase change into the GDL–groove dry-transport framework

**Dependency:** The global GDL implementation (steps 05–11 or current equivalent) must first be complete, tested and frozen. The global chat must identify the authoritative functions, state variables, solver order, units and conservation conventions to reuse.

G3 should:

1. Reuse the validated global GDL nucleation, condensation/evaporation and latent-heat models; do not duplicate them in groove-specific code.
2. Preserve the original GDL pore identities and eligibility masks. Synthetic groove and zero-storage mouth nodes are not original GDL pores and must not automatically be included in GDL pore-nucleation, cluster, interface or source models.
3. Couple the global phase-change terms to the original GDL pores in the combined GDL–groove network, with vapor exchange through the existing GDL–groove links.
4. Conserve vapor mass and latent heat across GDL, groove and boundary regions.
5. Revisit the one-way G2d thermal→vapor sequence only as required by the already validated global latent-heat coupling. Follow the global solver/coupling strategy rather than inventing a parallel one.
6. Treat condensation on groove roof/sidewalls as an explicit open modeling decision. Do not apply a GDL pore-nucleation model automatically to artificial groove gas control volumes. If wall condensation is included, use a separately justified surface/wall formulation, with clearly defined area, mass sink and latent-heat deposition.
7. Initially validate flat and 90° paired cases; then extend to 60°/45° after the coupling is stable.

G3 acceptance: flat-case reproduction of the global phase-change reference; correct GDL-only eligibility; vapor and energy conservation; temperature/RH/phase-change fields; documented treatment or explicit exclusion of groove-wall condensation.

### G4 — Liquid-water transport, occupancy and groove discharge

G4 must convert the liquid produced/redistributed by G3 into a conserved liquid inventory and transport state.

Required physics/interfaces:

1. Physically defined GDL liquid pathways and capillary entry into the groove, based on actual surface pore/throat geometry or a documented geometric approximation—not the 40 µm lattice spacing as a pore radius.
2. Wetting/contact-angle and capillary-pressure assumptions with traceable sources or sensitivity ranges.
3. Liquid occupancy/storage in GDL pores and groove control volumes; partial occupancy where physically justified.
4. Hydraulic liquid conductance through occupied pathways, reusing existing OpenPNM models where their assumptions apply.
5. Feedback from liquid occupancy to gas-accessible vapor/O2 conductances; use existing multiphase/conduit conductance models only after verifying their inputs and phase-occupancy conventions.
6. Conservative liquid transfer from GDL to groove and through groove segments.
7. A physically meaningful channel-mouth liquid outlet model.

**Current vapor mouth BCs are not liquid outlet BCs.** The existing mouth composition Dirichlet conditions and finite vapor terminal resistance cannot be reused as liquid discharge conditions. G2d also has no channel pressure field or gas shear model.

Recommended staged outlet treatment:

- First establish a capillary exit barrier at the sudden groove-to-channel expansion (Young–Laplace/Washburn based on a defensible edge/throat scale and contact angle).
- Include liquid hold-up/storage at the mouth; breakthrough/connectivity must not mean instantaneous 100% removal.
- Add removal by channel gas shear and/or channel-wall wicking only when a defensible channel pressure/velocity/shear input or validated external correlation is available. If channel flow is not solved, prescribe these quantities transparently from an external channel model or data.
- Keep free drainage only as an optimistic limiting case, not the default physical conclusion.

The earlier G1.3 IP diagnostic is excluded from the final physical model. Do not use its artificial entry thresholds or results as proof of G4 behavior.

G4 acceptance: liquid mass conservation; capillary entry validation; persistent occupancy/storage; gas-path blockage feedback; groove liquid inventory; mouth hold-up; and actual discharged liquid flux distinct from liquid merely reaching a mouth.

### Oxygen and gas-flow coupling

O2 transport and pressure-driven channel/groove gas flow are not included in G2d. They are important for final PEMFC water-management conclusions because liquid blockage can reduce oxygen accessibility and channel pressure differences can drive flow through inclined grooves. Treat them as a subsequent explicitly scoped coupling task, coordinated with the global gas/CFD model. Do not claim improved cell voltage/current from the current fixed-source dry model.

## 10. Recommended implementation sequence and gates

1. Confirm global 05–11 completion and freeze the authoritative phase-change APIs.
2. Complete the independent A840 clean-build regeneration test.
3. Produce a short G3 integration design: data/state mapping, eligible pore masks, solver sequence, latent-heat accounting and groove-wall-condensation decision.
4. Implement G3 using the global models; validate flat first, then 90°, then 60°/45°.
5. Design G4 liquid inventory, GDL-to-groove capillary entry, hydraulic transport and mouth outlet before coding.
6. Implement G4 in stages, with conservative storage and no instantaneous removal assumption.
7. Add O2/pressure-driven gas-flow coupling when the required channel pressure/velocity data or model are available.
8. Reassess the four groove layouts under wet, coupled conditions. Do not declare the dry-model 90° ranking to be the wet optimum.

## 11. Instructions for the receiving global implementation conversation

- Treat this handover as the current groove-specific status record.
- Do not reimplement G1/G2a–G2d or duplicate global GDL physics.
- First confirm which global steps 05–11 are complete and identify the frozen functions and data contracts for nucleation, condensation/evaporation and latent heat.
- Use the existing G2d dry model as the groove-coupled pre-condensation baseline.
- Keep the 320 µm reference untouched and the 840 µm angle study isolated.
- Complete clean-build reproducibility before G3 integration.
- Design G3/G4 interfaces explicitly; do not automatically apply GDL pore models to artificial groove nodes or treat vapor reservoirs as liquid outlets.
- Keep all mass/energy balances and original GDL source/eligibility definitions auditable.

## 12. Current open questions

1. Is the global 05–11 phase-change implementation complete and frozen? Which exact functions and data structures are authoritative?
2. Should groove roof/sidewall condensation be excluded in first G3, or represented by a separate wall-condensation model?
3. What is the physical GDL surface entry throat/pore geometry for GDL-to-groove liquid access? XRM data or a documented approximation is needed.
4. What contact angles/wettability and hysteresis assumptions apply to GDL, groove floor, roof and sidewalls?
5. What channel pressure/velocity/shear information can be supplied for the groove mouths?
6. Should the first G4 outlet model be capillary barrier plus finite hold-up, with gas-shear detachment added later?
7. What transient/time-stepping or event-based liquid-inventory framework best fits the existing global implementation?
8. When should O2 transport be coupled, and can it reuse an existing stack/channel CFD pressure field?

**End of handover.**
