# water_transport_pnm

`water_transport_pnm` is an OpenPNM-based PEMFC gas-diffusion-layer (GDL) transport model.

The primary development route is:

```text
reduced_aghighi_2017
```

It is a reduced GDL condensation model based on Aghighi & Gostick (2017). OpenPNM supplies the network representation and numerical transport algorithms; this project supplies PEMFC-specific source terms, phase-change logic, and coupling.

The reduced route is not a complete electrochemical MEA model or a complete two-phase liquid-cluster model. It currently resolves GDL-scale temperature, H2O vapor transport, relative humidity, nucleation, equilibrium-interface phase change, and one latent-heat correction.

## Scientific reference

M. Aghighi and J. T. Gostick, “Pore network modeling of phase change in PEM fuel cell fibrous cathode”, *Journal of Applied Electrochemistry* 47 (2017), 1323–1338. DOI: `10.1007/s10800-017-1126-6`.

## Routes and configurations

| Route | Configuration | Purpose |
| --- | --- | --- |
| `reduced_aghighi_2017` | `configs/reduced_aghighi_2017_main_config.json` | Default global GDL run. Inherits the explicit reduced reference profile and writes to a separate output directory. |
| `advanced_persistent_legacy` | `configs/main_simulation_config.json` | Explicit historical compatibility and comparison route |
| legacy IP diagnostic/fallback | Explicit configuration only | Diagnostic or compatibility use; not the reduced reference route |

Run the reduced global GDL model from the repository root:

```powershell
& 'D:\OpenPNM\.venv\Scripts\python.exe' -B run_main_openpnm_case.py
```

The default manual case uses the existing 30 × 30 × 8 grid and writes to
`outputs/reduced_global_gdl/manual_reference_case`. The console reports Eq. (17)
exchange rates separately from physical liquid saturation, which is not yet
evolved by the reduced main workflow. The inherited three-event legacy
pseudo-time limit is inactive here.

Use `--config` to select an alternate profile explicitly. The reduced
development profile keeps its historical output directory. The bounded legacy
development profile is available for comparison:

```powershell
& 'D:\OpenPNM\.venv\Scripts\python.exe' -B run_main_openpnm_case.py --config configs/main_simulation_development_config.json
```

## Modelling philosophy

```text
OpenPNM       = network, FickianDiffusion, FourierConduction, geometry utilities
Project code  = PEMFC source terms, H2O properties, Eq. 2–3 conductance,
                RH, Eq. 16/17 logic, and latent-heat coupling
```

OpenPNM is used for `openpnm.algorithms.FickianDiffusion`, `openpnm.algorithms.FourierConduction`, network topology, and pore/throat geometric properties. Project code adds H2O-specific transport properties, source terms, RH, Eq. (16)/(17) logic, wet/dry topology, and latent heat.

## Current reduced-model scope

The reduced route predicts:

- spatial GDL temperature;
- H2O vapor mole fraction, concentration, and the transformed stagnant-film variable;
- relative humidity;
- strict supersaturation-based nucleation sites;
- local condensation/evaporation rates at active gas–liquid interfaces;
- latent-heat-corrected temperature, RH, and Eq. (17) rates.

It does **not** yet predict physical liquid saturation, persistent liquid volume, capillary liquid clusters, breakthrough, or a coupled O2/current-density solution.

| Paper / model element | Reduced-route status |
| --- | --- |
| H2O vapor transport, Eqs. (1)–(3) | Implemented |
| Paper Eq. (2)–(3) conduit conductance | Implemented; reduced reference default |
| Fourier heat conduction | Implemented with OpenPNM |
| RH and consistent saturation pressure | Implemented |
| Eq. (16) nucleation diagnostic | Implemented |
| Eq. (17) equilibrium-interface flux | Implemented through OpenPNM Dirichlet BCs and rates |
| One-pass latent-heat predictor/corrector | Implemented |
| Persistent clusters, Eq. (18), Eq. (19), O2 feedback | Not implemented in the reduced route |

## External PEMFC sources

The reduced route does not solve local electrochemistry. Current density `j` and overpotential `eta` are external inputs:

\[
\dot n''_{\mathrm{H_2O}} = \frac{j}{2F},
\qquad
q'' = j\eta .
\]

The lower-GDL H2O flux is distributed to boundary pores by their area weight:

\[
\dot n_{\mathrm{H_2O},i} = \frac{jA_i}{2F}.
\]

These source terms replace the complete paper electrochemistry block.

## Thermal model

Heat transport uses:

```python
openpnm.algorithms.FourierConduction
```

The reduced reference configuration uses:

```text
thermal.boundary_model = "paper_rib_dirichlet"
```

and applies:

\[
T = T_{\mathrm{rib}}
\]

on upper GDL pores beneath the rib. Channel-top and side boundaries retain their defined symmetry/no-flux treatment. The reduced route does not use GDL/BPP contact resistance or channel-side heat convection; these remain optional engineering/advanced implementations.

The thermal representation is an effective GDL network, not the paper’s interpenetrating solid dual network.

## H2O vapor transport

Dedicated reduced-route properties prevent reuse of a generic O2/N2 air diffusivity as H2O transport:

```text
pore.h2o_vapor_diffusivity
throat.h2o_vapor_diffusivity
throat.h2o_vapor_diffusive_conductance
pore.stagnant_film_transport_coefficient
throat.stagnant_film_diffusive_conductance
```

The paper’s stagnant-species variable is:

\[
X_B = \ln(x_B), \qquad x_B = 1-x_{\mathrm{H_2O}}.
\]

The reduced reference conductance setting is:

```text
reduced_vapor_transport.conductance_model = "paper_eq2_eq3"
```

For each pore-half and throat conduit segment:

\[
g_d=cD_{AB}\frac{(2r)^2}{L},
\qquad c=\frac{P}{RT},
\]

with the pore–throat–pore series relation:

\[
\frac{1}{g_{d,ij}}=\frac{1}{g_{d,i}}+\frac{1}{g_{d,t}}+\frac{1}{g_{d,j}}.
\]

The existing `FickianDiffusion` solver solves this network. `openpnm_size_factors` remains an explicit comparison option.

The channel H2O Dirichlet state uses the prescribed channel state and the same OpenPNM Antoine saturation-pressure property used elsewhere:

\[
p_{\mathrm{H_2O,ch}}=RH_{\mathrm{ch}}p_{\mathrm{sat}}(T_{\mathrm{ch}}),
\qquad
X_{B,\mathrm{ch}}=\ln(1-p_{\mathrm{H_2O,ch}}/P_{\mathrm{ch}}).
\]

## RH, Eq. (16), and Eq. (17)

Local RH follows the solved H2O state and local temperature:

\[
RH_i=\frac{c_{\mathrm{H_2O},i}}{c_{\mathrm{sat}}(T_i)}.
\]

### Eq. (16) nucleation

A currently dry, unconstrained pore is a site only when:

\[
RH_i>1.
\]

This is strict `> 1.0`: there is no 1.02 threshold, diameter sorting, maximum seed count, stochastic selection, or fixed initial saturation.

Channel Dirichlet pores and lower H2O source pores are not converted to conflicting equilibrium Dirichlet pores. If supersaturated, they are reported as constrained-boundary diagnostics. Accepted sites establish equilibrium-interface topology only; they do not create finite liquid volume, saturation, or a persistent cluster.

### Eq. (17) equilibrium interfaces

For each active interface pore:

\[
x^*_{\mathrm{H_2O},k}=\frac{p_{\mathrm{sat}}(T_k)}{P_k},
\qquad
X^*_{B,k}=\ln(1-x^*_{\mathrm{H_2O},k}).
\]

The OpenPNM vapor solve is repeated with these local value BCs. Project convention is:

\[
\dot n_{\mathrm{liq},k}>0 \Rightarrow \text{condensation},
\qquad
\dot n_{\mathrm{liq},k}<0 \Rightarrow \text{evaporation}.
\]

Wet topology is explicit:

- dry–dry throat: normal vapor transport;
- dry–wet throat: normal gas-side transport to a saturated interface;
- wet–wet throat: exactly zero vapor conductance.

Only a wet pore with at least one dry neighbour is an active Eq. (17) interface. A fully internal wet pore has no vapor flux or independent Eq. (17) rate; its local-equilibrium value is numerical anchoring only.

The signed vapor balance is:

\[
\dot n_{\mathrm{gen}}-\dot n_{\mathrm{out}}-\sum_k\dot n_{\mathrm{liq},k}=0.
\]

Gross condensation, gross evaporation, and signed net phase change are reported separately.

## Latent heat

The reduced predictor/corrector sequence is:

\[
T^{(0)} \rightarrow \text{Eq. (16)/(17)} \rightarrow
\dot n_{\mathrm{liq}}^{(0)} \rightarrow \dot Q_{\mathrm{lat}}
\rightarrow T^{(1)} \rightarrow \text{updated RH and Eq. (17)}.
\]

\[
\dot Q_{\mathrm{lat},i}=\dot n_{\mathrm{liq},i}\Delta h_{\mathrm{vap}}.
\]

Condensation is a positive thermal source and evaporation a negative source. Final temperature, RH, and Eq. (17) fields use \(T^{(1)}\), while the latent source uses predictor Eq. (17) rates. No nonlinear Picard loop is used.

A nonzero latent source on a temperature-Dirichlet rib pore is mapped to a neighbouring non-Dirichlet GDL pore, because OpenPNM cannot apply a source and value BC to the same pore. Total latent power is preserved and reported.

Completed reduced cases provide copied diagnostic snapshots in:

```python
result["reduced_diagnostic_states"]
```

- `dry_predictor`: dry vapor/RH before Eq. (16);
- `saturated_predictor`: Eq. (17) vapor re-solve at predictor temperature;
- `latent_corrected`: same topology after the single latent-heat correction.

## Geometry

The reference network uses `network.geometry_mode = "structured_cubic"`. Configured GDL dimensions and `nx`, `ny`, `nz` define thermal spacing:

\[
dx=L_x/n_x,\qquad dy=L_y/n_y,\qquad dz=L_z/n_z.
\]

Pore and throat radii define vapor/capillary conduit geometry and do not redefine thermal spacing. `geometry_mode = "xrm"` is reserved for a future imported network route.

## Notebook and outputs

Open `structured_openpnm_workflow.ipynb` with the configured OpenPNM kernel. The notebook explicitly starts from:

```text
configs/reduced_aghighi_2017_development_config.json
```

and calls the shared `run_main_cases(...)` pipeline. It keeps O2/electrochemistry disabled and reduced sweep plotting off by default.

Outputs are written below:

```text
outputs/structured_main/<case_name>/
```

Reduced physics figures are in the case `physics/` directory. Numbered figures have two visualizations:

- `XXa_...png`: pore-network rendering;
- `XXb_...png`: central YZ slice, one discrete cell per selected pore.

The b series uses actual pore values, pore-centre midpoint cell edges, and `pcolormesh(shading="flat")`. It uses no interpolation, smoothing, or averaging; its color normalization and displayed physical extent match the a series. Interface-rate and latent-heat b maps are masked outside active interfaces.

Reduced output emphasizes temperature, H2O vapor, RH, Eq. (16), Eq. (17), latent heat, and mass balance. It must not be interpreted as a Fig. 6 saturation or Fig. 8d evolved-liquid-cluster result.

## Auxiliary workflows and validation

### Stage 7e-1: independent 1D equation verification

Open `structured_openpnm_1d_diagnostics.ipynb`, or run:

```powershell
python -m openpnm_project.diagnostics.equation_verification_1d
```

`configs/reduced_1d_diagnostics_config.json` defines a deterministic uniform
`1 x 1 x 20` geometry. The reference thickness remains 320 µm, with
`dz = 16 µm`. The column area is one original xy control volume. Pore
diameter is the existing nominal value capped by the existing spacing
limit (14.4 µm here); throat diameter uses the existing z factor (12.96 µm).

The channel test uses the existing bottom water source and channel composition
BCs with a prescribed temperature field. A colder known-temperature case
exercises Eq. (16)/(17); zero-current sign cases verify condensation,
evaporation, and equilibrium. The rib test independently uses the existing
bottom heat source and rib temperature BC, plus prescribed diagnostic latent
rates. Both call the shared project physics modules and compare against
analytical discrete chain resistances. The endpoint pore-centre span is
`19*dz`, consistent with the current cell-centred boundary convention.

CSV pore/throat data, 300-dpi PNGs, BC records, and `verification_summary.json`
are saved under:

```text
outputs/structured_main/manual_reference_case/diagnostics_1d/
    channel_vapor/
    rib_thermal/
```

These are individual-equation checks. The notebook does not run a fully
coupled 1D problem or implement 2D diagnostics or liquid evolution.

The default notebook separates `Sanity / regression checks` from
`Physical-response diagnostics`. Its four main visual topics are local
Eq. (2)–(3) resistance, stagnant-film source response, Eq. (17) sign crossing,
and Fourier heat conduction (heat-source and conductivity variations).
Their seven primary plots retain the existing filenames under each
subsystem's `physical_response/` folder. Standalone property/conversion,
RH-temperature, Eq. (16), and latent-heat checks remain automated numerical
checks and CSV/JSON records, without main-section plots.
`physical_response_summary.csv` and `.json`
report expected/observed responses and PASS/FAIL using ordering, sign,
threshold selection, locality, and conservation. The Eq. (17) response uses
prescribed gas-reservoir RH on the horizontal axis; neighboring-pore RH is
exported separately. Supersaturated reservoir inputs are confined to these
diagnostic configuration copies.

Analytical-chain and conservation checks remain compact CSV/JSON sanity
results. Old numerical-overlay figures are retained under `sanity/` if
already present and are no longer generated by default. They can be
requested explicitly with `run_diagnostics(save_sanity_plots=True)`.

### Stage 7e-2: 2D coupled-physics diagnostics

Open `structured_openpnm_2d_diagnostics.ipynb`, or run:

```powershell
python -m openpnm_project.diagnostics.coupled_physics_2d
```

The diagnostic supplies deterministic uniform geometry to the same reduced
production pipeline through an optional network factory. Production boundary
labels and all transport/coupling modules are shared. The network is
`1 x 30 x 20`: y is the existing rib/channel direction, z is through-plane,
and the unused x dimension represents one original 40-µm control-volume strip.
The lateral span is 1200 µm (360–480–360 µm; 9–12–9 columns), thickness is
320 µm, dy is 40 µm, and dz is 16 µm. Pores are uniformly 14.4 µm; throats
use the existing OpenPNM nominal diameter factor with the existing directional
factors (7.2 µm lateral, 6.48 µm through-plane). No random geometry is sampled.

Outputs are saved under
`outputs/structured_main/manual_reference_case/diagnostics_2d/`, using
`reference/`, `current_density_response/`, and
`in_plane_conductivity_response/`. The reference has 24 figures following
01–11, with exact pore views (a), discrete cell overviews (b), and only two
throat-flow maps (02c heat, 03c vapor). Each response study has three compact
comparison figures. Reference `pores.csv`/`throats.csv` contain all 600 pores
and 1150 connections; JSON/CSV summaries record physical-response checks and
conservation for the dry, saturated-predictor, and latent-corrected states.

The production one-pass sequence remains two Fourier solves and three vapor
solves. Simultaneous condensation/evaporation and nonuniform RH feedback are
reported explicitly; the diagnostics do not force a decrease of every local
rate or RH. Internal wet gas anchors are masked from post-interface RH plots.
No liquid inventory, cluster growth, IP, Eq. (18), or Eq. (19) is added.

The separate groove workflow uses `structured_groove_workflow.ipynb` and `configs/groove_analysis_config.json`. Its saturation fields may use different liquid-placement logic and are not reduced-route condensation-cluster predictions.

`run_validation_suite.py` creates validation folders from `configs/validation/`. Interpret every validation result together with its active model route.

Focused tests cover routing, thermal BCs, H2O properties, stagnant-film transport, Eq. (2)–(3), Antoine consistency, Eq. (16), Eq. (17), wet/dry connectivity, vapor conservation, latent heat, and deterministic reference behaviour.

## Current limitations and next stage

The reduced route intentionally excludes Butler–Volmer electrochemistry, current-density feedback, O2 feedback, CL/MPL/membrane domains, dual solid-network heat transport, persistent liquid inventory, capillary growth, Eq. (18), Eq. (19), and evaporation-driven air invasion.

The next reduced stage is a persistent liquid-cluster model: establish inventory/connectivity, introduce a validated capillary growth/retraction mechanism, implement Eq. (18) cluster-rate bookkeeping, then add a minimal Eq. (19) pseudo-time coordinator with conservation tests.

The current reduced route is therefore a **GDL vapor-condensation and latent-heat model**, not yet a complete two-phase liquid-water transport model.
