# Scrum Plan: AP 7.1 Representative GDL Volume Model

## Feature Goal

Build an OpenPNM pore-network model of a cathode-side GDL below a
channel-rib-channel segment. External operating points provide the boundary
conditions: current density defines water production and overpotential can
define heat generation. An internal current-voltage model is out of scope.

## Workflow Ownership

| Label | Workflow | Purpose |
|---|---|---|
| `MAIN` | `structured_openpnm_workflow.ipynb` | Representative GDL model: operating points, vapor, liquid, O2 transport, summaries, and validation sweeps. |
| `GROOVE` | `structured_groove_workflow.ipynb` | Reduced top-layer design screening: rib/groove layout, capillary breakthrough, and hydraulic-flow proxy. |
| `BOTH` | Shared Python modules/configuration | Shared geometry conventions, material/contact-angle inputs, output schema, and later groove-interface coupling. |

**Task status:** `[x]` completed, `[~]` partly completed, `[ ]` not started.

## PHASE 1 – Reduced 2D Rib and Groove Screening

**Sprint goal:** Run a fast quasi-2D design screen for flat and grooved ribs.

| Status | Task | Workflow | Estimate |
|---|---|---|---:|
| [x] | Create the channel-rib-channel top-GDL geometry and boundary labels. | `GROOVE` | 4–6 h |
| [x] | Implement a conventional flat-rib, no-groove baseline with a channel outlet. | `GROOVE` | 4–6 h |
| [x] | Run capillary invasion from the under-rib source to the outlet and save breakthrough metrics. | `GROOVE` | 4–6 h |
| [x] | Identify the connected breakthrough path and calculate its hydraulic-flow proxy. | `GROOVE` | 4–6 h |
| [x] | Save initial/final XY visualizations and CSV/JSON case summaries. | `GROOVE` | 4–6 h |

## PHASE 2 – 2D Groove Design Studies

**Sprint goal:** Compare groove designs with controlled groove coverage and reproducible batch runs.

| Status | Task | Workflow | Estimate |
|---|---|---|---:|
| [x] | Support `centerline_symmetric` and `continuous_across_rib` patterns, with mirrored/non-mirrored variants. | `GROOVE` | 4–6 h |
| [x] | Match and validate the actual top-rib groove area fraction `phi_g`. | `GROOVE` | 4–6 h |
| [x] | Run batches across angle, layout, mirror mode, and `phi_g`; save deterministic output folders. | `GROOVE` | 4–6 h |
| [x] | Generate comparison tables and plots for saturation, breakthrough, and hydraulic flow rate. | `GROOVE` | 4–6 h |
| [x] | Add an optional post-breakthrough continuation proxy with separate history outputs. | `GROOVE` | 4–6 h |
| [~] | Re-run representative enabled cases and confirm that every `post_breakthrough/<case>/` folder contains history data. | `GROOVE` | 4–6 h |

## PHASE 3 – 2.5D Explicit Groove Interface

**Sprint goal:** Represent grooves as a thin, explicit interface network rather than only as selected GDL transport paths.

| Status | Task | Workflow | Estimate |
|---|---|---|---:|
| [ ] | Specify separate groove-interface pores/throats, their height, and their GDL-wall connections. | `BOTH` | 4–6 h |
| [ ] | Implement the optional groove-interface network generator while retaining the current reduced mode. | `GROOVE` | 4–6 h |
| [ ] | Assign configurable capillary entry pressures and hydraulic conductances to groove-interface elements. | `GROOVE` | 4–6 h |
| [ ] | Test GDL–groove–channel connectivity and prevent overlapping OpenPNM boundary conditions. | `GROOVE` | 4–6 h |
| [x] | Export network, throat, invasion, and groove-label fields to VTK for ParaView. | `GROOVE` | 4–6 h |
| [ ] | Add regression tests proving that the current reduced mode is unchanged when the interface is disabled. | `GROOVE` | 4–6 h |

## PHASE 4 – Representative 3D GDL Operating-Point Model

**Sprint goal:** Use experimental operating points to calculate water, vapor, liquid, and O2 transport in a representative GDL volume.

| Status | Task | Workflow | Estimate |
|---|---|---|---:|
| [x] | Support manual, synthetic-sweep, notebook-override, and optional CSV operating-point inputs. | `MAIN` | 4–6 h |
| [x] | Calculate and save resolved operating points and derived boundary conditions per case. | `MAIN` | 4–6 h |
| [x] | Solve water-vapor diffusion with the OpenPNM Fickian-diffusion option. | `MAIN` | 4–6 h |
| [x] | Provide optional iterative condensation-sink and condensation-weighted liquid-placement modes. | `MAIN` | 4–6 h |
| [x] | Calculate O2 transport consequences from liquid blockage and report effective diffusivity. | `MAIN` | 4–6 h |
| [~] | Use a real 3D representative GDL geometry; the current structured/surrogate network is available, but XRM-derived network generation is not complete. | `MAIN` | 4–6 h |
| [~] | Solve a spatial heat-transfer field; the current supported heat mode is mainly uniform. | `MAIN` | 4–6 h |

## PHASE 5 – Verification and Integration

**Sprint goal:** Make the model traceable, comparable, and ready for XRM and groove-interface studies.

| Status | Task | Workflow | Estimate |
|---|---|---|---:|
| [x] | Save config snapshots, operating-point JSON, summaries, and plot manifests. | `MAIN` | 4–6 h |
| [x] | Provide optional XRM metric comparison for arrays/profiles. | `MAIN` | 4–6 h |
| [~] | Maintain validation sweeps and comparison-panel outputs. | `MAIN` | 4–6 h |
| [ ] | Add a systematic single-phase permeability/diffusivity reference suite. | `MAIN` | 4–6 h |
| [ ] | Add automated regression tests for both workflows and their shared configuration contract. | `BOTH` | 4–6 h |
| [ ] | Document a reproducible XRM-to-network import and comparison workflow. | `MAIN` | 4–6 h |

## Where the Two Workflows Should Be Coupled

The coupling should happen **after PHASE 3 has an explicit groove-interface
network**, not by moving the current 2D screening logic into the main model.

| Coupling point | What is transferred | Direction |
|---|---|---|
| Geometry contract | Rib width, channel positions, groove angle, layout, `phi_g`, groove width, and mirror mode. | `GROOVE` -> `MAIN` |
| Groove-interface generator | Explicit groove pores/throats and their GDL-wall connections. | Shared module used by both |
| Material/transport contract | Contact angle, surface tension, pore/throat size models, and groove hydraulic properties. | Shared configuration |
| Boundary-condition contract | Channel-side drainage/access labels from the groove geometry become channel/GDL interface labels in the 3D model. | `GROOVE` -> `MAIN` |
| Comparison metrics | Saturation, breakthrough/connectivity diagnostics, liquid volume, O2 accessibility, and effective diffusivity. | `MAIN` outputs compared with `GROOVE` screens |

### Recommended Integration Order

1. Keep `structured_groove_workflow` as the fast geometry-design screen.
2. Implement the optional explicit groove-interface network in its shared Python module.
3. Reuse that module in `structured_openpnm_workflow` to place the same rib/groove geometry on the 3D GDL top surface.
4. Use the main workflow for operating-point-dependent water, vapor, liquid, and O2 results.
5. Use the groove workflow only for fast layout pre-selection and debugging.
