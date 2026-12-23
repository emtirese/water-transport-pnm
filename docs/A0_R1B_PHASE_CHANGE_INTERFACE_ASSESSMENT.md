# A0-R1b — Optional phase change on a shared OpenPNM network

## Decision supported

The test prototype exercises Level A phase change and a vapor-only bypass on the same native OpenPNM network. Switching OFF preserves the accepted liquid inventory, contacts, gas obstruction and event claims. OFF introduces no saturation constraints, prospective sites, liquid exchange or latent source. An explicitly disconnected gas problem is refused. ON at equilibrium still imposes its equilibrium constraints even though its net liquid rate can be zero. Mode transitions are allowed at validated event boundaries and invalidate prior rate snapshots.

For event sequences compatible with the adapter, the existing controller plans and stages events on private state in memory. Post-event transport is refreshed and validated before the child is published. Directional onset is handled by the existing controller in the restart/refusal experiments. The prototype consumer refuses to recreate that branch. The supported loop and the ambiguous bridge therefore have distinct outcomes.

## Existing execution and proposed handoff

The production entry `run_main_openpnm_case.py` calls `pipeline.run_main_cases`. Within the pipeline, the reduced route retains its Fourier predictor, dry vapor/RH solve, Eq. (16) selector, Eq. (17) saturation solve and existing latent heat corrector. The signed Level A archive driver is separate. `tests/run_step10e_references.py` enters `reduced_step12c.reference_session`, which calls `reduced_step12a.initial_timing_inputs`. That function loads Step 11 balance and Step 9de architecture and calls `reduced_capillary.load_saved_physical_case`. The latter reconstructs an OpenPNM Network from archived `pore.coords` and `throat.conns`; it is the boundary to replace with a live handle during future integration. The current controller already supports `continue_signed_once(inputs, checkpoint)` with an in-memory object after that initial load. Only explicit restart needs a saved checkpoint.

Pass the live network, pore/throat ordering, phase and property inputs, dry vapor conductance, current eligibility/region masks, physical state and its revision, boundary data, capillary metadata and pending claims. The optional module is responsible for equilibrium/active-set proposals, local signed exchange and unique owner aggregation using native vapor solutions. It cannot grant liquid volume or commit topology. The controller remains the sole accepted-state writer.

## Equation dependencies

| Paper equation | Current responsibility and interpretation |
|---|---|
| (2)–(3) | Local `cD(2r)^2/L` and pore–throat–pore series resistance. The dry conductance is a host property. OpenPNM geometry size factors serve as a separate comparison. |
| (16) | Supersaturation identifies eligible prospective sites. The project computes a dry-state rate change from neighboring potentials. Strict `RH > 1` and the Level A complementarity threshold coexist, with distinct results in the near-saturation fixture. |
| (17) | Saturation sets the interface potential. Native `FickianDiffusion.rate` gives the project condensation-positive exchange. More negative `X_B = ln(1 - x_H2O)` means more water. The orientation changes the algebraic sign relative to the printed condensation expression. The externally prescribed positive water input enters the native `X_B` rate BC with the opposite sign. |
| (18) | Sum each local interface once into its physical owner or prospective site. Gross condensation and evaporation are separate diagnostics. Convert the signed molar net to liquid volume rate with `Q = q M_water / rho_liquid`. |
| (9), (19) | Existing downstream capillary ranking and event timing. Entry pressure controls order. Volume divided by Q controls elapsed time; the project scheduler stages the eligible growth or withdrawal volume on a shared clock. These operations contribute no additional source of water. |
| (15) | Future event-level latent power interface in this architecture. The signed continuation fixtures hold the spatial temperature field fixed in time. |

Paper mapping follows the local PDF, printed pages 1327–1332, and the accepted R1a review. The event-scoped inventory, project sign and gate rules are project choices. [Aghighi and Gostick (2017)](https://doi.org/10.1007/s10800-017-1126-6)

## Native refresh policy

Apply current pressure, temperature and phase properties, regenerate dependent diffusivity/saturation and conductance models, then derive the current gas access and equilibrium mask. Construct a fresh native FickianDiffusion for that assembly, apply the channel composition and bottom rate, and add supported equilibrium constraints only in ON. Solve and recompute actual fluxes, residuals, active/prospective attribution and signed owner rates. Repeat after any rate-determining change, including equal-sized topology or boundary changes, or any mode revision. The test-only adapter accepts a prescribed property bundle, so analytical fixtures can isolate the physics being checked.

Regenerating a phase property does not invalidate an old algorithm matrix. At the free middle pore the OpenPNM 3.6.1 default reused matrix retains −0.206666667 after conductance changes, versus −0.212000000 from the refreshed assembly and the independent analytic result. The public cache-disabled path with BCs cleared and replaced also matches fresh assembly in the changed-source and gas-mask controls. V08 alone cannot expose this problem because all its post-event potentials are prescribed or numerical anchors. Adopt fresh assembly as the correctness reference for R1c.

## Verification and limits

The accepted `local_02` result is **READY_FOR_R1C_BALANCE_DESIGN**, pending scientific review. All 12 probe groups passed. The scoped regression suite passed 149/149 before and after the prototype, and all 3,141 protected files matched their entry hashes. The fresh V01–V12 replay returned 191 PASS, zero FAIL, three UNSUPPORTED and zero BLOCKED. B08's global vapor residual was 5.17 × 10⁻²⁶ mol/s before the event and zero after it, against a 2.30 × 10⁻²⁰ mol/s tolerance. Clean-process restart reproduced the next accepted event and state digest after refusing a competing mouth on the same initial parent.

Use the accepted run's `final_acceptance.json` as the status record. It links the analytical replay, B01–B12 records, event/refusal and restart comparisons, and the five reproducible figures. The R1a prerequisites were 31 responsibilities and six passed probes. The accepted A0-R1.0 evidence has 191 PASS, zero FAIL, three UNSUPPORTED and zero BLOCKED. The historical trial was excluded. The initial R1b trial is retained separately from the accepted run. B08's first test attempt compared a float with a Decimal reference directly; converting the reference for comparison corrected the harness without changing the model or the target.

The near-saturation probe at `RH = 1 + 1e-12` is a strict Eq. (16) site but stays inactive in the cold-start Level A tolerance envelope. V08 verifies +15 to +10 pmol/s on topology refresh and makes no claim about hydraulic flux. V11 preserves atomic refusal for ambiguous bridge attribution. The prescribed +208.333 and −125 pmol/s V12 states do not establish cycling. Natural 3D event 74 and the dry-channel 2D contact blocker remain open. No full reference continuation, A0-R production run or scientific closure approval belongs to this gate. The laboratory fixture proves the optional interface for its stated scope.

R1c should consume each revision-bound signed owner/prospective contribution exactly once after conversion to m³/s. Future separately authorized injections and outlets each enter once into that same signed balance. At fixed revision, repeated evaluation or a rejected trial contributes no storage. Explicit restart revalidates the state and recomputes rates before the next event. ML-01–14, proposed ML-15, future outlet gates and the unresolved Step 13/14 numbering are recorded beside the run.

## Reproduction on Windows

Run from the repository root. Start a fresh run ID. The scripts use the existing interpreter and do not install packages.

```powershell
$env:PYTHONPATH = '.;tests;tests/a0_r1b;tests/a0_r1_0;tests/a0_r1a;tests/step10e_fix_pre;tests/step10e_fix_pre2_level_a0'
$env:A0_R1B_RUN = 'local_replay_01'
$wtPython = (Get-Command python).Source
& $wtPython -B tests/a0_r1b/r1b_gate.py entry
& $wtPython -B tests/a0_r1b/probes_r1b.py
& $wtPython -B tests/a0_r1b/r1b_gate.py after
& $wtPython -B tests/a0_r1b/finalize_r1b.py
```

Check each exit code before starting the next command. The accepted `local_02` run carries the unchanged pre-experiment environment, hash manifest and 149-test entry results from `local_01`, then reruns the corrected experiment and the full exit suite. The same-parent refusal check ran via `tests/a0_r1b/probes_r1b.py restart-same-root` and is included in the normal replay command. This preserves first-trial evidence and the chronology of before/after checks. The new files are in `tests/a0_r1b/`, `docs/A0_R1B_PHASE_CHANGE_*.md`, `tmp/a0_r1b/` and the corresponding reference diagnostics subfolder. All production files and historic evidence stay protected by the recorded manifest.
