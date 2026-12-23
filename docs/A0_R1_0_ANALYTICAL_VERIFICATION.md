# A0-R1.0 analytical micro-network verification

**Level A agrees with the independent calculations within the tested envelope.** V01–V12 produced 191 passing comparisons, zero failures, and three explicitly unsupported capabilities. A separate process reproduced the interrupted-loop restart and the next checkpoint digest. This suite is ready as a verification benchmark for R1a–h. A0-R itself is recorded as **NOT_RUN**, and the results grant no production integration or physical acceptance.

## What was measured

| Case | Result | Main quantitative finding |
|---|---|---|
| V01 | Pass | Bare and physically free-node solves give +13.333333 pmol/s on both chain links. Equation (2)–(3) geometry gives 6.10714147e−9 mol/s for the complete conduit. |
| V02 | Pass | +20 pmol/s adds 0.3613897693 pL in 1 s to the 0.50 pL pore. |
| V03 | Pass | −20 pmol/s removes 0.3613897693 pL in 1 s from the same starting state. Complete depletion takes 1.3835477439 s. |
| V04 | Pass | Equal composition gives zero exchange, no prospective nucleus, and no finite signed event. |
| V05 | Pass | At 350.15 K and 110 kPa, saturation pressure is 41,861.9051 Pa. RH 1.01 gives +6.162636 pmol/s to one prospective nucleus, initially with zero storage. |
| V06 | Pass | Eligible Washburn pressures are 2004.093, 4008.185 and 8016.371 Pa. The first choice is 1–2. Native IP matches monotone ranking on the equivalent graph. |
| V07 | Pass | The throat fills at 0.5534191 s. The pore adds another 2.2136764 s, for 2.7670955 s and 2.00 pL total. The refreshed owner rate stays +20 pmol/s because the other branches are sealed. |
| V08 | Pass with scope limit | +20 and −5 pmol/s sum to +15 pmol/s for owner 11. Water fills the distant throat 2–3. Refresh after that event gives +10 pmol/s. Internal hydraulic flux is unsupported. |
| V09 | Pass | Gas entry through the 20 µm conduit ranks at 7200 Pa with a water-side receding angle of 60°. The 0.50 pL pore depletes without an imposed displacement pressure. |
| V10 | Pass | +0.25 and −0.10 pL/s share 0.50 s. Stores change by +0.125 and −0.050 pL. The separate exact tie completes both stores on the same interval. |
| V11 | Pass with scope limit | A filled contact merges owners, a terminal bridge removal splits them and rebinds the claim, and the alternate loop preserves connectivity. The ambiguous interrupted bridge is refused. |
| V12 | Pass with scope limit | A one-sided attached throat gives +208.333 pmol/s just below full and −125 pmol/s at full. The inferred local refill time is 3.27e−18 s, below the example 1 s clock ULP. The fixed-boundary attempt cannot demonstrate a cycle because the interface refresh refuses. |

[Hand calculations and fixture diagrams](A0_R1_0_HAND_CALCULATIONS.md) · [Per-check signed inputs, errors and tolerances](../outputs/structured_main/manual_reference_case/diagnostics/a0_r1_0/comparisons.csv)

## Where a hand prediction changes

1. **Gas-only diffusion versus activation.** The preserved first run compared the free-node calculation to a supersaturated middle pore in Level A. Agreement ends at the active-set change. That pore binds to saturation, changing the link rates from +13.333 / +13.333 to +20 / 0 pmol/s. The final suite tests both the free and the activating case explicitly. The initial comparison exposed a fixture-assumption mismatch.
2. **Strict nucleation versus the numerical active set.** At RH 1 + 1e−12, the initial Eq. (16) selector flags the unconstrained pore. The separate, cold-start Level A complementarity check compares the potential deficit against its 1e−11 numerical bound and leaves the pore inactive. This identifies a difference between two existing checks at tiny supersaturation. The 1.01 RH case is above both criteria and receives one mass credit after activation and refresh.
3. **Fixed-rate timing versus a changed interface.** Sealed branches leave the rate unchanged at throat completion in V07. In V08 a newly supplied vapor boundary removes part of the series resistance, doubles the evaporation contribution from −5 to −10 pmol/s, and makes the old rate unusable for the next event.
4. **Unsupported contact and representability.** The V12 gas entry is on the other side of a full pore from an attached liquid parcel. Level A rejects the proposed source recession for a full parcel and for tiny positive parcels below the activity threshold across three capacity scales. In each case the parent is unchanged. The separate exact-full and one-ULP-below-full results are prescribed topologies. Their sign change and clock estimate do not establish an autonomous oscillation. The supported loop did accept directional partial and terminal withdrawal at fixed boundaries, including a clean-process restart. Rewetting was tested separately with an imposed channel change.

Before any R1 implementation changes, the model needs an explicit rule for when connected liquid survives partial source withdrawal, which vapor node remains supported, and what to do when two owners could supply it. The suite supplies checking points for signed exchange, ownership, elapsed time and storage. It establishes no general physical closure for ML-11 through ML-13 and no resolved liquid flow. The archived 3D event 74 and RH 0 dry 2D results are context from the previous work. This suite ran no full reference continuations.

## Paper and code mapping

The local PDF was checked at printed pp. 1327–1332, including Figs. 3 and 5. The conductance and sign were cross-checked against the printed equations. Condensation from gas at higher water partial pressure is positive in the ledger. For the decreasing transformed potential, this is opposite to the sum printed in Eq. (17). Eq. (19) as printed uses volume over net condensation or evaporation rate. In the SI ledger the molar rate is first converted by \(M_w/\rho_l\), and the signed direction and positive event time are handled separately. The paper includes the pore, connecting throat and previously partial volumes in the timing requirement. Level A tests individual supported topology stages. [Aghighi and Gostick (2017)](https://doi.org/10.1007/s10800-017-1126-6)

| Paper | Checked implementation |
|---|---|
| Eqs. (2)–(3) | `vapor_diffusion.paper_eq2_segment_conductance` and `paper_eq3_conduit_conductance`, through the production selector. OpenPNM provides sphere–cylinder conduit lengths and FickianDiffusion transport. The fixture prescribes diffusivity. |
| Eq. (9) | `reduced_capillary_pressure.calculate_reduced_capillary_pressure`, `reduced_invasion_candidates.select_reduced_invasion_candidates`, and `reduced_retraction.select_retraction`. OpenPNM public Washburn and monotone IP provide a separate eligible-graph comparison. Reversible or physical-time IP is outside the native comparator. |
| Eq. (16), Fig. 5 | `reduced_nucleation.detect_reduced_nucleation`, using the project’s OpenPNM Antoine model and a scalar Poling calculation. Empty-pore active-set behavior is checked independently. |
| Eq. (17) | `reduced_physical_vapor.solve_physical_vapor_diagnostic`, native `FickianDiffusion.set_value_BC` and `rate(mode="single")`, with signed gas-side exchange verified on the exposed edges. |
| Eq. (18) | `reduced_liquid_ownership.interface_ownership` and `reduced_cluster_mass_balance.evaluate_cluster_mass_balance`. Compare each signed contribution to its assigned physical owner or prospective nucleus. |
| Eq. (19), Fig. 3 | `reduced_bidirectional_events.plan_signed_interval`, `stage_signed_interval` and native `continue_signed_once`. The stage executor delegates to the existing growth and withdrawal functions and refreshes the solved fields after accepted topology changes. Restart uses `save_checkpoint` and `load_signed_checkpoint`. |

## Local execution and evidence

Workspace HEAD was `6b9f3925fce5a105ba22227483a81d72b1fc315d`, with the existing untracked `pnm_visualization/` directory. No repository AGENTS.md was found. The local interpreter loaded OpenPNM 3.6.1, NumPy 2.1.3, SciPy 1.17.1 and chemicals 1.5.1. The environment JSON records the absolute import paths and public API signatures. The accepted Level A settings include 997 kg/m³, 0.072 N/m, 98° growth angle, 60° water-side recession, prescribed T and a closed outlet. The physically computed saturation and conduit checks use 110 kPa.

Expected values are computed by the standard-library scalar oracle before the comparisons. Numeric assertions use a 2e−10 relative bound against the target or a declared characteristic rate or volume for near-zero values. The largest nonzero-target relative error was 6.95e−15, for the −5 pmol/s opposing exchange in V08. The native phase-change balance also uses its existing scale-aware conservation tolerance, and the signed scheduler checks element-level storage and integrated vapor closure against its own ledger bounds. Topology and identities use exact checks. The output files retain local gross rates and net-owner rates separately.

The established suite passed 149/149 before and after the study. The final audit verified 2,890 protected file hashes, including inherited ignored evidence and the existing user files in the workspace snapshot. The ledger, upstream code and accepted checkpoints were left in place.

Run these commands from the repository root in PowerShell.

```powershell
$env:PYTHONPATH = '.;tests;tests/step10e;tests/step10e_fix_pre;tests/step10e_fix_pre2_level_a0'
$pnmPython = (Get-Command python).Source
& $pnmPython -B tests/a0_r1_0/verify.py entry
& $pnmPython -B tests/a0_r1_0/verify.py protect
& $pnmPython -B tests/a0_r1_0/run.py
& $pnmPython -B tests/a0_r1_0/verify.py restart
& $pnmPython -B tests/a0_r1_0/render.py
& $pnmPython -B tests/a0_r1_0/verify.py regressions
& $pnmPython -B tests/a0_r1_0/verify.py finalize
```

New code lives in `tests/a0_r1_0/`. All runs write to the dedicated `a0_r1_0` diagnostics and scratch directories. The notebook reads saved figures. The acceptance JSON records the final regression counts, hash count, and artifact digests.

- [Notebook and seven figures](A0_R1_0_NOTEBOOK_EVIDENCE.ipynb)
- [Comparison matrix](../outputs/structured_main/manual_reference_case/diagnostics/a0_r1_0/comparison_matrix.json)
- [Environment and signatures](../tmp/a0_r1_0/environment.json)
- [Restart evidence](../tmp/a0_r1_0/restart_comparison.json)
- [Final acceptance record](../tmp/a0_r1_0/final_acceptance.json)
