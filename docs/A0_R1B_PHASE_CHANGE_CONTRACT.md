# A0-R1b phase-change interface contract

## Status and scope

This contract describes a disposable test adapter over existing Level A functions. It does not define a production configuration schema or change contact physics. The fixture has a closed liquid outlet, zero liquid injection, Approach A capillary ranking without an imposed 20 kPa displacement, and prescribed temperature held fixed in time. The prescribed field may vary by pore.

## Types and field ownership

`P` and `E` are pore and throat counts. Arrays follow native network order, including endpoint columns of `throat.conns`. Only the host creates or changes network and material data. Accepted liquid and event state has one writer, the event controller after a successful transaction.

| Field/type | Shape and units | Authority, constraints and lifetime |
|---|---|---|
| OpenPNM network identity, coordinates, connectivity | object, `float[P,3]` m, `int[E,2]` | Host. Stable IDs and endpoint order for a run. Valid endpoint IDs. Temporary phases and algorithms use this network. |
| Geometry, capacities, region and eligibility masks | diameters and lengths m, capacities `float[P]`/`float[E]` m³, Boolean masks | Host defines geometry and boundary memberships. Accepted controller preserves volume capacity through state validation. Geometry or mask changes invalidate rate snapshots. |
| Absolute temperature, pressure, saturation and diffusivity | `T[P]` K, `P[P]` Pa, `X_B*[P]` dimensionless, `D` m²/s | Host. Positive finite T/P, and physical mole fractions. Regenerate Antoine equilibrium, cD and dry segment conductances from current inputs before evaluation. R1b fixtures also allow explicitly prescribed X_B* and conductance for analytical tests. |
| Dry and active conductances, gas access | `float[E]` mol/s per unit `X_B`, `bool[E]` | Host constructs dry conductance. Level A derives gas access from accepted contacts/filling and active conductance equals dry conductance times gas access. Zero represents an exactly blocked connection. |
| Boundary settings and transport inputs | channel IDs and dimensionless `X_B,ch`; bottom IDs and aligned rates mol/s | Host. Disjoint ownership of incompatible Dirichlet and rate conditions. External water generation is positive and enters the native transformed-variable balance with the opposite sign. Side/rib no-flux stays implicit. |
| Liquid inventory and contacts | pore/throat m³ on `[0, capacity]`; endpoint contact `bool[E,2]` | Controller exclusively writes the accepted inventory/contacts after validating the private trial. Phase change provides rates and prospective sites. |
| Owner IDs, pending claims, lineage, clock and state revision | integer pore/throat IDs, event records, time s and exact rational interval | Controller. Stable ID namespaces for physical owners and prospective nuclei. Derived active interface attribution follows liquid topology and conductance. |
| Mode, settings and tolerances | explicit ON/OFF and mode epoch, existing numerical controls | Host changes mode at an accepted event boundary. New evaluation required after each switch. |
| Trial equilibrium masks, `X_B[P]`, active-set iteration history and reported residuals | bool, dimensionless, iteration records, mol/s | Host assembles fresh OpenPNM phase/algorithm state for each solve. Phase-change component proposes constraints and consumes native rates. Trial data are scoped to this evaluation. |
| Local liquid exchange and owner totals | `q[P]` and `q[identity]` mol/s, `Q[identity]` m³/s | Phase-change component. Condensation positive, evaporation negative. Aggregate each interface once by unique physical/prospective identity, with separate gross terms for diagnostics. |
| Saved checkpoint | versioned serialization | Explicit restart or evidence only. Restore through accepted validation. It does not own mutable state and ordinary events keep the current network. |

## Evaluation and publication

```text
evaluate(accepted_state, native_network, settings)
    validates bound inputs and selects ON or OFF
    uses native FickianDiffusion and returns Snapshot + detached diagnostics
consume(snapshot)
    checks immutable payload, input binding, mode epoch and trial flag
    replays evaluation to validate prototype provenance
    stages signed interval on a private candidate through existing controller
    refreshes candidate transport and attribution
    publishes candidate only after successful validation
    discards a refusal with original state, claims, rates, clock and phase intact
```

Prototype `Snapshot(binding: str, mode: str, revision: int, trial_only: bool, owners: tuple, exchange_f64: bytes)` is immutable. Each owner row is `(kind, identity_id, q_mol_per_s, Q_m3_per_s)`. The bytes are detached little-endian float64 in pore order and can be viewed read-only. The payload is batch-specific and has no checkpoint serialization promise. The minimal proposed downstream input is owner identity plus signed rate and binding to one accepted revision. Each trial evaluation returns diagnostic data separately. Such a rate belongs to its trial and cannot advance the accepted parent.

Example physical owner 11 in the V08 fixture before filling throat 2–3 has local +20 and −5 pmol/s, owner net +15 pmol/s, and `Q = q M_water / rho_liquid`. After the accepted topology change it has +20 and −10 pmol/s, net +10 pmol/s. The accepted clock and volume do not move during rate evaluation.

The binding includes object identity, network order/data, accepted record, thermodynamic fields, conductance, gas topology, boundaries, owners, pending claims and mode epoch. Changed inputs invalidate rates even when shapes match. Phase and algorithm references expire after each disposable evaluation. Later production integration should use explicit typed revisions and validated content tokens. The local pickle digest is an in-process test guard. The prototype deliberately re-evaluates sensitive inputs for validation, so it establishes correctness rather than an efficiency target.

## Diagnostics and refusals

The existing ON path returns solved potential, active conductance, active/prospective IDs, signed local interfaces, owner records, native solve count, and vapor and nodal residuals. The replay includes directed water flux `g(X_B,j-X_B,i)` and comparison against native `rate`; reversing connectivity reverses the oriented flux. Report gross condensation `sum(max(q,0))`, evaporation magnitude `sum(max(-q,0))`, and net `sum(q)`. Use the last for conservation. The OFF path supplies zero interface rates, no active-set sequence and no finite phase-change interval. A gas component without a channel reference is explicitly refused.

Invalid revision/foreign or trial-only snapshot, ambiguous attribution, unsupported contact and failed native refresh are refusal categories. A refresh may produce a prospective site or revised dry active set without volume. The existing event controller owns directional onset and re-planning. The thin R1b consumer explicitly defers that branch while the existing controller executes the positive and negative restart tests.
