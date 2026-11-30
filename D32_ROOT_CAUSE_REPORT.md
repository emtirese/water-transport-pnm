# D32 root-cause investigation and closure status

Date: 2026-11-16. Repository: water-transport-pnm.

## Decision

**D32 is not fully closed.** The G2c mismatch and an independently discovered transport-property mismatch are resolved by restoring their exact frozen bytes and isolating A840 compatibility. Two intentional plotting-source changes remain. They require either an explicitly approved versioned integrity baseline or a separately authorized plotting-isolation/reversion task. No expected hash, legacy test, notebook snapshot or saved simulation result was updated.

## What D32 actually protects

The unmodified test is tests/test_bpp_microgroove_g2d.py, test_D32_production_and_previous_outputs_unchanged_prior_cells_preserved. It reads outputs/structured_main/manual_reference_case/micro_groove/g2d_coupled_dry_transport/pre_implementation_SHA256.json.

That manifest has **437 entries**, of which **436 have byte-for-byte SHA256 assertions**. The dedicated microgroove notebook is deliberately excluded from the raw hash loop by the existing test; instead D32 checks its original cell prefix, metadata, disabled RUN_G2D_COUPLED_DRY flag and guarded append-only implementation. All four notebook checks pass. The independently generated comparisons report the raw notebook hash separately, without treating that pre-existing structural exception as a new exclusion.

D32 stops at the first failed assertion. Consequently the earlier G2c message did not demonstrate that every later file matched. This investigation evaluated every manifest entry independently, including missing-file detection, and did not stop at the first mismatch.

The integrity manifest itself remains unchanged:

```text
f2b0a8138d5dc4b931d24a2d5b16b9a9e8fdd5bf08b8e80def7c7ebcfbcd9117
```

## Complete mismatch inventory

Before intervention: **432/436 asserted files matched; four differed; none were missing.** All four frozen versions were independently recovered as exact Git HEAD blobs with the expected hashes. The complete 437-row CSV/JSON comparisons, not just mismatches, are in docs/d32_integrity_investigation/before/.

| Protected source | Before investigation | Current disposition |
|---|---|---|
| openpnm_project/diagnostics/bpp_microgroove_g2c.py | Functional changes to two validation predicates and four supporting lines | Restored exactly; frozen hash now matches |
| openpnm_project/geometry/bpp_microgroove_transport_properties.py | Optional geometry-builder hook and polygon-centroid thermal access direction | Restored exactly; frozen hash now matches |
| openpnm_project/plotting/bpp_microgroove_geometry.py | Physical-diameter pore rendering and associated colors/captions | Retained, approval pending |
| openpnm_project/plotting/main_figures.py | Graded supersaturation colormap, consistent normalization/colorbars and rendering metadata | Retained, approval pending |

After intervention: **434/436 asserted files match; two differ; none are missing.** All notebook structural checks still pass. Full post-intervention comparison: docs/d32_integrity_investigation/after/protected_file_comparison.csv and .json.

### Exact hashes

G2c:

```text
Expected/frozen/current restored:
945748423c7ca746cf06368f687a6cfcb2c4eec6206f44d2748d4f2378f8d715
Previous working source:
d33b50b68c9daa2c5e42725fbab105d2dea2793bbd25fbc2295510f1fb80ce85
```

Transport properties:

```text
Expected/frozen/current restored:
e322de9586a3f8ab9443e8fc348faf11657be11cd797e6047b5e034f9081807e
Previous working source:
c60740761f3ab3ed605d68de6c62ff338cd61057f05baebb78736fe926c752ba
```

Geometry plotting, still unresolved:

```text
Expected v1: 8174ecf0d45e55d6d33654e77262b179790ff5e03282036b60592e6d92fe3c1e
Current:     ef068737c1787b1acd7fd81b7d5dbf8151a6bb08a779ae3ccec2089a313a7547
```

Main figures, still unresolved:

```text
Expected v1: c53f463a1bdb8a43eacf2bd76ff7e393486822df00d6b29bd4cf45c1c1982697
Current:     ecab21fe2714e20850d3777846736b06029375338f55532503ed3241931f9a7a
```

## Exact G2c changes and line endings

The full source diff is docs/d32_integrity_investigation/before/openpnm_project__diagnostics__bpp_microgroove_g2c.py.diff. Frozen and pre-investigation working source copies are saved alongside it. This is the only G2c change hunk:

1. Added mapping, flat-contact fractions and expected full/partial pore sets derived from surface control areas.
2. Changed the original source-pore count test from bottom.sum()==240 to bottom.sum()==len(case['meta']['bottom_face']).
3. Replaced fixed contact counts (flat 96 full / 0 partial; grooved 48 full / 48 partial) with exact full/partial set comparisons against the surface mapping.

No thermal equation, conductance, material property, source value, boundary condition, native solver call or solution array was changed by that hunk. It generalized validation for the A840 source count of 630 and the different footprint contact masks. The exact-set comparison is more specific about node membership, but placing it inside a frozen legacy module still legitimately fails D32.

The frozen and previous working G2c files use LF, not CRLF. Normalizing line endings does **not** remove the mismatch. The working copy had 713 LF characters and no CRLF; the frozen source has 709 LF characters. Git's autocrlf warning describes a possible future checkout conversion, not the cause of this mismatch. Restoring the two predicates and removing the four added lines reproduced the expected SHA256 exactly. No encoding or line-ending baseline replacement was needed. The other three mismatches likewise persist after CRLF-to-LF normalization.

## Why restoration is possible without losing A840

The changes are necessary as A840 compatibility checks, not as changes to legacy G2c physics. They are now isolated in openpnm_project/diagnostics/bpp_microgroove_angle_840um_adapter.py.

The opt-in A840 and resistance-audit runners explicitly enter angle_study_transport_context. Within that serial, case-gated context:

- The existing A840 polygon geometry builder supplies only its connection geometry.
- Polygon overlap centroids are passed to the legacy access-direction calculation through temporary centroid bounds. The original physical polygons, overlap bounds, overlap areas and interface rows are restored after the call. Existing conductance and thermal closure equations are reused.
- The legacy thermal summarizer executes unchanged. Only its two reference-size validation predicates are replaced for the 840 um domain: exactly 630 original bottom sources and exact mapped full/partial contact sets.
- Every other conservation, source/BC conflict, contact, mouth and finite-temperature check is retained. A synthetic failed energy check is tested and remains FAIL.
- The resulting summary status is PASS only if all checks pass. No failed physics check is suppressed.
- The 320 um domain delegates to the original functions. All function bindings are restored on normal and exceptional exit. The adapter is for the explicitly serial diagnostic runners, not an always-active production plugin.

Both original G2c and transport-property files now match their frozen hashes exactly. Their legacy protections are not bypassed, and no historical expected value was changed. Existing G2d source-pore validation changes are outside this D32 manifest's source scope and were not altered in this investigation; their 320 um behavior is covered by the unmodified regression suite.

## Regression results

Command, using C:/Users/s.erdogan/AppData/Local/miniconda3/envs/pnm_env/python.exe:

```text
python -m unittest discover -s tests -p "test_bpp_microgroove_g2[cd].py" -v
```

**56 legacy tests ran: 54 passed, two failed.** G2c is 21/22; G2d is 33/34. Failures are exclusively G2c T21 and G2d D32, both now reporting the retained geometry-plotter hash mismatch. All production-reference, array, thermal/vapor field, conservation, source/BC, native-solver and repeatability regressions pass. Full log: docs/d32_integrity_investigation/legacy_g2c_g2d_test_log.txt. The independent comparison also reports main_figures.py rather than hiding it behind the first failing plotting file.

Additional verification:

- Five new adapter tests pass, including all four A840 cases replayed in memory against their saved temperature, vapor composition, RH, vapor conductances, reservoir fluxes and frozen thermal conductances under existing tolerances. No saved A840 case is overwritten. Exception cleanup, legacy-domain gating and retention of failed energy checks are tested. Log: angle_adapter_test_log.txt.
- Seven existing RH rendering tests pass. They verify exact below-unity color preservation, supersaturation gradient behavior, matching pore/colorbar mapping, nonmutation and solver-blocked figure generation. Log: retained_plotting_test_log.txt.
- All **843 saved case-output and configuration files** match their pre-test hashes, with no added files in those protected trees. This includes existing 320/840 results and poster figures. Evidence: saved_outputs_and_configs_before_tests.json and saved_outputs_and_configs_verification.json.

Runtime test exports are confined to the tests' existing temporary directories; new investigation artifacts are under docs/d32_integrity_investigation. No original numerical export, config or historical test log was overwritten. OpenPNM's NumPy reshape deprecation warnings are recorded but are not test failures.

## Remaining plotting changes: equivalence and limitations

Geometry plotting now validates physical pore diameters, scales 3D marker areas with diameter squared, changes display colors/captions and draws true-diameter projected circles instead of fixed-size scatter points. The diff contains no network builder or transport modification. It is an intentionally different rendering, not byte-identical old figures.

main_figures.py replaces a flat magenta RH>1 branch with the requested graded pink-to-magenta branch, fixes display normalization at 1.35, supports colorbar extension and updates rendering metadata. Exact sub-saturation color regression checks pass. These changes affect plotting and display metadata, not source RH, pore temperature, conductance or BC arrays. The unmodified numerical suites and saved-output hash verification support numerical equivalence; this is not a new claim of physical model validity.

These changes are not required to solve A840 physics, but reverting them would remove requested visualization features and can break newer plotting imports that use the gradient constants. Their isolation would be a separate plotting-design task, not a necessary part of restoring G2c. They have therefore been retained visibly, not silently approved.

## Recommended closure action: approval required

Recommended: explicitly approve a **versioned plotting integrity baseline**, for example g2d-integrity-v2-plotting-2026-11-16, after reviewing the two retained plotting diffs and rendering tests.

No such baseline has been installed. A future authorized change should:

1. Retain the current v1 manifest and its SHA256 unchanged as historical evidence.
2. Create a separately named v2 manifest with parent-baseline identity, approval record, exact reviewed source hashes, diff references and test-log references.
3. Preserve the entire 436-file assertion scope and existing notebook structural checks. Only the two explicitly approved plotting hashes may differ from v1; restored G2c and transport properties retain their v1 hashes.
4. Bind regression execution explicitly to the approved version; no automatic fallback, current-file hash acceptance, exclusions, blanket whitelist or hash regeneration.
5. Rerun G2c/G2d and D32 against that approved version, retaining the old failure logs and report.

The two current plotting hashes above are **review candidates, not approved replacements**. Explicit user approval is required before any expected hash or regression baseline is changed. Alternatively authorize isolation/reversion of those plotting changes and restore their v1 hashes; no such reversion was performed here.

## Files changed in this investigation

Restored: diagnostics/bpp_microgroove_g2c.py and geometry/bpp_microgroove_transport_properties.py, both byte-exact to the frozen manifest.

Modified: diagnostics/bpp_microgroove_angle_840um.py and diagnostics/bpp_microgroove_resistance_audit_840um.py, only to enter the explicit compatibility context.

Created: diagnostics/bpp_microgroove_angle_840um_adapter.py; tests/test_d32_angle_adapter.py; scripts/investigate_d32_integrity.py; this report; and the before/after comparisons, source snapshots/diffs, preservation manifests and three test logs in docs/d32_integrity_investigation.

The D32 test, G2c legacy tests, frozen hash manifests, original configs, notebooks and saved numerical results were not modified. **Final status: G2c-related root cause resolved; D32 awaits explicit approval of the two retained plotting-source changes (or an authorized isolation/reversion).** Work stops here.
