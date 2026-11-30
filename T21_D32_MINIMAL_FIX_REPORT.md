# T21 / D32 minimal v2 integrity check

Date: 2026-11-19. **Status: BLOCKED — two protected historical archives are missing.** The task cannot honestly be marked closed under the specified two-hash-only policy. No wider A840 baseline-closure work was initiated.

## Verified scope and approved diffs

Both plotting files exactly match the supplied reviewed SHA-256 values. Comparison with the historical Git blobs confirms rendering-only changes: physical pore-diameter markers/projected circles and associated captions; graded pink-to-magenta RH > 1, matching normalization/colorbars and display metadata. No transport equation, source, BC or solver change was made in this task.

| File under `openpnm_project/plotting/` | Historic v1 SHA-256 | Verified reviewed/current SHA-256 |
|---|---|---|
| `bpp_microgroove_geometry.py` | `8174ecf0d45e55d6d33654e77262b179790ff5e03282036b60592e6d92fe3c1e` | `ef068737c1787b1acd7fd81b7d5dbf8151a6bb08a779ae3ccec2089a313a7547` |
| `main_figures.py` | `c53f463a1bdb8a43eacf2bd76ff7e393486822df00d6b29bd4cf45c1c1982697` | `ecab21fe2714e20850d3777846736b06029375338f55532503ed3241931f9a7a` |

The original test methods load `pre_implementation_SHA256.json` and `original_notebook_snapshot.json` through their diagnostic module's `OUTPUT`. T21 has 373 entries and its original 371 hash assertions; D32 has 437 entries and its original **436 hash assertions**. Existing notebook structural checks replace the raw notebook hash. T21 additionally retains its pre-existing historical G2a-test exception. No new exceptions were introduced.

## Complete comparison: additional blocker

Every entry was compared independently, including missing-file detection. The current state differs from the November 16 root-cause report: two ZIP archives are now absent in addition to the two approved plotting mismatches.

| Check | v1 matches | v1 hash mismatches | Missing | v2 candidate matches | v2 hash mismatches | Missing |
|---|---:|---:|---:|---:|---:|---:|
| T21 | 367 / 371 | 2 | 2 | 369 / 371 | 0 | 2 |
| D32 | 432 / 436 | 2 | 2 | 434 / 436 | 0 | 2 |

All four notebook structural checks pass independently for each versioned test scope. Complete comparisons: [T21](docs/t21_d32_minimal_fix_evidence/T21_all_files.csv), [D32](docs/t21_d32_minimal_fix_evidence/D32_all_files.csv).

Missing files, relative to `outputs/structured_main/manual_reference_case/micro_groove/`:

| Archive | Required unchanged v1/v2 SHA-256 |
|---|---|
| `g2a_transport_setup.zip` | `f385da98d410c7b11093eef615c86465d33db2e90077bbdeef06c9d3f5beb8a7` |
| `g2b_vapor_transport.zip` | `fed51206e058f3d05d8cced4dbf7e39fe3609b56b67c4dc893309da3424f0211` |

Both ordinary filesystem inspection and an independent Python `read_bytes()` check confirm absence, rather than an access-denied error. Neither archive was rebuilt, restored, excluded or assigned a replacement hash.

## Small explicit v2 mechanism

Created only documentation/evidence files under `docs/t21_d32_minimal_fix_evidence/`, plus this report:

- `T21_v2_candidate/pre_implementation_SHA256.json` and `D32_v2_candidate/pre_implementation_SHA256.json`: full copies derived from the respective v1 manifests; **only the two approved plotting hash values differ**. No current-file bulk hash generation is used for expected values.
- Each candidate directory has an exact byte copy of its historical notebook snapshot.
- `verify_v2.py`: small standalone, explicitly selected v2 integrity runner. It pins the original manifest and test-source SHA-256 values, verifies the exact two-entry manifest delta and unchanged snapshot bytes, and calls the original protected test methods without editing them. Only the manifest/snapshot directory is temporarily redirected; `ROOT` remains the actual repository. No numerical fixture or solver executes in this runner. Module bindings are restored after each assertion.
- All-file comparison CSVs, regression logs, validation summary and before/after preservation evidence.

These are **blocked candidates**, not an installed default policy or a claim of successful closure. Selection requires `--policy v2`; there is no implicit fallback or missing-file exemption.

Unchanged v1 manifest digests:

```text
T21: 53660cc6c397c46c4427bbdd8847788ba4a909c9dbae6238a7efaa7425071ca7
D32: f2b0a8138d5dc4b931d24a2d5b16b9a9e8fdd5bf08b8e80def7c7ebcfbcd9117
```

## Actual validation results and commands

Interpreter: `D:/OpenPNM/.venv/Scripts/python.exe`, Python 3.12 / OpenPNM 3.6.1, invoked with `-B` to prevent bytecode writes. The requested existing suites ran through `unittest.TextTestRunner(verbosity=2)` and `unittest.defaultTestLoader.discover(...)` in one Python process, with logs directed to the new evidence folder. Exact discovery calls:

```python
loader.discover(str(ROOT / "tests"), pattern="test_bpp_microgroove_g2[cd].py")
loader.discover(str(ROOT / "tests"), pattern="test_d32_angle_adapter.py")
loader.discover(str(ROOT / "tests"), pattern="test_rh_supersaturation_colormap.py")
```

| Validation | Run | PASS | FAIL | ERROR | Result |
|---|---:|---:|---:|---:|---|
| Original full G2c/G2d suite, historical v1 | 56 | 54 | 2 | 0 | Only T21 and D32 fail at the first approved plotting mismatch |
| A840 adapter regression | 5 | 5 | 0 | 0 | PASS; existing saved references replayed by the tests, no clean-build/regeneration |
| Existing retained RH plotting regression | 7 | 7 | 0 | 0 | PASS; includes solver-blocked temporary rendering |
| Explicit v2 unchanged integrity assertions | 2 | 0 | 0 | 2 | Both error at missing `g2a_transport_setup.zip`; independent full comparison also detects missing G2b ZIP |

The 54 non-integrity G2c/G2d tests pass. The original v1 tests are deliberately not relabeled as passing against changed plotting sources. Existing tests retain their own temporary fixture exports; no new case study or persistent figure generation was performed.

Reproducible explicit v2 command, executed and returning nonzero as required:

```powershell
& 'D:\OpenPNM\.venv\Scripts\python.exe' -B docs/t21_d32_minimal_fix_evidence/verify_v2.py --policy v2
```

Logs: [legacy G2c/G2d](docs/t21_d32_minimal_fix_evidence/legacy_g2c_g2d.log), [adapter](docs/t21_d32_minimal_fix_evidence/a840_adapter.log), [plotting](docs/t21_d32_minimal_fix_evidence/retained_plotting.log), [standalone v2](docs/t21_d32_minimal_fix_evidence/v2_runner.log). [Machine-readable summary](docs/t21_d32_minimal_fix_evidence/validation_summary.json).

## Preservation and stop decision

Before/after hashes cover **1,538 existing files**, including protected sources, tests, scripts, configurations, notebooks and saved manual-reference-case outputs. **Zero files changed; zero files added in those checked trees.** The missing ZIPs were already absent before testing. Historical v1 manifests, snapshots, assertions, saved 320/840 numerical results, configurations and original logs remain unchanged. [Preservation evidence](docs/t21_d32_minimal_fix_evidence/preservation_after.json).

V1 fails because its historic rendering expectations differ from the approved current rendering; v2 resolves exactly those differences. V2 still fails because unchanged historical archive checks cannot read two missing files. Accepting or excluding their absence would weaken the policy and exceed authorization.

**Least intrusive next action:** obtain the two original ZIP archives from a trusted backup and verify the exact hashes above, under separate authorization to restore those missing saved artifacts. Then rerun the explicit v2 command. Do not regenerate archives, remove their checks or start the A840 baseline-closure project. Work stops with the blocker explicitly reported.
