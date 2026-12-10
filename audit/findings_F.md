# Auditor F — how good is the test suite, really?

Independent, adversarial audit of ParametrizANI2 at commit
`a9b9f7b1741995791d4a9ee6b644345243c2a4e5`. I did not write this code. Every
number below was measured on this machine; where something could not be
measured I say so.

**Interpreter (the only one used):**
`/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python`
(Python 3.12.13, NumPy 2.4.6, SciPy 1.17.1, RDKit 2025.09.5, ParmEd 4.3.1,
ASE 3.28.0, torch 2.8.0 CPU, TorchANI 2.8.0, OpenMM 8.5.1, AmberTools 24.8,
pytest 9.2.0 + xdist). Nothing was installed into any env.

**Every run:** `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1`,
CPU only, `-n 2`.

**The repository was never mutated.** Two scratch copies, both outside the repo:

```bash
# (a) clean checkout: exactly what a user gets from git
git -C /Users/pabloarantes/Downloads/ParametrizANI2 archive --format=tar audit \
  | (mkdir -p /tmp/pani2_mut/base && tar -x -C /tmp/pani2_mut/base)

# (b) the working tree, including the gitignored-but-present extras
rsync -a --exclude '.git/' --exclude '.claude/' --exclude '.pytest_cache/' \
      --exclude '__pycache__/' \
      /Users/pabloarantes/Downloads/ParametrizANI2/ /tmp/pani2_mut/wt/

# (c) the mutant workspace: a copy of (b).  One file is mutated, the full suite
#     runs with cwd = (c), then that file is restored from (b).
rsync -a --delete /tmp/pani2_mut/wt/ /tmp/pani2_mut/m/
```

Scripts: `audit/F_mutate.py` (M01-M12), `audit/F_mutate_extra.py`
(R01, G01-G03, M13), `audit/F_vacuous.py`, `audit/F_untested.py`,
`audit/F_selfref.py`, `audit/F_tables.py`.
Raw numbers: `audit/data/F_baseline.json`, `F_mutations.json`,
`F_mutations_extra.json`, `F_vacuous.json`, `F_vacuous_counts.json`,
`F_untested_names.json`, `F_tautologies.json`.
Per-mutant pytest logs (gzipped, kept): `audit/data/F_logs/`.

**The `/tmp/pani2_mut/` scratch was deleted after the run** (the machine was
at 100% disk). To rerun, recreate it with commands (b) and (c) above — the
harness refuses to start without `/tmp/pani2_mut/wt` — then
`python audit/F_mutate.py` and `python audit/F_mutate_extra.py`.

**Contamination control.** After all 17 mutants, the unmutated mutant
workspace was re-run: **926 passed, 2 skipped** — identical to the baseline,
so no mutant leaked into another (`audit/data/F_logs/F1_control.log.gz`). Each
of the three survivors' mutations was then re-applied in a throwaway copy and
confirmed to be behaviourally live (see §3.1), so no survivor is an artefact
of a mutation that failed to apply.

---

## 1. Claims table

Claim ids follow `audit/claims_inventory.md`. S = `reports/SUMMARY.md`,
C = `reports/CHANGES_PRE_AUDIT.md`, ENV = `ENV.md`,
F9c = `reports/changes/item9c_acetanilide_24deg.md`.

| claim (quoted) | reported | mine | verdict |
|---|---|---|---|
| 12.1 "Suite: **874 passed, 2 skipped, 0 failed**" (S:5, C:10) | 874 / 2 / 0 | working tree **926 passed, 2 skipped, 0 failed** (61 s); clean `git archive` **908 passed, 20 skipped, 0 failed** (90 s) | **CONFIRMED BUT MISLEADING** — "0 failed" holds in both; the pass count is stale by 52 and "2 skipped" is only reachable in a tree that contains a directory the repo does not ship |
| 12.1 (latest sub-report) "Suite: **906 passed, 2 skipped, 0 failed**" (F9c:461) | 906 / 2 / 0 | **926 / 2 / 0** | **CONFIRMED BUT MISLEADING** — nearest of the three figures, still 20 short; the headline in S was never updated to it |
| 12.1b "shared `parametrizani_package` 571 passed, 20 skipped … dedicated `parametrizani2` **571 passed, 20 skipped**" (ENV:25-26) | 571 / 20 | **926 / 2** (working tree) | **NOT REPRODUCED** — ENV.md is two revisions stale (last touched `d49676c`, before the pre-audit work) |
| "The 20 skips are the backend-dependent tests skipping cleanly, as required." (ENV:32) | as stated | the clean-checkout skips are **not** backend-dependent: 18 of 20 are missing *data* (`reference/ParametrizANI_v1/`, gitignored), 1 is an inverted guard, 1 is a genuine molecular property | **NOT REPRODUCED** — and C:79 already records this exact sentence as "FALSE, and it was the coordinator's error"; ENV.md was never corrected |
| 12.2 "Twenty invariant tests were silently skipping on every clean checkout — including all 14 that assert the §6.1 zeroing invariant … Fixed and committed as fixtures." / "48 passed / 0 skipped in those modules" (S§6.3, C§3 bug 4) | fixed, 48 / 0 | on a **clean `git archive` checkout**: `test_validation_zeroing.py` + `test_validation_audit.py` + `test_validation_instance_keying.py` = **49 passed, 0 skipped** in 18.65 s; `test_validation_zeroing.py` collects exactly **14**; mutant M06 (central-bond off-by-one) kills **4 of those 14** | **CONFIRMED** — the fixtures are committed, the modules run on a bare clone, and the DESIGN 6.1 guard is demonstrably live, not vacuous |
| 12.3 "No test was weakened, skipped or deleted at any point." (C:12-13) | as stated | the coordinator verified the git record (5 removals, all renames/re-specifications with net added lines). From the *contents*: the instance-keying magnitude pin (24.20 / 134.83 kcal/mol) was replaced by a **3x ratio bound against a measured 5.2x**, i.e. a looser pin; and as shipped, 18 tests still skip on a clean checkout, 1 test can never run in the documented env, and 20 are `slow`-marked | **CONFIRMED BUT MISLEADING** — true of the git record, not of the suite's strength. The re-specification was *necessary* (the old magnitude was a reference artefact) and is documented honestly in its own docstring, but the sentence invites the reader to conclude the guards only got stronger |
| 12.3 (narrow) "does the current guard still catch the original bug?" (coordinator) | — | **yes.** Reverting the fix (R01: drop check (c), the geometry re-measurement) fails **4 tests**, all in `test_validation_invariance.py`, including `test_a_non_driven_instance_permutation_is_caught_when_geometry_is_stored` | **CONFIRMED** |
| "The thresholds are calibrated on three molecules; **11 tests pin them**, including a regression guard against `cond_warn` drifting back up." (S:63-64) | 11 tests | `test_cancellation_check.py` now collects **15**; the named regression guard exists and is real: `test_cond_warn_is_tight_enough_for_the_failure_it_exists_for` asserts `FitSettings().cond_warn <= 1.0e3` **and** `< 5.29e4` | **CONFIRMED** (count stale by the same mechanism as 12.1) |
| 12.4 bug 7 "Periodic de-dup bucket key was not periodic (`+180-1e-7` vs `-180`) … fixed" (C§3) | fixed | fixed and tested on the **fitting** side (`fitting._duplicate_groups`, 4 tests incl. `test_the_duplicate_key_is_periodic_at_the_seam`). On the **store** side it is untested (M12 survived) and still wrong at the rounding boundary: `PointStore._target_key((180.0,)) == (-180.0,)` but `_target_key((179.9999999,)) == (180.0,)` | **CONFIRMED BUT MISLEADING** — one of the two de-dup paths |
| 12.4 bug 8 "Exported `PHASE` could render `360.0000` … fixed" (C§3) | fixed | fixed; M07 (`>=` -> `>` in `phase_in_range`) is caught — but by exactly **1 test of 928**, `test_relabelling_the_atoms_leaves_the_exported_frcmod_identical`. No test asserts `phase_in_range`'s range contract directly | **CONFIRMED** (thin) |
| §1a "Jensen-Shannon divergence from ANI-2x: **0.1718 bits (GAFF2) -> 0.0226** (reference `shared`)" (S§1a) | 0.1718 / 0.0226 | neither number appears in any test or benchmark; the `jsd_bits` *function* is unit-tested, the result is not pinned | **NOT CHECKABLE HERE** as a guarded claim — S already flags §1a as not hand-back reviewed |
| ridge table "butane **0.0170** … ccssco **1.6886**" (S§0) | 0.0170 / 1.6886 | neither string occurs anywhere in `tests/` or `benchmarks/` (butanol's 0.2677 does) | **NOT CHECKABLE HERE** as a guarded claim |
| 15.11 (coordinator) "the suite's own instrument is untested" | gtfit.py has no test of its own | **true statically** (9 test modules import it, 0 tests name its functions, `benchmarks/` has no test directory) — but **all 3 glue mutants were caught**, by 6 / 14 / 19 tests | **CONFIRMED BUT MISLEADING** — unverified, yet not unnoticed: the floor and invariant assertions that run *through* gtfit are tight enough to fail when the stick is bent. The failures are reported against the package, so a real glue bug would be mis-attributed |
| 15.12 (coordinator) "73 `pytest.skip(` call sites and 26 `skipif` markers … while the suite reports only 2 skips" | — | 73 `pytest.skip(` sites and 28 `skipif` markers confirmed. On a clean checkout **20** fire, not 2; every reason is accounted for in §4.1. None of them hides a missing *committed* fixture | **CONFIRMED**, and the F2 question it poses is answered: no remaining skip is of the bug-4 kind |

---

## 2. F0 — baseline

```bash
cd /tmp/pani2_mut/base   # or /tmp/pani2_mut/wt
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1 \
/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python \
  -m pytest -q -p no:cacheprovider -n 2 -rs
```

| tree | result | wall |
|---|---|---|
| clean `git archive audit` | **908 passed, 20 skipped, 0 failed**, 50 warnings | 88.7 s (90 s incl. startup) |
| working-tree copy | **926 passed, 2 skipped, 0 failed**, 50 warnings | 61.0 s |
| claim S / C | 874 passed, 2 skipped, 0 failed | — |
| claim F9c (latest) | 906 passed, 2 skipped, 0 failed | — |
| claim ENV.md | 571 passed, 20 skipped | — |

**Reconciliation.** 928 tests are collected in both trees. The two trees differ
by exactly **18 tests** that need `reference/ParametrizANI_v1/`, which
`.gitignore` excludes and the repository does not ship: 11 in
`test_v1_regression.py`, 1 in `test_numerics.py`, 6 in
`test_validation_v1_regression.py`. 908 + 18 = 926. The working tree is clean
against `HEAD` (`git diff --stat HEAD` empty), so the gap is entirely
un-shipped data, not uncommitted code.

The `874` figure is stale: `tests/test_acetanilide_24deg.py`,
`test_unseen_grids.py` and `test_cancellation_check.py` all grew after
`SUMMARY.md`'s headline was written, and `SUMMARY.md`'s last touching commit
(`4028a07`) did not update it. The **"0 failed"** part of the claim is
CONFIRMED in both trees.

---

## 3. F1 — the mutation tables

One deliberate bug per function, full suite each time (no `-x`), one mutant at
a time. Every mutation is an exact single-occurrence string replacement, asserted
to apply exactly once; the pattern and its replacement are recorded verbatim in
`audit/data/F_mutations*.json`.

### Package mutants

| id | function | bug | caught | n failed | which tests caught it | wall s |
|---|---|---|---|---|---|---|
| M01 | `basis.py` : `BasisColumn.evaluate` | sign flip on the sine column | **yes** | 15 | `test_fitting.py` (8), `test_driver.py` (2), `test_validation_heldout.py` (2) | 60.2 |
| M02 | `types.py` : `wrap_deg` | boundary off-by-one | **yes** | 5 | `test_ground_truth.py` (3), `test_sampling.py` (1), `test_validation_invariance.py` (1) | 67.9 |
| M03 | `fitting.py` : `solve_lls` | wrong power on the weights (w instead of sqrt(w)) -- exactly | **yes** | 3 | `test_numerics.py` (3) | 63.7 |
| M04 | `fitting.py` : `amber_terms_from_coefficients` | swapped argument pair in atan2 | **yes** | 31 | `test_validation_invariance.py` (6), `test_fitting.py` (5), `test_ground_truth.py` (3) | 70.1 |
| M05 | `fitting.py` : `_fold_indices` | CV fold assignment leaks | **yes** | 15 | `test_fitting.py` (3), `test_md_populations.py` (3), `test_validation_heldout.py` (3) | 80.8 |
| M06 | `topology.py` : `_quartet_key_central_bond` | off-by-one on the central bond (parts 0,1 instead of 1,2) | **yes** | 10 | `test_validation_zeroing.py` (4), `test_topology.py` (3), `test_validation_invariance.py` (2) | 90.0 |
| M07 | `topology.py` : `phase_in_range` | < for <= | **yes** | 1 | `test_validation_invariance.py` (1) | 91.8 |
| M08 | `sampling.py` : `grid_axis` | off-by-one on the node index | **yes** | 12 | `test_sampling.py` (4), `test_ground_truth.py` (3), `test_driver.py` (2) | 114.5 |
| M09 | `driver.py` : `HeldOutMonitor.update` | comparison flip in the shipped stopping rule | **yes** | 2 | `test_driver_heldout.py` (2) | 123.8 |
| M10 | `mm.py` : `RestrainedMMEngine.set_targets` | degrees/radians confusion | **yes** | 7 | `test_chemistry_layer.py` (7) | 127.0 |
| M11 | `conformers.py` : `angle_errors` | drops the periodic wrap | **NO (survivor)** | 0 | - | 124.4 |
| M12 | `store.py` : `PointStore._target_key` | drops the periodic wrap from the de-dup bucket key | **NO (survivor)** | 0 | - | 113.6 |
| M13 | `reference.py` : `ReferenceSettings.energy_scale` | wrong unit conversion factor | **NO (survivor)** | 0 | - | 90.8 |

### Reverted fix

| id | function | bug | caught | n failed | which tests caught it | wall s |
|---|---|---|---|---|---|---|
| R01 | `fitting.py` : `_verify_instance_keying (check c)` | REVERTS the pre-audit fix for bug 3 | **yes** | 4 | `test_validation_invariance.py` (4) | 107.5 |

### Glue mutants (benchmarks/validation/gtfit.py)

| id | function | bug | caught | n failed | which tests caught it | wall s |
|---|---|---|---|---|---|---|
| G01 | `gtfit.py` : `angle_blocks (shared branch)` | GLUE | **yes** | 6 | `test_validation_audit.py` (3), `test_validation_invariance.py` (2), `test_validation_instance_keying.py` (1) | 108.7 |
| G02 | `gtfit.py` : `instances_on_zeroed_type_bonds` | GLUE | **yes** | 14 | `test_md_populations.py` (5), `test_validation_audit.py` (4), `test_validation_heldout.py` (3) | 74.6 |
| G03 | `gtfit.py` : `measure_instance_angles` | GLUE | **yes** | 19 | `test_md_populations.py` (8), `test_validation_heldout.py` (6), `test_cancellation_check.py` (4) | 58.7 |

catch rate, package mutants: 10/13 = 77%
catch rate, glue mutants:    3/3 = 100%
catch rate, reverted fix:    1/1 = 100%
catch rate, all:             14/17 = 82%

### Test files that no mutant could make fail

| test module | tests collected | failed under any of 17 mutants |
|---|---|---|
| `test_acetanilide_24deg.py` | 33 | 0 |
| `test_cli.py` | 80 | 0 |
| `test_cli_stages.py` | 17 | 0 |
| `test_conformer_bench.py` | 16 | 0 |
| `test_ground_truth_quality.py` | 46 | 0 |
| `test_notebook.py` | 30 | 0 |
| `test_plots.py` | 55 | 0 |
| `test_store.py` | 16 | 0 |
| `test_unseen_grids.py` | 33 | 0 |
| `test_validation_relaxed_scans.py` | 42 | 0 |
| `test_validation_v1_regression.py` | 12 | 0 |

### Test files that caught at least one mutant

- `tests/test_validation_invariance.py`: caught 6 of 17
- `tests/test_validation_heldout.py`: caught 5 of 17
- `tests/test_item8_defaults.py`: caught 5 of 17
- `tests/test_md_populations.py`: caught 5 of 17
- `tests/test_validation_audit.py`: caught 4 of 17
- `tests/test_fitting.py`: caught 3 of 17
- `tests/test_driver.py`: caught 3 of 17
- `tests/test_ground_truth.py`: caught 3 of 17
- `tests/test_cancellation_check.py`: caught 3 of 17
- `tests/test_validation_linearity.py`: caught 3 of 17
- `tests/test_driver_heldout.py`: caught 3 of 17
- `tests/test_sampling.py`: caught 2 of 17
- `tests/test_reference_surfaces.py`: caught 2 of 17
- `tests/test_validation_instance_keying.py`: caught 2 of 17
- `tests/test_basis.py`: caught 1 of 17
- `tests/test_numerics.py`: caught 1 of 17
- `tests/test_v1_regression.py`: caught 1 of 17
- `tests/test_validation_zeroing.py`: caught 1 of 17
- `tests/test_topology.py`: caught 1 of 17
- `tests/test_chemistry_layer.py`: caught 1 of 17

### 3.1 Survivors — what a user would get wrong

All three survivors were re-applied in a throwaway copy and confirmed live:

```
M11 max_angle_error((179.95,), (-180.0,)) = 359.95      (shipped: 0.05)
M12 PointStore._target_key((180.0,))      = (180.0,)    (shipped: (-180.0,))
M13 ReferenceSettings(...).energy_scale() = 627.5094740631  (shipped: 23.0605478)
```

**M11 — `conformers.angle_errors` (drops the periodic wrap). Severity: should fix.**
`angle_errors` -> `max_angle_error` is the acceptance gate of all three engines:
`conformers.verify_generated`, `mm.py` (`DEFAULT_ANGLE_TOL_DEG = 10.0`) and
`reference.py` (`DEFAULT_ANGLE_TOL_DEG = 1.0`). Without the wrap, a geometry
whose achieved dihedral is `179.95` against a target of `-180.0` reads as a
**359.95 deg** error instead of 0.05, so *every node on the ±180 seam that the
optimizer happens to land on the far side of is rejected as a failed point*.
The error is always over-estimated, never under-estimated, so the failure mode
is silent node loss at the seam — exactly where the project's periodicity and
mirror-symmetry guards look.
The reason it survives is structural: `angle_errors` appears **nowhere** in
`tests/`, while a byte-identical duplicate in
`benchmarks/conformer_bench/geometry.py` **is** pinned, by
`tests/test_conformer_bench.py:72`:
`assert max_angle_error((179.0,), (-179.0,)) == pytest.approx(2.0)`.
The package's own function is tested only for NaN propagation
(`tests/test_chemistry_layer.py:610`). This is the same "two code paths did the
same job and only one was checked" shape as pre-audit bug 1, inverted.
*Claims affected:* "the 24 deg grid is complete and has no failed node",
"every node usable" (ccssco rebuild), the new `E(-phi) = E(phi)` and
seam-periodicity guards (S§6), and every `max_err` number in
`reports/conformer_benchmark.md`.
*Repro:* `python audit/F_mutate.py M11`

**M12 — `store.PointStore._target_key` (drops the periodic wrap). Severity: should fix.**
Reintroduces pre-audit **bug 7** on the store side. `find()` / `has_target()`
take an O(1) path through `_by_target`, whose keys are built from the *raw*
`point.target` on insert; without the wrap, a node stored as `+180` is not
found when queried as `-180`, so a resumed run recomputes it and the store ends
with two rows for one physical node — which then enters the fit twice and
double-weights it. `test_store.py`'s own 16 tests do not notice, nor does any
other test: **M12 survived all 928.**
Separately, and **in the shipped code**, this function still has the bug-7 edge
it was fixed for, because it wraps *then* rounds:

```
_target_key((180.0,))       -> (-180.0,)
_target_key((179.9999999,)) -> ( 180.0,)      # 1e-7 apart on the circle, two buckets
```

`topology.phase_in_range`'s docstring states the correct order ("Rounding first
and wrapping after keeps the written number inside the range"); `_target_key`
does the opposite. Reachable only with `mode="continuous-random"` (the default
`sobol` and `grid-random` snap to exact grid nodes), so **minor** on its own —
but it shows the "fixed" claim for bug 7 covers only the fitting-side de-dup,
which is the half that has tests.
*Repro:* `python audit/F_mutate.py M12`, and the probe in §3.1 above.

**M13 — `reference.ReferenceSettings.energy_scale` (eV and Hartree swapped). Severity: blocks publication (of the suite's adequacy, not of a result).**
A **27.2x** error on every reference energy the package computes
(`EV_TO_KCAL = 23.0605` vs `HARTREE_TO_KCAL = 627.5095`), applied at both call
sites (`reference.py:716` and `:781`), and **no test of 928 fails.**
`energy_scale` is named in no test and no benchmark. Only **5 of 928** tests are
marked `needs_ml`, and the one that exercises a real ANI-2x optimization asserts
`math.isfinite(res.e_ref)` and nothing about its magnitude
(`test_chemistry_layer.py:809-816`); `test_ground_truth.py`'s end-to-end node
test asserts `p.e_ref is not None`. `fmax` is left in the calculator's native
units, so the convergence guard is unaffected and cannot catch it either.
This is the one unit-conversion function in the package and it is the exact
failure class `reference.py`'s own module docstring warns about ("it treats an
ASE energy as Hartree", line 518; "energy was **62 kcal/mol too high**", line 35).
*Claims affected:* every number in `reports/` is measured against `e_ref`. The
committed grids would not change (they carry stored energies), so this would
corrupt *new* runs on *new* molecules — the project's stated next step
("Known limitations 1: five molecules").
*Repro:* `python audit/F_mutate_extra.py M13`

### 3.2 Notes on the mutants that were caught

- **M03** (`sw = np.sqrt(w)` -> `sw = w`, v1's documented error) is caught by
  exactly **3 tests, all in `test_numerics.py`**, one of which
  (`test_weighted_lls_uses_sqrt_w`) is an excellent direct test. Nothing
  downstream notices, because every shipped configuration uses uniform weights:
  `weight_mode="boltzmann"` appears in only 2 tests and
  `fitting.compute_weights` is named in none.
- **M07** (`phase_in_range`) is caught by **1 test of 928**, and that test is
  about atom relabelling, not about the `[0, 360)` contract.
- **M09** (the shipped held-out stopping rule's comparison flipped) is caught by
  **2 tests**, both in `test_driver_heldout.py`. The direction of the rule that
  S claims "fires 8/8 at d=3" rests on those two.
- **M05** (CV folds leaked: training set includes the test fold, so `cv_rmse`
  becomes a training RMSE) is caught by 15 tests across 7 modules — the model
  selection and stopping machinery is genuinely well pinned.
- **M06** kills 4 of the 14 DESIGN 6.1 zeroing tests: that guard is real.
- **G01-G03** (the glue) were all caught. G01 is instructive: the two
  `test_a_non_driven_permutation_is_costly_and_invisible` cases fail because
  their `assert rmse_good < floor` no longer holds — i.e. the floor assertions
  act as an *indirect* check on the measuring stick. The failure message blames
  the package, so a real glue bug would be mis-diagnosed, but it would not pass
  unnoticed.

### 3.3 Which test modules can fail at all

| | |
|---|---|
| tests collected | 928 |
| mutants run | 17 (13 package, 3 glue, 1 reverted fix) |
| tests in modules that **no** mutant could make fail | **380 (41%)** |
| of those, in modules targeting code I did not mutate (`cli`, `plots`, `notebook`, `conformer_bench`) | 198 |
| remainder: modules nominally about mutated code that never failed | **182** — `test_acetanilide_24deg` (33), `test_ground_truth_quality` (46), `test_store` (16), `test_unseen_grids` (33), `test_validation_relaxed_scans` (42), `test_validation_v1_regression` (12) |

`test_validation_invariance.py` is by far the most load-bearing module: it
caught 6 of 17 mutants on its own (M02, M04, M06, M07, R01, G01).

---

## 4. F2 — are the guards real?

### 4.1 Skips on a clean `git archive` checkout: 20, each accounted for

| module | skips | reason | verdict |
|---|---|---|---|
| `test_v1_regression.py` | 11 | "ParametrizANI v1 examples not found (set `PANI2_V1_DIR`)" | **missing data, not a backend.** `reference/ParametrizANI_v1/` is gitignored and not shipped |
| `test_validation_v1_regression.py` | 6 | "data set 'qm+mm' / 'ani' not available in this checkout" (4 + 2) | same cause |
| `test_numerics.py` | 1 | same v1 fixture | same cause |
| `test_cli.py:333` | 1 | "the chemistry stages **are** available in this checkout" | **inverted guard**: `test_build_computer_factory_refuses_without_the_stages` can only run where RDKit/OpenMM/AmberTools are *absent*, i.e. never in the environment `ENV.md` prescribes |
| `test_ground_truth_quality.py:244` | 1 | "butane has no non-driven rotamer to freeze" | legitimate molecular property |

**The bug-4 pathology is genuinely fixed.** No skip on a clean checkout is
caused by a missing *committed* fixture: `benchmarks/ground_truth/work/*/`
(`topology.json`, prmtop, mol2, frcmod) and `butanol_geoms.npz` /
`ccssco_geoms.npz` are all in the tree (`git ls-tree`), `cached_only()` resolves
them, and the three invariant modules give **49 passed / 0 skipped**.

**But the same structural defect persists for the v1 comparison.** 18 tests —
the whole "we reproduce v1 and fix its bugs" leg — cannot be run from the
repository, for exactly the reason bug 4 had: the fixture is gitignored. The
"2 skipped" headline is only reachable in a tree that contains an un-shipped
directory.

### 4.2 Tests that cannot fail when the code changes

`audit/F_vacuous.py` walks every collected test's AST (and, transitively, the
same-file helpers and the module/conftest fixtures it requests) and asks whether
it references *any* name bound to `parametrizani2` or `benchmarks`.

**93 of 928 collected tests (10.0%) reference neither**, so no change to the
code under test can make them fail. They assert that a committed file still says
what it said.

| module | data-pin tests / module total |
|---|---|
| `test_notebook.py` | **30 / 30** |
| `test_acetanilide_24deg.py` | **26 / 33** |
| `test_validation_relaxed_scans.py` | **16 / 42** |
| `test_item8_defaults.py` | 6 / 11 |
| `test_validation_linearity.py` | 6 / 24 |
| `test_unseen_grids.py` | 4 / 33 |
| `test_validation_heldout.py` | 3 / 11 |
| `test_cli_stages.py` | 1 / 17 |
| `test_ground_truth_quality.py` | 1 / 46 |

30 of the 93 are `test_notebook.py`, which is an honest, self-documented static
lint of a JSON notebook ("These tests never execute the notebook"). I do not
count those as vacuous — but they do inflate the headline suite size by 3%.

**The remaining 63 are the regression pins for the project's own headline
claims**, and they read a recorded JSON in `reports/data/`:
`item9c_md_acetanilide24.json`, `item9c_md_acetanilide24s8.json`,
`item9c_md_acetanilide30_replicas.json`, `mirror_repair.json`,
`unseen_grid_checks.json`, `joint_vs_separate_fair_*.json`,
`item8_defaults*.json`, `heldout_*.json`. Examples:

- "over 48 replicas the ridged leg reaches **292.2 +- 13.1 K, 0/48 outside the
  band**" -> `test_the_24_deg_ridged_export_holds_the_thermostat_over_48_replicas`
  reads `item9c_md_acetanilide24.json`.
- "in `shared` mode joint fitting dominates by **+0.676 to +4.499**" ->
  `test_in_shared_mode_joint_fitting_dominates` reads
  `joint_vs_separate_fair_<name>.json`.
- "acetanilide at 30 deg is the only real case (**2.4543**)" ->
  `test_the_alias_puts_unconstrained_amplitude_in_the_exported_model` reads
  `unseen_grid_checks.json`.

This is corroborated empirically, not just statically:
**`test_acetanilide_24deg.py` (33 tests) failed under 0 of 17 mutants**, as did
`test_unseen_grids.py` (33) and `test_validation_relaxed_scans.py` (42).

These tests are not worthless — they catch a hand-edited report. But they cannot
detect a bug in the code that produced the number, and `SUMMARY.md` presents
them inside a "874 passed" total that a reader will read as code coverage.

### 4.3 The other vacuity patterns, checked

| pattern | found | assessment |
|---|---|---|
| `if <fixture> is None: return` (assertions behind an early return) | **0** | `audit/F_vacuous.py` finds no `if ...: return` guard in any test. The project uses `pytest.skip` instead, which is visible in the summary. Clean. |
| `pytest.skip` hiding a missing fixture | 73 call sites; **20 fire on a clean checkout**, all explained in §4.1 | none hides a committed fixture (the bug-4 class is closed) |
| tests with no assertion at all | **2** (`test_cli.py::test_one_ring_torsion_is_allowed`, `test_item8_defaults.py::test_grid_random_is_still_available_and_documented`) | both are deliberate "must not raise" tests; weak but not vacuous |
| assertions only inside a loop whose collection is never checked non-empty | **29** | mostly false positives (e.g. `test_surface_is_periodic_at_the_seam` loops a literal 3-tuple). **One real case:** `test_ground_truth.py::test_every_committed_grid_step_is_alias_free_for_the_default_basis` loops `available(GT_DIR)` with no non-empty assertion; its `@needs_grids` guard only checks that `butanol_grid.npz` exists, which does not imply `available()` finds anything. See also §4.4. |
| tolerance so loose it cannot fail | none unfailable; two loose | `test_cancellation_check.py::test_the_ridged_butanol_export_is_actually_integrable` accepts `max_temperature_K < 1000.0` at a 300 K target (the unregularised export reaches 3.9e12 K, so it still discriminates); `test_md_populations.py::test_reference_fit_export_is_not_integrable_and_says_so` accepts `< 20 * 300.0`. Both are one-sided sanity bars, not the precision claims |
| assertion whose subject the test computed from the code under test | **84 flagged** (`audit/F_selfref.py`, deliberately over-inclusive) | hand inspection found these to be legitimate cross-checks of two independent computations (e.g. `plain.rank == ridged.rank`, `mm.zeroing.n_zeroed_terms == mm.zeroing.n_terms_on_zero_targets`). I found **no** genuine tautology. The DESIGN 6.1 comparison is of two fields of one report, but M06 proves it discriminates |

### 4.4 A guard that claims more than it checks

`test_every_committed_grid_step_is_alias_free_for_the_default_basis` iterates
`available(GT_DIR)`, which today returns **`['butane', 'butanol', 'ccssco']`** —
3 of the 7 committed grids. The other four live in
`benchmarks/ground_truth/unseen/` (`acetanilide`, `acetanilide24`,
`acetanilide24s8`, `glycol`) and are deliberately kept out of `available()` by
`test_the_unseen_grids_are_not_picked_up_as_shipped_grids`. So the one committed
grid that is **not** alias-free — acetanilide at 30 deg, the project's own
headline alias case — is outside this guard's loop by construction, and its
alias status is pinned only by a data-pin test reading
`unseen_grid_checks.json`. Severity: **minor** (misleading name, not a wrong
number).

---

## 5. F3 — what the suite does not cover at all

`coverage` is not in the audit env and installing it was forbidden, so **line
coverage could not be measured**. The following is name-level and
mutation-level evidence, which is a lower bound on untested surface.

`audit/F_untested.py`: of **561** top-level definitions in `parametrizani2/`,
**162 (29%)** are never named in `tests/` *or* `benchmarks/`; **56** of those are
public. Concretely:

1. **`conformers.angle_errors` / `max_angle_error` periodicity** — proven
   untested by M11 surviving. The duplicate in `benchmarks/conformer_bench/` is
   the one with the test.
2. **`reference.ReferenceSettings.energy_scale`** — the only unit conversion in
   the package; proven untested by M13 surviving.
3. **`store.PointStore._target_key`** — proven untested by M12 surviving;
   `test_store.py`'s 16 tests never reach it.
4. **The GROMACS export's content.** `topology.generate_gromacs` is reachable
   only through `generate_all`, and the only assertions in the whole suite are
   `assert os.path.getsize(built["gromacs"]["top"]) > 0`
   (`tests/test_topology.py:1311`) and, for OpenMM,
   `"PeriodicTorsionForce" in open(xml).read()`. Not one torsion amplitude,
   phase, multiplicity or the `.top`'s **kJ/mol** unit is checked. The AMBER
   export by contrast is validated against OpenMM *and* ParmEd at six angles to
   1e-5 kcal/mol. `docs/methods.md:289` presents all three as equivalent.
5. **The ML reference backend.** 5 of 928 tests are `needs_ml`;
   `reference.AIMNet2Calculator` has no test at all; `reference.ReferenceResult`
   and `BackendUnavailableError` are never named.
6. **The weighting path.** `fitting.compute_weights` is named in no test;
   `weight_mode="boltzmann"` appears in 2. M03 shows only `test_numerics.py`
   notices when weighted least squares is wrong.
7. **The multiprocessing path.** `driver.make_pool`, `_init_worker`,
   `_worker_compute` are never named.
8. **Crash recovery.** `store.StoreRecovery` is never named.
9. **`mm.RestrainedMinimizer.relax_to`** and `mm.ZeroingReport` are never named.
10. **`benchmarks/validation/gtfit.py`** has no test of its own (and
    `benchmarks/` has no test directory at all), though G01-G03 show the glue is
    indirectly load-bearing on assertions that do fire.
11. **`-m "not slow"` silently drops 20 tests**, including
    `test_a_non_driven_permutation_is_costly_and_invisible` — the measurement
    that justifies the project's most important guard. Nothing in
    `pyproject.toml` deselects `slow`, so the shipped default is fine; the
    fragility is that the obvious speed-up removes the guard's evidence.

### 5.1 A defect this survey turned up: five copies of eV -> kcal/mol, one of them different

| file | value | rel. diff vs `parametrizani2/reference.py` |
|---|---|---|
| `parametrizani2/reference.py:138` | `23.060547830619026` | — |
| `benchmarks/ground_truth/generate.py:540,549,557` | `23.060547830619026` (hard-coded literal, not imported) | 0 |
| `benchmarks/md_populations/engine.py:64` | `23.060547830618307` | 3e-17 |
| `benchmarks/conformer_bench/reference.py:41` | `23.060547830619` | 1e-15 |
| **`benchmarks/ground_truth/mirror_repair.py:92`** | **`23.060541945329334`** | **2.552e-07** |

`mirror_repair.py`'s comment says its constant is "the constant
`benchmarks/md_populations/engine.py` uses" — **it is not**; the two differ in
the 7th significant figure. `mirror_repair.py:197` uses it on a fresh ANI-2x
single point (`float(at.get_potential_energy()) * EV_TO_KCAL`), so a repaired
node's energy sits on a scale 2.552e-7 different from every other node of the
same grid.

Measured on the committed grids (`e_ref` is stored as an absolute energy):
acetanilide's mean `e_ref` is **-276,190 kcal/mol** over a grid whose range is
only **17.78 kcal/mol**. So the constant discrepancy is worth
**0.0705 kcal/mol per repaired node** — 0.40% of the whole surface's range.
Propagated into a full-grid RMSE over the grids the repair was priced on
(an estimate, not a re-measurement: `0.0705 * sqrt(k/n)`):

| grid | nodes | repaired | RMSE contribution |
|---|---|---|---|
| acetanilide 24 deg, 4 starts | 225 | 5 | **0.0105 kcal/mol** |
| acetanilide 24 deg, 8 starts | 225 | 2 | 0.0066 kcal/mol |
| acetanilide 30 deg | 144 | 5 | 0.0131 kcal/mol |

That is **~20% of the 0.05 kcal/mol tolerance** the claim "repairing the 4-start
grid lands within **0.05 kcal/mol** of the 8-start grid on both the floor and
the GAFF2 baseline" (`SUMMARY.md`) is stated to. I did **not** re-measure the
repair, so I am not asserting the published number is wrong — only that a
duplicated constant injects an error of the same order as the claim's own
tolerance, and that **no test asserts the five copies agree** or pins
`reference.EV_TO_KCAL` at all. Severity: **should fix**.

---

## 6. Problems, with severity

| # | problem | severity | minimal reproduction | claim affected |
|---|---|---|---|---|
| F-1 | A 27.2x unit error on every reference energy (`reference.energy_scale`, eV/Hartree swapped) passes all 928 tests. The one unit conversion in the package is pinned by nothing | **blocks publication** (of the suite as a guard; no published number changes) | `python audit/F_mutate_extra.py M13` -> `926 passed, 0 failed` | every number measured against `e_ref`; S "Known limitations 1" (new molecules) |
| F-2 | `conformers.angle_errors`' periodicity is untested in the package; the byte-identical benchmark copy is the one with the test. Dropping the wrap silently rejects every ±180 seam node | **should fix** | `python audit/F_mutate.py M11` -> `926 passed, 0 failed` | "the 24 deg grid is complete and has no failed node"; "every node usable"; the seam/mirror guards (S§6); `conformer_benchmark.md` `max_err` |
| F-3 | `store.PointStore._target_key` is untested (M12 survives), **and** the shipped version still has the bug-7 seam edge (wraps then rounds) | **should fix** | `python audit/F_mutate.py M12`; probe: `_target_key((180.0,))` vs `_target_key((179.9999999,))` | C§3 bug 7 "fixed" |
| F-4 | 63 of 928 tests (plus 30 notebook lints) cannot fail from any code change; they are the regression pins for the latest headline claims (26 of the 33 tests in `test_acetanilide_24deg.py`). Confirmed empirically: that module failed under 0 of 17 mutants | **should fix** | `python audit/F_vacuous.py`; `python audit/F_tables.py` | S§0 MD/replica claims; S§1 joint-vs-separate; the alias isolation |
| F-5 | `mirror_repair.py` uses an eV->kcal constant that differs from the package's at 2.552e-7 (0.0705 kcal/mol per repaired node), with a comment that misstates where it came from. Five copies of the constant exist, none pinned by a test | **should fix** | table in §5.1; `grep -rn 'EV_TO_KCAL *=' parametrizani2/ benchmarks/` | S "the repair is priced … within **0.05 kcal/mol**" |
| F-6 | On a clean checkout 18 tests still skip for exactly the bug-4 reason (gitignored fixture). The entire v1-regression leg is unrunnable from the repository, and the "2 skipped" headline needs an un-shipped directory | **should fix** | the clean `git archive` run in §2 | 12.1 "874 passed, **2 skipped**"; "we reproduce v1" |
| F-7 | Three different suite totals are published (874 / 906 / 571) and the real number is 926. `ENV.md` additionally still asserts a sentence `CHANGES_PRE_AUDIT.md` §1 records as FALSE | **should fix** | `cd /tmp/pani2_mut/wt && python -m pytest -q -n 2` | 12.1, 12.1b |
| F-8 | GROMACS export content is asserted only by `getsize > 0`; the OpenMM XML by one substring. Nothing checks a torsion parameter or the kJ/mol unit, while the AMBER path is checked to 1e-5 kcal/mol | **should fix** | `tests/test_topology.py:1310-1312` | `docs/methods.md:289`, `docs/index.md:105` "export to AMBER / GROMACS / OpenMM" |
| F-9 | `test_cli.py:333` can never run in the documented environment (it skips *because* the chemistry stages are present), so the CLI's refusal path is never exercised. It is 1 of the 2 skips in the headline | **minor** | `grep -n 'chemistry stages are available' tests/test_cli.py` | 12.1 |
| F-10 | `test_every_committed_grid_step_is_alias_free_for_the_default_basis` covers 3 of 7 committed grids; the one aliased grid (acetanilide 30 deg) is excluded from its loop by construction, and the loop has no non-empty assertion | **minor** | `python -c "from benchmarks.ground_truth.loader import available; print(available('benchmarks/ground_truth'))"` -> 3 names | "every committed grid step is alias free" |
| F-11 | Several load-bearing invariants hang on 1-3 tests: `phase_in_range` (1), the held-out stopping rule's direction (2), weighted least squares (3, all in one module) | **minor** | §3.2 | S§0 thresholds; S "fires 8/8 at d=3" |
| F-12 | `benchmarks/validation/gtfit.py` — the measuring stick of 9 test modules — has no test of its own, and `benchmarks/` has no test directory. All 3 glue mutants were nonetheless caught, but the failures are reported against the package, so a real glue bug would be mis-attributed | **minor** | `python audit/F_mutate_extra.py G01 G02 G03` | 15.11; DESIGN 6.1 |
| F-13 | Line coverage could not be measured (`coverage` absent, installation forbidden) | **not checkable here** | — | any claim about coverage |

---

## 7. Summary

1. Baseline is **926 passed, 2 skipped, 0 failed** (61 s) in the working tree
   and **908 / 20 / 0** (89 s) on a clean `git archive`; the published totals
   (874 / 906 / 571) are all stale, though **"0 failed" is confirmed**.
2. The 18-test gap is `reference/ParametrizANI_v1/`, gitignored and not shipped
   — so the "2 skipped" headline needs a directory the repo does not contain.
3. The bug-4 fix is **real**: the three invariant modules give 49 passed /
   0 skipped on a bare clone, and M06 kills 4 of the 14 DESIGN 6.1 tests.
4. **Mutation catch rate: 10/13 package mutants (77%), 3/3 glue, 1/1 reverted
   fix — 14/17 (82%) overall.** A control re-run of the unmutated workspace
   reproduces 926/2, so no result is contaminated.
5. **Three survivors, all periodicity-or-units and all explained by the same
   structural fact — the function is named in no test:**
   `reference.energy_scale` (27.2x energy error, **blocks publication** of the
   suite as a guard), `conformers.angle_errors` (silently rejects every ±180
   seam node), `store._target_key` (bug 7 again, and still half-present in the
   shipped code).
6. The instance-keying fix — the one bug the project says cost 134.83 kcal/mol
   in silence — **is properly guarded**: reverting it fails 4 targeted tests.
7. **63 of 928 tests cannot fail from any code change** (plus 30 honest notebook
   lints): they pin recorded JSON. 26 of the 33 tests in
   `test_acetanilide_24deg.py` are of this kind, and that module failed under
   **0 of 17** mutants. 380 of 928 tests (41%) sit in modules no mutant touched.
8. No genuine vacuous-pass pattern of the "assert behind an early return" kind
   exists; no tolerance is unfailable; no tautology survived inspection. The
   suite's weakness is **coverage of unloved helpers**, not fake assertions.
9. New defect found en route: `mirror_repair.py`'s eV->kcal constant differs
   from the package's by 2.552e-7 = **0.0705 kcal/mol per repaired node**, the
   same order as the 0.05 kcal/mol tolerance the "repair is priced" claim uses.
10. Not checkable here: line coverage (`coverage` absent, installing forbidden).
