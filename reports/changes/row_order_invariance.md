# The shipped fit no longer depends on the order its points are stored in (audit items 5 and 13, 2026-12-10)

Audit referee items **5** (A-P3: "its λ is selected by row order") and **13**
(S-P3: "no published gap to its floor describes the shipped configuration").
Item 5 is a code fix; item 13 is a reporting fix, and this fragment carries the
like-for-like numbers for it. Item 5's second half, "a ridge that fails
ships silently", is also fixed here.

**Every number below is measured on the grids as they stand on `audit`
(`e66aab1`) and is provisional: re-derived by the reference-side
regeneration.** Nothing in `reports/data/` was regenerated except the new
`row_order_invariance.json`.

`audit` moved on (`8ad4278`, the CLI floor change) while this was in
progress; it is merged into this branch (`d64d7f4`, one test conflict,
resolved in §6). The merge does not change the measured numbers: on the
merged code `refit --ground-truth butanol` gives 43 columns, λ 1e-5,
0.2270 and ratio 8.51, the same as the 1-butanol row of table 2.

## 1. The mechanism

`fitting._fold_indices` drew the CV folds as
`default_rng(random_state).permutation(n)` over row **positions**. So the same
points stored in a different order fell into different folds. The greedy term
search scores every candidate on those folds, so it selected different terms.
`ridge_auto` is deterministic given the term set, so it then selected a
different λ for the different term set.

The measurement confirms both halves on every grid. In the `positional`
columns of `reports/data/row_order_invariance.json`, every order that
selected the same term set selected the same λ
(`lambda_is_a_function_of_the_term_set` is true on all five grids). So the
dependence enters **only** through the fold assignment.

The fold assignment had two consumers: `kfold` (the default) and
`model_selection="holdout"` (the first `holdout_frac` of the same
permutation). Both went through `_fold_indices`, and both are fixed.

Nothing else in the shipped path depended on row order:

- the energy cap and the Boltzmann weights are order-free;
- the final least-squares solve and the ridge ladder are order-free up to
  solver noise (and are now exactly order-free, see §2);
- the v1 path (`basis="v1"`) uses no CV at all. It returns before
  `preprocess`.

Two order dependences remain, neither on the shipped path for any committed
grid:

- **`dedup_mode="first"`** keeps the first member of a periodic-duplicate
  group in **input order**. That is its documented meaning, and
  `test_numerics.py::test_minus180_and_plus180_are_collapsed` pins it. It
  matters only when duplicates carry different energies. **None of the five
  grids has a duplicate** (`n_dropped` is empty on all five), and every point
  on every grid has a unique fold key.
- **`driver.MinimalLLSFitter.cv_rmse`** still draws positional folds. It is
  the import-failure fallback, it selects nothing (no term search), and its CV
  is report-only. It was left alone so as not to touch `driver.py`'s pinned
  behaviour. It is a second implementation of fold assignment, so it should be
  noted, or routed through `fitting._fold_order` later.

## 2. The fix

All changes are in `parametrizani2/fitting.py` (commit `b8467cc`).

**The key.** `FitData.driven_angles` is a new field, `(n, d)`: each point's
driven dihedral angles in specification order.

- `build_fit_data` fills it in both design modes from the same source the
  `nominal` design uses: `angles_mm` / `angles_ref` per `angle_source`, then
  `target`. So a `nominal` and a `shared` fit of one point set share their
  folds, as they did before.
- `fit_data_from_arrays` fills it with its own angles.
- A `FitData` built by hand without it falls back to the angle blocks, with
  each block's instances sorted within the row. So the fold key can never
  depend on atom numbering. That is tested.

**The order.** `_fold_order(data, settings)` does three things:

1. wraps the key angles, snapping values within the key's resolution of +180
   to -180 (the `_duplicate_groups` seam rule);
2. rounds them to `FOLD_KEY_RESOLUTION_DEG = 1e-6`;
3. hashes each row with SplitMix64, salted with `random_state`.

It then sorts on (hash, full-precision driven angles, `e_ref`, `e_mm`,
weight, every angle block sorted within the row). The hash is pure `uint64`
arithmetic, so it is the same on every platform. It is pinned in a test.

`_fold_indices(data, settings)` cuts that order into `n_folds` contiguous
pieces exactly as it used to cut the random permutation. The folds are
therefore exactly as balanced as before.

**Collisions.** Points that share a driven angle (e.g. two conformations at
one node) get the same hash. They sit next to each other and are ordered by
their content, so folds stay balanced: 40 points on 4 angles give 8/8/8/8/8
(tested).

**`random_state`.** It still means something. Six seeds give six different
partitions (tested), and on the real grids seeds 0-4 give different models
(table 3).

**Exact invariance.** `fit()` solves on the canonical order and maps
`residuals` / `fitted` back to the caller's order. So a permutation gives
**bit-identical** terms, λ, coefficients, `rmse_cv` and `cancellation_ratio`,
not merely equal to solver noise. Max |ΔPK| over 9 permutations is **0.0** on
all five grids.

*(Measured on macOS arm64. Qualified 2026-12-10: the same holds with
OpenBLAS, where the core CI jobs pass at 1e-12. It does not hold with MKL,
which the conda full stack on Linux links. There, CI run 48668278604 found
the terms, folds and λ identical, but the coefficients differing by up to
1.5e-11 (largest entry 1.5e5) and `rmse_cv` by up to 2.7e-11 relative.
`fit()` solves on the canonical order, so the solver sees the same matrix.
The likely cause is that MKL does not return the same bits for the same
input unless `MKL_CBWR` is set, rather than any effect of the order. That
is not verified. The live tests now compare continuous values at 1e-10
relative, normwise for vectors (owner decision); the discrete choices are
still compared exactly.)*

## 3. The proof

`tests/test_row_order_invariance.py` contains 21 tests.

**Live on the real grids.** butane, 1-butanol and acetanilide are each
permuted 3 times, in the shipped configuration and with the ridge off. Every
permutation must give the same active terms, the same `ridge_used`, the same
`ridge_failed`, coefficients and PK to 1e-12, and residuals that follow the
permutation. 1-butanol is also checked in `nominal` mode.

**On synthetic data:**

- no point moves fold under 5 permutations, for both `kfold` and `holdout`;
- folds are balanced and partition the points;
- `random_state` still reshuffles;
- the hash is pinned;
- duplicate driven angles do not collapse;
- the fallback key ignores instance order;
- `driven_angles` survives `take` and `preprocess`;
- a synthetic fit is bit-identical under permutation (identical to 1e-10
  relative since 2026-12-10, see above; the test was renamed
  `test_the_synthetic_fit_is_identical_under_permutation`).

**Against the committed measurement.** One test reads
`reports/data/row_order_invariance.json`. On all five grids, in both
configurations, the keyed scheme must have one term set, one λ, zero RMSE
spread and |ΔPK| ≤ 1e-12. The positional scheme must move somewhere, and
must select more than one λ on acetanilide.

### 3.1 The auditor's 10-permutation measurement, before and after

```
OMP_NUM_THREADS=1 python benchmarks/validation/row_order_invariance.py \
    --molecule all --permutations 10 --seed 12345 \
    --json reports/data/row_order_invariance.json
```

The setup:

- Seed 12345 is the auditor's `A1b_row_order.py` seed. Order 0 is the stored
  order.
- **before** is the superseded `_fold_indices`, re-implemented verbatim in the
  script and patched in for the measurement. It reproduces the unmodified
  code's numbers exactly: acetanilide stored order 0.8524 at λ 1e-5, and the
  same λ set.
- **after** is the code as committed.
- The environment was CPU, `OMP_NUM_THREADS=1`, env `parametrizani2`
  (Python/NumPy versions recorded in the JSON).

**Table 1. The auditor's 10 row orders, before (positional folds) and after (keyed folds).**

| grid | config | before: lambda selected | orders with no ridge | distinct term sets | columns | full-grid RMSE mean +- sd [min, max] | after: lambda | after: distinct term sets | after: RMSE (all 10 orders) | after: max abs dPK vs stored order |
|---|---|---|---|---|---|---|---|---|---|---|
| butane | shipped | {0} | 10/10 | 7 | 11-11 | 0.0160 +- 0.0008 [0.0152, 0.0172] | {0} | 1 | 0.0168 | 0.0 |
| butane | ridge_off | {0} | 10/10 | 7 | 11-11 | 0.0160 +- 0.0008 [0.0152, 0.0172] | {0} | 1 | 0.0168 | 0.0 |
| butanol | shipped | {0, 1e-06, 1e-05} | 3/10 | 6 | 29-43 | 0.2291 +- 0.0030 [0.2267, 0.2332] | {1e-05} | 1 | 0.2270 | 0.0 |
| butanol | ridge_off | {0} | 10/10 | 6 | 29-43 | 0.2180 +- 0.0124 [0.2080, 0.2332] | {0} | 1 | 0.2098 | 0.0 |
| ccssco | shipped | {0.0001} | 0/10 | 3 | 35-37 | 1.0665 +- 0.0001 [1.0664, 1.0666] | {0.0001} | 1 | 1.0666 | 0.0 |
| ccssco | ridge_off | {0} | 10/10 | 3 | 35-37 | 1.0297 +- 0.0001 [1.0295, 1.0298] | {0} | 1 | 1.0298 | 0.0 |
| acetanilide | shipped | {0, 1e-05, 0.0001} | 5/10 | 10 | 21-35 | 0.9297 +- 0.1010 [0.8464, 1.1527] | {0} | 1 | 0.8416 | 0.0 |
| acetanilide | ridge_off | {0} | 10/10 | 10 | 21-35 | 0.8983 +- 0.0949 [0.7916, 1.1487] | {0} | 1 | 0.8416 | 0.0 |
| glycol | shipped | {1e-06, 1e-05} | 0/10 | 10 | 19-37 | 0.6913 +- 0.0017 [0.6866, 0.6925] | {1e-05} | 1 | 0.6914 | 0.0 |
| glycol | ridge_off | {0} | 10/10 | 10 | 19-37 | 0.6442 +- 0.0162 [0.6014, 0.6580] | {0} | 1 | 0.6432 | 0.0 |

**Table 2. The stored order, before -> after (shipped configuration).**

| grid | before: lambda / columns / RMSE / ratio | after: lambda / columns / RMSE / ratio | CV RMSE before -> after |
|---|---|---|---|
| butane | 0 / 11 / 0.0154 / 8.33 | 0 / 11 / 0.0168 / 0.49 | 0.0226 -> 0.0231 |
| butanol | 1e-05 / 43 / 0.2268 / 8.54 | 1e-05 / 43 / 0.2270 / 8.51 | 0.2448 -> 0.2467 |
| ccssco | 0.0001 / 37 / 1.0664 / 8.63 | 0.0001 / 35 / 1.0666 / 8.62 | 1.0782 -> 1.0766 |
| acetanilide | 1e-05 / 31 / 0.8524 / 9.57 | 0 / 29 / 0.8416 / 8.52 | 1.0478 -> 1.1178 |
| glycol | 1e-06 / 23 / 0.6916 / 2.65 | 1e-05 / 29 / 0.6914 / 2.86 | 0.7002 -> 0.7001 |

**Table 3. What remains: `random_state` 0-4 (keyed folds, shipped configuration). The default is 0.**

| grid | random_state 0..4: lambda | columns | full-grid RMSE |
|---|---|---|---|
| butane | 0, 0, 0, 0, 0 | 11, 11, 11, 11, 11 | 0.0168, 0.0153, 0.0156, 0.0154, 0.0154 |
| butanol | 1e-05, 1e-05, 0, 1e-05, 1e-05 | 43, 55, 29, 55, 41 | 0.2270, 0.2239, 0.2332, 0.2253, 0.2270 |
| ccssco | 0.0001, 0.0001, 0.0001, 0.0001, 0.0001 | 35, 35, 35, 35, 35 | 1.0666, 1.0666, 1.0666, 1.0666, 1.0666 |
| acetanilide | 0, 0.0001, 0, 0.0001, 0.0001 | 29, 27, 25, 29, 29 | 0.8416, 0.9560, 0.9144, 0.9455, 1.0036 |
| glycol | 1e-05, 1e-05, 1e-05, 1e-06, 1e-06 | 29, 29, 29, 23, 21 | 0.6914, 0.6914, 0.6920, 0.6922, 0.6923 |

**What λ each grid now gets** (shipped configuration, `random_state = 0`,
every row order):

- butane: **0**. No penalty is needed, and the selected model's cancellation
  ratio is 0.49.
- 1-butanol: **1e-5**.
- ccssco: **1e-4** (unchanged).
- acetanilide: **0**.
- glycol: **1e-5** (the stored order selected 1e-6 before; the 10 orders split 4 x 1e-6, 6 x 1e-5).

`refit --ground-truth butanol` fits the type-level grid since audit's CLI
floor change (merged into this branch, `d64d7f4`), so it is the 1-butanol
row above: **1e-5**, unchanged. The index-level 1-butanol fit still used by
`test_cv_ridge_consistency` and `test_figure_reports_the_fit` gets **1e-8**
(was 1e-7).

## 4. A ridge that fails says so

This is the second half of item 5 (G): *"fails outright at 3 of 6 budgets on
guaiacol, shipping max|PK| = 3.2e7"* (commit `83b874b`).

**Before.** When `ridge_auto` walked the whole `ridge_ladder` without bringing
the cancellation ratio under `cancellation_warn`, `fit()` did three things:

- logged the reason at **INFO**;
- appended it to `FitResult.warnings`;
- shipped the fit at the starting penalty.

**Now.** The same case does the following:

- **Raises a `RuntimeWarning`.** This is the channel the cancellation check
  uses. It also emits a `logger.warning`.
- **Keeps the documented sentence and adds to it.** The message still starts
  with *"ridge_auto could not make this fit integrable: …"*, verbatim, which
  is what `docs/limitations.md` quotes. It now adds:
  - the best rung reached ("the best rung, ridge=1e-12, reached …");
  - **"RIDGE FAILED: this fit ships UNREGULARISED at ridge=0, … Do not run
    dynamics with this export"**.
- **Sets `FitResult.ridge_failed = True`.** This is a new field in
  `types.py`.
- **Writes it to `run.json`.** `fit.ridge_failed` is written by a **one-line
  change to `parametrizani2/cli.py`**, at line 2513 in the run-report dict.
  The coordinator needs this to reconcile with the `cli.py` owner.
- **Is printed by the CLI.** The CLI already printed every `FitResult`
  warning as `warning: …`, so it needed no further change.
  `test_the_cli_prints_the_failure_and_records_it_in_run_json` runs
  `refit --ground-truth butanol` with a one-rung ladder (1e-12) and checks
  that "RIDGE FAILED" is printed and that `run.json` has
  `ridge_failed: true`.

**Unchanged:** what ships, `ridge_ladder`, `cancellation_warn` and
`cancellation_severe`.

**No committed grid triggers it.** No grid fails the ladder in the shipped
configuration (`n_ridge_failed` is 0 in every cell of the JSON). The
guaiacol case is on the auditor's grids, which this repository does not
carry.

## 5. Item 13: like-for-like gaps (reporting fix)

The published floors are the **basis minimum**:

- the full basis;
- `ridge_auto=False`;
- `gtfit.FLOOR_SETTINGS_OVERRIDES`.

The shipped fitter is greedy **with** `ridge_auto`. So "shipped minus
published floor" mixes two estimators: the search's cost and the penalty's
cost.

The table below gives, per grid at the stored order and with the keyed
folds, the four full-grid fits a like-for-like gap needs:

- the shipped configuration;
- its regularised counterpart on the full basis (`term_search="none"`,
  `ridge_auto=True`);
- the same search with the ridge off;
- the published floor.

**Table 4. Item 13: the four full-grid fits a like-for-like gap needs (keyed folds, stored order).**

| grid | shipped (greedy + ridge_auto) [lambda] | full basis + ridge_auto [lambda] | greedy, ridge off | basis minimum (published floor) | like-for-like: shipped - full+ridge | like-for-like: greedy off - basis min | mixed (as published): shipped - basis min | ridge cost, greedy | ridge cost, full basis |
|---|---|---|---|---|---|---|---|---|---|
| butane | 0.0168 [0] | 0.0119 [1e-06] | 0.0168 | 0.0039 | +0.0048 | +0.0129 | +0.0129 | +0.0000 | +0.0080 |
| butanol | 0.2270 [1e-05] | 0.2320 [0.0001] | 0.2098 | 0.1877 | -0.0050 | +0.0221 | +0.0393 | +0.0172 | +0.0443 |
| ccssco | 1.0666 [0.0001] | 1.0641 [0.0001] | 1.0298 | 1.0258 | +0.0025 | +0.0039 | +0.0408 | +0.0368 | +0.0382 |
| acetanilide | 0.8416 [0] | 0.7664 [0.0001] | 0.8416 | 0.6564 | +0.0752 | +0.1852 | +0.1852 | +0.0000 | +0.1100 |
| glycol | 0.6914 [1e-05] | 0.6863 [1e-05] | 0.6432 | 0.5991 | +0.0051 | +0.0441 | +0.0923 | +0.0481 | +0.0872 |

How to read it:

- **"shipped − full basis + ridge"** is the like-for-like gap for anything
  quoted in the shipped configuration.
- **"greedy off − basis minimum"** is the like-for-like gap for anything
  quoted with the ridge off.
- **The mixed column** is what a gap "to the published floor" has been
  measuring. It is the search's cost and the ridge's cost added together.

**Caveat on "full basis + ridge" as a floor.** `ridge_auto` escalates until
the *full* basis is integrable, and the full basis needs more penalty than the
greedy model. So where its λ is larger than the shipped one, it is **not** a
lower bound on the shipped configuration, and the like-for-like gap can be
negative. A negative value there means the search beat the regularised full
basis, not that the shipped fit beat a floor.

**For the held-out stop gaps the auditor quoted.** The auditor quoted +0.0236
(d=2) and +0.0503 (d=3) "like-for-like" against +0.0714 / +0.2743
(`audit/findings_S.md` §5). The reference the auditor used
(`audit/S5a_ridge_floor.py`) was "the shipped configuration on the full
grid", i.e. the **shipped** column above. Those numbers were measured on
the grids of that time (ccssco shipped full grid 1.6886 then, 1.0666 now),
so none of them carries over to the current grids.

- Both stop gaps come from stopping runs: `heldout_stopping.py` and the
  auditor's S loop. Re-deriving them needs those runs repeated with the keyed
  folds. This change did not do that; it belongs to the reference-side
  regeneration.
- The full-grid ends of those gaps are the shipped column here. Under the
  keyed folds they are: butanol **0.2270** (was 0.2268 at the stored
  order with positional folds) and ccssco **1.0666** (was 1.0664).

### 5.1 The ridge against `nominal`, before and after

The published claim (SUMMARY, the `shared` + auto ridge table) is that the
ridge "dominates `nominal` on two of three molecules and ties on the third",
corrected by audit M 5.4 to "dominates on all three". It was measured on
earlier grids and against the `nominal` export's score, so it is not
directly comparable. Here the question "does the shipped fit still beat
`nominal` after the fold change?" is re-checked on the current grids,
against the fit `benchmarks/md_populations/forcefield.nominal_fit` returns
(greedy `nominal` on the same type-level grid; it uses the CV folds too, so
it moves slightly), at the stored order:

**Table 5. Shipped (`shared` + auto ridge) against greedy `nominal`, stored order.**

| grid | before: shipped / nominal / diff | after: shipped / nominal / diff |
|---|---|---|
| butane | 0.0154 / 0.0173 / -0.0019 | 0.0168 / 0.0173 / -0.0005 |
| butanol | 0.2268 / 0.2796 / -0.0529 | 0.2270 / 0.2796 / -0.0526 |
| ccssco | 1.0664 / 1.2388 / -0.1724 | 1.0666 / 1.2383 / -0.1717 |
| acetanilide | 0.8524 / 1.6195 / -0.7671 | 0.8416 / 1.6195 / -0.7779 |
| glycol | 0.6916 / 0.6966 / -0.0051 | 0.6914 / 0.6966 / -0.0052 |

## 6. Every pinned test value that moved

All are provisional: re-derived by the reference-side regeneration. All are
in commit `b8467cc`, except the merged docs-block pin (`d64d7f4`).

| test | quantity | old | new | reason |
|---|---|---|---|---|
| `test_docs_accuracy::test_the_refit_output_block_matches_a_real_refit` (as merged with audit's CLI floor change, `d64d7f4`) | `refit --ground-truth butanol`, type-level: train / CV / unridged CV / constant | 0.2268 / 0.2448 / 0.2283 / -146582.3404 | **0.2270 / 0.2467 / 0.2300 / -146582.3346** | keyed folds; 43 columns, cond 3.88e+04, λ 1e-5 all unchanged |
| same test, as first re-pinned in `b8467cc` (before the merge; superseded by the row above) | the index-level block | 0.2325 / 0.2442 / 0.2442 / -146583.5086 | 0.2335 / 0.2454 / 0.2455 / -146583.4985 | keyed folds; λ 1e-7 → 1e-8 |
| `test_figure_reports_the_fit::test_evaluating_only_the_driven_quartets_gives_a_different_model` | index-level butanol shipped training RMSE | 0.2325 | **0.2335** | keyed folds; λ 1e-7 → 1e-8, 29 columns |
| `test_cv_ridge_consistency::test_the_reported_cv_is_scored_at_the_penalty_the_fit_used` | butanol λ / train / CV / unridged | 1e-7 / 0.2325 / 0.2442 / 0.2442 | **1e-8 / 0.2335 / 0.2454 / 0.2455** | same |
| same | ccssco train / CV / unridged | 1.0664 / 1.0782 / 1.0421 | **1.0666 / 1.0776 / 1.0430** | same, λ 1e-4 unchanged |
| `test_md_populations::REFERENCE_FIT_RMSE` | butanol greedy `shared`, ridge off (item 9's reference fit) | 0.2087 | **0.2098** | keyed folds (43 columns); `nominal` 0.2796 unchanged |
| `test_md_populations::test_butanes_shared_mode_degeneracy_...` | butane greedy `shared` | 0.0154 | **0.0168** | keyed folds; `nominal` 0.0173 unchanged |
| `test_validation_invariance::test_a_non_driven_permutation_is_costly_and_invisible[butanol]` | rmse_good / rmse_bad | 0.2456 / 0.4686 | **0.2478 / 0.4714** | keyed folds; both invariants still hold |
| `test_validation_invariance::test_the_butanol_permutation_was_costly_on_the_superseded_mm_side` | rmse_good / rmse_bad | 0.2779 / 1.4544 | **0.2823 / 1.4061** | keyed folds; damage > 0.5, ratio 5.0 > 3, training move < 0.1 × damage all hold |
| `test_validation_linearity::test_leave_one_out_lifts_the_cap_and_over_selects` | ccssco 5-fold sobol N=30, 20-run median RMSE | 2.0620 | **1.9285** | keyed folds (LOO unchanged at 2.0357: single-point folds cannot be reordered) |

### Assertions that changed shape because a claim did not survive

These are pinned in the direction the claim fell, with the reason in each
docstring.

- **butane: `shared` no longer needs larger amplitudes than `nominal`.**
  - The old assertion was `max_pk(shared) > max_pk(nominal)`. It is now
    `max|PK|` **1.30** (shared) against **1.49** (nominal), with
    `shared < nominal`.
  - The new butane model has a cancellation ratio of 0.49 and `cond` 145.
  - The stored-order model it replaced was one of the high-cancellation draws
    of the lottery (ratio 8.33).
  - `shared` is still more accurate on energies: 0.0168 against 0.0173.
- **1-butanol: "the ridge-rescored CV is worse than the unridged one" no
  longer holds.**
  - At λ 1e-8 the rescored CV is 1.5e-5 *better*.
  - It is replaced on butanol by `|Δ| < 1e-4`. The direction is still asserted
    on ccssco (Δ = 0.0346).
  - The main property, CV worse than train, holds on both molecules.
- **ccssco, current grid: leave-one-out no longer takes a wider model than
  5-fold.**
  - The median is 13 columns for both (5-fold was 12).
  - Old `loo > k5` is now both pinned at 13.
  - On the superseded MM side it still holds (15 vs 11, and LOO fits the
    worse surface, 3.3697 vs 3.0631).

### A test whose control asserted the defect

`test_floor_is_the_basis_minimum::test_the_basis_minimum_does_not_move_with_the_row_order`
proved that its permutations reached the fitter by requiring the **greedy**
value to move with the row order (`spread > 2e-8`). It now asserts three
things:

1. every permuted grid really is reordered;
2. the greedy value is **invariant** (`< 1e-9`; measured 3.5e-18 on butane, 0
   on acetanilide);
3. five `random_state` values move the greedy value by more than 2e-8. This is
   the old contrast, now made with seeds instead of row orders.

The bound is checked at every order and every seed. This is a strengthening,
listed here because it inverts an assertion.

### A test that fails on this branch, by design, until a page is updated

`test_docs_accuracy::test_the_refit_output_block_matches_a_real_refit` checks
`docs/quickstart.md` against a live refit. The fit moved, and `docs/` is not
this change's to edit. So the test was re-pinned to the new fit, and **it
fails on the page until the block below is applied.** The old block lines
were also added to its stale-number list.

After the merge with audit's CLI floor change, the replacement for the four
changed lines of the `docs/quickstart.md` block (lines 219-222 on `audit`
`8ad4278`) is `refit --ground-truth butanol`'s real output on this branch:

```
    training RMSE     0.2270 kcal/mol (relative energies)
    CV RMSE           0.2467 kcal/mol
    default GAFF2     0.7615 kcal/mol on the same 576 points (fit 0.2270, improvement +0.5345)
    fitted constant   -146582.3346 kcal/mol -- NOT exportable (DESIGN 3.3)
```

`free parameters   43` and `rank / cond       43 / 3.88e+04` are unchanged.
In the warning notes below the block (lines 248-254), the run now prints
*"condition number 3.878e+04"* (the page says 3.883e+04) and *"the
unregularized shared fit had a cancellation ratio of 569 … bringing it to
8.51"* (the page says 590 and 8.54). The test does not check those three
numbers; they should be updated with the block.

## 7. What the reference-side regeneration has to know

**1. The suite rewrites two committed files.**
`benchmarks/md_populations/exported/butanol_fitted.frcmod` and
`butanol_fitted_ridge.frcmod` are rewritten by `test_md_populations`
(`forcefield._export` writes into `EXPORTED_DIR`), and the ridged one also by
the export tests in `test_cancellation_check.py`.

- With the keyed folds the butanol fits moved, so the rewritten files differ
  from the committed ones.
- Two tests compare the committed files with documented tables:
  - `test_cancellation_table::test_the_exported_frcmod_reproduces_the_amplitude_cells[butanol-shared]`;
  - `test_docs_limitations::test_the_documented_cancellation_table_matches_the_committed_frcmods`.
- Those two then fail **if they run after `test_md_populations` in the same
  checkout** (xdist, or a second run).
- In a serial alphabetical run they run first and pass.
- I restored both files and did not commit them. They, the cancellation table
  and the item 9 MD records are downstream of the fits this change moves.

**2. These scripts measure a lottery that is gone.**
`floor_lottery.py`, `floor_definition.py` (its `row_order.greedy` sweep) and
`defaults_study.py` (`item8_defaults_row_order.json`) all permute rows.
Re-run on this code, their greedy spreads go to 0. The tests that read their
JSON then fail by construction:

- `test_floor_is_not_a_floor.py::test_the_floor_moves_with_the_row_order`
- `test_floor_is_not_a_floor.py::test_butanols_disclosed_spread_is_the_small_case`
- most of `test_floor_lottery_result.py`
- `test_floor_is_the_basis_minimum.py::test_the_greedy_value_moves_wherever_the_search_had_a_choice`
- `test_item8_defaults.py::test_the_row_order_sensitivity_is_recorded`

There are two honest options:

- keep measuring the historical defect by running those sweeps under
  `row_order_invariance.fold_scheme("positional")`;
- convert them to `random_state` sweeps. That is the CV variance that
  remains, now under a recorded seed instead of an unrecorded storage order.

**3. CV variance is not gone; it is now attributable.** The selected model
still depends on the fold partition. Table 3 shows it: different seeds,
different models. What changed is that the partition is a function of
(point set, `random_state`). A result is now reproducible from what is
recorded. It no longer depends on how a store happened to be written.

## 8. Anything that got worse

Read it plainly from tables 2 and 5.

- **At the stored order the new fold draw is worse on some grids and better
  on others.** It is a different draw from the same distribution, not an
  improvement: the stored order used to be just one row order, and the
  auditor found it favourable on some grids and unfavourable on others.
- **Worse at the stored order (shipped configuration, full-grid RMSE):**
  - butane 0.0154 → **0.0168** (+0.0014). The old value was near the bottom
    of the lottery's range [0.0152, 0.0172]; the new one is near the top.
    CV 0.0226 → 0.0231. Against that, the new model is far better
    conditioned: cancellation ratio 8.33 → **0.49**.
  - 1-butanol 0.2268 → **0.2270** (+0.0002); CV 0.2448 → 0.2467.
  - ccssco 1.0664 → **1.0666** (+0.0002).
  - acetanilide's **CV** RMSE 1.0478 → **1.1178** (+0.070), although its
    full-grid RMSE improved.
- **Better at the stored order:** acetanilide 0.8524 → **0.8416**; glycol
  0.6916 → 0.6914; ccssco CV 1.0782 → 1.0766.
- **Ridge off, stored order** (the greedy `shared` fit item 9 and the
  floor tests use): butane 0.0154 → 0.0168, 1-butanol 0.2087 → **0.2098**,
  ccssco 1.0295 → 1.0298 (all worse); acetanilide 0.8498 → 0.8416, glycol
  0.6545 → 0.6432 (better).
- **The 1-butanol refit in `docs/quickstart.md`** (type-level, after the
  merge) got slightly worse: train 0.2268 → 0.2270, CV 0.2448 → 0.2467. The
  index-level fit the CV/ridge tests use got worse by 0.0010 (train
  0.2325 → 0.2335, CV 0.2442 → 0.2454).
- **The ranking against `nominal` survives on all five grids** (table 5),
  but butane's margin shrinks from 0.0019 to **0.0005** kcal/mol.
- **Three published claims did not survive** (§6): butane's
  "`shared` needs larger amplitudes than `nominal`", 1-butanol's "the
  rescored CV is worse than the unridged one", and ccssco's "LOO takes a
  wider model than 5-fold".
- **The default seed is not typical** (table 3).
  - On acetanilide `random_state = 0` gives the best of five seeds (0.8416,
    against 0.9144-1.0036; λ 0 against 1e-4 on three of them).
  - On butane it gives the worst of five (0.0168, against 0.0153-0.0156).
  - Any single number for these two grids is one draw from a spread this
    large. The fix makes the draw reproducible; it does not make it
    representative.

## 9. Proposed text (for DESIGN / SUMMARY / docs; not applied here)

**DESIGN 3.2a**, the sentence beginning "`fitting._fold_indices` partitions
the CV folds by row **position**". Append:

> *(Fixed 2026-12-10: the folds are now keyed on each point's driven angles,
> `fitting._fold_order`, so the greedy search and `ridge_auto` are invariant
> under any permutation of the rows -- bit-identical. The paragraph describes
> the defect the basis-minimum definition was introduced against.)*

**DESIGN §(cv_tol), "What a looser tolerance does buy …" and the note under
it.** Replace "Keying the folds on point identity would remove that … Not
done" with:

> Keying the folds on point identity removes that, and was done on
> 2026-12-10 (`reports/changes/row_order_invariance.md`): a permutation of the
> rows now gives the same terms, λ and parameters to the bit. What remains is
> ordinary CV variance over `random_state`, which is recorded.

**docs/sampling.md 209-223 and docs/methods.md 161-164.** "assigns CV folds by
**row position**" becomes "assigned CV folds by row position until
2026-12-10". The note's last two sentences become:

> The shipped fitter's folds are keyed on the points since 2026-12-10, so it
> no longer depends on the row order either; a different `random_state` (the
> `--fit-seed` flag) still selects a different, equally valid partition.

**SUMMARY §-1 / item 5.** Replace the A-P3 sentence with:

> *Fixed:* the automatic ridge's λ no longer depends on row order. Over the
> auditor's 10 permutations every grid now selects one term set and one λ
> (table 1 in `reports/changes/row_order_invariance.md`); a ridge that exhausts
> its ladder raises a `RuntimeWarning` and sets `ridge_failed`.

The butane "tie with `nominal`" is restated from table 5.

**SUMMARY item 13.** Quote gaps from table 4. A gap in the shipped
configuration is measured against "shipped" or "full basis + ridge"; the
published basis minimum is compared only with ridge-off fits.

## Suite and v1 regression

- Full suite on the merged branch (serial, `-q -p no:randomly`,
  `OMP_NUM_THREADS=1`): **1426 passed, 4 skipped, 1 failed**. The failure is
  `test_docs_accuracy::test_the_refit_output_block_matches_a_real_refit`,
  on the page (§6). `audit` `8ad4278` records 1406 passed, 4 skipped; this
  branch adds the 21 tests of `test_row_order_invariance.py`.
- The two butanol frcmods the suite rewrites (§7) were restored after every
  run and are not committed.
- v1 regression: worst |delta| **5.556e-07** (requirement 1e-6), and 180
  leaves compared element by element with `reports/data/v1_regression.json`,
  **0 differences**.

## Reproduce

```
cd ParametrizANI2
export OMP_NUM_THREADS=1
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
$PY benchmarks/validation/row_order_invariance.py --molecule all \
    --permutations 10 --seed 12345 --json reports/data/row_order_invariance.json
$PY -m pytest -q -p no:randomly tests/test_row_order_invariance.py
$PY benchmarks/validation/v1_regression.py --json /tmp/v1.json   # worst 5.556e-07
```
