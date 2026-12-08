# Item 8 — the two defaults, decided on the new evidence

## Decisions

| default | shipped before | **now** | why |
|---|---|---|---|
| `SamplingSettings.mode` | `grid-random` | **`sobol`** | better or equal in **all 42 measured cells** and at every `N` (no adverse point exceeds 1.4 standard errors), on five molecules including both unseen ones. The condition the owner set is met. `grid-random` stays a first-class documented option: it is the mode the `2/4/6*d*nmax` guidelines were measured with -- the mode that reproduces Hopkins. |
| `FitSettings.cv_tol` | `1e-4` | **`1e-4`, unchanged** | `cv_tol = 0.01` **does not hold on the unseen molecules**. It is nearly free in the sparse regime, but it is worse on **held-out** nodes in 26 of 28 cells and it costs **+0.054 (glycol) and +0.356 (acetanilide)** kcal/mol on the achievable floor, discarding a third to two thirds of the selected terms. The terms `1e-4` admits generalise; they are not noise. |

Both decisions are in the dataclass that owns them
(`parametrizani2/sampling.py`, `parametrizani2/types.py`), so `--help` and
`info --defaults` follow automatically, and
`tests/test_item8_defaults.py::test_the_shipped_defaults_are_the_documented_ones`
pins them.

## Method

Five molecules -- butane `d=1`, 1-butanol `d=2`, CH3CH2SSCH2OH `d=3`, plus the
item 7 unseen pair acetanilide `d=2` and ethylene glycol `d=3` -- two sampling
modes, three `cv_tol` values, both design modes, **10 seeds**, and a nested
ladder of `N` (prefixes of one draw order per seed, so a curve is monotone in
information rather than in luck). The two unseen molecules are run twice, with
the shipped `gaff` basis and with the alias-free subset `{1,2,3,4}` their 30 deg
grid can identify (item 7), giving **7 study configurations, 42 cells and 391
matched `(N, cell)` comparisons**.

Three differences from `benchmarks/validation/convergence.py`, which this does
not reuse:

1. **The floor is the fully consistent `shared` configuration** of pre-audit
   item 5: the grid loaded with `zeroing="type"` and the instance list of every
   torsion on a driven central *type* bond, i.e.
   `gtfit.consistent_full_grid_fit` with `with_geometries=True`. The script
   re-derives the published floors before measuring anything and records
   whether they match. **They match to four decimals: butane 0.0092, butanol
   0.2158, ccssco 1.5006.**
2. **Both an all-nodes and a held-out score** at every `N`: `rmse_full` over
   every usable node (the published convention -- the training points are a
   subset of it) and `rmse_heldout` over the nodes not trained on. The
   held-out score is what decides the `cv_tol` question.
3. `N` is capped at **0.75 of the usable nodes**: as `N` approaches the grid
   size the two designs converge to the same set (the whole grid) and the
   comparison becomes degenerate.

Resolution limits, applied throughout. The **d=3 noise floor is ~0.12
kcal/mol** (the ccssco grid's mirror-symmetry violation, 0.1248 RMS) and the
acetanilide figure is **0.48** (item 7); no absolute claim below those is
called resolved. Both bound *absolute* statements. Every comparison here is
**paired on the same grid**, so a shared reference defect inflates both arms
and largely cancels in the difference; the resolution of a difference is the
standard error over seeds, which is reported with it.

## Decision 1: `sobol` vs `grid-random`

### Every cell

Mean RMSE difference over the whole `N` ladder, `sobol - grid-random`;
**negative favours `sobol`**. Each cell is 10 seeds x 6-12 values of `N`.

| study | design mode | cv=1e-4 | cv=0.01 | cv=0.05 |
|---|---|---|---|---|
| butane d=1 | nominal | -0.0118 | -0.0101 | -0.0063 |
| butane d=1 | shared | -0.0133 | -0.0096 | -0.0031 |
| butanol d=2 | nominal | -0.0109 | -0.0175 | -0.0462 |
| butanol d=2 | shared | **-0.0378** | -0.0349 | -0.0246 |
| ccssco d=3 | nominal | -0.0572 | -0.0511 | -0.0470 |
| ccssco d=3 | shared | **-0.0770** | -0.0994 | -0.0950 |
| acetanilide d=2 | nominal | -0.0979 | -0.1174 | -0.1609 |
| acetanilide d=2 | shared | **-0.4798** | -0.4656 | -0.3137 |
| acetanilide, alias-free | nominal | -0.1100 | -0.1290 | -0.1704 |
| acetanilide, alias-free | shared | **-0.4311** | -0.3945 | -0.2897 |
| glycol d=3 | nominal | -0.0485 | -0.0460 | -0.0264 |
| glycol d=3 | shared | **-0.0648** | -0.0507 | -0.0294 |
| glycol, alias-free | nominal | -0.0303 | -0.0274 | -0.0231 |
| glycol, alias-free | shared | **-0.0511** | -0.0367 | -0.0275 |

**42 of 42 cell means favour `sobol`.** Per `N`: 348 of 391 points favour it;
of the 43 adverse points the largest is **1.39 standard errors** (ccssco,
nominal, `cv_tol = 0.05`, `N = 31`: +0.3174 against SE 0.2279, where both arms
have a seed SD of ~0.51). Not one adverse point reaches 2 SE, and none
survives the d=3 noise floor either. So `sobol` is better or equal in every
case, on both readings of "case", and the rule makes it the default.

What carries the decision is the **consistency of the sign**, not the size of
any one cell: most cell means are smaller than the seed-to-seed SD, so no
single cell is decisive on its own. 42 of 42 cells, and 14 of 14 if one
counts only one cell per (molecule, design mode), is what is hard to get by
chance.

### Points saved, which is how the earlier claim was stated

`N` to come within 0.1 kcal/mol of the floor, median over 10 seeds,
`cv_tol = 1e-4`:

| study | design mode | grid-random | sobol | saved |
|---|---|---|---|---|
| butane | nominal / shared | 12 / 12 | 12 / 12 | 0 / 0 |
| butanol | nominal | 36 | **30** | **6** |
| butanol | shared | 120 | 120 | 0 |
| ccssco | nominal | 240 | 240 | 0 |
| ccssco | shared | not reached by N=420 | not reached | - |
| acetanilide | nominal | 72 | 72 | 0 |
| acetanilide, alias-free | nominal | 72 | **50** | **22** |
| acetanilide, alias-free | shared | **not reached by N=108** | **84** | qualitative |
| glycol | nominal | 56 | **44** | **12** |
| glycol | shared | 128 | **96** | **32** |
| glycol, alias-free | shared | 128 | **84** | **44** |

The **6 points saved on butanol `nominal` reproduces the published figure
exactly** ("6 points at d=2"), on a rebuilt grid and a different floor
convention. The companion claim, "74 points at d=3", is **not reproduced**:
on the rebuilt ccssco grid neither mode comes within 0.1 of the `shared` floor
within the 420-point budget at all, so the quantity does not exist to be
compared. On the *other* d=3 molecule `sobol` saves 32-44 points.

### Does the advantage grow with `d`? No.

The earlier evidence said it did. Ordering the `shared`, `cv=1e-4` advantage:

    acetanilide d=2  -0.48   >   ccssco d=3  -0.077   >   glycol d=3  -0.065
      >   butanol d=2  -0.038   >   butane d=1  -0.013

The two `d=2` molecules sit at opposite ends. **The advantage tracks how hard
the surface is, not `d`**: it is largest where the `shared` fit is unstable at
small `N` (acetanilide's seed SD there is 0.85 kcal/mol) and smallest where
the surface is nearly a pure cosine (butane). Within one molecule the earlier
claim survives in the only form the data supports: butanol d=2 (-0.038) <
ccssco d=3 (-0.077), i.e. two molecules out of five.

### Honest caveats on this change

1. **At `d = 3` the advantage is not resolved.** 0.05-0.10 kcal/mol, below the
   0.12 reference noise floor of the d=3 grids. The case for the change rests
   on the *consistency* of the sign across d=1, d=2 and d=3 and on the
   resolved-at-d=2 cells, not on the d=3 cells alone.
2. **The guidelines were measured with gridded random.** The thesis's
   `2/4/6 * d * nmax` point counts, which every run prints, come from
   Hopkins's gridded random sampling. They are now printed for a run that
   samples differently by default. `grid-random` therefore stays documented
   and supported, and the fragment says why anyone reproducing Hopkins should
   select it.
3. **`sobol` does not reduce the seed-to-seed spread**; in several cells its SD
   is the larger of the two (acetanilide `shared`: 0.85 against 0.85; butane
   `shared` at `N=24`: 0.021 against 0.0045). It moves the mean, not the
   variance.
4. **A Sobol' sequence snapped to a finite grid wastes candidates**: 28
   (butane) to 22,328 (ccssco) duplicate draws to place the same nodes, 0.8-3.8
   per node. Candidate generation is free -- no reference calculation is ever
   repeated -- but it is a real difference in behaviour, and both modes do
   drain the grid exactly.
5. **It collides with pre-audit item 1's held-out stopping rule, and the
   coordinator has to pick one.** `driver.HeldOutSplit` derives the fairness
   of its reserve from the *exchangeability* of the draw order, which
   `grid-random` has and `sobol` does not; its own `note_for_mode` says so and
   the loop logs it as a warning. There is **no shipped clash today**, because
   the held-out stop is opt-in (`ActiveLoopSettings.heldout` defaults to
   `None`) -- but if that rule is promoted to the default stopping rule, the
   shipped pair becomes `assignment="systematic"` + `mode="sobol"`, which is
   exactly the combination it warns about. `assignment="hash"` is the
   documented i.i.d. alternative and should be promoted with it. Flagged in
   `HeldOutSplit`'s docstring, not changed: it is item 1's default, not item
   8's.

## Decision 2: `cv_tol`

### In the sparse regime 0.01 looks free

Mean difference `cv_tol - 1e-4` over the `N` ladder, `shared` mode, the
unseen molecules (negative favours the looser tolerance):

| study | mode | 0.01 | 0.05 | resolved adverse N points, 0.01 |
|---|---|---|---|---|
| acetanilide | grid-random | +0.0226 | -0.0990 | 0 of 8 |
| acetanilide | sobol | +0.0368 | +0.0670 | 0 of 8 |
| acetanilide, alias-free | grid-random | -0.0011 | -0.0394 | 0 of 8 |
| acetanilide, alias-free | sobol | +0.0355 | +0.1021 | 0 of 8 |
| glycol | grid-random | -0.0132 | -0.0294 | 0 of 11 |
| glycol | sobol | +0.0010 | +0.0060 | 0 of 11 |
| glycol, alias-free | grid-random | -0.0100 | -0.0125 | 0 of 11 |
| glycol, alias-free | sobol | +0.0044 | +0.0111 | 0 of 11 |

On this evidence alone `cv_tol = 0.01` "holds": the cost is between -0.013 and
+0.037 kcal/mol against floors of 0.65-1.14, and **not one adverse `N` point
is resolved**. It also cuts model churn, which is the reason it was proposed:
term-set switches along a curve fall from 8.3 to 6.0 (glycol `nominal`,
`grid-random`), 9.5 to 6.2 (butanol `nominal`), 9.9 to 7.3 (glycol `shared`).

### Two measurements say it does not hold

**(a) The held-out score.** At the largest `N` of each study -- the only place
where "does this term generalise?" can be asked -- `cv_tol = 1e-4` is better
on the nodes it was *not* trained on in **26 of 28 cells** (13 of 14 in the
shipped `shared` mode). Examples, `shared`, held-out RMSE:

| study | N | 1e-4 | 0.01 | 0.05 |
|---|---|---|---|---|
| butanol, sobol | 240 | **0.2774** | 0.3030 | 0.4210 |
| ccssco, sobol | 420 | **1.6238** | 1.6507 | 1.7221 |
| acetanilide, grid-random | 96 | **1.2325** | 1.3332 | 1.3004 |
| glycol, sobol | 420 | **0.6922** | 0.7111 | 0.7125 |
| butane, grid-random | 24 | **0.0310** | 0.0412 | 0.1162 |

The two exceptions are ties to the third decimal. So the terms a `1e-4`
tolerance admits are **not** overfitting: they improve predictions on points
the fit never saw. That answers the standing objection that "`1e-4` is
indefensible as a physical threshold, far below the reference method's own
accuracy" -- `cv_tol` is not a claim about physical accuracy. It is a
threshold on *cross-validated improvement*, and at `1e-4` the improvements it
admits are real out of sample.

**(b) The achievable floor.** The full-grid consistent `shared` fit, which is
the yardstick every other number in `reports/` is measured against:

| molecule | 1e-4 | 0.01 | 0.05 | columns at 1e-4 -> 0.01 |
|---|---|---|---|---|
| butane | **0.0092** | 0.0673 | 0.0732 | 19 -> 5 |
| butanol | **0.2158** | 0.2912 | 0.3923 | 53 -> 17 |
| ccssco | **1.5006** | 1.5395 | 1.6830 | 41 -> 31 |
| **acetanilide** | **0.7806** | **1.1367** | 0.9471 | 33 -> 19 |
| **glycol** | **0.6545** | **0.7088** | 0.7088 | 23 -> 9 |

`cv_tol = 0.01` costs **+0.356 on acetanilide and +0.054 on glycol** -- the two
unseen molecules, which is where the owner's criterion is evaluated -- and
discards 35-73% of the selected terms. Shipping it would lower the method's
ceiling on every molecule in the project.

A coherence check on the earlier work: the published claim that `cv_tol = 0.05`
costs **0.10-0.22 kcal/mol in `shared` mode** is reproduced exactly here as a
*full-grid* effect (+0.177 butanol, +0.182 ccssco). It is *not* what one sees
in the sparse regime (+0.006 to +0.102), because at sparse `N` the CV estimate
cannot resolve the terms the tolerance discards. The two numbers were never in
conflict; they are different estimands.

**Verdict: `cv_tol` stays at `1e-4`**, which the decision rule explicitly
allows ("Otherwise leave the defaults as they are and report why").

### What `0.01` does buy, measured, in case the owner wants it anyway

The full-grid fit over **10 random row permutations of the same points**
(see below): at `cv_tol = 0.01` the selected model becomes **unique** --
spread exactly 0.0000 on butanol, ccssco and glycol -- where at `1e-4` it is
not. The trade is explicit: `1e-4` is more accurate and order-dependent,
`0.01` is less accurate and reproducible. The data does not support buying
reproducibility at 0.05-0.36 kcal/mol, and there is a better way to buy it
(below).

## A finding that qualifies three published numbers

Found while exporting the item 7 grids (item 7, finding 15):
`fitting._fold_indices` permutes row **positions** with a fixed
`random_state`, so which point lands in which CV fold depends on the **row
order** of the training matrix. The greedy term search then selects a
different model, and a refit of the *identical set* of points reports a
different floor.

Full-grid consistent `shared` fit, same points, 10 random row permutations:

| molecule | published / as stored | mean over row orders | SD | spread | columns seen |
|---|---|---|---|---|---|
| butane | **0.0092** | 0.0146 | 0.0058 | 0.0140 | 11, 13, 19, 21 |
| butanol | **0.2158** | 0.2247 | 0.0054 | 0.0152 | 39-53 |
| ccssco | **1.5006** | 1.4992 | 0.0007 | 0.0018 | 41, 43 |
| acetanilide | 0.7806 | 0.8805 | 0.1050 | **0.3044** | 21-35 |
| glycol | 0.6545 | 0.6499 | 0.0059 | 0.0148 | 19-29 |

> ### FIXED for the floors, 2026-12-06 (audit finding 1)
>
> **The three consequences below are superseded, and the first one was also
> wrong.** The published floor is now the **basis minimum**
> (`gtfit.FLOOR_SETTINGS_OVERRIDES` carries `term_search="none"`; DESIGN
> 3.2a), which has no model selection for the positional CV folds to perturb.
> Measured over 10 row permutations of each grid in each of three design
> modes, it moves by **3.6e-15 to 1.5e-12** kcal/mol, against the 0.0018 to
> 0.3044 in the table above. So there is no distribution left to quote, and
> the floors are butane **0.0039**, butanol **0.2024**, ccssco **1.4986**,
> acetanilide **0.6591**, glycol **0.5991**. *(butane, butanol and ccssco
> moved again on 2026-12-08 from 0.0042 / 0.2085 / 1.4986 when the type-level
> `E_MM` sidecar became a single point at `geom_mm` — audit A-P1,
> `reports/changes/ap1_sidecar.md`. The two unseen grids are unchanged.)*
>
> **"The optimistic end of a distribution" was wrong as a generalisation.**
> Over 10 orders the stored order sits at the 20th percentile on butane,
> butanol and acetanilide — favourable, as claimed — but at the **70th on
> ccssco and the 80th on glycol**, i.e. *pessimistic* on two of the five. The
> direction was never systematic and the caveat should not have been written
> as if it were. It is removed rather than rewritten, because with a bound
> there is nothing for it to warn about.
>
> **What is NOT fixed: the shipped fitter.** `fitting._fold_indices` still
> partitions by row position and production still selects terms greedily, so
> every number in this fragment that is a *greedy* fit — which is all of them
> except the floors — still carries the effect. Keying folds on point identity
> is a separate item and is still not done.

Three consequences, all unfavourable *(as assessed at the time; see the box
above)*:

1. **Two of the three published reference floors sit at the optimistic end of
   their own distribution.** Butane's 0.0092 against a typical 0.0146 +-
   0.0058 (58% higher) and butanol's 0.2158 against 0.2247 +- 0.0054. They are
   not wrong -- they are exactly what the stored row order gives, and this
   study reproduces them to four decimals -- but they are **not** "the floor",
   they are *a* floor, and a report quoting them should say "at the stored row
   order". ccssco (1.5006 against 1.4992 +- 0.0007) is effectively stable.
2. **The acetanilide floor should be quoted as a distribution**, 0.88 +- 0.11,
   not as 0.7806. With 144 points, a badly conditioned `shared` design and the
   two defective nodes of item 7, its full-grid fit is genuinely unstable.
3. **The instability is largest exactly where the data is thinnest** (butane 36
   points, acetanilide 144), which is the regime the method is *for*.

**Recommended fix for the *fitter*, still not implemented: key the CV folds on
point identity** (the `(target)` tuple or `point_id`) rather than on row
position. That would make the selected model a function of the training *set*,
removing the instability at `cv_tol = 1e-4` without paying the 0.05-0.36
kcal/mol the looser tolerance costs. It is not done here because it changes the
fitted model on every molecule -- a decision for the owner, not a side effect of
item 8. *(It no longer "would move every published floor in `reports/`": the
floors are now independent of the fold split. That was the stated reason for
not doing it, and it has gone away.)*

## What got worse, or did not survive

1. **"`cv_tol = 0.01` is the recommendation" (DESIGN 5.1, `sampling.md`) does
   not survive.** It lands +0.054 and +0.356 kcal/mol *further from* the two
   unseen molecules' achievable floor on the full grid, and is worse out of
   sample in 26 of 28 cells. The shipped `1e-4` stays. *(Published as a cost
   "on the achievable floor"; a model-selection tolerance cannot move a bound
   that has no model selection — the floor is identical to six decimals at
   `1e-4`, `0.01` and `0.05`. The numbers are unchanged, the label is
   corrected.)*
2. **"The `sobol` advantage grows with `d`" does not survive** as a scaling
   law: the largest advantage of the five molecules is at `d = 2`
   (acetanilide, -0.48) and the smallest `d = 2` value (butanol, -0.038) is
   half the `d = 3` ones. The advantage tracks surface difficulty.
3. **"74 points saved at `d = 3`" is not reproduced.** On the rebuilt ccssco
   grid neither mode comes within 0.1 kcal/mol of the `shared` floor inside a
   420-point budget, so there is no crossing to compare. The quantity existed
   only on the superseded grid.
4. **Two of the three published reference floors are at the favourable end of a
   row-order distribution** (butane +58%, butanol +4% when averaged over row
   orders).
5. **`cv_tol` is an absolute tolerance on a scale-dependent quantity.** 0.01
   kcal/mol is more than the *entire* butane floor (0.0092) and 0.7% of the
   ccssco floor (1.5006). No single absolute value can be right for both; a
   tolerance relative to the current CV RMSE would be, and is not implemented.
6. **The `sobol` default makes the printed `2/4/6*d*nmax` guidelines
   off-label**: they were measured with gridded random. The number is still
   printed, now next to a different sampler.

## Reproduction

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python

# the main study: 7 configurations, 2 modes, 3 cv_tol, 2 design modes, 10 seeds
# (~25 min at 4 workers). Re-derives the published floors first and refuses to
# report a mismatch silently.
OMP_NUM_THREADS=1 $PY benchmarks/validation/defaults_study.py \
    --molecule all --seeds 10 --workers 4 --both-bases

# the decision rule, from the JSON: runs nothing
$PY benchmarks/validation/defaults_study.py --decide

# the row-order sensitivity of the full-grid fit (~15 min, single process)
$PY benchmarks/validation/defaults_study.py --molecule all --row-order \
    --shuffles 10

# figures, from the committed JSON only
$PY benchmarks/validation/figures_item8.py
```

Env: the dedicated `parametrizani2` clone of `ENV.md`; **nothing installed into
any env**. CPU only, `OMP_NUM_THREADS=1`, at most 4 worker processes. Seeds:
sampling seeds `0..9`, fit `random_state = 0`, row-order shuffles seeded
20261124.

Raw data: `reports/data/item8_defaults.json` (every curve, every seed's
summary), `reports/data/item8_defaults_decision.json` (the decision table,
including every adverse point with its standard error),
`reports/data/item8_defaults_row_order.json`. Figures:
`reports/figures/item8_convergence_{shared,nominal}.png`,
`item8_cv_tol.png`, `item8_row_order.png`.

Tests: `tests/test_item8_defaults.py` -- the shipped defaults are the ones this
fragment decides, the published floors reproduce, and the premise of the
`sobol` change (42 of 42 cells, no resolved adverse point) is asserted from the
recorded study rather than described. Suite after both items and the merge
with item 1: **829 passed, 2 skipped, 0 failed**.

Two test literals moved with the default, neither weakening its test:
`tests/test_cli.py`'s default-mode assertion (`"grid-random"` -> `"sobol"`,
the equality to the dataclass untouched) and
`tests/test_driver_heldout.py::test_the_reserve_is_a_fair_sample_of_the_torus`,
which built its sampler without naming a mode and so silently tested whatever
the default was; it now names `grid-random`, and
`test_a_systematic_reserve_is_not_fair_under_sobol` was added to measure the
other half.
