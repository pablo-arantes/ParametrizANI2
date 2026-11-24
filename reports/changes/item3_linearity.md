# Item 3 — is "points to beat GAFF2 are exactly linear in `d`" a measurement?

**No. It is an artifact of where the measurement was allowed to start, and
the quantity it is attributed to (`2*d*nmax`) does not predict it at all.**

**Status of the numbers.** Measured against the **single-start** ground-truth
grids at `butane 34bde6571ba856da…` (36 nodes), `butanol 60e979bd4e3f4ff5…`
(576) and `ccssco e53cbd1c08bca89c…` (5,832), with the grids' **index-level**
`E_MM` (`e_mm`). Agent H is rebuilding the grids multi-start and adding a
type-level `E_MM`; every number below must then be regenerated. The grid root
and the `E_MM` variant are single parameters (`--root`, `--e-mm-field`) and
both are stamped in each JSON. Regeneration is the three commands at the end.

The **structural** findings in §2 and §3 (the censoring, the rank and
conditioning at `N = 2*d*nmax`, and the hard cross-validation column cap) are
properties of the code and the sampling, not of the reference energies, and
do not depend on the rebuild. They are covered by tests.

**Env:** `/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python`
(Python 3.12.13, numpy 2.4.6, scipy 1.17.1). Nothing installed. CPU, ≤ 3
worker processes, seeds 0…19 throughout.

---

## 1. What was claimed, and why it could not have been measured

`SUMMARY.md` line 36:

> | **beats default GAFF2** | **20** | **30** | **exactly linear** (= `2*d*nmax`) |

and line 43–44, "`2*d*nmax` … already beats default GAFF2, at the very first
fit. **Confirmed.**"

In `benchmarks/validation/convergence.py`, `n_min = 2 * d * nmax` and the
sampling loop contains

```python
if len(chosen) < n_min:
    continue
```

so **`2*d*nmax` is the first `N` at which any fit is attempted**. The reported
crossing point and the study's own floor are the same number. The measurement
was censored from below and could only ever have reported "at or before
`2*d*nmax`"; two points that both equal a linear starting `N` cannot
demonstrate linearity. `validation.md` line 313 does say "(= `2*d*nmax`, the
first N fitted)", but §"What this establishes" point 3 then draws the
linearity conclusion from it anyway, and `SUMMARY.md` carries it unqualified.

## 2. What the fit at `N = 2*d*nmax` is actually doing

Measured over 20 `sobol` runs per cell, with both the shipped
forward-stepwise term search and a forced full-basis fit at the same points.

| molecule | d | N = 2·d·nmax | CV column cap | mode | parameter sets | full basis columns | **selected** columns, median (range) | cond (median) | forced full basis rank-deficient |
|---|---|---|---|---|---|---|---|---|---|
| `butane` | 1 | 10 | 8 | `nominal` | 1 | 11 | 5 (3-7) | 1.67 | **100%** |
| `butane` | 1 | 10 | 8 | `shared` | 3 | 31 | 5 (3-7) | 2.58 | **100%** |
| `butanol` | 2 | 20 | 16 | `nominal` | 2 | 21 | 9 (5-13) | 2.72 | **100%** |
| `butanol` | 2 | 20 | 16 | `shared` | 7 | **71** | 10 (5-13) | 52.1 | **100%** |
| `ccssco` | 3 | 30 | 24 | `nominal` | 3 | 31 | 11 (7-21) | 2.32 | **100%** |
| `ccssco` | 3 | 30 | 24 | `shared` | 5 | 51 | 13 (7-19) | 3.92 | **100%** |

Three facts, none of them previously reported:

1. **The full basis is underdetermined at `N = 2*d*nmax`, always, by exactly
   one degree of freedom in `nominal` mode.** The `nominal` basis is
   `1 + 2*nmax*d = 2*d*nmax + 1` columns — the `2*d*nmax` arithmetic counts
   the cos/sin pairs but **not the global energy offset**. A forced full-basis
   fit is rank-deficient in 100% of runs with rank exactly `N`, i.e. full row
   rank, and `solve_lls` returns the minimum-norm solution. In `shared` mode
   it is far worse: butanol has **7** parameter sets on its two central bonds,
   so 71 columns against 20 points.
2. **The fit that actually runs is not that object.** The forward-stepwise
   search selects a median of 5–13 columns, the design matrix is
   **full rank in 100% of runs**, and the condition number is 1.7–52. So the
   fit at `N = 2*d*nmax` is comfortably *over*determined in the model it
   chooses — the term search is what keeps it well posed, not the point count.
3. **5-fold cross-validation imposes a hard ceiling on the selectable model.**
   `fitting.cv_rmse` returns `inf` as soon as any fold's training set has
   fewer rows than the candidate has columns, so no model above
   `n - ceil(n/k)` columns can ever be selected: **16 columns at `N = 20`**,
   24 at `N = 30`. That is below the 21-column full `nominal` basis and far
   below the 71-column `shared` one. The full basis is therefore not merely
   underdetermined at `2*d*nmax` — it is **unreachable**. Asserted directly
   against `cv_rmse` in `tests/test_validation_linearity.py`.

## 3. A standalone finding, and a quantitative refutation of the guideline as
## this code operationalises it

> **`2*d*nmax` points cannot support the `2*d*nmax`-parameter model the
> guideline names — at any `d`, in either design mode, at any fold count.**

| | `d=1` | `d=2` | `d=3` |
|---|---|---|---|
| the thesis's hard minimum, `2*d*nmax` | **10** | **20** | **30** |
| N actually required for the full `gaff` basis to be *selectable*, `nominal` | **14** | **27** | **39** |
| … `shared` (the shipped default) | **39** | **89** | **64** |

This is not a footnote to §2. It is a previously unreported interaction
between model selection and the `2*d*nmax` guidance, and it bites in exactly
the sparse-sampling regime the method targets.

`parametrizani2.fitting.cv_rmse` scores a candidate model by k-fold CV and
returns `inf` as soon as **any** fold's training set has fewer rows than the
candidate has columns:

```python
for train, test in _fold_indices(n, settings):
    if train.size < A.shape[1]:
        return float("inf")
```

A candidate wider than `n - ceil(n/k)` columns can therefore **never be
selected**, however well it would fit. With the shipped `n_folds = 5` that
ceiling is **16 columns at `N = 20`** and **24 at `N = 30`**. And the `inf` is
indistinguishable from "scored badly": the forward search simply never
accepts the candidate, and **no diagnostic anywhere says the model was capped
rather than rejected on merit**.

### What it costs: the real minimum point count

| molecule | d | mode | full basis columns | N for the full basis to be **selectable**, k=5 | … at leave-one-out | 2·d·nmax | ratio |
|---|---|---|---|---|---|---|---|
| `butane` | 1 | `nominal` | 11 | **14** | 12 | 10 | 1.40× |
| `butane` | 1 | `shared` | 31 | **39** | 32 | 10 | 3.90× |
| `butanol` | 2 | `nominal` | 21 | **27** | 22 | 20 | 1.35× |
| `butanol` | 2 | `shared` | 71 | **89** | 72 | 20 | 4.45× |
| `ccssco` | 3 | `nominal` | 31 | **39** | 32 | 30 | 1.30× |
| `ccssco` | 3 | `shared` | 51 | **64** | 52 | 30 | 2.13× |

**`2*d*nmax` points cannot support the `2*d*nmax`-parameter model the
guideline names — at any `d`, in either design mode, at any fold count.**
Under 5-fold CV the full `gaff` basis becomes selectable only at roughly
`1.25 ×` its column count, i.e. `1.25 × (2*d*nmax + 1)` in `nominal` mode and
2–4× `2*d*nmax` in `shared` mode. Even leave-one-out, which maximises the
reachable width at `n - 1`, cannot bring the floor down to `2*d*nmax`.

### Is it binding in practice? Measured, not assumed

At `N = 2*d*nmax` the forward search selects 5–13 columns (§2), comfortably
under caps of 8–24, so at those `N` the binding constraint is **`cv_tol`, not
the ceiling**. The ceiling is a latent hazard there, not an observed one —
with one exception: in `shared` mode at high fold counts, runs do reach it
(butane at `k = 10` and leave-one-out, butanol at leave-one-out).

### Should `n_folds` scale with `N`? No — and that is the surprise

The obvious fix for the ceiling is more folds, which widens the training
sets. It is the wrong fix. Same points, same search, only `n_folds` changed;
20 runs at `N = 2*d*nmax`, median RMSE against the full grid:

| cell | k=3 | **k=5 (shipped)** | k=10 | leave-one-out |
|---|---|---|---|---|
| butane `nominal` | 0.0783 | **0.0764** | 0.0796 | 0.0796 |
| butane `shared` | 0.0799 | 0.0852 | 0.0819 | **0.0819** |
| butanol `nominal` | 0.7130 | **0.5624** | 0.5931 | 0.5652 |
| butanol `shared` | 0.6779 | **0.6203** | 0.7614 | 0.8251 |
| ccssco `nominal` | 3.4440 | **2.9110** | 3.3245 | 3.5688 |
| ccssco `shared` | 3.4901 | **3.0710** | 3.4462 | 3.6345 |

`k = 5` is best or within 0.003 of best in **all six cells**. Leave-one-out is
**0.20–0.66 kcal/mol worse** in three cells, indistinguishable in three, and
**never better**. `k = 3` is worse than `k = 5` in four of six. The mechanism
is visible in the selected models: leave-one-out takes a median of 15 columns
on ccssco `nominal` against 11 at `k = 5`, maximum 25 — its single-point test
sets make the score noisy and the forward search over-selects.

**So: do not scale `n_folds` with `N`.** Three recommendations instead:

1. **Document the real minimum.** If the user wants the full periodicity set
   to be *reachable*, the floor is `~1.25 × n_columns` under the shipped
   `n_folds = 5`, not `2*d*nmax`. For the shipped `shared` mode on butanol
   that is **89 points**, 4.45× the quoted guideline.
2. **Report the rejection reason.** `cv_rmse` returning `inf` for
   "too few points per fold" should be distinguishable from a genuinely bad
   score, and `FitResult` should say when the selected model was ceiling-
   limited. There is currently no way for a user to tell.
3. **Leave `n_folds = 5`.** It is accidentally near-optimal, and raising it
   to lift the ceiling makes the surface worse.

## 4. The crossing point, uncensored

Same experiment with `n_min` lowered to the genuine floor — the smallest `N`
at which a one-term model can be cross-validated at all, which is **4** — and
batch 1 so the crossing point is resolved to a single point. 20 runs per cell.

### The shipped `gaff` basis `{1,2,3,4,6}` (`nmax = 5`)

| molecule | d | 2·d·nmax | mode | sampling | **median** | IQR | min | max | never | runs below 2·d·nmax |
|---|---|---|---|---|---|---|---|---|---|---|
| `butane` | 1 | 10 | `nominal` | `sobol` | **12.0** | 10-13 | 8 | 14 | 0% | 4/20 |
| `butane` | 1 | 10 | `nominal` | `grid-random` | 12.0 | 10-13 | 9 | 14 | 0% | 4/20 |
| `butane` | 1 | 10 | `shared` | `sobol` | 12.0 | 11-13 | 8 | 15 | 0% | 2/20 |
| `butane` | 1 | 10 | `shared` | `grid-random` | 13.0 | 11-14 | 9 | 16 | 0% | 2/20 |
| `butanol` | 2 | 20 | `nominal` | `sobol` | **14.5** | 13-18 | 10 | 23 | 0% | **18/20** |
| `butanol` | 2 | 20 | `nominal` | `grid-random` | 17.0 | 14-18 | 7 | 23 | 0% | 17/20 |
| `butanol` | 2 | 20 | `shared` | `sobol` | 16.0 | 13-18 | 10 | 24 | 0% | 16/20 |
| `butanol` | 2 | 20 | `shared` | `grid-random` | 18.0 | 16-20 | 7 | 23 | 0% | 13/20 |
| `ccssco` | 3 | 30 | `nominal` | `sobol` | **21.0** | 18-24 | 11 | 33 | 0% | **17/20** |
| `ccssco` | 3 | 30 | `nominal` | `grid-random` | 21.5 | 16-28 | 10 | 38 | 0% | 16/20 |
| `ccssco` | 3 | 30 | `shared` | `sobol` | 21.0 | 18-25 | 11 | 33 | 0% | 16/20 |
| `ccssco` | 3 | 30 | `shared` | `grid-random` | 22.0 | 15-27 | 10 | 32 | 0% | 18/20 |

Every run crosses in every cell, so nothing here is censored from above either.

### The reduced term sets — the decisive test

If the crossing point were governed by `2*d*nmax`, reducing `nmax` from 5 to 3
(a 40% cut in `2*d*nmax`) would cut the crossing point by ~40%. It does not
move it at all:

| molecule | d | `gaff` (nmax 5): 2·d·nmax → median | `{1,2,3}` (nmax 3): 2·d·nmax → median |
|---|---|---|---|
| `butane` | 1 | 10 → **12.0** | 6 → **13.0** |
| `butanol` | 2 | 20 → **14.5** | 12 → **13.0** |
| `ccssco` | 3 | 30 → **21.0** | 18 → **20.5** |

(`nominal`, `sobol`, medians of 20.) The crossing point is **insensitive to
`nmax`** over this range — it even rises slightly at `d = 1`. `2*d*nmax` is
therefore not the quantity that sets it, and the agreement at `d = 2` and
`d = 3` in the published study was the floor, not the physics.

It is not insensitive to the term set being *too small*: a single fixed `n = 3`
term (`n3fixed`, `2*d*nmax` = 2/4/6) **never** beats default GAFF2 on butane
`nominal` (0/20), never on ccssco in either mode (0/20), and needs a median of
21 (`nominal`) or 51 (`shared`) points on butanol — i.e. 2–3× more than the
full basis needs. So term richness matters; the particular arithmetic
`2*d*nmax` does not.

### What the scaling actually looks like

| criterion (`nominal`, `sobol`) | `d=1` | `d=2` | `d=3` | `d=1 → d=3` | linear would be |
|---|---|---|---|---|---|
| **published** "beats default GAFF2" | (not reported) | 20 | 30 | — | — |
| **measured** median, `n_min = 4` | **12.0** | **14.5** | **21.0** | **1.75×** | 3× |
| measured IQR | 10-13 | 13-18 | 18-24 | | |
| measured minimum over 20 runs | 8 | 10 | 11 | 1.4× | 3× |

Three points, three molecules, and the growth is **clearly sublinear** — 1.75×
from `d = 1` to `d = 3` where linear requires 3×. But see §4: the three points
also cross three *different* thresholds, so even this sublinear growth cannot
be attributed to `d` alone. The honest statement is a bound, not a law.

## 4. The bar is a different bar at each `d` — and it is not vacuous

| molecule | d | default GAFF2 RMSE (**the bar**) | full-grid floor, `nominal` | headroom | zero-correction (`E_MM` alone) | zeroing alone beats GAFF2? |
|---|---|---|---|---|---|---|
| `butane` | 1 | **0.0705** | 0.0166 | 0.054 | 1.0645 | **no** |
| `butanol` | 2 | **0.7538** | 0.3951 | 0.359 | 1.5831 | **no** |
| `ccssco` | 3 | **3.1982** | 1.8302 | 1.368 | 3.9522 | **no** |

The bar spans **45×** across the three molecules. "N to beat default GAFF2" at
`d = 1, 2, 3` is therefore not one quantity measured at three values of `d`;
it is three different thresholds on three different molecules, and any number
attached to it must be quoted next to its bar. (That the bar rises with `d`
here is a property of which molecules were chosen — GAFF2 happens to be nearly
perfect on butane — not of `d`.)

The control matters: if `E_MM` alone (every driven torsion zeroed, nothing
fitted) already beat default GAFF2, crossing the bar would say nothing. It
does not, on any of the three molecules, by a factor of 1.2–15. **The bar is
real.** Asserted as a test.

One consequence worth recording: the *other* published criterion, "within 0.1
kcal/mol of the full-grid fit", is **meaningless at `d = 1`**, because 0.1 is
nearly twice butane's entire headroom (0.054). It is met at a median of
`N = 4.5` — the very first fit — i.e. *before* the fit beats GAFF2 (12.0).
The two criteria invert at `d = 1`, so the published 26 → 145 (5.6×) scaling
cannot be extended to a third point either.

## 5. Old → new

| report | quantity | old | new | reason |
|---|---|---|---|---|
| SUMMARY.md | butanol `d=2`, N to beat default GAFF2 | 20 | **median 14.5, IQR 13-18, range 8-23 over 20 runs** | 20 was the study's own `n_min`; re-measured from `n_min = 4` |
| SUMMARY.md | ccssco `d=3`, N to beat default GAFF2 | 30 | **median 21.0, IQR 18-24, range 11-33** | same |
| SUMMARY.md | butane `d=1`, N to beat default GAFF2 | not reported | **median 12.0, IQR 10-13, range 8-14** | a third point, so a scaling statement has three |
| SUMMARY.md | scaling of that count | "**exactly linear** (= `2*d*nmax`)" | **not established; measured growth is 1.75× from `d=1` to `d=3`, where linear is 3×** | `2*d*nmax` does not predict it (§3), and the three points cross different bars (§4) |
| SUMMARY.md | "`2*d*nmax` … already beats default GAFF2, at the very first fit. **Confirmed.**" | Confirmed | **confirmed as an upper bound only** | it is confirmed that `2*d*nmax` suffices; it is not confirmed that `2*d*nmax` is *needed* — 16-18 of 20 runs cross earlier at `d = 2` and `d = 3` |
| SUMMARY.md | within 0.1 of the floor, `nominal` | 26 / 145 | 24.0 / 118.0 — **but `d=3` is censored at `n_max = 150` with 45% never reaching it**, so the published 145.5 is the better estimate | the re-measurement was not run far enough for this criterion; reported, not quoted |
| SUMMARY.md | within 0.1 of the floor, `shared` | 60 / 258 | 58.5 / **never within 150 points (20/20)** | same; `d=3` `shared` is censored |
| validation.md §3 table (line ~362) | "beats GAFF2 (sobol, nominal) 20 / 30, ratio **1.50**, linear would be 1.50" | stated | **14.5 / 21.0, ratio 1.45, and 12.0 at `d=1`** | the old row compared two copies of `n_min` |
| validation.md line 313 | "ccssco GAFF point, median 30 (= `2*d*nmax`, the first N fitted), **confirmed**" | confirmed | **median 21.0 when the floor is removed** | the parenthetical was correct and the verdict did not follow from it |
| validation.md line 354 | "`2*d*nmax` (20 / 30) is enough … the median run beats it *at the very first fit*" | stated | keep, but it is a statement about the floor, not about the requirement | §1 |
| — | rank and conditioning at `N = 2*d*nmax` | not reported | **forced full basis rank-deficient in 100% of runs, rank exactly `N`; selected model 5-13 columns, full rank, cond 1.7-52** | new |
| — | CV column cap | not reported | **`n - ceil(n/k)` = 16 at `N=20`, 24 at `N=30`** | new; the full basis is unreachable, not merely underdetermined |
| — | zero-correction control | not reported | **1.0645 / 1.5831 / 3.9522 vs bars of 0.0705 / 0.7538 / 3.1982 — does not beat GAFF2** | new; shows the bar is not vacuous |

Figure: `reports/figures/crossing_distribution.png`.

## 6. What got worse, or did not survive

* **The headline linearity claim does not survive.** It was not a measurement.
* **`2*d*nmax` has no predictive value for the crossing point** over the range
  tested: cutting `nmax` from 5 to 3 moves the median by −1.5 to +1.0 points
  while `2*d*nmax` moves by 40%.
* **`d = 1` crosses *above* `2*d*nmax`, not below.** butane's median is 12
  against a floor of 10, and only 4 of 20 runs cross before 10. So
  `2*d*nmax` is not even a reliable upper bound at `d = 1` — had the published
  study included butane, it would have failed there, which is worth noting
  because `d = 1` is the regression case the project treats as settled.
* **My re-measurement of the *other* criterion is worse than the published
  one.** I capped `n_max` at 150 for ccssco, and 45% of `nominal` runs and
  100% of `shared` runs never came within 0.1 of the floor inside that
  budget, so my medians (118.0 / none) are survivor-biased and the published
  145.5 / 258 remain the better numbers. My `n_within_full` for `d = 3`
  should **not** be quoted; the regeneration command below raises `--n-max`.
* **The `n3fixed` control is weaker than I expected as a diagnostic**: it
  fails outright (0/20 crossings) on two of the three molecules, so it bounds
  the crossing point from below only on butanol. It is reported because a
  100% failure is itself informative, not because it scales.
* **A residual confound I cannot remove with these three molecules**: `d`, the
  molecule, and the height of the GAFF2 bar all change together. Three
  molecules, one per `d`, cannot separate them. Any scaling claim needs at
  least two molecules at the same `d`.

## 7. Exact replacement wording

### `SUMMARY.md`, lines 32–54 — replace the whole section with

> ## Point counts versus the thesis guidelines
>
> | criterion | `d=1` | `d=2` | `d=3` | scaling |
> |---|---|---|---|---|
> | **beats default GAFF2**, median of 20 runs | **12** | **14.5** | **21** | **sublinear: 1.75× from `d=1` to `d=3`** |
> | &nbsp;&nbsp;IQR / full range | 10-13 / 8-14 | 13-18 / 10-23 | 18-24 / 11-33 | |
> | &nbsp;&nbsp;default GAFF2 RMSE being beaten (kcal/mol) | 0.071 | 0.754 | 3.198 | — |
> | within 0.1 of the full-grid fit, `nominal` | n/a | 26 | 145 | 5.6× |
> | within 0.1 of the full-grid fit, `shared` | n/a | 60 | 258 | 4.3× |
> | full relaxed grid, for comparison | 36 | 576 | 5,832 | 10.1× |
>
> (20 independent runs per configuration, `sobol`, fitting from `N = 4`;
> `grid-random` is 0-20% worse. The "within 0.1" criterion is not meaningful
> at `d = 1`: 0.1 kcal/mol is nearly twice butane's entire headroom between
> default GAFF2 and the full-grid fit, and the criterion is satisfied at the
> first fit, *before* GAFF2 is beaten.)
>
> **The earlier headline, "exactly linear (= `2*d*nmax`)", was an artifact and
> is withdrawn.** The two numbers it rested on, 20 at `d=2` and 30 at `d=3`,
> are identically `2*d*nmax`, which is also the first `N` at which the
> convergence study fits anything — so the crossing point was censored from
> below and could not have been observed earlier than the value reported. Two
> such numbers cannot demonstrate linearity. Re-measured from the genuine
> floor of `N = 4`, the crossing happens at a **median of 14.5 (`d=2`) and 21
> (`d=3`)**, i.e. **below `2*d*nmax` in 18/20 and 17/20 runs**, and at a
> median of **12 at `d=1`, which is *above* its `2*d*nmax` of 10**.
>
> Two further reasons the count cannot carry a scaling law as stated:
>
> * **`2*d*nmax` does not predict it.** Cutting the periodicity set from
>   `{1,2,3,4,6}` to `{1,2,3}` cuts `2*d*nmax` by 40% and moves the measured
>   crossing point by between −1.5 and +1.0 points (12.0→13.0, 14.5→13.0,
>   21.0→20.5). A single fixed `n=3` term *does* fail — never beating GAFF2 on
>   butane or ccssco — so term richness matters, but not through this formula.
> * **The bar is a different bar at each `d`.** Default GAFF2 is 45× better on
>   butane (0.071) than on ccssco (3.198), so the three counts cross three
>   different thresholds on three different molecules. `d`, the molecule and
>   the bar height all vary together, and three molecules — one per `d` —
>   cannot separate them.
>
> **What *is* established.** `2*d*nmax` is a sufficient budget to beat default
> GAFF2: 160/160 runs beat it by `4*d*nmax`, and no run in 240 needed more
> than 38 points at any `d`. It is **not** a necessary budget, and it is not a
> scaling law. The point count to *match* the full-grid fit is separately and
> clearly superlinear (4-6× from `d=2` to `d=3`), and the 17-40× saving over a
> full relaxed scan is real either way. **Report the two counts separately,
> with the bar quoted next to the first, and as distributions rather than
> single numbers.**
>
> One mechanical note for anyone reading the point counts as parameter counts:
> at `N = 2*d*nmax` the **full** `nominal` basis has `2*d*nmax + 1` columns —
> the formula counts the cos/sin pairs but not the global energy offset — so a
> forced full-basis fit there is rank-deficient in 100% of runs. The fit that
> actually runs selects 5-13 columns and is full rank with a condition number
> of 1.7-52. In `shared` mode the full basis is 71 columns on butanol against
> 20 points. And 5-fold cross-validation can never *select* a model wider than
> `n - ceil(n/k)` columns (16 at `N=20`), so the full basis at `2*d*nmax` is
> unreachable rather than merely underdetermined.

### `validation.md` line ~313, the ccssco GAFF-point row — replace with

> | ccssco GAFF point | N = 33 | median **21.0** (IQR 18-24) when fitting starts at `N=4`; the published "median 30" was `2*d*nmax`, the **first N fitted**, so it was a floor, not a measurement | **not confirmed as a requirement; confirmed as a sufficient budget** |

### `validation.md` §"What this establishes", point 2 — replace with

> **2. The thesis's point-count guidelines are confirmed as *sufficient*
> budgets and are not confirmed as requirements.** `2*d*nmax` (20 / 30) is
> enough to beat default GAFF2, and by `4*d*nmax` every one of 160 runs beats
> it. But the convergence study's `n_min` *is* `2*d*nmax`, so "the median run
> beats it at the very first fit" is a statement about where the study starts,
> not about where the crossing is. Re-measured from `N = 4`
> (`benchmarks/validation/linearity.py`), the median crossing is 14.5 at
> `d = 2` and 21 at `d = 3`, with 18/20 and 17/20 runs crossing *before*
> `2*d*nmax`, and 12 at `d = 1`, which is *after* its `2*d*nmax` of 10.

### `validation.md` §"What this establishes", point 3 — replace the table with

> | criterion | `d=1` | `d=2` | `d=3` | `d=1→d=3` | linear would be | full grid is |
> |---|---|---|---|---|---|---|
> | beats GAFF2, median, `n_min=4` (sobol, nominal) | 12.0 | 14.5 | 21.0 | **1.75** | 3.00 | 162 |
> | &nbsp;&nbsp;the bar being crossed, kcal/mol | 0.071 | 0.754 | 3.198 | | | |
> | within 0.1 of the floor (sobol, nominal) | n/a | 26 | 145.5 | — | — | — |
> | within 0.1 of the floor (sobol, shared) | n/a | 60 | 258 | — | — | — |
>
> Beating default GAFF costs a number of points that grows **sublinearly** in
> `d` — 1.75× from `d=1` to `d=3` where linear requires 3× — and that is a
> bound rather than a law, because the three molecules also present three
> different bars (45× apart) and `2*d*nmax` has no predictive value for the
> count (cutting `nmax` from 5 to 3 moves it by ≤ 1.5 points). Matching the
> full-grid fit to 0.1 kcal/mol costs 4-6× more going from `d=2` to `d=3`,
> which is clearly superlinear.

## 8. Reproduce

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python

$PY benchmarks/validation/linearity.py --molecule butane  --runs 20 \
      --n-max 36  --workers 3 --json reports/data/linearity_butane.json
$PY benchmarks/validation/linearity.py --molecule butanol --runs 20 \
      --n-max 120 --workers 3 --json reports/data/linearity_butanol.json
$PY benchmarks/validation/linearity.py --molecule ccssco  --runs 20 \
      --n-max 150 --workers 3 --json reports/data/linearity_ccssco.json

$PY benchmarks/validation/figures_preaudit.py --only item3
$PY benchmarks/validation/preaudit_tables.py --item 3
```

`--n-min` defaults to `genuine_n_min()` = 4 and `--batch` to 1. For the
rebuilt grids add `--root <dir>`; for the type-level `E_MM` add
`--e-mm-field e_mm_types`. **To quote the "within 0.1 of the floor" criterion
at `d = 3`, raise `--n-max` to at least 400** — at 150 it is censored (45% of
`nominal` and 100% of `shared` runs never reach it) and must not be quoted.
`butane`'s `--n-max 36` is the whole 10-degree grid, so that cell cannot be
extended without a finer butane grid.

Wall time: 1 min (butane), 8 min (butanol), 36 min (ccssco), ≤ 3 workers.

**Raw data:** `reports/data/linearity_{butane,butanol,ccssco}.json` — carries
the per-run curves (`n`, `rmse`, `rank`, `rank_deficient`, `n_terms`) for
every cell, so a different threshold or tolerance can be applied without
recomputing.
**Tests:** `tests/test_validation_linearity.py` (16 tests — `n_min` equals the
published crossing point; `convergence.run_one` can never report an `N` below
its own `n_min`; the CV column cap formula and its enforcement asserted
against `fitting.cv_rmse` itself; the full `gaff` basis does not fit in
`2*d*nmax` points at any `d`; `genuine_n_min() == 4`; the zero-correction
control does not beat GAFF2; the bar differs per molecule). Full suite:
**621 passed, 20 skipped** (was 571 passed, 20 skipped); nothing weakened or
deleted.
