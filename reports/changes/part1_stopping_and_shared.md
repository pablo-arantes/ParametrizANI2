# Part 1 — the stopping rule (item 1) and the `nominal`/`shared` gap (item 2)

**Headline, both items in one sentence.** The held-out stop **fires at
`d = 3`, in 8 of 8 runs**, where the rule DESIGN section 5 specifies fires
**0 of 8** on the same grid and the same draw sequences — and because its
points are *computed* points it works in `shared` design mode, which makes
`d = 3` checkable and dissolves the DESIGN 5.2 obstruction by construction
rather than by argument.

**What got worse or did not survive, stated up front** (details in §7):

* The held-out rule's own **`d = 3` margin is not resolved.** It stops
  +0.120 kcal/mol above the `nominal` floor, and the `d = 3` reference noise
  floor is ~0.1248 kcal/mol RMS. That number is *at* the noise and must not
  be read as agreement.
* At `d = 3` the `shared` fit **never comes within 0.1 kcal/mol of its
  floor** at any N up to 480. The stop's +0.274 gap is therefore mostly
  unreachable accuracy, not a premature stop — but it is still a +0.274 gap.
* The **fixed budget per free parameter does not work as a single number.**
  The measured factor runs from 0.8 to 9.3 depending on `d` and design mode,
  because `n_free_params` in `shared` mode is set by the molecule's torsion
  inventory and is *not monotone in `d`* (butanol 71 columns at `d = 2`,
  ccssco 51 at `d = 3`). Expressing the budget per parameter is still right
  for *identifiability*; it is wrong for *coverage*. Shipped as a labelled
  compromise, not as a law.
* **At `d = 1` the held-out rule cannot fire at the shipped settings**, and
  that is a property of the benchmark: the butane grid is 36 nodes, so a 1/6
  reserve is 6 points against `min_heldout = 30`. With the reserve shrunk to
  fit it fires, at N = 25–33 of the 36 available, i.e. saving almost
  nothing. `d = 1` is not a usable test bed for a stopping rule.
* **My own first version of the rule was wrong**, in two ways that only
  measurement exposed (§3). Both are fixed and pinned by tests. The
  intermediate numbers are kept here rather than deleted.
* The **old `corr_change` numbers are confirmed, not improved**: it still
  never fires at `d = 3` on the rebuilt grid, at the shipped `cv_tol`.

Env: `parametrizani2`, CPU, fixed seeds. Suite **769 passed, 1 skipped, 0
failed** (743 + 26 before the grid tests; see §8). No test was weakened,
skipped or deleted.

---

## 1. What the numbers are measured against

Everything below is measured against the **consistent reference
configuration** — type-level zeroing plus the type-level instance list, with
geometries attached so the instance keying is verified geometrically and not
positionally:

```python
gtfit.consistent_full_grid_fit(
    load_ground_truth(name, zeroing="type", with_geometries=True),
    cached_only(name),
)
```

| molecule | d | grid | GAFF2 | floor `nominal` | floor `shared` |
|---|---|---|---|---|---|
| `butane` | 1 | 36 nodes, 10 deg | 0.0693 | 0.0267 | **0.0092** |
| `butanol` | 2 | 576 nodes, 15 deg | 0.7615 | 0.3567 | **0.2158** |
| `ccssco` | 3 | 5,832 nodes, 20 deg | 2.6769 | 1.7546 | **1.5006** |

All three reproduce `CHANGES_PRE_AUDIT` section 2 exactly, and
`tests/test_validation_heldout.py` pins them — including the fact that the
driver's new `shared` path gives the same number as the report-side helper,
so the loop is not converging on a model the reports never measured.

**One trap found while pinning them.** The floors were measured at
`FitSettings`'s shipped `cv_tol = 1e-4`. At `cv_tol = 0.01` the same
configuration reads **1.5395 on ccssco**, 0.039 higher, purely from which
terms the greedy search keeps. Any comparison against a published floor has
to be made at the same `cv_tol`; that is model selection, not a bug, and it
is now stated in the test's docstring.

---

## 2. Item 1 — the held-out stop

### 2.1 Why the specified rule had to be replaced

| | measured |
|---|---|
| fires at `d = 3` (old grid, every `cv_tol`, to 360 points) | **0 / 8** |
| fires at `d = 3` (**rebuilt** grid, shipped `cv_tol = 1e-4`, to 480 points) | **0 / 8** |
| `d = 2`, old grid, `cv_tol = 1e-4` | 10/10, median N = 208 |
| `d = 2` decided at the third decimal | missed by **0.0003** on the superseded grid, fires on the rebuilt one |
| `max` vs `median` `corr_statistic` (DESIGN 5.1) | distinction **vanishes** on a clean reference |

The cause is that the metric watches the **model**, not the data: it asks
whether the fitted surface stopped moving, and a greedy term search moves it
discontinuously for as long as points keep arriving. A held-out set asks the
question a user actually has — *does this fit predict energies at points it
has never seen?*

### 2.2 The rule, and every setting with its justification

`parametrizani2.driver.HeldOutSettings`. Shipped values and why:

| setting | default | justification |
|---|---|---|
| `fraction` | `1/6` (16.67%) | inside the 15–20% band; realised as `period = round(1/fraction)` so the achieved value is exact and recorded, not assumed |
| `assignment` | `"systematic"` | one point in every `period` consecutive draws, seeded phase. The realised fraction is within `1/N` of target at **every** N. The i.i.d. alternative (`"hash"`) has a binomial reserve: at N = 30 its size has sd 2.0, ~40% of its mean, and some seeds reserve 1–2 points. Measured and pinned in `test_hash_split_reserve_size_is_binomial_and_that_is_why_it_is_not_default` |
| `tol_kcal` | 0.01 | matches `ConvergenceSettings.cv_tol_kcal` and the Phase-3 recommended `FitSettings.cv_tol`; 0.005 changed nothing measurable (identical stop-N at `d = 3`) |
| `window` | **8** | `k = 5` is what DESIGN section 5 specifies and was tried first; 8 is measurably better and 12 is not better than 8 (§2.5) |
| `min_heldout` = `max_heldout` | **30** | the criterion becomes eligible exactly when the reserve is **complete and frozen**, so every comparison in the window is on *identical* points (§3.2). 30 is the knee at `d = 3` (§2.5) |
| `offset` | `"train"` | the arbitrary additive constant comes from the **training** residuals, so not one number in the score was estimated on held-out data. `"heldout"` mean-centres on the reserve, is directly comparable to a full-grid RMSE, and is biased low by `sqrt(1 - 1/h)`; both are recorded in every run |
| `point_budget_factor` | `None` (recommended **4.0**) | §5 |

The split is a pure function of `(seed, assignment, fraction)` and the
point's `point_id`, which `ActiveLoop` assigns in draw order. So it is
reproducible, **independent of `batch_size`**, and survives a resume with no
extra state.

### 2.3 Is the reserve a fair sample of the torus?

This decides whether the stop means anything: a reserve drawn from one corner
of the torus would plateau as soon as the fit was locally right there.

**The argument.** `grid-random` — the shipped sampler — draws without
replacement from a *uniform random permutation of the grid nodes*, so the
draw order is exchangeable with respect to position on the torus. Every
`period`-th element of a uniform random permutation is therefore a **uniform
random subset of the nodes**. `continuous-random` gives the same by
independence. `sobol` does **not**: its order is low-discrepancy by
construction, so a systematic subsequence of it is a systematic sample of a
structured sequence. `HeldOutSplit.note_for_mode("sobol")` returns a note
saying so rather than letting the caller assume otherwise.

**The check, not the argument.** Two independent measurements.

1. *Spatial.* Pooling 120 seeds of `d = 2` draws, the reserve's occupancy of
   the 16 cells of a 4x4 coarse partition of the torus has
   **chi-square 15 dof well under the 99.9% point of 37.7**
   (`test_the_reserve_is_a_fair_sample_of_the_torus`). A clumped reserve gives
   a chi-square in the hundreds.
2. *Functional, which is the one that matters.* The held-out RMSE is only
   useful if it is an unbiased estimate of the full-grid RMSE of the same fit.
   Measured directly, pooled over every refit of every run:

   `ccssco` (`d = 3`), held-out RMSE minus full-grid RMSE of the same fit:

   | reserve size `h` | n | bias (`nominal`) | sd | bias (`shared`) | sd |
   |---|---|---|---|---|---|
   | 2–5 | 64 | **−0.431** | 1.266 | **−0.482** | 1.261 |
   | 6–7 | 32 | −0.185 | 0.857 | +0.161 | 1.341 |
   | 8–11 | 64 | −0.380 | 0.424 | −0.200 | 0.785 |
   | 12–19 | 128 | −0.239 | 0.397 | −0.045 | 1.077 |
   | **20–30** | 275/279 | **−0.021** | 0.371 | **+0.077** | 0.657 |

   The estimator is **biased low by 0.43–0.48 kcal/mol at `h = 2–5`** and
   essentially unbiased at the shipped reserve size. That bias is not a
   curiosity: it is what broke the first version of this rule (§3.1), and it
   is the measured reason `min_heldout` is 30 and not 8.

### 2.4 The reserve never reaches the fit

Asserted three ways, deliberately redundantly, because a leak would make the
held-out RMSE an in-sample number and the rule would be certifying itself.

1. **Structurally, on every refit.** `driver.assert_no_leak` is called inside
   `ActiveLoop._refit_and_test` — the single place a fit is produced — and
   raises `HeldOutLeak` if the ids overlap, if a training id is duplicated, or
   if `FitResult.n_points` exceeds the number of *usable* training points.
2. **By substitution.** Replace every held-out energy with garbage
   (`e_ref = 5e5`, `e_mm = -2e5`) and the fitted parameters are
   **bit-identical** — `pk` and `phase` compared with `==`, not `approx` —
   both on a synthetic surface and on a real `shared` butanol fit
   (`test_poisoning_the_reserve_does_not_move_a_real_shared_fit`). The poison
   *is* visible on the reserve's own score, which is the control.
3. **End to end.** `DriverResult.heldout_point_ids` reports the reserve, so
   the claim is auditable from the result rather than taken on trust.

### 2.5 How the defaults were chosen — every variant, including the bad ones

8 seeds per cell, same draw sequences across variants, `cv_tol = 0.01`,
fits starting at `N = 2d + 4` so nothing is censored from below. "at 1st
elig." counts runs that stopped at the first N where the criterion was
*allowed* to fire — those are censoring, not convergence.

**First sweep — growing vs frozen reserve, and `min_heldout`.**

| variant | mode | fires | stop N, med [IQR] | gap to floor, med [min,max] | at 1st elig. |
|---|---|---|---|---|---|
| growing / h8 / k5 | butanol `nom` | 8/8 | 65 [63–68] | +0.080 [+0.040,+0.124] | 1/8 |
| growing / h8 / k5 | butanol `sha` | 8/8 | 70 [63–74] | +0.203 [+0.165,+0.299] | 1/8 |
| frozen20 / h20 / k8 | butanol `nom` | 8/8 | 142 [136–154] | +0.020 [+0.013,+0.051] | 3/8 |
| frozen20 / h20 / k8 | butanol `sha` | 8/8 | 142 [138–153] | +0.096 [+0.071,+0.191] | 1/8 |
| growing / h8 / k5 | ccssco `nom` | 8/8 | 74 [67–80] | +0.459 [+0.276,+1.021] | 0/8 |
| growing / h8 / k5 | ccssco `sha` | 8/8 | 73 [67–80] | +0.829 [+0.584,+1.388] | 0/8 |
| frozen20 / h20 / k8 | ccssco `nom` | 8/8 | 178 [157–191] | +0.215 [+0.128,+0.270] | 1/8 |
| frozen20 / h20 / k8 | ccssco `sha` | 8/8 | 174 [152–208] | +0.334 [+0.220,+1.115] | 2/8 |

**Second sweep — `min_heldout == max_heldout`, so the test is fully paired.**
Gap at the stop, `nominal` / `shared`:

| reserve, window | butanol stop N | butanol gap | ccssco stop N | ccssco gap |
|---|---|---|---|---|
| 20, k=5 | 131 / 133 | +0.032 / +0.139 | 151 / 144 | +0.240 / +0.430 |
| 20, k=8 | 142 / 142 | +0.020 / +0.096 | 178 / 174 | +0.215 / +0.334 |
| 20, k=12 | 150 / 154 | +0.035 / +0.117 | 211 / 211 | +0.113 / +0.322 |
| **30, k=8** | **196 / 201** | **+0.021 / +0.086** | **217 / 217** | **+0.104 / +0.250** |
| 30, k=12 | 204 / 209 | +0.017 / +0.091 | 256 / 241 | +0.111 / +0.256 |
| 40, k=8 | 256 / 256 | +0.012 / +0.086 | 274 / 286 | +0.111 / +0.239 |

Reading: **20 is enough at `d = 2` and not at `d = 3`**; 40 buys 0.01
kcal/mol for another 40–70 points. `k = 8` beats `k = 5` everywhere and
`k = 12` is not better than `k = 8`. 30/k=8 is the knee at `d = 3` and costs
54 extra points at `d = 2`; it ships because a default adequate only at the
lowest `d` tested is not a default. A reserve scaling as `10 * d`
reproduces both optima exactly and is the obvious alternative — but it would
be a line fitted to two values of `d`, so it is recorded and not shipped.

---

## 3. Two flaws in my own first version of the rule

Reported because they are the reason the settings are what they are, and
because an audit should see the intermediate state.

### 3.1 Scores from reserves too small to be estimates

The first version fired at **N ≈ 50 on butanol with a gap of +0.09
(`nominal`) / +0.25 (`shared`)** — at the first N it was allowed to. Cause:
a held-out RMSE over 2–5 points is biased low by ~0.43 kcal/mol (§2.3), so a
spuriously small early value became `min(before the window)` and
`improvement` was non-positive on arrival. Fix: refits whose reserve is
below `min_heldout` are **recorded in `HeldOutMonitor.all_rmse` for
diagnostics but kept out of the plateau history**
(`test_a_reserve_below_min_heldout_is_kept_out_of_the_plateau_history`).

### 3.2 A growing reserve makes the plateau test unpaired

With the reserve growing at `fraction`, every refit is scored on a different
(larger) point set, so between-point scatter lands in the statistic the rule
is watching. Measured on butanol `nominal`, one seed: the held-out RMSE
drifts **0.29 → 0.39 over N = 104 → 236 while the full-grid RMSE sits still
at 0.37–0.38**. Fix: `max_heldout` freezes the reserve — as a closed form in
`point_id`, so the split stays batch-size independent — and
`HeldOutState.notes` says so out loud when it is *not* frozen.

---

## 4. Item 1 — the answer: stop-N distributions and gaps

Shipped defaults, shipped `cv_tol = 1e-4`, fits from `N = 2d + 4`, batch
`d`, consistent floors. `corr_change/nominal` is the rule DESIGN section 5
specifies, driven by the real `driver.ConvergenceMonitor` with shipped
`ConvergenceSettings`, on the same draw sequences.

### d = 3, `ccssco`, 8 seeds, cap N = 480

| arm | fires | stop N med [IQR] min–max | stop N / param | gap to floor med [min,max] |
|---|---|---|---|---|
| `corr_change/nominal` | **0/8** | — | — | — |
| `heldout/nominal` | **8/8** | 216 [213–225] 205–247 | 6.95 | **+0.120** [+0.082,+0.260] |
| `heldout/shared` | **8/8** | 223 [210–230] 205–247 | 4.37 | **+0.274** [+0.203,+0.361] |

Both gaps have to be read against two things the rule does not control:

* the **`d = 3` reference noise floor is ~0.1248 kcal/mol RMS** (max 4.055;
  `n_starts = 4` is validated at `d = 2` and explicitly not at `d = 3`), so
  the `nominal` gap of +0.120 is **at the noise and not resolved**;
* out to N = 480 with no stopping rule at all, the best full-grid RMSE any
  run reaches is **1.801 `nominal`** (floor 1.7546, so +0.046) and
  **1.6485 `shared`** (floor 1.5006, so **+0.148**). The `shared` fit
  **never** comes within 0.1 of its floor at any N tested. So of the stop's
  +0.274, about +0.148 is unreachable at any budget, and the rule's own
  contribution is ~+0.126 — again at the noise floor.

`N` to *reach* within 0.1 of the floor (not to certify it): `nominal`
median 193 [184–193], **6.23x** its 31 columns; `shared` **never**.

<!-- BUTANOL_TABLE -->

<!-- BUTANE_TABLE -->

### 4.1 The stop-N is mostly set by the settings, not by the data

This is the most important caveat on every stop-N above, and it would be the
first thing an auditor asked.

The criterion cannot fire before the reserve is complete *and* `window` more
refits have happened, i.e. before

```
N_min  =  max_heldout / fraction  +  window * batch
```

which is 196 at `d = 2` and 204 at `d = 3` with the shipped defaults. The
distance between that floor and where the rule actually fires is all the
adaptivity the rule has. Measured (8 seeds, `cv_tol = 0.01`, median):

| | first eligible N | stop N | **adaptivity** | stopped at 1st eligible |
|---|---|---|---|---|
| butanol `nom`, reserve 20 / k8 | 136 | 142 | **+6** | 3/8 |
| butanol `sha`, reserve 20 / k8 | 136 | 142 | **+6** | 1/8 |
| butanol `nom`, **reserve 30 / k8** | 196 | 196 | **+0** | **6/8** |
| butanol `sha`, **reserve 30 / k8** | 196 | 201 | **+5** | 1/8 |
| butanol `sha`, reserve 40 / k8 | 256 | 256 | +0 | 6/8 |
| ccssco `nom`, reserve 20 / k8 | 145 | 178 | **+33** | 1/8 |
| ccssco `sha`, reserve 20 / k8 | 145 | 174 | **+28** | 2/8 |
| ccssco `nom`, **reserve 30 / k8** | 205 | 217 | **+12** | 3/8 |
| ccssco `sha`, **reserve 30 / k8** | 205 | 217 | **+12** | 2/8 |
| ccssco `sha`, reserve 40 / k8 | 265 | 286 | +21 | 1/8 |

**Read plainly: at `d = 2` the rule is nearly degenerate with a fixed budget
of `N_min`** — 6 of 8 `nominal` runs stop at the first N they are allowed to,
because butanol's surface has plateaued long before the criterion becomes
eligible. **At `d = 3` it is genuinely adaptive**, running 12–54 points past
its floor and stopping at the first eligible N in only 1–3 of 8 runs.

So what the rule buys over a bare budget is not a smaller N. It is that the
plateau is **measured rather than assumed** — demonstrated at `d = 3`, where
it does keep sampling — and that the same rule works in `shared` mode, which
no analytic metric can (§6). At `d = 2` a reader must not read the stop-N as
a data-driven number; it is `N_min` plus noise.

### 4.2 The rule is insensitive to `cv_tol`, which was the point

DESIGN 5.1 diagnosed the specified rule's cost as **model churn**: the
certification point moved from median N = 234 at `cv_tol = 1e-4` to 94 at
0.05, a factor of 2.5, because the greedy term search keeps flipping and
every flip jumps the correction. A rule that watches *prediction* should not
care. Measured, same defaults, same seeds:

| | `cv_tol = 1e-4` (shipped) | `cv_tol = 0.01` (recommended) | change |
|---|---|---|---|
| ccssco `heldout/nominal`, stop N | 216 | 217 | **0.5%** |
| ccssco `heldout/shared`, stop N | 223 | 217 | **2.7%** |
| ccssco `heldout/nominal`, gap | +0.120 | +0.104 | 0.016 |
| ccssco `heldout/shared`, gap | +0.274 | +0.250 | 0.024 |
| `corr_change` certification N (DESIGN 5.1, old grid) | 234 | 126 | **46%** |

The held-out stop moves by under 3% where the specified rule moved by a
factor of two. That is the mechanism claim, verified.

---

## 5. Item 1 — the fallback budget, per free parameter

`ActiveLoopSettings.point_budget_factor` stops the loop at
`ceil(factor * fitter.n_free_params)` usable points, inflated by
`1/(1 - heldout fraction)` when a reserve is in use — reserved points are
not fitted, so they must not count towards an identifiability floor.
`ActiveLoop.budget_respects_cv_floor()` reports the comparison against item
3's measurement instead of leaving the user to work it out, and factors
below **1.25** are **refused outright**: item 3 showed the full `gaff` basis
only becomes CV-selectable at ~1.25x its column count, and nothing anywhere
reports that a candidate was *capped* rather than rejected on merit.

Expressing it per parameter is right for **identifiability**:
`n_free_params` is the column count of the design matrix that will actually
be solved — 31 / 71 / 51 in `shared` mode against `nominal`'s 11 / 21 / 31 —
and `2*d*nmax` does not see that factor of 3.4 at `d = 2` at all.

**It is wrong for coverage, and the measurement says so.** N to come within
0.1 kcal/mol of the full-grid floor, in units of `n_free_params`:

| | `d = 1` | `d = 2` | `d = 3` |
|---|---|---|---|
| `nominal` | 0.8 | 1.8 [1.2–2.9] | **6.2** [5.5–6.7] |
| `shared` | 0.2 | 1.8 [1.6–2.3] | **never reached** |

and where the held-out rule stops, same units: 9.3 / 7.0 (`nominal`,
`d = 2`/`3`) and 2.8 / 4.3 (`shared`). The factor is not a constant, and the
reason is structural: the points a surface needs scale with the **volume of
the torus**, while `n_free_params` is set by the molecule's **torsion
inventory** and is not even monotone in `d` (butanol 71 columns at `d = 2`,
ccssco 51 at `d = 3`). The two do not track each other, so no single factor
can be right at every `d`.

`driver.RECOMMENDED_POINT_BUDGET_FACTOR = 4.0` is therefore shipped as a
labelled compromise: it clears item 3's floor by 3.2x and reproduces the
`d = 3` `shared` held-out stop to within ~10% (245 against 217), while
**over-shooting `d = 2` by ~70%** (341 against 201). It is deliberately
**not** the `ActiveLoopSettings` default — switching the loop's stopping
behaviour on by default, during the pre-audit, would change every run's
point count for reasons unrelated to the audit — and has to be passed.

Caveat on the `d = 1` row: butanol's floor is 0.2158 and ccssco's 1.5006,
but butane's `shared` floor is **0.0092**, so "within 0.1 of the floor" is
11x the floor itself at `d = 1` and the tolerance is vacuous there. The
`d = 1` numbers in that table measure nothing.

---

## 6. Item 2 — the loop converges on `nominal`, ships `shared`

### 6.1 Verdict on DESIGN 5.2's reasoning: premise right, conclusion too strong

DESIGN 5.2 argues the obstruction is structural, because `shared` columns are
sums over all torsion instances using angles measured on relaxed geometry,
"unknown and unknowable" at an uncomputed node.

**The premise is correct, and is now enforced rather than described.** A
`shared` correction is a function of all instance angles; the non-driven ones
are outputs of the relaxation, not inputs. So
`driver.ProductionFitter.evaluate` — the analytic full-grid metric — **raises
in `shared` mode** instead of returning the driven-only sum, and
`supports_grid_evaluation` is `False`. `ActiveLoop` refuses to start with a
`shared` fitter and no other stopping rule, rather than running with no
criterion at all. Pinned on real molecules in
`test_a_real_shared_fitter_refuses_the_analytic_grid`.

**"Unknowable" is too strong, and it was worth checking.** The metric does
not need the individual instance angles — it needs the **column sums**
`C = sum_i cos(n phi_i)`, `S = sum_i sin(n phi_i)`. Regressing every shared
column on the *nominal* (driven-only) Fourier basis over the whole grid, in
sample (`benchmarks/validation/shared_metric.py`):

| molecule | d | varying columns | `R^2` median | min | columns < 0.90 | non-driven keys, median / min |
|---|---|---|---|---|---|---|
| `butane` | 1 | 30 | 1.0000 | 0.9775 | 0 | 0.9999 / 0.9775 |
| `butanol` | 2 | 70 | 0.9993 | **0.8256** | 2 | 0.9983 / 0.8256 |
| `ccssco` | 3 | 50 | 1.0000 | 0.9897 | 0 | 0.9980 / 0.9897 |

So an analytic surrogate **does** exist, and the worst columns are the
`n = 3` and `n = 6` parts of the methyl keys — exactly where a frozen or
near-staggered rotamer would show up.

**It does not help, and the measurement says why.** The metric compares
*corrections*, in kcal/mol, against a **0.05 kcal/mol** tolerance, and the
column residuals are weighted by the fitted `PK/IDIVF`. Learning the map on
a realistic number of nodes and scoring it on the nodes it never saw:

| molecule | surrogate trained on | correction sd | **error RMS** | **error max** | vs the 0.05 tolerance |
|---|---|---|---|---|---|
| `butane` | 24 / 36 nodes | 0.21 | 0.039 [0.028–0.057] | 0.078 [0.064–0.101] | **3x** |
| `butanol` | 200 / 576 nodes | 1.56 | 0.306 [0.289–0.310] | 1.109 [1.047–1.340] | **44x** |
| `ccssco` | 400 / 5,832 nodes | 3.15 | 0.937 [0.934–0.955] | 5.641 [5.211–5.733] | **226x** |

(5 seeds each; "vs the tolerance" is `2 x max / 0.05`, because the metric is
a *max over nodes of the change between two refits*, so each surface's error
can contribute.) The amplification is the mechanism: on ccssco the worst
*column* residual is only 0.070 in column units, yet the *correction* error
is 0.937 kcal/mol — a ~13x amplification by the fitted amplitudes, which at
`d = 3` are large and nearly cancelling.

**Verdict.** Route (i) of DESIGN 5.2 is not salvageable by being clever about
the surrogate. The honest route is route (ii) — evaluate on computed points —
and the held-out rule does exactly that **by construction**, which is the
cleanest outcome the item allowed for: the held-out points are computed
points carrying every instance angle, so one rule monitors `nominal` and
`shared` alike, and no separate shared-mode metric is needed.

### 6.2 The loop can now fit the model it ships

`ProductionFitter(instances=..., specs=...)` keeps `design_mode="shared"`
and fits through `fitting.build_fit_data`, so the instance keying is
cross-checked against the data — positionally, and **geometrically** when the
points carry geometry. Omit the instance list and the old substitution to
`nominal` still happens, still recorded in `FitResult.warnings` (the existing
test for that is untouched and green).

Two guards were added because this path is new:

* `test_the_drivers_shared_path_reproduces_the_reference_floor` asserts that
  the driver-side fitter and `gtfit.consistent_full_grid_fit` — the helper
  every published floor was measured with — give the same number on all three
  molecules. If they disagreed the loop would converge on a model the reports
  never measured, which is the DESIGN 5.2 hazard merely moved.
* `correction_on_points` re-measures each instance from its own `(i,j,k,l)`
  when the point carries geometry, and **warns loudly** when it has to fall
  back to the position-keyed `angles_instances` — the silent-failure class
  item 6 measured at up to 134 kcal/mol with the training RMSE unchanged.

<!-- ITEM2_D2COST -->

---

## 7. What got worse, and what remains unsolved

<!-- WORSE -->

---

## 8. Reproduction

<!-- REPRO -->
