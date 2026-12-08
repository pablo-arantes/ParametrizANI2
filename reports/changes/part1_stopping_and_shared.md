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
  fit it fires 19/20, at **N = 31 of the 36 points that exist**, i.e. saving
  five reference optimizations. `d = 1` is not a usable test bed for a
  stopping rule, for three further reasons given in §4.
* **My own first version of the rule was wrong**, in two ways that only
  measurement exposed (§3). It fired about 150 points too early. Both are
  fixed and pinned by tests, and the intermediate numbers are kept here
  rather than deleted.
* The **specified rule is worse at `d = 2` than published.** It fires
  **14/20**, not 10/10, at median N = 234 with a range of 114–396. The
  rebuild did not rescue it, and the CHANGES line "fires at `d = 2`, having
  missed by 0.0003" describes one seed on one grid rather than the rule.
* **DESIGN 5.2's option (i) got more expensive, not less** (§6.3): the
  `shared` fit's excess at the `nominal` rule's stop rose from +0.0368 to
  **+0.0407**, and the margin ratio *thinned* from 3.0x to **4.7x**, with a
  worst seed of +0.0977 against a 0.1 budget.
* **The stop-N is largely set by the settings, not the data** (§4.1): at
  `d = 2` six of eight `nominal` runs stop at the first N the criterion is
  allowed to. The rule's adaptivity is demonstrated only at `d = 3`.

Env: `parametrizani2`, CPU, fixed seeds. Suite **782 passed, 1 skipped, 0
failed** (743 before this work, + 39 new tests; see §8). No test was weakened,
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
| `butane` | 1 | 36 nodes, 10 deg | 0.0693 | **0.0170** | **0.0039** |
| `butanol` | 2 | 576 nodes, 15 deg | 0.7615 | **0.3195** | **0.2024** |
| `ccssco` | 3 | 5,832 nodes, 20 deg | 2.6769 | **1.7536** | **1.4986** |

> **CORRECTED AGAIN 2026-12-08.** The `nominal` column here is the *type-level*
> surface, which is the one the A-P1 sidecar fix moves most: it read
> `0.0267 / 0.0042`, `0.3550 / 0.2085` and `1.7536 / 1.4986` between the two
> corrections. Single-pointing the sidecar at `geom_mm` tightens butane's
> type-level `nominal` floor by 36.5% and butanol's by 10.0%, because that mode
> reads the sidecar's own `angles_mm` — which used to be the unshipped
> re-minimised geometry's. See `reports/changes/ap1_sidecar.md` §4.

> **CORRECTED 2026-12-06.** This table read `0.0267 / 0.0092`,
> `0.3567 / 0.2158` and `1.7546 / 1.5006`: the greedy term search at the
> stored row order. The floor is now the **basis minimum**
> (`term_search="none"`; DESIGN 3.2a), which is a bound rather than a draw.
> **Every gap in this fragment is therefore larger than published**, by
> `shared` 0.0050 / 0.0074 / 0.0021 and `nominal` 0.0000 / 0.0017 / 0.0010.
> `CHANGES_PRE_AUDIT.md` §"Floor definition" restates each one. The stopping
> measurements themselves were **not** re-run — the RMSEs are unchanged and
> only the bound moved, so the restatement is exact arithmetic — and
> `reports/data/heldout_*.json` still carries the old bound, labelled.

All three reproduce `CHANGES_PRE_AUDIT` exactly, and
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
  run reaches is **1.801 `nominal`** (floor 1.7536, so +0.047) and
  **1.6485 `shared`** (floor 1.4986, so **+0.150**). The `shared` fit
  **never** comes within 0.1 of its floor at any N tested. So of the stop's
  +0.276, about +0.150 is unreachable at any budget, and the rule's own
  contribution is ~+0.126 — again at the noise floor.

  > **"Unreachable at any budget" was wrong and is retracted** (audit finding
  > 20): the probe stopped at N = 480, which is 8% of the grid. Measured to
  > the full grid the gap closes **+0.1808 -> +0.0000** and crosses 0.1 at
  > **N = 600**. It is a schedule, not a ceiling. What survives is that
  > *within the budget this probe tested* it does not get there — which is a
  > statement about the probe. `tests/test_d3_is_a_schedule.py`.

  That probe is run with `tol = 0`, a 100,000-refit window (so nothing can
  fire) and a *growing* 1/6 reserve, i.e. 400 training points at N = 480
  rather than the 450 the shipped frozen reserve would give. It is therefore
  a slightly **pessimistic** bound on what is reachable; the exact command is
  in §8.

`N` to *reach* within 0.1 of the floor (not to certify it): `nominal`
median 193 [184–193], **6.23x** its 31 columns; `shared` **never**.

### d = 2, `butanol`, 20 seeds, cap N = 400

| arm | fires | stop N med [IQR] min–max | stop N / param | gap to floor med [min,max] |
|---|---|---|---|---|
| `corr_change/nominal` | **14/20** | 234 [192–326] 114–396 | 11.14 | +0.0086 [+0.003,+0.045] |
| `heldout/nominal` | **20/20** | 197 [196–198] 196–212 | 9.38 | **+0.0144** [+0.006,+0.046] |
| `heldout/shared` | **20/20** | 202 [198–212] 196–228 | 2.85 | **+0.0714** [+0.032,+0.084] |

**A result that got worse, and it is the specified rule's.** On the
superseded single-start grid the `corr_change` rule fired **10/10** at
`cv_tol = 1e-4` with median N = 208. On the rebuilt grid, 20 seeds and a
higher cap (400 vs 320), it fires **14/20** at median N = 234, with a range
of 114–396. So the rebuild did not rescue it: its firing rate at `d = 2`
went from 100% to **70%**, and when it does fire the spread is a factor of
3.5. The CHANGES line "fires at `d = 2`, having missed by 0.0003" is true of
the seed it was measured on and **is not a property of the rule**.

`N` to *reach* within 0.1 of the floor: `nominal` 38 [32–44] = 1.81x its 21
columns, `shared` 121 [108–126] = 1.70x its 71 columns.

### d = 1, `butane`, 20 seeds, 36-node grid

At the **shipped** settings the held-out rule **cannot fire**: a 1/6 reserve
of a 36-node grid is 6 points against `min_heldout = 30`. That is reported
as the limitation it is, not worked around.

| arm | fires | stop N med [IQR] min–max | gap to floor med [min,max] |
|---|---|---|---|
| `corr_change/nominal` | 17/20 | 31 [28–34] 17–36 | +0.0011 [−0.000,+0.032] |
| `heldout/*`, shipped settings | **0/20** | — | — |
| `heldout/nominal`, reserve 5 at 1/5 | 19/20 | 31 [30–32] 30–34 | +0.0083 [+0.001,+0.048] |
| `heldout/shared`, reserve 5 at 1/5 | 19/20 | 31 [30–32] 30–36 | +0.0149 [+0.008,+0.068] |

With a `d = 1`-sized reserve it fires in 19 of 20 runs — at **N = 31 of the
36 points that exist**, so it saves 5 reference optimizations. Three
further reasons `d = 1` is not a usable test bed for a stopping rule:

* a full `d = 1` scan is 36 points, so there is nothing to save;
* the `shared` floor is **0.0092**, which is *below* the rule's own
  0.01 kcal/mol tolerance — the criterion is vacuous when the whole
  achievable improvement is smaller than the tolerance;
* the full `shared` basis is 31 columns and needs N >= 39 to be
  CV-selectable at all (item 3), which **exceeds the entire grid**.

The specified `corr_change` rule, by contrast, works fine at `d = 1`
(17/20, median N = 31, gap +0.001) — the one regime where it does.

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

Caveat on the `d = 1` row: butanol's floor is 0.2024 and ccssco's 1.4986,
but butane's `shared` floor is **0.0039**, so "within 0.1 of the floor" is
**26x** the floor itself at `d = 1` and the tolerance is vacuous there — more
vacuous than the 11x published against the old floor, not less. The `d = 1`
numbers in that table measure nothing.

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

### 6.3 The `d = 2` cost of option (i), re-measured — it got worse

Phase 3's claim was: a `nominal`-mode stop leaves the shipped `shared` fit
**+0.037** above its floor against a 0.1 budget, with a margin **3x
thinner** than for the model actually monitored. That was on the superseded
single-start grid, against index-level floors. Re-measured on the rebuilt
grids against the consistent floors, same rule, same shipped `cv_tol`, at
the point the `nominal` rule certifies convergence:

| | old (single-start, index floors) | **new (rebuilt, consistent floors)** |
|---|---|---|
| runs in which the rule fires, `d = 2` | 10/10 | **14/20** |
| median certification N | 208 | 234 |
| `nominal` fit above the `nominal` floor | +0.0122 | **+0.0086** |
| **`shared` fit above the `shared` floor** | **+0.0368** | **+0.0407** |
| margin ratio (shared / nominal) | **3.0x** | **4.7x** |
| worst `shared` excess across seeds | not reported | **+0.0977** |
| `d = 1` margin ratio | not measured | **9.7x** (+0.0011 vs +0.0104) |
| `d = 3` | rule never fires — uncheckable | rule still never fires — **still uncheckable by this route** |

So the re-measurement makes the claim **worse on both axes that matter**:
the absolute cost rose slightly (+0.0368 → +0.0407) and the margin got
**thinner, not fatter** (3.0x → 4.7x), with a worst case of +0.0977 — right
at the 0.1 budget. At `d = 1` the ratio is 9.7x. Phase 3's "currently
harmless" verdict survives only as "within budget on the median seed at
`d = 2`"; it is **not** a property of the method.

**And at `d = 3` option (i) is still unanswerable**, because the `nominal`
rule still never fires (0/8 on the rebuilt grid, §4). That is exactly why
option (i) had to be abandoned rather than patched.

### 6.4 `d = 3` is now checkable, which was the point of the item

With the held-out rule the question "does a `nominal` stop certify the
`shared` fit?" does not need answering: `shared` is monitored **directly**,
at every `d`, and the cost of doing so is about five extra points.

| | stop N, `nominal`-monitored | stop N, **`shared`-monitored** | extra points | `shared` gap at its own stop |
|---|---|---|---|---|
| `d = 1` (reserve 5) | 31 | 31 | 0 | +0.0149 |
| `d = 2` | 197 | 202 | **+5** | +0.0714 |
| **`d = 3`** | 216 | 223 | **+7** | **+0.2743** |

`d = 3` was previously a blank row in every table in DESIGN 5.2 and
`validation.md`. It is now a measured one. The number in it is not good —
+0.274 above the `shared` floor — but §4 shows +0.148 of that is unreachable
at any N up to 480, and the rest is at the `d = 3` reference noise floor.

---

## 7. Every number that moved

| report | quantity | old | new | reason |
|---|---|---|---|---|
| DESIGN 5.1 / `validation.md` | stopping rule fires at `d = 3` | 0/8 (old grid) | **0/8 (rebuilt grid)**, and **8/8** with the held-out rule | the rebuild does not rescue the specified rule; the held-out rule replaces it |
| DESIGN 5.1 | `corr_change` firing rate at `d = 2`, `cv_tol = 1e-4` | 10/10 | **14/20 (WORSE)** | 20 seeds and a 400-point cap on the rebuilt grid; the 100% was 10 seeds on the contaminated one |
| DESIGN 5.1 | `corr_change` certification N at `d = 2` | 208 | 234, IQR 192–326, range 114–396 | same |
| DESIGN 5.1 | "`max` vs `median` `corr_statistic` is a distinction" | documented | **vanishes** (coordinator's finding, confirmed) | clean reference |
| DESIGN 5.2 | `shared` excess at the `nominal` stop, `d = 2` | +0.0368 | **+0.0407 (WORSE)**, worst seed +0.0977 | rebuilt grid, consistent floors |
| DESIGN 5.2 | margin ratio shared/nominal, `d = 2` | 3.0x | **4.7x (WORSE)** | same |
| DESIGN 5.2 | `shared` excess at the stop, `d = 3` | not measurable | **+0.2743** | the held-out rule monitors `shared` directly |
| DESIGN 5.2 | "the shared-mode metric cannot be evaluated analytically" | asserted | **premise confirmed, "unknowable" refuted, conclusion upheld** | column `R^2` 0.826–1.000, but surrogate correction error 44x–226x the tolerance |
| DESIGN 5 | hard minimum / budget guidance | `2*d*nmax`, then `30*d*nmax` cap | **`4.0 x n_free_params`**, refused below 1.25x | per-parameter form respects item 3's CV floor; labelled a compromise for coverage |
| — | held-out stop N, `d = 1`/`2`/`3` (`shared`) | not measured | 31 / 202 / 223 | new |
| — | gap to the `shared` floor at the stop | not measured | +0.015 / +0.071 / +0.274 | new |
| — | best `shared` RMSE reachable at `d = 3`, N <= 480 | not measured | **1.6485** against a 1.4986 floor | new; the `shared` fit never gets within 0.1 of its floor at `d = 3` **within this probe's budget** — retracted as a property of the method, see audit finding 20 |
| — | held-out RMSE bias as an estimator of full-grid RMSE | not measured | −0.43 at `h = 2–5`, **−0.02 / +0.08 at `h = 20–30`** | new; the measured reason `min_heldout = 30` |

### 7.1 What got worse or did not survive

1. **The specified rule's `d = 2` behaviour is worse than reported.** 14/20,
   not 10/10; N spread 114–396. The CHANGES line "fires at `d = 2`, having
   missed by 0.0003" describes one seed on one grid.
2. **Option (i)'s `d = 2` cost rose and its margin thinned** (§6.3):
   +0.0368 → +0.0407, 3.0x → 4.7x, worst seed +0.0977 against a 0.1 budget.
3. **The held-out rule's `d = 3` margin is not resolved.** +0.120
   (`nominal`) sits at the ~0.1248 kcal/mol `d = 3` reference noise floor.
   Nothing at `d = 3` below ~0.12 is claimed here.
4. **At `d = 3` the `shared` fit never reaches within 0.1 of its floor** at
   any N up to 480 (best 1.6485 vs 1.5006). The stop's +0.274 is mostly
   unreachable accuracy, which is a worse fact than a premature stop.
5. **At `d = 2` the stop-N is nearly degenerate with a fixed budget**: 6 of 8
   `nominal` runs stop at the first N the criterion is allowed to (§4.1).
   The rule's adaptivity is demonstrated only at `d = 3`.
6. **At `d = 1` the rule cannot fire at the shipped settings**, and with a
   reserve small enough to fit it saves 5 points out of 36. `d = 1` is not a
   test bed.
7. **The per-parameter budget does not work as one number** (§5): the
   measured factor runs 0.8–9.3. Shipped as a labelled compromise.
8. **My own first version of the rule was wrong twice** (§3) and fired ~150
   points too early. Found by measuring it, not by review.

### 7.2 What remains unsolved

* **The 4-vs-8-start `d = 3` residual check was still not run** (it is item
  5's, not mine). Until it is, every `d = 3` number here carries a ~0.12
  kcal/mol unresolvable band, including my stop gaps.
* **`cli.py` is not wired up.** `HeldOutSettings` and
  `point_budget_factor` are reachable from `driver.ActiveLoop` but have no
  CLI flags. Deliberate: the brief scoped the code change to `driver.py`,
  and adding flags under the audit risks the 100+ CLI tests for no
  measurement.
* **`point_budget_factor` is not the `ActiveLoopSettings` default.** The
  calibrated value is `RECOMMENDED_POINT_BUDGET_FACTOR = 4.0` and must be
  passed. Turning a new stopping behaviour on by default during the audit
  would change every run's point count for unrelated reasons.
* **A reserve scaling as `10 * d`** reproduces both measured optima (20 at
  `d = 2`, 30 at `d = 3`) and is not shipped, because two values of `d` do
  not establish a law. Worth testing on the unseen molecules of item 7.
* **`sobol` + `systematic` is flagged but not measured.** The note is
  emitted; nobody has checked whether a systematic subsequence of a
  low-discrepancy order is actually worse in practice (it may well be
  better).
* **Nothing here was tested on an unseen molecule** (item 7), so the
  defaults are calibrated on the three molecules whose floors they are
  measured against. That is the honest limit of their justification.

---

## 8. Reproduction

Env `parametrizani2`, CPU, `PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python`.
Every held-out knob defaults to whatever `HeldOutSettings` ships and the
effective settings are printed with each run, so a recorded command cannot
silently diverge from its own number.

```bash
# the reference floors every gap is measured against
$PY -c "import sys; sys.path.insert(0,'.');
from benchmarks.ground_truth.loader import load_ground_truth
from benchmarks.validation import gtfit
from benchmarks.validation.systems import cached_only
for n in ('butane','butanol','ccssco'):
    gt = load_ground_truth(n, zeroing='type', with_geometries=True)
    print(n, gtfit.consistent_full_grid_fit(gt, cached_only(n))[1])"

# item 1: the stop-N distributions and gaps (section 4)
$PY benchmarks/validation/heldout_stopping.py --molecule ccssco \
    --runs 8  --workers 8  --n-max 480 --cv-tol 1e-4 \
    --json reports/data/heldout_ccssco.json
$PY benchmarks/validation/heldout_stopping.py --molecule butanol \
    --runs 20 --workers 10 --n-max 400 --cv-tol 1e-4 \
    --json reports/data/heldout_butanol.json
$PY benchmarks/validation/heldout_stopping.py --molecule butane \
    --runs 20 --workers 6  --n-max 36  --cv-tol 1e-4 \
    --json reports/data/heldout_butane.json
# d = 1 with a reserve the 36-node grid can host (section 4, d=1 table)
$PY benchmarks/validation/heldout_stopping.py --molecule butane \
    --runs 20 --workers 6 --n-max 36 --cv-tol 1e-4 \
    --fraction 0.2 --min-heldout 5 --max-heldout 5 --window 5 \
    --json reports/data/heldout_butane_d1reserve.json

# item 1: how the defaults were chosen (section 2.5), cv_tol = 0.01
$PY benchmarks/validation/heldout_stopping.py --molecule butanol \
    --variants --variant-set first  --runs 8 --workers 8 --n-max 300
$PY benchmarks/validation/heldout_stopping.py --molecule ccssco \
    --variants --variant-set first  --runs 8 --workers 8 --n-max 420
$PY benchmarks/validation/heldout_stopping.py --molecule butanol \
    --variants --variant-set paired --runs 8 --workers 8 --n-max 400
$PY benchmarks/validation/heldout_stopping.py --molecule ccssco \
    --variants --variant-set paired --runs 8 --workers 8 --n-max 420
$PY benchmarks/validation/heldout_stopping.py --molecule butane \
    --variants --variant-set d1     --runs 20 --workers 3 --n-max 36

# section 4 / section 5: the no-stop trajectory, for "best reachable" and
# the budget calibration.  tol 0 + a huge window means nothing can fire.
$PY benchmarks/validation/heldout_stopping.py --molecule ccssco \
    --runs 8 --workers 10 --n-max 480 --tol 0 --window 100000 \
    --min-heldout 8 --no-max-heldout --no-corr-arm

# item 2: is DESIGN 5.2's obstruction real?  (section 6.1)
$PY benchmarks/validation/shared_metric.py --molecule butane  --no-cross \
    --n-train 24  --seeds 5 --json reports/data/shared_metric_butane.json
$PY benchmarks/validation/shared_metric.py --molecule butanol --no-cross \
    --n-train 200 --seeds 5 --json reports/data/shared_metric_butanol.json
$PY benchmarks/validation/shared_metric.py --molecule ccssco  --no-cross \
    --n-train 400 --seeds 5 --json reports/data/shared_metric_ccssco.json

$PY -m pytest -q                     # 782 passed, 1 skipped
```

Raw data: `reports/data/heldout_{butane,butanol,ccssco}.json`,
`reports/data/heldout_butane_d1reserve.json`,
`reports/data/shared_metric_{butane,butanol,ccssco}.json`.

Code: `parametrizani2/driver.py` (`HeldOutSettings`, `HeldOutSplit`,
`HeldOutMonitor`, `HeldOutState`, `heldout_rmse`, `assert_no_leak`,
`HeldOutLeak`, `RECOMMENDED_POINT_BUDGET_FACTOR`;
`ProductionFitter(instances=, specs=)`, `supports_grid_evaluation`,
`correction_on_points`; `ActiveLoopSettings.heldout` /
`.point_budget_factor`; `ActiveLoop._refit_and_test`, `.point_budget`,
`.budget_respects_cv_floor`).
Tests: `tests/test_driver_heldout.py` (28, backend-free),
`tests/test_validation_heldout.py` (11, on the real grids, skipping cleanly
without them).
Benchmarks: `benchmarks/validation/heldout_stopping.py`,
`benchmarks/validation/shared_metric.py`.
