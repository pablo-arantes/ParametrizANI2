# Sampling and convergence

The scientific basis for this chapter is **C. Hopkins, PhD thesis, University
of Florida, Ch. 3** (Roitberg group), which introduced sparse random sampling
of an `n`-dimensional dihedral surface and measured the point counts below. The
thesis is not redistributed with this package.

---

## Why sparse sampling at all

A relaxed grid scan of `d` torsions at step `h` costs `(360/h)**d` constrained
reference optimizations. At 10 deg that is 36 for `d = 1`, 1,296 for `d = 2`
and **46,656** for `d = 3`. The point of sparse sampling is that the number of
points needed grows far more slowly than the grid does.

!!! warning "\"Linear in `d`\" was withdrawn — the measured scaling is sublinear"
    This page used to say the point count "grows **linearly** in `d`". That
    claim rested on two numbers, 20 at `d = 2` and 30 at `d = 3`, which are
    identically `2*d*nmax` — and `2*d*nmax` is also the first `N` at which the
    convergence study fitted anything, so the crossing point was **censored
    from below** and could not have been observed any earlier than the value
    reported. Two such numbers cannot demonstrate linearity.

    Re-measured from the genuine floor of `N = 4`, over 20 independent runs
    per configuration, the fit beats default GAFF2 at a median of **12
    (`d=1`), 14.5 (`d=2`) and 21 (`d=3`)** — **sublinear, 1.75x from `d=1` to
    `d=3`** — and below `2*d*nmax` in 18/20 runs at `d=2` and 17/20 at `d=3`.
    At `d=1` the median 12 is *above* its `2*d*nmax` of 10.

    The guideline `2*d*nmax` is still printed by `--dry-run` as a rule of
    thumb. It is not a measured crossing point, and the engine does not use it
    as one: `n_min` is `n_min_factor * n_free_params`, which on the `d = 2`
    headline run is 42, not 20.

## The modes

<!-- REMEASURE: item8_defaults -->
| mode | what it does | why it exists |
|---|---|---|
| **`sobol`** (default) | a scrambled Sobol' low-discrepancy sequence **snapped to the grid**, duplicates discarded | better spread converges faster, and the measurement is now in: better or equal in **all 42 cells** of the pre-audit item 8 study (5 molecules, 2 design modes, 3 model-selection tolerances, 10 seeds, 391 matched comparisons), never resolvedly worse at any `N`. Snapping keeps the candidate set identical to `grid-random`, so only the *order* differs. |
| `grid-random` | uniform **without replacement** over the nodes of a `d`-dimensional grid | the thesis's "gridded random" method, and **the mode the `2/4/6*d*nmax` guidelines below were measured with**. Select it to reproduce Hopkins. The grid enforces spread; the randomness removes the energy bias. |
| `continuous-random` | uniform on the torus, no grid | checks that the grid discretization is not itself the error floor |

!!! note "What the default change is and is not"
    The advantage is 0.01-0.48 kcal/mol, largest in the `shared` design mode
    that ships and largest on the *hardest* surface rather than on the highest
    `d` -- it does **not** grow with `d` (the biggest of the five is a `d = 2`
    molecule). Most individual cells are smaller than the seed-to-seed spread;
    what carries the decision is that all 42 point the same way. At `d = 3`
    the advantage sits below the 0.12 kcal/mol reference noise floor of those
    grids and is not resolved on its own. `sobol` moves the mean, not the
    variance. See `reports/changes/item8_defaults.md`.

Guarantees, all tested:

* **Reproducible.** The whole point sequence is a pure function of the seed.
* **Batch-size independent.** 20 points drawn as 5x4, as 2x10 and one at a time
  are the same 20 points in the same order, in all three modes. This is what
  makes a resumed run identical to an uninterrupted one.
* **Without replacement.** Draining a 24-node `d = 1` grid yields all 24 nodes
  exactly once and then raises. A Sobol' sequence snapped to a 24-node grid
  *does* collide (24 is not a power of two); the collisions are dropped,
  **counted** as `sobol_duplicates` and reported in `Sampler.state()`.
* **Resume.** `mark_used(targets)` removes already-computed points from the
  stream and the continuation is exactly the tail of the same seeded sequence.
  Targets that are not grid nodes -- a resume with a changed step, or points
  from `continuous-random` -- are counted as `offgrid_used` and logged, never
  silently ignored.

## The grid step decides which periodicities exist

This is the result most likely to catch you out, and it is a property of the
**grid**, not of the basis.

On the nodes `phi_k = -180 + k*h`, a step `h` aliases periodicity `n` when

* `n*h` is a multiple of **180 deg** -- then `sin(n*phi) = 0` at *every* node,
  so the **phase** of that periodicity is unidentifiable. One lost rank per
  parameter set, and **no number of extra points can recover it**; or
* `n*h` is a multiple of **360 deg** -- then `cos(n*phi) = 1` at every node, so
  that cosine column *is* the constant column; or
* `(n ± n') * h` is a multiple of 360 deg -- then `n` and `n'` share a column.

Worked out for the default `gaff` basis `{1,2,3,4,6}`:

| step | what collapses | identifiable dimension |
|---|---|---|
| 60 deg | `cos(6phi) = 1` (= the constant), `sin(3phi) = 0`, `cos(4phi) = cos(2phi)` | `1 + 5d` |
| 45 deg | `sin(4phi) = 0`, `cos(6phi) = cos(2phi)` | `1 + 7d` |
| 36 deg | `cos(6phi) = cos(4phi)` | `1 + 8d` |
| 30 deg | `sin(6phi) = 0`, so the `n = 6` phase is lost | `1 + 9d` |
| **24 deg** | nothing -- **the coarsest step that supports the full basis** | full |
| 20 deg | nothing | full |
| **15 deg** (default) | nothing, with margin | full |

The `1 + 5d` prediction at 60 deg is exactly the measured rank (16) of the
31-column fit to a 3-D reference surface, which is how this was found.

Consequences, all implemented:

1. **The 15 deg default is alias-free with margin.** The identifiability floor
   for the `gaff` basis is 24 deg, so 15 deg is a safe default rather than a
   knife edge -- and the first *conventional* coarser choice, 30 deg, is the one
   that breaks. The justification for 15 deg is **resolution**; identifiability
   merely confirms it is safe.
2. `sampling.coarsest_alias_free_step(periodicities)` computes the floor for any
   basis (30 deg for `hopkins` `{1,2,3,4,5}`).
3. A coarser step **warns by default**, naming the periodicities it aliases;
   `SamplingSettings.on_alias="raise"` refuses outright. There is deliberately
   **no silent option**.
4. The convergence metric is evaluated on a **5 deg** grid regardless of the
   sampling step: on a coarse grid it would be blind to precisely the
   high-periodicity components the fit is still moving.

```python
from parametrizani2 import sampling

report = sampling.alias_report(30.0, (1, 2, 3, 4, 6))
print(report.clean)          # False
print(report.message())      # names n=6 and the 24 deg floor
```

## How many points: the guidelines

With `nmax = |{periodicities}|` (5 for both the `gaff` and `hopkins` bases):

| count | meaning | `d=1` | `d=2` | `d=3` |
|---|---|---|---|---|
| `2*d*nmax` | **hard minimum** -- it is the parameter count, so the linear system is only just overdetermined | 10 | 20 | 30 |
| `4*d*nmax` | **reliably beats default GAFF** | 20 | 40 | 60 |
| `6*d*nmax` | **reasonable parameters without exception** | 30 | 60 | 90 |

The thesis reports converged fits landing within ~0.1 kcal/mol RMSE of the
full-scan fit after ~60-70 points for `d = 2` (against 5,184 grid nodes) and
~100-120 for `d = 3` (against 5,832).

Every run prints these three numbers against the points actually used, and
`DriverResult.guidelines` records which were reached.

## The number that is not cheap

!!! warning "Reaching a good surface and certifying convergence are different point counts"
    This package reports them separately and **never averages them into one
    headline**.

<!-- REMEASURE: linearity -->
<!-- REMEASURE: convergence -->
<!-- REMEASURE: heldout_stopping -->
Measured on the 1-butanol 2-D ground truth (576 nodes, five seeds,
`grid-random`, batch 2; full-grid-fit floor 0.3938 kcal/mol, default-GAFF2
baseline 0.7538 kcal/mol **on the grid of the time** -- the grids were rebuilt
multi-start on 2026-11-24, when the baseline became 0.7615, and the baseline
has been **0.7126** since 2026-12-10, when `E_GAFF2` became multi-start and
every node's reference the lowest minimum found there; so the numbers in this
section are on a superseded grid, the *conclusions*, not the digits, are what
carries over, and they are being re-measured):

| question | answer |
|---|---|
| when does the fit beat default GAFF2? | median `N = 14.5` over 20 runs (IQR 13-18, range 10-23). The `N = 22` this table used to give was the old study's **censored** value -- it fitted nothing below `2*d*nmax = 20` |
| when is it within 0.1 kcal/mol of the full-grid fit? | median `N = 34` (`grid-random`) or `28` (`sobol`) -- a **17-21x** saving on 576 nodes |
| when does the convergence criterion fire? | median `N = 234` -- only a **2.5x** saving |

The sampling is cheap; the **proof** of convergence is expensive.

### The cause is model churn, and the lever is `cv_tol`

The greedy term search admits a term on a CV improvement of
`FitSettings.cv_tol = 1e-4` kcal/mol, which is far below the noise floor -- so
which terms are "best" keeps flipping as points are added (76, 15, 87, 39 and
77 term-set switches across five seeds). Every switch jumps the correction
discontinuously and the convergence window cannot go quiet.

| configuration | fires | median `N` to certify | term switches | RMSE at certification |
|---|---|---|---|---|
| the criterion exactly as specified | 5/5 | 234 | 15-87 | 0.4004-0.4186 |
| + window reset on a term-set switch | 5/5 | **234 (identical)** | identical | identical |
| + reset, `cv_tol = 0.01` | 5/5 | 126 | 15-39 | 0.4087-0.4498 |
| + reset, `cv_tol = 0.05` | 5/5 | **94** | **2-14** | 0.4264-0.4498 |
| `corr_statistic="median"` (looser) | 5/5 | 132 | 11-56 | 0.4054-0.4195 |

Two conclusions, both stated as measured:

1. **Resetting the convergence window when the selected term set changes is a
   correctness fix with no performance effect.** The window is supposed to
   compare refits *at a fixed model*, so the reset is semantically right and is
   on by default -- and it is honestly labelled: it changed nothing measurable.
2. **`cv_tol` is the lever.** Raising it from `1e-4` to `0.05` kcal/mol cuts
   term switches by an order of magnitude and certification from 234 to 94
   points, at a cost of ~0.03 kcal/mol in RMSE. A model-selection tolerance of
   `1e-4` kcal/mol is in any case indefensible on physical grounds -- it is far
   below the accuracy of any reference method -- and a looser one also yields
   fewer parameters, which helps transferability.

<!-- REMEASURE: item8_defaults -->
**The default has not been moved, and pre-audit item 8 settled that it should
not be.** The question was re-measured on five molecules -- butane, 1-butanol,
CH3CH2SSCH2OH and two molecules never used in development (acetanilide d=2,
ethylene glycol d=3) -- in both design modes with 10 seeds each:

| what was measured | `cv_tol = 0.01` against `1e-4` |
|---|---|
| sparse regime, `shared` mode, unseen molecules | -0.013 to +0.037 kcal/mol, **no resolved adverse point**: it looks free |
| **held-out** nodes at the largest `N` | **`1e-4` is better in 26 of 28 cells** (13 of 14 in `shared` mode) |
| distance from the achievable floor (full-grid consistent `shared` fit) | **+0.054 (glycol), +0.356 (acetanilide)**, +0.039 to +0.075 elsewhere, discarding 35-73% of the selected terms |
| model churn | term switches fall 0-40%, mostly in `nominal` mode |

So the terms a `1e-4` tolerance admits **generalise** -- they improve
predictions on nodes the fit never saw -- which answers the physical objection
above: `cv_tol` is not a claim about physical accuracy, it is a threshold on
*cross-validated improvement*. `0.05` remains expensive, and its published
cost of 0.10-0.22 kcal/mol in `shared` mode is reproduced exactly as a
full-grid effect (+0.177 butanol, +0.182 ccssco).

The real driver of churn turned out not to be the tolerance at all:
`fitting._fold_indices` assigned CV folds by **row position** until
2026-12-10, so the selected model depended on the order of the training rows
and not only on the set of points. The same 576 butanol points reordered gave
fits spanning 0.0443 kcal/mol over 50 orders and selected models of 39 to 53
columns. Keying the folds on point identity removes that without the accuracy
cost of a looser tolerance, and was done on 2026-12-10
(`reports/changes/row_order_invariance.md`): a permutation of the rows now
gives the same terms, penalty and parameters to the bit.

!!! note "This no longer reaches the published floors"
    It used to: the published floor was the greedy fit at the stored row
    order, so it inherited the whole effect. Since 2026-12-06 the floor is the
    **basis minimum** (`term_search="none"`), which has no model selection to
    perturb and is invariant to within 1e-12 kcal/mol over random row orders.
    What is described above was a property of the **shipped** fitter. The
    shipped fitter's folds are keyed on the points since 2026-12-10, so it no
    longer depends on the row order either; a different `random_state` (the
    `--fit-seed` flag) still selects a different, equally valid partition,
    and on acetanilide that alone moves the shipped fit by 0.21 kcal/mol. See
    `DESIGN.md` 3.2a.

Either tolerance is one flag away:

```bash
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --cv-tol 0.05
```

## The convergence test

Convergence requires **both** conditions:

1. the maximum change of the analytic torsion correction over the **full 5 deg
   grid**, across the last `window` refits, is below `tol_kcal`; **and**
2. the cross-validated RMSE has stopped improving by more than `cv_tol_kcal`.

| knob | default | why |
|---|---|---|
| `tol_kcal` | 0.05 kcal/mol | the fit tolerance the whole project is built around |
| `window` | 5 | |
| `grid_step_deg` | 5 deg | fine enough to see the high periodicities (above) |
| `cv_tol_kcal` | 0.01 kcal/mol | |
| `require_cv` | `True` | a quiet correction with a still-improving CV RMSE is not converged |
| `corr_statistic` | `max` | the strict choice; `median` and `rms` are looser |
| `reset_window_on_term_switch` | `True` | the window compares refits at a fixed model |
| hard cap | `30 * d * nmax` | safety stop, five times the `6*d*nmax` guideline |

## Checkpointing and resume

Every computed point is appended to the results table: the geometry, both
energies, the achieved angles, every instance angle, and **the failures with
their reasons**. Nothing is dropped silently.

* A crashed run **resumes** from the table. Stored targets are marked used in
  the sampler, so **no reference calculation is ever repeated**.
* A **refit with different settings costs nothing** -- see
  `parametrizani2 refit`.
* Failed points are **logged and excluded**, never fitted as NaN or as garbage
  (`SamplePoint.ok=False` plus a reason; the driver counts and reports them).

## Batching and parallelism

Points within a batch are independent, so a batch is one multiprocessing map.
The default `batch_size = 4` is small enough that the refit still happens often
(the thesis adds 1-2 points per refit) and large enough to keep a pool busy.

With `n_workers > 1` the driver needs a **picklable factory** rather than a
built computer: an ANI model and an OpenMM context cannot be pickled and must
be constructed inside each worker.
