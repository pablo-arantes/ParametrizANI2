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
points needed to determine `2 * d * nmax` parameters grows **linearly** in `d`,
while the grid grows exponentially.

## The modes

| mode | what it does | why it exists |
|---|---|---|
| **`grid-random`** (default) | uniform **without replacement** over the nodes of a `d`-dimensional grid | the thesis's "gridded random" method, which its guidelines were measured on. The grid enforces spread; the randomness removes the energy bias. |
| `sobol` | a scrambled Sobol' low-discrepancy sequence **snapped to the same grid**, duplicates discarded | tests whether better spread converges faster. Snapping keeps the candidate set identical to `grid-random`, so only the *order* differs. |
| `continuous-random` | uniform on the torus, no grid | checks that the grid discretization is not itself the error floor |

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

Measured on the 1-butanol 2-D ground truth (576 nodes, five seeds,
`grid-random`, batch 2; full-grid-fit floor 0.3938 kcal/mol, default-GAFF2
baseline 0.7538 kcal/mol):

| question | answer |
|---|---|
| when does the fit beat default GAFF2? | at the **hard minimum**, `N = 22` |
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

**The default has not been moved.** That table is five seeds on one molecule,
and `cv_tol` is a fitting default, so it will be settled across both the 2-D
and 3-D ground truths before the shipped value changes. Until then:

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
