# Sampling, the active loop, checkpointing, and the ground-truth grids

**Agent C, Phase 1.** Covers `parametrizani2/sampling.py`, `driver.py`,
`store.py`, `benchmarks/ground_truth/` and `benchmarks/preliminary_convergence.py`.

Scientific basis for the sampling strategy and its point-count guidelines:
C. Hopkins, PhD thesis, University of Florida, Ch. 3 (Roitberg group).

---

## 1. Sampling modes and their defaults

`sampling.Sampler` draws target points on the `d`-dimensional torus, always
wrapped to the canonical half-open interval `[-180, 180)` via
`types.wrap_deg`, so `+180` and `-180` are one point and can never be drawn
twice.

| mode | what it does | why it exists |
|---|---|---|
| **`grid-random`** (default) | uniform **without replacement** over the nodes of a `d`-dimensional grid | the thesis's "gridded random sampling", the method its convergence guidelines were measured on |
| `sobol` | scrambled Sobol' low-discrepancy sequence, **snapped to the same grid**, duplicates discarded | tests whether a better-spread point set converges in fewer points; snapping keeps the candidate set identical to `grid-random`, so only the *order* differs |
| `continuous-random` | uniform on the torus, no grid | checks that the grid discretisation is not itself the error floor |

### Defaults, and the reason for each

| knob | default | justification |
|---|---|---|
| `mode` | `grid-random` | The thesis compared MD-cluster sampling (random and polar-gridded) against random selection off a `d`-dimensional grid and found the gridded random method better *both* over the full surface and near the minima. Gridding is what enforces spread; randomness is what removes the energy bias. |
| `grid_step_deg` | **15** (24 nodes/dim) | Two independent reasons. (i) Resolution: the thesis used 5 deg for 1-butanol and 20 deg for the sulphur systems and saw the same behaviour, so the step is not critical for accuracy; 15 deg keeps the node set small (`24**2 = 576`, `24**3 = 13,824`). (ii) **Identifiability** (section 1.1): the step decides which periodicities the fit can see at all, and 15 deg is alias-free for the whole default `gaff` basis with margin. |
| `basis_periodicities` | `(1,2,3,4,6)` | Matches `FitSettings.periodicities`, so the step can be checked against the basis the fit will actually use. |
| `on_alias` | `warn` | A step that aliases the basis warns loudly; `"raise"` refuses. There is deliberately **no** silent option. |
| `batch_size` | 4 | Points in a batch are independent, so a batch is one multiprocessing map. 4 is small enough that the refit still happens often (the thesis adds 1-2 points per refit) and large enough to keep a pool busy. |
| `seed` | 0 | Everything is a pure function of it. |
| `dedup_tol_deg` | 1e-6 | Matches `FitSettings.dedup_tol_deg`. |
| `sobol_scramble` | True | An unscrambled Sobol' sequence starts at the origin, which would put the first point at `(-180, ..., -180)` in *every* run. |
| `sobol_chunk` | 64 | Fixed, not tied to `batch_size`, so the point sequence stays batch-size independent. |
| `perm_max_nodes` | 5,000,000 | Up to this many nodes the sampler materialises an explicit random permutation: exact, O(1) per draw, and batch-size independent. Above it (`d >= 5` at 15 deg) it falls back to rejection sampling, which is still without replacement but only reproducible for an identical call history. Documented in the docstring. |

### Guarantees, all tested

* **Reproducibility.** Same seed, same sequence; different seed, different
  sequence (`test_same_seed_same_sequence`,
  `test_different_seed_different_sequence`).
* **Batch-size independence.** 20 points drawn as 5x4, as 2x10 and one at a
  time are the same 20 points in the same order, in all three modes
  (`test_sequence_is_batch_size_independent`). This is what makes a resumed
  run identical to an uninterrupted one.
* **No replacement.** Draining a 24-node `d=1` grid yields all 24 nodes
  exactly once and then raises `SamplerExhausted`; 300 draws from a 576-node
  grid contain no duplicate. Sobol' snapped to a 24-node grid *does* collide
  (24 is not a power of two, so the binary strata do not line up); the
  collisions are dropped, **counted** (`sobol_duplicates`) and reported in
  `Sampler.state()`.
* **Resume.** `mark_used(targets)` removes already-computed points from the
  stream; the continuation is exactly the tail of the same seeded sequence
  (`test_mark_used_prevents_redrawing`). Targets that are *not* grid nodes —
  a resume with a changed step, or points from `continuous-random` — are
  counted in `offgrid_used` and logged, never silently ignored.
* A partial batch (fewer candidates left than requested) comes back as a
  shorter list with a warning; only a fully exhausted sampler raises.

### 1.1 The step decides which periodicities exist at all

Agent B found, and proved on the real design matrix, that the grid **step**
controls identifiability independently of the basis. `sampling.alias_report`
now implements the rule and `SamplingSettings` enforces it. On the nodes
`phi_k = -180 + k*h`:

| condition | consequence |
|---|---|
| `n*h = 0 (mod 180)` | `sin(n*phi) = 0` at **every** node: the *phase* of periodicity `n` is unidentifiable, and no number of extra points recovers it |
| `n*h = 0 (mod 360)` | `cos(n*phi)` is constant: the cosine column **is** the constant column |
| `(n ± n')*h = 0 (mod 360)` | the columns of `n` and `n'` coincide (up to the sign of the sine), so both are dependent |

`alias_report` returns each finding separately plus
`lost_columns_per_set`, and `check_identifiable` warns (default) or raises.
`coarsest_alias_free_step` answers the practical question.

For the default `gaff` basis `{1,2,3,4,6}` the rule predicts:

| step | verdict | lost columns per parameter set | identifiable total |
|---|---|---|---|
| 5-24 deg | **clean** | 0 | `1 + 10d` |
| **30 deg** | aliased | 1 (`sin(6 phi) = 0`) | `1 + 9d` |
| 36 deg | aliased | 2 (`n=4` and `n=6` coincide) | `1 + 8d` |
| 45 deg | aliased | 3 | `1 + 7d` |
| **60 deg** | aliased | 5 (`sin3`, `sin6`, `cos6 = const`, `cos4 = cos2`) | **`1 + 5d`** |

Those predictions are cross-checked **against Agent B's engine** in
`test_alias_rule_predicts_the_measured_rank_loss`: for `d = 1` and `d = 3`,
at 15 / 30 / 60 deg, the predicted column loss equals the measured
`n_params - rank` exactly — including the `rank 16` of the 31-column `d = 3`
fit at 60 deg that B measured on `ref_3d.dat`.

Two consequences recorded here:

* **The 15 deg default is safe with margin, and 20 deg is too.** The
  coarsest alias-free step for the `gaff` basis is **24 deg**, not 15, so the
  20 deg `ccssco` ground-truth grid supports the full basis (as B
  independently confirmed). The first *conventional* coarser choice, 30 deg,
  is the one that breaks, by killing the `n = 6` phase. The default is not
  lowered below 15 deg.
* **A coarser basis tolerates a coarser step.** `coarsest_alias_free_step`
  gives 30 deg for the `hopkins` basis `{1,2,3,4,5}` and 45 deg for
  `{1,2,3}`, so `basis_periodicities` is a setting rather than a constant.

---

## 2. The active loop

`driver.ActiveLoop` runs: choose batch -> geometry -> reference constrained
optimization -> restrained MM minimization -> store -> refit -> convergence
test.

### Seams for Phase 2

Agent A is still benchmarking conformer generation, so the three expensive
stages and the fit sit behind narrow protocols with working defaults:

| protocol | the one method | Phase 2 module |
|---|---|---|
| `GeometrySource` | `geometry_at(target, hint=None) -> (natoms, 3)` | `conformers.py` (Agent A) — still a seam |
| `ReferenceEngine` | `optimize(target, positions) -> ReferenceOutcome` | `reference.py` — real version in `benchmarks/ground_truth/generate.py` |
| `MMEngine` | `minimize(target, positions) -> MMOutcome` | `mm.py` — ditto |
| `Fitter` | `fit(points) -> FitResult`, `evaluate(fit, angles) -> array`, `n_free_params` | `fitting.py` — **done, Agent B's engine is wired in** |

Swapping a real module in is a one-line change: build a `PointComputer` from
the three engines and pass the real `Fitter` to `ActiveLoop`. Nothing in
`driver.py` knows any chemistry.

**The fitter seam is already closed.** `main` was merged into this branch and
`driver.ProductionFitter` adapts Agent B's engine to the `Fitter` protocol:
`fit` calls `fitting.fit_surface` (so the real preprocessing, weighting,
forward-stepwise term selection and rank diagnostics all run) and `evaluate`
calls `fitting.amber_correction` on the exported parameter sets, so the
convergence metric is computed from the very terms that will be written to
the frcmod. `make_fitter` returns it whenever `parametrizani2.fitting`
imports — which it now does — and falling back to the stub is logged as a
warning, so a run can never quietly end up on the placeholder.
`ActiveLoop`'s default fitter is `make_fitter(d)`, i.e. **the loop runs on
B's engine by default**. `MinimalLLSFitter` is kept only as the
no-dependency fallback and as a cross-check (one test asserts the two agree
to 1e-6 on a noiseless surface).

One honest caveat: `ProductionFitter` forces `design_mode="nominal"`, because
the instance-aware `shared` mode needs the `TorsionInstance` list that only
Phase 2.5's topology code can supply. The substitution is appended to
`FitResult.warnings` rather than made quietly, and `fitting.build_fit_data`
is the entry point to switch to once instances are available. The
ground-truth grids already store every instance angle, so nothing has to be
recomputed for that switch.

`n_free_params` deliberately reports the **full** basis size, not the size of
the subset the greedy search keeps: it sets `n_min`, and that budget has to
cover the largest model the search may choose.

`GeometryHint` carries the nearest already-optimized point (periodic
distance) for Agent A's warm-start / "gentle twisting" strategy. It is
**off by default** (`use_warm_start_hint=False`) because it makes the result
depend on the order points were computed in, which costs reproducibility;
the warm-start strategy turns it on deliberately.

`Fitter.evaluate` is the seam the convergence test needs: it evaluates a
`FitResult` on an arbitrary `(M, d)` array of driven-dihedral values. The
default implementation works off `FitResult.parameter_sets` in the exported
AMBER form `pk*(1 + cos(n*phi - phase))`, so it will accept Agent B's
`FitResult` unchanged.

### The default implementations

* **`SyntheticSurface`** implements all three engine protocols analytically,
  so the loop is runnable and testable *today* with no RDKit, no OpenMM and
  no ML potential. `E_ref - E_MM` is **exactly** an additive Fourier series
  with planted amplitudes and phases, and `E_MM` is deliberately coupled
  across the dihedrals (as the real one is). It also offers deterministic
  failures (`fail_prob`, `fail_stage`), deterministic angle jitter (to mimic
  the two sides relaxing independently) and deterministic noise — all keyed
  by the target, so a point computed twice gives the same answer.
* **`MinimalLLSFitter`** is the fallback: a small cos/sin least-squares fit
  of `E_ref - E_MM` with one global constant (DESIGN section 3.1),
  column-scaled `lstsq` with an explicit `rcond`, reported `rank`/`cond`,
  k-fold CV RMSE, and tying of dihedrals that share a `quartet_key`. It
  **deliberately does not** implement the `shared` instance-sum design
  matrix, `phase_mode="symmetric"`, term selection, or the `v1` compatibility
  basis; anything unsupported that is requested is recorded in
  `FitResult.warnings` rather than ignored. It recovers the planted
  coefficients to `1e-8` and its training/CV RMSE on a noiseless synthetic
  surface is 0 to `1e-9`. It is **not** the production path — see above.

### Loop defaults

| knob | default | justification |
|---|---|---|
| `n_min` (points before the first fit) | `2 * fitter.n_free_params` | With the default `gaff` basis that is `2*(1 + 10d)`, i.e. about `4*d*nmax` — the thesis's "comfortable" threshold. The hard minimum `2*d*nmax` is the parameter count itself, where the system is only just overdetermined; section 5 below shows what the fit looks like there (RMSE 2.5 +- 2.3 kcal/mol for 1-butanol: unusable). |
| `max_points` | `30*d*nmax` | 5x the `6*d*nmax` guideline — a safety stop, not a target. |
| `max_attempts` | `3*max_points + 50` | A systematically failing setup cannot loop forever. |
| `max_consecutive_failures` | 20 | That many in a row means the setup is broken, not the points. |
| `refit_every` | 1 | Refit after every batch, as in the thesis's incremental build-up. |
| `n_workers` | 1 | In-process and fully deterministic by default. `> 1` requires a *picklable* `computer_factory`, because an ANI model or an OpenMM context cannot be pickled and must be built once per worker, not once per point. |
| `mp_context` | `spawn` | `fork` plus an already-initialised torch model is a classic deadlock. |
| `rebuild_convergence_on_resume` | True | See below. |

Each worker is forced single-threaded (`torch.set_num_threads(1)` plus
`OMP_NUM_THREADS=1` in the pool initializer); without this every worker
spawns as many BLAS threads as there are cores and the pool thrashes.

### Reported point counts against the guidelines

`DriverResult.report()` always prints the observed `n_ok` against
`2*d*nmax` (hard minimum), `4*d*nmax` (beats default GAFF) and `6*d*nmax`
(reasonable without exception), says which were reached, and states how many
points the full grid would have cost at the sampling step.

### No silent failures

A point whose geometry generation, reference optimization or MM minimization
fails — including an unexpected exception — is stored with `ok=False` and a
reason string prefixed by the stage (`geometry:`, `reference:`, `mm:`,
`energies:`), counted in `failure_reasons`, printed by `report()`, and
**excluded from every fit**. `MinimalLLSFitter` raises rather than fit
nothing, flags an underdetermined system loudly, returns `rmse_cv = None`
rather than fabricate a number when there are too few points for every
fold's training set to exceed the parameter count, and records how many
points it excluded. A diagnostic that was obtained before the failure (the
reference energy of a point whose MM side then failed, say) is kept, so the
failure is auditable rather than a black hole.

---

## 3. The convergence criterion, precisely

Convergence requires **both** criteria below, and stops in any case at a hard
cap. Every quantity is a field of `ConvergenceState`, logged per iteration.

### Criterion 1 — the fitted correction has stopped moving

After each refit `i`, the fitted torsion correction is evaluated
**analytically on the full grid** — no chemistry, just the Fourier series —
and **mean-centred**:

```
c_i = E_corr(fit_i) on the grid,  c_i <- c_i - mean(c_i)
corr_change_i = max over grid nodes of | c_i - c_{i-1} |
```

Mean-centring is required, not cosmetic: the AMBER `pk*(1 + cos)` form
carries an arbitrary constant `sum pk`, and only the *shape* of the
correction is physics (DESIGN section 3.3). The criterion is met when

```
max( corr_change_{i-k+1}, ..., corr_change_i ) < tol      (default tol = 0.05 kcal/mol, k = 5)
```

so it needs `k + 1 = 6` refits before it can possibly fire. `tol = 0.05` is
half of the thesis's 0.1 kcal/mol "same answer as the full scan" criterion,
so the stopping rule is stricter than the accuracy claim it supports.

**Which grid the metric uses: 5 deg, independent of the sampling step.**
The metric is a *maximum* over grid nodes, so a coarse metric grid is blind
to exactly the high-periodicity components that are still moving. Measured:
a pure `cos(6*phi - 37 deg)` sampled on a 15 deg grid has a maximum
absolute value of **0.799** instead of 1.0 — a 20% underestimate of any
`n = 6` change — because 15 deg samples the `n = 6` component only four
times per period. At 5 deg it is 0.993, a 0.8% underestimate. So
`ConvergenceSettings.grid_step_deg` defaults to **5 deg** and is deliberately
decoupled from `SamplingSettings.grid_step_deg`; the step is also run through
the alias check of section 1.1, because a metric grid that aliases the basis
cannot see the aliased terms change at all. The cost is small, since the grid
is analytic: `72**3 = 373,248` nodes at `d = 3`, **73 ms per refit**, 3 MB
per stored surface, and only `window + 1` surfaces are kept.

If the grid would exceed `grid_max_nodes` (default 500,000, which lets the
full 5 deg grid through up to `d = 3`) a fixed, seeded random subset of that
size is used instead and the fact is recorded in `ConvergenceState.notes`.

### Criterion 2 — the CV RMSE has stopped improving

With `cv_window = k` (default 5):

```
cv_improvement = min(cv values before the window) - min(cv values inside the window)
criterion met when cv_improvement <= cv_tol      (default 0.01 kcal/mol)
```

The plateau therefore has to have *started before* the window: an
improvement inside the last `k` refits still counts as improving. If the
fitter reports no CV RMSE at all, the criterion is reported as `None` with a
note saying so, and it cannot block convergence — there is nothing to test,
and that is said out loud rather than silently treated as a pass.

### Hard stops

`max_points` (default `30*d*nmax`), `max_attempts`, a sampler that has run
out of candidates, and `max_consecutive_failures`. Each produces a distinct,
printed `stop_reason`.

**Important caveat, measured on real data:** criterion 1 as specified (the
*maximum* of the last `k` changes below `tol`) usually does **not** fire
within the hard cap on the real ANI-2x surface, even though the fit it is
holding is already at the full-grid floor. Section 6 quantifies this and
names the two causes. The default is unchanged, because it is the specified
criterion; the diagnosis is reported instead of being papered over.

### Unit-tested on a known answer

`tests/test_driver.py` drives the monitor with a *scripted* fitter whose
sequence of corrections and CV values is prescribed, so the iteration at
which convergence must be declared is known exactly:

* an amplitude that jumps once and then freezes converges at refit 7 and not
  before (5 consecutive small changes first become available there);
* the global constant `FitResult.constant` changes every refit and must never
  move the criterion (it does not: `corr_change == 0`);
* a steady change of 0.04 kcal/mol passes a 0.05 tolerance and fails a 0.03
  one;
* a frozen correction with a still-falling CV RMSE does **not** converge;
* a CV plateau that predates the window does, and one that starts inside it
  does not;
* `require_cv=False` converges on criterion 1 alone;
* a fitter that returns no CV value is reported as `cv_ok=None` with a note
  and does not block.

---

## 4. Checkpointing and resume

`store.PointStore` is append-only and deliberately boring. No extra
dependency (the package core is numpy + scipy), per-point durability without
a rewrite, and a table a human can read with `head`.

```
<root>/meta.json      run metadata, atomic (temp file + os.replace)
<root>/points.jsonl   one JSON object per point, append-only, flush + fsync each
<root>/geoms.bin      fixed-stride float64 records, 2 per point (ref + MM), fsync'ed
```

**What is persisted per point:** target angles; achieved angles on *both*
sides; both energies; the restraint-penalty diagnostic; every torsion-instance
angle; both geometries; the geometry strategy; the wall time; `ok` and the
reason. That is everything a later fit could want, which is what makes the
key property true:

> **A refit with different settings costs nothing.** Different basis,
> different `angle_source`, different weights, a different acceptance rule —
> all of it reads the table. No reference calculation is ever repeated.

`PointStore.open(root, load_geometries=False)` skips reading `geoms.bin`
entirely for exactly that case.

### Crash safety

The geometry record is written and `fsync`-ed **before** the matching JSON
line, so a crash can leave an orphan geometry record (harmless dead space)
but never a JSON line pointing at coordinates that are not there.

On open the store repairs itself and **counts** every repair in
`StoreRecovery`:

* an incomplete final JSON line is truncated **on disk** (not merely skipped
  in memory — otherwise the next `append` would concatenate onto the fragment
  and corrupt a second, good record; this was a real bug caught by the
  crash test) and counted in `truncated_json_lines`;
* `geoms.bin` is truncated to a whole number of records, the stray bytes
  counted in `truncated_geometry_bytes`;
* a point whose geometry record was lost keeps its energies and is counted in
  `points_missing_geometry` — the expensive part survives;
* an unparsable line anywhere is dropped and counted;
* duplicate `point_id`s are counted.

`StoreRecovery.clean` and `.summary()` make all of that inspectable, and a
non-clean open logs a warning.

### Resume semantics

`PointStore.open_or_create` loads every stored point, failures included, and
reports the next free `point_id`. `ActiveLoop._resume` marks the stored
targets used in the sampler, so nothing is recomputed — and because
convergence is a function of the *sequence* of fits, not of the final point
set, it also **replays the refits** an uninterrupted run would have done, on
growing prefixes of the stored points at the live cadence
(`rebuild_convergence_on_resume`, capped at `resume_refit_max = 400` refits,
above which the window starts empty and a warning says the run may add more
points than an uninterrupted one would). Refitting is purely analytic, so the
replay is cheap.

Tested: a run stopped at `max_points` and resumed produces **the same total
point count and the identical target sequence** as the uninterrupted run
(`test_resume_reproduces_an_uninterrupted_run`); and a run resumed after a
simulated `SIGKILL` mid-write loses nothing expensive and still converges
(`test_resume_after_a_crash_loses_nothing_expensive`).

Reopening a store whose `format_version`, `natoms`, `d`, `molecule` or
`dihedrals` disagree with the requested ones **raises**: two different
molecules must never share a table.

---

## 5. Ground-truth generation log

Three full relaxed grids, under `benchmarks/ground_truth/`, with
[their own README](../benchmarks/ground_truth/README.md) documenting exactly
how each was produced, and `loader.py` to read them. Generated through
`driver.compute_target_list` — the same code path the active loop uses — so
they are also an integration test of the driver, the store and the resume
logic.

Per node: the constrained **ANI-2x** optimization (ASE `FixInternals` holding
all `d` dihedrals, `fmax = 0.01` eV/A, `steps = 500`, LBFGS); the restrained
**MM** minimization with every torsion sharing a driven central bond zeroed
and the restraint energy **subtracted**; and the **default GAFF2**
minimization with the torsions untouched, which gives Phase 3 its baseline
RMSE. Also the achieved angles on all three surfaces, every torsion-instance
angle on both the reference and MM geometries, the LBFGS step count and final
`fmax`, and the angle errors.

| grid | `d` | step | nodes | usable | failed | CPU-seconds | wall time, 8 workers | table | geoms |
|---|---|---|---|---|---|---|---|---|---|
| `butane` (`CCCC`) | 1 | 10 deg | 36 | 36 | **0** | 32 s | 8.7 s | 13 KB | 13 KB |
| `butanol` (`CCCCO`) | 2 | 15 deg | 576 | 576 | **0** | 653 s | 90 s | 205 KB | 190 KB |
| `ccssco` (`CCSSCO`) | 3 | 20 deg | 5,832 | 5,828 | **4** (0.07%) | 15,968 s | 37.2 min | 1,150 KB | 1,778 KB |

"CPU-seconds" is the sum of the per-point compute times (independent of how
many workers were used, and stored per point); the wall time next to it is
what 8 single-threaded workers on 11 cores actually took. That is a 7.8x
speed-up on `butanol` and 7.1x on `ccssco` (4.4 CPU-hours in 37 minutes),
i.e. the batches parallelise essentially perfectly, as expected for
independent points. All six committed files total **3.27 MB**.

`ccssco` is CH3CH2SSCH2OH at **20 deg**, i.e. exactly the thesis's
18x18x18 = 5,832 grid. The 30 deg fallback was not needed. Everything is
committed; nothing had to be left out for size. The gitignored
`work/<name>/store/` holds the resumable `PointStore` for anyone who wants to
add nodes later.

Measured surfaces:

| grid | `E_ref` span | `E_MM` span (zeroed) | **GAFF2 baseline RMSE** | full-grid fit RMSE |
|---|---|---|---|---|
| `butane` | 5.07 kcal/mol | 1.90 | 0.0705 | 0.0166 |
| `butanol` | 14.42 kcal/mol | 10.38 | 0.7538 | 0.3938 |
| `ccssco` | 28.60 kcal/mol | 31.85 | **3.1982** | 1.8297 |

RMSEs are against the ANI-2x surface on relative energies with the optimal
constant removed. The "full-grid fit RMSE" is the floor the additive
AMBER/GAFF torsion form can reach on this reference surface at all — for
1-butanol the additive form cannot do better than 0.394 kcal/mol no matter
how many points it sees, which is a limitation of the functional form, not of
the sampling (DESIGN section 11.5 keeps CMAP as the stretch goal for exactly
this).

Two things stand out in the `d = 3` row and both matter for Phase 3.
**GAFF2 is far worse on the disulphide system** (3.20 kcal/mol, against 0.75
for 1-butanol and 0.07 for butane), so there is much more room to improve —
which is presumably why the thesis chose this system for its 3D case. And the
**floor is high**: even the full 5,828-node fit only reaches 1.83 kcal/mol, so
the additive form genuinely struggles here. That is consistent with the
thesis's own observation that its `C-C-S-S`/`C-S-S-C` fit was "not quite as
well behaved" as the others, and it means a Phase 3 headline of "the sparse
fit matches the full scan" will be easier to reach on this system than "the
sparse fit reproduces ANI-2x". The `d = 3` fit is full rank (31/31,
`cond = 1.07`), confirming that the 20 deg grid supports the whole basis.

### Failures, honestly

**4 failed nodes out of 6,444 across the three grids** (0.06%): zero in
`butane`, zero in `butanol`, and 4 of 5,832 in `ccssco`, every one of them

```
reference:ValueError: FixInternals.adjust_positions did not converge.
```

i.e. ASE could not project the geometry onto all three dihedral constraints
at once. That is a backend exception, and it shows the no-silent-failure path
working end to end: the exception was caught, turned into a stored point with
`ok=False` and the exception text as its reason, counted, reported, and
excluded from every fit. The 4 nodes are still in the committed file so the
hole is visible rather than invisible. I did not retry them with a different
starting geometry: 0.07% of a grid is not worth a special case, and a
documented hole is more honest than a quietly patched one.

That record was not true of the first attempt, and the reason is worth
recording:

the first `ccssco` run rejected 189 of its first 2,910 nodes (6.5%) on a
restraint-penalty threshold of 0.5 kcal/mol. Inspecting them showed the
restrained MM minima sat only **2.4-8.3 deg** (median 4.0) from the requested
angle — never worse. Those are not failures: the grid step is 20 deg, so the
point has not moved anywhere near a neighbouring node, and the fit measures
the angle where `E_MM` actually is (`angle_source="mm"`, DESIGN section 3.4),
so a point reached at 176 deg instead of 180 deg is perfectly usable. The
0.5 kcal/mol threshold was throwing away good physics in exactly the strained
regions the fit most needs.

The acceptance test is now stated in **degrees** — `angle_error > 10 deg`,
half the coarsest grid step, meaning the point has effectively slid towards a
neighbouring node — and the restraint penalty is a pure diagnostic that only
sets a `penalty_flagged` flag. All three grids were regenerated from scratch
under the new rule.

How well the two sides actually held their targets, on the committed grids:

| grid | max reference angle error | max MM angle error | max restraint penalty | median / max LBFGS steps |
|---|---|---|---|---|
| `butane` | 0.0000 deg | 0.47 deg | 0.0080 kcal/mol | 18 / 26 |
| `butanol` | 0.0000 deg | 1.98 deg | 0.2253 kcal/mol | 34 / 64 |
| `ccssco` | 0.0000 deg | 8.52 deg | 4.2438 kcal/mol | 50 / 214 |

The ASE `FixInternals` constraint holds the reference dihedrals **exactly**
on all three grids; all the angle slack is on the MM side, which is precisely
why `angle_source` defaults to `mm` — the correction is evaluated where
`E_MM` was evaluated. No node came close to the 500-step LBFGS limit (worst
case 214 of 500).

The `ccssco` row is the retrospective justification for the rule change: its
worst MM deviation is 8.5 deg, inside the 10 deg tolerance but carrying a
4.24 kcal/mol restraint penalty — **eight times** the 0.5 kcal/mol threshold
the first attempt used. A penalty-based rule would have discarded the most
strained parts of precisely the surface that needs fitting most.

Failed nodes, when there are any, are **kept in the committed files** with
their reason and whatever numbers were obtained, so the failure rate is
auditable and a different acceptance rule can be applied later without
recomputing anything. `gt.mask()` selects the usable ones.

### A known limitation of these grids

The reference and MM sides relax **independently from the same starting
geometry** (v1's behaviour, and the cheapest option). Their achieved angles
and their other internal coordinates therefore differ slightly; that
difference is stored, not hidden, and DESIGN section 11.1 — whether `E_MM`
should instead be a single point at the reference geometry — remains the
largest open physics judgement in the project. These grids contain what is
needed to answer it either way, because both geometries are saved.

---

## 6. First look at convergence (PRELIMINARY)

Run with `benchmarks/preliminary_convergence.py`. Since `main` was merged in,
this now uses **Agent B's engine** (`ProductionFitter`, `term_search="greedy"`
by default), not a stub. It is still labelled preliminary because it is a
single reference surface per `d`, 10-20 seeds, one `angle_source`, and no
near-minima analysis — Phase 3 owns the real validation.

Method, following the thesis: a ground-truth grid *is* a full relaxed scan,
so "sampling" is choosing a subset of its nodes. For each mode and each of
20 seeds the point set is built up 2 points at a time, refitted after every
batch, and the fitted surface `E_fit = E_MM + E_corr` is scored against the
ANI-2x reference over **every** node of the full grid (relative energies,
optimal constant removed). The study starts at the hard minimum (the full
basis parameter count) rather than at the driver's `n_min`, precisely to see
what happens in the under-sampled region.

### 1-butanol, `d = 2`, 576-node grid, 20 runs per mode

GAFF2 baseline **0.7538** kcal/mol. Full-grid fit (the floor) **0.3951**
kcal/mol with greedy selection, **0.3938** with the full fixed basis — i.e.
the 13 extra cos/sin columns the full basis carries buy **0.001 kcal/mol**.
The greedy search keeps `{1,2,3}` on `c3-c3-c3-c3` and `{1,2,3,4}` on
`c3-c3-c3-oh`.

Production engine, `term_search="greedy"`:

| N | `grid-random` RMSE | terms kept | `sobol` RMSE | |
|---|---|---|---|---|
| 22 | 0.7464 +- 0.3166 | 4.1 | 0.6570 +- 0.3251 | `2*d*nmax = 20`, hard minimum |
| 24 | 0.6234 +- 0.1723 | 4.4 | 0.6171 +- 0.1582 | |
| 40 | 0.4908 +- 0.0507 | 5.0 | 0.4776 +- 0.0475 | `4*d*nmax = 40` |
| 60 | 0.4657 +- 0.0195 | 5.9 | 0.4310 +- 0.0169 | `6*d*nmax = 60` |
| 102 | 0.4255 +- 0.0155 | 5.5 | 0.4133 +- 0.0081 | |
| 160 | 0.4116 +- 0.0056 | 6.1 | 0.4036 +- 0.0039 | |

| | `grid-random` | `sobol` |
|---|---|---|
| median N to beat GAFF2 | **22** | **22** |
| median N within 0.1 kcal/mol of the full-grid fit | **34** | **28** |
| runs that never got there (of 20) | 0 / 0 | 0 / 0 |
| fits that were rank deficient, at any N | **0%** | **0%** |

Same study with term selection switched off (`--term-search none`), i.e. the
full 21-column basis forced at every N — this is what my stub was doing:

| | fixed full basis | greedy |
|---|---|---|
| RMSE at N=22 (`grid-random`) | 2.4723 +- **2.2952** | 0.7464 +- 0.3166 |
| RMSE at N=40 | 0.5337 +- 0.0630 | 0.4908 +- 0.0507 |
| RMSE at N=160 | 0.4111 +- 0.0056 | 0.4116 +- 0.0056 |
| median N to beat GAFF2 | 29 | **22** |
| median N within 0.1 of the floor | 45 | **34** |

**Findings.**

1. **Term selection roughly halves the points needed.** With B's greedy
   search the fit matches the 576-node full-scan answer to 0.1 kcal/mol at a
   median of **34 points** (`grid-random`) or **28** (`sobol`) — a **17-21x**
   saving — against 45 and 43 with the full fixed basis. It also beats GAFF2
   immediately, at the hard minimum `2*d*nmax = 20`, where the fixed basis
   needs 29.
2. **It removes the catastrophic-variance region entirely.** At N=22 the
   fixed basis gives 2.47 +- 2.30 kcal/mol — worse than GAFF2 and wildly
   run-dependent — while greedy gives 0.75 +- 0.32 and **not one** rank
   deficient fit at any N in any run. The mechanism is visible in the "terms
   kept" column: the search spends 4 terms at N=22 and only ~6 at N=160, so
   it never asks the data for parameters the data cannot support. (A
   deliberately degenerate 60-point subset confirms the hazard the search
   avoids: forced onto the full basis it goes rank deficient and its
   minimum-norm solution extrapolates to 1.4e7 kcal/mol off the sampled
   region. Loudly warned by the engine, but garbage.)
3. **The thesis's guidelines remain the right operational advice**, and are
   now conservative. `4*d*nmax = 40` puts every run comfortably below GAFF2
   with a 6x smaller spread than at the minimum; `6*d*nmax = 60` gets the
   spread to +-0.02 kcal/mol. The driver's `n_min = 2 * n_free_params` (42
   points here) therefore sits in the safe region by construction.
4. **Sobol' is consistently, modestly better.** Lower mean RMSE at *every* N
   in both configurations, a smaller spread, and it reaches the full-fit
   threshold ~6 points earlier (28 vs 34). The gain is real but small next to
   the 0.395 kcal/mol floor — worth keeping as an option, not worth changing
   the default on one system. Phase 3 should test it at `d = 3`, where spread
   matters more.
5. **The floor is the functional form, not the sampling.** Both modes
   asymptote to 0.40-0.41 kcal/mol, the full-grid fit. No amount of sampling
   goes below it, and neither do 13 extra basis columns; only cross terms
   (CMAP, DESIGN section 11.5) would.

### butane, `d = 1`, 36-node grid, 20 runs per mode

GAFF2 baseline 0.0705 kcal/mol; full-grid fit 0.0166 kcal/mol.

| N | `grid-random` | `sobol` | |
|---|---|---|---|
| 11 | 0.0810 +- 0.0131 | 0.0778 +- 0.0119 | `2*d*nmax = 10` |
| 20 | 0.0365 +- 0.0194 | 0.0254 +- 0.0123 | `4*d*nmax = 20` |
| 30 | 0.0186 +- 0.0022 | 0.0182 +- 0.0016 | `6*d*nmax = 30` |
| 36 | 0.0171 +- 0.0013 | 0.0171 +- 0.0013 | the whole grid |

Mostly converged by 20 points, matching the thesis's 1D cases. Two caveats:
GAFF2 is already very good on butane (it was fit to molecules like it), so
the margin is thin — a median of 13 points to beat it; and the "within 0.1
kcal/mol" criterion is vacuous here because the entire surface RMSE is
smaller than 0.1. Worth recording: with the full fixed basis one `sobol` run
at N=11 produced an RMSE of ~38 kcal/mol from a near-singular design matrix
(SD 8.5 across runs); with greedy selection that failure mode is **gone**
(SD 0.012). That is the single clearest argument for the engine default.

### CH3CH2SSCH2OH, `d = 3`, 5,832-node grid, 10 runs per mode

The grid finished in time to run this too — the thesis's 3D case, same
18x18x18 node set. GAFF2 baseline **3.1982** kcal/mol, full-grid fit (the
floor) **1.8302**, 31 free parameters in the full basis, hard minimum
`2*d*nmax = 30`. The full-grid fit keeps `{1,2,3}` on `c3-c3-ss-ss`,
`{1,2,3,4}` on `c3-ss-ss-c3` and `{1,2,3,4,6}` on `oh-c3-ss-ss`.

| N | `grid-random` RMSE | `sobol` RMSE | |
|---|---|---|---|
| 33 | 3.2203 +- 0.6380 | 2.9273 +- 0.5585 | `2*d*nmax = 30` |
| 60 | 2.2620 +- 0.1035 | 2.2541 +- 0.1107 | `4*d*nmax = 60` |
| 90 | 2.1963 +- 0.0930 | 2.0586 +- 0.0836 | `6*d*nmax = 90` |
| 153 | 2.0439 +- 0.0682 | 1.9467 +- 0.0477 | |
| ~240 | 1.9170 +- 0.0000 | 1.9070 +- 0.0187 | |

| | `grid-random` | `sobol` |
|---|---|---|
| median N to beat GAFF2 | **33** | **33** |
| median N within 0.1 kcal/mol of the full-grid fit | **206** | **132** |
| runs that did not get there within 240 points | 2 / 10 | 1 / 10 |

**Findings at `d = 3`.**

1. **The GAFF point arrives at the hard minimum**, N ≈ 33 — against the
   thesis's "about 60 configurations" — and `4*d*nmax = 60` already gives
   2.26 +- 0.10 kcal/mol against GAFF2's 3.20, with a 6x smaller spread than
   at the minimum. The thesis's advice holds and is again conservative.
2. **Full-scan agreement needs 130-210 points, not 30.** The thesis saw its
   3D solutions "settle mostly after 100-120"; 132 (`sobol`) is in that range,
   206 (`grid-random`) is above it. Either way it is **28-44x** cheaper than
   the 5,832-node scan, which is the central claim of the project holding at
   `d = 3`.
3. **Sobol' matters more as `d` grows.** At `d = 2` it saved ~6 points
   (28 vs 34); at `d = 3` it saves ~74 (132 vs 206) and fails less often,
   and it is better at every N past 60. That is exactly the "spread matters
   more in higher dimension" hypothesis the mode was added to test, and it is
   the first result that would justify changing the default — on one system,
   so Phase 3 should confirm it before anyone does.
4. **This system is genuinely hard for the additive form.** The floor is
   1.83 kcal/mol, so even a perfect sparse fit leaves more error than the
   *entire* 1-butanol surface spans in RMSE terms. The thesis's remark that
   its sulphur fits were less well behaved shows up here as a high floor
   rather than as unstable fits (0% rank deficient at every N).

### The convergence criterion, not the sampling, is the weak link

The study above measures how many points a *good fit* needs. A separate
question is how many the loop needs before it can **certify** that it is
done, and running the real loop against the stored ANI-2x surface answers it
uncomfortably. (`tests/test_ground_truth.py` does this with a replay
computer that serves the ground-truth grid through the three engine
protocols, so the whole driver — sampler, batches, store, production fitter,
monitor — runs on real data with no new chemistry.)

1-butanol, `d = 2`, hard cap `30*d*nmax = 300`, 5 seeds:

| window statistic | certified convergence | N at stop | full-grid RMSE at stop |
|---|---|---|---|
| **`max`** (the specification) | **1-2 of 5** | 236-300 | 0.3995 +- 0.0006 |
| `median` | 5 of 5 | 132-248 | 0.4054 +- 0.0043 |
| `mean` | 5 of 5 | 136-280 | 0.4029 +- 0.0036 |

So with the criterion exactly as specified the loop usually runs to the cap —
**even though the surface it is holding is already at the floor** (0.3995 vs
the full-grid fit's 0.3951, against a GAFF2 baseline of 0.7538). Two causes,
both now reported per iteration rather than inferred:

1. **The change series is noisy, not monotone.** At N ≈ 300 the per-refit
   change is around 0.01-0.11 kcal/mol with a median near 0.035. The rule
   asks for the *maximum* of five consecutive draws to be under 0.05, which a
   series with that spread rarely satisfies however long it runs.
2. **Discrete term-set switches inject jumps that never decay.** With forward
   stepwise selection the active term set flips (rank 13 <-> 15 on this
   system) as points arrive, and each flip moves the analytic correction by
   ~0.1 kcal/mol in a single refit. That is a model switch, not parameters
   drifting, and no amount of extra data removes it.

What is implemented: `ConvergenceState` now always carries the max, median
and mean of the window plus a `term_set_changed` flag, and notes when a large
change coincides with a model switch, so the blocking criterion is visible.
`ConvergenceSettings.corr_statistic` keeps **`"max"` as the default because
that is the specification**; `"median"` and `"mean"` are available, are
flagged in the notes as *looser than the specification*, and certify the
same surface in 5/5 seeds at N = 132-248 for 0.005 kcal/mol more RMSE.

The recommendation I would put to Phase 3: the stopping rule, not the
sampling, is what sets the cost of a run here (~30 points for a good fit
versus 200+ to certify one). Either accept the median statistic, or — better
— make criterion 1 immune to model switching by comparing the correction only
across refits whose term set is unchanged, and treat a switch as a reset of
the window. I have not made that change, because it is a redefinition of the
criterion I was given rather than an implementation detail.

### What Phase 3 should still do

* Redo the `d = 3` study above with more than 10 seeds and past 240 points,
  and settle whether `sobol` should become the default — it is the one place
  the evidence currently points that way.
* Test the thesis's other caveat: it found one of its two *2D* sulphur fits
  (`C-C-S-S`/`C-S-S-C`) much less well behaved than the other. The `ccssco`
  grid supports both 2D sub-fits by projection, so this costs no chemistry.
* Report the near-minima RMSE as well as the full-surface RMSE; the thesis
  tracks both and they do not always move together.
* Score `angle_source="mm"` against `"ref"` (DESIGN section 11.1) on these
  grids — both geometries are stored, so it costs no chemistry.
* Switch `ProductionFitter` to `design_mode="shared"` once the
  `TorsionInstance` list is available; the instance angles are already in the
  ground-truth files.
* Settle the stopping rule (previous subsection). This is the one open item
  that changes the cost of a production run.

---

## 7. Deliverables

| file | what |
|---|---|
| `parametrizani2/sampling.py` | `grid-random` / `sobol` / `continuous-random`, grid helpers, the alias/identifiability rule |
| `parametrizani2/driver.py` | protocols, `PointComputer`, parallel batches, `ProductionFitter` (Agent B's engine) + `make_fitter` + the `MinimalLLSFitter` fallback, `ConvergenceMonitor`, `ActiveLoop`, `SyntheticSurface` |
| `parametrizani2/store.py` | `PointStore`, crash recovery, NPZ export, `load_npz` |
| `benchmarks/ground_truth/generate.py` | topology + the three real engines + resumable generation |
| `benchmarks/ground_truth/loader.py` | `load_ground_truth`, `GroundTruthGrid` |
| `benchmarks/ground_truth/README.md` | exactly how each grid was produced |
| `benchmarks/preliminary_convergence.py` | the study in section 6 |
| `tests/test_sampling.py` | 43 tests: reproducibility, batch-size independence, no replacement, the alias rule |
| `tests/test_store.py` | 16 tests: round-trip, resume, simulated crash, lost geometry, export |
| `tests/test_driver.py` | 55 tests: convergence criteria on a scripted fitter, planted-answer recovery with both fitters, the alias rule cross-checked against B's measured rank, failure accounting, parallel vs serial, resume equivalence, the `d = 3` path |
| `tests/test_ground_truth.py` | 9 loader/grid-integrity tests + a real end-to-end generation test (marked `slow`, `needs_rdkit`, `needs_openmm`, `needs_ml`, `needs_ambertools`) |

244 tests pass across the merged branch (Agent B's 121 plus these 124, of which 1 is backend-gated) with
no chemistry backend at all. The one backend-dependent test is marked and
skips cleanly when RDKit, OpenMM, ASE, TorchANI or AmberTools are missing; it
passes here (2 real `butane` nodes end to end, plus a resume that recomputes
nothing).
