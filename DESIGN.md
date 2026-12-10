# ParametrizANI2 - Design

**Status:** 0.1.0, the first public beta (2026-12-10). Phases 0-3 complete,
followed by a pre-audit revision and an independent audit
(`audit/AUDIT_REPORT.md`) whose items are tracked in `reports/SUMMARY.md`
("State at 0.1.0"). Suite totals are not quoted here because they go stale:
run `python -m pytest -q -p no:randomly` or read the CI run
(`.github/workflows/ci.yml`); `docs/testing.md` says what the suite guards.
*(This line read "571 tests pass, 20 skip cleanly" on 2026-11-24. The 20
skips were not backend-dependent tests skipping cleanly: they were invariant
tests whose fixture lived under a gitignored path, `CHANGES_PRE_AUDIT.md`
§1.)* Independent validation is in `reports/validation.md`; the short version
is `reports/SUMMARY.md`. Corrected in place, with dates, through 2026-12-10.

> *2026-12-10: the Phase 3 line below is the 2026-11-24 record and most of it
> did not survive.* Re-measured on the current grids on 2026-12-10
> (`reports/changes/final_remeasurement.md` §2-§3):
>
> - Simultaneous sparse-sampled n-D fitting works. At equal points it beats
>   every separate protocol on 1-butanol and every protocol except a
>   single-start relaxed scan on CH3CH2SSCH2OH. At equal reference
>   optimisations it loses or ties against scans that spend one optimisation
>   per point (SUMMARY §3).
> - The point count to beat the default force field is sublinear in `d` on
>   the three molecules measured: 12 / 13 / 16.5 by first passage and
>   14 / 17 / 28.5 sustained (15 / 15 / 19 and 19 / 19 / 29.5 in the shipped
>   `shared` design). "Linear in `d`" is **withdrawn**: it was censored at
>   `n_min` (SUMMARY §2).
> - "Matching the full-grid fit is superlinear, though still 17-40x cheaper"
>   is from the convergence study *(measured on the single-start grids of
>   2026-11-23, before the multi-start rebuild and the branch fixes; not
>   re-measured — `reports/data/SUPERSEDED.md`)*.
> - The stopping rule was later solved by a held-out rule (§5.1) and the
>   `nominal`/`shared` gap closed (§5.2).
>
> *(Until 2026-12-10 this note said the joint-vs-separate and
> points-to-beat-GAFF2 numbers "are being re-measured", and gave the audit-era
> "75-100%" win rate from the single-start grids.)*

**Phase 3 outcome in one line:** simultaneous sparse-sampled n-D fitting works
and beats `d` separate 1-D scans at equal cost (95-100% of draws, both
molecules, both design modes), but the point count is **linear in `d` only to
beat the default force field** - matching the full-grid fit is superlinear,
though still 17-40x cheaper than a full relaxed scan. Four items in §11 are now
resolved by measurement and are marked below; the stopping rule (§5.1) and the
`nominal`/`shared` gap (§5.2) are confirmed as real, unsolved problems.

Fit `d >= 1` torsions **simultaneously** on the full `d`-dimensional dihedral
surface, sampling that surface **sparsely and randomly** instead of scanning it
exhaustively.

Credits: Rotational Profiler (Rusu *et al.*) for the analytic LLS torsion fit;
C. Hopkins, PhD thesis, University of Florida, Ch. 3 (Roitberg group) for the
sparse n-dimensional sampling idea and its convergence guidelines;
ParametrizANI v1 (Arantes *et al.*, JCIM 2025, doi:10.1021/acs.jcim.5c01957)
for the backends, MM machinery and export paths that are generalized here.

---

## 1. The problem and the claim

A relaxed grid scan of `d` torsions at step `h` costs `(360/h)^d` constrained
reference optimizations: at `h = 10` deg that is 36 for `d=1`, 1,296 for `d=2`
and **46,656** for `d=3`. This is why simultaneous fits of three or more
torsions are essentially absent from the literature.

The claim we implement and test: *points chosen at random off the
`d`-dimensional grid, with an analytic refit after each new point, converge to
the full-grid parameters with a number of points that grows roughly linearly
in `d`.* From the thesis: `2*d*nmax` points is the hard minimum (the parameter
count), `4*d*nmax` reliably beats default GAFF, `6*d*nmax` gives reasonable
parameters without exception; converged fits land within ~0.1 kcal/mol RMSE of
the full-scan fit after ~60-70 points for `d=2` (vs 5,184) and ~100-120 for
`d=3` (vs 5,832).

### What couples the dihedrals

Physics stays the **AMBER/GAFF additive** torsion form. Each fitted parameter
set gets its own Fourier series; **there are no cross terms**:

```
E_fit(phi_1..phi_d) = C + E_MM^zeroed(phi_1..phi_d) + sum_q sum_{n in N_q} A_{q,n} cos(n*phi_q - delta_{q,n})
```

Two channels can in principle couple the dihedrals even with no cross terms:

1. **`E_MM^zeroed`** - the full MM energy with the fitted torsions removed
   still contains 1-4 electrostatics, van der Waals and angle/bond strain that
   depend on *all* the torsions at once.
2. **Geometry relaxation** - the constrained optimization at `(phi_1..phi_d)`
   relaxes every other degree of freedom, and the result depends on the whole
   vector, not on one angle at a time.

> ### CORRECTION (pre-audit, item 4): this is not where the advantage comes from
>
> Earlier drafts of this section asserted that the above is "the coupling that
> makes the joint fit different from `d` separate 1D fits". **That was measured
> and it is false.**
>
> The control: train the *joint* `d`-dimensional fit on exactly the points the
> separate 1-D fits use, then score it held out on the full surface. That
> isolates "fitting jointly" from "where the points are". In **`nominal`**
> mode - v1's own basis, and the primary head-to-head - fitting jointly buys
> **nothing and usually costs a little** (`-0.006` to `-0.169` kcal/mol in 5 of
> 6 cells), while *coverage* is worth `+0.109` to `+0.766`. The control fits
> are 13-19 columns, **full rank**, condition number 7-14, so this is not an
> ill-posed-control artefact. *(Measured on the single-start grids,
> 2026-11-23; not redone on the current grids. See
> `reports/data/SUPERSEDED.md` G7.)*
>
> **And it is what the additive form predicts.** With no cross terms, a point
> on the `phi_1` line carries almost no information about `phi_2`'s series, so
> there is nothing for a joint fit to exploit that `d` separate fits on those
> same points cannot.
>
> **The recommendation survives; the explanation is replaced.** Fitting jointly
> on a sparse random sample is still the right thing to do: in `shared`
> mode, the shipped default, it wins at equal points against every separate
> protocol except ccssco's single-start relaxed scan (+0.28 to +1.85; −0.55
> there), on the current grids (`reports/changes/final_remeasurement.md` §2).
> At equal reference optimisations it loses or ties against the scans that
> spend one optimisation per point. *(This used to say "it dominates by
> `+0.676` to `+4.499`", from the single-start grids.)* But the mechanism is:
>
> 1. **Torus coverage.** A random sample of the `d`-torus sees the surface;
>    `d` one-dimensional scans see `d` lines through it. This is most of the
>    advantage, and it is a sampling result, not a coupling result.
> 2. **Identifiability of the shared basis.** A molecule carries several
>    parameter sets on one central bond (butanol: 7 sets on two bonds), and a
>    1-D scan constrains only their **sum**. A joint fit over the torus
>    separates them. This is why `shared` mode behaves so differently from
>    `nominal`, and it is identifiability, not coupling.
>
> One caveat not yet separated: coverage versus the joint fit's extra freedom
> to absorb *reference* noise. Pre-registered prediction, recorded before the
> rebuilt-grid numbers existed: if coverage is partly noise-fitting, the
> coverage term shrinks on the rebuilt grids. **Still not rechecked.** The
> 2026-12-10 re-measurement covered the joint-vs-separate totals, not the
> coupling/coverage decomposition.

An optional, **off-by-default** CMAP-style 2D grid correction is kept as a
clearly separated stretch goal (§11), only if time allows.

---

## 2. Architecture

```
                 SMILES / SDF / mol2 / PDB
                            |
                 [topology.py]  antechamber -> mol2 (+AM1-BCC) -> parmchk2 -> frcmod -> tleap -> prmtop
                            |
            DihedralSpec[]  (indices, GAFF type quartets, ring flag)
            TorsionInstance[] (every torsion in the molecule, mapped to a parameter set)
                            |
        +-------------------+--------------------------------------+
        |                   driver.py  (active loop)               |
        |                                                          |
        |  sampling.py  -> next batch of target points phi*        |
        |        |                                                 |
        |  conformers.py -> geometry at phi* (warm start / RDKit)  |
        |        |                                                 |
        |  reference.py -> ASE FixInternals constrained opt        |
        |                  (ANI-2x | AIMNet2 | MACE | xTB)         |
        |                  -> E_ref, relaxed geometry, achieved angles
        |        |                                                 |
        |  mm.py        -> OpenMM restrained minimization with all |
        |                  target torsions zeroed                  |
        |                  -> E_MM (restraint energy removed)      |
        |        |                                                 |
        |  store.py     -> append SamplePoint to results table     |
        |        |         (checkpoint; every point, incl. failures)|
        |        |                                                 |
        |  fitting.py   -> refit, CV RMSE, convergence test        |
        +----------------------------------------------------------+
                            |
          topology.py (frcmod / AMBER / GROMACS / OpenMM)
          plots.py    (heatmaps, slices, RMSE-vs-N)
          cli.py, notebooks/ParametrizANI2.ipynb
```

### Module list

| module | responsibility | owner (phase) |
|---|---|---|
| `types.py` | shared dataclasses, angle wrapping (**written, committed**) | coordinator |
| `basis.py` | term definitions, design-matrix column construction | Agent B |
| `fitting.py` | LLS engine, rank/conditioning, CV model selection, export to AMBER terms | Agent B |
| `conformers.py` | geometry at a target n-D point, with fallbacks and ring handling | Agent A -> Phase 2.1 |
| `reference.py` | n-D constrained reference optimization, all v1 backends | Phase 2.2 |
| `mm.py` | n-D OpenMM restrained minimization + torsion zeroing | Phase 2.2 |
| `sampling.py` | `grid-random`, `sobol`, `continuous-random` | Agent C |
| `driver.py` | active loop, batches, checkpoint/resume, convergence | Agent C |
| `store.py` | results table (Parquet/NPZ + JSON sidecar) | Agent C |
| `topology.py` | frcmod for several quartets; AMBER/GROMACS/OpenMM export | Phase 2.5 |
| `plots.py` | 2D heatmaps, 3D slices, convergence curves, sampled-point overlays | Phase 2.5 |
| `cli.py` | `parametrizani2 fit --smiles ... --dihedrals "8,9,10,15;9,10,15,16"` | Phase 2.5 |

**`fit --full-grid`** (added for audit item 10, `reports/changes/referee_reproducibility.md`)
sets `mode = grid-random`, `max_points = max_attempts = (360/step)^d` and
`n_min = max_points + 1`, and changes nothing else. After the loop, every
`fit` evaluates E_GAFF2 at every usable point with the run's own
`RestrainedMinimizer` rebuilt with `zero_driven=False` (relaxed mode starts
from `geom_mm`; `single_point_at_reference` evaluates at `geom_ref`), stores
the energies in the store's meta under `gaff2_baseline`, and reports the
GAFF2 RMSE mean-centred over the fit's own scored point set, after
`fitting.preprocess`. `refit --store OUT/store --term-search none
--no-ridge-auto` then gives that grid's floor; `cli_floor_consistency.md`
shows the CLI floor equals the published floor to 1e-12 on the development
grids. `--root DIR` lets a non-editable install find the committed grids.

---

## 3. The fitting engine

### 3.1 Basis and the collinearity fix

v1 and `rotprof.py` both build columns of the form `(1 + cos(n*phi - delta))`.
Every such column contains a constant, so **the constants of all active terms
are mutually collinear**; a `mult=0` term on more than one dihedral is exactly
singular. `rotprof.py` papers over this by keeping `mult=0` only on dihedral 1
(asymmetric and arbitrary); `rotprof_new.py` drops it entirely, which leaves
the energy offset only partly fittable.

ParametrizANI2 instead uses

* **one global constant column**, and
* **pure cosine/sine columns**, two per periodicity `n` per parameter set:

```
E_corr(phi) = c0 + sum_q sum_n [ a_{q,n} cos(n*phi_q) + b_{q,n} sin(n*phi_q) ]
```

with the AMBER export `A = hypot(a, b) >= 0`, `delta = atan2(b, a)`, giving
`A*cos(n*phi - delta)` exactly. **`PK` is positive by construction.**

This also removes the duplicate-column hazard: `cos(3*phi - 360) = cos(3*phi)`,
so an offset-120 column at `n = 3` or `n = 6` is *identical* to its offset-0
partner. In the specific basis `rotprof.py` ships
(`mult=[0,1,1,2,2,3,6]`, `offsets=[0,0,120,0,120,0,0]`) those duplicates are
never actually activated, so this is a latent hazard rather than a live bug -
but with a cos/sin pair per periodicity it cannot arise at all. The 0/120 pair
is just a clumsy spelling of a free phase.

**Phase conventions differ between v1 and `rotprof.py` and this matters.**
v1 computes `cos(n*phi - offset)`; `rotprof.py` computes `cos(n*(phi - offset))`.
At `n=2, offset=120` these are `cos(2phi - 120)` and `cos(2phi - 240)`. v1's is
the AMBER convention (and is why v1 can write `phase` straight into a frcmod).
They nevertheless span the *same* function space when both members of a pair
are active, so fitted curves and RMSE agree; only the raw coefficient split
differs. In v1's six run sequences the `mult=2, offset=120` term is **never
activated**, so the spans coincide term-for-term - which is what makes the
`d=1` regression to 1e-6 achievable (§7).

Defaults:

| basis | periodicities `N` | free params per quartet | note |
|---|---|---|---|
| **`gaff` (default)** | `{1,2,3,4,6}` | 10 (asymmetric) / 5 (symmetric) | GAFF periodicities; `|N| = 5 = nmax`, so `2*d*nmax` matches the thesis exactly |
| `hopkins` | `{1,2,3,4,5}` | 10 / 5 | thesis's `nmax = 5` |
| `v1` | v1 term list + run sequences | - | `d = 1` regression only |

`phase_mode`:
* `asymmetric` (default) - cos+sin, free phase, as Rotational Profiler.
* `symmetric` - cos only, `PHASE in {0, 180}` via the sign of `a`; better
  transferability across stereoisomers.

### 3.2 Numerics

`np.linalg.lstsq` on a **column-scaled** design matrix (each column divided by
its 2-norm, coefficients unscaled afterwards). Report `rank`, `cond`, and warn
loudly on rank deficiency. `scipy.linalg.qr` with pivoting is the fallback for
diagnosing *which* columns are dependent. The hand-written Gauss-Jordan inverse
of normal equations in `rotprof.py` is dropped; a test asserts the new
coefficients match the old code on well-conditioned data.

`rcond` is set explicitly (`1e-10` on the column-scaled matrix, never `None`,
because the NumPy default depends on matrix shape and machine epsilon and so
makes rank decisions irreproducible). `cond_warn = 1e3` warns on a formally
full-rank but ill-conditioned matrix. `on_rank_deficient` is `warn` or `raise`.

> This paragraph said `cond_warn = 1e8` until 2026-12-06. The default was
> tightened to `1e3` on 2026-11-25 (§3.8a: the 1-butanol `shared` fit that
> destroyed the molecule had `cond` 5.29e4, three orders of magnitude *below*
> the old threshold, so nothing warned). `docs/methods.md` was corrected then
> and this section was missed — the same five-order-of-magnitude drift that
> audit finding H-7 caught in the docs, still live here.

**A zero-column guard is required** (`col_zero_tol = 1e-12 x largest norm`):
without it, column scaling promotes an aliased column of norm ~1e-15 to unit
norm and hands rounding noise a large coefficient. See §3.9.

**Phase 1 refinement of the motivation (Agent B).** `rotprof.py` is *not*
ill-conditioned in the configuration it ships: `mult-0` on dihedral 1 only is
full rank with `cond` 11-28 on a grid, confirming the by-hand rank count. The
exact singularity (deficit `d-1`, `cond ~1e17`) appears only with `mult-0` on
*every* dihedral. So the numerical case for the rewrite does not rest on the
shipped grid case; it rests on three other things:

* **sparse-sampling conditioning** - `cond` falls from 17 to 4 at `d=1` and
  from 41 to 5 at `d=3` when the collinear constants are replaced by one
  global constant;
* **`cond(A^T A) = cond(A)^2`** - the normal equations square it;
* **`m_gjpdiag` uses an *absolute* pivot threshold** (`SMALL_REAL = 1e-8`), so
  rescaling a column by `1e-6` makes a perfectly invertible matrix report
  itself singular. This is a genuine latent bug in the preliminary code.

`rotprof.py`'s `pinv` fallback is *not* garbage - it agrees with the minimum-norm
`lstsq` solution to `4e-15`. But it splits the energy offset exactly 50/50
between the collinear columns, so the **exported parameters are the
regulariser's arbitrary choice rather than the data's**. That is the real
reason not to ship a rank-deficient basis.

### 3.2a The published floor is the basis minimum, and a residual is not a parameter set

**DECIDED (2026-12-06, audit finding 1).** The benchmark floor
(`gtfit.FLOOR_SETTINGS_OVERRIDES`) is the **minimum of the basis**: ordinary
least squares with every periodicity present (`term_search="none"`), no penalty
(`ridge_auto=False, ridge=0.0`), on every usable node. Production is untouched
and keeps `term_search="greedy"` and `ridge_auto=True`.

**What it replaced, and why that was not a floor.** Until this change the dict
left `term_search` at its production default, so the published number was the
*greedy term search at whichever row order the grid happened to be stored in*.
`fitting._fold_indices` partitions the CV folds by row **position** with a fixed
`random_state`, so the fold split - and hence which model the search selects -
moves with that order. *(Fixed 2026-12-10: the folds are now keyed on each
point's driven angles, `fitting._fold_order`, so the greedy search and
`ridge_auto` are invariant under any permutation of the rows: the same terms,
folds and lambda everywhere, and parameters bit-identical with Accelerate or
OpenBLAS. With MKL (the conda stack on Linux) they agree to about 1e-11; see
`reports/changes/row_order_invariance.md`.
The paragraph describes the defect the basis-minimum definition was
introduced against; `reports/changes/row_order_invariance.md`.)* Over 10 random orders the greedy value spans 0.0103
(ccssco) to **0.4039** (acetanilide) kcal/mol, and on all five grids some
reordering of the same points got *below* the published value. A number a
reordering gets below is not a bound.

The replacement is a bound by construction and by two measurements:

* **by construction** - every term set the search could select is a subset of
  the full basis, so its OLS residual cannot be below the full basis's. Over
  150 permuted fits (5 grids x 3 design modes x 10 orders) no row order put
  the greedy value below it, not once;
* **by invariance** - an OLS solution is invariant under a permutation of its
  rows and there is no search left to perturb, so the number does not move:
  3.6e-15 to 1.5e-12 kcal/mol over the same 10 orders, against the 1e-2 the
  old definition moved by. Ten orders of magnitude, thirteen on acetanilide.

On the **current grids** (2026-12-10: branch-consistent `E_ref` and `E_MM`,
multi-start `E_GAFF2`, keyed CV folds; `reports/data/floor_definition.json`):

| `shared` floor, current | butane | 1-butanol | ccssco | acetanilide | glycol |
|---|---|---|---|---|---|
| **basis minimum** | **0.0039** | **0.1872** | **1.0055** | **0.2917** | **0.5991** |
| greedy, ridge off, `random_state = 0` | 0.0168 | 0.2092 | 1.0076 | 0.4215 | 0.6432 |
| greedy, ridge off, `random_state` 0-4 | 0.0153-0.0168 | 0.2051-0.2326 | 1.0076-1.0082 | 0.3054-0.4215 | 0.6432-0.6553 |
| columns / nodes | 31 / 36 | 71 / 576 | 51 / 5832 | 61 / 144 | 51 / 1728 |
| `cond` | **4.3e6** | 7.2e4 | 2.0e2 | **2.0e4** | 1.2e5 |

The 2026-12-06 table, kept for the history:

| `shared` floor | butane | 1-butanol | ccssco | acetanilide | glycol |
|---|---|---|---|---|---|
| **basis minimum** | **0.0039** | **0.2024** | **1.4986** | **0.6591** | **0.5991** |
| greedy, stored order (was published) | 0.0154 | 0.2182 | 1.5006 | 0.7806 | 0.6545 |
| columns / nodes | 31 / 36 | 71 / 576 | 51 / 5832 | 61 / 144 | 51 / 1728 |
| `cond` | **4.3e6** | 6.0e4 | 1.9e2 | **1.9e4** | 1.2e5 |
| row-order spread | 1.6e-12 | 2.4e-13 | 1.8e-15 | 8.5e-14 | 3.5e-13 |

> The butane, 1-butanol and ccssco columns moved again on **2026-12-08**, when
> the type-level `E_MM` sidecar became a single point at `geom_mm` instead of a
> re-minimisation to a geometry it did not ship (audit A-P1,
> `reports/changes/ap1_sidecar.md`). That is a change to the *surface* the
> floor is computed on, distinct from the 2026-12-06 change to how it is
> computed; both tightened it. Under the previous sidecar the basis minima read
> 0.0042 / 0.2085 / 1.4986 and the greedy row 0.0092 / 0.2158 / 1.5006. The two
> `unseen` columns ship identity sidecars and are unchanged.

#### Conditioning: stated, measured, and why it does not invalidate the number

The full basis is **ill-conditioned**, and worse than the greedy subset it
replaced: **four of the five `shared` fits are above `cond_warn = 1e3`** -
acetanilide 4.6e2 -> **1.9e4**, butane 9.2e5 -> **4.3e6**, butanol 5.3e4 ->
6.0e4, glycol 6.5e4 -> 1.2e5. Only ccssco stays inside the threshold (1.8e2 ->
1.9e2), which is also where the floor barely moves. So the problem is real, it
is **worse** than before on every molecule, and it is not *new* - three of the
five greedy fits were already over the threshold. Forcing the whole basis makes
it worse because the columns it adds are the near-aliased ones the search was
dropping, and acetanilide's 40x jump is the clearest case: a 30 deg grid cannot
identify the `n = 6` phase at all (§3.9), so forcing that column in is forcing
in a direction the data does not constrain.
*(2026-12-10, current grids: `cond` 2.0e4 / 4.3e6 / 7.2e4 / 1.2e5 for
acetanilide / butane / 1-butanol / glycol and 2.0e2 for ccssco, so the
statement is unchanged: four of five above `cond_warn`, ccssco inside.)*

**The argument that it does not matter here, in one line: a floor is a
residual, not a parameter set.** An ill-conditioned system has a badly
determined *solution vector* - many coefficient vectors fit almost equally
well, so small perturbations move the coefficients a long way. The residual is
the distance from `y` to the column space, which is a property of the subspace
and not of which point in the solution set the solver lands on. So the
coefficients of a floor fit are untrustworthy and **must never be exported**
(§3.8a/§3.8b: this is the fit that destroys 1-butanol in 20 fs), while the
residual they achieve is a well-posed number.

That is an argument, so it is also measured. `rcond` sets where the solver
truncates a small singular value, and sweeping it 1e-14 -> 1e-6 is the
sharpest available probe of whether the residual inherits the coefficients'
instability:

* **While `rcond < 1/cond`, the floor is bit-identical.** Spread **exactly
  0.0** on all five molecules and all three design modes, across four to five
  decades of `rcond`.
* **Once `rcond > 1/cond` it rises, for a mathematical reason rather than an
  unstable one.** This happens inside the sweep on exactly one molecule -
  butane, `1/cond = 2.3e-7`, so `rcond = 1e-6` drops two directions
  (`rank 29 < 31`) and the floor goes `0.0039 -> 0.0062`. That is
  truncated-SVD regularization: a different, *higher* bound on a smaller
  basis, correctly reported as rank deficient. It is excluded from the spread
  and recorded separately (`truncates_at_rcond`), not averaged in.

So no molecule's floor is withheld on stability grounds: all five residuals are
stable to the solver's last bit. `floor_definition.py` would say so in its
`flags` field if one were not, and `test_floor_is_the_basis_minimum.py` fails
rather than publishing a flagged number.

#### The one caveat that is real: butane's bound is nearly vacuous

**butane's `shared` basis minimum uses 31 columns on 36 nodes.** It is a valid
bound - monotone, invariant, stable - but a model with 31 free parameters on 36
points is close to interpolating, so "the fit is 0.0050 above its floor" says
much less at `d = 1` than the same sentence says at `d = 3` (ccssco: 51 columns
on 5,832 nodes). This is disclosed in the SUMMARY table and flagged by the
measurement script. It is also the only flag any of the five carries.

Two things this does **not** change. The `d = 1` v1 regression is unaffected -
it runs through `fitting.fit_v1_profile` with v1's own term list and run
sequences, never through `gtfit` (§7) - and the production path is unaffected,
because the floor overrides are a property of the benchmark harness and a test
pins `FitSettings().term_search == "greedy"` and `ridge_auto is True`.

### 3.3 Energy reference

v1 and `rotprof.py` shift each profile by its own minimum. In an incremental
loop **the minimum moves as points are added**, so the shift is not a constant
and the "same" fit changes meaning between iterations. With a global constant
column, **no shifting is needed or done**: absolute `E_ref` and `E_MM` go in and
`c0` absorbs the offset.

Consequence to document prominently: `E_fit` includes `c0`, while the exported
AMBER energy is `sum_q sum_n A_{q,n} (1 + cos(...))`, whose constant part is
`sum A`. So `E_fit - E_amber = c0 - sum A = const`. **All round-trip and RMSE
comparisons are done on relative energies** (after subtracting a common
reference), never on absolute ones.

### 3.4 Design matrix: `shared` (default) vs `nominal`

* `nominal` - one column per fitted dihedral using its **requested** scan
  angle. This is what v1 and `rotprof.py` do. Kept for comparison.
* **`shared` (default after validation)** - for each *parameter set* (one per
  atom-type quartet) the column is the **sum over every torsion instance in the
  molecule that will receive those parameters**, with angles **measured from
  the relaxed geometry**:

  ```
  column_a[m, q, n] = sum_{i in instances(q)} cos(n * phi_i(geom_m))
  column_b[m, q, n] = sum_{i in instances(q)} sin(n * phi_i(geom_m))
  ```

  This is the physically correct basis: it handles symmetric molecules (methyl
  groups contribute three instances), several quartets sharing a central bond,
  and non-restrained torsions that move during relaxation. `IDIVF = 1` is the
  natural companion since the sum is over instances explicitly.

**Phase 1 evidence that `shared` must be the default.** With three rigidly
offset instances of one quartet, `nominal` fits the *training* surface just as
well as `shared` (both ~5e-15) but its exported parameters are wrong by
**1.33 kcal/mol** once applied to all three instances - an error **no training
RMSE would ever reveal**. With an instance that relaxes non-rigidly, `nominal`
cannot fit at all (0.60 vs 2.4e-15).

**`angle_source`** selects which geometry the angles are measured on:
`mm` (default), `ref`, or `target`. Rationale: the series corrects `E_MM`, so
it must be evaluated where `E_MM` was evaluated. Because the reference and MM
sides relax independently from the same start, their achieved angles differ
slightly; the size of that difference is a reported diagnostic and `ref` vs
`mm` is an explicit Phase 3 comparison.

### 3.5 Tied parameters

Two fitted dihedrals whose canonical type quartet is the same are **one
parameter set**, sharing one column group (`DihedralSpec.quartet_key`, reversal
invariant: `a-b-c-d == d-c-b-a`). The fit therefore has fewer parameters than
`2 * d * nmax` in that case, and the reported parameter count reflects it.

### 3.6 Periodic duplicates

All angles are wrapped to `[-180, 180)` on entry (`types.wrap_deg`, `+180 ->
-180`). Points whose wrapped `d`-vectors agree within `dedup_tol_deg = 1e-6`
are collapsed to one, so a `-180`/`+180` pair is never double-counted. Grid
sampling draws from the canonical node set, so the collision cannot be created
in the first place.

### 3.7 Weights

`uniform` (default); `boltzmann` with `w = exp(-(E_ref - E_ref_min)/kT)`,
`kT = 0.593` kcal/mol (298.15 K); plus an optional `energy_cap` that **drops**
points above `X` kcal/mol above the minimum. Weighted LLS multiplies rows by
`sqrt(w)`.

**Confirmed in Phase 1:** v1 multiplies rows by `w`, so it minimizes
`sum w^2 r^2`. Reproduced exactly by passing `w^2` to the corrected solver.
Harmless at uniform weights, wrong otherwise. **`rotprof.py` gets this right** -
the weighting bug is v1's alone.

### 3.8 Model selection

Scored by **k-fold CV RMSE** (`k = 5`, shuffled, fixed seed), never training
RMSE. v1 always takes the largest term set by index regardless of RMSE; that is
retained only in `basis="v1"` mode.

**CHANGED IN PHASE 1: the default search is forward stepwise, not the nested
ladder.** The original plan was to keep the run-sequence ladder, per dihedral.
Agent B showed the ladder is a trap: because it is *pre-ordered*, a useful term
can sit behind a useless one and never be reached. On a clean 3-fold profile
that also has an `n=2` component, the rung `(3,) -> (1,3)` buys nothing, the
climb stops, and `n=2` is never tried at all - **CV RMSE 0.576 (ladder) vs
0.008 (forward stepwise)**, a 70x difference.

So `term_search` defaults to **`greedy`**: forward stepwise over
`(quartet, periodicity)` pairs, admitting a term only when it improves CV RMSE
by at least `cv_tol = 1e-4` kcal/mol. The ladder is kept as
`term_search="ladder"`, alongside `"exhaustive"` (product of the per-quartet
ladders) and `"none"` (full basis). Cost at `6*d*nmax` points is 4.5 / 19 / 78
ms for `d = 1 / 2 / 3`, so the better search is free.

*This was a deliberate deviation from the original brief.* **APPROVED by Pablo
2026-11-23: forward stepwise ships as the default.** `term_search="ladder"`
restores the run-sequence behaviour in one argument and is still what the
`basis="v1"` regression path uses.

### 3.8a Exported-amplitude health: the cancellation ratio

A least-squares fit to **energies** never constrains the **gradient**. When the
design matrix is near-collinear, the solver is free to reproduce the surface
with large, nearly-cancelling amplitudes: the energies stay right at the fitted
points and the forces do not. This is invisible in every RMSE, in the rank, and
in a rank-deficiency warning - because such a fit is typically **formally full
rank**.

`shared` mode is near-collinear for a **geometric** reason: on a central bond
every torsion is the same dihedral shifted by the substituent angle, a multiple
of ~120 deg in the tetrahedral limit, and two hydrogens at `phi +- 120` sum to
`-cos(phi)` - exactly anti-proportional to a one-instance `+cos(phi)` column.
On 1-butanol's C3-C4 bond the nine torsions hold those offsets to 1.17-3.85 deg
sd.

Measured, all six fits on the three grid molecules, **on the current grids
(re-measured 2026-12-10, branch-consistent `E_ref` and `E_MM`, keyed CV
folds, `random_state = 0`; `reports/data/cancellation_table.json`)**. The
`shared` rows are the unregularised fits, i.e. what `shared` would export
without the ridge of §3.8b:

| molecule | mode | cond | `sum|PK|` | `max|PK|` | corr. range | **ratio** |
|---|---|---|---|---|---|---|
| butane | `nominal` | 1.013 | 1.69 | 1.49 | 3.15 | **0.54** |
| butane | `shared` | 1.45e2 | 1.54 | 1.30 | 3.15 | **0.49** |
| 1-butanol | `nominal` | 1.034 | 4.23 | 1.45 | 6.48 | **0.65** |
| 1-butanol | `shared` | 3.88e4 | 3770.14 | 946.90 | 6.62 | **570** |
| ccssco | `nominal` | 1.063 | 9.70 | 2.51 | 13.51 | **0.72** |
| ccssco | `shared` | 1.85e2 | 195.28 | 44.08 | 14.38 | **13.6** |

> **Re-measured 2026-12-10** (`reports/changes/branch_consistent_eref.md`
> §9d). The 2026-12-08 rows read: butane `nominal` unchanged, butane `shared`
> `1.17e3 / 26.29 / 17.51 / 3.16 / 8.33`, 1-butanol `nominal`
> `1.033 / 4.28 / 1.53 / 6.62 / 0.65`, 1-butanol `shared`
> `3.25e4 / 3864.79 / 951.30 / 6.92 / 559`, ccssco `nominal`
> `1.059 / 11.24 / 2.58 / 15.04 / 0.75`, ccssco `shared`
> `1.76e2 / 291.73 / 75.47 / 15.99 / 18.2`. Every cell of the current table
> was checked against the record and its arithmetic (ratio = `sum|PK|` /
> range) by hand. Two consequences: **butane's unregularised `shared` fit is
> now as healthy as `nominal`** (0.49; the keyed folds moved it, because the
> butane grid did not move), and the table **no longer separates the two
> populations by mode**: the lowest `shared` ratio (0.49) is below the highest
> `nominal` one (0.72). It still separates the two `shared` fits the thresholds
> below exist for, 1-butanol (570) and ccssco (13.6).

> **Re-measured 2026-12-08** (superseded by the 2026-12-10 rows above) after the type-level `E_MM` sidecar became a
> single point at `geom_mm` (audit A-P1, `reports/changes/ap1_sidecar.md`).
> The previous rows read `1.018 / 1.74 / 1.45 / 3.16 / 0.55`,
> `9.17e5 / 3114.86 / 1103.66 / 3.14 / 991`,
> `1.034 / 4.26 / 1.54 / 6.56 / 0.65`,
> `5.29e4 / 7123.86 / 1632.96 / 6.83 / 1043` and ccssco unchanged.
> **butane's `shared` row is the headline change: it is no longer
> near-degenerate at all** - `cond` 9.17e5 -> 1.17e3 and `max|PK|` 1103.66 ->
> 17.51, a ratio of 8.33 which is *below* `cancellation_warn = 10`, so its
> automatic ridge no longer fires. Most of what butane contributed to the
> argument below was the old sidecar's geometry inconsistency being absorbed
> by near-collinear columns. **1-butanol and ccssco still carry it** (559x and
> 18.2x), so the mechanism stands on those two.

*Provenance, added after the audit found this table wrong. Every row is
measured three independent ways that agree on all six: re-running the
published recipe and reading `FitResult`; parsing the exported frcmod on disk
and recomputing `sum|PK|/IDIVF` as `fitting._cancellation_diagnostics` defines it
(*corrected 2026-12-10: this used to name `fitting._cancellation_probe`, which
does not exist*);
and the committed `md_populations_*_forces.json`. So these are properties of
the shipped force fields, not of one re-run.* **Ten of these thirty cells
were wrong as first written** - the `nominal` rows and the `correction_range`
column, consistent with their having been computed at a different time from
the `shared` amplitudes beside them. `tests/test_cancellation_table.py` pins
them; data in `reports/data/cancellation_table.json`.

!!! warning "Reading the forces JSON: `__total__`, never the first match"
    `md_populations_*_forces.json` stores each range **per atom type and**
    as a `__total__`. A recursive search for the first key named
    `energy_range_over_grid` finds a per-type record: for butane that is
    **35.01**, one type's own contribution, against a total of **3.16** - a
    factor of 11. Use explicit paths. *(Before the A-P1 sidecar fix of
    2026-12-08 butane's amplitudes were ~60x larger and this read 2204.38
    against 3.14, a factor of 700.)*

> *Current numbers (2026-12-10, `auto_ridge_table.json`,
> `floor_definition.json`, `export_faithfulness.json`,
> `branch_consistent_eref.md` §9a):* the unregularised 1-butanol `shared`
> fit reaches **0.2092** kcal/mol at `random_state = 0` (cond 3.9e4, ratio
> 570); its floor is **0.1872** at cond 7.2e4; the export reproduces the fit
> to 1.67e-06 at the 7/6 decimals. Its L-BFGS probe now converges with the
> molecule intact (bond strain 1.0002, was 1.354), and it still blows up at
> every target temperature, reaching 2.6e8 K at 1 K. The paragraph below is
> the 2026-12-08 record; its "survives export at 0.2381" has no producer in
> `reports/data/` (SUMMARY, "Provenance").

The 1-butanol `shared` fit is the project's reference configuration. At the
production greedy term search it reaches **0.2182** kcal/mol against ANI-2x
(0.2158 before the A-P1 sidecar fix of 2026-12-08, which is the figure the
**population** results of §3.8b's MD tables were obtained at — those runs cost
hours of ANI-2x and were not repeated; `reports/changes/ap1_sidecar.md` §10),
survives export at 0.2381 - and its
force field destroys the molecule within
20 fs of dynamics at both 300 K and 1 K. Its **floor** is lower still, 0.2024
with the full basis forced (§3.2a), at `cond` 6.0e4 against this fit's 5.3e4;
that is the number a "gap to the floor" is measured against and it is not a
force field at all.

**Two thresholds, both set from that table:**

* **`cond_warn = 1.0e3`** (was `1.0e8`, which was three orders of magnitude
  too loose to fire on the case it existed for). 1e3 is where a 0.1%
  perturbation of the data moves coefficients by 100%.
* **`cancellation_warn = 10.0`** and **`cancellation_severe = 100.0`** on
  `sum|PK|/IDIVF` divided by the range of the correction those terms produce.
  This is the better-targeted diagnostic because it speaks to the **exported
  `PK` values** rather than to the design matrix. 10.0 leaves a 13x margin over
  the healthiest fits (0.55-0.75) while catching the mildest `shared` case
  (18.2); above 100 the warning states plainly that the force field should be
  assumed **not integrable**. *(2026-12-10: on the current table the
  `nominal` fits sit at 0.54-0.72 and the mildest `shared` case caught is
  ccssco at 13.6; butane's unregularised `shared` fit, at 0.49, is no longer
  caught and needs no ridge. No MD failure stands behind the warn band: every
  recorded export in it integrated and was faithful at 5 ps.)*

!!! note "What the ratio is, and what it predicts (audit item 4, answered 2026-12-09, re-measured 2026-12-10)"
    **It is a property of the potential.** The numerator is `sum |Z_n|` over
    one phasor per torsion type and `|n|`, `Z_n = sum (PK/IDIVF) e^{i PHASE}`
    (`fitting.canonical_torsion_series`). The audit's split (each line into
    two that sum to it) leaves the additive potential unchanged (shape
    deviation at most 4.4e-11) and leaves the ratio at 8.5027 at s = 0, 1, 5,
    50 and 500 on the current 1-butanol ridge export, where the as-written sum
    would read 8.50 -> 25.5 -> 93.5 -> 859 -> 8,511. The audit's
    4.83 -> 4,835 was measured on an earlier export. Every fit writes one term
    per (type, `|n|`), so **no shipped or published ratio moved, and none was
    ever gameable** (`reports/changes/cancellation_invariance.md`,
    `reports/data/cancellation_invariance.json`).

    **Through tleap the split is not the same force field.** tleap keeps the
    *first* DIHE record per (type, `|PN|`) and silently drops later ones, so the
    split written to an frcmod multiplies the amplitudes: the prmtop moves by
    3.41 / 170 / 1,704 kcal/mol at s = 1 / 50 / 500. The rewrite that does
    preserve a tleap force field is appending dead duplicate records; it leaves
    the prmtop bit-identical, and the file witness (which reads files tleap's
    way) stays at 8.50 where an as-written sum reads 3,235.

    **What it predicts**, on 17 exports with an MD record:

    * **Blow-up: yes.** The three exports that blew up sit at 570, 810 and
      991; the fourteen that integrated sit at or below 19.8.
      `cancellation_severe = 100` separates them with a 28.8x gap. Three
      positives make that a separation, not a rate.
    * **Thermal fidelity: nothing to predict.** At the corrected 5 ps
      equilibration no recorded export is unfaithful. The warn band (10-100)
      holds four exports, 12.5-19.8 (ccssco 13.6, acetanilide 30 deg 12.5,
      24 deg/4 19.8, 24 deg/8 16.2); all four are unregularised, never
      shipped, and faithful at 5 ps. The audit's false negative (acetanilide
      30 deg ridged, now 9.90) was the retracted 0.5 ps verdict; at 5 ps it is
      0.979 of target.
    * **Force magnitude: no, and no force diagnostic does better.** `max|PK|`
      and the largest single-torsion torque also separate the blow-ups (8.1x
      and 6.5x, against the ratio's 28.8x); the largest node force does not
      (0.19x), nor does the Cartesian force (0.28x), and the node force's rank
      correlation with the 0.5 ps excess is 0.017 over 9 exports. None was
      added to `FitResult`.

    **What it still depends on.** The denominator is a range over the
    *sampled* geometries. It moves with `n_starts` when the fit does (24 deg
    ridged: 5.99 at 4 starts, 9.17 at 8). It cannot see a single large
    *uncancelled* wrong-phase term (auditor G's guaiacol, 8.71; closed by
    finding 11's fix, not by this ratio).

    **How to read it.** Above `cancellation_severe`: do not run dynamics
    (measured). Above `cancellation_warn`: the amplitudes are fixed by
    cancellation, not by the data (true by construction; not an MD
    prediction). Below both: it says nothing about thermal fidelity.

!!! danger "SUPERSEDED 2026-12-09, kept for the record: the audit refuted what this ratio *means*, and 3.8a has not answered it"
    Everything below compares the ratio to `cond_warn`. That comparison still
    holds. **What does not hold is the claim that the ratio is "the physically
    meaningful diagnostic."** Splitting each exported `DIHE` line into two
    lines that sum to it leaves the potential **bit-identical to 7e-11** while
    driving the ratio from 4.83 to **4,835** - from healthy, clean through
    `cancellation_severe`, to "assume NOT INTEGRABLE" - so the ratio is a
    property of *how the series is written*, not of the force field. It also
    moves with `n_starts` and with the geometry set, has a **false negative on
    this project's own declared failure** (acetanilide ridged, 9.63, no
    warning), three false positives, and does not predict force magnitude
    (ccssco raw: 204 kcal/mol/A at a ratio of 18.2).

    It separates **non-integrable from fine**, not **faithful from
    unfaithful**. Read it as a smoke alarm, not a measurement. The
    `cond_warn` comparison added below was written *after* the audit and
    strengthens 3.8a's confidence in a diagnostic the audit had already
    shown to be gameable; that was the coordinator's error and this box is
    the correction. Audit item 4 of "What I would not yet tell a referee"
    is **open**.

**"Better-targeted" is now measured, not asserted.** The two thresholds do
*not* separate `nominal` from `shared` the same way: ccssco `shared` sits at
cond **175.9**, comfortably *under* `cond_warn = 1e3`, while its cancellation
ratio of 18.2 is caught. So the conditioning threshold misses **one of the
three `shared` fits** the amplitude threshold catches. A test asserting the
two agreed was written first and failed.

`FitResult` now carries `sum_abs_pk`, `max_abs_pk`, `correction_range` and
`cancellation_ratio`, so callers and tests assert on numbers rather than on
warning text. **Check `cancellation_ratio` before running dynamics.**

*Limitation: the thresholds are calibrated on three molecules. The two unseen
molecules are not in the loader's grid registry, so they were not included;
acetanilide's `shared` fit was separately observed at cond 6.5e4, consistent
with the table.*

### 3.8b DECISION: shared mode ships with an automatically selected ridge

**The problem.** `shared` mode had the right physics and an unusable force
field; `nominal` integrated but its parameters are wrong by 1.33 kcal/mol once
applied to all instances (§3.4). Neither was shippable.

**First hypothesis, tested and wrong.** The obvious culprit was intra-quartet
symmetry annihilation: for a methyl's three hydrogens at `phi, phi +- 120`,
`sum_i cos(n(phi + delta_i))` vanishes for every `n` not divisible by 3, so
those terms carry no energy and their `PK` is arbitrary. That is real - it is
why `n = 3, 6` on `hc-c3-c3-hc` have `|S_n|/m ~ 0.73` and tiny `PK` while
`n = 1` has `|S_n|/m = 0.006` and `|PK| = 957` - but it is **not** the main
driver. Butane's `c3-c3-c3-c3` has `m = 1` and `|S_n| = 1`, i.e. perfectly
identifiable, and still comes out at `|PK| = 1103.66`. The correlation of
`|S_n|` with `|PK|` is only **-0.38**.

**The actual cause is inter-quartet, not intra-quartet.** On one central bond
the n=1 columns of the different quartets are near-parallel, because every
torsion about a bond is the same dihedral shifted by the substituent angle. On
butane the three n=1 terms come out at +1104 (`c3-c3-c3-c3`), 1028
(`c3-c3-c3-hc`) and 957 (`hc-c3-c3-hc`) and nearly cancel. The data cannot
apportion the barrier between them; least squares picks one arbitrary member of
a degenerate family, and the one it picks has gradients 1,043x too large.

**Decision: penalise, do not prune.** Among solutions that fit the energies
equally well, take the **minimum-norm** one. That is the standard and correct
response to a system that is rank-deficient in practice, the degenerate
directions carry no signal so it costs almost no accuracy, and it is the only
member of the family that could transfer to another molecule. A Tikhonov
penalty on the cosine/sine coefficients - never on the energy offset - applied
to the column-scaled matrix.

**A fixed penalty cannot be right**: the smallest sufficient value spans three
decades. So `ridge_auto = True` walks a decade ladder and stops at the first
value bringing `cancellation_ratio` under `cancellation_warn` - "the least
regularization that yields a usable force field".

Measured, against the only integrable alternative:

| molecule | GAFF2 | `nominal` (integrates) | **`shared` + auto ridge** | lambda | ratio | `max|PK|` | `shared` raw |
|---|---|---|---|---|---|---|---|
| butane | 0.0693 | 0.0171 | **0.0154** | **0 (none)** | 8.33 | 17.51 | 0.0154 @ 8.33x |
| 1-butanol | 0.7615 | 0.2997 | **0.2579** | 1e-4 | 4.43 | 5.63 | 0.2182 @ 559x |
| ccssco | 2.6769 | 1.7546 | **1.6886** | 1e-3 | 3.23 | 6.20 | 1.5006 @ 18x |

> **Re-measured 2026-12-10, on the current grids** (branch-consistent `E_ref`
> and `E_MM`, multi-start `E_GAFF2`, keyed CV folds, `random_state = 0`;
> every cell in `reports/data/auto_ridge_table.json`):
>
> | molecule | GAFF2 | `nominal` (integrates) | **`shared` + auto ridge** | lambda | ratio | `max|PK|` | `shared` raw |
> |---|---|---|---|---|---|---|---|
> | butane | 0.0697 | 0.0173 | **0.0168** | **0 (none)** | 0.49 | 1.30 | 0.0168 @ 0.49x |
> | 1-butanol | 0.7126 | 0.2792 | **0.2265** | 1e-5 | 8.50 | 9.68 | 0.2092 @ 570x |
> | ccssco | 2.2917 | 1.2138 | **1.0439** | 1e-4 | 8.52 | 25.00 | 1.0076 @ 13.6x |
>
> Across `random_state` 0-4 the `shared` + auto ridge column spans
> 0.0153-0.0168 / 0.2255-0.2326 / 1.0439-1.0443. It now beats `nominal` on all
> three, by 0.0005 / 0.0527 / 0.1699; butane's margin is inside its seed
> range, so read butane as a tie. The accuracy price of the ridge against the
> unusable raw fit is 0 / 0.017 / 0.036. The table above it and the note below
> are the 2026-11-25 and 2026-12-08 records.

> **Re-measured 2026-12-08** (A-P1; previously `0.0170 / 1e-7 / 9.39 / 10.96 /
> 0.0092 @ 991x` - *that butane row has no committed frcmod or JSON and cannot
> be reproduced; noted 2026-12-10, audit item 11* and `0.2677 / 1e-4 / 4.94 / 4.14 / 0.2158 @ 1043x`).
> **On butane the automatic ridge no longer engages**: the unregularised
> `shared` fit already sits at 8.33x, under `cancellation_warn`, so the
> "`shared` + auto ridge" and "`shared` raw" columns are the same fit and
> `build_force_fields("butane")` no longer emits a `fitted_ridge` leg. The
> mechanism is unchanged where it still applies.

> Every RMSE in that table, and in the MD tables below, is at the **production
> greedy term search** — including the `shared raw` column, which is the
> unregularised fit whose frcmod was exported and run, not the floor. The
> floors are lower (0.0039 / 0.2024 / 1.4986; §3.2a) and are not exportable:
> their coefficient vector is the one an `rcond` of 4e6 makes meaningless.
> Comparing a ridged fit with an unregularised fit at the *same* model
> selection is what isolates the penalty, which is what these tables are for.

> **CORRECTED (audit M 5.4): the `nominal` column above was the wrong
> quantity for two of three molecules.** Those figures were item 5's
> *index-zeroing full-grid floors*, not the `nominal` export's score, so the
> column mixed configurations with its neighbours. Measured correctly: butane
> **0.0267** (not 0.0171) and 1-butanol **0.3567** (not 0.2997); ccssco's
> 1.7546 was right. **This makes the claim stronger, not weaker** - "dominates
> `nominal` on two of three molecules and ties on the third" becomes
> **dominates on all three**, by 0.0097 / 0.0890 / 0.0660. A fourth case of
> this project being harder on itself than its evidence required.


So it **dominates `nominal` on two of three molecules and ties on the third**
(*on the current grids: all three, with butane inside its seed range; note
above*),
is integrable on all three, and keeps the instance semantics that make the
parameters correct for every torsion the frcmod touches. The accuracy price
against the unusable fit is 0.001 / 0.052 / 0.188 kcal/mol.

**Two deliberate separations.**

1. **Rank and conditioning are properties of the data, never of the penalty.**
   They are measured on the *unaugmented* system. This was a real bug while
   implementing: taking `rank` from the augmented solve silently stopped the
   "rank deficient" and "fewer points than parameters" warnings from firing,
   hiding an aliased basis behind the regulariser. A test now pins it.
2. **A floor is a benchmark quantity, not a force field.** The published
   full-grid floors are measured with the penalty **off** (a floor regularised
   toward zero is not a floor); production defaults it **on**. The two numbers
   answer different questions and are reported separately
   (`gtfit.FLOOR_SETTINGS_OVERRIDES`).

**CONFIRMED IN MD (2026-11-25).** The exported force field was re-tested
through the same harness that condemned the unregularised one, on 1-butanol in
the gas phase from a stored relaxed grid geometry:

| leg | fit RMSE | bond strain, L-BFGS | 1 K | 100 K | 300 K |
|---|---|---|---|---|---|
| GAFF2 | 0.7615 | 1.000 | ok | ok | ok |
| `shared`, unregularised | 0.2158 | **1.188** | **3.9e12 K** | **6.4e9 K** | **3.2e8 K** |
| **`shared` + auto ridge** | **0.2677** | **1.0014** | **ok** | **ok** | **ok** |

Sustained run, Langevin 300 K, `dt = 1` fs, 10 ps, 501 frames:

| leg | mean T | max T |
|---|---|---|
| GAFF2 | 313.1 K | 521.5 K |
| **`shared` + auto ridge** | **306.4 K** | **487.3 K** |

So the regularised force field is not merely integrable, it is **marginally
better behaved than GAFF2** on this molecule, while reproducing the ANI-2x
surface 2.8x more accurately (0.2677 vs 0.7615). The unregularised fit reaches
3.9e12 K at a **1 K** target, i.e. it is not a thermostat or timestep problem.

**Extended to four molecules (2026-11-25).** Same harness, same protocol
(L-BFGS probe, a 1/100/300 K ladder, then sustained 10 ps Langevin at 300 K,
`dt = 1` fs). "faithful" means the sustained mean stayed within 15% of the
300 K target:

| molecule | d | leg | RMSE | ratio | lambda | strain | sust. mean / max | integrable | faithful |
|---|---|---|---|---|---|---|---|---|---|
| 1-butanol | 2 | GAFF2 | 0.7615 | - | - | 1.0000 | 313.1 / 521.5 | yes | yes |
| | | raw | 0.2158 | 1043 | 0 | 1.1876 | **blew up** | **no** | - |
| | | **+ridge** | 0.2677 | 4.9 | 1e-4 | 1.0014 | **306.4 / 487.3** | **yes** | **yes** |
| ccssco | 3 | GAFF2 | 2.6769 | - | - | 1.0000 | 325.9 / 591.2 | yes | yes |
| | | raw | 1.5006 | 18.2 | 0 | 1.0050 | **424.9 / 1712.1** | yes | **NO** |
| | | **+ridge** | 1.6886 | 3.2 | 1e-3 | 1.0007 | **286.9 / 531.6** | **yes** | **yes** |
| glycol (unseen) | 3 | GAFF2 | 1.1635 | - | - | 1.0000 | 289.6 / 510.9 | yes | yes |
| | | raw | 0.6545 | 1068 | 0 | 1.1544 | **blew up** | **no** | - |
| | | **+ridge** | 0.6916 | 2.7 | 1e-6 | 1.0000 | **322.8 / 600.7** | **yes** | **yes** |
| acetanilide (unseen) | 2 | GAFF2 | 1.9104 | - | - | 1.0000 | 305.1 / 486.6 | yes | yes |
| | | raw | 0.7806 | 11.7 | 0 | 1.0003 | 352.0 / 820.4 | yes | **NO** |
| | | **+ridge** | 0.7875 | 9.6 | 1e-5 | 1.0010 | **354.1 / 709.2** | yes | **NO** |

> **RETRACTED as thermal-fidelity verdicts (audit finding 18; SUMMARY §-1).**
> The "faithful" column, and every "runs N% too hot" below, come from a
> 0.5 ps equilibration that released start-geometry strain into the
> measurement and was biased against the fitted legs (GAFF2 off by ~13 K,
> fitted legs by 25-44 K). The harness now defaults to 5 ps (10 ps below
> 100 K). The "integrable" column stands: blow-ups are not an equilibration
> artefact.
>
> **Re-measured 2026-12-10, current grids** (`branch_consistent_eref.md` §9a,
> `reports/data/item9b_md_*.json`; RMSE / ratio / lambda / L-BFGS strain /
> verdict):
>
> | molecule | leg | RMSE | ratio | lambda | strain | integrable |
> |---|---|---|---|---|---|---|
> | 1-butanol | GAFF2 | 0.7126 | - | - | 1.0000 | yes |
> | | raw | 0.2092 | 570 | 0 | 1.0002 | **no** (2.6e8 K at 1 K) |
> | | + ridge | 0.2265 | 8.50 | 1e-5 | 1.0024 | yes |
> | ccssco | GAFF2 | 2.2917 | - | - | 1.0000 | yes |
> | | raw | 1.0076 | 13.58 | 0 | 1.0375 | yes |
> | | + ridge | 1.0439 | 8.52 | 1e-4 | 1.0008 | yes |
> | glycol | GAFF2 | 1.1635 | - | - | 1.0000 | yes |
> | | raw | 0.6432 | 810 | 0 | 1.0014 | **no** |
> | | + ridge | 0.6914 | 2.86 | 1e-5 | 1.0000 | yes |
> | acetanilide | GAFF2 | 1.5534 | - | - | 1.0000 | yes |
> | | raw | 0.4215 | 12.48 | 0 | 1.0002 | yes |
> | | + ridge | 0.4354 | 9.90 | 1e-5 | 1.0002 | yes |
>
> The two raw fits with ratios in the hundreds still blow up; every other leg
> integrates. 1-butanol's raw fit no longer breaks a bond under L-BFGS
> (strain 1.354 -> 1.0002) and still blows up, so the blow-up is the 570x
> cancellation, not the bond-breaking.

**Three of four confirmed. The two-tier threshold is validated by ccssco**: its
raw fit sits at ratio 18.2, i.e. in the `warn` band rather than `severe`, and
its measured behaviour matches exactly - it **integrates** but runs 42% too hot
(424.9 K at a 300 K target, max 1712 K). So "warn" means "stable but not
thermally faithful", which is a real and distinct failure mode, and the ridge
repairs it.

**acetanilide is a genuine failure and the ridge does not fix it.** Both its raw
and regularised exports integrate and keep the molecule intact, but both run
~16% too hot (352 / 354 K against GAFF2's 305 K). The penalty barely engages
(λ=1e-5, ratio 11.7 -> 9.6) because the amplitudes are not the pathology here.

**The cause is the 30 deg grid step aliasing `n = 6`** (§3.9: `6 x 30 = 180`,
so `sin(6*phi) = 0` at every node). The exported model carries **10-16 kcal/mol
in `n = 6` terms** on four quartets - amplitudes the grid cannot constrain,
because the component that would penalise them is identically zero at every
fitted point. MD then visits the off-node geometries the fit never saw.

**My own first guess about the mechanism was wrong, and the probe refuted it.**
Snapping each aliased term's phase onto the identifiable axis (preserving
`PK cos(PHASE)`, zeroing `PK sin(PHASE)`) makes it **worse**, not better:
567.6 K mean at a 300 K target against 354.1 un-snapped. So the unidentifiable
*phase* is not the problem - the *amplitude* is, and snapping preserves it.

### 3.8c The 24 deg regeneration: the alias was real, and replication qualifies the failure

> **Read §3.8c-§3.8f with this note (2026-12-10).** They are the record of
> 2026-11-26 to 2026-12-09, and two later findings overtake most of them:
>
> 1. **Every thermal-fidelity verdict in them is retracted** (0.5 ps
>    equilibration; SUMMARY §-1, audit finding 18). At 5 ps no leg on any
>    acetanilide grid runs resolvedly hotter than GAFF2, and none is out of
>    band (`branch_consistent_eref.md` §9c).
> 2. **The grid defects they analyse were reference branch error, now
>    removed** (branch-consistent `E_ref`, `reports/changes/branch_consistent_eref.md`).
>    All three acetanilide grids pass the mirror guard (`E_ref` 0.0006
>    kcal/mol RMS), with no discordant pair, so the reflection repair of
>    §3.8e moves every floor by exactly 0 (`floor_dependents.json`). The
>    reference had been off its branch at 42 (30 deg), 71 (24 deg / 4) and
>    69 (24 deg / 8) nodes. The 4- and 8-start 24 deg grids are now the same
>    surface (0.0003 RMS).
>
> Current numbers (30 deg / 24 deg / 4 / 24 deg / 8): floor 0.2917 / 0.3902 /
> 0.3907; GAFF2 1.5534 / 1.6612 / 1.6611; shipped fit at seed 0 0.4354 /
> 0.6404 / 0.6605 (`random_state` 0-4: 0.3413-0.5537 / 0.5610-0.6619 /
> 0.5175-0.6605); ridged cancellation ratio 9.90 / 5.99 / 9.17. The 30 deg
> alias content is now 0.0005 (raw) and 0.0041 (ridged), not 2.4543; glycol's
> is 0.0014. That the alias was a consequence of the off-branch reference is
> consistent with this but was **not separately measured** (the keyed CV
> folds changed the term search at the same time). "It takes an alias-free
> step *and* enough starts" now holds only for the raw leg.

acetanilide was regenerated at **24 deg** (alias-free for the `gaff` basis,
§3.9) as a controlled experiment: a *new* `acetanilide24` entry, same ETKDG
seed, bit-identical GAFF2 topology (`max|dq| = 0`, byte-identical frcmod), same
start node, and the GAFF2 MD leg identical to the last digit.

| | 30 deg | **24 deg** |
|---|---|---|
| alias content `PK*|sin PHASE|` | 2.4543 kcal/mol over 4 quartets | **0.0000** |
| `n = 6` amplitudes (summed / max) | 52.11 / 16.53 | **1.83 / 1.04** |
| mirror-symmetry violation (limit 0.178) | 0.4805, 2/144 nodes | **1.0049, 5/225 - WORSE** |
| sustained 300 K, ridged leg | 354.1 K | **320.6 K** |
| sustained 300 K, raw leg | 352.0 K | **418.9 K - worse** |

**The aliasing diagnosis is confirmed in the exported model**: the
unconstrainable amplitude goes to exactly zero and the `n = 6` terms collapse
from 16.5 to 1.0 kcal/mol. At 30 deg every `n = 6` phase sat within 5 deg of
the identifiable axis; at 24 deg the surviving `ca-ca-ns-hn` phase is 319.75
deg, off-axis precisely because it is now identifiable.

**But replication qualifies the single-trajectory verdict, and this corrects
§3.8b above.** 48 paired replicas, sustained mean at a 300 K target:

| leg | mean +- sd | outside the 15% band |
|---|---|---|
| GAFF2 | 288.0 +- 19.1 | 1/48 |
| ridged, 30 deg | 322.1 +- 20.3 | **8/48** |
| **ridged, 24 deg** | **309.9 +- 17.8** | **1/48 - GAFF2's own rate** |
| raw, 24 deg | 372.7 +- 48.3 | 32/48 |

Paired: `ridge24 - ridge30 = -12.2 K, t = -3.37`. So **24 deg is a real and
statistically significant improvement, and it brings the out-of-band rate down
to GAFF2's own.** However, **the 354.1 K single trajectory reported for the
30 deg ridged leg is 1.6 sd into the upper tail of its own leg, whose mean
ratio is 1.074 - *inside* the band.** So "the 30 deg ridged export fails" does
not survive replication; what survives is that it is measurably worse than
24 deg and goes out of band 8x as often. A +-15% band on a 10 ps mean for a
19-atom molecule is about as wide as the thermostat's own spread (GAFF2 has a
replica at 254.4 K), so **single-trajectory verdicts at this length are not
reliable** and should not have been stated as such.

**Three things 24 deg does not fix.**

1. **The grid got worse**, not better: the mirror violation roughly doubles
   (0.4805 -> 1.0049, 5 of 225 nodes, worst node 9.756 kcal/mol excess -
   larger than any branch gap the generator recorded, so all four starts missed
   the lower branch with no signal). Aliasing and branch error therefore remain
   **confounded**. Two things keep the inference alive: the *direction* (the
   reference got worse while the dynamics got better, so the reference cannot
   be the cause), and the fact that the mechanism is measured in the **exported
   model** rather than only in a trajectory. Both grids' `e_mm` and `e_gaff2`
   surfaces are mirror-symmetric to ~1e-3, so the defect is purely in the
   ANI-2x relaxed scan.
2. **The `shared` near-degeneracy is untouched by the step.** The huge
   amplitudes *moved* rather than vanished: `c3-c-ns-ca` now carries
   `PK = 143.4` (raw) / `41.1` (ridged) at `n = 1`. Raw cancellation is 18.39 at
   24 deg against 11.7 at 30 deg. **The ridge remains load-bearing.**
3. **The 24 deg floor is reference-limited**, unlike the 30 deg one: dropping
   the defective nodes moves it `0.7979 -> 0.5113` (**-36%**), against
   `0.6591 -> 0.6539` (**-0.8%**) at 30 deg. Paired comparisons on it are
   sound; no absolute claim below ~1 kcal/mol is. *(Re-measured at the
   corrected floor definition, §3.2a. The published pair was
   `0.8484 -> 0.5362` (-37%) against `0.7806 -> 0.8235` (+5%); the 30 deg sign
   flips from +5% to -0.8%, which makes the conclusion stronger rather than
   weaker — the number barely moves either way, so the floor is
   basis-limited.)*

**One new, unexplained observation**: in the sustained run the 24 deg legs hold
`C-C-N-C` at about `-150 +- 4` deg rather than the planar `+-180` where GAFF2
and the 30 deg legs sit. Rigid and stable there, but ~30 deg off planarity for
an amide. Recorded, not explained.

**Floor-field convention, decided.** `check_grid.mirror_pairs`'s
`floor_without_defective_*` fields are now measured **ridge-off**, matching
`gtfit.FLOOR_SETTINGS_OVERRIDES` and therefore `floors()`. The field is a
*floor sensitivity*, so measuring its numerator with the production ridge while
the denominator has none compares two different quantities. It also closes a
live reproducibility trap: every recorded value in `reports/data/` predates
`ridge_auto` and is therefore ridge-off, while the field had come to be
*recomputed* ridge-on - so regenerating `unseen_grid_checks.json` would have
moved acetanilide's 0.8235 / 0.9571 to 0.9430 / 1.0832 and broken
`test_acetanilide_floor_is_basis_limited_not_reference_limited` **with no change
to the underlying data**. Verified after the change: recomputation returns
**0.82346 / 0.95712**, i.e. the published values. `_unridged` remains an
identical back-compatible alias and the production-ridge variant is exposed as
`_ridged`, which is comparable with no floor.

> **The same trap has fired once more, and is closed the same way
> (2026-12-06).** The floor overrides now carry `term_search="none"`, and
> `mirror_pairs` reads them, so a recomputation of these fields gives
> **0.6539 / 0.8354** rather than the stored 0.8235 / 0.9571. The stored
> `unseen_grid_checks.json` **cannot** be regenerated in this repository at
> all — it also reads the item 7 `fit` stores for the branch-gap distribution,
> and `work/item7/` is not committed — so its `floors` and
> `floor_without_defective_*` fields are, and are labelled as,
> **pre-change greedy measurements**. The current-definition values live in
> `reports/data/floor_dependents.json`, written by
> `benchmarks/validation/floor_dependents.py`, which calls these same
> functions unchanged. Note that `shared_consistent_full_basis` in the stored
> file already *is* the new floor (0.6591 / 0.7979 / 0.5355 / 0.5991), so the
> two files agree where they overlap.

### 3.8d RESOLVED: the fix is an alias-free step **and** enough starts

`n_starts = 8` at 24 deg was run (545 s at 9 workers, 225/225 nodes, 0 failed).
It **decouples the confound and closes it**:

| | 24 deg / 4 starts | **24 deg / 8 starts** |
|---|---|---|
| mirror violation (limit 0.178) | 1.0049, max 9.756, 5 nodes | **0.4006, max 4.126, 2 nodes** - still fails, but below the 30 deg grid's 0.4805 |
| `shared` floor (ridge off) | 0.7979 | **0.5355** - best on this molecule |
| …dropping defective nodes | 0.5113 (**-0.29**, reference-limited) | 0.5097 (**-0.03**, basis-limited again) |

*(Both rows re-measured at the corrected floor definition, §3.2a. They read
0.8484 / 0.5807 and 0.5362 (-0.31) / 0.5325 (-0.05) at the superseded greedy
definition; the reference-limited / basis-limited split is unchanged.)*

48 paired replicas, sustained 10 ps at 300 K:

| leg | cancel | max `|PK|` | max F at node | mean +- sd | ratio | outside band |
|---|---|---|---|---|---|---|
| GAFF2 | - | - | 0.128 | 289.1 +- 19.3 | 0.964 | 1/48 |
| ridge, 30 deg | 9.63 | 48.5 | 15.15 | 322.1 +- 20.3 | 1.074 | 8/48 |
| ridge, 24 deg / 4 | 9.42 | 41.1 | 16.19 | 309.9 +- 17.8 | 1.033 | 1/48 |
| **ridge, 24 deg / 8** | **4.06** | **15.0** | **3.415** | **292.2 +- 13.1** | **0.974** | **0/48** |
| raw, 24 deg / 8 | 17.5 | 139.8 | 2.474 | 310.1 +- 17.2 | 1.034 | - |

Three firsts on this molecule: the cancellation ratio **clears**
`cancellation_warn = 10` (4.06) rather than sitting just under it; the node
force drops 4.7x (16.19 -> 3.415, though still ~27x GAFF2's 0.128, so "GAFF2's
régime" would overstate it); and **the unregularised export is faithful too**,
for the first time anywhere in this project.

**Revised verdict: neither half of the fix works alone.** 30 deg / 4: unfaithful.
24 deg / 4: the shipped export is fixed, the raw export and the grid get worse.
24 deg / 8: both legs faithful, cancellation under threshold, best floor, mirror
violation below the 30 deg grid's. Cost 545 s against 452 s for the original.

**A pre-registered prediction was recorded before the run and was wrong on all
five nodes, exactly inverted** - rows 55/64 were predicted recoverable and came
back bit-identical, while 88/193/217 were predicted unrecoverable and were all
recovered. The lesson, recorded: **reachability is a property of the target, and
the mirror partner is a different target.**

### 3.8e The residual defect is exactly repairable, by reflection, for free

`benchmarks/ground_truth/mirror_repair.py`. For an **achiral** molecule,
negating one Cartesian component maps a conformer to a conformer of the same
molecule: every dihedral flips sign, ANI's AEVs are reflection-invariant, and
the reflected geometry is **already a stationary point at the mirrored target**.
So the lower branch transfers **by arithmetic** - no optimization, no reference
call.

Verified with ANI single points: reflected dihedrals hit the target to
**3.3e-06 deg**, and the energy matches the stored mirror energy to a
**constant** `+0.0705` kcal/mol with spread **1e-06** across every node of every
grid. A constant offset is a unit-constant difference that cancels in relative
energies (§3.3), so the agreement *is* the proof. Removable excess: 5.74
(30 deg), 15.58 (24/4), 5.14 (24/8) kcal/mol. glycol, which passes the guard,
correctly has nothing to repair - the control.

**It is strictly better than more sampling for the residual nodes**: rows 55 and
64 are exactly the two that 545 s of extra starts could not reach.

**Nothing has been applied.** `--apply` writes a *new* file and never
overwrites, because a repaired grid is mirror-symmetric **by construction** and
the guard then stops being an independent check; that caveat and a
"`geom_ref` no longer matches `e_ref` at a repaired row" warning go into the
metadata. Whether to adopt a repaired grid is an open decision, now on numbers.

**`branch_gap` cannot find this defect**, measured on all five nodes: it is
informative at the **good** member of a discordant pair and identically **zero**
at the bad one, so acting on it flags the node that is already right. The mirror
test is the only guard that sees the wrong one, and it needs no reference
recomputation - which is the argument for promoting it from benchmark script to
shipped guard.

### 3.8f The alias was isolated to one molecule, and the repair is priced

**Audited every one of the 16 committed frcmods against its own grid's step:**

| molecule | step | worst `PK*|sin PHASE|` | verdict |
|---|---|---|---|
| butane | 10 deg | **0.0000** | alias-free step |
| 1-butanol | 15 deg | **0.0000** | alias-free step |
| ccssco | 20 deg | **0.0000** | alias-free step |
| glycol | 30 deg | 0.0012 (torque 0.007) | aliases `n=6`, amplitude negligible |
| **acetanilide** | **30 deg** | **2.4543 (torque 14.73)** | **the only real case** |
| acetanilide24 / 24s8 | 24 deg | **0.0000** | alias-free step |

10, 15 and 20 deg are all in §3.9's clean list, so the three development
molecules were never exposed. **acetanilide at 30 deg was the only place an
aliasing step met large `n = 6` amplitudes - which is exactly why it was the
only molecule whose MD failed.** glycol shows an aliasing step is not
sufficient on its own: it needs large amplitudes to meet it. Pinned by a test
that recomputes the audit from the committed files.

**The reflection repair, priced in memory (nothing written):**

| grid | pairs | GAFF2 baseline | `shared` floor | `nominal` floor |
|---|---|---|---|---|
| acetanilide, 30 deg | 2 | 1.9104 -> 1.8524 | 0.6591 -> **0.6690** | 1.6125 -> 1.5843 |
| acetanilide24, 24/4 | 5 | 2.7501 -> **2.6166** | 0.7979 -> **0.5195** | 1.7352 -> 1.5636 |
| acetanilide24s8, 24/8 | 2 | 2.6294 -> 2.6164 | 0.5355 -> **0.5142** | 1.5760 -> 1.5634 |
| glycol (clean) | 0 | +-0.0000 | +-0.0000 | +-0.0000 |

> **Re-measured at the corrected floor definition (§3.2a,
> `benchmarks/validation/floor_dependents.py`).** The published table read
> `0.7806 -> 0.8688` / `0.8484 -> 0.5716` / `0.5807 -> 0.5593` for the
> `shared` column and `1.6264 -> 1.6011` / `1.7688 -> 1.5713` /
> `1.5821 -> 1.5710` for `nominal`. Both sides of every arrow are floors, so
> both moved.

**The repair is a cheap substitute for doubling the starts**: repairing the
4-start grid lands within **0.05 kcal/mol** of the 8-start grid on both the
floor (0.5195 against 0.5355) and the GAFF2 baseline (2.6166 against 2.6294).
A reflection, costing arithmetic, recovers what 545 s of extra ANI-2x bought.
For any achiral molecule that is the better trade.

**And the uncomfortable half, which is now much less uncomfortable:
correcting the 30 deg reference still makes its `shared` floor WORSE, but by
+0.0099 rather than the published +0.0882 — a factor of nine.** The two
defective nodes sat where an additive basis wanted them, so **the published
0.7806 was flattered by its own reference error** — that survives, and so does
the direction of the node-dropping sensitivity. What does not survive is the
magnitude: the lucky nodes were flattering the *greedy subset*, which had 33
columns to place, far more than they flatter the 61-column full basis, and at
+0.0099 the effect is no longer material against anything on this molecule.
GAFF2's
baseline and the `nominal` floor both *improve* under the same correction, so
the surface genuinely became more self-consistent; it is the `shared` basis
that loses its lucky nodes. This is the fifth instance in this project of a
number being flattered by reference error (cf. §0's table).

glycol is the control: **exactly zero** change on a clean grid, so the tool
cannot be "fixing" good data. Two unit tests pin the premise the repair rests
on - a reflection preserves every pairwise distance (so the molecule is intact
and ANI's AEVs are unchanged) and negates every dihedral - and a third asserts
`discordant_pairs` always nominates the **higher** member, since nominating the
lower would replace good data with bad.

### 3.8g Two recommendations that would make this defect class unreachable

Not implemented - both change shipped behaviour and are the owner's call. The
first is the important one and is recorded here with a correction to how it was
proposed.

**1. Move the reflection UPSTREAM, into the multi-start generator**, rather than
adopting a repaired grid. Seed each node's start set with the reflected winning
geometry of its mirror partner: no new reference calls, ~20 lines, and the
defect becomes *unreachable* instead of patched. It would have prevented every
acetanilide failure in this item, and it is strictly better than post-hoc
repair, which spends the mirror guard outright.

> **Caveat, because the proposal as made overstates this.** It was argued that
> "the guard still works afterwards as an independent check". It does **not**,
> fully. §3.8e establishes that a reflected geometry is *already a stationary
> point* at the mirrored target, so a node seeded that way converges straight
> back to it and `E(X) = E(-X)` then holds largely **by construction** - which
> is the same objection as post-hoc repair, merely weaker. Seeding uses the
> symmetry to manufacture the data the guard then tests for symmetry.
>
> The fix is cheap: **hold out an unseeded control subset** (say 10% of nodes,
> chosen by seed) on which the guard retains full power, and report the guard
> separately on seeded and unseeded nodes. Then the defect is prevented
> *and* a genuine independent check survives. Without that, adopting the
> upstream seeding would quietly remove the only diagnostic that can see this
> failure class.

**2. Promote the mirror test from a benchmark script to a shipped guard.**
Agreed without reservation. It is the only diagnostic that sees this class -
`branch_gap` was measured to be informative at the **good** member of a
discordant pair and identically **zero** at the bad one, so acting on it flags
the node that is already correct - it needs no reference recomputation, it is
free for any achiral molecule, and it currently lives in `benchmarks/` where a
CLI user never encounters it.

Lower priority, also unimplemented: closing the two CLI reachability gaps
(`include_warm_start`, `ConformerSettings.base_seed`), a 1-D relaxed scan along
omega to explain the displaced amide minimum, and `d = 3` at 24 deg with 8
starts (~2.5 h).

**`--conformer-strategy warm` is not the lever it looks like.** It *replaces*
multistart, and §4.1 calls warm start a trap. The policy that scores best there
(warm + (a)x4) needs `make_generator(include_warm_start=True)`, and **the CLI
cannot ask for it on an acyclic molecule**: `include_warm_start="auto"` resolves
to `ctx.has_ring_torsion`, measured `False` for acetanilide, with no override
flag. Another item-7-class gap.
The 5 defective nodes are currently unreachable through the shipped interface
(append-only store, `--resume` skips held targets, no explicit target list) -
itself a usability gap.

acetanilide is doubly compromised in any case: its grid independently fails the
mirror-symmetry guard at 0.4805 kcal/mol RMS, so its reference is the weakest
in the project. *(2026-12-10: no longer true. Since the branch-consistent
`E_ref` the 30 deg grid passes the guard at 0.0006 kcal/mol RMS with no pair
above tolerance, `mirror_by_surface.json`.)*

**Honest limits.** *(2026-12-10: the butane ratio of 9.39 below is the
2026-11-25 record, which has no committed frcmod or JSON and cannot be
reproduced. On the current grids butane's unregularised `shared` fit sits at
0.49 and the ridge does not engage, so the thin-margin concern no longer
applies to butane; the integrability verdicts of the item 9b records are now
pinned, through `reports/data/cancellation_invariance.json`, by
`tests/test_cancellation_what_it_predicts.py`. The 1 K
"5.9 K against 1.07 K" residual is a 0.5 ps number and is retracted with the
rest, SUMMARY §-1.)* The stability tests for this extension were **not
committed** - that agent was stopped before it committed them - so these
numbers are in `reports/data/item9b_md_*.json` and reproducible, but not
pinned by the suite. Calibrated and confirmed on four molecules for MD and
three for the diagnostic thresholds. butane lands at ratio 9.39 against a
threshold of 10 - a thin margin on one of three, and this project has already
been bitten twice by knife-edge thresholds; a user wanting more room should
lower `cancellation_warn`, which costs ~0.005 kcal/mol. One residual: at a 1 K
target the ridge leg runs at mean 5.9 K against GAFF2's 1.07 K, so its
gradients are slightly rougher than GAFF2's even though it is stable. Nothing
has been tested in MD at `d = 3` or on the unseen molecules.

### 3.8h The export writes 7 PK and 6 PHASE decimals (decided 2026-12-09)

*Heading was "OPEN DECISION: the export writes 4 decimals, and 7 is
format-safe" until 2026-12-09. Current numbers (2026-12-10,
`reports/data/export_faithfulness.json`): the worst error over every
configuration is **1.6694e-06 kcal/mol** at the shipped 7/6, in the
reference configuration (1-butanol raw), 29951x inside the 0.05 target; the
same fit at 4/4 is 9.4953e-04. The shipped 1-butanol + auto ridge export is
at 5.7e-07, and every other configuration at 1.5e-07 to 6.3e-07. History of
the reference configuration's figure: 1.27e-03 when filed; 9.96e-04 after
A-P1; 7.62e-04 on the 2026-12-09 grids at 4 decimals; 1.08e-05 at 7/6 on
those grids; 1.67e-06 at 7/6 on the current grids.*

The frcmod export is faithful to **1.27e-03 kcal/mol** in the reference
configuration, ~39x inside the 0.05 target. It was published as 6e-05 and
"800x inside"; **no shipped configuration reaches that**, and the closest
anything comes is 1.37e-04 in `nominal` mode, which is not what ships. The
conclusion stands and the margin was overstated 21x.

The whole remaining error is text precision, and **the project already wrote
the code for a 160x improvement but does not use it on the shipping path:**

| writer | PK decimals | PHASE decimals | used by |
|---|---|---|---|
| `fitting.frcmod_dihe_lines` | **7** | **6** | not the shipped export; its docstring says it writes extra digits "so that a text round trip costs ~1e-7 rather than ~1e-5" |
| `topology.format_dihe_line` | **4** (`DEFAULT_PK_DECIMALS`) | **4** | **every shipped export** |

This is **the fourth defect in this project traceable to two definitions of
one thing**, after finding 11's instance lists, the floor's definition, and
M11's dropped periodic wrap. Here the two copies do not even disagree by
accident: one carries a docstring asserting a guarantee the other does not
provide.

Two things the re-measurement corrects about the mechanism:

* **For the configuration that ships, phase rounding is not the cause.** The
  audit attributed the error to PHASE rounding on a huge amplitude, which
  holds for the raw fits (butanol raw: 1.09e-03 phase against 3.17e-04 PK)
  and **fails for every ridged one** (butanol+ridge: 6.85e-04 PK against
  5.27e-06 phase). Since `ridge_auto` is what production applies, widening
  PHASE alone would leave the shipped path where it is. **Widening PK is what
  helps.**
* **The error barely depends on amplitude.** butanol+ridge has
  `max|PK| = 4.14` and a *larger* PK-rounding error than butanol raw at
  `max|PK| = 1632.96` -- amplitudes 395x smaller, error twice as big --
  because rounding is absolute and the raw fit's large roundings partly
  cancel. Every error sits within 3x of `n_terms * 5e-5`, so 6e-05 needed
  about one term at a 1e-4 quantum and was never a property of the export
  path.

**The stated blocker is now removed.** The measurement was left open because
"AMBER compatibility beyond our own parser wants a `tleap` round trip I cannot
run here" -- but `tleap` *is* present, in this project's own env
(`$CONDA_PREFIX/bin/tleap`); it is simply not on `PATH` unless the env is
activated. Driving the real shipping writer at 7/6 decimals and handing the
result to the real `tleap`:

| check | result |
|---|---|
| `tleap` exit status | **0**, `Errors = 0; Warnings = 0; Notes = 0` |
| DIHE records recovered from the prmtop | **26 / 26** |
| worst \|PK written - PK in prmtop\| | **4.6e-08** kcal/mol |
| worst \|PHASE written - PHASE in prmtop\| | **1.5e-04** deg |

So the wider field is **format-safe for AMBER's own reader**, not just for
ours: `_right_field` widens rather than truncating, and nothing downstream
objects.

> **Decided 2026-12-09 (owner-approved):** `topology.DEFAULT_PK_DECIMALS` is
> **7** and `DEFAULT_PHASE_DECIMALS` is **6**, the precision
> `fitting.frcmod_dihe_lines` already wrote, so the two writers now agree.
>
> - Every committed frcmod under `benchmarks/md_populations/exported/` was
>   re-exported at 7/6 in the same regeneration as the branch-consistency
>   fixes, so there is no seam between old and new exports.
> - Every one went through `tleap` in its own export
>   (`forcefield._export` -> `generate_amber`) and passed
>   `verify_frcmod_round_trip` against the resulting prmtop, which raises on
>   failure.
> - On the current grids the reference configuration is **PHASE-limited** at
>   6 decimals (phase-only 1.55e-06 against PK-only 4.9e-07): its
>   `max|PK|` is 947.
> - The line is one column wider (55 against the classic 54). Everything after
>   the 11-character type field is free-format, and `tleap` reads it.
> - 4/4 is still available explicitly (`pk_decimals=4, phase_decimals=4`).
>
> The paragraph below is the record of the decision as it stood open.

**The decision is not mine to take, and it is not taken.** Changing
`DEFAULT_PK_DECIMALS` from 4 to 7 would improve the reference configuration
~160x, to **8.08e-06**, and bring every configuration inside the originally
published 6e-05. But it alters the text of **every future export** while the
committed frcmods stay at 4 decimals, which is a reproducibility seam across
`benchmarks/md_populations/exported/`. An attempt to flip it in this session
was refused by the permission system, correctly -- it is a shipping decision
about artifact format. It is recorded here with its payoff and its risk
measured, so that applying it is a one-line change and not a research task.

*Harness: `benchmarks/validation/export_faithfulness.py`, which isolates the
claimed quantity with no `tleap` or OpenMM and reproduces the audit's
prmtop-based numbers to ~1% by a different instrument. Data:
`reports/data/export_faithfulness.json`.*

### 3.9 The sampling grid step decides which periodicities are identifiable

A Phase 1 finding that was not on anyone's list. Identifiability is set by the
*grid*, not by the basis.

**Correction to an earlier draft of this section, which claimed 15 deg was the
identifiability floor: it is not.** The coarsest alias-free step for the `gaff`
basis is **24 deg** (18, 20 and 24 are all clean), verified by measuring the
rank of the actual design matrix on each grid. So identifiability does *not*
single out 15 deg; the justification for the 15 deg default is **resolution**
(§5), and identifiability merely confirms it is safe, with margin. What the
analysis does rule out is the conventional coarser choices: 30, 36, 40, 45 and
60 deg all alias.

A step `h` aliases periodicity `n` when

* `n*h` is a multiple of **180 deg** - then `sin(n*phi) = 0` at *every* node, so
  the **phase** of that periodicity is unidentifiable (one lost rank per
  quartet, however many points are added); or
* `n*h` is a multiple of **360 deg** - then `cos(n*phi) = 1` at every node, so
  that cosine column **is** the constant column.

Worked out for the default `gaff` basis `{1,2,3,4,6}`:

| step | what collapses | identifiable dimension |
|---|---|---|
| 60 deg | `cos(6phi) = 1` (= the constant), `sin(3phi) = 0`, `cos(4phi) = cos(2phi)` | `1 + 5d` |
| 30 deg | `sin(6phi) = 0` -> n=6 phase lost | `1 + 9d` |
| 45 deg | `sin(4phi) = 0`, `cos(6phi) = cos(2phi)` | `1 + 7d` |
| 36 deg | `cos(6phi) = cos(4phi)` | `1 + 8d` |
| **24 deg** | nothing - **the coarsest step that supports the full basis** | full |
| 20 deg | nothing | full |
| **15 deg** (default) | nothing, with margin | full |

The `1 + 5d` prediction at 60 deg is exactly the measured rank (16) of the
31-column fit to `ref_3d.dat`, which is how this was found. The general rule
needs a third clause for the 36/45 deg cases: `n` and `n'` share a column when
`(n ± n')*h` is a multiple of 360 deg. `sampling.alias_report` implements all
three clauses, and a test asserts the predicted rank loss equals the rank loss
`fitting.solve_lls` actually measures, for `d = 1` and `d = 3` at 15, 30 and
60 deg.

Consequences, all implemented:

1. The **15 deg sampling default is alias-free with margin**: the
   identifiability floor for the `gaff` basis is 24 deg, so 15 deg is a safe
   default rather than a knife edge, and the first *conventional* coarser
   choice (30 deg) is the one that breaks. `sampling.coarsest_alias_free_step`
   computes the floor for any basis (30 deg for `hopkins` `{1,2,3,4,5}`).
   A coarser step warns by default, naming the periodicities it aliases, and
   `SamplingSettings.on_alias="raise"` refuses outright; there is no silent
   option.
2. The **20 deg** 3-D ground-truth grid is safe.
3. The **convergence metric** in §5 is evaluated on a **5 deg** grid regardless
   of the sampling step - on a coarse grid it would be blind to precisely the
   high-periodicity components the fit is still moving.
4. The solver needs the zero-column guard of §3.2, since an aliased column has
   norm ~1e-15 rather than exactly 0.

---

## 4. Conformer generation for n-D points

The open question Agent A settles **by benchmark**:

* **(a) RDKit sequential** - ETKDG embed, `SetDihedralDeg` per dihedral in
  turn, verify all `d` values, then MMFF minimization with
  `MMFFAddTorsionConstraint` on all `d` torsions.
* **(b) Warm start / "gentle twisting"** - start from the nearest
  already-optimized point in dihedral space (periodic distance), drive to the
  target in steps of `<= 15` deg with MM restraints on all `d` torsions. This
  is what the thesis does when running from scratch.
* **(c) Multi-start** - (a) or (b) from several seeds / rotamers (OH, methyl),
  keep the lowest energy after the reference optimization.
* **(d) TorsionDrive / geomeTRIC** wavefront propagation - benchmark only, on a
  coarse full grid, if installable.

Measured per strategy: final dihedral error; failure rate (embedding, clashes,
ring problems, chirality/stereo flips); **energy hysteresis** - the same target
reached from different starts must give the same energy, and the hysteresis
distribution in kcal/mol is reported because hysteresis corrupts the fit
directly; and time per point.

`SetDihedralDeg` on one bond is expected to leave other acyclic dihedrals
unchanged - **verified, and it holds exactly**: across 24 embeddings per system,
other torsions move by `<= 1.1e-13` deg (acyclic *and* ring), bond lengths by
`<= 1.3e-15` A, the target is hit to `5.7e-14` deg, and sequential application
is **order-independent to machine precision**. Torsions sharing the central bond
do move, by up to 180 deg, and must - which matters for the `shared` design
matrix: sibling columns are *determined*, not free. Ring bonds raise
`bond (j,k) must not belong to a ring`.

### 4.1 DECISION: multi-start RDKit, and warm start is a trap

**Default: (a)+(c) - RDKit sequential from `n_starts = 4` genuinely different
starts** (a fresh ETKDG seed *and* a preset of every non-driven rotamer),
keeping the lowest `E_ref`.

The decisive metric is not dihedral accuracy or hysteresis but the **gap to the
lowest branch found at the same target** (kcal/mol; the fit tolerance is 0.05):

| policy | ref opts/pt | butanol d=2 | CCSSCO d=3 | ring_mixed d=2 |
|---|---|---|---|---|
| (a) single start | 1 | 0.280 | 0.160 | 0.331 |
| (b) warm, nearest | 1 | 0.369 | 0.189 | **3.161** |
| (b) warm, best of 4 neighbours | 4 | 0.369 | 0.107 | **3.161** |
| **(a) x 4 = (c)** | **4** | **0.001** | **0.066** | **0.034** |
| (b) warm + (a) x 4 | 5 | 0.001 | 0.065 | 0.000 |

**Warm start's near-zero hysteresis is a trap, and this is the project's most
important negative result.** Warm start has `~0.000` kcal/mol hysteresis (versus
0.78 at `d=2` and **4.20** at `d=3` for single-start) and is nevertheless
**0.369 kcal/mol above the best branch** on butanol (sd 0.538, max 1.720; on the
best branch at only 50% of targets), and 3.161 on the ring system. Taking the
best of its four nearest neighbours changes nothing (0.369 -> 0.369): all four
predecessors sit on the *same* branch. The gap is **target-dependent, not
constant**, so the global constant column of §3.3 **cannot absorb it** - it
distorts the surface *shape* while leaving no spread in the data to warn you.
Consistently wrong is worse than noisily right. Rebuilding the anchor pool
multi-start moves butanol from 0.369/50% to 0.211/75%, confirming the
mechanism: warm start faithfully propagates whichever branch it was handed.

Hysteresis is **physical, not numerical**: ANI-2x energies are bit-identical
under random rigid motion in float32 and float64, so the numerical noise floor
is ~0. The spread measures the fact that a `d`-dimensional surface is a
*projection* - the non-driven hydroxyl and methyl rotamers are hidden variables.

**Fallback chain:** (1) (a)+(c) multi-start; (2) ring torsions keep v1's ring
branch but **per torsion, not per molecule**, plus warm start; (3) warm start
(15 deg steps, OpenMM restraints on all `d`) as an *extra member of the
multi-start set, never a replacement* - it is the only thing that reaches
targets a fresh embed cannot (+48 percentage points of the ring grid) and the
only way to stay inside the reference optimizer's pull range at high `d`;
(4) failure is a logged `SamplePoint(ok=False, reason=...)`, never a retry.

**`FixInternals` cannot drive.** Its usable pull range is **45 deg at `d=2` and
30 deg at `d=3`**; beyond that it fails with `constraint_shake_failed` on the
first optimizer step. The generator *must* land on the target. Worse, inside
the range the starting offset still changes the answer (butanol from a 60 deg
offset lands 0.87 kcal/mol lower), and at 45 deg on `d=3` it can return
dihedrals correct to `1e-8` with an energy **62 kcal/mol too high** - caught
only because `opt.run()` returned False. **Non-convergence must be a hard
failure**, never a warning.

Does the dev copy's 1D `sequential=True` warm start generalize? **Partly.** The
mechanism transfers and is what kills hysteresis, but three things do not:
there is no "previous point" (mean nearest-neighbour gap on a 15 deg grid:
3.0 deg at `d=1` and `N=40` - literally the adjacent node, which is why 1D
works - but 25.0 at `d=2`, **48.8 at `d=3`** falling only to 33.5 by `N=120`,
and 67.2 at `d=4`; at `d=3` that is already outside the 30 deg pull range, so a
single snap-to-target must become a multi-step driven path); a sparse n-D sample
inherits a *tree* of branches rooted at its first points rather than one
continuous path, so "adiabatic" is not well defined; and the 1D safeguard
becomes an n-D liability - in 1D the error it prevents is a visible spike, in
n-D it is a smooth, invisible, target-dependent offset.

**`n_starts = 4` is validated at `d = 2` but NOT at `d = 3`** (0.066 mean,
0.347 p95 gap, best branch at 78% of targets). The 8/16-start sweep to find the
knee is the first follow-up.

**And the obvious explanation for that shortfall is wrong.** It is tempting to
blame the non-driven rotamer count, but CCSSCO and butanol have the *same*
effective count: automatic discovery finds **one** asymmetric rotor on each
(the other is a methyl, whose 120 deg period makes three of four presets the
same conformer), and the benchmark preset only the hydroxyl on both. So the
`d = 3` deficit comes from somewhere else - most likely simply that the number
of distinct branches grows with `d` while `n_starts` did not.
`conformers.recommended_n_starts` exists but its own docstring says it cannot
be trusted at `d >= 3`. Open question, assigned to Phase 3.

---

## 5. Sampling and the active loop

Modes: **`sobol` (default since pre-audit item 8)** - a scrambled
low-discrepancy sequence snapped to the `d`-dimensional grid, **step 15 deg**
(24 nodes per dimension); `grid-random` - without replacement from the same
grid, the thesis's method and **the mode the point-count guidelines below were
measured with**; `continuous-random` - uniform on the torus.

**The default moved on measurement, not on principle.** Item 8 compared the
two on five molecules (butane d=1, 1-butanol d=2, CH3CH2SSCH2OH d=3, and two
molecules never used in development: acetanilide d=2, ethylene glycol d=3), in
both design modes, at three model-selection tolerances, 10 seeds each: 42
cells and 391 matched `(N, cell)` comparisons, scored against the full ANI-2x
grid. `sobol` wins all 42 cell means and 348 of 391 points, and no adverse
point exceeds 1.4 standard errors. The advantage is 0.01-0.48 kcal/mol and
**does not grow with `d`** - it tracks how hard the surface is, and the
largest of the five is a `d = 2` molecule. At `d = 3` it sits below the 0.12
kcal/mol reference noise floor and is not resolved there on its own. *(That
study ran on the multi-start grids of 2026-11-24.)*

**Re-measured on the current grids (2026-12-10).** `sobol` is better or
equal in **41 of 42** cell means, and in all 14 at the shipped `cv_tol`. No
adverse `N` point is resolved: 38 adverse points, none resolved. The one
adverse cell is 1-butanol, `nominal`, `cv_tol = 0.05`: mean difference
+0.0032 kcal/mol, with no adverse point resolved beyond noise, and not at the
shipped settings (`shared`, `cv_tol = 1e-4`). So the pre-registered "better
or equal in every case" was **not met as written**: it holds at every `N`
but not in every cell. **`sobol` stays the default by owner decision
(2026-12-10).** Source: `reports/data/remeasure_item8_defaults_decision.json`;
`reports/changes/final_remeasurement.md` §5.
`grid-random` stays supported because the `2/4/6*d*nmax` guidelines are
Hopkins's, measured with gridded random.

| knob | default | why |
|---|---|---|
| grid step | 15 deg | thesis uses 5-20 deg; 15 is 24^d nodes, dense enough that grid discretization is not the error floor |
| `n_min` before first fit | `2 * n_free_params` | = `2*(1 + 10d)` with the `gaff` basis, i.e. ~`4*d*nmax`, the thesis's "comfortable" threshold |
| batch size `b` | 4 | points in a batch are independent -> multiprocessing |
| convergence tol | 0.05 kcal/mol | max change of the analytic torsion correction over the **full grid**, over the last `k` additions |
| `k` | 5 | |
| hard cap | `30 * d * nmax` (= `6*d*nmax` x 5) | safety stop |

Convergence requires **both** the correction-change test **and** that CV RMSE
has stopped improving. The reported point counts are always set against the
`4*d*nmax` and `6*d*nmax` guidelines.

### 5.2 The loop converges on a *nominal* model; the shipped fit is *shared*

A structural limitation found when the CLI was wired up, and it is **not** a
missing argument that can simply be threaded through.

`driver.ProductionFitter` forces `design_mode="nominal"`. The reason is not
that the driver lacks the `TorsionInstance` list - it could be given one - but
that the **convergence metric cannot be evaluated in `shared` mode on an
analytic grid at all**. `shared` columns are sums over *every* torsion
instance, using angles **measured on the relaxed geometry** (§3.4). At a
hypothetical grid node that has never been computed, the angles of the
non-driven instances are unknown and unknowable without doing the chemistry.
So the in-loop metric is necessarily a **nominal-mode proxy** for the model
that actually ships.

The two models are not close. On butanol `d = 2`, all 576 ground-truth points:

| mode | parameters | RMSE vs ANI-2x |
|---|---|---|
| `nominal` (what the loop converges on) | 15 | 0.3951 |
| **`shared`** (what is exported) | **37** | **0.3254** |
| default GAFF2 | - | 0.7538 |

*(Measured on the single-start grids of 2026-11-23, before the multi-start
rebuild and the branch fixes; not re-measured — `reports/data/SUPERSEDED.md`.
On the current grid the 1-butanol GAFF2 bar is 0.7126 and the `shared` basis
minimum 0.1872.)*

They also select *different term sets per quartet*. `shared` is both more
accurate and the physically correct basis (§3.4 shows `nominal` parameters are
wrong by 1.33 kcal/mol once applied to all instances), so it stays the export
default - but it means **the stopping decision is made on a different model
from the one delivered**, which is a real gap in the method as implemented.

Options, none yet chosen: (i) accept it and verify empirically that a
nominal-mode stop also certifies the shared-mode fit; (ii) evaluate the metric
on the **computed points** rather than a grid, where instance angles are known
(a change to the brief's "analytically on the full grid"); (iii) track the
change in fitted *parameters* instead of the surface. **PHASE 3 VERDICT: (i) holds at `d = 2`, and cannot be checked at `d = 3`.**
A nominal-mode stop leaves the shipped `shared` fit within tolerance (+0.037 of
its floor against a 0.1 budget), so the gap is currently harmless - but the
margin is **3x thinner** than for the model actually being monitored, it moves
*outside* tolerance if `cv_tol` is loosened to 0.05, and at `d = 3` the rule
never fires so there is nothing to check. Unsolved, not benign. *(Measured on
the single-start grids of 2026-11-23, before the multi-start rebuild and the
branch fixes; not re-measured — `reports/data/SUPERSEDED.md`.)*

> **PRE-AUDIT ITEM 2 VERDICT (Part 1). Route (ii) taken; the reasoning above
> is right in its premise and too strong in its conclusion.**
>
> *The premise is correct and is now enforced in code.* A `shared` correction
> is a function of all instance angles; the non-driven ones are outputs of the
> relaxation. `driver.ProductionFitter.evaluate` therefore **raises** in
> `shared` mode instead of returning the driven-only sum, and
> `supports_grid_evaluation` is `False`, so a loop cannot quietly monitor a
> different question from the one it asks.
>
> *"Unknowable" is too strong, and that was worth checking* - the metric does
> not need the individual angles, only the column sums, and those are very
> nearly a function of the driven angles alone (`R^2` median 0.9993-1.0000,
> min 0.8256, regressing every shared column on the nominal basis over the
> whole grid). So an analytic surrogate exists. *It does not help*: the metric
> compares **corrections** against a 0.05 kcal/mol tolerance, and a surrogate
> learned on 200 of butanol's 576 nodes is off by RMS 0.306 / max 1.11
> kcal/mol out of sample - 44x the tolerance, and 226x at `d = 3`. Small
> column residuals are amplified by the fitted `PK`.
>
> *Route (ii) dissolves the gap by construction.* The held-out stop (§5.1,
> `driver.HeldOutMonitor`) is evaluated on **computed** points, which carry
> every instance angle, so the same rule monitors `nominal` and `shared`
> alike. The loop can now be given the instance list
> (`ProductionFitter(instances=..., specs=...)`) and converge on the model it
> ships. `benchmarks/validation/shared_metric.py`,
> `reports/changes/part1_stopping_and_shared.md`.

A related silent-fallback hazard, same area: `SamplePoint.angles_instances` is
keyed by **position** in an instance list that nothing carries alongside it.
The ground-truth grids store 18 instances per butanol point while
`topology.build_torsion_inventory` yields 30 for the same molecule - both
defensible, not interchangeable - so a refit can **silently drop to `nominal`**
unless it reconstructs the identical list. Keying by the `(i,j,k,l)` tuple, or
making the instance list a required `PointStore` metadata key, would remove the
whole class. Phase 3's silent-failure audit covers it.

### 5.1 The stopping rule, not the sampling, sets the cost of a run

Phase 1's most consequential negative result, and it changes how the project's
headline number should be stated.

On the butanol 2-D ground truth the fit **reaches** a good surface very early -
it beats GAFF2 at the hard minimum `N = 22` and lands within 0.1 kcal/mol of
the full-grid fit at median `N = 34` (`grid-random`) or `26` (`sobol`), a
17-22x saving on 576 nodes. But **certifying** that it has converged, by the
criterion in §5, takes far longer: median `N = 234`, only a 2.5x saving. The
sampling is cheap; the proof of convergence is expensive. *(The 34 / 26 are
from the convergence study, measured on the single-start grids of
2026-11-23, before the multi-start rebuild and the branch fixes; not
re-measured — `reports/data/SUPERSEDED.md`. The `sobol` value read 28 and
the saving 17-21x until 2026-12-10; `convergence_summary.json` stores 26.
The `N = 22` was censored at `2*d*nmax + 1`; on the current grids the median
first passage is 13, SUMMARY §2. The 234 is the five-seed table below.)*

The cause is **model churn**, not noise in the parameters. The greedy term
search admits a term on a CV improvement of `cv_tol = 1e-4` kcal/mol, which is
far below the noise floor, so which terms are "best" keeps flipping as points
are added - 76, 15, 87, 39 and 77 term-set switches across five seeds. Every
switch jumps the correction discontinuously, and the window cannot go quiet.

Measured on butanol, five seeds, `grid-random`, batch 2 (full-grid-fit floor
0.3938 kcal/mol) *(five seeds, one molecule, single-start grid; no committed
record)*:

| configuration | fires | median N to certify | term switches | RMSE at certification |
|---|---|---|---|---|
| criterion exactly as specified | 5/5 | 234 | 15-87 | 0.4004-0.4186 |
| + window reset on term switch | 5/5 | **234 (identical)** | identical | identical |
| + reset, `cv_tol = 0.01` | 5/5 | 126 | 15-39 | 0.4087-0.4498 |
| + reset, `cv_tol = 0.05` | 5/5 | **94** | **2-14** | 0.4264-0.4498 |
| `corr_statistic="median"` (looser) | 5/5 | 132 | 11-56 | 0.4054-0.4195 |

Two conclusions:

1. **Resetting the window on a term-set switch is a correctness fix with no
   performance effect.** It is stricter than or equal to the original rule, so
   it can only delay convergence. It is implemented and on by default because
   the semantics are right (`window` refits *at a fixed model*), but it is
   honestly labelled: it changed nothing measurable.
2. **The lever is `FitSettings.cv_tol`.** Raising it from `1e-4` to `0.05`
   kcal/mol cuts term switches by an order of magnitude and the certification
   point from 234 to 94 points, at a cost of ~0.03 kcal/mol in RMSE. A
   model-selection tolerance of `1e-4` kcal/mol is in any case indefensible on
   physical grounds - it is far below the accuracy of the reference method -
   and a looser one also yields fewer parameters, which helps transferability.

**PHASE 3 SETTLED THIS** *(measured on the single-start grids of
2026-11-23, before the multi-start rebuild and the branch fixes; not
re-measured — `reports/data/SUPERSEDED.md`; its `cv_tol` recommendation was
overturned by item 8, below)*. Across both ground truths, `cv_tol = 0.05` costs
**0.10-0.22 kcal/mol in the shipped `shared` design mode** - three to eight
times the ~0.03 estimated here from `nominal` mode on butanol alone - and it
erases the `nominal`/`shared` distinction entirely on butanol. The
recommendation is **`cv_tol = 0.01`**: `1e-4` is indefensible as a physical
threshold, 0.05 is too expensive. Also: **the stopping rule never fires at all
at `d = 3`** (0/8 runs, every tolerance, up to 360 points), so in practice a
run should use a point budget calibrated from the convergence study rather than
this criterion. Until then the shipped defaults are the
specified ones, and both numbers - "points to reach a good fit" and "points to
certify convergence" - are reported separately rather than conflated.

> **PRE-AUDIT ITEM 1 (Part 1): the specified rule is replaced by a HELD-OUT
> stop, and the old rule's `d = 2` behaviour was worse than reported.**
>
> *The specified rule, re-measured on the rebuilt grids* (the multi-start
> grids of 2026-11-24). Still **0/8 at `d = 3`** out to 480 points at the
> shipped `cv_tol` - the rebuild does not rescue it. At `d = 2`, 20 seeds and
> a 400-point cap: it fires **14/20**, not 10/10, at median N = 234 with a
> range of 114-396. It works well only at `d = 1` (17/20, median N = 31 of
> 36, +0.001 from the floor).
>
> *On the current grids (2026-12-10)* the specified rule fires 20/20 at
> `d = 2` (median N 140), 2/8 at `d = 3` (N 454) and 20/20 at `d = 1`
> (median N 23.5 of 36, +0.002 from the floor).
>
> *The replacement* (`driver.HeldOutSettings` / `HeldOutSplit` /
> `HeldOutMonitor`): reserve 1/6 of the sampled points by a seeded systematic
> rule on `point_id`, **never fit them**, and stop when the best held-out
> RMSE has not improved by more than `tol_kcal = 0.01` over the last
> `window = 8` refits. Shipped reserve 30, frozen so the plateau test is
> paired. The reserve's fairness is inherited from `grid-random` (every
> `period`-th element of a uniform random permutation of the grid nodes is a
> uniform random subset of them) and checked both spatially and functionally;
> `sobol` is the documented exception. Non-leakage is asserted on every
> refit, and in the tests by poisoning every held-out energy and showing the
> fitted parameters are bit-identical.
>
> *It fires at every `d` it can*:
>
> - **40/40 at `d = 3`**: stop N 209.5/223 `nominal`/`shared`; like-for-like
>   gaps +0.064/+0.153;
> - **100/100 at `d = 2`**: 196/198; +0.011/+0.034;
> - on the current grids, at five CV seeds.
>
> A `shared` stop is measured against the shipped configuration fitted on
> every node at the same `random_state`; a `nominal` stop against the
> `nominal` basis minimum. (Re-measured 2026-12-10,
> `reports/changes/final_remeasurement.md` §4.) At `d = 1` it cannot fire
> with the shipped reserve on a 36-node grid (0/100); 19/20 with the reserve
> shrunk was measured on the grids of 2026-11-24. Stop-N moves under 3%
> between `cv_tol = 1e-4` and 0.01, where this rule's certification point
> moved 46% - because it watches prediction rather than model churn *(both
> measured on the grids of 2026-11-24, not re-measured)*.
>
> *Until 2026-12-10 this read: 8/8 at `d = 3` (216/223, gaps +0.120/+0.274
> to the consistent floors) and 20/20 at `d = 2` (197/202, +0.014/+0.071),
> on the multi-start grids of 2026-11-24.*
>
> *What it does not do.* The stop-N is largely set by
> `max_heldout/fraction + window*batch`. At `d = 2`, 73% (`nominal`) and 40%
> (`shared`) of stops are at the first eligible `N`; at `d = 3`, 38% and
> 25% are. So the rule adapts at `d = 3` and mostly does not at `d = 2`.
> *(This used to say "at `d = 2` six of eight runs stop at the first N", which
> did not match its own record (10/20 and 5/20), and that the `d = 3`
> `nominal` gap of +0.120 sat at the ~0.1248 `d = 3` reference noise floor.
> The current grid's reference residual is bounded only by the 0.05 detector
> limit, so that comparison is not redone.)*
>
> *The budget fallback* is `ActiveLoopSettings.point_budget_factor`, in units
> of `fitter.n_free_params` (not `k*d*nmax`), refused below the `1.25x`
> column count at which item 3 found the full basis becomes CV-selectable.
> `RECOMMENDED_POINT_BUDGET_FACTOR = 4.0`, shipped as an explicit compromise:
> the measured factor runs 0.8-9.3 across `d` and design mode *(measured on
> the grids of 2026-11-24; `n_free_params` was not recomputed on the current
> grids)*, because points
> needed scale with the torus volume while `n_free_params` is set by the
> torsion inventory and is not monotone in `d`.
> `reports/changes/part1_stopping_and_shared.md`.

**PRE-AUDIT ITEM 8 OVERTURNED THAT RECOMMENDATION. `cv_tol` STAYS AT `1e-4`.**
Re-measured on the current grids (2026-12-10), on five molecules including
two never used in development: `cv_tol = 0.01` lands further from the
achievable fit on every molecule. Measured as the shipped fit on the full
grid over five CV seeds, it costs **+0.017** (ethylene glycol) and **+0.218**
(acetanilide, 0.000-0.352 depending on the CV seed), and +0.002 to +0.062 on
the development molecules. On held-out nodes at the largest sampled `N` the
comparison is mixed: `1e-4` is better in 17 of 28 cells, equal in 3 and worse in 8, at one CV seed. The
physical objection above conflates two quantities, because `cv_tol` is a
threshold on **cross-validated improvement**, not a claim about physical
accuracy. The full-grid cost of `cv_tol = 0.05` is +0.092 (butanol) and
+0.103 (ccssco). (`reports/data/remeasure_cvtol_floors.json`,
`remeasure_item8_defaults.json`; `reports/changes/final_remeasurement.md`
§5.)

*Until 2026-12-10 this paragraph read, from the multi-start grids of
2026-11-24: nearly free in the sparse regime (-0.013 to +0.037 kcal/mol),
worse on held-out nodes in 26 of 28 cells, +0.054 (glycol) and +0.356
(acetanilide) on the full-grid floor, 35-73% of the selected terms discarded,
and the 0.05 cost confirmed as +0.177 butanol / +0.182 ccssco. It concluded
that the terms `1e-4` admits "generalise"; at 17 of 28 the held-out evidence
for that is mixed, and the case for `1e-4` now rests on the full-grid fit.*

What a looser tolerance *does* buy is a reproducible model, and the reason is
a separate defect: `fitting._fold_indices` assigns CV folds by **row
position**, so the greedy search depends on the row order of the training
matrix and not only on the set of points (the same 576 butanol points
reordered give full-grid fits spanning 0.0443 kcal/mol over 50 orders and
models of 39 to 53 columns) *(the row-order lottery was removed by the keyed
folds, 2026-12-10; `reports/changes/row_order_invariance.md`)*. Keying the
folds on point identity would remove
that without the accuracy cost of a looser tolerance. Not done; see
`reports/changes/item8_defaults.md`.

> **Done 2026-12-10** (`reports/changes/row_order_invariance.md`): keying the
> folds on point identity removes that, and a permutation of the rows now
> gives the same terms, λ and parameters to the bit. What remains is ordinary
> CV variance over `random_state` (the `--fit-seed` flag), which is recorded:
> it moves the shipped acetanilide fit by 0.21 kcal/mol.

> **This no longer reaches the published floors** (2026-12-06). It used to —
> butane's published 0.0092 floor was 0.0146 +- 0.0058 over row orders — but
> the floor is now the basis minimum (§3.2a), which has no term search for the
> fold split to perturb and is invariant to within 1e-12. The defect is now
> confined to the **shipped** fitter, which is where it was always a real
> problem; and "it would move every published floor in `reports/`", which was
> the stated reason for not fixing the fold keying, is no longer true.

**Checkpointing.** Every computed point - geometry, both energies, achieved
angles, all instance angles, and failures with reasons - is appended to a
results table (`store.py`). A run resumes from it, and a *refit with different
settings costs nothing*: no reference calculation is repeated.

Failed points are **logged and excluded**, never fitted as NaN or as garbage
(`SamplePoint.ok=False` plus a reason; the driver counts and reports them).

---

## 6. Reference and MM sides

**Reference** (`reference.py`): generalizes v1's `_apply_dihedral_constraint`
from one dihedral to `d` via a single `FixInternals(dihedrals_deg=[...])` with
all `d` entries, then BFGS. Backends unchanged from v1: TorchANI ANI-2x
(default), AIMNet2, MACE, GFN2-xTB. Defaults: `fmax = 0.01` eV/A,
`steps = 500`. Non-convergence is a logged failure, not a silently used point.

**MM** (`mm.py`): generalizes v1's `minimize_scan`. For **each** fitted
dihedral, every torsion sharing its central bond is zeroed (`k = 0`), matching
what the frcmod modification will do. `CustomTorsionForce` restraints
`k*(1-cos(theta - theta0))` on all `d` torsions, `k = 1000` kJ/mol,
`tolerance = 0.001` kJ/mol/nm.

Two fixes relative to v1, both of which affect the fitted numbers:

1. **The restraint energy is removed from `E_MM`.** v1 reports the total
   potential energy, which includes the restraint penalty. With `d` restraints
   and more strain in n-D this contaminates `E_MM`. The restraint force gets
   its own force group and is subtracted; the penalty is kept as a diagnostic
   (a large penalty means the point was not reached and is flagged).
2. **`constraints=HBonds` is dropped** (`constraints=None`), so the MM energy
   is evaluated on the same unconstrained-X-H surface as the reference.

Achieved angles are measured and stored on both sides.

**A silent-failure class found in Phase 1, which production code must guard.**
A diverging SHAKE iteration inside `FixInternals` **does not raise**: ASE emits
a `RuntimeWarning: overflow`, continues with NaN coordinates, and because
`nan > tol` is `False` the optimizer reports success. The point then arrives
with `ok=True` and a NaN energy. This was hit for real on the ring system.
`reference.py` and `mm.py` must both assert finite coordinates and finite
energies after every optimization and fail the point loudly otherwise.

**v1's position constraints measurably hurt acyclic systems** (`delta` p95 1.69
vs 1.50, and 3.70 vs 2.78) and are therefore **off by default**.

*An earlier draft said "enabled only for ring torsions", which contradicted
§11.3 item 2 - that asks for v1's split to be **rethought** precisely because
its strict `(0.05, 200)` on non-ring atoms pins an acyclic driven torsion's
terminals so the ring cannot relax against it. Enabling v1's split for rings
would re-enable the thing §11.3 wants fixed.* Resolved with a third mode,
**`"ring_relaxed"`**: weak constraints on ring atoms that are *not* part of a
driven torsion, nothing else pinned. `"auto"` selects it for rings, `"off"` for
acyclic systems, and `"v1"` remains available for comparison. **This is an
interpretation, not a measurement - Phase 3 compares the three modes.**

**The MM side has its own hysteresis, and it is larger than the reference
side's.** At `d=3`, warm start shows `E_ref` hysteresis 0.001 but `E_MM`
hysteresis **2.70 at p95**, giving 1.06 kcal/mol in `delta`. Reference-degenerate
geometries relax to different minima on the *zeroed-torsion* MM surface, which
is a surface with less structure to hold them. Independent relaxation (the
§11.1 default) does not address this, so it is flagged for Phase 3.

### 6.1 The type-level zeroing invariant (cross-module, currently unchecked)

Zeroing is unavoidably at the level of atom **types**, not atom indices. Zeroing
a fitted central bond removes GAFF torsion energy from *every* instance of
*every* quartet on that type pair - for 1-butanol at `d = 2` that is **27 of the
molecule's 30 torsion terms** (both driven central bonds are `c3-c3`, so only
the three about `c3-oh` survive; 25 is that figure minus the two driven
instances, and the earlier wording here conflated the two). The fit is only
correct if `mm.py` zeroes **exactly the same set** that `topology.py` zeroes in
the frcmod.

**Stated per *term*, not per quartet key - Phase 2 showed the key-set version is
too weak.** Comparing *quartet keys* is insufficient: on 1-butanol, v1's
index-level zeroing matches the same seven keys as `topology.zero_targets()` and
still leaves **nine torsion terms** (those about the `C0-C1` bond) carrying GAFF
energy that the frcmod removes. `mm.ZeroingReport` therefore exposes
`n_zeroed_terms` and `n_terms_on_zero_targets` alongside the key sets, and
`mm.py` asserts term-level equality at runtime. **Phase 3 must assert the term
counts, not only the key sets.** If the two sets differ,
`E_MM` is missing energy the force field still contains (or vice versa) and the
fitted series silently absorbs the difference.

`topology.FrcmodUpdate.zeroed_quartets` and
`topology.TorsionInventory.zero_targets()` exist precisely so the two sides can
be asserted equal. **Nothing checks this yet.** It is the single most important
invariant between the MM side and the export side, and it is assigned to
Phase 3 item 5 as a hard assertion, plus a runtime check in the driver.

A related v1 bug makes the risk concrete: v1's `_contains_central_pattern`
matches the **outer** bond as well as the central one (its loop tests both
`types[1]-types[2]` and `types[2]-types[3]`), so in v1, fitting the `C-C-O-H`
torsion of 1-butanol also zeroes `c3-c3-c3-oh`, whose central bond is `c3-c3`.
That is torsion energy removed from the force field that `minimize_scan` never
removed from `E_MM`. ParametrizANI2 matches the central bond only.

### 3.10 AMBER export pitfalls established in Phase 1

* **`PN` signs: `tleap` and ParmEd disagree.** A three-term series written with
  all-**positive** `PN` is read as **three** terms by `tleap` but as **one** by
  ParmEd. Since the GROMACS and OpenMM exports both go *through* ParmEd, a wrong
  sign silently truncates those outputs while the prmtop itself looks correct.
  All but the last term of a type must carry a negative `PN`; a test pins this
  and will notice if ParmEd ever changes behaviour.
* **A frcmod wildcard does not override a specific `gaff2.dat` entry**, and a
  wildcard zero can be *appended* as an extra term rather than replacing one.
  Zeroing therefore requires an explicit specific zero line per molecular
  quartet (v1's approach, kept). Without a torsion inventory that set is
  unknowable, so `update_frcmod` warns loudly when called without one.
* **`tleap` can exit 0 after a `Fatal Error`.** The log banner, `Errors = N`,
  and the expected output files are all checked.
* `PK = 0` records *do* survive into the prmtop, and must - AMBER builds its
  1-4 pair list from the dihedral list.
* Two further latent v1 bugs: `_zero_out_line` corrupts a correctly padded
  11-character type field (it splits on whitespace, and the field contains
  spaces - it only works because `update_frcmod` first does a whole-file
  `' -' -> '-'` replace, so the two behaviours are coupled and either alone is
  broken); and IMPROPER records can suppress a needed zero line, because v1
  builds its "already present" set from every output line while AMBER writes
  impropers with the central atom third, colliding with proper-torsion spelling.

Measured round-trip accuracy (1-butanol, `d = 2`, two quartets injected
together): `ParameterSet -> frcmod -> ParameterSet` exact (0 in both `PK` and
`PHASE`); `frcmod -> tleap -> prmtop` exact in `PK` and `7.7e-05` deg in
`PHASE` (AMBER's radian conversion); OpenMM's torsion force vs the analytic
`sum PK(1+cos(n phi - phase))` agrees to **1.02e-06 kcal/mol on relative
energies** against a 1e-4 target; and ParmEd+our `measure_dihedral` vs OpenMM
agrees to `4.4e-16` over all 30 instances, which also validates the dihedral
sign convention. The unexportable constant for that example is
`sum PK/IDIVF = 3.5573` kcal/mol - §3.3 made visible as a measurement.

---

## 7. `d = 1` must stay a special case

Hard requirement: on v1's `examples/qm.dat` + `mm.dat`, `ani.dat`, and the v1
full workflow, ParametrizANI2 must reproduce v1's fitted parameters and RMSE
to **1e-6**. A `basis="v1"` compatibility mode reproduces v1's term list, its
six run sequences, its `cos(n*phi - offset)` convention, its min-shifting and
its "largest term set wins" selection.

**RESULT (Phase 1): PASSED at 5e-11**, against a 1e-6 requirement. All six run
RMSEs and all six run-6 coefficients match to `<= 4.9e-11`; best RMSE agrees to
`4.8e-13`. Asserted against both the frozen JSON baseline **and the live
installed v1** (`run_optimization` called directly), on `qm.dat`+`mm.dat`, on
`ani.dat` and on `ANI-2x_rotprof_8_9_10_15.dat`. The v1-mode frcmod block is
byte-identical to v1's. The phase-convention conjecture in §3.1 is confirmed:
on v1's six run sequences the two conventions produce *literally identical
columns* (asserted column by column), because `mult=2/offset=120` is never
activated; in general they span the same space (fitted-curve difference 2e-15,
coefficient-split difference 1.6).

Captured v1 baseline (`examples/qm.dat` + `mm.dat`, `max_terms=6`), the
regression target:

```
run RMSE: 15.1485146183  0.9832011437  0.9503921376  0.9436546957  0.9410542761  0.9410509143
run 6 coeffs: 13.3994021651  -0.0998976926  -0.0042753956  -13.9554717043  0.3725592957  -0.1088336021
best RMSE: 0.941050914286
```

Frozen baselines live in **`benchmarks/v1_baseline/`** (see its README),
covering both the `qm.dat`/`mm.dat` fit and the full vinyl-acetate workflow.

**Which v1?** The `parametrizani` 1.0.0 installed in the env is a local dev
copy (`~/Downloads/parametrizani_package_v3/`) that has **diverged** from the
GitHub repo: the dev copy has an adiabatic warm-start scan
(`minimize_scan(sequential=True)`, plus a warm-start inlet in
`calculate_energy(atoms=...)`), while the GitHub copy has the ring-aware
conformer path. **`dihedral_optimizer.py` is byte-identical in both**, so the
`d = 1` fit regression is unambiguous; the full-workflow *energies* are not,
and baselines were taken against the GitHub copy as the published v1. The dev
copy's warm-start docstring is also independent evidence that the
local-minimum/hysteresis failure mode is real and already bit v1 in 1D - see
§4(b) and §11.2.

Captured full-workflow baseline (vinyl acetate, 30 deg, `max_terms=4`): fit
RMSE **0.4474** kcal/mol but end-to-end verification RMSE **0.7450** kcal/mol.
That 0.30 kcal/mol gap *in v1* is the context for ParametrizANI2's <= 0.05
kcal/mol end-to-end target, and Phase 3 item 3 must separate its causes
(relaxation differences, sibling-quartet zeroing, restraint contamination, the
dropped constant) rather than average them.

Two v1 behaviours this exposes, to be reported rather than reproduced in the
default path:

* The `mult=0` coefficient (13.399) is **dropped** from the frcmod because
  `_format_frcmod_params` skips `periodicity <= 0`. A ~26.8 kcal/mol constant
  therefore never reaches the force field. Physically harmless (it shifts all
  conformers equally) but it means **v1's frcmod does not reproduce v1's
  `E_fit` except up to a constant** - the same caveat as §3.3.
* v1 writes **negative `PK`** (-13.9555, -0.0999). Legal in AMBER, but
  `PK >= 0` with the phase folded in is cleaner and is what ParametrizANI2 does
  by default.

---

## 8. Test molecule set

| system | SMILES | `d` | torsions | role |
|---|---|---|---|---|
| butane | `CCCC` | 1 | C-C-C-C | thesis 1D; ground truth at 10 deg (36 pts) |
| N-methylformamide | `O=CNC` | 1 | O=C-N-C | thesis 1D, amide |
| H-S-S-H | `SS` | 1 | H-S-S-H | thesis 1D, disulfide |
| **1-butanol** | `CCCCO` | 2 | C-C-C-C, C-C-C-O | thesis 2D headline; ground truth 15 deg (576 pts) |
| **CH3CH2SSCH2OH** | `CCSSCO` | 2, 3 | C-C-S-S, C-S-S-C, S-S-C-O | thesis 2D and 3D; ground truth 20 deg (5,832 pts) |
| toluene-like / ring case | e.g. `C1CCCCC1C` | 2 | one torsion inside a ring | ring code path for `d > 1` |

Timing measured on this machine: one constrained ANI-2x optimization of
1-butanol (15 atoms) takes **0.68 s** on CPU, so the ground-truth grids are
minutes of wall time across 11 cores, not hours. 20 deg is therefore used for
the 3D grid rather than the fallback 30 deg.

---

## 9. Validation plan (Phase 3, by an agent that wrote no code)

1. **v1 regression (`d = 1`)** - 1e-6 or a documented explanation.
2. **Hopkins-style convergence study** - 1-butanol (2D) and CH3CH2SSCH2OH (3D),
   20 independent runs per mode (`grid-random`, `sobol`), built up from the
   minimum point count. Mean +- SD RMSE vs `N`, where RMSE is the fitted MM
   surface against the ANI-2x **full ground-truth grid**. Mark the full-grid
   fit and the default GAFF2 RMSE. Report the `N` at which each run beats
   GAFF2 and the `N` within 0.1 kcal/mol of the full-grid fit; compare with
   `4*d*nmax` and `6*d*nmax`.
3. **End-to-end check** - write the frcmod, rebuild the prmtop with `tleap`,
   re-run restrained MM minimizations at **held-out** points with the new
   parameters, confirm the energies reproduce `E_fit` to <= 0.05 kcal/mol
   (relative energies, per §3.3), with relaxation differences reported
   separately rather than hidden.
4. **Joint vs separate** - the joint 2D/3D fit against fitting each dihedral
   separately from 1D scans (the v1 approach), both scored on the full
   ground-truth surface. This is the scientific claim of the project and is
   reported honestly **even if the gain is small or absent**.
5. **Silent-failure audit** - every non-converged point logged and excluded;
   no NaN or garbage anywhere in a fit. **Plus the §6.1 zeroing invariant as a
   hard assertion**: the set of quartets `mm.py` zeroes when computing `E_MM`
   must equal `FrcmodUpdate.zeroed_quartets`, compared as sets and failing the
   suite if they differ.

---

## 10. Environment

Reusing the existing `parametrizani_package` conda env rather than building a
new one: it already has Python 3.12.13, AmberTools 24.8 (`antechamber`,
`parmchk2`, `tleap`, `sqm`), OpenMM 8.5.1, openmmforcefields 0.16.0, RDKit
2025.09.5, ParmEd 4.3.1, ASE 3.28.0, CPU PyTorch 2.8.0, TorchANI 2.8.0,
mace-torch 0.3.16, xtb 6.7.1, NumPy 2.4.6, SciPy 1.17.1, matplotlib, pandas,
and **ParametrizANI v1 1.0.0 itself** (needed for the regression). `pytest`
and `pypdf` were added. Python 3.12 >= the 3.10 floor; say the word if you want
a fresh 3.11 env instead.

```
PANI2_PY=/Users/pabloarantes/miniforge3/envs/parametrizani_package/bin/python
```

Optional and not yet installed: `geometric`, `torsiondrive` (Agent A, benchmark
(d) only - skipped cleanly if absent).

---

## 11. Open questions and deliberate limitations

1. **`angle_source` = `mm` vs `ref`.** The reference and MM sides relax
   independently from the same starting geometry, so their achieved angles and
   their *other* internal coordinates differ. Strictly, `E_ref` and `E_MM`
   should be compared at one geometry.
   **DECIDED (Pablo, 2026-11-23): relax both sides independently - v1's
   behaviour - is the default.** It keeps continuity with v1 and gives `E_MM`
   at a true MM minimum. `angle_source="mm"` therefore stands as the default:
   the series corrects `E_MM`, so it is evaluated where `E_MM` was evaluated.
   The alternative, (ii) a single-point `E_MM` at the reference-relaxed
   geometry, removes the two-geometry inconsistency but leaves `E_MM` off an MM
   minimum so the fit absorbs MM strain; it is implemented as
   `mm_mode="single_point_at_reference"` but is **not** the default. Phase 3
   quantifies the inconsistency the default introduces (angle spread between
   the two relaxed geometries, and its energy consequence) and reports it
   rather than hiding it.
2. **Hysteresis.** If the geometry at a target point depends on how it was
   reached, the surface is multi-valued and the fit is corrupted. Agent A
   quantifies it; the warm-start strategy is the most exposed and multi-start
   is the mitigation.
3. **Ring torsions for `d > 1`. RESOLVED: two fitted torsions in one ring are
   REFUSED.** Confirmed on four independent lines of evidence. Unrestrained
   (600 MMFF conformers) the pair occupies **16 of 144 bins = 11% of the 2D
   torus**, in isolated clusters, and the six ring torsions need only 4 of 12
   cos/sin directions for 95% of the variance. Ring size does not rescue it:
   cyclohexane 5.6%, cycloheptane 11.8%, **Z-cyclooctene (v1's own ring test
   case) 12.5%**, cyclooctane 16.7%, cyclododecane 53.5% (41.7% within 10
   kcal/mol). Driving one ring torsion gives max `|corr|` 0.83 with another and
   a worst miss of 75 deg - and past 90 deg the `1-cos` restraint is
   *stationary*, so the point is simply lost. Under forcing, 12.5% (v1 path) to
   31% (warm start) of the grid is reachable, spanning **54-70 kcal/mol**. v1's
   cyclooctene test shows its ring path *runs*; it does not show the 2D surface
   exists. So: refuse when `>= 2` fitted torsions share an SSSR ring.
   **One** endocyclic torsion per ring is supported, and requires warm start, a
   reachability pre-scan, and `energy_cap` (the reachable set spans 88 kcal/mol
   on cyclohexylmethanol, so a cap is mandatory, not optional). Mixed
   exocyclic+endocyclic works but barely: on a 30 deg 144-node grid v1's ring
   path reaches 33% versus **81%** for warm start. What v1's ring path needs for
   `d > 1`: per-torsion ring detection rather than one per-molecule flag; a
   rethought position-constraint split (v1's strict `(0.05, 200)` on non-ring
   atoms pins an acyclic driven torsion's terminals so the ring cannot relax
   against it); a **verification step**, since v1 writes the output file whether
   or not the ring dihedral reached the target; and a reachability pre-scan with
   explicit refusal.
4. **`nmax` and transferability.** The default `gaff` basis with free phase
   gives 10 parameters per quartet. That fits well and transfers poorly across
   stereoisomers; `phase_mode="symmetric"` (5 per quartet) is the transferable
   option. No automatic choice is made.
5. **CMAP.** An optional off-by-default 2D grid correction would capture the
   coupling the additive form cannot. Clearly separated, stretch goal, and it
   leaves the AMBER additive form behind - so it is not part of the claim.
6. **A probable ~27x unit bug in v1's AIMNet2 path** (reported, not executable
   here - no `.jpt` model file on this machine, so this rests on code reading).
   v1 converts all four backends to kcal/mol, and three of the four take their
   energy from `atoms.get_potential_energy()`, whose ASE contract is **eV**:
   `_calc_mace` and `_calc_xtb` correctly multiply by `23.0609`.
   `_calc_torchani` is also correct, but for a different reason - it bypasses
   the ASE wrapper and evaluates the **raw TorchANI model**, which returns
   Hartree, so `HARTREE_TO_KCAL` is right there.
   `_calc_aimnet2` takes the ASE route (eV) **and** applies
   `HARTREE_TO_KCAL`, which would overestimate by
   `627.5094740631 / 23.0609 = 27.2x`. It even reuses the variable name
   `energy_hartree` from the TorchANI branch, which is the signature of a
   copy-paste that did not notice the energy *source* had changed from the raw
   model to the ASE calculator. v1's own `AIMNet2Calculator` stores the model
   output unconverted, faithfully following the upstream AIMNet2 ASE
   calculator - which is correct **because those models emit eV**. Since every
   profile is reported as a *relative* energy and a constant factor does not
   cancel under subtraction, this would scale AIMNet2 barriers by 27x.
   ParametrizANI2 makes `energy_unit` explicit, defaulting to `"eV"`, with
   `"hartree"` available to reproduce v1. **Worth checking against a real
   model file before anyone trusts a v1 AIMNet2 number.**

7. **Charges.** AM1-BCC via antechamber, as v1. Charges are *not* refitted, so
   any charge error is absorbed into the torsion terms. Known limitation,
   shared with v1.
