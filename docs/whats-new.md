# What is new versus ParametrizANI v1

v1 (Arantes *et al.*, *J. Chem. Inf. Model.* 2025,
doi:[10.1021/acs.jcim.5c01957](https://pubs.acs.org/doi/abs/10.1021/acs.jcim.5c01957))
fits **one** torsion from a **full 1-D scan**. ParametrizANI2 fits `d >= 1`
torsions **simultaneously** on the full `d`-dimensional surface, sampled
**sparsely**. v1 remains the right tool for a single torsion, and this package
reproduces its numbers exactly in `basis="v1"` mode.

---

## 0.1.0, the first public beta (2026-12-11)

**What the package does.** It fits the AMBER/GAFF2 torsion terms of `d >= 1`
dihedrals together, against a relaxed reference surface from an ML potential
(ANI-2x by default; AIMNet2, MACE and GFN2-xTB are also wired in), sampling the `d`-dimensional surface
sparsely and refitting analytically after every batch, and writes the result
as an frcmod (with AMBER, GROMACS and OpenMM topologies rebuilt from it). At
`d = 1` it reproduces ParametrizANI v1 exactly. The full list of changes is
in `CHANGELOG.md`.

**What was measured.** Seven committed relaxed ANI-2x grids, five molecules,
`d` = 1 to 3. Fitted to every node of each grid, the shipped fit beats
default GAFF2 by 1.7x (ethylene glycol) to 4.2x (butane) in RMSE at the
default seed; quote the range over `random_state` with any RMSE, because on
acetanilide the seed alone moves it by 0.21 kcal/mol. The table, with the
floors and the seed ranges, is in `reports/SUMMARY.md`, "State at 0.1.0".

**The audit, and what came of it.** An independent audit
(`audit/AUDIT_REPORT.md`) re-implemented the fitting engine from scratch and
reproduced every coefficient bit-identically on five molecules. It confirmed
the `d = 1` regression and the failure of the unregularised `shared` export,
and listed 14 things it would not yet tell a referee. In response:

* the reference grids were corrected four times, each change dated and every
  dependent number re-measured: the floor is the basis minimum; `E_MM` is
  evaluated at the geometry the grid ships; and the `E_MM`, `E_ref` and
  `E_GAFF2` columns all hold the lowest minimum found at each node. Most
  published margins over GAFF2 got **smaller**;
* every "runs N% too hot" verdict was **retracted**: it came from a 0.5 ps
  equilibration. The harness now equilibrates for 5 ps;
* the cancellation ratio is computed on the canonical series, so rewriting
  the same potential cannot move it, and what it predicts is measured: it
  separates the exports that blew up from the ones that integrated, and
  predicts nothing about thermal fidelity;
* the export writes 7 `PK` / 6 `PHASE` decimals (worst error 1.7e-06
  kcal/mol);
* the CV folds are keyed on the points, so a fit no longer depends on row
  order, and a ridge that fails raises a `RuntimeWarning`;
* `fit --full-grid` builds a reference grid for your own molecule, and every
  `fit`/`refit` reports default GAFF2 on the same points;
* the suite gained physical-constant and physical-barrier checks on the
  energy unit, and the tests that only re-read a committed record are
  labelled ([What the tests guard](testing.md)).

Where each of the 14 items stands is in `reports/SUMMARY.md`. The point
count to beat GAFF2 and the joint-versus-separate comparison were re-measured
on the current grids on 2026-12-10/11. The joint fit wins at equal points
against every separate protocol except a single-start relaxed scan on the
`d = 3` molecule, and at equal reference optimisations it loses or ties
against scans that spend one optimisation per point. The point count to
match the full-grid fit is still from grids that have since been corrected.
Several others are closed with a residual stated beside them.

**Known limitations** (all on [Limitations](limitations.md)):

* five molecules; no ring torsion, charge or stereocentre fitted; `d = 4`
  untested; MD in the gas phase only; charges are never refitted;
* the unregularised `shared` export is not integrable on two of the
  molecules; the shipped automatic ridge fixes that, at a measured cost that
  reached 2.5x and 2.9x on two molecules the auditor tried;
* results depend on `random_state`;
* the stopping rule that certifies convergence is far more expensive than
  reaching a good surface.

**The Colab notebook** installs the package from the GitHub repository, so it
works once the repository is published.

---

## The headline

| | v1 | ParametrizANI2 |
|---|---|---|
| torsions fitted together | 1 | `d >= 1` |
| reference data | a full 1-D relaxed scan | a **sparse random sample** of the `d`-dimensional surface |
| cost at `d = 3`, 10 deg | not possible | ~100 points instead of 46,656 (an estimate; see below) |
| refit | once, at the end | **after every batch**, analytically |
| checkpoint / resume | no | yes, and a refit with new settings is free |
| design matrix | the driven torsion | the **sum over every torsion instance** carrying the quartet |
| frcmod | one dihedral | **several quartets at once**, with the sibling zeroes |
| energy offset | each profile shifted by its own minimum | one **global constant column**, nothing shifted |
| model selection | the largest term set by index | **k-fold CV RMSE**, forward stepwise |
| exported `PK` | can be negative | `PK >= 0` by construction, phase folded in |

*The "~100 points" is an estimate, not a measurement: no `d = 3` grid at
10 deg was ever computed. At `d = 3` on the current 20 deg grid (5,832 nodes)
the fit first beats default GAFF2 at a median of 16.5 points (19 in the
shipped `shared` design) and stays below it from 28.5 (29.5 shipped), over
100 runs (re-measured 2026-12-10/11, `reports/SUMMARY.md` section 2; it was
21 on the single-start grid). It comes within 0.1 kcal/mol of the full-grid
fit at 360 points (`reports/data/d3_learning_curve.json`).*

## `d = 1` is a hard regression target, and it passes

On v1's own `examples/qm.dat` + `mm.dat`, on `ani.dat` and on a real ANI-2x
profile, `basis="v1"` mode reproduces v1's fitted parameters and RMSE to
**5e-11** against a 1e-6 requirement -- asserted against both a frozen JSON
baseline and the **live installed v1** (`run_optimization` called directly).
The v1-mode frcmod block is byte-identical to v1's.

`basis="v1"` restores v1's term list, its six run sequences, its
`cos(n*phi - offset)` convention, its minimum-shifting and its "largest term
set wins" selection in one argument.

## Changes that alter the fitted numbers

These are not refactors. If you compare a v1 result with a ParametrizANI2
result on the same molecule, these are why they differ.

### 1. One global constant instead of collinear ones

v1 and `rotprof.py` build columns of the form `(1 + cos(n*phi - delta))`. Every
such column contains a constant, so **the constants of all active terms are
mutually collinear**; a `mult=0` term on more than one dihedral is exactly
singular (rank deficit `d - 1`, `cond ~ 1e17`). `rotprof.py` papers over this
by keeping `mult=0` on dihedral 1 only -- asymmetric and arbitrary.

ParametrizANI2 uses **one global constant column** plus **pure cos/sin
columns**, two per periodicity per parameter set:

```
E_corr(phi) = c0 + sum_q sum_n [ a_{q,n} cos(n*phi_q) + b_{q,n} sin(n*phi_q) ]
```

exported as `A = hypot(a, b) >= 0`, `delta = atan2(b, a)`. Conditioning
improves even in the well-behaved cases: on a sparse sample `cond` falls from
17 to 4 at `d = 1` and from 41 to 5 at `d = 3`.

This also removes a latent duplicate-column hazard: `cos(3*phi - 360)` *is*
`cos(3*phi)`, so an offset-120 column at `n = 3` or `n = 6` is identical to its
offset-0 partner. With a cos/sin pair per periodicity it cannot arise at all --
the 0/120 pair was only ever a clumsy spelling of a free phase.

### 2. No minimum-shifting

v1 shifts each profile by its own minimum. In an incremental loop **the minimum
moves as points are added**, so the shift is not a constant and the "same" fit
changes meaning between iterations. With a global constant column, absolute
`E_ref` and `E_MM` go in and `c0` absorbs the offset. Nothing is shifted.

The consequence is stated everywhere in this documentation: `E_fit` includes
`c0` while the exported AMBER energy's constant part is `sum PK`, so
`E_fit - E_amber` is a constant **by construction** and all comparisons are on
relative energies.

### 3. Row weights are applied correctly

v1 multiplies design-matrix rows by `w`, so it minimizes `sum w^2 r^2` rather
than `sum w r^2`. Weighted least squares multiplies rows by `sqrt(w)`.
Harmless at uniform weights, wrong otherwise. (`rotprof.py` gets this right --
the bug is v1's alone, and v1's behaviour is reproduced exactly by passing
`w**2` to the corrected solver.)

### 4. The restraint energy is removed from `E_MM`

v1 reports the total MM potential energy, which **includes the restraint
penalty**. With `d` restraints and more strain in `n` dimensions that
contaminates `E_MM`. The restraint force now gets its own force group and is
subtracted; the penalty is kept as a diagnostic, and a large penalty flags a
point whose target was not reached.

### 5. `constraints=HBonds` is dropped

The MM energy is now evaluated on the same unconstrained X-H surface as the
reference.

### 6. Only the central bond is matched when zeroing

v1's `_contains_central_pattern` matches the **outer** bond as well as the
central one -- its loop tests both `types[1]-types[2]` and `types[2]-types[3]`.
So in v1, fitting the `C-C-O-H` torsion of 1-butanol also zeroes
`c3-c3-c3-oh`, whose central bond is `c3-c3`. That is torsion energy removed
from the force field that `minimize_scan` never removed from `E_MM`, and the
fitted series silently absorbs the difference. ParametrizANI2 matches the
central bond only.

### 7. Position constraints are off by default

v1's position constraints on non-driven atoms **measurably hurt acyclic
systems** (p95 deviation 1.69 vs 1.50, and 3.70 vs 2.78). They are enabled only
for ring torsions.

## The design matrix: `shared`, not `nominal`

A fitted parameter set belongs to an atom-type **quartet**, and every torsion
in the molecule with that quartet receives it -- a methyl group contributes
three. The basis column must therefore be the **sum over every instance**:

```
column_a[m, q, n] = sum_{i in instances(q)} cos(n * phi_i(geom_m))
column_b[m, q, n] = sum_{i in instances(q)} sin(n * phi_i(geom_m))
```

v1 and `rotprof.py` use the driven torsion only (`nominal`). With three rigidly
offset instances of one quartet, `nominal` fits the *training* surface just as
well as `shared` (both ~5e-15) but its exported parameters are wrong by
**1.33 kcal/mol** once applied to all three -- an error **no training RMSE
would ever reveal**. With an instance that relaxes non-rigidly, `nominal`
cannot fit at all (0.60 against 2.4e-15).

`IDIVF = 1` is the natural companion, since the sum over instances is now
explicit.

## Model selection: CV, and forward stepwise

v1 always takes the largest term set by index, regardless of RMSE. This package
scores by **k-fold CV RMSE** (`k = 5`, shuffled, fixed seed), never training
RMSE, and searches **forward stepwise** over `(quartet, periodicity)` pairs.

The pre-ordered "ladder" of run sequences is a trap: a useful term can sit
behind a useless one and never be reached. On a clean 3-fold profile that also
has an `n = 2` component, the rung `(3,) -> (1,3)` buys nothing, the climb
stops, and `n = 2` is never tried -- **CV RMSE 0.576 (ladder) against 0.008
(forward stepwise)**, a 70x difference. At `6*d*nmax` points the better search
costs 4.5 / 19 / 78 ms for `d = 1 / 2 / 3`, so it is free.

`term_search="ladder"` restores v1's behaviour in one argument, and is what the
`basis="v1"` regression path uses.

## Numerics

* `np.linalg.lstsq` on a **column-scaled** design matrix, with `rcond` set
  **explicitly** (`1e-10`, never `None`: the NumPy default depends on the
  matrix shape and the machine epsilon, which makes rank decisions
  irreproducible).
* `rank`, `cond` and the dependent-column labels are reported, and rank
  deficiency warns loudly or raises (`on_rank_deficient`).
* A **zero-column guard** (`1e-12 x the largest norm`): without it, column
  scaling promotes an aliased column of norm ~1e-15 to unit norm and hands
  rounding noise a large coefficient.
* The hand-written Gauss-Jordan inverse of the normal equations is gone. It
  used an **absolute** pivot threshold (`SMALL_REAL = 1e-8`), so rescaling a
  column by `1e-6` made a perfectly invertible matrix report itself singular.
  Normal equations also square the condition number.

## Two v1 behaviours now reported rather than reproduced

* v1 **drops the `mult=0` coefficient** from the frcmod, because
  `_format_frcmod_params` skips `periodicity <= 0`. On the shipped example that
  is a ~26.8 kcal/mol constant that never reaches the force field. Physically
  harmless -- it shifts all conformers equally -- but it means **v1's frcmod
  does not reproduce v1's `E_fit` except up to a constant**, which is the same
  caveat this package states explicitly.
* v1 writes **negative `PK`**. Legal in AMBER, but `PK >= 0` with the phase
  folded in is cleaner and is what ParametrizANI2 does.

## Export, generalized

* **Several quartets at once.** v1's `topology_gen.py` could export exactly one
  dihedral.
* **`PN` signs are load-bearing.** A multi-term series written with all-positive
  `PN` is read as several terms by `tleap` but as **one** by ParmEd -- and the
  GROMACS and OpenMM exports both go *through* ParmEd, so a wrong sign silently
  truncates them while the prmtop itself looks correct. All but the last term of
  a type carries a negative `PN`, and a test pins this.
* **Wildcards do not override `gaff2.dat`.** A frcmod wildcard does not replace
  a specific entry, and a wildcard zero can be *appended* as an extra term
  rather than replacing one. Zeroing therefore needs an explicit specific zero
  line per molecular quartet -- v1's approach, kept -- and
  `update_frcmod` warns loudly when called without a torsion inventory, because
  without one that set is unknowable.
* **`tleap` can exit 0 after a `Fatal Error`.** The log banner, `Errors = N` and
  the expected output files are all checked.
* **`PK = 0` records survive into the prmtop, and must** -- AMBER builds its
  1-4 pair list from the dihedral list.

Measured round-trip accuracy on 1-butanol at `d = 2`, two quartets injected
together: `ParameterSet -> frcmod -> ParameterSet` is exact in both `PK` and
`PHASE`; `frcmod -> tleap -> prmtop` is exact in `PK` and 7.7e-05 deg in
`PHASE` (AMBER's radian conversion); OpenMM's torsion force against the
analytic `sum PK(1 + cos(n phi - phase))` agrees to **1.02e-06 kcal/mol on
relative energies** against a 1e-4 target.

## Conformer generation at an arbitrary n-D point

v1 rotates one dihedral along a scan. In `n` dimensions there is no scan to
walk, and the generator must **land on** the target: `FixInternals` cannot
drive, with a usable pull range of only **45 deg at `d = 2` and 30 deg at
`d = 3`**.

The default is **multi-start RDKit sequential embedding**, `n_starts = 4`,
keeping the lowest reference energy. The decisive metric is the gap to the
lowest branch found at the same target (kcal/mol; the fit tolerance is 0.05):

| policy | ref opts/pt | butanol `d=2` | CCSSCO `d=3` | ring_mixed `d=2` |
|---|---|---|---|---|
| single start | 1 | 0.280 | 0.160 | 0.331 |
| warm start, nearest | 1 | 0.369 | 0.189 | **3.161** |
| warm start, best of 4 neighbours | 4 | 0.369 | 0.107 | **3.161** |
| **multi-start, 4 starts** | **4** | **0.001** | **0.066** | **0.034** |
| warm + multi-start | 5 | 0.001 | 0.065 | 0.000 |

**Warm start's near-zero hysteresis is a trap, and it is the project's most
important negative result.** Warm start has ~0.000 kcal/mol hysteresis (against
0.78 at `d = 2` and **4.20** at `d = 3` for single-start) and is nevertheless
0.369 kcal/mol above the best branch on butanol, and 3.161 on the ring system.
Taking the best of its four nearest neighbours changes nothing: all four
predecessors sit on the *same* branch. The gap is **target-dependent**, so the
global constant cannot absorb it -- it distorts the surface *shape* while
leaving no spread in the data to warn you. Consistently wrong is worse than
noisily right.

Warm start is kept as an **extra member of the multi-start set, never a
replacement**: it is the only thing that reaches targets a fresh embed cannot
(+48 percentage points of a ring grid) and the only way to stay inside the
reference optimizer's pull range at high `d`.

## Silent failures that are now hard failures

A diverging SHAKE iteration inside `FixInternals` **does not raise**: ASE emits
a `RuntimeWarning: overflow`, continues with NaN coordinates, and because
`nan > tol` is `False` the optimizer reports success. The point then arrives
with `ok=True` and a NaN energy. This was hit for real on a ring system. Both
the reference and the MM side now assert finite coordinates **and** finite
energies after every optimization and fail the point loudly otherwise -- and
non-convergence is a hard failure, never a warning. At 45 deg on `d = 3`,
`FixInternals` can return dihedrals correct to 1e-8 with an energy **62
kcal/mol too high**, caught only because `opt.run()` returned `False`.

## New interfaces

* **`parametrizani2` command line** -- `fit`, `refit`, `ground-truth`, `plot`,
  `info`; every scientific default is an explicit, documented flag and the
  resolved settings are written next to the results. See
  [the CLI reference](api/cli.md).
* **`plots`** -- heatmaps, `d >= 3` slices, convergence curves with mean +- SD
  bands, the sampled-point overlay, and per-quartet fitted-series plots. Each
  function takes data and returns a `Figure`; nothing imports `pyplot`.
* **Benchmark ground-truth grids** -- full reference surfaces for butane
  (`d = 1`), 1-butanol (`d = 2`) and CH3CH2SSCH2OH (`d = 3`), so a fit can be
  scored against the exhaustive answer.

## What has *not* changed

* The reference backends: TorchANI, AIMNet2, MACE-OFF, GFN2-xTB.
* AM1-BCC charges via `antechamber`, and **charges are still not refitted**, so
  any charge error is absorbed into the torsion terms. A known limitation,
  shared with v1.
* The additive AMBER/GAFF torsion form. No cross terms, no CMAP.
* Independent relaxation of the reference and MM sides -- v1's behaviour, kept
  deliberately, with the resulting inconsistency reported as a diagnostic
  rather than hidden.
