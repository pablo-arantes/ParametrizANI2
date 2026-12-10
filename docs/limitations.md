# Limitations

Read this before you trust a number. None of the items below is visible in a
training RMSE, which is exactly why they are on their own page.

!!! info "The independent audit"
    An independent audit of this code is in the repository as
    `audit/AUDIT_REPORT.md`. Its closing section, *"What I would not yet tell a
    referee"*, is the list of open items it left; which of them have since
    been closed, and how, is recorded item by item in `reports/SUMMARY.md`
    (the sections marked **CLOSED** and **RETRACTION**) and in
    `reports/changes/`. This page describes the limitations of the package as
    it ships; it is not a status table for the audit, and an item missing
    here is not thereby closed.

---

## Two fitted torsions in the same ring are REFUSED

This is not a missing feature. It is a refusal, and **where each layer
enforces it matters**, because an independent audit found this sentence
claiming three enforcement points and the CLI having none (finding G-6):
`cli._check_ring_refusal` read `DihedralSpec.in_ring`, and nothing ever
derived it, so `fit --smiles "OC1CCCCC1" --dihedrals "1,2,3,4;2,3,4,5"`
exited 0 in silence. As of now:

| layer | when it refuses |
|---|---|
| CLI, from the input structure | **at `--dry-run`, before any chemistry** |
| CLI, from the prepared topology | after antechamber/parmchk2/tleap, from the bond graph |
| Python API (`conformers.check_ring_policy`) | when the generator is constructed, as `RingPolicyError` |

The first is best-effort — it needs RDKit and a structure RDKit can read, and
stays silent otherwise — so the second is the authoritative one. "Is the
**central bond** in a ring" is the criterion in both, not "all four atoms are
in a ring": one endocyclic torsion per ring is supported and is *not* refused.

Four independent lines of evidence:

* **Unrestrained** (600 MMFF conformers) the pair occupies **16 of 144 bins =
  11% of the 2-D torus**, in isolated clusters, and the six ring torsions need
  only 4 of 12 cos/sin directions for 95% of the variance.
* **Ring size does not rescue it:** cyclohexane 5.6%, cycloheptane 11.8%,
  **Z-cyclooctene (v1's own ring test case) 12.5%**, cyclooctane 16.7%,
  cyclododecane 53.5% (41.7% within 10 kcal/mol).
* **Driving one ring torsion** gives a maximum `|corr|` of 0.83 with another and
  a worst miss of 75 deg -- and past 90 deg the `1 - cos` restraint is
  *stationary*, so the point is simply lost.
* **Under forcing**, 12.5% (v1's ring path) to 31% (warm start) of the grid is
  reachable, spanning **54-70 kcal/mol**.

v1's cyclooctene test shows that its ring path *runs*; it does not show that
the 2-D surface exists.

**One endocyclic torsion per ring is supported**, and it needs warm start, a
reachability pre-scan, and `energy_cap` -- the reachable set spans 88 kcal/mol
on cyclohexylmethanol, so the cap is mandatory, not optional. Mixed
exocyclic + endocyclic works but barely: on a 30 deg, 144-node grid v1's ring
path reaches 33% of nodes against **81%** for warm start.

## `n_starts` is validated at `d = 2`, not at `d = 3`

Four multi-start RDKit embeddings leave **0.001 kcal/mol** from the lowest
branch found at the same target at `d = 2` (on the best branch at 100% of
targets), but **0.066 kcal/mol** at `d = 3`. The fit tolerance is 0.05.

`n_starts` should scale with the number of **non-driven rotamers**, not sit at a
fixed 4. Above `d = 2` the default is a reasonable guess, not a measurement.
Raise it if your molecule has hydroxyls or methyls that are not being driven.

## "Reached a good surface" and "certified convergence" are different numbers

On the 1-butanol 2-D ground truth the fit first beats default GAFF2 at a
**median `N = 13`** (IQR 12-17, range 9-24) over 100 runs (20 point
sequences x 5 CV seeds); it stays below it from a median of 17, and in the
shipped `shared` design the first crossing is at 15. Those are on the current
grid (re-measured 2026-12-10/11, `reports/changes/final_remeasurement.md`
§3). The fit lands within 0.1 kcal/mol of the full-grid fit at a median
`N = 34` -- a 17x saving on 576 nodes -- and **certifying** convergence by the
window criterion takes a median `N = 234`, only a 2.5x saving. *(The 34 is
from the convergence study and the 234 from a five-seed table, both on the
single-start grids of 2026-11-23, before the multi-start rebuild and the
branch fixes; not re-measured — `reports/data/SUPERSEDED.md`. The 234 table
has no committed record.)*

The `N = 22` this section used to quote was the old convergence study's
value, and it was **censored from below**: that study fitted nothing until
`N = 2*d*nmax = 20`, so it could not have reported a crossing earlier than the
number it reported. Re-measured from `N = 4` on the current grids, the
crossing is below `2*d*nmax` in 90 of 100 runs (first passage) and 76 of 100
(sustained). *(Until 2026-12-11 this section gave a median of 14.5 over 20
runs (IQR 13-18), below `2*d*nmax` in 18 of 20, from the single-start grid.)*

This package reports both numbers and **never averages them into one
headline**. The cause is model churn, not parameter noise, and the lever is
`FitSettings.cv_tol`; see
[the stopping rule](sampling.md#the-number-that-is-not-cheap). The looser value
that cuts certification from 234 to 94 points is **not yet the default**,
because that measurement is five seeds on one molecule *(five seeds, one
molecule, single-start grid; no committed record)*.

*Since then (pre-audit item 8) the question was measured on five molecules,
and `cv_tol` stays at `1e-4`. Re-measured on the current grids
(2026-12-10/11), `0.01` lands further from the achievable full-grid fit on
every molecule: +0.017 (glycol) and +0.218 (acetanilide, 0.000-0.352
depending on the CV seed), and +0.002 to +0.062 on the development
molecules. On held-out nodes the comparison is mixed: `1e-4` is better in 17
of 28 cells at one CV seed. (It used to say 26 of 28, on the grids of
2026-11-24.) The stopping problem was instead addressed by a held-out
stopping rule, which watches prediction rather than model churn
([Sampling and convergence](sampling.md)).*

## The sampling grid step can silently destroy identifiability

A step that aliases the basis costs rank **permanently** -- no number of extra
points recovers it. For the default `gaff` basis the floor is 24 deg, so the
15 deg default is safe; but 30, 36, 40, 45 and 60 deg, all conventional
choices, **alias**. A coarser step warns by default and `on_alias="raise"`
refuses. There is deliberately no silent option, but there *is* a warning you
can ignore.

## The MM side has its own hysteresis, and it is larger than the reference side's

At `d = 3`, warm start shows `E_ref` hysteresis of 0.001 kcal/mol but `E_MM`
hysteresis of **2.70 at p95**, giving 1.06 kcal/mol in `delta = E_ref - E_MM`.
Reference-degenerate geometries relax to different minima on the
*zeroed-torsion* MM surface, which has less structure to hold them. Independent
relaxation does not address this.

## The reference and MM sides relax independently

They start from the same geometry and relax separately, so their achieved
angles -- and their *other* internal coordinates -- differ. Strictly, `E_ref`
and `E_MM` should be compared at one geometry.

This is v1's behaviour and the deliberate default: it keeps continuity with v1
and gives `E_MM` at a true MM minimum. The alternative,
`mm_mode="single_point_at_reference"`, removes the two-geometry inconsistency
but leaves `E_MM` off an MM minimum so the fit absorbs MM strain. It is
implemented and is **not** the default.

The size of the inconsistency the default introduces is a reported diagnostic,
not a hidden one.

## Hysteresis is physical, not numerical

ANI-2x energies are bit-identical under random rigid motion in both float32 and
float64, so the numerical noise floor is ~0. The spread in the energy at a
"same" target point measures the fact that a `d`-dimensional surface is a
**projection**: the non-driven hydroxyl and methyl rotamers are hidden
variables. More precision does not help; more starts do.

## Charges are not refitted

AM1-BCC charges come from `antechamber` and are never refitted, so any charge
error is absorbed into the torsion terms. A known limitation, shared with v1.

## The free-phase basis transfers poorly

The default `gaff` basis with a free phase gives **10 parameters per quartet**.
It fits well and transfers poorly across stereoisomers.
`phase_mode="symmetric"` (5 parameters, `PHASE in {0, 180}`) is the
transferable option. **No automatic choice is made** between them.

## A fit that reproduces the energies can still have unusable gradients

**This is the most consequential item on the page, and it is the default
design mode.** Read it before running dynamics with anything this package
exports.

`shared` design mode sums the torsion instances on a central bond into one
column, and those sums are nearly collinear. Least squares is free to satisfy
them with huge, nearly cancelling amplitudes: the energies come out right, the
*derivatives* do not. Measured on the committed grids, exported frcmods
parsed directly:

| fit | `sum(abs PK)/IDIVF` | `max(abs PK)` | correction range | ratio |
|---|---|---|---|---|
| 1-butanol `shared` | 3770.14 | 946.90 | 6.62 | **570x** |
| butane `shared` | 1.54 | 1.30 | 3.15 | 0.5x |
| CH3CH2SSCH2OH `shared` | 195.28 | 44.08 | 14.38 | 13.6x |
| 1-butanol `nominal` | 4.23 | 1.45 | 6.48 | 0.7x |

!!! note "Re-measured 2026-12-10"
    Every grid's `E_ref` is now the lowest restrained ANI-2x minimum at its
    node, and the cross-validation folds of the greedy term search are keyed
    on the points rather than on their row order. Before that, 1-butanol read
    `3921.12 / 985.64 / 6.64 / 590x`, butane `26.29 / 17.51 / 3.16 / 8.3x`
    and CH3CH2SSCH2OH `199.79 / 44.67 / 14.54 / 13.7x`. butane's row is the
    keyed folds alone (its reference side did not move): the search now keeps
    a `shared` model with no cancellation in it at all.

!!! note "Re-measured 2026-12-09"
    Every grid's `E_MM` is now the lowest restrained MM minimum at its node
    (it was whichever branch one start fell into), and the exports are at 7/6
    decimals. Before that, 1-butanol read `3864.79 / 951.30 / 6.92 / 559x`,
    CH3CH2SSCH2OH `291.73 / 75.47 / 15.99 / 18.2x` and 1-butanol `nominal`
    `4.28 / 1.53 / 6.62 / 0.6x`.

!!! note "Re-measured 2026-12-08"
    The type-level `E_MM` sidecar these fits are scored against became a
    single point at `geom_mm` instead of a re-minimisation to a geometry it
    did not ship (audit A-P1). 1-butanol read `7123.86 / 1632.96 / 6.83 /
    1043x` and butane `3114.86 / 1103.66 / 3.14 / 991x` before that.
    **butane is no longer a near-degenerate case** — 8.3x is below the
    `cancellation_warn` threshold of 10, and its automatic ridge no longer
    fires — so the phenomenon is now demonstrated on 1-butanol and
    CH3CH2SSCH2OH rather than on all three.

The unregularised 1-butanol `shared` export reproduces the reference surface
to 0.2092 kcal/mol **and destroys the molecule inside 20 fs** of Langevin
dynamics — at a 300 K target and also at **1 K**, so it is neither a
thermostat nor a timestep problem. It reached 3.9e12 K at the 1 K target when
first measured; the committed stability record now reads 2.6e8 K. Plain
minimisation now converges with every bond intact (largest bond strain
1.0002); on earlier fits it stretched a bond by 35% (2026-12-09) and by 19%
(before that), so the blow-up does not depend on the bond-breaking: it is the
570x cancellation. An independent audit reproduced the blow-up with a
different integrator: 12 of 12 replicas blow past a 6000 K cap for 1-butanol,
butane and ethylene glycol (butane's export at the time; butane's current
unregularised fit has no cancellation in it, above).

### The diagnostic, and what it is worth

`FitResult.cancellation_ratio` is `sum|PK|/IDIVF` over the correction's range,
with thresholds `cancellation_warn = 10` and `cancellation_severe = 100`; past
the second the warning says *assume this force field is NOT INTEGRABLE and do
not run dynamics with it*. It fires correctly on the three development
molecules.

**The audit showed it was a heuristic, not a property of the force field;
since 2026-12-09 it is computed so that it is one.** Splitting every exported
line into two lines that sum to it exactly leaves energies and gradients
bit-identical (to 7e-11 kcal/mol), and the ratio *as the audit computed it*
went 4.83 → 14.49 → 487.8 → 4835 — clean to SEVERE, same potential. The
ratio is now taken over the **canonical** series, one phasor per torsion type
and periodicity (`fitting.canonical_torsion_series`), so rewriting the same
potential cannot move it: on the current 1-butanol ridged export it stays at
8.50 at every split, where an as-written sum would read 8.50 → 25.5 → 93.5 →
859 → 8511. No shipped or published ratio was ever affected, because every
fit writes one term per type and periodicity.

What it still is: a statement about the fit on the geometries it sampled. It
moves with the conformer start count when the fit does (on the 24 deg
acetanilide grids, ridged: 5.99 at `n_starts = 4`, 9.17 at 8; the first
measurement, on grids since corrected, went the other way, 9.42 → 4.06). It
has been measured **inside** the healthy band (8.71) on an export that
puckers a benzene ring 57 deg out of plane: it cannot see one large
*uncancelled* wrong-phase term. **What it predicts is measured**: the three
recorded exports that blew up sit at 570, 810 and 991, and the fourteen that
integrated at or below 19.8, so `cancellation_severe = 100` separates them
with a 28.8x gap. It predicts no thermal outcome and no force magnitude.
Treat a severe ratio as a stop sign and a good one as weak evidence.

### `ridge_auto`: on by default, and not free

`FitSettings.ridge_auto` is **on**. When the unregularised fit is not
integrable it walks a ladder of penalties and takes the smallest that brings
the ratio under the threshold, which selects the minimum-norm member of a
family the data cannot distinguish. What it costs depends entirely on the
penalty selected:

| molecule / grid | unregularised (ridge off) | shipped (ridge on) | penalty | cost | *the floor* | shipped / floor |
|---|---|---|---|---|---|---|
| acetanilide, 30 deg | 0.4215 | 0.4354 | 1e-5 | **1.03x** | *0.2917* | *1.49x* |
| acetanilide, 24 deg / 4 starts | 0.4523 | 0.6404 | 1e-4 | **1.42x** | *0.3902* | *1.64x* |
| acetanilide, 24 deg / 8 starts | 0.4243 | 0.6605 | 1e-4 | **1.56x** | *0.3907* | *1.69x* |
| guaiacol (audit) | 0.5087 | 1.2502 | — | **2.5x** | — | — |
| 2-fluoroethanol (audit) | 0.1296 | 0.3699 | — | **2.9x** | — | — |

**The first column used to be labelled "floor (ridge off)" and that was
wrong** (corrected 2026-12-06). It is the *unregularised fit at the production
greedy term search*, which is the right thing to put next to the ridged fit —
same model selection on both sides, so the "cost" column isolates the penalty.
The published floor is a different object: the basis minimum (`term_search =
"none"`), added as the last two columns. Read the **cost** column for what the
ridge costs and the **shipped / floor** column for how far the shipped force
field sits from the best its basis can do. The guaiacol and 2-fluoroethanol
rows are the auditor's runs on grids this repository does not carry, so no
floor is quoted for them.

On the three acetanilide grids the ridge costs up to 1.56x (it lands at 1e-5
or 1e-4). Re-measured 2026-12-10, after every grid's `E_ref` became the
lowest restrained ANI-2x minimum at its node: the rows were 0.8498 / 0.8524
/ 1.00x, 0.9035 / 1.0009 / 1.11x and 0.6696 / 0.7412 / 1.11x, with floors
0.6564, 0.8345 and 0.5905 (and the 8-start grid's cost was 2.09x before the
2026-12-09 branch-consistency fix). The shipped column is one draw of the
greedy search's folds: over `random_state` 0-4 it spans 0.3413-0.5537,
0.5610-0.6619 and 0.5175-0.6605 kcal/mol on the three grids, and the rows
show `random_state` 0, the default. The large costs on record, 2.5x and
2.9x, are the auditor's guaiacol and 2-fluoroethanol runs. **It can also fail
outright**: on guaiacol at 3 of 6 point budgets it
reports *"ridge_auto could not make this fit integrable: the cancellation
ratio is 4035338 and no penalty on `ridge_ladder` brought it under 10"* — at
INFO level, when the auditor ran it — and ships `max|PK|` of 3.2e7 kcal/mol.
Since 2026-12-10 a ridge that fails says so loudly: a `RuntimeWarning` whose
text includes *RIDGE FAILED ... Do not run dynamics with this export*, and
`FitResult.ridge_failed` (also in `run.json`) is `True`. What ships is
unchanged, so check `ridge_failed`, `ridge_used` and the warnings in
`run.json`, not just the RMSE.

### What to do before trusting an export for dynamics

1. **Read `cancellation_ratio` and `ridge_used`** from `run.json`, and the
   warnings. A severe ratio means stop.
2. **Evaluate the force at the geometry the fit was scored at.** One energy
   call per leg, no thermostat. It tells you whether the start geometry is
   strained, and so how long to equilibrate; it does **not** predict a
   blow-up. The exports first measured pulled 15-17 kcal/mol/A at a node
   where default GAFF2 pulls 0.06-0.13, but on the current exports the
   largest node force does not separate the three that blew up from the
   fourteen that integrated (0.19x), and its rank correlation with the
   0.5 ps excess is 0.02 over nine exports
   (`reports/changes/cancellation_invariance.md`). Use the cancellation ratio
   for blow-up and step 3 for bond integrity.
3. **Minimise, and check the molecule is still the molecule** — every bond
   within a few percent of its starting length, and rings still flat.
4. **If you run MD, equilibrate properly.** A stored grid-node geometry is a
   stationary point of the *reference* surface, not of the exported potential,
   so every fitted leg starts with strain. With 0.5 ps of equilibration that
   transient reads as a 30-40 K excess over GAFF2 with a paired `t` of +3.8 to
   +7.0; at 5 ps, on the same force fields and seeds, the same legs are within
   noise (+0.5 to +7.5 K, `|t| < 1`). The harness now defaults to 5 ps
   (`stability.DEFAULT_EQUILIBRATION_PS`); 0.5 ps is kept as
   `PUBLISHED_EQUILIBRATION_PS` only to reproduce older numbers.

`nominal` mode has none of this pathology (ratios 0.54-0.72 on the current
grids) because it has no
instance-sum columns — but it fits the surface less well, and its own export
has a separate multiplicity defect. There is no configuration that is best on
every axis; this page exists so the trade is visible.

### The term search selects on an unpenalised estimator

`rmse_cv` is now scored at the penalty the final fit used, so it is
comparable with `rmse_train` — before that fix the two described different
models, visibly, as a held-out score *better* than the training score
(1-butanol reported 0.2660 train against 0.2485 CV, which cannot happen for
one model). The unpenalised value is kept as `rmse_cv_unridged`.

**What is still true:** the greedy term search scores candidates with **no**
penalty, because scoring them under one would change every selected term set
and therefore every published model. So the model that ships is chosen by an
estimator that is not the model that ships. The gap is visible — compare
`rmse_cv` with `rmse_cv_unridged` in `run.json`; on 1-butanol it is 0.2832
against 0.2485 — and it is not yet closed.

## The fitted constant is not exportable

`E_fit - E_amber` is a constant **by construction**, so an absolute energy from
this package is meaningless outside it. Every comparison must be on relative
energies. This is stated in the frcmod title line, warned about by
`fitting.to_frcmod`, recorded in `run.json` as
`fitted_constant_not_exportable`, and enforced in every figure.

The same caveat applies to **v1**, where it is undocumented: v1 drops the
`mult=0` coefficient from its frcmod because `_format_frcmod_params` skips
`periodicity <= 0`, so on the shipped example a ~26.8 kcal/mol constant never
reaches the force field.

## No CMAP, and no cross terms

The additive AMBER/GAFF form cannot represent torsion-torsion coupling beyond
what `E_MM_zeroed` and geometry relaxation already carry. An optional 2-D grid
correction would capture it, but it leaves the AMBER additive form behind and
so is **not part of the claim** this package tests.

## The end-to-end gap is the thing to watch

In **v1**, on vinyl acetate at 30 deg, the fit RMSE is 0.4474 kcal/mol but the
end-to-end verification RMSE -- rebuild the topology, re-run the restrained MM
minimizations with the new parameters, compare -- is **0.7450 kcal/mol**. That
0.30 kcal/mol gap, *in v1*, is the context for this package's <= 0.05 kcal/mol
end-to-end target. Separating its causes (relaxation differences,
sibling-quartet zeroing, restraint contamination, the dropped constant) rather
than averaging them is outstanding work.

## `d = 1` versus v1

`basis="v1"` mode reproduces v1's fitted parameters and RMSE to **5e-11**
against a 1e-6 requirement. But note **which** v1: the `parametrizani` 1.0.0
installed in the development environment is a local copy that has diverged from
the GitHub repository. `dihedral_optimizer.py` is byte-identical in both, so
the `d = 1` *fit* regression is unambiguous; the full-workflow *energies* are
not, and the baselines were taken against the GitHub copy as the published v1.

## A default `d = 1` run computes the whole grid and never tests convergence

At `d = 1` the defaults are a 15 deg grid, i.e. **24 nodes**, and an `n_min`
of **22** (`n_min_factor` 2 x 11 free parameters of the `gaff` basis), so the
first fit comes at 24 points, the sampler has nothing left to draw, and the
loop stops with `converged: False` and "sampler exhausted". The convergence
rule needs a window of refits (five changes of the correction, six CV values)
and the grid runs out after one, so convergence is **not tested**, not failed.
`fit --full-grid` ends the same way on purpose.

The run says so instead of leaving `converged: False` to be read as a
failure: the printed report adds *"full grid computed (all 24 nodes of the 15
deg grid attempted, N usable); convergence not tested …"*, and `run.json`
carries `loop.full_grid_computed`, `loop.convergence_tested` and
`loop.outcome` next to the unchanged `converged` and `stop_reason`. Nothing
is lost by it -- the final fit uses every usable node, which is the full-grid
fit -- but nothing is *certified* either, and a sparse `d = 1` run is not
something the defaults give you. No default was changed for this. 10 deg (36
nodes) is still too coarse -- four refits, three changes -- while 7.5 deg (48
nodes) leaves room for the six refits the window needs; whether the rule then
fires depends on the molecule.

## What is not yet asserted

The type-level zeroing invariant -- that the set of quartets the MM side zeroes
equals `FrcmodUpdate.zeroed_quartets` -- is the single most important invariant
between the MM side and the export side. The notebook checks it explicitly and
the pieces to compare are deliberately exposed, but it is **not yet a hard
assertion in the test suite or a runtime check in the driver**. Until it is,
check it yourself: the notebook's export step prints the comparison.

!!! note "Corrected 2026-12-10: it is now both"
    The paragraph above is out of date. `RestrainedMinimizer` checks, per
    torsion term, that what it zeroes equals what `topology.zero_targets`
    says the frcmod will overwrite, and **raises** `ZeroingMismatchError` on a
    mismatch (`MMSettings.on_zeroing_mismatch = "raise"`, the default). The
    suite asserts the invariant per term on the development molecules
    (`tests/test_validation_zeroing.py`, `tests/test_validation_invariance.py`)
    and that the default raises. What the suite does and does not guard is on
    [What the tests guard](testing.md).
