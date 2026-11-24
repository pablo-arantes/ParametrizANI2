# ParametrizANI2 — Phase 3 validation summary

Independent validation by an agent that wrote none of the code under test.
Full detail and method in [`validation.md`](validation.md); every number below
is an RMSE of **relative** energies against the ANI-2x full ground-truth grid.
Guidelines quoted from C. Hopkins, PhD thesis, University of Florida, Ch. 3.

## The scientific result

**Fitting `d` torsions simultaneously on a sparse random sample of the
`d`-dimensional surface works, and it beats fitting them separately from 1-D
scans at equal cost.**

| | 1-butanol `d=2` (576 nodes) | CH3CH2SSCH2OH `d=3` (5,832 nodes) |
|---|---|---|
| default GAFF2 | 0.754 | 3.198 |
| full-grid joint fit (the floor) | 0.325 | 1.622 |
| `d` separate 1-D scans, equal budget | 0.559-0.597 | 2.947-3.257 |
| **joint, same budget** (47 / 52 points) | **0.470** | **2.512** |

The joint fit wins in 95-100% of independent draws, on both molecules, in both
design modes. At `d = 3` the separate fit at the most natural slice (3.257) is
**worse than doing nothing** (3.198).

The decisive advantage is **variance, not mean**. A separate fit's quality
depends on where you slice — a choice the user has no principled way to make —
and **12% of butanol slices and 36% of ccssco slices fail to beat default GAFF2
at all**, while 80/80 joint draws beat it. In `shared` mode the separate
approach breaks outright: a single 18-24 point 1-D scan cannot identify the 3-4
parameter sets riding on that central bond.

## Point counts versus the thesis guidelines

| criterion | `d=2` | `d=3` | scaling |
|---|---|---|---|
| **beats default GAFF2** | **20** | **30** | **exactly linear** (= `2*d*nmax`) |
| within 0.1 of the full-grid fit, `nominal` | 26 | 145 | 5.6x |
| within 0.1 of the full-grid fit, `shared` | 60 | 258 | 4.3x |
| full relaxed grid, for comparison | 576 | 5,832 | 10.1x |

(20 independent runs per configuration, `sobol`; `grid-random` is 20-30% worse.)

* `2*d*nmax` — the thesis's **hard minimum** — already beats default GAFF2, at
  the very first fit. **Confirmed.**
* `4*d*nmax` — "reliably beats default GAFF". **Confirmed**: 160/160 runs.
* `6*d*nmax` — "reasonable parameters without exception". **Confirmed as
  stated**, but it is *not* full-grid quality: it lands 0.04-0.16 kcal/mol above
  the floor at `d=2` and **0.24-0.64 above at `d=3`**.

**The headline needs two numbers, not one.** The point count is **linear in `d`
to beat the default force field** and **superlinear (though far
sub-exponential) to match the full-grid fit**. The project's own claim of
"roughly linear in `d`" holds only for the first. The 17-40x saving over a full
relaxed scan is real either way.

## What is solid

* **`d = 1` backward compatibility**: exact in the fitted coefficients
  (1.8e-15 worst case) against a frozen baseline, the live installed v1, *and*
  an independent re-derivation, on four data sets.
* **The force-field export is faithful to 6e-05 kcal/mol** — 800x inside the
  0.05 target. frcmod, type-level zeroing, `PN` signs, `IDIVF` and `tleap` all
  behave; `E_fit` and the exported AMBER energy differ by a pure constant
  (1e-11), exactly as designed.
* **The type-level zeroing invariant holds** per torsion term on all three
  molecules — the single most important cross-module consistency requirement.
* **`sobol` sampling beats uniform random** everywhere and is much more
  reliable at `d=3`. It should become the default.
* **Nothing fails silently in the fitting path**: failed points are excluded
  and counted, no NaN reaches a design matrix, export conventions hold.

## What is not solid, and the honest limitations

1. **Everything rests on three small acyclic molecules**, one per `d`. No ring
   system, no charge, no amide, no stereocentre; `d = 4` untouched. Two fitted
   torsions in one ring are refused by design, so the ring path is only
   relevant for one endocyclic torsion — and is unvalidated here.
2. **The stopping rule does not work at `d = 3`.** It never fires: 0/8 runs, at
   every tolerance tested, up to 360 points. At `d = 2` it costs 110-208 points
   to *certify* convergence while the fit *reaches* a good surface at 26-73.
   **"Points to reach a good fit" and "points to certify convergence" are
   different numbers by a factor of 3-8 and must never be quoted
   interchangeably.** In practice a run should use a point budget calibrated
   from the convergence study, not this criterion.
3. **The loop converges on one model and ships another** (`nominal` vs
   `shared`). At `d = 2` a nominal-mode stop does leave the shipped fit within
   tolerance (+0.037 of its floor against a 0.1 budget), so this is currently
   harmless — but the margin is 3x thinner than for the model being monitored,
   it goes *outside* tolerance if the model-selection tolerance is loosened to
   0.05, and **at `d = 3` it cannot be checked at all** because the rule never
   fires.
4. **The <= 0.05 kcal/mol end-to-end target is only meaningful for the export.**
   Re-minimizing under the new parameters moves the driven angles by 1-7 deg and
   gives 0.37-0.69 kcal/mol — that is physics, not a defect, and it is also the
   explanation for v1's unexplained 0.30 kcal/mol verification gap (relaxation,
   dominant, plus 0.10-0.35 of restraint-energy contamination that
   ParametrizANI2 now removes).
5. **One live bug found and fixed.** The per-point instance angles were keyed by
   position in a list nothing carried, so a refit given a same-length but
   differently ordered list was accepted silently and produced parameters wrong
   by 17 kcal/mol (butanol) and 67 kcal/mol (ccssco) — while the *training*
   RMSE went **down**. No in-fit diagnostic could see it. Now a hard error.
6. **Two benchmark defects.** The ground-truth grids' torsion-instance list is
   the atom-index set while zeroing is at the atom-type level (18 vs 27
   torsions on butanol), harmless here only by the accident of methyl symmetry;
   and the stored butanol `E_MM` is not reproduced at the stored geometry
   (0.134 kcal/mol), most likely because the grids do not ship their topology.
   The grids should ship their prmtop.
7. **The gain in the joint-vs-separate comparison is not attributed to coupling
   specifically.** A joint random sample both sees the coupling and covers the
   torus; this experiment does not separate those two, and the variance result
   suggests coverage does much of the work.
8. **Unfinished:** the three position-constraint modes (`off` / `ring_relaxed` /
   `v1`) are still an interpretation rather than a measurement — they need a
   ring system, which all three ground-truth molecules lack.

## Recommended changes

* `SamplingSettings.mode`: **`sobol`** rather than `grid-random`.
* `FitSettings.cv_tol`: **0.01**, not the shipped `1e-4` (indefensible as a
  physical threshold) and not 0.05 (costs 0.10-0.22 kcal/mol in the shipped
  design mode, 3-8x more than previously estimated, and erases the
  `nominal`/`shared` distinction entirely on butanol).
* Report the two point counts separately, always.
* Split the end-to-end target into exportability (<= 0.05, met) and
  re-minimization (reported, not targeted).
* Ship the ground-truth prmtop and a type-level instance list with the grids.

591 tests pass, including 60 new ones covering every invariant asserted above.
