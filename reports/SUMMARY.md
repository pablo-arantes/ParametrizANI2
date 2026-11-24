# ParametrizANI2 — summary

**Status: pre-audit revision, 2026-11-24.** This supersedes the Phase 3
version. Several claims in that version were withdrawn or rewritten; the full
old -> new accounting is `CHANGES_PRE_AUDIT.md`. Suite: **782 passed, 1
skipped, 0 failed**.

**Direction of travel, stated first: the pre-audit work made this project's
claims smaller, not larger, in almost every case.** Nothing below was tuned
until it looked good; where a result got worse it is reported as worse.

Guidelines quoted from C. Hopkins, PhD thesis, University of Florida, Ch. 3.
Credits: Rotational Profiler (Rusu *et al.*); Hopkins & Roitberg (the sampling
idea); ParametrizANI v1 (Arantes *et al.*, JCIM 2025,
doi:10.1021/acs.jcim.5c01957).

---

## 1. What the method does, and why it works

Fitting `d` torsions **jointly on a sparse random sample of the
`d`-dimensional surface** beats fitting them separately, and reaches full-grid
quality from a small fraction of the points. **But the mechanism is not the one
this project claimed.**

The original explanation — coupling entering through `E_MM` and geometry
relaxation — **was tested and is false.** Train the joint fit on exactly the
points the separate 1-D fits use, and in `nominal` mode (v1's own basis) joint
fitting buys **nothing**: −0.006 to −0.169 kcal/mol in 5 of 6 cells, while
*coverage* is worth +0.109 to +0.766. The control fits are full rank, condition
number 7–14, so this is not an ill-posed control. And it is what the additive
form **predicts**: with no cross terms, a point on the `phi_1` line carries
almost no information about `phi_2`'s series.

**The recommendation survives; the explanation is replaced.** Fit jointly — in
`shared` mode, the shipped default, it dominates by +0.676 to +4.499. The two
real mechanisms are:

1. **Torus coverage.** A random sample of the `d`-torus sees the surface;
   `d` one-dimensional scans see `d` lines through it. This is most of the gain,
   and it is a *sampling* result.
2. **Identifiability of the shared basis.** A molecule carries several
   parameter sets on one central bond (1-butanol: 7 sets on two bonds) and a
   1-D scan constrains only their **sum**. A joint fit over the torus separates
   them.

Not yet separated: coverage versus the joint fit's extra freedom to absorb
*reference* noise. Pre-registered prediction, recorded before the rebuilt-grid
numbers existed: if coverage is partly noise-fitting, the coverage term shrinks
on the rebuilt grids. **This has not been rechecked on the rebuilt grids.**

---

## 2. The two headline numbers

They are different numbers and must never be quoted interchangeably.

| | d=1 (butane) | d=2 (1-butanol) | d=3 (CH3CH2SSCH2OH) |
|---|---|---|---|
| full relaxed grid, for scale | 36 | 576 | 5,832 |
| **points to beat default GAFF2** | median **12** (IQR 10–13, min 8) | median **14.5** (IQR 13–18, min 10) | not yet re-measured |
| **points to match the full-grid fit** | — | 60 (`shared`) | 258 (`shared`) |

*The crossing-point row is measured on the **superseded** grids and with
reduced term sets so that fits can start below `2*d*nmax`; it has not been
redone on the rebuilt grids. The match-the-floor row is from Phase 3, also on
the superseded grids.*

### "Linear in d" — withdrawn

The Phase 3 claim "points to beat GAFF2 are **exactly linear in d**, 20 at d=2
and 30 at d=3" is **withdrawn on two independent grounds**:

1. **It was censored.** 20 and 30 are identically `n_min`, the first N at which
   a fit was attempted. The study could not have reported a smaller number.
   Measured from the genuine floor, the d=1 -> d=2 ratio is **1.21, not 2.0** —
   and d=1 crosses *above* `2*d*nmax` (12 vs 10) while d=2 crosses *below* it
   (14.5 vs 20).
2. **"N to beat GAFF2" cannot carry a scaling law at all**, because the GAFF2
   bar is a *different threshold at each d*: 0.069 / 0.762 / 2.677 kcal/mol.
   (The bar is not vacuous: a zero-correction control, `E_MM` alone, beats GAFF2
   on none of the three molecules.)

### `2*d*nmax` cannot support a `2*d*nmax`-parameter model

Under 5-fold CV the full `gaff` basis becomes selectable only at ~1.25x its
column count. At `N = 2*d*nmax` the forced full basis is rank-deficient in
**100%** of runs — the `2*d*nmax` arithmetic counts the cos/sin pairs but omits
the global energy offset.

| | d=1 | d=2 | d=3 |
|---|---|---|---|
| thesis's hard minimum `2*d*nmax` | 10 | 20 | 30 |
| N for the full basis to be *selectable*, `nominal` | **14** | **27** | **39** |
| … `shared` (the shipped default) | **39** | **89** | **64** |

True at every fold count tested, including leave-one-out. More folds is the
wrong fix: `k=5` is best or tied-best in all four cells tested and LOO is never
better, because its noisy single-point test sets make the forward search
over-select.

---

## 3. Joint versus separate, both versions

The Phase 3 comparison used **fixed slices** of the `d`-dimensional grid with
the other torsions pinned. That is a strawman and **is not what v1 does** — v1
relaxes them. Both versions, scored held out:

| | butanol `nominal` | butanol `shared` | ccssco `nominal` | ccssco `shared` |
|---|---|---|---|---|
| joint − **fixed-slice** separate (as published) | +0.104 | +1.835 | +0.748 | +1.664 |
| joint − separate **at its best** (relaxed, 4 protocols, best taken) | **+0.047** | +0.791 | **+0.142** | **+0.088** |
| joint win rate (was reported 95–100%) | **80%** | 100% | **90%** | **75%** |

On the **primary cost axis — equal reference optimizations**, which is the
expense the method exists to avoid — against v1's cheap sequential warm-start
chain, **butanol `nominal` is a tie**: gap +0.0195 against a draw SD of 0.047
and a resampling jitter of 0.028. So: **three decisive cells plus one null
result, not four wins.** The other three are +0.70 to +0.93 at 100%.

**Two claims struck outright.** "At d=3 the separate fit is worse than doing
nothing" is true of a fixed slice (3.267 vs 3.198) and **false** of a relaxed
4-start scan (2.661). "In `shared` mode the separate approach breaks outright"
holds on butanol, where a relaxed scan reaches 1.322 and does not beat default
GAFF2 at all, and **fails on ccssco**, where it reaches 2.659, beats GAFF2 and
comes within 0.088 of the joint median.

*All numbers in this section are on the **superseded** grids and were not
redone on the rebuilt ones.*

---

## 4. Ground-truth noise floor — quote this next to any RMSE

> The reference surfaces are relaxed ANI-2x scans built **multi-start**
> (`conformers.make_generator`, `n_starts = 4`, lowest `E_ref` kept), so the
> non-driven coordinates are minimized out at every node rather than frozen at
> one embedding's value. Residual reference error, measured on a seeded 10% of
> each grid against three *independent* fresh starts: **< 1e-07 kcal/mol for
> butane (d=1) and 1-butanol (d=2)**. For CH3CH2SSCH2OH (d=3) the mirror-symmetry
> violation of an achiral molecule is **0.1248 kcal/mol RMS (max 4.055)**, so
> the d=3 floor is **~0.12 kcal/mol** and **d=3 differences below that are not
> resolved**. This figure is a property of how the grids were generated — not of
> ANI-2x, and not of `parametrizani2`, whose own generator never had the defect.
>
> The grids committed before 2026-11-24 were built single-**template** and
> carried **0.005 / 0.472 / 2.144** instead — larger, at d=2 and d=3, than the
> full-grid-fit floors they were used to measure. Every RMSE published against
> them is superseded.

Floors and baselines on the rebuilt grids (fully consistent `shared`
configuration: type-level zeroing + type-level instance list):

| | butane | 1-butanol | ccssco |
|---|---|---|---|
| default GAFF2 | 0.0693 | 0.7615 | 2.6769 |
| **full-grid fit (the floor)** | **0.0092** | **0.2158** | **1.5006** |
| improvement delivered | 0.060 | 0.546 | 1.176 |

**At d=3 that improvement is 25% smaller than published** (1.576 -> 1.176),
because the contaminated reference had made *default GAFF2* look worse than it
is, not because the fit got worse.

---

## 5. What is solid

* **`d = 1` backward compatibility: exact.** 1.8e-15 worst case on the fitted
  coefficients, against a frozen baseline, the live installed v1, and an
  independent re-derivation, on four data sets.
* **The force-field export is faithful to 6e-05 kcal/mol** — 800x inside the
  0.05 target. frcmod, type-level zeroing, `PN` signs, `IDIVF` and `tleap` all
  behave; `E_fit` and the exported AMBER energy differ by a pure constant
  (1e-11), as designed.
* **The type-level zeroing invariant holds per torsion term** on all three
  molecules — and is now actually asserted (see §6).
* **Multi-start conformer generation is the right default**, by the metric that
  discriminates: gap to the lowest branch found at the same target is 0.001
  (d=2) and 0.066 (d=3) at `n_starts=4`, versus 0.280 / 0.160 single-start.
  **Warm start is a trap**: ~0.000 hysteresis yet 0.369 kcal/mol above the best
  branch, because it faithfully propagates whichever branch it was handed.
* **Two fitted torsions in one ring are refused**, on four independent lines of
  evidence (the pair occupies ~11% of the 2D torus; ring size does not rescue
  it).

---

## 6. Bugs found, and one that made a guard vacuous

Ten bookkeeping/correctness bugs were found pre-audit; nine are fixed. Full
table in `CHANGES_PRE_AUDIT.md` §3. The three worth naming here:

1. **The grids were built single-template**, freezing the non-driven rotamer
   across the whole surface (§4). The shipped package never had this defect —
   two code paths did the same job and only the benchmark's was wrong.
2. **Instance angles were keyed by position** in a list nothing carried.
   Permuting only the *non-driven* positions passed the guard **silently**:
   true error 2.37 -> **134.83 kcal/mol** on ccssco with the training RMSE
   **unchanged**. Now every instance is re-measured from its own `(i,j,k,l)`
   when geometry is present, and the absence of geometry warns.
3. **Twenty invariant tests were silently skipping on every clean checkout** —
   including all 14 that assert the §6.1 zeroing invariant, the requirement
   DESIGN.md calls the most important cross-module consistency property in the
   project. Their fixture lived under a gitignored path, `cached_only()`
   returned `None`, and the suite reported success. The *measurements* were
   real; the permanent guards were not. Fixed and committed as fixtures.

**New permanent guards, both cheap and reference-free:** `E(-phi) = E(phi)` for
an achiral molecule, and "the non-driven torsions must not be constant across a
grid's nodes". Either would have caught the single-template defect on day one.

---

## 7. Known limitations

1. **Three small acyclic molecules**, one per `d`. No ring system, no charge, no
   stereocentre; `d = 4` untouched. **Two unseen molecules (an amide plus
   aromatic-adjacent case, and a heteroatom-rich case) are IN FLIGHT and not
   yet reported** — until they land, every quantitative claim rests on
   development molecules.
2. **`n_starts = 4` is unvalidated at `d = 3`.** The rebuilt d=3 grid still
   violates mirror symmetry by 0.1248 RMS with a maximum of 4.055, so
   individual nodes remain on the wrong branch. The 4-vs-8-start check that
   would bound the residual **was not run**.
3. **The stopping rule is SOLVED, by a held-out rule — but the point count it
   certifies is set as much by its own settings as by the data.** A held-out
   stop (reserve 1/6 of sampled points, never fitted; stop when their RMSE has
   plateaued) fires **8/8 at d=3**, where the specified correction-change rule
   fires **0/8**:

   | | fires | stop N, median [IQR] | gap to its floor |
   |---|---|---|---|
   | d=3, specified rule | **0/8** | — | — |
   | d=3, held-out (`nominal`) | **8/8** | 216 [213–225] | +0.120 |
   | d=3, held-out (`shared`) | **8/8** | 223 [210–230] | +0.274 |
   | d=2, specified rule | 14/20 | 234 [192–326] | +0.009 |
   | d=2, held-out (`nominal`) | **20/20** | 197 [196–198] | +0.014 |
   | d=1, held-out, shipped settings | **0/20** | cannot fire on a 36-node grid | — |

   It watches *prediction* rather than model churn, which is the mechanism
   claim and it is verified: stop-N moves **under 3%** between `cv_tol = 1e-4`
   and `0.01`, where the specified rule's certification point moved **46%**
   (234 -> 126). No leakage, asserted three ways including poisoning every
   held-out energy and checking the fitted `pk`/`phase` are **bit-identical**.

   **Caveats, all of which matter.** The criterion cannot fire before
   `N_min = max_heldout/fraction + window*batch` (196 at d=2, 204 at d=3), and
   at d=2 **6 of 8 runs stop exactly at `N_min`** — adaptivity is demonstrated
   only at d=3. It **cannot fire at all at d=1** on a 36-node grid with shipped
   settings. And the d=3 gap of +0.120 sits *at* the ~0.1248 kcal/mol d=3
   reference noise floor, so it is not resolved.

   **I previously told you the specified rule "fires at d=2, having missed by
   0.0003".** That described **one seed on one grid**. Measured properly on the
   rebuilt grid it fires **14 of 20** times with stop-N ranging 114–396. The
   rebuild did not rescue it.

4. **The per-free-parameter budget the brief asked for does not work as one
   number.** Measured factors are 0.8 / 1.8 / 6.2 (`nominal`, d=1/2/3) and
   0.2 / 1.8 / *never* (`shared`). The reason is structural: points scale with
   **torus volume** while `n_free_params` scales with the **torsion
   inventory**, and the inventory is *not monotone in d* — 1-butanol has 71
   `shared` columns at d=2, CH3CH2SSCH2OH only 51 at d=3.
   `RECOMMENDED_POINT_BUDGET_FACTOR = 4.0` ships as a labelled compromise and
   is **deliberately not** the default, so no run's point count moves during
   the audit for unrelated reasons. Factors below 1.25 are refused.

7. **At d=3 the `shared` fit never comes within 0.1 kcal/mol of its own floor
   at any budget tested** — best 1.6485 against a floor of 1.5006, up to
   N = 480. So **+0.148 of the held-out stop's +0.274 gap is unreachable**,
   which is a worse fact than a premature stop: it is a ceiling, not a
   schedule. This is new and unexplained.
8. **The `nominal`-converges / `shared`-ships gap is CLOSED**, and DESIGN 5.2's
   reasoning was half right. Its *premise* is correct — a `shared` correction is
   a function of all instance angles, which are outputs of relaxation — so
   `ProductionFitter.evaluate` now **raises** in `shared` mode rather than
   silently substituting. But "unknowable" was too strong: a surrogate
   regressing the shared columns on the driven-only basis reaches R² median
   0.9993 (min 0.8256). It is nonetheless **useless for this purpose**: out of
   sample it is off by RMS 0.306 / max 1.11 kcal/mol at d=2 against a 0.05
   tolerance — **44x** — and **226x** at d=3, because small column residuals are
   amplified ~13x by the fitted `PK`. The fix is instead that the held-out
   points of limitation 3 *are* computed points carrying every instance angle,
   so the loop can converge on the model it ships. A test asserts the driver's
   shared path reproduces `gtfit.consistent_full_grid_fit` exactly on all three
   molecules.

   One thing got **worse** on re-measurement: the cost of stopping on the
   `nominal` model is now **+0.0407** kcal/mol (was +0.0368) with the margin
   ratio **4.7x thinner** (was 3.0x) and a worst seed of +0.0977 against a 0.1
   budget — 9.7x at d=1.
5. **The joint-versus-separate and crossing-point numbers (§2, §3) were not
   redone on the rebuilt grids.** They are internally consistent on the
   superseded ones, and their *structure* is not expected to change, but the
   magnitudes should be treated as provisional.
6. **`zero_wildcards=False` produces a wrong force field** on a baseline with a
   non-zero wildcard on a fitted bond: `tleap` resolves the wildcard/specific
   merge by **file order** and 26 of butane's 27 `c3-c3` terms keep 1.100
   kcal/mol. Not fixed; warned and pinned by three tests.
9. **The <= 0.05 kcal/mol end-to-end target applies to the export only.**
   Re-minimizing under the new parameters moves the driven angles by 1–7 deg and
   gives 0.37–0.69 kcal/mol. That is physics, not a defect — and it is also the
   explanation for v1's unexplained 0.30 kcal/mol verification gap (relaxation,
   dominant, plus restraint-energy contamination that ParametrizANI2 removes).
10. **Defaults are unchanged** — `grid-random` and `cv_tol = 1e-4` still ship —
   because the evidence for changing them came from the superseded grids and
   the unseen-molecule comparison is still in flight. `cv_tol = 1e-4` is
   nonetheless indefensible as a physical threshold, being far below the
   reference method's own accuracy.
11. **An MD population check on 1-butanol is IN FLIGHT** and not yet reported,
   so nothing here establishes that the fitted parameters improve an
   *ensemble* property rather than a potential-energy surface.
12. **A probable ~27x unit bug in v1's AIMNet2 path** (`_calc_aimnet2` applies
    `HARTREE_TO_KCAL` to an eV-valued `atoms.get_potential_energy()`), found by
    code reading across all four backends and **not executable here** for want
    of a model file. Worth checking before trusting any v1 AIMNet2 number.
