# Phase 3 validation report

> # SUPERSEDED IN PART — read `CHANGES_PRE_AUDIT.md` first
>
> **Pre-audit review (2026-11-24) invalidated or rewrote several conclusions
> below.** This document is kept because its *method* is still the record of
> how each quantity was measured, but these specific findings have changed:
>
> 1. **Every RMSE here was measured against ground-truth grids that were
>    built single-*template***, freezing the non-driven rotamer across the
>    whole surface. The bias (mean-centred RMS) was **0.005 / 0.472 / 2.144**
>    kcal/mol for butane / butanol / ccssco — at d=2 and d=3 **larger than the
>    full-grid-fit floors measured against it**. The grids have been rebuilt
>    multi-start; current floors are **0.0039 / 0.2024 / 1.4986** and GAFF2
>    baselines **0.0693 / 0.7615 / 2.6769**. *(Those floors were published as
>    0.0092 / 0.2158 / 1.5006 until 2026-12-06, when the definition was
>    corrected to the basis minimum, and as 0.0042 / 0.2085 / 1.4986 until
>    2026-12-08, when the type-level `E_MM` sidecar became a single point at
>    `geom_mm` — see `SUMMARY.md`, DESIGN 3.2a and
>    `reports/changes/ap1_sidecar.md`. Every
>    "floor" and every "above its own floor" below is the **superseded greedy
>    definition at the stored row order**, on top of being measured on the
>    superseded grids; both make the numbers here historical. The `nominal`
>    floors on the rebuilt grids are 0.0267 / 0.3550 / 1.7536 at the type level
>    and 0.0171 / 0.2979 / 1.7536 at the index level.)*
> 2. **"Beating GAFF2 costs a number of points exactly linear in `d`" is
>    withdrawn** (§7 item 4 below): 20 and 30 are identically the first N at
>    which a fit was attempted, so the crossing was censored from below; and
>    the GAFF2 bar is a different threshold at each `d`, so that quantity
>    cannot carry a scaling law at all.
> 3. **The "separate" fits below are fixed slices, not relaxed 1-D scans, and
>    calling that "the v1 approach" (§4) is a factual error** — v1 relaxes the
>    other degrees of freedom. Against relaxed scans the joint advantage
>    shrinks to +0.047 / +0.791 / +0.142 / +0.088 with win rates 80 / 100 / 90
>    / 75%, and on the equal-reference-optimizations axis butanol `nominal` is
>    **a tie**.
> 4. **"At d=3 the separate fit is worse than doing nothing" is struck**
>    (true of a fixed slice, false of a relaxed 4-start scan at 2.661), and
>    **"in `shared` mode the separate approach breaks outright" is partly
>    struck** (holds on butanol, fails on ccssco).
> 5. **The coupling hypothesis is refuted.** A joint fit trained on exactly
>    the separate fits' points buys nothing in `nominal` mode; the mechanism is
>    torus coverage plus shared-basis identifiability. §4's "What this does not
>    establish" is now answered — see the note there.
> 6. **The 20 skipped tests reported here as clean skips were not.** Their
>    fixture lived under a gitignored path, so all 14 tests asserting the
>    DESIGN 6.1 zeroing invariant silently skipped on any clean checkout. The
>    measurements in this report were real; the permanent guards were vacuous
>    until fixed.

**Author:** Phase 3 independent validator (wrote none of the code under test).
**Date:** 2026-11-23. **Environment:** `parametrizani_package` conda env,
Python 3.12.13, NumPy 2.4.6, AmberTools 24.8, OpenMM 8.5.1, RDKit 2025.09.5,
TorchANI 2.8.0. Baseline: 531 tests passing at `c6a6b15`.

Convention used throughout, without exception: **all energy comparisons are on
relative energies**, mean-centred (the least-squares-optimal constant removed).
The fitted global constant `c0` is not exportable to AMBER (DESIGN 3.3), so an
absolute comparison is meaningless and is never made here.

Guideline reference: C. Hopkins, PhD thesis, University of Florida, Ch. 3.

---

## 1. v1 regression at `d = 1` — **PASSES, at machine precision**

### Method

I did not re-run Agent B's test. I re-implemented v1's fit from its documented
model

```
V(phi) = sum_j c_j (1 + cos(n_j phi - delta_j))
```

plus v1's term list `mult = [0,1,1,2,2,3,6]`, `offsets = [0,0,120,0,120,0,0]`,
its six run sequences, its min-shifting of both profiles (`ref - min(ref)`
always; `mm - min(mm)` only when `|min(mm)| > 1e-8`), its row-weighting and its
"largest term set wins" rule. The re-implementation is vectorized and
structurally different from both v1's loop and ParametrizANI2's engine
(`benchmarks/validation/v1_regression.py`, `_independent_v1_fit`).

Four implementations are then compared pairwise on four data sets:
my re-derivation, the frozen JSON baseline, the **live installed** v1
(`DihedralOptimizer.run_optimization` called directly), and
`parametrizani2.fitting.fit_v1_profile`.

### Result

| data set | points | best RMSE (independent) | worst \|delta\| over all pairings |
|---|---|---|---|
| `qm.dat` + `mm.dat`, `max_terms=6` | 13 | 0.941050914286 | **1.8e-15** |
| `ani.dat`, `max_terms=6` | 25 | 0.594878937532 | **4.4e-16** |
| `ANI-2x_rotprof_8_9_10_15.dat`, `max_terms=6` | 25 | 0.595504058215 | **2.2e-16** |
| vinyl acetate full workflow, `max_terms=4` | 13 | 0.447354346783 | **8.9e-16** |

Fitted **coefficients agree to exactly 0.0** (bit-identical) in every case,
against both the frozen baseline and the live installed v1. The residual
1e-15/1e-16 figures are in the derived RMSE and fitted-curve values only, i.e.
floating-point summation order.

Per-run RMSE sequences, reproduced exactly:

```
qm+mm          15.1485146183  0.9832011437  0.9503921376  0.9436546957  0.9410542761  0.9410509143
ani             2.1670349934  0.6013122535  0.5985456827  0.5953538025  0.5948789376  0.5948789375
rotprof 1D      2.1660001232  0.6020658562  0.5992177367  0.5959815099  0.5955043076  0.5955040582
vinyl acetate   3.8718541226  0.4571136759  0.4500156027  0.4473543468
```

The vinyl-acetate per-run RMSEs round to `3.8719 0.4571 0.4500 0.4474`, matching
`benchmarks/v1_baseline/README.md` to all four printed decimals, and the fitted
curve reproduces the `optimized_dihedral.dat` file v1 wrote to 5.6e-7 — which is
that file's own 6-decimal text precision, not a numerical disagreement.

### Correction to DESIGN §7: the "5e-11" is a rounding artefact, not a residual

DESIGN §7 and `reports/fitting_validation.md` state the regression passes
"at 5e-11", with "all six run RMSEs and all six run-6 coefficients match to
`<= 4.9e-11`". That number is **not** a numerical discrepancy between
ParametrizANI2 and v1. It is the rounding error of the baseline *as printed in
DESIGN §7 itself*, which quotes 10 decimal places:

```
printed 15.1485146183  vs exact 15.148514618332825  ->  3.28e-11
printed 13.3994021651  vs exact 13.399402165051145  ->  4.89e-11   <- the "4.9e-11"
```

Against the full-precision JSON baseline and against the live v1 the agreement
is exact in the coefficients. The claim is therefore *conservative*, not wrong,
but it understates the result by four orders of magnitude and should be restated
as "exact in the fitted coefficients; 1.8e-15 worst case in derived
quantities".

### The phase-convention claim is confirmed, and I can now say exactly why

DESIGN §3.1/§7 claim v1's `cos(n*phi - offset)` and `rotprof.py`'s
`cos(n*(phi - offset))` produce *literally identical* columns on v1's six run
sequences because `mult=2/offset=120` is never activated. Checked column by
column:

* max |column difference| over all six sequences: **exactly 0.0**;
* v1's term list has **exactly one** entry whose columns differ between the two
  conventions — index 4, `mult=2, offset=120`, max |diff| 1.5;
* that entry is **the only one of the seven never activated** by any run
  sequence (`terms_never_activated == [4]`).

So the equivalence is a coincidence of v1's run-sequence table, not a property
of the basis — exactly as DESIGN says. Two tests now pin this: one asserts the
zero column difference, the other asserts that the single differing term is the
single unactivated term, so adding `mult=2/offset=120` to a run sequence breaks
the suite rather than silently invalidating the claim.

### Also re-confirmed

* **DESIGN §3.7** — v1 multiplies design-matrix rows by `w`, so it minimises
  `sum w^2 r^2`. My re-implementation reproduces v1's weighted coefficients to
  1e-6 with row-weighting, and a `sqrt(w)` solve is demonstrably different, so
  the test has teeth.
* The `basis="v1"` compatibility path in ParametrizANI2 is bit-identical to
  v1 on all four data sets, including the `mult=0` constant.

### Verdict

**Requirement met with 10 orders of magnitude of margin** (1.8e-15 against
1e-6). The `d = 1` special case is not at risk. `dihedral_optimizer.py` being
byte-identical between the installed dev copy and the GitHub clone makes this
unambiguous, as `benchmarks/v1_baseline/README.md` says.

Artifacts: `benchmarks/validation/v1_regression.py`,
`reports/data/v1_regression.json`, `tests/test_validation_v1_regression.py`
(12 tests).

---

## 5a. The DESIGN 6.1 zeroing invariant — **holds, but the invariant as written is wrong**

### What was and was not already checked

DESIGN 6.1 says "Nothing checks this yet". That is **out of date**: `mm.py`
*does* assert a term-level invariant at build time and raises
`ZeroingMismatchError` by default (`MMSettings.on_zeroing_mismatch="raise"`).
What was genuinely unchecked is the loop to the **actually written frcmod**:
`mm.py` compares against `TorsionInventory.zero_targets()`, the *predicted*
set, while `topology.update_frcmod` is a separate code path and is the thing
that ships. This report closes that loop.

### Correction: `FrcmodUpdate.zeroed_quartets` is not the right-hand side

The invariant as stated in DESIGN 6.1 and in the Phase 3 brief — "the set
`mm.py` zeroes must equal `topology.FrcmodUpdate.zeroed_quartets`" — is
**incomplete, and is False on all three molecules even when everything is
correct**. `update_frcmod` reports the *fitted* quartets separately in
`FrcmodUpdate.fitted_quartets`, because they receive fitted terms rather than
an explicit zero line. Their GAFF energy is removed just the same. The correct
right-hand side is the union:

```
mm.zeroed_quartet_keys  ==  FrcmodUpdate.zeroed_quartets | FrcmodUpdate.fitted_quartets
```

A Phase 3 assertion written literally as the brief spells it would have failed
spuriously on every molecule. `test_the_invariant_is_the_union_with_the_fitted_quartets`
pins the distinction in both directions.

### Result, per torsion term (the default `zeroing="atom_types"` path)

| molecule | proper terms | frcmod zeroes | + fitted | = GAFF removed | `mm.py` zeroed | equal? |
|---|---|---|---|---|---|---|
| 1-butanol | 30 | 25 | 2 | **27** | **27** | yes |
| CH3CH2SSCH2OH | 19 | 4 | 3 | **7** | **7** | yes |
| butane | 27 | 26 | 1 | **27** | **27** | yes |

The butanol numbers reproduce DESIGN 6.1's text exactly (27 of 30 terms; 25 is
that figure minus the two driven instances). The per-term count is
**recomputed independently** in `benchmarks/validation/zeroing.py` from the
documented rule rather than read off `mm.py`'s own counter, so the test is a
cross-check and not a restatement.

### The key-set formulation is demonstrably too weak

Switching to `zeroing="atom_indices"` (v1's index-level behaviour) keeps the
quartet **key** sets identical and breaks the **term** sets:

| molecule | keys equal? | `mm.py` terms | required | terms left carrying GAFF |
|---|---|---|---|---|
| 1-butanol | **yes** (7 == 7) | 18 | 27 | **9** |
| butane | **yes** (3 == 3) | 9 | 27 | **18** |
| CH3CH2SSCH2OH | yes (5 == 5) | 7 | 7 | 0 |

The butanol figure of **9 terms** confirms DESIGN 6.1's claim precisely. Butane
is worse (18) and was not previously quoted. CH3CH2SSCH2OH does **not** expose
the weakness at all, because each fitted type bond there carries exactly one
instance — so a validation suite that tested only the 3D system would have
concluded the key-set comparison was adequate. That is pinned as a test too.

Artifacts: `benchmarks/validation/zeroing.py`,
`reports/data/zeroing_audit.json`, `tests/test_validation_zeroing.py`
(14 tests).

---

## 5b. `SamplePoint.angles_instances` positional keying — **a real silent-corruption bug; fixed**

### Confirmed, and worse than DESIGN 5.2 describes

The instance-count mismatch is real: the grids store **18** instances per
butanol point and `topology.build_torsion_inventory` yields **30**; for
CH3CH2SSCH2OH it is **7** against **19**. (The two lists are different *sets*,
not just different orders: the grid stores every torsion on a driven central
bond, the inventory every proper torsion in the molecule.)

DESIGN 5.2 says a refit "can silently drop to `nominal`". It is worse than
that. Measured on 120 randomly chosen grid nodes, `shared` mode, before the
fix:

| instance list handed to the refit | outcome | full-grid RMSE | training RMSE |
|---|---|---|---|
| **correct** (18, butanol) | — | **0.3836** | 0.2906 |
| longer (30, from `build_torsion_inventory`) | raised `ValueError` | — | — |
| **shorter** (17, last dropped) | **silent, 0 warnings** | **4.3451** | 0.2802 (**lower**) |
| **same length, permuted** (18) | **silent, 0 warnings** | **17.3436** | 0.3040 |
| **correct** (7, ccssco) | — | **1.9745** | 1.8578 |
| longer (19) | raised `ValueError` | — | — |
| **shorter** (6) | **silent** | 1.9752 | 1.8533 (**lower**) |
| **same length, permuted** (7) | **silent** | **66.9949** | 1.3115 (**lower**) |

The decisive observation: **in three of the four silent cases the training
RMSE is *lower* than the correct fit's**, while the true error is 11x to 34x
worse. No in-fit diagnostic — training RMSE, CV RMSE, rank, condition number —
can detect this. It is the same failure shape DESIGN 3.4 identifies for
`nominal` mode, and it is reachable from the shipped CLI, because
`cli._final_fit` de-duplicates its candidate instance lists **by length**,
i.e. it treats "same length" as "same list".

### Fix: made loud

I added `FitSettings.verify_instance_keying` (default **`"raise"`**) and a
cross-check in `fitting.build_fit_data` that needs no new metadata:

1. the highest position present in `angles_instances` must be exactly
   `len(instances) - 1` (catches truncation and extension);
2. every driven dihedral must appear in the instance list, and the angle
   stored at its position must equal the driven angle measured on the **same**
   geometry (catches permutation and a list from another molecule).

Clause 2 is exact on real data: across all three grids the driven angle and the
instance angle at the driven position agree to **0.0 deg**, so the 1 deg
default tolerance is pure slack. All eight hazard cases in the table above now
raise `InstanceKeyingError` before anything is fitted. `InstanceKeyingError`
subclasses `ValueError`, so the CLI's existing `except ValueError` fallback to
`nominal` still works unchanged.

**Residual gap, stated honestly:** a permutation that leaves every driven
position fixed *and* only swaps non-driven instances belonging to **different**
quartet keys would still pass. Swaps within one key are harmless (the column is
a sum). Keying `angles_instances` by the `(i,j,k,l)` tuple instead of by
position would close the class entirely, and remains the right structural fix;
the guard is a cheap net under the existing contract, not a replacement for it.

Artifacts: `benchmarks/validation/instance_keying.py`,
`reports/data/instance_keying.json`,
`tests/test_validation_instance_keying.py` (13 tests), and the guard in
`parametrizani2/fitting.py` + `parametrizani2/types.py`.

### A related loader inconsistency, found in passing

`benchmarks/ground_truth/loader.GroundTruthGrid.as_points()` always fills
`angles_instances` from `angles_instances_mm`, regardless of which geometry the
caller intends to fit on. A `shared` + `angle_source="ref"` fit built from
`as_points()` therefore mixes **reference**-side driven angles with
**MM**-side instance angles. My own analysis code works around this
(`benchmarks/validation/gtfit.angle_blocks` selects the matching table), and
the new keying guard now *detects* the mix rather than letting it through. It
is a benchmark-loader limitation, not a package bug, but it would silently
corrupt any `ref`-mode shared refit written the obvious way.

---

## 2. Hopkins-style convergence study

### Method

20 independent sampling runs per (molecule x sampling mode x design mode),
built up one batch at a time from the thesis's hard minimum `2*d*nmax`.
Batch size `= d` (the thesis adds `d` points at a time), so the `N` grid is
fine. After every batch the surface is refitted and scored as

```
RMSE( E_MM + exported AMBER correction ,  E_ref^ANI-2x )   over every usable grid node
```

mean-centred. The *exported* parameter sets are used (`fitting.amber_correction`),
not the raw linear coefficients, so the number measures what would actually
ship. All shipped defaults (`term_search="greedy"`, `cv_tol=1e-4`,
`angle_source="mm"`, `phase_mode="asymmetric"`, `gaff` basis, `nmax = 5`).

A caution about reading the curves: independent runs drift onto different `N`
sequences (a draw landing on a failed or duplicate node does not advance `N`),
so the union of all `N` contains values only one or two runs visited. Both the
figures and the derived numbers are trimmed to `N` reached by `>= 90%` of runs;
without that, the mean sprouts spikes that are sampling artefacts.

Scripts: `benchmarks/validation/convergence.py`,
`benchmarks/validation/summarize_convergence.py`. Raw curves in
`reports/data/convergence_{butanol,ccssco}.json`.

### Reference points: confirmed

| quantity | DESIGN / Phase 1 | measured here | verdict |
|---|---|---|---|
| GAFF2 baseline, butanol | 0.7538 | **0.7538** | confirmed |
| GAFF2 baseline, ccssco | 3.1982 | **3.1982** | confirmed |
| GAFF2 baseline, butane | 0.0705 | **0.0705** | confirmed |
| full-grid fit floor, butanol `nominal` | 0.3938 / 0.3951 | **0.3951** (15 cols) | confirmed |
| full-grid fit floor, butanol `shared` | 0.3254 | **0.3254** (37 cols) | confirmed |
| full-grid fit floor, ccssco | 1.8302 | **1.8302** `nominal` (25 cols) | confirmed |
| butanol beats GAFF2 at | N = 22 | **22** (grid-random), 20 (sobol) | confirmed |
| butanol within 0.1, grid-random | median 34 | **median 34** | confirmed exactly |
| butanol within 0.1, sobol | median 28 | **median 26** | confirmed (within run-to-run noise) |
| ccssco GAFF point | N = 33 | **median 30** (= `2*d*nmax`, the first N fitted) | confirmed |
| ccssco within 0.1, sobol | median 132 | **median 145.5** | confirmed |
| ccssco within 0.1, grid-random | median 206 | **median 211.5** | confirmed |

All the Phase 1 reference numbers hold. The ccssco `shared` floor
(**1.6217**, 37 columns) was not previously reported.

### Full result

Butanol `d = 2`, 576 nodes, GAFF2 0.7538:

| design / sampling | N beats GAFF2 (median, worst) | N within 0.1 of floor (median, worst, failed) | RMSE @`2dn` | @`4dn` | @`6dn` | @`6dn` minus floor | saving |
|---|---|---|---|---|---|---|---|
| nominal / grid-random | 22, 30 | 34, 58, 0/20 | 0.858 | 0.491 | 0.466 | 0.071 | 17x |
| nominal / sobol | **20**, 24 | **26**, 42, 0/20 | 0.619 | 0.478 | 0.431 | **0.036** | **22x** |
| shared / grid-random | 22, 28 | 73, 84, 0/20 | 0.990 | 0.513 | 0.486 | 0.160 | 7.9x |
| shared / sobol | **20**, 24 | 60, 82, 0/20 | 0.725 | 0.508 | 0.439 | 0.114 | 9.6x |

CH3CH2SSCH2OH `d = 3`, 5,832 nodes, GAFF2 3.1982:

| design / sampling | N beats GAFF2 | N within 0.1 of floor (median, worst, failed) | @`2dn` | @`4dn` | @`6dn` | @`6dn` minus floor | saving |
|---|---|---|---|---|---|---|---|
| nominal / grid-random | 30, 50 | 211.5, 291, **4/20 failed** | 3.284 | 2.323 | 2.151 | 0.321 | 28x |
| nominal / sobol | 30, 39 | **145.5**, 273, 0/20 | 3.151 | 2.305 | 2.074 | 0.244 | **40x** |
| shared / grid-random | 30, 53 | 283, 302, **18/20 failed** | 3.278 | 2.543 | 2.258 | 0.636 | 21x |
| shared / sobol | 31.5, 39 | 258, 291, **11/20 failed** | 3.273 | 2.466 | 2.137 | 0.515 | 23x |

Figures: `reports/figures/convergence_{butanol,ccssco}_{nominal,shared}.png`,
`reports/figures/designmode_*.png`.

### What this establishes, and what it refutes

**1. `sobol` beats `grid-random`, consistently and in every configuration.**
Butanol: 26 vs 34 (nominal), 60 vs 73 (shared). ccssco: 145.5 vs 211.5
(nominal), 258 vs 283 (shared), and far fewer runs fail to converge at all
(0/20 vs 4/20 nominal; 11/20 vs 18/20 shared). DESIGN introduced `sobol` "to
test whether better spread converges faster" — it does, by 20-30%, and it is
also much more reliable at `d = 3`. **`sobol` should be the default**, not
`grid-random`.

**2. The thesis's point-count guidelines hold for what they actually claim.**
`2*d*nmax` (20 / 30) is enough to beat default GAFF2 — the median run beats it
*at the very first fit*, i.e. at the hard minimum. By `4*d*nmax` every one of
160 runs beats GAFF2. That is exactly the thesis's claim and it is confirmed at
both `d = 2` and `d = 3`.

**3. "Roughly linear in `d`" is true for one criterion and false for the other.**
This is the most important correction in this section.

| criterion | `d=2` | `d=3` | ratio | linear would be | full grid is |
|---|---|---|---|---|---|
| beats GAFF2 (sobol, nominal) | 20 | 30 | **1.50** | 1.50 | 10.1 |
| within 0.1 of the floor (sobol, nominal) | 26 | 145.5 | **5.60** | 1.50 | 10.1 |
| within 0.1 of the floor (sobol, shared) | 60 | 258 | **4.30** | 1.50 | 10.1 |

Beating default GAFF costs a number of points that is **exactly** linear in `d`
— it is `2*d*nmax`, on the nose.

> **WITHDRAWN (audit finding 4).** This reads as a discovery; it is an
> artefact. `2*d*nmax` is **the first N at which the study fitted anything**,
> so the crossing was censored from below and could not have come out
> otherwise. Re-measured from the genuine floor the medians are
> **12 / 14.5 / 21**, i.e. **sublinear at 1.75x**, not linear. The guideline
> itself is also not the engine's floor: `n_min_factor x n_free_params` is
> **42** on the same run where the banner prints `2*d*nmax = 20` as a "hard
> minimum".

Matching the full-grid fit to 0.1 kcal/mol
costs **4-6x more going from `d=2` to `d=3`**, which is clearly superlinear,
though still far below the grid's 10.1x and nowhere near exponential. So the
project's headline should be stated as: *linear in `d` to beat the default
force field; sub-exponential but superlinear to reproduce the full-grid fit.*

**4. DESIGN §1's specific point counts are optimistic at `d = 3`.** DESIGN §1
claims "within ~0.1 kcal/mol RMSE of the full-scan fit after ~60-70 points for
`d=2` and ~100-120 for `d=3`".
* `d = 2`: **confirmed, and better than claimed in `nominal`** (26-34). The
  60-73 I measure in `shared` mode lands exactly on the claimed 60-70.
* `d = 3`: **refuted.** `nominal` needs 145-212, `shared` needs 258-283 and
  **most runs never get there within 302 points** (18/20 grid-random, 11/20
  sobol). The claim is optimistic by 1.2-2x in `nominal` and by more than 2x in
  `shared`.

**5. The `6*d*nmax` guideline is not a 0.1 kcal/mol guarantee.** At `6*d*nmax`
the fit sits 0.036-0.16 kcal/mol above the floor at `d=2` and
**0.24-0.64 above it at `d=3`**. The thesis's wording — "reasonable parameters
without exception" — is satisfied (it is far better than GAFF2 everywhere,
every run). But `6*d*nmax` should not be quoted as reaching full-grid quality,
because at `d=3` it does not.

### The `nominal`/`shared` comparison is subtler than it looks (and bears on 5.2)

Naively `shared` "needs twice as many points" (60-73 vs 26-34 at `d=2`). That
reading is **wrong**, and the reason matters: the two modes are being scored
against *their own, different floors*. `shared`'s floor is lower (0.3254 vs
0.3951), so "within 0.1 of the floor" is a **stricter absolute target** for
`shared` (0.4254) than for `nominal` (0.4951).

Scored against one **fixed absolute** target of 0.4254 kcal/mol, the ordering
reverses:

| sampling | N for `nominal` to reach 0.4254 | N for `shared` |
|---|---|---|
| grid-random | 108 | **92** |
| sobol | 72 | **66** |

`shared` gets there **sooner**. And `shared` overtakes `nominal` in absolute
accuracy at N = 64 (grid-random) / 24 (sobol) on butanol, and N = 30 / 129 on
ccssco, after which `nominal` **plateaus** — at 200 points butanol `nominal`
sits at 0.403-0.409 and cannot improve further, because 0.3951 is all its basis
can represent, while `shared` is at 0.361-0.369 and still falling.

So: `shared` is the right default, it is not slower in any meaningful sense,
and the only honest caveat is that below ~25-65 points (mode-dependent) the
`nominal` proxy happens to give a *lower* absolute RMSE despite being the
physically wrong basis. That is a real effect worth knowing when `N` is tiny,
and it feeds directly into the §5.2 analysis below.

---

## 4. Joint vs separate — **the joint fit wins; this is not a null result**

### What was compared, and the fairness choices

> **CORRECTION (pre-audit item 4): the sentence below is factually wrong
> about v1.** What is implemented here pins the other torsions to a fixed
> slice value; **v1 relaxes them** (its own docstring says so). A fixed slice
> is a strawman, and the comparison was redone against relaxed 1-D scans —
> see `reports/changes/item4_joint_vs_separate.md`, which keeps both versions.

"Separate" is the v1 approach: scan one torsion at a time with the others
held fixed, fit each from its own 1-D profile, add the Fourier series. On a
ground-truth grid a 1-D scan is the set of nodes with the other `d-1` angles
pinned, so this needed no new chemistry.

Choices, all deliberate and all stated:

1. **Same `E_MM` reference on both sides** — the grid's `E_MM`, with every
   torsion on every driven central bond zeroed. This isolates the difference
   to *which points you sample and how you fit them*. It is also the
   **generous** choice for the separate method: real v1 zeroes one central
   bond at a time, so its `d` profiles are each referenced to a *different*
   `E_MM` and are not additively combinable at all. Removing that confound
   works against the joint fit, not for it.
2. **Equal point budget, hence equal wall time.** A `d`-scan protocol costs
   `d*(360/h) - (d-1)` distinct nodes: **47** for butanol (2x24, sharing the
   slice centre) and **52** for ccssco (3x18 minus 2). The joint fit is given
   exactly that many nodes drawn at random, over **20 independent draws**, so
   it is not one lucky sample. Both sides are the same number of constrained
   ANI-2x optimizations, which is the currency that matters.
3. **Two slice positions reported**, because the answer depends on them: the
   slice through the global ANI-2x minimum (what a real workflow lands on
   after generating and minimizing a conformer), and the distribution over
   **every** slice position (all 576 for `d=2`; a random sample of 200 of the
   5,832 for `d=3`).
4. **Identical scoring**: `E_MM` + exported AMBER correction vs ANI-2x over
   every usable node, mean-centred.
5. **Both design modes.** `nominal` is v1's own basis and is the *primary,
   fairest* head-to-head; `shared` is what ParametrizANI2 exports.
6. Each 1-D scan is fitted only for the parameter sets its own central
   **index** bond carries — the only ones it can identify. On both molecules
   that partition is clean (no parameter set is claimed by two scans), so no
   arbitrary tie-breaking was needed.

### Result

| molecule | mode | separate, min slice | separate, all slices (median, range) | joint, same budget (median, mean +- SD) | joint minus separate |
|---|---|---|---|---|---|
| butanol `d=2` | nominal | 0.5593 | 0.5966, [0.473, 0.961] | **0.4701**, 0.4853 +- 0.0524 | **+0.089** / +0.127 |
| butanol `d=2` | shared | 2.3212 | 1.2408, [0.523, 3.071] | **0.5171**, 0.5216 +- 0.0495 | **+1.804** / +0.724 |
| ccssco `d=3` | nominal | 3.2571 | 2.9470, [2.152, 4.503] | **2.5119**, 2.4975 +- 0.1446 | **+0.745** / +0.435 |
| ccssco `d=3` | shared | 4.2220 | 4.1000, [2.308, 27.250] | **2.5626**, 2.5844 +- 0.2467 | **+1.659** / +1.537 |

Fraction of joint draws beating the separate fit: **95%** (butanol nominal),
**100%** (all three others). Fraction of *separate* fits that beat default
GAFF2 at all: 88% (butanol nominal), 64% (ccssco nominal), 10% (butanol
shared), 20% (ccssco shared).

Figure: `reports/figures/joint_vs_separate.png`.

### Verdict, with the caveats that matter

**The joint fit is better at equal cost, on both molecules, in both design
modes.** The claim is supported. But the size and the character of the win
differ, and the honest version has four parts:

1. **At `d = 2` in `nominal` mode the gain is real but modest: +0.09 to
   +0.13 kcal/mol.** And the *best* slice position (0.4729) essentially ties
   the joint median (0.4701). So at `d=2`, a well-chosen 1-D scan pair is
   nearly as good as the joint fit. If someone only ever fits two torsions and
   knows where to slice, the joint machinery buys them little.

2. **The decisive advantage is variance, not mean.** The separate fit's
   quality depends strongly on an arbitrary choice — where you slice — with SD
   0.10 and a 2x spread at `d=2` (0.47 to 0.96) and a 2x spread at `d=3`
   (2.15 to 4.50). The joint fit's SD is 0.05 and 0.14. And a *badly* sliced
   separate fit is worse than doing nothing: **12% of butanol slices and 36%
   of ccssco slices fail to beat default GAFF2**, while every one of 80 joint
   draws beat it. The joint fit removes a failure mode, and it removes the
   need to make a choice the user has no principled way to make.

3. **At `d = 3` the gain is large and unambiguous: +0.44 to +0.75 kcal/mol in
   `nominal`**, and 100% of joint draws beat every separate fit tried.
   Notably the separate fit at the minimum slice (3.2571) is **worse than
   default GAFF2** (3.1982). The advantage grows with `d`, which is what the
   coupling argument predicts.

4. **In `shared` mode the separate approach does not merely lose, it breaks.**
   A single 18-24 point 1-D scan cannot determine the 3-4 parameter sets that
   ride on that central bond — the fitter reported "the selected model has NO
   torsion terms at all" on several 18-point ccssco scans, and the worst slice
   reached 27.25 kcal/mol. This is structural, not a tuning artefact: the
   physically correct `shared` basis **requires** joint sampling, because 1-D
   scanning cannot supply enough independent information per bond. That is the
   strongest form of the project's argument, and it is an argument about
   identifiability rather than about coupling.

> **ANSWERED (pre-audit item 4).** The experiment named here was run: train
> the joint fit on exactly the separate fits' points and score it held out. In
> `nominal` mode joint fitting buys **nothing** (-0.006 to -0.169 kcal/mol in
> 5 of 6 cells) while coverage is worth +0.109 to +0.766; controls are full
> rank, cond 7-14. **The answer is coverage**, plus identifiability of the
> shared basis — not coupling.

**What this does not establish.** The gain cannot be attributed to the
coupling channels of DESIGN §1 specifically. A joint random sample differs
from `d` 1-D scans in two ways at once: it sees the coupling in `E_MM` and
relaxation, *and* it covers the torus instead of two lines through it. This
experiment does not separate those. The variance result (point 2) suggests
coverage is doing much of the work. Separating them would need a joint fit
restricted to the scan lines, which I did not run.

---

## 3. End-to-end check — **the export passes at 1.3e-03; the re-minimization does not, and cannot**

### Method

Fit on 120 training nodes of a ground-truth grid (`shared` mode, shipped
defaults), write the frcmod with `topology.update_frcmod`, rebuild the prmtop
with `tleap`, then evaluate at **150 held-out nodes** that were not in the fit.
Five stages, each adding exactly one physical or bookkeeping effect, so the
four candidate causes in `benchmarks/v1_baseline/README.md` are *separated*
rather than averaged:

| stage | what it adds |
|---|---|
| 1. `E_fit` | the fit's own prediction (cos/sin coefficients + `c0`) |
| 2. `E_MM` + exported AMBER terms | the **dropped constant**, cos/sin -> `PK`,`PHASE` |
| 3. single point on the **new prmtop**, at the geometry where `E_MM` was evaluated | **frcmod export + type-level zeroing + tleap** |
| 4. restrained **re-minimization**, restraint energy removed | **relaxation differences** |
| 5. the same, restraint energy **included** | **restraint contamination** (what v1 reports) |

All numbers are `fitting.rmse_relative`, i.e. mean-centred.

### Result

| incremental contribution | butanol `d=2` | ccssco `d=3` |
|---|---|---|
| the dropped constant alone | **1.2e-11** | **6.4e-11** |
| frcmod export + zeroing + tleap | **6.2e-05** | **7.5e-05** |
| **relaxation** | **0.371** | **0.687** |
| restraint contamination | 0.096 | 0.351 |
| **export only, no relaxation** | **6.2e-05** | **7.5e-05** |
| **total end-to-end** | 0.371 | 0.687 |

Diagnostics: the driven angles move by mean 1.32 / 1.88 deg (max 3.08 / 6.60)
when re-minimized under the new parameters, and the energy drops by mean 1.12 /
0.62 kcal/mol. Restraint penalties: mean 0.104 / 0.239, max 0.651 / 3.052.

Figure: `reports/figures/end_to_end_decomposition.png`.
Data: `reports/data/end_to_end.json`, `end_to_end_ccssco.json`,
`end_to_end_butanol_gridlist.json`.

### Verdict: the target is met for the question it can be asked of

* **`E_fit - E_amber` is constant to 1e-11.** DESIGN 3.3 is confirmed exactly:
  the two differ by a constant and by nothing else. The unexportable constant
  is -146590.86 kcal/mol for butanol (dominated by the absolute `E_MM` offset),
  and the comparison is only meaningful on relative energies — as the design
  says.
* **The export path is faithful to 1.27e-03 kcal/mol** in the reference
  configuration (worst shipped case 1.31e-03), i.e. **~39x inside** the
  0.05 kcal/mol target, on both molecules. Writing the frcmod, zeroing at the
  type level, running `tleap` and rebuilding the prmtop introduces little.
  **Correction:** this line read "6e-05 ... 800x inside" until the audit.
  No shipped configuration reaches 6e-05; the closest anything comes is
  1.37e-04, in `nominal` mode, which is not what ships. The conclusion -- the
  export works -- stands; the margin is 21x smaller than claimed. See
  `benchmarks/validation/export_faithfulness.py`. The `PN`-sign convention, the `IDIVF` bookkeeping and the explicit
  specific zero lines all work.
* **The <= 0.05 kcal/mol target is NOT met for a re-minimized energy, and it
  cannot be.** 0.371 / 0.687 kcal/mol. This is not a defect: the fit is trained
  at the geometries where `E_MM` was evaluated, and the new parameters relax to
  *different* geometries. Re-minimizing moves the driven angles by 1-7 deg and
  lowers the energy by ~1 kcal/mol. Any method that fits a relaxed surface and
  is then verified by re-relaxing will show this.

  **The target in DESIGN §9 item 3 is therefore under-specified** and should be
  split: `<= 0.05 kcal/mol` is the right requirement for *exportability*
  (single point at a fixed geometry) and is met with enormous margin; the
  re-minimized number is a *physical* quantity of order 0.3-0.7 kcal/mol that
  should be reported, not targeted.

### This explains v1's 0.30 kcal/mol gap

v1's fit RMSE 0.4474 vs verification 0.7450 on vinyl acetate. Of the four
candidate causes:

1. **relaxation differences — dominant.** I measure 0.371 (butanol) and 0.687
   (ccssco) from this cause alone. v1's 0.30 sits squarely in that range.
2. **sibling-quartet zeroing — not a cause.** The export is faithful to
   1.3e-03 with the correct bookkeeping, and v1's own zeroing is self-consistent with
   how it computed `E_MM`.
3. **restraint contamination — a real secondary cause, 0.096 / 0.351.** v1
   reports the total potential including the `k=1000` penalty on both runs.
   ParametrizANI2 subtracts it (DESIGN §6 fix 1), and the measurement above
   shows that fix is worth 0.1-0.35 kcal/mol.
4. **the dropped constant — not a cause** on relative energies (1e-11).

So v1's gap is relaxation (dominant) plus restraint contamination, not an
export bug. ParametrizANI2 fixes cause 3 and leaves cause 1, which is physics.

### Two benchmark-level problems found by this check

**(a) The grids' instance list is the index-level set, but zeroing is
type-level.** `meta["instances"]` lists every torsion on a driven central
**index** bond: 18 for butanol. But `E_MM` has every torsion on a driven
central **type** bond zeroed, which on butanol reaches a *third* `c3-c3` bond
(the terminal methyl) and totals **27**; on butane it is 9 vs **27**. (These are
exactly the 9 and 18 extra terms the §5a zeroing audit found.) For ccssco the
two agree (7 vs 7), because each driven type bond is unique.

So 9 butanol torsions have their GAFF energy removed from `E_MM` and receive
the exported fitted terms while contributing **nothing** to the `shared` design
matrix. Measured consequences:

* self-consistently (fit and evaluate both with the 18-list), the export stage
  degrades only from 6.2e-05 to **1.2e-03** — the omitted instances are a
  symmetric methyl whose summed contribution is nearly constant, so it is
  largely absorbed. It is benign **by luck, not by design**;
* *mixing* the two lists — fit with 27, evaluate with 18 — gives **0.088
  kcal/mol**, and on a molecule whose omitted instances were not
  three-fold symmetric there would be no reason for the error to be small.

`benchmarks/validation/gtfit.instances_on_zeroed_type_bonds` builds the correct
list and measures its angles from the stored geometries; the new
`verify_instance_keying` guard (§5b) makes the mixed case impossible.

**(b) The stored butanol `E_MM` is not reproduced at the stored butanol
geometry.** Re-evaluating `E_MM` with a rebuilt GAFF2 topology at `geom_mm`
differs from the stored `e_mm` by **0.134 kcal/mol RMSE, 0.66 peak-to-peak**,
with a systematic sign — while for ccssco the same check agrees to **3e-06**.
It is *not* float32 rounding: the stored geometries are already float32, and
re-rounding them changes the energy by exactly 0. The likely cause is that the
grids' topology work directory is gitignored and absent, so the topology has to
be rebuilt and AM1-BCC charges from `sqm` need not be bit-reproducible.

Either way it is a property of the benchmark files, not of the export path, and
it is why the staged numbers above **re-evaluate `E_MM` in float64 on the
rebuilt topology** rather than trusting the stored value. Had I not separated
it, the export stage would have read 0.125 kcal/mol and I would have reported a
non-existent export bug.

**Recommendation: the ground-truth grids should ship their prmtop (or at least
their charges).** Without it, every downstream MM comparison on butanol carries
an irreducible 0.13 kcal/mol offset of unknown origin.

---

## 5c. `cv_tol` — settled on both ground truths. **Recommendation: 0.01, not 0.05**

### Two numbers, kept separate

Measured with the **real** `driver.ConvergenceMonitor` and the shipped
`ConvergenceSettings` (10 seeds butanol, 8 seeds ccssco, `grid-random`):

| | butanol `cv_tol=1e-4` | `0.01` | `0.05` |
|---|---|---|---|
| runs that certify | 10/10 | 10/10 | 10/10 |
| **N to certify** (median, min-max) | **208** (118-312) | **110** (82-206) | **100** (82-140) |
| term-set switches (median, range) | 48 (16-88) | 19.5 (12-40) | 9.5 (2-21) |
| N to *reach* within 0.1 (nominal) | 34 | 33 | 34 |

Phase 1 reported 234 / 126 / 94 on five seeds; I measure 208 / 110 / 100 on
ten. **Confirmed** within seed-to-seed variation, including the
order-of-magnitude drop in term switches.

**At `d = 3` the criterion never fires at all: 0/8 runs at every `cv_tol`, up
to N = 360.** This is new — DESIGN 5.1 measured butanol only. The shipped
stopping rule does not certify convergence on the 3-D system within a practical
budget, whatever `cv_tol` is. Term switches still fall (88.5 -> 77 -> 54.5), so
`cv_tol` works as a churn lever at `d=3`; it just is not sufficient.

### What loosening `cv_tol` costs the surface

Full-grid fit (the floor) at each tolerance:

| `cv_tol` | butanol nominal | shared | ccssco nominal | shared |
|---|---|---|---|---|
| **1e-4** | 0.3951 | **0.3254** | 1.8302 | **1.6217** |
| **0.01** | 0.4042 (+0.009) | 0.3736 (**+0.048**) | 1.8331 (+0.003) | 1.6281 (**+0.006**) |
| **0.05** | 0.4225 (+0.028) | 0.4225 (**+0.097**) | 1.8981 (+0.068) | 1.8398 (**+0.218**) |

**Correction to DESIGN 5.1.** Its quoted cost for `cv_tol = 0.05`, "~0.03
kcal/mol", is a `nominal`-mode, butanol-only number — I measure **+0.0275**,
matching it exactly. In the shipped `shared` mode the cost is **+0.097 at
`d=2` and +0.218 at `d=3`**, i.e. 3-8x larger. The case for moving the default
to 0.05 was made on a number that understates the price by that factor.

**Recommendation: set `cv_tol = 0.01`.** It buys 90% of the certification
saving (208 -> 110, versus 100 for 0.05) for a quarter to a thirty-sixth of the
accuracy cost (+0.048 / +0.006, versus +0.097 / +0.218). `1e-4` is in any case
indefensible as a *physical* model-selection threshold, being far below the
accuracy of any reference method. `0.05` goes too far.

**But loosening `cv_tol` treats a symptom.** The fit *reaches* a good surface at
N = 26-73 (§2); certification costs 110-208 at `d=2` and never completes at
`d=3`. Those are properties of the *stopping rule*, and paying for them in
parameter quality is the wrong trade. Keep a defensible `cv_tol` (0.01) and set
the run length from a point budget calibrated by §2 — reporting the two numbers
separately, which is what DESIGN 5.1 already insists on.

### Criterion variants, confirmed

| variant (butanol, `cv_tol=1e-4`) | certify median | term switches |
|---|---|---|
| as specified (`max`, window reset on) | 208 | 48 |
| **without** the window reset | **208 (identical)** | **48 (identical)** |
| `corr_statistic="median"` | 133 | 40 |

**DESIGN 5.1 conclusion 1 is confirmed exactly**: resetting the window on a
term-set switch changes *nothing measurable* — identical median and identical
switch counts. DESIGN's `corr_statistic="median"` figure (132 vs 234) is
reproduced (133 vs 208).

---

## 5d. DESIGN 5.2: does a `nominal` stop certify the `shared` fit? **At `d=2` yes; at `d=3` unanswerable**

At each nominal-mode certification point I also fitted the same points in
`shared` mode:

| butanol, `cv_tol` | certify N | `nominal` above its own floor | **`shared` above its own floor** |
|---|---|---|---|
| 1e-4 (shipped) | 208 | +0.012 | **+0.037** |
| 0.01 | 110 | +0.035 | **+0.086** |
| 0.05 | 100 | +0.036 | **+0.106** |

**Verdict.** At `d = 2` with the shipped `cv_tol = 1e-4`, option (i) **holds
with margin**: when the nominal rule fires, the shared fit is 0.037 kcal/mol
from its own floor, comfortably inside the 0.1 kcal/mol tolerance the criterion
supports. The gap is real but **not currently harmful**.

Three caveats, all load-bearing:

1. **The margin is 3x smaller for the model that ships** (+0.037 vs +0.012).
   The stopping decision is systematically more optimistic about the shared fit
   than about the one it monitors.
2. **It degrades as `cv_tol` loosens**, reaching +0.106 — *outside* the
   tolerance — at `cv_tol = 0.05`. So §5c and §5.2 interact: loosening the
   tolerance to make certification affordable is exactly what breaks
   nominal-certifies-shared. `cv_tol = 0.01` keeps it at +0.086, inside but no
   longer with margin.
3. **At `d = 3` the question cannot be answered**, because the criterion never
   fires (§5c). Option (i) is **unverified where it matters most** — the regime
   the project exists to reach.

A mechanism worth recording: **at `cv_tol = 0.05` on butanol the gap vanishes
entirely.** Every driven quartet of 1-butanol carries exactly **one** torsion
instance, so once model selection discards the five hydrogen parameter sets the
`shared` design matrix becomes *numerically identical* to the `nominal` one
(both floors read 0.4225). The DESIGN 5.2 gap is thus partly an artefact of the
indefensibly tight `cv_tol = 1e-4` — but closing it that way costs 0.097-0.218
kcal/mol and discards the shared basis's whole advantage, so it is not a fix.

---

## 5e. `angle_source`: `mm` vs `ref` (DESIGN 11.1)

| | butanol `d=2` | ccssco `d=3` |
|---|---|---|
| `|angles_ref - angles_mm|` mean | **0.408 deg** | **0.562 deg** |
| p95 / max | 1.32 / 1.98 deg | 2.57 / **8.52 deg** |
| `|angles_ref - target|` mean | 0.000 | 0.000 |
| `|angles_mm - target|` mean | 0.408 | 0.562 |

The asymmetry is structural: `FixInternals` **constrains** the reference side,
so it lands on the requested angle exactly; the MM side is **restrained**
(`k = 1000` kJ/mol), so it settles where the restraint balances the MM force.
All of the discrepancy is on the MM side.

Energy consequence — the same full-grid fit, series evaluated on each side's
own geometry:

| | `angle_source="mm"` | `"ref"` | difference |
|---|---|---|---|
| butanol `nominal` | 0.3951 | 0.3914 | 0.004 |
| butanol `shared` | 0.3180 | **0.2717** | **0.046** |
| ccssco `nominal` | 1.8302 | 1.8290 | 0.001 |
| ccssco `shared` | 1.6217 | 1.6129 | 0.009 |

(The butanol `shared` floor reads 0.3180 rather than 0.3254 because this uses
the **corrected** 27-instance list of §3 — another point in its favour.)

**`ref` fits the reference surface slightly better in every case**, by 0.001 to
0.046 kcal/mol, unsurprisingly since the target is `E_ref`. But that is not the
criterion: DESIGN's argument for `mm` is about **exportability** — the series
corrects `E_MM`, and AMBER evaluates it at MM-relaxed geometries, so fitting at
reference-relaxed angles would apply the parameters ~0.4-0.6 deg from where
they were determined. **`angle_source="mm"` stands, and the measured price of
that choice is <= 0.046 kcal/mol** — now a measurement rather than an
assumption.

**Not re-checkable here:** Agent A's MM-side `delta` hysteresis of 1.06
kcal/mol at `d=3` is a *path-dependence* quantity. The grids cannot test it,
because every node is generated from the same cached template, so there is no
path to depend on. DESIGN §6's flag that independent relaxation does not
address MM-side hysteresis therefore **stands unrefuted and unconfirmed** here.

---

## 5f. Silent-failure sweep: clean

| check | butane | butanol | ccssco |
|---|---|---|---|
| points with `ok=False` | 0 | 0 | **4** |
| points dropped by `build_fit_data` | 0 | 0 | **4** |
| dropped set == failed set | yes | yes | **yes** |
| failure reason carried | - | - | yes (`FixInternals` non-convergence) |
| design matrix all finite | yes | yes | yes |
| coefficients all finite | yes | yes | yes |
| exported `PK >= 0` | yes | yes | yes |
| exported `PHASE` in [0, 360) | yes | yes | yes |
| rank deficient | no | no | no |

No NaN or garbage reaches any fit. The four non-converged `ccssco` nodes are
excluded with their reason and counted in `FitData.n_dropped`. A test pins the
count so a silent regeneration of the grid would be noticed.

---

## 5g. Position-constraint modes: **not measured — still an interpretation**

DESIGN §6 says of `off` / `ring_relaxed` / `v1`: "This is an interpretation,
not a measurement - Phase 3 compares the three modes." **I did not complete
that comparison, and it remains open.**

Without new chemistry I can say only:

* On an acyclic molecule `ring_relaxed` reduces **exactly** to `off`, because
  it constrains only ring atoms not part of a driven torsion, and there are
  none. All three ground-truth systems (butane, 1-butanol, CH3CH2SSCH2OH) are
  acyclic, so they can distinguish only `off` from `v1`.
* A meaningful three-way comparison **requires a ring system** — new conformer
  generation, new ANI-2x optimizations and new MM minimizations, the one piece
  of genuinely new chemistry I had no budget for after task 3.
* DESIGN's claim that "v1's position constraints measurably hurt acyclic
  systems (`delta` p95 1.69 vs 1.50, and 3.70 vs 2.78)" comes from Agent A's
  conformer benchmark and is **not** independently re-verified here.

This is the one item of my brief handed back unfinished. It affects no number in
this report, because every ground-truth system is acyclic and was generated
with position constraints effectively off.

---

## 6. What is established, and what is not

### Established

1. **The `d = 1` v1 regression.** Exact in the fitted coefficients, 1.8e-15
   worst case in derived quantities, against a frozen baseline, the live
   installed v1, and an independent re-derivation, on four data sets. The
   phase-convention equivalence is confirmed and its single point of failure
   pinned by a test.
2. **The frcmod export path is faithful to 1.27e-03 kcal/mol** on both
   molecules — ~39x inside the 0.05 kcal/mol target (not the 6e-05 / 800x
   this line claimed before the audit). `PN` signs, `IDIVF`, explicit specific
   zero lines, type-level zeroing and `tleap` all behave. `E_fit - E_amber` is
   constant to 1e-11, exactly as DESIGN 3.3 says.
3. **The DESIGN 6.1 zeroing invariant holds**, per torsion term, on all three
   molecules in the default path — and the key-set formulation is proven too
   weak (butanol 9 terms, butane 18 terms escape it).
4. ~~**Beating default GAFF2 costs a number of points exactly linear in
   `d`**~~ — **WITHDRAWN, see the banner at the top of this file.** The
   original wording follows for the record:
   `2*d*nmax` = 20 and 30, which is the thesis's hard minimum, reached by the
   median run at the very first fit. 160/160 runs beat GAFF2 by `4*d*nmax`.
5. **The joint fit beats `d` separate 1-D fits at equal cost**, on both
   molecules, in both design modes, by +0.09 to +1.8 kcal/mol, with 95-100% of
   draws winning.
6. **`sobol` beats `grid-random`** everywhere, by 20-30% in points and with far
   fewer non-converging runs at `d=3`.
7. **No silent failures in the fitting path.** Failed points are excluded and
   counted exactly; nothing non-finite reaches a design matrix; export
   conventions hold.

### Established as *negative* or *corrective* results

8. **"Roughly linear in `d`" is false for the full-grid-quality criterion.**
   Reaching 0.1 kcal/mol of the full-grid fit costs 3.9-6.2x more going from
   `d=2` to `d=3`. Still far below the grid's 10.1x, so the method's advantage
   is real and large — but it is sub-exponential, not linear.
9. **DESIGN §1's "~100-120 points for `d=3`" is optimistic** by 1.2-2x
   (`nominal`: 145-212) and by more than 2x (`shared`: 258-283, with most runs
   not getting there within 302 points).
10. **The shipped stopping rule never fires at `d = 3`** — 0/8 runs at every
    `cv_tol` up to N = 360.
11. **The <= 0.05 kcal/mol end-to-end target is unachievable for a re-minimized
    energy**, by construction (0.371 / 0.687 kcal/mol, dominated by relaxation).
    DESIGN §9 item 3 needs splitting into exportability and re-minimization.
12. **`angles_instances` positional keying was a live silent-corruption bug**,
    not merely a fallback hazard: a permuted same-length list took the true
    error from 0.38 to 17.3 kcal/mol (butanol) and 1.97 to 67.0 (ccssco) while
    the *training* RMSE went **down**. Now guarded.
13. **The grids' instance list is the index-level set while zeroing is
    type-level** — 18 vs 27 on butanol, 9 vs 27 on butane. Benign in practice
    on these molecules (1.2e-03) only because the omitted instances are a
    symmetric methyl.
14. **DESIGN 5.1's "~0.03 kcal/mol" cost for `cv_tol = 0.05` understates the
    shipped cost by 3-8x** (+0.097 at `d=2`, +0.218 at `d=3` in `shared` mode).
15. **DESIGN §7's "5e-11"** is the rounding of its own printed baseline, not a
    residual; and **DESIGN 6.1's "nothing checks this yet"** is out of date.
16. **The invariant as written in DESIGN 6.1 and in my own brief is
    incomplete**: `FrcmodUpdate.zeroed_quartets` excludes the fitted quartets,
    so the comparison must be against the union with `fitted_quartets`.

### Not established

* **The gain in task 4 cannot be attributed to coupling specifically.** A joint
  random sample both sees the coupling *and* covers the torus; this experiment
  does not separate those, and the variance result suggests coverage does much
  of the work. A joint fit restricted to the scan lines would separate them.
* **DESIGN 5.2 option (i) is unverified at `d = 3`**, because the stopping rule
  never fires there. At `d=2` it holds, with a margin 3x thinner than the
  model the rule actually monitors.
* **The three position-constraint modes are still unmeasured** (§5g). This is
  the one brief item handed back unfinished.
* **MM-side hysteresis** (Agent A's 1.06 kcal/mol at `d=3`) is not testable
  from the grids, which have no path dependence by construction.
* **Generality.** Everything here rests on **three small acyclic molecules**,
  one of each `d`. No ring system, no charged species, no amide, no
  stereocentre, and `d = 4` is untouched. `nmax`/transferability (DESIGN 11.4)
  and the AIMNet2 unit bug (DESIGN 11.6) were out of scope.
* **The stored butanol `E_MM` and `geom_mm` are mutually inconsistent** by
  0.134 kcal/mol and I did not determine why. It does not affect the staged
  results, which re-evaluate `E_MM`, but it means the grids should ship their
  prmtop.

### Reproducing this report

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani_package/bin/python
$PY benchmarks/validation/v1_regression.py     --json reports/data/v1_regression.json
$PY benchmarks/validation/zeroing.py           --json reports/data/zeroing_audit.json
$PY benchmarks/validation/instance_keying.py   --json reports/data/instance_keying.json
$PY benchmarks/validation/convergence.py --molecule butanol --runs 20 --n-max 200 \
      --json reports/data/convergence_butanol.json
$PY benchmarks/validation/convergence.py --molecule ccssco  --runs 20 --n-max 300 \
      --json reports/data/convergence_ccssco.json
$PY benchmarks/validation/summarize_convergence.py --json reports/data/convergence_summary.json
$PY benchmarks/validation/joint_vs_separate.py --molecule butanol \
      --json reports/data/joint_vs_separate_butanol.json
$PY benchmarks/validation/joint_vs_separate.py --molecule ccssco --max-slices 200 \
      --json reports/data/joint_vs_separate_ccssco.json
$PY benchmarks/validation/stopping.py --molecule butanol --runs 10 --n-max 320 \
      --json reports/data/stopping_butanol.json
$PY benchmarks/validation/stopping.py --molecule ccssco  --runs 8  --n-max 360 \
      --json reports/data/stopping_ccssco.json
$PY benchmarks/validation/end_to_end.py --molecule butanol --n-heldout 150 \
      --json reports/data/end_to_end.json
$PY benchmarks/validation/audit.py             --json reports/data/audit.json
$PY benchmarks/validation/figures.py
$PY -m pytest tests/ -q          # 591 pass
```
