# Phase 3 validation report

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
— it is `2*d*nmax`, on the nose. Matching the full-grid fit to 0.1 kcal/mol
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

**What this does not establish.** The gain cannot be attributed to the
coupling channels of DESIGN §1 specifically. A joint random sample differs
from `d` 1-D scans in two ways at once: it sees the coupling in `E_MM` and
relaxation, *and* it covers the torus instead of two lines through it. This
experiment does not separate those. The variance result (point 2) suggests
coverage is doing much of the work. Separating them would need a joint fit
restricted to the scan lines, which I did not run.

---

## 3. End-to-end check — **the export passes at 6e-05; the re-minimization does not, and cannot**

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
* **The export path is faithful to 6e-05 kcal/mol**, i.e. **800x inside** the
  0.05 kcal/mol target, on both molecules. Writing the frcmod, zeroing at the
  type level, running `tleap` and rebuilding the prmtop introduces essentially
  nothing. The `PN`-sign convention, the `IDIVF` bookkeeping and the explicit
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
2. **sibling-quartet zeroing — not a cause.** The export is faithful to 6e-05
   with the correct bookkeeping, and v1's own zeroing is self-consistent with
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
