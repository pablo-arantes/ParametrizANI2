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
