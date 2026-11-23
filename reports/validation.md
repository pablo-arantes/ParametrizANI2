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
