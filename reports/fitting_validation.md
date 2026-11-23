# Fitting engine - validation report

**Agent B** (`parametrizani2/basis.py`, `parametrizani2/fitting.py`).
Last updated 2026-11-23. Environment:
`/Users/pabloarantes/miniforge3/envs/parametrizani_package/bin/python`,
NumPy 2.4.6, SciPy 1.17.1, ParametrizANI v1 1.0.0 installed.

```
$ python -m pytest tests/ -q
121 passed in 1.2 s
```

Every number below is produced by a test; run with `-s` to see them printed.

| test file | what it covers |
|---|---|
| `tests/test_basis.py` (28) | basis construction, duplicate detection, instance sums, ladders |
| `tests/test_numerics.py` (29) | issues 1-4, 10: collinearity, duplicates, numerics, periodic duplicates, weights |
| `tests/test_fitting.py` (43) | issues 5-9 + ground-truth recovery + no-silent-failure guards |
| `tests/test_v1_regression.py` (15) | the `d = 1` hard requirement |
| `tests/test_reference_surfaces.py` (6) | `ref_2d.dat`, `ref_3d.dat`, the real ANI-2x 1-D profile |

## Headline results

* **Exact recovery** of known parameters from noiseless synthetic surfaces:
  worst coefficient error **1e-14** at `d = 1, 2, 3` (target was 1e-10).
* **`d = 1` regression to v1: passed.** All six run RMSEs and all six run-6
  coefficients agree with the captured baseline to **5e-11**, and with the
  *live installed v1* to the same precision, on `qm.dat`+`mm.dat`, on
  `ani.dat` and on `ANI-2x_rotprof_8_9_10_15.dat`. The exported frcmod block
  is byte-identical to v1's.
* Every one of the ten issues is fixed, tested and documented below. Four
  findings that were **not** on the list are in [§11](#11-findings-not-on-the-list);
  the most important one is a sampling constraint (Nyquist) that limits which
  periodicities any given reference data set can determine at all.

---

## 1. Collinearity (one global constant + pure cos/sin columns)

**Verdict: the analysis is correct, but the diagnosis needs sharpening.**
`rotprof.py`'s *shipped* configuration is not numerically broken; it is
arbitrary, and it breaks the instant the `mult=0` term is switched on for more
than one dihedral.

Rank of `rotprof.py`'s design matrix, run sequence 7 (all seven terms), on a
30 deg grid (`test_legacy_rank_table`):

```
  d  mult0   ncol rank deficit  cond(scaled)
  1  first      7    7      0  1.1283e+01
  1  all        7    7      0  1.1283e+01
  1  none       6    6      0  4.9455e+00
  2  first     13   13      0  1.9854e+01
  2  all       14   13      1  1.0229e+17
  2  none      12   12      0  6.8881e+00
  3  first     19   19      0  2.8402e+01
  3  all       21   19      2  2.2931e+18
  3  none      18   18      0  8.3930e+00
```

* `mult0="all"` (a `mult=0` term on every dihedral) is **exactly singular**,
  with a rank deficit of **exactly `d - 1`**: every such column is the
  constant 2. Confirmed for `d = 2, 3`; `d = 1` is trivially fine.
* `mult0="first"` - what `rotprof.py` ships - is **full rank and well
  conditioned** (cond 11 to 28) on an adequate grid. So the asymmetry is a
  *modelling* defect (dihedral 1 arbitrarily owns the energy offset, and the
  fitted "offset" of dihedral 1 is not an offset of dihedral 1 at all), not a
  numerical one.
* `mult0="none"` (`rotprof_new.py`) is full rank, but then **no column can
  represent a constant**, so the energy offset is unfittable and the code has
  to shift energies by a minimum instead (issue 5).

Where the legacy basis does cost real conditioning is the actual n-D use
case - sparse random points rather than a grid
(`test_global_constant_basis_conditioning_on_sparse_random_points`,
`4*d*nmax` points):

```
   d   npts  cond(legacy mult0=first)  cond(global const + cos/sin)
   1    20                  17.3758                        3.9185
   2    40                  25.4277                        5.0216
   3    60                  40.5413                        5.3162
```

**Fix.** `TorsionBasis.fourier` builds **one** `const` column plus pure
`cos(n*phi)` / `sin(n*phi)` columns, two per periodicity per parameter set.
Full rank and cond < 10 up to `d = 3` on the default 15 deg grid
(`test_global_constant_basis_is_full_rank_for_all_d`), and `cond ~ 1.7-2.0`
on random points (see the recovery table in §5). A `periodicity <= 0` in the
Fourier basis now **raises**, because the constant is a single global column
by construction.

One extra observation on the singular configuration
(`test_rotprof_singular_configuration_splits_the_constant_arbitrarily`):
`rotprof.py` *detects* `det == 0` and falls back to `np.linalg.pinv` of the
normal equations. That fallback is **not** garbage - it is the minimum-norm
solution, and it agrees with our `lstsq` to **4e-15**. The problem is what
minimum-norm *means*: it splits the energy offset **exactly equally** between
the two collinear `mult=0` columns (both came out as `0.4460`), a number
chosen by the regulariser rather than by the data - and those are the numbers
that get exported. The fitted *curve* is unaffected (max difference 9e-15).
Our engine returns the same numbers but flags `rank_deficient=True` and names
the dependent column instead of writing one line into a log file.

## 2. Duplicate columns

**Verdict: CONFIRMED - a latent hazard, not a live bug, and it is
convention-specific.**

`test_shipped_rotprof_basis_has_no_live_duplicates` checks all seven run
sequences at `d = 1, 2, 3`: with `mult=[0,1,1,2,2,3,6]`,
`offsets=[0,0,120,0,120,0,0]` and `mult=0` on one dihedral only, **no two
analytically identical columns are ever activated**. The hazard would fire
the moment a `mult=3` or `mult=6` entry with `offset=120` were added.

The hazard is also specific to `rotprof.py`'s phase convention, and this is
worth stating precisely:

| convention | column | duplicate of `offset=0` when |
|---|---|---|
| `rotprof.py`: `cos(n*(phi - off))` | `cos(3*(phi-120)) = cos(3*phi - 360)` | `n*off` is a multiple of 360, i.e. **`off=120` at `n=3` or `n=6`** |
| AMBER / v1: `cos(n*phi - off)` | `cos(3*phi - 120)` is a genuine 120 deg phase shift | `off` itself is a multiple of 360 |

Measured (`test_duplicate_detection_rotprof_convention`,
`test_no_duplicate_under_amber_convention`): under the `rotprof` convention
the `n=3, off=120` column equals the `n=3, off=0` column to **4.4e-16** and
the two-column matrix has rank 1; under the AMBER convention the same pair
has rank 2.

**Fix.** `duplicate_column_pairs()` detects analytically identical columns
(including "any `mult=0` column is a constant, hence a duplicate of the
global constant and of every other `mult=0` column"), and
`TorsionBasis.legacy(...)` **raises** rather than building such a basis
unless `allow_duplicate_columns=True` is passed explicitly (used only by the
diagnostics and by one test that forces the failure and watches the rank
collapse to 1). In the default cos/sin basis the hazard cannot arise at all:
the 0/120 pair was only ever a clumsy spelling of a free phase, which is now
spelled as a cos/sin pair.

## 3. Numerics

**Fix.** `solve_lls()`: rows scaled by `sqrt(w)`, every column divided by its
2-norm, `np.linalg.lstsq` with an **explicit `rcond = 1e-10`** (recorded in
`FitSettings`), coefficients unscaled afterwards. `rank`, `condition_number`
(of the column-scaled matrix) and the labels of the dependent columns
(`scipy.linalg.qr(..., pivoting=True)`, pivots after `rank`) go into
`FitResult`. The hand-written Gauss-Jordan inverse of the normal equations is
gone.

* **Same answer where the old code was safe.**
  `test_matches_rotprof_gauss_jordan_on_well_conditioned_data` runs
  `rotprof.py`'s own `fit_dihedrals` on `ref_2d.dat`/`mm_2d.dat`:

  | run sequence | max abs coefficient difference | max curve difference | cond | rank |
  |---|---|---|---|---|
  | `(0,3)` | 6.7e-16 | 2.2e-15 | 4.57 | 3/3 |
  | `(0,1,2,3,5,6)` | 3.2e-15 | 1.9e-14 | 15.97 | 11/11 |

  With non-uniform random weights the agreement is the same (1e-8 bound,
  `test_matches_rotprof_with_nonuniform_weights`) - which also confirms that
  `rotprof.py` weights *correctly* (it applies `W` once, minimising
  `sum w r^2`); only v1 does not (issue 10).
* **Why the normal equations went.** `cond(A^T A) = cond(A)^2` exactly
  (`test_normal_equations_square_the_condition_number`).
* **Why the columns are scaled.** With columns of very different norms, an
  `rcond` applied to the *unscaled* matrix truncates columns that are merely
  small rather than dependent. Measured
  (`test_column_scaling_makes_rcond_meaningful`): `cond(A) = 1.4e6`,
  `rcond = 1e-6`; scaled gives rank 3/3 and a relative coefficient error of
  **4e-16**, unscaled gives rank 2/3 and an error of **1.0** (a term silently
  lost).
* **A scale bug in the old singularity test.** `m_gjpdiag` declares a matrix
  singular when `abs(pivot) < 1e-8` - an **absolute** threshold.
  `test_gauss_jordan_singularity_test_is_scale_dependent` takes the
  perfectly invertible `A^T A` of the 2-D fit (`cond < 1e4`), rescales the
  design matrix columns by `1e-6` (the normal equations by `1e-12`), and the
  identical fitting problem is now reported as singular. The replacement
  never compares an absolute pivot.
* `rcond` really does decide
  (`test_rcond_is_explicit_and_changes_rank_decisions`): two columns that
  differ by 1e-9 give rank 2 at `rcond=1e-12` and rank 1 at `rcond=1e-6`.

**No silent failures.** `solve_lls` raises on non-finite `A`, non-finite `y`,
shape mismatch, negative weights and all-zero weights; it warns (via
`warnings.warn(RuntimeWarning)`, `logger.warning` **and**
`FitResult.warnings`) on rank deficiency, on fewer points than parameters, on
a condition number above `cond_warn = 1e8`, and on a numerically zero column;
`FitSettings.on_rank_deficient="raise"` turns the first into an exception.
`preprocess` raises on non-finite energies or angles, `build_fit_data` raises
when no point is usable and counts every exclusion by reason, and `fit`
shouts when the selected model ends up with **no torsion terms at all**
(`test_a_model_with_no_terms_at_all_is_loud`) - the one way a fit could
otherwise succeed while fitting nothing.

## 4. Periodic duplicates

**Fix.** All angles are wrapped to `[-180, 180)` on entry to every design
matrix (`types.wrap_deg`, `+180 -> -180`), and `preprocess()` collapses points
whose **full wrapped angle vector** (all parameter sets, all instances) agrees
within `dedup_tol_deg = 1e-6`. `dedup_mode` is `first` (default, keep the
first of a group), `mean` (average their energies) or `off`.

Measured:

| data | raw points | after de-duplication |
|---|---|---|
| `ref_2d.dat` (13x13 at 30 deg) | 169 | **144** (25 dropped) |
| `ref_3d.dat` (7x7x7 at 60 deg) | 343 | **216** (127 dropped) |
| `ANI-2x_rotprof_8_9_10_15.dat` | 25 | **24** (1 dropped) |
| v1's `qm.dat` (0..360 by 30) | 13 | **12** (1 dropped) |

Note how large the 3-D effect is: 37% of `ref_3d.dat`'s points are periodic
copies, and the duplicated faces of the cube are weighted 2x, 4x and 8x
relative to the interior. `test_dedup_is_multidimensional` checks that a
duplicate is a duplicate of the whole `d`-vector, not of one angle.

v1's `qm.dat` is the clearest case of the bug it fixes: the file lists
`phi = 0` with `E = 0.0005` and `phi = 360` with `E = 0.0000`, i.e. the same
grid node twice with two different energies. De-duplication is **off** in
`basis="v1"` mode, because the regression has to reproduce v1 exactly
(`test_v1_mode_keeps_periodic_duplicates`).

## 5. Energy reference (and the unexportable constant)

**Fix.** Nothing is shifted. Absolute `E_ref` and `E_MM` go in, and the global
constant `c0` absorbs the offset:

```
E_fit = E_MM + c0 + sum_q sum_n [ a cos(n phi_q) + b sin(n phi_q) ]
```

`test_constant_absorbs_any_offset_and_nothing_else_moves`: adding 12345
kcal/mol to `E_ref` moves `c0` by exactly 12345 and leaves every other
coefficient and the RMSE unchanged to 1e-9.

**Why the moving minimum matters** (`test_moving_minimum_corrupts_the_v1_style_fit_but_not_ours`).
Truth `E = c0 + 3*(1 + cos(2 phi))`, sampled away from the bottom of the well,
then one point is added closer to it:

```
  v1 min-shift:        -48.5000 -> -49.9544   (moves by 1.4544 kcal/mol)
  v1 run-1 amplitude:    1.8000 ->   2.9634   (truth 3.0)
  ours (global const):   3.0000 ->   3.0000   (truth 3.0)
```

The shift v1 applies to the points it already had changes by 1.45 kcal/mol
when a single new point arrives, so the *target* of the fit changes
retroactively and a model without a free constant must absorb the difference
into its amplitudes. This is exactly the incremental-sampling loop of
ParametrizANI2, so min-shifting had to go.

**The consequence, stated loudly.** The exported AMBER energy is
`sum_q sum_n A (1 + cos(n phi - delta))`, whose constant part is `sum A`.
Therefore

```
E_fit - E_amber = c0 - sum(A) = const
```

`test_fit_minus_amber_is_a_constant`: with `c0 = -9.500000` and
`sum(PK) = 4.001090`, the difference is `-13.501090` kcal/mol at every point,
with a spread of **3.2e-14**. **The fitted constant is not exportable to any
force field** - a frcmod has no constant term (`periodicity = 0` is not a
legal AMBER torsion term), which is also why v1 silently dropped it (§7).
`to_frcmod()` therefore states the constant and the resulting offset in the
title line and logs it at warning level, and `rmse_relative()` is provided so
that **all** comparisons are made on relative energies. Every round-trip and
RMSE assertion in the test suite uses it.

## 6. Shared atom types (the default design mode)

**Fix.** A column group is always a **sum over the torsions mapped to that
parameter set**:

```
column_cos[m, q, n] = sum_{i in instances(q)} cos(n * phi_i(geom_m))
column_sin[m, q, n] = sum_{i in instances(q)} sin(n * phi_i(geom_m))
```

`design_mode="shared"` (default) uses every `TorsionInstance` with that
`quartet_key` and the angles measured on the relaxed geometry
(`SamplePoint.angles_instances`, selected by
`angle_source = mm` (default) `| ref | target`). `design_mode="nominal"` uses
only the driven dihedrals at their nominal angles, as v1 and `rotprof.py` do.
Both run through the same code path, so `nominal` is just `shared` restricted
to the driven torsions. `IDIVF = 1` is the companion default because the sum
over instances is explicit.

**Validation** (`test_shared_mode_recovers_per_instance_parameters`). Three
torsions share one quartet, rigidly offset (`phi`, `phi+100`, `phi-55`), and
the reference energy is the same series summed over all three:

```
  shared  rmse=4.8e-15  a3=1.2000000000 (truth 1.2)
  nominal rmse=5.7e-15  a3=1.0908267880 (truth 1.2)
  nominal parameters applied to all 3 instances: relative RMSE 1.3251 kcal/mol
```

This is the sharpest argument for the default: **`nominal` fits the surface
just as well** (the sum of rigidly offset instances is still a cos/sin pair in
the driven angle) **but its parameters are wrong**, and the error only appears
when the force field does what the force field does - apply them to every
instance of the quartet. 1.3 kcal/mol of pure parameterisation error that no
training RMSE would ever reveal.

When a shared torsion does *not* move rigidly - the realistic case, geometry
relaxation - `nominal` cannot even fit the surface
(`test_nominal_mode_cannot_fit_a_relaxing_instance`, extra instance at
`phi + 25*sin(2 phi)`): shared RMSE **2.4e-15**, nominal RMSE **0.60**
kcal/mol.

A symmetric methyl (`phi`, `phi+120`, `phi-120`) makes the `n = 1, 2, 4, 5`
columns **identically zero** - correct physics, since a symmetric rotor has
only 3-fold and 6-fold components - and the engine reports those columns and
sets their coefficients to exactly 0 rather than inventing a phase
(`test_symmetric_methyl_kills_odd_periodicities`).

## 7. Tied parameters

**Fix.** `DihedralSpec.quartet_key` (reversal invariant) keys the parameter
sets, so two fitted dihedrals with the same canonical quartet become **one**
column group whose column is the sum of their contributions - which is also
exactly what the additive torsion energy says.

`test_tied_dihedrals_are_one_parameter_set`: two driven dihedrals typed
`c3-c3-c3-oh` and `oh-c3-c3-c3` give

```
  tied: 1 parameter set, n_params=11 (untied would be 21), rmse=2.9e-15
```

so **the reported parameter count reflects the tying** (`1 + 2*5 = 11` rather
than `1 + 2*(2*5) = 21`), and the shared coefficients are recovered exactly.
The stored `atom_types` are canonicalised to the orientation that matches the
quartet key, so a tied pair spelled in opposite directions still exports one
consistent frcmod type string.

## 8. Model selection by cross-validation

**Fix.** `model_selection = "kfold"` (default, `k = 5`, shuffled,
`random_state = 0`), `"holdout"` (`holdout_frac = 0.2`) or `"fixed"`
(training RMSE, i.e. v1's criterion). The score is the weight-consistent
held-out RMSE `sqrt(sum(w r^2) / sum(w))`, which reduces to the plain RMSE at
uniform weights. A fold whose training set has fewer points than parameters
scores `inf`, so an underdetermined candidate can never be selected silently
(`test_cv_rejects_underdetermined_candidates`).

`test_cv_picks_a_smaller_term_set_than_training_rmse` (60 random points,
truth `1.5 cos(3 phi) - 0.5 sin(phi)`, noise `sigma = 0.35`):

```
  term set                train RMSE   5-fold CV RMSE
  (3,)                      0.47602      0.49817
  (1, 3)                    0.39580      0.43649
  (1, 2, 3)                 0.39535      0.45471
  (1, 2, 3, 4)              0.38718      0.46159
  (1, 2, 3, 4, 6)           0.35684      0.44142
  selected by fit(): (1, 3, 6), rmse_cv=0.40667, rmse_train=0.36187
```

Training RMSE decreases monotonically along the nested ladder, so selecting on
it **always** takes the largest model; CV does not.

**A design change I made after measuring.** The run-sequence idea - nested
term sets grown one term at a time - is kept and applied per parameter set,
but the *pre-ordered* ladder turned out to be a real trap: because the order
is fixed (`default_term_priority = (3, 1, 2, 4, 6)`), a periodicity that does
not help on its own blocks everything behind it. On a clean 3-fold profile
with an `n = 2` component, the rung `(3,) -> (1,3)` buys nothing, the climb
stops, and `n = 2` is never tried
(`test_ladder_search_can_stall_where_forward_stepwise_does_not`):

```
  ladder: terms=(3,)   cv=0.575813
  greedy: terms=(2, 3) cv=0.008358
```

So the default `term_search` is now **forward stepwise** (`"greedy"`): each
round tries adding every missing periodicity to every parameter set and
accepts the single best improvement, starting from the constant-only model
(no torsion correction), stopping when nothing improves the CV RMSE by more
than `cv_tol = 1e-4` kcal/mol. The pre-ordered climb is kept as
`term_search="ladder"` and the product of ladders as `"exhaustive"`; `"none"`
skips the search. Cost at `6*d*nmax` points (`_scratch` timing, not a test):

```
d=1 n=30  greedy 4.5 ms (15 candidates) | ladder 1.3 ms | exhaustive 1.6 ms
d=2 n=60  greedy 19 ms (41)             | ladder 2.5 ms | exhaustive 10 ms
d=3 n=90  greedy 78 ms (93)             | ladder 7.6 ms | exhaustive 197 ms
```

All three recover the true `(1,3)` per dihedral on that synthetic data; the
full-basis fit (`"none"`) is measurably worse in CV (0.056 vs 0.044 at
`d = 3`), which is the whole point of selecting.

## 9. Export to AMBER

**Fix.** `amber_terms_from_coefficients()` folds each cos/sin pair into one
term with **positive `PK`**: `A = hypot(a, b)`,
`delta = atan2(b, a)` in degrees (reported in `[0, 360)`), giving
`A cos(n phi - delta)` exactly (`test_amber_terms_fold_cos_sin_into_positive_pk`
checks the identity pointwise). `phase_mode="symmetric"` fits cos only, so
`PHASE` comes out as exactly 0 or 180 - the transferable option, 5 parameters
per quartet instead of 10 (`test_symmetric_phase_mode_gives_phases_of_0_or_180`).
`phase_mode="asymmetric"` (default) is the free phase that the Rotational
Profiler uses.

`frcmod_dihe_lines()` writes AMBER's convention: the atom-type field in the
first 11 characters (`A2,1X` x 4), then `IDIVF  PK  PHASE  PN`, with **`PN`
negative on every term of a type except the last**. `IDIVF` defaults to 1 and
`pk` is written as `A * IDIVF` so that AMBER's `PK/IDIVF` is the fitted
amplitude.

**Round trip** (`test_frcmod_round_trip`): the frcmod text is re-parsed and
re-evaluated with the AMBER functional form.

```
DIHE
c3-c3-c3-c3    1     1.3152946      8.746162    3.0
c3-c3-c3-oh    1     0.7211103    326.309932   -1.0
c3-c3-c3-oh    1     0.8062258      7.125016    3.0

relative RMSE(E_fit, E_frcmod) = 4.7e-08 kcal/mol (absolute offset 8.157369)
```

The only error is the decimal precision of the text itself; through the
`FitTerm` objects the round trip is exact (**4.8e-16** on the `ref_2d.dat`
fit). The absolute offset of 8.16 kcal/mol is the unexportable constant from
§5, which is why the assertion is on `rmse_relative`.

**The constant goes into nothing.** Said in the module docstring, in
`to_frcmod`'s docstring, in the frcmod title line it writes, and in a
`logger.warning` on every export.

## 10. Weights

**Fix.** `weight_mode="uniform"` (default), `"boltzmann"`
(`w = exp(-(E_ref - min E_ref)/kT)`, `kT = 0.593` kcal/mol at 298.15 K), plus
`energy_cap`, which **drops** points more than `X` kcal/mol above the minimum
and counts them in `FitResult.n_dropped`. The cap and the de-duplication run
*before* the weights, so the Boltzmann reference minimum is the minimum of the
surviving set. Weighted least squares multiplies rows by `sqrt(w)`
(`test_weighted_lls_uses_sqrt_w` also verifies directly that the result
minimises `sum w r^2`).

**v1's weighting: CONFIRMED wrong.** `DihedralOptimizer._fit_dihedral` does

```python
A[i, col] = (1.0 + math.cos(n_mult * phi_rad - offset_rad)) * weights[i]
b[i] = (ref_energies[i] - mm_energies[i]) * weights[i]
```

i.e. it multiplies rows by `w`, so it minimises `sum w^2 r^2`.
`test_v1_weighting_minimises_sum_w2_r2` pins this down numerically: fitting
the same basis with our `sqrt(w)` convention and weights `w**2` reproduces
v1's coefficients to 1e-8, while weights `w` do not (difference > 1e-3).
Harmless at uniform weights, wrong otherwise. `rotprof.py`, by contrast,
builds `A^T W A` with `W` applied once and is therefore **correct** - the bug
is v1's alone.

---

## The `d = 1` regression: PASSED

`tests/test_v1_regression.py`, `basis="v1"` /
`fit_v1_profile(..., max_terms=6)` on `examples/qm.dat` + `mm.dat`:

```
  run   RMSE (ours)      RMSE (v1)        |diff|
  1    15.1485146183   15.1485146183  3.283e-11
  2     0.9832011437    0.9832011437  3.669e-12
  3     0.9503921376    0.9503921376  1.960e-11
  4     0.9436546957    0.9436546957  2.747e-11
  5     0.9410542761    0.9410542761  3.303e-11
  6     0.9410509143    0.9410509143  1.352e-11
  run-6 coefficients:
         13.3994021651     13.3994021651  4.886e-11
         -0.0998976926     -0.0998976926  3.528e-11
         -0.0042753956     -0.0042753956  3.007e-11
        -13.9554717043    -13.9554717043  1.292e-11
          0.3725592957      0.3725592957  1.292e-11
         -0.1088336021     -0.1088336021  4.351e-11
  best RMSE 0.9410509142864782 (target 0.941050914286, diff 4.8e-13)
```

Agreement is **5e-11**, four orders tighter than the 1e-6 requirement. The
tests assert against both the captured baseline **and** the live installed
ParametrizANI v1 1.0.0 (`run_optimization` called directly), on three data
sets:

| data | agreement with the installed v1 |
|---|---|
| `examples/qm.dat` + `mm.dat` | all 6 RMSEs, all 6 coefficient vectors, `best_fit`, `ref_norm`, `mm_norm` |
| `examples/ani.dat` (E_MM = 0) | all 6 RMSEs (worst diff 1.1e-16), all 6 coefficient vectors |
| `ANI-2x_rotprof_8_9_10_15.dat` | all 6 RMSEs and `best_fit` |

`V1FitResult.frcmod_block_v1()` is **byte-identical** to v1's
`frcmod_params` string.

What `basis="v1"` reproduces on purpose: v1's term list and its six run
sequences, its `cos(n*phi - offset)` convention, its min-shifting
(`ref - min(ref)`, and `mm - min(mm)` only when `|min(mm)| > 1e-8`), its
`np.linalg.lstsq(..., rcond=None)` with no column scaling, its rows
multiplied by `w`, its periodic duplicates kept, and "largest term set wins"
(`best = max_terms - 1`, asserted for `max_terms = 1, 3, 6`). `fit()`
dispatches to it when `FitSettings(basis="v1")`, and refuses `d > 1` or
shared instances with a clear error.

### The phase-convention question: CONFIRMED

`test_the_two_phase_conventions_span_the_same_space`. v1 computes
`cos(n*phi - offset)`, `rotprof.py` computes `cos(n*(phi - offset))`; at
`n=2, offset=120` these are `cos(2phi - 120)` and `cos(2phi - 240)`. With
*both* members of a 0/120 pair active each pair spans
`{cos(n phi), sin(n phi)}`, so the fitted curve is identical (max difference
**2.2e-15**) while the coefficient split differs (max difference **1.6**).
And v1 **never activates its `mult=2, offset=120` term** (index 4 appears in
no v1 run sequence, only in `rotprof.py`'s seventh), so on v1's run sequences
the two conventions produce *literally the same columns* - asserted
column-by-column for all six sequences. That is what makes term-for-term
agreement possible, exactly as predicted.

### v1's two export behaviours: CONFIRMED, reported, not reproduced

1. **The `mult=0` coefficient never reaches the frcmod.**
   `_format_frcmod_params` skips `periodicity <= 0`, so of six fitted terms
   only five are written. On `qm.dat` the dropped coefficient is 13.399402,
   and because the `mult=0` basis function is `(1 + cos(0)) = 2`, the
   constant that never reaches the force field is
   **2 x 13.399402 = 26.7988 kcal/mol** (`test_v1_drops_the_mult0_coefficient_from_the_frcmod`).
   Physically harmless - it shifts every conformer equally - but it means
   v1's frcmod does not reproduce v1's `E_fit` except up to a constant, the
   same caveat as §5. ParametrizANI2 keeps the constant in `FitResult`, says
   it is unexportable, and never pretends otherwise.
2. **v1 writes negative `PK`** (`-0.0999`, `-13.9555`;
   `test_v1_writes_negative_pk_and_we_do_not`). Legal AMBER, but it hides the
   phase in a sign. Our export folds it in:
   `-13.9555 cos(2 phi - 0)` becomes `PK = 13.955472, PHASE = 180`, and
   `V1FitResult.as_fit_result()` reproduces v1's fitted curve to **7e-15**
   while emitting only positive `PK`.

---

## Ground-truth recovery

`test_exact_recovery_without_noise` - random points on the torus, a
non-trivial `E_MM` (a product of cosines, which the additive basis cannot
absorb), one global constant `c0 = -23.7`, `term_search="none"`:

| d | points | params | rank | cond | train RMSE | max coeff error | c0 error |
|---|---|---|---|---|---|---|---|
| 1 | 60 | 11 | 11 | 1.9865 | 1.1e-14 | **9.9e-15** | 7.1e-15 |
| 2 | 150 | 21 | 21 | 1.8538 | 6.5e-14 | **4.6e-14** | 2.8e-14 |
| 3 | 400 | 31 | 31 | 1.7280 | 2.7e-14 | **1.1e-14** | 1.8e-14 |

`test_recovery_with_noise` - the same truths with Gaussian noise
`sigma = 0.05` kcal/mol; the tolerance is `6 sigma sqrt(2/n)`, the
standard error of a Fourier coefficient:

| d | points | max coeff error | tolerance | train RMSE (vs sigma = 0.05) |
|---|---|---|---|---|
| 1 | 200 | 0.0133 | 0.0300 | 0.0490 |
| 2 | 400 | 0.0130 | 0.0212 | 0.0490 |
| 3 | 900 | 0.0047 | 0.0141 | 0.0509 |

Recovery is also exact on a 15 deg grid rather than random points
(`test_recovery_on_a_grid_as_well_as_random_points`).

## Reference surfaces

### `ref_2d.dat` vs `mm_2d.dat` (13x13 at 30 deg -> 144 unique points)

| fit | params | rank | train RMSE | 5-fold CV RMSE |
|---|---|---|---|---|
| default (forward stepwise + CV), terms `(2,4,6)` / `(1,2,3,4,6)` | 17 | 15 | **0.044602** | 0.052058 |
| full gaff basis, no term search | 21 | 19 | 0.044602 | 0.054100 |
| `phase_mode="symmetric"`, no term search | 11 | 11 | 0.044602 | **0.051280** |
| legacy `rotprof.py` basis (run 7, `mult0` on dihedral 1) | 13 | 13 | 0.082825 | - |
| no correction at all (`E_MM` alone, relative) | - | - | 0.658905 | - |

`c0 = 1.619553` kcal/mol in every case. Two things worth noting: this surface
is **purely cosine**, so the symmetric (transferable) basis reaches the same
training RMSE with 11 parameters instead of 21 and is the best model by CV;
and the legacy basis, with 13 parameters, is **1.9x worse** than our 11-
parameter symmetric fit, because its phases are frozen at 0 and 120 degrees
rather than free. The frcmod round trip on this fit is exact to 4.8e-16
(relative).

The rank of 15/17 and 19/21 is the `sin(6 phi)` aliasing of §11, reported by
the engine, not an error.

### `ref_3d.dat` vs `mm_3d.dat` (7x7x7 at 60 deg -> 216 unique points)

| fit | params | rank | train RMSE | CV RMSE |
|---|---|---|---|---|
| default, terms `(1,)` / `(1,)` / `(2,)` | 7 | 7 | **0.000027** | 0.000029 |
| full gaff basis, no term search | 31 | **16** | 0.000027 | 0.000030 |
| `periodicities=(1,2)`, no term search | 13 | 13 | 0.000027 | 0.000029 |
| no correction at all (`E_MM` alone, relative) | - | - | 1.186663 | - |

This synthetic surface is reproduced to 2.7e-5 kcal/mol by **7 parameters**,
and the model search finds them. The full basis is rank 16 of 31 - see §11.

### The real 1-D ANI-2x profile (`ANI-2x_rotprof_8_9_10_15.dat`, 24 unique points, `E_MM = 0`)

| fit | params | train RMSE | CV RMSE |
|---|---|---|---|
| ParametrizANI2 default, terms `(2,4,6)` | 7 | **0.120065** | 0.200240 |
| ParametrizANI2 full gaff basis | 11 | 0.117157 | 0.221920 |
| **v1** (its best run, 6 terms) | 6 | **0.595504** | - |

On a real profile the free-phase gaff basis is **5x more accurate than v1**
(0.120 vs 0.596 kcal/mol) with one more parameter, and CV prefers the
7-parameter model to the 11-parameter one. v1's run RMSEs barely move after
run 2 (0.602, 0.599, 0.596, 0.5955, 0.5955), i.e. its extra terms buy nothing
because the terms it adds have frozen phases and no `n = 4`.

---

## 11. Findings not on the list

**(a) Sampling, not the basis, decides which periodicities are
identifiable.** A grid of `N` nodes per turn cannot determine a periodicity
`n >= N/2`:

* at **30 deg** (12 nodes) `sin(6 phi) = 0` at every node, so the **phase** of
  the `n = 6` term is unidentifiable: the design matrix loses exactly one rank
  per parameter set (`test_thirty_degree_grid_cannot_determine_the_n6_phase`).
  This is exactly at Nyquist for `n = 6` (which needs more than `2*6 = 12`
  samples), and it is why `ref_2d.dat` fits come out rank 15/17.
* at **60 deg** (6 nodes) it is much worse: `cos(6 phi) = 1` (the n=6 cosine
  *is* the constant column), `sin(6 phi) = 0`, `sin(3 phi) = 0` and
  `cos(4 phi) = cos(2 phi)`. The identifiable dimension is
  `1 + d x {cos1, sin1, cos2, sin2, cos3} = 1 + 5d`, which for `d = 3` is
  **16** - precisely the measured rank of the 31-column fit
  (`test_ref_3d_sampling_cannot_support_the_full_gaff_basis`, which also
  checks that every one of the 15 dependent columns is named).

  This is a constraint on the **data**, not on the method, and it matters for
  the project: **DESIGN §5's 15 deg default grid (24 nodes) is the minimum
  that supports the gaff basis including `n = 6`**, and DESIGN §8's 20 deg
  ground-truth grid for the 3-D system (18 nodes) is also fine. A 30 deg grid
  would silently lose the `n = 6` phase.

**(b) Column scaling needs a zero-column guard.** Dividing a column by its
2-norm promotes a numerically empty column (norm 1e-15, from the aliasing
above) into a unit-norm column of pure rounding noise, which `lstsq` would
then happily assign a huge coefficient. `solve_lls` therefore treats any
column whose norm is below `col_zero_tol = 1e-12` times the largest column
norm as identically zero: coefficient exactly 0, reported in the warnings and
in `dependent_columns`. The exported term then degrades gracefully to a
0/180 phase instead of becoming arbitrary.

**(c) A pre-ordered nested ladder is a trap** - see §8. Measured stall:
CV RMSE 0.576 (ladder) vs 0.008 (forward stepwise) on a 3-fold profile with an
`n = 2` component. This is why the default search changed, and it is a
(small) deviation from DESIGN §3.8 as written.

**(d) `rotprof.py`'s singular fallback is reproducible, its split is not
meaningful** - see §1. Worth knowing because it means nobody looking at
`rotprof.py`'s output would have seen anything obviously wrong: the curve is
right, the RMSE is right, and only the exported parameters are arbitrary.

## Deviations from DESIGN.md §3 (for review)

1. **§3.8, model selection.** DESIGN says "nested term sets per parameter set
   (the run-sequence idea, kept, but per dihedral)". Implemented, but the
   default search is forward stepwise rather than a climb of a pre-ordered
   ladder, for the reason measured in §8/§11(c). The pre-ordered climb is
   still available (`term_search="ladder"`) and the nested-ladder helper
   (`nested_term_sequences`) is what `"ladder"` and `"exhaustive"` use. Say
   the word if you want the ladder back as the default.
2. **§3.1, "those duplicates are never actually activated".** Confirmed, with
   the refinement that the duplicate condition is convention-dependent
   (§2): under the AMBER convention that ParametrizANI2 and v1 use, an
   `offset = 120` column at `n = 3` is **not** a duplicate at all.
3. **§3.1/§3.2, "rotprof.py papers over this".** Confirmed as a modelling
   defect; the shipped configuration is *not* ill-conditioned on an adequate
   grid (cond 11-28), so the numerical argument for the rewrite rests on the
   sparse-sampling conditioning (cond 17 -> 4 at `d = 1`, 41 -> 5 at `d = 3`),
   on the squared condition number of the normal equations, and on the
   scale-dependent singularity test - not on the shipped grid case.
4. **§3.7, weights.** Confirmed for v1. Note that `rotprof.py` is **not**
   affected: it applies `W` once and minimises `sum w r^2` correctly.
5. **New `FitSettings` fields** (all additive, all defaulted, all documented
   in `types.py`): `rcond=1e-10`, `cond_warn=1e8`,
   `on_rank_deficient="warn"`, `term_search="greedy"`, `cv_tol=1e-4`,
   `term_priority=None`, `holdout_frac=0.2`, `dedup_mode="first"`,
   `export_pk_tol=1e-10`, `idivf=1`, `v1_max_terms=6`. New `FitResult`
   fields: `coefficients`, `column_labels`, `dependent_columns`, `fitted`,
   `rmse_train_weighted`, `n_dropped`, `selection_trace`. No existing field
   changed meaning.
6. **`FitResult.correction()`** (written by the coordinator) sums over
   parameter sets but not over torsion instances, so it is only correct in
   `nominal` mode. `fitting.amber_correction()` and
   `fitting.fitted_energies()` are the instance-aware versions and are what
   the tests and the export use. Suggest either documenting
   `correction()` as nominal-only or letting it sum over `axis=-1`.

## Scientific defaults, all explicit

| knob | default | where |
|---|---|---|
| basis / periodicities | `gaff` = `{1,2,3,4,6}` | `FitSettings.basis`, `basis.GAFF_PERIODICITIES` |
| phase mode | `asymmetric` (free phase, cos+sin) | `FitSettings.phase_mode` |
| global constant | on | `FitSettings.global_constant` |
| design mode / angle source | `shared` / `mm` | `FitSettings.design_mode`, `.angle_source` |
| weights | `uniform`; `kT = 0.593` kcal/mol if `boltzmann` | `FitSettings.weight_mode`, `.kT` |
| energy cap | none | `FitSettings.energy_cap` |
| `rcond` | `1e-10`, explicit, on the column-scaled matrix | `FitSettings.rcond` |
| zero-column tolerance | `1e-12` x largest column norm | `solve_lls(col_zero_tol=...)` |
| condition-number warning | `1e8` | `FitSettings.cond_warn` |
| rank deficiency | warn (optionally raise) | `FitSettings.on_rank_deficient` |
| de-duplication | `first`, tolerance `1e-6` deg | `FitSettings.dedup_mode`, `.dedup_tol_deg` |
| model selection | 5-fold CV, shuffled, `random_state = 0` | `FitSettings.model_selection`, `.n_folds`, `.random_state` |
| term search | forward stepwise, `cv_tol = 1e-4` kcal/mol | `FitSettings.term_search`, `.cv_tol` |
| ladder order (for `ladder`/`exhaustive`) | `(3, 1, 2, 4, 6)` | `basis.default_term_priority` |
| export | `PK >= 0`, `IDIVF = 1`, `pk_tol = 1e-10` | `FitSettings.idivf`, `.export_pk_tol` |
| v1 mode | `max_terms = 6`, largest run wins | `FitSettings.v1_max_terms` |
