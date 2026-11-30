# Auditor A — the fitting engine, independently re-implemented, and the export

*Authored by auditor A. Transcribed verbatim by the coordinator because the
subagent harness refused the agent's own file write ("Subagents should return
findings as text, not write report files"). Scripts and raw numbers were written
by the agent itself: `audit/A_mylib.py`, `audit/A{1,1b,2,2b,2c,3,4,4b,4c}_*.py`,
`audit/data/A*.json`, `audit/scratch/` (1.4 MB of frcmods/prmtops/tleap inputs).*

**Environment.** `/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python`,
cwd = repo root, `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2`,
`AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit`. Nothing installed.

**Method, and what was independent of what.**
`audit/A_mylib.py` is a from-scratch NumPy re-implementation of the model, the
two design modes, the column-scaled solver, the ridge, the 5-fold-CV greedy
term search and the AMBER export. It imports **nothing** from `parametrizani2`,
`benchmarks` or `tests` — it reads the committed `.npz` grids and the shipped
`*_instances.json` / `*.mol2` directly and measures its own dihedrals. The
type-level instance list was additionally re-derived from the shipped mol2 bond
graph and matches the shipped JSON as a set (up to a dihedral's reversal
symmetry) on all five molecules. For A4 the only package code used is the
**exporter under test** (`topology.update_frcmod`, plus
`fitting.constant_offset`/`to_frcmod` for the stated constant); everything that
*measures* is the agent's own — its own two-stage `tleap` inputs, OpenMM driven
straight through `openmm.app.AmberPrmtopFile`, ParmEd only to enumerate prmtop
torsion terms. All RMSEs mean-centred.

**Reproduction**
```bash
cd /Users/pabloarantes/Downloads/ParametrizANI2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2
export AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit
PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
$PY audit/A1_floors.py                 # five zeroing conventions, 5 molecules
$PY audit/A1b_row_order.py             # 10 row permutations x {raw, auto-ridge}
$PY audit/A2_collinearity_ridge.py     # cond, cancellation, ridge ladder, warnings
$PY audit/A2b_coefficients.py          # my coefficients vs fitting.fit
$PY audit/A2c_geometry_and_gradients.py
$PY audit/A3_v1_regression.py          # v1: 4 published cases + 25 stress probes
$PY audit/A4_export.py                 # frcmod -> tleap -> OpenMM, 6 cases
$PY audit/A4b_export_attribution.py    # where the export error comes from
$PY audit/A4c_like_for_like.py         # fitted vs GAFF2 at the SAME geometries
```
Seeds: CV folds `random_state=0` (package default) plus a 0/1/7/12345 sweep;
row permutations `default_rng(12345)`; held-out points `default_rng(20261130)`.

---

## 1. Claims table

| claim (quoted) | reported | mine | verdict |
|---|---|---|---|
| "default GAFF2 \| 0.0693 \| 0.7615 \| 2.6769 \| 1.9104 \| 1.1635" (S§4) | as quoted | 0.0693 / 0.7615 / 2.6769 / 1.9104 / 1.1635 | CONFIRMED |
| "**full-grid fit (the floor)** \| **0.0092** \| **0.2158** \| **1.5006** \| **0.7806** \| **0.6545**" (S§4) | as quoted | 0.0092 / 0.2158 / 1.5006 / 0.7806 / 0.6545 | CONFIRMED (energy-surface only; see P1) |
| "`nominal` floors 0.0171 / 0.2997 / 1.7546" (C§2) | as quoted | 0.01707 / 0.29969 / 1.75460 | CONFIRMED |
| five zeroing conventions, butane (C§2) | 0.0171/0.0054/0.0267/0.0112/0.0092 | 0.01707/0.00537/0.02669/0.01124/0.00915 | CONFIRMED |
| five zeroing conventions, butanol (C§2) | 0.2997/0.2253/0.3567/0.2722/0.2158 | 0.29969/0.22530/0.35666/0.27219/0.21584 | CONFIRMED |
| five zeroing conventions, ccssco (C§2) | 1.7546/1.5006/1.7546/1.5003/1.5006 | 1.75460/1.50062/1.75460/1.50029/1.50062 | CONFIRMED |
| "The rebuild improves the floor by **16-31%** under every one of the five zeroing conventions" at d=2 (C§2) | 16–31% | 15.8 / 30.8 / 15.8 / 25.4 / 30.0 % | CONFIRMED |
| "floor, butanol consistent/shared \| **0.2971** \| 0.2158" — the *old* single-start value (C§2) | 0.2971 | **0.3085** | NOT REPRODUCED (minor) |
| "index-level and type-level zeroing are **numerically the same** at d=3 (centred RMS **0.0008**, max 0.034)" (C§2) | 0.0008 / 0.034 | 0.00081 / 0.0344 | CONFIRMED |
| "Condition number **5.29e4** (butanol)" (S§0) | 5.29e4 | 5.291e4 | CONFIRMED |
| "and **9.17e5** (butane)" (S§0) | 9.17e5 | 9.169e5 | CONFIRMED |
| "against **1.03** for `nominal`" (S§0) | 1.03 | 1.015 / 1.034 / 1.059 | CONFIRMED |
| "`shared` 1.76e2 / 5.29e4 / 9.17e5 for butane / 1-butanol / CH3CH2SSCH2OH" (`types.py` `cond_warn` docstring) | as quoted | 9.17e5 / 5.29e4 / 1.76e2 — **butane and ccssco swapped** | NOT REPRODUCED |
| "`sum\|PK\| = 7,123.86` over 26 terms, `max\|PK\| = 1,632.96`" (S§0) | as quoted | 7123.86 / 26 terms / 1632.96 | CONFIRMED |
| "a total correction whose range over the grid is **6.83**" (S§0) | 6.83 | 6.832 | CONFIRMED |
| "…for a **7.10** kcal/mol correction range: **1,043x** cancellation" (C§3 row 10, DESIGN 3.8a) | 7.10 | 6.832 (and 7123.86/7.10 = 1003, inconsistent with the 1043 in the same sentence) | NOT REPRODUCED |
| "a **cancellation ratio of 1,043x**" (S§0) | 1043 | 1042.73 | CONFIRMED |
| "`shared` **850.7 / 1003.2 / 18.2**" (`types.py` `cancellation_warn` docstring) | as quoted | **991.0 / 1042.7 / 18.2** | NOT REPRODUCED (first two) |
| "`nominal`: 4.26 / 1.54 / **0.6x**" (S§0) | as quoted | 4.26 / 1.54 / 0.65 (butanol, **type**-level nominal) | CONFIRMED (see P5) |
| "ccssco `shared` warned at 18.2x" (S§0) | 18.2 | 18.24 | CONFIRMED |
| "**Both are formally full rank**" (S§0) | stated | rank = n_cols: 19/19, 53/53, 41/41 | CONFIRMED |
| "`FitResult.warnings` is empty" at `cond_warn = 1.0e8` (S§0) | empty | 0 warnings on all three with `cond_warn=1e8` + cancellation checks off | CONFIRMED |
| "Verified to fire on exactly the right cases — all three `nominal` clean, ccssco `shared` warned at 18.2x, butane and 1-butanol escalated to NOT INTEGRABLE" (S§0) | stated | `nominal` 0.54/0.66/0.75/0.65/0.43 (clean); `shared` 991/1043/18.2/11.7/1068 → severe/severe/warn/warn/severe; exact warning texts observed | CONFIRMED |
| "the nine torsions hold those offsets to **1.17-3.85 deg sd**" (butanol C3-C4) (S§0) | 1.17–3.85 | **1.17–3.85** deg | CONFIRMED |
| "a 201 kcal/mol/A torsion force" (S§0) | ~201 | max atomic \|ΔF\| from the exported correction **233.9** kcal/mol/Å (butanol raw, 60 seeded nodes) vs 4.7 for the zeroed FF | CONFIRMED |
| auto-ridge butane "**0.0170** \| 1e-7 \| 9.39" (S§0) | as quoted | 0.016990, λ=1e-7, 9.395 | CONFIRMED |
| auto-ridge butanol "**0.2677** \| 1e-4 \| 4.94" (S§0) | as quoted | 0.267741, λ=1e-4, 4.944 | CONFIRMED |
| auto-ridge ccssco "**1.6886** \| 1e-3 \| 3.23" (S§0) | as quoted | 1.688574, λ=1e-3, 3.229 | CONFIRMED |
| "the smallest lambda … is 1e-6 for butane"; "butane 0.0178 vs 0.0171" (`types.py` `ridge_auto`) | 1e-6 / 0.0178 | λ=1e-7 → 0.0170 is what is selected (1e-6 → 0.0178); docstring and S§0 contradict each other | NOT REPRODUCED |
| "It **dominates `nominal` on two of three molecules and ties on the third**" (S§0) | stated | true as written, but `nominal` there is *index*-level while `shared` is type-level; like-for-like it dominates 3/3, and over 10 row permutations butane's ridged fit averages **0.0216 ± 0.0073** vs `nominal` 0.0171 | CONFIRMED BUT MISLEADING |
| "Is the λ ladder deterministic and seed-independent?" (brief) | implied yes | deterministic given the term sets (bit-identical over repeats); **not** row-order independent: λ ∈ {0,1e-8,1e-7,1e-6,1e-5} for butane (**2/10 no ridge**), {0,1e-5,1e-4} acetanilide (**4/10 none**), {1e-6,1e-5} glycol; stable only butanol/ccssco | NOT REPRODUCED |
| "`d = 1` backward compatibility: **exact.** 1.8e-15 worst case on the fitted coefficients" (S§5) | 1.8e-15 | coefficients agree **exactly 0.0** vs `fit_v1_profile` and vs the live installed v1 on all four data sets; worst derived delta 7.8e-16 | CONFIRMED |
| best RMSE 0.941050914286 / 0.594878937532 / 0.595504058215 / 0.447354346783 (V§1) | as quoted | identical to 1.9e-13…4.8e-13 (all 12 printed decimals) | CONFIRMED |
| the four per-run RMSE sequences (V§1) | as quoted | reproduce to **all 10 printed decimals** (max 4.4e-11 = printed rounding) | CONFIRMED |
| "max \|column difference\| … **exactly 0.0**; index 4 … max \|diff\| 1.5; `terms_never_activated == [4]`" (V§1) | as quoted | 0.0 over activated terms; term 4 = 1.5000000000000009; never-activated = [4] | CONFIRMED |
| "exact at machine precision" as the whole truth (brief) | — | 0.0 over 25 adversarial probes (see §5). One divergence: float32 arrays handed straight to live v1 → **5.0e-07** coefficient difference | CONFIRMED BUT MISLEADING (scope) |
| "**The force-field export is faithful to 6e-05 kcal/mol** — 800x inside the 0.05 target" (S§5) | 6e-05, 800x | butanol raw (the reference config) **1.27e-03**; butane 1.32e-03; ccssco 3.1e-04; butanol+ridge 7.1e-04; my own 120-node sparse fit 5.8e-04. ~40x inside the target, not 800x | CONFIRMED BUT MISLEADING |
| "`E_fit` and the exported AMBER energy differ by a pure constant (**1e-11**)" (S§5) | 1e-11 | analytic folding 2.9e-11 / 2.3e-10 / 8.2e-10; through the written frcmod + tleap + OpenMM at 30 held-out points (seed 20261130) sd **7.0e-04**, max dev **1.14e-03** | CONFIRMED (analytic step) BUT MISLEADING |
| "that accuracy **survives export** (0.2381 on the rebuilt prmtop)" (S§0) | 0.2381 | **0.23809** on my own tleap-rebuilt prmtop, 576 nodes | CONFIRMED |
| the same for butane / ccssco (not published) | — | butane **0.0092 → 0.0501** (5.4x worse); ccssco 1.5006 → **1.5006** | new |
| "export loss: analytic fit vs single point on the rebuilt prmtop, 576 nodes = **0.1260**" (F item9) | 0.1260, called export loss | 0.1260 reproduced exactly — but it is **not** export loss (1.3e-3); it is the stored `e_mm` | CONFIRMED BUT MISLEADING |
| "`to_frcmod` unexportable constant, butane shared \| 6.1416 \| **3.6797**" (C§2) | 3.6797 | value comes from a `tests/` fixture I may not execute → NOT CHECKABLE HERE. **Formula** `c0 − Σ_q n_q Σ_n PK/IDIVF` CONFIRMED: `constant_offset` = my independent value to <1e-9 on six fits; the one-instance version understates by 9,667 kcal/mol on butanol | NOT CHECKABLE (value) / CONFIRMED (formula) |
| "is the export faithful for the **ridge-regularised** fit too?" (brief) | — | yes, and *more* faithful: 7.1e-04 (butanol), 3.3e-04 (butane), 3.5e-04 (ccssco) | CONFIRMED |
| "The type-level zeroing invariant holds per torsion term" (S§5) | holds | ParmEd audit of my rebuilt prmtops: all 27 / 27 / 7 instances on the fitted central type bonds present, and in the all-zero variant **every** one has PK = 0 — no `X -c3-c3-X ` GAFF term leaks | CONFIRMED |
| "my coefficients agree with the package's" (brief A1) | — | `max\|Δcoeff\| = 0.0`, `max\|ΔPK\| = 0.0`, `max\|ΔPHASE\| = 0.0`, `ΔRMSE ≤ 6.4e-13` on all five molecules, raw and `ridge_auto` | CONFIRMED |

---

## 2. A1 — the fit, re-derived

The from-scratch fitter reproduces the package's engine **exactly** (fully
consistent `shared`, all five molecules, with and without the auto ridge):

| | max\|Δcoeff\| | max\|ΔPK\| | max\|ΔPHASE\| | ΔRMSE | λ mine/theirs |
|---|---|---|---|---|---|
| butane | 0.0 | 0.0 | 0.0 | 6.4e-13 | 0/0 and 1e-7/1e-7 |
| butanol | 0.0 | 0.0 | 0.0 | 2.2e-13 | 0/0 and 1e-4/1e-4 |
| ccssco | 0.0 | 0.0 | 0.0 | 2.2e-16 | 0/0 and 1e-3/1e-3 |
| acetanilide | 0.0 | 0.0 | 0.0 | 4.6e-15 | 0/0 and 1e-5/1e-5 |
| glycol | 0.0 | 0.0 | 0.0 | 1.2e-14 | 0/0 and 1e-6/1e-6 |

So the engine does what the code says; every published floor, GAFF2 baseline
and zeroing convention reproduces to four decimals from an independent
implementation. The committed `butanol_fitted.frcmod` (max PK 1632.9586, 26
terms, ΣPK 7123.86) is also exactly what the independent fitter produces, which
confirms the shipped export is the fit the reports describe.

Two small non-reproductions: the *old* single-start butanol `consistent/shared`
floor (quoted 0.2971, mine 0.3085 — so the stated improvement is 30.0%, not
27.4%); and `loader.load_ground_truth`'s docstring calling the index-vs-type
`E_MM` difference "a target-dependent 0.10 kcal/mol mean-centred RMS" for
butanol — 0.1089 is the *mean*, the mean-centred RMS is **0.2147** (the
sidecar's own metadata agrees with me).

---

## 3. A2 — collinearity, cancellation, the ridge

All of §0's structure reproduces from independent linear algebra: cond 9.169e5 /
5.291e4 / 1.759e2 (`shared`) against 1.015 / 1.034 / 1.059 (`nominal`); both
near-collinear fits **formally full rank**; `FitResult.warnings` **empty** at
`cond_warn=1e8`; ΣPK 7123.86, maxPK 1632.96, range 6.832, ratio 1042.73;
butanol's C3-C4 substituent offsets 1.17–3.85 deg sd from a multiple of 120 deg
(butane 2.03–3.08, ccssco 1.00–1.54, glycol 0.85–2.39); the ridge ladder
0.0170@1e-7 / 0.2677@1e-4 / 1.6886@1e-3 with ratios 9.39 / 4.94 / 3.23.

The "gradients were never fitted" claim is confirmed *in Cartesian forces*,
which is stronger than §0's estimate: the exported torsion correction
contributes up to **233.9 kcal/mol/Å** of atomic force (butanol, unregularised,
60 seeded nodes) where the zeroed force field carries at most 4.7. The ridge
reduces it to 50.0 — a 4.7x reduction, not an elimination; ccssco raw reaches
204 kcal/mol/Å despite a ratio of only 18.2, so force magnitude is **not**
well predicted by the cancellation ratio.

---

## 4. A4 — the export, measured outside the package

Two prmtops per case, built with the agent's own two-stage `tleap` script
(`source leaprc.gaff2`; `loadmol2` the shipped mol2 with its fixed AM1-BCC
charges; `loadamberparams`; `saveoff`/`loadoff`; `saveamberparm`): one with the
fitted frcmod, one with the same seven quartets at `PK = 0`. The second is the
force field whose energy `E_MM` is supposed to be, so
`E_flat + c0 + fitted_correction` can be compared with the fitted prmtop
**without ever trusting the grid's stored `e_mm`**. OpenMM Reference platform,
`NoCutoff`, no constraints, at the stored `geom_mm`.

### 4.1 The exported file implements the fitted series — to 1e-3, not 6e-05

| case | Σ\|PK\| | prmtop − analytic series, max dev from mean | due to the frcmod's 4-decimal text | residual |
|---|---|---|---|---|
| butanol raw (reference config) | 7123.86 | **1.27e-03** | 1.27e-03 | 5.4e-05 |
| butanol + auto ridge (what ships) | 32.86 | **7.1e-04** | 7.0e-04 | 1.3e-05 |
| butane raw | 3114.86 | **1.32e-03** | 1.32e-03 | 2.2e-05 |
| ccssco raw | 291.74 | **3.1e-04** | 3.2e-04 | 4.0e-05 |
| a 120-node sparse fit (V§3's protocol) | 56.09 | **5.8e-04** | 5.5e-04 | 5.4e-05 |

The entire error is text precision: `DEFAULT_PK_DECIMALS =
DEFAULT_PHASE_DECIMALS = 4` in `topology.py` against `max|PK| = 1632.9586` — a
1e-4-deg phase rounding on a 1633 kcal/mol amplitude is already ~3e-3.
Re-evaluating the series from the values **as written in the file** matches the
prmtop to 1.3e-05–5.4e-05 (float32-geometry level). So the path is sound; 6e-05
is a property of one fit's unusually small amplitudes, and the "800x" margin is
~40x for what ships. (Note `fitting.frcmod_dihe_lines` already writes 7 PK
decimals; `topology.format_dihe_line`, the path that ships, writes 4.)

The analytic step *is* a pure constant as designed: fitted
`c0 + Σa cos + b sin` minus exported `Σ(PK/IDIVF)(1+cos(nφ−PHASE))` is constant
to 2.9e-11 (butane), 2.3e-10 (butanol), 8.2e-10 (ccssco).

### 4.2 The accuracy claim reproduces for butanol and fails for butane

| | GAFF2 as published | GAFF2 single point at `geom_mm` | fitted, analytic ("the floor") | fitted, on the rebuilt prmtop |
|---|---|---|---|---|
| butane | 0.0693 | 0.0816 | 0.0092 | **0.0501** |
| butanol | 0.7615 | 0.7746 | 0.2158 | **0.2381** |
| ccssco | 2.6769 | 2.7170 | 1.5006 | **1.5006** |
| butane + ridge | — | 0.0816 | 0.0170 | 0.0513 |
| butanol + ridge | — | 0.7746 | 0.2677 | 0.2728 |
| ccssco + ridge | — | 2.7170 | 1.6886 | 1.6886 |

0.2381 reproduces exactly. But the published butane floor 0.0092 is **5.4x
better than the force field built from it**, and like-for-like (both force
fields built the same way, same geometries) butane goes 0.0816 → 0.0501, a
factor **1.63**, not the 7.5 that 0.0693 → 0.0092 implies. butanol survives
(3.25x vs the published 3.53x); ccssco survives exactly.

### 4.3 Why: the "fully consistent" configuration is geometry-inconsistent

Not export loss. The reference `shared` configuration pairs (a) `E_MM` from
`<name>_emm_typelevel.npz`, whose own metadata records `started_from: geom_mm`
— it **re-minimised** under type-level zeroing and the resulting geometry **is
not stored** — with (b) design-matrix angles measured on `geom_mm`, the
*index*-level restrained minimum, the only geometry the grids ship.

| | driven angle shift mean/max | instance shift max | stored `e_mm` − force field at `geom_mm` |
|---|---|---|---|
| butane | 0.044 / 0.153 deg | 0.76 deg | sd **0.0494**, max dev 0.111 |
| butanol | 0.060 / 0.875 deg | 1.82 deg | sd **0.1260**, max dev 0.719 |
| ccssco | 0.002 / 0.067 deg | 0.13 deg | sd **0.00082**, max dev 0.034 |

Monotone in the displacement, with the mean sign negative (a re-minimised value
must be lower). For butane the scoring target carries **5.4x more error than
the floor it is used to measure**; for butanol 0.126 against a 0.2158 floor
(58%); ccssco is clean. (The grids' own sidecars confirm 27 / 27 / 7 zeroed
terms, matching what the rebuilt prmtops contain.)

---

## 5. A3 — the `d = 1` v1 regression

The strongest claim in the project, and it holds. The independent re-derivation
agrees with `parametrizani2.fitting.fit_v1_profile` **bit-identically (0.0)** in
every coefficient and every per-run RMSE on all four published data sets, and
with the live installed v1 to ≤ 2.2e-16. The four best RMSEs reproduce to all 12
printed decimals, the per-run sequences to all 10; the frozen baseline JSON
agrees to 2.2e-16. The phase-convention claim holds exactly: term index 4
(`mult=2, offset=120`) is the only one whose columns differ between the AMBER and
`rotprof` conventions (1.5000000000000009) and the only one no run sequence
activates.

Then 25 inputs outside those four cases: `max_terms` 1–6; `e_mm` shifted +5 and
−17.3; `min(mm)` exactly 0, +1e-9 (just below `SMALL_REAL`) and +1e-7 (just
above); every row duplicated; angles reversed, shuffled, +360, −720 on half the
rows; a linear weight ramp; Boltzmann weights; three distinct angles with six
terms (rank-deficient); two points; a constant reference profile; `e_mm=None`
versus explicit zeros. `fit_v1_profile` is **0.0** against the re-derivation in
all 25 and ≤ 7.8e-16 against live v1.

One genuine divergence: float32 numpy arrays handed straight to the live v1 keep
float32 through its Python `min()`/list arithmetic, and its coefficients differ
from `fit_v1_profile`'s (which promotes to float64) by **5.0e-07** — only 2x
inside the declared 1e-6 tolerance. `parametrizani2` is the more correct one.
Error handling also diverges in `parametrizani2`'s favour (NaN → raises vs
`rmse=nan`; `max_terms=0` → clean `ValueError` vs `IndexError`).

Minor wording: S§5 says "1.8e-15 worst case **on the fitted coefficients**". The
coefficients agree at exactly 0.0; 1.8e-15 is in the fitted *curve*, as V§1
itself says.

---

## 6. Problems, with severity

**P1 — the published floors are scored against an `E_MM` no force field
produces. Blocks publication for the butane row and for the word "consistent";
should fix elsewhere.** The configuration the project calls "the fully
consistent `shared` configuration" (S§4, S§0; `gtfit.consistent_full_grid_fit`)
is geometry-inconsistent: the type-level `E_MM` was computed at a re-minimised
geometry the grids do not ship, while the design matrix uses `geom_mm`. Target
error sd 0.0494 (butane) / 0.1260 (butanol) / 0.00082 (ccssco). For butane that
is **5.4x the floor being measured**, and the exported force field reaches
0.0501 where the report publishes 0.0092 and an "improvement delivered" of 0.060
(really 0.031 like-for-like). S§4's own blockquote — "the reference carried more
target-dependent error than the quantity it was measuring, so those floors
bounded nothing" — applies again, unreported. Affects claims 10.2, 2.3, S§4's
improvement row and S§0's headline 0.2158.
Repro: `$PY audit/A4c_like_for_like.py`; `$PY audit/A4_export.py butanol:raw`
(field `stored_emm_minus_flat_prmtop`).

**P2 — "faithful to 6e-05 kcal/mol, 800x inside the 0.05 target" does not
describe what ships. Should fix.** Measured 1.27e-03 (butanol reference) and
1.32e-03 (butane) — 21x the published number, ~40x inside the target rather than
800x. Cause: `DEFAULT_PK_DECIMALS = DEFAULT_PHASE_DECIMALS = 4` against
`max|PK| = 1633`. The conclusion ("the export works") stands; the number is a
property of one sparse small-amplitude fit and the margin is overstated 20x.
Repro: `$PY audit/A4b_export_attribution.py`.

**P3 — the automatic ridge's λ is set by row order, not by the data. Should
fix.** Over 10 row permutations (seed 12345): butanol 1e-4 in 10/10 and ccssco
1e-3 in 10/10, but **butane {0, 1e-8, 1e-7, 1e-6, 1e-5} with 2/10 getting no
penalty at all**, **acetanilide {0, 1e-5, 1e-4} with 4/10 none**, glycol
{1e-6, 1e-5}. The mechanism (`_fold_indices` keys folds on row position) is
documented for the *floors* (S§4 qualification (b)) but its consequence for the
regularisation — the project's answer to "the reference force field is not
integrable" — is not. In the λ=0 cases the unregularised fit happens to sit just
under the 10.0 threshold (ratios 5.6–9.7), so integrability is not violated, but
the shipped parameters and accuracy move: butane's ridged full-grid RMSE is
0.0216 ± 0.0073 over permutations against `nominal`'s 0.0171, so the published
"ties on the third molecule" (0.0170 vs 0.0171) is a property of
`random_state = 0`. Related: acetanilide clears the threshold by only 3–7% in 5
of 10 permutations (9.0–9.7 vs 10.0) and butane's shipped ridged fit sits at
9.39 — the two-tier thresholds are being cleared marginally.
Repro: `$PY audit/A1b_row_order.py`.

**P4 — shipped docstrings contradict the reports and the measurements. Minor.**
`types.py` `cond_warn`: `shared` condition numbers listed "1.76e2 / 5.29e4 /
9.17e5 for butane / 1-butanol / CH3CH2SSCH2OH" — butane and ccssco **swapped**
(measured 9.17e5 / 5.29e4 / 1.76e2). `types.py` `cancellation_warn`: `shared`
ratios "850.7 / 1003.2 / 18.2" against measured **991.0 / 1042.7 / 18.2**.
`types.py` `ridge_auto`: says the smallest sufficient λ for butane is 1e-6
giving 0.0178; `ridge_auto` actually selects 1e-7 giving 0.0170 (what S§0
prints). `CHANGES_PRE_AUDIT` §3 row 10 and DESIGN 3.8a print the butanol
correction range as **7.10** where it is **6.832** — and 7123.86/7.10 = 1003,
inconsistent with the 1,043 in the same sentence (coordinator finding 11.3b;
6.83 is the correct value).
Repro: `$PY audit/A1_floors.py`.

**P5 — SUMMARY §0 mixes zeroing conventions inside one table. Minor.** The
`nominal` column of the §0 ridge table (0.0171 / 0.2997 / 1.7546) is
**index**-level while the `shared` column is type-level, and §0's `nominal`
cancellation triple (4.26 / 1.54 / 0.6) is **type**-level. An exported `nominal`
frcmod zeroes at the type level too, so the like-for-like `nominal` floors are
0.0267 / 0.3567 / 1.7546, against which the ridged `shared` fit wins 3/3 rather
than 2/3 + a tie. The published claim is *understated* but not like-for-like as
written.

**P6 — one 0.126 kcal/mol quantity carries two different wrong explanations.
Minor.** `reports/changes/item9_md_populations.md` calls it "export loss" and
uses it to argue the export is faithful; `reports/data/end_to_end.json` calls it
`benchmark_float32_storage_artefact` (0.1343) and blames non-reproducible
AM1-BCC charges. It reproduces at 0.126 using the shipped mol2's **fixed**
charges, and its magnitude tracks the unstored type-level geometry (P1). The
actual export loss is 1.3e-3.

**P7 — "exact at machine precision" has an input class where it is not. Minor.**
float32 arrays handed straight to live v1 give a 5.0e-07 coefficient divergence
from `fit_v1_profile` (the correct one) — inside the stated 1e-6 tolerance by
2x. Worth a sentence in V§1's scope.

**P8 — the §0 mechanism statement does not generalise. Minor.** "every torsion
is the *same* dihedral shifted by the substituent angle — a multiple of ~120 deg
in the tetrahedral limit" holds for butane/butanol/ccssco/glycol (≤ 4.3 deg sd)
and is **false for acetanilide** (19.6–58.1 deg sd about its two sp2/amide
bonds), which nevertheless shows 11.7x cancellation. The near-collinearity has
at least one cause §0 does not name.

**P9 — chemically equivalent hydrogens swap labels between grid nodes. Minor
(benign, recorded).** On the multi-start grids the stored angle of a *fixed*
torsion quartet jumps by ±240 deg because the labelled positions of two
equivalent hydrogens exchange (butanol's `φ(0,1,2,10)` is +58 deg at most nodes
and −59 at others while `φ(0,1,2,3)` is pinned at −180). Harmless for the
`shared` design matrix — swapped instances always share a quartet key, so the
summed column is invariant, and the fit is verified unaffected — but any
per-instance diagnostic tracking one quartet across nodes sees a discontinuity.
Not traced to the generator.

---

## 7. What could not be checked

* **The exact 3.6797 / 6.1416 `to_frcmod` constants** (claim 2.5) — they come
  from a synthetic `tests/` fixture the auditor may not execute and could not
  reconstruct. The formula was verified instead.
* **`zero_wildcards=False` leaking 1.100 kcal/mol on 26 of 27 butane terms**
  (claim 2.7) — outside this brief; only the opposite direction was verified
  (with the shipped `zero_wildcards=True` and an empty baseline frcmod, no
  residual wildcard reaches the prmtop). Auditor B confirmed the 1.100 figure.
* **The re-minimisation numbers 0.37 / 0.69** (claim 2.4) — needs a restrained
  re-minimisation under the new parameters; not run.
* **The v1 AIMNet2 ~27x unit bug** (claim 1.8) — needs a model file that is not
  here.
* **Whether the reference noise floors (<1e-07, 0.1248) are right** — auditor
  C's brief; the grids were used as given.
* **201 kcal/mol/Å as stated** — a Cartesian force was measured (233.9 max over
  60 seeded nodes), which supports the magnitude, but §0's composite estimate
  was not reconstructed step by step.
* **Any MD behaviour** — single points, energies and forces only.

---

## 8. Summary

1. The fitting engine is sound: an independent NumPy re-implementation
   reproduces every coefficient **bit-identically** and every published floor,
   GAFF2 baseline and zeroing convention to four decimals on five molecules.
2. The §0 collinearity story reproduces in full (cond 9.17e5 / 5.29e4, formally
   full rank, ΣPK 7123.86, range 6.83, ratio 1043x, 1.17–3.85 deg offsets) and
   "gradients were never fitted" is confirmed in Cartesian forces: 234 vs 4.7
   kcal/mol/Å.
3. The ridge results reproduce exactly (0.0170 / 0.2677 / 1.6886).
4. **But the selected λ is row-order dependent on three of five molecules**, with
   no penalty applied at all in 2/10 (butane) and 4/10 (acetanilide)
   permutations; butane's "tie with `nominal`" holds only at `random_state=0`.
5. The v1 `d = 1` regression is the project's strongest claim: exact (0.0)
   against the re-derivation and the live v1 on all four data sets **and** on 25
   adversarial inputs. Only float32 input breaks it, by 5e-7.
6. "Export faithful to 6e-05, 800x inside target" does **not** describe what
   ships: the reference configuration is 1.3e-03 (~40x inside), entirely from
   writing PK/PHASE with 4 decimals.
7. "`E_fit` and the exported energy differ by a pure constant (1e-11)" is true
   of the analytic folding only; through the written file it is sd 7e-04.
8. "0.2381 on the rebuilt prmtop" reproduces **exactly** — but the 0.2158 →
   0.2381 gap is not export loss, it is the grid's stored `E_MM`.
9. **Worst finding:** the "fully consistent `shared`" floors are scored against
   an `E_MM` computed at a geometry the grids do not ship. For butane that
   target error (0.049) is 5.4x the published floor (0.0092), and the exported
   force field reaches 0.0501 — a 1.63x improvement on GAFF2 like-for-like,
   not 7.5x.
10. Net: the engine and the v1 path are publishable as claimed; the butane floor
    row, the 6e-05 export figure and the ridge's determinism are not.
