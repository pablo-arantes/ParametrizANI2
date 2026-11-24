# Item 4 — was joint vs separate a fair comparison?

**Status of the numbers.** Measured against the **single-start** ground-truth
grids at `butanol 60e979bd4e3f4ff5…` (576 nodes) and
`ccssco e53cbd1c08bca89c…` (5,832 nodes), with the grids' **index-level**
`E_MM` (`e_mm`). Agent H is rebuilding the grids multi-start and adding a
type-level `E_MM`; every RMSE below must then be regenerated. Both the grid
root and the `E_MM` variant are single parameters (`--root`, `--e-mm-field`),
the grid SHA256 and `E_MM` field are stamped in each JSON, and a scan file
generated on one `E_MM` cannot be scored against the other — the comparison
raises rather than silently mixing force fields. Regeneration is the command
block in §9.

The **coupling-versus-coverage decomposition in §3 is a within-grid
comparison** (the same training points, only the fitting changed), so it is
far more robust to reference quality than the absolute RMSEs are. It is
reported as a structural result and will be re-confirmed on the rebuilt grids.

**Env:** `/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python`
(Python 3.12.13, numpy 2.4.6, scipy 1.17.1, torch/torchani 2.8.0, OpenMM
8.5.1, RDKit 2025.09.5, AmberTools 24.8). Nothing installed. CPU only, ≤ 3
worker processes, fixed seeds throughout.

---

## 1. The headline, first

### (a) The project's recommendation survives. Its stated mechanism does not.

**"Fit the `d` torsions jointly on a sparse random sample" remains the right
advice.** `shared` mode is the shipped default, and there joint fitting
dominates by **+0.676 to +4.499 kcal/mol** on identical training points. The
recommendation is unchanged.

**What dies is the explanation.** DESIGN.md §1 attributes the advantage to
torsional **coupling** — through `E_MM` and through geometry relaxation.
Training the joint fitter on exactly the separate fits' own points isolates
that channel, and in `nominal` mode — v1's own basis, and the primary
head-to-head — **fitting jointly buys nothing and usually costs a little**
(−0.006 to −0.169 kcal/mol in 5 of 6 cells). The real mechanisms are:

1. **torus coverage** — a random sample sees the whole surface, `d` 1-D scans
   see `d` lines through it; and
2. **identifiability of the `shared` basis** — a central bond carries several
   type quartets (7 on butanol), and a 1-D scan constrains only their *sum*,
   which it cannot decompose. A joint fit on the same points can.

**This is what the additive torsion form predicts, which makes the null
result expected rather than surprising.** The model has no cross terms
(`basis.py`: `E_corr = c0 + sum_q sum_n [a cos(n phi_q) + b sin(n phi_q)]`),
so a point on the `phi_1` line carries almost no information about `phi_2`'s
series — whether you fit the two series jointly or separately. There is
nothing for a joint fit to exploit on those points that `d` separate fits
cannot, and the measurement says exactly that.

**And it is not an ill-posed-control artefact:** the joint fits on the scan
lines are **full rank** with **condition numbers of 7–14** (13–19 columns),
so "joint fitting buys nothing" is a real result and not a rank deficiency
being misread. Full decomposition in §3.

### (b) The published "separate 1-D scans" were fixed slices, not scans

Fixed slices of the `d`-dimensional grid with every other torsion pinned by
`np.isclose`. That is a strawman, because nobody fitting torsions one at a
time would hold the others at an arbitrary fixed value — **v1 relaxes them**,
and its own docstring says so. §4.

### (c) Three decisive cells and one tie

On the primary cost axis — equal **reference optimizations**, §2 — against
the separate approach at its best, scored held out:

| | butanol `nominal` | butanol `shared` | ccssco `nominal` | ccssco `shared` |
|---|---|---|---|---|
| separate at its best | **0.5249** (v1 warm-start chain, 48 calls) | 1.3215 (4-start, 192) | 2.6611 (4-start, 216) | 2.6592 (4-start, 216) |
| joint, same reference calls | 0.5054 (48 pts, SD 0.047) | **0.3893** (192 pts) | **1.9591** (216 pts) | **1.9246** (216 pts) |
| outcome | **null result — a tie** | joint better by 0.932 | joint better by 0.702 | joint better by 0.735 |
| joint win rate | 75% | 100% | 100% | 100% |
| published win rate | 95% | 100% | 100% | 100% |

**butanol `nominal` is a null result, not a narrow win.** The difference is
0.0195 kcal/mol against a joint-draw SD of **0.047** and a resampling jitter
of **0.028** (the joint median moves 0.4776 → 0.5054 between N=47 and N=48 on
nothing but a reseeded draw). **At `d = 2` in v1's own basis, a competently
executed v1 warm-start scan and the joint fit are statistically
indistinguishable at equal reference-optimization cost.** The honest headline
is three decisive cells plus one tie, not four wins.

---

## 2. Cost accounting, and which axis is primary

**Equal reference optimizations is primary.** The constrained reference
optimization is the expense the whole method exists to avoid, and a method
that needs fewer *points* but more optimizations *per point* has saved
nothing. Equal points is reported alongside it, clearly labelled secondary.
The arithmetic:

| path | points | reference optimizations per point | total |
|---|---|---|---|
| joint fit, random torus sample | `N` | `grid_n_starts` (**1** on the committed grids, 4 on the rebuild) | `N × grid_n_starts` |
| separate, **fixed slice** | `d·(360/h) − (d−1)` = 47 / 52 | `grid_n_starts` — it *reuses grid nodes*, so it pays whatever the grid paid | 47 / 52 (1,628 / 208 on the rebuild) |
| separate, **relaxed, 4 starts** | `d·(360/h)` = 48 / 54 | 4 | **192 / 216** |
| separate, **relaxed, 1 start** | 48 / 54 | 1 | 48 / 54 |
| separate, **v1 warm-start chain** | 48 / 54 | 1 (a chain has one start) | 48 / 54 |

`grid_n_starts` is a parameter (`--grid-n-starts`, default
`meta["geometry"]["n_starts"]` or 1), because it changes every budget that
reuses grid nodes but not the relaxed scans', and it will become 4 on the
rebuild.

Two consequences the equal-points axis hides:

* **The 4-start relaxed protocols were being given 4× the compute** on the
  committed grids and still lost: 192 calls against the joint fit's 47. On
  the primary axis the joint fit gets 192 points and the gap *widens* from
  +0.129 to +0.189 (butanol `nominal`) and from +0.142 to +0.702 (ccssco
  `nominal`).
* **The cheap protocols get a fairer hearing.** v1's warm-start chain costs
  48 calls, so on the primary axis the joint fit gets 48 points rather than
  47, its median worsens from 0.4776 to 0.5054, and the butanol `nominal`
  gap shrinks from +0.047 (80% wins) to +0.020 (75% wins) — into noise. That
  is the cell where switching axis changes the conclusion, and it changes it
  *against* the joint fit.

I agree with the primary-axis choice and the numbers do not argue against it.
One caveat worth recording: on the rebuilt multi-start grids a grid node will
cost 4 calls, so a **single-start** relaxed scan (48 calls) will buy the joint
fit only 12 points. If the single-start chain stays near 0.52 while the joint
fit at 12 points is much worse, the primary axis will favour the *separate*
approach in that cell. The script computes this automatically from
`--grid-n-starts`; it must be re-read, not assumed, after the rebuild.

## 3. Coupling versus coverage — the control that was named but never run

`validation.md` §4 concedes that "a joint random sample differs from `d` 1-D
scans in two ways at once: it sees the coupling …, *and* it covers the torus
instead of two lines through it. This experiment does not separate those."
It now does. Train the **joint** `d`-dimensional fitter on **exactly the
points the separate fits used** and the point set is held fixed, so only the
fitting changes:

* `separate` → `joint, same points` = the effect of **fitting jointly**;
* `joint, same points` → `joint, random sample at the same N` = the effect of
  **coverage**.

Scored held out, kcal/mol:

| molecule | mode | training set | pts | separate | joint, same points | joint, random same N | **fitting jointly** | **coverage** |
|---|---|---|---|---|---|---|---|---|
| `butanol` | `nominal` | fixed-slice grid lines | 47 | 0.5812 | 0.5869 | 0.4776 | **−0.006** | **+0.109** |
| `butanol` | `nominal` | relaxed, 4 starts | 48 | 0.6066 | 0.6903 | 0.5054 | **−0.084** | **+0.185** |
| `butanol` | `nominal` | relaxed, v1 chain | 48 | 0.5249 | 0.6822 | 0.5054 | **−0.157** | **+0.177** |
| `ccssco` | `nominal` | fixed-slice grid lines | 52 | 3.2670 | 3.2842 | 2.5187 | **−0.017** | **+0.766** |
| `ccssco` | `nominal` | relaxed, 4 starts | 54 | 2.6611 | 2.8305 | 2.5193 | **−0.169** | **+0.311** |
| `ccssco` | `nominal` | relaxed, v1 chain | 54 | 3.3770 | 3.2167 | 2.5193 | +0.160 | **+0.697** |
| `butanol` | `shared` | fixed-slice grid lines | 47 | 2.3650 | 0.9754 | 0.5303 | **+1.390** | +0.445 |
| `butanol` | `shared` | relaxed, 4 starts | 48 | 1.3215 | 0.6453 | 0.5461 | **+0.676** | +0.099 |
| `butanol` | `shared` | relaxed, v1 chain | 48 | 3.0645 | 0.6382 | 0.5461 | **+2.426** | +0.092 |
| `ccssco` | `shared` | fixed-slice grid lines | 52 | 4.2344 | 3.2799 | 2.5708 | **+0.955** | +0.709 |
| `ccssco` | `shared` | relaxed, 4 starts | 54 | 2.6592 | 3.6896 | 2.5860 | −1.030 | +1.104 |
| `ccssco` | `shared` | relaxed, v1 chain | 54 | 10.7810 | 6.2825 | 2.5860 | **+4.499** | +3.697 |

**The answer is different in the two design modes, and neither is
"coupling".**

**`nominal` mode — the advantage is coverage, full stop.** Fitting jointly on
the separate fits' own points is **negative in 5 of the 6 cells** (−0.006 to
−0.169) and positive once (+0.160). Coverage carries all of it (+0.109 to
+0.766). The joint fits on the scan lines are **not** ill-conditioned — 13–19
columns, full rank, condition number 7–14 — so this is not an identifiability
failure being misread: a joint fit on two lines through the torus simply
cannot do better than two separate fits on those same lines, because in the
additive form with one parameter set per driven torsion, a point on the
`phi_1` line carries essentially no information about `phi_2`'s series.
**The additive torsion form has no cross terms, so there is nothing for the
joint fit to exploit that the separate fits cannot — which is exactly what
these numbers say.** The DESIGN §1 "coupling through `E_MM` and relaxation"
story is doing **no work** in `nominal` mode.

**`shared` mode — the advantage is identifiability.** Fitting jointly is
large and positive in 5 of 6 cells (+0.68 to +4.50), and coverage is the
smaller term in 4 of those. The mechanism is visible in the fits: butanol
`shared` has **7** parameter sets on two central bonds, and a 1-D scan of one
bond can constrain only the sets on that bond, as a sum it cannot decompose.
A joint fit on the *same* points can, because it solves for all of them
simultaneously. That is an argument about **identifiability of the shared
basis**, not about torsional coupling, and it is the strongest form of the
project's case. The one negative cell (ccssco `shared`, relaxed 4 starts,
−1.030) is instructive: there the joint fit over-selects on 54 points (23
columns, condition number 1.4e3) while the separate fits' restriction to
per-bond keys acts as regularisation.

**What this means for the project's claim: the recommendation stands, the
mechanism is replaced.** "Fit `d` torsions jointly on a sparse random sample"
remains the right advice — `shared` mode is the shipped default and joint
fitting dominates there. But the mechanism is **(i) covering the torus rather
than `d` lines through it** and **(ii) being able to identify a shared basis
at all**, *not* that the joint fit sees torsional coupling the separate fits
miss. The additive model has no cross terms, so coupling can enter only
through `E_MM` and relaxation, and this decomposition says that channel
contributes **nothing measurable** at `d = 2` or `d = 3` on these molecules.
DESIGN.md §1 should be corrected accordingly.

## 4. How the separate fits were actually built

`benchmarks/validation/joint_vs_separate.py`, `scan_indices`:

```python
for k in range(gt.d):
    if k == dim:
        continue
    keep &= np.isclose(target[:, k], slice_at[k], atol=1e-6)
```

Every dimension except the scanned one is **pinned** at the slice value for
the whole scan, so along the published "1-D scan" the other torsions do not
move at all. Asserted as a test
(`test_published_separate_scan_pins_every_other_torsion`: `np.ptp` of every
unscanned column is exactly `0.0`).

That is **not** v1. ParametrizANI v1
(`parametrizani/reference_energy.py::_apply_dihedral_constraint`) restrains
one torsion with `FixInternals` and its own docstring says *"the dihedral
must be kept fixed while **all other degrees of freedom are relaxed**"*; its
conformer generator (`parametrizani/conformer_gen.py`) walks the angles
sequentially on one conformer with `MMFFAddTorsionConstraint` on that torsion
only and `MMFFAddPositionConstraint(idx, 0.05, 200)` as a weak tether. All
four of those features are reproduced in the `v1_warm_start_chain` variant.

`reports/validation.md` §4 line ~424 states the construction accurately —
*"scan one torsion at a time with the others held fixed"* — but **labels it
"the v1 approach"**, which is a factual error about v1, and `SUMMARY.md`
line 18 carries the resulting number with no qualification at all.

## 5. Did the published comparison score on its own training points? Yes.

`_score` evaluates over `gt.mask()`, i.e. **every usable node**, which
contains each method's training nodes. The fixed-slice separate fit trains on
`d` whole lines of the evaluation surface: **47 of 576 nodes (8.2%)** on
butanol, 52 of 5,828 (0.9%) on ccssco.

| | full surface (published) | own training nodes excluded | change |
|---|---|---|---|
| butanol `nominal`, separate fixed slice | 0.5593 | 0.5812 | **+0.022 worse** |
| butanol `shared`, separate fixed slice | 2.3212 | 2.3650 | +0.044 worse |
| ccssco `nominal`, separate fixed slice | 3.2571 | 3.2670 | +0.010 worse |
| butanol `nominal`, joint (median of 20) | 0.4701 | 0.4776 | +0.008 worse |
| ccssco `nominal`, joint (median of 20) | 2.5119 | 2.5187 | +0.007 worse |

**The contamination had been flattering the separate approach, not the joint
fit** — the opposite of what one would assume. It is small (≤ 0.044) and does
not change any verdict, but the published numbers are train-contaminated and
should be quoted as held-out. A relaxed scan's points are **not grid nodes at
all**, so for it the full-surface score already *is* a held-out score.

## 6. Old → new

| report | quantity | old | new | reason |
|---|---|---|---|---|
| SUMMARY.md | butanol, separate at equal budget | 0.559-0.597 | **0.525** (relaxed v1 chain, held out; fixed slice 0.581) | the old row was a fixed slice scored on its own training lines |
| SUMMARY.md | ccssco, separate at equal budget | 2.947-3.257 | **2.661** (relaxed 4-start, held out; fixed slice 3.267) | same |
| SUMMARY.md | butanol, joint | 0.470 | 0.478 held out at equal points; **0.505** at equal reference calls | held-out and the primary cost axis |
| SUMMARY.md | ccssco, joint | 2.512 | 2.519 held out at equal points; **1.959** at equal reference calls | same |
| SUMMARY.md | "joint wins in 95-100% of draws" | 95-100% | **75-100%** on both axes; the worst cell is butanol `nominal` at 75% with a gap inside the sampling noise | measured against the separate approach at its best |
| SUMMARY.md | "at `d=3` the separate fit (3.257) is worse than doing nothing (3.198)" | stated | **does not survive** | true of a fixed slice; a relaxed 4-start scan gives 2.661, which beats default GAFF2 |
| SUMMARY.md | "in `shared` mode the separate approach breaks outright" | stated | **survives on butanol only** | butanol 1.322 (worse than GAFF2's 0.754); ccssco 2.659 **beats** GAFF2's 3.198 |
| SUMMARY.md | "12% of butanol / 36% of ccssco slices fail to beat GAFF2" | 12% / 36% | 12% / 38% in `nominal`; **90% / 85% in `shared`** | reproduced for `nominal`; the sentence does not say which mode |
| SUMMARY.md limitation 7 | "the gain is not attributed to coupling specifically" | open | **resolved, and negatively**: in `nominal` mode the gain is coverage (fitting jointly contributes −0.006 to −0.169); in `shared` mode it is identifiability | §3 |
| validation.md §4 | "'Separate' is the v1 approach: … others held fixed" | stated | **factually wrong about v1** | §4 |
| validation.md §4 | "Equal point budget, hence equal wall time" | stated | **equal points is not equal cost** unless both sides use the same start count; the 4-start relaxed protocols spend 4× the reference optimizations | §2 |
| validation.md §4 | scoring "over every usable node" | stated | add: that includes each method's training nodes | §5 |
| validation.md §4 "what this does not establish" | "separating them would need a joint fit restricted to the scan lines, which I did not run" | not run | **run; see §3** | — |

Figure: `reports/figures/joint_vs_separate_fair.png`.

## 7. Every method, both scorings (kcal/mol RMSE vs ANI-2x, mean-centred)

Generated by `benchmarks/validation/preaudit_tables.py --item 4`, so it is
re-derived rather than re-typed after a grid rebuild.

| molecule | mode | method | points | reference calls | rmse (full surface, as published) | rmse (own training nodes excluded) |
|---|---|---|---|---|---|---|
| `butanol` | `nominal` | separate, **fixed slice** (published) | 47 | 47 | 0.5593 | 0.5812 |
| `butanol` | `nominal` | separate, relaxed `multistart_4` | 48 | 192 | 0.6066 | 0.6066 |
| `butanol` | `nominal` | separate, relaxed `in_basin_4` | 48 | 192 | 0.7245 | 0.7245 |
| `butanol` | `nominal` | separate, relaxed `singlestart` | 48 | 48 | 0.5251 | 0.5251 |
| `butanol` | `nominal` | separate, relaxed `v1_warm_start_chain` | 48 | 48 | 0.5249 | 0.5249 |
| `butanol` | `nominal` | joint, random sample (median) | 47 | 47 | 0.4701 | 0.4776 |
| `butanol` | `nominal` | joint, random sample (median) | 48 | 48 | 0.4896 | 0.5054 |
| `butanol` | `nominal` | joint, random sample (median) | 192 | 192 | 0.4078 | 0.4176 |
| `butanol` | `nominal` | joint fit on the FIXED-SLICE lines (coupling control) | 47 | — | 0.5641 | 0.5869 |
| `butanol` | `nominal` | joint fit on the RELAXED scan points (coupling control) | 48 | — | 0.6903 | 0.6903 |
| `butanol` | `nominal` | joint fit on the v1 CHAIN scan points (coupling control) | 48 | — | 0.6822 | 0.6822 |
| `butanol` | `nominal` | full-grid joint fit (floor) | all | all | 0.3951 | - |
| `butanol` | `nominal` | default GAFF2 | 0 | 0 | 0.7538 | - |
| `butanol` | `shared` | separate, **fixed slice** (published) | 47 | 47 | 2.3212 | 2.3650 |
| `butanol` | `shared` | separate, relaxed `multistart_4` | 48 | 192 | 1.3215 | 1.3215 |
| `butanol` | `shared` | separate, relaxed `in_basin_4` | 48 | 192 | 2.2624 | 2.2624 |
| `butanol` | `shared` | separate, relaxed `singlestart` | 48 | 48 | 3.1718 | 3.1718 |
| `butanol` | `shared` | separate, relaxed `v1_warm_start_chain` | 48 | 48 | 3.0645 | 3.0645 |
| `butanol` | `shared` | joint, random sample (median) | 47 | 47 | 0.5171 | 0.5303 |
| `butanol` | `shared` | joint, random sample (median) | 48 | 48 | 0.5313 | 0.5461 |
| `butanol` | `shared` | joint, random sample (median) | 192 | 192 | 0.3698 | 0.3893 |
| `butanol` | `shared` | joint fit on the FIXED-SLICE lines (coupling control) | 47 | — | 0.9381 | 0.9754 |
| `butanol` | `shared` | joint fit on the RELAXED scan points (coupling control) | 48 | — | 0.6453 | 0.6453 |
| `butanol` | `shared` | joint fit on the v1 CHAIN scan points (coupling control) | 48 | — | 0.6382 | 0.6382 |
| `butanol` | `shared` | full-grid joint fit (floor) | all | all | 0.3254 | - |
| `butanol` | `shared` | default GAFF2 | 0 | 0 | 0.7538 | - |
| `ccssco` | `nominal` | separate, **fixed slice** (published) | 52 | 52 | 3.2571 | 3.2670 |
| `ccssco` | `nominal` | separate, relaxed `multistart_4` | 54 | 216 | 2.6611 | 2.6611 |
| `ccssco` | `nominal` | separate, relaxed `in_basin_4` | 54 | 216 | 2.8387 | 2.8387 |
| `ccssco` | `nominal` | separate, relaxed `singlestart` | 54 | 54 | 3.4894 | 3.4894 |
| `ccssco` | `nominal` | separate, relaxed `v1_warm_start_chain` | 54 | 54 | 3.3770 | 3.3770 |
| `ccssco` | `nominal` | joint, random sample (median) | 52 | 52 | 2.5119 | 2.5187 |
| `ccssco` | `nominal` | joint, random sample (median) | 54 | 54 | 2.5115 | 2.5193 |
| `ccssco` | `nominal` | joint, random sample (median) | 216 | 216 | 1.9484 | 1.9591 |
| `ccssco` | `nominal` | joint fit on the FIXED-SLICE lines (coupling control) | 52 | — | 3.2713 | 3.2842 |
| `ccssco` | `nominal` | joint fit on the RELAXED scan points (coupling control) | 54 | — | 2.8305 | 2.8305 |
| `ccssco` | `nominal` | joint fit on the v1 CHAIN scan points (coupling control) | 54 | — | 3.2167 | 3.2167 |
| `ccssco` | `nominal` | full-grid joint fit (floor) | all | all | 1.8302 | - |
| `ccssco` | `nominal` | default GAFF2 | 0 | 0 | 3.1982 | - |
| `ccssco` | `shared` | separate, **fixed slice** (published) | 52 | 52 | 4.2220 | 4.2344 |
| `ccssco` | `shared` | separate, relaxed `multistart_4` | 54 | 216 | 2.6592 | 2.6592 |
| `ccssco` | `shared` | separate, relaxed `in_basin_4` | 54 | 216 | 5.4345 | 5.4345 |
| `ccssco` | `shared` | separate, relaxed `singlestart` | 54 | 54 | 4.6093 | 4.6093 |
| `ccssco` | `shared` | separate, relaxed `v1_warm_start_chain` | 54 | 54 | 10.7810 | 10.7810 |
| `ccssco` | `shared` | joint, random sample (median) | 52 | 52 | 2.5626 | 2.5708 |
| `ccssco` | `shared` | joint, random sample (median) | 54 | 54 | 2.5791 | 2.5860 |
| `ccssco` | `shared` | joint, random sample (median) | 216 | 216 | 1.9108 | 1.9246 |
| `ccssco` | `shared` | joint fit on the FIXED-SLICE lines (coupling control) | 52 | — | 3.2670 | 3.2799 |
| `ccssco` | `shared` | joint fit on the RELAXED scan points (coupling control) | 54 | — | 3.6896 | 3.6896 |
| `ccssco` | `shared` | joint fit on the v1 CHAIN scan points (coupling control) | 54 | — | 6.2825 | 6.2825 |
| `ccssco` | `shared` | full-grid joint fit (floor) | all | all | 1.6217 | - |
| `ccssco` | `shared` | default GAFF2 | 0 | 0 | 3.1982 | - |

Joint-draw distributions (held out, 20 seeds): butanol `nominal` N=47 median
0.4776 SD 0.0564 worst 0.699, N=48 median 0.5054 SD 0.0472, N=192 median
0.4176 SD 0.0107; butanol `shared` N=47 median 0.5303 SD 0.0523, N=192 median
0.3893 SD 0.0131; ccssco `nominal` N=52 median 2.5187 SD 0.1453, N=216 median
1.9591 SD 0.0239; ccssco `shared` N=52 median 2.5708 SD 0.2478, N=216 median
1.9246 SD 0.0560. **All 240 joint draws beat default GAFF2** (every budget,
both molecules, both design modes, held out), which is the part of the
published claim that survives intact.

Fixed-slice distribution over slice positions (400 positions, held out):

| molecule | mode | median | best | worst | beats default GAFF2 |
|---|---|---|---|---|---|
| butanol | `nominal` | 0.6111 | 0.4914 | 0.9687 | 88% |
| butanol | `shared` | 1.2716 | 0.5341 | 3.1152 | **10%** |
| ccssco | `nominal` | 2.9645 | 2.1300 | 5.0024 | 62% |
| ccssco | `shared` | 4.1361 | 2.1340 | 16.0811 | **15%** |

## 8. Fairness choices, and what got worse

**Choices, all deliberate.** (1) Both the fixed slice and every relaxed
variant go through the **global ANI-2x minimum** — the separate approach's
best shot; the full slice-position distribution is also reported. (2) The
primary cost axis is equal reference optimizations; equal points is secondary
(§2). (3) Both scorings, full surface and training-excluded (§5). (4) Both
sides use the grid's `E_MM` with all `d` central bonds zeroed, so the `d`
series are additively combinable — the published choice, and still the
generous one. Verified by recomputing 12 grid nodes with the rebuilt
topology: **`E_MM` reproduces the grid to 0.0011 (butanol) / 0.0010 (ccssco)
kcal/mol centred RMS**, `E_ref` to 0.0031 / 0.0143, identical atom types and
instance lists — ~50× below the smallest effect reported. (5) Four relaxed
protocols, and the **best of the four chosen on the test surface** —
deliberately generous. (6) The published `_key_partition` rule unchanged, so
only the training geometries differ; the partition is clean on both molecules.

**What got worse or did not survive.**

* **The coupling hypothesis.** In `nominal` mode fitting jointly contributes
  **nothing** (−0.006 to −0.169 in 5 of 6 cells). That is a null result and
  it is the most important thing in this fragment.
* **My own "best shot" hypothesis was wrong.** I predicted the in-basin
  selection rule would win because it keeps the profile smooth. It was the
  **worst** relaxed variant in 3 of 4 cells (0.7245, 2.2624, 2.8387, 5.4345).
* **v1's own warm-start chain is not uniformly the best separate method.** It
  wins butanol `nominal` (0.5249) and is catastrophic on ccssco `shared`
  (**10.78** kcal/mol, 3.4× default GAFF2): a chain cannot leave its starting
  basin.
* **Multi-start *hurts* a relaxed scan in `nominal` mode on butanol** (0.6066
  with 4 starts vs 0.5251 with 1), because selecting the lowest `E_ref` per
  point can put consecutive points in different basins of the *unrestrained*
  torsions — at `phi_0 = 30°` the free C-C-C-O torsion jumps −77° → +64° —
  putting a step in the profile. The chain has no such step (asserted).
* **Held-out scoring made the separate side worse, not the joint side.**
* **Two published claims are dead** (the `d=3` "worse than doing nothing" and
  the `shared`-mode "breaks outright" on ccssco).
* **The joint win rate drops** from 95-100% to 75-100%, and the butanol
  `nominal` cell on the primary axis is **inside the sampling noise**.
* **Still unseparated**: nothing here distinguishes coverage from the joint
  fit's extra freedom to absorb *reference noise*. The committed grids violate
  `E(−phi) = E(phi)` by 0.797 kcal/mol RMS on butanol (Agent H), and a random
  torus sample has more coefficients spread over more of the surface than two
  lines do. **Pre-registered prediction: if coverage is partly noise-fitting,
  the coverage term in §3 will shrink on the rebuilt grids.** It is stated
  before the rebuilt numbers exist.

## 9. Exact replacement wording

### `SUMMARY.md`, lines 10–30 — replace with

> **Fitting `d` torsions simultaneously on a sparse random sample of the
> `d`-dimensional surface works, and at equal reference-optimization cost it
> beats fitting them separately from 1-D scans — decisively at `d = 3` and in
> the `shared` basis, and not measurably at `d = 2` in v1's own basis.**
>
> | | 1-butanol `d=2` (576 nodes) | CH3CH2SSCH2OH `d=3` (5,832 nodes) |
> |---|---|---|
> | default GAFF2 | 0.754 | 3.198 |
> | full-grid joint fit (the floor) | 0.325 | 1.622 |
> | `d` separate **relaxed** 1-D scans, best of four protocols | 0.525 | 2.661 |
> | `d` separate scans as **fixed slices** of the grid | 0.581 | 3.267 |
> | **joint, equal reference optimizations** | **0.505** | **1.959** |
>
> RMSEs are scored with each method's own training points excluded, in
> `nominal` design mode. At equal reference optimizations the joint fit wins
> **75%** of 20 draws on butanol and **100%** on ccssco; all 120 joint draws
> beat default GAFF2. On butanol the +0.020 kcal/mol margin is **smaller than
> the draws' own SD (0.047)**, so at `d = 2` in v1's basis the two approaches
> are statistically indistinguishable — a null result, reported as such.
>
> Two corrections to the earlier version of this comparison:
>
> * It built the separate fits as **fixed slices** of the `d`-dimensional
>   grid, with every other torsion pinned at an arbitrary angle. That is not
>   what v1 does — v1 relaxes them — and it overstated the joint advantage by
>   about 2× at `d = 2` and 5× at `d = 3`. Two claims that rested on it are
>   withdrawn: a relaxed separate fit at `d = 3` is **not** worse than doing
>   nothing (2.661 vs 3.198), and in `shared` mode the separate approach does
>   **not** "break outright" on ccssco (2.659 beats default GAFF2).
> * It attributed the gain to torsional coupling. **It is not coupling.**
>   Training the joint fitter on the separate fits' own points isolates the
>   two channels: in `nominal` mode fitting jointly contributes **−0.006 to
>   −0.169 kcal/mol** — nothing — and all of the advantage is **coverage** of
>   the torus rather than `d` lines through it. That is what the additive
>   torsion form predicts: with no cross terms there is nothing for a joint
>   fit to exploit that `d` separate fits on the same points cannot.
>
> Where the joint fit wins decisively is the **`shared` basis**, where fitting
> jointly contributes +0.68 to +2.43 kcal/mol: butanol carries **7 parameter
> sets on two central bonds**, and a 1-D scan constrains only their sum. That
> is an **identifiability** argument, and it is the strongest form of the
> project's case. The variance argument also survives: a fixed-slice separate
> fit's quality depends on where you slice, with **12% of butanol and 38% of
> ccssco slices failing to beat default GAFF2 in `nominal` mode and 90% / 85%
> failing in `shared` mode**, while every joint draw beats it.

### `validation.md` §4, lines 424–428 — replace with

> "Separate" here means `d` independent 1-D fits added together. Two
> constructions are compared, because they give different answers and only
> one of them is what anyone actually does:
>
> * **fixed slice** — the set of grid nodes with the other `d-1` angles
>   pinned at a chosen value (`scan_indices`). Needs no new chemistry, and is
>   what an earlier version of this section called "the v1 approach". **That
>   label was wrong**: v1 restrains one torsion and relaxes everything else
>   (`parametrizani/reference_energy.py::_apply_dihedral_constraint`, whose
>   docstring says so), and nobody fitting torsions one at a time would hold
>   the others at an arbitrary fixed angle. A fixed slice is a strawman and
>   its numbers are reported as such.
> * **relaxed scan** — one torsion restrained, the rest of the molecule free,
>   new chemistry generated by `benchmarks/validation/relaxed_scans.py` under
>   four protocols (4-start lowest-`E_ref`, 4-start in-basin, single-start,
>   and v1's own sequential warm-start chain with its
>   `MMFFAddPositionConstraint(idx, 0.05, 200)` tethers). The **best of the
>   four**, chosen on the test surface, is the bar the joint fit must clear.

### `validation.md` §4, fairness choices 2 and 4 — replace with

> 2. **Equal reference optimizations is the primary axis; equal points is
>    secondary.** The constrained reference optimization is the expense the
>    method exists to avoid, so a protocol that needs fewer points but more
>    optimizations per point has saved nothing. A fixed slice reuses grid
>    nodes and pays the grid's own per-node cost; a 4-start relaxed scan pays
>    4 per point (192 / 216 in total), a single-start scan or a warm-start
>    chain pays 1 (48 / 54). The earlier claim "equal point budget, hence
>    equal wall time" only holds when both sides use the same start count.
>    Switching to the primary axis *widens* the gap against the 4-start
>    protocols (+0.129 → +0.189 butanol `nominal`) and *narrows* it against
>    the cheap chain (+0.047 → +0.020, into the noise).
> 4. **Two scorings, both reported**: over every usable node, mean-centred
>    (what was published), and the same with each method's **own training
>    nodes excluded**. A fixed-slice scan trains on `d` whole lines of the
>    evaluation surface — 8.2% of the butanol grid — and excluding them makes
>    the separate fit 0.010-0.044 kcal/mol *worse*, so the published numbers
>    were train-contaminated **in the separate approach's favour**. A relaxed
>    scan's points are not grid nodes, so for it the two scorings coincide.

### `validation.md` §4, "What this does not establish" — replace with

> **Coupling versus coverage: now separated, and the answer is coverage.**
> A joint random sample differs from `d` 1-D scans in two ways at once — it
> fits every parameter set simultaneously, *and* it covers the torus instead
> of `d` lines through it. Training the **joint** fitter on **exactly the
> separate fits' points** holds the second fixed and isolates the first.
>
> | mode | effect of fitting jointly (points held fixed) | effect of coverage (fitting held fixed) |
> |---|---|---|
> | `nominal`, 6 cells | **−0.006 to −0.169** in 5 of 6; +0.160 in one | +0.109 to +0.766 |
> | `shared`, 6 cells | **+0.676 to +4.499** in 5 of 6; −1.030 in one | +0.092 to +3.697 |
>
> In `nominal` mode — v1's own basis — fitting jointly buys **nothing** and
> usually costs a little, and the joint fits on the scan lines are
> well-conditioned (13-19 columns, full rank, cond 7-14), so this is not an
> identifiability artefact. It is what the additive form predicts: with no
> cross terms, a point on the `phi_1` line carries almost no information
> about `phi_2`'s series, whether you fit jointly or not. **The DESIGN §1
> coupling channel contributes nothing measurable here.**
>
> In `shared` mode fitting jointly dominates, because a central bond carries
> several type quartets (7 on butanol) whose sum a 1-D scan cannot decompose.
> That is **identifiability**, not coupling.
>
> What remains unseparated is coverage from **reference noise**: a random
> torus sample has more freedom to absorb the committed grids' 0.797 kcal/mol
> `E(−phi) = E(phi)` violation than two lines do. The prediction is that the
> coverage term shrinks on the rebuilt multi-start grids.

## 10. Reproduce

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python

# (1) relaxed 1-D scans, 4 independent starts, all starts stored
$PY benchmarks/validation/relaxed_scans.py --molecule butanol \
      --n-starts 4 --workers 3 --check-nodes 12 \
      --check-json reports/data/relaxed_scans_check_butanol.json \
      --json reports/data/relaxed_scans_butanol.json
$PY benchmarks/validation/relaxed_scans.py --molecule ccssco \
      --n-starts 4 --workers 3 --check-nodes 12 \
      --check-json reports/data/relaxed_scans_check_ccssco.json \
      --json reports/data/relaxed_scans_ccssco.json

# (2) v1's own protocol: the sequential warm-start chain
$PY benchmarks/validation/relaxed_scans.py --molecule butanol --v1-chain \
      --workers 2 --skip-check \
      --json reports/data/relaxed_scans_v1chain_butanol.json
$PY benchmarks/validation/relaxed_scans.py --molecule ccssco --v1-chain \
      --workers 3 --skip-check \
      --json reports/data/relaxed_scans_v1chain_ccssco.json

# (3) the comparison, including the coupling-vs-coverage control
#     (seeds 0..19 for the joint draws, 1234 for the slice sample)
$PY benchmarks/validation/joint_vs_separate_relaxed.py --molecule butanol \
      --scans reports/data/relaxed_scans_butanol.json \
      --v1-chain-scans reports/data/relaxed_scans_v1chain_butanol.json \
      --draws 20 --json reports/data/joint_vs_separate_fair_butanol.json
$PY benchmarks/validation/joint_vs_separate_relaxed.py --molecule ccssco \
      --scans reports/data/relaxed_scans_ccssco.json \
      --v1-chain-scans reports/data/relaxed_scans_v1chain_ccssco.json \
      --draws 20 --json reports/data/joint_vs_separate_fair_ccssco.json

# (4) figure and the tables in this fragment
$PY benchmarks/validation/figures_preaudit.py --only item4
$PY benchmarks/validation/preaudit_tables.py --item 4
```

For the rebuilt grids add `--root <dir>` to every command **and
`--grid-n-starts 4` to step (3)**, which changes every equal-reference-call
budget. For the type-level `E_MM` add
`--zeroing atom_types --e-mm-field e_mm_types` to (1) and (2) and
`--e-mm-field e_mm_types` to (3); a mismatched pair is refused, not silently
mixed.

Wall time: 47 s + 238 s (scans), 43 s + 110 s (chains), ~6 min + ~11 min (the
two comparisons, 400 slice positions each), ≤ 3 workers throughout.

**Raw data:** `reports/data/relaxed_scans_{butanol,ccssco}.json`,
`relaxed_scans_v1chain_{butanol,ccssco}.json`,
`relaxed_scans_check_{butanol,ccssco}.json`,
`joint_vs_separate_fair_{butanol,ccssco}.json` (the last two carry
`coupling_vs_coverage`, `joint_by_budget`, `head_to_head` and `verdict`, plus
every joint draw's value).
**Tests:** `tests/test_validation_relaxed_scans.py` (the fixed slice pins
every other torsion, the relaxed scans do not, the training overlap, the four
selection rules, the chain's smoothness, the topology match, the `E_MM`
pairing guard, the coupling-vs-coverage decomposition). Full suite:
**621 passed, 20 skipped** (was 571 passed, 20 skipped) before this round's
additions; nothing weakened or deleted.
