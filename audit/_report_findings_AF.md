## Finding A — the fitting engine, re-implemented from scratch

**The engine is sound, and this is the strongest result in the audit.** A
from-scratch NumPy re-implementation (`audit/A_mylib.py`, importing nothing from
`parametrizani2`, `benchmarks` or `tests`) reproduces the package's fitted
coefficients **bit-identically (max |Δcoeff| = 0.0, max |ΔPK| = 0.0, max
|ΔPHASE| = 0.0, ΔRMSE ≤ 6.4e-13)** on all five molecules, with and without the
auto ridge. Every published floor, GAFF2 baseline and all five zeroing
conventions reproduce to four decimals. The committed `butanol_fitted.frcmod`
is exactly what the independent fitter produces.

**The `d = 1` v1 regression is exact and survives adversarial probing.**
Coefficients agree at exactly 0.0 against both `fit_v1_profile` and the live
installed v1 on all four published data sets; the four best RMSEs reproduce to
all 12 printed decimals and the per-run sequences to all 10. 25 further probes
(`max_terms` 1–6, shifted `min(mm)` across the `SMALL_REAL` boundary, duplicated
rows, reversed/shuffled/±360/−720 angles, weight ramps, rank-deficient inputs,
two-point fits, constant targets) give 0.0 in all 25. The single divergence is
float32 input handed straight to live v1 (5.0e-07, inside v1's own 1e-6
tolerance, and `parametrizani2` is the more correct side).

**The §0 collinearity story reproduces in full** — cond 9.17e5 (butane) / 5.29e4
(butanol) / 1.03 (`nominal`), both `shared` fits formally full rank with
`FitResult.warnings` empty at the old `cond_warn = 1e8`, Σ|PK| 7123.86 over 26
terms, max|PK| 1632.96, range 6.832, ratio 1042.73, substituent offsets
1.17–3.85 deg sd — and "energies were fitted, gradients never were" is
**confirmed in Cartesian forces**, which is stronger than the report's own
estimate: the exported correction contributes up to **233.9 kcal/mol/Å** of
atomic force where the zeroed force field carries at most 4.7. The ridge reduces
that to 50.0 — a 4.7x reduction, not an elimination — and ccssco raw reaches 204
kcal/mol/Å at a cancellation ratio of only 18.2, so **force magnitude is not
well predicted by the cancellation ratio**. The auto-ridge results reproduce
exactly (0.0170 @ 1e-7, 0.2677 @ 1e-4, 1.6886 @ 1e-3).

Three things do not hold up.

1. **The "fully consistent `shared`" floors are scored against an `E_MM` that no
   force field produces** (A-P1, *blocks publication for the butane row*). The
   type-level `E_MM` in `*_emm_typelevel.npz` was computed at a **re-minimised
   geometry the grids do not ship** (its own metadata records
   `started_from: geom_mm`), while the design matrix uses `geom_mm`. Measured
   target error: sd **0.0494** (butane), **0.1260** (butanol), 0.00082 (ccssco).
   For butane that is **5.4x the 0.0092 floor being measured**. Built
   like-for-like through `tleap` and OpenMM, the exported butane force field
   reaches **0.0501**, against a GAFF2 single point of 0.0816 at the same
   geometries — a **1.63x** improvement, not the 7.5x that 0.0693 → 0.0092
   implies. butanol survives (3.25x vs the published 3.53x) and ccssco survives
   exactly. §4's own blockquote — "the reference carried more target-dependent
   error than the quantity it was measuring, so those floors bounded nothing" —
   applies again, unreported.
2. **"Faithful to 6e-05 kcal/mol, 800x inside the 0.05 target" does not describe
   what ships** (A-P2, *should fix*). Measured through the written frcmod →
   `tleap` → OpenMM at 30 held-out points: **1.27e-03** (butanol reference
   config), 1.32e-03 (butane), 7.1e-04 (butanol + ridge, what ships) — ~40x
   inside the target, not 800x. The entire error is text precision
   (`DEFAULT_PK_DECIMALS = DEFAULT_PHASE_DECIMALS = 4` against max|PK| = 1633).
   The conclusion "the export works" stands; the margin is overstated ~20x.
   Relatedly, "`E_fit` and the exported AMBER energy differ by a pure constant
   (1e-11)" is true of the **analytic folding only** (2.9e-11 … 8.2e-10);
   through the written file it is sd 7.0e-04.
3. **The automatic ridge's λ is set by row order, not by the data** (A-P3,
   *should fix*). Over 10 row permutations: butanol 1e-4 in 10/10 and ccssco
   1e-3 in 10/10, but butane λ ∈ {0, 1e-8, 1e-7, 1e-6, 1e-5} with **2/10 getting
   no penalty at all**, acetanilide {0, 1e-5, 1e-4} with **4/10 none**. Butane's
   ridged full-grid RMSE is **0.0216 ± 0.0073** over permutations against
   `nominal`'s 0.0171, so the published "ties on the third molecule" (0.0170 vs
   0.0171) is a property of `random_state = 0`. This is the documented
   `_fold_indices` row-position defect reaching the project's *answer* to
   non-integrability, which §4's qualification (b) does not mention.

Also: 0.2381 on the rebuilt prmtop reproduces **exactly**, but the 0.2158 →
0.2381 gap is **not** export loss (1.3e-3) — it is the grid's stored `E_MM`
(A-P6; one 0.126 quantity carries two different wrong explanations in the
repo). Shipped docstrings in `types.py` contradict the measurements: `cond_warn`
lists butane and ccssco **swapped**, `cancellation_warn` gives 850.7 / 1003.2
against measured 991.0 / 1042.7, and `ridge_auto` names 1e-6/0.0178 for butane
where 1e-7/0.0170 is selected (A-P4). §0's "multiple of ~120 deg" mechanism is
**false for acetanilide** (19.6–58.1 deg sd), which still shows 11.7x
cancellation, so the near-collinearity has a cause §0 does not name (A-P8).

## Finding B — bookkeeping bugs of the instance-keying class

**No claim is falsified in a way that changes a physical result, and the four
invariants that could be attacked hardest are confirmed more strongly than the
reports claim them.** Reversal invariance holds end to end, including a reversed
*baseline* line (removed and zeroed) and a reversed *fitted* set reaching the
prmtop with an exported-energy difference of **exactly 0.0**. Relabelling: 40
seeded permutations on the shipped grids with real geometries give **identical
term sets 40/40**, `nominal` bit-identical, `shared` max |ΔPK/IDIVF| 3.6e-10.
Six independent index readers (own mol2 parser, `read_mol2`, ParmEd,
`mm.read_prmtop_atom_types`, the RDKit molblock, the `_geoms.npz` numbers) agree
atom-for-atom on all three molecules **and** on a rebuilt molecule with `ho` at
index 0. IDIVF: the prmtop is **bit-identical at IDIVF 1 and 3**. The wildcard
default is safe in four configurations including a non-zero wildcard arriving in
a second frcmod loaded afterwards. Bug 11 reproduces exactly (26 of butane's
non-zero `c3-c3` terms carry PK/IDIVF = 1.100000). A genuine proper/improper
collision molecule (acetanilide's `ca-ca-ca-ha`) confirms zeros are not
suppressed. 15 seam probes find no `360.0000` or `-0.0000`.

Three new silent-bookkeeping defects, none blocking:

1. **`fitting.to_frcmod(result, idivf=k)` silently rescales the exported
   amplitudes** (*should fix*). `div = idivf if idivf is not None else t.idivf`
   substitutes the column and writes `t.pk` unchanged, so the exported series is
   **3x too small** at `idivf=3` — 0.576 kcal/mol error on a 1.73 kcal/mol
   correction. Mitigations verified: `cli.py:1580` passes the fit's own value so
   the shipped pipeline's override is a no-op, and
   `verify_frcmod_round_trip` does catch it.
2. **The 0-/1-based guard is a coincidence of butane's connectivity** (*should
   fix*). Nothing checks the convention. butane's 1-based `(1,2,3,4)` is refused
   only because that path is not bonded; on **1-butanol it is accepted** as
   `c3-c3-c3-oh` **with a byte-identical 7-quartet zero set**, so `update_frcmod`'s
   zeroing and `mm.py`'s DESIGN 6.1 cross-check are both satisfied and **no
   diagnostic can distinguish the two runs**. ccssco is accepted too.
3. **A fitted wildcard parameter set reaches no torsion, silently** (*should
   fix*). `update_frcmod` accepts `X-c3-c3-X` as fitted, reports it in
   `fitted_quartets`, writes it non-zero, and also correctly writes specific
   zeros for every molecular quartet on that bond — leaving **0 non-zero proper
   terms out of 27** in the prmtop with `FrcmodUpdate.warnings` **empty**.
   `verify_frcmod_round_trip` catches it only when given `prmtop_file`.

The sharpest *qualitative* finding: **mirror symmetry is asserted on the grids
and never on a fit**. No test in `tests/**` checks it. Butanol's `shared` export
carries **6.7e-03 RMS** of symmetry-forbidden asymmetry (worst PHASE 6.7 deg off
{0,180}, sine norm 0.109) against `nominal`'s 7.8e-04 — and injecting 0.50
kcal/mol of pure `sin(phi)` into a perfectly symmetric profile is absorbed
**exactly**, training RMSE 0.00000, with **0 warnings**. Auditor C independently
measured where that asymmetry comes from and where it lands.

Minor: `fitting.to_frcmod` is not reproducible under relabelling (8/10 — the
title's `instances per set {...}` dict repr follows atom numbering), `PK = -0.0`
renders `-0.0000` and round-trips, `fit(data, settings, specs=...)` accepts
`specs` and never reads it, `amber_torsion_parameter_sets(include_impropers=True)`
unions a proper with an improper sharing a quartet, `_duplicate_groups` promises
"within `tol_deg`" and delivers bucket rounding, and `update_frcmod`'s docstring
says matching wildcards are "zeroed in place, never deleted" when they are in
fact removed and re-inserted at the top of DIHE — in the one function whose own
bug-11 analysis says file position decides the merge.

## Finding C — is the ground truth good enough to carry the reported RMSEs?

**The reference-noise claims are the weakest numbers in the project, and two of
them block publication.**

1. **"Residual reference error … < 1e-07 kcal/mol" measures determinism, not
   accuracy** (*should fix*). `hysteresis.py` computes four quantities per node;
   1e-07 is `stored_bias = stored E_ref − min over fresh starts`, which **can
   only be positive if three starts beat the grid's four** and is therefore
   near-certain to return ~0. The quantity a reader expects — disagreement
   *between* independent runs — is **1.47e-04 RMS / 6.2e-04 max** on butane and
   **1.023 RMS / 2.069 max** on 1-butanol, with 97% of butanol nodes above 0.05
   and 81% above 0.5 kcal/mol. The project's own committed JSON says the same
   (butanol `spread` mean 0.948, p95 1.796). What 1e-07 does establish, stated
   positively: when two independent runs land on the same branch they agree to
   ~1e-07, and the committed grid is never above the best branch three fresh
   starts find. Also, "a seeded 10% of **each** grid" is false — only butane
   (4 nodes) and butanol (58) were ever hysteresis-tested; ccssco, acetanilide
   and glycol never were.
2. **The d=3 noise floor is quoted on the wrong surface: 0.54, not 0.12**
   (*blocks publication*). The floors are RMSEs of `delta = E_ref − E_MM`, but
   the noise floor is quoted on `E_ref` alone. `E_MM` is a *separate* restrained
   GAFF2 minimization whose start was chosen for lowest `E_ref`, so it makes its
   own branch choice — and on ccssco it makes it inconsistently: the non-driven
   hydroxyl `(3,4,5,13)` breaks mirror antisymmetry at **256 of 5832 nodes**,
   giving `E_MM` a mirror violation of **0.5432** (0.0023 where the rotamer is
   consistent, **2.593** where it is not). On `delta` the violation is **0.5439
   RMS, max 4.776, 276 entries above 0.05**, and unlike the `E_ref` violation it
   **cannot be pruned** (113 entries carry 90% of the variance). That quartet is
   **not in `instance_quartets`**, so no basis function can absorb it. Provable
   lower bound on the `E_MM` error: 0.3841 RMS, 67 nodes above 2.0 kcal/mol.
3. **Acetanilide's floor bounds nothing** (*blocks publication*). A 180 deg flip
   of the monosubstituted ring is a graph automorphism and therefore an exact
   symmetry; it is violated by **1.049 RMS (max 5.477)** on `e_ref`, **0.955
   net of its own slack**, at 19 nodes above 0.05. Combining the two exact
   symmetries gives a **provable reference error of 0.7315 RMS against a 0.7806
   floor (94%)**, with six nodes provably 0.5–4.7 kcal/mol too high. The
   published "all of it from 2 of 144 nodes" is an artefact of using the mirror
   as the only witness.

**The integrated verdict**, with noise measured on `delta` (the quantity the
floors are RMSEs of) as the largest of three lower-bound estimators:

| molecule | d | floor | reports' quoted reference floor | **audited noise** | share | resolved down to |
|---|---|---|---|---|---|---|
| butane | 1 | 0.0092 | < 1e-07 | **0.00014** | 2% | ~0.001 |
| 1-butanol | 2 | 0.2158 | < 1e-07 | **0.0055** | 3% | ~0.01 |
| ccssco | 3 | 1.5006 | 0.1248 | **0.38** | **26%** | ~0.8 |
| acetanilide | 2 | 0.7806 | 0.4805 | **0.73** | **94%** | — |
| glycol | 3 | 0.6545 | 0.0001 | **0.00016** | 0.02% | everything |

So **"the d=3 floor is ~0.12 kcal/mol" is doubly wrong**: it is 0.38 on ccssco
and 0.0002 on glycol. There is no `d`-dependent reference floor — it is a
property of the molecule's hidden-coordinate topology, which is the same
conclusion §7a already reached about `n_starts` and then did not apply here.

**Eleven published differences are inside their own ground-truth noise**,
including: the ridge-vs-`nominal` butane "tie" (0.0001 vs 0.00014) and ccssco
"domination" (0.0660 vs 0.38); the d=3 sobol advantage on ccssco (0.05–0.10 vs
0.38, though on **glycol** the same advantage is 300x *above* that grid's noise
and is resolved, so the caveat belongs to ccssco, not to `d = 3`); both d=3
held-out stopping gaps (+0.120, +0.274); the `cv_tol` cost on acetanilide
(+0.356 vs 0.73); and the acetanilide 24-vs-30 deg comparison (0.524 vs 0.73).

**And it supplies a candidate answer to the project's own "most important open
question".** "At d=3 the `shared` fit never comes within 0.1 of its own floor …
new and unexplained" is a gap of **0.1479 against a 0.38 noise floor**: that is
what an unfittable antisymmetric component looks like, not an anomaly. It is
testable — the gap should shrink on a ccssco grid whose `E_MM` is recomputed
from `geom_ref`, or whose hydroxyl is presolved mirror-consistently.

Confirmed without qualification: the old-vs-new single-template bias
(**0.00476 / 0.4917 / 2.1562** against the published 0.005 / 0.472 / 2.144,
re-derived independently because the cited raw file was never committed);
butanol's 106x mirror improvement (0.00753 / 0.79687); ccssco 5832/5832 usable
with `ref_fmax` never above 0.01; torus completeness and seam wrapping on every
grid; glycol's cleanliness under **three** exact symmetries; and the
rotamer-coverage guard (`angles_instances_ref` reproduces from the stored
geometries to ≤ 3.0e-05 deg). Caveat C states plainly: the mirror test has
**zero power on butane** — it is satisfied bit-for-bit even by the defective
single-template grid — so butane's cleanliness rests on hysteresis, not symmetry.
Also *should fix*: the mirror RMS is one or two nodes on butanol, acetanilide 24
deg (84% one node) and 24s8 (94% one node), so comparisons built on it are
comparisons of single nodes; and `branch_gap`, the diagnostic the reports lean
on, is **not recoverable from the shipped artefacts**.

**C then proved the acetanilide error by construction, which is the strongest
single piece of evidence in the audit.** Taking the geometry stored at
`(120, -60)`, relabelling it under the ring automorphism and relaxing it at
`(120, 120)` under the grid's *own* protocol gives **-276184.7818 against the
committed -276179.2884** — the committed node is **5.4934 kcal/mol too high**.
Both of the project's own instruments are blind to it: the worst nodes are mirror
pairs *with identical error*, so the mirror guard cannot see them, and three
fresh hysteresis starts at `(120, 120)` return the committed value to 4.5e-08.
This also falsifies `item9c`'s test of whether the 30-deg floor is
reference-limited, which drops the 2 mirror-defective nodes — an operation that
cannot remove a 0.65 RMS contribution spread over 19 nodes.

**C also ran the 4-vs-8-start bound the project says was never run.** Butanol at
d=2 **passes outright** at twice the grid's starts (max positive bias
**1.8e-08**), and ccssco at 8 starts gives a max positive bias of **0.0018** over
58 nodes — so the *typical* d=3 node is bounded, and C is explicit that the 0.8%
tail is not: 58 nodes is 1% of the grid, with only ~36% power to catch one of the
45 mirror-flagged nodes. On acetanilide the 4-vs-8-start difference is 2.5x by
the headline mirror RMS but **9.7x** by C's direct three-fresh-start bound
(0.655 -> 0.068), i.e. one published difference gets *larger* under a better
instrument, not smaller.

**A further provenance gap, found by C and additional to the coordinator's
three.** `reports/data/ground_truth_surface_checks.json` — the only committed
surface-check data for the three project grids — is from the **superseded
single-start grids** (`strategy: rdkit-sequential`, ccssco `n_usable: 5828`) and
records `mirror_symmetry: null`. So butanol's 0.0075 and ccssco's 0.1248 / 4.055
have **no committed raw data** either, on top of the three files that were never
committed at all. All of them do reproduce by independent re-derivation, which C
did. The four unseen grids are fine: `unseen_grid_checks.json` matches C digit
for digit.

Two smaller corrections. `item9c` reads acetanilide24's two unfixed nodes as a
basin-of-attraction wall; **row 55 `(-108, 60)` is not a wall** — three draws at
a fresh seed find a branch **1.0136 below** both the 4- and 8-start committed
values, so that node was seed luck. Row 64 resists all 11 draws and the reading
survives for it. And the asymmetry **leaks into the shipped force fields**: max
exported phase deviation from {0, 180} is **89.5 deg** for acetanilide24 (21.5,
10.2, 8.8, 3.5, 0.80, 0.15 for the others), with Spearman rho **0.82** against
C's measured reference asymmetry — on the ridged exports only, since the
un-ridged ones carry huge sine content from the already-documented 1043x
cancellation. Minor: smoothness has **no diagnostic power** at these grid steps
(none of ccssco's 90 mirror violators is a second-difference outlier at z > 10),
and ccssco's `e_mm_restraint` exceeds the generator's own 0.5 warn level at
**459** nodes (max 4.24).

## Finding D — is "points to beat GAFF2" a measurement or an artifact?

**The withdrawal was right, the replacement is not censored, and the fits are
not saturated — but the replacement's own conclusions do not survive.**

`convergence.py`'s `n_min` *is* `2*d*nmax`, and its medians are exactly 20.0 and
30.0 with **17/20 and 14/20 runs reported at the floor** — the censoring is
confirmed exactly as the project says. The replacement study uses `n_min = 4`
(verified as the true floor: `cv_column_cap(4,5) = 3 ≥ 3` columns, and 2 < 3 at
N=3), 1-spaced N, 20 draws, **20/20 crossing**, and fits at N = 4–7 are attempted
and scored and genuinely fail. **min 8 at d=1 is real.** At the crossing the fits
are comfortably over-determined: `n_params` 5–15, rank = `n_params` always,
**rank-deficient in 0% of 24 runs, `N ≤ n_params` in 0%**, cond median 1.7–90,
training RMSE 0.04–1.32. So the number measures something.

What does not survive:

1. **The withdrawn claim is still published as confirmed** (*blocks
   publication*). `item3_linearity.md` prescribed four edits; only the SUMMARY
   one was applied. `reports/validation.md` §2 still contains "median 30
   (= `2*d*nmax`, the first N fitted) | **confirmed**", "it is **confirmed** at
   both d = 2 and d = 3", and "Beating default GAFF costs a number of points that
   is **exactly** linear in `d` — it is `2*d*nmax`, on the nose", labelled "the
   most important correction in this section". `docs/sampling.md` states the
   linear growth as fact and "beats default GAFF2 at the **hard minimum**,
   `N = 22`" with superseded numbers; `docs/limitations.md` repeats it. **No
   `docs/` page carries a superseded-grid banner.**
2. **"258 points to match the full-grid fit" is a survivor median** (*blocks
   publication*). `convergence.py`'s `_median` drops `None`s silently: **11 of 20
   runs never came within 0.1 of the floor** inside the 300-point budget.
   `validation.md` §4 records the 11/20; SUMMARY §2's headline row does not. On
   the rebuilt grids **7 of 8 seeds never reach it within 360 points**.
3. **"Clearly sublinear, 1.75x from d=1 to d=3" does not survive the rebuild.**
   Re-measured on the rebuilt grids: **12.0 / 13.0 / 31.5** (`nominal`/sobol),
   i.e. **2.63x** first-passage and **2.90x** sustained against linear = 3x —
   indistinguishable from linear. The d=3 crossing moved 21.0 → 31.5 (+50%)
   purely because the clean reference raised the GAFF2 bar.
4. **The headline medians are the best of four cells**, and the shipped design
   mode is worse: d=2 `nominal`/sobol 14.5 (quoted) vs `shared`/sobol 16.0 and
   `shared`/grid-random 18.0. The published min of 10 is also cell-selected —
   two published `gaff` cells have **min 7**.
5. **The §2 provenance caveat misstates its own number**: "with reduced term sets
   so that fits can start below `2*d*nmax`" — 12 and 14.5 come from the shipped
   full `gaff` {1,2,3,4,6} set; what enabled sub-`2*d*nmax` fits was `n_min = 4`
   plus the greedy search. And **"d=3 not yet re-measured" is false** — 21.0 is
   reported in `item3_linearity.md` §4 at identical status.
6. **"Selectable" is a fold-size guard, not identifiability.** 14/27/39 and
   39/89/64 reproduce exactly but are a closed-form function of
   `(n_columns, n_folds)` alone — no energies, no molecule. At that N the
   admitted full basis scores `rmse_cv` **0.76 … 266.75** kcal/mol (ccssco
   `shared` full-grid 3.6682, *worse than GAFF2*), and **the shipped greedy
   search never selects the full basis** — 47 of 71 columns even with all 576
   nodes. So "`2*d*nmax` CANNOT BE MET" is a statement about an object the
   package never fits at any budget. Relatedly, "rank-deficient in 100% of runs
   at `N = 2*d*nmax`" is an **arithmetic certainty** (columns always exceed N)
   and the forced fit interpolates (train RMSE 1e-10).
7. **The crossing is first passage of a very noisy curve.** Sustained crossings
   are 25–40% larger (15.0 / 18.5 / 43.5 vs 12.0 / 13.0 / 31.5); butanol seed 1
   goes 1.583, 1.838, 1.670, **4.695**, 2.086 … against a bar of 0.754.

On cost: **the unit is like-for-like** (`n_starts = 4` on both sides; full grids
cost 144 / 2,304 / 23,328 reference optimizations and the ratio is
unit-invariant) — but it is an **oracle** ratio, since you cannot know you
crossed without the full grid. The achievable budget is the held-out stop's 197 /
223 points, i.e. **2.9x and 26x**, not 39.7x and 277x. `convergence.py`'s own
docstring says conflating the two "misstates the method by an order of
magnitude". The published "17-40x saving" should be **7.9-40x** (the low end
silently drops the two shipped-`shared` d=2 cells at 7.89x and 9.6x), and
DESIGN §1 / `docs/sampling.md` state the full-scan cost a factor of `n_starts`
too low in their own unit while comparing a 5-deg d=2 grid with a 20-deg d=3 one.

Finally, **the match criterion's absolute 0.1 kcal/mol tolerance sets the sign of
the "superlinear" conclusion**: it is 33% of the d=2 floor and 5.7% of the d=3
floor, and below the project's own d=3 noise floor. Under a constant 10% relative
tolerance the d=2 → d=3 ratio is **2.2x** (`nominal`) and **0.86x** (`shared`,
i.e. *fewer* points at d=3) against the published "clearly superlinear, 4-6x".
`validation.md` already spots the `nominal`-vs-`shared` version of this defect
and does not draw the across-`d` one.

## Finding E — is the joint-vs-separate comparison fair, and does it survive?

**The published numbers reproduce, and then four of the four headline cells
change character on the rebuilt grids.** The instrument was validated first:
E's reimplementation reproduces the published `nominal` cells exactly (butanol
joint@47 0.4701 / 0.4776; ccssco joint@52 2.5119 / 2.5187) and the whole
coupling-vs-coverage table to four decimals, and its independently written
relaxed-scan generator reproduces the rebuilt butanol grid's own nodes to
**0.0007** on `E_MM` and **0.0013** on `E_ref`.

Three blocking findings:

1. **Every `shared` number in §3 predates the shipped fitter.** The fair JSONs
   were committed 2026-11-24; `ridge_auto` (default **on** in `shared`) landed
   2026-11-25. With today's defaults `nominal` reproduces to four decimals and
   `shared` moves hugely — and **the ridge rescues the separate side**, because
   the near-degenerate 1-D `shared` fits are exactly what it exists to fix:
   butanol fixed slice **2.3650 → 0.6443**, v1 chain **3.0645 → 0.6638**, ccssco
   chain **10.7810 → 3.4300**, while the joint fit barely moves (0.5303 →
   0.5071). So +0.791 → **+0.130**, "+0.676 to +4.499" → **−0.053 to +0.383
   (4 of 6 negative)**, and "in `shared` mode the separate approach breaks
   outright" **fails on butanol too** (best separate 0.6443 *beats* GAFF2).
2. **The primary cost axis was computed with `grid_n_starts = 1`; on the rebuilt
   grids it reverses all four cells.** A joint training point costs four
   reference optimizations on a 4-start grid. Paired, 25 draws, shipped fitter:
   butanol `nominal` **−0.8955 (8% win)**, butanol `shared` **−0.8479 (24%)**,
   ccssco `nominal` **−1.7204 (0%)**, ccssco `shared` **−1.8091 (0%)**. item4 §2
   predicted exactly this and said it "must be re-read, not assumed"; SUMMARY §3
   still carries the pre-rebuild numbers. It is a real dilemma rather than a
   slip: the joint side recovers the win at one start per point (+0.21…+0.31,
   100%), but a single-start reference is the defect §4 withdraws every old
   number over.
3. **A new cross-cutting ground-truth defect**: on the rebuilt ccssco grid the
   fit target is set by an **arbitrary tie-break at ~40% of sampled nodes**.
   Node selection is "lowest `E_ref`", but `E_MM` comes from that start's own
   geometry; **4 of 10** seeded nodes have starts tied in `E_ref` to <0.01 whose
   `E_MM` differs by **>1 kcal/mol (max 4.211)**. The two tie-breaks differ by
   **1.273** centred RMS — half the GAFF2 bar, and **every ccssco gap in §3 is
   below it**. (This is the same mechanism auditor C found from the symmetry
   side, reached independently.)

**Rebuilt-grid bottom line** (paired, held out, shipped fitter, equal points):
joint **wins butanol `nominal` +0.1233 (100%)** and **`shared` +0.3076 (100%)**
— *better* than published — and **loses ccssco `nominal` −0.2223 (12%)** and
**`shared` −0.3016 (12%)**, both inside the separate protocol's own start-to-start
spread (SD 0.483 / 0.885), so unresolved rather than reversed. At equal
*reference optimizations* it loses all four. So **`nominal`'s "fitting jointly
buys nothing" null survives and generalises; `shared`'s "identifiability"
mechanism does not.**

Fairness defects worth fixing: the separate side is quoted **with no error bar
and owns the larger one** (20 joint draws against one separate realization; over
four equally legitimate ETKDG starts the separate protocol spans 0.524–0.864 on
butanol and 2.138–3.281 on ccssco, while the bootstrap SE of the joint median is
0.0088 — and the quoted "resampling jitter 0.028" is the N=47→48 difference, not
a resampling estimate); **the comparison is scored only on the joint method's
native surface** (a cross-surface held-out test, fitting on one start's scan and
evaluating on another's, gives +0.0034 (48%), +0.0337 (56%), +0.1233 (46%),
−0.0720 (44%) — i.e. a coin flip, and at equal calls the separate method wins by
0.56–1.18); **"best of four protocols" is test-set selection** (three of the four
are post-hoc rules over one record set; against the separate *mean* instead of
its best, joint wins ccssco `nominal` by +0.105 instead of losing by −0.203); and
`frac_beating_gaff2` uses the full-grid bar for held-out scores. "All 240 joint
draws beat default GAFF2" is grid- and budget-specific: on the rebuilt grids it
is **28%** at N=12 (butanol) and **0%** at N=14 (ccssco).

Fairness machinery that holds up: the same `E_MM` and index-level zeroing on both
sides, one mean-centring code path applied identically, a genuine v1-style
relaxed comparator really does exist in the repo, the fixed slice really pins
(ptp exactly 0.0), and the leakage item4 §5 reports is real and **flatters the
separate side**. The project's pre-registered prediction that the coverage term
would shrink on the rebuilt grids is **refuted in 4 of 6 cells**.

## Finding F — how good is the test suite?

**Catch rate 14 of 17 deliberate bugs (82%); 10 of 13 in the package (77%), 3 of
3 in the benchmark glue, and the reverted instance-keying fix is caught.** Every
mutant was run against the full suite, one at a time, with a clean control
re-run confirming no contamination, and each survivor re-applied in a throwaway
copy to confirm it was behaviourally live.

**Baseline, and three published totals that are all wrong.** Clean
`git archive`: **908 passed, 20 skipped**; working tree: **926 passed, 2
skipped**. 928 collected in both; the gap is `reference/ParametrizANI_v1/`,
which is **gitignored and not shipped** — so the published "2 skipped" is only
reachable in a tree containing a directory the repository does not contain. The
reports give 874 (SUMMARY, CHANGES), 906 (a sub-report) and 571 (ENV.md); the
real number is **926**. "0 failed" is confirmed in both trees.

**The three survivors:**

1. **`reference.ReferenceSettings.energy_scale`, eV↔Hartree swapped (27.2x) —
   survives all 928 tests** (*blocks publication of the suite as a guard*). A
   27.2x error on every reference energy the package computes, invisible to the
   entire suite. `energy_scale` is named in no test and no benchmark; only 5 of
   928 tests are `needs_ml`, and the one real ANI-2x test asserts only
   `math.isfinite(res.e_ref)`. `fmax` is unscaled, so the convergence guard
   cannot catch it either. This is the exact failure class `reference.py`'s own
   docstring warns about — and the same class as the *live* 27x AIMNet2 unit bug
   the project reports in v1 (claim 1.8).
2. **`conformers.angle_errors`, periodic wrap dropped — survives** (*should
   fix*). Achieved 179.95 vs target −180.0 then reads as **359.95 deg** instead
   of 0.05, so every ±180-seam node the optimizer lands on the far side of is
   rejected as failed. The error is always over-estimated, so the failure is
   silent node loss **exactly where the seam and mirror guards look**. A
   byte-identical duplicate in `benchmarks/conformer_bench/geometry.py` **is**
   pinned by a test; the shipped one is pinned only for NaN. Affects "every node
   usable" and the 24-deg grid completeness claims.
3. **`store.PointStore._target_key`, periodic wrap dropped — survives** (*should
   fix*). Bug 7 on the store side, which `test_store.py`'s 16 tests never reach.
   And the shipped code still has the edge: it wraps *then* rounds, so
   `_target_key((180.0,))` and `_target_key((179.9999999,))` land in **two
   buckets for one node** (reachable only with `mode="continuous-random"`).

**The guards that matter are real.** Reverting the bug-3 instance-keying fix
(dropping the geometry re-measurement) **fails 4 targeted tests**, so the
project's most dangerous bug class is genuinely pinned. The bug-4 vacuity fix is
real: on a clean checkout `test_validation_{zeroing,audit,instance_keying}.py`
give **49 passed, 0 skipped**, and mutating the central-bond key kills 4 of the
14 DESIGN 6.1 tests. All 20 clean-checkout skips are accounted for (18 missing
gitignored v1 data, one inverted guard that can never run in the documented env,
one genuine molecular property). **No fake assertions**: zero
`if fixture is None: return`, no unfailable tolerances, and all 84 flagged
"both sides from the code under test" cases turn out to be legitimate
cross-checks.

**But 93 of 928 tests (10%) cannot fail from any code change**, and 63 of those
are the **regression pins for the headline claims** — they read
`reports/data/*.json` and assert the published numbers against themselves,
including "292.2 ± 13.1 K, 0/48 outside the band" (26 of 33 tests in
`test_acetanilide_24deg.py`, which failed under **0 of 17** mutants), "shared
joint fitting dominates by +0.676 to +4.499" (16 of 42 in
`test_validation_relaxed_scans.py`) and the 2.4543 alias cost. **380 of 928
(41%) sit in modules no mutant could make fail.** The glue premise holds
statically (9 modules import `gtfit`, 0 tests name its functions) yet all three
glue mutants died — because the floor assertions act as an indirect check; the
caveat is that a real glue bug would be **mis-attributed to the package**.

**A new defect found en route** (*should fix*): **five copies of eV→kcal/mol, one
different.** `benchmarks/ground_truth/mirror_repair.py:92` uses
23.060541945329334 against the package's 23.060547830619026 — 2.55e-7 relative
— applied to a fresh ANI-2x single point whose absolute value averages
**−276,190 kcal/mol** on acetanilide, i.e. **0.0705 kcal/mol per repaired node**.
No test pins `reference.EV_TO_KCAL` or asserts the five copies agree. That is
~20% of the 0.05 kcal/mol tolerance the "the repair is priced within 0.05" claim
is stated to (F's propagation to a full-grid RMSE, ≈0.0105, is labelled an
estimate, not a measurement).

Also: GROMACS export content is asserted only by `getsize > 0` (OpenMM XML by one
substring) while the AMBER path is validated against OpenMM *and* ParmEd to 1e-5;
162 of 561 definitions (29%, 56 public) are never named in `tests/` or
`benchmarks/`; `-m "not slow"` drops the 134.83 kcal/mol damage measurement; and
`test_every_committed_grid_step_is_alias_free_for_the_default_basis` covers **3
of 7** committed grids, with the one aliased grid kept out by design. Line
coverage could not be measured (`coverage` is not in the env and installing was
forbidden), so the untested-surface numbers are name- and mutation-level lower
bounds.
