# Auditor S — the stopping rule, the sampling default, `cv_tol`, the fold keying

*Authored by auditor S. Transcribed verbatim by the coordinator because the
harness refused the agent's own file write. Raw numbers and scripts were written
by the agent itself (`audit/S*.py`, `audit/S1_run_all.sh`, `audit/data/S*.json`).*

**Completed: S4 (fully), S1 (fully, except the one item noted), S2 (fully), S3
(floors + permutations + n_folds; held-out block computed but not analysed), S5
(fully).**

Independent adversarial audit. I did not write this code. Everything was
measured with code in `audit/S_*.py` through `parametrizani2.*` public API only.
Nothing from `benchmarks/**` or `tests/**` was imported or executed; I read them
to learn what was measured. The committed NPZ grids and `*_instances.json` were
read as **data** with my own reader (`audit/S_lib.py`).

**Harness validation first.** Before measuring anything I reproduced all five
published "full-grid fit (the floor)" numbers of `SUMMARY.md` §4 and all five
GAFF2 baselines, exactly, with my own loader and my own `FitData` construction:

| | butane | 1-butanol | ccssco | acetanilide | glycol |
|---|---|---|---|---|---|
| floor, quoted | 0.0092 | 0.2158 | 1.5006 | 0.7806 | 0.6545 |
| floor, **mine** | **0.0092** | **0.2158** | **1.5006** | **0.7806** | **0.6545** |
| GAFF2, quoted | 0.0693 | 0.7615 | 2.6769 | 1.9104 | 1.1635 |
| GAFF2, **mine** | **0.0693** | **0.7615** | **2.6769** | **1.9104** | **1.1635** |

So where I disagree below, it is not because I am measuring a different object.

---

## 1. Claims table

| claim (quoted) | reported | mine | verdict |
|---|---|---|---|
| "d=3, specified rule … fires **0/8**" | 0/8 | 0/8 (8 seeds) | CONFIRMED |
| "d=3, held-out (`nominal`) **8/8**, 216 [213–225], gap **+0.120**" | 8/8, 216 [213–225], +0.120 | 8/8, 216 [213–225], range 205–247, **+0.1197** | CONFIRMED |
| "d=3, held-out (`shared`) **8/8**, 223 [210–230], gap **+0.274**" | 8/8, 223 [210–230], +0.274 | 8/8, 223 [210–230], range 205–247, **+0.2743** | CONFIRMED (but see §5: the floor it is measured against is not the shipped configuration's) |
| "d=2, specified rule 14/20, 234 [192–326], +0.009" | 14/20, 234 [192–326], +0.009 | **14/20**, 234 [191–326], range 114–396, **+0.0086** | CONFIRMED |
| "d=2, held-out (`nominal`) **20/20**, 197 [196–198], +0.014" | 20/20, 197 [196–198], +0.014 | **20/20**, 197 [196–198], range 196–212, **+0.0144** | CONFIRMED |
| "d=1, held-out, shipped settings **0/20** … cannot fire on a 36-node grid" | 0/20 | **0/20**; derived analytically: cannot fire below **N = 188** at d=1 | CONFIRMED |
| "`N_min = max_heldout/fraction + window*batch` (**196** at d=2, **204** at d=3)" | 196 / 204 | 196 at d=2 ✓; at d=3 the earliest the criterion can fire on the project's own refit grid is **205** (204 is not a visited N: `n_min_fit = 10`, batch 3). The committed `heldout_ccssco.json` itself records `first_eligible_n = 205` | CONFIRMED BUT MISLEADING (off by one; the prose contradicts its own data file) |
| "at d=2 **6 of 8 runs stop exactly at `N_min`**" | 6 of 8 | In the 20-seed shipped-`cv_tol` run the table row comes from it is **10 of 20** (committed data agree: `n_stopped_at_first_eligible = 10`). "6 of 8" is from a separate 8-seed `cv_tol = 0.01` variant sweep | CONFIRMED BUT MISLEADING (denominator from a different experiment than the table it annotates) |
| "adaptivity is demonstrated only at d=3" | — | Confirmed and quantified: d=2 median stop − N_min = **+1 of 196 (0.5%)**, 10/20 at exactly N_min; d=3 **+11** (205→216), 1/8 at N_min | CONFIRMED |
| "the d=3 gap of **+0.120** sits *at* the ~0.1248 d=3 reference noise floor" | +0.120 vs 0.1248 | +0.1197 vs 0.1248 | CONFIRMED (auditor C's 0.38 would make it worse — §9) |
| "stop-N moves **under 3%** between `cv_tol = 1e-4` and `0.01`" | ≤2.7% | **0.0%**: ccssco held-out stop-N is *identical* (nominal 216→216, shared 223→223) | CONFIRMED |
| "where the specified rule's certification point moved **46%** (234 → 126)" | 46% | NOT MEASURED — ran out of budget (my attempt had a script defect, see §11). From reading the source: the 46% is **DESIGN 5.1 on the superseded grid at d=2**, the <3% is the **rebuilt** grid at d=3 — different grid, molecule and `d` | NOT CHECKABLE HERE; the two halves are not matched |
| "**no leakage**, asserted three ways including poisoning every held-out energy and checking the fitted `pk`/`phase` are **bit-identical**" | bit-identical | Reproduced and extended: poisoning every reserved node's `e_ref`/`e_mm` **in the grid arrays, upstream of the draw** leaves the fit **bit-identical** (max abs parameter change **0.0**) on butanol `shared`, butanol `nominal`, ccssco `shared`, while the reserve's score goes to 1.18e6 | CONFIRMED (but the test is structurally incapable of failing — §4) |
| "`SamplingSettings.mode` is now **`sobol`**" | sobol | `sampling.py:365` `mode: str = "sobol"`. `CHANGES_PRE_AUDIT.md` §4 item 8 is the false statement | CONFIRMED (SUMMARY right) |
| "**42 of 42** cell means favour sobol over **391** matched comparisons" (code docstring: "348 of 391", "43 adverse") | 42/42; 391; 348; 43 | 42/42 ✓ from committed JSON. But the committed raw curves hold **402** matched (N, cell) points, **359** favouring sobol, 43 adverse, **0 ties** — not 391/348. My own 8-cell study: **8/8** cells, **53 of 60** per-N means | CONFIRMED in direction; the counts 391 and 348 are **NOT REPRODUCED** (402, 359) |
| "the largest adverse point is **1.39 SE**" | 1.39 SE | Exactly reproduced from committed data (ccssco/nominal/cv0.05/N=31: +0.3174, SE 0.2279, t = +1.393); none reaches 2 SE. In my own study with a **paired** SE the worst adverse point is **t = +1.12** | CONFIRMED |
| "at `d = 3` the advantage (0.05–0.10) is **below the 0.12 noise floor**" | 0.05–0.10 | ccssco `shared` −0.0759, `nominal` −0.0454; glycol `shared` −0.0299, `nominal` −0.0352 — all below 0.12 | CONFIRMED |
| "**sobol moves the mean, not the variance**" | — | **sd(sobol)/sd(grid-random) median 0.729** over 60 (N, cell) points; sobol is the tighter arm in **46 of 60** | **NOT REPRODUCED** (the claim understates sobol, in the project's own favour) |
| "**'the advantage grows with `d`' does not survive** — the largest of five is a `d = 2` molecule" | — | My ordering (`shared`, cv=1e-4): acetanilide d=2 **−0.596** > ccssco d=3 −0.076 > glycol d=3 −0.030 > butanol d=2 −0.021. Largest **and** smallest are the two d=2 molecules | CONFIRMED |
| "**'6 points saved at d=2' reproduces exactly**" | 6 | NOT MEASURED — ran out of budget; my ladder (24, 48, …) cannot resolve 6 points and the fine-ladder run was killed | NOT CHECKABLE HERE (at my resolution) |
| "**'74 at d=3' does not reproduce**" | does not reproduce | Partly: in my 10-seed study only **1 of 10** grid-random and **2 of 10** sobol seeds come within 0.1 of the ccssco `shared` floor by N=420 — almost no crossing to compare, but not zero | CONFIRMED BUT MISLEADING ("never reached" is 8–9 of 10, not 10 of 10) |
| "`cv_tol` stays at `1e-4`" | 1e-4 | `types.py` `cv_tol: float = 1.0e-4` | CONFIRMED |
| "0.01 … costs **+0.054** (glycol) and **+0.356** (acetanilide) on the achievable floor" | +0.054 / +0.356 | At the stored row order, exactly: glycol 0.6545→0.7088 = **+0.0543**; acetanilide 0.7806→1.1367 = **+0.3561**. Over **25 row permutations** the acetanilide cost collapses to **+0.0764** (0.8769±0.1008 → 0.9533±0.1355, overlapping) and butane's +0.0581 to **+0.0072**. Glycol (+0.0613), butanol (+0.0671), ccssco (+0.0404) survive | glycol CONFIRMED; **acetanilide +0.356 NOT REPRODUCED as an effect** |
| "discarding **35–73%** of the selected terms" | 35–73% | butane 19→5 (74%), butanol 53→17 (68%), ccssco 41→31 (24%), acetanilide 33→19 (42%), glycol 23→9 (61%) | CONFIRMED (range is 24–74%) |
| "the published '0.05 costs 0.10–0.22 in shared mode' is confirmed" | +0.177 / +0.182 | Stored order: butanol **+0.1765**, ccssco **+0.1824**. Over 25 permutations: butanol **+0.2157**, ccssco **+0.1829** — still inside 0.10–0.22 | CONFIRMED (robust to the lottery) |
| "`k=5` is best or tied-best in all **four** cells tested and LOO is **never** better" | 4 cells; LOO never better | `item3_linearity.md` gives **six** cells. On the project's own protocol I get k=5 best in **0 of 6** cells and **LOO better than k=5 in 5 of 6**. The project's own table already contradicts "never" (butane `shared`: LOO 0.0819 < k=5 0.0852) | **NOT REPRODUCED** (protocol caveat in §7) |
| "`fitting._fold_indices` assigns CV folds by **row position**" | — | Confirmed at `fitting.py:1297` and by measurement | CONFIRMED |
| "Over 10 permutations: butane **0.0146 ± 0.0058**, butanol **0.2247 ± 0.0054**, ccssco 1.4992 ± 0.0007, acetanilide **0.8805 ± 0.1050**, glycol 0.6499 ± 0.0059" | as quoted | 50 permutations: butane **0.0154±0.0056**, butanol **0.2232±0.0052**, ccssco **1.5000±0.0014**, acetanilide **0.8753±0.0903**, glycol **0.6486±0.0060** | CONFIRMED |
| "They are **the optimistic end of a distribution**" (all five floors) | — | True at d≤2, **false at d=3**: the quoted value beats only **24%** (butane), **20%** (butanol), **4%** (acetanilide) of permutations — but **56%** (ccssco) and **84%** (glycol) | CONFIRMED BUT MISLEADING (two of five quoted floors are pessimistic) |
| "`full-grid fit` (**the floor**)" / gtfit: "the best energy fit the basis can achieve on every node" | the floor | With no model selection (`term_search="none"`, the real least-squares minimum of the same basis): butane **0.0042**, butanol **0.2085**, ccssco **1.4986**, acetanilide **0.6591**, glycol **0.5991**. The published value is **+0.1215** above it on acetanilide, **+0.0553** on glycol | **NOT REPRODUCED** — the quantity called "the floor" is not a floor |
| "the cost of stopping on the `nominal` model is **+0.0407** … margin ratio **4.7x thinner** … worst seed **+0.0977** against a 0.1 budget — **9.7x at d=1**" | +0.0407 / 4.7x / +0.0977 / 9.7x | +0.0407 median, +0.0977 max, ratio 4.74 — all reproduced exactly (d=1: 0.0104/0.0011 = 9.5x). But "4.7x thinner **margin**" is a ratio of *excesses*; the margins to 0.1 are 0.0914 and 0.0593, ratio **1.54**. And "9.7x at d=1" is the **d=1 excess ratio**, unrelated to "+0.0977 against a 0.1 budget" (0.0977/0.1 = 0.98) | CONFIRMED BUT MISLEADING (two unrelated quantities spliced) |
| surrogate "R² median **0.9993** (min **0.8256**)" | 0.9993 / 0.8256 | Exactly butanol's `r2_all` median/min; butane and ccssco medians are 1.0000 | CONFIRMED (the "median" is the worst of three — conservative) |
| surrogate "off by RMS **0.306** / max **1.11** at d=2 against a 0.05 tolerance — **44x** — and **226x** at d=3" | 44x / 226x | The factor is `2 × max / 0.05` (defined only in `part1…md`): 2×1.109/0.05 = 44.4; 2×5.641/0.05 = 225.6. Neither 0.306/0.05 (6x) nor 1.11/0.05 (22x) gives 44 | CONFIRMED BUT MISLEADING in SUMMARY (definition not carried with the number) |
| "`ProductionFitter.evaluate` now **raises** in `shared` mode" | raises | `driver.py:830` raises; `supports_grid_evaluation` is False in shared mode | CONFIRMED |
| "at d=3 the `shared` fit **never comes within 0.1 of its own floor at any budget tested** — best **1.6485** against 1.5006, up to N = 480 … **a ceiling, not a schedule**. This is new and unexplained." | a ceiling | **NOT a ceiling.** My learning curve (ridge off, 3 seeds) falls monotonically past 480: gap **+0.134** (480) → **+0.079** (720) → **+0.048** (1000) → **+0.019** (2000) → **+0.006** (4000) → **+0.002** (5832); crosses 0.1 at **N ≈ 550–600** | **NOT REPRODUCED** — it is a schedule |
| "**+0.148 of the measured stop gap is unreachable at any budget**" | +0.148 | NOT REPRODUCED. The learning curve closes it with N (ridge off, as measured). And under the **shipped** `ridge_auto=True` the full-grid shared fit is 1.6886, i.e. +0.1879 above the published floor at **every** N including all 5,832 nodes — so for the shipped configuration the gap is a scoring mismatch, not a sampling limit | **NOT REPRODUCED** |

---

## 2. S4 — the fold-keying defect (highest priority; it moves every floor)

`fitting._fold_indices(n, settings)` builds one seeded permutation of `range(n)`
and `array_split`s it into `k` blocks: fold membership is a function of **row
position only**. The final least-squares solve is permutation-invariant for a
fixed model, so the entire effect runs through **greedy model selection** — a
refit of the identical *set* of points in a different row order selects a
different model and reports a different floor.

**The question the reports do not answer: what *is* the quoted number?** It is
**the natural row order** — the grid's own lexicographic node order, the identity
permutation. My harness reproduces all five quoted floors exactly in that order.
It is neither the minimum nor the mean; it is one arbitrary draw whose percentile
varies wildly by molecule.

`audit/S4_fold_keying.py`, 50 permutations (`default_rng(10000+p)`, p = 0…49),
`shared`, ridge off, `random_state = 0`:

| molecule | d | quoted = natural | perm mean ± sd | perm range | z of natural | perms better | distinct models |
|---|---|---|---|---|---|---|---|
| butane | 1 | 0.0092 | 0.0154 ± 0.0056 | 0.0046–0.0223 | **−1.10** | 12/50 (24%) | 31 |
| 1-butanol | 2 | 0.2158 | 0.2232 ± 0.0052 | 0.2145–0.2337 | **−1.41** | 10/50 (20%) | 42 |
| ccssco | 3 | 1.5006 | 1.5000 ± 0.0014 | 1.4989–1.5074 | **+0.49** | 28/50 (56%) | 3 |
| acetanilide | 2 | 0.7806 | 0.8753 ± 0.0903 | **0.7797–1.1523** | **−1.05** | **2/50 (4%)** | 43 |
| glycol | 3 | 0.6545 | 0.6486 ± 0.0060 | 0.6290–0.6557 | **+0.99** | 42/50 (84%) | 29 |

My 50-permutation means agree with the reports' 10-permutation means to within
their own sd in all five molecules — **independent confirmation**. Answers:

* **Not the minimum, not a typical draw, not a neutral draw.** It is the natural
  order, which is near the *minimum* for acetanilide (4th percentile; min of 50 =
  0.7797 vs the quoted 0.7806) and near the 20–24th percentile for butanol and
  butane — but the **56th and 84th** for ccssco and glycol. SUMMARY's "(b) They
  are the optimistic end of a distribution" is false for two of the five numbers
  it covers. `item8_defaults.md` states it correctly for three molecules;
  SUMMARY generalised it.
* **Size.** For acetanilide the published 0.7806 sits in a distribution running
  to **1.1523** — a 48% spread. The "improvement delivered" of 1.130 for
  acetanilide becomes **1.035** at the permutation mean, 8% smaller.

**The mechanism, which the reports do not state.** `corr(n_params, full-grid
RMSE)` over the 50 permutations is **−0.99 / −0.94 / −0.89 / −0.85 / −0.93**
(butane / butanol / ccssco / acetanilide / glycol). The floor is essentially a
monotone function of *how many terms the row order let the greedy search buy*
before `cv_tol` cut it off (butanol 39–55 columns seen, quoted at 53;
acetanilide 19–35, quoted at 33). The published floors are the row orders that
bought the most terms.

**The same defect through a shipped knob.** `_fold_indices` seeds its
permutation with `FitSettings.random_state`, documented as a reproducibility
seed. Sweeping it 0…49 with rows untouched (`audit/S4b_fold_seed.py`):

| molecule | `random_state=0` (published) | mean ± sd | range | spread as % of the quoted floor |
|---|---|---|---|---|
| butane | 0.0092 | 0.0161 ± 0.0051 | 0.0046–0.0243 | **213%** |
| 1-butanol | 0.2158 | 0.2243 ± 0.0076 | 0.2097–0.2599 | **23%** |
| ccssco | 1.5006 | 1.5001 ± 0.0025 | 1.4989–1.5091 | 0.7% |
| acetanilide | 0.7806 | 0.8879 ± 0.1014 | 0.7581–1.1523 | **51%** |
| glycol | 0.6545 | 0.6502 ± 0.0083 | 0.6428–0.6935 | 7.7% |

**"The floor" is not a floor.** With no model selection at all
(`term_search="none"`: the unconstrained least-squares minimum of the *same*
basis on the *same* nodes, which has no row-order dependence),
`audit/S4c_true_floor.py`:

| molecule | published "floor" (greedy) | full basis (the real minimum) | published is above it by |
|---|---|---|---|
| butane | 0.0092 (19 params) | **0.0042** (31) | +0.0050 |
| 1-butanol | 0.2158 (53) | **0.2085** (71) | +0.0074 |
| ccssco | 1.5006 (41) | **1.4986** (51) | +0.0021 |
| acetanilide | 0.7806 (33) | **0.6591** (61) | **+0.1215** |
| glycol | 0.6545 (23) | **0.5991** (51) | **+0.0553** |

`benchmarks/validation/gtfit.py` documents the published quantity as "the best
energy fit the basis can achieve on every node". It is not: on acetanilide the
basis reaches 0.6591. Every "gap to its floor" in the project is a gap to an
arbitrarily-selected model, not to an achievable bound.

**Cross-check against the other auditors (requested).** I **agree** with auditor
A on the ridge-λ route: λ is escalated until `cancellation_ratio ≤ 10`, and the
selected model sets that ratio, so a different row order gets a different λ
(`audit/data/S5a_ridge_floor.json` records λ = 1e-7 / 1e-4 / 1e-3 / 1e-5 / 1e-6
at the natural order). I **agree in kind and extend in degree** with auditor G:
G's 0.404 kcal/mol over 5 orderings on a drug-like molecule against the 0.0152
disclosed for butanol is the same phenomenon I see as a **0.373 kcal/mol spread**
(0.7797–1.1523) on acetanilide over 50 orderings — i.e. the disclosed butanol
spread understates the drug-like case by ~25x on my data too. **No disagreement
with either.**

**Propagation, demonstrated.**
* `cv_tol` (§6): the headline "+0.356 acetanilide cost of `cv_tol=0.01`" is the
  difference of two opposite-tail draws of this lottery and is not resolved
  against it.
* `n_folds` (§7): changing `k` changes the fold partition exactly as changing the
  row order does, so the k-sweep and the lottery are the same experiment. On
  butane the entire k-sweep (0.0092–0.0246) lies inside the k=5 row-order range
  (0.0046–0.0223).
* the ridge λ (as above, and as auditor A measured directly).
* stop-N and stop gaps: **the stop itself is insensitive** — my
  `sobol`/`grid-random` and ridge-on/ridge-off runs all give the same stop-Ns to
  within one batch. The *gaps* inherit the defect only through the floor they are
  measured against.

---

## 3. S1 — the stopping rule, re-measured with my own loop

`audit/S1_stopping.py` re-implements both criteria from their specifications
(correction-change: max change of the exported correction on a 5 deg analytic
grid over the last k=5 refits < 0.05, plus the CV plateau, window reset on a
term-set switch; held-out driven by the package's own `HeldOutSplit`/
`HeldOutMonitor`, which are the artifacts under test). My own `FitData` path, my
own held-out RMSE with the training offset, my own full-grid scoring. Sampler
seed = run index.

Everything in the published table reproduces (§1). Two additions:

**Is the d=2 result adaptive, or `N_min` + noise? It is `N_min` + noise.** I
derived `N_min` from the shipped settings rather than from the formula
(`audit/S1c_nmin.py`): with `fraction = 1/6` → `period = 6`,
`min_heldout = max_heldout = 30`, the reserve is complete at **N = 180** exactly;
feeding the monitor a *perfectly flat* held-out curve it fires at
**188 / 196 / 205** for d = 1 / 2 / 3. The formula gives 188 / 196 / **204**; 204
is not a visited N at d=3, so the published 204 is off by one and disagrees with
the project's own `heldout_ccssco.json` (`first_eligible_n = 205`). Against that:
d=2 median stop **197** (N_min + 1, half a batch) with 10/20 at exactly 196; d=3
median **216** (N_min + 11) with 1/8 at 205. The d=2 number carries essentially
no information beyond the settings, exactly as the reports say — but the honest
figure from the table's own run is **10 of 20**, not 6 of 8.

**The shipped sampling default does not break it (good news).** The whole
stopping study ran under `grid-random` (`heldout_stopping.py:201` hard-codes it;
no CLI flag), while the shipped default is `sobol`, and
`HeldOutSplit.note_for_mode` itself warns that a *systematic* reserve under
`sobol` is not a simple random sample (a shipped test,
`test_a_systematic_reserve_is_not_fair_under_sobol`, measures the chi² failure).
I re-ran d=2 with `sobol`: stop-N **196 [196–200]** vs 197 [196–198]
(`nominal`), **200 [198–202]** vs 202 [198–212] (`shared`); gaps **+0.0148** vs
+0.0144 and **+0.0697** vs +0.0714. No material change. The caveat is real but
costs nothing at d=2 on this molecule.

---

## 4. S1 — leakage, and the leak the project did not test for

**Their test reproduces, and I strengthened it.** I poisoned every reserved
node's `e_ref` and `e_mm` with N(0, 1e6) noise **in the grid arrays, upstream of
the draw and the partition**, then ran the whole pipeline. On butanol `shared`,
butanol `nominal` and ccssco `shared` (210 train / 30 held each) the fitted
parameters are **bit-identical** (max absolute change in any `pk` or `phase`:
**0.0**) while the reserve's score goes 0.2491 → 1.18e6. The project's own test
is on a *synthetic* surface in *nominal* mode only, so this extends it to the
design mode that ships, on real molecules.

**But the test cannot fail.** `fitter.fit(train)` is handed only `train`, so the
assertion is structurally guaranteed unless `HeldOutSplit.partition` is itself
broken. `assert_no_leak` checks exactly two things: `point_id` disjointness and
`fit.n_points ≤ len(usable train)`. Neither can see the channels below.

**The channel the guard cannot see: `ActiveLoop._hint_for` (`driver.py:2845`)**
picks the **nearest already-computed point's geometry** as the warm-start hint
for a new point's reference optimization, with no regard for whether that point
is in the reserve. Since the relaxed branch (and so `E_ref`, `E_MM` and every
instance angle) depends on the start geometry, a reserved point's geometry can
determine a *training* point's energies, and vice versa. I counted it: **39 of
209 (18.7%)** training points on butanol and **35 of 209 (16.7%)** on ccssco have
a reserved point as their nearest already-computed neighbour.
`use_warm_start_hint` defaults `False`, so nothing ships leaking — but it is a
documented CLI flag (`--warm-start-hint`), `assert_no_leak` is silent about it,
and nothing warns when it is combined with `heldout=`.

**The meta-level leak: the rule's own defaults were chosen on the quantity the
rule predicts.** `window = 8`, `min_heldout = max_heldout = 30`,
`tol_kcal = 0.01` were selected by the `VARIANTS` / `VARIANTS_PAIRED` sweeps,
scored by *gap to the full-grid floor at the stop*, on the same three molecules
the rule is then reported on ("30 is the knee at d=3"). The reported gaps are
therefore in-sample w.r.t. the hyperparameter choice. The docstring is candid
about the selection; the reports do not discount the gaps for it.

---

## 5. S5 — the `nominal`-vs-shared cost, and the d=3 "ceiling" (it is not a ceiling)

**The arithmetic.** `+0.0407` median, `+0.0977` worst seed, ratio `4.74` all
reproduce exactly (the aggregate is missing from the `arms` block of
`heldout_butanol.json` but is recoverable from `runs_raw`). Two phrasings are
wrong:
* "margin ratio **4.7x thinner**": 4.74 is the ratio of *excesses*
  (0.0407/0.0086). The margins to the 0.1 budget are 0.0914 and 0.0593 — a ratio
  of **1.54**. The margin is 1.5x thinner, not 4.7x.
* "a worst seed of +0.0977 against a 0.1 budget — **9.7x at d=1**": the 9.7x is
  the **d=1 excess ratio** (0.0104/0.0011 = 9.5 in my run, 9.72 in theirs) and
  has nothing to do with 0.0977 or 0.1. As written it reads as 0.0977/0.1 = 0.98.

**The "ceiling" dies twice.**

*(a) The probe stopped at 8% of the grid.* `audit/S5b_learning_curve.py`,
ccssco, 3 seeds, ridge off, uniform random node subsets:

| N | 120 | 240 | 360 | **480** | 720 | 1000 | 1500 | 2000 | 3000 | 4000 | 5832 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `shared` RMSE (mean) | 2.051 | 1.728 | 1.682 | **1.634** | 1.580 | 1.549 | 1.526 | 1.520 | 1.514 | 1.506 | 1.502 |
| gap to 1.5006 (mean) | +0.550 | +0.227 | +0.181 | **+0.134** | **+0.079** | +0.048 | +0.025 | +0.019 | +0.013 | +0.006 | +0.002 |

Smooth, monotone, crosses 0.1 at **N ≈ 550–600**. No ceiling: the `shared` basis
(51 columns, condition number 6.5e4) simply has a slower learning curve than
`nominal` (31 columns, already at +0.025 by N=480). "a ceiling, not a schedule"
is **NOT REPRODUCED**; it is a schedule the probe did not run far enough to see.
(In my 10-seed S2 study 1/10 grid-random and 2/10 sobol seeds already get within
0.1 by N = 390–420, so even "never, at any budget tested" is not literally true.)

*(b) For the shipped configuration the gap is measured between two different
estimators.* This is a code fact: `gtfit.FLOOR_SETTINGS_OVERRIDES` sets
`ridge_auto = False` for every published floor, while the stopping arms use
`ProductionFitter(settings=FitSettings(design_mode=..., cv_tol=...))`, which
keeps the shipped `ridge_auto = True` and passes it straight through.
`audit/S5a_ridge_floor.py`:

| molecule | floor, ridge **off** (published) | full grid, ridge **on** (shipped) | λ | ridge cost |
|---|---|---|---|---|
| butane | 0.0092 | 0.0170 | 1e-7 | +0.0078 |
| 1-butanol | 0.2158 | 0.2677 | 1e-4 | **+0.0519** |
| ccssco | 1.5006 | **1.6886** | 1e-3 | **+0.1879** |
| acetanilide | 0.7806 | 0.7875 | 1e-5 | +0.0069 |
| glycol | 0.6545 | 0.6916 | 1e-6 | +0.0371 |

So the shipped configuration **cannot** come within 0.1 of the published d=3
floor at *any* N, including all 5,832 nodes: the ridge alone costs +0.1879.
Re-running my loop with the shipped `ridge_auto = True`:

| | gap vs the published (ridge-off) floor | gap vs the **same-regularisation** floor |
|---|---|---|
| ccssco `shared`, stop N 238 [228–251] | +0.2382 | **+0.0503** |
| butanol `shared`, stop N 201 [198–212] | +0.0755 | **+0.0236** |

Under the configuration that ships, the held-out stop lands **+0.050** (d=3) and
**+0.024** (d=2) from the best the shipped configuration achieves on the whole
grid — i.e. 79% and 69% of the shipped-configuration gap is ridge cost, not
stopping error.

A side consequence: the published stopping numbers **cannot be reproduced by
re-running the committed script with the shipped code**, because `ridge_auto`
landed 2026-11-25 (commit `4b0fb08`) while the held-out data was committed
2026-11-24 16:53 (commit `86662b0`). My ridge-off runs reproduce them; the
shipped defaults do not. (So the historical +0.0407 / +0.0714 / +0.2743 numbers
are *not* themselves ridge-contaminated — they simply no longer describe the
shipped configuration.)

Surrogate claims: R² 0.9993/0.8256 is butanol's `r2_all` median/min, confirmed;
44x and 226x are `2 × max / 0.05`, confirmed arithmetically, but that definition
appears only in `part1…md`.

---

## 6. S3 — `cv_tol`

Full-grid consistent `shared` floor at three tolerances, at the stored row order
and over 25 random row permutations:

| molecule | cv=1e-4 stored / perms | cv=0.01 stored / perms | cv=0.05 stored / perms |
|---|---|---|---|
| butane | **0.0092** / 0.0150±0.0056 | **0.0673** / 0.0222±0.0008 | **0.0732** / 0.1123±0.0147 |
| 1-butanol | **0.2158** / 0.2241±0.0055 | **0.2912** / 0.2912±0.0000 | **0.3923** / 0.4398±0.0097 |
| ccssco | **1.5006** / 1.5001±0.0018 | **1.5395** / 1.5405±0.0034 | **1.6830** / 1.6830±0.0000 |
| acetanilide | **0.7806** / 0.8769±0.1008 | **1.1367** / 0.9533±0.1355 | **0.9471** / 1.1843±0.1859 |
| glycol | **0.6545** / 0.6475±0.0065 | **0.7088** / 0.7088±0.0000 | **0.7088** / 0.7088±0.0000 |

Every bold number reproduces the published table to four decimals. The
*differences* do not survive equally:

* **glycol +0.054, butanol +0.075, ccssco +0.039: survive.** At
  `cv_tol ≥ 0.01` the selected model becomes unique (sd = 0.0000), so the cost is
  a clean comparison of a distribution against a point.
* **acetanilide +0.356: does not survive.** Over row orders the cost is
  **+0.0764** (0.8769 → 0.9533) and the distributions overlap almost completely
  (0.7806–1.1523 vs 0.8170–1.1896). The published figure is the difference
  between the **minimum** draw at 1e-4 (0.7806 is the smallest of 25) and an
  **upper-tail (≈ +1.4 sd)** draw at 0.01. A second symptom in the project's own
  table: for acetanilide `cv_tol=0.05` (0.9471) is *better* than `cv_tol=0.01`
  (1.1367), incoherent as an effect of loosening a tolerance — and the inversion
  disappears under the permutation average (0.8769 < 0.9533 < 1.1843).
* **butane +0.058: 8x overstated.** Over row orders the cost is **+0.0072**.

This matters because acetanilide is one of the two unseen molecules on whose
evidence the `cv_tol` decision was explicitly made. The decision still stands on
glycol, butanol and ccssco — but the single largest number supporting it is
noise.

The "0.05 costs 0.10–0.22 in shared mode" claim is confirmed and robust to the
lottery (butanol +0.1765 stored / +0.2157 permuted; ccssco +0.1824 / +0.1829).

**Held-out scoring (the "26 of 28 cells" claim): NOT MEASURED — ran out of
budget.** The numbers were computed and are in `audit/data/S3_cvtol.json` under
`"heldout"` (5 seeds, both design modes, both sampling modes, three tolerances)
but I did not tabulate or analyse them, so I give no verdict.

---

## 7. S3 — `n_folds`

`audit/S3b_nfolds.py` re-runs the protocol `item3_linearity.md` states
(N = 2·d·nmax, 20 grid-random draws, median full-grid RMSE):

| cell | N | k=3 | **k=5** | k=10 | LOO | best | reported (k3/k5/k10/LOO) |
|---|---|---|---|---|---|---|---|
| butane `nominal` | 10 | **0.1085** | 0.1171 | 0.1171 | 0.1171 | k3 | 0.0783/0.0764/0.0796/0.0796 |
| butane `shared` | 10 | **0.0972** | 0.1111 | 0.1088 | 0.1088 | k3 | 0.0799/0.0852/0.0819/0.0819 |
| butanol `nominal` | 20 | 0.7879 | 0.7002 | **0.6670** | 0.6725 | k10 | 0.7130/0.5624/0.5931/0.5652 |
| butanol `shared` | 20 | 0.8193 | 0.8415 | 0.8192 | **0.7769** | LOO | 0.6779/0.6203/0.7614/0.8251 |
| ccssco `nominal` | 30 | **2.9426** | 3.2011 | 3.2299 | 3.0970 | k3 | 3.4440/2.9110/3.3245/3.5688 |
| ccssco `shared` | 30 | **3.0420** | 3.2018 | 3.2371 | 3.1995 | k3 | 3.4901/3.0710/3.4462/3.6345 |

k=5 is best in **0 of 6** cells; LOO beats k=5 in **5 of 6**. **Caveat, stated
plainly:** my absolute values are systematically higher than theirs (~+0.03
butane, ~+0.15 butanol, ~+0.2 ccssco), so I have probably not reconstructed their
scoring convention exactly (theirs predates the "consistent" type-level floor my
harness uses) and I cannot claim their *numbers* are wrong. What I can claim:
* `SUMMARY.md` §2 says "**four** cells tested" where the fragment has **six**;
* "LOO is **never** better" is contradicted by the project's own table (butane
  `shared`: LOO 0.0819 < k=5 0.0852; the fragment even bolds LOO there) and by 5
  of my 6 cells;
* on the full grid (`audit/data/S3_cvtol.json`, `nfolds`) k=5 is best in only 2
  of 5 molecules (butane 0.0092, butanol 0.2158), tied in ccssco (1.5006 at
  k = 2, 3, 5, 10), and *beaten* by k=3 on acetanilide (0.7770 vs 0.7806) and by
  k=10 on glycol (0.6542 vs 0.6545);
* the whole comparison is confounded with the §2 lottery: on butane the entire
  k-sweep (0.0092–0.0246) lies inside the k=5 row-order range (0.0046–0.0223).
  The recommendation to keep `n_folds = 5` is not resolved against noise the
  project has itself measured.

LOO was skipped on ccssco and glycol in the full-grid sweep (5,832 folds per
candidate model does not finish); recorded as `skipped` in the JSON.

---

## 8. S2 — `sobol` vs `grid-random`, and the contradiction between two reports

**The contradiction.** `parametrizani2/sampling.py:365` is
`mode: str = "sobol"`; `types.py` is `cv_tol: float = 1.0e-4`. `SUMMARY.md` §7
item 10 is right and **`CHANGES_PRE_AUDIT.md` §4 item 8 is wrong** ("the defaults
are unchanged … `grid-random` and `cv_tol=1e-4` still ship" — half right:
`cv_tol` stayed, `mode` did not). A third inconsistency is inside the same file
as the default: the `Sampler` class docstring still says "the default instance is
the thesis recommendation (`grid-random`, 15 deg)". (Agrees with auditor H.)

**Was any published number measured under the other default?** Yes — claim 6 in
its entirety. `heldout_stopping.py:201` hard-codes `mode = "grid-random"` with no
CLI override, so every number in the stopping table, and the
+0.0407 / 4.7x / +0.0977 figures, were measured with the non-default sampler.
`stopping.py:75` likewise. `convergence.py`, `linearity.py`,
`defaults_study.py` run both modes. I re-ran the d=2 stopping study under `sobol`
and it does not move (§3), so the exposure is documented rather than damaging —
but it is undisclosed in SUMMARY §7 item 3.

**My own comparison** (`audit/S2_sobol.py`, 4 molecules × 2 design modes,
cv_tol = 1e-4, 10 seeds, nested prefixes of one draw order per (seed, mode),
every fit scored on the whole grid, ridge off):

| cell | d | mean diff (sobol − grid-random) | (seed,N) points favouring sobol | worst adverse **paired** t | reported cell mean |
|---|---|---|---|---|---|
| butanol `nominal` | 2 | −0.0184 | 60/90 | −0.95 (no adverse N) | −0.0109 |
| butanol `shared` | 2 | −0.0205 | 57/90 | +1.05 | −0.0378 |
| ccssco `nominal` | 3 | −0.0454 | 41/60 | +0.09 | −0.0572 |
| ccssco `shared` | 3 | −0.0759 | 42/60 | +0.48 | −0.0770 |
| acetanilide `nominal` | 2 | −0.1489 | 42/70 | +0.80 | −0.0979 |
| acetanilide `shared` | 2 | −0.5956 | 48/70 | −0.00 | −0.4798 |
| glycol `nominal` | 3 | −0.0352 | 71/80 | −0.67 | −0.0485 |
| glycol `shared` | 3 | −0.0299 | 62/80 | +1.12 | −0.0648 |

8/8 cells and 53/60 per-N means favour sobol (theirs: 42/42 cells, 359/402 per-N
means from the committed raw curves); at the level of individual (seed, N) draws
it is only **423/600 = 70.5%**, which is the weaker statement a reader should
have. The worst adverse point at a **paired** SE is t = +1.12, consistent with
their +1.39 at an unpaired SE (note their SE is unpaired although the arms share
seeds, so it is the conservative direction for them). Two corrections: the counts
**391** and **348** in SUMMARY and in the shipping `sampling.py` docstring do not
match the committed data (**402**, **359**); and "sobol moves the mean, not the
variance" is wrong in sobol's favour — sd(sobol)/sd(grid-random) has median
**0.729** and sobol is the tighter arm in **46 of 60**.

---

## 9. Cross-check the coordinator asked for (auditor C's 0.38 kcal/mol d=3 noise)

If the ccssco reference noise on the *fitted* surface is 0.38 rather than 0.1248
kcal/mol, then **both** d=3 stopping gaps (+0.1197 `nominal`, +0.2743 `shared`),
the whole +0.1879 ridge cost, and the entire d=3 half of my learning curve below
N ≈ 360 sit inside the reference noise. Nothing in my numbers contradicts C: my
d=3 measurements are *differences of two fits on the same grid*, so a shared
reference defect largely cancels in them — which is why my stop-Ns and my
sobol/grid-random differences stay meaningful — but every *absolute* d=3 gap I
report, and every d=3 gap in `reports/`, would be unresolvable. Concretely: at
0.38 the sentence "the d=3 gap of +0.120 sits *at* the noise floor" becomes "sits
at a third of the noise floor", and the claim that `shared` is worse than
`nominal` at d=3 by 0.155 also becomes unresolved.

---

## 10. Problems, with severity and a minimal reproduction

All commands assume `cd /Users/pabloarantes/Downloads/ParametrizANI2`,
`PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python`,
`export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2`.

**P1 — "the floor" is not a floor, and it is a lottery. blocks publication.**
Affects §4 floors table, every "gap to its floor", claims 6/7/8, the
improvement-delivered figures, and the headline 0.2158.
`$PY audit/S4_fold_keying.py --n-perm 50` and `$PY audit/S4c_true_floor.py`. Two
defects: (i) the quoted value is the natural row order, at the 4th percentile of
a 0.78–1.15 distribution for acetanilide; (ii) the quantity is a greedy
`cv_tol`-gated selection, 0.12 kcal/mol above the basis's actual least-squares
minimum on acetanilide, while the code's docstring calls it "the best energy fit
the basis can achieve".

**P2 — the d=3 "ceiling, not a schedule" claim is false. blocks publication.**
Affects SUMMARY §7 item 7 and `CHANGES_PRE_AUDIT.md` ("arguably the most
important open question").
`$PY audit/S5b_learning_curve.py --molecule ccssco --seeds 3` — gap falls
monotonically +0.134 (480) → +0.002 (5832), crosses 0.1 at N≈550–600. The probe
behind the claim stopped at 8% of the grid.

**P3 — the published floors and the shipped fitter use different
regularisation, so no published "gap to floor" describes the shipped
configuration. blocks publication.** `$PY audit/S5a_ridge_floor.py`, then
`$PY audit/S1_stopping.py --molecule ccssco --runs 8 --arms heldout --ridge-on`.
Floors are `ridge_auto=False`; the shipped fitter is `ridge_auto=True`. Ridge
cost +0.0519 (d=2), +0.1879 (d=3) — so at d=3 the shipped configuration cannot
reach the published floor at *any* N. Against the like-for-like floor the stop
gaps are +0.0236 and +0.0503, not +0.0714 and +0.2743.

**P4 — the published stopping numbers are not reproducible with the shipped
code. should fix.** `git log -S ridge_auto -- parametrizani2/types.py`
(2026-11-25, `4b0fb08`) vs `git log -- reports/data/heldout_ccssco.json`
(2026-11-24, `86662b0`). Re-running `heldout_stopping.py` today ridges every
`shared` arm. My ridge-off runs reproduce the table; the shipped defaults do not.

**P5 — the acetanilide `cv_tol` cost (+0.356) is inside its own row-order noise.
should fix.** `$PY audit/S3_cvtol.py --perms 25 --seeds 5`. Over 25 permutations
the cost is +0.0764 with overlapping distributions; the published figure is
min-draw minus upper-tail-draw. The decision survives on glycol/butanol/ccssco.

**P6 — the `n_folds` claim is wrong as stated in SUMMARY. should fix.**
`$PY audit/S3b_nfolds.py`. "four cells" should be six; "LOO is never better" is
contradicted by the project's own butane-`shared` row and by 5 of my 6 cells; and
the comparison is confounded with P1.

**P7 — counts 391/348 do not match the committed data (402/359). minor, but it
ships in the code.** `sampling.py` `SamplingSettings.mode` docstring and SUMMARY
§7 item 10; recount over `reports/data/item8_defaults.json`.

**P8 — `N_min` at d=3 is 205, not 204. minor.** `$PY audit/S1c_nmin.py`. The
report's own data file records 205.

**P9 — "6 of 8 runs stop at N_min" annotates a 20-run row. minor.** The figure
from the table's own run is 10 of 20:
`$PY audit/S1_stopping.py --molecule butanol --runs 20 --arms heldout` reports
`at-1st=10`.

**P10 — "sobol moves the mean, not the variance" is wrong. minor** (it
understates the project's own result). `$PY audit/S2_sobol.py` — median sd ratio
0.729, sobol tighter in 46/60.

**P11 — two misleading splices in SUMMARY. minor.** "margin ratio 4.7x thinner"
is a ratio of excesses (margins differ by 1.54x); "worst seed of +0.0977 against
a 0.1 budget — 9.7x at d=1" glues the d=1 excess ratio onto an unrelated
sentence; "44x"/"226x" are `2×max/0.05` and the definition is not carried with
the number.

**P12 — a latent leak channel the no-leak guard cannot see. should fix.**
`$PY audit/S1b_leakage.py`. `ActiveLoop._hint_for` (`driver.py:2845`) hands a
*reserved* point's geometry to a *training* point's reference optimization for
17–19% of training points when `use_warm_start_hint=True` (a documented CLI
flag); `assert_no_leak` checks only id-disjointness and a row count. Also: the
rule's own `window`/`min_heldout`/`max_heldout`/`tol_kcal` were selected by
scoring variants on the gap-to-floor on the same three molecules, so the reported
gaps are in-sample w.r.t. that choice.

**P13 — `CHANGES_PRE_AUDIT.md` §4 item 8 states a false shipped default. minor**
(already reported by auditor H; recorded for agreement).
`grep -n 'still ship' reports/CHANGES_PRE_AUDIT.md`;
`grep -n 'mode: str' parametrizani2/sampling.py`. `Sampler`'s own docstring also
still names `grid-random` as the default.

**P14 — claim 6 was measured entirely under the non-default sampler,
undisclosed in SUMMARY. minor.**
`grep -n 'grid-random' benchmarks/validation/heldout_stopping.py`. Harmless at
d=2 on butanol (my `--sample-mode sobol` run moves nothing), but
`HeldOutSplit.note_for_mode` says the reserve's fairness argument does not hold
under the shipped `sobol`, and SUMMARY §7 item 3 does not mention it.

---

## 11. Reproduction, seeds, and what I could not check

Interpreter `/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python`, cwd =
repo root (never installed; `parametrizani2` resolves from the repo). CPU only,
`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2`. Branch `audit`; no
git write commands were run; I wrote only inside `audit/`.

```bash
$PY audit/S_floor_check.py                                   # harness validation
$PY audit/S4_fold_keying.py --n-perm 50                      # S4, perms 10000+p, p=0..49
$PY audit/S4b_fold_seed.py                                   # S4, random_state 0..49
$PY audit/S4c_true_floor.py                                  # the unconstrained minimum
$PY audit/S1c_nmin.py                                        # N_min, derived
$PY audit/S1b_leakage.py                                     # poison + the hint channel
zsh audit/S1_run_all.sh                                      # the whole S1 sweep
$PY audit/S5a_ridge_floor.py                                 # the ridge-vs-floor mismatch
$PY audit/S5b_learning_curve.py --molecule ccssco --seeds 3  # the "ceiling"
$PY audit/S3_cvtol.py --perms 25 --seeds 5                   # cv_tol + n_folds (full grid)
$PY audit/S3b_nfolds.py                                      # n_folds, project protocol
$PY audit/S2_sobol.py --molecules butanol ccssco acetanilide glycol --runs 10
```

`audit/S1_run_all.sh` runs, in order: butane d=1 20 seeds shipped reserve; butane
d=1 20 seeds with the documented d=1 deviation (`--fraction 0.2 --min-heldout 5
--max-heldout 5 --window 5`); butanol d=2 20 seeds; ccssco d=3 8 seeds; ccssco
`--cv-tol 0.01`; butanol `--ridge-on`; ccssco `--ridge-on`; butanol
`--sample-mode sobol`.

**Seeds.** Sampler seed = run index (0…19, or 0…7 at d=3). Fold seed
`FitSettings.random_state = 0` except `S4b` (0…49). Row permutations
`numpy.default_rng(10_000 + p)`, p = 0…49 (S4) / 0…24 (S3). Learning-curve
subsets `numpy.default_rng(20_000 + s)`, s = 0…2. Poison noise
`numpy.default_rng(777)`. Held-out split: the package's own (`seed=0` → period 6,
phase 5). One validation worth noting: starting the held-out refit loop at the
first N with a complete reserve instead of at `n_min_fit` gives **identical**
stop-Ns (checked, `audit/data/S1_fullsweep_check.json`) — refits below
`min_heldout` are kept out of the plateau history by the monitor, so this
shortcut is exact.

**What I could not check here.**
* The "specified rule's certification point moved 46% (234 → 126)" on the
  rebuilt grid: **NOT MEASURED — ran out of budget.** My attempt
  (`audit/data/S1_corr_butanol_cvtol01.json`, `…cvtol05.json`) is **invalid and
  must be ignored**: `audit/S1_stopping.py` applies `--cv-tol` to the floors
  only, not to the arm fits, so those two runs are duplicates of the 1e-4 run
  with mislabelled floors. One-line fix, not applied, because you asked for no
  new measurements.
* The "26 of 28 cells" held-out `cv_tol` claim: raw numbers exist in
  `audit/data/S3_cvtol.json` under `"heldout"` but unanalysed. **NOT MEASURED —
  ran out of budget.**
* "6 points saved at d=2": my ladder is too coarse and the fine-ladder run
  (`audit/S2b_fine_ladder.sh`) was killed. **NOT MEASURED — ran out of budget.**
* The glycol d=3 learning curve (to show the "ceiling" result is not
  ccssco-specific): queued, killed before starting. **NOT MEASURED.**
* LOO on the 5,832-node ccssco and 1,728-node glycol grids: not affordable
  (5,832 solves per candidate model); recorded as `skipped` in the JSON.
* Anything needing the v1 AIMNet2 model file, MD trajectories, or AmberTools
  round-trips: outside my scope, not attempted.

**Disk.** The volume went from 6.3 GiB free at my start to 4.8 GiB at the end.
**No run of mine failed for disk**; my artifacts total well under 10 MB. I killed
one of my own runs (`S3_cvtol.py`'s LOO on ccssco) for being unaffordable in
*time*, not disk, and restarted it with LOO capped — the S3 numbers above are
from the restarted, complete run.

---

## Summary

1. My harness reproduces all five published floors and GAFF2 baselines exactly,
   and **every number in the claim-6 stopping table** (0/8; 8/8 216/+0.120; 8/8
   223/+0.274; 14/20 234/+0.009; 20/20 197/+0.014; 0/20) with an independently
   written loop.
2. **The published "floor" is a lottery ticket.** It is the *natural row order*:
   the 4th percentile of 0.78–1.15 for acetanilide, the 20–24th for
   butanol/butane, but the 56th and 84th for ccssco/glycol — so SUMMARY's blanket
   "optimistic end" is wrong for two of five. Confirms auditors A and G; no
   disagreement.
3. **And it is not a floor.** With no model selection the same basis reaches
   0.6591 on acetanilide against the published 0.7806. Mechanism:
   `corr(n_params, RMSE) ≈ −0.9` — the quoted orders are the ones that bought the
   most terms.
4. **The d=3 "ceiling, not a schedule" is false.** The gap falls monotonically
   +0.134 (N=480) → +0.079 (720) → +0.002 (5832) and crosses 0.1 at N≈550–600.
   The probe stopped at 8% of the grid.
5. **The published floors are unregularised while the shipped fitter is ridged**
   (+0.0519 d=2, +0.1879 d=3), so at d=3 the shipped configuration cannot reach
   the published floor at any N; like-for-like the stop gaps are +0.0236 and
   +0.0503.
6. Consequently the published stopping numbers **cannot be reproduced by
   re-running the committed script with the shipped code** (`ridge_auto`
   postdates the data by one day).
7. d=2 is `N_min` + noise (median +1 of 196, **10/20** at exactly N_min — not "6
   of 8", which is a different 8-seed run); d=3 is genuinely adaptive (+11, 1/8).
   `N_min` at d=3 is **205**, not 204.
8. No leakage confirmed and strengthened (bit-identical in `shared` on real
   molecules), but the test cannot fail; the real channel is `_hint_for`, which
   would feed reserved geometries to 17–19% of training points under a documented
   CLI flag, invisibly to `assert_no_leak`.
9. `sobol` ships (SUMMARY right, `CHANGES_PRE_AUDIT.md` wrong) and wins 8/8 of my
   cells — and it *also reduces* the variance (sd ratio 0.729), contrary to the
   project's own more modest claim. Counts 391/348 should be 402/359.
10. `cv_tol = 1e-4` survives on glycol/butanol/ccssco, but the headline
    **acetanilide +0.356 is inside its own row-order noise** (+0.0764 over 25
    permutations); the `n_folds` claim ("four cells", "LOO never better") is wrong
    as stated and confounded with the same lottery.
