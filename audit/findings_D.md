# Audit D — "points to beat GAFF2": measurement or artifact?

*Authored by auditor D. Transcribed verbatim by the coordinator because the
subagent harness refused the agent's own file write ("Subagents should return
findings as text, not write report files"). Scripts and raw data were written by
the agent itself: `audit/D_lib.py`, `audit/D{1,2,3,4,4b,4c}_*.py`,
`audit/D_{smoke,time,report_tables}.py`;
`audit/data/D{1_schedule,2_crossing,3_determinacy,4a_ratios,4c_match_probe,_smoke}.json`
plus `audit/data/D{2,4c}_run.log`.*

**Instrument.** `audit/D_lib.py` reads the ground-truth `.npz` with plain numpy
(data, not code) and uses only `parametrizani2.{types,fitting,sampling,topology}`.
Nothing from `benchmarks/**` or `tests/**` is imported, copied or executed. The
relative-energy RMSE definition (mean-centre both surfaces over usable nodes), the
`cv_rmse` fold-size cap, `np.array_split` fold sizes and the design-matrix column
counts are all **re-derived** in that file. Validation that the instrument is
sound: it reproduces the published GAFF2 bars **0.0693 / 0.7615 / 2.6769** exactly
and the published `nominal` floors **0.0171 / 0.2997 / 1.7546** exactly
(`audit/data/D_smoke.json`).

Interpreter `/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python` (3.12.13,
NumPy 2.4.6), cwd = repo root, `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
OPENMM_CPU_THREADS=2`, CPU only. Seeds 0–23 (D2/D3), 0–7 (D4c). `ridge_auto=False`
(the benchmark convention, and the condition the published numbers were measured
under — the auto ridge postdates them).

---

## 1. Claims table

| claim (quoted) | reported | mine | verdict |
|---|---|---|---|
| "20 and 30 are identically `n_min`, the first N at which a fit was attempted. The study could not have reported a smaller number." | censored | `convergence.py`: `n_min = 2*d*nmax`, batch `= d`; nominal/sobol medians are **exactly 20.0 and 30.0**, with **17/20** and **14/20** runs reported *at* `n_min` | **CONFIRMED** |
| "points to beat default GAFF2 … median **12** (IQR 10–13, min 8)" (d=1) | 12 | **12.0** (IQR 10.8–13.0, min **8**, max 15, 24/24 crossed), rebuilt grid | **CONFIRMED** |
| "median **14.5** (IQR 13–18, min 10)" (d=2) | 14.5 | **13.0** (IQR 12.0–15.5, min **9**, max 19) rebuilt grid; the 14.5 is exactly reproducible from the stored superseded-grid values | **CONFIRMED BUT MISLEADING** (cell-selected; see F3/F4) |
| d=3 crossing: "not yet re-measured" | — | it **was** measured: item3 reports **21.0** on the superseded grid; on the rebuilt grid I get **31.5** (`nominal`) / **30.0** (`shared`) | **NOT REPRODUCED** (the cell is false) |
| "*measured on the superseded grids and with **reduced term sets** so that fits can start below `2*d*nmax`*" | provenance of 12/14.5 | 12/14.5 come from term config **`gaff` = {1,2,3,4,6}**, the shipped full set. What lets fits start below `2*d*nmax` is `n_min=4` + the greedy search (1–5 terms selected) | **NOT REPRODUCED** (caveat misstates its own number) |
| "the d=1 -> d=2 ratio is **1.21, not 2.0**" | 1.21 | 14.5/12 = 1.208 ✓; on rebuilt grids **1.08** (`nominal`) / **1.17** (`shared`) | **CONFIRMED** |
| "d=1 crosses *above* `2*d*nmax` (12 vs 10) while d=2 crosses *below* it (14.5 vs 20)" | above / below | rebuilt: d=1 **12 > 10** ✓, d=2 **13–14 < 20** ✓, **d=3 30–31.5 ≈ 30**, i.e. *at* it | **CONFIRMED** (d=1/d=2) |
| item3: "measured growth is **1.75×** from d=1 to d=3, where linear is 3×" / "clearly sublinear" | 1.75× | rebuilt grids, first-passage **2.63×** (`nominal`) / **2.50×** (`shared`); sustained **2.90×** / **3.20×** | **NOT REPRODUCED** |
| "a zero-correction control, `E_MM` alone, beats GAFF2 on none of the three molecules" | none | 1.0645 / 1.6097 / 3.4912 vs bars 0.0693 / 0.7615 / 2.6769 — beats none, by 1.3–15× | **CONFIRMED** |
| "the GAFF2 bar is a *different threshold at each d*: 0.069 / 0.762 / 2.677" | 45× span | bars reproduced exactly; span **38.6×** on rebuilt grids (45.4× on the superseded ones the crossing was measured against) | **CONFIRMED BUT MISLEADING** (§2 mixes grid generations) |
| "At `N = 2*d*nmax` the forced full basis is rank-deficient in **100%** of runs" | 100% | **100%** in all 6 cells — and columns (11/21/31 `nominal`, 31/71/51 `shared`) always exceed N, so rank ≤ N < columns is an **arithmetic certainty**; the forced fit **interpolates** (train RMSE 9e-11 … 1e-9) | **CONFIRMED BUT MISLEADING** |
| "the `2*d*nmax` arithmetic counts the cos/sin pairs but omits the global energy offset" | the cause | true in `nominal` (11 = 10+1); in `shared` the excess is 3.1×/3.6×/1.7× and has nothing to do with the offset | **CONFIRMED BUT MISLEADING** |
| "N for the full basis to be *selectable*, `nominal`: **14 / 27 / 39**" | 14/27/39 | **14 / 27 / 39** (loo 12/22/32), from my own column counts + my own fold-size arithmetic | **CONFIRMED** |
| "… `shared` (the shipped default): **39 / 89 / 64**" | 39/89/64 | **39 / 89 / 64** (loo 32/72/52) | **CONFIRMED** |
| "the full `gaff` basis becomes selectable only at ~1.25x its column count" | ~1.25× | 1.254–1.286 | **CONFIRMED** |
| "selectable" as a point-count *requirement* (item3 rec. 1: "For the shipped `shared` mode on butanol that is **89 points**") | a real minimum | at N=89 the forced full basis has `rmse_cv` = **10.02** kcal/mol (ccssco `nominal` at N=39: **266.75**); and the greedy search **never selects the full basis** — max 25 of 71 columns anywhere in my sweep and only **47 of 71 with all 576 points** | **CONFIRMED BUT MISLEADING** |
| fits at the crossing are exactly determined? (D3) | not claimed | at N = crossing ±2 and at `2*d*nmax`: `n_params` 5–15, rank = `n_params`, **rank-deficient 0%**, **`N ≤ n_params` in 0% of 24 runs**, cond median 1.7–90 | **the crossing fits are NOT saturated** |
| "points to match the full-grid fit: — / **60** (`shared`) / **258** (`shared`)" | 60 / 258 | provenance confirmed (`convergence_summary.json`, shared/sobol). But **258 is the median of the 9/20 runs that reached it — 11/20 never did within 300 points.** Rebuilt grids: d=2 **≈81**, d=3 **not reached within 360 points by 7 of 8 seeds** | **NOT REPRODUCED** (d=3); **CONFIRMED BUT MISLEADING** (d=2) |
| item3/SUMMARY: "the **17-40×** saving over a full relaxed scan is real either way" | 17–40× | the eight published cells give **7.89× – 40.08×**; the two shipped-`shared` d=2 cells are **7.89×** and **9.6×** | **NOT REPRODUCED** |
| "full relaxed grid, for scale: 36 / 576 / 5,832" vs the crossing — like-for-like in reference optimizations? | implicit | `n_starts = 4` on **both** sides (grid meta; cross-check 7,488/1,872 = exactly 4.0) → full grids cost **144 / 2,304 / 23,328** reference optimizations and the ratio is **unit-invariant** | **CONFIRMED** (unit is like-for-like) |
| …but the crossing N as a *budget* | "headline number" | the N is an **oracle** quantity (needs the full grid to know you crossed). The achievable stop (§7.3) is 197 / 223 points = **2.9× / 26×**, not 39.7× / 277× | **CONFIRMED BUT MISLEADING** |
| item3 ratios 4.3× / 5.6× / 10.1× / 1.75× / 1.4× / 45×, and all 12 selectability ratios | as stated | every one checks out (`audit/data/D4a_ratios.json`, zero mismatches) | **CONFIRMED** |
| §4 "full-grid fit (the floor): **0.0092** / **0.2158** / 1.5006" | floors | ccssco **1.5006** reproduced exactly; butane **0.0054–0.0112** and butanol **0.2253–0.2722** depending on the `E_MM`/instance-list pairing — the published pair needs type-level instance angles my instrument does not reconstruct | **NOT CHECKABLE HERE** (butane, butanol) |
| validation.md §3: "Beating default GAFF costs a number of points that is **exactly** linear in `d` — it is `2*d*nmax`, on the nose" (still present) | "confirmed" | this is the **withdrawn** claim, still asserted as confirmed | **NOT REPRODUCED** |

---

## 2. Findings

### D1 — Is the replacement number censored too? **No, not in the way the original was.**

The two schedules, read off the code and confirmed against the committed JSON
(`audit/data/D1_schedule.json`):

| | withdrawn (`convergence.py`) | replacement (`linearity.py`) |
|---|---|---|
| `n_min` | `2*d*nmax` = 10 / 20 / 30 | **4** |
| N grid | **batched**, step = `d`; observed irregular (ccssco: 30, 32, 33, 35, 36, 38, 39, 41 — some proposals miss the grid) | **1-spaced**, 4, 5, 6, … |
| term set | `gaff` {1,2,3,4,6} | `gaff` (headline), plus `n123` and `n3fixed` as controls |
| draws | 20 | **20** (a median of 14.5 is the mean of the 10th and 11th of 20 sorted values — reproduced 14.5, IQR 13–18, min 10, max 23 from the stored list) |
| censoring | median = `n_min` **exactly**, 17/20 and 14/20 runs *at* `n_min` | median 12 / 14.5 / 21 ≫ 4; **20/20 crossed** in every `gaff` cell → not truncated at either end |

`n_min = 4` is the genuine floor, verified: `cv_column_cap(4,5) = 4 − ceil(4/5)
= 3 ≥ 3` columns (offset + one cos/sin pair), and `cv_column_cap(3,5) = 2 < 3`.

**The reported minima are not the schedule's floor.** Fits were attempted *and
scored* at N = 4, 5, 6, 7 in every run, and **0/20 runs crossed before N = 8** on
any of the three molecules — so the sub-8 region was genuinely explored and
genuinely failed. min 8 (d=1) is real. **But min 10 at d=2 is not the minimum in
the published data**: the `gaff/nominal/grid-random` and `gaff/shared/grid-random`
cells both have **min 7**. SUMMARY quotes the min of the single cell it chose.

Repro: `$PY audit/D1_schedule.py`

### D2 — Re-measurement on the rebuilt grids

24 seeds, N = 4 → 36/48/56 in steps of 1, both design modes, both samplers, three
scorings, two crossing definitions (`audit/data/D2_crossing.json`, `D2_run.log`):

| molecule | cell | bar | **first (full grid)** — the project's definition | **sustained** | **held-out** | **training** |
|---|---|---|---|---|---|---|
| butane | `nominal`/sobol | 0.0693 | **12.0** (IQR 10.8–13.0, 8–15) | 15.0 | 13.0 | **4.0** |
| butane | `shared`/sobol | | 12.0 (11.0–13.0, 8–14) | 15.0 | 13.0 | 4.0 |
| butanol | `nominal`/sobol | 0.7615 | **13.0** (12.0–15.5, 9–19) | 18.5 | 13.0 | **4.0** |
| butanol | `shared`/sobol | | 14.0 (12.0–17.0, 10–22) | 20.0 | 14.0 | 4.0 |
| butanol | `shared`/grid-random | | 17.0 (15.8–18.2, 10–25) | 21.5 | 17.0 | 4.0 |
| ccssco | `nominal`/sobol | 2.6769 | **31.5** (26.5–33.2, 10–43) | 43.5 | 31.5 | **4.0** |
| ccssco | `shared`/sobol | | 30.0 (26.5–35.0, 10–43) | 48.0 | 30.0 | 4.0 |

Four things come out of this.

1. **The project scores on the full grid** (confirmed in `validation.md` §2 and in
   `linearity._crossing_one`: `gt.rmse_against_reference` over every usable node).
   That is the defensible choice of the three: scored on its **own training points**
   the fit beats GAFF2 at **N = 4 in every single cell** — the very first fit — and
   scored **held out** the answer moves by at most 1 point at d=2/d=3 (N ≪ grid) but
   by +1 at d=1, where 12 of 36 nodes (33%) are training points. So the published
   number is *not* an artifact of the scoring set; but the number is only meaningful
   *because* full-grid scoring was used, and that is not stated next to the headline.
2. **The crossing is a first-passage statistic of a noisy curve, and the curve is
   very noisy.** Butanol seed 1 (published data) goes 1.583, 1.838, 1.670, **4.695**,
   2.086, 1.925 … against a bar of 0.754. The *sustained* crossing — the smallest N
   beyond which the fit never again rises above the bar — is **15.0 / 18.5 / 43.5**
   (`nominal`) against first-passage 12.0 / 13.0 / 31.5, i.e. **25–40% larger**. Both
   are honest numbers, but "points to beat default GAFF2" naturally reads as the
   second, and the first is reported.
3. **The d=3 number does not survive the grid rebuild.** 21.0 (superseded) →
   **31.5** (rebuilt), +50%, because the contaminated reference had made GAFF2 look
   worse (bar 3.1982 → 2.6769). Consequence: item3's and SUMMARY's "clearly
   sublinear, 1.75× from d=1 to d=3 where linear requires 3×" becomes **2.63×**
   (first-passage) and **2.90–3.20×** (sustained) — **indistinguishable from
   linear**. The withdrawal of the original claim is methodologically right, but the
   *replacement conclusion drawn from it* is wrong on the corrected grids. Ironically
   the withdrawn d=3 value (30) is close to what an uncensored measurement on a clean
   grid gives (30.0–31.5).
4. **Term-set dependence is small and non-monotone**: `n123` (nmax 3, so `2*d*nmax`
   drops 40%) moves the median by −6.0 to +1.5 points (12.0→12.5, 13.0→12.0,
   31.5→25.0). So `2*d*nmax` does not set the crossing — item3's decisive test
   reproduces in sign on the rebuilt grids.

Repro: `$PY audit/D2_crossing.py` (~15 min), then `$PY audit/D_report_tables.py`

### D3 — Are those fits exactly determined? **No. And "selectable" does not mean what it reads as.**

`audit/data/D3_determinacy.json`:

* **At the crossing the fits are comfortably over-determined.** At N = crossing ±2
  and at `2*d*nmax`: `n_params` 5–15, `rank == n_params` always, **rank-deficient in
  0% of 24 runs**, **`N ≤ n_params` in 0% of runs**, condition number median 1.7–90
  (max 1.9e4 in butane `shared`). Training RMSE 0.04–1.32 kcal/mol — nowhere near
  zero. So the "N to beat GAFF2" is **not** taken from a saturated fit. This is the
  one place the project's number is more robust than the brief suspected.
* **The CV column cap is not binding at the crossing** either: cap 8–26 against
  max selected 7–19.
* **"Rank-deficient in 100% of runs at `N = 2*d*nmax`" is a tautology, not a
  measurement.** The full basis has 11/21/31 (`nominal`) and 31/71/51 (`shared`)
  columns against N = 10/20/30, so rank ≤ N < columns always. Its training RMSE is
  **9e-11 – 1e-9**: the forced fit *interpolates*. Nothing was learned from running it.
* **"Selectable" means only "no fold's training set is strictly smaller than the
  column count".** `cv_rmse`'s guard is `if train.size < A.shape[1]: return inf`, so
  the threshold is reached exactly when the smallest fold's training set **equals**
  the column count — **true in all six cells** (11/11, 31/31, 21/21, 71/71, 31/31,
  51/51), i.e. the admitted boundary model has an **interpolating fold fit with zero
  degrees of freedom**. The numbers 14/27/39 and 39/89/64 are a closed-form function
  of `(n_columns, n_folds)` alone — no energies, no molecule, no data.
* **And at that N the admitted model is catastrophic by the very criterion that
  defines "selectable".** Forced full-basis fit at the selectability N, full-grid
  RMSE / `rmse_cv`: butane `nominal` 0.0224 / **0.76**; butanol `nominal` 0.5027 /
  **3.92**; butanol `shared` 0.4407 / **10.02**; ccssco `nominal` 2.6468 / **266.75**;
  ccssco `shared` **3.6682 (worse than GAFF2's 2.6769)** / **39.84**.
* **The shipped search never wants the full basis.** Max columns selected anywhere in
  the N ≤ 48 sweep on butanol `shared`: **25 of 71**; with **all 576 nodes**: **47 of
  71**. ccssco `shared`: 31 of 51 in the sweep, 41 of 51 at the full grid. Only
  butane `nominal` (11 of 11) ever reaches it. So "the real minimum point count …
  **89 points**, 4.45× the quoted guideline" (item3 rec. 1) and "`2*d*nmax` **CANNOT
  BE MET**" (CHANGES_PRE_AUDIT §1) are statements about an object `parametrizani2`
  never fits, at any budget up to the whole grid.

Repro: `$PY audit/D3_determinacy.py` (~10 s)

### D4 — The cost ratio, and the match-the-floor number

**Every explicitly stated ratio in SUMMARY §2/§4 and item3 is arithmetically correct**
(12 selectability ratios, 4.3×, 5.6×, 10.1×, 1.75×, 1.4×, 45×, ~1.25×) — zero
mismatches in `audit/data/D4a_ratios.json`. Two exceptions and one framing problem:

* **"the 17-40× saving over a full relaxed scan"** — the eight published cells give
  **7.89× – 40.08×**. The claimed low end silently drops the two **shipped-`shared`
  d=2** cells (7.89× grid-random, 9.6× sobol); 17× is the `nominal`/grid-random cell.
* **The unit *is* like-for-like.** `n_starts = 4` is in every rebuilt grid's own
  metadata and applies to a sparse sample's node exactly as to a grid node
  (cross-check: SUMMARY §7's 7,488 optimizations / 1,872 nodes = exactly 4.0). Full
  grids therefore cost **144 / 2,304 / 23,328** reference optimizations and the ratio
  is identical in either unit (d=2: 2,304/58 = 39.7× = 576/14.5). **Confirmed.**
* **But the ratio is an oracle ratio.** You cannot know you crossed without the full
  grid. The only budget a user can actually spend is the held-out stop of §7.3: 197
  (d=2) and 223 (d=3) points = 788 / 892 optimizations, i.e. **2.9× and 26×**, not
  39.7× and 277×. `convergence.py`'s own docstring says conflating the two
  "misstates the method by an order of magnitude" — and §2, which prints the full
  grid "for scale" directly above the crossing row, does not repeat it.
* **DESIGN §1 / docs/sampling.md state the full-scan cost as `(360/h)^d`
  "constrained reference optimizations"** — a factor of `n_starts = 4` too low in
  their own unit — and DESIGN §1 compares "~60-70 points for d=2 (vs **5,184**)" (a
  5-deg grid) with "~100-120 for d=3 (vs **5,832**)" (a 20-deg grid), so its two
  savings are not on a common footing.

**Match-the-floor, re-measured on the rebuilt grids** (`audit/data/D4c_match_probe.json`,
8 seeds, sobol, `gaff`, probed on a rung ladder 24…360; a step-1 sweep in `shared`
mode to N=384 did not finish in budget, so the resolution is the rung spacing,
6–60 points — stated rather than quoting a finer number than was measured):

| cell | floor | **floor + 0.1 (the project's definition)** | **floor × 1.10 (mine)** | floor + 0.1248 (the project's own d=3 noise floor) | published |
|---|---|---|---|---|---|
| butanol `nominal` | 0.2997 | 30 | 54 | 24 | 26 |
| butanol `shared` | 0.2253 | **81** | **300** (12% never ≤360) | 54 | **60** |
| ccssco `nominal` | 1.7546 | **210** | 120 | 165 | 145.5 |
| ccssco `shared` | 1.5006 | **not reached in 360 points by 7 of 8 seeds (88%)** | 258 (12% never) | 330 (50% never) | **258** |

* **The published 258 is a survivor median.** `convergence.py`'s `_median` drops
  `None`s silently: 11 of 20 runs never came within 0.1 of the floor inside the
  300-point budget, so 258 is the median of the 9 that did. `validation.md` §4 does
  record the 11/20; **SUMMARY §2's headline row does not**, and item3 §6 nonetheless
  says "the published 145.5 / 258 remain the better numbers" without flagging it.
  On the rebuilt grids it does not reproduce at all.
* **The absolute 0.1 kcal/mol tolerance sets the sign of the "superlinear"
  conclusion.** It is 33% of the d=2 `nominal` floor and 5.7% of the d=3 floor. Under
  a constant **10% relative** tolerance the d=2→d=3 ratio is **120/54 = 2.2×**
  (`nominal`) and **258/300 = 0.86×** (`shared`, i.e. *fewer* points at d=3), against
  the published "clearly superlinear, **4-6×**". Same data, opposite conclusion.
  `validation.md` already spots the related nominal-vs-shared version of this ("the
  two modes are being scored against their own, different floors") — the across-`d`
  version is the same defect and is not drawn.
* **At d=3 the criterion is finer than the grid.** 0.1 kcal/mol is **below** the
  project's own stated d=3 reference noise floor of **0.1248** (§4). Relaxing the
  tolerance to that floor cuts `nominal` from 210 to 165 points — 45 of the 210
  points are spent chasing a difference the reference cannot resolve.

Repro: `$PY audit/D4c_match_probe.py` (~90 s); ratios: the Part-A block of
`audit/D4_cost.py` → `audit/data/D4a_ratios.json`.

---

## 3. Problems, with severity, repro and claim affected

**1. The withdrawn claim is still published as confirmed. — blocks publication**
`item3_linearity.md` §7 prescribes four edits; only the SUMMARY one was applied.
`reports/validation.md` still contains, unamended: line 351 "| ccssco GAFF point |
N = 33 | **median 30** (= `2*d*nmax`, the first N fitted) | **confirmed** |"; §"What
this establishes" point 2 "That is exactly the thesis's claim and it is **confirmed**
at both d = 2 and d = 3"; and point 3's table + "Beating default GAFF costs a number
of points that is **exactly** linear in `d` — it is `2*d*nmax`, on the nose", labelled
"the most important correction in this section". `docs/sampling.md` line 15 states
"the number of points needed … grows **linearly** in `d`" as fact, line 134 "when does
the fit beat default GAFF2? | at the **hard minimum**, `N = 22`", with the superseded
floor/bar 0.3938/0.7538 and a `17-21x` saving; `docs/limitations.md` line 48 repeats
"beats default GAFF2 at the hard minimum (`N = 22`)". No `docs/` page carries a
superseded-grid banner.
Repro: `grep -n "exactly.*linear\|on the nose\|confirmed at both" reports/validation.md;
grep -rn "N = 22\|grows \*\*linearly\*\*" docs/`
Affects: "Linear in d — withdrawn".

**2. "points to match the full-grid fit … 258 (`shared`)" is a survivor median. — blocks publication**
11/20 runs never attained it within 300 points; 7/8 of mine never attain it within
360 on the rebuilt grids. The headline row carries no caveat, and a reader forms the
22.6× cost ratio from it.
Repro: see `audit/data/D1_schedule.json → withdrawn_study_convergence_py`; and
`$PY audit/D4c_match_probe.py`
Affects: SUMMARY §2 row 3; item3 §6 "the published … 258 remain the better numbers".

**3. The §2 provenance caveat misstates its own number. — should fix**
"with **reduced term sets** so that fits can start below `2*d*nmax`" — 12 and 14.5 are
from the shipped `gaff` {1,2,3,4,6} set. The enabling change was `n_min = 4` plus the
greedy search. Repro: `$PY audit/D1_schedule.py` (see `headline.*cells_with_that_median`).
Affects: SUMMARY §2 italic caveat.

**4. The quoted medians are the best of four cells, and the shipped design mode is worse. — should fix**
d=2: `nominal`/sobol **14.5** (quoted) vs `shared`/sobol 16.0, `nominal`/grid-random
17.0, `shared`/grid-random 18.0. `shared` is the shipped default (§0). Same for the
min: 10 is quoted, 7 is the minimum in the published `gaff` cells. The table names no
cell. Repro: `$PY audit/D1_schedule.py`. Affects: SUMMARY §2 row 2.

**5. d=3 "not yet re-measured" is false. — should fix**
21.0 is measured and reported in `item3_linearity.md` §4 at exactly the same status as
12 and 14.5. Omitting it suppresses the only third point of the scaling statement
§2 then makes. Repro: `grep -n "21.0" reports/changes/item3_linearity.md`.
Affects: SUMMARY §2 row 2, d=3 cell.

**6. "clearly sublinear, 1.75×" does not survive the rebuild or the sustained definition. — should fix**
Rebuilt grids: 2.63× / 2.50× (first-passage), 2.90× / 3.20× (sustained), against
linear = 3×. Repro: `$PY audit/D2_crossing.py`.
Affects: item3 §4 "What the scaling actually looks like"; SUMMARY §2 bullet 1.

**7. "17-40× saving" excludes the shipped `shared` d=2 cells (7.89×, 9.6×). — should fix**
Repro: `audit/data/D4a_ratios.json → saving_vs_full_grid_all_cells`.
Affects: item3 §7 replacement wording, carried into `docs/`.

**8. The crossing is reported as first passage of a noisy curve. — should fix**
Sustained crossings are 25–40% larger (15.0/18.5/43.5 vs 12.0/13.0/31.5), and 12–17%
of d=3 runs never sustain it within 56 points. Repro: `$PY audit/D2_crossing.py`
(`sustained_full` vs `first_full`). Affects: both headline rows of SUMMARY §2.

**9. "Selectable" is a fold-size guard, not identifiability, and the object is never fitted. — should fix**
See D3. At the selectability N the forced full basis scores `rmse_cv` 0.76–266.75
kcal/mol and the shipped search never selects it (47 of 71 columns with all 576
points). Repro: `$PY audit/D3_determinacy.py`.
Affects: SUMMARY §2 selectability table; item3 §3 rec. 1; CHANGES_PRE_AUDIT "CANNOT BE MET".

**10. The match criterion's absolute tolerance is inconsistent across `d` and finer than the d=3 reference. — should fix**
0.1 kcal/mol = 33% of the d=2 floor, 5.7% of the d=3 floor, and below the stated
0.1248 d=3 noise floor. Under a 10% relative tolerance the d=2→d=3 ratio is 2.2×
(`nominal`) / 0.86× (`shared`), not 4–6×. Repro: `$PY audit/D4c_match_probe.py`.
Affects: SUMMARY §2 row 3; item3 "clearly superlinear (4-6×)".

**11. `reports/data/linearity_ccssco.json` is stale relative to the report that cites it. — should fix**
It predates `fold_sensitivity` and `n_min_for_full_basis` (added in `aec3b36`; the
JSON is from `5cc7ff6`), so item3 §3's ccssco rows — selectability 39/32, 64/52 and
the k=3/5/10/loo RMSEs 3.4440/2.9110/3.3245/3.5688 and 3.4901/3.0710/3.4462/3.6345 —
have **no committed raw data**. The selectability numbers were verified
arithmetically; the fold-sensitivity RMSEs are measurements and are unbacked.
Repro: `$PY -c "import json;print(sorted(json.load(open('reports/data/linearity_ccssco.json'))))"`
Affects: SUMMARY §2 selectability table, d=3 column; item3 §3.

**12. §2's stated cause of the 100% rank deficiency holds only in `nominal`. — minor**
In `shared` the full basis exceeds N by 3.1×/3.6×/1.7×; the global offset is irrelevant.
Affects: SUMMARY §2.

**13. "2–4× `2*d*nmax` in `shared` mode" — minor:** the measured range is 2.13–4.45×.

**14. DESIGN §1 / `docs/sampling.md` cost formula omits `n_starts` (4× low in its own
unit) and mixes a 5-deg d=2 grid with a 20-deg d=3 grid — minor.**

**15. `tests/test_validation_linearity.py::test_convergence_n_min_is_exactly_the_published_crossing_point`
("this is the whole of item 3 in one assertion") asserts only
`2*d*nmax == {1:10,2:20,3:30}[d]` — it never reads `convergence.study`'s `n_min`, so
the guard against the censoring recurring is arithmetic, not behavioural — minor.**

## 4. What could not be checked

* **SUMMARY §4's `shared` floors 0.0092 (butane) and 0.2158 (butanol).** These need
  the *type-level* instance list paired with type-level `E_MM`, and the shipped
  `*_emm_typelevel.npz` carry only the 9/18/7 index-level angle columns; the
  type-level list in `topology/*_instances.json` would need its angles re-measured
  from a geometry that is not stored. This instrument gives 0.0054–0.0112 and
  0.2253–0.2722 for the two self-consistent pairings. ccssco's **1.5006** reproduces
  exactly. **NOT CHECKABLE HERE.** (Auditor A reproduced the published pair with its
  own type-level re-derivation and found the pairing itself geometry-inconsistent —
  see `findings_A.md` P1.)
* **A step-1 `shared`-mode sweep of the match criterion out to N≈400.** Two attempts
  exceeded the time budget; a rung ladder (6–60-point resolution) was substituted and
  that resolution is reported. The d=2 `shared` answer is therefore "81 ± one rung".
* **Whether 12/14.5 reproduce bit-for-bit by rerunning `linearity.py` today.** Not
  run (it is benchmark code). Note for the owner: `FitSettings.ridge_auto` now
  defaults to **True**, which postdates those runs, so rerunning the documented
  command will change every `shared` cell.
* **Anything about the reference surfaces themselves** (ANI-2x, branch quality,
  mirror symmetry) — outside this remit.

## 5. Summary

1. The **withdrawal is correct and fully confirmed**: `convergence.py`'s `n_min` *is*
   `2*d*nmax`, and its medians are exactly 20.0 and 30.0, with 17/20 and 14/20 runs at
   the floor.
2. The **replacement is not censored**: `n_min = 4` (verified as the true floor),
   batch 1, 20/20 crossing, and fits at N = 4–7 genuinely fail. min 8 at d=1 is real.
3. The fits at the crossing are **not saturated**: rank = `n_params`, 0% rank-deficient,
   `N ≤ n_params` in 0% of 24 runs, cond 1.7–90. The number measures something.
4. But it is the **best of four cells**: the shipped `shared` mode needs 16–18 at d=2,
   not 14.5; and the d=2 min is 7, not 10.
5. The §2 caveat **misdescribes its own number** ("reduced term sets" — it used the
   shipped full set), and "d=3 not yet re-measured" is false (21.0 exists).
6. On the **rebuilt** grids: 12.0 / 13.0 / **31.5**, so d=1→d=3 growth is 2.6× (2.9×
   sustained) — item3's "clearly sublinear 1.75×" **does not survive**.
7. "Rank-deficient in 100% at `2*d*nmax`" is **arithmetic**, and the forced fit
   interpolates (train RMSE 1e-10): no information in it.
8. **14/27/39 and 39/89/64 reproduce exactly** but mean only "no fold is strictly
   underdetermined" — at that N the admitted model scores `rmse_cv` 0.76–266.75, and
   the shipped search never selects the full basis even with all 576 nodes.
9. **258 is a survivor median** (11/20 never reached it; 7/8 of mine never do in 360),
   and the "4-6× superlinear" match scaling is an artifact of an absolute 0.1 kcal/mol
   tolerance that is below the stated d=3 noise floor — 2.2× under a relative tolerance.
10. The cost ratio **is** like-for-like in reference optimizations (`n_starts = 4` both
    sides), but it is an **oracle** ratio (achievable: 2.9×/26×, not 39.7×/277×), the
    "17-40×" range should be 7.9-40×, and the withdrawn claim is **still published as
    confirmed** in `validation.md` §3 and in `docs/`.
