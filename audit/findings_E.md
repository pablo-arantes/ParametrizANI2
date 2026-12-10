# Auditor E — is the joint-vs-separate comparison fair, and does it survive on the rebuilt grids?

**Scope.** `SUMMARY.md` §1 and §3, `reports/changes/item4_joint_vs_separate.md`,
`reports/data/joint_vs_separate*.json`, `relaxed_scans*.json`.

**Interpreter** `/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python`
(numpy 2.4.6, scipy 1.17.1, RDKit 2025.09.5). cwd = repo root,
`OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENMM_CPU_THREADS=2`, ≤2 worker
processes, every seed fixed and recorded. HEAD = `a9b9f7b` (branch `audit`).

**Instruments.** Everything is measured with code I wrote: `audit/E_lib.py`
(grid reader, angle blocks, fitter driver, scorer), `audit/E_scans.py` (my own
v1-style relaxed-scan generator), `audit/E_fair.py`, `audit/E_cvc.py`,
`audit/E_jitter.py`, `audit/E_crosssurface*.py`, `audit/E_checks.py`,
`audit/E_drivenkeys.py`, `audit/E_ridge_probe.py`, `audit/E_repro.py`.
Nothing is imported or executed from `benchmarks/**` or `tests/**`; only
`parametrizani2.*` public API. The grid `.npz`, the shipped `.prmtop` and the
stored scan `.json` are read as **data**.

**Instrument validation (so the disagreements below can be attributed).**
My reimplementation reproduces the published numbers *exactly* where the code
has not changed: butanol `nominal` joint@47 full/held-out **0.4701 / 0.4776**
(published 0.4701 / 0.4776), ccssco `nominal` joint@52 **2.5119 / 2.5187**
(published 2.5119 / 2.5187), and the whole coupling-vs-coverage table to four
decimals (e.g. ccssco `nominal` v1-chain "fitting jointly" **+0.1603** vs
published +0.160; butanol `shared` v1-chain **+2.4264** vs +2.426; ccssco
`shared` v1-chain **+4.4985** vs +4.499). My independently written relaxed-scan
generator reproduces the **rebuilt** butanol grid's own nodes to
**0.0007 kcal/mol** centred RMS on `E_MM` and **0.0013** on `E_ref`
(10 seeded nodes, 4 starts) — so my scans sit on the same force field and the
same reference surface as the grid they are scored against.

---

## 1. Claims table

| claim (quoted) | reported | mine | verdict |
|---|---|---|---|
| "joint − **fixed-slice** separate (as published)" butanol `nominal` | +0.104 | **+0.1036** (0.5812 − 0.4776, superseded grid, held out) | CONFIRMED |
| … butanol `shared` | +1.835 | **+1.8351** with the ridge **off**; **+0.130** with the shipped fitter (0.6447 − 0.5185, paired) | CONFIRMED BUT MISLEADING |
| … ccssco `nominal` | +0.748 | **+0.7483** (3.2670 − 2.5187) | CONFIRMED |
| … ccssco `shared` | +1.664 | **+1.6636** ridge off; **+1.699** shipped (4.2344 − 2.5352) | CONFIRMED |
| "joint − separate **at its best** (relaxed, 4 protocols, best taken)" butanol `nominal` | **+0.047** | **+0.0473** as published; **+0.0230 ± 0.0088** on my paired 60-draw run | CONFIRMED |
| … butanol `shared` | +0.791 | **+0.777** ridge off; **+0.130** with the shipped fitter (best separate becomes the fixed slice, 0.6447) | NOT REPRODUCED (shipped fitter) |
| … ccssco `nominal` | **+0.142** | **+0.1245** superseded; **−0.2025 (joint loses)** on the rebuilt grid | CONFIRMED BUT MISLEADING |
| … ccssco `shared` | **+0.088** | **+0.0814** superseded; **−0.2274 (joint loses)** rebuilt | CONFIRMED BUT MISLEADING |
| "joint win rate (was reported 95–100%)" 80 / 100 / 90 / 75 % | 80/100/90/75 | superseded, paired, 25 draws, same comparator: **76 / 100 / 76 / 64 %**; **rebuilt: 100 / 100 / 12 / 12 %** | CONFIRMED BUT MISLEADING |
| "butanol `nominal` is a tie: gap **+0.0195** against a draw SD of **0.047** and a resampling jitter of **0.028**" | +0.0195 / 0.047 / 0.028 | gap **+0.0227**, draw SD **0.0459**, bootstrap SE of the median **0.0088** (not 0.028); separate side's own spread over 4 starts **SD 0.1395** | CONFIRMED BUT MISLEADING |
| "three decisive cells plus one null result, not four wins. The other three are **+0.70 to +0.93** at 100%" | +0.70…+0.93, 100% | superseded: **+0.70 / +0.93 / +0.73**, 100% — reproduced. Rebuilt, same axis: **−0.85 / −0.80 / −1.72 / −1.81**, joint wins **0–24%** | NOT REPRODUCED (rebuilt grids) |
| "At d=3 the separate fit is worse than doing nothing" — struck; fixed slice 3.267 vs relaxed 4-start **2.661** | struck | 3.2670 / 2.6611 reproduced. On the rebuilt grid the best separate is **2.1811** vs GAFF2 **2.6769** | CONFIRMED (striking it was right) |
| "in `shared` mode the separate approach breaks outright" — kept for butanol (relaxed **1.322**, "does not beat GAFF2 at all") | 1.322 | 1.3215 ridge off; **1.0826** shipped, and the best separate protocol is **0.6443**, which **does** beat GAFF2 (0.7538) | NOT REPRODUCED — should be struck for butanol too |
| … ccssco `shared` relaxed **2.659**, beats GAFF2, within **0.088** of the joint median | 2.659 / 0.088 | 2.6592 / +0.0814 | CONFIRMED |
| "a joint fit trained on exactly the points the separate 1-D fits use buys **nothing** in `nominal`: **−0.006 to −0.169 in 5 of 6 cells**" | −0.006…−0.169 | superseded reproduced (+0.0018, −0.1694, +0.1603, …). **Rebuilt**: +0.0044, −0.0917, −0.1923, +0.0577, −0.1319, −0.0250 → still ≈0, **4 of 6 negative** | CONFIRMED |
| "*coverage* is worth **+0.109 to +0.766**" | +0.109…+0.766 | superseded +0.0972…+0.7368 reproduced; **rebuilt +0.2152…+0.9077 and one −0.1670** | CONFIRMED BUT MISLEADING (grew, did not shrink) |
| controls "full rank, condition number **7–14**" | 7–14 | rank-complete in every `nominal` cell; cond **5.15–14.6** (rebuilt) and 7.07–12.9 (superseded) | CONFIRMED |
| "`shared` mode dominates by **+0.676 to +4.499**" | +0.676…+4.499 | reproduced exactly with the ridge **off** on the superseded grids. With the shipped fitter on the **rebuilt** grids: **−0.053 to +0.383**, 4 of 6 cells negative | NOT REPRODUCED |
| GAFF2 bars 0.0693 / 0.7615 / 2.6769 (rebuilt), 3.1982 (ccssco superseded) | as stated | **0.069258 / 0.761527 / 2.676890**, superseded ccssco **3.198194**, superseded butanol **0.753831** | CONFIRMED |
| "**All of §3 is on the superseded grids and was not redone on the rebuilt ones**" | stated | confirmed: every `joint_vs_separate_fair_*.json` carries `grid_n_starts = 1`, `geometry_strategy = "rdkit-sequential"` and GAFF2 0.7538 / 3.1982 | CONFIRMED |
| "**All 240 joint draws beat default GAFF2** (every budget, both molecules, both modes, held out)" | 100% | superseded: **100%** at every budget — reproduced. **Rebuilt**: butanol 100% at N≥47 but **28%** at N=12; ccssco **68–84%** at N=52/54 and **0%** at N=14 | CONFIRMED BUT MISLEADING |
| "v1's warm-start chain … is **catastrophic** on ccssco `shared` (**10.78** kcal/mol, 3.4× default GAFF2)" | 10.78 | 10.7810 with the ridge off; **3.4300** with the shipped fitter (1.07× GAFF2); **2.1960** on the rebuilt grid, which **beats** GAFF2 | NOT REPRODUCED |
| `CHANGES_PRE_AUDIT.md` §1: the published "separate" fits were **fixed slices** with the others pinned | stated | confirmed directly from the grid: the peak-to-peak range of every unscanned **requested** angle along each published scan is exactly **0.0** | CONFIRMED |
| item4 §8: "`E_MM` reproduces the grid to 0.0011 (butanol) / 0.0010 (ccssco) kcal/mol centred RMS" | 0.0011 / 0.0010 | on the **rebuilt** grids my own equivalent check gives butanol **0.0007** but ccssco **1.273** (max 4.21) — see finding F5; the force field agrees to 0.0002 at 8 of 10 nodes, the grid's *node selection* does not | NOT CHECKABLE as stated (the published figure is for the superseded grids) |
| item4 §8 pre-registered: "if coverage is partly noise-fitting, the coverage term in §3 will **shrink** on the rebuilt grids" | prediction | **refuted in 4 of 6 `nominal` cells** (coverage grew: +0.109→+0.226, +0.185→+0.215, +0.177→+0.404, +0.737→+0.908); confirmed in 2 (ccssco v1-chain +0.683→−0.167) | NOT REPRODUCED (prediction fails) |

---

## 2. E1 — what "separate 1-D" actually is, in code

A genuinely relaxed, v1-style comparator **does exist** in the repo
(`benchmarks/validation/relaxed_scans.py`: `ScanWorker` restrains only the
scanned torsion; `V1ChainWorker` reproduces v1's sequential warm-start chain
with `MMFFAddTorsionConstraint` + `MMFFAddPositionConstraint(i, 0.05, 200)`),
so the assignment's fallback ("if only the fixed slice exists, implement it
yourself") does not apply. I implemented one anyway (`audit/E_scans.py`),
because the stored scans are on the **superseded** grid and the rebuilt grid
has a different minimum slice (butanol `[-180, 60]` vs `[-180, -60]`; ccssco
`[60, 80, 60]` vs `[-60, -80, -60]`).

| protocol | held fixed | relaxed | reference optimizations | reference energies from | `E_MM` convention / zeroing | same as the joint fit? |
|---|---|---|---|---|---|---|
| `separate_fixed_slice` (published) | **every** other driven torsion pinned at the slice value | nothing | 47 (butanol) / 52 (ccssco) **grid nodes**, i.e. `nodes × grid n_starts` | **slices of the existing grid** — no new chemistry | the grid's own `e_mm`, index-level zeroing of all `d` central bonds | **identical** (it *is* grid data) |
| `relaxed_multistart_4` | only the scanned torsion | all other torsions, incl. the non-driven rotamer | 4 × 48 = **192** / 4 × 54 = **216** | fresh constrained ANI-2x optimizations | own OpenMM run, `zeroing="atom_indices"`, all `d` central bonds zeroed | same convention, re-computed; verified to 0.0007 (butanol) |
| `relaxed_in_basin_4` | " | " | 192 / 216 — **the same records** | **the same records**, different start-selection rule | same | same |
| `relaxed_singlestart` | " | " | 48 / 54 (start 0 of the same records) | **the same records** | same | same |
| `relaxed_v1_warm_start_chain` | only the scanned torsion, plus v1's weak position tether in the MMFF stage | all other torsions | 48 / 54 | fresh, sequential chain | same | same |

Three observations.

* **"Four protocols" is two chemistries.** `multistart_4`, `in_basin_4` and
  `singlestart` are three post-hoc *selection rules* over one set of 192/216
  records. Only the chain is an independent calculation. The reported "best of
  four protocols, chosen on the test surface" therefore also selects a
  selection rule by looking at the answer — generous to the separate side, so
  it does not inflate the joint claim, but "separate at its best" is an
  optimistically biased estimate of what a practitioner gets (quantified in
  §4: on the rebuilt ccssco grid the *best* single start is 2.138 and the
  *mean* is 2.445, spread SD 0.483).
* **`E_MM` and the zeroing are the same on both sides**, and the mean-centring
  is the same code path for both (`joint_vs_separate_relaxed.score`, which
  centres `e_ref` and the model over the *same* mask). I re-derived both sides
  independently and got the published numbers, so this is not where the
  asymmetry is.
* **The fixed slice really is a fixed slice.** Measured straight off the grid:
  the peak-to-peak range of every unscanned **requested** angle along each
  published scan is exactly `0.0` (both molecules, both grid variants); the
  *achieved* MM angles move by ≤4.4 deg. It trains on **47/576 = 8.2%**
  (butanol) and **52/5828 = 0.9%** (ccssco) of the evaluation surface.

---

## 3. E3 — does the evaluation leak?

**Yes, in the published full-surface numbers, and it flatters the separate
side.** Reproduced and extended (`audit/E_fair.py`, three scorings):

| cell (shipped fitter) | full surface | own training nodes excluded | own training nodes **only** |
|---|---|---|---|
| butanol `nominal`, fixed slice, superseded | 0.5593 | 0.5812 (+0.022) | — |
| butanol `nominal`, fixed slice, **rebuilt** | 0.5739 | 0.5966 (+0.023) | **0.1686** |
| butanol `shared`, fixed slice, rebuilt | 0.6827 | 0.7103 (+0.028) | **0.1757** |
| ccssco `nominal`, fixed slice, rebuilt | 3.3573 | 3.3642 (+0.007) | **1.0998** |
| butanol `nominal`, joint@47, rebuilt (median) | 0.3733 | 0.3799 (+0.007) | — |

The fixed slice fits its own `d` lines **3.5× better** than the rest of the
surface (0.169 vs 0.597), and the published full-surface score is flattered by
0.007–0.044 — on the *separate* side, as item4 §5 already says. The relaxed
protocols train off-grid, so for them the full-surface score is already held
out. Nothing leaks in the joint fit's favour.

**But the published "held out" numbers are not a common evaluation set.** Each
method's own training nodes are removed, so `separate_rmse` and `joint_median`
are computed on *different* node sets and the "gap" is not a paired
difference. I redid every head-to-head with a **paired** mask (usable nodes
minus *both* sides' training nodes, per draw). The effect is small — butanol
`nominal` +0.0195 → +0.0236; ccssco `nominal` +0.142 → +0.1245; ccssco
`shared` +0.088 → +0.0814 — so this is a **minor** bookkeeping issue, not the
source of any verdict.

**One real scoring bug.** `_joint_draws` reports `frac_beating_gaff2` for the
**held-out** scores against the **full-grid** GAFF2 bar
(`benchmarks/validation/joint_vs_separate_relaxed.py:627-630`, `gaff` is
`out["rmse_gaff2_baseline"]` for both scorings), although the module already
computes the held-out bar (`gaff2_on_heldout`) and then never uses it. On
butanol the two bars differ by 0.0074 (0.7538 vs 0.7464), on ccssco by 0.0034.
Too small to move the 100% figures, but it is the wrong bar.

**Mean-centring is identical on both sides** — same function, same mask, both
surfaces centred (`loader._centred_rmse` / `joint_vs_separate_relaxed.score`).
I checked this by writing my own centring and reproducing the numbers to 1e-4.

---

## 4. E2 — equal budget, and the uncertainty on *both* sides

The cost model in the code is right in principle (`n_reference_calls` =
points × starts; a grid node costs `grid_n_starts`) and `grid_n_starts` is a
parameter. Two things are wrong with how it was *used*.

**(a) Every published number was computed with `grid_n_starts = 1`.** All four
`joint_vs_separate_fair_*.json` carry `"grid_n_starts": 1`, because they were
run against the single-start grids. On the rebuilt grids
`meta["geometry"]["n_starts"] = 4`, so a grid node — and therefore a joint
training point — costs **four** reference optimizations. item4 §2 predicted
this would flip the cheap-protocol cells; **it does**:

| rebuilt grid, paired, 25 draws, shipped fitter | separate (calls) | joint budget at equal calls | joint | gap | joint win rate |
|---|---|---|---|---|---|
| butanol `nominal` vs v1 chain | 0.5908 (48) | 12 pts (48 calls) | 1.4840 | **−0.8955** | **8%** |
| butanol `shared` vs v1 chain | 0.7056 (48) | 12 pts | 1.5502 | **−0.8479** | **24%** |
| ccssco `nominal` vs single start | 2.1810 (54) | 14 pts (56 calls) | 3.9012 | **−1.7204** | **0%** |
| ccssco `shared` vs single start | 2.1749 (54) | 14 pts | 3.9838 | **−1.8091** | **0%** |

So on the project's **own declared primary axis**, applied to the project's
**own shipped grids and own recommended `n_starts = 4`**, the separate approach
wins **all four cells**, by 0.85–1.81 kcal/mol, and at those budgets only
0–28% of joint draws beat default GAFF2. The published "three decisive cells
plus one null result … +0.70 to +0.93 at 100%" is an artefact of
`grid_n_starts = 1`.

This is a genuine dilemma rather than a simple error: the joint side could use
one start per point and recover the win (`equal_calls_gns1` column: +0.21 to
+0.31 at 100% on butanol), but a single-start reference is exactly the defect
§4 of `SUMMARY.md` withdraws every old number over (single-template reference
error 0.472 / 2.144 kcal/mol). The honest statement is: **at equal reference
optimizations the joint fit's advantage exists only if it is allowed a
lower-quality reference per point than the one the project ships.** Note the
accounting is multiplier-invariant for the *fixed slice* (it reuses grid
nodes, so both sides scale together) — it bites only for protocols whose start
count differs from the grid's.

**(b) The separate side has no error bar, and it is the larger one.** The
published "win rate" is the fraction of joint draws below **one** separate
number. Re-running the single-start relaxed protocol from each of the four
independent starts (`audit/E_jitter.py`, 60 joint draws, bootstrap SE of the
median over 2000 resamples):

| cell | joint median | joint draw SD | bootstrap SE of median | single-start separate: min … mean … max | separate SD |
|---|---|---|---|---|---|
| butanol `nominal`, superseded, N=48 | 0.5050 | 0.0459 | **0.0088** | 0.5239 … 0.6300 … 0.8642 | **0.1395** |
| butanol `nominal`, rebuilt, N=48 | 0.3787 | 0.0368 | 0.0051 | 0.4538 … 0.6133 … 0.8129 | 0.1286 |
| ccssco `nominal`, rebuilt, N=54 | 2.3420 | 0.2613 | 0.0229 | 2.1378 … 2.4448 … 3.2808 | **0.4830** |
| ccssco `shared`, rebuilt, N=54 | 2.3751 | 0.3321 | 0.0583 | 2.1475 … 2.6902 … 4.2227 | **0.8851** |

The "resampling jitter of 0.028" is not a resampling estimate — it is the
difference between the joint median at N=47 and at N=48. The actual
Monte-Carlo SE of the joint median is **0.0088** (butanol `nominal`). The real
uncertainty in that cell is on the *separate* side: **SD 0.1395** across four
equally legitimate starts, six times the gap. The tie verdict is right, and
right for a stronger reason than the one given. The same arithmetic makes
**ccssco both modes on the rebuilt grid unresolved**: the gap (±0.2) is inside
the separate protocol's own start-to-start spread (0.48–0.89).

---

## 5. E4 — the comparison on the rebuilt grids

**One convention difference, stated so the small numeric offsets are not
mysterious.** On the equal-points axis the published harness gives the
joint fit the *fixed slice's* node count (47 / 52) whatever protocol it is
being compared against; I give it the comparator protocol's **own** point
count (48 / 54). That is why e.g. my butanol `shared` ridge-off gap is
+0.777 against the published +0.791 — joint@48 rather than joint@47. The
difference is ≤0.02 everywhere and changes no verdict.

New relaxed scans generated on the rebuilt grids with my own generator
(192 + 48 reference optimizations for butanol, 216 + 54 for ccssco; 100% ok;
multi-start = fresh ETKDGv3 seeds `1000 + 97k` with `ROTAMER_PRESETS`
odometer presets of the non-driven rotamer, i.e. exactly the rebuilt grid's
own start set). 25 draws in `E_fair`, 60 in `E_jitter`. Paired, held-out.

**Headline table, rebuilt grids, shipped fitter, paired held-out, separate at
its best (lowest RMSE of the five protocols):**

| | butanol `nominal` | butanol `shared` | ccssco `nominal` | ccssco `shared` |
|---|---|---|---|---|
| default GAFF2 | 0.7615 | 0.7615 | 2.6769 | 2.6769 |
| full-grid joint fit (floor) | 0.2997 | 0.2660 | 1.7546 | 1.6886 |
| separate at its best | 0.5036 (`multistart_4`) | 0.7056 (v1 chain) | **2.1807** (single start) | **2.1746** (single start) |
| joint, **equal points** | **0.3795** | **0.4069** | 2.4030 | 2.4737 |
| gap, equal points | **+0.1233** | **+0.3076** | **−0.2223** | **−0.3016** |
| joint win rate, equal points | **100%** | **100%** | **12%** | **12%** |
| gap, **equal reference optimizations** (grid's own 4 starts) | **−0.8955** | **−0.8479** | **−1.7204** | **−1.8091** |
| joint win rate, equal reference calls | **8%** | **24%** | **0%** | **0%** |
| joint draws beating GAFF2 at the equal-point budget | 100% | 100% | **68%** | **68%** |
| separate beating GAFF2 | 100% | 100% | 100% | 100% |

**Which cells still favour joint fitting once the grid is clean, the budget is
equal and the scoring is held out:** butanol `nominal` and butanol `shared`,
at **equal points only** — and by *more* than published (+0.12 and +0.31
against +0.047 and +0.791-with-the-ridge-off / +0.10-with-the-ridge-on), at
100%. **Which do not:** ccssco `nominal` and ccssco `shared` **reverse sign**
(−0.22, −0.30; joint wins 12% of draws), and **all four** reverse sign on the
declared primary cost axis. So the §3 table's pattern ("three decisive cells
plus one null") does not survive the grid rebuild: on the rebuilt grids it is
**two cells for joint at equal points, two against, and four against at equal
reference optimizations.**

**Why ccssco flips.** On the superseded grid the single-start relaxed scan
scored 3.4894 (worse than GAFF2's 3.1982); on the rebuilt grid it scores
2.1811 (better than GAFF2's 2.6769). The separate side improved by 1.31 while
the joint fit at the same budget improved by 0.13 (2.5341 → 2.4030). A clean
multi-start reference helps a 1-D scan far more than it helps a random torus
sample — which is the mirror image of the project's pre-registered prediction.
The project's own ground-truth-noise caveat applies to these gaps: see F5.

**The mechanism claims on the rebuilt grids** (`audit/E_cvc.py`, shipped
fitter, held out). "Fitting jointly" (separate − joint on *identical* points)
and "coverage" (joint on identical points − joint on a random sample of the
same N):

| molecule | mode | training set | fitting jointly | coverage | rank / cols | cond |
|---|---|---|---|---|---|---|
| butanol | `nominal` | fixed-slice lines | +0.0044 | +0.2264 | 21/21 | 9.01 |
| butanol | `nominal` | relaxed 4-start | −0.0917 | +0.2152 | 17/17 | 6.15 |
| butanol | `nominal` | v1 chain | −0.1923 | +0.4042 | 19/19 | 7.36 |
| ccssco | `nominal` | fixed-slice lines | +0.0577 | +0.9077 | 17/17 | 14.6 |
| ccssco | `nominal` | relaxed 4-start | −0.1319 | +0.5491 | 9/9 | 5.15 |
| ccssco | `nominal` | v1 chain | −0.0250 | **−0.1670** | 17/17 | 11.4 |
| butanol | `shared` | fixed-slice lines | −0.0457 | +0.3625 | 17/17 | 355 |
| butanol | `shared` | relaxed 4-start | **+0.3831** | +0.1442 | 15/15 | 75.8 |
| butanol | `shared` | v1 chain | −0.0012 | +0.3008 | 19/19 | 1.9e4 |
| ccssco | `shared` | fixed-slice lines | −0.0443 | +0.8283 | 25/25 | 4.2e3 |
| ccssco | `shared` | relaxed 4-start | −0.0534 | +0.1803 | 21/21 | 2.6e3 |
| ccssco | `shared` | v1 chain | −0.0394 | **−0.2383** | 17/17 | 11.5 |

The `nominal` null result **survives and generalises**: fitting jointly buys
nothing (−0.19 to +0.06) and coverage carries everything. The `shared`
"identifiability" claim does **not**: "dominates by +0.676 to +4.499" becomes
**−0.053 to +0.383** on the rebuilt grids with the shipped fitter, negative in
4 of 6 cells. The whole +4.499 figure was one ridge-off ccssco cell; with the
shipped ridge the same cell is **−0.039**.

**The evaluation surface is load-bearing, and that is never stated.** The
benchmark scores only on the grid: `d` torsions *all* restrained, 4 starts,
lowest-`E_ref` node — which is the joint method's native object (its training
points *are* evaluation nodes). A v1-style relaxed 1-D scan is built to
reproduce a different surface. Scoring both models on the relaxed-scan surface
with a **fair, held-out** design (fit the separate model on start *k*'s scan,
evaluate both models on start *j = k+1*'s scan points, which neither has seen;
`audit/E_crosssurface2.py`, mean over the 4 starts, 25 joint draws):

| rebuilt grid | separate (held out) | joint, equal points | gap | joint win rate | joint, equal calls | gap |
|---|---|---|---|---|---|---|
| butanol `nominal` | 0.6186 | 0.6152 (48 pts) | +0.0034 | **48%** | 1.1815 (12 pts) | −0.5629 |
| butanol `shared` | 0.6387 | 0.6050 | +0.0337 | **56%** | 1.2815 | −0.6428 |
| ccssco `nominal` | 1.8857 | 1.7623 | +0.1233 | **46%** | 2.7979 | −0.9122 |
| ccssco `shared` | 1.6112 | 1.6833 | −0.0720 | **44%** | 2.7895 | −1.1783 |

On the separate method's own surface the two methods are
**indistinguishable at equal points** (win rates 44–56%) and the separate
method wins at equal reference optimizations. The published effect size is
therefore a property of the chosen evaluation surface, not of the fit.

---

## 6. Problems, with severity, repro and the claim affected

### F1. Every `shared`-mode number in §3 predates the shipped fitter and does not reproduce — **blocks publication**
`reports/data/joint_vs_separate_fair_*.json` were committed 2026-11-24
(`8fc04e7`…`8ef1c82`); `FitSettings.ridge_auto` landed 2026-11-25 (`4b0fb08`)
and is **on by default in `shared` mode**. Re-running the published cells with
today's defaults reproduces `nominal` to 4 decimals and moves `shared`
drastically — and it rescues the **separate** side far more than the joint
side, because the near-degenerate 1-D `shared` fits are exactly what the ridge
exists to fix:

| superseded grid, `shared`, held out | published (ridge off) | shipped default |
|---|---|---|
| butanol, fixed-slice separate | 2.3650 | **0.6443** |
| butanol, relaxed `multistart_4` | 1.3215 | **1.0826** |
| butanol, v1 chain | 3.0645 | **0.6638** |
| ccssco, v1 chain | 10.7810 | **3.4300** |
| butanol, joint@47 | 0.5303 | 0.5071 |

Consequences: "joint − separate at its best, butanol `shared`" +0.791 → **+0.130**;
"`shared` mode dominates by +0.676 to +4.499" → **−0.053…+0.383** on the
rebuilt grids; "v1's chain is catastrophic (10.78)" → 3.43; and the kept half
of "in `shared` mode the separate approach breaks outright" fails, because the
best separate protocol on butanol `shared` reaches 0.6443 and **does** beat
GAFF2 (0.7538).
Repro: `python audit/E_ridge_probe.py`
Affects: `SUMMARY.md` §1 ("+0.676 to +4.499"), §3 (butanol `shared` row,
"breaks outright"), item4 §1a/§3/§7/§8.

### F2. The primary cost axis was computed with `grid_n_starts = 1`; on the rebuilt grids it reverses all four cells — **blocks publication**
Repro: `python audit/E_fair.py --molecule butanol --variant default --scans audit/data/E_scans_butanol_default_ms4.json --chain audit/data/E_scans_butanol_default_v1chain.json --draws 25 --json audit/data/E_fair_butanol_rebuilt.json` then `python audit/E_report.py audit/data/E_fair_butanol_rebuilt.json`
(numbers in §4(a)). item4 §2 flags the risk and says "it must be re-read, not
assumed, after the rebuild"; `SUMMARY.md` §3 carries the pre-rebuild numbers
with only a one-line superseded-grid caveat and no sign warning.
Affects: "On the primary cost axis … butanol `nominal` is a tie"; "three
decisive cells plus one null result … +0.70 to +0.93 at 100%".

### F3. Two of the four headline cells reverse sign on the rebuilt grids even at equal points — **blocks publication**
ccssco `nominal` +0.142 → **−0.2223** (joint wins 12% of draws), ccssco
`shared` +0.088 → **−0.3016** (12%). Both gaps are inside the separate
protocol's own start-to-start spread (SD 0.483 / 0.885), so the correct
verdict is "unresolved", not "joint wins".
Repro: `python audit/E_fair.py --molecule ccssco --variant default --scans audit/data/E_scans_ccssco_default_ms4.json --chain audit/data/E_scans_ccssco_default_v1chain.json --draws 25 --json audit/data/E_fair_ccssco_rebuilt.json`; `python audit/E_jitter.py`
Affects: `SUMMARY.md` §3 table rows 2 and 3; item4 §1c.

### F4. The separate side is quoted without any uncertainty, and its uncertainty is the dominant one — **should fix**
Win rates compare 20 joint draws against a single separate realization. Over
four equally legitimate ETKDG starts the single-start separate protocol spans
0.524–0.864 (butanol, superseded) and 2.138–3.281 (ccssco, rebuilt). The
quoted "resampling jitter of 0.028" is a between-budget difference, not a
resampling estimate; the bootstrap SE of the joint median is 0.0088.
Repro: `python audit/E_jitter.py`
Affects: "gap +0.0195 against a draw SD of 0.047 and a resampling jitter of
0.028"; every "joint win rate" figure; "+0.142"/"+0.088".

### F5. The rebuilt ccssco grid's fit target is decided by an arbitrary tie-break at ~40% of sampled nodes — **blocks publication** (cross-cutting; affects every ccssco RMSE, not only §3)
The grid's node selection is "lowest `E_ref` over the `n_starts` starts", but
`E_MM` is computed from that start's *own* pre-ANI geometry. On 10 seeded
rebuilt-ccssco nodes recomputed with my own generator (which agrees with the
grid's `E_MM` to **0.0002 kcal/mol** at 8 of the 10, so the force field is
right), **4 of 10 nodes** have two or more starts whose `E_ref` agree to within
0.01 kcal/mol while their `E_MM` differs by **more than 1 kcal/mol**, max
**4.211**. Example, node 2634: starts at `E_ref = −621626.627` both, `E_MM`
−1.800 and +2.412; the grid stored +2.4122. Since the fitted quantity is
`Δ = E_ref − E_MM`, the target at such a node is a coin flip with a ~4 kcal/mol
amplitude; over the 10 nodes the two tie-breaks differ by **1.273 kcal/mol**
centred RMS — about half the GAFF2 bar (2.677) and ten times the stated d=3
reference floor (0.1248). butanol is clean (0/10, 0.0007). Any ccssco
difference below ~1 kcal/mol — which is every gap in §3 — should be reported
as unresolved.
Repro: `python audit/E_scans.py --molecule ccssco --variant default --mode check --check-nodes 10 --n-starts 4 --workers 2 --json audit/data/E_check_ccssco_default.json` then `python audit/E_checks.py`
Affects: every ccssco number in §3 and §4; item4 §8's "`E_MM` reproduces the
grid to 0.0010 kcal/mol" (true of the superseded single-start grid, not of the
rebuilt one).

### F6. The comparison is scored only on the joint method's native surface — **should fix**
On a fair, held-out evaluation on the relaxed-scan surface the two methods are
indistinguishable at equal points (win rates 44–56%) and the separate method
wins at equal reference calls. The reports never state that the sign of the
result depends on which surface is scored.
Repro: `python audit/E_crosssurface2.py`
Affects: `SUMMARY.md` §1 "Fitting `d` torsions jointly … beats fitting them
separately"; §3 in full.

### F7. "Best of four protocols chosen on the test surface" is test-set selection — **minor** (direction favours the separate side)
Three of the four relaxed protocols are selection rules over one record set,
and the best is picked by its evaluation RMSE. On the rebuilt ccssco grid the
best single start is 2.138 against a mean of 2.445 (SD 0.483), so "separate at
its best" overstates the practitioner's expectation by ~0.3. Against the
*mean* single start the joint fit wins ccssco `nominal` by +0.105 at equal
points instead of losing by −0.203.
Repro: `python audit/E_jitter.py` (`single_start_spread`).
Affects: the "at its best" row of the §3 table (both directions).

### F8. `frac_beating_gaff2` uses the full-grid bar for held-out scores — **minor**
`benchmarks/validation/joint_vs_separate_relaxed.py:627-630` passes the
full-surface GAFF2 RMSE into both the `full` and the `heldout` blocks, while
`gaff2_on_heldout` is computed and discarded. Bars differ by 0.0074 (butanol)
/ 0.0034 (ccssco) — not enough to move any reported percentage.
Repro: read the file; `python audit/E_fair.py …` reports the paired, per-mask
bar instead.
Affects: "All 240 joint draws beat default GAFF2".

### F9. "All 240 joint draws beat default GAFF2" is grid- and budget-specific — **should fix**
Reproduced (100%) on the superseded grids at every budget. On the rebuilt
grids: butanol 100% at N≥47 but **28%** at N=12 (the equal-reference-call
budget), ccssco **68%** at N=54 and **0%** at N=14, because the rebuilt GAFF2
bar fell (3.1982 → 2.6769) while the joint fit at that budget did not improve
correspondingly.
Repro: `python audit/E_report.py audit/data/E_fair_ccssco_rebuilt.json`
Affects: item4 §7's closing sentence ("the part of the published claim that
survives intact").

### F10. `_restrict` drops `FitData.driven_keys` — **minor, and immaterial here**
`benchmarks/validation/joint_vs_separate.py:143-155` rebuilds `FitData`
without `driven_keys`, so every separate fit runs the greedy term search in
plain alphabetical order while every joint fit visits the driven sets first —
an order `fitting.select_term_sets`' own docstring calls "part of the answer".
I measured it in all 18 relevant cells: the effect is **0.0000** in 16 of 18,
+0.0419 in one (rebuilt butanol `shared`, v1 chain, shipped fitter) and
−0.8908 in one ridge-off cell. Not a systematic handicap; worth a one-line fix
for determinism, not a correction to any number.
Repro: `python audit/E_drivenkeys.py`
Affects: nothing material.

---

## 7. What I could not check here

* **Whether the rebuilt-grid scans should preset the non-driven rotamers.**
  My multi-start scans do (matching the rebuilt grid's own generator); the
  project's `relaxed_scans.py` does not. That makes my separate side stronger
  than theirs by construction, and I cannot say which is the "right"
  practitioner protocol — only that the grid's own nodes get the presets, so
  withholding them from the comparator is an asymmetry.
* **Whether a joint fit with `n_starts = 1` is usable.** The equal-reference-call
  verdict hinges on it, but the only single-start grids in the repo are the
  superseded, reference-contaminated ones, so the arm cannot be measured
  cleanly without regenerating a 1-start multi-template grid (not attempted —
  576 + 5,832 ANI optimizations).
* **`d = 4`, rings, charges, any molecule other than butanol and ccssco.**
  Nothing in §3 covers them and I added nothing.
* **The published figure `reports/figures/joint_vs_separate_fair.png`** — not
  regenerated or checked against the JSON.
* **Whether the ccssco tie-break defect (F5) also affects `butane`, the two
  unseen molecules, or the superseded grids** — only butanol and ccssco were
  sampled, 10 nodes each.

---

## 8. Summary (≤10 lines)

1. The instrument agrees: I reproduce the published `nominal` numbers and the
   whole coupling-vs-coverage table to four decimals with my own code.
2. The fairness machinery is sound — same `E_MM`, same zeroing, same
   centring, a real v1-style relaxed comparator exists, and the fixed slice
   genuinely pins the other torsions (ptp = 0.0 exactly).
3. **Every `shared` number in §3 predates `ridge_auto` (2026-11-25) and does
   not reproduce**; the ridge rescues the *separate* side (butanol fixed slice
   2.365 → 0.644), collapsing +0.791 to +0.103 and +4.499 to −0.039.
4. **The primary cost axis used `grid_n_starts = 1`.** With the rebuilt grids'
   own 4 starts, all four cells reverse: joint loses by 0.85–1.81 at 0–24% win.
5. **On the rebuilt grids at equal points, two cells flip sign**: butanol wins
   bigger (+0.12, +0.31, 100%), ccssco loses (−0.22, −0.30, 12%).
6. The separate side is quoted with no error bar and owns the larger one
   (SD 0.14–0.89 over four starts, vs a 0.009 SE on the joint median).
7. On the separate method's *own* surface, fairly held out, the two are
   indistinguishable at equal points (44–56% win rates).
8. `nominal`'s null result ("fitting jointly buys nothing") survives and
   generalises; `shared`'s "identifiability" mechanism does not.
9. New cross-cutting defect: at 4 of 10 sampled rebuilt-ccssco nodes the
   fit target `Δ` is set by an arbitrary tie-break worth up to 4.2 kcal/mol.
10. Net: the recommendation "fit jointly" is defensible at `d = 2` on the
    rebuilt grid at equal points; the published effect sizes, win rates,
    primary-axis verdict and `shared`-mode mechanism are not.
