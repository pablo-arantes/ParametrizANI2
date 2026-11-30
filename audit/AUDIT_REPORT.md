# Independent audit of ParametrizANI2

**Auditor:** independent; wrote none of the code under test. **Brief:** try to
break the claims, not confirm them. **Date:** 2026-11-30. **Commit audited:**
`f6d4964` ("Record the upstream-reflection recommendation…", 2026-11-26), branch
`pre-audit-fixes`, working tree clean. All audit output is on branch `audit`,
under `audit/`. **Nothing under `parametrizani2/`, `tests/`, `benchmarks/`,
`reports/` or `docs/` was modified, and nothing was fixed.**

Ten auditors worked in parallel, each with its own instrument written from
scratch. No module under `benchmarks/**` or `tests/**` was imported, copied or
executed as a measuring device; they were read, closely, to establish **how**
each published number was produced — which is itself the finding in several
cases. Method, environment, seeds and reproduction: `audit/METHOD.md`. Per-check
detail: `audit/findings_{A..H,M,S}.md`. Every quantitative claim found in
`reports/SUMMARY.md`, `reports/validation.md` and
`reports/CHANGES_PRE_AUDIT.md`, with IDs: `audit/claims_inventory.md`. Raw
numbers: `audit/data/`.

## The verdict in one paragraph

**The science is largely sound and the write-up is not yet publishable.** The
fitting engine is correct — an independent NumPy re-implementation reproduces
every fitted coefficient **bit-identically** on five molecules, and the `d = 1`
regression against ParametrizANI v1 is **exact (0.0)** against the frozen
baseline, the live installed v1 and a fresh re-derivation, on four data sets and
25 adversarial probes. The aliasing analysis is right. The unregularised
`shared` force field really is catastrophic. The grid rebuild really did fix the
single-template defect. The CLI repair really is general: two molecules the
project has never seen ran end to end with **zero fixes**. But almost every
*instrument* the project measures itself with turns out to be weaker than the
measurements it certifies: the published floors are scored against an `E_MM` no
force field produces; the reference "noise floor" of `< 1e-07` is a
determinism check, and the real figure is **0.38 for ccssco and ≥ 0.73 for
acetanilide against a 0.7806 floor**; the cancellation ratio that §0 calls "the
physically meaningful diagnostic" can be driven from 4.83 to 4,835 by a
reparametrisation that leaves the potential bit-identical; every "runs N% too
hot" MD verdict is an artefact of a 0.5 ps equilibration; and the shipped
`shared` export silently deletes GAFF2 torsions it never zeroed, which destroys
a benzene ring on the first drug-like molecule anyone tried. Eleven published
differences sit inside their own ground-truth noise. One withdrawn claim is still
published as confirmed. Four cited evidence files are not in the repository.

**Counts.** Of the 167 claim verdicts in the table below: **77 CONFIRMED**,
**40 CONFIRMED BUT MISLEADING**, **43 NOT REPRODUCED**, **7 NOT CHECKABLE
HERE**. Six claims were refuted *in the project's favour* — it is harder on
itself than the evidence requires in at least six places.

**The twenty-one findings that block publication**, by auditor, each with a minimal
reproduction in the corresponding `findings_*.md`:

| # | finding | by |
|---|---|---|
| 1 | the published floors are scored against an `E_MM` computed at a geometry the grids do not ship (5.4x the butane floor) | A |
| 2 | the d=3 reference noise floor is quoted on the wrong surface: 0.54, not 0.12 | C |
| 3 | acetanilide's 0.7806 floor bounds nothing — provable reference error >= 0.73, shown by construction | C |
| 4 | the withdrawn "exactly linear in `d`" claim is still published as confirmed in `validation.md` and `docs/` | D |
| 5 | "258 points to match the full-grid fit" is a survivor median (11 of 20 runs never reached it) | D |
| 6 | every `shared` number in §3 predates the shipped fitter, and the ridge rescues the *separate* side | E |
| 7 | the primary cost axis was computed at `n_starts = 1`; on the rebuilt grids it reverses all four cells | E |
| 8 | two headline joint-vs-separate cells reverse sign on the rebuilt grids at equal points | E |
| 9 | the rebuilt ccssco fit target is set by an arbitrary `E_ref` tie-break at ~40% of sampled nodes (1.273 centred RMS) | E |
| 10 | a 27.2x eV/Hartree swap in `reference.energy_scale` survives all 928 tests | F |
| 11 | `shared` exports frcmod records for quartets `mm` never zeroed — unfaithful export (0.1801) and a benzene ring puckered to 57 deg | G |
| 12 | `ridge_auto` either fails outright or costs 2.3-2.9x the accuracy on unseen molecules | G |
| 13 | `docs/` never mention the ridge, the cancellation diagnostic, gradients or MD at all | G |
| 14 | the installed console script cannot run any `--ground-truth` command from any directory | H |
| 15 | every number in quickstart §5's output block is wrong, plus three undocumented warnings | H |
| 16 | `ground-truth --list`'s three RMSEs are stale in the docs (code and reports are current) | H |
| 17 | the headline `fit` command does not converge, and `--max-points` is in no document | H |
| 18 | every "runs N% too hot" MD verdict is an artefact of the 0.5 ps equilibration | M |
| 19 | the quantity called "the floor" is the *natural row order* of a lottery, and is not a floor: the same basis reaches 0.6591 on acetanilide against the published 0.7806 | S |
| 20 | the d=3 "ceiling, not a schedule" is false -- the gap closes monotonically to +0.002 and the probe stopped at 8% of the grid | S |
| 21 | the published floors are unregularised while the shipped fitter is ridged, so no published "gap to floor" describes the shipped configuration | S |

Auditor B reports **no** blocking finding: the ten bookkeeping invariants hold,
several more strongly than claimed.

---

## The claims table

Verdicts: **CONF** = CONFIRMED · **MISL** = CONFIRMED BUT MISLEADING · **NR** =
NOT REPRODUCED · **NC** = NOT CHECKABLE HERE. "Audited" is the audit's own
number, from its own code. Energies kcal/mol, mean-centred throughout. The `by`
column names the auditor; full detail in `audit/findings_<X>.md`, claim IDs in
`audit/claims_inventory.md`.

### 1. The d=1 regression against ParametrizANI v1

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| `d=1` backward compatibility exact on fitted coefficients | 1.8e-15 worst case | coefficients **exactly 0.0** vs `fit_v1_profile` *and* the live installed v1 on all 4 data sets; worst derived delta 7.8e-16 | **CONF** | A |
| best RMSE, four published data sets | 0.941050914286 / 0.594878937532 / 0.595504058215 / 0.447354346783 | identical to 1.9e-13…4.8e-13 (all 12 printed decimals) | **CONF** | A |
| the four per-run RMSE sequences | as printed | reproduce to **all 10 printed decimals** | **CONF** | A |
| phase-convention claim (term 4 the only differing column, never activated) | 1.5, `[4]` | 1.5000000000000009, never-activated `[4]` | **CONF** | A |
| "exact at machine precision" as the whole truth | — | 0.0 over **25 adversarial probes**; float32 input to live v1 diverges by 5.0e-07 (inside v1's own 1e-6 tolerance; the package is the correct side) | **MISL** (scope) | A |
| "1.8e-15 … **on the fitted coefficients**" | coefficients | the coefficients are exact; 1.8e-15 is in the fitted *curve*, as `validation.md` §1 itself says | **MISL** (wording) | A |
| v1 AIMNet2 ~27x unit bug (`HARTREE_TO_KCAL` on an eV value) | not executable | not executable (no model file). **But the same bug class is live and untested in `parametrizani2`**: see group 12 | **NC** | A, F |

### 2. How closely the frcmod export reproduces the fitted correction

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| export faithful to | 6e-05 ("800x inside the 0.05 target") | **1.27e-03** butanol reference config, 1.32e-03 butane, 7.1e-04 butanol+ridge (what ships) — ~40x inside, not 800x; **all of it 4-decimal `PK`/`PHASE` text** | **MISL** | A |
| … on a molecule with torsions off the driven bonds | — | **0.1801** on guaiacol — **3.6x outside the 0.05 target**, 3,000x the claim | **NR** | G |
| `E_fit` vs exported AMBER energy differ by a pure constant | 1e-11 | analytic folding 2.9e-11 … 8.2e-10 **CONF**; through the written file sd **7.0e-04**, max dev 1.14e-03 | **MISL** | A |
| accuracy survives export, butanol `shared` | 0.2158 → 0.2381 | **0.23809** on an independently rebuilt prmtop — exact. But the gap is **not export loss** (1.3e-3); it is the grid's stored `E_MM` | **CONF** / **MISL** | A |
| … butane and ccssco (unpublished) | — | butane 0.0092 → **0.0501** (5.4x worse); ccssco 1.5006 → 1.5006 (exact) | new | A |
| re-minimizing moves driven angles 1–7 deg, giving 0.37–0.69 | 0.371 / 0.687 | not re-run | **NC** | — |
| `to_frcmod` unexportable constant, butane `shared` | 3.6797 (was 6.1416) | value lives in a `tests/` fixture the audit may not execute; **the formula is CONF** to <1e-9 on six fits | **NC** / **CONF** | A |
| type-level zeroing invariant holds per torsion term | holds | holds on the three project molecules (27/27/7 instances, all zero in the all-zero variant). **Fails as a cross-module invariant** on any molecule with inventory quartets off the driven bonds: `shared` writes records for 11 quartets where `mm` zeroes 2 | **CONF** / **NR** | A, G |
| `zero_wildcards=False` leaks via tleap file order | 1.100 on 26 of 27 butane `c3-c3` | **26 of the 28 non-zero terms carry PK/IDIVF = 1.100000 exactly**; the `True` default is safe in 4 configurations | **CONF** | B |
| "tleap decides the merge by **file order**" | file order | reproduced within a file, but a non-zero wildcard in a **second** frcmod loaded afterwards does **not** leak — file order alone does not predict the outcome | **MISL** | B |
| `shared` methyl summation through tleap at IDIVF 1 and 3 | <1e-5 | prmtop **bit-identical** at IDIVF 1 and 3; \|Δ(PK/IDIVF)\| 4.4e-16. Round-trip through 4-decimal text is 1.13e-05, from PK truncation, not IDIVF | **MISL** | B |

### 3. Joint n-D fit vs separate 1-D scans at equal budget

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| joint − fixed-slice separate (as published) | +0.104 / +1.835 / +0.748 / +1.664 | +0.1036 / +1.8351 / +0.7483 / +1.6636 — exact with ridge **off** | **CONF** | E |
| joint − best relaxed separate | +0.047 / +0.791 / +0.142 / +0.088 | superseded grids: +0.0473 / **+0.777** / +0.1245 / +0.0814. **Rebuilt grids: +0.123 / +0.308 / −0.222 / −0.302** | **MISL** / **NR** | E |
| joint win rate (was 95–100%) | 80 / 100 / 90 / 75 % | superseded paired **76/100/76/64**; **rebuilt 100/100/12/12** | **MISL** | E |
| butanol `nominal` is a tie on equal reference optimizations | +0.0195, draw SD 0.047, jitter 0.028 | gap +0.0227, SD 0.0459; bootstrap SE of the median **0.0088** (the quoted 0.028 is the N=47→48 difference, not a resampling estimate); the separate side's own 4-start spread is **SD 0.1395** | **MISL** | E |
| "three decisive cells plus one null; the other three +0.70 to +0.93 at 100%" | +0.70…+0.93 | reproduced on the superseded grids. **On the rebuilt grids, same axis: −0.85 / −0.80 / −1.72 / −1.81, joint wins 0–24%** | **NR** | E |
| at d=3 separate is "worse than doing nothing" | struck | striking was right: 3.2670 slice vs 2.6611 relaxed; rebuilt best separate **2.1811** < GAFF2 | **CONF** | E |
| "in `shared` the separate approach breaks outright" | kept for butanol (1.322) | 1.3215 ridge off; **1.0826** shipped, best separate **0.6443**, which **beats** GAFF2 → strike for butanol too | **NR** | E |
| joint on the separate fits' own points buys nothing (`nominal`) | −0.006…−0.169 in 5 of 6 | reproduced; rebuilt +0.004 / −0.092 / −0.192 / +0.058 / −0.132 / −0.025 | **CONF** | E |
| coverage is worth | +0.109…+0.766 | reproduced; rebuilt **+0.215…+0.908 and one −0.167** | **MISL** | E |
| controls not ill-posed | full rank, cond 7–14 | rank-complete, cond **5.15–14.6** | **CONF** | E |
| `shared` joint dominates separate | +0.676…+4.499 | exact with ridge **off**; **−0.053 to +0.383 (4 of 6 negative)** with the shipped fitter on rebuilt grids | **NR** | E |
| fraction of draws beating GAFF2: "all 240 joint draws" | 100% | 100% on the superseded grids; **rebuilt: butanol 28% at N=12, ccssco 68% at N=54, 0% at N=14** | **MISL** | E |
| fraction of *separate* fits beating GAFF2 | 88 / 64 / 10 / 20 % | the ridge changes this: butanol `shared` separate now beats GAFF2 (0.6443 vs 0.7538) | **NR** | E |
| "all of §3 is on the superseded grids" | stated | confirmed — all four fair JSONs carry `grid_n_starts = 1` | **CONF** | E |

### 4. Points to beat GAFF2, points to match the full-grid fit, and the cost ratio

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| the withdrawal: "20 and 30 are identically `n_min`" | censored | `n_min = 2*d*nmax` exactly; medians exactly 20.0 / 30.0 with **17/20 and 14/20 runs at the floor** | **CONF** | D |
| points to beat GAFF2, d=1 | median 12 (IQR 10–13, min 8) | **12.0** (IQR 10.8–13.0, min 8, 24/24 crossed) | **CONF** | D |
| … d=2 | median 14.5 (IQR 13–18, min 10) | **13.0** rebuilt (IQR 12.0–15.5, min 9); 14.5 reproduces exactly from the stored superseded data, but it is the **best of four cells** (shipped `shared` needs 16–18) and the published min of 10 is cell-selected where another published cell gives **7** | **MISL** | D |
| d=3 crossing "not yet re-measured" | — | **21.0 is measured and reported** in `item3_linearity.md`; rebuilt grids give **31.5 / 30.0** | **NR** | D |
| the §2 caveat "with **reduced term sets**" | provenance | 12 and 14.5 use the shipped full `gaff` set; what enabled sub-`2*d*nmax` fits was `n_min = 4` plus the greedy search | **NR** | D |
| d=1 → d=2 ratio from the genuine floor | 1.21, not 2.0 | 1.208 ✓; rebuilt 1.08 / 1.17 | **CONF** | D |
| item3 "clearly sublinear, 1.75x d=1→d=3" | 1.75x | rebuilt **2.63x** first-passage, **2.90x** sustained, against linear = 3x | **NR** | D |
| are the crossing fits exactly determined? | not claimed | **not saturated**: `n_params` 5–15, rank = `n_params` always, rank-deficient **0%**, `N ≤ n_params` in **0%** of 24 runs, cond 1.7–90, train RMSE 0.04–1.32 | the number measures something | D |
| the crossing definition | — | **first passage of a very noisy curve**; sustained crossings are **25–40% larger** (15.0 / 18.5 / 43.5) | **MISL** | D |
| points to match the full-grid fit | 60 (d=2) / 258 (d=3) | **258 is a survivor median** — 11 of 20 runs never reached it in 300 points; 7 of 8 audit seeds never reach it in 360. d=2 ≈ 81 on the rebuilt grid | **NR** (d=3) / **MISL** (d=2) | D |
| the match criterion | absolute 0.1 | 33% of the d=2 floor, 5.7% of the d=3 floor, and **below the project's own 0.1248 d=3 noise floor**. Under a 10% relative tolerance the d=2→d=3 ratio is **2.2x / 0.86x**, not "clearly superlinear 4–6x" | **MISL** | D |
| zero-correction control beats GAFF2 on none of the three | none | 1.0645 / 1.6097 / 3.4912 vs 0.0693 / 0.7615 / 2.6769 — beats none | **CONF** | D |
| `N` for the full basis to be selectable | 14/27/39 `nominal`; 39/89/64 `shared` | **exact** — but "selectable" means only "no fold's training set is smaller than the column count", a closed-form function of `(n_columns, n_folds)` with no data in it; at that N the admitted model scores `rmse_cv` **0.76–266.75**, and **the shipped search never selects the full basis** (47 of 71 columns even with all 576 nodes) | **MISL** | D |
| at `N = 2*d*nmax` the forced full basis is rank-deficient | 100% of runs | 100% — but it is an **arithmetic certainty** (columns always exceed N) and the forced fit interpolates (train RMSE 1e-10) | **MISL** | D |
| `k=5` best or tied-best; LOO never better | — | reproduced (loo selectability 12/22/32 vs 14/27/39) | **CONF** | D |
| cost ratio vs a full scan, like-for-like? | implicit | **yes** — `n_starts = 4` on both sides, full grids cost 144 / 2,304 / 23,328 reference optimizations, ratio unit-invariant | **CONF** | D |
| the saving | "17–40x" | **7.89–40.08x**; the low end silently drops the two shipped-`shared` d=2 cells (7.89x, 9.6x) | **NR** | D |
| … and as a budget a user can spend | 39.7x / 277x implied | an **oracle** ratio; the achievable stop gives **2.9x / 26x** | **MISL** | D |
| the withdrawn claim's status in the repo | withdrawn | **still published as confirmed** in `validation.md` §3 and asserted as fact in `docs/sampling.md` and `docs/limitations.md`; no `docs/` page carries a superseded-grid banner | **NR** | D, H |

### 5. sobol vs grid-random

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| `SamplingSettings.mode` default is `sobol` | sobol | **sobol** (`sampling.py:365`, `info --defaults`, `fit --help`) | **CONF** | H |
| "the defaults are unchanged … `grid-random` … still ship" (`CHANGES_PRE_AUDIT.md` §4) | unchanged | **false**: `grid-random` does not ship. `cv_tol = 1e-4` does | **NR** | H |
| 42 of 42 cell means favour sobol; largest adverse point 1.39 SE | 42/42 | on two unseen molecules, 16 matched cells: sobol better in 8, grid-random in 7, 1 tie — clearly better in the **sparse** regime (5/5 at N ≤ 160) and a coin flip above it. With 3+2 seeds this **does not refute** the 10-seed study, and is reported as such | **NR as stated** | G |
| at d=3 the advantage (0.05–0.10) is below the noise floor | below 0.12 | correct in direction, understated: **4–8x below** the real ccssco floor of 0.38 — but on **glycol** the same advantage is **300x above** that grid's noise and *is* resolved, so the caveat belongs to the molecule, not to `d` | **MISL** | C |
| "the advantage grows with `d`" does not survive | withdrawn | **confirmed**: the ordering is acetanilide d=2 **−0.596** > ccssco d=3 −0.076 > glycol d=3 −0.030 > butanol d=2 −0.021 — the largest **and** the smallest are the two d=2 molecules | **CONF** | S |
| "6 points saved at d=2" reproduces | 6 | ladder too coarse to resolve 6 points; the fine-ladder run was killed | **NC** | S |
| "74 at d=3" does not reproduce | does not reproduce | partly: 1 of 10 grid-random and 2 of 10 sobol seeds *do* come within 0.1 by N=420, so "never reached" is 8–9 of 10, not 10 of 10 | **MISL** | S |
| 42 of 42 cell means favour sobol over **391** matched comparisons (348 favouring, 43 adverse) | 42/42; 391; 348 | 42/42 **CONF** from the committed JSON; but the committed raw curves hold **402** matched points and **359** favouring, not 391/348 — and the wrong counts ship in `sampling.py`'s docstring. Own study: **8/8** cells, 53/60 per-N means, 423/600 (70.5%) individual draws | **CONF** / counts **NR** | S |
| largest adverse point 1.39 SE | 1.39 SE | exact (ccssco/nominal/cv0.05/N=31: +0.3174, SE 0.2279, t = +1.393); at a **paired** SE the worst is t = +1.12 | **CONF** | S |
| "sobol moves the mean, **not the variance**" | — | **wrong in sobol's favour**: sd(sobol)/sd(grid-random) median **0.729**, sobol the tighter arm in **46 of 60** | **NR** | S |
| Phase-3 convergence medians (26 vs 34, 60 vs 73, 145.5 vs 211.5, 258 vs 283) | — | provenance confirmed; the 258 column is the survivor median of group 4 | **MISL** | D |

### 6. The behaviour of the stopping rule at d=1, 2 and 3

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| **the held-out rule, as shipped** | "the stopping rule is SOLVED" | **unreachable from the CLI**: `ActiveLoopSettings.heldout = None` and `grep heldout parametrizani2/cli.py` → 0 hits. A user cannot invoke the rule the reports call solved | **NR** | G |
| the *specified* rule at d=2 on real molecules | 14/20, stop-N 114–396 | fires on **1 of 2** unseen d=2 molecules: fluoroethanol **converged at N = 188**; guaiacol never fires and ends on the **hard cap at 300**, `converged: False` | **CONF (partially)** | G |
| d=3 held-out gap to its floor | +0.120 (`nominal`) / +0.274 (`shared`) | both **inside** the ccssco ground-truth noise of 0.38 → **not resolved** | **NR** | C |
| d=2 held-out gap | +0.014 | 2.6x the butanol noise of 0.0055 → resolved, marginally | **CONF** | C |
| "6 of 8 d=2 runs stop exactly at `N_min`" | 6/8 at 196 | the headline row is **20 runs**; the 6/8 comes from a different 8-run configuration — two experiments merged in one sentence | **MISL** | coord |
| d=1 cannot fire on a 36-node grid | 0/20 | **0/20**, and derived analytically: cannot fire below **N = 188** at d=1 | **CONF** | S |
| d=3 specified / d=3 held-out `nominal` / `shared` / d=2 specified / d=2 held-out | 0/8; 8/8 216 +0.120; 8/8 223 +0.274; 14/20 234 +0.009; 20/20 197 +0.014 | **every cell reproduced** with an independently written loop: 0/8; 8/8 216 [213–225] **+0.1197**; 8/8 223 [210–230] **+0.2743**; 14/20 234 [191–326] **+0.0086**; 20/20 197 [196–198] **+0.0144** | **CONF** | S |
| `N_min` = 196 (d=2), **204** (d=3) | 196 / 204 | 196 ✓; at d=3 the earliest firing N is **205** — 204 is not a visited N, and the project's own `heldout_ccssco.json` records `first_eligible_n = 205` | **MISL** | S |
| stop-N moves under 3% between `cv_tol` 1e-4 and 0.01 | <3% | **0.0%** — ccssco held-out stop-N is *identical* (216→216, 223→223) | **CONF** | S |
| …against "the specified rule's certification point moved **46%** (234 → 126)" | 46% | the 46% is DESIGN 5.1 on the **superseded** grid at **d=2**; the <3% is the **rebuilt** grid at **d=3** — different grid, molecule and `d`, so the two halves of the comparison are not matched. S's own attempt was invalid and is explicitly discarded (script defect, disclosed) | **NC** | S |
| the stopping study's sampler | — | **hard-coded `grid-random`** (`heldout_stopping.py:201`, no CLI override) while the shipped default is `sobol`, undisclosed in §7 item 3. Re-run under `sobol` it does not move (196 [196–200] vs 197 [196–198]) — exposure documented, not damaging | **MISL** | S |
| no leakage, asserted three ways | bit-identical `pk`/`phase` | **reproduced and strengthened** — poisoning every reserved node upstream of the draw leaves the fit bit-identical (max param change **0.0**) in `shared` *and* `nominal` on real molecules, while the reserve score goes to 1.18e6. **But the test cannot fail** (`fit` is handed only the training rows), and there is a channel the guard cannot see: `ActiveLoop._hint_for` would feed a **reserved** point's geometry to **17–19%** of training points under the documented `--warm-start-hint`. Also: the rule's own hyperparameters were chosen by scoring gap-to-floor on the same three molecules, so the gaps are in-sample w.r.t. that choice | **CONF** / **MISL** | S |

### 7. The cost of the nominal-vs-shared mismatch

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| cost of stopping on the `nominal` model, d=2 | +0.0407, margin "4.7x thinner", worst seed +0.0977 | +0.0407 median, +0.0977 max, ratio 4.74 — **all exact**. But "4.7x thinner **margin**" is a ratio of *excesses*; the margins to the 0.1 budget are 0.0914 and 0.0593, a ratio of **1.54**. It is 283x the butanol ground-truth noise, so resolvable as a number | **CONF** / **MISL** | S, C |
| "worst seed +0.0977 against a 0.1 budget — **9.7x at d=1**" | — | the 9.7x is the **d=1 margin ratio** (+0.0011 vs +0.0104), not a multiple of the 0.1 budget; two quantities in one clause | **MISL** | coord |
| `ProductionFitter.evaluate` raises in `shared` mode | raises | `driver.py:830` raises; `supports_grid_evaluation` is False in `shared` | **CONF** | S |
| surrogate R² median 0.9993 (min 0.8256) | — | exactly butanol's `r2_all` median/min; butane and ccssco medians are 1.0000, so the quoted "median" is the worst of three — conservative | **CONF** | S |
| surrogate off by "44x at d=2, 226x at d=3" | 44x / 226x | the factor is `2 x max / 0.05`, a definition that appears only in the fragment: 2x1.109/0.05 = 44.4, 2x5.641/0.05 = 225.6. Neither 0.306/0.05 nor 1.11/0.05 gives 44 | **MISL** | S |
| **at d=3 `shared` never comes within 0.1 of its floor at any budget** — "a ceiling, not a schedule … new and unexplained", "arguably the most important open question" | best 1.6485 vs 1.5006, to N=480 | **it is a schedule.** A learning curve past the probe's stopping point falls monotonically: +0.134 (N=480) → +0.079 (720) → +0.048 (1000) → +0.019 (2000) → **+0.002 (5832)**, crossing 0.1 at **N ≈ 550–600**. The probe stopped at **8% of the grid**. The gap is *also* measured between two differently-regularised estimators (group 11), and at 0.38 ground-truth noise it was never resolvable either way | **NR** | S (+C) |
| "dominates `nominal` on two of three molecules and ties on the third" | — | the `nominal` column is **index**-level zeroing while `shared` is type-level; like-for-like `nominal` is 0.0267 / 0.3567 / 1.7546 and the ridge wins 3/3 — but butane's "tie" (0.0001) and ccssco's win (0.0660) are **inside the ground-truth noise**, and butane's ridged RMSE is **0.0216 ± 0.0073** over row permutations against `nominal`'s 0.0171 | **MISL** | A, C, M |

### 8. Sensitivity to `cv_tol`

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| `cv_tol` stays at 1e-4; 0.01 worse on held-out in 26 of 28 cells | 26/28 | on two unseen molecules scored on their own full 576-node grids: 1e-4 beats 0.01 in **9 of 12** cells (2 ties, 1 loss) and 0.05 in **12 of 12**. The decision is **vindicated out of sample** | **CONF** | G |
| 0.01 costs +0.054 (glycol) / +0.356 (acetanilide) | +0.054 / +0.356 | both exact at the stored row order (+0.0543 / +0.3561). **Over 25 row permutations the acetanilide cost collapses to +0.0764, with overlapping distributions** — the published figure is a minimum draw minus an upper-tail draw — and butane's +0.058 becomes +0.0072. glycol (+0.061), butanol (+0.067), ccssco (+0.040) survive. C independently finds +0.356 is also inside acetanilide's 0.73 ground-truth noise. **acetanilide is one of the two molecules the decision was made on** | glycol **CONF** / acetanilide **NR** | S, C |
| "0.05 costs 0.10–0.22 in shared mode" | confirmed | consistent with G's 12/12 | **CONF** | G |
| `_fold_indices` keys folds by **row position**, so the floors are the optimistic end | butane 0.0146±0.0058 (quoted 0.0092); butanol 0.2247±0.0054 (0.2158); acetanilide 0.8805±0.1050 (0.7806); glycol 0.6499±0.0059; ccssco 1.4992±0.0007 | **confirmed on four independent fronts, and understated.** 50 permutations agree with the reports' 10 to within their own sd. **What the quoted number is, which the reports never say: the natural row order** — the 4th percentile for acetanilide, 20-24th for butanol/butane, but the **56th and 84th** for ccssco/glycol, so "the optimistic end" is **false for two of the five**. It also selects the **ridge λ** (2/10 butane and 4/10 acetanilide permutations get no penalty at all) and moves a drug-like molecule by **0.404 over 5 orderings — 26x the disclosed 0.0152**. Mechanism: `corr(n_params, RMSE) ~ −0.9` — the published orders are the ones that bought the most terms | **CONF, understated** | S, A, G |
| the quantity called "**the floor**" / gtfit: "the best energy fit the basis can achieve on every node" | the floor | **not a floor.** With no model selection the same basis on the same nodes reaches butane **0.0042**, butanol **0.2085**, ccssco **1.4986**, acetanilide **0.6591**, glycol **0.5991** — the published value is **+0.1215 above it on acetanilide** and +0.0553 on glycol. Every "gap to its floor" in the project is a gap to an arbitrarily selected model | **NR** | S |
| the same defect through a shipped knob | — | `FitSettings.random_state`, documented as a reproducibility seed, moves the floor by **213% of its own value on butane** (0.0046-0.0243) and **51% on acetanilide** (0.7581-1.1523) | new | S |
| 0.01 discards 35-73% of the selected terms | 35-73% | butane 74%, butanol 68%, ccssco 24%, acetanilide 42%, glycol 61% — the range is **24-74%** | **CONF** | S |
| `k=5` best or tied-best in all **four** cells; LOO **never** better | 4 cells | the fragment has **six** cells; k=5 is best in **0 of 6** on the project's own protocol and LOO beats it in **5 of 6**; the project's own table already contradicts "never" (butane `shared`: LOO 0.0819 < k=5 0.0852). On the full grid k=5 is best in 2 of 5 molecules. S states plainly that its absolute values sit systematically above the project's, so it does **not** claim their numbers are wrong — only that the claim as written is | **NR** | S |

### 9. The unseen molecules and the MD population comparison

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| "`parametrizani2 fit` could not run at all — 15 manual fixes, 5 blocking" (all claimed fixed) | could not run | **the repair is general**: two unseen molecules ran end to end with **zero fixes** to the package | **CONF** | G |
| … "no entry point"; "three documented CLI spellings had no counterpart" | — | both **stale**: the console script exists and all four documented `refit` spellings work | **NR** (in the project's favour) | H |
| … "the CLI's ring refusal is dead code (`in_ring` is never derived)" | dead | **dead from the CLI** (confirmed: exit 0, silent, on a ring molecule) — but **alive** at the API level, so `docs/limitations.md`'s "the CLI, the Python API and the notebook all enforce it" is the false statement | **CONF** / **NR** | G, H |
| unseen molecules ran: 1,872 nodes, 7,488 optimizations, zero failures | — | the audit's own two molecules: **1,152 nodes, 4,608 optimizations, zero failures**, achieved angles to 1e-8 deg | **CONF** (reproduced in kind) | G |
| acetanilide 30 deg fails the mirror guard: 0.4805 RMS, max 3.121, **"all of it from 2 of 144 nodes"** | 2 of 144 | mirror numbers **exact** (0.48045 / 3.1209 / 2 pairs). But a **second exact symmetry** (180-deg phenyl flip, a graph automorphism) is violated by **1.049 RMS / max 5.477**, 0.955 net of slack, at **19 nodes** — so the error is **not** 2 nodes | **NR** | C |
| acetanilide floor / GAFF2 | 0.7806 / 1.9104 | floor and baseline reproduce exactly (three auditors). **But the provable reference error is ≥ 0.73 = 94% of the floor**, shown by construction: one committed node is **5.4934 too high** | floor **CONF**, bound **NR** | A, C, D, S |
| "`n_starts = 4` is not enough on a drug-like fragment" | acetanilide FAILS | **refuted as a general statement**: guaiacol (17 atoms, aromatic, drug-like) gives mirror RMS **0.000243**, max 0.0034 — **700x inside** the 0.178 limit | **NR** | G |
| glycol is the cleanest in the project | 0.0001 | 0.000119, plus two further exact symmetries the audit added (C2 8.5e-05, C2×mirror 1.05e-04) | **CONF** | C |
| alias audit of "all 16 committed frcmods" | 0.0000 ×3; glycol 0.0012; acetanilide **2.4543**, torque 14.73 | **27** frcmods are committed; all 27 audited; every number **exact** (2.4543 / 14.7257 / 0.0012 / 0.0070 / 0.0000). The general alias rule verified against **measured** rank losses at 8 grid steps | **CONF** (count MISL) | M |
| "`PK*\|sin PHASE\|` is zero at every node, so neither fitted nor scored" | zero | the design matrix uses **achieved** angles, so that content carries RMS **0.0745**, range **0.338** — 9.5% of the floor | **MISL** | M |
| 24 deg: unconstrainable content 2.4543 → 0.0000, `n=6` 16.53 → 1.04 | — | 16.5308 → 1.0376 exact. But the same alias-free step at **8 starts puts 13.65 back into `n=6`** — so the amplitude is **not** an alias artefact | **CONF** / **NR** | M |
| 48 paired replicas: −12.2 K (t = −3.37), out-of-band 8/48 → 1/48 | — | arithmetic **exact** from the committed per-replica data (−12.22 ± 25.11, t = −3.370) — but **confounded**: see the equilibration finding | **CONF** / confounded | M |
| `n_starts = 8` at 24 deg: 292.2 ± 13.1 K, 0/48 outside the band | — | 292.24 ± 13.14, 0/48 exact; GAFF2 1/48 exact. **But `item9c`'s box also claims 0/48 for the `fitted` leg, which is 1/48** | **CONF** / **NR** | M |
| raw `shared` destroys 1-butanol within 20 fs, at 300 K and at 1 K; 3.9e12 K; 19% bond strain | — | **12/12 replicas blow up** for butanol, butane **and** glycol at 1/100/300 K; 3.9299988e12 K; bond ratio 1.18759 | **CONF** | M |
| ridged butanol 306.4 / 487.3 K vs GAFF2 313.1 / 521.5, "marginally better behaved" | — | the numbers are exact but are **n=1 vs n=1, with no butanol replica spread anywhere in `reports/data`**; 12 replicas give **Δ = −2.5 K, t = −0.36** | numbers **CONF**, comparison **NR** | M |
| ccssco raw "integrates but runs 42% too hot (424.9 K)" | 424.9 | 402.6 K at the project's 0.5 ps equilibration; **291.6 K = 0.97 of target at 5 ps** | number **CONF**, verdict **NR** | M |
| acetanilide "FAILS, and the ridge does not fix it" (352 / 354 vs GAFF2 305) | FAILS | reproduced at 0.5 ps (+38.1 K, t = +7.02); **+4.9 K (t = +0.94) at 5 ps, +2.7 K at 10 ps** | numbers **CONF**, verdict **NR** | M |
| "RESOLVED by adding starts … it takes an alias-free step **and** enough starts" | resolved | **not supported as an MD result** — the whole effect is the 0.5 ps equilibration transient, and the protocol is biased against the fitted exports (GAFF2 unequilibrated by ~13 K vs 25–44 K) | **NR** | M |
| exact Boltzmann populations: JS 0.1718 → 0.0226 (`shared`), 0.0481 (`nominal`); TV 0.4348 → 0.1414 / 0.1922 | — | GAFF2 **0.1718 / 0.4348 exact** with the audit's own binning and entropy; from the exported prmtops `shared` 0.0223 / 0.1439, `nominal` 0.0515 / 0.1995. **But §1a quotes the non-integrable fit**: the **shipped** ridge export gives **0.0345 / 0.1637 = 5.0x**, not 7.6x. §1a also states **no temperature** (JSD(GAFF2) is 0.301 at 200 K, 0.075 at 500 K) | **CONF** / **MISL** | M |
| the ANI-2x reference surface itself | — | re-evaluated at all 576 stored butanol geometries: **RMS 2.5e-7, max 1.1e-6** | **CONF** | M |
| mirror repair: measured but not applied; within 0.05 of the 8-start grid; 30 deg floor worse 0.7806 → 0.8688 | — | all **exact** (0.0091 / 0.0128 / 0.0108; 0.7806 → 0.8688); the repair really was not applied | **CONF** | M |
| §1a/§7.11 provenance: "the agent was stopped … has not been through a hand-back review" | caveat | **the fragments are better evidenced than their own caveat suggests** — every 48-replica statistic recomputes to the last digit from committed data. What is wrong is the *interpretation*, not the arithmetic | **CONF** (favourably) | M |

### 10. Floors, baselines and the reference noise floor

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| default GAFF2 baselines | 0.0693 / 0.7615 / 2.6769 / 1.9104 / 1.1635 | reproduced **exactly** by three independent instruments | **CONF** | A, D, S |
| full-grid floors (consistent `shared`) | 0.0092 / 0.2158 / 1.5006 / 0.7806 / 0.6545 | reproduced **exactly** by three independent instruments — as numbers | **CONF** | A, D, S |
| … as *floors* | — | the configuration is **geometry-inconsistent** (`E_MM` at an unshipped re-minimised geometry): target error sd 0.049 / 0.126 / 0.0008, **5.4x the butane floor** | **NR** | A |
| `nominal` floors | 0.0171 / 0.2997 / 1.7546 | 0.01707 / 0.29969 / 1.75460 | **CONF** | A |
| all five zeroing conventions, three molecules | 15 values | all 15 reproduce to four decimals | **CONF** | A |
| the rebuild improves the d=2 floor 16–31% under all five conventions | 16–31% | 15.8 / 30.8 / 15.8 / 25.4 / 30.0 % | **CONF** | A |
| reference noise floor, butane and butanol | < 1e-07 | the quantity that is < 1e-07 is a **one-sided determinism check** (`stored − min(starts)`, which can barely fail: 3 starts against the grid's 4). The **spread between the same starts** is 1.47e-04 (butane) and **1.023 RMS / 2.069 max** (butanol) | **MISL** | C |
| "a seeded 10% of **each** grid" | each | only butane (**4 nodes**) and butanol (58) were ever hysteresis-tested | **NR** | C |
| reference noise floor, ccssco | 0.1248 RMS, max 4.055 | **exact on `E_ref`** — but the floors are RMSEs of `delta = E_ref − E_MM`, whose violation is **0.5439**, because `E_MM` makes its own branch choice at **256 of 5832** nodes. Audited noise on the fitted surface: **0.38** | **CONF** / **NR** | C |
| so "the d=3 floor is ~0.12" | ~0.12 | **0.38 on ccssco and 0.0002 on glycol** — there is no `d`-dependent floor; it is a property of the molecule's hidden coordinates | **NR** | C |
| butanol mirror violation 0.0075 (was 0.797, 106x) | — | 0.00753 / 0.79687 / 105.9x — but **100% of it is one mirror pair** | **CONF** | C |
| single-template bias (the §0 finding) | 0.005 / 0.472 / 2.144 | **0.00476 / 0.4917 / 2.1562**, re-derived independently because the cited raw file was never committed | **CONF** | C |
| ccssco usable nodes after the rebuild | 5832/5832, 0 failures | all `ok`, `ref_fmax` max 0.00999978, steps max 203/500, angle error max 7.9e-08 deg | **CONF** | C |
| `branch_gap` median 5e-09, max 7.08 | — | 5.0059e-09 / 7.0818 over **5831 of 5832** nodes; and `branch_gap` is **not recoverable from the shipped artefacts** | **CONF** | C |
| the 4-vs-8-start check at d=3 "was NOT run" | not run | **the audit ran it**: butanol d=2 passes outright (max positive bias **1.8e-08**); ccssco at 8 starts gives **0.0018** over 58 nodes — the typical node is bounded, the 0.8% tail is not | gap closed | C |
| index- vs type-level zeroing identical at d=3 | 0.0008 / 0.034 | 0.00081 / 0.0344 | **CONF** | A |
| torus completeness, seam wrapping, rotamer coverage | pass on every grid | pass on all seven grids; `angles_instances_ref` reproduces from the stored geometries to **≤ 3.0e-05 deg** | **CONF** | C |

### 11. Ill-conditioning, cancellation and the ridge

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| condition numbers | 5.29e4 butanol, 9.17e5 butane, 1.03 `nominal` | 5.291e4 / 9.169e5 / 1.015–1.059 | **CONF** | A |
| both `shared` fits formally full rank; `warnings` empty at `cond_warn=1e8` | — | rank = n_cols (19/19, 53/53, 41/41); **0 warnings** at 1e8 | **CONF** | A |
| exported amplitudes, butanol `shared` | Σ\|PK\| 7123.86 / 26 terms / max 1632.96 / range 6.83 / ratio 1043x | 7123.8554 / 26 / 1632.9586 / **6.832** / 1042.73 | **CONF** | A, M |
| the same row in `DESIGN.md` §3.8a | range **7.10**, ratio 1043 | 7123.86/7.10 = 1003 — the row does not multiply out; **6.83 is right**, and **six cells in that table are wrong** | **NR** | coord, A, M |
| `nominal` cancellation | 4.26 / 1.54 / 0.6x | 4.2648 / 1.5437 / 0.6496 (DESIGN's 4.45/1.51/0.7 wrong) | **CONF** | A, M |
| gradient residual ≈ 201 kcal/mol/Å | 201 | max atomic \|ΔF\| **233.9** kcal/mol/Å from the exported correction vs 4.7 for the zeroed field — the magnitude holds and is **stronger** than stated, but the printed derivation (torque × angle) is dimensionally an energy | **CONF** / **MISL** | A, M |
| substituent offsets 1.17–3.85 deg sd | — | exact — but it is the residual to the **nearest** multiple of 120 deg, which jumps between nodes (402/174 split), so each labelled offset is bimodal at ~54 deg circular sd | **MISL** | A, M |
| the mechanism ("every torsion is the same dihedral shifted by ~120 deg") | — | holds for butane/butanol/ccssco/glycol (≤4.3 deg) and is **false for acetanilide** (19.6–58.1 deg sd), which still shows 11.7x cancellation | **MISL** | A |
| thresholds fire on exactly the right cases | 1e3 / 10 / 100 | true on the three calibration molecules; on the unseen ones **one false negative (acetanilide ridged 9.63, the declared failure) and three false positives** | **MISL** | A, M |
| `cancellation_ratio` is "the physically meaningful diagnostic" | — | **not a property of the force field**: an exact line-splitting reparametrisation leaves the potential bit-identical to 7e-11 and drives the ratio **4.83 → 4,835**, clean → "NOT INTEGRABLE". It also moves with `n_starts` and the geometry set, and reads **8.71 "healthy"** on an export that destroys a benzene ring | **NR** | M, G |
| auto-ridge: butanol 0.2677 @1e-4 (4.94), ccssco 1.6886 @1e-3 (3.23) | — | exact | **CONF** | A, M |
| auto-ridge: butane 0.0170 @1e-7 (9.39) | — | reproduces in A's own fitter, but **no committed frcmod and no committed JSON exist** for it | **CONF** (A) / **NC** (as published) | A, M |
| the λ ladder is deterministic | implied | deterministic given the term sets, **but row-order dependent**: 2/10 butane and 4/10 acetanilide permutations select **no penalty at all** | **NR** | A |
| the ridge "costs almost no accuracy" | almost none | **2.3–2.9x** on two unseen molecules, and at 3 of 6 budgets it **fails outright**, shipping max\|PK\| = 3.2e7 | **NR** | G |

### 12. The test suite and process claims

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| suite result | 874 passed, 2 skipped, 0 failed | **926 passed / 2 skipped** (working tree), **908 / 20** (clean `git archive`); 928 collected in both. Three different totals are published (874 / 906 / 571); the real number is 926, and "2 skipped" needs a gitignored directory the repo does not ship. **"0 failed" CONF in both trees** | **NR** | F |
| mutation catch rate | not claimed | **14 of 17 (82%)**: 10/13 package, 3/3 benchmark glue, and the reverted instance-keying fix is caught | measured | F |
| the three survivors | — | **`reference.energy_scale` eV↔Hartree swap (27.2x) survives all 928 tests**; `conformers.angle_errors` periodic wrap; `store.PointStore._target_key` periodic wrap | blocks (1), should fix (2) | F |
| the 20 vacuous invariant tests are fixed ("48 passed / 0 skipped") | fixed | **49 passed / 0 skipped** on a clean checkout; all 20 clean-checkout skips accounted for; **no fake assertions anywhere** (0 `if fixture is None: return`, no unfailable tolerances) | **CONF** | F |
| "No test was weakened, skipped or deleted at any point" | — | **holds on the git record**: five removals, each a rename or re-specification with net added lines. The instance-keying guard was re-specified twice, from a 24 kcal/mol pin to a 3x ratio bound — documented honestly in its own docstring | **MISL** | coord, F |
| the guards' own instrument | — | 17 of 31 test files import `benchmarks/`; `gtfit.py`'s functions have **no test of their own** — yet all three glue mutants died, because the floor assertions act as an indirect check. The caveat: a glue bug would be **mis-attributed to the package** | **MISL** | coord, F |
| self-referential pins | — | **93 of 928 tests (10%) cannot fail from any code change**; 63 of those assert published numbers against `reports/data/*.json`. `test_acetanilide_24deg.py` failed under **0 of 17** mutants. **380 of 928 (41%)** sit in modules no mutant could make fail | new | F |
| instance-keying damage with training RMSE unchanged | butanol 0.376 → 24.20; ccssco 2.373 → 134.83 | the guard still fires when the fix is reverted (4 targeted tests). The magnitudes are reference-dependent, as the project now documents | **CONF** | B, F |
| the ten pre-audit invariants that "held unchanged" | held | **confirmed, several more strongly than claimed** (reversal end to end at exactly 0.0; 40 seeded relabellings identical 40/40; six index readers agree atom-for-atom; prmtop bit-identical at IDIVF 1 and 3; a real proper/improper collision; 15 seam probes clean) | **CONF** | B |
| — | — | **three new silent defects**: `to_frcmod(idivf=k)` rescales exported amplitudes 3x; the 0-/1-based guard works only by accident of butane's connectivity (on butanol the 1-based spelling is accepted with a byte-identical zero set); a fitted wildcard set reaches **0 of 27** torsions with `warnings` empty | new | B |
| — | — | **five copies of eV→kcal/mol, one different** (`mirror_repair.py:92`, 2.55e-7 relative, on absolute energies of −276,190 → 0.0705 per repaired node); no test pins `reference.EV_TO_KCAL` | new | F |

---

# Findings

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

## Finding G — the whole pipeline on two molecules the project has never seen

**This check produced the single most consequential finding of the audit, and
also the project's clearest pass.**

The molecules: **2-methoxyphenol (guaiacol)** `COc1ccccc1O` (17 atoms, d=2,
`ca` in both driven quartets, two heteroatoms on one ring) and
**2-fluoroethanol** `OCCF` (9 atoms, d=2, the **first fluorine in the project**).
Both verified absent from `benchmarks/`, `reports/`, `tests/`, `docs/`,
`DESIGN.md`, `notebooks/` and `reference/` by grep, with the repo's complete
SMILES inventory enumerated as evidence. G declined the brief's cheap 30-deg
budget and ran both on the **shipped 15-deg default** — 576 nodes, 2,304 ANI-2x
optimizations each, **zero failures in 1,152 nodes** — which removes aliasing as
an explanation for everything it found.

**The §7a repair is general, and that is a real pass.** Fixes needed inside
`parametrizani2/` to run the documented pipeline on two unseen molecules:
**zero**. `--dry-run`, fit, `--resume` (recomputed nothing), all three documented
`refit` spellings, all three export formats and both figures ran unmodified;
`--workers 3` never failed in 4,752 reference optimizations; the alias warning
fires at 30 and 60 deg naming both the lost periodicity and the 24-deg floor;
the sampler's four documented guarantees all hold. **Fluoroethanol is a clean
success**: GAFF2 0.9315 → **0.3029** (3.1x), export faithful to **1.09e-04**,
mirror RMS 5.5e-05, and the shipped stopping rule **converged at N = 188**.

**But guaiacol breaks the export, and the mechanism is structural.** `shared`
mode fits — and `update_frcmod` writes a DIHE record for — **every quartet in the
torsion inventory**, while `mm.py` zeroes only quartets whose **central bond
type** is driven. A frcmod record *replaces* the `gaff2.dat` value, so every
quartet in the first set but not the second has its default GAFF2 torsion
silently removed from the exported force field while `E_MM` still contained it —
**DESIGN 6.1's stated failure mode, verbatim**. Counted structurally, with no
chemistry, on seven molecules:

| molecule | inventory quartets | `zero_targets` | **exported but never zeroed** |
|---|---|---|---|
| butane / glycol / fluoroethanol | 3 / 5 / 6 | 3 / 5 / 6 | **0** |
| 1-butanol | 9 | 7 | 2 |
| ccssco | 9 | 5 | 4 |
| **acetanilide** (the project's own) | 13 | 6 | **7**, incl. `ca-ca-ca-ca` |
| **guaiacol** | 11 | 2 | **9**, incl. `ca-ca-ca-ca` |

On guaiacol all nine have instance angles **frozen** across the 576 sampled
points (circular sd 0.50–3.95 deg) — unidentifiable columns, exported anyway
with PK up to 21 kcal/mol. The consequences, at an alias-free step with the
shipped auto-ridge engaged and **every shipped diagnostic reporting healthy**:

* the exported topology differs from its own fit by **0.1801 kcal/mol** — 3.6x
  *outside* the 0.05 target and 3,000x the published 6e-05;
* the exported force field **puckers the benzene ring to 56.97 deg out of plane,
  releasing 11.2 kcal/mol**, under plain minimisation, where default GAFF2 stays
  at 0.009 deg. `ca-ca-ca-ca` is exported as n=1 PK 21.37 phase **270 deg** plus
  n=2 PK 8.77 phase **90 deg**, against GAFF2's n=2 PK 3.625 phase 180 — a phase
  that makes the planar ring a point of **maximum** torque;
* 32.5 kcal/mol of `PK*|sin PHASE|` across 29 terms (0.032 for fluoroethanol,
  exactly 0.000 for either molecule in `nominal`);
* **the cancellation ratio after the ridge is 8.71 — inside the "healthy" band**,
  so §0's "physically meaningful diagnostic" passes on a force field that
  destroys the molecule.

**Acetanilide carries the same 7-quartet mismatch including `ca-ca-ca-ca`**, so
the project's own unseen molecule already has this defect — and G argues it is a
better explanation of acetanilide's "runs ~16% too hot" than the 30-deg aliasing
the project settled on, since the 24-deg rebuild removed the aliasing and the
molecule still ran hot. (Auditor M then showed the "too hot" verdict is itself an
equilibration artefact, so this specific inference is now moot; the export defect
is not.)

**§0's automatic ridge does not hold up out of sample** (*blocks publication*).
Where it engages it costs **2.3–2.9x** the accuracy, not "almost no accuracy"
(guaiacol 0.5087 → 1.2502; fluoroethanol 0.1296 → 0.3699). Where it does not, it
leaves the §0 pathology in place: at 3 of 6 guaiacol budgets it reports
`ridge_auto could not make this fit integrable: the cancellation ratio is
4035338` — **at INFO level** — and ships `max|PK| = 31,878,690 kcal/mol`. The
user chooses between an unusable force field and one 2.5x less accurate, and
`run.json` does not record which happened. A side effect: the shipped convergence
curve is **non-monotone**, ~2.4x worse at N=576 than at N=400, purely because the
ridge engages at the larger budget. On guaiacol `shared` also **loses to
`nominal` by 0.60** (1.2587 vs 0.6628) — while `nominal`'s own export is off by
2.3502 and scores *worse than doing nothing*, with `"warnings": []`. So on this
molecule **neither design mode exports a usable force field**, and nothing says
so.

Net accuracy delivered: **23%** over GAFF2 on the drug-like fragment (shipping a
broken ring) against **67%** on the small one.

Further findings: the default `surfaces.png` reports a residual **RMS 10.556 for
a fit whose RMSE is 1.335** (7.9x), because `cli.py` builds the plotted `e_fit`
from the driven specs only — G reproduced 10.5564 exactly and showed the correct
evaluation gives 1.3353; `rmse_train` and `rmse_cv` describe **different models**
(CV better than training by 2.2x, because `fitting.cv_rmse` never passes `ridge`
to `solve_lls`, so model selection optimises an estimator that is not shipped);
**row order moves the guaiacol answer by 0.404 kcal/mol — 26x the disclosed
butanol figure** — and changes the selected ridge on fluoroethanol; the **ring
refusal is still dead code in all three places `docs/limitations.md` claims
enforce it**; `plot --store` draws nothing and `--which parameters` is a silent
no-op; the **held-out stopping rule the reports call SOLVED is unreachable from
the CLI** (`ActiveLoopSettings.heldout=None`, zero `heldout` hits in `cli.py`);
there is still no way to build a grid or obtain a GAFF2 baseline for a new
molecule, which is **blocking for the headline claim on anyone else's molecule**;
and `docs/` contains **zero** occurrences of `ridge`, `cancellation`,
`integrable`, `gradient`, `dynamics` or `MD`.

Confirmed in the project's favour: `n_starts = 4` **is** enough on this drug-like
fragment (mirror RMS 0.000243, **700x inside** the 0.178 limit), refuting
"`n_starts = 4` is not enough on a drug-like fragment" as a general statement;
`cv_tol = 1e-4` is vindicated (9/12 cells vs 0.01, 12/12 vs 0.05); `4*d*nmax`
reliably beats GAFF2 on both molecules; and `branch_gap` is a faithful flag even
though nothing consumes it.

## Finding H — does the documentation work?

**32 documented commands and code blocks were run; 9 failed or did not match the
doc, and 8 of those 9 also require the reader to guess something.** Eleven more
could not be run here (no disk for a fresh conda solve; mkdocs absent by
instruction) — H states both limits rather than estimating around them.

Four blocking defects, in the order a new user meets them:

1. **The installed console script cannot run any `--ground-truth` command, from
   any directory** — including the repository root, where the error message tells
   you to go. A console script puts `bin/` on `sys.path[0]`, so cwd is never
   importable and `benchmarks/` (a repo directory, not an installed package) is
   unreachable. That kills all of quickstart §5–§6, the project's
   "try it without computing anything" on-ramp. `python -m parametrizani2` and
   `PYTHONPATH=.` both work and neither is documented *for this purpose*.
2. **Every number in quickstart §5's output block is wrong**: 37 → **47**
   params, cond 3.34e4 → **4.496e4**, train 0.3254 → **0.2660**, CV 0.3483 →
   **0.2485**, constant −146583.3330 → **−146583.7268**, baseline 0.7538 →
   **0.7615**. Only `points 576` survives. The command also emits **three
   warnings the doc never shows**, one of which announces a 24.20 kcal/mol
   failure mode — so a reader cannot tell a correct run from a broken one.
3. **`ground-truth --list` prints `0.0693 / 0.7615 / 2.6769`; the doc prints
   `0.0705 / 0.7538 / 3.1982`.** Here the code and the reports are current and
   agree; only the docs are stale.
4. **The headline `fit` command does not converge**: 300 points, 19 minutes,
   `hard cap on points reached`, `converged: False`, exit 0 — on every documented
   default, with no page warning of it. And **`--max-points`, the cap that
   stopped it, is named in no document**, so the reader has no documented lever.

Also *should fix*: the `--dry-run` banner prints `2*d*nmax = 20 (hard minimum)`
which the project's own §2 contradicts (the full basis is selectable only at
N ≥ 89 in the shipped `shared` mode) **and which the engine itself ignores in the
same run** (`n_min (first fit): 42`); `--dry-run` catches **neither** of the two
configuration errors it advertises (a bogus `--reference` and the ring refusal
both pass, then fail only after antechamber and tleap, refuting "a configuration
error costs a second rather than an hour"); `methods.md` asserts its defaults
"**cannot drift from the code**" and gives `cond_warn` as `1e8` against the real
`1000.0`; **`ridge_auto` — which altered every `shared` fit H ran — appears
nowhere in `docs/`** and has no CLI flag, so the message's own advice ("set
`ridge_auto=False`") is unreachable; the figure table's name `parameters` is not
the `--which` token (`params`) and `--which` is unvalidated; reference-backend
names disagree three ways between `methods.md`, `--help` and the runtime; and
`plot --convergence study.json` cannot be run at all because **no documented
command produces `study.json`**.

**H also refuted three of the project's self-criticisms, in the project's
favour**: the console script **does** exist (`SUMMARY` §7a's "no entry point" is
stale), **all four documented `refit` spellings work** ("three documented CLI
spellings had no counterpart" is stale), and the **ring refusal is alive** at the
API level, so §7a's "dead code" is wrong as a blanket statement — though G then
showed it is indeed dead *from the CLI*, because `in_ring` is never derived
there, so `docs/limitations.md`'s "the CLI, the Python API and the notebook all
enforce it" remains false. H also disclosed, unprompted, that two of its own
early "failures" were a zsh quoting artefact in its own harness, re-ran all six
individually, and reported the corrected results — the kind of self-correction
the rest of this audit should be judged against.

Clean results worth recording: **24/24 documented API names and every documented
keyword resolve**; `mkdocs.yml`'s nav and all nine mkdocstrings references are
valid; `run.json`'s keys are exactly as promised; `--resume` genuinely repeats no
chemistry; ~30 of `methods.md`'s defaults are correct; and `--help` is in better
shape than the prose (current on `sobol`, current on `cv_tol`).

## Finding M — the §0 headline: ridge, MD stability, aliasing, populations

M calibrated its instrument before using it: its OpenMM BAOAB harness reproduces
the project's **recorded node forces to every printed digit** on all nine legs,
and at the project's own 0.5 ps equilibration its 12-replica means reproduce the
published 48-replica means. That calibration is what makes the following finding
a measurement rather than a disagreement.

**M1. The aliasing audit reproduces exactly, and the rule is right.** butane /
butanol / ccssco **exactly 0.0000**; glycol **0.0012** (torque 0.0070);
acetanilide 30 deg **2.4543, torque 14.7257** — the only real case. The general
rule (`n*h ≡ 0 mod 180`) was verified against *measured* design-matrix ranks at
15/20/24/30/36/40/45/60 deg in d=1 and d=2, and DESIGN 3.9's identifiable-
dimension column is correct at every step it lists. The `n=6` collapse
16.5308 → 1.0376 reproduces. **One sub-claim fails**: item9c §3's "the 10–16
kcal/mol `n=6` terms were an artefact of the alias" — the same alias-free 24 deg
step at **8 starts puts 13.65 kcal/mol back into `n=6`** (max 4.58), so the
amplitude is not an alias artefact. And "zero at every node, so neither fitted
nor scored" is misleading: because the design matrix uses *achieved* angles, that
content carries RMS **0.0745** and range **0.338** kcal/mol on the real grid,
9.5% of the floor it is compared to.

**M2. `cancellation_ratio` is not a well-defined property of the force field —
and this is the most important negative result in M's scope** (*should fix*).
Splitting each exported line into two lines that sum to it exactly leaves the
potential **bit-identical (≤7e-11 kcal/mol)** while driving the shipped butanol
ridge export from **clean (4.83) → warn (14.49) → SEVERE / "NOT INTEGRABLE"
(487.8) → 4,835**. It also moves with `n_starts` (9.42 at 4 starts vs 4.06 at 8,
crossing the threshold) and with the geometry set. Empirically it has **one false
negative — acetanilide ridged at 9.63, no warning, the project's own declared
failure — and three false positives** on faithful exports. So §0's "the
physically meaningful diagnostic is not the condition number at all but the
cancellation ratio" does not survive: it separates "non-integrable" from "fine",
not "faithful" from "unfaithful". Auditor G independently found the same
diagnostic reading 8.71, "healthy", on a force field that destroys a benzene
ring, and auditor A found force magnitude is not predicted by it either
(ccssco raw: 204 kcal/mol/Å at a ratio of 18.2).

**M3. Every "runs N% too hot" MD verdict is an artefact of the 0.5 ps
equilibration** (*blocks publication*). Sweeping only the equilibration length,
paired on the replica seed:

| leg (minus GAFF2, K) | 0.5 ps (the project's) | 2 ps | 5 ps | 10 ps |
|---|---|---|---|---|
| acetanilide 30 deg ridged | **+38.1 (t = +7.02)** | +15.5 | **+4.9 (t = +0.94)** | +2.7 |
| acetanilide 30 deg raw | +43.5 (+6.40) | +11.1 | −0.3 | +5.9 |
| acetanilide 24 deg / 8 starts ridged | +5.3 (+0.77) | +2.1 | +2.2 | +2.0 |
| ccssco raw | **402.6 K (1.34x target)** | 319.0 | **291.6 K (0.97x)** | 297.0 |

The cause is measured: the stored node geometry is **not a stationary point of
the exported potential** — which is the project's own §7 item 9 — so the run
releases that strain. At a 1 K target the successive 5 ps windows for acetanilide
30 deg ridged are **91.3, 1.6, 0.94, 1.11, 1.13, 1.03 K**, and **0.87 K from the
start if the geometry is minimised first**. GAFF2 is also unequilibrated at
0.5 ps but by only ~13 K against the fitted legs' 25–44 K, so **the protocol is
biased against the fitted exports**. Casualties: "acetanilide FAILS and the ridge
does not fix it"; "ccssco runs 42% too hot"; the −12.2 K / 8-of-48 → 1-of-48
improvement; and therefore **"RESOLVED by adding starts" and "it takes an
alias-free step *and* enough starts" as MD results**. The model-level half of the
alias story (M1) stands on its own. M also notes "at 1 K it runs at mean 5.9 K,
so its gradients are slightly rougher" is a start-geometry transient, not
roughness.

**M4. The catastrophic failure is real, and independently confirmed.** 12 of 12
replicas of the unregularised `shared` export blow past a 6000 K cap for
butanol, butane **and** glycol, at 1, 100 and 300 K, at both equilibration
lengths. 3.9299988e12 K at a 1 K target and a bond strained by 18.76% both
reproduce. So §0's central alarm is sound; it is the *repair's* MD vindication
that does not hold.

**M5. The population comparison reproduces — for a force field §0 forbids**
(*should fix*). GAFF2's **0.1718 bits / 0.4348 TV** reproduce **exactly** with
M's own binning, entropy and Boltzmann weights, and the ANI-2x reference surface
re-evaluates to **2.5e-7 kcal/mol RMS**. But §1a's 0.0226 bits belongs to the
**non-integrable** reference fit; the **shipped** ridge export gives **0.0345
bits / 0.1637 TV**, i.e. **5.0x** better than GAFF2, not 7.6x. §1a also states
**no temperature** (JSD(GAFF2) is 0.301 at 200 K and 0.075 at 500 K, so the
claim is temperature-dependent and the number is unanchored) and drops the source
fragment's own Jacobian/vibrational caveat.

**M6. Provenance.** DESIGN §3.8a's cancellation table has **six wrong cells**
(including the 7.10 that should be 6.83 — the coordinator's 11.3b, now confirmed
twice from committed JSON and from the frcmod). **The butane auto-ridge row
(0.0170 / λ 1e-7 / 9.39) has no committed frcmod and no committed JSON anywhere**
— one third of the table that resolves the project's central tension is
unverifiable. §0's ridge table mixes configurations (`nominal` butanol 0.2997 is
the index-zeroing floor while the committed `nominal` export scores 0.3567 on the
same nodes, so "dominates `nominal`" rests on a 0.032 margin between
differently-configured fits — auditor A reached the same conclusion from the
other side). item9c's summary box claims "0/48 out of band" for both 24/8 legs;
the `fitted` leg is **1/48**.

**And a correction in the project's favour**: every 48-replica statistic
recomputes **to the last digit** from the committed per-replica data, the mirror-
repair claims all reproduce exactly (including that the repair really was *not*
applied), and the settings blocks are identical across legs in every committed MD
JSON — so there is no confound there. M's verdict on the disclaimer is worth
quoting: **the fragments are better evidenced than their own "no hand-back
review" caveat suggests.** What they are not is correctly *interpreted*.

## Finding S — the stopping rule, the sampling default, `cv_tol`, the fold keying

S validated its instrument before using it, reproducing **all five published
floors and all five GAFF2 baselines exactly** with its own loader and its own
`FitData` construction — the third independent instrument to do so. So where it
disagrees, it is not measuring a different object.

**Everything in the stopping-rule table reproduces.** With an independently
written loop: d=3 specified rule **0/8**; d=3 held-out `nominal` **8/8**, 216
[213–225], gap **+0.1197**; `shared` **8/8**, 223 [210–230], **+0.2743**; d=2
specified **14/20**, 234 [191–326], **+0.0086**; d=2 held-out **20/20**, 197
[196–198], **+0.0144**; d=1 **0/20**. The `cv_tol` insensitivity is better than
claimed (0.0%, not <3%). This is the most completely reproduced table in the
project.

Then three blocking findings, all of which attack the *reference quantity* rather
than the measurements:

**S-P1. "The floor" is a lottery ticket, and it is not a floor.** `_fold_indices`
assigns CV folds by row position, so a refit of the *identical set* of points in
a different row order selects a different model. The reports disclose the spread;
they do not say **what the quoted number is**. S answers it: **the natural row
order** — the grid's own lexicographic order. Over 50 permutations that puts the
published value at the **4th percentile** for acetanilide (quoted 0.7806, in a
distribution running to **1.1523**), the 20–24th for butanol and butane, and the
**56th and 84th** for ccssco and glycol — so §4's blanket "they are the optimistic
end of a distribution" is **false for two of the five numbers it covers**. S's
50-permutation means agree with the reports' 10-permutation means to within their
own sd, which is independent confirmation of the disclosure itself. The mechanism
is new: `corr(n_params, RMSE) ≈ −0.9` across permutations — **the published floors
are the row orders that let the greedy search buy the most terms** before
`cv_tol` cut it off. And the same defect runs through a *shipped knob*:
`FitSettings.random_state`, documented as a reproducibility seed, moves the
butane floor across **213% of its own value** (0.0046–0.0243) and acetanilide's
across 51%.

Worse, the quantity is **not a floor at all**. With model selection switched off
— the unconstrained least-squares minimum of the *same* basis on the *same*
nodes, which has no row-order dependence — the basis reaches **0.0042 / 0.2085 /
1.4986 / 0.6591 / 0.5991**. The published value sits **+0.1215 above the
achievable minimum on acetanilide** and +0.0553 on glycol, while
`benchmarks/validation/gtfit.py` documents it as "the best energy fit the basis
can achieve on every node". Every "gap to its floor" in the project is therefore
a gap to an arbitrarily selected model, not to a bound.

**S-P2. The d=3 "ceiling, not a schedule" is false — and this is where two
auditors reached different explanations, so it is worth being precise.** The
project calls it "new and unexplained" and "arguably the most important open
question". Auditor C proposed that a 0.38 kcal/mol irreducible antisymmetric
residual in the reference *explains* it. S measured the thing directly instead,
by running the learning curve past the point the original probe stopped at: the
gap falls **monotonically** +0.134 (N=480) → +0.079 (720) → +0.048 (1000) →
+0.019 (2000) → **+0.002 (all 5,832 nodes)**, crossing 0.1 at **N ≈ 550–600**.
**The probe behind the claim stopped at 8% of the grid.** So it is a schedule,
not a ceiling: the `shared` basis (51 columns, cond 6.5e4) simply learns more
slowly than `nominal`. C's noise result still stands and still matters — at
0.38 kcal/mol the gap was never *resolvable* either way — but the specific
"unexplained ceiling" is a measurement artefact of too short a sweep, and S's
direct measurement settles it. S also notes the claim is not even literally true
as stated: 1 of 10 grid-random and 2 of 10 sobol seeds get within 0.1 by N ≈ 400.

**S-P3. No published "gap to floor" describes the configuration that ships.**
This is a code fact, not an inference: `gtfit.FLOOR_SETTINGS_OVERRIDES` sets
`ridge_auto = False` for every published floor, while the stopping arms construct
`ProductionFitter(FitSettings(...))`, which keeps the shipped `ridge_auto =
True`. The ridge costs **+0.0519 at d=2 and +0.1879 at d=3**, so **the shipped
configuration cannot come within 0.1 of the published d=3 floor at any N,
including all 5,832 nodes**. Measured like-for-like against a floor at the same
regularisation, the held-out stop lands **+0.0236** (d=2) and **+0.0503** (d=3) —
i.e. 69% and 79% of the published gap is ridge cost, not stopping error. A
consequence worth flagging separately (*should fix*): because `ridge_auto` landed
on 2026-11-25 and the held-out data was committed on 2026-11-24, **the published
stopping numbers cannot be reproduced by re-running the committed script with the
shipped code**. S's ridge-off runs reproduce them exactly, so the historical
numbers are not themselves contaminated — they simply no longer describe what
ships.

**On adaptivity, the project's own caveat is confirmed and the arithmetic
corrected.** S derived `N_min` from the shipped settings rather than from the
formula: the reserve completes at N = 180, and on a perfectly flat held-out curve
the monitor fires at **188 / 196 / 205** for d = 1/2/3. The published 204 at d=3
is **off by one** — 204 is not a visited N — and disagrees with the project's own
`heldout_ccssco.json`, which records `first_eligible_n = 205`. Against that, d=2
stops at median 197 = `N_min` + 1 with **10 of 20** runs at exactly `N_min`,
while d=3 stops at +11 with 1 of 8 — so "adaptivity is demonstrated only at d=3"
is right, and the honest denominator for the d=2 degeneracy is **10 of 20**, not
the "6 of 8" the report prints (which belongs to a different 8-seed experiment).

**On leakage, the test reproduces and cannot fail.** Poisoning every reserved
node's energies *upstream of the draw* leaves the fitted parameters
**bit-identical** (max change 0.0) in `shared` as well as `nominal`, on real
molecules — a strengthening of the project's own synthetic, `nominal`-only test.
But `fit` is handed only the training rows, so the assertion is structurally
guaranteed, and `assert_no_leak` checks only id-disjointness and a row count.
S found the channel it cannot see: **`ActiveLoop._hint_for` picks the nearest
already-computed point's geometry as a warm-start hint with no regard for the
reserve** — 39 of 209 butanol training points (18.7%) and 35 of 209 on ccssco
(16.7%) have a *reserved* point as that neighbour. `use_warm_start_hint` defaults
False so nothing ships leaking, but it is a documented CLI flag and nothing warns
when it is combined with a held-out reserve. S also points out a meta-level
circularity the reports do not discount: the rule's own `window`,
`min_heldout`/`max_heldout` and `tol_kcal` were **selected by scoring gap-to-floor
on the same three molecules the rule is then reported on**, so the published gaps
are in-sample with respect to that choice.

**On `cv_tol`, the decision survives and its largest supporting number does
not.** All three tolerance columns reproduce to four decimals at the stored row
order. But the headline **acetanilide cost of `cv_tol = 0.01`, +0.356, collapses
to +0.0764 over 25 row permutations** with almost completely overlapping
distributions: the published figure is a **minimum draw minus an upper-tail
draw**. Butane's +0.058 becomes +0.0072. A second symptom is visible in the
project's own table and was not noticed: for acetanilide, `cv_tol = 0.05` (0.9471)
reads *better* than `0.01` (1.1367), which is incoherent as an effect of
loosening a tolerance — and the inversion disappears under the permutation
average. This matters because **acetanilide is one of the two unseen molecules
the `cv_tol` decision was explicitly made on**. The decision still stands on
glycol (+0.061), butanol (+0.067) and ccssco (+0.040), and "0.05 costs 0.10–0.22
in shared mode" is robust to the lottery. Auditor G, on two different unseen
molecules, independently vindicated `cv_tol = 1e-4` (9/12 cells against 0.01,
12/12 against 0.05) — so the recommendation is in better shape than its headline
evidence.

**On `n_folds`, the claim is wrong as written.** §2 says "four cells tested"
where the fragment has **six**; "LOO is never better" is contradicted by the
project's *own* table (butane `shared`: LOO 0.0819 < k=5 0.0852) and by 5 of S's
6 cells; and on the full grid k=5 is best in only 2 of 5 molecules. S is careful
here in a way worth recording: its absolute values sit systematically above the
project's, so it explicitly does **not** claim their numbers are wrong — only the
claim built on them. And the whole comparison is confounded with S-P1, since
changing `k` changes the fold partition exactly as changing the row order does:
on butane the entire k-sweep lies *inside* the k=5 row-order range.

**On `sobol`, the project understates its own result.** 8 of 8 of S's cells and
53 of 60 per-N means favour sobol (at the level of individual draws it is
423/600 = 70.5%, the weaker statement a reader should have). "Sobol moves the
mean, not the variance" is **wrong in sobol's favour**: the sd ratio has median
**0.729** and sobol is the tighter arm in 46 of 60. Two corrections: the counts
**391 / 348** in both SUMMARY and the shipping `sampling.py` docstring should be
**402 / 359** on the committed data; and the entire stopping study was run under
**hard-coded `grid-random`** (`heldout_stopping.py:201`, no CLI override) while
`sobol` ships — which S re-ran and found harmless at d=2, but which §7 item 3
does not disclose, and which matters because `HeldOutSplit.note_for_mode` itself
warns that a systematic reserve is not a fair sample under `sobol`.

S flagged two of its own runs as **invalid and to be ignored** (a `--cv-tol`
argument that reached the floors but not the arm fits), named the one-line fix,
and declined to apply it because the coordinator had asked for no new
measurements. Four items are marked **NOT MEASURED — ran out of budget** rather
than estimated: the 46% certification-point movement, the "26 of 28 cells"
held-out `cv_tol` claim (raw numbers computed but unanalysed), "6 points saved at
d=2", and the glycol learning curve.

---

## What I would not yet tell a referee

Ordered by how badly it would go if a referee found it first. Everything here is
measured; where an auditor could only bound or hypothesise, it says so.

**1. That the reported floors are floors.** Four independent lines land on the
same place, and the last of them is decisive on its own: **the quantity is not a
floor**. With model selection switched off, the same basis on the same nodes
reaches **0.6591 on acetanilide against the published 0.7806** and 0.5991 on
glycol against 0.6545, while the code documents it as "the best energy fit the
basis can achieve on every node". What is published is one draw of a lottery --
specifically **the natural row order**, which sits at the 4th percentile for
acetanilide and the 56th and 84th for ccssco and glycol, so even the disclosed
caveat ("the optimistic end of a distribution") is wrong for two of five. The
mechanism is that the row order decides how many terms the greedy search buys
(`corr(n_params, RMSE) ~ -0.9`). On top of that: The "fully consistent `shared`" configuration pairs an `E_MM`
computed at a **re-minimised geometry the grids do not ship** with a design
matrix built on the geometry they do (A-P1): target error sd 0.049 / 0.126 /
0.0008, which for butane is **5.4x the 0.0092 floor it measures**. The
ground-truth noise on the *fitted* surface `delta = E_ref - E_MM` is **0.38 for
ccssco, not the published 0.1248**, and **>= 0.73 for acetanilide against a
0.7806 floor** — 94% (C-2.2, C-2.3), proved for acetanilide **by construction**:
one committed node is **5.4934 kcal/mol too high**, and both the mirror guard and
the hysteresis check are structurally blind to it. And §4's own sentence — "the
reference carried more target-dependent error than the quantity it was measuring,
so those floors bounded nothing" — applies again, to the grids that replaced the
ones it was written about. The project would have to either rebuild `E_MM`
mirror-consistently, or restate every floor with an error bar of its own
measurement.

**2. That the export is faithful to 6e-05 kcal/mol.** It is 1.3e-03 for the
reference configuration (A-P2, all of it 4-decimal `PK`/`PHASE` text), and on a
molecule with aromatic torsions off the driven bonds it is **0.1801 — outside the
0.05 target** (G). The mechanism is structural, not numerical: `shared` writes a
frcmod record for **every** inventory quartet while `mm.py` zeroes only
driven-central-bond quartets, and a frcmod record *replaces* the `gaff2.dat`
value. Counted with no chemistry at all: **9 such quartets for guaiacol, 7 for
the project's own acetanilide** (including `ca-ca-ca-ca`), 4 for ccssco, 2 for
butanol, 0 for butane/glycol/fluoroethanol. This is DESIGN 6.1's stated failure
mode occurring while DESIGN 6.1's runtime check passes.

**3. That the exported force field is usable.** The guaiacol export **puckers
benzene to 57 degrees and releases 11.2 kcal/mol under plain minimisation**,
where GAFF2 stays at 0.009 — because `ca-ca-ca-ca` is exported at phases of 90
and 270 degrees, which makes the planar ring a point of maximum torque. Every
shipped diagnostic reports healthy on it (cancellation 8.71, full rank).

**4. That the cancellation ratio is "the physically meaningful diagnostic".**
Splitting each exported line into two lines that sum to it leaves the potential
**bit-identical to 7e-11** while driving the ratio from 4.83 to **4,835**, clean
to "NOT INTEGRABLE" (M-F2). It also moves with `n_starts` and with the geometry
set, has a **false negative on the project's own declared failure** (acetanilide
ridged, 9.63, no warning) and three false positives, and does not predict force
magnitude (ccssco raw: 204 kcal/mol/Å at a ratio of 18.2). It separates
non-integrable from fine, not faithful from unfaithful.

**5. That the ridge resolved §0.** It reproduces exactly on the three
calibration molecules (A), and then: its **λ is selected by row order** — 2 of 10
permutations give butane no penalty at all, 4 of 10 acetanilide (A-P3), so the
published butane "tie with `nominal`" holds only at `random_state = 0`; it costs
**2.3–2.9x the accuracy** on two unseen molecules and **fails outright at 3 of 6
budgets** on one, shipping `max|PK| = 3.2e7` (G); and its MD vindication is an
equilibration artefact (below). The accuracy ranking it is sold on is also
unresolved: butane's 0.0001 and ccssco's 0.0660 are both inside the
ground-truth noise (C), and the `nominal` column of that table is
index-level zeroing while the `shared` column is type-level (A-P5, M-F4c), so
"dominates `nominal`" rests on a 0.032 margin between differently configured
fits.

**6. Any "runs N% too hot" MD verdict.** Every one is an artefact of the 0.5 ps
equilibration (M-F1). Paired on the replica seed, acetanilide 30 deg ridged goes
from **+38.1 K (t = +7.02)** at 0.5 ps to **+4.9 K (t = +0.94)** at 5 ps; ccssco
raw from **402.6 K** to **291.6 K, i.e. 0.97 of target**. The cause is measured:
the stored node geometry is not a stationary point of the exported potential —
the project's own §7 item 9 — and GAFF2 is unequilibrated by only ~13 K against
the fitted legs' 25–44 K, so **the protocol is biased against the fitted
exports**. This takes with it "acetanilide FAILS and the ridge does not fix it",
"ccssco runs 42% too hot", the −12.2 K / 8-of-48 → 1-of-48 improvement, and
therefore **"RESOLVED by adding starts"** and **"it takes an alias-free step *and*
enough starts"** as MD results. What survives, independently confirmed: the
unregularised export really does destroy the molecule (12/12 replicas, three
molecules, three temperatures), and the model-level aliasing story.

**7. "Points to beat GAFF2" and "points to match the full-grid fit", as
headlines.** The crossing is real and the fits are not saturated (D), but 14.5 is
the best of four cells and the shipped `shared` mode needs 16–18; the quoted min
of 10 is cell-selected where another published cell has 7; the §2 caveat
misdescribes its own number; "d=3 not yet re-measured" is false; **258 is a
survivor median** (11 of 20 runs never reached it, and 7 of 8 of the audit's own
seeds never do in 360 points); the saving range should be **7.9–40x**, not 17–40x;
and the ratio is an **oracle** quantity — the achievable budget gives 2.9x and
26x, not 39.7x and 277x. Worst of all, **the withdrawn "exactly linear in d"
claim is still published as confirmed** in `reports/validation.md` §3 and asserted
as fact in `docs/sampling.md` and `docs/limitations.md`, with no superseded-grid
banner on any `docs/` page.

**8. That the joint fit beats separate 1-D scans.** On the rebuilt grids with the
shipped fitter, at equal points, joint wins butanol by **more** than published
(+0.123 / +0.308, 100%) and **loses ccssco** (−0.222 / −0.302, 12% win rate) — and
at equal **reference optimizations**, the axis the method exists to save, it
**loses all four cells** (E-F2). Both `shared` numbers in §3 predate the shipped
ridge, and the ridge **rescues the separate side** (butanol fixed slice 2.365 →
0.644), which is what one should expect, since the degenerate 1-D fits are
exactly what it exists to fix. The separate side is quoted with no error bar and
owns the larger one; "best of four protocols" is test-set selection; and the
whole comparison is scored only on the joint method's native surface — on a
cross-surface held-out test it is a coin flip (44–56%).

**9. That the test suite guards the science.** 82% of deliberate bugs are caught
and the instance-keying guard genuinely still fires (F) — but a **27.2x
eV↔Hartree swap in `reference.energy_scale` survives all 928 tests**, which is
the same bug class the project reports as live in v1's AIMNet2 path; and **63
tests are self-referential pins** that read `reports/data/*.json` and assert the
published numbers against themselves, so `test_acetanilide_24deg.py` failed under
**0 of 17** mutants. Three published suite totals (874 / 906 / 571) are all
wrong; it is 926, and the "2 skipped" figure is only reachable in a tree
containing a gitignored directory the repository does not ship.

**10. That a referee can reproduce any of it on their own molecule.** There is
**no documented way to build a reference grid for a new molecule** and **no GAFF2
baseline anywhere in a user's run output** (G) — so the headline claim "beats
default GAFF2" is not checkable by a reader on anything but the three shipped
grids. And on those, the installed console script **cannot run a single
`--ground-truth` command from any directory** (H).

**11. Provenance.** Four cited evidence files do not exist in the repository:
`hysteresis_ccssco_8starts.json`, `ground_truth_old_vs_new.json` and
`ground_truth_emm_check.json` were never committed on any branch, while
`ground_truth_surface_checks.json` is present but is from the **superseded**
single-start grids with `mirror_symmetry: null`. Between them they are the raw
evidence for the single-template bias (0.005 / 0.472 / 2.144 — §0 of
`CHANGES_PRE_AUDIT.md`, "the one finding that explains most of the others"),
butanol's 0.0075 and ccssco's 0.1248 / 4.055. All of them **do** reproduce by
independent re-derivation, which the audit did — but a referee cannot check the
originals. Separately, **the butane auto-ridge row (0.0170 / λ 1e-7 / 9.39) has
no committed frcmod and no committed JSON at all**, so one third of the table
that resolves the project's central tension is unverifiable, and
`reports/data/linearity_ccssco.json` predates the report that cites it, leaving
item3's d=3 fold-sensitivity RMSEs unbacked.

**12. The internal contradictions a referee will find by reading alone.**
`CHANGES_PRE_AUDIT.md` §4 — the document SUMMARY points at as "the full old → new
accounting" — declares items 7, 8 and 9 **NOT DONE** and states the defaults
"are unchanged … `grid-random` … still ship", where the code ships `sobol`.
`DESIGN.md:376` prints a row whose own numbers do not multiply out (7.10 with a
ratio of 1043; it is 6.83), and five more cells in that table are wrong.
`SUMMARY.md` §7's limitation list is numbered 1,2,3,4,7,8,5,6,9,… §2's GAFF2 bars
are rebuilt-grid values while all of §3 is superseded, and §3's surviving verdict
"ccssco relaxed separate beats GAFF2" has a margin of 0.54 on the old bar and
0.018 on the current one — 7x below the project's own d=3 noise floor. `ENV.md`
still repeats, as a verified baseline, the "20 skips are backend-dependent tests
skipping cleanly" sentence that `CHANGES_PRE_AUDIT.md` §1 records as false.

**13. That any published "gap to its floor" describes the shipped
configuration.** The floors are computed with `ridge_auto = False` and the
shipped fitter has it `True`, which costs +0.0519 at d=2 and +0.1879 at d=3 --
so at d=3 the shipped configuration cannot reach the published floor at *any*
budget, including the whole grid. Like-for-like the held-out stop gaps are
+0.0236 and +0.0503, not +0.0714 and +0.2743. And because `ridge_auto` postdates
the committed stopping data by one day, **re-running the committed script with
the shipped code does not reproduce the published table**.

**14. That the d=3 ceiling is a mystery.** It is not a ceiling. The gap falls
monotonically to **+0.002 at the full grid** and crosses 0.1 at N ~ 550-600; the
probe behind "a ceiling, not a schedule … arguably the most important open
question" stopped at **8% of the grid**. (Two auditors reached this differently:
one proposed the 0.38 reference noise as the explanation, the other measured the
learning curve and found a schedule. The direct measurement settles the
mechanism; the noise result still means the gap was never resolvable either way.)

**What I would tell a referee, without hedging.** The fitting engine is correct:
an independent re-implementation reproduces every coefficient bit-identically on
five molecules. The `d = 1` v1 regression is exact (0.0) against the frozen
baseline, the live installed v1 and a fresh re-derivation, on four data sets and
25 adversarial probes. The aliasing analysis is right, including the general rule
and the measured rank losses. The unregularised `shared` force field really is
catastrophic, and finding that was real work. The grid rebuild really did fix the
single-template defect, and the bias it removed re-derives to 0.0048 / 0.4917 /
2.1562. The §7a CLI repair is **general** — two unseen molecules ran end to end
with zero fixes to the package. `cv_tol = 1e-4` is vindicated out of sample. The
project's instinct to distrust its own numbers is sound and repeatedly correct;
what it has not done is apply that instinct to the instruments it measures with.


---

## Summary

1. The engine is correct: an independent re-implementation is bit-identical on five molecules, and the `d = 1` v1 regression is exact (0.0) on four data sets and 25 adversarial probes.
2. "The floor" is not a floor: one draw of a row-order lottery, and with model selection off the same basis reaches **0.6591** against the published **0.7806**.
3. It is also scored against an `E_MM` computed at a geometry the grids do not ship — **5.4x the butane floor** — and the exported butane field reaches 0.0501, not 0.0092.
4. The reference noise floor is a determinism check: the real figure is **0.38** (ccssco) and **>= 0.73** (acetanilide, 94% of its floor), proved by construction on one node.
5. Eleven published differences sit inside their own ground-truth noise, including both d=3 stopping gaps, the ccssco ridge win and the acetanilide `cv_tol` cost.
6. `shared` exports frcmod records for quartets `mm` never zeroed (9 for guaiacol, **7 for the project's own acetanilide**): 0.1801 error and a benzene ring puckered to **57 deg**.
7. The cancellation ratio is not a property of the force field — an exact reparametrisation moves it **4.83 -> 4,835** — and it misses the project's own declared failure.
8. Every "runs N% too hot" MD verdict is a 0.5 ps equilibration artefact (+38.1 K -> +4.9 K at 5 ps); the raw export's catastrophic failure survives, 12/12 replicas.
9. The ridge costs 2.3-2.9x out of sample, fails outright at 3 of 6 budgets, picks λ by **row order**, and is applied in the shipped fitter but not in the published floors.
10. The d=3 "ceiling … arguably the most important open question" is a schedule: the gap closes to **+0.002** on the full grid; the probe stopped at 8% of it.
11. A **27.2x** unit bug in `reference.energy_scale` survives all 928 tests, and 63 tests assert published numbers against themselves (0 of 17 mutants moved one module).
12. The withdrawn "linear in `d`" claim is still published as confirmed in `validation.md` §3 and in `docs/`; "258 points" is a survivor median (11 of 20 never got there).
13. Joint-vs-separate reverses on the rebuilt grids: it wins butanol by more than published, **loses ccssco**, and loses **all four cells** at equal reference optimizations.
14. A referee cannot reproduce the headline on their own molecule: no way to build a grid, no GAFF2 baseline in any run output, and `--ground-truth` fails from every directory.
15. Fix order: re-derive `E_MM` at the design matrix's geometry; publish the basis minimum and key folds on point identity; zero what you export; re-equilibrate the MD; quote one regularisation; re-measure `validation.md` and `docs/`.
