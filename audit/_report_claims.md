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
| "the advantage grows with d" does not survive | withdrawn | not re-tested; the direction is consistent with G's sparse-regime result | **NC** | — |
| "6 points saved at d=2" reproduces; "74 at d=3" does not | — | not re-measured independently | **NC** | — |
| Phase-3 convergence medians (26 vs 34, 60 vs 73, 145.5 vs 211.5, 258 vs 283) | — | provenance confirmed; the 258 column is the survivor median of group 4 | **MISL** | D |

### 6. The behaviour of the stopping rule at d=1, 2 and 3

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| **the held-out rule, as shipped** | "the stopping rule is SOLVED" | **unreachable from the CLI**: `ActiveLoopSettings.heldout = None` and `grep heldout parametrizani2/cli.py` → 0 hits. A user cannot invoke the rule the reports call solved | **NR** | G |
| the *specified* rule at d=2 on real molecules | 14/20, stop-N 114–396 | fires on **1 of 2** unseen d=2 molecules: fluoroethanol **converged at N = 188**; guaiacol never fires and ends on the **hard cap at 300**, `converged: False` | **CONF (partially)** | G |
| d=3 held-out gap to its floor | +0.120 (`nominal`) / +0.274 (`shared`) | both **inside** the ccssco ground-truth noise of 0.38 → **not resolved** | **NR** | C |
| d=2 held-out gap | +0.014 | 2.6x the butanol noise of 0.0055 → resolved, marginally | **CONF** | C |
| "6 of 8 d=2 runs stop exactly at `N_min`" | 6/8 at 196 | the headline row is **20 runs**; the 6/8 comes from a different 8-run configuration — two experiments merged in one sentence | **MISL** | coord |
| d=1 cannot fire on a 36-node grid | 0/20 | not independently re-measured | **NC** | — |
| no leakage, asserted three ways | bit-identical `pk`/`phase` | not independently re-measured | **NC** | — |

### 7. The cost of the nominal-vs-shared mismatch

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| cost of stopping on the `nominal` model, d=2 | +0.0407 | 283x the butanol noise → resolved as a number | **CONF** (as resolvable) | C |
| "worst seed +0.0977 against a 0.1 budget — **9.7x at d=1**" | — | the 9.7x is the **d=1 margin ratio** (+0.0011 vs +0.0104), not a multiple of the 0.1 budget; two quantities in one clause | **MISL** | coord |
| `ProductionFitter.evaluate` raises in `shared` mode | raises | not independently re-measured | **NC** | — |
| surrogate R² 0.9993 / off by 44x at d=2, 226x at d=3 | — | not independently re-measured | **NC** | — |
| **at d=3 `shared` never comes within 0.1 of its floor** — "new and unexplained", "arguably the most important open question" | best 1.6485 vs 1.5006 | the gap is **0.1479 against a 0.38 noise floor** — inside the reference's own irreducible antisymmetric residual. **Candidate explanation, labelled as a hypothesis and testable**: rebuild ccssco's `E_MM` mirror-consistently and the gap should shrink | **NR** (as an anomaly) | C |
| "dominates `nominal` on two of three molecules and ties on the third" | — | the `nominal` column is **index**-level zeroing while `shared` is type-level; like-for-like `nominal` is 0.0267 / 0.3567 / 1.7546 and the ridge wins 3/3 — but butane's "tie" (0.0001) and ccssco's win (0.0660) are **inside the ground-truth noise**, and butane's ridged RMSE is **0.0216 ± 0.0073** over row permutations against `nominal`'s 0.0171 | **MISL** | A, C, M |

### 8. Sensitivity to `cv_tol`

| claim | reported | audited | verdict | by |
|---|---|---|---|---|
| `cv_tol` stays at 1e-4; 0.01 worse on held-out in 26 of 28 cells | 26/28 | on two unseen molecules scored on their own full 576-node grids: 1e-4 beats 0.01 in **9 of 12** cells (2 ties, 1 loss) and 0.05 in **12 of 12**. The decision is **vindicated out of sample** | **CONF** | G |
| 0.01 costs +0.054 (glycol) / +0.356 (acetanilide) | — | glycol: 333x that grid's noise → resolved. **acetanilide: +0.356 against a 0.73 noise floor → not resolved** | **CONF** / **NR** | C |
| "0.05 costs 0.10–0.22 in shared mode" | confirmed | consistent with G's 12/12 | **CONF** | G |
| `_fold_indices` keys folds by **row position**, so the floors are the optimistic end | butane 0.0146±0.0058 (quoted 0.0092); butanol 0.2247±0.0054 (0.2158); acetanilide 0.8805±0.1050 (0.7806); glycol 0.6499±0.0059; ccssco 1.4992±0.0007 | **confirmed and understated, on three independent fronts.** It also selects the **ridge λ** (butane λ ∈ {0, 1e-8, 1e-7, 1e-6, 1e-5}, **2/10 permutations get no penalty at all**; acetanilide 4/10 none) and moves a drug-like molecule's full-grid RMSE by **0.404 over 5 orderings — 26x the 0.0152 disclosed for butanol** | **CONF, magnitude understated** | A, G |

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
