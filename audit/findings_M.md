# Auditor M — the headline section: the ridge fix, MD stability, the aliasing audit, the population comparison

Scope: `reports/SUMMARY.md` §0, §1a, §7 items 1/2/11; `reports/changes/item9_md_populations.md`,
`item9c_acetanilide_24deg.md`, `item7_unseen_molecules.md`; `reports/data/{md_*,item9b_md_*,item9c_md_*,mirror_repair,unseen_grids,unseen_grid_checks,ground_truth_*}.json`.

Interpreter: `/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python`, cwd = repo root,
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENMM_CPU_THREADS=1`, CPU only. Nothing installed anywhere.
Nothing outside `audit/` written. AmberTools via `AMBERHOME=/Users/pabloarantes/miniforge3/envs/pani2-audit`.

Scripts: `audit/M1_alias_audit.py`, `M1b_sine_content_on_grid.py`, `M1c_alias_rule_rank.py`,
`M2c_cancellation_diagnostic.py`, `M2d_offsets.py`, `M3_md_butanol.py`,
`M3b_build_acetanilide.sh`, `M3c_md_acetanilide.py`, `M3d_coldcontrol.py`,
`M3e_equilibration.py`, `M3f_equilibration_ccssco_glycol.py`,
`M4_populations.py`, `M4b_ani_reference.py`, `M5e_paired_t.py`, `M5f_mirror.py`.
Data: `audit/data/M*.json`. Topologies I rebuilt: `audit/work/*/sys.prmtop`.
Seeds: MD base `20251124`, replica stream `seed + 1000*r`; ANI/population work is deterministic.

---

## 1. Claims table

| claim (quoted) | reported | mine | verdict |
|---|---|---|---|
| "Auditing all **16 committed frcmods** against their own grid steps" | 16 | **27** frcmods are git-tracked (16 are the fitted exports in `benchmarks/md_populations/exported/`); 1 more untracked on disk. I audited all 27 | CONFIRMED BUT MISLEADING (count) |
| "butane (10 deg), 1-butanol (15 deg) and ccssco (20 deg) are **exactly 0.0000**" | 0.0000 | 0.0000 on every leg (my own frcmod parser, steps read from each grid's `meta_json`) | CONFIRMED |
| "glycol aliases `n=6` with negligible amplitude (**0.0012**)" | 0.0012, torque 0.007 | 0.0012, torque 0.0070 (raw); 0.0004/0.0026 (ridge) | CONFIRMED |
| "**acetanilide at 30 deg is the only real case** (**2.4543**, torque **14.73**)" | 2.4543 / 14.73 | 2.4543 / 14.7257 (raw export); ridge 2.3967 / 14.3803 | CONFIRMED |
| "a 30 deg step aliases `n = 6`" + the general rule | 30→{6,12,18,24}; 24→{15}; 24 deg is the coarsest clean step for `gaff` | identical, and the predicted rank loss equals the measured rank loss exactly at 15/20/24/30/36/45/60 deg (d=1 and d=2). Coarsest clean step 24 deg (`gaff`), 30 deg (`hopkins`) | CONFIRMED |
| "`PK*\|sin PHASE\|` … is **zero at every node, so neither fitted nor scored**" | zero | the *design matrix uses achieved angles*, so the sine half is **not** zero: its energy on acetanilide's 144 nodes is RMS **0.0745**, range **0.338** kcal/mol (9.5% of the 0.7806 floor) | CONFIRMED BUT MISLEADING |
| "the `n = 6` amplitudes collapse from **16.53 → 1.04**" | 16.53→1.04 | 16.5308 → 1.0376 (max \|PK\|, raw exports, 30 deg → 24 deg/4 starts) | CONFIRMED |
| "The 10-16 kcal/mol `n = 6` terms were an artefact of the alias: restore the sine column and least squares stops putting amplitude there" (item9c §3) | artefact | at the **same alias-free 24 deg step with 8 starts** the raw export carries **13.65** kcal/mol summed in `n=6` (max 4.58), ridged 14.38 (max 4.13) | NOT REPRODUCED (as a general statement) |
| "`sum\|PK\| = 7,123.86` … over 26 terms, `max\|PK\| = 1,632.96`" | 7,123.86 / 1,632.96 / 26 | 7,123.8554 / 1,632.9586 / 26 terms, parsed straight from `butanol_fitted.frcmod` | CONFIRMED |
| "a total correction whose range over the grid is **6.83**" vs "**7.10**" (DESIGN §3.8a table) | 6.83 / 7.10 | **6.83** is right (`correction_range = 6.8319372` in two independent committed JSONs). DESIGN's 7.10 is wrong, and so are 5 other cells of that table (see §4.2) | 6.83 CONFIRMED / 7.10 NOT REPRODUCED |
| "cancellation ratio of 1,043x" | 1,043 | 1042.7285 (7123.8554 / 6.8319) | CONFIRMED |
| "`nominal`: 4.26 / 1.54 / **0.6x**" | 4.26 / 1.54 / 0.6 | 4.2648 / 1.5437 / 0.6496, from `butanol_fitted_nominal.frcmod`. (DESIGN's 4.45 / 1.51 / 0.7 for the same fit is wrong) | CONFIRMED |
| "`cond_warn = 1.0e3`, `cancellation_warn = 10.0`, `cancellation_severe = 100.0`" | — | present in the shipped settings and in every committed warning string | CONFIRMED |
| "Verified to fire on exactly the right cases — all three `nominal` fits clean, ccssco `shared` warned at **18.2x**, butane and 1-butanol `shared` escalated to NOT INTEGRABLE" | — | true on the three calibration molecules (0.55/0.65/0.75 clean; 18.24 warn; 990.98 and 1042.73 severe). On the two **unseen** molecules it misclassifies both ways: acetanilide ridged **9.63 → no warning at all** yet was the declared MD failure; acetanilide24s8 raw **17.53 → warn** yet is thermally faithful | CONFIRMED BUT MISLEADING |
| auto-ridge table: butanol 0.2677 / λ1e-4 / 4.94; ccssco 1.6886 / λ1e-3 / 3.23 | — | 0.2677414 / 1e-4 / 4.9438; 1.6885740 / 1e-3 / 3.2288 | CONFIRMED |
| auto-ridge table: butane **0.0170** / λ1e-7 / ratio **9.39** / max\|PK\| 10.96 | — | **no committed data and no committed frcmod** for a butane ridge fit (16 exports: `butane_fitted` and `butane_fitted_nominal` only; no `butane_fitted_ridge`) | NOT CHECKABLE HERE |
| "the gradient residual is of order 1,633 kcal/mol/rad × (a few degrees) — a **201 kcal/mol/Å** torsion force" | 201 | 201.18 is a *separately measured* quantity (`torsion_only_force_max_abs_kcal_per_A`, butanol `fitted`). The stated derivation is dimensionally incoherent: torque × angle is an energy, and 1633/(1–1.5 Å) is 1,100–1,600 kcal/mol/Å, not 201 | CONFIRMED BUT MISLEADING |
| "on butanol's C3–C4 bond the nine torsions hold those offsets to **1.17–3.85 deg sd**" | 1.17–3.85 (max 8.01; worst anywhere 4.34) | 1.1720–3.8530, max 8.0134, worst anywhere 4.3448 — reproduced exactly from the committed geometries. But this is the residual to the **nearest** multiple of 120 deg, and the nearest multiple **changes between nodes** for 7 of 8 instances (e.g. 402 nodes at +120, 174 at −120) | CONFIRMED BUT MISLEADING |
| `cancellation_ratio` is "the physically meaningful diagnostic" | — | it is not a function of the force field: splitting each exported line into two lines that sum to it exactly leaves energies and gradients bit-identical (≤7e-11 kcal/mol) while the ratio goes 4.83 → 14.49 → 487.8 → 4,835, i.e. clean → warn → SEVERE. It also moves with `n_starts` (24 deg: 9.42 at 4 starts, 4.06 at 8) and with the geometry set used for the range | NOT REPRODUCED (as a well-defined diagnostic) |
| the unregularised `shared` export "**destroys 1-butanol within the first 20 fs** … at 300 K and also at 1 K" | — | my OpenMM runs: **12/12 replicas fail** at 1 K, 100 K and 300 K, at 0.5 ps and 5 ps equilibration. Same for butane (12/12) and glycol (12/12) | CONFIRMED |
| "reaches **3.9e12 K** at a 1 K target and strains a bond by **19%** under plain minimisation" | 3.9e12 / 19% | committed JSON: 3.9299988e12 K and `max_bond_ratio` 1.18759 (= 18.76%). My own ladder reaches 5.5e7 K at 1 K (different integrator; same conclusion) | CONFIRMED |
| the ridged export "is stable at 1 / 100 / 300 K and holds a sustained 10 ps Langevin run at 300 K (501 frames) at **mean 306.4 K, max 487.3 K** — against GAFF2's **313.1 / 521.5 K**" | 306.4/487.3 vs 313.1/521.5 | the numbers are in the JSON exactly. But they are **n = 1 vs n = 1**: there is no replica spread for butanol anywhere in `reports/data`, and the project's own acetanilide legs show the replica-to-replica sd of a 10 ps mean is **13–20 K**. My 12-replica butanol ensemble: ridge 286.4 ± 20.5, GAFF2 288.9 ± 25.2, paired Δ = **−2.5 K, t = −0.36** | CONFIRMED (numbers) / the comparison is NOT SUPPORTABLE |
| "marginally *better behaved* than GAFF2" | — | not resolvable: Δ = −2.5 K against a paired sd of 24 K at 0.5 ps equilibration, −1.6 K at 5 ps. \|t\| ≤ 0.6 at every equilibration length I tried | NOT REPRODUCED |
| "at a 1 K target it runs at mean **5.9 K** against GAFF2's **1.07 K**, so its gradients are slightly rougher" | 5.9 / 1.07 | in the JSON (0.5 ps ladder). My 10 ps runs give 1.67 ± 0.06 vs 0.96 ± 0.06. **The cause is not gradient roughness**: the excess is a start-geometry transient — 3.0 K in the first 5 ps, 0.97–1.16 K thereafter, and 0.87 K from the start if the geometry is minimised first | CONFIRMED (number) / diagnosis NOT REPRODUCED |
| ccssco's raw fit "integrates but runs **42% too hot** (424.9 K at a 300 K target, max 1712 K)" | 424.9 K | 424.8877 / 1712.1293 are in the JSON. My 12 replicas at the project's 0.5 ps equilibration: 402.6 K (1 of 12 blows up). **At 5 ps equilibration: 291.6 K = 0.97 of target** | CONFIRMED (number) / NOT REPRODUCED (the verdict) |
| acetanilide at 30 deg "**352 / 354 K vs GAFF2's 305 K**", "FAILS, and the ridge does not fix it" | 352.0 / 354.1 / 305.1 | in the JSON exactly; my 12 replicas at 0.5 ps equilibration reproduce them (fitted 325.8, ridge 320.2, GAFF2 281.6 — paired ridge−GAFF2 **+38.1 K, t = +7.02**). **At 5 ps equilibration the same force fields give +4.9 K (t = +0.94) and at 10 ps +2.7 K (t = +0.35)** | CONFIRMED (numbers) / NOT REPRODUCED (the failure verdict) |
| "354.1 K is **1.6 sd** into the upper tail of its own leg, whose mean ratio is **1.074** — inside the 15% band" | 1.6 sd / 1.074 | z = +1.57; leg 322.14 ± 20.31 K; ratio 1.0738 | CONFIRMED |
| "over 48 replicas the ridged leg reaches **292.2 ± 13.1 K, 0/48 outside the band** — better than GAFF2's 1/48" | 292.2 ± 13.1, 0/48 vs 1/48 | 292.24 ± 13.14, 0/48; GAFF2 289.13 ± 19.26, 1/48 — recomputed from the committed per-replica means | CONFIRMED |
| "over 48 paired replicas the ridged export improves by **−12.2 K (t = −3.37)** and its out-of-band rate falls **8/48 → 1/48**" | −12.2 / −3.37 / 8→1 | −12.22 ± 25.11 K, paired t = **−3.370**; 8/48 → 1/48; GAFF2 1/48 | CONFIRMED (arithmetic) / confounded by equilibration (above) |
| item9c header: "both legs thermally faithful (1.034 and 0.974 of target over 48 replicas, **0/48 replicas out of band**)" | 0/48 for both legs | `fitted_ridge` 0/48 ✓, but `fitted` is **1/48** (max replica mean 356.01 K = 1.187 of target) | NOT REPRODUCED |
| "bit-identical GAFF2 topologies … the GAFF2 leg's sustained mean is identical to the last digit in both runs (305.14 K)" | identical | stronger than stated: all 48 GAFF2 replica means are identical between the 30 deg and 24 deg/4-start runs (paired Δ = 0.00 ± 0.00). Not true for the 8-start run (Δ = +1.09 ± 22.01, t = 0.34) | CONFIRMED |
| "0.1718 bits (GAFF2) → 0.0226 (reference `shared`) and 0.0481 (`nominal`); total variation 0.4348 → 0.1414 and 0.1922" | — | my own binning/entropy/Boltzmann at 300 K: GAFF2 **0.1718 / 0.4348** (exact); from the *exported prmtops* `shared` **0.0223 / 0.1439**, `nominal` **0.0515 / 0.1995** (the project used the analytic fit, not the export) | CONFIRMED |
| "no sampling error at all" | — | true (no MC/MD), but §1a omits the fragment's own caveats: it drops the Jacobian and 13 vibrational dof, and **it does not state the temperature**. JSD(GAFF2) is 0.301 at 200 K and 0.075 at 500 K | CONFIRMED BUT MISLEADING |
| §1a quotes the divergence of "reference `shared`" | 0.0226 | that is the parameter set §0 says must not be integrated. The **shipped** force field (`shared` + auto ridge) is **0.0345 / 0.1637** — 5.0x better than GAFF2 on JSD, not 7.6x. §1a does not say so | CONFIRMED BUT MISLEADING |
| "the remaining 2 nodes are exactly repairable by reflection for free … measured but **not applied**" | — | `mirror_repair.json`: 2 discordant pairs, `verified_with_ani: true`, "in memory only". My own mirror measurement of the committed grid still reads 0.4015 RMS / 4.1264 max / 2 bad pairs, so nothing was applied | CONFIRMED |
| "repairing the 4-start grid lands within **0.05 kcal/mol** of the 8-start grid" | <0.05 | shared floor 0.5716 vs 0.5807 (0.0091); GAFF2 2.6166 vs 2.6294 (0.0128); nominal 1.5713 vs 1.5821 (0.0108) | CONFIRMED |
| "correcting the 30 deg reference makes its `shared` floor **worse** (0.7806 → 0.8688)" | 0.7806→0.8688 | exactly those values; GAFF2 −0.0579 and `nominal` −0.0253 both improve; glycol control 0.0000 on all three | CONFIRMED |
| grid mirror violations 0.4805 (30 deg, 2 of 144) / 1.0049 (24/4, 5 of 225) / 0.4006 (24/8, 2 of 225) | — | my independent measurement: 0.4873 / 1.0071 / 0.4015 RMS (I count only non-self mirror pairs), maxima 3.1209 / 9.7559 / 4.1264 and bad-pair counts 2 / 5 / 2 match exactly | CONFIRMED |
| the reference surface itself (`e_ref`, 576 nodes) | — | re-evaluated ANI-2x (TorchANI 2.8.0, float64) at the stored ANI-relaxed geometries: agrees with the committed `e_ref` to **RMS 2.5e-7, max 1.1e-6 kcal/mol** | CONFIRMED |
| "its agent was stopped before reporting, so that fragment has not had a hand-back review" | — | the fragments are unusually well backed: every headline number I looked for is in `reports/data`. The gaps are the butane ridge row, the `0/48` error above, and the derivation errors noted here | CONFIRMED |

---

## 2. M1 — the aliasing audit

### 2.1 The arithmetic and the general rule are right

My own derivation: with nodes at `phi_k = -180 + k*h`, `sin(n*phi_k) = sin(-180n + nkh)` vanishes for
every integer `k` iff `n*h ≡ 0 (mod 180)`. That gives 10→{18}, 15→{12,24}, 20→{9,18}, 24→{15},
30→{6,12,18,24} — exactly the project's list, and only 30 deg touches the `gaff` basis `{1,2,3,4,6}`.
I then built a design matrix myself at exact nodes and measured its numerical rank (`M1c`): the
predicted column loss equals the measured loss **exactly** at 15, 20, 24, 30, 36, 40, 45 and 60 deg
for d=1 and d=2, and DESIGN 3.9's "identifiable dimension" column (`1+9d` at 30 deg, `1+8d` at 36,
`1+7d` at 45, `1+5d` at 60) is right in every case. The formula is only a loose *bound* at 72 and
90 deg (predicted 8, measured 6 and 7) — which DESIGN says it is. `coarsest_alias_free_step` = 24 deg
(`gaff`) and 30 deg (`hopkins`), both confirmed.

### 2.2 The per-frcmod numbers reproduce exactly

Parsing `PK/IDIVF`, `PHASE`, `PN` by hand from every committed frcmod and taking each molecule's step
from its grid `meta_json` (`audit/data/M1_alias_audit.json`): acetanilide 30 deg raw export
**2.4543 kcal/mol, torque 14.7257**; glycol **0.0012 / 0.0070**; butane, 1-butanol, ccssco,
acetanilide24, acetanilide24s8 **exactly 0.0000** on every leg. The eleven committed GAFF2/parmchk2
baseline frcmods and the v1 baseline carry no aliased content either, so the conclusion ("the alias
was confined to acetanilide") survives auditing all 27 rather than 16.

### 2.3 Three problems

**(a) "all 16 committed frcmods" is not the count of committed frcmods.** There are **27** git-tracked
`.frcmod` files; 16 is the number of *fitted exports* under `benchmarks/md_populations/exported/`.
There is also one untracked frcmod on disk (`work/ground_truth/ccssco/ccssco.frcmod`). Severity: **minor**
(the conclusion is unaffected — I checked all 27). Affects SUMMARY §0.
Repro: `cd <repo> && git ls-files | grep -c '\.frcmod$'`.

**(b) "zero at every node, so neither fitted nor scored" is false at the 0.07 kcal/mol level.**
The design matrix and the scoring both use the *achieved* relaxed angles, which deviate from the
targets by up to 2.18 deg (acetanilide) and 8.52 deg (ccssco). I evaluated the sine half of the
aliased terms over the real achieved instance angles of the committed 144-node grid: **RMS 0.0745,
range 0.3383, max 0.1693 kcal/mol** — i.e. 9.5% of the 0.7806 `shared` floor. So the content is
*weakly* constrained, not unconstrained, which is in fact the sharper statement of the pathology
(tiny leverage × 16 kcal/mol amplitude). §7a item 1 is self-aware about this ("No rank loss (the
design matrix uses achieved angles)"); §0 and item9c §3 are not. Severity: **minor**.
Repro: `python audit/M1b_sine_content_on_grid.py`.

**(c) item9c §3's 30 deg column mixes two different frcmods.** The row "unconstrained `PK*abs(sin PHASE)`
= 2.4543" is the *raw* export; the row "node torque = 14.38" directly below it is the *ridged* export.
The raw export's torque is 14.7257 and the ridged export's sine content is 2.3967. SUMMARY §0's
pairing ("2.4543, torque 14.73") is internally consistent; the item9c table is not. Severity: **minor**.

**(d) the causal claim about `n = 6` does not generalise.** item9c §3 states "The 10-16 kcal/mol
`n = 6` terms were an artefact of the alias: restore the sine column and least squares stops putting
amplitude there." At the same alias-free 24 deg step with 8 starts — the configuration the SUMMARY
recommends — the raw export puts **13.65 kcal/mol** back into `n = 6` (max 4.58) and the ridged export
14.38 (max 4.13). So the 4-start collapse to 1.83 was not a property of the step. Severity: **should fix**
(it is the stated mechanism of the project's headline fix). Affects SUMMARY §0 and item9c §3.
Repro: `python audit/M1_alias_audit.py` (columns `n6 sum` / `n6 max`).

---

## 3. M2 — the cancellation / ridge diagnostics

### 3.1 The headline numbers are exact; DESIGN's own table is not

Parsed from the committed frcmods with my own parser:

| fit | sum\|PK\| | max\|PK\| | range | ratio | DESIGN §3.8a says |
|---|---|---|---|---|---|
| butane `shared` | 3114.8610 | 1103.6638 | 3.1432 | 990.98 | 3114.86 / 1103.66 / **3.66** / 991 |
| butane `nominal` | **1.7421** | **1.4486** | 3.1610 | 0.5511 | **1.70 / 1.50 / 3.13 / 0.5** |
| butanol `shared` | 7123.8554 | 1632.9586 | **6.8319** | 1042.73 | 7123.86 / 1632.96 / **7.10** / 1043 |
| butanol `nominal` | **4.2648** | **1.5437** | **6.5650** | **0.6496** | **4.45 / 1.51 / 6.80 / 0.7** |
| ccssco `shared` | 291.7360 | 75.4633 | 15.9918 | 18.24 | all four correct |
| ccssco `nominal` | 11.2380 | 2.5842 | 15.0380 | 0.7473 | all four correct |

So the task's question — 6.83 or 7.10? — resolves as **6.83**, confirmed twice independently
(`correction_range = 6.8319372` in `item9b_md_butanol.json`, `energy_range_over_grid = 6.8319372` in
`md_populations_butanol_forces.json`). **DESIGN.md §3.8a has six wrong cells**, all in the butane and
butanol rows, while SUMMARY §0 and the item9 fragment have the right ones. The thresholds are stated
to be "set from that table". Severity: **should fix**. Affects DESIGN §3.8a, SUMMARY §0.
Repro: `python audit/M1_alias_audit.py` then `python audit/M2b_warnings.py`.

### 3.2 `cancellation_ratio` is not a well-defined diagnostic

Four probes (`audit/M2c_cancellation_diagnostic.py`, `audit/data/M2c_cancellation_diagnostic.json`):

1. **Invariant under adding a constant** — yes, by construction (numerator excludes the un-exportable
   offset; denominator is a peak-to-peak range). No problem here.
2. **Not invariant under an exact reparametrisation of the same potential.** Replace every exported
   line `PK` by two lines, `PK*(1+s)` at `PHASE` and `PK*s` at `PHASE+180`. The potential, its
   gradient and every energy are unchanged (max shape deviation **7e-11 kcal/mol** over the 576
   nodes). The shipped butanol ridge export then reads:

   | s | sum\|PK\| | range | ratio | what the shipped thresholds say |
   |---|---|---|---|---|
   | 0 | 32.86 | 6.804 | 4.83 | clean |
   | 1 | 98.59 | 6.804 | 14.49 | **warn** |
   | 50 | 3319.16 | 6.804 | 487.8 | **SEVERE — "assume NOT INTEGRABLE"** |
   | 500 | 32895.86 | 6.804 | 4835 | SEVERE |

   So the ratio is a property of how the parameter list is *written*, not of the force field. As a
   gate on an arbitrary frcmod ("Check `cancellation_ratio` before running dynamics", DESIGN §3.8a)
   it is trivially gameable, and a term set with many small terms inflates it for free.
3. **Not invariant under the geometry set used for the range.** Replacing the achieved instance
   angles by `driven angle + measured mean offset` — a change of 1–4 deg — moves butanol `shared`'s
   correction range from 7.04 to **24,447 kcal/mol** and its ratio from ~1,000 to **0.29 ("clean")`.
   The same substitution makes butane 0.17 and glycol 0.18. That 3,500x swing is itself the best
   quantification of the project's own mechanism claim (the fit is non-transferable off the trained
   geometries) — and it means the denominator carries no absolute meaning.
4. **Not invariant under `n_starts`.** Same molecule, same 24 deg step: raw 18.39 (4 starts) vs
   17.53 (8 starts); ridged **9.42** (4 starts, just under `cancellation_warn = 10`) vs **4.06**
   (8 starts). The pass/fail verdict therefore moves with the conformer search.

Severity: **should fix**. Affects SUMMARY §0 ("the physically meaningful diagnostic is … the
cancellation ratio") and DESIGN §3.8a.
Repro: `python audit/M2c_cancellation_diagnostic.py`.

### 3.3 "Verified to fire on exactly the right cases" holds only on the calibration set

| leg | ratio | shipped verdict | measured MD behaviour |
|---|---|---|---|
| butanol / butane / glycol raw | 1043 / 991 / 1068 | SEVERE, NOT INTEGRABLE | 12/12 replicas blow up. **Correct.** |
| ccssco raw | 18.24 | warn | faithful at 5 ps equilibration (0.97 of target). **False positive.** |
| acetanilide 30 deg raw | 11.68 | warn | faithful at 5 ps equilibration. **False positive.** |
| acetanilide24s8 raw | 17.53 | warn | faithful (1.034 over 48 replicas; 1.000 in mine). **False positive.** |
| acetanilide 30 deg ridged | **9.63** | **no warning** | the project's own declared MD failure (1.074, 8/48 out of band) | **False negative.** |

So on the two unseen molecules the shipped diagnostic classifies the one declared failure as clean and
flags three faithful exports. The thresholds separate "catastrophically non-integrable" from "fine"
(which is real and useful), not "faithful" from "unfaithful". Severity: **should fix** — SUMMARY §0
presents the ratio as the go/no-go check before dynamics. Repro: the table above from
`audit/data/M2b_warnings.py` output + `audit/data/M3e_equilibration.json`.

### 3.4 The 201 kcal/mol/Å arithmetic

201.18 kcal/mol/Å is real: it is `torsion_only_force_max_abs_kcal_per_A` for butanol `fitted` in
`md_populations_butanol_forces.json`, and I reproduced the companion numbers independently (my OpenMM
max\|F\| at the node-0 geometry is **96.8591** kcal/mol/Å, matching the committed 96.85908355 to all
digits; butane 108.2820 vs the committed 108.282). But the sentence "the gradient residual is of order
1,633 kcal/mol/rad × (a few degrees) — a 201 kcal/mol/Å torsion force" is not a derivation: torque ×
angle is an energy (1633 × 0.05 rad ≈ 82 kcal/mol), and torque ÷ a 1–1.5 Å lever arm is
1,100–1,600 kcal/mol/Å. Severity: **minor**, but it is the fourth step of §0's four-step mechanism.

### 3.5 The geometric argument reproduces — with a hidden permutation

I recomputed the instance offsets from the committed relaxed geometries (`audit/M2d_offsets.py`); my
dihedrals reproduce the stored instance angles to 1e-5 deg. The quoted spread is exact
(1.1720–3.8530 deg sd, max 8.0134, worst anywhere 4.3448). What the number hides: it is the residual
to the **nearest** multiple of 120 deg, and the nearest multiple is not the same at every node — e.g.
instance `(1,2,3,12)` sits at +120 deg on 402 of 576 nodes and at −120 deg on the other 174; three
instances use all three of {−120, 0, +120}. So each labelled instance's offset is bimodal with a
circular sd of ~54 deg, not 1.5 deg. The collinearity argument itself survives, because `{+120,−120}`
is preserved as a *set* and `cos(phi+120)+cos(phi−120) = −cos(phi)` either way; but a second
consequence goes unremarked, namely that the labelled design columns are not smooth functions of the
driven angles, which is an independent reason the fitted `PK` cannot transfer. Severity: **minor**.

---

## 4. M3 — MD stability, measured myself

I used OpenMM `LangevinMiddleIntegrator` (BAOAB), dt = 1 fs, γ = 1 ps⁻¹, vacuum, no constraints,
`removeCMMotion=False`, CPU/1 thread — deliberately a **different** integrator from the project's
`ase.md.langevin.Langevin`. Before believing anything I calibrated against the project's recorded
node forces at the stored node-0 relaxed geometry. All nine legs match to every printed digit:

| leg | mine | project |
|---|---|---|
| butanol gaff2 / fitted / ridge | 0.2497 / 96.8591 / 12.0602 | 0.2497425586 / 96.85908355 / 12.0601724 |
| acetanilide30 gaff2 / fitted / ridge | 0.0606 / 14.4261 / 15.1523 | 0.0605796 / 14.4260951 / 15.1523042 |
| acetanilide24s8 gaff2 / fitted / ridge | 0.1281 / 2.4740 / 3.4151 | 0.1280589 / 2.4739521 / 3.4151487 |

(acetanilide, ccssco, glycol and butane topologies rebuilt by me with `tleap` from the committed
`mol2` + committed frcmods — `audit/M3b_build_acetanilide.sh`; the force match is the proof the
rebuild is the project's force field.)

### 4.1 The catastrophic failures are real

12/12 replicas of the unregularised `shared` export blow past the 6000 K cap for **butanol**, **butane**
and **glycol**, at 1 K, 100 K and 300 K, at 0.5 ps *and* 5 ps equilibration. §0's central claim —
"the exported force field destroys 1-butanol within the first 20 fs of Langevin dynamics, at 300 K and
also at 1 K" — is **CONFIRMED**, independently, with a different integrator.

### 4.2 Every "runs N% too hot" verdict is an artefact of the 0.5 ps equilibration — blocks publication

`audit/M3d_coldcontrol.py` first: at a 1 K target the exported force fields release a large
start-geometry transient, because the stored node geometry is not a stationary point of the exported
potential (the project's own §7 item 9: re-minimising moves the driven angles 1–7 deg). Mean kinetic
temperature per 5 ps window at a 1 K target:

| leg | 0–5 ps | 5–10 | 10–15 | 15–20 | 20–25 | 25–30 | minimised first, 0–5 ps |
|---|---|---|---|---|---|---|---|
| butanol GAFF2 | 0.86 | 0.96 | 0.92 | 0.98 | 0.93 | 0.94 | 0.86 |
| butanol ridge | **3.02** | 1.07 | 1.05 | 1.16 | 0.97 | 0.99 | **0.87** |
| acet24s8 ridge | **13.69** | 1.24 | 0.98 | 1.13 | 1.10 | 1.01 | **0.88** |
| acet30 ridge | **91.33** | 1.63 | 0.94 | 1.11 | 1.13 | 1.03 | **0.87** |

Then the decisive test (`M3e`, `M3f`): 300 K, 10 ps production, 12 replicas, paired on the replica
seed, sweeping only the equilibration length. Entries are the leg minus GAFF2 in K, with the paired t:

| molecule / leg | eq 0.5 ps (the project's) | eq 2 ps | eq 5 ps | eq 10 ps |
|---|---|---|---|---|
| acetanilide 30 deg, ridged | **+38.1 (t = +7.02)** | +15.5 (+2.65) | **+4.9 (+0.94)** | +2.7 (+0.35) |
| acetanilide 30 deg, raw | **+43.5 (+6.40)** | +11.1 (+1.44) | **−0.3 (−0.04)** | +5.9 (+0.91) |
| acetanilide 24 deg/8 starts, ridged | +5.3 (+0.77) | +2.1 (+0.34) | +2.2 (+0.38) | +2.0 (+0.34) |
| ccssco, raw ("42% too hot") | **402.6 K = 1.34 of target** | 319.0 | **291.6 K = 0.97** | 297.0 |
| ccssco, ridged | +10.0 (+1.30) | +2.6 (+0.29) | +1.4 (+0.15) | −7.0 (−0.65) |
| glycol, ridged | +0.4 (+0.04) | +0.1 (+0.01) | −0.8 (−0.07) | −5.5 (−0.69) |
| butanol, ridged | −2.5 (−0.36) | −4.1 (−0.56) | −1.6 (−0.20) | +0.8 (+0.09) |

At the project's 0.5 ps equilibration my runs **reproduce the published result** (acetanilide 30 deg
ridge 320.2 ± 15.1 against the project's 48-replica 322.1 ± 20.3; 24/8 ridge 290.1 ± 19.6 against
292.2 ± 13.1; GAFF2 281.6 against 288.0). Lengthening the equilibration to 5 ps on the *same force
fields, same geometries, same seeds* removes the effect entirely. GAFF2 itself is not equilibrated at
0.5 ps either (281.7 → 294.6 K), but its bias is ~13 K against the fitted legs' 25–44 K, so the
protocol is biased **against** the fitted exports.

Consequences for the published text:

* "**acetanilide (unseen, d=2) FAILS, and the ridge does not fix it** … ~16% too hot (352 / 354 K vs
  GAFF2's 305 K)" — the failure is an equilibration artefact. **Blocks publication.**
* "ccssco … **integrates but runs 42% too hot**" — same. **Blocks publication.**
* "Over 48 paired replicas the ridged export improves by **−12.2 K (t = −3.37)**" and
  "out-of-band rate falls **8/48 → 1/48**" — the arithmetic is exact, but what is being compared is
  how much start-geometry strain each export carries at the node geometry, which is gone by 5 ps. The
  **"RESOLVED by adding starts" / "it takes an alias-free step *and* enough starts"** conclusion is
  therefore not supported *as an MD result*. **Blocks publication.**
* The alias→MD causal chain in SUMMARY §0 loses its MD leg. The *model-level* half (§2 above) stands
  on its own and is solid.

Minimal reproduction: `python audit/M3e_equilibration.py` (acetanilide + butanol) and
`python audit/M3f_equilibration_ccssco_glycol.py`. Takes a few minutes on one core.

### 4.3 A single 10 ps trajectory cannot resolve 306 vs 313 K

From the project's own committed per-replica data, the replica-to-replica sd of a 10 ps mean is
**13.1–20.3 K** (acetanilide, 57 dof). Analytically, the instantaneous kinetic temperature of a
45-dof system has sd `300*sqrt(2/45) = 63 K`, and with γ = 1 ps⁻¹ a 10 ps run holds ~20 independent
samples, so SE(mean) ≈ 14 K. The §0 butanol comparison (306.4 vs 313.1, a 6.7 K difference from n = 1
vs n = 1 with **no replica spread anywhere in `reports/data`**) is ~0.35 SE. My 12-replica ensemble:
−2.5 K, t = −0.36. So "marginally *better behaved* than GAFF2 while reproducing the ANI-2x surface
2.8x more accurately" should read "indistinguishable from GAFF2". Severity: **should fix**; the
project already concedes the principle elsewhere ("single-trajectory verdicts on a 10 ps 19-atom mean
are not reliable") but §0 still leads with the comparison. Repro: `python audit/M3_md_butanol.py`.

### 4.4 Settings parity: no confound there

I checked the question directly. In every committed MD JSON the `settings` block is **identical across
legs** — same target, dt = 1 fs, γ = 1 ps⁻¹, 0.5 ps equilibration, 10 ps production, 20 fs sampling,
seed 20251124, float64, no constraints, no COM removal, `fixcm=False`. The GAFF2 comparison is not
confounded by integrator or thermostat settings. Two notes: `removeCMMotion` is off and `fixcm=False`,
which the fragment justifies at length and I agree with; and the `dof` annotation string reads
`"3N = 45 (no constraints, no COM removal)"` in the **19-atom acetanilide** records too, where 3N = 57.
The temperatures themselves are evidently computed with 57 (GAFF2 reads 305 K, not 380 K), so this is
a stale literal in the provenance record, not a measurement error. Severity: **minor**.

### 4.5 One thing the project reports as a residual is milder than stated, and differently caused

"at a 1 K target it runs at mean 5.9 K against GAFF2's 1.07 K, so its gradients are slightly rougher":
the 5.9 K is in the JSON, from a 0.5 ps ladder. Over 10 ps I get 1.67 ± 0.06 K (12 replicas) vs GAFF2's
0.96 ± 0.06. And §4.2's window table shows the cause is the start-geometry transient, not gradient
roughness — minimise first and it is 0.87 K. Worth recording that `fitted_nominal` is *more*
thermostat-faithful than the shipped ridge at a cold target (0.98 vs 1.67 K on butanol).

---

## 5. M4 — the population comparison

`audit/M4_populations.py`, 300 K, 24×24 bins of 15 deg centred on the nodes, JSD in **bits (log2)**,
TV = ½Σ|p−q|, Boltzmann weights `exp(-(E-Emin)/RT)` with R = 0.0019872041 kcal/mol/K. Energies: ANI
and GAFF2 from the committed NPZ; the fitted legs from the **exported prmtops** evaluated with OpenMM
at the 576 stored MM-relaxed geometries (the project used the analytic fit instead).

| vs ANI-2x | JSD (bits) reported | JSD mine | TV reported | TV mine |
|---|---|---|---|---|
| GAFF2 | 0.1718 | **0.1718** | 0.4348 | **0.4348** |
| `shared` (reference, not integrable) | 0.0226 | 0.0223 | 0.1414 | 0.1439 |
| `nominal` | 0.0481 | 0.0515 | 0.1922 | 0.1995 |
| **`shared` + auto ridge (the shipped force field)** | *not reported* | **0.0345** | *not reported* | **0.1637** |

Units, node set and centring all check out: log base 2 (`np.log2` in `analyze.py`, confirmed against
my own entropy), the same 576 usable nodes, and the Boltzmann weight is min-shifted so an additive
constant cancels. **Fairness**: the published maps give ANI its own relaxed geometries, GAFF2 its own,
and the fitted legs the MM-relaxed geometries they were trained on. I ran the control that puts every
potential on one geometry set: GAFF2 moves 0.1718 → 0.1703 (TV 0.4348 → 0.4235). So the geometric
inconsistency is real but immaterial (≤0.0015 bits), and I would not flag it further.

Three things to flag:

**(a) §1a quotes the divergence of the force field §0 says cannot be used.** The shipped
`shared` + auto-ridge export is 0.0345 bits / 0.1637 TV — a 5.0x / 2.7x improvement on GAFF2, not the
7.6x / 3.1x §1a leads with, and *worse* than `nominal`'s own number would suggest it should be. §1a
and §7 item 11 both quote 0.0226 without noting that it belongs to the non-integrable parameter set.
Severity: **should fix**. Repro: `python audit/M4_populations.py`.

**(b) §1a states no temperature.** The fragment says 300 K; SUMMARY §1a does not. The numbers are
strongly T-dependent: GAFF2's JSD is 0.3010 at 200 K, 0.1718 at 300 K, 0.0750 at 500 K (the *ratio*
to the fitted legs is stable at ~7.5x, which is the robust part). Severity: **minor**.

**(c) "no sampling error at all" is true and not the relevant caveat.** The relaxed-surface Boltzmann
map drops the Jacobian and 13 vibrational degrees of freedom, as the fragment says and §1a does not.
§7 item 11's own concession is the right framing and should be read as part of §1a, not 380 lines
later: this shows the fitted **surface** puts population where ANI-2x does; it says nothing about a
property obtained by running dynamics. Given §4.2, the dynamics leg of the project is now weaker than
it looked, not stronger, so the concession matters more.

**One strong positive.** I re-evaluated ANI-2x myself (TorchANI 2.8.0, float64) at all 576 stored
ANI-relaxed geometries: the committed `e_ref` reproduces to **RMS 2.5e-7 / max 1.1e-6 kcal/mol**. The
reference surface everything in this project rests on is exactly what it claims to be.

---

## 6. M5 — provenance

The fragments are better evidenced than their own disclaimer suggests. Every headline number I went
looking for is in `reports/data`, usually to the last digit, including the ones that need per-replica
data: `item9c_md_*.json` stores all 48 replica means per leg, so the paired t = −3.37, the
−12.22 ± 25.11 K, the 8/48 → 1/48 rates, the 292.24 ± 13.14 and the z = +1.57 for the 354.1 K
trajectory all recompute exactly (`audit/M5e_paired_t.py`). The mirror-repair claims recompute
exactly, and my own mirror measurement of the committed grids confirms nothing was written
(`audit/M5f_mirror.py`). What is **not** supported:

1. **The butane auto-ridge row has no data behind it.** SUMMARY §0 and DESIGN §3.8b both publish
   "butane | 0.0693 | 0.0171 | **0.0170** | 1e-7 | 9.39 | max|PK| 10.96". There is no
   `butane_fitted_ridge.frcmod` among the 16 exports, no butane ridge entry in any
   `reports/data/*.json`, and no butane MD leg for a ridged export. The butanol and ccssco rows are
   fully backed. Severity: **should fix** — one third of the table that resolves the project's central
   tension is unverifiable. Repro: `ls benchmarks/md_populations/exported/ | grep butane` and
   `grep -rl 9.39 reports/data`.
2. **item9c's own summary box says "0/48 replicas out of band" for both legs.** The `fitted` leg of the
   24/8 run has a replica at 356.01 K = 1.187 of target, so it is 1/48. Severity: **minor**.
   Repro: `python audit/M5e_paired_t.py`.
3. **DESIGN §3.8a's cancellation table disagrees with the committed data in six cells** (§3.1 above),
   including the 7.10 the task asked about. Severity: **should fix**.
4. **SUMMARY §0's "nominal" column mixes configurations.** The ridge table's `nominal` butanol entry
   is 0.2997 (the index-zeroing full-grid floor from item 5); the committed `nominal` *export*
   (`butanol_fitted_nominal.frcmod`) scores 0.3567 against ANI on the same 576 nodes
   (`md_populations_butanol_forces.json`). "Dominates `nominal` on two of three molecules" rests on
   0.2677 vs 0.2997, which is a 0.032 margin between two differently-configured fits. Severity:
   **should fix** (Auditor A owns the fit itself; flagging the configuration mismatch only).
5. **The 8-start run is not the same controlled experiment as the 4-start one.** The report's
   bit-identical-GAFF2 argument covers 30 deg vs 24 deg/4 starts, and I verified it is exactly true
   (all 48 GAFF2 replica means identical, Δ = 0.00 ± 0.00). The 24/8 run has a different start
   geometry and a different GAFF2 baseline (2.6294 vs 2.7501 RMSE; GAFF2 Δ = +1.09 ± 22.01 K,
   t = 0.34 — small, but not the same control). Severity: **minor**.
6. **"thermostat-faithful" is only ever evaluated at 300 K**, which §4.3 shows is the least sensitive
   place to look. At a 1 K target, where a 10 ps mean has a replica sd of 0.05–3 K rather than 15–20 K,
   every fitted export is far outside the 15% band at the project's protocol (butanol ridge 1.67 K,
   acet24s8 ridge 5.10 ± 0.23 K, acet30 ridge 30.1 ± 2.6 K, acet30 raw 48.0 ± 3.2 K, all 12/12
   replicas out of band, |t| = 39–205) — and all of it is the start-geometry transient of §4.2.
   The 0.5 ps "1 / 100 / 300 K ladder" measures that transient against a 6000 K cap and nothing else.
   It is a blow-up detector, which is how the fragment describes it, but §0 reads it as evidence of
   thermostat fidelity. Severity: **should fix**.

---

## 7. What I could not check

* **Nothing was run at 48 replicas.** My MD is 12 replicas × 10 ps per cell (plus a 30 ps cold
  control). Where I quote a difference I quote the paired t at n = 12.
* **The butane auto-ridge fit** (0.0170 / λ1e-7 / ratio 9.39 / max|PK| 10.96) — no committed frcmod
  and no committed JSON, so not reproducible here at all.
* **The project's integrator.** I used OpenMM BAOAB, not `ase.md.langevin.Langevin`. My 0.5 ps-protocol
  numbers reproduce the published 48-replica means to within the replica spread on all six
  acetanilide legs and my node forces match to every digit, so I am confident the §4.2 equilibration
  result is about the force fields and not about the integrator — but a re-run of §4.2 inside the
  project's own ASE harness would settle it beyond argument, and I did not do that (the brief
  forbids using `benchmarks/**` as an instrument).
* **The 500 K ergodicity leg, the 30 ps production runs and the `md_populations_butanol_T{300,500}.npz`
  trajectories** referenced in item9 §1 are not in `reports/data` in this checkout, so the
  trajectory-based half of item 9 (its section 6, left as a `<!-- FILLED IN FROM THE PRODUCTION RUNS -->`
  comment) could not be audited.
* **Whether a repaired grid would change anything.** The repair is measured-not-applied, as claimed;
  the force field that would come out of a repaired grid does not exist.
* **The `shared` fit itself, its condition numbers and the ridge ladder** — Auditor A's scope; I only
  cross-checked the exported `PK` values and the diagnostics computed from them.

---

## 8. Summary (≤10 lines)

1. The **aliasing audit is right and reproduces exactly** (2.4543 / torque 14.7257; glycol 0.0012; the
   other steps exactly 0.0000), the alias rule `n*h ≡ 0 mod 180` is correct, and I verified it against
   measured design-matrix ranks. Count nit: 27 frcmods are committed, not 16.
2. **The catastrophic failures are real**: the unregularised `shared` exports for butanol, butane and
   glycol blow up in 12/12 replicas at 1, 100 and 300 K. §0's central claim is confirmed independently.
3. **Every "runs N% too hot" verdict is an artefact of the 0.5 ps equilibration.** acetanilide 30 deg
   ridged is +38 K vs GAFF2 at 0.5 ps (t = 7.0) and +4.9 K at 5 ps (t = 0.94); ccssco raw goes
   424.9 → 291.6 K. So the acetanilide FAILURE, the 42%-too-hot ccssco, and the −12.2 K / 8→1 "fix"
   do not survive. **Blocks publication.**
4. "Marginally better behaved than GAFF2" (306.4 vs 313.1, n=1 vs n=1) is noise: my 12 replicas give
   −2.5 K, t = −0.36, against a replica sd of 13–25 K.
5. **`cancellation_ratio` is not a well-defined diagnostic** — splitting each exported line in two
   leaves the potential bit-identical and drives it 4.83 → 4,835, and it also moves with `n_starts`
   and with the geometry set. It separates "non-integrable" from "fine", not "faithful" from "unfaithful".
6. **6.83 is right; DESIGN §3.8a's 7.10 is wrong**, along with five other cells of that table.
7. **The population numbers reproduce** (GAFF2 0.1718 / 0.4348 exactly) and the ANI-2x reference
   reproduces to 1e-6 kcal/mol — but §1a quotes the non-integrable `shared` fit; the **shipped** ridge
   export is 0.0345 bits (5.0x, not 7.6x), and §1a states no temperature.
8. **Provenance is better than its disclaimer**: the 48-replica per-replica means are committed and
   every paired statistic recomputes exactly. The one unsupported row is **butane's auto-ridge fit**,
   which has no committed frcmod and no committed data.
