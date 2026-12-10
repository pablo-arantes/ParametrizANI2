# Final re-measurement on the current grids (2026-12-10)

## 1. Scope, and what did not change

The four grid changes of this week left several published claims on records
measured on earlier grid states:

1. the floor became the basis minimum;
2. the A-P1 sidecar fix;
3. branch-consistent `E_MM`;
4. branch-consistent `E_ref` plus multi-start `E_GAFF2`.

On top of those, the CV folds became keyed on the points. This fragment
re-measures, in priority order:

1. **audit item 8**, joint vs separate (§2);
2. **the crossing-point study** behind "12 / 14.5 / 21 points to beat
   default GAFF2" (§3);
3. **the held-out stop gaps**, like for like (audit item 13, §4);
4. **pre-audit item 8, the defaults study** (§5).

Everything else on `branch_consistent_eref.md` §13 is indexed, not re-run, in
`reports/data/SUPERSEDED.md` (§6).

- **Measurement only.** Nothing under `parametrizani2/` changed.
- **No existing record was overwritten.** Every result is a new file,
  `reports/data/remeasure_*.json`, written by a new script in
  `benchmarks/validation/` (`*_current.py`), except that the defaults study
  re-uses `defaults_study.py` unchanged. The old records stay as the
  historical measurements they are, so no test pin moved (§8).
- **The shipped fitter** throughout: `FitSettings()` defaults (greedy search,
  `ridge_auto` on, `cv_tol = 1e-4`, keyed folds), with only `random_state`
  varied over 0-4 and `design_mode` / `angle_source` set by the cell.
  There are two departures:
  - §5's sampled half fixes `random_state = 0`, because
    `defaults_study.py` ran unchanged;
  - §5 also varies `cv_tol`, which is the point of that study.
- **The grids** are the committed ones:
  - butane `1c849d42419e`;
  - 1-butanol `81197380ba6c`;
  - ccssco `7ffd9b5c6b6c`.
- **CPU, `OMP_NUM_THREADS=1`, at most 6 worker processes, every job under
  `caffeinate -i`, fixed seeds.** Commands are in §9.

**Proposed text** for SUMMARY / DESIGN / docs / README is in §7, old -> new
with file:line. None of those files was edited.

## 2. Audit item 8: joint vs separate, both sides with error bars

**Script** `benchmarks/validation/joint_vs_separate_current.py` (new; reuses
`joint_vs_separate.separate_fit`, `joint_vs_separate_relaxed.separate_fit_relaxed`
and `score` unchanged). **Records** `reports/data/remeasure_joint_vs_separate_{butanol,ccssco}.json`.

### 2.1 What was measured

- **Grids:** the current ones (butanol `81197380`, ccssco `7ffd9b5c`). The
  published §3 numbers were on the single-start grids (`2e85575`,
  `grid_n_starts = 1`); `item4r_fair_*` on the first multi-start rebuild
  (butanol `f4db176`, ccssco `6916bfe`).
- **The shipped fitter on both sides, at five CV seeds.** Every fit is
  `FitSettings(random_state=r)`, `r = 0..4`, with only `design_mode` and
  `angle_source` set: greedy search, `ridge_auto` on, keyed folds.
- **Every separate protocol is reported**; none is selected. Fixed slice at
  the grid minimum; relaxed 4-start lowest-`E_ref`; relaxed 4-start in-basin;
  relaxed single-start **from each of the four ETKDG starts** (pooled: its
  sampling spread, 4 starts x 5 seeds = 20 realisations); v1's warm-start chain.
- **Joint side:** 25 random draws of `N` usable nodes x 5 seeds = 125 fits per
  cell, as in item 4r.
- **Two axes.** Equal points, and equal reference optimisations with one grid
  node = 4 constrained ANI-2x optimisations and the joint `N` rounded **down**
  (`floor(calls / 4)`), so the joint side never spends more. For the 4-start
  protocols the two axes are the same `N`; they differ only for single-start
  and the v1 chain (48 calls on butanol -> joint `N = 12`; 54 on ccssco ->
  `N = 13`).
- **Scored on the full grid** (every usable node). The held-out score
  (training nodes excluded) is in the records and gives the same sign in every
  cell; the largest difference is 0.02.
- **Configuration unchanged from item 4r:** index-level `e_mm` and the grid's
  instance list. It is the only one in which the committed relaxed scans'
  `E_MM` (`atom_indices` zeroing) matches the scoring surface.
- **Error bars:** separate side, median (mean +- sd over `random_state`, and
  over starts for single-start); joint side, median [IQR] (sd) over draws x
  seeds. "Joint wins, paired" is the fraction of (joint draw, separate
  realisation) pairs at the same `random_state` where joint is lower.

**A control that this re-measurement needed and the earlier ones did not
have: the reference-data policy.** The current grids' `E_ref` and `E_MM` are
branch-consistent. Each node's minimum was searched from its neighbours'
geometries as well as its own starts. No production run does that
(`branch_consistent_eref.md` §6; `mm_starts` stays `"single"`). The relaxed
scans were computed under the production policy: lowest `E_ref` of the
point's own four starts, then one restrained MM minimisation from that
geometry. So a joint fit on the current grid's values is trained on better
data than the separate side ever had.

The joint side and the fixed slice are therefore fitted twice at the same
nodes:

- on the current grid's values;
- on the values the first multi-start rebuild stored there (butanol
  `f4db176`, ccssco `6916bfe`), which is the production policy.

Both versions are scored on the current grid. The **production-policy rows
are the policy-symmetric comparison.** The current-grid rows put
branch-consistent training data against production-policy scans. They also
undercount the joint side's reference calls, since the neighbour-seeded
re-minimisations are not counted.

The policy is not a small effect. Between `6916bfe` and the current ccssco
grid:

- `E_MM` moved by **1.43 kcal/mol RMS** (centred), at 5,827 of 5,832 nodes;
- `E_ref` moved by 0.18.

On butanol `E_MM` moved by 0.17 and `E_ref` by 0.005.

### 2.2 Results, per cell (full-grid RMSE, kcal/mol)

Verdict rule:

- **"joint wins"** / **"separate wins"** when the median gap and the paired
  win rate (above or below 50%) agree; **"split"** when they disagree. This
  part is in the script and was fixed before the run.
- **"tie"** when |gap| < 0.1 pooled sd. This was added while writing up,
  after the first reading. It relabels five cells, all on ccssco, with gaps of
  0.001-0.045 kcal/mol: the sign rule had called four of them wins and one
  a split. No other cell changes.
- **"(within 2 sd)"** when |gap| < 2 x the pooled sd of the two sides.

#### butanol (GAFF2 bar 0.7126)


`nominal` (full-grid shipped fit 0.2661, range 0.2661-0.2676 over random_state 0-4)

| policy | separate protocol | axis | separate: median (mean ± sd, n) [calls] | joint N [calls] | joint: median [IQR] (sd, n) | gap (sep − joint, medians) | gap / pooled sd | joint wins, paired | verdict |
|---|---|---|---|---|---|---|---|---|---|
| production policy, both sides | fixed slice | both (same N) | 0.5908 (0.5906 ± 0.0026, 5) [188] | 47 [188] | 0.3590 [0.3335-0.3854] (0.0385, 125) | +0.2318 | +6.003 | 100% | joint wins |
| production policy, both sides | relaxed, 4-start lowest E_ref | both (same N) | 0.5112 (0.5109 ± 0.0007, 5) [192] | 48 [192] | 0.3522 [0.3329-0.3886] (0.0433, 125) | +0.1590 | +3.668 | 100% | joint wins |
| production policy, both sides | relaxed, 4-start in-basin | both (same N) | 0.5955 (0.6054 ± 0.0195, 5) [192] | 48 [192] | 0.3522 [0.3329-0.3886] (0.0433, 125) | +0.2433 | +5.118 | 100% | joint wins |
| production policy, both sides | relaxed, single start (4 starts pooled) | equal points | 0.5796 (0.5937 ± 0.0926, 20) [48] | 48 [192] | 0.3522 [0.3329-0.3886] (0.0433, 125) | +0.2274 | +2.225 | 100% | joint wins |
| production policy, both sides | relaxed, single start (4 starts pooled) | equal ref. calls | 0.5796 (0.5937 ± 0.0926, 20) [48] | 12 [48] | 1.3959 [0.8817-1.6791] (0.5383, 125) | -0.8163 | -1.494 | 11% | separate wins (within 2 sd) |
| production policy, both sides | v1 warm-start chain | equal points | 0.5798 (0.5798 ± 0.0000, 5) [48] | 48 [192] | 0.3522 [0.3329-0.3886] (0.0433, 125) | +0.2276 | +5.254 | 100% | joint wins |
| production policy, both sides | v1 warm-start chain | equal ref. calls | 0.5798 (0.5798 ± 0.0000, 5) [48] | 12 [48] | 1.3959 [0.8817-1.6791] (0.5383, 125) | -0.8161 | -1.516 | 10% | separate wins (within 2 sd) |
| current-grid values | fixed slice | both (same N) | 0.5439 (0.5562 ± 0.0193, 5) [188] | 47 [188] | 0.3237 [0.3080-0.3534] (0.0308, 125) | +0.2202 | +6.059 | 100% | joint wins |
| current-grid joint vs production-policy scans | relaxed, 4-start lowest E_ref | both (same N) | 0.5112 (0.5109 ± 0.0007, 5) [192] | 48 [192] | 0.3332 [0.3159-0.3536] (0.0258, 125) | +0.1779 | +6.884 | 100% | joint wins |
| current-grid joint vs production-policy scans | relaxed, 4-start in-basin | both (same N) | 0.5955 (0.6054 ± 0.0195, 5) [192] | 48 [192] | 0.3332 [0.3159-0.3536] (0.0258, 125) | +0.2622 | +8.093 | 100% | joint wins |
| current-grid joint vs production-policy scans | relaxed, single start (4 starts pooled) | equal points | 0.5796 (0.5937 ± 0.0926, 20) [48] | 48 [192] | 0.3332 [0.3159-0.3536] (0.0258, 125) | +0.2464 | +2.564 | 100% | joint wins |
| current-grid joint vs production-policy scans | relaxed, single start (4 starts pooled) | equal ref. calls | 0.5796 (0.5937 ± 0.0926, 20) [48] | 12 [48] | 1.3140 [0.7838-1.6520] (0.8958, 125) | -0.7343 | -0.815 | 13% | separate wins (within 2 sd) |
| current-grid joint vs production-policy scans | v1 warm-start chain | equal points | 0.5798 (0.5798 ± 0.0000, 5) [48] | 48 [192] | 0.3332 [0.3159-0.3536] (0.0258, 125) | +0.2466 | +9.543 | 100% | joint wins |
| current-grid joint vs production-policy scans | v1 warm-start chain | equal ref. calls | 0.5798 (0.5798 ± 0.0000, 5) [48] | 12 [48] | 1.3140 [0.7838-1.6520] (0.8958, 125) | -0.7342 | -0.820 | 12% | separate wins (within 2 sd) |

Fixed slice over 400 slice positions (random_state 0, current-grid values): median 0.4395 [IQR 0.3687-0.4741], best 0.3145, worst 0.5804, beats GAFF2 100%.

`shared` (full-grid shipped fit 0.2321, range 0.2315-0.2330 over random_state 0-4)

| policy | separate protocol | axis | separate: median (mean ± sd, n) [calls] | joint N [calls] | joint: median [IQR] (sd, n) | gap (sep − joint, medians) | gap / pooled sd | joint wins, paired | verdict |
|---|---|---|---|---|---|---|---|---|---|
| production policy, both sides | fixed slice | both (same N) | 0.6781 (0.6802 ± 0.0214, 5) [188] | 47 [188] | 0.3986 [0.3690-0.4479] (0.0644, 125) | +0.2795 | +4.119 | 100% | joint wins |
| production policy, both sides | relaxed, 4-start lowest E_ref | both (same N) | 0.7542 (0.8612 ± 0.2158, 5) [192] | 48 [192] | 0.3901 [0.3538-0.4354] (0.0541, 125) | +0.3642 | +1.637 | 100% | joint wins (within 2 sd) |
| production policy, both sides | relaxed, 4-start in-basin | both (same N) | 0.9066 (0.9254 ± 0.0724, 5) [192] | 48 [192] | 0.3901 [0.3538-0.4354] (0.0541, 125) | +0.5165 | +5.717 | 100% | joint wins |
| production policy, both sides | relaxed, single start (4 starts pooled) | equal points | 0.7473 (0.6954 ± 0.1264, 20) [48] | 48 [192] | 0.3901 [0.3538-0.4354] (0.0541, 125) | +0.3572 | +2.598 | 98% | joint wins |
| production policy, both sides | relaxed, single start (4 starts pooled) | equal ref. calls | 0.7473 (0.6954 ± 0.1264, 20) [48] | 12 [48] | 1.5198 [0.9728-1.8053] (1.9220, 125) | -0.7725 | -0.401 | 14% | separate wins (within 2 sd) |
| production policy, both sides | v1 warm-start chain | equal points | 0.7600 (0.7409 ± 0.0310, 5) [48] | 48 [192] | 0.3901 [0.3538-0.4354] (0.0541, 125) | +0.3699 | +5.939 | 100% | joint wins |
| production policy, both sides | v1 warm-start chain | equal ref. calls | 0.7600 (0.7409 ± 0.0310, 5) [48] | 12 [48] | 1.5198 [0.9728-1.8053] (1.9220, 125) | -0.7598 | -0.395 | 16% | separate wins (within 2 sd) |
| current-grid values | fixed slice | both (same N) | 0.5685 (0.5742 ± 0.0138, 5) [188] | 47 [188] | 0.3426 [0.3229-0.3731] (0.0442, 125) | +0.2259 | +4.882 | 100% | joint wins |
| current-grid joint vs production-policy scans | relaxed, 4-start lowest E_ref | both (same N) | 0.7542 (0.8612 ± 0.2158, 5) [192] | 48 [192] | 0.3514 [0.3274-0.3768] (0.0479, 125) | +0.4028 | +1.822 | 100% | joint wins (within 2 sd) |
| current-grid joint vs production-policy scans | relaxed, 4-start in-basin | both (same N) | 0.9066 (0.9254 ± 0.0724, 5) [192] | 48 [192] | 0.3514 [0.3274-0.3768] (0.0479, 125) | +0.5552 | +6.395 | 100% | joint wins |
| current-grid joint vs production-policy scans | relaxed, single start (4 starts pooled) | equal points | 0.7473 (0.6954 ± 0.1264, 20) [48] | 48 [192] | 0.3514 [0.3274-0.3768] (0.0479, 125) | +0.3958 | +2.928 | 99% | joint wins |
| current-grid joint vs production-policy scans | relaxed, single start (4 starts pooled) | equal ref. calls | 0.7473 (0.6954 ± 0.1264, 20) [48] | 12 [48] | 1.3962 [0.7378-1.7322] (1.1332, 125) | -0.6490 | -0.569 | 21% | separate wins (within 2 sd) |
| current-grid joint vs production-policy scans | v1 warm-start chain | equal points | 0.7600 (0.7409 ± 0.0310, 5) [48] | 48 [192] | 0.3514 [0.3274-0.3768] (0.0479, 125) | +0.4086 | +7.161 | 100% | joint wins |
| current-grid joint vs production-policy scans | v1 warm-start chain | equal ref. calls | 0.7600 (0.7409 ± 0.0310, 5) [48] | 12 [48] | 1.3962 [0.7378-1.7322] (1.1332, 125) | -0.6362 | -0.561 | 26% | separate wins (within 2 sd) |

Fixed slice over 400 slice positions (random_state 0, current-grid values): median 0.5271 [IQR 0.4726-0.6150], best 0.3463, worst 0.9333, beats GAFF2 92%.

#### ccssco (GAFF2 bar 2.2917)


`nominal` (full-grid shipped fit 1.2132, range 1.2132-1.2144 over random_state 0-4)

| policy | separate protocol | axis | separate: median (mean ± sd, n) [calls] | joint N [calls] | joint: median [IQR] (sd, n) | gap (sep − joint, medians) | gap / pooled sd | joint wins, paired | verdict |
|---|---|---|---|---|---|---|---|---|---|
| production policy, both sides | fixed slice | both (same N) | 3.2116 (3.2526 ± 0.1141, 5) [208] | 52 [208] | 2.1087 [1.9250-2.2401] (0.2487, 125) | +1.1028 | +4.030 | 100% | joint wins |
| production policy, both sides | relaxed, 4-start lowest E_ref | both (same N) | 2.7967 (2.8108 ± 0.1019, 5) [216] | 54 [216] | 2.1649 [1.9536-2.3920] (0.3012, 125) | +0.6318 | +1.987 | 98% | joint wins (within 2 sd) |
| production policy, both sides | relaxed, 4-start in-basin | both (same N) | 2.7985 (2.7890 ± 0.0383, 5) [216] | 54 [216] | 2.1649 [1.9536-2.3920] (0.3012, 125) | +0.6336 | +2.087 | 98% | joint wins |
| production policy, both sides | relaxed, single start (4 starts pooled) | equal points | 1.6437 (2.2398 ± 1.1244, 20) [54] | 54 [216] | 2.1649 [1.9536-2.3920] (0.3012, 125) | -0.5212 | -0.448 | 26% | separate wins (within 2 sd) |
| production policy, both sides | relaxed, single start (4 starts pooled) | equal ref. calls | 1.6437 (2.2398 ± 1.1244, 20) [54] | 13 [52] | 4.0157 [3.4001-5.0054] (1.2747, 125) | -2.3721 | -1.396 | 14% | separate wins (within 2 sd) |
| production policy, both sides | v1 warm-start chain | equal points | 4.0144 (4.0212 ± 0.0104, 5) [54] | 54 [216] | 2.1649 [1.9536-2.3920] (0.3012, 125) | +1.8495 | +6.137 | 100% | joint wins |
| production policy, both sides | v1 warm-start chain | equal ref. calls | 4.0144 (4.0212 ± 0.0104, 5) [54] | 13 [52] | 4.0157 [3.4001-5.0054] (1.2747, 125) | -0.0013 | -0.001 | 50% | tie |
| current-grid values | fixed slice | both (same N) | 1.6975 (1.6977 ± 0.0016, 5) [208] | 52 [208] | 1.6964 [1.5658-1.8369] (0.1903, 125) | +0.0011 | +0.006 | 50% | tie |
| current-grid joint vs production-policy scans | relaxed, 4-start lowest E_ref | both (same N) | 2.7967 (2.8108 ± 0.1019, 5) [216] | 54 [216] | 1.6887 [1.5634-1.8334] (0.2237, 125) | +1.1079 | +4.508 | 100% | joint wins |
| current-grid joint vs production-policy scans | relaxed, 4-start in-basin | both (same N) | 2.7985 (2.7890 ± 0.0383, 5) [216] | 54 [216] | 1.6887 [1.5634-1.8334] (0.2237, 125) | +1.1097 | +4.891 | 100% | joint wins |
| current-grid joint vs production-policy scans | relaxed, single start (4 starts pooled) | equal points | 1.6437 (2.2398 ± 1.1244, 20) [54] | 54 [216] | 1.6887 [1.5634-1.8334] (0.2237, 125) | -0.0451 | -0.039 | 49% | tie |
| current-grid joint vs production-policy scans | relaxed, single start (4 starts pooled) | equal ref. calls | 1.6437 (2.2398 ± 1.1244, 20) [54] | 13 [52] | 3.2361 [2.7560-3.8464] (0.8621, 125) | -1.5924 | -1.124 | 20% | separate wins (within 2 sd) |
| current-grid joint vs production-policy scans | v1 warm-start chain | equal points | 4.0144 (4.0212 ± 0.0104, 5) [54] | 54 [216] | 1.6887 [1.5634-1.8334] (0.2237, 125) | +2.3257 | +10.387 | 100% | joint wins |
| current-grid joint vs production-policy scans | v1 warm-start chain | equal ref. calls | 4.0144 (4.0212 ± 0.0104, 5) [54] | 13 [52] | 3.2361 [2.7560-3.8464] (0.8621, 125) | +0.7783 | +0.903 | 78% | joint wins (within 2 sd) |

Fixed slice over 400 slice positions (random_state 0, current-grid values): median 1.8604 [IQR 1.6553-2.3494], best 1.3807, worst 4.6357, beats GAFF2 73%.

`shared` (full-grid shipped fit 1.0439, range 1.0439-1.0443 over random_state 0-4)

| policy | separate protocol | axis | separate: median (mean ± sd, n) [calls] | joint N [calls] | joint: median [IQR] (sd, n) | gap (sep − joint, medians) | gap / pooled sd | joint wins, paired | verdict |
|---|---|---|---|---|---|---|---|---|---|
| production policy, both sides | fixed slice | both (same N) | 3.1421 (3.1067 ± 0.0821, 5) [208] | 52 [208] | 2.1567 [1.9629-2.3365] (0.2958, 125) | +0.9854 | +3.209 | 100% | joint wins |
| production policy, both sides | relaxed, 4-start lowest E_ref | both (same N) | 3.1084 (2.9347 ± 0.2652, 5) [216] | 54 [216] | 2.2011 [1.9166-2.4900] (0.3732, 125) | +0.9073 | +1.982 | 94% | joint wins (within 2 sd) |
| production policy, both sides | relaxed, 4-start in-basin | both (same N) | 2.8911 (2.8521 ± 0.1856, 5) [216] | 54 [216] | 2.2011 [1.9166-2.4900] (0.3732, 125) | +0.6900 | +1.655 | 92% | joint wins (within 2 sd) |
| production policy, both sides | relaxed, single start (4 starts pooled) | equal points | 1.6544 (2.3405 ± 1.2811, 20) [54] | 54 [216] | 2.2011 [1.9166-2.4900] (0.3732, 125) | -0.5467 | -0.410 | 26% | separate wins (within 2 sd) |
| production policy, both sides | relaxed, single start (4 starts pooled) | equal ref. calls | 1.6544 (2.3405 ± 1.2811, 20) [54] | 13 [52] | 4.0463 [3.4322-4.8901] (1.3569, 125) | -2.3919 | -1.282 | 15% | separate wins (within 2 sd) |
| production policy, both sides | v1 warm-start chain | equal points | 4.0486 (4.3142 ± 0.3822, 5) [54] | 54 [216] | 2.2011 [1.9166-2.4900] (0.3732, 125) | +1.8475 | +3.458 | 100% | joint wins |
| production policy, both sides | v1 warm-start chain | equal ref. calls | 4.0486 (4.3142 ± 0.3822, 5) [54] | 13 [52] | 4.0463 [3.4322-4.8901] (1.3569, 125) | +0.0023 | +0.002 | 56% | tie |
| current-grid values | fixed slice | both (same N) | 1.6972 (1.7058 ± 0.0211, 5) [208] | 52 [208] | 1.6728 [1.5593-1.8518] (0.2350, 125) | +0.0244 | +0.103 | 56% | joint wins (within 2 sd) |
| current-grid joint vs production-policy scans | relaxed, 4-start lowest E_ref | both (same N) | 3.1084 (2.9347 ± 0.2652, 5) [216] | 54 [216] | 1.6830 [1.5145-1.8116] (0.2633, 125) | +1.4254 | +3.814 | 99% | joint wins |
| current-grid joint vs production-policy scans | relaxed, 4-start in-basin | both (same N) | 2.8911 (2.8521 ± 0.1856, 5) [216] | 54 [216] | 1.6830 [1.5145-1.8116] (0.2633, 125) | +1.2081 | +3.750 | 99% | joint wins |
| current-grid joint vs production-policy scans | relaxed, single start (4 starts pooled) | equal points | 1.6544 (2.3405 ± 1.2811, 20) [54] | 54 [216] | 1.6830 [1.5145-1.8116] (0.2633, 125) | -0.0286 | -0.022 | 55% | tie |
| current-grid joint vs production-policy scans | relaxed, single start (4 starts pooled) | equal ref. calls | 1.6544 (2.3405 ± 1.2811, 20) [54] | 13 [52] | 3.2432 [2.7695-4.0165] (1.0539, 125) | -1.5887 | -0.958 | 22% | separate wins (within 2 sd) |
| current-grid joint vs production-policy scans | v1 warm-start chain | equal points | 4.0486 (4.3142 ± 0.3822, 5) [54] | 54 [216] | 1.6830 [1.5145-1.8116] (0.2633, 125) | +2.3656 | +5.096 | 100% | joint wins |
| current-grid joint vs production-policy scans | v1 warm-start chain | equal ref. calls | 4.0486 (4.3142 ± 0.3822, 5) [54] | 13 [52] | 3.2432 [2.7695-4.0165] (1.0539, 125) | +0.8054 | +0.718 | 83% | joint wins (within 2 sd) |

Fixed slice over 400 slice positions (random_state 0, current-grid values): median 1.8845 [IQR 1.7094-2.3590], best 1.3810, worst 4.6466, beats GAFF2 74%.

### 2.3 What it says, plainly

**1-butanol (d=2).**

- **Equal points: joint wins every cell**, in both modes and under both
  policies, by +0.16 to +0.56 at 98-100% paired. Two cells are within 2
  pooled sd, both `shared` against relaxed 4-start lowest-`E_ref`: +0.36 at
  1.64 sd (production policy) and +0.40 at 1.82 sd (current values). Both
  are within 2 sd because that protocol's own spread over `random_state` is
  0.22.
- **Equal reference optimisations:** against the 4-start protocols it is the
  same comparison, and joint wins.
- **Against the two one-call-per-point protocols** (single start, v1 chain:
  48 calls, so joint gets 12 points), **separate wins all eight cells**: by
  -0.64 to -0.82, joint winning 10-26% of pairs. Each is within 2 pooled sd,
  because 12-point joint fits scatter widely (sd 0.54-1.92).
- At 12 points only 15-23% of joint draws beat default GAFF2. The separate
  side beats it in 80-100% of realisations in `nominal`; in `shared`, 40% of
  single-start realisations and 20% of v1-chain realisations beat it.

**CH3CH2SSCH2OH (d=3), production policy on both sides (the symmetric
comparison):**

- **Joint wins** at equal points / equal calls against:
  - the fixed slice: +1.10 `nominal` / +0.99 `shared`, 100%;
  - relaxed 4-start lowest-`E_ref`: +0.63 / +0.91, 98% / 94%;
  - relaxed in-basin: +0.63 / +0.69, 98% / 92%;
  - the v1 chain at equal points: +1.85 / +1.85, 100%.
- **Joint loses to the single-start relaxed scan at equal points**: -0.52 /
  -0.55, 26% paired. That is within 2 pooled sd: the single-start protocol
  spans 1.56-4.75 over its four starts. Three starts give about 1.6, and
  start 0 gives 4.1-4.7.
- **At equal reference optimisations:**
  - joint loses to single start: -2.37 / -2.39, 14% / 15%;
  - joint **ties** the v1 chain: -0.001 / +0.002, 50% / 56%.

**CH3CH2SSCH2OH, current-grid values:**

- Joint against the fixed slice: a **tie** in `nominal` (+0.001, 0.006
  pooled sd, 50%). In `shared` it is +0.024 at 0.103 pooled sd and 56%, just
  past the tie threshold, so the rule labels it "joint wins (within 2 sd)".
  Both sides are trained on the same branch-consistent nodes.
- Joint against single start at equal points is a **tie** (-0.045 / -0.029,
  49% / 55%).
- Joint wins the 4-start relaxed protocols and the v1 chain at equal points
  by +1.1 to +2.4.
- At equal reference calls it loses to single start (-1.59, 20-22%) and beats
  the v1 chain (+0.78 / +0.81, 78% / 83%, within 2 sd).

**The reference-data policy moves ccssco more than the method does.**

- Joint: 1.67-1.70 on current values, 2.11-2.20 on production values.
- Fixed slice: 1.70 on current values, 3.14-3.21 on production values.
- Relaxed 4-start lowest-`E_ref`, production policy: 2.80-3.11. It does not
  beat the 2.2917 GAFF2 bar in any realisation.
- Single start: median 1.64-1.65, beats the bar in 75% of realisations.

So on ccssco, which branch the reference and MM sides sit on is worth 0.5-1.5
kcal/mol on either side. Every joint-vs-separate gap there is the same size
or smaller.

**Against what was published (SUMMARY §3, "§3 AND §2 ARE NOW RE-MEASURED"):**

- **"joint − separate at its best +0.047 / +0.791 / +0.142 / +0.088"** was a
  best-of-protocols number on superseded grids. There is no single
  replacement. Per protocol, at equal points under the symmetric policy:
  - butanol: +0.16 to +0.28 `nominal`, +0.28 to +0.52 `shared`;
  - ccssco: +0.63 to +1.85 against every protocol except single start, which
    beats joint by 0.52-0.55.
- **"three decisive cells plus one null; equal reference optimisations"**:
  - against the 4-start protocols, equal calls = equal points, and joint wins
    everywhere except ccssco's single-start cell;
  - against single-start and v1-chain scans (one call per point), joint
    **loses 6 of 8** symmetric-policy cells and ties 2 (ccssco's v1 chain,
    both modes), joint winning at most 56% of pairs.
- **SUMMARY's per-molecule verdict table** (butanol `shared` gap/sd 5.35,
  ccssco 0.05/0.17) compared joint against one protocol. Its butanol 5.35 sd
  is not reproduced:
  - against relaxed 4-start lowest-`E_ref`, butanol `shared` is +0.36 at 1.64
    pooled sd (production policy) and +0.40 at 1.82 sd (current values),
    because that protocol's own spread over `random_state` is 0.22;
  - against the other protocols it is 2.2-5.9 sd.

  ccssco is no longer "unresolved" against the 4-start relaxed scans at the
  symmetric policy: +0.63 / +0.91 at 98% / 94% paired, though still within 2
  pooled sd (1.98-1.99 sd).
- **"in `shared` mode the separate approach breaks outright"** was already
  struck for butanol. On the current grid every butanol separate protocol
  except relaxed in-basin beats GAFF2 in at least one realisation. On ccssco
  only the single-start relaxed scan and the current-grid fixed slice beat it.

**Not measured here (pending):**

- the type-level configuration, which needs the relaxed scans regenerated
  with `atom_types` zeroing and type-level instance angles (ANI-2x compute
  plus harness plumbing);
- relaxed scans built under the branch-consistent policy;
- the auditor's cross-surface test.

## 3. The crossing point: points to beat default GAFF2

**Script** `benchmarks/validation/crossing_current.py` (new). It reuses
`linearity.load_grid`, `gtfit`, `Sampler` and `fitting` unchanged. **Records**
`reports/data/remeasure_crossing_{butane,butanol,ccssco}.json`. Each record
carries:

- the grid sha256 and the `E_MM` field and zeroing;
- the fit settings, the command and the environment;
- every run's full RMSE-vs-`N` curve.

### 3.1 What was measured

**The published definition, unchanged.** A run draws points one at a time
from the sampler, refits after each point from `N = n_min = 4`, and scores
every fit on the full grid against the grid's own GAFF2 bar. The **first
passage** is the first `N` whose fit is below the bar. `n_max` is the
published study's: 36 / 120 / 150.

**What changed from the published study:**

- **The grids.** butane `1c849d42419e`, 1-butanol `81197380ba6c`, ccssco
  `7ffd9b5c6b6c`, against the single-start S0 grids of the published records.
- **The GAFF2 bar.** It is now 0.0697 / 0.7126 / 2.2917:
  - the published records store 0.0705 / 0.7538 / 3.198;
  - the published text quotes 0.069 / 0.762 / 2.677, which matches neither
    (SUPERSEDED.md G5).
- **The fitter.** It is the shipped one, at five CV seeds:
  `FitSettings(random_state=r)`, `r = 0..4`, with greedy search, `ridge_auto`
  on in `shared`, `cv_tol = 1e-4` and keyed folds. The published study ran
  the fitter of 2026-11-24: no `ridge_auto` (it landed 2026-11-25),
  positional folds, `random_state = 0`.
- **20 sampling seeds x 5 CV seeds = 100 runs per cell.** These are 20
  distinct point sequences, each fitted under five fold assignments, so the
  100 are not independent draws. The "per-seed medians" column is the
  20-run median at each `random_state`: the CV-seed spread on its own.
- **A second definition, alongside the first: sustained crossing.** This is
  the first `N` from which every later fit up to `n_max` stays below the bar.
  The audit (D, item 7) showed the curve is noisy enough that the two differ.
- **The design.** Every published cell is reported, plus the shipped design:
  - the published configuration is index-level `E_MM` and the grid's own
    instance list (`index`), in `nominal` and `shared`, with Sobol and
    grid-random sampling;
  - the shipped design is added as `consistent / shared / sobol`:
    type-level `E_MM`, the type-level instance list (`heldout_stopping.Bench`'s
    design, the published floors' design), and the default sampler.

**Censoring is checked, not assumed:**

- "censored at `n_min`" counts runs whose very first fit (`N = 4`) was
  already below the bar;
- "never sustained by `n_max`" counts runs still above the bar at the end.

### 3.2 Results (first passage and sustained, `N` points)

| d | molecule | GAFF2 bar | cell | first passage: median [IQR] (min-max) | per-seed medians (random_state 0-4) | sustained: median [IQR] | never sustained by n_max | first fit already below (censored at n_min) | published record, S0 grid, 20 runs at random_state 0: median [IQR] (min-max) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | butane | 0.0697 | index / nominal / sobol | **12.0** [10.8-13.0] (7-21) | 12.0/11.5/12.0/12.0/12.0 | 14.0 [12.8-18.0] | 0/100 (n_max 36) | 0/100 | 12.0 [10.0-13.2] (8-14) (quoted) |
| 1 | butane | 0.0697 | index / nominal / grid-random | **12.0** [10.0-14.0] (8-20) | 12.0/11.0/11.5/12.5/12.0 | 15.0 [13.0-20.0] | 0/100 (n_max 36) | 0/100 | 12.0 [10.0-13.2] (9-14) |
| 1 | butane | 0.0697 | index / shared / sobol | **12.0** [11.0-13.0] (7-18) | 12.5/12.5/12.0/12.5/12.5 | 15.0 [13.0-18.0] | 0/100 (n_max 36) | 0/100 | 12.0 [11.0-13.2] (8-15) |
| 1 | butane | 0.0697 | index / shared / grid-random | **12.0** [11.0-14.0] (8-20) | 12.5/11.5/12.0/13.0/12.0 | 15.0 [13.0-18.0] | 0/100 (n_max 36) | 0/100 | 13.0 [10.8-14.0] (9-16) |
| 1 | butane | 0.0697 | consistent / shared / sobol | **15.0** [12.8-17.0] (8-24) | 15.0/15.0/15.5/14.5/15.5 | 19.0 [16.0-21.0] | 0/100 (n_max 36) | 0/100 | - |
| 2 | butanol | 0.7126 | index / nominal / sobol | **13.0** [12.0-17.0] (9-24) | 13.0/13.0/13.5/13.5/13.5 | 17.0 [15.0-19.0] | 0/100 (n_max 120) | 0/100 | 14.5 [13.0-18.0] (10-23) (quoted) |
| 2 | butanol | 0.7126 | index / nominal / grid-random | **16.0** [14.0-18.0] (9-27) | 15.0/16.0/15.0/16.0/16.5 | 21.0 [18.0-23.0] | 0/100 (n_max 120) | 0/100 | 17.0 [14.5-18.0] (7-23) |
| 2 | butanol | 0.7126 | index / shared / sobol | **14.0** [12.0-17.0] (9-23) | 14.0/14.0/15.0/13.5/14.5 | 19.0 [16.8-22.0] | 0/100 (n_max 120) | 0/100 | 16.0 [13.0-18.0] (10-24) |
| 2 | butanol | 0.7126 | index / shared / grid-random | **16.5** [15.0-19.0] (10-27) | 16.0/16.5/16.0/16.5/17.0 | 21.5 [19.8-25.0] | 0/100 (n_max 120) | 0/100 | 18.0 [15.8-20.0] (7-23) |
| 2 | butanol | 0.7126 | consistent / shared / sobol | **15.0** [13.0-17.0] (10-23) | 15.0/16.0/13.5/15.0/15.5 | 19.0 [17.0-23.0] | 0/100 (n_max 120) | 0/100 | - |
| 3 | ccssco | 2.2917 | index / nominal / sobol | **16.5** [14.0-22.0] (8-38) | 14.5/18.5/16.0/17.5/17.0 | 28.5 [24.0-33.0] | 0/100 (n_max 150) | 0/100 | 21.0 [18.5-24.5] (11-33) (quoted) |
| 3 | ccssco | 2.2917 | index / nominal / grid-random | **18.5** [13.8-23.0] (7-34) | 19.0/19.5/17.0/18.5/18.5 | 35.0 [30.0-41.0] | 0/100 (n_max 150) | 0/100 | 21.5 [15.8-28.2] (10-38) |
| 3 | ccssco | 2.2917 | index / shared / sobol | **18.0** [14.8-23.0] (8-38) | 17.0/19.5/17.0/19.5/17.5 | 31.5 [26.0-36.0] | 0/100 (n_max 150) | 0/100 | 21.0 [18.5-25.2] (11-33) |
| 3 | ccssco | 2.2917 | index / shared / grid-random | **18.0** [13.0-23.0] (7-37) | 19.0/19.0/17.0/18.5/18.5 | 40.0 [32.0-46.0] | 0/100 (n_max 150) | 0/100 | 22.0 [14.8-27.2] (10-32) |
| 3 | ccssco | 2.2917 | consistent / shared / sobol | **19.0** [14.0-22.0] (8-39) | 19.0/19.0/18.5/19.0/17.5 | 29.5 [25.0-35.2] | 0/100 (n_max 150) | 0/100 | - |

Below `2*d*nmax` (10 / 20 / 30):

| cell | butane: below 10 (first / sustained) | 1-butanol: below 20 | ccssco: below 30 |
|---|---|---|---|
| index / nominal / sobol | 14 / 2 of 100 | 90 / 76 | 94 / 58 |
| index / nominal / grid-random | 15 / 1 | 81 / 39 | 97 / 24 |
| index / shared / sobol | 9 / 1 | 84 / 58 | 89 / 43 |
| index / shared / grid-random | 14 / 0 | 76 / 25 | 97 / 16 |
| consistent / shared / sobol (shipped) | 2 / 0 | 92 / 58 | 91 / 50 |

Cluster-bootstrap 95% intervals of the medians (resampling the 20 point
sequences with their five fits each, 4000 replicates, `default_rng(0)`):

| cell | butane first / sustained | 1-butanol first / sustained | ccssco first / sustained |
|---|---|---|---|
| index / nominal / sobol | 12.0 [11, 13] / 14.0 [14, 16] | 13.0 [12, 16] / 17.0 [16, 18] | 16.5 [15, 20] / 28.5 [26.5, 31] |
| index / nominal / grid-random | 12.0 [11, 13] / 15.0 [14, 17] | 16.0 [15, 18] / 21.0 [19, 22] | 18.5 [15.5, 21] / 35.0 [31.5, 38] |
| index / shared / sobol | 12.0 [11, 13] / 15.0 [13, 16] | 14.0 [13, 17] / 19.0 [17, 21] | 18.0 [16, 21.5] / 31.5 [28, 34] |
| index / shared / grid-random | 12.0 [11, 13] / 15.0 [14, 17] | 16.5 [15, 18] / 21.5 [21, 23] | 18.0 [15, 21] / 40.0 [35, 44] |
| consistent / shared / sobol (shipped) | 15.0 [13, 16] / 19.0 [17, 20] | 15.0 [14, 17] / 19.0 [18, 21] | 19.0 [15, 20] / 29.5 [27, 32] |

Wall time 51 s / 995 s / 1079 s at 6 workers (35 min). No fit failed
(0 NaN in 16,500 + 58,500 + 73,500 fits).

### 3.3 What it says, plainly

**The published cell (`nominal` / Sobol), d = 1 / 2 / 3: 12 / 14.5 / 21
becomes 12.0 / 13.0 / 16.5.**

| d | old | new | 95% CI | sustained |
|---|---|---|---|---|
| 1 | 12 | 12.0 | 11-13 | 14.0 |
| 2 | 14.5 | 13.0 | 12-16 | 17.0 |
| 3 | 21.0 | 16.5 | 15-20 | 28.5 |

- d=1 is unchanged.
- d=2 moved down by 1.5, inside its interval.
- d=3 moved down by 4.5, and the old 21.0 is **outside** the new interval.

This is so even though the GAFF2 bar fell (harder) at d=2 and d=3, from
0.7538 / 3.198 in the old records to 0.7126 / 2.2917 now.

The audit re-measured this on the S1 grids at 12.0 / 13.0 / 31.5. Its d=3
31.5 does not carry over to the current grids either. The branch-consistent
reference side (S3) is what moved d=3. That attribution is by elimination:
this study did not separate the grid change from the fitter change
(`ridge_auto`, keyed folds).

**The shipped design** (type-level `shared`, Sobol) crosses at **15.0 /
15.0 / 19.0**, with sustained crossing at 19.0 / 19.0 / 29.5.

- It is the slowest of the five cells at d=1, by 3 points, and at d=3,
  by 0.5.
- At d=2 it is mid-range.
- The headline cell is still the best of the five at every `d` (tied at
  d=1), as the audit found (D, item 4).

**Censoring.** None of the 1,500 runs:

- **crossed at the first fit** (`N = 4`), so no median is censored from
  below at `n_min`. The smallest first passage is 7 (d=1), 9 (d=2) and 7
  (d=3);
- **was still above the bar at `n_max`**, so no median is censored from
  above, in either definition.

**First passage versus sustained.** The curve is noisy around the bar.

- Between 51% and 98% of runs went back above the bar after their first
  passage.
- The per-run ratio of sustained to first passage has a median of
  1.13-1.30 per cell at d=1 and 1.21-1.25 at d=2. At d=3 it is 1.47-2.07.
- At d=3 the definition therefore matters more than the cell does: 16.5-19.0
  by first passage, 28.5-40.0 sustained.

**Scaling.** By first passage, d=1 -> d=3 is 1.38x in the published cell
and 1.27x in the shipped design. Sustained, it is 2.04x and 1.55x. Linear
would be 3x. The GAFF2 bar is still a different threshold at each `d`
(0.0697 / 0.7126 / 2.2917), so as before this is not a scaling law.

**Against `2*d*nmax`:**

- d=1 first passage is mostly above 10 (14% of runs below in the published
  cell);
- d=2 and d=3 first passage is mostly below 20 / 30 (76-97% of runs);
- sustained crossing is below `2*d*nmax` in 16-76% of runs at d=2 / d=3.

**CV-seed spread on its own.** The per-`random_state` medians span:

- 0.5-1.5 points at d=1;
- 0.5-2.5 points at d=2;
- 1.5-4.0 points at d=3. In the published cell they run 14.5-18.5, so a
  single `random_state` could have reported anything in that range.

**Provenance for d=3 (audit provenance item 11).**
`reports/data/remeasure_crossing_ccssco.json` carries:

- the grid sha256 (`7ffd9b5c6b6c`, 5,832 usable nodes) and the `E_MM` field
  and zeroing (`e_mm`, `atom_indices`);
- the exact `FitSettings`, the command, the environment and the wall time;
- every run's full curve (`N`, RMSE, term count) for all 500 runs.

The record is written by a committed script in the same commit as its
numbers, and it does not predate this write-up.

## 4. Held-out stop gaps, like for like (audit item 13)

**Script** `benchmarks/validation/heldout_stopping_current.py` (new). It
runs the committed harness `heldout_stopping.run_one` unchanged; only the
fitter's settings are set per run. **Records**
`reports/data/remeasure_heldout_{butane,butanol,ccssco}.json`.

### 4.1 What was measured

The published table (SUMMARY §7, limitation 3) gives each held-out stop's
"gap to its floor". Audit item 13 found two problems with it:

- **The gap mixes estimators.** The floor is the basis minimum: full basis,
  ridge off. The stop is the shipped fitter: greedy search, with
  `ridge_auto` on in `shared`.
- **It does not reproduce.** The committed data predate `ridge_auto` by one
  day, so re-running the committed script with the shipped code does not
  give the published table.

On top of that, the table was measured on the S1 grids under the positional
folds.

**Re-measured here:**

- **Runs.** The committed draw sequences (`grid-random`, sampling seeds
  0-19, or 0-7 on ccssco) and the committed `n_max` (36 / 400 / 480).
- **Stopping rule.** The shipped `HeldOutSettings()`: reserve 1/6
  systematic, window 8, tol 0.01, 30 held-out points.
- **Fitter.** `cv_tol = 1e-4`, at `random_state` 0-4.
- **Design.** The published floors' design: type-level `E_MM` with the
  type-level instance list (`heldout_stopping.Bench`).

**Arms**, each scored at its stop on the full grid:

| arm | gap measured against |
|---|---|
| `heldout/shared`, shipped (greedy + `ridge_auto`) | **like for like**: the shipped configuration fitted on the full grid at the same `random_state`; also the full basis with `ridge_auto`, and, **as published**, the basis minimum |
| `heldout/shared`, ridge off (`ridge_auto=False, ridge=0`) | **like for like**: the basis minimum; also the greedy ridge-off full-grid fit |
| `heldout/nominal` | the `nominal` basis minimum; `ridge_auto` never applies in `nominal`, so this is already like for like on the ridge |
| `corr_change/nominal`, the specified rule | the `nominal` basis minimum; run at `random_state` 0 only, for the table's d=2 row |

### 4.2 Results

#### butane (d=1), GAFF2 0.0697; 20 sampling seeds x random_state [0, 1, 2, 3, 4], n_max 36

Full-grid references (random_state 0-4: min-max):

- `basis_minimum_shared`: 0.0039-0.0039
- `basis_minimum_nominal`: 0.0170-0.0170
- `shipped_full_grid_shared`: 0.0153-0.0168
- `shipped_full_grid_shared_ridge`: 0.0000-0.0000
- `full_basis_ridge_auto_shared`: 0.0119-0.0119
- `greedy_ridge_off_full_grid_shared`: 0.0153-0.0168
- `greedy_full_grid_nominal`: 0.0173-0.0173

| arm | fired | stop N median [IQR] | stopped at first eligible N | gap | reference | gap median [IQR] (min, max) | per-seed medians (rs 0-4) |
|---|---|---|---|---|---|---|---|
| heldout/shared (shipped, ridge on) | 0/100 | - | 0 | like_for_like_vs_shipped_full_grid | `shipped_full_grid_shared` | - | - |
| | | | | vs_full_basis_ridge_auto | `full_basis_ridge_auto_shared` | - | - |
| | | | | mixed_vs_basis_minimum_as_published | `basis_minimum_shared` | - | - |
| heldout/shared (ridge off) | 0/100 | - | 0 | like_for_like_vs_basis_minimum | `basis_minimum_shared` | - | - |
| | | | | vs_greedy_ridge_off_full_grid | `greedy_ridge_off_full_grid_shared` | - | - |
| heldout/nominal (ridge never applies) | 0/100 | - | 0 | vs_basis_minimum_nominal | `basis_minimum_nominal` | - | - |
| | | | | vs_greedy_full_grid_nominal | `greedy_full_grid_nominal` | - | - |
| corr_change/nominal (specified rule, random_state 0) | 20/20 | 24 [21-25] | 0 | vs_basis_minimum_nominal | `basis_minimum_nominal` | +0.0017 [+0.0009, +0.0039] (+0.0006, +0.0092) | +0.0017 |
| | | | | vs_greedy_full_grid_nominal | `greedy_full_grid_nominal` | +0.0013 [+0.0005, +0.0036] (+0.0002, +0.0089) | +0.0013 |

#### butanol (d=2), GAFF2 0.7126; 20 sampling seeds x random_state [0, 1, 2, 3, 4], n_max 400

Full-grid references (random_state 0-4: min-max):

- `basis_minimum_shared`: 0.1872-0.1872
- `basis_minimum_nominal`: 0.2777-0.2777
- `shipped_full_grid_shared`: 0.2255-0.2326
- `shipped_full_grid_shared_ridge`: 0.0000-0.0000
- `full_basis_ridge_auto_shared`: 0.2315-0.2315
- `greedy_ridge_off_full_grid_shared`: 0.2051-0.2326
- `greedy_full_grid_nominal`: 0.2779-0.2804

| arm | fired | stop N median [IQR] | stopped at first eligible N | gap | reference | gap median [IQR] (min, max) | per-seed medians (rs 0-4) |
|---|---|---|---|---|---|---|---|
| heldout/shared (shipped, ridge on) | 100/100 | 198 [196-202] | 40 | like_for_like_vs_shipped_full_grid | `shipped_full_grid_shared` | +0.0336 [+0.0269, +0.0431] (+0.0154, +0.0722) | +0.0333 / +0.0408 / +0.0311 / +0.0351 / +0.0337 |
| | | | | vs_full_basis_ridge_auto | `full_basis_ridge_auto_shared` | +0.0307 [+0.0233, +0.0381] (+0.0120, +0.0669) | +0.0282 / +0.0347 / +0.0323 / +0.0298 / +0.0287 |
| | | | | mixed_vs_basis_minimum_as_published | `basis_minimum_shared` | +0.0749 [+0.0675, +0.0824] (+0.0563, +0.1112) | +0.0725 / +0.0790 / +0.0765 / +0.0741 / +0.0729 |
| heldout/shared (ridge off) | 100/100 | 198 [196-202] | 40 | like_for_like_vs_basis_minimum | `basis_minimum_shared` | +0.0739 [+0.0663, +0.0829] (+0.0539, +0.1112) | +0.0720 / +0.0772 / +0.0776 / +0.0747 / +0.0736 |
| | | | | vs_greedy_ridge_off_full_grid | `greedy_ridge_off_full_grid_shared` | +0.0511 [+0.0418, +0.0589] (+0.0154, +0.0903) | +0.0500 / +0.0593 / +0.0322 / +0.0538 / +0.0526 |
| heldout/nominal (ridge never applies) | 100/100 | 196 [196-198] | 73 | vs_basis_minimum_nominal | `basis_minimum_nominal` | +0.0112 [+0.0076, +0.0151] (+0.0047, +0.0214) | +0.0113 / +0.0108 / +0.0126 / +0.0099 / +0.0104 |
| | | | | vs_greedy_full_grid_nominal | `greedy_full_grid_nominal` | +0.0096 [+0.0062, +0.0136] (+0.0034, +0.0213) | +0.0098 / +0.0095 / +0.0100 / +0.0098 / +0.0089 |
| corr_change/nominal (specified rule, random_state 0) | 20/20 | 140 [121-160] | 0 | vs_basis_minimum_nominal | `basis_minimum_nominal` | +0.0145 [+0.0117, +0.0169] (+0.0084, +0.0371) | +0.0145 |
| | | | | vs_greedy_full_grid_nominal | `greedy_full_grid_nominal` | +0.0131 [+0.0102, +0.0154] (+0.0069, +0.0356) | +0.0131 |

#### ccssco (d=3), GAFF2 2.2917; 8 sampling seeds x random_state [0, 1, 2, 3, 4], n_max 480

Full-grid references (random_state 0-4: min-max):

- `basis_minimum_shared`: 1.0055-1.0055
- `basis_minimum_nominal`: 1.2129-1.2129
- `shipped_full_grid_shared`: 1.0439-1.0443
- `shipped_full_grid_shared_ridge`: 0.0001-0.0001
- `full_basis_ridge_auto_shared`: 1.0427-1.0427
- `greedy_ridge_off_full_grid_shared`: 1.0076-1.0082
- `greedy_full_grid_nominal`: 1.2132-1.2148

| arm | fired | stop N median [IQR] | stopped at first eligible N | gap | reference | gap median [IQR] (min, max) | per-seed medians (rs 0-4) |
|---|---|---|---|---|---|---|---|
| heldout/shared (shipped, ridge on) | 40/40 | 223 [207-240] | 10 | like_for_like_vs_shipped_full_grid | `shipped_full_grid_shared` | +0.1534 [+0.1210, +0.1926] (+0.0979, +0.3233) | +0.1568 / +0.1300 / +0.1544 / +0.1534 / +0.1519 |
| | | | | vs_full_basis_ridge_auto | `full_basis_ridge_auto_shared` | +0.1546 [+0.1222, +0.1941] (+0.0992, +0.3245) | +0.1581 / +0.1316 / +0.1556 / +0.1546 / +0.1534 |
| | | | | mixed_vs_basis_minimum_as_published | `basis_minimum_shared` | +0.1918 [+0.1594, +0.2313] (+0.1364, +0.3617) | +0.1953 / +0.1688 / +0.1928 / +0.1918 / +0.1907 |
| heldout/shared (ridge off) | 40/40 | 223 [208-236] | 9 | like_for_like_vs_basis_minimum | `basis_minimum_shared` | +0.1864 [+0.1642, +0.2243] (+0.1422, +0.3414) | +0.1713 / +0.1777 / +0.1947 / +0.2019 / +0.1843 |
| | | | | vs_greedy_ridge_off_full_grid | `greedy_ridge_off_full_grid_shared` | +0.1840 [+0.1620, +0.2218] (+0.1395, +0.3387) | +0.1691 / +0.1751 / +0.1925 / +0.1998 / +0.1816 |
| heldout/nominal (ridge never applies) | 40/40 | 210 [205-230] | 15 | vs_basis_minimum_nominal | `basis_minimum_nominal` | +0.0645 [+0.0458, +0.0958] (+0.0218, +0.1578) | +0.0742 / +0.0815 / +0.0659 / +0.0631 / +0.0488 |
| | | | | vs_greedy_full_grid_nominal | `greedy_full_grid_nominal` | +0.0642 [+0.0455, +0.0953] (+0.0215, +0.1576) | +0.0732 / +0.0796 / +0.0656 / +0.0628 / +0.0485 |
| corr_change/nominal (specified rule, random_state 0) | 2/8 | 454 [454-454] | 0 | vs_basis_minimum_nominal | `basis_minimum_nominal` | +0.0293 [+0.0284, +0.0302] (+0.0275, +0.0310) | +0.0293 |
| | | | | vs_greedy_full_grid_nominal | `greedy_full_grid_nominal` | +0.0283 [+0.0274, +0.0292] (+0.0265, +0.0301) | +0.0283 |

### 4.3 What it says, plainly

**d=1 (butane, 36 nodes).** The held-out rule still **cannot fire** with the
shipped settings. It fired in 0 of 100 runs in every arm, as published: the
grid cannot hold the 30-point reserve plus the window. The specified
correction-change rule fires 20/20 at a median `N = 24` [21-25], landing
+0.0017 from the `nominal` basis minimum. The published value was 17/20 at
31, on the S1 grid.

**d=2 (1-butanol), against the published table:**

| arm | published (S1 grid; floor as of 2026-12-06) | re-measured (current grid, 100 runs) |
|---|---|---|
| held-out, `nominal` | 20/20, N 197, +0.016 | 100/100, N 196 [196-198], **+0.0112** [+0.0076, +0.0151] vs basis minimum |
| held-out, `shared` | 20/20, N 202, +0.071 | 100/100, N 198 [196-202]. **Like for like** vs the shipped full-grid fit: **+0.0336** [+0.0269, +0.0431]. **As published**, vs the basis minimum: +0.0749 [+0.0675, +0.0824] |
| held-out, `shared`, ridge off | — | 100/100, N 198 [196-202]. **Like for like** vs the basis minimum: **+0.0739** [+0.0663, +0.0829]. Vs greedy ridge-off on the full grid: +0.0511 |
| specified rule, `nominal` | 14/20, N 234 [192-326], +0.010 | **20/20**, N **140** [121-160], +0.0145 (`random_state` 0) |

- **The like-for-like gap for the shipped configuration is +0.034**, less
  than half the mixed gap. That mixed gap still reads +0.075, as it did when
  published (+0.071).
  - The audit's like-for-like figure was +0.0236, on the S1 grid with
    positional folds. On the current grid the median at each `random_state`
    runs +0.031 to +0.041, so +0.0236 is below every one of them.
  - **Reading it as one number would be wrong in the other direction too.**
    The like-for-like reference (the shipped full-grid fit) itself moves by
    0.007 over `random_state` (0.2255-0.2326).
- **With the ridge off, the gap to the basis minimum is +0.074.** That is
  the same size as the mixed gap.
  - On butanol, sparse fits stopped by the held-out rule do not engage the
    ridge enough to matter: on- and off-ridge stops land within 0.001 of
    each other in median.
  - On the full grid, `ridge_auto` picks λ = 0 at every `random_state`.
  - What separates the shipped arm from the basis minimum is the greedy
    search, not the ridge. On this grid the greedy ridge-off full-grid fit
    is itself 0.018-0.045 above the basis minimum, depending on
    `random_state`.
- **The specified rule now fires 20/20 at d=2**, against the published
  14/20, and stops earlier (140 against 234). Compared with the held-out
  `nominal` stop, it stops 56 points sooner (140 against 196) and lands
  0.003 further from the floor (+0.0145 against +0.0112).
- **Adaptivity.**
  - In the current runs 73 of 100 `nominal` and 40 of 100 `shared` held-out
    stops are at the first eligible `N`.
  - The published "at `d = 2` six of eight runs stop exactly at `N_min`"
    (SUMMARY.md:1052, DESIGN.md:1493) matches neither this nor its
    own record. `heldout_butanol.json` has 10/20 (`nominal`) and 5/20
    (`shared`) at the first eligible `N`; "of eight" is ccssco's run count.

**d=3 (CH3CH2SSCH2OH), against the published table:**

| arm | published (S1 grid) | re-measured (current grid, 8 point sequences x 5 CV seeds) |
|---|---|---|
| held-out, `nominal` | 8/8, N 216 [213-225], +0.121 | 40/40, N 210 [205-230], **+0.0645** [+0.0458, +0.0958] vs basis minimum |
| held-out, `shared` | 8/8, N 223 [210-230], +0.276 | 40/40, N 223 [207-240]. **Like for like** vs the shipped full-grid fit: **+0.1534** [+0.1210, +0.1926]. **As published**, vs the basis minimum: +0.1918 [+0.1594, +0.2313] |
| held-out, `shared`, ridge off | — | 40/40, N 223 [208-236]. **Like for like** vs the basis minimum: **+0.1864** [+0.1642, +0.2243]. Vs greedy ridge-off on the full grid: +0.1840 |
| specified rule, `nominal` | **0/8** | **2/8**, both at N 454, +0.0293 (`random_state` 0) |

- **The like-for-like gap for the shipped configuration is +0.153.**
  - That is **three times** the audit's +0.0503 (S1 grid, positional
    folds), and the audit's number does not carry over.
  - The reason is the full-grid end: the shipped full-grid fit fell from
    1.6886 on S1 to 1.0439 now. The stops fell by less.
  - Every per-`random_state` median is +0.130 to +0.157. The full range over
    40 runs is +0.098 to +0.323.
- **Like for like, the d=3 `shared` stop is 0.15 kcal/mol short of what the
  same estimator reaches on the full grid.** The mixed gap overstates it by
  0.038, which is the shipped full-grid fit's distance from the basis
  minimum (1.0439 against 1.0055). Almost all of that is the ridge: greedy
  without the ridge reaches 1.0076.
- **With the ridge off, the gap to the basis minimum is +0.186.** On this
  grid the greedy ridge-off full-grid fit is only 0.002-0.003 above the
  basis minimum, so the search costs almost nothing at full `N`. The +0.18
  is the stop itself.
- **`nominal` halved** (+0.121 -> +0.0645) at a similar stop `N` (216 ->
  210).
- **The specified rule now fires at d=3**, 2 of 8 at `random_state` 0, both
  at N 454. "Fires 0/8 at d=3" is no longer true on the current grid,
  though 6 of 8 runs still never fire by 480.
- **Adaptivity at d=3:** 15/40 (`nominal`), 10/40 (`shared`) and 9/40
  (ridge off) stops are at the first eligible `N`. The rest stop later, so
  the rule does adapt at d=3.

**Summary of the like-for-like gaps** (median over runs, IQR):

| | shipped `shared` vs shipped full-grid fit | ridge-off `shared` vs basis minimum | `nominal` vs basis minimum | mixed, as published |
|---|---|---|---|---|
| d=2 | **+0.034** [+0.027, +0.043] | **+0.074** [+0.066, +0.083] | +0.011 [+0.008, +0.015] | +0.075 |
| d=3 | **+0.153** [+0.121, +0.193] | **+0.186** [+0.164, +0.224] | +0.065 [+0.046, +0.096] | +0.192 |

Wall time 54 s / 1079 s / 272 s at 6 workers (23 min).

## 5. Pre-audit item 8: the defaults study (sobol, cv_tol)

**Scripts:**

- `benchmarks/validation/defaults_study.py`, **unchanged**, re-run on the
  current grids;
- `benchmarks/validation/cvtol_floors_current.py` (new), for the
  full-grid half of the `cv_tol` decision.

**Records:**

- `reports/data/remeasure_item8_defaults.json`;
- `remeasure_item8_defaults_decision.json`, written by the script's own
  `--decide`;
- `remeasure_cvtol_floors.json`.

### 5.1 What was measured

- **The study**, as published:
  - 7 study configurations (five molecules, plus the alias-free control on
    the two unseen 30 deg grids);
  - 10 sampling seeds, both design modes, both samplers;
  - `cv_tol` 1e-4 / 0.01 / 0.05, at the published `N` lists;
  - the shipped fitter, now with `ridge_auto` and keyed folds.
- **One limitation.** `defaults_study.py` does not vary `random_state`, so
  the sampled half is at `random_state = 0` only, as before.
  `cvtol_floors_current.py` covers the full-grid half at `random_state`
  0-4.
- **Expected warnings.** The script warns that its hard-coded
  `REFERENCE_FLOORS` (butanol 0.2085, ccssco 1.4986) no longer match. The
  current basis minima are 0.1872 and 1.0055.

### 5.2 sobol vs grid-random

| | published record (S1 grids) | current grids |
|---|---|---|
| cell means favouring `sobol` | 42 / 42 | **41 / 42** (14 / 14 at the shipped `cv_tol = 1e-4`) |
| adverse cell | — | butanol `nominal`, `cv_tol = 0.05`: mean +0.0032, worst point +0.128, not resolved |
| adverse `N` points (of 402 stored) | 43 | 38 |
| resolved adverse `N` points | 0 | 0 |
| `sobol_better_or_equal_in_every_cell` / `..._at_every_N` | True / True | **False** / True |

- The rule, as the script encodes it, has two criteria:
  - the "every cell" criterion now **fails once**, by 0.003 kcal/mol, in a
    cell at a tolerance that does not ship, with no `N` point resolved;
  - the "every `N`" criterion **holds**.
- Taken literally, "better or equal in every case" is no longer met. In
  every resolved comparison, and at the shipped tolerance in every cell,
  `sobol` is still better or equal.
- **This report does not decide whether that changes the default.** It is
  the owner's rule.

### 5.3 cv_tol

**(a) Held-out RMSE at each study's largest `N`** (10-seed mean,
`random_state` 0; the write-up's measure (a)):

- `1e-4` is lower than `0.01` in **17 of 28 cells** (9 of 14 in `shared`),
  exactly equal in 3 and higher in 8.
- The same count on the old record gives 23 of 28 (13 of 14 `shared`), so
  the published "26 of 28" does not reproduce by this count. The old record
  has five cells where `0.01` is lower, by 0.0001-0.0026.
- Current cells where `0.01` is lower by more than 0.01:
  - ccssco `shared` grid-random, −0.022;
  - acetanilide `shared` sobol, −0.015;
  - acetanilide alias-free `shared` sobol, −0.055.
- Current cells where `1e-4` is lower by more than 0.01:
  - acetanilide `shared` grid-random, +0.115;
  - acetanilide alias-free `shared` grid-random, +0.072;
  - butanol `shared`, +0.030 / +0.032;
  - butane `shared` grid-random, +0.010.
- On held-out nodes the picture is **mixed** at one CV seed. It is no
  longer "26 of 28".

**(b) The shipped fit on the full grid** (consistent `shared` design, paired
over `random_state` 0-4; the write-up's measure (b)):

| molecule | basis minimum | `1e-4` (median [range]) | `0.01` | `0.05` | `0.01` − `1e-4`, paired median (range) | published `0.01` cost (S1, before `ridge_auto`) |
|---|---|---|---|---|---|---|
| butane | 0.0039 | 0.0154 [0.0153-0.0168] | 0.0173 | 0.0874 | +0.002 (+0.0005, +0.002) | +0.058 |
| 1-butanol | 0.1872 | 0.2265 [0.2255-0.2326] | 0.2886 | 0.3189 | +0.062 (+0.056, +0.063) | +0.075 |
| ccssco | 1.0055 | 1.0439 [1.0439-1.0443] | 1.0639 | 1.1466 | +0.020 (+0.020, +0.020) | +0.039 |
| acetanilide | 0.2917 | 0.4616 [0.3413-0.5537] | 0.5596 | 0.6122 | **+0.218** (−0.0003, +0.352) | **+0.356** |
| glycol | 0.5991 | 0.6920 [0.6914-0.6923] | 0.7088 | 0.7088 | **+0.017** (+0.017, +0.017) | **+0.054** |

`0.05` costs +0.092 (butanol) and +0.103 (ccssco). The published figures
were +0.177 and +0.182.

**What it says.**

- On the full grid, `1e-4` is better at every `random_state` on every
  molecule, with one tie: acetanilide at one seed, −0.0003. The decision to
  keep `1e-4` still holds on this measure.
- The costs are smaller than published on four of five molecules.
- The two unseen-molecule numbers the decision quoted become **+0.218**
  (acetanilide, which spans 0.000-0.352 over CV seeds) and **+0.017**
  (glycol).
- **Acetanilide's shipped full-grid fit itself spans 0.341-0.554 over
  `random_state`.** That is the largest CV-seed sensitivity in this
  re-measurement, on the smallest unseen grid (144 nodes).

## 6. Everything else on the §13 list: indexed, not re-run

**`reports/data/SUPERSEDED.md`** is the index. It has three parts.

1. **The four grid states**, identified by the sha256 of each grid file and
   the commit that wrote it:
   - S0, single-start;
   - S1, the multi-start rebuild;
   - S2, branch-consistent `E_MM`;
   - S3, the current state: branch-consistent `E_ref` plus multi-start
     `E_GAFF2`.

   It also lists the four non-grid changes that move the same numbers.

2. **Every stale record's state.** It says which state each record was
   measured on and how that was established: by the sha256 the record
   carries, or, where it carries none, by the commit that last wrote it. It
   also says whether this re-measurement replaced the record.

3. **Every published sentence that cites a stale record**, by `file:line`
   in README, SUMMARY, DESIGN and docs at `audit` cb51f72. These are grouped
   into G1-G13:

   | group | records | citations |
   |---|---|---|
   | G1 | item 8 defaults | 17 |
   | G2 | held-out | 12 |
   | G3 | stopping | 6 |
   | G4 | convergence | 17 |
   | G5 | linearity | 20 |
   | G6 | end-to-end | 4 |
   | G7 | joint vs separate | 23 |
   | G8 | relaxed scans | 7, all also in G7 |
   | G9 | `mm_mode` | 3 |
   | G10 | A-P1 sidecar | 11 |
   | G11 | hysteresis | 4 |
   | G12 | reference branch check | 0 |
   | G13 | unseen grids | 0 |

   I spot-checked 14 of those line references against the files, and all
   14 were exact.

**Published numbers that do not match the record they cite.** The index
found these and lists them; it does not fix them:

- **The GAFF2 bar.** docs/index.md:43 and SUMMARY.md:774 give
  0.069 / 0.762 / 2.677. The linearity records store 0.0705 / 0.7538 / 3.198.
  The current grids give 0.0697 / 0.7126 / 2.2917.
- **The `sobol` "28".** DESIGN.md:1416, docs/sampling.md:156 and
  docs/index.md:46 give 28 points within 0.1 of the full-grid fit.
  `convergence_summary.json` stores 26.
- **The d=3 selectability values.** SUMMARY.md:788-789 gives 39 / 64.
  These are not in `linearity_ccssco.json`; they appear only in
  `reports/changes/item3_linearity.md`.
- **The hysteresis numbers.**
  - docs/quickstart.md:195-196 calls 0.005 / 0.472 / 2.144 "GAFF2
    baselines". They are the hysteresis record's reference-error RMS.
  - SUMMARY.md:164-165 gives 1.47e-04 and 1.023 / 2.069. Neither is in
    `hysteresis_rebuilt_grids.json`.
- **The Phase-1 five-seed stopping table.** DESIGN.md:1414-1450,
  docs/sampling.md:146-188, docs/limitations.md:86-91 and
  docs/quickstart.md:57-59 give 234 / 126 / 94 / 132 and the term-switch
  counts. No committed record backs them.
- **The default sampling mode.** docs/api/sampling.md:3 still calls
  `grid-random` "the default".
- **"6 of 8 runs stop exactly at `N_min`" at d=2.** SUMMARY.md:1052 and
  DESIGN.md:1493 say this. `heldout_butanol.json` has 20 runs, with 10
  (`nominal`) and 5 (`shared`) stopping at the first eligible `N`. This one
  was found during the re-measurement (§4), not by the index.

**Not re-run, and why.** None of these feeds a headline number that this
re-measurement replaces, and each stays a dated historical record:

- stopping, convergence, end-to-end, `mm_mode`, A-P1 sidecar, hysteresis,
  reference branch check and unseen grids;
- `item8_defaults_row_order.json`, which measured a row-order lottery that
  the keyed folds removed.

Re-running them was not in this budget. The proposed text in §7 labels each
citation with its grid state instead of replacing its number.

## 7. Proposed text for the owner of SUMMARY / DESIGN / README / docs

None of these files was edited.

- **Line numbers** are at `audit` cb51f72.
- **Each item** gives the location, the old text (quoted or abbreviated) and
  the new text.
- **The lettered groups:**
  - A: crossing point (§3);
  - B: joint vs separate (§2);
  - C: held-out gaps (§4);
  - D: defaults (§5);
  - E: labels for groups that were not re-measured, plus the factual fixes
    the index found.
- **Where a sentence is only being labelled,** the label sits in E. The
  sentence is not repeated.

### 7.A Crossing point (§3)

Source: §3 and `reports/data/remeasure_crossing_{butane,butanol,ccssco}.json`.

The proposal does not pick a cell for the headline. It gives two cells:

- the published one (`nominal` / Sobol), so readers can follow the change;
- the shipped design (type-level `shared` / Sobol), because that is what a
  user gets.

It also gives two definitions, first passage and sustained.

**A1. README.md:11-14.**

Old: "Sampled sparsely, with an analytic refit after every new point, the fit
beat default GAFF2 on the full reference surface at a median of 12, 14.5 and
21 points for `d` = 1, 2 and 3 (one molecule at each `d`; the GAFF2 bar is
different at each, so this is not a scaling law)."

New:

> Sampled sparsely, with an analytic refit after every new point, the fit
> first beat default GAFF2 on the full reference surface at a median of 12,
> 13 and 16.5 points for `d` = 1, 2 and 3. With the shipped `shared` design
> the medians are 15, 15 and 19. Staying below GAFF2 from then on takes 14,
> 17 and 28.5 points (19, 19 and 29.5 shipped).
>
> One molecule at each `d`, 100 runs each. The GAFF2 bar is different at
> each `d`, so this is not a scaling law.

**A2. docs/index.md:39-45.**

Old: "a median of **12, 14.5 and 21 points** ... the GAFF2 bar is a different
threshold at each `d` (0.069 / 0.762 / 2.677 kcal/mol)."

New:

> a median of **12, 13 and 16.5 points** for `d` = 1, 2 and 3 (first
> passage, `nominal` design; **15, 15 and 19** in the shipped `shared`
> design; 14 / 17 / 28.5 to stay below it), one molecule at each `d` ...
> the GAFF2 bar is a different threshold at each `d` (0.0697 / 0.7126 /
> 2.2917 kcal/mol).

The rest of the paragraph is unchanged. Its "34 / 28 points" and "234" are
G4 / G3 and get the E label; "28" becomes 26 (E, fix 2).

**A3. reports/SUMMARY.md:728 (§2 table, "points to beat default GAFF2" row).**

Old: "median **12** (IQR 10–13, min 8) | median **14.5** (IQR 13–18, min 10)
| median **21.0** (IQR 18.5–24.5, min 11)"

New, as two rows:

> | **points to beat default GAFF2**, first passage (`nominal` / Sobol; shipped `shared` design in brackets) | median **12** (IQR 10.8–13, min 7) [15] | median **13** (IQR 12–17, min 9) [15] | median **16.5** (IQR 14–22, min 8) [19] |
> | … sustained (below the bar at every later `N`) | 14 [19] | 17 [19] | 28.5 [29.5] |

**A4. reports/SUMMARY.md:731-734 (the caveat under the table).**

Old: "*The crossing-point row is measured on the **superseded** grids, with
`n_min = 4` ... it has not been redone on the rebuilt grids. The
match-the-floor row is from Phase 3, also on the superseded grids.*"

New:

> *The crossing rows are re-measured on the current grids (2026-12-10).
> They use the shipped fitter at five CV seeds x 20 point sequences, from
> `n_min = 4`, which is 2.5x to 7.5x below the `2*d*nmax` "hard minimum".
> No run crossed at `N = 4` and none was still above the bar at `n_max`, so
> neither definition is censored. The GAFF2 bar is 0.0697 / 0.7126 /
> 2.2917.*
>
> *The match-the-floor row is from Phase 3, on the single-start grids, and
> has not been redone.*
>
> *See `reports/changes/final_remeasurement.md` §3.*

**A5. reports/SUMMARY.md:737-759 (the audit D 3/4/5 correction and the four-cell table).**

Keep it as the history of the published cell. After line 759, add:

> **Re-measured 2026-12-10, first passage, all four cells (current
> grids):**
>
> | 1-butanol, `gaff` | Sobol | grid-random |
> |---|---|---|
> | `nominal` | **13.0** | 16.0 |
> | `shared` (index-level) | 14.0 | 16.5 |
> | `shared`, the shipped type-level design | 15.0 | — |
>
> At d=1 the four index-level cells all give 12.0, and the shipped design
> gives 15.0. At d=3 the cells give 16.5 / 18.5 / 18.0 / 18.0, and the
> shipped design gives 19.0. The quoted cell is still the best, or tied
> best, at every `d`.
>
> The `n123` reduced-basis cells (13.0 / 20.5) were not re-measured.

**A6. reports/SUMMARY.md:761-776 ("Linear in d" — withdrawn).**

Old, point 1: "... With the d=3 cell recovered the statement has its third
point: **12 / 14.5 / 21.0**, i.e. **1.21x then 1.45x**, against 2x for
linear. Still sublinear, and now on three points rather than two."

New, point 1 (after "... (14.5 vs 20)."):

> On the current grids the three points are **12 / 13 / 16.5** by first
> passage, 1.38x from d=1 to d=3 against 3x for linear. Sustained, they are
> 14 / 17 / 28.5, which is 2.04x. In the shipped design they are 15 / 15 /
> 19 (1.27x) and, sustained, 19 / 19 / 29.5 (1.55x).
>
> First passage is below `2*d*nmax` in 14% of runs at d=1, 90% at d=2 and
> 94% at d=3 (`nominal` / Sobol).

Old, point 2: "... a *different threshold at each d*: 0.069 / 0.762 /
2.677 kcal/mol."

New, point 2: "... 0.0697 / 0.7126 / 2.2917 kcal/mol on the current grids."

**A7. reports/SUMMARY.md:778-794 (`2*d*nmax` selectability table).**

Not re-measured. The audit (D, item 6) showed these values are a
closed-form function of the column count and the fold count, so the grid
change cannot move them. No label is needed. E, fix 5 covers the d=3 39 / 64
provenance.

**A8. DESIGN.md:9-10 ("the point count is **linear in `d` only to beat the default force field**").**

New:

> the point count to beat the default force field is sublinear in `d` on
> the three molecules measured: 12 / 13 / 16.5 by first passage, 14 / 17 /
> 28.5 sustained (re-measured 2026-12-10).

The rest of the line ("matching the full-grid fit is superlinear ...") is
G4 and gets the E label.

**A9. docs/limitations.md:73-74 and docs/sampling.md:155** ("median `N = 14.5` over 20 runs (IQR 13-18 ...)").

New: "median `N = 13` (IQR 12-17, range 9-24) over 100 runs (20 point
sequences x 5 CV seeds), first passage; 17 sustained; 15 in the shipped
`shared` design."

**A10. docs/limitations.md:82-84** ("Re-measured from `N = 4` the crossing is below `2*d*nmax` in 18 of 20 runs.").

New: "Re-measured from `N = 4` on the current grids, the crossing is below
`2*d*nmax` in 90 of 100 runs (first passage) and 76 of 100 (sustained)."

**A11. docs/sampling.md:17-29 (the warning box).**

Old: "... a median of **12 (`d=1`), 14.5 (`d=2`) and 21 (`d=3`)** —
**sublinear, 1.75x from `d=1` to `d=3`** — and below `2*d*nmax` in 18/20 runs
at `d=2` and 17/20 at `d=3`. At `d=1` the median 12 is *above* its
`2*d*nmax` of 10."

New:

> Re-measured from the genuine floor of `N = 4` on the current grids (100
> runs per cell: 20 point sequences x 5 CV seeds), the fit first beats
> default GAFF2 at a median of **12 (`d=1`), 13 (`d=2`) and 16.5 (`d=3`)**,
> which is **sublinear, 1.38x from `d=1` to `d=3`**. Staying below the bar
> takes 14 / 17 / 28.5, which is 2.04x. In the shipped `shared` design the
> numbers are 15 / 15 / 19 and 19 / 19 / 29.5.
>
> First passage is below `2*d*nmax` in 90 of 100 runs at `d=2` and 94 at
> `d=3`. At `d=1` the median 12 is *above* its `2*d*nmax` of 10.

**A12. docs/quickstart.md:305-312** ("That study cannot reproduce the 12 / 14.5 / 21 headline ... the superseded grids").

New: "...cannot reproduce the 12 / 13 / 16.5 headline ... The headline
medians come from `benchmarks/validation/crossing_current.py`. It starts at
`n_min = 4`; read the conditions in `reports/SUMMARY.md` section 2 (`nominal`
or shipped `shared` design, Sobol, current grids) before comparing a number
with them."

**A13. docs/quickstart.md:74 (example CLI output "beat default GAFF2 at a median of 14.5 points at d=2") — needs a code change outside both our scopes.**

That line is printed by `parametrizani2/cli.py:1510` from
`MEASURED_CROSSING_MEDIAN = {1: 12.0, 2: 14.5, 3: 21.0}` (cli.py:1122). The
pins on it are:

- **`tests/test_cli_backend_names.py:223-233`** pins it to the old
  `linearity_*.json` records;
- **`tests/test_notebook_api.py:594`** requires the notebook to contain
  "12, 14.5 and 21".

So changing the README / docs headline without those three would leave the
CLI banner and the notebook as a third set of numbers. That is exactly
what the test's docstring warns against.

Proposed, for the owner of `parametrizani2/`:

- set `MEASURED_CROSSING_MEDIAN = {1: 12.0, 2: 13.0, 3: 16.5}`, citing
  `remeasure_crossing_*.json`, or the shipped-design `{1: 15.0, 2: 15.0,
  3: 19.0}`;
- repoint the test at the new records;
- update the notebook string and its test together.

I changed none of these.

### 7.B Joint vs separate (audit item 8)

Source for every number: §2 and `reports/data/remeasure_joint_vs_separate_{butanol,ccssco}.json`.
"Equal points" and "equal reference optimisations" are as defined in §2.1.

**B1. reports/SUMMARY.md:798-821 (§3 "Joint versus separate, both versions": table and the two paragraphs under it).**

Old: the table "joint − fixed-slice separate +0.104 / +1.835 / +0.748 / +1.664;
joint − separate at its best +0.047 / +0.791 / +0.142 / +0.088; win rate 80% /
100% / 90% / 75%", then "butanol `nominal` is a tie: gap +0.0195 ... three
decisive cells plus one null result", then "Two claims struck outright ...
3.267 vs 3.198 ... 2.661 ... 1.322 ... 2.659 ... within 0.088".

New:

> The Phase 3 comparison used **fixed slices** of the `d`-dimensional grid,
> with the other torsions pinned. That is a strawman, and it **is not what v1
> does**: v1 relaxes them. Below are both, re-measured on the current grids
> (2026-12-10) with the shipped fitter on both sides, at five CV seeds
> (`random_state` 0-4).
>
> - Every separate protocol is reported; none is selected as "best".
> - The separate side carries its own spread: over `random_state`, and for
>   single start over the four starts as well.
> - Both sides use the production reference policy (each point's lowest
>   `E_ref` over its own four starts).
> - Everything is scored on the full grid.
>
> Equal points, joint (25 draws x 5 seeds) − separate, medians, with the
> paired joint win rate:
>
> | separate protocol | butanol `nominal` | butanol `shared` | ccssco `nominal` | ccssco `shared` |
> |---|---|---|---|---|
> | fixed slice | +0.23 (100%) | +0.28 (100%) | +1.10 (100%) | +0.99 (100%) |
> | relaxed, 4-start lowest `E_ref` | +0.16 (100%) | +0.36 (100%)\* | +0.63 (98%)\* | +0.91 (94%)\* |
> | relaxed, 4-start in-basin | +0.24 (100%) | +0.52 (100%) | +0.63 (98%) | +0.69 (92%)\* |
> | relaxed, single start (4 starts pooled) | +0.23 (100%) | +0.36 (98%) | **−0.52 (26%)**\* | **−0.55 (26%)**\* |
> | v1 warm-start chain | +0.23 (100%) | +0.37 (100%) | +1.85 (100%) | +1.85 (100%) |
>
> \* within 2 pooled sd.
>
> On the **primary cost axis, equal reference optimisations**, the 4-start
> protocols give the same comparison as above (one grid node is four
> optimisations). It differs only against the two protocols that spend one
> optimisation per point:
>
> - there the joint side gets 12 points (butanol) or 13 (ccssco), and it
>   **loses 6 of 8 cells and ties 2**;
> - butanol, single start and v1 chain: −0.76 to −0.82, joint winning 10-16%
>   of pairs;
> - ccssco, single start: −2.37 / −2.39, 14-15%;
> - ccssco, v1 chain: **tie** (−0.001 / +0.002).
>
> Every one of those eight cells is within 2 pooled sd, because 12- and
> 13-point joint fits scatter by 0.5-1.9 kcal/mol.
>
> **So: joint wins at equal points against every protocol except ccssco's
> single-start relaxed scan, and loses or ties at equal reference
> optimisations against the one-call-per-point protocols.**
>
> The two claims struck before stay struck:
>
> - "At d=3 the separate fit is worse than doing nothing" holds for the
>   production-policy fixed slice (3.21 / 3.14 against the 2.29 GAFF2 bar). It
>   is false for the single-start relaxed scan (median 1.64 / 1.65, beating
>   GAFF2 in 75% of realisations).
> - "In `shared` mode the separate approach breaks outright" fails on both
>   molecules. On butanol every separate protocol except relaxed in-basin
>   beats GAFF2 in at least one realisation. On ccssco the single-start scan
>   beats it.
>
> **Which branch the reference data sit on moves ccssco more than the method
> does.** On the current grid's branch-consistent values, the joint fit and
> the fixed slice at the same 52 nodes **tie** (1.70 against 1.70). Both are
> trained on data no production run produces. See
> `reports/changes/final_remeasurement.md` §2.

**B2. reports/SUMMARY.md:823-824.**

Old: "*All numbers in this section are on the **superseded** grids and were not redone on the rebuilt ones.*"

New:

> *Re-measured on the current grids, 2026-12-10
> (`reports/changes/final_remeasurement.md` §2). Not re-measured: the
> type-level configuration (it needs relaxed scans with `atom_types`
> zeroing), and relaxed scans under the branch-consistent policy.*

**B3. reports/SUMMARY.md:435-458 (the "verdict, measured per molecule" table and the two bullets).**

Old: "1-butanol | shared | +0.6346 | 0.1193 | 5.35 ... ccssco | nominal | +0.1439
| 0.8662 | 0.17 ... **1-butanol's joint advantage is real** - 5.35 sd ...
**ccssco's is not resolved** - 0.05 and 0.17 sd."

New: keep the table as the audit-era measurement and add after line 458:

> **Re-measured 2026-12-10 on the current grids** (both sides at five CV
> seeds, every protocol reported; `final_remeasurement.md` §2). The verdict
> is still per molecule, but not the one above.
>
> - **1-butanol:** joint wins every equal-points cell, +0.16 to +0.52 at
>   98-100% paired. Against relaxed 4-start lowest-`E_ref` in `shared` it is
>   +0.36 at **1.64** pooled sd, not 5.35, because that protocol's own spread
>   over `random_state` is 0.22.
> - **ccssco:** no longer "unresolved" against the 4-start relaxed scans,
>   +0.63 / +0.91 at 98% / 94% paired, though within 2 pooled sd. It **loses**
>   to the single-start relaxed scan, −0.52 / −0.55 at 26%.
> - **Both molecules lose** at equal reference optimisations against
>   single-start scans.

**B4. reports/SUMMARY.md:460-467 (start 0 is the worst of four on ccssco).**

No change to the finding. Add:

> On the current grids, single start is reported pooled over all four starts
> and five CV seeds. Start 0 is still the outlier on ccssco (4.13 / 4.75,
> against about 1.6 for the other three), and it now pulls the pooled mean
> (2.24) away from the median (1.64).

**B5. reports/SUMMARY.md:490-494.**

Old: "So §2 and §3 of this document - the point counts and the whole
joint-vs-separate comparison ... - have not been re-measured against the rebuilt
grids. Read them as provisional."

New:

> §2's crossing row and §3's joint-vs-separate comparison were re-measured on
> the current grids on 2026-12-10 (`reports/changes/final_remeasurement.md`
> §2-§3).
>
> Still on superseded grids: §2's "match the full-grid fit" row and §1's
> coupling/coverage decomposition. `reports/data/SUPERSEDED.md` lists every
> record still in that state.

**B6. reports/SUMMARY.md:398 (table row "`shared` mode dominates by +0.676 to +4.499").**

Old (right column): "the rerun `shared` cells span **-0.81 to +0.84**"

New (right column):

> audit rerun: -0.81 to +0.84. Current grids, equal points: +0.28 to +0.52
> (butanol), −0.55 to +1.85 (ccssco). Equal reference optimisations against
> single-start / v1-chain scans: −0.77 / −0.76 (butanol), −2.39 / +0.002
> (ccssco).

**B7. reports/SUMMARY.md:702-703 and DESIGN.md:81-83 ("in `shared` mode, the shipped default, it dominates by +0.676 to +4.499").**

New:

> in `shared` mode, the shipped default, it wins at equal points against
> every separate protocol except ccssco's single-start relaxed scan (+0.28 to
> +1.85; −0.55 there), on the current grids
> (`reports/changes/final_remeasurement.md` §2).

**B8. reports/SUMMARY.md:688-700 and DESIGN.md:61-74 (coupling −0.006 to −0.169, coverage +0.109 to +0.766, condition number 7–14).**

**Not re-measured.** Append:

> *(Measured on the single-start grids, 2026-11-23; not redone on the current
> grids. See `reports/data/SUPERSEDED.md` G7.)*

**B9. reports/SUMMARY.md:714-717 and DESIGN.md:95-98 (the pre-registered prediction).**

Old: "**This has not been rechecked on the rebuilt grids.**"

New:

> **Still not rechecked.** The 2026-12-10 re-measurement covered the
> joint-vs-separate totals, not the coupling/coverage decomposition.

**B10. DESIGN.md:7-9 ("beats `d` separate 1-D scans at equal cost (95-100% of draws, both molecules, both design modes)").**

New:

> simultaneous sparse-sampled n-D fitting works. At equal points it beats
> every separate protocol on 1-butanol and every protocol except a
> single-start relaxed scan on CH3CH2SSCH2OH. At equal reference
> optimisations it loses or ties against scans that spend one optimisation
> per point (re-measured 2026-12-10, `reports/changes/final_remeasurement.md`
> §2).

**B11. reports/SUMMARY.md:1131-1134 (limitation 5).**

Old: "The joint-versus-separate and crossing-point numbers (§2, §3) were not
redone on the rebuilt grids. They are internally consistent on the superseded
ones ... provisional."

New:

> **The joint-versus-separate and crossing-point numbers (§2, §3) were
> re-measured on the current grids on 2026-12-10**
> (`reports/changes/final_remeasurement.md`).
>
> - The joint-vs-separate structure changed: joint loses at equal reference
>   optimisations against one-call-per-point scans.
> - The crossing medians: see §2.
> - The "match the full-grid fit" row and the coupling/coverage
>   decomposition are still on superseded grids (`reports/data/SUPERSEDED.md`).

### 7.C Held-out stop gaps (§4)

Source: §4 and `reports/data/remeasure_heldout_{butane,butanol,ccssco}.json`.

**C1. reports/SUMMARY.md:1021-1034 (limitation 3, its opening sentence and the table).**

Old: "fires **8/8 at d=3**, where the specified correction-change rule fires
**0/8**", followed by the table: "d=3 specified 0/8; d=3 held-out `nominal`
8/8 216 [213–225] +0.121; `shared` 8/8 223 [210–230] +0.276; d=2 specified
14/20 234 [192–326] +0.010; d=2 held-out `nominal` 20/20 197 [196–198]
+0.016; d=1 0/20".

New, re-measured 2026-12-10 on the current grids. Each cell is 100 runs
at d=1 and d=2 (20 point sequences x 5 CV seeds) and 40 at d=3:

> fires **40/40 at d=3**, where the specified correction-change rule fires
> **2/8** (at `N` = 454, against a 480 cap):
>
> | | fires | stop N, median [IQR] | gap, like for like |
> |---|---|---|---|
> | d=3, specified rule (`random_state` 0) | **2/8** | 454 | +0.029 to the `nominal` basis minimum |
> | d=3, held-out (`nominal`) | **40/40** | 210 [205–230] | +0.065 to the `nominal` basis minimum |
> | d=3, held-out (`shared`, shipped) | **40/40** | 223 [207–240] | **+0.153** to the shipped full-grid fit (+0.192 to the basis minimum) |
> | d=2, specified rule (`random_state` 0) | **20/20** | 140 [121–160] | +0.015 |
> | d=2, held-out (`nominal`) | **100/100** | 196 [196–198] | +0.011 |
> | d=2, held-out (`shared`, shipped) | **100/100** | 198 [196–202] | **+0.034** to the shipped full-grid fit (+0.075 to the basis minimum) |
> | d=1, held-out, shipped settings | **0/100** | cannot fire on a 36-node grid | — |

**C2. reports/SUMMARY.md:1036-1042** (the italic note "Every gap in that column is **larger** than the version published before 2026-12-06 ...").

Replace with:

> *Gaps are like for like (audit item 13). A shipped-configuration stop is
> measured against the shipped configuration fitted on every node at the
> same `random_state`. A `nominal` stop is measured against the `nominal`
> basis minimum: `ridge_auto` never applies in `nominal`, so that is like
> for like as well.*
>
> *The mixed "gap to the basis minimum", the convention before, is given in
> brackets. With the ridge off, a `shared` stop lands +0.074 (d=2) and
> +0.186 (d=3) from the basis minimum.*
>
> *`reports/changes/final_remeasurement.md` §4.*

**C3. reports/SUMMARY.md:1050-1057** ("`N_min` ... (196 at d=2, 204 at d=3), and at d=2 **6 of 8 runs stop exactly at `N_min`** ... And the d=3 gap of +0.121 sits *at* the ~0.1248 ... reference noise floor").

New:

> ... (196 at d=2, 204 at d=3). At the first `N` they are allowed to stop:
>
> - at d=2, 73 of 100 `nominal` and 40 of 100 `shared` stops;
> - at d=3, 15 of 40 and 10 of 40.
>
> The rule adapts at d=3 and mostly does not at d=2. The earlier "6 of 8 at
> d=2" did not match its own record, which had 10/20 and 5/20.
>
> The d=3 `nominal` gap is now +0.065.

The noise-floor comparison needs the current d=3 mirror-symmetry RMS. This
re-measurement did not compute it, so that half-sentence should be dropped
or re-sourced.

**C4. reports/SUMMARY.md:1059-1062** ("Measured properly on the rebuilt grid it fires **14 of 20** times with stop-N ranging 114–396. The rebuild did not rescue it.").

New:

> On the current grid it fires **20 of 20** times at d=2 (stop-N 140
> [121–160]) and **2 of 8** at d=3 (both at 454). It is better than on the
> S1 grid, but at d=3 it still fails to fire in 6 of 8 runs inside a
> 480-point budget.

**C5. DESIGN.md:1485-1496** ("*It fires at every `d`*: **8/8 at `d = 3`** (stop N 216/223 ..., gaps +0.120/+0.274 ...), **20/20 at `d = 2`** (197/202, +0.014/+0.071) ... at `d = 2` six of eight runs stop at the first N ... The `d = 3` `nominal` gap of +0.120").

New:

> *It fires at every `d` it can*:
>
> - **40/40 at `d = 3`**: stop N 210/223 `nominal`/`shared`; like-for-like
>   gaps +0.065/+0.153;
> - **100/100 at `d = 2`**: 196/198; +0.011/+0.034;
> - on the current grids, at five CV seeds.
>
> At `d = 2`, 73% (`nominal`) and 40% (`shared`) of stops are at the first
> eligible `N`. At `d = 3`, 38% and 25% are. (Re-measured 2026-12-10,
> `reports/changes/final_remeasurement.md` §4.)

**C6. DESIGN.md:1464-1471** ("it fires **14/20**, not 10/10, at median N = 234 with a range of 114-396 ... (17/20, median N = 31 ...").

New:

> On the current grids the specified rule fires 20/20 at `d = 2` (median N
> 140), 2/8 at `d = 3` (N 454) and 20/20 at `d = 1` (median N 24 of 36,
> +0.002 from the floor).

**C7. reports/SUMMARY.md:1127-1130** ("the cost of stopping on the `nominal` model is now **+0.0407** ... 4.7x thinner ... +0.0977").

This is G3 (stopping, S0 grid): label it, per E. For comparison, the
held-out `nominal` stop on the current grid lands +0.011 (d=2) and +0.065
(d=3) from its floor.

**C8. reports/SUMMARY.md:1064-1069 and DESIGN.md:1498-1505** (per-free-parameter factors 0.8 / 1.8 / 6.2 and 0.2 / 1.8 / never).

Not re-derived here. The stop `N` values above would give them, but
`n_free_params` on the current grids was not recomputed. Label per E (S1
grid).

### 7.D Defaults (§5)

Sources: §5, `reports/data/remeasure_item8_defaults{,_decision}.json` and
`remeasure_cvtol_floors.json`.

**D1. reports/SUMMARY.md:1144-1152, DESIGN.md:1306-1317, docs/sampling.md:40 and 44-52** (sobol: "42 of 42 cell means ... 391 matched comparisons ... largest adverse point is 1.39 SE").

New:

> On the current grids `sobol` is better or equal in **41 of 42** cell
> means, and in all 14 at the shipped `cv_tol`. No adverse `N` point is
> resolved: 38 adverse points, none resolved.
>
> The one adverse cell is 1-butanol `nominal` at `cv_tol = 0.05`, by 0.003
> kcal/mol. Taken literally, the pre-registered "better or equal in every
> case" is therefore met at every `N` but not in every cell
> (`reports/changes/final_remeasurement.md` §5).

Whether that keeps `sobol` as the default is the owner's decision. This
report does not make it.

**D2. reports/SUMMARY.md:1154-1162, DESIGN.md:1507-1517, docs/sampling.md:190-200, docs/methods.md:154-161** ("worse on **held-out** nodes in **26 of 28 cells** ... costs **+0.054** (glycol) and **+0.356** (acetanilide)").

New:

> `cv_tol = 0.01` lands further from the achievable fit on every molecule.
> Measured as the shipped fit on the full grid over five CV seeds, it costs
> **+0.017** (glycol) and **+0.218** (acetanilide, 0.000-0.352 depending on
> the CV seed), and +0.002 to +0.062 on the development molecules.
>
> On held-out nodes at the largest sampled `N` the comparison is mixed:
> `1e-4` is better in 17 of 28 cells, equal in 3 and worse in 8, at one CV seed.
>
> (Re-measured on the current grids, 2026-12-10.)

**D3. reports/SUMMARY.md:1164-1172** ("+0.0543 (glycol) and +0.3560 (acetanilide) further from the bound at `0.01`").

New: "+0.017 (glycol) and +0.218 (acetanilide; paired medians over
`random_state` 0-4) further from the shipped `1e-4` full-grid fit at `0.01`."

**D4. docs/sampling.md:202-207** ("its published cost of 0.10-0.22 kcal/mol ... reproduced exactly ... (+0.177 butanol, +0.182 ccssco)").

New: "... on the current grids the full-grid cost of `cv_tol = 0.05` is
+0.092 (butanol) and +0.103 (ccssco)."

**D5. DESIGN.md:1519-1529, docs/sampling.md:209-223, docs/methods.md:161-164** (row-order sensitivity: "spanning 0.0443 kcal/mol over 50 orders ... 39 to 53 columns"; "0.0146 +- 0.0058 over row orders").

Label per E, G1 row. The keyed folds made the fit row-order invariant
(`reports/changes/row_order_invariance.md`). These sentences describe the
shipped code before 2026-12-10.

**D6. reports/SUMMARY.md:170-173** ("The `sobol` d=3 advantage caveat ... belongs **to the molecule, not to `d`**").

Not re-derived. Label per E.

### 7.E Groups not re-measured: label, don't replace

For every citation that `reports/data/SUPERSEDED.md` lists under these groups,
the proposal is to **add a grid-state label** and keep the number. The number
is a correct description of the state it was measured on. Exact lines are in
SUPERSEDED.md; nothing is repeated here.

| group | label to append after each listed citation |
|---|---|
| G3 stopping (6), G4 convergence (17), G6 end-to-end (4) | *(measured on the single-start grids of 2026-11-23, before the multi-start rebuild and the branch fixes; not re-measured — `reports/data/SUPERSEDED.md`)* |
| G9 `mm_mode` (3), G10 A-P1 sidecar (11) | *(measured 2026-12-08, before the branch-consistent `E_MM` and `E_ref` changes; the current floors are in `reports/data/branch_consistent_eref_floors.json`)* |
| G11 hysteresis (4) | *(measured on the grids of 2026-11-24, before the branch fixes)* |
| G1 item 8 defaults (17) | see 7.D: the cv_tol / sampler conclusions are re-measured; the row-order lines get *(the row-order lottery was removed by the keyed folds, 2026-12-10; `reports/changes/row_order_invariance.md`)* |

**Factual fixes the index found.** These are independent of the grid state:

1. **docs/index.md:43 and reports/SUMMARY.md:774.**
   - Old: "0.069 / 0.762 / 2.677 kcal/mol".
   - New: "0.0697 / 0.7126 / 2.2917 kcal/mol (current grids)".
   - These numbers match no record. The records hold 0.0705 / 0.7538 /
     3.198 (single-start grids).
2. **DESIGN.md:1416, docs/sampling.md:156, docs/index.md:46.**
   - Old: "`28` (`sobol`)" and "17-21x".
   - New: "`26` (`sobol`)" and "17-22x".
   - `convergence_summary.json` stores 26. The (G4) label applies as well.
3. **docs/quickstart.md:195-196.**
   - Old: "GAFF2 baselines moved (they were 0.0705 / 0.7538 / 3.1982 against
     the old grids, and 0.005 / 0.472 / 2.144 against the ones before those)".
   - New: "GAFF2 baselines moved (they were 0.0705 / 0.7538 / 3.1982 against
     the single-start grids). The single-template grids before those carried
     a reference error of 0.005 / 0.472 / 2.144 RMS, which is not a GAFF2
     baseline."
4. **docs/api/sampling.md:3.**
   - Old: "`grid-random` (the default)".
   - New: "`sobol` (the default), `grid-random`".
5. **reports/SUMMARY.md:788-789** (d=3 selectability 39 / 64). Add: *(from
   `reports/changes/item3_linearity.md`; not in `linearity_ccssco.json`)*.
6. **reports/SUMMARY.md:164-165** (1.47e-04; 1.023 / 2.069). These are not
   in `hysteresis_rebuilt_grids.json`. The owner should either name their
   source or drop them.
7. **The Phase-1 five-seed stopping table.** It has no committed record. It
   appears at DESIGN.md:1414-1450, docs/sampling.md:146-188,
   docs/limitations.md:86-91 and docs/quickstart.md:57-59, with the values
   234 / 126 / 94 / 132. Add *(five seeds, one molecule, single-start grid;
   no committed record)*, or replace it with §5 of this fragment where §5
   covers the same question (cv_tol).

## 8. Pins, tests, the v1 regression and the suite

- **No test pin moved.** No existing record was regenerated in place, so
  every test that reads `heldout_*`, `linearity_*`, `item4r_fair_*`,
  `joint_vs_separate*`, `separate_side_spread` or `item8_defaults*` still
  reads the historical measurement it was written against. That includes
  `tests/test_crossing_point_provenance.py` and
  `tests/test_cli_backend_names.py::test_the_printed_medians_are_the_measured_ones`,
  which pin 12 / 14.5 / 21 to `linearity_*.json`; §7 A13 says what changes
  if the headline moves.
- **Those tests describe the record, not the current grid.**
  SUPERSEDED.md now says so for each record. No test was renamed,
  weakened, skipped or deleted.
- **No new test pins the new records.** Audit item 9 counted 63
  self-referential pins already. A pin that reads a `remeasure_*.json` and
  asserts its own numbers would be the 64th.
- **The v1 regression:** `benchmarks/validation/v1_regression.py` was
  compared element by element with `reports/data/v1_regression.json`:
  180 leaves, **0 changed**, worst |delta| **5.556e-07** (requirement
  1e-6). It is unchanged and exact.
- **The suite:** `python -m pytest -q -p no:randomly` gives **1520 passed,
  4 skipped**, the same as `audit` cb51f72. `git status` was clean
  afterwards: the suite rewrote no tracked file.

## 9. Reproduction

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
cd <repo>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD
V=benchmarks/validation

# §2 audit item 8 (~2 min wall at 6 workers)
caffeinate -i $PY $V/joint_vs_separate_current.py --molecule all --draws 25 --seeds 0,1,2,3,4 --workers 6

# §3 crossing points (35 min wall at 6 workers: 51 s + 995 s + 1079 s)
caffeinate -i $PY $V/crossing_current.py --molecule all --runs 20 --seeds 0,1,2,3,4 --workers 6

# §4 held-out stop gaps (23 min wall at 6 workers: 54 s + 1079 s + 272 s)
caffeinate -i $PY $V/heldout_stopping_current.py --molecule all --seeds 0,1,2,3,4 --workers 6

# §5 defaults (about 3 min at 5 workers, run beside the next command)
caffeinate -i $PY $V/defaults_study.py --molecule all --seeds 10 --workers 5 --both-bases \
    --json reports/data/remeasure_item8_defaults.json
$PY $V/defaults_study.py --decide --json reports/data/remeasure_item8_defaults.json
caffeinate -i $PY $V/cvtol_floors_current.py       # about 2 min, one process

# checks
$PY $V/v1_regression.py --json /tmp/v1.json      # compare with reports/data/v1_regression.json, element by element
$PY -m pytest -q -p no:randomly
```

Seeds:

- the joint draws are `numpy.random.default_rng(draw)`, `draw = 0..24`;
- the crossing and held-out samplers are `SamplingSettings(seed=s)`,
  `s = 0..19` (ccssco held-out `0..7`);
- the fixed-slice slice sample is `default_rng(1234)`;
- `FitSettings.random_state` is `0..4` everywhere.

Env: Python 3.12.13, numpy 2.4.6, macOS 14.5 arm64, CPU.
