# Records measured on superseded grid states

Final re-measurement, 2026-12-10/11. This is an **index**: it does not
change any record. Each record below was measured on a grid state that has
since been replaced. Its numbers describe that state, not the shipped grids.
Where a published sentence quotes one, the sentence needs a label (or a
replacement, where this re-measurement produced one).

The list is `reports/changes/branch_consistent_eref.md` §13, plus the
records `reports/changes/row_order_invariance.md` names as measured before
the keyed folds. Proposed replacement text is in
`reports/changes/final_remeasurement.md`.

## Grid states

Identified by the sha256 of `benchmarks/ground_truth/<name>_grid.npz` (first
12 hex digits) and the commit that wrote it.

| state | what changed | butane | 1-butanol | ccssco |
|---|---|---|---|---|
| **S0** single-start | the first grids, one ETKDG start per node (2026-11-23) | `34bde6571ba8` a8beb84 | `60e979bd4e3f` a8beb84 | `e53cbd1c08bc` a8beb84 |
| **S1** multi-start rebuild | lowest constrained `E_ref` of the node's own 4 starts; one MM minimisation from that geometry (2026-11-24) | `30875db69d8b` da88ac3, then `9b49a3ed50ce` 739e5f6 | `7517b543ef64` da88ac3, then `b9278ae19a47` 739e5f6 | `473d2cdab417` e87055a |
| **S2** branch-consistent `E_MM` | third floor change (2026-12-09) | unchanged | `ea0348da7110` 31d4abb | `ada17b64d669` 31d4abb |
| **S3** = current | branch-consistent `E_ref`, multi-start `E_GAFF2` (2026-12-09/10) | `1c849d42419e` b37d4d0 | `81197380ba6c` b37d4d0 | `7ffd9b5c6b6c` b8dc773 |

Within S1 the two butane/butanol files hold identical arrays; 739e5f6 only
added `instance_quartets` and metadata (checked array by array).
S0 is also stored at `benchmarks/ground_truth/singlestart/` (da88ac3,
e87055a), so an S0 sha can appear as that path.

Changes that are not in the grid files but move the same numbers:

- the floor definition: the basis minimum (DESIGN 3.2a, 2026-12-06);
- the A-P1 type-level `E_MM` sidecar, single-pointed at `geom_mm` (1b82958,
  2026-12-08);
- the CV folds keyed on the points (5a7d735, merged c8cae28, 2026-12-10);
- `ridge_auto` landing in the shipped fitter (2026-11-25).

A record is assigned to a state by the grid sha256 it carries. Where it
carries none, it is assigned by the commit that last wrote it, read against
the timestamps of the grid commits above.

## Record -> grid state

| record(s) | measured on | how assigned | re-measured here? |
|---|---|---|---|
| `item8_defaults.json`, `item8_defaults_decision.json` | **S1** (all three dev grids), unseen grids at their first build; greedy-definition floors (before 2026-12-06), positional folds, A-P1 sidecar before 1b82958, fitter before `ridge_auto` (2026-11-25) | written b094a9c 2026-11-24 17:15, after e87055a | yes: `remeasure_item8_defaults.json`, `remeasure_item8_defaults_decision.json` (sampled, `random_state` 0) and `remeasure_cvtol_floors.json` (full grid, `random_state` 0-4) |
| `item8_defaults_row_order.json` | **S1**; measures the row-order lottery the keyed folds removed (5a7d735) | written b094a9c | no: the quantity no longer exists in the shipped code |
| `heldout_butane.json`, `heldout_butane_d1reserve.json`, `heldout_butanol.json` | **S1**; greedy-definition floors 0.0092 / 0.2158; positional folds; fitter before `ridge_auto` (2026-11-25), so the committed script with the shipped code does not reproduce them (audit item 13) | written 4d4762d 2026-11-24 17:03; floors in the file | yes: `remeasure_heldout_{butane,butanol}.json` |
| `heldout_ccssco.json` | **S1** (e87055a); floor 1.5006; positional folds; fitter before `ridge_auto` | written 8471924 2026-11-24 16:53 | yes: `remeasure_heldout_ccssco.json` |
| `stopping_butanol.json`, `stopping_ccssco.json` | **S0** single-start; GAFF2 bar in file 0.7538 / 3.1982 | written 90ac654 / e27dd4f 2026-11-23 | no |
| `convergence_butanol.json`, `convergence_ccssco.json`, `convergence_summary.json` | **S0** single-start | written 1cde086 2026-11-23 21:17 | no |
| `linearity_butane.json`, `linearity_butanol.json` | **S0** (sha `34bde6571ba8`, `60e979bd4e3f`); fitter before `ridge_auto`, positional folds, `random_state` 0 | sha in file | yes: `remeasure_crossing_{butane,butanol}.json` (crossing part only) |
| `linearity_ccssco.json` | **S0** (sha `e53cbd1c08bc`, GAFF2 bar 3.1982); fitter before `ridge_auto`, positional folds, `random_state` 0; predates the report that cites it (audit provenance item 11) | sha in file | yes: `remeasure_crossing_ccssco.json` (crossing part only) |
| `end_to_end.json`, `end_to_end_butanol_gridlist.json`, `end_to_end_ccssco.json` | **S0** | written e27dd4f 2026-11-23 | no |
| `joint_vs_separate_butanol.json`, `joint_vs_separate_ccssco.json` | **S0**, fixed slice only | written 90ac654 2026-11-23 | yes: `remeasure_joint_vs_separate_*.json` |
| `joint_vs_separate_fair_butanol.json`, `joint_vs_separate_fair_ccssco.json` | **S0** (sha `60e979bd4e3f`, `e53cbd1c08bc`), `grid_n_starts = 1`, ridge off (predates `ridge_auto`) | sha in file | yes: same |
| `item4r_fair_butanol.json`, `item4r_fair_ccssco.json` | **S1** (sha `b9278ae19a47`, `473d2cdab417`), positional folds | sha in file | yes: same |
| `separate_side_spread.json` | **S1**, positional folds | written 000a0a2 2026-11-30 | yes: same (the single-start rows, now over `random_state` 0-4 as well) |
| `relaxed_scans_{butanol,ccssco}.json`, `relaxed_scans_v1chain_*.json`, `relaxed_scans_check_*.json` | their own ANI-2x scans, slice origin read from **S0**; production (own-start) reference policy, single-start MM | sha in file | no. Used as the separate side in the item 8 re-measurement; their slice origin is the mirror image of the current minimum node (equal `E_ref` to 3e-8) |
| `mm_mode_butane.json`, `mm_mode_butanol.json` | **S1**, before the A-P1 fix | written 88ea8d3 / 3bc13e3 2026-12-08 | no |
| `ap1_sidecar.json` | **S1** sidecar fix | written 1b82958 2026-12-08 | no |
| `hysteresis_ground_truth.json` | **S0** | written bb85a9d 2026-11-24 10:56, before da88ac3 (10:57) | no |
| `hysteresis_rebuilt_grids.json` | **S1** (butane, butanol) | written 0245caa 2026-11-24 11:05 | no |
| `reference_branch_check.json` | **S2** (after 31d4abb), the measurement that motivated S3 | written 82a6180 2026-12-09 13:19 | no: it stays as measured (`branch_consistent_eref.md` §13 explains its tolerance) |
| `unseen_grids.json` | the unseen grids' first builds (acetanilide 8d8f971, glycol 4236ffb, acetanilide24 f6acfa7, acetanilide24s8 91a18fc), before both branch fixes | written 91a18fc 2026-11-26 | no |

## Where the published text cites them

Every published sentence that cites one of these records, by `file:line`.
Scope: README.md, reports/SUMMARY.md, DESIGN.md, docs/*.md, docs/api/*.md
(reports/changes/ and audit/ excluded). Line numbers are exact at `audit`
9012d43; none of these files changed between 9012d43 and this index's commit.
Citation types: (a) names the record's file; (b) quotes a number from it in
its study's context; (c) states a conclusion attributed to that study.
"Flags" are published numbers that do not match the record they are
attributed to, found while indexing; they are listed, not fixed.

---------------------------------------------------------------------------------------------

## G1. Item 8 defaults (sobol vs grid-random; cv_tol; CV row order)

**Records:** reports/data/item8_defaults.json, item8_defaults_decision.json,
item8_defaults_row_order.json (benchmarks/validation/defaults_study.py).

**What it measures:**
- sobol vs grid-random: sobol wins 42/42 cell means and 348/391 matched points; the worst
  adverse point is 1.39 SE.
- cv_tol: 1e-4 is better held-out in 26/28 cells; 0.01 costs +0.054 (glycol) and +0.356
  (acetanilide) on the full-grid fit; 0.05 costs +0.177 (butanol) and +0.182 (ccssco).
- Row order: butane's greedy floor is 0.0146 +- 0.0058 over row orders, with models of
  39-53 columns. The d=3 noise floor is 0.12.

**Citations:**
- reports/SUMMARY.md:170-173 -- "The `sobol` d=3 advantage caveat is right in direction but belongs **to the molecule, not to `d`**" -- (c)
- reports/SUMMARY.md:1144-1152 -- "42 of 42 cell means favour sobol over 391 matched comparisons, and the largest adverse point is 1.39 SE" -- (b)
- reports/SUMMARY.md:1154-1162 -- "worse on **held-out** nodes in **26 of 28 cells** and costs **+0.054** (glycol) and **+0.356** (acetanilide)" -- (b)
- reports/SUMMARY.md:1164-1172 -- "+0.0543 (glycol) and +0.3560 (acetanilide) further from the bound at `0.01`" -- (b)
- DESIGN.md:1300 -- "**`sobol` (default since pre-audit item 8)**" -- (c)
- DESIGN.md:1306-1317 -- "`sobol` wins all 42 cell means and 348 of 391 points, and no adverse point exceeds 1.4 standard errors" -- (b)
- DESIGN.md:1507-1517 -- "worse on **held-out** nodes in **26 of 28 cells** and it costs **+0.054 (ethylene glycol) and +0.356 (acetanilide)**" -- (b)
- DESIGN.md:1519-1526 -- "reordered give full-grid fits spanning 0.0443 kcal/mol over 50 orders and models of 39 to 53 columns" -- (b); names write-up reports/changes/item8_defaults.md
- DESIGN.md:1528-1529 -- "butane's published 0.0092 floor was 0.0146 +- 0.0058 over row orders" -- (b)
- docs/sampling.md:40 -- "better or equal in **all 42 cells** of the pre-audit item 8 study (... 391 matched comparisons)" -- (b)
- docs/sampling.md:44-52 -- "what carries the decision is that all 42 point the same way. At `d = 3` ... below the 0.12" -- (b); names the write-up
- docs/sampling.md:190-200 -- "**`1e-4` is better in 26 of 28 cells** ... **+0.054 (glycol), +0.356 (acetanilide)**, +0.039 to +0.075 elsewhere" -- (b)
- docs/sampling.md:202-207 -- "its published cost of 0.10-0.22 kcal/mol ... reproduced exactly ... (+0.177 butanol, +0.182 ccssco)" -- (b)
- docs/sampling.md:209-215 -- "The same 576 butanol points reordered give fits spanning 0.0443 kcal/mol over 50 orders ... 39 to 53 columns" -- (b); names the write-up
- docs/sampling.md:217-223 -- "This no longer reaches the published floors ... a property of the **shipped** fitter" -- (c, borderline)
- docs/methods.md:154-161 -- "worse on *held-out* nodes in 26 of 28 cells and lands up to +0.36 kcal/mol further from the achievable floor" -- (b)
- docs/methods.md:161-164 -- "at `1e-4` the greedy search is sensitive to the row order ... see `reports/changes/item8_defaults.md`" -- (c)

**Related, not counted:** docs/api/sampling.md:3 says "`grid-random` (the default)". That
contradicts item 8's default change.

---------------------------------------------------------------------------------------------

## G2. Held-out stopping rule (pre-audit item 1, Part 1)

**Records:** reports/data/heldout_butane.json, heldout_butane_d1reserve.json,
heldout_butanol.json, heldout_ccssco.json.

**What it measures:**
- The held-out stop fires 8/8 at d=3: median stop N 215.5 (nominal) / 223 (shared), gap
  0.1197 / 0.2743.
- It fires 20/20 at d=2: N 197 (nominal) / 202 (shared), gap 0.0144 / 0.0714. It fires
  0/20 at d=1 with shipped settings, and 19/20 with a reduced reserve.
- The old correction-change rule fires 0/8 (d=3), 14/20 (d=2, median 234, range 114-396)
  and 17/20 (d=1, median 31).
- The per-parameter factor is 0.82 / 1.81 / 6.23 in nominal mode and 0.23 / 1.70 / never
  in shared mode.

**Citations:**
- reports/SUMMARY.md:1021-1034 -- "fires **8/8 at d=3**, where the specified correction-change rule fires **0/8**" -- (b). The table gives 216/223, +0.121/+0.276, 14/20 at 234, 20/20 at 197, and 0/20.
- reports/SUMMARY.md:1036-1042 -- "Every gap in that column is **larger** than the version published before 2026-12-06" -- (c)
- reports/SUMMARY.md:1044-1048 -- "stop-N moves **under 3%** between `cv_tol = 1e-4` and `0.01`, where ... moved **46%** (234 -> 126)" -- (c)
- reports/SUMMARY.md:1050-1057 -- "`N_min` ... (196 at d=2, 204 at d=3) ... **6 of 8 runs stop exactly at `N_min`**" -- (b)
- reports/SUMMARY.md:1059-1062 -- "it fires **14 of 20** times with stop-N ranging 114–396" -- (b)
- reports/SUMMARY.md:1064-1069 -- "Measured factors are 0.8 / 1.8 / 6.2 (`nominal` ...) and 0.2 / 1.8 / *never* (`shared`) ... 71 ... 51" -- (b)
- reports/SUMMARY.md:1127-1130 -- "the cost of stopping on the `nominal` model is now **+0.0407** ... **4.7x thinner** ... +0.0977" -- (b)
- DESIGN.md:1392-1398 -- "*Route (ii) dissolves the gap by construction.* The held-out stop ... `reports/changes/part1_stopping_and_shared.md`" -- (c)
- DESIGN.md:1464-1471 -- "it fires **14/20**, not 10/10, at median N = 234 with a range of 114-396 ... (17/20, median N = 31" -- (b)
- DESIGN.md:1485-1490 -- "**8/8 at `d = 3`** (stop N 216/223 ..., gaps +0.120/+0.274 ...), **20/20 at `d = 2`** (197/202, +0.014/+0.071)" -- (b)
- DESIGN.md:1492-1496 -- "at `d = 2` six of eight runs stop at the first N ... The `d = 3` `nominal` gap of +0.120" -- (b)
- DESIGN.md:1498-1505 -- "the measured factor runs 0.8-9.3 across `d` and design mode" -- (b); names write-up part1_stopping_and_shared.md

**Ambiguous, not counted:** "median N = 234" also appears at docs/limitations.md:75-76,
docs/index.md:46-47, docs/sampling.md:157 and docs/quickstart.md:57-59. The number equals
this record's correction-change median, but those lines give it as the Phase-1 five-seed
value (see G3).

**Flag** (found during the re-measurement, not by the index): SUMMARY.md:1052 and
DESIGN.md:1493 say that at d=2 "6 of 8 runs stop exactly at `N_min`". But
heldout_butanol.json has 20 runs, and 10 (`nominal`) and 5 (`shared`) of them stop at the
first eligible N.

---------------------------------------------------------------------------------------------

## G3. Stopping-rule / cv_tol sweep (Phase 3)

**Records:** reports/data/stopping_butanol.json, stopping_ccssco.json.

**What it measures:**
- Butanol, 10 grid-random runs, at cv_tol 1e-4 / 0.01 / 0.05:
  - median N to certify: 208 / 110 / 100;
  - term switches: 48 / 19.5 / 9.5;
  - shared-model excess at certification: +0.0368 / +0.0855 / +0.1057 (nominal excess +0.0122);
  - at 0.05, nominal = shared = 0.4311.
- ccssco: the rule fires 0/8 at every tolerance, with n_max 360.

**Citations:**
- DESIGN.md:12-13 -- "the stopping rule (§5.1) and the `nominal`/`shared` gap (§5.2) are confirmed as real, unsolved problems" -- (c)
- DESIGN.md:1365-1370 -- "leaves the shipped `shared` fit within tolerance (+0.037 of its floor ...) - but the margin is **3x thinner**" -- (b)
- DESIGN.md:1452-1462 -- "erases the `nominal`/`shared` distinction entirely on butanol ... never fires at all at `d = 3`** (0/8 runs, every tolerance, up to 360" -- (b). It also recommends cv_tol = 0.01, which item 8 later overturned.
- reports/SUMMARY.md:1127-1130 -- "now **+0.0407** kcal/mol (was +0.0368) with the margin ratio **4.7x thinner** (was 3.0x)" -- (b), for the "was" values
- docs/methods.md:150-152 -- "`cv_tol = 1e-4` kcal/mol is the shipped default and **is the main lever on how long a run takes**" -- (c)
- docs/quickstart.md:168-169 -- "# the looser model-selection tolerance of DESIGN 5.1 ... `--cv-tol 0.05`" -- (c, borderline)

**Flag: Phase-1 five-seed table with no backing record.** These lines report the same
study family, but their numbers are NOT in stopping_butanol.json: certification N
234/126/94/132, term switches 76/15/87/39/77, floor 0.3938. Not counted.
- DESIGN.md:1414-1450
- docs/sampling.md:146-188
- docs/limitations.md:86-91 ("cuts certification from 234 to 94 points")
- docs/quickstart.md:57-59

---------------------------------------------------------------------------------------------

## G4. Convergence: points to match the full-grid fit (Phase 3)

**Records:** reports/data/convergence_summary.json, convergence_butanol.json,
convergence_ccssco.json.

**What it measures:** the median N at which the fit is within 0.1 kcal/mol of the
full-grid fit.
- Butanol: 60 (shared/sobol), 73 (shared/grid), 34 (nominal/grid), 26 (nominal/sobol).
- ccssco: 258 (shared/sobol; 11/20 runs never reached it) and 283 (shared/grid; 18/20
  never reached it).
- N to beat GAFF2 was 22, but that value is censored at 2*d*nmax+1.
- Butanol floors: 0.3951 (nominal, 15 columns) and 0.3254 (shared, 37 columns). GAFF2:
  0.7538 (butanol) and 3.198 (ccssco).

**Citations:**
- reports/SUMMARY.md:173-177 -- "the 'within 0.1 kcal/mol of the full-grid fit' match criterion ... 2.2x / 0.86x, not the 'clearly superlinear 4-6x'" -- (c)
- reports/SUMMARY.md:400 -- "'**258 points** to match the full-grid fit' | a median over **9 of 20 runs** ... **283 from 2 of 20**" -- (b)
- reports/SUMMARY.md:414-417 -- "`n_within_0.1_failed` was *already computed and stored* in this project's own `convergence_summary.json`" -- (a)
- reports/SUMMARY.md:474-475 -- "'258 points to match the full-grid fit' is a **survivor median**: **11 of 20 runs never reached it.**" -- (b)
- reports/SUMMARY.md:729 -- "**points to match the full-grid fit** | — | 60 (`shared`) | 258 (`shared`)" -- (b)
- reports/SUMMARY.md:734-735 -- "The match-the-floor row is from Phase 3, also on the superseded grids." -- (c)
- DESIGN.md:7-11 -- "matching the full-grid fit is superlinear, though still 17-40x cheaper than a full relaxed scan" -- (c)
- DESIGN.md:1347-1353 -- table: "`nominal` ... 15 | 0.3951 ... **`shared`** ... **37** | **0.3254** ... GAFF2 | 0.7538" -- (b)
- DESIGN.md:1414-1418 -- "beats GAFF2 at the hard minimum `N = 22` and lands within 0.1 ... median `N = 34` (`grid-random`) or `28` (`sobol`)" -- (b)
- docs/limitations.md:74-75 -- "lands within 0.1 kcal/mol of the full-grid fit at a median `N = 34` -- a 17x saving" -- (b)
- docs/limitations.md:79-82 -- "The `N = 22` this section used to quote was the old convergence study's value, and it was **censored**" -- (b)
- docs/sampling.md:20-23 -- "`2*d*nmax` is also the first `N` at which the convergence study fitted anything ... **censored from below**" -- (c)
- docs/sampling.md:155 -- "The `N = 22` this table used to give was the old study's **censored** value" -- (b)
- docs/sampling.md:156 -- "median `N = 34` (`grid-random`) or `28` (`sobol`) -- a **17-21x** saving on 576 nodes" -- (b)
- docs/index.md:45-46 -- "lands within 0.1 kcal/mol of the full-grid fit at a median of 34 points (`grid-random`) or 28 (`sobol`)" -- (b)
- docs/quickstart.md:54-55 -- "the shipped values are the ones the convergence study measured." -- (c, borderline)
- docs/quickstart.md:306-309 -- "`preliminary_convergence.py` ... on 1-butanol it reports 22, because 22 is the first `N` it looks at" -- (b)

**Flag:** the sobol "28" (DESIGN.md:1416, docs/sampling.md:156, docs/index.md:46) is not
in convergence_summary.json, which stores 26 for nominal/sobol. "17-21x" uses 28.

---------------------------------------------------------------------------------------------

## G5. Linearity: points to beat GAFF2 (pre-audit item 3)

**Records:** reports/data/linearity_butane.json, linearity_butanol.json,
linearity_ccssco.json (benchmarks/validation/linearity.py).

**What it measures:**
- N to beat GAFF2 (gaff basis, nominal, Sobol, 20 runs, n_min 4): median 12 / 14.5 / 21
  at d = 1 / 2 / 3.
- Butanol, four cells: nominal-sobol 14.5, nominal-grid 17.0, shared-sobol 16.0,
  shared-grid 18.0.
- With the reduced n123 basis: 13.0 (butanol) and 20.5 (ccssco).
- The crossing is below 2*d*nmax in 18/20 runs (butanol) and 17/20 (ccssco).
- The full basis becomes selectable at N = 14 (nominal) / 39 (shared) on butane and
  27 / 89 on butanol.
- A zero-correction control beats GAFF2 on none of the three molecules.

**Citations:**
- README.md:11-14 -- "the fit beat default GAFF2 on the full reference surface at a median of 12, 14.5 and 21 points" -- (b)
- docs/index.md:39-45 -- "a median of **12, 14.5 and 21 points** ... the GAFF2 bar is a different threshold at each `d` (0.069 / 0.762 / 2.677" -- (b)
- reports/SUMMARY.md:728 -- "**points to beat default GAFF2** | median **12** (IQR 10–13, min 8) | median **14.5** ... **21.0**" -- (b)
- reports/SUMMARY.md:731-734 -- "The crossing-point row is measured on the **superseded** grids, with `n_min = 4`" -- (c)
- reports/SUMMARY.md:737-746 -- "(`n123`) ... 13.0 at d=2 ... 20.5 at d=3 ... 21.0 had been sitting in `reports/data/linearity_ccssco.json`" -- (a)(b)
- reports/SUMMARY.md:748-759 -- table: "`nominal` | **14.5** (quoted) | 17.0 ... **`shared`** ... | 16.0 | 18.0" -- (b)
- reports/SUMMARY.md:761-772 -- "the d=1 -> d=2 ratio is **1.21, not 2.0** ... **12 / 14.5 / 21.0**, i.e. **1.21x then 1.45x**" -- (b)
- reports/SUMMARY.md:773-776 -- "GAFF2 bar ... 0.069 / 0.762 / 2.677 ... a zero-correction control ... beats GAFF2 on none of the three" -- (b)(c)
- reports/SUMMARY.md:778-789 -- "selectable only at ~1.25x its column count ... `nominal` | **14** | **27** | **39** ... `shared` | **39** | **89** | **64**" -- (b)
- reports/SUMMARY.md:791-794 -- "`k=5` is best or tied-best in all four cells tested and LOO is never better" -- (c)
- reports/SUMMARY.md:1131-1134 -- "The joint-versus-separate and crossing-point numbers (§2, §3) were not redone on the rebuilt grids." -- (c)
- DESIGN.md:9-10 -- "the point count is **linear in `d` only to beat the default force field**" -- (c). This is the stale claim that this study withdrew.
- DESIGN.md:1499-1500 -- "the `1.25x` column count at which item 3 found the full basis becomes CV-selectable" -- (c)
- docs/limitations.md:73-74 -- "beats default GAFF2 at a **median `N = 14.5`** over 20 runs (IQR 13-18)" -- (b)
- docs/limitations.md:82-84 -- "Re-measured from `N = 4` the crossing is below `2*d*nmax` in 18 of 20 runs." -- (b)
- docs/sampling.md:17-29 -- "**12 (`d=1`), 14.5 (`d=2`) and 21 (`d=3`)** — **sublinear, 1.75x** ... 18/20 runs at `d=2` and 17/20 at `d=3`" -- (b)
- docs/sampling.md:155 -- "median `N = 14.5` over 20 runs (IQR 13-18, range 10-23)" -- (b)
- docs/quickstart.md:74 -- "measured   beat default GAFF2 at a median of 14.5 points at d=2" -- (b)
- docs/quickstart.md:305-312 -- "That study cannot reproduce the 12 / 14.5 / 21 headline ... come from `benchmarks/validation/linearity.py`" -- (b)
- docs/quickstart.md:455-457 -- "'Points to beat GAFF2' needs the sampling experiment of `benchmarks/validation/linearity.py`" -- (c)

**Flags:**
- The GAFF2 bar 0.069 / 0.762 / 2.677 (docs/index.md:43, SUMMARY.md:774) is not the bar in
  the records. The JSON stores 0.0705 / 0.7538 / 3.198.
- The d=3 selectability values 39 (nominal) and 64 (shared) at SUMMARY.md:788-789 are not in
  linearity_ccssco.json. They exist only in reports/changes/item3_linearity.md
  (lines 97-98 and 129-130).

---------------------------------------------------------------------------------------------

## G6. End-to-end export check (Phase 3 item 3)

**Records:** reports/data/end_to_end.json, end_to_end_butanol_gridlist.json,
end_to_end_ccssco.json.

**What it measures:**
- Export + tleap error: 6.15e-05 (butanol), 7.5e-05 (ccssco), 0.0012 (gridlist).
- Dropped constant: 1.2e-11.
- Re-minimization (relaxation) total: 0.371 / 0.687 (butanol / ccssco).
- Restraint contamination: 0.096 / 0.351.
- Maximum driven-angle shift: 3.08 / 6.6 deg.

**Citations:**
- reports/SUMMARY.md:912-916 -- "An earlier version of this line said 6e-05 and '800x inside' ... one configuration's best case" -- (b)
- reports/SUMMARY.md:917-920 -- "~~faithful to 6e-05 kcal/mol — 800x inside ... differ by a pure constant (1e-11)" -- (b)
- reports/SUMMARY.md:1139-1143 -- "Re-minimizing ... moves the driven angles by 1–7 deg and gives 0.37–0.69 kcal/mol" -- (b)
- DESIGN.md:1056-1060 -- "It was published as 6e-05 and '800x inside'; **no shipped configuration reaches that**" -- (b)

**Related, not counted:** docs/limitations.md:318-326 calls separating the causes of the
end-to-end gap "outstanding work". This study did separate them: relaxation, restraint
contamination and the dropped constant.

---------------------------------------------------------------------------------------------

## G7. Joint vs separate (Phase 3; pre-audit item 4; audit item4r; separate-side spread)

**Records:** reports/data/joint_vs_separate_{butanol,ccssco}.json,
joint_vs_separate_fair_{butanol,ccssco}.json, item4r_fair_{butanol,ccssco}.json and
separate_side_spread.json. The new remeasure_joint_vs_separate_*.json files at HEAD are
cited nowhere yet.

**What it measures:**
- Original fixed-slice comparison: the joint fit wins 95% / 100% of draws.
- Fair re-measure, joint minus fixed-slice: +0.104 / +1.835 / +0.748 / +1.664.
- Joint minus best relaxed separate: +0.047 / +0.791 / +0.142 / +0.088, with win rates
  80 / 100 / 90 / 75%. At equal calls, butanol nominal is a +0.0195 tie.
- Coupling: -0.006 to -0.169; coverage: +0.109 to +0.766; shared mode: +0.676 to +4.499.
- item4r: butanol's best separate fit is 0.7103 against GAFF2 0.7615; ccssco +0.1439 (64%)
  and +0.0649 (60%).
- Separate-side spread (sd): 0.1193 / 0.1187 / 0.8662 / 1.2875, giving gap/sd
  1.08 / 5.35 / 0.17 / 0.05.

**Citations:**
- DESIGN.md:7-9 -- "beats `d` separate 1-D scans at equal cost (95-100% of draws, both molecules, both design modes)" -- (b)
- DESIGN.md:61-74 -- "fitting jointly buys **nothing** ... (`-0.006` to `-0.169` ...) while *coverage* is worth `+0.109` to `+0.766`" -- (b)
- DESIGN.md:81-83 -- "in `shared` mode - the shipped default - it dominates by `+0.676` to `+4.499`" -- (b)
- DESIGN.md:95-98 -- "Pre-registered prediction ... the coverage term shrinks on the rebuilt grids." -- (c)
- reports/SUMMARY.md:384-392 -- "measured with **this project's own harness** ... `geometry_strategy = rdkit-sequential` ... `grid_n_starts = 1`" -- (c)
- reports/SUMMARY.md:398 -- "'`shared` mode dominates by **+0.676 to +4.499**' | the rerun `shared` cells span **-0.81 to +0.84**" -- (b)
- reports/SUMMARY.md:399 -- "butanol's best separate protocol reaches **0.7103** against a GAFF2 bar of **0.7615**" -- (b)
- reports/SUMMARY.md:402-408 -- "**Six of twenty cells reverse sign.** Published win rates were 100% in **17 of 20**; only **8** still are" -- (b)
- reports/SUMMARY.md:410-412 -- "ccssco's v1-chain protocol goes **10.7810 -> 3.8786**" -- (b)
- reports/SUMMARY.md:426-431 -- "our rerun gives **+0.1439 and +0.0649** ... at 64% and 60% win rates, not 100%" -- (b)
- reports/SUMMARY.md:435-450 -- table: "+0.1287 | 0.1193 | **1.08** ... **+0.6346** ... **5.35** ... 0.8662 | **0.17** ... 1.2875 | **0.05**" -- (b)
- reports/SUMMARY.md:452-458 -- "**1-butanol's joint advantage is real** - 5.35 sd ... **ccssco's is not resolved** - 0.05 and 0.17 sd" -- (b)
- reports/SUMMARY.md:460-467 -- "on ccssco **start 0 is the worst of four** ... (3.906 against 2.153 / 2.161 / 2.210" -- (b)
- reports/SUMMARY.md:476-481 -- "the ridge rescues the **separate** side ... **reverses all four cells** ... two headline ... cells **reverse sign**" -- (c)
- reports/SUMMARY.md:490-494 -- "the whole joint-vs-separate comparison ... have not been re-measured against the rebuilt grids" -- (c)
- reports/SUMMARY.md:688-700 -- "joint fitting buys **nothing**: −0.006 to −0.169 ... *coverage* is worth +0.109 to +0.766 ... condition number 7–14" -- (b)
- reports/SUMMARY.md:702-703 -- "in `shared` mode, the shipped default, it dominates by +0.676 to +4.499" -- (b)
- reports/SUMMARY.md:714-717 -- "the coverage term shrinks on the rebuilt grids. **This has not been rechecked on the rebuilt grids.**" -- (c)
- reports/SUMMARY.md:798-808 -- table: "+0.104 | +1.835 | +0.748 | +1.664 ... **+0.047** | +0.791 | **+0.142** | **+0.088** ... 80% | 100% | 90% | 75%" -- (b)
- reports/SUMMARY.md:810-814 -- "**butanol `nominal` is a tie**: gap +0.0195 ... The other three are +0.70 to +0.93 at 100%." -- (b)
- reports/SUMMARY.md:816-821 -- "fixed slice (3.267 vs 3.198) ... relaxed 4-start scan (2.661) ... reaches 1.322 ... 2.659 ... within 0.088" -- (b)
- reports/SUMMARY.md:823-824 -- "*All numbers in this section are on the **superseded** grids and were not redone on the rebuilt ones.*" -- (c)
- reports/SUMMARY.md:1131-1134 -- "The joint-versus-separate and crossing-point numbers (§2, §3) were not redone on the rebuilt grids." -- (c)

**Related, not counted:** docs/methods.md:27-30 ("The coupling that makes a joint fit
different ... comes from `E_MM_zeroed`") and docs/index.md:22-24 and 61-69 restate the
coupling mechanism. Item 4 measured that mechanism false.

---------------------------------------------------------------------------------------------

## G8. Relaxed 1-D scans (inputs to the separate side of G7)

**Records:** reports/data/relaxed_scans_{butanol,ccssco}.json,
relaxed_scans_v1chain_{butanol,ccssco}.json, relaxed_scans_check_{butanol,ccssco}.json.

**What it measures:** relaxed separate-side scans from 4 ETKDG starts, plus v1's sequential
chain: 192 (butanol) and 216 (ccssco) reference optimizations. The check files give E_ref
RMS 0.0031 / 0.0143 and E_MM 0.0011 / 0.0010.

**Citations:** all are cross-listed with G7.
- reports/SUMMARY.md:386-392 -- "measured with **this project's own harness** and its own committed relaxed scans ... **the data file says so**" -- (c)
- reports/SUMMARY.md:410-412 -- "ccssco's v1-chain protocol goes **10.7810 -> 3.8786**" -- (c); the numbers come from the fair and item4r records
- reports/SUMMARY.md:429 -- "The difference traces to which relaxed scans are used." -- (c)
- reports/SUMMARY.md:439-440 -- "Rebuilding the separate protocol from each committed ETKDG start gives it one" -- (c)
- reports/SUMMARY.md:807 -- "joint − separate **at its best** (relaxed, 4 protocols, best taken)" -- (c)
- reports/SUMMARY.md:810-812 -- "against v1's cheap sequential warm-start chain, **butanol `nominal` is a tie**" -- (c)
- reports/SUMMARY.md:816-821 -- "**false** of a relaxed 4-start scan (2.661) ... a relaxed scan reaches 1.322" -- (c)

The relaxed_scans_check_*.json files: no citation found in README/SUMMARY/DESIGN/docs.

---------------------------------------------------------------------------------------------

## G9. mm_mode study (audit A-P1 diagnosis)

**Records:** reports/data/mm_mode_butane.json, mm_mode_butanol.json.

**What it measures:** the two-geometry inconsistency in E_MM.
- Butane: the sidecar sd is 0.0502, which is 11.97x the floor of 0.0042. Switching to
  `single_point_at_reference` moves the floor 0.0042 -> 0.0099 (2.37x) and the production
  fit 0.0170 -> 0.0322.
- Butanol: the sidecar sd is 0.1261, and the floor moves 0.2085 -> 0.3530.
- Butanol's stored E_MM minus the best branch: p95 0.5518, max 0.9965.

**Citations:**
- reports/SUMMARY.md:185-189 -- "re-measured independently it is **11.97x** the corrected 0.0042" -- (b); also in G10
- reports/SUMMARY.md:194-195 -- "`mm_mode` was *not* the lever and did not move." -- (c)
- reports/SUMMARY.md:197-202 -- "`stored − best branch found` p95 **0.5518**, max **0.9965** ... (`reports/changes/ap1_mm_mode_butanol.md` §6)" -- (b)

**Related, not counted:** docs/limitations.md:116-123, docs/methods.md:276 and
DESIGN.md:1811-1817 describe the `single_point_at_reference` trade-off. None quotes this
study's measured cost (floor x2.37 on butane, x1.7 on butanol).

---------------------------------------------------------------------------------------------

## G10. A-P1 sidecar fix (2026-12-08 floors, superseded by the 2026-12-10 branch-consistent change)

**Records:** reports/data/ap1_sidecar.json.

**What it measures:** the effect of making the type-level E_MM sidecar a single point at
geom_mm.
- Sidecar sd: 0.0502 (butane, 11.97x its floor), 0.1261 (butanol), 0.0008 (ccssco).
- Shared floors: butane 0.0042 -> 0.0039, butanol 0.2085 -> 0.2024, ccssco +4.9e-6.
- Production fit: butane 0.01699 -> 0.01539, butanol 0.2677 -> 0.2579.
- Butane: cond 9.17e5 -> 1.17e3, and the ridge goes from 1e-7 to none.
- Greedy fit at stored order: 0.0092 -> 0.0154 (butane), 0.2158 -> 0.2182 (butanol).

**Citations:**
- reports/SUMMARY.md:185-195 -- "Floors got tighter again — butane 0.0042 → **0.0039**, butanol 0.2085 → **0.2024** ... See `reports/changes/ap1_sidecar.md`" -- (b)
- reports/SUMMARY.md:223-225 -- table: "butane | 0.0092 | 0.0042 | **0.0039** ... 1-butanol | 0.2158 | 0.2085 | **0.2024**" -- (b)
- reports/SUMMARY.md:229-236 -- "the fourth adds **2026-12-08** ... (audit A-P1 ...) ... ccssco's second step is +4.9e-6" -- (b); names the write-up
- reports/SUMMARY.md:335-341 -- "sidecars record `started_from: geom_mm` ... acetanilide and glycol sidecars are **identity copies**" -- (c, borderline; describes the state before the fix)
- DESIGN.md:291-292 -- "**basis minimum** | **0.0039** | **0.2024** | **1.4986** ... greedy, stored order ... 0.0154 | 0.2182" -- (b)
- DESIGN.md:297-304 -- "moved again on **2026-12-08** ... (audit A-P1 ...) ... previous sidecar the basis minima read 0.0042 / 0.2085" -- (b)
- DESIGN.md:493-505 -- "butane's `shared` row is the headline change ... `cond` 9.17e5 -> 1.17e3" -- (b); names the write-up
- DESIGN.md:527-531 -- "reaches **0.2182** ... (0.2158 before the A-P1 sidecar fix ... `reports/changes/ap1_sidecar.md` §10)" -- (b)
- DESIGN.md:630-631 -- "butane | 0.0693 | 0.0171 | **0.0154** | **0 (none)** ... 1-butanol ... **0.2579** | 1e-4" -- (b)
- DESIGN.md:634-640 -- "**Re-measured 2026-12-08** (A-P1; previously `0.0170 / 1e-7 ...`) ... automatic ridge no longer engages" -- (b)
- docs/limitations.md:180-188 -- "Re-measured 2026-12-08 ... **butane is no longer a near-degenerate case** — 8.3x is below" -- (b)

**Not itemised:** the post-A-P1 floors (0.0039 / 0.2024 / 1.4986 / 0.6591) are quoted
generically on 13 lines of reports/SUMMARY.md (e.g. 167, 223-226), 8 lines of DESIGN.md
(e.g. 291) and 1 line of docs/quickstart.md. The current floors are 0.003869 / 0.187226 /
1.005490 / 0.291703 / 0.599125 (branch_consistent_eref_floors.json).

---------------------------------------------------------------------------------------------

## G11. Hysteresis / reference residual

**Records:** reports/data/hysteresis_ground_truth.json (old single-template grids) and
hysteresis_rebuilt_grids.json (butane and butanol only).

**What it measures:**
- Old grids: centred RMS bias of stored vs best branch 0.0051 / 0.472 / 2.144; fraction of
  nodes on the best branch 1.0 / 0.48 / 0.31.
- Rebuilt grids: bias < 1e-07, measured on 10% of nodes with 3 fresh starts
  (seed 20261124).

**Citations:**
- reports/SUMMARY.md:161-165 -- "The `< 1e-07` floor for butane and butanol is not a noise floor at all ... a **one-sided determinism check**" -- (b)
- reports/SUMMARY.md:830-835 -- "measured on a seeded 10% of each grid against three *independent* fresh starts: **< 1e-07 kcal/mol**" -- (b)
- reports/SUMMARY.md:849-852 -- "built single-**template** and carried **0.005 / 0.472 / 2.144** instead" -- (b)
- docs/quickstart.md:195-196 -- "and 0.005 / 0.472 / 2.144 against the ones before those" -- (b)

**Flags:**
- docs/quickstart.md:195-196 labels 0.005 / 0.472 / 2.144 as "GAFF2 baselines". They are
  this record's reference-error RMS (as SUMMARY.md:849-852 says). The same sentence's
  0.0705 / 0.7538 / 3.1982 are GAFF2 values from the post-11-24 grids.
- The spread 1.47e-04 and 1.023 RMS / 2.069 max (SUMMARY.md:164-165) are not in
  hysteresis_rebuilt_grids.json.
- SUMMARY.md:482-483 ("`E_ref` tie-break at ~40% of sampled nodes") has no source found in
  these records. Not counted.

---------------------------------------------------------------------------------------------

## G12. Reference branch check

**Records:** reports/data/reference_branch_check.json.

**What it measures:** a fresh branch search.
- Acetanilide: improves 91/144 nodes (max 5.49 kcal/mol); mirror RMS 0.4805 -> 0.0003.
- Butanol: improves 305/576 nodes (max 0.128); mirror RMS 0.0075 -> 0.0002.

No citation found in README/SUMMARY/DESIGN/docs.

0.4805 does appear at SUMMARY.md:626, 665 and 1004 and DESIGN.md:756, 790 and 1039. Every
one of those is acetanilide's item-7 mirror-guard failure from the grid itself. None
attributes it to this check, so none is counted.

---------------------------------------------------------------------------------------------

## G13. Unseen-grid export manifest (item 7)

**Records:** reports/data/unseen_grids.json.

**What it measures:** the export manifest of the unseen grids: acetanilide (144 nodes),
glycol (1728 nodes), and acetanilide24 / acetanilide24s8 (225 points each).

No citation found in README/SUMMARY/DESIGN/docs.

Only the producing script benchmarks/unseen/export_grid.py is named, at
docs/quickstart.md:391-392 and 459. The counts at SUMMARY.md:984-985 (1,872 nodes, 7,488
optimizations) are item 7's own run totals and are not counted.

---------------------------------------------------------------------------------------------

## Counts

| Group | Citations | Notes |
|---|---|---|
| G1 item8 | 17 | |
| G2 heldout | 12 | plus 4 ambiguous "234" lines |
| G3 stopping | 6 | plus 4 Phase-1 blocks with no record |
| G4 convergence | 17 | |
| G5 linearity | 20 | |
| G6 end_to_end | 4 | |
| G7 joint vs separate | 23 | |
| G8 relaxed scans | 7 | all cross-listed with G7 |
| G9 mm_mode | 3 | |
| G10 ap1_sidecar | 11 | |
| G11 hysteresis | 4 | |
| G12 reference_branch_check | 0 | |
| G13 unseen_grids | 0 | |
