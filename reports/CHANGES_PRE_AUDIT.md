# Pre-audit changes: every number that moved, and why

Assembled by the coordinator from the per-item fragments in
`reports/changes/`, which hold the full tables, methods and reproduction
commands. **Direction of travel, stated up front: this work made the
project's claims smaller, not larger, in almost every case.**

Branch `pre-audit-fixes`. Env `parametrizani2` (a clone of
`parametrizani_package`, verified to reproduce the suite identically - see
`ENV.md`). Suite: **874 passed, 2 skipped, 0 failed** after the ccssco rebuild
promoted (it was 737 passed / 4 failed, the 4 being the new ground-truth guards
correctly reporting that the d = 3 grid had not yet been rebuilt). No test was
weakened, skipped or deleted at any point.

*Corrected 2026-12-10 (audit item 9): the 874 was wrong when written. The
audit counted 926 passed / 2 skipped in the working tree and 908 / 20 on a
clean `git archive` of the same commit, 928 collected in both, and found the
three totals then published in this repository (874 / 906 / 571) all wrong
(`audit/AUDIT_REPORT.md`). Suite totals are no longer quoted as a standing
claim: run `python -m pytest -q -p no:randomly`, or read the CI run.*

---

## 0. The one finding that explains most of the others

**The ANI-2x ground-truth grids were built single-*template*, not single-start.**
`benchmarks/ground_truth/generate.py` cached one ETKDGv3 conformer and twisted
it to every node, so `SetDihedralDeg` rotated a branch rigidly and the
**non-driven rotamer stayed frozen at one value across the whole grid**
(butanol's C-C-C-O-H at -59.94 deg at every node; ccssco's S-C-O-H at -175.83
at every node). That is a systematic, target-dependent error - exactly the
shape the fitted constant `c0` cannot absorb.

**The shipped package never had this defect.** `conformers.RDKitSequentialGenerator`
re-embeds with a fresh ETKDG seed per start *and* presets the non-driven
rotamers. Two code paths did the same job; only the benchmark's was wrong.

Measured bias (mean-centred RMS, the part that pollutes an RMSE):

| grid | bias | the floor it was used to measure | nodes on the best branch |
|---|---|---|---|
| butane d=1 | 0.005 | 0.0166 | 100% |
| butanol d=2 | **0.472** | 0.325 | 48% |
| ccssco d=3 | **2.144** | 1.622 | 31% |

For butanol and ccssco the reference carried **more target-dependent error than
the quantity it was measuring**, so those floors bounded nothing.

**Independent confirmation, needing no reference recomputation:** all three
molecules are achiral, so `E(-phi) = E(phi)` must hold exactly. The old butanol
grid violated it by **0.797 kcal/mol RMS**, old ccssco by 1.275; the rebuilt
butanol satisfies it to **0.0075**, a 106x improvement. Consequence for
fitting: `c3-c3-c3-oh` phases were 160.3 / 144.7 / 11.3 / 335.1 deg on the old
grid and are **180.00 / 180.01 / 360.00 / 359.99** on the new one - the frozen
rotamer was *manufacturing spurious sine content*, so the asymmetric-phase
freedom was partly fitting an artefact.

### Why so many magnitudes shrank

The old grids carried ~0.47 (butanol) and ~2.14 (ccssco) kcal/mol of structure
the additive basis **cannot represent**, which gave corrupted or over-flexible
fits somewhere to hide and licensed large, nearly-cancelling coefficients. So a
bad reference did not merely add noise: it **systematically inflated every
damage magnitude and every method advantage** in the Phase 3 validation.

| claim | contaminated grid | clean grid |
|---|---|---|
| stopping rule | "never fires" | fires at d=2, having missed by **0.0003** |
| `corr_statistic` max vs median | a documented distinction | **vanishes entirely** |
| instance-keying damage (driven permuted) | 17 kcal/mol | 1.66 |
| instance-keying damage (non-driven only) | **24 kcal/mol** | **1.45** |
| joint-vs-separate advantage | +0.10 to +1.84 | +0.02 to +0.93 |

---

## 1. Claims withdrawn or rewritten

| claim as published | status |
|---|---|
| "Points to beat GAFF2 are **exactly linear in d** (20 at d=2, 30 at d=3)" | **WITHDRAWN.** Those are identically `n_min`, the first N at which a fit was attempted, so the crossing was *censored from below*. Re-measured from the true floor: butane **12** (IQR 10-13), butanol **14.5** (IQR 13-18); ratio **1.21, not 2.0**. Worse, the GAFF2 bar is 0.07 / 0.75 / 3.20 kcal/mol at d=1/2/3, so "N to beat GAFF2" crosses a *different threshold at each d* and cannot carry a scaling law at all. |
| "The joint fit beats separate 1-D scans, 95-100% of draws" | **REWRITTEN.** The published "separate" fits were **fixed slices** of the d-dimensional grid with the other torsions pinned, which is a strawman and is *not* what v1 does (v1 relaxes them). Against relaxed scans given their best protocol: gap +0.047 / +0.791 / +0.142 / +0.088, win rate **80 / 100 / 90 / 75%**. On the primary cost axis (equal *reference optimizations*) butanol `nominal` is **a tie** (+0.0195 against a draw SD of 0.047): three decisive cells plus one null, not four wins. |
| "At d=3 the separate fit is worse than doing nothing" | **STRUCK.** True of a fixed slice (3.267 vs GAFF2's 3.198), false of a relaxed 4-start scan (**2.661**). |
| "In `shared` mode the separate approach breaks outright" | **PARTLY STRUCK.** Holds on butanol, where a relaxed scan reaches 1.322 and does not beat default GAFF2 at all; **fails on ccssco**, where it reaches 2.659, beats GAFF2 and comes within 0.088 of the joint median. |
| "The coupling comes from `E_MM` and geometry relaxation" (DESIGN 1) | **REFUTED.** A joint fit trained on exactly the separate fits' points buys **nothing** in `nominal` mode (-0.006 to -0.169 in 5 of 6 cells) while coverage is worth +0.109 to +0.766. Controls are full rank, cond 7-14. **The recommendation to fit jointly survives** (`shared` mode dominates by +0.676 to +4.499) but the mechanism is **torus coverage** plus **identifiability of the shared basis**, not coupling. This is what the additive form predicts: with no cross terms, a point on the `phi_1` line carries almost no information about `phi_2`'s series. |
| "`2*d*nmax` is the hard minimum" (thesis guideline, as operationalised here) | **CANNOT BE MET.** Under 5-fold CV the full `gaff` basis is selectable only at ~1.25x its column count: N >= **14 / 27 / 39** (`nominal`, d=1/2/3) and **39 / 89 / 64** (`shared`), against 10 / 20 / 30. True at every fold count tested including leave-one-out. At `N = 2*d*nmax` the forced full basis is rank-deficient in **100%** of runs. |
| "571 passed, 20 skipped - backend-dependent tests skipping cleanly" | **FALSE, and it was the coordinator's error.** All 20 skips had one cause: `cached_only()` validated the *absolute* paths in `topology.json`, whose files live under a gitignored `work/`. 14 of them asserted the DESIGN 6.1 zeroing invariant - described in DESIGN.md as the most important cross-module requirement in the project - plus 4 silent-failure audit and 2 instance-keying tests. The measurements were real (Phase 3 ran them in a worktree where the fixtures existed); **the permanent guards were vacuous.** Fixed; suite now runs them. |
| "a leftover non-zero wildcard does not leak" (`topology_export.md` 4.4) | **FALSE.** `tleap` decides the wildcard/specific merge by **file order**. With `zero_wildcards=False`, 26 of butane's 27 `c3-c3` terms keep **1.100 kcal/mol** of GAFF energy that `E_MM` removed. Not fixed; warned loudly and pinned by three tests. |
| "the fixed slice is the v1 approach" (`validation.md` 4) | **FACTUAL ERROR about v1**, whose own code relaxes the other degrees of freedom. Corrected. |

---

## 2. Numbers: old -> new

Full-grid-fit floors and GAFF2 baselines, all verified independently by the
coordinator with `gtfit.full_grid_fit` / `consistent_full_grid_fit`.

> **Every "floor" in this section is the superseded definition** — the greedy
> term search at the stored row order. The floor became the **basis minimum**
> on 2026-12-06; the section "Floor definition" at the end of this file has
> every one of these numbers restated old → new. This section is left as the
> record of the grid rebuild, which is what it is about.

| quantity | old | new | reason |
|---|---|---|---|
| GAFF2 baseline, butane | 0.0705 | 0.0693 | grid rebuilt multi-start |
| GAFF2 baseline, butanol | 0.7538 | 0.7615 | grid rebuilt multi-start |
| floor, butane index/nominal | 0.0166 | **0.0171 (WORSE)** | protocol noise only (float32 grid vs float64 package default, 0.005 centred RMS); butane has no non-driven rotamer |
| floor, butane index/shared | 0.0094 | 0.0054 | grid rebuilt |
| floor, butane type/nominal | - | 0.0267 | new convention |
| floor, butane type/shared | - | 0.0112 | new convention |
| **floor, butane consistent/shared** | - | **0.0092** | new reference configuration |
| floor, butanol index/nominal | 0.3951 | 0.2997 | grid rebuilt |
| floor, butanol index/shared | 0.3254 | 0.2253 | grid rebuilt |
| floor, butanol type/nominal | 0.4238 | 0.3567 | grid rebuilt |
| floor, butanol type/shared | 0.3647 | 0.2722 | grid rebuilt |
| **floor, butanol consistent/shared** | 0.2971 | **0.2158** | **new reference configuration** |
| GAFF2 baseline, ccssco | 3.1982 | **2.6769** | grid rebuilt multi-start |
| floor, ccssco index/nominal | 1.8302 | 1.7546 | grid rebuilt |
| floor, ccssco index/shared | 1.6217 | 1.5006 | grid rebuilt |
| floor, ccssco type/nominal | - | 1.7546 | new convention (index == type here) |
| floor, ccssco type/shared | - | 1.5003 | new convention |
| **floor, ccssco consistent/shared** | - | **1.5006** | new reference configuration |
| ccssco usable nodes | 5,828 / 5,832 (4 failures) | **5,832 / 5,832 (0 failures)** | multi-start also recovered the 4 `FixInternals` non-convergences |
| reference noise floor, butane | 0.005 | **< 1e-07** | multi-start rebuild |
| reference noise floor, butanol | 0.472 | **8.1e-08** | multi-start rebuild |
| mirror-symmetry violation, butanol | 0.797 | **0.0075** | multi-start rebuild |
| mirror-symmetry violation, ccssco | 1.2745 | **0.1248** (max 4.055) | multi-start rebuild - improved 10x but **NOT clean**; see below |
| `to_frcmod` unexportable constant, butane shared | 6.1416 | **3.6797** | summed per parameter *set* instead of per *instance* |

The rebuild improves the floor by **16-31% under every one of the five zeroing
conventions** at d=2, so the headline does not depend on the zeroing question.
At d=3 index-level and type-level zeroing are **numerically the same**
(index-minus-type `E_MM` centred RMS **0.0008**, max 0.034, 7 terms either
way), so Defect B is a d=2 problem only.

### Two d=3 results that weaken the claims

**1. The fitted surface's advantage over default GAFF2 at d=3 is 25% smaller
than published.** The GAFF2 baseline fell much further than the floor did:

| | old | new | at the corrected floor definition |
|---|---|---|---|
| GAFF2 baseline | 3.1982 | 2.6769 | 2.6769 |
| full-grid floor (`shared`) | 1.6217 | 1.5006 | **1.4986** |
| **improvement the method delivers** | **1.5765** | **1.1763** | **1.1783** |

So most of what looked like the method's d=3 advantage was the contaminated
reference making *default GAFF2* look worse than it is.

**2. The d=3 grid is improved but NOT clean, and `n_starts = 4` is the reason.**
Mirror-symmetry violation falls from 1.2745 to **0.1248 kcal/mol RMS, but with
a maximum of 4.055** - so individual nodes are still on the wrong branch. This
is exactly what `reports/conformer_benchmark.md` predicted: `n_starts = 4` is
validated at d=2 and **explicitly not at d=3** (0.066 mean, 0.347 p95 gap to
the best branch, best branch at only 78% of targets). The rebuild's own
`branch_gap` agrees: median 5e-09 but **max 7.08 kcal/mol**.

**So the d=3 noise floor is ~0.12 kcal/mol, not the < 1e-07 of d=1 and d=2** -
about 8% of the 1.50 floor it is used to measure. Tolerable, and far better
than the 2.14 it replaces, but **d=3 differences below ~0.12 kcal/mol are not
resolved**, and the 4-vs-8-start check that would settle how much remains was
never run (its agent died). Any d=3 number should carry that caveat.

**The reference floor is now the fully consistent `shared` configuration**
(type-level zeroing + type-level instance list). The justification is
specification, not the number: `E_MM` has the GAFF energy of 27 butanol
torsions removed, so a design matrix carrying only 18 of them is being asked to
reproduce energy for which it has no basis function, and the fit is misspecified
regardless of what comes out. That it is also the lowest of the five is a
consequence.

---

## 3. Bugs found and fixed

| # | bug | magnitude | status |
|---|---|---|---|
| 1 | Grid generator cached one ETKDG template, freezing the non-driven rotamer | 0.472 / 2.144 kcal/mol of reference error | fixed; generator removed; permanent mirror-symmetry and rotamer-coverage guards added |
| 2 | Model selection keyed on **atom numbering** (ties broken by visit order) | relabelling butane left the driven `c3-c3-c3-c3` set **empty**, 0.25 kcal/mol on `c3-c3-c3-hc`, worst `dPK` 0.196, at identical training energy | fixed (driven-first, sorted) -> 7.4e-15 |
| 3 | Instance angles keyed by **position**; permuting only the non-driven positions passed the guard **silently** | butanol 0.376 -> **24.20**, ccssco 2.373 -> **134.83** kcal/mol, with training RMSE **unchanged** | fixed: every instance re-measured from its own `(i,j,k,l)` when geometry is present; loud warning when it is not; `instance_quartets` now shipped in every grid |
| 4 | 20 invariant tests silently skipped on any clean checkout | the DESIGN 6.1 guard was **vacuous** | fixed; 48 passed / 0 skipped in those modules |
| 5 | `to_frcmod` understated the unexportable constant | 6.1416 vs 3.6797 kcal/mol in the shipped frcmod's free-text line | fixed |
| 6 | `angle_source` silently ignored in `shared` mode; `'ref'` raised a misleading error | - | fixed |
| 7 | Periodic de-dup bucket key was not periodic (`+180-1e-7` vs `-180`) | two points where there should be one | fixed |
| 8 | Exported `PHASE` could render `360.0000`, and `+0`/`-0` depended on numbering | shipped file not reproducible | fixed |
| 9 | `verify_frcmod_round_trip` reported a false failure on an exact round trip | - | fixed |
| 10 | **`cond_warn` was 1.0e8, three orders of magnitude too loose to fire on the ill-conditioning it exists for**, and no diagnostic existed for the symptom that actually matters — the exported amplitudes | the reference 1-butanol `shared` fit sits at cond **5.29e4** with `sum|PK|` **7,123.86** and `max|PK|` **1,632.96** for a 7.10 kcal/mol correction range *(6.83: corrected 2026-12-10, from the 2026-11-30 measurement in §5 below; 7,123.86 / 6.83 is the 1,043x quoted here, where 7.10 would give 1,003x. `reports/data/cancellation_table.json` now describes the fit regenerated on the branch-consistent grids, where this row reads 6.62)*: **1,043x cancellation**, formally full rank, no warning | **fixed**: `cond_warn = 1.0e3`, new `cancellation_warn = 10.0` / `cancellation_severe = 100.0`, four new `FitResult` fields, 11 tests (DESIGN 3.8a) |
| 11 | `zero_wildcards=False` leaks through `tleap`'s file-order merge | **1.100 kcal/mol** on 26 of 27 `c3-c3` terms | **not fixed**; warned and pinned |

Invariants that **held** unchanged: reversed dihedral `a-b-c-d` vs `d-c-b-a` end
to end; `shared` summation over a methyl's three instances, through `tleap`, to
<1e-5 kcal/mol at IDIVF 1 and 3; tied dihedrals collapsing to one parameter set;
four distinct quartets on one central bond each getting exactly one explicit
zero; proper-vs-improper spelling collisions not suppressing a zero; and all
four index conventions (mol2 1-based, prmtop/ParmEd/OpenMM/RDKit/ASE 0-based)
agreeing atom for atom.

---

## 4. Not done

| item | state |
|---|---|
| **1. Held-out stopping rule** | **DONE** (second attempt, after the first agent died with zero commits). Fires **8/8 at d=3** where the specified rule fires 0/8; 20/20 at d=2; **0/20 at d=1** with shipped settings on a 36-node grid. Stop-N insensitive to `cv_tol` (<3% vs the specified rule's 46%), confirming it watches prediction not model churn. Caveats: 6 of 8 d=2 runs stop exactly at the earliest eligible N, and the d=3 gap sits *at* the d=3 noise floor. **Correction to an earlier entry in this file:** "fires at d=2 having missed by 0.0003" described one seed on one grid; measured properly the specified rule fires **14/20** with stop-N 114-396. |
| **2. Shared-model convergence** | **DONE.** DESIGN 5.2's premise was right, its conclusion too strong: a surrogate for the shared columns does exist (R² median 0.9993, min 0.8256) but is off by **44x** the tolerance at d=2 and **226x** at d=3, so that route is dead. The held-out points dissolve the problem instead, being computed points that carry every instance angle. `ProductionFitter.evaluate` now raises in `shared` mode instead of silently substituting. Re-measured cost of the nominal stop got **worse**: +0.0368 -> **+0.0407**, margin 3.0x -> **4.7x thinner**. |
| ~~**NEW: d=3 `shared` cannot reach its own floor**~~ | ~~At no budget up to N=480 does the d=3 `shared` fit come within 0.1 kcal/mol of its 1.5006 floor (best 1.6485). **+0.148 of the measured stop gap is unreachable at any budget** - a ceiling, not a schedule.~~ **RETRACTED (audit finding 20): it is a schedule, and the probe stopped at 8% of the grid.** Against the corrected floor of **1.4986** the gap closes **+0.1808 -> +0.0000** over N = 240 -> 5832, first within 0.1 at **N = 600** (10% of the grid). The probe's own 1.6485 at N = 480 is beaten by a uniform draw (1.6086), but **not** across the threshold, so "never within 0.1 at any budget tested" *is* literally true at N = 480. See the "Floor definition" section below and `tests/test_d3_is_a_schedule.py`. |
| **NEW: the per-parameter budget does not work as one number** | The brief asked for the fallback budget "expressed per free parameter, not as a constant". Measured factors: 0.8 / 1.8 / 6.2 (`nominal` d=1/2/3), 0.2 / 1.8 / never (`shared`). Structural: points scale with torus volume, parameters with the torsion inventory, and the inventory is **not monotone in d** (butanol 71 `shared` columns at d=2, ccssco 51 at d=3). `RECOMMENDED_POINT_BUDGET_FACTOR = 4.0` ships labelled and **not** as the default. |
| **5. ccssco rebuild** | **DONE**, driven by the coordinator after the agent died. Resumed from the surviving 2,480-point store, 49 min wall / 66,907 CPU-seconds for the remaining 3,352 nodes at 9 workers; promoted; all three grids now `multi-start/rdkit-sequential`, `n_starts=4`, every node usable. The four guards are green. **The 4-vs-8-start residual check at d=3 was NOT run** (agent died), so the d=3 residual is measured but not bounded. |
| **7. Unseen molecules** | **NOT DONE.** Held off the queue to keep cores free for the rebuild, then blocked by the auth failure. |
| **8. `sobol` vs `grid-random`, `cv_tol`** | **NOT DONE** on unseen molecules, so **the defaults are unchanged**, which is the documented fallback: `grid-random` and `cv_tol=1e-4` still ship. Agent I's fold study does recommend keeping `n_folds=5`. |
| **9. MD populations** | **NOT DONE** (scheduled after Parts 1-3). |

> **Correction, 2026-12-10 (audit item 12). This table is the state of
> 2026-11-24 and three of its rows went stale without being corrected here.**
> Nothing above is deleted.
>
> - **Item 7 was done**: acetanilide (`d = 2`) and ethylene glycol (`d = 3`)
>   were run end to end through the CLI; `reports/changes/item7_unseen_molecules.md`.
> - **Item 8 was done, and the defaults did change**: `SamplingSettings.mode`
>   is `sobol` (`grid-random` stays available as the mode that reproduces
>   Hopkins); `cv_tol` stays `1e-4`; `reports/changes/item8_defaults.md`. So
>   "the defaults are unchanged ... `grid-random` and `cv_tol=1e-4` still
>   ship" is wrong about the sampler. *(Re-measured on the current grids on
>   2026-12-10: `sobol` is better or equal in 41 of 42 cells, so the
>   pre-registered "every cell" criterion was not met as written, and
>   `sobol` stays the default by owner decision (2026-12-10);
>   `reports/data/remeasure_item8_defaults_decision.json`. This line read
>   "Being re-measured on the current grids" until 2026-12-10.)*
> - **Item 1's row** (added 2026-12-10): its "6 of 8 d=2 runs stop exactly at
>   the earliest eligible N" did not match its own record, which had 20 runs,
>   10 (`nominal`) and 5 (`shared`) of them at the first eligible `N`. On
>   the current grids the held-out rule fires 40/40 at d=3 and 100/100 at
>   d=2, with 73/100 and 40/100 d=2 stops at the first eligible `N`; the
>   specified rule fires 20/20 at d=2 and 2/8 at d=3
>   (`reports/changes/final_remeasurement.md` §4).
> - **Item 9 was done**: `reports/changes/item9_md_populations.md`, then
>   items 9b-9e. Its thermal-fidelity verdicts were later retracted (0.5 ps
>   equilibration; `reports/SUMMARY.md` §-1).
> - **Item 5's 4-vs-8-start check at `d = 3`** was never run, and is now
>   superseded rather than pending: since 2026-12-10 every node's `E_ref` is
>   the lowest constrained minimum over its own and its neighbours' starts,
>   and ccssco's mirror violation is 0.0006 kcal/mol RMS on `E_ref`
>   (`reports/changes/branch_consistent_eref.md`,
>   `reports/data/mirror_by_surface.json`).
> - The retracted d=3 "ceiling" row: on the current grid the gap is first
>   under 0.1 at **N = 360**, not 600, and closes monotonically to 0.0000
>   (`reports/data/d3_learning_curve.json`).

### Reproduction

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
$PY -m pytest -q
$PY benchmarks/ground_truth/rebuild_multistart.py --molecule ccssco \
      --workers 10 --n-starts 4 --base-seed 1000 --promote
```
Per-item commands are at the end of each fragment in `reports/changes/`.

---

## 5. Post-audit remediation: numbers changed (coordinator-owned files)

Recovered from the worktree of an agent an API error terminated mid-sentence;
three of its commits had never been merged. Every value below was verified
against committed data before transcription, not taken from the agent's
summary.

### `DESIGN.md` 3.8a - the cancellation table, ten of thirty cells

The audit said six wrong cells; measuring the whole table gives **ten**,
because the audit checked four of the table's five numeric columns and left
`cond` out. Both of DESIGN's thresholds are documented as "set from that
table". Corrected numbers move **neither** threshold, so this is a
documentation fix, not a recalibration.

| row | column | old | new | exact |
|---|---|---|---|---|
| butane `nominal` | cond | 1.015 | **1.018** | 1.018470752841085 |
| butane `nominal` | `sum|PK|` | 1.70 | **1.74** | 1.7420675587073382 |
| butane `nominal` | `max|PK|` | 1.50 | **1.45** | 1.4485922327662053 |
| butane `nominal` | corr. range | 3.13 | **3.16** | 3.161017471618834 |
| butane `shared` | corr. range | 3.66 | **3.14** | 3.1432084568514256 |
| 1-butanol `nominal` | `sum|PK|` | 4.45 | **4.26** | 4.264739621322532 |
| 1-butanol `nominal` | `max|PK|` | 1.51 | **1.54** | 1.5437208896953447 |
| 1-butanol `nominal` | corr. range | 6.80 | **6.56** | 6.564963769691531 |
| 1-butanol `nominal` | ratio | 0.7 | **0.65** | 0.6496211968467451 |
| 1-butanol `shared` | corr. range | 7.10 | **6.83** | 6.831937223585555 |

Reason: the `nominal` rows and the `correction_range` column drifted,
consistent with their having been computed at a different time from the
`shared` amplitudes beside them. Both `ccssco` rows were right in all five
columns. Twenty of thirty cells were right.

Also in 3.8a, from the same measurement:

| claim | old | new | reason |
|---|---|---|---|
| row count in the lead-in | "all **five** fits" | "all **six** fits" | the table has six rows (3 molecules x 2 modes) |
| `cancellation_warn` margin | "14x over the healthiest fits (0.7)" | "**13x** over the healthiest fits (**0.55-0.75**)" | followed the wrong cells; the tightest real margin is 10/0.7473 = 13.4x |
| ratio column precision | mixed 1 dp (0.5, 0.7, 0.7) | 2 dp (0.55, 0.65, 0.75) | DESIGN mixed rounded and truncated conventions in one column, which is what made the wrong-cell count ambiguous (six, ten or eleven depending on the rule) |

I verified the one cell whose conviction depended on the rule. Fragment 19.2
reported 1-butanol `nominal`'s ratio as a measured "0.65", which at one
decimal *rounds to* the 0.7 DESIGN printed and so would have been forgiven.
The exact value is **0.6496**, which rounds and truncates alike to 0.6, so the
cell is genuinely wrong. The fragment's "0.65" was its own 2 dp rendering.

### `reports/SUMMARY.md` 2 - the crossing-point row

| claim | old | new | reason |
|---|---|---|---|
| d=3 crossing cell | "not yet re-measured" | median **21.0** (IQR 18.5-24.5, min 11, 20 runs, 0 never crossed) | **false when written.** The number was in `reports/data/linearity_ccssco.json` from the same study, same config, same sampler and same run count as the two cells that were published |
| scaling statement | two points, "1.21, not 2.0" | three points, **12 / 14.5 / 21.0** = **1.21x then 1.45x** against 2x for linear | the d=3 cell completes it; still sublinear |
| provenance caveat | "with reduced term sets so that fits can start below `2*d*nmax`" | "with `n_min = 4`, 2.5x to 7.5x below the `2*d*nmax` hard minimum" | **both halves wrong.** Every cell is the full shipped term set, periodicities {1,2,3,4,6}, exactly `FitSettings().periodicities`; `n_min_used = 4` is recorded in all three linearity JSONs. The caveat was also backwards about direction: the genuinely reduced `n123` set gives **lower** counts where it differs (13.0 vs 14.5 at d=2, 20.5 vs 21.0 at d=3), so reduction was neither used nor needed |
| d=2 cell, newly disclosed | (unnamed cell) | `nominal`/Sobol **14.5** is the best of four; shipped `shared`/Sobol is **16.0**, and grid-random gives 17.0 / 18.0 | the table named no cell, so 14.5 read as "the" number while the shipped design mode is 1.5 points worse at the same sampler. The d=1 row is not affected: three of its four cells give 12.0 |

### Not changed, with the measurement attached

The frcmod export claim was already corrected to **1.27e-03 kcal/mol** (~39x
inside the 0.05 target) from the retracted 6e-05 / "800x inside". The
re-measurement adds two things and raises one shipping decision, recorded in
DESIGN 3.8h rather than acted on.


### Audit findings 2 and 3 — verified on the molecule they were raised on

Finding 11's fix (A) was proved on acetanilide (7 undriven quartets → 0). The
auditor's figures came from guaiacol, so closing it there was a fix believed
rather than checked. Measured on the auditor's own `ligand.mol2` and recorded
driven pair:

| quantity | old (whole inventory) | new (consistent set) |
|---|---|---|
| guaiacol inventory instances fitted | 31 | **4** |
| quartets exported | 11 | **2** |
| exported-but-never-zeroed quartets | **9** (auditor's count, reproduced exactly) | **0** |
| of those, on aromatic ring bonds | 8, incl. `ca-ca-ca-ca` | **0** |
| undriven central bonds | `c3-os`, `ca-ca` | **none** |

Not re-measured: 0.1801 kcal/mol and 56.97 deg, which need a fresh guaiacol
grid and fit. The mechanism behind both is the `ca-ca-ca-ca` record, which is
no longer written.

Guard: `tests/test_guaiacol_export_zeroing.py`, 4 tests, 0.07 s, no AmberTools
needed (the auditor's inputs are committed under `audit/G_runs/`).

---

## Floor definition — the published floor is now the basis minimum (2026-12-06)

**Audit finding 1, the half about the floor itself.** Until this change
`gtfit.FLOOR_SETTINGS_OVERRIDES` left `term_search` at its production default,
so every published floor was *the greedy term search at whichever row order the
grid happened to be stored in*. `fitting._fold_indices` partitions the CV folds
by row **position**, so the fold split and therefore the selected model moved
with that order; on all five grids some reordering of the same points got
*below* the published value. A number a reordering gets below is not a floor.

The floor is now `term_search="none"` — unregularized least squares with every
periodicity present, on every usable node. The full basis contains every term
set the search could have chosen, so its residual is a **lower bound on all of
them**. Production is untouched: `FitSettings().term_search == "greedy"` and
`ridge_auto is True`, pinned by a test.

Code: `benchmarks/validation/gtfit.py`. Measurement:
`benchmarks/validation/floor_definition.py` →
`reports/data/floor_definition.json` (7 grids × 3 published design modes × 10
row permutations, seed 20261206). Tests:
`tests/test_floor_is_the_basis_minimum.py` (71). The superseded quantity is
still measured by `benchmarks/validation/floor_lottery.py`, whose output is
**bit-identical** after the change because it now passes `term_search="greedy"`
explicitly.

### Every floor: old → new

`shared` is `consistent_full_grid_fit` (type-level zeroing + type-level
instance list), which is the reference configuration and the source of every
headline number.

| floor | old (greedy, stored row order) | **new (basis minimum)** | columns old → new | `cond` old → new |
|---|---|---|---|---|
| **butane, consistent/shared** | 0.0092 | **0.0042** | 19 → 31 | 9.2e5 → 4.3e6 |
| **1-butanol, consistent/shared** | 0.2158 | **0.2085** | 53 → 71 | 5.3e4 → 6.0e4 |
| **ccssco, consistent/shared** | 1.5006 | **1.4986** | 41 → 51 | 1.8e2 → 1.9e2 |
| **acetanilide, consistent/shared** | 0.7806 | **0.6591** | 33 → 61 | 4.6e2 → 1.9e4 |
| **glycol, consistent/shared** | 0.6545 | **0.5991** | 23 → 51 | 6.5e4 → 1.2e5 |
| butane, index/nominal | 0.0171 | 0.0171 *(unchanged)* | 11 → 11 | 1.01 |
| butane, type/nominal | 0.0267 | 0.0267 *(unchanged)* | 11 → 11 | 1.02 |
| 1-butanol, index/nominal | 0.2997 | 0.2979 | 15 → 21 | 1.04 |
| 1-butanol, type/nominal | 0.3567 | 0.3550 | 17 → 21 | 1.04 |
| ccssco, index/nominal | 1.7546 | 1.7536 | 23 → 31 | 1.07 |
| ccssco, type/nominal | 1.7546 | 1.7536 | 23 → 31 | 1.07 |
| acetanilide, index/nominal | 1.6264 | 1.6125 | 13 → 21 | 2.05 → 2.37 |
| glycol, index/nominal | 0.6966 | 0.6955 | 15 → 21 | 1.02 → 1.35 |
| acetanilide24 (24 deg/4), shared | 0.8484 | 0.7979 | 33 → 61 | 1.4e4 |
| acetanilide24s8 (24 deg/8), shared | 0.5807 | 0.5355 | — → 61 | 1.4e4 |

*Reason for every row: the definition changed, deliberately. No grid, no
reference energy and no fitting code moved — `floor_lottery.json` reproduces to
0.0 and the `d = 1` v1 regression is byte-identical to its committed record.*

**butane in `nominal` mode is unchanged because the greedy search already kept
all 11 columns there.** The lottery is a property of *discarding* terms, and
where nothing is discarded there is nothing to discard differently.

### Everything derived from a floor: old → new

| quantity | old | **new** | reason |
|---|---|---|---|
| improvement over GAFF2, butane (§4 table) | 0.060 | **0.065** | `0.0693 - floor` |
| improvement over GAFF2, 1-butanol | 0.546 | **0.553** | `0.7615 - floor` |
| improvement over GAFF2, ccssco | 1.176 | **1.178** | `2.6769 - floor` |
| improvement over GAFF2, acetanilide | 1.130 | **1.251** | `1.9104 - floor` |
| improvement over GAFF2, glycol | 0.509 | **0.564** | `1.1635 - floor` |
| gap at stop, d=3 held-out `nominal` (median) | +0.120 | **+0.121** | stopping RMSE unchanged; floor −0.00098 |
| gap at stop, d=3 held-out `shared` (median) | +0.274 | **+0.276** | floor −0.00209 |
| gap at stop, d=2 specified rule (median) | +0.009 | **+0.010** | floor −0.00164 |
| gap at stop, d=2 held-out `nominal` (median) | +0.014 | **+0.016** | floor −0.00164 |
| gap at stop, d=2 held-out `shared` (median) | +0.071 | **+0.079** | floor −0.00736 |
| d=3 learning curve, floor | 1.5006 | **1.4986** | definition |
| d=3 learning curve, gap at N=480 | +0.0861 | **+0.1100** | re-measured; both sides moved |
| d=3 learning curve, first N within 0.1 | 480 | **600** | re-measured |
| d=3 learning curve, `gap_closes_monotonically` | true | **false** (one rise, +0.0020 at N=480) | re-measured |
| reflection repair, acetanilide 30 deg `shared` | 0.7806 → 0.8688 (+0.0882) | **0.6591 → 0.6690 (+0.0099)** | both sides are floors |
| reflection repair, acetanilide24 `shared` | 0.8484 → 0.5716 | **0.7979 → 0.5195** | both sides are floors |
| reflection repair, acetanilide24s8 `shared` | 0.5807 → 0.5593 | **0.5355 → 0.5142** | both sides are floors |
| reflection repair, acetanilide 30 deg `nominal` | 1.6264 → 1.6011 | **1.6125 → 1.5843** | both sides are floors |
| drop defective nodes, acetanilide 30 deg | 0.8235 (+5% vs floor) | **0.6539 (−0.8% vs floor)** | both sides are floors |
| drop defective nodes, acetanilide24 | 0.5362 (−37%) | **0.5113 (−36%)** | both sides are floors |
| drop defective nodes, acetanilide24s8 | 0.5325 (−8%) | **0.5097 (−4.8%)** | both sides are floors |
| acetanilide unconstrained `n=6` amplitude vs its floor | "three times" (2.454 / 0.7806) | **3.7x** (2.454 / 0.6591) | floor is lower |
| ridge cost, acetanilide 30 deg, shipped / **floor** | not published | **1.19x** (0.7875 / 0.6591) | new column; the old "1.01x" was shipped / *unregularised greedy* and is relabelled, not changed |
| d=3 reference-noise fraction denominator | 1.5006 | **1.4986** | floor is lower |

Row-order spread of the floor, 10 permutations, `shared`: **1.5e-12** (butane),
1.5e-13 (1-butanol), 3.6e-15 (ccssco), 8.5e-14 (acetanilide), 3.5e-13
(glycol) — against **0.0123 / 0.0143 / 0.0103 / 0.4039 / 0.0144** for the
greedy value over the *same* orders.

### Two claims that did not survive, and one that was mislabelled

1. **"The floors are the optimistic end of a distribution"** (`SUMMARY.md` §4,
   `item8_defaults.md`) — **removed, and it was wrong as well as now
   unnecessary.** Over 10 orders the stored order sits at the 20th percentile
   on butane, 1-butanol and acetanilide (favourable, as claimed) but at the
   **70th on ccssco and the 80th on glycol** — pessimistic on two of five. The
   direction was never systematic.
2. **"'Never within 0.1 of its floor at any budget tested' is not literally
   true"** (`SUMMARY.md` §4 item 7, `item9c` §15.11) — **it is literally true**
   at the budget the probe stopped at. The crossing moved 480 → 600 because
   the full basis is a *worse estimator* at small N (51 columns on 480 points).
   The retraction itself stands: the gap still closes 0.1808 → 0.0000.
3. **"`cv_tol = 0.01` costs +0.054 / +0.356 on the achievable floor"** — the
   numbers reproduce exactly but the label was wrong. A model-selection
   tolerance cannot move a bound with no model selection: the floor is
   identical to six decimals at `1e-4`, `0.01` and `0.05` on all four
   molecules measured. It is a **distance from** the floor, not a cost to it,
   and `audit.cv_tol_floors` now pins `term_search="greedy"` so the quantity it
   measures is unambiguous.

### Conditioning, stated rather than glossed

The full basis is more ill-conditioned than the greedy subset on all five
molecules, and **four of five are above `cond_warn = 1e3`** (ccssco at 1.9e2 is
not). The coefficient vector of a floor fit is therefore meaningless and must
never be exported — §0 of this document is what happens when it is. The
*residual* is a different object: it is the distance from `y` to the column
space, so it does not depend on which member of a near-degenerate solution set
the solver returns. Measured, not argued: across `rcond` from 1e-14 to 1e-6 the
floor is **bit-identical (spread exactly 0.0)** on all seven grids and all three
design modes wherever the solve stays full rank. The one place the sweep moves a
floor is butane at `rcond = 1e-6`, which is above its `1/cond = 2.3e-7`: two
directions are dropped, rank 29 of 31 is reported, and the floor rises to
0.0068 — truncated-SVD regularization, a different and higher bound, not
instability. **No molecule's floor is withheld on stability grounds.** One
caveat is real and is disclosed in the §4 table and DESIGN 3.2a: butane's bound
uses **31 columns on 36 nodes**, close enough to interpolation that the bound is
weak.

### Stored data that was NOT regenerated, and why

Three `reports/data/` files carry floors measured under the old definition and
have not been re-run. Each is labelled in the code that reads it, and the test
suite checks them against the definition they were measured with
(`RECORDED_FLOORS`) rather than the current one, so a regeneration cannot
silently compare the two.

| file | why not | where the current values are |
|---|---|---|
| `unseen_grid_checks.json` | **not regenerable here** — it reads the item 7 `fit` stores for the branch-gap distribution and `work/item7/` is not committed | `floor_dependents.json`; and its own `shared_consistent_full_basis` field already *is* the new floor |
| `item8_defaults.json` | a 10-seed × 5-molecule × 2-mode sweep; nothing in it depends on the floor except the `floors` block | `floor_definition.json` |
| `heldout_{butane,butanol,ccssco}.json` | minutes each; the only floor-dependent fields are `floor*` and `gap_at_stop`, whose restatement is the arithmetic in the table above | this table |

### Reproduction (floor definition)

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
cd <repo>

# the floors, their row-order invariance and their conditioning (CPU, ~12 min)
OMP_NUM_THREADS=1 $PY benchmarks/validation/floor_definition.py \
    --molecule all --permutations 10 --seed 20261206

# the acetanilide floor sensitivities (reflection repair, defective nodes)
OMP_NUM_THREADS=1 $PY benchmarks/validation/floor_dependents.py

# the superseded quantity, unchanged by the above (~8 min)
OMP_NUM_THREADS=1 $PY benchmarks/validation/floor_lottery.py \
    --molecule all --permutations 50

# the d=3 learning curve against the new floor (~1 min)
OMP_NUM_THREADS=1 $PY benchmarks/validation/d3_learning_curve.py

# the d=1 v1 regression must stay exact (worst |delta| 5.556e-07 < 1e-6)
$PY benchmarks/validation/v1_regression.py --json /tmp/v1.json

$PY -m pytest -q -p no:randomly      # 1206 passed, 3 skipped, 0 failed
```

## Sidecar definition — the type-level `E_MM` is a single point at `geom_mm` (2026-12-08)

**Audit finding A-P1, fixed at its actual lever.**
`benchmarks/ground_truth/type_level_emm.py` produced the type-level `E_MM` by
*re-minimising* the type-level-zeroed system from `geom_mm` and **not shipping
the geometry it reached**, while every design matrix built on that sidecar went
on measuring its angles on `geom_mm`. `E_MM` and the angles described two
different geometries. It now takes a **single point at `geom_mm`**
(`--emm-at geom_mm`, the default), so the two agree and the surface is exactly
reproducible from committed files. The superseded definition is kept as
`--emm-at reminimise` purely so the two can be diffed.

**This is not the same change as the floor redefinition above, and the two must
not be conflated.** That one (2026-12-06) changed how a floor is *computed*;
this one changes the `E_MM` surface it is computed *on*. Every row below states
which change a delta belongs to, and rows that moved twice show both steps.

**`mm_mode` is still `"relaxed"` and no production default moved.** Production
`mm.py` in `relaxed` mode already measured its angles on the geometry it
minimised to, so it never carried this defect — settled by measurement in
`reports/changes/ap1_mm_mode_butane.md` and `..._butanol.md`, whose §5 both
recommended exactly this change. Code:
`benchmarks/ground_truth/type_level_emm.py`. Measurement:
`benchmarks/validation/ap1_sidecar.py` → `reports/data/ap1_sidecar.json`.
Full write-up: **`reports/changes/ap1_sidecar.md`**.

Only **three** of the seven grids with a sidecar were affected. The four
`unseen` grids ship identity sidecars (the shipped `mm.py` already zeroes at
the atom-type level) and are byte-identical before and after; so is the
index-level `nominal` mode on all seven. Those are the controls.

### The artefact that was removed, and the reproducibility check

| grid | sd of `old − new` `E_MM` | auditor's sd (`findings_A.md` §4.3) | old sidecar reproducible from committed files? |
|---|---|---|---|
| butane | **0.050213** | 0.0494 | **yes — exactly 0.0 at all 36 nodes, every array** |
| butanol | **0.126084** | 0.1260 | **yes — exactly 0.0 at all 576 nodes** |
| ccssco | **0.000814** | 0.00082 | **yes — exactly 0.0 at all 5,832 nodes** |

The committed new sidecars equal a fresh single point at `geom_mm` to exactly
0.0 at every node on all three grids. The superseded surface is preserved per
node in `reports/data/ap1_sidecar.json` (`preserved_e_mm`).

### Every floor: after the floor redefinition → after this fix

| floor | after 2026-12-06 | **after this fix** | Δ | which change |
|---|---|---|---|---|
| **butane, consistent/shared** | 0.0042 | **0.0039** | −0.000327 (7.8% tighter) | this fix |
| **1-butanol, consistent/shared** | 0.2085 | **0.2024** | −0.006048 (2.9% tighter) | this fix |
| **ccssco, consistent/shared** | 1.4986 | **1.4986** | **+4.9e-6 (looser)** | this fix |
| **acetanilide / glycol / acetanilide24 / 24s8, shared** | 0.6591 / 0.5991 / 0.7979 / 0.5355 | **unchanged** | 0 | identity sidecars |
| butane, type/nominal | 0.0267 | **0.0170** | −0.009740 (**36.5% tighter**) | this fix |
| 1-butanol, type/nominal | 0.3550 | **0.3195** | −0.035492 (10.0% tighter) | this fix |
| ccssco, type/nominal | 1.7536 | **1.7536** | +6.2e-6 (looser) | this fix |
| butane / 1-butanol / ccssco, **index**/nominal | 0.0171 / 0.2979 / 1.7536 | **unchanged** | 0 | not a type-level surface |

*Reason for every row: the sidecar definition changed, deliberately. No grid
geometry, no reference energy and no fitting code moved; the `d = 1` v1
regression is byte-identical to its committed record (180 leaves, 0 changed).*

Conditioning and the ridge: butane's production `shared` fit goes `cond`
9.169e5 → **1.165e3** with the automatic ridge **no longer firing** (1e-7 → 0);
butanol's goes 5.291e4 → 3.252e4 with the ridge still at 1e-4. Both were
predicted by the two `mm_mode` fragments' §5.

### Everything derived from a floor: old → new

| quantity | after 2026-12-06 | **after this fix** | reason |
|---|---|---|---|
| production (shipped) fit, butane `shared` | 0.016990 | **0.015394** | re-measured |
| production fit, 1-butanol `shared` | 0.267741 | **0.257946** | re-measured |
| production fit, ccssco `shared` | 1.688574 | **1.688580** | re-measured |
| improvement over GAFF2, butane | 0.0651 | **0.0654** | `0.0693 − floor` |
| improvement over GAFF2, 1-butanol | 0.5530 | **0.5591** | `0.7615 − floor` |
| improvement over GAFF2, ccssco | 1.1783 | **1.1783** | unchanged at 4 dp |
| improvement over GAFF2, acetanilide / glycol | 1.2513 / 0.5644 | **unchanged** | identity sidecars |
| GAFF2 baselines (all grids) | 0.0693 / 0.7615 / 2.6769 | **unchanged** | `e_gaff2` is not substituted |
| `floor_lottery`, butane `full_basis` → `published` | 0.004195 → 0.009153 | **0.003868 → 0.015394** | both re-measured |
| `floor_lottery`, 1-butanol `full_basis` → `published` | 0.208484 → 0.215840 | **0.202436 → 0.218229** | both re-measured |
| `floor_lottery`, 1-butanol `published_percentile` | 14.0 | **76.0** | re-measured |
| `floor_lottery`, butane `published_percentile` | 14.0 | **40.0** | re-measured |
| greedy-minus-basis gap, butane / 1-butanol / ccssco | 0.0050 / 0.0074 / 0.0021 | **0.0115 / 0.0158 / 0.0021** | re-measured |
| d=3 learning curve, floor | 1.4985532 | **1.4985581** | this fix (+5e-6) |
| d=3 learning curve, gap at N=480 | +0.1100 | **+0.1100** | unchanged at 4 dp |
| d=3 learning curve, total closure | +0.1808 | **+0.1809** | this fix (4th dp) |
| d=3 learning curve, first N within 0.1 | 600 | **600** | unchanged |
| `shared_metric`, butane surrogate error max / x tol | 0.078 / 3x | **0.046 / 2x** | this fix |
| `shared_metric`, 1-butanol surrogate error max / x tol | 1.077 / 43x | **0.894 / 36x** | this fix |
| `shared_metric`, ccssco surrogate error max / x tol | 5.765 / 231x | **5.764 / 231x** | unchanged |
| `shared_metric`, driven columns' `R²` / residual | 0.9999995 / 5e-4 | **exactly 1.0 / exactly 0.0** | the angles now come from one geometry |
| butanol `reference_fit` (unregularised greedy shared) | 0.2158 | **0.2182** | re-measured |
| butanol `nominal_fit` | 0.3567 | **0.3220** | re-measured |
| butanol exported max\|PK\| / sum\|PK\| / cancellation | 1632.96 / 7300 / 1043x | **951.30 / 3864.79 / 559x** | re-measured |
| butane `reference_fit` / `nominal_fit` | 0.0092 / 0.0267 | **0.0154 / 0.0173** | re-measured |
| butane exported max\|PK\| / `cond` | 1103.66 / 9.169e5 | **17.51 / 1.165e3** | re-measured |
| mirror RMS, butane `e_mm` / `delta` | 0.0002 | **0.0006** | re-measured |
| mirror RMS, 1-butanol `delta` | 0.0078 | **0.0075** | re-measured |
| mirror RMS, ccssco `delta` | 0.5442 | **0.5442** | unchanged |

Note on `shared_metric_*.json`: its committed values predated the 2026-12-06
floor redefinition as well, so the "after 2026-12-06" column above is a
measurement made for this change (same harness, current floor definition, old
sidecar) rather than a previously published number. The decomposition is in
`reports/changes/ap1_sidecar.md` §8.

### The MD/export cluster: old → new

`cancellation_table.py` cross-checks every cell three ways — a live refit, the
committed frcmod on disk, and `md_populations_*_forces.json` — so the cluster
moves together or not at all. **It had to move**: a first attempt left it at the
old definition, but `tests/test_md_populations.py::_exported()` calls
`build_force_fields("butanol")`, so *running the suite* re-exports butanol's
frcmods from the live fit. "Leave it alone" was therefore not a stable state.

| quantity | after 2026-12-06 | **after this fix** |
|---|---|---|
| butane `shared`: `cond` / sum\|PK\| / max\|PK\| / ratio | 9.17e5 / 3114.86 / 1103.66 / **991x** | **1.17e3 / 26.29 / 17.51 / 8.33x** |
| butane `nominal` | 1.018 / 1.74 / 1.45 / 0.55 | **1.013 / 1.69 / 1.49 / 0.54** |
| 1-butanol `shared` | 5.29e4 / 7123.86 / 1632.96 / **1043x** | **3.25e4 / 3864.79 / 951.30 / 559x** |
| 1-butanol `nominal` | 1.034 / 4.26 / 1.54 / 0.65 | **1.033 / 4.28 / 1.53 / 0.65** |
| ccssco `shared` / `nominal` | 1.76e2 / 291.74 / 75.46 / 18.2x | **unchanged to 4 s.f.** |
| auto ridge, butane: lambda / ratio / max\|PK\| / fit | 1e-7 / 9.39 / 10.96 / 0.0170 | **0 (none) / 8.33 / 17.51 / 0.0154** |
| auto ridge, 1-butanol | 1e-4 / 4.94 / 4.14 / 0.2677 | **1e-4 / 4.43 / 5.63 / 0.2579** |
| export faithfulness, 1-butanol raw | 1.2693e-03 (39.4x inside 0.05) | **9.9571e-04 (50.2x inside)** |
| export faithfulness, 1-butanol + ridge / `nominal` | 6.8668e-04 / 1.3661e-04 | **3.2323e-04 / 1.1381e-04** |
| export faithfulness, butane raw / + ridge | 1.3087e-03 / 3.2546e-04 | **2.5692e-04 / 2.5692e-04** (one fit) |
| export faithfulness, ccssco raw / + ridge | 3.1665e-04 / 3.4234e-04 | **3.2489e-04 / 3.8788e-04** |
| butane per-type vs total correction range | 2204.38 vs 3.14 (700x) | **35.01 vs 3.16 (11x)** |
| cells of the **original** DESIGN 3.8a table disagreeing with the data | 10 of 30 | **21 of 30** |

`DESIGN.md` 3.8a and 3.8b and `docs/limitations.md`'s cancellation table were
updated to match, and `reports/data/auto_ridge_table.json` (the audit M 5.1
provenance archive) was re-archived: butane's row now records `ridge_used: 0`
and `shared_ridged_rmse == shared_raw_rmse == 0.015394`, because they are one
fit. `benchmarks/md_populations/exported/butane_fitted_ridge.frcmod` was
**re-exported rather than deleted** — M 5.1 asked for a committed artefact
behind every cell of that table and the configuration is still offered — and is
now byte-identical to `butane_fitted.frcmod`.

**Two more claims that did not survive**, both consequences of butane's
amplitudes becoming GAFF-sized:

* **The audit's "phase rounding dominates the raw fits"** attribution. On
  1-butanol phase still leads, by **1.7x** instead of >3x; on **butane it
  reverses** — PK rounding dominates by 20x. The audit's *conclusion* (the
  export error is text precision) is unaffected and is now asserted directly as
  `n_terms` x half a 1e-4 quantum. The 1% agreement with the audit's
  independent prmtop measurement **cannot be re-checked** — the instruments no
  longer see the same force field — so what is pinned is ccssco, whose
  amplitudes barely moved and which still agrees to 5%.
* **"Every `shared` fit is caught by `cancellation_warn = 10`."** butane's is
  now 8.33, *below* the threshold. The threshold still separates the two
  populations and still catches the two genuinely unsafe fits.

### Three claims that did not survive, and one that is now vacuous

1. **"The greedy-minus-basis gap is an order of magnitude worse on the unseen
   molecules"** — **weakened to 3.5x.** The gap roughly doubled on the
   development grids (butane 0.0050 → 0.0115, butanol 0.0074 → 0.0158) while
   the identity-sidecar grids did not move, so `min(unseen)/max(development)`
   falls from **7.52x to 3.50x** and the development gaps are no longer all
   below 0.01. The direction and the ranking survive; the phrase does not.
2. **"`shared`-mode near-degeneracy is not peculiar to 1-butanol"** — **loses
   butane as a witness.** Butane's `cond` falls 9.169e5 → 1.165e3 and its
   max\|PK\| 1103.66 → 17.51, the auto-ridge stops firing, and its
   unregularised and ridged fits collapse onto one number. Most of what butane
   was witnessing was the sidecar's geometry inconsistency being absorbed by
   near-collinear columns. **The claim still holds on 1-butanol** (559x
   cancellation, max\|PK\| 951) and ccssco, so it now rests on two grids.
3. **ccssco's floor got slightly worse** (+4.9e-6). Its type-level and
   index-level zeroing sets are the same 7 torsions, so after the fix its
   type-level sidecar is an exact copy of the grid's own `E_MM`; the whole
   artefact was re-minimisation displacement with no type/index content, and
   the marginally lower pre-fix floor was that displacement fitting slightly
   better rather than information.
4. **`reports/data/mm_mode_{butane,butanol}.json` can no longer be
   regenerated** — the quantity they measure (the re-minimisation displacement)
   no longer exists, so a rerun would report it as 0 and compare a surface with
   itself. They are frozen as the measurement that justified this fix, and
   `tests/test_mm_mode_default_is_unchanged.py` now pins both the pre-A-P1
   floors they quote and the post-fix floors `floor_definition.json` publishes.

### Pinned test values updated

Every one is a deliberate consequence of the definition change; no test was
weakened, skipped or deleted, and two now assert strictly more than before.
The complete list with old and new values is in
`reports/changes/ap1_sidecar.md` §9 — summarised: `AUDITOR_FLOORS` for butane
(0.0092, 0.0042) → **(0.0154, 0.0039)** and butanol (0.2158, 0.2085) →
**(0.2182, 0.2024)**; the development-gap bound `< 0.01` → **`< 0.02`** and the
unseen/development ratio `> 5x` → **`> 3x` and `< 5x`**;
`test_finding_1_is_confined_to_the_development_grids` →
**`test_finding_1_is_fixed_on_every_grid_that_has_a_sidecar`**, now asserting
`emm_at == "geom_mm"`; `REFERENCE_FIT_RMSE` 0.2158 → **0.2182**,
`NOMINAL_FIT_RMSE` 0.3567 → **0.3220**, butanol `max|PK| > 1000` → **`> 900`**
and `sum|PK| > 5000` → **`> 3500`**; and
`test_shared_mode_degeneracy_is_not_butanol_specific` →
**`test_butanes_shared_mode_degeneracy_was_an_artefact_of_the_old_sidecar`**,
which now pins butane as *well* conditioned and fails if the artefact returns.

### Still open, and explicitly not addressed

`reports/changes/ap1_mm_mode_butanol.md` §6 found something **4.4x larger**:
butanol's committed `E_MM` is not branch-consistent across its nodes
(`stored − best branch found` p95 **0.5518**, max **0.9965**). That belongs to
the grid's geometry generation, not to where `E_MM` is evaluated, and
single-pointing at `geom_mm` takes `geom_mm` as given. **Untouched and still
open.**

### Reproduction (sidecar definition)

See `reports/changes/ap1_sidecar.md` § "Reproduce" for the full list. The fix
itself and its measurement:

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
cd <repo>
export OMP_NUM_THREADS=1

# the fix (~3 s for all three grids)
$PY benchmarks/ground_truth/type_level_emm.py --molecule all --workers 8
# the measurement, both surfaces in one process (~13 min)
$PY benchmarks/validation/ap1_sidecar.py --molecule all
# then the dependents: floor_definition, floor_lottery, d3_learning_curve,
# shared_metric x3, and the MD/export cluster (which must move together)

$PY -m pytest -q -p no:randomly      # 1228 passed, 3 skipped, 0 failed
```


## Branch-consistent `E_MM` — the MM side is the lowest restrained minimum at every node (2026-12-09)

**The third change to the floors.**

- The first change was the floor *definition* (2026-12-06).
- The second was the A-P1 *sidecar definition* (2026-12-08).
- This one corrects the *optimiser*: a relaxed scan's `E_MM` at a node is now
  the lowest restrained MM minimum at the node's target angles.

Before this change, every node's MM side was minimised from one start. On 1-butanol and ccssco,
that start often sat in a higher basin of a non-driven rotor than the one its
grid neighbours had found.

- 254 of 576 1-butanol nodes were above the lowest minimum: median 0.150,
  max 1.001 kcal/mol.
- 1398 of 5832 ccssco nodes were above it: median 3.214, max 4.997.
- ccssco's `E_MM` mirror-symmetry violation was 0.543 kcal/mol RMS. It is
  0.002 after the fix.
- This closes the item recorded above as "Still open, and explicitly not
  addressed" (butanol `stored − best branch found` p95 0.5518, max 0.9965).

**Decisions and status:**

- `mm_mode` is still `"relaxed"`.
- The production default `mm_starts` is `"single"`. See Part B below.
- No reference-side data moved.
- The `d = 1` v1 regression is element-for-element identical to its committed
  record: 180 leaves, 0 changed, worst |delta| 5.5556e-07.

**Code and data:**

- `benchmarks/ground_truth/branch_consistent_emm.py`, which writes
  `reports/data/branch_consistent_emm{,_verify}.json`.
- `benchmarks/validation/branch_consistent_floors.py`, which writes
  `reports/data/branch_consistent_floors.json`.
- The superseded MM side is in
  `benchmarks/ground_truth/superseded/pre_branch_fix/`.
- The full write-up is **`reports/changes/branch_consistent_emm.md`**.

**Two other causes moved in the same pass. Each has rows of its own and is
labelled in every table below:**

- **platform switch.** The type-level sidecar is now single-pointed on
  OpenMM's CPU platform. It used to be OpenCL in single precision, which was
  OpenMM's own pick on the development machine. The sidecar moves by at most
  3e-5 and no floor by more than 6e-7.
- **export decimals.** `topology.DEFAULT_PK_DECIMALS` / `DEFAULT_PHASE_DECIMALS`
  went from 4 / 4 to **7 / 6** (owner decision 2026-12-09, DESIGN 3.8h). This
  moves the export text and nothing that is fitted.

### Every floor: after the sidecar definition → after this fix

"branch" marks this fix; "platform" marks the platform switch. The platform
switch moves no floor by more than 6e-7.

| floor | after 2026-12-08 | **after this fix** | Δ | which change |
|---|---|---|---|---|
| butane, consistent/shared | 0.0039 (0.0038684827) | **0.0039 (0.0038686764)** | +1.9e-7 | platform |
| **1-butanol, consistent/shared** | 0.2024 | **0.1877** | **−0.0147** (7.3% tighter) | branch |
| **ccssco, consistent/shared** | 1.4986 | **1.0258** | **−0.4727** (31.5% tighter) | branch |
| acetanilide, shared | 0.6591 | **0.6564** | −0.0027 | branch |
| **acetanilide24, shared** | 0.7979 | **0.8345** | **+0.0366 (looser)** | branch |
| **acetanilide24s8, shared** | 0.5355 | **0.5905** | **+0.0551 (looser)** | branch |
| glycol, shared | 0.5991 | **0.5991** | 0 | no node improved |
| 1-butanol, index/nominal | 0.2979 | **0.2651** | −0.0328 | branch |
| 1-butanol, type/nominal | 0.3195 | **0.2782** | −0.0413 | branch |
| ccssco, index/nominal = type/nominal | 1.7536 | **1.2376** | −0.5160 | branch |
| acetanilide / 24 / 24s8, nominal | 1.6125 / 1.7352 / 1.5760 | **1.6056 / 1.7325 / 1.5736** | −0.007 / −0.003 / −0.002 | branch |
| butane, index/nominal and type/nominal | 0.0171 / 0.0170 | **unchanged** | 0 / <1e-6 | platform |
| GAFF2 baselines, all grids | 0.0693 / 0.7615 / 2.6769 / 1.9104 / 2.7501 / 2.6294 / 1.1635 | **unchanged** | 0 | `e_gaff2` is not touched |

*Why two floors loosened:* the two replaced nodes on each 24° acetanilide grid
put the acetyl methyl in a lower MM rotamer. Their reference side stayed in
the old basin, which this task did not touch. So `delta` became less smooth
there. See the fragment, §3.

Conditioning of the `shared` basis minimum:

| grid | `cond` before → after |
|---|---|
| 1-butanol | 6.0e4 → 7.2e4 |
| ccssco | 1.9e2 → 2.0e2 |
| acetanilide | 1.94e4 → 1.96e4 |

Row-order spread of every basis minimum is still ≤ 1.8e-12.

### Everything derived from a floor: old → new

| quantity | after 2026-12-08 | **after this fix** | which change |
|---|---|---|---|
| production fit (shipped), butane `shared` | 0.015394 | **0.015394** (+1.8e-7) | platform |
| production fit, 1-butanol `shared` | 0.257946 | **0.226784** | branch |
| production fit, ccssco `shared` | 1.688580 | **1.066446** | branch |
| production fit, acetanilide / 24 / 24s8 | 0.7875 / 1.0183 / 1.2155 | **0.8524 / 1.0009 / 0.7412** | branch |
| production auto-ridge λ, butanol / ccssco / 24s8 | 1e-4 / 1e-3 / 1e-3 | **1e-5 / 1e-4 / 1e-4** | branch |
| production cancellation ratio, butanol / ccssco / 24s8 | 4.43 / 3.23 / 4.06 | **8.54 / 8.63 / 8.77** | branch |
| production max\|PK\|, butanol / ccssco | 5.63 / 6.20 | **9.77 / 25.37** | branch |
| gap production − floor, butanol / ccssco | 0.0555 / 0.1900 | **0.0391 / 0.0406** | branch |
| gap production − floor, acetanilide / 24 / 24s8 | 0.1284 / 0.2204 / 0.6801 | **0.1960 / 0.1665 / 0.1507** | branch |
| improvement over GAFF2 (GAFF2 − floor), butanol / ccssco | 0.5591 / 1.1783 | **0.5738 / 1.6511** | branch |
| greedy, stored order (`floor_definition`), butanol / ccssco | 0.2182 / 1.5006 | **0.2087 / 1.0295** | branch |
| greedy, stored order, acetanilide / 24 / 24s8 | 0.7806 / 0.8484 / 0.5807 | **0.8498 / 0.9035 / 0.6696** | branch |
| greedy − basis gap, butanol / ccssco / acetanilide | 0.0158 / 0.0021 / 0.1215 | **0.0210 / 0.0037 / 0.1933** | branch |
| `floor_lottery`, butanol `published` / percentile | 0.218229 / 76 | **0.208702 / 36** | branch |
| `floor_lottery`, ccssco `published` / percentile / permuted spread | 1.500645 / 90 / 0.0103 | **1.029505 / 0 / 5.4e-5** | branch |
| `floor_lottery`, acetanilide `published` / percentile | 0.780623 / 12 | **0.849750 / 16** | branch |
| `floor_lottery`, butane percentile | 40 | **48** | platform: ties at 1e-7 among permutations |
| d=3 learning curve, floor | 1.4985581 | **1.0258229** | branch |
| d=3 learning curve, first N within 0.1 | 600 | **480** | branch |
| d=3 learning curve, total closure | +0.1809 | **+0.2541** | branch |
| d=3 learning curve, monotone / largest rise | False / 0.0020 | **True / 0** | branch |
| d=3 mean gap at N = 480 / 600 / 1000 | 0.1298 / 0.0835 / 0.0525 | **0.1100 / 0.0755 / 0.0401** | branch |
| d=3 best-of-3 gap at N = 480 / 600 / 1000 | 0.1101 / 0.0740 / 0.0358 | **0.0865 / 0.0579 / 0.0318** | branch |
| `floor_dependents`, acetanilide24 repaired floor / without defective | 0.5195 / 0.5113 | **0.5765 / 0.5664** | branch |
| `floor_dependents`, acetanilide24s8 repaired / without defective | 0.5142 / 0.5097 | **0.5777 / 0.5720** | branch |
| `floor_dependents`, acetanilide repaired / without defective | 0.6690 / 0.6539 | **0.6669 / 0.6516** | branch |
| `shared_metric`, butanol floor / surrogate RMS median / max median | 0.2024 / 0.2609 / 0.8945 | **0.1877 / 0.2155 / 0.7605** | branch |
| `shared_metric`, ccssco floor / surrogate RMS median / max median | 1.4986 / 0.9399 / 5.7643 | **1.0258 / 0.7189 / 5.1555** | branch |
| `shared_metric`, butane | unchanged at 4 dp | unchanged | platform |
| mirror RMS, ccssco `e_mm` / `delta` | 0.5436 / 0.5442 | **0.0021 / 0.1249** | branch |
| mirror RMS, ccssco `delta` pairs above 0.05 | 276 | **90** | branch |
| mirror RMS, acetanilide24s8 `e_mm` | 0.0055 | **0.0007** | branch |
| mirror RMS, butane `delta` / butanol `delta` | 0.0002 / 0.0078 | **0.0006 / 0.0075** | **A-P1** (the file was last written before it) |
| `NOISE_FLOORS["ccssco"]` reference noise / do-not-resolve-below | 0.5442 / 0.54 | **0.1249 / 0.12** | branch |
| ccssco hydroxyl-rotamer mirror failures on `geom_mm` (finding 9) | 250 / 5824 | **2 / 5824** | branch |
| refit block (`docs/quickstart.md`), butanol index-level production | 47 params, 0.2660 / CV 0.2832 | **29 params, 0.2325 / CV 0.2442** | branch |
| CLI index-level floor, butane / butanol | 0.0038 / 0.2131 | **0.0038 / 0.1919** | branch |

### The MD/export cluster: old → new

The cluster was regenerated once, on the branch-consistent grids, at 7/6
export decimals:

- 17 frcmods;
- every `md_populations_*` and `item9{b,c,d,e}_*` record;
- `auto_ridge_table`, `cancellation_table`, `export_faithfulness` and
  `cancellation_invariance`.

Every GAFF2 leg came back bit-identical, so the protocol is reproduced. The
table below shows the headline rows. The full tables, with the decimals effect
on a row of its own, are in the fragment, §6.

| quantity | before | **after** | which change |
|---|---|---|---|
| 1-butanol `shared` raw: sum\|PK\| / max\|PK\| / ratio | 3864.79 / 951.30 / 559x | **3921.12 / 985.64 / 590x** | branch |
| ccssco `shared` raw | 291.73 / 75.47 / 18.2x | **199.79 / 44.67 / 13.7x** | branch |
| cells of the original DESIGN 3.8a table that disagree | 21 of 30 | **26 of 30** | branch |
| export error, 1-butanol raw (the reference configuration) | 9.9571e-04 (4/4) | **1.0752e-05** (7/6); 7.6169e-04 for the new fit at 4/4 | decimals + branch |
| worst export error over every configuration | 9.9571e-04 | **1.0752e-05**, all inside the published 6e-05 | decimals |
| butane stability, shipped `fitted` | **fails at 1 K** (stale pre-A-P1 record) | **every target 1–300 K ok**, bond 1.001 | A-P1 (record re-run) |
| 1-butanol stability, `fitted` minimisation | bond 1.188, intact | **bond 1.354, broken** | branch |
| acetanilide 30° single replica, 0.5 ps: raw / ridge | 352.0 / 354.1 K, unfaithful | **322.1 / 309.5 K, faithful** | branch + decimals |
| acetanilide 24° − 30° ridged, paired over 48 replicas | **−12.2 K** (t −3.37) | **+11.6 K** (t +3.65) | branch |
| acetanilide24s8 ridged, 48 replicas outside the band | 0 / 48 | **1 / 48** (GAFF2 1 / 48) | branch |
| glycol `fitted_ridge` sustained mean (grid unchanged) | 322.8 K | **301.8 K** | **decimals only** |
| glycol raw bond strain under minimisation (grid unchanged) | 1.1544 | **1.0000** (still blows up) | **decimals only** |
| `cancellation_invariance`: ratio blow-up gap / ρ | 30.4x / 0.92 | **37.0x / 0.82** | branch |
| `cancellation_invariance`: recorded bond strain gap | 31.4x (separates) | **0.0009 (does not)** | decimals |
| `cancellation_invariance`: recorded node-force gap | 0.24 (does not) | **1.06 (separates, by 6%)** | branch |

**One incident.**

- In the first pass, `ccssco_fitted_nominal.frcmod` came out at 4 decimals.
  It was written during a merge.
- The ccssco group and the four consumers were re-run.
- The only output that changed was `md_populations_ccssco_stability.json`
  (100 K ladder, 121.9 → 127.1 K). The committed file is the clean re-run.
- The other groups were re-run as a check. They reproduced every file except
  `elapsed_s`, and all 17 frcmods byte for byte.

### Claims that did not survive

Thirty-seven, listed with numbers in the fragment, §7. The ones a reader of
`SUMMARY.md` will meet first:

- **Two floors got looser.** acetanilide24 0.7979 → 0.8345 and
  acetanilide24s8 0.5355 → 0.5905. Their reference side was not touched.
- **acetanilide's production fit got worse**, 0.7875 → 0.8524.
- **The greedy-minus-basis gap on unseen versus development grids is now
  2.6x.** It was 3.5x, and earlier "an order of magnitude".
- **The d=3 noise floor is 0.12, not 0.54.** 0.54 was the MM side's own
  branch error.
- **The d=3 curve crosses 0.1 at N = 480 again.**
- **Finding 19 ("some order beats the published floor") holds on four grids,
  not five.** ccssco's lottery collapsed: spread 5.4e-5, 0th percentile.
- **The shipped exports sit just under `cancellation_warn`**, at 8.5–8.8.
  The ridge now fires a decade weaker.
- **On the branch-fixed grids the 24° step makes the shipped acetanilide
  force field hotter, not cooler**: +11.6 K, t = +3.65.
- **acetanilide's 30° MD no longer fails** at any protocol. With it goes
  "acetanilide is where an aliasing step met large n=6 amplitudes, which is
  why its MD failed": the shipped n=6 content fell from 50.86 to 3.14.
- **"No configuration is faithful to 6e-05" is inverted** at the shipped
  decimals.

### Pinned test values updated

Every one is listed old → new in the fragment, §10. No test was weakened,
skipped or deleted.

- Where a statement became false, the test was rewritten to the new statement
  and renamed. There are 15 renames.
- Where the old statement is still true of the old data, it still runs, on
  `superseded/pre_branch_fix/` or `*_pre_branch_fix.json`.

Three tests fail until text this change does not own is updated. Their
proposed text is in the fragment, §9:

- `test_docs_accuracy.py::test_the_refit_output_block_matches_a_real_refit`
  (`docs/quickstart.md`);
- `test_docs_limitations.py::test_the_documented_cancellation_table_matches_the_committed_frcmods`
  (`docs/limitations.md`);
- `test_docs_limitations.py::test_the_documented_ridge_costs_match_the_committed_runs`
  (`docs/limitations.md`).

### Part B: production

**Production had the same defect.** Every point's MM side is minimised from
one start.

The fix is available as `MMSettings(mm_starts="all_available")`. It reuses
starts the driver already holds and used to discard: the reference-relaxed
geometry and every usable generator candidate. It is **not the default**. Measured on a fresh 96-point 1-butanol fit:

- the restrained objective was never higher;
- the MM step cost 4.95x, and the whole point 1.02x;
- the fit's train and CV RMSE got worse (0.2431 → 0.2808), while the
  full-grid RMSE improved (0.3483 → 0.3067);
- the GAFF2 baseline (`cli._gaff2_twin`) is a **separate code path** that
  would still minimise from one start. Parity needs `cli.py`, which this
  change does not own.

### Part C: the reference side

The reference side was measured, not fixed.

| | acetanilide | 1-butanol |
|---|---|---|
| nodes where a neighbour's start finds a lower constrained ANI-2x minimum | **91 of 144** | 305 of 576 |
| largest improvement | 5.49 kcal/mol | 0.128 |

The audit's 5.4934 node, (120, 120), is found at **5.4901**, and its mirror
at 5.4890. No reference data was regenerated.

### Still open

- **The reference side is not branch-consistent.** It is measured above and
  is the next fix.
- **The GAFF2 baseline's minimisation policy** is decoupled from
  `mm_starts`.
- The `unseen_grids.json` sizes cannot be regenerated without the `work/item7`
  store.

### Reproduction (branch-consistent `E_MM`)

The full command list is in `reports/changes/branch_consistent_emm.md` §11.
The core:

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
cd <repo>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY benchmarks/ground_truth/branch_consistent_emm.py --molecule all --workers 8 --write
$PY benchmarks/ground_truth/type_level_emm.py --molecule all --workers 8
$PY benchmarks/validation/branch_consistent_floors.py
$PY -m pytest -q -p no:randomly
```

## Branch-consistent reference side, MM re-run and multi-start `E_GAFF2` (2026-12-09 / 2026-12-10)

**The fourth floor change.**

- The first three were:
  1. the floor *definition* (2026-12-06);
  2. the A-P1 *sidecar definition* (2026-12-08);
  3. the branch-consistent *`E_MM`* (2026-12-09, the entry above).
- This one applies the same optimiser fix to the **reference side**, by owner
  decision of 2026-12-09. The decision was to "regenerate the reference side
  of all 7 grids with the same branch-consistency fix".
- `geom_ref` seeds the MM sweep, so the change then re-runs that sweep to its
  fixed point and rebuilds the type-level sidecars.
- Last, it recomputes `E_GAFF2` from exactly `E_MM`'s starts, keeping the
  lowest restrained objective.

The full record is in **`reports/changes/branch_consistent_eref.md`**.

**The defect.** Each node's `E_ref` was the lowest constrained ANI-2x minimum
over that node's own starts only. Re-optimising from:

- the node's own `geom_ref`;
- its `geom_mm`;
- every grid neighbour's `geom_ref`;

then sweeping to a fixed point, found a lower minimum at **1,043 of 8,766
nodes**, by up to 9.76 kcal/mol. A node is replaced only where the gain
exceeds 0.01 kcal/mol. That is ANI-2x's convergence spread at `fmax` 0.01
eV/Å: butane, which has no branch to change, "improves" at 23 of 36 nodes at
1e-3 and at none at 0.01.

The mirror guard missed almost all of it. On acetanilide, 38 of the 42
corrected nodes had a mirror partner wrong by the same amount.

| grid | `E_ref` nodes replaced (max) | `E_MM` re-run | `E_GAFF2` nodes moved | GAFF2 baseline e66aab1 → now | `shared` floor e66aab1 → now | production fit, published → now (seed 0) | `random_state` 0-4 |
|---|---|---|---|---|---|---|---|
| butane | 0 / 36 | 0 | 0 | 0.0693 → 0.0697 | 0.0039 | 0.0154 → 0.0168 | 0.0153-0.0168 |
| 1-butanol | 1 / 576 (0.128) | 0 | 244 | 0.7615 → **0.7126** | 0.1877 → 0.1872 | 0.2268 → 0.2265 | 0.2255-0.2326 |
| ccssco | 860 / 5832 (4.056) | 0 | 1406 | 2.6769 → **2.2917** | 1.0258 → **1.0055** | 1.0664 → **1.0439** | 1.0439-1.0443 |
| acetanilide | 42 / 144 (5.490) | 0 | 2 | 1.9104 → **1.5534** | 0.6564 → **0.2917** | 0.8524 → **0.4354** | 0.3413-0.5537 |
| acetanilide24 | 71 / 225 (9.755) | 0 | 26 | 2.7501 → **1.6612** | 0.8345 → **0.3902** | 1.0009 → **0.6404** | 0.5610-0.6619 |
| acetanilide24s8 | 69 / 225 (4.128) | 0 | 26 | 2.6294 → **1.6611** | 0.5905 → **0.3907** | 0.7412 → **0.6605** | 0.5175-0.6605 |
| glycol | 0 / 1728 | 0 | 0 | 1.1635 | 0.5991 | 0.6916 → 0.6914 | 0.6914-0.6923 |

How to read the table:

- "Published" is e66aab1 under the positional CV folds. "Now" is the
  committed grid under the keyed folds of audit f9c0b86. The two changes move
  the production fit together. The floor moves with the grid alone.
- After the fix, every grid passes the mirror guard on `E_ref`.
- The two independently built 24° grids agree to 0.0003 kcal/mol RMS, where
  they disagreed by 0.650.

ccssco's reference run took 66,195 s of wall time. The machine was in Low
Power Sleep for most of it, so it was about 2.1 h of awake compute, against
the ~3 h estimate. It is the one grid with:

- a restart-control outlier, at 9.4e-5 kcal/mol;
- failed candidates: 16 of them failed the constraint shake.

**Decisions and status:**

- `mm_mode` is still `"relaxed"`.
- The production `mm_starts` default is still `"single"`, the owner's decision
  for 0.1.0.
- No production code changed: nothing under `parametrizani2/`.
- Production's reference relaxation already keeps the lowest of its
  `n_starts` constrained minima at each point (`MultiStartGenerator` with
  `refopt.score`). It never sees a neighbour's geometry, so it is not
  branch-consistent across a grid. The fragment's §6 has the details;
  nothing was changed.
- The `d = 1` v1 regression is exact: worst |delta| 5.556e-07, and 180 of
  180 leaves are identical to `reports/data/v1_regression.json`.
- The suite: **1520 passed, 4 skipped, 0 failed**. A full suite run leaves the
  tree clean.

### Closed from the entry above

- **"The reference side is not branch-consistent."** It now is, on all seven
  grids.
- **"The GAFF2 baseline's minimisation policy is decoupled from
  `mm_starts`."** On the committed grids, `E_GAFF2` now comes from exactly
  `E_MM`'s starts. The CLI's computed baseline for a new molecule is still
  one start from `geom_mm`; `cli.py` was not this change's to edit.
- **"The `unseen_grids.json` sizes cannot be regenerated."** This is only
  partly closed. `unseen_grid_checks.json` is regenerated. The branch-gap
  distribution needs the uncommitted `work/item7` stores, so it is carried
  over and labelled.

### Regenerated

- **The grids**:
  - the reference side of all seven;
  - the MM re-run, which moved 0 nodes;
  - `E_GAFF2` with `geom_gaff2` stored.

  Superseded sides are in `benchmarks/ground_truth/superseded/pre_eref_fix/`.
- **Floors and their dependents**:
  - `branch_consistent_eref_floors.json` (new);
  - `floor_definition.json`, `floor_lottery.json` (keyed) and
    `floor_lottery_positional_folds.json` (new, positional on purpose);
  - `floor_dependents.json`;
  - `d3_learning_curve.json`;
  - `unseen_grid_checks.json`;
  - `mirror_by_surface.json`;
  - `shared_metric_*.json`;
  - `md_extension.NOISE_FLOORS`, where every entry is now the 0.05 minimum.
- **The MD/export cluster, whole, at 7/6**:
  - all 16 frcmods;
  - `md_populations_*_{forces,stability}.json`;
  - `item9b`-`item9e`;
  - `auto_ridge_table.json`, `cancellation_table.json`,
    `export_faithfulness.json` and `cancellation_invariance.json`.
- **Archives kept so the 2026-12-09 pins stay checkable**:
  - `export_faithfulness_pre_eref_fix.json` and
    `floor_lottery_pre_eref_fix.json`, both byte-identical;
  - `mirror_by_surface_pre_eref_fix.json`;
  - `unseen_grid_checks_pre_branch_fix.json`.

### Claims that did not survive, or got worse

The fragment's §11 is the full list.

**GAFF2 and the cancellation diagnostics**

- Every "improvement over GAFF2" was overstated, because the GAFF2 column had
  the `E_MM` defect too. The overstatement was 0.049 on 1-butanol, 0.36 on
  ccssco and 0.72 on the 24° acetanilides.
- The cancellation warning threshold no longer separates `shared` from
  `nominal`. butane `shared` is now 0.49; the keyed folds alone caused this.
- The node force no longer separates the blow-ups (1.06 → 0.19). The ratio
  gap between integrable and blown-up fits went 37x → 28.8x.

**The acetanilide MD story**

- 8 starts did not reduce the off-branch count (71 → 69). The 8-start ridged
  leg is no longer the coldest: +17.1 K over GAFF2, t 4.88, at 0.5 ps. "The
  recipe needs both halves" now holds only for the raw leg.
- The 30° alias is negligible on the current export (0.2869 → 0.0041). So the
  24° ridged leg being 30.5 K cooler at 0.5 ps cannot be credited to the
  alias.
- The de-alias probe comparison was never like-for-like: 5/10 ps
  equilibration against 0.5 ps.
- At 5 ps nothing is resolved hotter than GAFF2. The one resolved contrast is
  24°/8 raw, −12.4 K colder (t −2.07).

**Export precision**

- At 4 decimals, butane now meets 6e-05, so "no configuration was faithful"
  no longer holds there. At 7/6 the margin is 29951x (was 4650x).

**Fit cost and seed spread**

- The ridge costs more on acetanilide: 1.03x / 1.42x / 1.56x (was 1.00x /
  1.11x / 1.11x). Shipped / floor is 1.49 / 1.64 / 1.69.
- The seed matters more than most reported differences. The keyed folds
  removed the row-order lottery, but not the dependence on `random_state`.
  The shipped acetanilide RMSE spans 0.21 kcal/mol over seeds 0-4.
- The unseen-molecule gap separation is 2.0x at seed 0, not 2.6x, and it
  reverses at 2 of 5 seeds.

**Smaller items**

- glycol's ridge rose a decade (1e-6 → 1e-5).
- Finding 21's glycol gap widened (0.0371 → 0.0481).
- The d=3 crossing at N = 360 is marginal, inside by 6e-4.
- The butane GAFF2 baseline rose by 4e-4.

### Pinned test values updated

Every pin is listed old → new in the fragment's §12 and in each commit
message. No test was weakened, skipped or deleted.

- 20 tests were added: 16 in the new `test_branch_consistent_eref.py`.
- 8 were renamed because their names had become false. The fragment's §12
  lists them old → new.
- Where the old statement is still true of the old data, it still runs, on
  `superseded/pre_eref_fix/` (via `load_superseded_state`) or on a
  `*_pre_eref_fix.json` archive.
- The test-pinned blocks of `docs/quickstart.md` and `docs/limitations.md`
  were re-derived. Each shipped RMSE they quote now carries its
  `random_state` 0-4 range.
- Text in `DESIGN.md`, `reports/SUMMARY.md`, `docs/sampling.md` and the
  limitations prose is proposed old → new in the fragment's §10, not edited.

### Still open

- **Production's reference relaxation is per point.** A new molecule built
  through the CLI can carry the same off-branch nodes: 42 of 144 on
  acetanilide at `n_starts = 4`. A neighbour-seeded pass would need
  production code.
- **The CLI's computed GAFF2 baseline for a new molecule is one start**
  (`cli._gaff2_twin`).
- **The 0.01 kcal/mol reference tolerance leaves smaller improvements
  unwritten**: 45 acetanilide nodes between 1e-3 and 1e-2. Every record keeps
  the counts at each threshold, so the choice can be redone without a rerun.
- **ccssco's 16 failed candidates** leave those nodes minimised over fewer
  starts.
- **The shipped fit's dependence on `random_state`** is not addressed.
- **Records not regenerated.** They describe earlier grids. The fragment's
  §13 lists them, including `reference_branch_check.json`. Its 91 / 305
  counts are at a 1e-3 tolerance; at 0.01 the same quantity is 42 / 1.
- **The proposed prose in the fragment's §10 is pending the owner.**

### Reproduction (fourth floor change)

The full command list is in `reports/changes/branch_consistent_eref.md` §14.
The core:

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
cd <repo>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
$PY benchmarks/ground_truth/branch_consistent_eref.py --side ref --molecule all --workers 10 --write
$PY benchmarks/ground_truth/branch_consistent_emm.py --molecule all --workers 10 --write \
    --superseded-tag pre_eref_fix --out reports/data/branch_consistent_emm_after_eref.json
$PY benchmarks/ground_truth/type_level_emm.py --molecule all --workers 8
$PY benchmarks/ground_truth/branch_consistent_eref.py --side gaff2 --molecule all --workers 10 --write
$PY benchmarks/validation/branch_consistent_eref_floors.py --molecule all
# floors, dependents and the MD/export cluster: fragment §14
$PY benchmarks/validation/v1_regression.py --json /tmp/v1.json   # worst |delta| 5.556e-07
$PY -m pytest -q -p no:randomly                                   # 1520 passed, 4 skipped
```

## Final re-measurement, 2026-12-10

**Measurement only, on the current grids, with the code that ships.**
Nothing under `parametrizani2/` changed, and no existing record was
overwritten. The full record is **`reports/changes/final_remeasurement.md`**.
The index of every record still describing an earlier grid is
**`reports/data/SUPERSEDED.md`**.

Every fit is `FitSettings(random_state=r)` (greedy, `ridge_auto` on,
`cv_tol = 1e-4`, keyed folds), with `r = 0..4`, so each number carries the
CV-seed spread as well as its sampling spread. The one exception is the
defaults study's sampled half: `defaults_study.py` ran unchanged and fixes
`r = 0`.

### Results

- **Audit item 8, joint vs separate** (`remeasure_joint_vs_separate_*.json`).
  Both sides use the shipped fitter at five CV seeds, every separate
  protocol is reported, and scoring is on the full grid.
  - **At equal points, joint wins every cell on 1-butanol**: +0.16 to +0.52
    at 98-100% paired.
  - **On ccssco at equal points**, under the production reference policy on
    both sides, joint wins every protocol (+0.63 to +1.85) except the
    single-start relaxed scan, which beats it by 0.52-0.55.
  - **At equal reference optimisations**, against the protocols that spend
    one optimisation per point, joint loses 6 of 8 cells and ties 2.
  - The butanol `shared` "5.35 sd" becomes 1.64 sd against relaxed 4-start
    lowest-`E_ref`, whose own CV-seed spread is 0.22.
  - On ccssco the reference-data policy moves either side by 0.5-1.5. That
    is as large as any joint-vs-separate gap.
- **The crossing point** (`remeasure_crossing_*.json`).
  - The published cell (`nominal` / Sobol, first passage) goes from 12 /
    14.5 / 21 to **12.0 / 13.0 / 16.5**, with 95% CI 11-13 / 12-16 / 15-20.
    The old d=3 value of 21 lies outside its interval.
  - Sustained crossing is 14 / 17 / 28.5.
  - The shipped design gives 15 / 15 / 19 (sustained 19 / 19 / 29.5).
  - Of 1,500 runs, none is censored at `n_min = 4` and none is still above
    the bar at `n_max`.
- **Held-out stop gaps, like for like** (`remeasure_heldout_*.json`).
  - **Shipped `shared` stop vs the shipped full-grid fit:** +0.034 (d=2) and
    +0.153 (d=3). The mixed gap as published reads +0.075 and +0.192.
  - **Ridge-off `shared` vs the basis minimum:** +0.074 and +0.186.
  - **`nominal`:** +0.011 and +0.064. *(Read +0.065 until 2026-12-10; the
    record's median is 0.06448, `remeasure_heldout_ccssco.json`.)*
  - **The specified rule:** fires 20/20 at d=2 and 2/8 at d=3.
  - **d=1** still cannot fire.
- **Pre-audit item 8, defaults** (`remeasure_item8_defaults*.json`,
  `remeasure_cvtol_floors.json`).
  - **`sobol`** is better or equal in 41 of 42 cell means, and in 14 of 14
    at the shipped `cv_tol`. No adverse `N` point is resolved. The one
    adverse cell is butanol `nominal` at `cv_tol = 0.05`, by 0.003. The
    pre-registered "every cell" test is therefore no longer met literally;
    that is the owner's decision. *(Decided 2026-12-10: `sobol` stays the
    default by owner decision.)*
  - **`cv_tol = 0.01`** costs +0.002 / +0.062 / +0.020 / +0.218 / +0.017 on
    the full-grid shipped fit (butane, butanol, ccssco, acetanilide,
    glycol; paired over five CV seeds). The published costs were +0.356
    (acetanilide) and +0.054 (glycol), so keeping `1e-4` still holds.
  - On held-out nodes at the largest `N`, `1e-4` wins 17 of 28 cells (ties 3, loses 8), not
    26.
- **SUPERSEDED index** (`reports/data/SUPERSEDED.md`). It covers:
  - four grid states;
  - every stale record and the state it was measured on;
  - 117 distinct citations in README / SUMMARY / DESIGN / docs, grouped
    G1-G13 (124 entries: G8's 7 are also listed under G7);
  - the published statements that match no record (fragment §6).

### Not changed

- **Nothing under `parametrizani2/`.**
- **No existing record.**
- **No test pin.**
  - No test was renamed, weakened, skipped or deleted.
  - No new test pins a `remeasure_*` record.
  - `MEASURED_CROSSING_MEDIAN` in `parametrizani2/cli.py` and its test still
    read 12 / 14.5 / 21 from the old records; the fragment's §7 A13 covers
    it. *(Changed by the integration below, 2026-12-10.)*
- **The proposed prose for SUMMARY / DESIGN / README / docs** is in the
  fragment's §7, pending its owner. *(Applied by the integration below,
  2026-12-10.)*

### Not done (budget or scope)

- **Joint vs separate in the type-level configuration.** It needs new
  relaxed scans with `atom_types` zeroing.
- **Relaxed scans under the branch-consistent reference policy.**
- **The coupling/coverage decomposition** of SUMMARY §1 / DESIGN §2.
- **Stopping, convergence ("match the full-grid fit"), end-to-end,
  `mm_mode`, A-P1 sidecar, hysteresis, reference branch check and unseen
  grids.** These are indexed in SUPERSEDED.md and not re-run.
- **The per-free-parameter factors and the current d=3 mirror-symmetry
  noise floor.**

**Checks:**

- **v1 regression:** element by element against
  `reports/data/v1_regression.json`, 180 leaves, 0 changed, worst
  |delta| 5.556e-07.
- **Suite:** 1520 passed, 4 skipped.
- **`git status`:** clean after the suite.

### Reproduction (final re-measurement)

The command list is in `reports/changes/final_remeasurement.md` §9.

---

## Integration of the final re-measurement into the published text, 2026-12-10

Every re-measurement placeholder the 0.1.0 integration pass left is filled from
the re-measurement records, in this order of authority:
`reports/data/remeasure_*.json`, then `reports/changes/final_remeasurement.md`
§7, then `reports/data/SUPERSEDED.md`. Where §7 and a record disagreed, the
record was used (listed at the end). Groups that were not re-measured keep
their numbers and gain a label naming the grid state they were measured on.
No record under `reports/data/` was changed. Under `parametrizani2/`, only
`MEASURED_CROSSING_MEDIAN` and its banner line changed.

### Code, tests and notebook

| where | old | new | reason |
|---|---|---|---|
| `parametrizani2/cli.py`, `MEASURED_CROSSING_MEDIAN` | `{1: 12.0, 2: 14.5, 3: 21.0}` | `{1: 15.0, 2: 15.0, 3: 19.0}` | the shipped design's (type-level `shared`, Sobol) first-passage medians on the current grids, the `consistent\|shared\|sobol` cells of `remeasure_crossing_*.json`. The old values were the `nominal` cells of the superseded `linearity_*.json` |
| `parametrizani2/cli.py`, dry-run banner | "... at d=2 (reports/SUMMARY.md section 2)" | "... at d=2 (shipped design, first passage; reports/SUMMARY.md section 2)" | names the cell and the definition the number is |
| `tests/test_cli_backend_names.py`, `test_the_banner_no_longer_asserts_the_contradicted_guidance` | `"... a median of 12 points at d=1"` | `"... a median of 15 points at d=1"`, and `"shipped design, first passage"` must be printed | moved literal; it follows the constant |
| `tests/test_cli_backend_names.py`, `test_the_printed_medians_are_the_measured_ones` | the constant compared with a literal copy of itself, then with `linearity_*.json`, skipping a record that is missing | the expected values are read from `remeasure_crossing_*.json` (cell `consistent\|shared\|sobol`, first passage, checked to be `shared` / `sobol`); a missing record fails | re-pointed at the re-measurement. The circular literal is replaced by the record, and the skip on a missing record by a failure |
| `notebooks/ParametrizANI2.ipynb`, opening cell | "12, 14.5 and 21 points" | the README headline: "12, 13 and 16.5" first passage, "15, 15 and 19" shipped; sustained 14 / 17 / 28.5 (19 / 19 / 29.5) | re-measurement |
| notebook, "Two different numbers" cell | "median of 14.5 points", "17-21x saving" | "13 points, 15 in the shipped `shared` design", "17-22x saving", with the ~30 and ~234 labelled as single-start and not re-measured | re-measurement; `convergence_summary.json` stores 26 for `sobol`, not 28 |
| `tests/test_notebook_api.py`, `test_the_notebook_does_not_repeat_the_withdrawn_linearity_claim` | `"12, 14.5 and 21" in text` | `"12, 13 and 16.5" in text`, `"15, 15 and 19" in text` and `"12, 14.5 and 21" not in text` | moved literal, in the same commit as the notebook |

### `reports/SUMMARY.md`

| where | old | new | reason |
|---|---|---|---|
| State at 0.1.0, "fits to every node" bullet | "12 / 14.5 / 21 ... is being re-measured" | first passage 12 / 13 / 16.5 (`nominal`) and 15 / 15 / 19 (shipped); sustained 14 / 17 / 28.5 and 19 / 19 / 29.5 | `remeasure_crossing_*.json` |
| audit item 7 | "open: being re-measured" | "partly closed": the numbers above; "match the full-grid fit" still single-start | same |
| audit item 8 | "open: being re-measured" | "re-measured; the claim is narrower": equal points, joint loses to ccssco single start (−0.52 / −0.55); equal reference optimisations, loses 6 of 8 and ties 2; policy moves ccssco by 0.5-1.5 | `remeasure_joint_vs_separate_*.json` |
| audit item 13 | "held-out stopping gaps are being re-measured" | +0.034 (d=2) and +0.153 (d=3), shipped stop vs shipped full-grid fit | `remeasure_heldout_*.json` |
| §-2 / provenance bullet on `linearity_ccssco.json` | "being re-measured" | the crossing point re-measured; the fold-sensitivity RMSEs not | same records |
| §2 table, points to beat GAFF2 | 12 (IQR 10–13, min 8) / 14.5 (IQR 13–18, min 10) / 21.0 (IQR 18.5–24.5, min 11) | first passage 12 (IQR 10.75–13, min 7) [15] / 13 (IQR 12–17, min 9) [15] / 16.5 (IQR 14–22, min 8) [19]; new row, sustained, 14 [19] / 17 [19] / 28.5 [29.5] | re-measured on the current grids, 100 runs per cell; brackets are the shipped design |
| §2 caveat | "measured on the **superseded** grids ... not redone" | current grids, five CV seeds x 20 sequences, `n_min = 4`, nothing censored, bars 0.0697 / 0.7126 / 2.2917 | same |
| §2, after the D 3/4/5 correction | — | re-measured four-cell table: 1-butanol 13.0 / 16.0 (`nominal`), 14.0 / 16.5 (index-level `shared`), 15.0 (shipped); d=1 all 12.0, shipped 15.0; d=3 16.5 / 18.5 / 18.0 / 18.0, shipped 19.0 | same |
| §2 "Linear in d", point 1 | three points 12 / 14.5 / 21.0 (1.21x then 1.45x) | kept, and added: 12 / 13 / 16.5 (1.38x d=1 to d=3), sustained 2.04x, shipped 1.27x / 1.55x; first passage below `2*d*nmax` in 14% / 90% / 94% of runs | same |
| §2 "Linear in d", point 2 | bars 0.0705 / 0.7538 / 3.1982 "on the grids the study ran on" | 0.0697 / 0.7126 / 2.2917 on the current grids, with 0.0705 / 0.7538 / 3.1982 as the single-start bars | the headline is now measured against the current bars |
| §3 table | joint − fixed slice +0.104 / +1.835 / +0.748 / +1.664; at its best +0.047 / +0.791 / +0.142 / +0.088; win 80 / 100 / 90 / 75% | equal points, production policy: fixed slice +0.23 / +0.28 / +1.10 / +0.99; 4-start lowest +0.16 / +0.36 / +0.63 / +0.91; in-basin +0.24 / +0.52 / +0.63 / +0.69; single start +0.23 / +0.36 / −0.52 / −0.55; v1 chain +0.23 / +0.37 / +1.85 / +1.85. The old table is kept below it, labelled | `remeasure_joint_vs_separate_*.json` |
| §3, equal reference optimisations | "butanol `nominal` is a tie: +0.0195 ... three decisive cells plus one null" | against single-start and v1-chain scans joint gets 12 / 13 points and loses 6 of 8 cells (−0.76 to −0.82 butanol, −2.37 / −2.39 ccssco single start) and ties 2 (ccssco v1 chain, −0.001 / +0.002) | same |
| §3, struck claims | fixed slice 3.267 vs 3.198; relaxed 2.661; 1.322; 2.659 | fixed slice 3.21 / 3.14 against 2.29; single start 1.64 / 1.65, beating GAFF2 in 75% | same |
| §3 grid label | "All numbers in this section are on the **superseded** grids" | "Re-measured on the current grids, 2026-12-10"; type-level configuration not re-measured | same |
| §1, `shared` mode | "it dominates by +0.676 to +4.499" | "+0.28 to +1.85; −0.55" against ccssco single start, equal points | same |
| §1, pre-registered prediction | "This has not been rechecked on the rebuilt grids" | "Still not rechecked": the re-measurement covered the totals, not the decomposition | scope |
| audit-era section, "Three statements" table | "-0.81 to +0.84" | kept, plus current: +0.28 to +0.52 (butanol), −0.55 to +1.85 (ccssco) at equal points; −0.77 / −0.76 and −2.39 / +0.002 at equal reference optimisations | same |
| audit-era section, per-molecule verdict | 1-butanol `shared` 5.35 sd; ccssco 0.05 / 0.17 sd | kept, plus: 1-butanol `shared` +0.36 at 1.64 pooled sd; ccssco +0.63 / +0.91 at 98% / 94% (within 2 sd), −0.52 / −0.55 against single start | same |
| audit-era section, start 0 | 3.906 against 2.153 / 2.161 / 2.210 | kept, plus: 4.13 / 4.75 at `random_state` 0 against about 1.6; pooled mean 2.24 / 2.34, median 1.64 / 1.65 | same |
| "So §2 and §3 ... have not been re-measured" | "Read them as provisional ... the largest remaining gap" | re-measured 2026-12-10; still superseded: "match the full-grid fit" and the coupling/coverage decomposition | same |
| §7 item 3, held-out table | d=3 specified 0/8; held-out `nominal` 8/8, 216 [213–225], +0.121; `shared` 8/8, 223 [210–230], +0.276; d=2 specified 14/20, 234 [192–326], +0.010; held-out `nominal` 20/20, 197 [196–198], +0.016; d=1 0/20 | d=3 specified 2/8 at 454, +0.029; held-out `nominal` 40/40, 209.5 [205–229.75], +0.064; `shared` 40/40, 223 [207.25–240.25], +0.153 (+0.192 to the basis minimum); d=2 specified 20/20, 140 [121–160], +0.015; held-out `nominal` 100/100, 196 [196–198], +0.011; `shared` 100/100, 198 [196–202.5], +0.034 (+0.075); d=1 0/100. The old table is quoted in a dated note | `remeasure_heldout_*.json`; gaps like for like |
| §7 item 3, note under the table | "Every gap in that column is **larger** ... by exactly the amount the floor dropped" | the like-for-like definition; ridge-off `shared` stops land +0.074 (d=2) and +0.186 (d=3) from the basis minimum | audit item 13 |
| §7 item 3, caveats | "at d=2 **6 of 8 runs stop exactly at `N_min`**"; "the d=3 gap of +0.121 sits at the ~0.1248 noise floor" | 73 / 100 and 40 / 100 at d=2, 15 / 40 and 10 / 40 at d=3 stop at the first eligible `N`; the d=3 `nominal` gap is +0.064, and the noise-floor comparison is not redone | the 6 of 8 did not match its own record (10/20 and 5/20); the current residual is bounded only by the 0.05 detector limit |
| §7 item 3, specified rule | "fires **14 of 20** times with stop-N ranging 114–396. The rebuild did not rescue it" | kept as the 2026-11-24 result, plus 20/20 at d=2 (140 [121–160]) and 2/8 at d=3 (both 454) | same |
| §7 item 7 | "were not redone on the rebuilt grids ... provisional" | re-measured 2026-12-10; the joint-vs-separate structure changed | same |
| §7 item 10, sampler | "42 of 42 cell means ... 391 matched comparisons ... 1.39 SE" | 41 of 42 cell means, 14 of 14 at the shipped `cv_tol`, 38 adverse points, none resolved; the one adverse cell is 1-butanol `nominal` at `cv_tol = 0.05`, +0.0032; the pre-registered criterion was not met as written; `sobol` stays the default by owner decision (2026-12-10) | `remeasure_item8_defaults_decision.json` |
| §7 item 10, `cv_tol` | held-out 26 of 28; +0.054 (glycol), +0.356 (acetanilide); 0.05 costs +0.177 / +0.182 | held-out 17 of 28, 3 equal, 8 worse (mixed); +0.017 (glycol), +0.218 (acetanilide, 0.000-0.352 by CV seed), +0.002 to +0.062 on the development molecules; 0.05 costs +0.092 / +0.103 | `remeasure_cvtol_floors.json`, `remeasure_item8_defaults.json` |
| §7 item 10, floor-label note | +0.0543 / +0.3560 | kept, plus +0.017 / +0.218 against the shipped `1e-4` full-grid fit | same |
| labels only, no number changed | — | grid-state labels on: the "258 points" row and finding 5 (G4); §1's coupling / coverage (G7, single-start); §7 items 4 and 6 (grids of 2026-11-24 / 2026-11-23); item 9's end-to-end figures (G6); the sobol / convergence caveats under "Two downstream claims" (G1, G4); the d=3 selectability 39 / 64 (from `item3_linearity.md`, not in `linearity_ccssco.json`); the 1.47e-04 and 1.023 / 2.069 start spreads (the auditor's, `audit/findings_C.md`, not in `hysteresis_rebuilt_grids.json`) | SUPERSEDED.md, §7.E |

### This file and one fragment

| where | old | new | reason |
|---|---|---|---|
| header | "Suite: **874 passed, 2 skipped, 0 failed**" | kept, with a dated correction: the audit counted 926 / 2 (working tree) and 908 / 20 (clean archive) | audit item 9; totals are no longer quoted as a standing claim |
| §3, bug 10 | "a 7.10 kcal/mol correction range" | 6.83 | the 2026-11-30 measurement (§5 below); 7,123.86 / 6.83 is the 1,043x the row quotes |
| §4, correction block | item 8 "Being re-measured" | re-measured; 41 of 42; owner decision | `remeasure_item8_defaults_decision.json` |
| §4, correction block | — | item 1's "6 of 8" did not match its own record (10/20 and 5/20); current held-out and specified-rule counts | `remeasure_heldout_*.json` |
| "Final re-measurement", held-out | `nominal` +0.065 (d=3) | +0.064 | the record's median is 0.06448 |
| `reports/changes/item5_ground_truth.md` | cited `hysteresis_ccssco_8starts.json`, `ground_truth_old_vs_new.json`, `ground_truth_emm_check.json` as raw results | removed from the list; a dated note says none was ever committed and points to `audit/data/C_c1_ccssco_s8.json`, `audit/data/C_c2b_oldgrids.json`, `mirror_by_surface.json` and `branch_consistent_eref.json` | audit item 11 |

### Outside `reports/`

README, DESIGN, CHANGELOG and `docs/` (index, limitations, sampling, methods,
quickstart, whats-new) carry the same numbers as SUMMARY above: the crossing
headline in both cells and both definitions; the joint-vs-separate verdict;
the like-for-like held-out gaps; 41 of 42 with the owner's decision; and the
`cv_tol` costs. Two factual fixes from SUPERSEDED.md went with them:

- the convergence study's `sobol` value is 26, not 28, and the saving is
  17-22x, not 17-21x (DESIGN 5.1, `docs/sampling.md`, `docs/index.md`,
  the notebook);
- the Phase-1 five-seed stopping table (234 / 126 / 94 / 132) is labelled
  as having no committed record (DESIGN 5.1, `docs/sampling.md`,
  `docs/limitations.md`, `docs/quickstart.md`, `docs/index.md`).

Not changed, because they are under `parametrizani2/` and outside this
pass's one permitted edit: `SamplingSettings.mode`'s comment
(`parametrizani2/sampling.py`) and the `--mode` help text
(`parametrizani2/cli.py`) still say `sobol` is better or equal "in all 42
measured cells". On the current grids it is 41 of 42.

### Where §7 and a record disagreed (the record was used)

- **d=3 held-out `nominal` gap:** §7 C1, C3, C5 and C7 say +0.065. The
  median in `remeasure_heldout_ccssco.json` is 0.06448, so +0.064.
- **IQRs and medians, quoted as the records give them:** d=1 crossing IQR
  10.75–13 (§7: 10.8–13); d=3 held-out `nominal` 209.5 [205–229.75] (§7: 210
  [205–230]); d=3 `shared` 223 [207.25–240.25] (§7: 223 [207–240]); d=2
  `shared` 198 [196–202.5] (§7: 198 [196–202]); the d=1 specified-rule
  median 23.5 (§7 C6: 24).
- **The d=3 `N_min`:** the formula gives 204, as §7 keeps; every d=3 run's
  first eligible `N` in the record is 205. Both are stated.
- **The brackets in the held-out table:** §7 C1's "+0.192 / +0.075 to the
  basis minimum" and C2's "+0.186 / +0.074" are different quantities, and
  both match the record: the first is the shipped stop against the basis
  minimum (`mixed_vs_basis_minimum_as_published`), the second the ridge-off
  stop against it (`like_for_like_vs_basis_minimum`).

### Review corrections to the integration, 2026-12-10

Found while checking the integration against the records before merging it.
No measured number changed.

- **Dates.** All of the re-measurement and its integration ran on 2026-12-10.
  The text said "2026-12-10/11" on 65 lines and "2026-12-11" on 30 more, in the
  integration's own "until ..." and "corrected ..." annotations. All now say
  2026-12-10. The six lines that gave 2026-12-11 as the planned 0.1.0 release
  date (CHANGELOG, README, DESIGN, docs/whats-new and SUMMARY twice) now give
  2026-12-10: the owner approved the release that day and it was tagged then.
- **The held-out `cv_tol` count.** "`1e-4` is better in 17 of 28 cells" was
  true but left out the ties. At each study's largest `N`
  (`reports/data/remeasure_item8_defaults.json`, `rmse_heldout_mean`),
  `1e-4` is strictly lower in 17 cells, exactly equal in 3 (butane `nominal`
  sobol, acetanilide `nominal` sobol, acetanilide alias-free `nominal`
  grid-random) and higher in 8. Every place that quotes 17 of 28 now gives
  all three counts: DESIGN, SUMMARY §7 item 10, docs/methods, docs/sampling,
  this file and `reports/changes/final_remeasurement.md` §5.3 / §7.D.
- **The sampler claim in the code.** The integration left these as out of
  scope; they now match the record:
  - the `--mode` help in `parametrizani2/cli.py`: "better or equal in all 42
    measured cells" → "in 41 of 42 measured cells ... (all 14 at the default
    cv_tol)";
  - the `SamplingSettings.mode` docstring and attribute comment in
    `parametrizani2/sampling.py`. These keep the 2026-11-24 result (42 of 42,
    348 of 391, 43 adverse points), labelled with its date. They add the
    current one from `remeasure_item8_defaults_decision.json`: 41 of 42, all
    14 at the default `cv_tol`, 38 adverse points among 402, none resolved,
    with the one adverse cell named and the owner's decision.
  The docstring's "the advantage is 0.01-0.48 kcal/mol, largest in the
  `shared` design mode" is now labelled 2026-11-24. On the current grids the
  largest cell-mean advantage is in `nominal` (0.37, acetanilide, `cv_tol`
  0.01). In `shared` it is up to 0.31, and all 21 `shared` cells favour
  `sobol`.

## Commit IDs translated for publication, 2026-12-10

Before the first public push, every commit's author and committer email was
rewritten to the owner's GitHub no-reply address (owner decision,
2026-12-10). The history had carried a work address and machine-generated
hostname addresses. The rewrite changed identities only. Trees, author and
committer dates, messages and parent structure are identical, commit for
commit, across all 314 commits, so every commit ID changed and each old ID
has exactly one equivalent.

- **Translated in place:** 202 citations of 67 distinct commits in 41 tracked
  files, each replaced by the same-length prefix of its equivalent. That
  covers reports/, benchmarks/, tests/ and the auditor's files in audit/. Two
  of the 41 are code that reads from git:
  - `benchmarks/validation/joint_vs_separate_current.py`:
    `PRODUCTION_POLICY_COMMIT` `739e5f6` → `f4db176` and `e87055a` →
    `6916bfe`. Its rerun command reads the grids at those commits;
  - `benchmarks/ground_truth/branch_consistent_eref.py`'s superseded-side
    tags. `tests/test_branch_consistent_eref.py` reads those commits with
    `git show` and skips when a commit is missing, so without the translation
    it would have skipped silently in any clone of the published history.
- **Data records:** the commit fields (`commit`, `base_commit`,
  `measured_at_commit`) of `reports/data/`
  `remeasure_joint_vs_separate_{butanol,ccssco}.json`,
  `branch_consistent_floors.json`, `branch_consistent_eref_floors.json` and
  `cancellation_invariance.json`, and of `audit/data/F_summary.json`, were
  translated the same way. No measured value in any record changed.
- **The full map** is `reports/data/commit_map_pre_publication.txt` (old →
  new, 314 lines), for IDs quoted outside the repository before publication.

## Two tests corrected after the first CI run on GitHub, 2026-12-10

CI run 48657441977, the first on the published repository, failed in two
tests. Neither failure was a regression in the code; both were wrong
assumptions in the tests. No reported number changed.

- **`test_ground_truth_commands_work_from_an_unrelated_directory`** failed in
  all six core jobs. It required `plot` to succeed, but `plot` needs
  matplotlib (the `[plots]` extra), which the core job does not install by
  design. The test now requires `plot` to succeed when matplotlib is
  importable, and otherwise to exit non-zero with "matplotlib" in its error.
  Both branches were checked locally: the full environment, and a fresh
  NumPy + SciPy venv.
- **`test_the_computed_baseline_reproduces_a_committed_grid_column`** failed
  on the Linux full-stack job, by the owner's rule reported rather than
  loosened. Its last assertion pinned the GAFF2 baseline's rise at four
  acetanilide nodes, in node order, to 2e-3: `[0.143, 0.208, 0.212, 0.143]`.
  The four nodes are two mirror pairs. Linux gave
  `[0.1434, 0.2134, 0.2081, 0.1429]`: the (-90, 30) / (90, -30) pair's two
  values swap between the mirror nodes. Each restrained minimisation lands in
  one of two nearby minima, and which one depends on the platform's floating
  point.
  - By owner decision (2026-12-10) each mirror pair is now pinned as a pair:
    the same values and the same 2e-3, without fixing which node of the
    pair takes which.
  - The check still rejects a value moved to the wrong pair.
  - Every other assertion in the test passed on Linux unchanged, including
    the committed column to 0.02 and the baseline RMSE to 2e-3.
  - *(Corrected later on 2026-12-10: the "two nearby minima, which one
    depends on floating point" explanation above was wrong. The next CI
    run gave this pair 0.2102 / 0.2112, so on Linux the values vary from
    run to run rather than swapping. The per-pair check failed too. See
    the next section.)*

## The third CI run: one test bug, two platform tolerances, 2026-12-10

CI now checks out full history and fetches ParametrizANI v1. With that, run
48668278604 ran 33 more tests per core job and 33 more in the full stack (28
passed, 5 failed).
Every core job passed. The full stack failed 5 tests. No reported number
changed.

- **`test_generate_two_real_grid_nodes_end_to_end`: a test bug.** It compared
  a dihedral with its target without periodic wrapping, so 179.99999999999994
  against -180 read as 360 degrees apart. It now uses `wrap_deg`, as the same
  file already does at lines 121-122. A real 1 degree miss still fails.
- **Row-order invariance, three tests: the claim was too strong.**
  - The terms, folds and λ were identical under every permutation.
  - With MKL, which the conda full stack on Linux links, the coefficients
    differed by up to 1.5e-11 (largest entry 1.5e5) and `rmse_cv` by up to
    2.7e-11 relative. The tests demanded 1e-12 absolute.
  - The core jobs (OpenBLAS) and macOS (Accelerate) are bit-identical.
  - The solver sees the same canonical matrix, so the likely cause is MKL
    returning different bits for the same input unless `MKL_CBWR` is set.
    That is not verified.
  - By owner decision the live tests now compare continuous values at 1e-10
    relative: normwise for vectors, and PK/PHASE as Cartesian amplitudes. The
    discrete choices are still compared exactly. The checks on committed
    records keep 1e-12.
  - Restoring the positional folds still fails 12 tests in the file, so the
    relaxed tests still catch the bug they exist for.
  - `test_the_synthetic_fit_is_bit_identical_under_permutation` is renamed
    `..._is_identical_...`.
  - "Bit-identical" is qualified in CHANGELOG, DESIGN 3.2a, SUMMARY item 5
    and the §0 note, `fitting.py`'s comment and
    `reports/changes/row_order_invariance.md`.
- **The GAFF2 baseline mirror pair, once more.** The per-pair check failed:
  (-90, 30) / (90, -30) gave 0.2102 / 0.2112. Across runs the single nodes
  were:
  - 0.2083 / 0.2120 on macOS arm64;
  - 0.2134 / 0.2081 and 0.2102 / 0.2112 on Linux.

  The cause is not established. The pair mean was 0.2102, 0.2108 and 0.2107,
  and the other pair's 0.1429 and 0.1432.
  - By owner decision each mirror pair's **mean** is now pinned, at 0.143 and
    0.210, ±0.002. The single nodes are not pinned.
  - Acetanilide is achiral, so the nodes of a pair are equivalent.
  - This pattern was chosen **after** seeing these numbers, and rests on four
    observations.
