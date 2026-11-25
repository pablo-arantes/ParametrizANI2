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
coordinator with `gtfit.full_grid_fit` / `consistent_full_grid_fit`:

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

| | old | new |
|---|---|---|
| GAFF2 baseline | 3.1982 | 2.6769 |
| full-grid floor (`shared`) | 1.6217 | 1.5006 |
| **improvement the method delivers** | **1.5765** | **1.1763** |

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
| 10 | **`cond_warn` was 1.0e8, three orders of magnitude too loose to fire on the ill-conditioning it exists for**, and no diagnostic existed for the symptom that actually matters — the exported amplitudes | the reference 1-butanol `shared` fit sits at cond **5.29e4** with `sum|PK|` **7,123.86** and `max|PK|` **1,632.96** for a 7.10 kcal/mol correction range: **1,043x cancellation**, formally full rank, no warning | **fixed**: `cond_warn = 1.0e3`, new `cancellation_warn = 10.0` / `cancellation_severe = 100.0`, four new `FitResult` fields, 11 tests (DESIGN 3.8a) |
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
| **NEW: d=3 `shared` cannot reach its own floor** | At no budget up to N=480 does the d=3 `shared` fit come within 0.1 kcal/mol of its 1.5006 floor (best 1.6485). **+0.148 of the measured stop gap is unreachable at any budget** - a ceiling, not a schedule. New, unexplained, and arguably the most important open question. |
| **NEW: the per-parameter budget does not work as one number** | The brief asked for the fallback budget "expressed per free parameter, not as a constant". Measured factors: 0.8 / 1.8 / 6.2 (`nominal` d=1/2/3), 0.2 / 1.8 / never (`shared`). Structural: points scale with torus volume, parameters with the torsion inventory, and the inventory is **not monotone in d** (butanol 71 `shared` columns at d=2, ccssco 51 at d=3). `RECOMMENDED_POINT_BUDGET_FACTOR = 4.0` ships labelled and **not** as the default. |
| **5. ccssco rebuild** | **DONE**, driven by the coordinator after the agent died. Resumed from the surviving 2,480-point store, 49 min wall / 66,907 CPU-seconds for the remaining 3,352 nodes at 9 workers; promoted; all three grids now `multi-start/rdkit-sequential`, `n_starts=4`, every node usable. The four guards are green. **The 4-vs-8-start residual check at d=3 was NOT run** (agent died), so the d=3 residual is measured but not bounded. |
| **7. Unseen molecules** | **NOT DONE.** Held off the queue to keep cores free for the rebuild, then blocked by the auth failure. |
| **8. `sobol` vs `grid-random`, `cv_tol`** | **NOT DONE** on unseen molecules, so **the defaults are unchanged**, which is the documented fallback: `grid-random` and `cv_tol=1e-4` still ship. Agent I's fold study does recommend keeping `n_folds=5`. |
| **9. MD populations** | **NOT DONE** (scheduled after Parts 1-3). |

### Reproduction

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
$PY -m pytest -q
$PY benchmarks/ground_truth/rebuild_multistart.py --molecule ccssco \
      --workers 10 --n-starts 4 --base-seed 1000 --promote
```
Per-item commands are at the end of each fragment in `reports/changes/`.
