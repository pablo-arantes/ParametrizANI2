# Claim inventory (coordinator)

Every quantitative claim found in `reports/SUMMARY.md` (S), `reports/validation.md`
(V), `reports/CHANGES_PRE_AUDIT.md` (C) and the `reports/changes/` fragments (F)
that the brief requires a verdict on. IDs are used in `AUDIT_REPORT.md`.

Convention: all energies kcal/mol, all RMSEs mean-centred (the project's stated
convention). "superseded grids" = the single-template grids replaced 2026-11-24.

## 1. d=1 regression against ParametrizANI v1  (auditor A)
| id | claim | reported | source |
|---|---|---|---|
| 1.1 | "`d = 1` backward compatibility: exact" on fitted coefficients | worst 1.8e-15 over 4 data sets, coefficients bit-identical (0.0) | S§5, V§1 |
| 1.2 | best RMSE, qm+mm, max_terms=6 | 0.941050914286 | V§1 |
| 1.3 | best RMSE, ani.dat | 0.594878937532 | V§1 |
| 1.4 | best RMSE, rotprof 1D | 0.595504058215 | V§1 |
| 1.5 | best RMSE, vinyl acetate, max_terms=4 | 0.447354346783 | V§1 |
| 1.6 | agreement vs the **live installed** v1 and vs the frozen baseline | identical to 1e-15/1e-16 (summation order only) | V§1 |
| 1.7 | DESIGN's "5e-11" is a rounding artefact, not a residual | correction accepted | V§1 |
| 1.8 | probable ~27x unit bug in v1's AIMNet2 path (`HARTREE_TO_KCAL` on an eV value) | not executable | S§7.12 |

## 2. frcmod export fidelity  (auditors A, M)
| id | claim | reported | source |
|---|---|---|---|
| 2.1 | export faithful to | 6e-05 ("800x inside the 0.05 target") | S§5 |
| 2.2 | `E_fit` vs exported AMBER energy differ by a pure constant | 1e-11 | S§5 |
| 2.3 | accuracy survives export, butanol `shared` | 0.2158 fitted -> 0.2381 on rebuilt prmtop | S§0 |
| 2.4 | re-minimizing under new parameters moves driven angles 1-7 deg | 0.37-0.69 | S§7.9 |
| 2.5 | `to_frcmod` unexportable constant, butane `shared` | 3.6797 (was understated as 6.1416) | C§2,§3.5 |
| 2.6 | type-level zeroing invariant holds per torsion term on all three molecules | holds | S§5, V§5a |
| 2.7 | `zero_wildcards=False` leaks GAFF energy via tleap file order | 1.100 on 26 of 27 butane `c3-c3` terms; not fixed | S§7.6, C§1 |

## 3. joint n-D fit vs separate 1-D scans at equal budget  (auditor E)
| id | claim | reported | source |
|---|---|---|---|
| 3.1 | joint - fixed-slice separate (as published) | +0.104 / +1.835 / +0.748 / +1.664 | S§3 |
| 3.2 | joint - best relaxed separate (4 protocols) | +0.047 / +0.791 / +0.142 / +0.088 | S§3 |
| 3.3 | joint win rate (was 95-100%) | 80 / 100 / 90 / 75 % | S§3 |
| 3.4 | equal-reference-optimizations axis: butanol `nominal` is a tie | +0.0195 vs draw SD 0.047, jitter 0.028 | S§3 |
| 3.5 | "at d=3 separate is worse than doing nothing" | STRUCK: 3.267 (slice) vs 2.661 (relaxed) | S§3 |
| 3.6 | "in `shared` the separate approach breaks outright" | PARTLY STRUCK: butanol 1.322; ccssco 2.659 | S§3 |
| 3.7 | coupling mechanism refuted: joint on the separate points buys nothing (`nominal`) | -0.006..-0.169 in 5 of 6 cells; coverage worth +0.109..+0.766 | S§1, C§1 |
| 3.8 | `shared` joint dominates separate | +0.676 .. +4.499 | S§1 |
| 3.9 | fraction of draws beating GAFF2 (both sides) | implied by 3.3; Phase 3 reported 95-100% | S§3, V§4 |
| 3.10 | controls are not ill-posed | full rank, cond 7-14 | S§1 |

## 4. points to beat GAFF2 / to match the full-grid fit, and cost ratio  (auditor D)
| id | claim | reported | source |
|---|---|---|---|
| 4.1 | points to beat default GAFF2, d=1 | median 12, IQR 10-13, min 8 | S§2 |
| 4.2 | points to beat default GAFF2, d=2 | median 14.5, IQR 13-18, min 10 | S§2 |
| 4.3 | d=3 crossing | "not yet re-measured" | S§2 |
| 4.4 | points to match the full-grid fit | 60 (d=2 `shared`), 258 (d=3 `shared`) | S§2 |
| 4.5 | "exactly linear in d (20 at d=2, 30 at d=3)" | WITHDRAWN as censored at `n_min` | S§2, C§1 |
| 4.6 | d=1 -> d=2 ratio from the genuine floor | 1.21, not 2.0 | S§2 |
| 4.7 | zero-correction control (`E_MM` alone) beats GAFF2 on | none of the three molecules | S§2 |
| 4.8 | N for the full `gaff` basis to be selectable, `nominal` | 14 / 27 / 39 (d=1/2/3) | S§2 |
| 4.9 | ... `shared` | 39 / 89 / 64 | S§2 |
| 4.10 | at `N = 2*d*nmax` the forced full basis is rank-deficient | in 100% of runs | S§2 |
| 4.11 | `k=5` best or tied-best in all four cells; LOO never better | as stated | S§2 |
| 4.12 | full grids, for scale | 36 / 576 / 5832 nodes | S§2 |

## 5. sobol vs grid-random  (auditor S)
| id | claim | reported | source |
|---|---|---|---|
| 5.1 | `SamplingSettings.mode` default is now `sobol` | sobol | S§7.10, sampling.py |
| 5.1b | **contradiction**: "defaults are unchanged ... `grid-random` ... still ship" | C§4.8 says item 8 NOT DONE | C§4 |
| 5.2 | cell means favouring sobol | 42 of 42, over 391 matched comparisons | S§7.10 |
| 5.3 | largest adverse point | 1.39 SE (docstring: 43 adverse points, none > 1.4 SE; 348/391 points) | S§7.10, sampling.py |
| 5.4 | d=3 advantage is below the noise floor | 0.05-0.10 vs 0.12 | S§7.10 |
| 5.5 | "the advantage grows with d" | DOES NOT SURVIVE (largest of five is a d=2 molecule) | S§7.10 |
| 5.6 | "6 points saved at d=2" | reproduces exactly | S§7.10 |
| 5.7 | "74 points saved at d=3" | DOES NOT REPRODUCE on the rebuilt grid | S§7.10 |
| 5.8 | Phase 3 sobol-vs-grid-random convergence medians (superseded grids) | 26 vs 34 (d=2 nom), 60 vs 73 (d=2 sha), 145.5 vs 211.5 (d=3 nom), 258 vs 283 (d=3 sha) | V§2 |

## 6. the stopping rule at d=1, 2, 3  (auditor S)
| id | claim | reported | source |
|---|---|---|---|
| 6.1 | d=3 specified rule | fires 0/8 | S§7.3 |
| 6.2 | d=3 held-out `nominal` | 8/8, stop N 216 [213-225], gap +0.120 | S§7.3 |
| 6.3 | d=3 held-out `shared` | 8/8, 223 [210-230], gap +0.274 | S§7.3 |
| 6.4 | d=2 specified rule | 14/20, 234 [192-326], gap +0.009 | S§7.3 |
| 6.5 | d=2 held-out `nominal` | 20/20, 197 [196-198], gap +0.014 | S§7.3 |
| 6.6 | d=1 held-out, shipped settings | 0/20, cannot fire on a 36-node grid | S§7.3 |
| 6.7 | `N_min = max_heldout/fraction + window*batch` | 196 (d=2), 204 (d=3) | S§7.3 |
| 6.8 | at d=2, runs stopping exactly at `N_min` | "6 of 8" (a different 8-run config; the headline row is 20 runs) | S§7.3, F part1 |
| 6.9 | stop-N insensitivity to `cv_tol` 1e-4 -> 0.01 | <3% vs the specified rule's 46% (234 -> 126) | S§7.3 |
| 6.10 | no leakage, asserted three ways incl. poisoned held-out energies | fitted `pk`/`phase` bit-identical | S§7.3 |
| 6.11 | d=3 gap +0.120 sits at the d=3 reference noise floor | ~0.1248 | S§7.3 |
| 6.12 | earlier claim "fires at d=2, having missed by 0.0003" | WITHDRAWN (one seed, one grid) | S§7.3, C§4 |

## 7. the cost of the nominal-vs-shared mismatch  (auditor S)
| id | claim | reported | source |
|---|---|---|---|
| 7.1 | cost of stopping on the `nominal` model, d=2 | +0.0407 (was +0.0368) | S§7.8 |
| 7.2 | margin ratio | 4.7x thinner (was 3.0x) | S§7.8 |
| 7.3 | worst seed | +0.0977 against a 0.1 budget; "9.7x at d=1" (= the d=1 margin *ratio*, +0.0011 vs +0.0104 - two quantities in one clause) | S§7.8, F part1 |
| 7.4 | surrogate for the shared columns | R2 median 0.9993, min 0.8256 | S§7.8 |
| 7.5 | surrogate out of sample | RMS 0.306 / max 1.11 at d=2 = 44x the 0.05 tolerance; 226x at d=3; ~13x PK amplification | S§7.8 |
| 7.6 | `ProductionFitter.evaluate` raises in `shared` mode | raises | S§7.8 |
| 7.7 | d=3 `shared` never within 0.1 of its own floor at any budget to N=480 | best 1.6485 vs floor 1.5006 | S§7.7 |

## 8. sensitivity to `cv_tol`  (auditor S)
| id | claim | reported | source |
|---|---|---|---|
| 8.1 | `cv_tol` stays 1e-4, overturning DESIGN 5.1's 0.01 | decision | S§7.10 |
| 8.2 | 0.01 worse on held-out nodes | in 26 of 28 cells | S§7.10 |
| 8.3 | 0.01 costs on the achievable floor | +0.054 (glycol), +0.356 (acetanilide) | S§7.10 |
| 8.4 | 0.01 discards selected terms | 35-73% | S§7.10 |
| 8.5 | "0.05 costs 0.10-0.22 in shared mode" | confirmed | S§7.10, V§5c |
| 8.6 | `_fold_indices` keys folds by **row position** -> floors are the optimistic end | butane 0.0146+-0.0058 (quoted 0.0092); butanol 0.2247+-0.0054 (0.2158); ccssco 1.4992+-0.0007; acetanilide 0.8805+-0.1050 (0.7806); glycol 0.6499+-0.0059; fix not implemented | S§4 |

## 9. unseen molecules and the MD population comparison  (auditors G, M)
| id | claim | reported | source |
|---|---|---|---|
| 9.1 | unseen molecules run end to end | 1,872 nodes, 7,488 ANI-2x optimizations, zero failures | S§7.1 |
| 9.2 | `parametrizani2 fit` could not run at all on a clean checkout | 15 manual fixes, 5 blocking (all claimed fixed) | S§7a |
| 9.3 | the CLI's ring refusal is dead code (`in_ring` never derived) | dead code | S§7a |
| 9.4 | acetanilide 30 deg fails the mirror guard | 0.4805 RMS (limit 0.178, max 3.121), from 2 of 144 nodes | S§7a |
| 9.5 | glycol d=3 grid is the cleanest in the project | 0.0001 RMS | S§7a |
| 9.6 | acetanilide floors / GAFF2 | 0.7806 / 1.9104; glycol 0.6545 / 1.1635 | S§4 |
| 9.7 | 30 deg aliases n=6: unconstrainable `PK*\|sin PHASE\|` | 2.45 (3x its floor) | S§7a |
| 9.8 | alias audit of all 16 committed frcmods | butane/butanol/ccssco exactly 0.0000; glycol 0.0012; acetanilide 2.4543, torque 14.73 | S§0 |
| 9.9 | 24 deg alias-free: unconstrainable content and n=6 amplitude | 2.4543 -> 0.0000; 16.53 -> 1.04 | S§0 |
| 9.10 | 48 paired replicas, ridged export at 24 deg | -12.2 K (t = -3.37), out-of-band 8/48 -> 1/48 | S§0 |
| 9.11 | `n_starts = 8` at 24 deg (545 s) | mirror 1.0049 -> 0.4006, nodes 5 -> 2; `shared` floor 0.8484 -> 0.5807; cancellation 9.42 -> 4.06; 292.2+-13.1 K, 0/48 out of band | S§0 |
| 9.12 | mirror repair substitutes for doubling the starts | within 0.05 of the 8-start grid; but the 30 deg `shared` floor gets worse 0.7806 -> 0.8688 | S§0 |
| 9.13 | exact Boltzmann populations over the 576-node relaxed scan: JS divergence | 0.1718 bits (GAFF2) -> 0.0226 (`shared`), 0.0481 (`nominal`); TV 0.4348 -> 0.1414 / 0.1922 | S§1a |
| 9.14 | provenance: §1a and §7.11 come from a fragment whose agent was stopped, with no hand-back review | stated | S§1a, §7.11 |
| 9.15 | MD: raw `shared` export destroys 1-butanol within 20 fs at 300 K and at 1 K; 3.9e12 K at a 1 K target; 19% bond strain under minimisation | stated | S§0 |
| 9.16 | ridged export, sustained 10 ps at 300 K (501 frames) | mean 306.4 K, max 487.3 K vs GAFF2 313.1 / 521.5; at 1 K target 5.9 K vs 1.07 K | S§0 |
| 9.17 | ccssco raw fit validates the two-tier threshold | ratio 18.2, integrates but 424.9 K at a 300 K target, max 1712 K | S§0 |

## 10. the energy floors and the reference noise floor  (auditors A, C)
| id | claim | reported | source |
|---|---|---|---|
| 10.1 | default GAFF2 baselines | 0.0693 / 0.7615 / 2.6769 / 1.9104 / 1.1635 | S§4 |
| 10.2 | full-grid fit floors (consistent `shared`) | 0.0092 / 0.2158 / 1.5006 / 0.7806 / 0.6545 | S§4 |
| 10.3 | `nominal` floors | 0.0171 / 0.2997 / 1.7546 | C§2 |
| 10.4 | reference noise floor, butane and butanol | < 1e-07 (butanol 8.1e-08) | S§4, C§2 |
| 10.5 | reference noise floor, ccssco (d=3) | 0.1248 RMS, max 4.055; `branch_gap` median 5e-09, max 7.08 | S§4, C§2 |
| 10.6 | mirror-symmetry violation, butanol | 0.0075 (was 0.797, "106x") | C§2 |
| 10.7 | ccssco usable nodes after the rebuild | 5832/5832, 0 failures | C§2 |
| 10.8 | d=3 improvement is 25% smaller than published | 1.5765 -> 1.1763 | C§2 |
| 10.9 | the rebuild improves the d=2 floor under every one of five zeroing conventions | 16-31% | C§2 |
| 10.10 | index- vs type-level zeroing are numerically the same at d=3 | centred RMS 0.0008, max 0.034 | C§2 |

## 11. ill-conditioning, cancellation and the ridge  (auditors A, M)
| id | claim | reported | source |
|---|---|---|---|
| 11.1 | condition numbers | 5.29e4 (butanol `shared`), 9.17e5 (butane `shared`), 1.03 (`nominal`) | S§0 |
| 11.2 | both `shared` fits formally full rank, `FitResult.warnings` empty at `cond_warn=1e8` | stated | S§0 |
| 11.3 | exported amplitudes, butanol `shared` | sum\|PK\| 7123.86 over 26 terms, max\|PK\| 1632.96, range 6.83, ratio 1043x | S§0 |
| 11.3b | **inconsistency**: DESIGN.md 3.8a prints the same row as range **7.10** with ratio **1043** (7123.86/7.10 = 1003) | DESIGN:376 | DESIGN |
| 11.4 | `nominal` cancellation | 4.26 / 1.54 / 0.6x | S§0 |
| 11.5 | gradient residual / torsion force | ~1633 kcal/mol/rad x few deg = 201 kcal/mol/A | S§0 |
| 11.6 | substituent-offset sd on butanol's C3-C4 bond | 1.17-3.85 deg | S§0 |
| 11.7 | new thresholds fire on exactly the right cases | `cond_warn` 1e3, `cancellation_warn` 10, `severe` 100; ccssco `shared` 18.2x; butane+butanol escalated | S§0 |
| 11.8 | auto-ridge result | butane 0.0170 (1e-7, 9.39), butanol 0.2677 (1e-4, 4.94), ccssco 1.6886 (1e-3, 3.23) | S§0 |
| 11.9 | the ridge dominates `nominal` on two of three molecules and ties on the third | stated | S§0 |

## 12. test suite and process claims  (auditor F)
| id | claim | reported | source |
|---|---|---|---|
| 12.1 | suite | 874 passed, 2 skipped, 0 failed | S, C |
| 12.1b | **stale**: `ENV.md` records 571 passed / 20 skipped as the verified-equivalent baseline | ENV.md | ENV |
| 12.2 | 20 invariant tests silently skipped on every clean checkout (14 of them the DESIGN 6.1 zeroing guard) | fixed; "48 passed / 0 skipped in those modules" | S§6, C§1,§3.4 |
| 12.3 | no test was weakened, skipped or deleted at any point | stated | C header |
| 12.4 | ten bookkeeping bugs found pre-audit, nine fixed | table of 11 | C§3 |
| 12.5 | invariants that held unchanged (reversed quartet; methyl summation through tleap <1e-5 at IDIVF 1 and 3; tied dihedrals; four quartets one zero each; proper/improper; four index conventions) | held | C§3 |
| 12.6 | instance-keying damage with training RMSE unchanged | butanol 0.376 -> 24.20, ccssco 2.373 -> 134.83 | C§3.3 |
| 12.7 | model selection keyed on atom numbering | fixed, 7.4e-15 | C§3.2 |

## 13. defaults, budget and refusals
| id | claim | reported | source |
|---|---|---|---|
| 13.1 | per-free-parameter budget does not work as one number | factors 0.8/1.8/6.2 (`nominal`), 0.2/1.8/never (`shared`) | S§7.4 |
| 13.2 | `RECOMMENDED_POINT_BUDGET_FACTOR = 4.0` ships labelled, not as the default; factors below 1.25 refused | stated | S§7.4 |
| 13.3 | torsion inventory is not monotone in d | butanol 71 `shared` columns at d=2, ccssco 51 at d=3 | S§7.4 |
| 13.4 | two fitted torsions in one ring are refused, on four lines of evidence | pair occupies ~11% of the 2D torus | S§5 |
| 13.5 | multi-start is the right default | gap to the lowest branch 0.001 (d=2) / 0.066 (d=3) at `n_starts=4` vs 0.280 / 0.160 single-start; warm start 0.369 above the best branch | S§5 |

## 14. further `validation.md` claims still quoted as live
| id | claim | reported | source |
|---|---|---|---|
| 14.1 | export decomposition: dropped constant alone | 1.2e-11 (butanol) / 6.4e-11 (ccssco) | V§3 |
| 14.2 | frcmod export + zeroing + tleap | 6.2e-05 / 7.5e-05 | V§3 |
| 14.3 | relaxation contribution | 0.371 / 0.687 | V§3 |
| 14.4 | restraint contamination | 0.096 / 0.351 | V§3 |
| 14.5 | driven angles move on re-minimization | mean 1.32 / 1.88 deg, max 3.08 / 6.60 | V§3 |
| 14.6 | unexportable constant, butanol | -146590.86 | V§3 |
| 14.7 | v1's 0.30 gap = relaxation (dominant) + restraint contamination, not an export bug | v1 fit 0.4474 vs verification 0.7450 | V§3 |
| 14.8 | separate-vs-joint, superseded: fraction of *separate* fits that beat default GAFF2 | 88% / 64% / 10% / 20% (butanol nom / ccssco nom / butanol sha / ccssco sha) | V§4 |
| 14.9 | fraction of joint draws beating the separate fit | 95% (butanol nominal), 100% (other three) | V§4 |
| 14.10 | equal-budget node counts for a d-scan protocol | 47 (butanol), 52 (ccssco) | V§4 |
| 14.11 | `angle_source` price of choosing `mm` | <= 0.046 (butanol `shared`); 0.001-0.009 elsewhere | V§5e |
| 14.12 | `|angles_ref - angles_mm|` | mean 0.408 / 0.562 deg, max 1.98 / 8.52 deg | V§5e |
| 14.13 | silent-failure sweep clean; 4 ccssco nodes `ok=False`, dropped set == failed set | as tabulated | V§5f |
| 14.13b | **superseded by C§2**: the rebuilt ccssco grid is claimed 5832/5832 with 0 failures, so V§5f's "4 dropped" no longer describes the shipped grid | contradiction | V§5f vs C§2 |
| 14.14 | position-constraint modes (`off`/`ring_relaxed`/`v1`) | NOT MEASURED, handed back unfinished | V§5g |
| 14.15 | MM-side `delta` hysteresis 1.06 at d=3 "not re-checkable, because every node is generated from the same cached template" | stale justification: that defect was the single-template bug, fixed in the rebuild, and the superseded-notice at the top of `validation.md` does not list §5e | V§5e |
| 14.16 | DESIGN's "v1's position constraints measurably hurt acyclic systems" (delta p95 1.69 vs 1.50; 3.70 vs 2.78) | not independently verified | V§5g |

## 15. coordinator findings on the reports themselves (no recomputation needed)
| id | finding | evidence |
|---|---|---|
| 15.1 | **Three cited raw-result files were never committed on any branch**, while `item5_ground_truth.md` states "Raw results, all under `reports/data/`": `hysteresis_ccssco_8starts.json`, `ground_truth_old_vs_new.json`, `ground_truth_emm_check.json`. The second is the only raw evidence for the 0.005 / 0.472 / 2.144 single-template bias - `CHANGES_PRE_AUDIT.md` §0, "the one finding that explains most of the others". | `git log --all --diff-filter=A -- reports/data/<f>.json` empty for all three |
| 15.2 | `CHANGES_PRE_AUDIT.md` §4 declares items 7 (unseen molecules), 8 (sobol / `cv_tol`) and 9 (MD) **NOT DONE** and states "**the defaults are unchanged** ... `grid-random` and `cv_tol=1e-4` still ship", while `SUMMARY.md` §7.10 reports all three as done and the default as **`sobol`** - which is what the code does (`sampling.py`). SUMMARY points the reader at CHANGES as "the full old -> new accounting". | file dates 11-25 vs 11-26; `SamplingSettings.mode = "sobol"` |
| 15.3 | `DESIGN.md:376` prints butanol `shared` as `sum|PK|` 7123.86, range **7.10**, ratio **1043**; 7123.86/7.10 = **1003**, and the 1043 figure matches the **6.83** range quoted in `SUMMARY.md` §0. One of the two numbers in that published row is wrong. | arithmetic |
| 15.4 | `SUMMARY.md` §7.8 reads "a worst seed of +0.0977 against a 0.1 budget - 9.7x at d=1". The 9.7x is the **d=1 margin ratio** (+0.0011 vs +0.0104) from `part1_stopping_and_shared.md:544`, not a multiple of the 0.1 budget; as written a reader will read it as 9.7x the budget. | fragment line 544 |
| 15.5 | `SUMMARY.md` §7.3 reports the d=2 held-out row as **20/20 runs, stop N 197 [196-198]** and then says "at d=2 **6 of 8 runs stop exactly at `N_min`**". The 6/8 comes from a **different** 8-run configuration (`reserve 30 / k8`) in the fragment; two experiments are merged into one sentence. | fragment lines 357-376 |
| 15.6 | `SUMMARY.md` §7's limitation list is numbered **1,2,3,4,7,8,5,6,9,10,11,12** - out of order, so a cross-reference to "limitation 3" or "limitation 5" is ambiguous. | sed over §7 |
| 15.7 | §2's GAFF2 bars are the **rebuilt**-grid values (0.0693 / 0.7615 / 2.6769) while all of §3 is on the **superseded** grids (ccssco GAFF2 3.1982). §3's surviving verdict "ccssco relaxed separate reaches **2.659**, beats GAFF2" is a **0.54** margin on the superseded bar (3.1982) and only **0.018** on the rebuilt bar (2.6769) - 7x below the project's own d=3 reference noise floor of 0.1248, i.e. not resolved at all. The two bars sit 10 pages apart in one document with no warning at the point of use. | S§2 vs S§3 |
| 15.8 | `ENV.md` still records "571 passed, 20 skipped" as the **verified-equivalent** baseline for the dedicated env, and presents those 20 skips as "the backend-dependent tests skipping cleanly, as required" - the exact statement `CHANGES_PRE_AUDIT.md` §1 records as **FALSE** and as the coordinator's own error. `ENV.md` was not updated. | ENV.md vs C§1 |
| 15.9 | `scripts/` is committed empty; `notebooks/` holds one entry. Nothing cites a missing script, so this is cosmetic. | ls |
| 15.10 | "**No test was weakened, skipped or deleted at any point**" (C header) **holds on the git record**: five test functions were removed over the branch's history, and each was a rename or re-specification with net added lines (`ea8f368`, `7097ff9`, `e87055a`, `f6acfa7`, `483e28b`). The nuance: the instance-keying guard was re-specified **twice** - from pinning 24 kcal/mol, to "tens of kcal/mol", to a qualitative `is_costly_and_invisible` with a 3x ratio threshold against a measured 5.2x - which its docstring documents and justifies (the magnitude was partly a reference artefact). | `git log -S"def test_..."` |
| 15.11 | **The suite's own instrument is untested.** 17 of 31 files in `tests/` import from `benchmarks/`; nine route through `benchmarks/validation/gtfit.py`, whose functions (`angle_blocks`, `consistent_full_grid_fit`, `instances_on_zeroed_type_bonds`, `measure_instance_angles`, ...) have **no test asserting their own correctness**. The DESIGN 6.1 zeroing invariant - "the most important cross-module consistency property in the project" - is therefore asserted through glue code with no guard of its own. | grep over `tests/` |
| 15.12 | `tests/` contains **73 `pytest.skip(` call sites and 26 `skipif` markers** across 727 test functions, while the suite reports only 2 skips. That is the exact shape of the defect that made 20 guards vacuous for the whole of Phase 3; whether any still hides a missing fixture is auditor F's F2. | grep over `tests/` |
