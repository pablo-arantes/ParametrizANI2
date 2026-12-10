# ParametrizANI2 — summary

**Status: 0.1.0, the first public beta (2026-12-10).** This file began as the
pre-audit revision of 2026-11-24, which superseded the Phase 3 version, and it
has been corrected in place since: nothing in it was deleted, and every
retraction and "did not survive" note stays where it was made, with its date.
The full old -> new accounting is `CHANGES_PRE_AUDIT.md`; each change's detail
and reproduction commands are in `reports/changes/`.

**Suite totals are not quoted here, because they go stale with every commit.**
Run `python -m pytest -q -p no:randomly`, or read the CI run
(`.github/workflows/ci.yml`). What the suite does and does not guard is in
`docs/testing.md`. *(This line said "874 passed, 2 skipped, 0 failed" on
2026-11-24, and the count was 1520 passed, 4 skipped at the start of the
0.1.0 integration pass on 2026-12-10, before the item 9 tests were added. The
audit found the three totals then published in this repository (874 / 906 /
571) all wrong, item 9.)*

**Direction of travel, stated first: the pre-audit work made this project's
claims smaller, not larger, in almost every case.** Nothing below was tuned
until it looked good; where a result got worse it is reported as worse.

Guidelines quoted from C. Hopkins, PhD thesis, University of Florida, Ch. 3.
Credits: Rotational Profiler (Rusu *et al.*); Hopkins & Roitberg (the sampling
idea); ParametrizANI v1 (Arantes *et al.*, JCIM 2025,
doi:10.1021/acs.jcim.5c01957).

---

## State at 0.1.0

*Written 2026-12-10 for the 0.1.0 release. Everything after this section is the
record it summarises, oldest corrections included.*

**What the method does.** It fits the AMBER/GAFF2 torsion terms of `d >= 1`
dihedrals *together*, against a relaxed reference surface from an ML
potential (ANI-2x by default), refitting analytically after every sampled
point, and writes the result as an frcmod. At `d = 1` it reproduces
ParametrizANI v1 exactly: worst |delta| **5.556e-07** against a 1e-6
requirement, `reports/data/v1_regression.json`.

**What was measured, on the grids as they stand.** Seven committed relaxed
ANI-2x grids, five molecules, `d` = 1 to 3. Since 2026-12-10 every grid's
reference, MM and GAFF2 columns hold the lowest minimum found at each node
(the fourth change to the floors, `reports/changes/branch_consistent_eref.md`).
Full-grid RMSE in kcal/mol, relative energies:

| | butane | 1-butanol | ccssco | acetanilide | glycol |
|---|---|---|---|---|---|
| `d` | 1 | 2 | 3 | 2 | 3 |
| default GAFF2 | 0.0697 | 0.7126 | 2.2917 | 1.5534 | 1.1635 |
| shipped fit, `random_state` 0 (the default) | 0.0168 | 0.2265 | 1.0439 | 0.4354 | 0.6914 |
| shipped fit, `random_state` 0-4 | 0.0153-0.0168 | 0.2255-0.2326 | 1.0439-1.0443 | 0.3413-0.5537 | 0.6914-0.6923 |
| floor (basis minimum, ridge off) | 0.0039 | 0.1872 | 1.0055 | 0.2917 | 0.5991 |

Sources: `reports/data/auto_ridge_table.json`,
`branch_consistent_eref_floors.json` and `floor_definition.json`.

* **These are fits to every node of a grid, scored on the same nodes.** They
  say how closely the shipped model can describe the surface. They do not say
  how few points it needs. That is §2, re-measured on these grids on
  2026-12-10: sampled sparsely, the fit first beats default GAFF2 at a
  median of 12 / 13 / 16.5 points (`nominal` design, Sobol) and 15 / 15 / 19
  in the shipped `shared` design, and stays below it from 14 / 17 / 28.5 and
  19 / 19 / 29.5. That is one molecule at each `d` and 100 runs each; the bar
  differs at each `d`, so it is not a scaling law.
* **The shipped fit beats default GAFF2 on all five, by 1.7x (glycol) to
  4.2x (butane) at the default seed.** Every one of those margins was smaller
  than first published: until 2026-12-10 the GAFF2 column made its own
  single-start branch choice, which made GAFF2 look worse than it is by
  0.049 (1-butanol), 0.36 (ccssco) and 0.72 kcal/mol (the 24 deg acetanilide
  grids).
* **Quote the seed range with any shipped RMSE.** The CV folds are now keyed on
  the points, so the result no longer depends on row order, but it still
  depends on `random_state`. On acetanilide the seed alone moves it 0.21
  kcal/mol, half its value and more than most differences this report
  compares.
* **The unregularised `shared` export is not integrable** (§0): it blows up in
  dynamics on 1-butanol and glycol at every temperature tried. The shipped
  fitter's automatic ridge makes every export tested integrable, on four
  molecules. Thermal fidelity was only ever judged by a 0.5 ps protocol that
  has been retracted (§-1); at 5 ps, no export that was measured runs
  resolvedly hotter than GAFF2.

**What the audit found.** An independent audit (`audit/AUDIT_REPORT.md`)
re-implemented the fitting engine from scratch and reproduced every
coefficient bit-identically on five molecules. It confirmed the `d = 1`
regression, the aliasing analysis and the failure of the unregularised
`shared` export. Its verdict was that the science is largely sound and the
write-up was not yet publishable. Its closing list, "What I would not yet tell
a referee", has 14 items. Their state at 0.1.0:

| # | the audit's item | state | closed by, or why open |
|---|---|---|---|
| 1 | the reported floors are floors | **closed, with a residual** | the floor is the basis minimum (2026-12-06, DESIGN 3.2a); `E_MM` is evaluated at the geometry the grids ship (2026-12-08, `ap1_sidecar.md`); `E_MM` and `E_ref` are the lowest branch at every node (2026-12-09 and 2026-12-10). The two independently built 24 deg grids now agree to 0.0003 kcal/mol RMS, where they disagreed by 0.650. Residual: the mirror test certifies nothing below 0.05, and 16 ccssco candidate starts failed (`branch_consistent_eref.md` §2, §7) |
| 2 | the export is faithful to 6e-05 | **closed** | 7 `PK` / 6 `PHASE` decimals (owner decision, 2026-12-09): worst error 1.67e-06 over every configuration, `export_faithfulness.json`. The CLI fits only the quartets `mm.py` zeroes (§-2). Guaiacol's 0.1801 was not re-measured |
| 3 | the exported force field is usable | **closed at the cause, not re-measured** | no aromatic ring bond gets a fitted record any more (§-2, `tests/test_guaiacol_export_zeroing.py`); the 57 deg ring pucker was not re-run, which needs a guaiacol grid |
| 4 | the cancellation ratio means something | **closed** | the ratio is canonical, so rewriting the same potential cannot move it. Above `cancellation_severe` it separates the 3 recorded blow-ups (570 to 991) from 14 integrable exports (at most 19.8), a 28.8x gap. It predicts no thermal outcome and no force magnitude (`cancellation_invariance.md`, re-measured in `branch_consistent_eref.md` §9d) |
| 5 | the ridge resolved §0 | **partly closed** | λ no longer depends on row order. The same terms, folds and λ are chosen under any permutation, and the parameters are bit-identical with Accelerate or OpenBLAS and equal to about 1e-11 with MKL (`row_order_invariance.md`), and a ridge that fails now raises a `RuntimeWarning` and sets `ridge_failed`. Open: λ and the RMSE still depend on `random_state`; the 2.5x and 2.9x costs the auditor measured on guaiacol and 2-fluoroethanol were not re-measured; on the acetanilide grids it costs 1.03x to 1.56x |
| 6 | any "runs N% too hot" verdict | **closed by retraction** | §-1. The harness defaults to 5 ps of equilibration (10 ps below 100 K) |
| 7 | "points to beat GAFF2" and "points to match the full-grid fit" as headlines | **partly closed** | "points to beat GAFF2" is re-measured on the current grids (2026-12-10, §2). First passage: 12 / 13 / 16.5 (`nominal`) and 15 / 15 / 19 (shipped `shared`). Sustained: 14 / 17 / 28.5 and 19 / 19 / 29.5. One molecule per `d`, 100 runs each, not a scaling law. Open: "points to match the full-grid fit" is still from the single-start grids of 2026-11-23 (`reports/data/SUPERSEDED.md` G4). "Linear in `d`" is withdrawn everywhere it was stated |
| 8 | the joint fit beats separate 1-D scans | **re-measured; the claim is narrower** | on the current grids (2026-12-10, §3). At equal points joint mostly wins, but on ccssco it loses to the single-start relaxed scan (−0.52 / −0.55). At equal reference optimisations it loses 6 of 8 cells against the scans that spend one optimisation per point, and ties 2. The reference-data policy moves either side by 0.5-1.5 kcal/mol on ccssco, as much as or more than the method does. The coupling/coverage decomposition (§1) is still from the single-start grids |
| 9 | the test suite guards the science | **closed** | `energy_scale` is pinned against independent constants and against a computed physical barrier, proven by mutation; tests that only re-read a committed record carry a `record_pin` marker; `docs/testing.md` says what the suite guards and what it does not |
| 10 | a referee can reproduce it on their own molecule | **closed, with one gap** | `fit --full-grid` builds a grid, every `fit`/`refit` reports default GAFF2 on the same points, `--root` works from a wheel install, and the CLI floor equals the published floor to 1e-12 (`referee_reproducibility.md`, `cli_floor_consistency.md`). Gap: no documented command turns a `fit --full-grid` store into the grid the crossing-point study reads |
| 11 | provenance | **closed by disclosure** | the files that never existed are named, with the re-derivations that reproduce them, in §"Provenance" below |
| 12 | internal contradictions | **closed** | `CHANGES_PRE_AUDIT.md` §4 carries a dated correction; DESIGN 3.8a's table re-measured and checked cell by cell; §7's numbering; the §2/§3 GAFF2 bars; `ENV.md` |
| 13 | a "gap to its floor" describes the shipped configuration | **partly closed** | the floor is labelled as a bound on the energy fit, with the shipped value beside it, and the like-for-like gaps are defined (`row_order_invariance.md` §5, measured on the 2026-12-09 grids). The held-out stopping gaps are re-measured like for like on the current grids (2026-12-10, §7 item 3): a shipped stop lands +0.034 (d=2) and +0.153 (d=3) from the shipped full-grid fit. Still open: the §5 table itself is on the 2026-12-09 grids |
| 14 | the d=3 "ceiling" | **closed by retraction** | it is a schedule: on the current grid the gap is 0.0000 at the full grid and first under 0.1 at N = 360, marginally (+0.0994; `d3_learning_curve.json`) |

**What is still open beyond that list.** No ring system, charge or
stereocentre has been fitted, and `d = 4` is untested. There is one molecule
at `d = 1` (butane), two at `d = 2` (1-butanol, acetanilide) and two at
`d = 3` (ccssco, glycol). MD was run in the gas phase only. Charges are never
refitted.

### Provenance (audit item 11)

These evidence files were cited by this report and **never existed in the
repository, on any branch**:

* `hysteresis_ccssco_8starts.json`;
* `ground_truth_old_vs_new.json`;
* `ground_truth_emm_check.json`.

`reports/data/ground_truth_surface_checks.json` exists, but it describes the
superseded single-start grids (`mirror_symmetry: null`).

Between them they were the raw evidence for the single-template bias
(0.005 / 0.472 / 2.144 kcal/mol, `CHANGES_PRE_AUDIT.md` §0), butanol's 0.0075
mirror violation and ccssco's 0.1248 / 4.055. **All of them reproduce by
independent re-derivation**: the audit re-derived the bias as 0.0048 / 0.4917 /
2.1562 from the committed `singlestart/` grids (`audit/findings_C.md`), and
the current grids'
mirror records are `reports/data/mirror_by_surface.json` and
`branch_consistent_eref.json`. A referee can check the re-derivations, not the
originals.

Three further gaps:

* **The butane auto-ridge row (0.0170 / λ 1e-7 / 9.39)** in §0's first table
  has no committed frcmod and no committed JSON. It stays in place as what was
  published on 2026-11-25, marked unverifiable. The table now in force is
  archived with every cell in `reports/data/auto_ridge_table.json`.
* **`reports/data/linearity_ccssco.json` predates the report that cites it**
  (`reports/changes/item3_linearity.md`), so item 3's d=3 fold-sensitivity
  RMSEs have no committed record behind them. The crossing point itself was
  re-measured on the current grids on 2026-12-10
  (`remeasure_crossing_*.json`, §2); the fold-sensitivity RMSEs were not.
* **0.2381** ("survives export", §0) has no producer in `reports/data/`. The
  current export error is in `export_faithfulness.json`.

---

## -2. CLOSED: the export no longer writes torsions nothing zeroed

The audit's two most serious findings -- the export unfaithful by **0.1801
kcal/mol** on an aromatic molecule and the exported force field **puckering
benzene 57 deg out of plane** -- had one cause. `shared` wrote a frcmod `DIHE`
record for **every** inventory quartet, a frcmod record *replaces* the
`gaff2.dat` value, and `mm.py` removes the GAFF energy only on the **driven**
central type bonds. Anything in the first set and not the second was fitted
against an `E_MM` that still held its torsion and exported without it.

**Fixed, by fitting the set `mm.py` actually zeroes** --
`TorsionInventory.instances_on_driven_type_bonds`, which the benchmark harness
had used all along while the CLI used the whole inventory. Narrowing the
*export* instead would have made `E_fit != E_exported`, so the fit was
narrowed, not the export.

| molecule | undriven quartets before | after |
|---|---|---|
| acetanilide (this project's own) | **7**, 5 of them ring | **0** |
| guaiacol (the auditor's molecule) | **9**, incl. `ca-ca-ca-ca` | **0** |

Guaiacol reproduces the auditor's count of 9 exactly, on the auditor's own
`ligand.mol2` and driven pair, and goes to 0. **After the fix no aromatic ring
bond gets a fitted record at all**, so the ring keeps its GAFF2 surface --
`ca-ca-ca-ca` at phases of 90 and 270 deg was what made the planar ring a
point of maximum torque. Pinned by `tests/test_guaiacol_export_zeroing.py`
and `tests/test_cli_fits_the_consistent_list.py`.

**The cost, which is real and in the honest direction.** On the acetanilide
24 deg / 8-start store the training RMSE goes **0.7281 -> 1.1969** and CV
**0.8945 -> 1.4720**, because the old fit had seven extra parameter sets whose
GAFF energy was still in `E_MM` -- it was fitting energy it had no business
fitting, and flattening a benzene ring to do it. A worse score from a
correctly specified model is the right trade. **The published floors did not
move for this reason**: `refit --ground-truth` still gives butanol 0.2660 /
0.2832 and ccssco 1.6886 / 1.6990, because a grid's own stored instance list
was already the consistent set. Only fresh `fit` runs were affected. (The
floors *did* move later, for an unrelated reason — the definition change of
2026-12-06; see the next CLOSED section.) *(Those refit numbers are of
2026-11-24. On the current grids, and since 2026-12-09 on the type-level design
the published floor uses, `refit --ground-truth butanol` gives 0.2265
training / 0.2461 CV: `docs/quickstart.md` §5, checked against a live refit by
`tests/test_docs_accuracy.py`. ccssco's shipped fit is 1.0439 at
`random_state` 0, `reports/data/branch_consistent_eref_floors.json`.)*

*Scope: this closes the structural claim -- which quartets get written over.
0.1801 and 56.97 deg are not re-measured on guaiacol, which would need a fresh
grid and fit there.*

## -1. RETRACTION: every "runs N% too hot" verdict in this report is an equilibration artefact

**An external audit (`audit/AUDIT_REPORT.md`, finding 18, blocks publication)
found that the MD harness equilibrated for only 0.5 ps, and that every
thermal-fidelity verdict built on it does not survive a proper equilibration.**
Confirmed by the auditor with OpenMM BAOAB and independently re-run inside this
project's own ASE harness; the two agree within the replica spread at every
point. Sweeping **only** the equilibration length, paired on the replica seed:

| leg, minus GAFF2 (K) | 0.5 ps (published) | 2 ps | **5 ps** | 10 ps |
|---|---|---|---|---|
| acetanilide 30 deg, ridged | **+38.1 (t = +7.02)** | +15.5 | **+4.9 (t = +0.94)** | +2.7 |
| acetanilide 30 deg, raw | +43.5 (+6.40) | +11.1 | **-0.3** | +5.9 |
| acetanilide 24 deg / 8, ridged | +5.3 (+0.77) | +2.1 | +2.2 | +2.0 |
| ccssco, raw | **402.6 K (1.34x target)** | 319.0 | **291.6 K (0.97x)** | 297.0 |

> *Re-measured 2026-12-10 on the current grids* (`branch_consistent_eref.md`
> §9c, 12 paired replicas, minus GAFF2 at 5 ps): acetanilide 30 deg raw -7.5
> (t -1.05), ridged -2.5 (t -0.41); 24 deg / 4 raw +6.5 (t 1.51), ridged -0.6
> (t -0.09); 24 deg / 8 raw -12.4 (t -2.07), ridged -8.6 (t -1.16). Nothing
> is resolved hotter than GAFF2 at 5 ps, and nothing is out of band. The one
> contrast resolved from zero is colder. At a 1 K target a 1 K run still
> needs 10 ps.

**The cause is measured, and it is this project's own §7 item 9**: the stored
node geometry is **not a stationary point of the exported potential**, so the
run releases that strain. At a 1 K target the successive 5 ps windows for
acetanilide 30 deg ridged are **91.3, 1.6, 0.94, 1.11, 1.13, 1.03 K** - and
**0.87 K from the start if the geometry is minimised first**.

**And the protocol was biased, not merely noisy.** GAFF2 is also unequilibrated
at 0.5 ps, but by only ~13 K against the fitted legs' 25-44 K - so pairing
against GAFF2 did not cancel the artefact, it **amplified** it. That is why
every fitted leg looked hot.

### Retracted

* **"ccssco raw integrates but runs 42% too hot (424.9 K)"** - the number
  reproduces at 0.5 ps; the verdict does not. **291.6 K = 0.97x target at 5 ps.**
* **"acetanilide FAILS the MD check and the ridge does not fix it."**
* **"24 deg flips the shipped export from unfaithful to faithful."**
* **"It takes an alias-free step *and* enough starts"** - *as an MD result*.
* The **-12.2 K, t = -3.37, 8/48 -> 1/48** improvement: the arithmetic is exact
  and reproduces, but what it compares is start-geometry strain at the node
  geometry, gone by 5 ps.

### What survives

* **The catastrophic blow-ups are real**: butanol raw at **3.9e12 K** and
  glycol raw are instability, not a transient - no equilibration fixes a
  12-order-of-magnitude excursion, and the 19% bond strain under plain
  minimisation needs no thermostat at all. **The ridge is still necessary.**
  *(Re-measured 2026-12-10 on the current export: the 1-butanol raw fit now
  minimises with every bond intact, strain 1.0002, and still blows up at every
  ladder target, 2.6e8 K at 1 K; `md_populations_butanol_stability.json`,
  `item9b_md_butanol.json`. The bond-breaking was a property of the old fit;
  the blow-up is not.)*
* **Everything model-level**, which never depended on MD: the aliasing
  arithmetic (re-derived and rank-verified by the auditor, exact at
  15/20/24/30/36/40/45/60 deg), the alias being confined to acetanilide across
  all 27 frcmods, the n=6 collapse 16.5308 -> 1.0376, every grid-quality
  number, the reflection repair (0.7806 -> 0.8688 as published; **0.6591 ->
  0.6690 at the corrected floor definition**, same sign, 9x smaller), and the
  committed
  `e_ref` surface to RMS **2.5e-07**. *(2026-12-10: on the branch-consistent
  grids no discordant mirror pair is left, so the repair is exactly 0 on every
  grid (`floor_dependents.json`), and no current export carries a material
  alias: acetanilide 30 deg 0.0041, glycol 0.0014. The 24 deg contrast these
  bullets describe was measured on grids that were off-branch at 42 and 71
  nodes; see the 24 deg section below.)*
* **The export *ordering*** - the artefact ranks exactly with the force each
  export exerts at the stored node geometry (24/4 raw 16.87 kcal/mol/A ->
  +88.9 K; 30 deg ridged 15.15 -> +32.5; 24/8 ridged 3.415 -> +1.7). So the
  0.5 ps protocol was a noisy proxy for a real quantity that the **node force
  measures directly and without a thermostat**. The ordering stands; the
  thermal-fidelity label does not.
  > **Did not survive (2026-12-09, re-measured 2026-12-10).** The ranking holds
  > on the three legs quoted and not in general: over the nine exports with a
  > recorded 0.5 ps excess, the recorded node force ranks with it at Spearman
  > 0.02, and it no longer separates the blow-ups from the integrable exports
  > (0.19x). `reports/changes/cancellation_invariance.md` §3,
  > `reports/data/cancellation_invariance.json`.

**Harness fixed - but the first fix was itself insufficient (audit M 5.6).**
`DEFAULT_EQUILIBRATION_PS = 5.0` closed the 300 K case and **not** the 1 K one:
at 5 ps every fitted leg is still **12/12 outside the band**, because the band
at 1 K is +-0.15 K while the residual transient is ~0.3 K. **GAFF2 is inside at
every length**, which isolates the mechanism - it starts near its own minimum
and the fitted exports do not. (Had GAFF2 also been out, the cause would be the
thermostat, not the start geometry.) The default is now a **function of the
target** (`recommended_equilibration_ps`: 5 ps at >= 100 K, 10 ps below),
because the transient is a fixed amount of *energy* and what matters is its
size relative to the target, which grows without bound as the target falls. A
single constant was always going to fail somewhere colder than it was tested.

**That is the fourth instrument this audit found trusted outside the range it
was checked in** - after the 0.5 ps equilibration, the row-order lottery and
the N = 480 probe. The pattern is not "the numbers were wrong"; it is **"the
numbers were measured in one regime and quoted in another."**

Original fix, retained: `DEFAULT_EQUILIBRATION_PS = 5.0`,
`PUBLISHED_EQUILIBRATION_PS = 0.5` retained as a named constant so published
numbers stay reproducible, `equilibration_sweep()` makes the dependence a
first-class measurement, and every ladder/sustained/spread result now records
its own `equilibration_ps`. 9 new tests, including one asserting that **GAFF2 is
also unequilibrated at 0.5 ps** - the reason pairing did not save us.

### CORRECTION: both reference noise floors quoted in this report are wrong

Audit findings 2 and 3, and they invalidate several "resolved / not resolved"
judgements made throughout this document - including ones stated with
confidence.

**1. The d=3 floor is quoted on the wrong surface: 0.38-0.54, not 0.12.**
`0.1248` is **exact** - but it is the mirror violation of **`E_ref`**, whereas
every floor in this report is an RMSE of `delta = E_ref - E_MM`. The violation
of `delta` is **0.5439**, because **`E_MM` makes its own branch choice at 256 of
5,832 nodes**, and the audited noise on the fitted surface is **0.38**. So
against a d=3 floor of 1.4986 the reference noise is **25-36%, not 8%** - and
every "do not resolve below ~0.12 at d=3" caveat in this report is roughly
**4x too permissive**.

> **Fixed since (2026-12-09 and 2026-12-10).** The 0.5439 was `E_MM`'s own
> branch choice. On 2026-12-09 `E_MM` became the lowest restrained minimum at
> every node, which took `delta`'s mirror violation to 0.1249, so the 0.12
> caveat was right for that grid. On 2026-12-10 `E_ref` was made
> branch-consistent too (860 of 5,832 ccssco nodes replaced), and `delta`'s
> mirror violation is now **0.0021**, against a d=3 floor of **1.0055**
> (`reports/data/mirror_by_surface.json`). The mirror test cannot certify
> error below 0.05, which is where `do_not_resolve_below_kcal` now sits on
> every grid; that is the detector's limit, not a measured error.

**2. The `< 1e-07` floor for butane and butanol is not a noise floor at all.**
That quantity is a **one-sided determinism check** (`stored - min(starts)`, with
3 fresh starts against the grid's own 4) which, as the auditor puts it, can
barely fail. The **spread between those same starts** is `1.47e-04` (butane) and
**1.023 RMS / 2.069 max** (1-butanol). *(These two are the auditor's own
measurement on 3 fresh starts, `audit/findings_C.md`; they are not in
`hysteresis_rebuilt_grids.json`, whose 1-butanol spread is mean 0.948, p95
1.796.)* So the claim that butanol's floors are
"limited by the fit basis, not by the reference" is **unsupported**: the
reference spread (~1.0) is larger than the floor (0.2024) it was said not to
limit. *(The floor is 0.1872 since 2026-12-10. The reference side has since
been made branch-consistent: one 1-butanol node of 576 moved, by 0.128
kcal/mol, at a 0.01 kcal/mol replacement threshold, `branch_consistent_eref.md`
§2. The 1.023 RMS spread between starts was measured before that and was not
re-measured.)*

**3. Two downstream claims move with them.** The `sobol` d=3 advantage caveat is
right in direction but belongs **to the molecule, not to `d`**: on ccssco the
0.05-0.10 advantage is 4-8x below that grid's real 0.38 noise, while on glycol
the same advantage is **300x above** its noise and *is* resolved. And the
"within 0.1 kcal/mol of the full-grid fit" match criterion is 5.7% of the d=3
floor and **below the project's own d=3 noise** - under a 10% *relative*
tolerance the d=2 -> d=3 point-count ratio is **2.2x / 0.86x, not the "clearly
superlinear 4-6x"** reported in §2.

These are not yet re-measured *(the `sobol` caveat is from the item 8
defaults study on the multi-start grids of 2026-11-24; the convergence ratio
is from the single-start grids of 2026-11-23, before the multi-start rebuild
and the branch fixes — `reports/data/SUPERSEDED.md` G1, G4)*; they are recorded as superseding the figures
elsewhere in this document. **Findings 19 and 21 and the floor half of finding
1 are now closed** (next section): the floor is the basis minimum, so
acetanilide's 0.6591 *is* the published number rather than a correction to it,
the row-order dependence no longer reaches a published floor, and the
unregularised-vs-ridged comparison is labelled as what it is. What remains of
finding 1's larger half, A-P1, is **now CLOSED** (2026-12-08). The three
development grids' floors were scored against an `E_MM` computed at a
re-minimised geometry the grids do not ship, which on butane the auditor
measured as **5.4x the floor it measures** (against the floor as it then stood,
0.0092; re-measured independently it is **11.97x** the corrected 0.0042). The
type-level sidecar now takes a **single point at `geom_mm`**, the geometry the
design matrix uses, so `E_MM` and the angles describe one geometry and the
surface is exactly reproducible from committed files. Floors got tighter again
— butane 0.0042 → **0.0039**, butanol 0.2085 → **0.2024** — and every
dependent number was re-derived. `mm_mode` was *not* the lever and did not
move. See `reports/changes/ap1_sidecar.md`.

> **What A-P1 did *not* fix, and is now the largest remaining block:**
> butanol's committed `E_MM` is **not branch-consistent across its nodes** —
> `stored − best branch found` p95 **0.5518**, max **0.9965** kcal/mol, i.e.
> 4.4x the artefact just removed. That belongs to the grid's geometry
> generation rather than to where `E_MM` is evaluated, and it is untouched
> (`reports/changes/ap1_mm_mode_butanol.md` §6).
>
> **Fixed 2026-12-09 (MM side) and 2026-12-10 (reference side).** `E_MM` is the
> lowest restrained minimum at every node (254 of 576 1-butanol nodes moved;
> `reports/changes/branch_consistent_emm.md`), and so is `E_ref`
> (`branch_consistent_eref.md`). The production default, `mm_starts =
> "single"`, keeps the old single-start behaviour for 0.1.0, by the owner's
> decision; `"all_available"` ships as an opt-in.

### CLOSED (2026-12-06): "the floor" was neither a minimum nor a stable number; it is now the basis minimum

Audit findings 19 and 21 and the floor half of finding 1, measured and then
**fixed**. **Nearly every headline number in this report is a floor or a gap to
one**, so this moved all of them. The defect is kept below, in full, because the
fix has to be auditable against it; the new definition is in DESIGN 3.2a and
every number it moves is logged in `CHANGES_PRE_AUDIT.md` §"Floor definition".

**THE CHANGE.** `gtfit.FLOOR_SETTINGS_OVERRIDES` now carries
`term_search="none"`, so the published floor is the **minimum of the basis**:
unregularized least squares with every periodicity present, on every usable
node. Every term set the greedy search could have selected is a subset of that
basis, so its residual cannot be below it — the number is a bound by
construction, not a draw. Floors went **down** on all five, so every "gap to
its floor" in this report went **up**; that is the correct direction and is not
softened anywhere.

| molecule | was published | the floor at the 2026-12-06 definition | 2026-12-08 (A-P1) | dropped by, to 2026-12-08 | 2026-12-09 (`E_MM`) | **2026-12-10 (`E_ref`): the floor now** |
|---|---|---|---|---|---|---|
| butane | 0.0092 | 0.0042 | 0.0039 | -0.0053 | 0.0039 | **0.0039** |
| 1-butanol | 0.2158 | 0.2085 | 0.2024 | -0.0134 | 0.1877 | **0.1872** |
| ccssco | 1.5006 | 1.4986 | 1.4986 | -0.0021 | 1.0258 | **1.0055** |
| **acetanilide** | 0.7806 | 0.6591 | 0.6591 | **-0.1215** | 0.6564 | **0.2917** |
| **glycol** | 0.6545 | 0.5991 | 0.5991 | **-0.0553** | 0.5991 | **0.5991** |

The third column is the 2026-12-06 redefinition (basis minimum instead of the
greedy draw); the fourth adds **2026-12-08**, when the type-level `E_MM`
sidecar became a single point at `geom_mm` instead of a re-minimisation to an
unshipped geometry (audit A-P1, `reports/changes/ap1_sidecar.md`). The two are
different changes — one to how a floor is computed, one to the surface it is
computed on — and only the three development grids have the second, because
the `unseen` grids ship identity sidecars. ccssco's second step is +4.9e-6,
i.e. very slightly *looser*, and is the one grid the A-P1 fix did not help.
The last two columns are the third and fourth floor changes: on 2026-12-09
`E_MM` became the lowest restrained MM minimum at every node
(`reports/changes/branch_consistent_emm.md`), and on 2026-12-10 `E_ref`
became the lowest constrained ANI-2x minimum at every node
(`branch_consistent_eref.md`). Both move the surface, not the definition.
The acetanilide floor fell by more than half on the last step because 42 of
its 144 reference nodes had been off the lowest branch, by up to 5.49
kcal/mol. Sources: `reports/data/branch_consistent_floors.json`,
`branch_consistent_eref_floors.json`.

Note the shape of what was wrong: 0.002-0.007 on the three development
molecules but **0.055 and 0.122 on the two the project had never seen** — the
quantity was least trustworthy exactly where it was used to support a new
claim.

**The lottery is gone, measured rather than argued.** Over 10 permutations of
each grid's stored row order, in each of the three published design modes (150
permuted fits), the basis minimum moves by **3.6e-15 to 1.5e-12** kcal/mol —
solver noise — where the greedy value it replaced moves by up to **0.4039**.
And **no row order, in any of the 150, put the greedy value below the bound**,
where the old definition was beaten by some row order on all five grids.
`benchmarks/validation/floor_definition.py` ->
`reports/data/floor_definition.json`; `tests/test_floor_is_the_basis_minimum.py`
measures the invariance live on butane and acetanilide as well as pinning the
sweep.

**Conditioning, which got worse and is disclosed rather than waved away.**
Forcing the full basis raises `cond` on all five (acetanilide 4.6e2 ->
**1.9e4**, butane 9.2e5 -> **4.3e6**), so four of five are now above
`cond_warn = 1e3`. The coefficient *vector* of a floor fit is therefore
meaningless and must never be exported — §0 is what happens when it is. The
*residual* is a different object: it is the distance from `y` to the column
space, so it does not depend on which member of a near-degenerate solution set
the solver returns, and that is measured too — bit-identical (spread exactly
0.0) across every `rcond` from 1e-14 to 1e-6 that keeps the solve at full rank,
on all five molecules and all three design modes. The one place the sweep moves
a floor is butane at `rcond = 1e-6`, which is *above* its `1/cond = 2.3e-7`:
the solver drops two directions, reports rank 29 of 31, and the floor rises to
0.0068. That is truncated-SVD regularization — a different and higher bound —
not instability. **No molecule's floor is withheld on stability grounds.** The
one caveat that is real: butane's bound uses **31 columns on 36 nodes**, close
enough to interpolation that the bound is weak, which is flagged by the
measurement script and disclosed in the §4 table.

---

**The defect, as measured before the fix.** Everything from here to the end of
this section describes the superseded quantity. It is still measured, by
`benchmarks/validation/floor_lottery.py`, which now passes
`term_search="greedy"` explicitly so that the correction can be audited
instead of taken on trust.

**1. It was not a minimum.** The published floors were the *greedy-search* fit,
not the best the basis can do — the first two columns of the table above.

**2. It is a lottery, and on all five grids some row order beats the published
value.** `_fold_indices` partitions by row *position*, so the fold split and the
selected model move with the stored row order. 50 random orders per molecule:

| molecule | published | median | spread | sd | percentile |
|---|---|---|---|---|---|
| acetanilide | 0.7806 | 0.8368 | **0.4379** | 0.0963 | **12%** |
| butane | 0.0092 | 0.0186 | 0.0163 | 0.0047 | 14% |
| 1-butanol | 0.2158 | 0.2251 | 0.0443 | 0.0072 | 14% |
| ccssco | 1.5006 | 1.4989 | 0.0103 | 0.0028 | 78% |
| glycol | 0.6545 | 0.6533 | 0.0152 | 0.0054 | 76% |

**A number that reordering the same points gets below is not a floor** - true
without exception on all five. The published value is a 12th-14th percentile
draw (lower is better, so *favourable*) on butane, butanol and acetanilide and
76th-78th on ccssco and glycol; the stored order was never chosen, so this is
not cherry-picking, but it does mean the published floors **flatter the method
on three of five** and the direction is not systematic.

**The disclosure was right and its reading was wrong.** acetanilide's lottery
median, **0.8368**, is *exactly* the draw-order value this project already
published beside the C-order 0.7806 (item 7 finding 15). Both numbers were in
hand; what was missing was reading them as **two draws from a distribution**
rather than two orderings. The magnitude was then wrong twice over:
acetanilide's spread is ~10x butanol's, and the disclosed 0.0152 understates
even butanol (0.0443 over 50 draws). Same mistake as the glycol noise floor - a
number carried across molecules by analogy.

**Usable consequence:** acetanilide's row-order sd is 0.0963 and its spread
0.4379, so **any acetanilide difference below ~0.1 kcal/mol is inside its own
instrument's noise** - including the +0.1215 gap to the real basis minimum
above.

> **The lottery is gone from the shipped code (2026-12-10).** The CV folds are
> keyed on each point's driven angles (`fitting._fold_order`), so a permutation
> of the rows gives the same terms, λ and coefficients to the bit, and
> `reports/data/floor_lottery.json` records a spread of 0 on every grid
> (`reports/changes/row_order_invariance.md`). It is still measured, on
> purpose and labelled, under the old positional folds, on the current grids
> (`floor_lottery_positional_folds.json`): acetanilide published 0.3174,
> spread over 50 orders **0.4577** (sd 0.1004), 16th percentile; butane
> 0.0154 / 0.0066 / 48th; 1-butanol 0.2081 / 0.0353 / 42nd; ccssco 1.0076 /
> 0.0005 / 28th; glycol 0.6545 / 0.0152 / 76th. **What the keyed folds did not
> remove is the seed**: over `random_state` 0-4 acetanilide's greedy value
> spreads 0.1161 and its shipped fit 0.2124 kcal/mol
> (`floor_definition.json` `greedy_by_seed`; `branch_consistent_eref.md` §5,
> §8). The usable consequence above therefore still holds, with "row order"
> replaced by "seed".

**3. It is unregularised, while the shipped fitter is ridged** (finding 21), so
**no published "gap to floor" describes the shipped configuration**: part of
every such gap is a penalty the floor never paid. **This one still stands and
is deliberate**, and it is now labelled instead of implied: the floor is a
bound on the *energy fit*, the shipped configuration is a force field you can
integrate, and the two are different objects. `docs/limitations.md` carries
both columns, and the acetanilide 30 deg shipped fit sits **1.19x** its floor
(0.7875 against 0.6591) where the old table reported 1.01x against a number
that was not a floor. *(1.30x, 0.8524 against 0.6564, on 2026-12-09; **1.49x,
0.4354 against 0.2917, on the current grid**, with the shipped value spanning
0.3413-0.5537 over `random_state` 0-4; `docs/limitations.md`.)*

> **Like-for-like gaps (audit item 13, 2026-12-10).** "Shipped minus floor"
> mixes two costs, the search's and the penalty's. A gap for the shipped
> configuration should be measured against the same configuration on the
> full basis (`term_search="none"`, `ridge_auto=True`); a gap for a ridge-off
> fit, against the basis minimum. Both are defined and tabulated in
> `reports/changes/row_order_invariance.md` §5, **measured on the 2026-12-09
> grids and not re-derived on the current ones**. The held-out stopping gaps
> of §7 item 3 were re-measured like for like on the current grids on
> 2026-12-10 (`reports/changes/final_remeasurement.md` §4).

`gtfit.py`'s own definition has been **replaced**, not just relabelled. It read
"the best energy fit the basis can achieve on every node", which it was not;
it was then corrected to describe what it was, *the unregularized greedy-search
fit at this grid's stored row order*; and it is now the thing the original
sentence claimed — the basis minimum, which really is the best the basis can
achieve on every node. Both quantities are still measured, side by side, in
`benchmarks/validation/floor_definition.py` (the bound, and its invariance) and
`benchmarks/validation/floor_lottery.py` (the superseded draw).

**Finding 1 does not reach the item 7/9c grids.** The three development grids'
type-level `E_MM` sidecars record `started_from: geom_mm` - a re-minimisation
whose geometry is not stored - while the design matrix uses `geom_mm`. The
acetanilide and glycol sidecars are **identity copies**, because the shipped
`mm.py` already zeroes at type level, so their `e_mm` and `geom_mm` come from
one minimisation and those floors are geometry-consistent by construction.
That is why the auditor measured finding 1 on three molecules and not five.

### Two further blocking findings, now closed

**Finding 10 - a 27.2x eV/Hartree swap survived all 928 tests.** `energy_scale`
in `reference.py` was *correct*; **nothing pinned it**, which is the same
test-coverage hole flagged in v1's AIMNet2 path (§7 item 12) now found in this
project's own code. Closed with 6 tests: the constants against the CODATA chain
(so a *coordinated* edit still fails), dispatch by number for every spelling,
and - the ones that catch a swap at the **call sites** - end-to-end energies
through `ReferenceOptimizer.energy`/`.run` with an injected constant-energy
calculator, needing no ML potential. Verified by re-applying the auditor's
mutation: 928 tests passed before, **5 of 6 fail now**. `reference.py` itself
unchanged.

**Finding 11 - `shared` exports torsions `mm.py` never zeroed, destroying a
benzene ring.** A frcmod `DIHE` record *replaces* the `gaff2.dat` value, so
every bond the export touches loses its GAFF torsions - but `mm.py` zeroes only
the **driven** bonds. Fitting `shared` over the whole inventory puts quartets in
the first set and not the second. Reproduced independently on acetanilide: 13
inventory quartets, 6 `zero_targets`, **7 exported-but-never-zeroed** including
`ca-ca-ca-ca`, and the documented `fit` command writes explicit `0.0000` records
for four ring torsion types - **a flat benzene ring**.

**Guarded, not fixed.** `update_frcmod` now records `undriven_bonds` /
`undriven_quartets`, warns by default with the consequence spelled out, and
refuses under `on_unzeroed="raise"` (no `"ignore"`). Validated both ways:
**silent** on the benchmark harness's consistent export - which is why the MD
legs of §-1 were immune - and **fires** on the CLI configuration with exactly 7
quartets and bonds `c-c3`, `ca-ca`.

**The real fix is a decision, not a patch**: make the CLI fit the *consistent
type-level* instance list. That repairs export faithfulness
(**0.1801 -> ~1e-3**) and the ring destruction at source, but it **re-measures
published `shared` numbers** for butanol (2 mismatched quartets), ccssco (4) and
acetanilide (7). Deliberately not taken unilaterally; it is the single
highest-value item left.

**This is the sixth instance in this report of a number being flattered by a
weak instrument, and the largest.** The audit's one-line summary is fair and I
adopt it: *the science is largely sound and the write-up is not yet
publishable.* **21 findings block publication; all 21 are now measured or fixed.**

## §3 AND §2 ARE NOW RE-MEASURED, AND THE CENTRAL CLAIM DOES NOT SURVIVE AS WRITTEN

Findings 5-9, measured with **this project's own harness** and its own
committed relaxed scans. **The published cells were triply superseded, and the
data file says so**: `geometry_strategy = rdkit-sequential` (the single-template
grid), `grid_n_starts = 1` (finding 7's cost model), `e_mm_zeroing =
atom_indices` (item 5's misspecification) - plus `ridge_auto` landing a day
after the data was committed. Four configuration changes, three visible in the
file itself.

**Three statements in this document cannot survive as written:**

| published | re-measured |
|---|---|
| "`shared` mode dominates by **+0.676 to +4.499**" | audit rerun: the `shared` cells span **-0.81 to +0.84**. Current grids (2026-12-10), equal points: +0.28 to +0.52 (butanol), −0.55 to +1.85 (ccssco). Equal reference optimisations against single-start / v1-chain scans: −0.77 / −0.76 (butanol), −2.39 / +0.002 (ccssco) |
| "in `shared` mode the separate approach **breaks outright**" | butanol's best separate protocol reaches **0.7103** against a GAFF2 bar of **0.7615** - it beats the bar *(the bar is 0.7126 since 2026-12-10, so the margin is 0.0023, not 0.051; 0.7103 was measured on an earlier grid and has not been re-derived)*. On the current grids every butanol `shared` separate protocol except relaxed in-basin beats the bar in at least one realisation, and on ccssco the single-start relaxed scan does (§3) |
| "**258 points** to match the full-grid fit" | a median over **9 of 20 runs that attained the target**; the companion cell publishes **283 from 2 of 20** *(measured on the single-start grids of 2026-11-23, before the multi-start rebuild and the branch fixes; not re-measured — `reports/data/SUPERSEDED.md`)* |

*This section is the audit-era rerun (`item4r_fair_*.json`,
`separate_side_spread.json`), on the multi-start grids of 2026-11-24 with
positional folds. §3 now carries the re-measurement on the current grids,
2026-12-10; the notes below say where it moved.*

**Six of twenty cells reverse sign.** Published win rates were 100% in **17 of
20**; only **8** still are, and four land at **44-64%**. The mechanism is
arithmetic: at `grid_n_starts = 4` a joint point costs four reference calls, so
against a single-start separate scan spending 48 the joint side gets **12
points instead of 48** - and twelve cannot fit these models. The published
`grid_n_starts = 1` gave it 48, and it won. **The primary-axis verdict was a
property of a cost model that does not describe the grids it ran on.**
*(On the current grids, 2026-12-10, the same arithmetic holds. At equal
reference optimisations the joint side gets 12 points (1-butanol) or 13
(ccssco) against the single-start and v1-chain scans, and it loses 6 of 8
cells and ties 2, all within 2 pooled sd; §3.)*

**The ridge rescues the *separate* side**, which nobody had checked: ccssco's
v1-chain protocol goes **10.7810 -> 3.8786**, so "v1's chain is catastrophic"
becomes ordinary. *(On the current grids, under the production reference
policy, the v1-chain separate fit is 4.01 (`nominal`) / 4.05 (`shared`) on
ccssco. Joint beats it by +1.85 at equal points and ties it at equal
reference optimisations; §3.)*

**Finding 5 needed no new measurement at all.** `n_within_0.1_failed` was
*already computed and stored* in this project's own `convergence_summary.json`,
sitting beside the median that was published without it. Printing the two
together would have prevented the finding entirely. *(The convergence study
was measured on the single-start grids of 2026-11-23, before the multi-start
rebuild and the branch fixes; not re-measured — `reports/data/SUPERSEDED.md`.)*

**Finding 9 is finding 2 from the other side.** ccssco's non-driven rotamer must
anti-mirror for an achiral molecule; it fails at **250 of 5,824 pairs on
`geom_mm`** against **92 on `geom_ref`** - 2.7x, which *is* `E_MM` choosing its
own branch. Finding 2 measured the consequence (0.5436 vs 0.1249). One
mechanism, two symptoms, two auditors - and it touches **every ccssco RMSE**,
not only §3.

**Honest non-reproduction, stated rather than smoothed:** the auditor measured
two ccssco cells reversing to -0.2223 and -0.3016; our rerun gives **+0.1439
and +0.0649** - the published *side*, but at 64% and 60% win rates, not 100%.
The difference traces to which relaxed scans are used. Both measurements
support the auditor's verdict, **"unresolved"**; neither supports the published
100%. *(On the current grids, 2026-12-10, with the production policy on
both sides: ccssco joint minus relaxed 4-start lowest-`E_ref` is +0.63
(`nominal`) / +0.91 (`shared`) at 98% / 94% paired, both within 2 pooled sd;
§3.)*

### The verdict, measured per molecule - and it is NOT uniform

An earlier draft of this section said flatly that the claim "is not supported
by any measurement this project currently owns". **That was too strong**, and
audit E F4 is why: every win rate compared **20 joint draws against ONE
separate realization**, so the joint side carried an error bar and **the
separate side never did**. Rebuilding the separate protocol from each committed
ETKDG start gives it one, with no new chemistry:

| molecule | mode | gap | separate sd | **gap / sd** |
|---|---|---|---|---|
| 1-butanol | nominal | +0.1287 | 0.1193 | **1.08** |
| **1-butanol** | **shared** | **+0.6346** | 0.1187 | **5.35** |
| ccssco | nominal | +0.1439 | 0.8662 | **0.17** |
| ccssco | shared | +0.0649 | 1.2875 | **0.05** |

The separate side's uncertainty is **2.5x to 27x** the figure that had been
quoted (draw SD 0.047, jitter 0.028, bootstrap SE 0.0088). Against it:

* **1-butanol's joint advantage is real** - 5.35 sd in `shared` mode, the
  shipped default. That part of the claim stands.
* **ccssco's is not resolved** - 0.05 and 0.17 sd.

**Re-measured 2026-12-10 on the current grids** (both sides at five CV
seeds, every protocol reported; `reports/changes/final_remeasurement.md` §2).
The verdict is still per molecule, but not the one above.

- **1-butanol:** joint wins every equal-points cell, +0.16 to +0.52 at
  98-100% paired. Against relaxed 4-start lowest-`E_ref` in `shared` it is
  +0.36 at **1.64** pooled sd, not 5.35, because that protocol's own spread
  over `random_state` is 0.22.
- **ccssco:** no longer "unresolved" against the 4-start relaxed scans,
  +0.63 / +0.91 at 98% / 94% paired, though within 2 pooled sd. It **loses**
  to the single-start relaxed scan, −0.52 / −0.55 at 26%.
- **Both molecules lose** at equal reference optimisations against
  single-start scans.

**A blanket "joint wins" and a blanket "unresolved" are both wrong**, and
stating either is the same error in opposite directions. The honest claim is
per molecule, and it survives on the d=2 case.

**One further problem, found by this measurement and not in the audit:** the
harness's `singlestart` variant selects `rule="first"` - start 0 - and on
ccssco **start 0 is the worst of four** by more than 1.7 kcal/mol (3.906
against 2.153 / 2.161 / 2.210, rank 4 of 4; rank 3 of 4 on butanol). So every
published ccssco `singlestart` comparison runs against the worst of four
equally legitimate starts, **which flatters the joint side**. `rule="first"` is
an arbitrary choice presented as a protocol; median or best-of-four would both
be defensible and either would move the cell.

On the current grids, single start is reported pooled over all four starts
and five CV seeds. Start 0 is still the outlier on ccssco (4.13 `nominal` /
4.75 `shared` at `random_state` 0, against about 1.6 for the other three),
and it now pulls the pooled mean (2.24 / 2.34) away from the median
(1.64 / 1.65).

---

**Previously listed as untouched; all five are now measured** (the detail above
supersedes the summaries below):

* **5** - "258 points to match the full-grid fit" is a **survivor median**:
  **11 of 20 runs never reached it.**
* **6** - every `shared` number in §3 predates the shipped (ridged) fitter, and
  the ridge rescues the **separate** side.
* **7** - the primary cost axis was computed at `n_starts = 1`; on the rebuilt
  grids it **reverses all four cells**.
* **8** - two headline joint-vs-separate cells **reverse sign** on the rebuilt
  grids at equal points.
* **9** - the rebuilt ccssco fit target is set by an arbitrary `E_ref`
  tie-break at **~40% of sampled nodes**.

*(Items 6-8 were re-measured on the current grids on 2026-12-10 (§3),
with the shipped ridged fitter on both sides. At equal reference
optimisations joint loses 6 of 8 cells against the one-call-per-point scans
and ties 2. Item 5 is still from the single-start grids of 2026-11-23, not
re-measured — `reports/data/SUPERSEDED.md` G4.)*

**Partial:** **12** (`ridge_auto` can fail outright or cost 2.3-2.9x) is
documented but the behaviour is unchanged; **1** does not reach the item 7/9c
grids but the three *development* grids' floors are still scored against a
geometry they do not ship. *(Both since moved. Finding 1's geometry half
closed on 2026-12-08 (A-P1, above). Finding 12's behaviour changed on
2026-12-10: a ridge that exhausts its ladder now raises a `RuntimeWarning`,
says "RIDGE FAILED … Do not run dynamics with this export", and sets
`FitResult.ridge_failed` and `run.json`'s `fit.ridge_failed`; what ships is
unchanged, `reports/changes/row_order_invariance.md` §4.)*

**§2's crossing row and §3's joint-vs-separate comparison were re-measured on
the current grids on 2026-12-10** (`reports/changes/final_remeasurement.md`
§2-§3). They carry the project's central scientific claim, and the
joint-vs-separate half of it came back narrower: joint loses at equal
reference optimisations against the scans that spend one optimisation per
point.

Still on superseded grids: §2's "match the full-grid fit" row and §1's
coupling/coverage decomposition. `reports/data/SUPERSEDED.md` lists every
record still in that state.

*(This paragraph said, until 2026-12-10, that §2 and §3 "have not been
re-measured against the rebuilt grids" and were "the largest remaining
gap".)*

---

## 0. CRITICAL: the reference `shared` force field reproduces energies and cannot run dynamics

Found by the MD check (item 9) and it reframes everything below. The
configuration this project treats as its reference — the fully consistent
`shared` fit — reaches a full-grid RMSE of **0.2158 kcal/mol** against ANI-2x
where default GAFF2 reaches 0.7615, and that accuracy **survives export**
(0.2381 on the rebuilt prmtop). *(0.2158 is the fit at production's greedy
term search, which is the fit whose frcmod was exported and run; the floor
proper — the basis minimum, §4 — is 0.2024 and is a worse offender still, at
`cond` 6.0e4 against the greedy fit's 5.3e4. Nothing here changes: the point
of §0 is that a floor fit's coefficients must never be exported, and forcing
the full basis makes that more true, not less.)* *(On the current grids,
2026-12-10: the same greedy fit reaches **0.2092** at `random_state` 0 against
default GAFF2's **0.7126**; the floor is **0.1872** at `cond` 7.2e4 against
this fit's 3.9e4 (`floor_definition.json`, `cancellation_table.json`). At the
shipped 7/6 decimals every export reproduces its fit to at most 1.67e-06
kcal/mol (`export_faithfulness.json`). The 0.2381 above has no producer in
`reports/data/`; see "Provenance" at the top.)* **And the exported force field destroys
1-butanol within the first 20 fs of Langevin dynamics — at 300 K and also at
1 K**, so it is neither a thermostat nor a timestep problem.

The mechanism, measured in four steps:

1. **The `shared` design matrix is near-collinear for a geometric reason.** On a
   central bond every torsion is the *same* dihedral shifted by the substituent
   angle — a multiple of ~120 deg in the tetrahedral limit — and two hydrogens
   at `phi +- 120` sum to `-cos(phi)`, exactly anti-proportional to a
   one-instance `+cos(phi)` column. On butanol's C3-C4 bond the nine torsions
   hold those offsets to **1.17-3.85 deg sd**.
2. **Least squares spends that freedom.** Condition number **5.29e4** (butanol)
   and **9.17e5** (butane), against **1.03** for `nominal`. **Both are formally
   full rank, so no rank-deficiency warning fires and `FitResult.warnings` is
   empty.**
3. **The exported parameters are kilocalorie-scale and nearly cancel.**
   `sum|PK| = 7,123.86` kcal/mol over 26 terms, `max|PK| = **1,632.96**`, for a
   total correction whose range over the grid is **6.83** — a **cancellation
   ratio of 1,043x**. `nominal`: 4.26 / 1.54 / **0.6x**.
4. **Energies were fitted; gradients never were.** The gradient residual is of
   order `1,633 kcal/mol/rad x (a few degrees)` — a 201 kcal/mol/A torsion
   force. A 1,043x amplification applied to a coordinate the fit never
   constrained.

**Why nothing caught it — now fixed.** `FitSettings.cond_warn` *was* `1.0e8`
while the failure mode sits at `5.29e4`: three orders of magnitude too loose to
fire on the case it existed for. And the physically meaningful diagnostic is
not the condition number at all but the **cancellation ratio**
`sum|PK| / range(correction)` — 1,043x here against 0.5-0.7 for a healthy fit —
which was neither checked nor exported.

> **Corrected (audit item 4; answered 2026-12-09, re-measured 2026-12-10).**
> "The physically meaningful diagnostic" overstated it. The audit showed that
> rewriting each exported line as two that sum to it moved the ratio 4.83 ->
> 4,835 with the potential unchanged. The ratio is now computed on a
> canonical series (one phasor per torsion type and `|n|`), so a rewrite of
> the same potential cannot move it. What it predicts, measured on the 17
> exports with an MD record: **blow-up, yes** — the 3 that blew up sit at 570,
> 810 and 991 and the 14 that integrated at 19.8 or below, a 28.8x gap that
> `cancellation_severe = 100` splits with no error (three positives make that
> a separation, not a rate). **Thermal fidelity, no**: at 5 ps no recorded
> export is unfaithful, so there is nothing to predict. **Force magnitude,
> no**, and no direct force diagnostic tested separates the blow-ups better.
> Read it as: above `cancellation_severe`, do not run dynamics; below it, it
> certifies nothing. `reports/changes/cancellation_invariance.md`,
> `reports/data/cancellation_invariance.json`, DESIGN 3.8a.

Both are now in place (DESIGN 3.8a): `cond_warn = 1.0e3`,
`cancellation_warn = 10.0`, `cancellation_severe = 100.0`, and `FitResult`
carries `sum_abs_pk`, `max_abs_pk`, `correction_range` and
`cancellation_ratio`. Verified to fire on exactly the right cases — all three
`nominal` fits clean, ccssco `shared` warned at 18.2x, butane and 1-butanol
`shared` escalated to an explicit **"assume this force field is NOT
INTEGRABLE"**. The thresholds are calibrated on three molecules; 11 tests pin
them, including a regression guard against `cond_warn` drifting back up.

**RESOLVED (2026-11-25): `shared` mode now ships with an automatically
selected ridge penalty.** Among solutions that fit the energies equally well,
take the minimum-norm one — the degenerate directions carry no signal, so this
costs almost no accuracy and is the only member of the family that could
transfer. The penalty escalates up a decade ladder until the cancellation ratio
is under threshold, because the smallest sufficient value spans three decades
across molecules. Result, against the only integrable alternative:

| molecule | GAFF2 | `nominal` | **`shared` + auto ridge** | lambda | ratio |
|---|---|---|---|---|---|
| butane | 0.0693 | 0.0171 | **0.0170** | 1e-7 | 9.39 |
| 1-butanol | 0.7615 | 0.2997 | **0.2677** | 1e-4 | 4.94 |
| ccssco | 2.6769 | 1.7546 | **1.6886** | 1e-3 | 3.23 |

> **Provenance (audit item 11), 2026-12-10.** The table above is the
> 2026-11-25 record. Its butane row (0.0170, lambda 1e-7, ratio 9.39) has no
> committed JSON or frcmod behind it and cannot be reproduced; the other two
> rows were measured on grids since superseded. The table every cell of which
> traces to a committed file is `reports/data/auto_ridge_table.json`
> (`benchmarks/md_populations/auto_ridge_table.py`), re-archived on the
> current grids (branch-consistent E_ref and E_MM, multi-start E_GAFF2, keyed
> CV folds, `random_state = 0`):
>
> | molecule | GAFF2 | `nominal` | `shared` + auto ridge | lambda | ratio | max\|PK\| | raw `shared` |
> |---|---|---|---|---|---|---|---|
> | butane | 0.0697 | 0.0173 | **0.0168** | 0 | 0.49 | 1.30 | 0.0168 at ratio 0.49 |
> | 1-butanol | 0.7126 | 0.2792 | **0.2265** | 1e-5 | 8.50 | 9.68 | 0.2092 at ratio 570 |
> | ccssco | 2.2917 | 1.2138 | **1.0439** | 1e-4 | 8.52 | 25.00 | 1.0076 at ratio 13.6 |
>
> On butane the ladder stops at lambda = 0: the raw fit is already clean, so
> "auto ridge" there is the raw fit. Across `random_state` 0-4 the shipped
> `shared` + ridge RMSE spans 0.0153-0.0168 / 0.2255-0.2326 / 1.0439-1.0443
> (State at 0.1.0, above).

> **CORRECTED (audit M 5.4): the `nominal` column above was the wrong
> quantity for two of three molecules.** Those figures were item 5's
> *index-zeroing full-grid floors*, not the `nominal` export's score, so the
> column mixed configurations with its neighbours. Measured correctly: butane
> **0.0267** (not 0.0171) and 1-butanol **0.3567** (not 0.2997); ccssco's
> 1.7546 was right. **This makes the claim stronger, not weaker** - "dominates
> `nominal` on two of three molecules and ties on the third" becomes
> **dominates on all three**, by 0.0097 / 0.0890 / 0.0660. A fourth case of
> this project being harder on itself than its evidence required.


It **dominates `nominal` on two of three molecules and ties on the third**
(*as of 2026-12-10: dominates on all three on the current grids, by 0.0005 /
0.0527 / 0.1699 kcal/mol; the butane margin is inside butane's own seed
range, so read butane as a tie*) while keeping the instance semantics that make the parameters correct for every
torsion the frcmod touches, so the tension is resolved rather than traded. Full
rationale, including the hypothesis that was wrong, in DESIGN 3.8b.

**CONFIRMED IN MD.** Re-run through the same harness that condemned the
unregularised fit: the raw `shared` export reaches **3.9e12 K at a 1 K target**
and strains a bond by 19% under plain minimisation, while the ridge-regularised
export is stable at 1 / 100 / 300 K and holds a sustained 10 ps Langevin run at
300 K (501 frames) at **mean 306.4 K, max 487.3 K** — against GAFF2's 313.1 /
521.5 K. So it is marginally *better behaved* than GAFF2 while reproducing the
ANI-2x surface 2.8x more accurately. One residual: at a 1 K target it runs at
mean 5.9 K against GAFF2's 1.07 K, so its gradients are slightly rougher.
> **RETRACTED — see §-1.** Every thermal-fidelity verdict in this subsection is an artefact of a 0.5 ps equilibration, and the protocol was *biased* against the fitted exports (GAFF2 out by ~13 K, fitted legs by 25-44 K). At 5 ps every leg is within -2.1 to +7.5 K of GAFF2 with all |t| < 1. The text is kept for the record; **do not read it as a finding.**

> *2026-12-10:* the MD verdicts below are retracted with the rest of this
> subsection (see §-1); the current per-leg 5 ps numbers are in
> `reports/changes/branch_consistent_eref.md` §9a and the
> `reports/data/item9b_md_*.json` records.

**Extended to four molecules.** 1-butanol (d=2), CH3CH2SSCH2OH (d=3) and
ethylene glycol (unseen, d=3) are all confirmed: the raw export blows up or
runs hot, the regularised one is stable *and* thermostat-faithful. **ccssco
validates the two-tier threshold**: its raw fit is in the `warn` band (ratio
18.2) and behaves exactly as that implies - it integrates but runs 42% too hot
(424.9 K at a 300 K target, max 1712 K).

**acetanilide (unseen, d=2) FAILS, and the ridge does not fix it.** Both its
raw and regularised exports run ~16% too hot (352 / 354 K vs GAFF2's 305 K).
The cause is its **30 deg grid step aliasing `n = 6`**, which lets the fit put
**10-16 kcal/mol into `n = 6` terms the grid cannot constrain**; the penalty
barely engages because amplitudes-in-general are not the pathology. A probe
that snapped the aliased phases onto the identifiable axis made it **worse**
(567 K), refuting the phase explanation: the amplitude is the problem.

> **PARTLY RETRACTED — see §-1.** The *in-model* half below (alias content, `n = 6` amplitudes) stands and was confirmed by the auditor. The *MD* half - "24 deg flips the export to faithful", the -12.2 K / t = -3.37 improvement and the 8/48 -> 1/48 band counts - is an equilibration artefact: the arithmetic is exact but it compares start-geometry strain, gone by 5 ps.

**Regenerated at 24 deg (alias-free), and the diagnosis is confirmed in the
exported model**: the unconstrainable `PK*|sin PHASE|` content goes
**2.4543 -> 0.0000** kcal/mol and the `n = 6` amplitudes collapse from
**16.53 -> 1.04**. Over 48 paired replicas the ridged export improves by
**-12.2 K (t = -3.37)** and its out-of-band rate falls **8/48 -> 1/48**, which
is GAFF2's own rate.

**Replication also corrects the failure verdict stated above.** The 354.1 K
single trajectory is 1.6 sd into the upper tail of its own leg, whose mean
ratio is 1.074 — *inside* the 15% band. So the 30 deg ridged export is
**measurably worse than 24 deg, not outright unfaithful**, and
**single-trajectory verdicts on a 10 ps 19-atom mean are not reliable** — the
band is about as wide as the thermostat's own spread. Corrected rather than
left standing.

> **RETRACTED — see §-1.** Every thermal-fidelity verdict in this subsection, including the 0/48 band counts is an artefact of a 0.5 ps equilibration, and the protocol was *biased* against the fitted exports (GAFF2 out by ~13 K, fitted legs by 25-44 K). At 5 ps every leg is within -2.1 to +7.5 K of GAFF2 with all |t| < 1. The text is kept for the record; **do not read it as a finding.**

> *2026-12-10: the 24 deg story below changed direction for the fourth time
> when the reference side was made branch-consistent. Read it with the
> "Current state of the acetanilide grids" note at the end of this
> subsection, which supersedes its numbers.*

**RESOLVED by adding starts.** `n_starts = 8` at 24 deg (545 s) closes the
confound: mirror violation **1.0049 -> 0.4006** (below the 30 deg grid's
0.4805, defective nodes 5 -> 2), `shared` floor **0.7979 -> 0.5355** and
basis-limited again, cancellation **9.42 -> 4.06** (clearing the threshold for
the first time), and over 48 replicas the ridged leg reaches **292.2 +- 13.1 K,
0/48 outside the band** - better than GAFF2's 1/48 - with the **unregularised**
export faithful too. **So neither half of the fix works alone: it takes an
alias-free step *and* enough starts.** The remaining 2 nodes are exactly
repairable by reflection for free (DESIGN 3.8e), measured but **not applied**.

**The alias was isolated to one molecule.** Auditing all 16 committed frcmods
against their own grid steps: butane (10 deg), 1-butanol (15 deg) and ccssco
(20 deg) are **exactly 0.0000**, glycol aliases `n=6` with negligible amplitude
(0.0012), and **acetanilide at 30 deg is the only real case** (2.4543, torque
14.73). So an aliasing step is not sufficient on its own - it has to meet large
amplitudes - and acetanilide was the only molecule where it did, which is
exactly why it was the only MD failure.

**The repair is priced, and it substitutes for doubling the starts**: repairing
the 4-start grid lands within **0.05 kcal/mol** of the 8-start grid on both the
floor and the GAFF2 baseline (0.5195 against 0.5355, and 2.6166 against
2.6294), for arithmetic instead of 545 s. Correcting the 30 deg reference still
makes its `shared` floor **worse** — but **by nine times less than published**,
and this is the clearest casualty of the floor correction:

| the 30 deg `shared` floor under reflection repair | was | is now |
|---|---|---|
| floor | 0.7806 | **0.6591** |
| floor after repairing the 2 discordant nodes | 0.8688 | **0.6690** |
| the repair costs | **+0.0882** | **+0.0099** |

The sign survives, so "the published floor was flattered by its own reference
error" is still true and is still the fifth such instance in this project — but
the two lucky nodes were flattering the **greedy subset** far more than they
flatter the full basis, and at +0.0099 the effect is no longer material against
anything. GAFF2 and `nominal` both improve under the same correction, so the
surface did become more self-consistent; it is the `shared` basis that loses
its lucky nodes. Re-measured by
`benchmarks/validation/floor_dependents.py`.

Three things 24 deg at the shipped 4 starts does **not** fix: the grid got *worse* (mirror violation
0.4805 -> 1.0049, so aliasing and branch error stay confounded); the `shared`
near-degeneracy is untouched, with amplitudes merely *moving* to `n = 1`
(`PK = 143.4` raw), so **the ridge is still load-bearing**; and the 24 deg
floor is reference-limited (-36% on dropping 5 of 225 nodes, 0.7979 ->
0.5113, against -0.8% at 30 deg). Full detail in
DESIGN 3.8c.

> **Current state of the acetanilide grids (2026-12-10, branch-consistent
> E_ref; `reports/changes/branch_consistent_eref.md` §2 and §9b,
> `reports/data/floor_dependents.json`, `mirror_by_surface.json`).**
>
> - **The grid defects are gone.** All three acetanilide grids pass the
>   mirror guard (E_ref mirror RMS 0.0006 kcal/mol on both 24 deg grids), with
>   no discordant pair and no mirror-defective node, so the reflection repair
>   and the drop-defective probe both move every floor by exactly 0. The
>   reference had been off its branch at 42 (30 deg), 71 (24 deg / 4 starts)
>   and 69 (24 deg / 8 starts) nodes. The +0.0099 repair cost and the -36%
>   drop-defective figure above describe those grids, not the current ones.
> - **4 and 8 starts are now the same surface** (0.0003 kcal/mol RMS apart),
>   so "it takes an alias-free step *and* enough starts" holds only for the
>   raw leg. Floors: 0.2917 (30 deg), 0.3902 (24 deg / 4), 0.3907
>   (24 deg / 8). GAFF2: 1.5534 / 1.6612 / 1.6611. Shipped `shared` + ridge
>   at seed 0: 0.4354 / 0.6404 / 0.6605, with `random_state` 0-4 ranges
>   0.3413-0.5537 / 0.5610-0.6619 / 0.5175-0.6605.
> - **The cancellation ordering reversed again**: ridged ratio 9.90 (30 deg),
>   5.99 (24 deg / 4), 9.17 (24 deg / 8). The "9.42 -> 4.06" above is
>   superseded.
> - **The alias is negligible everywhere**: the 30 deg export's
>   unconstrainable `PK*|sin PHASE|` content is 0.0005 (raw) and 0.0041
>   (ridged), down from 2.4543 above; glycol's is 0.0014. That the 30 deg alias
>   was a consequence of fitting an off-branch reference is consistent with
>   the data but was **not separately measured**: the keyed CV folds changed
>   the term search at the same time.
> - Every MD verdict in this subsection was already retracted (§-1); the
>   current 0.5 ps and 5 ps tables are in `branch_consistent_eref.md` §9b-§9c.

### 1a. The physics question is nonetheless answered, and favourably

On exact Boltzmann populations over the 576-node relaxed scan — no sampling
error at all — both fitted variants beat GAFF2 by a wide margin. Jensen-Shannon
divergence from ANI-2x: **0.1718 bits (GAFF2) -> 0.0226 (reference `shared`)**
and 0.0481 (`nominal`); total variation 0.4348 -> 0.1414 and 0.1922. The error
GAFF2 makes is qualitative, not just quantitative.

*The MD leg's agent was stopped before it reported, so this section is taken
from its committed fragment (`reports/changes/item9_md_populations.md`) and has
not been through a hand-back review.*

---

## 1. What the method does, and why it works

Fitting `d` torsions **jointly on a sparse random sample of the
`d`-dimensional surface** beats fitting them separately, and reaches full-grid
quality from a small fraction of the points. **But the mechanism is not the one
this project claimed.** *(Re-measured on the current grids, 2026-12-10,
§3: at equal points the joint fit beats every separate protocol except
ccssco's single-start relaxed scan; at equal reference optimisations it loses
or ties against the scans that spend one optimisation per point.)*

The original explanation — coupling entering through `E_MM` and geometry
relaxation — **was tested and is false.** Train the joint fit on exactly the
points the separate 1-D fits use, and in `nominal` mode (v1's own basis) joint
fitting buys **nothing**: −0.006 to −0.169 kcal/mol in 5 of 6 cells, while
*coverage* is worth +0.109 to +0.766. The control fits are full rank, condition
number 7–14, so this is not an ill-posed control. And it is what the additive
form **predicts**: with no cross terms, a point on the `phi_1` line carries
almost no information about `phi_2`'s series. *(Measured on the single-start
grids, 2026-11-23; not redone on the current grids. See
`reports/data/SUPERSEDED.md` G7.)*

**The recommendation survives; the explanation is replaced.** Fit jointly — in
`shared` mode, the shipped default, it wins at equal points against every
separate protocol except ccssco's single-start relaxed scan (+0.28 to +1.85;
−0.55 there), on the current grids (`reports/changes/final_remeasurement.md`
§2). *(This used to say "it dominates by +0.676 to +4.499", from the
single-start grids.)* The two real mechanisms are:

1. **Torus coverage.** A random sample of the `d`-torus sees the surface;
   `d` one-dimensional scans see `d` lines through it. This is most of the gain,
   and it is a *sampling* result.
2. **Identifiability of the shared basis.** A molecule carries several
   parameter sets on one central bond (1-butanol: 7 sets on two bonds) and a
   1-D scan constrains only their **sum**. A joint fit over the torus separates
   them.

Not yet separated: coverage versus the joint fit's extra freedom to absorb
*reference* noise. Pre-registered prediction, recorded before the rebuilt-grid
numbers existed: if coverage is partly noise-fitting, the coverage term shrinks
on the rebuilt grids. **Still not rechecked.** The 2026-12-10
re-measurement covered the joint-vs-separate totals, not the coupling/coverage
decomposition.

---

## 2. The two headline numbers

They are different numbers and must never be quoted interchangeably.

| | d=1 (butane) | d=2 (1-butanol) | d=3 (CH3CH2SSCH2OH) |
|---|---|---|---|
| full relaxed grid, for scale | 36 | 576 | 5,832 |
| **points to beat default GAFF2**, first passage (`nominal` / Sobol; shipped `shared` design in brackets) | median **12** (IQR 10.75–13, min 7) [15] | median **13** (IQR 12–17, min 9) [15] | median **16.5** (IQR 14–22, min 8) [19] |
| … sustained (below the bar at every later `N`) | 14 [19] | 17 [19] | 28.5 [29.5] |
| **points to match the full-grid fit** | — | 60 (`shared`) | 258 (`shared`) |

*The crossing rows are re-measured on the current grids (2026-12-10).
They use the shipped fitter at five CV seeds x 20 point sequences, 100 runs
per cell, from `n_min = 4`, which is 2.5x to 7.5x below the `2*d*nmax` "hard
minimum": fitting can begin before the parameter count is covered, which the
greedy term search makes possible. No run crossed at `N = 4` and none was
still above the bar at `n_max`, so neither definition is censored. The GAFF2
bar is 0.0697 / 0.7126 / 2.2917. One molecule at each `d`.*

*The match-the-floor row is from Phase 3, on the single-start grids of
2026-11-23, and has not been redone (`reports/data/SUPERSEDED.md` G4).*

*See `reports/changes/final_remeasurement.md` §3 and
`reports/data/remeasure_crossing_{butane,butanol,ccssco}.json`. Until
2026-12-10 the first row read 12 (IQR 10–13, min 8) / 14.5 (IQR 13–18,
min 10) / 21.0 (IQR 18.5–24.5, min 11), measured on the single-start grids
with 20 runs per cell at one CV seed (`linearity_*.json`); the correction
below is about that row.*

> **Correction (audit D 3/D 4/D 5).** The caveat here used to read "with
> reduced term sets so that fits can start below `2*d*nmax`", and both halves
> were wrong. **Every cell in the row is the full shipped term set** —
> periodicities {1,2,3,4,6}, exactly `FitSettings().periodicities`. What lets
> fitting start below `2*d*nmax` is the `n_min = 4` override, not a smaller
> basis. The caveat was also backwards about direction: where a genuinely
> reduced set (`n123`) differs it is **lower**, 13.0 at d=2 against 14.5 and
> 20.5 at d=3 against 21.0. And the d=3 cell was **not** unmeasured — 21.0 had
> been sitting in `reports/data/linearity_ccssco.json` from the same study, the
> same sampler and the same 20 runs as the two cells that were published.
>
> **Each cell is `nominal` + Sobol, and at d=2 that is the best of the four
> design-mode/sampler cells while the shipped mode is worse:**
>
> | 1-butanol, `gaff` | Sobol | grid-random |
> |---|---|---|
> | `nominal` | **14.5** (quoted) | 17.0 |
> | **`shared`** (shipped default) | 16.0 | 18.0 |
>
> At the same sampler the shipped mode is 1.5 points worse. The d=1 row does
> not have this problem — three of its four cells give 12.0 — so this is a
> criticism of the d=2 cell, not of the row.
> Pinned by `tests/test_crossing_point_provenance.py`.
>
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
> best, at every `d`, which is why the table above gives the shipped design
> beside it. The `n123` reduced-basis cells (13.0 / 20.5) were not
> re-measured.

### "Linear in d" — withdrawn

The Phase 3 claim "points to beat GAFF2 are **exactly linear in d**, 20 at d=2
and 30 at d=3" is **withdrawn on two independent grounds**:

1. **It was censored.** 20 and 30 are identically `n_min`, the first N at which
   a fit was attempted. The study could not have reported a smaller number.
   Measured from the genuine floor, the d=1 -> d=2 ratio is **1.21, not 2.0** —
   and d=1 crosses *above* `2*d*nmax` (12 vs 10) while d=2 crosses *below* it
   (14.5 vs 20). With the d=3 cell recovered the statement has its third
   point: **12 / 14.5 / 21.0**, i.e. **1.21x then 1.45x**, against 2x for
   linear. Still sublinear, and now on three points rather than two.

   On the current grids (2026-12-10) the three points are **12 / 13 /
   16.5** by first passage, 1.38x from d=1 to d=3 against 3x for linear.
   Sustained, they are 14 / 17 / 28.5, which is 2.04x. In the shipped design
   they are 15 / 15 / 19 (1.27x) and, sustained, 19 / 19 / 29.5 (1.55x).
   First passage is below `2*d*nmax` in 14% of runs at d=1, 90% at d=2 and
   94% at d=3 (`nominal` / Sobol, 100 runs each).
2. **"N to beat GAFF2" cannot carry a scaling law at all**, because the GAFF2
   bar is a *different threshold at each d*: 0.0697 / 0.7126 / 2.2917 kcal/mol
   on the current grids, which the 2026-12-10 medians were measured
   against, and 0.0705 / 0.7538 / 3.1982 on the single-start grids the first
   study ran on (`reports/data/linearity_*.json`, `rmse_gaff2_baseline`).
   (The bar is not vacuous: a zero-correction control, `E_MM` alone, beats
   GAFF2 on none of the three molecules. That control was run on the
   single-start grids only.)

   > *Corrected 2026-12-10 (audit item 12).* This line used to quote
   > 0.069 / 0.762 / 2.677, which are the GAFF2 baselines of the *rebuilt*
   > grids, not the bars the crossing-point study measured against; §3 quoted
   > the study's own 3.198, so the two sections disagreed. On the current grids
   > (multi-start E_GAFF2, branch-consistent E_ref) the bars are
   > 0.0697 / 0.7126 / 2.2917.

### `2*d*nmax` cannot support a `2*d*nmax`-parameter model

Under 5-fold CV the full `gaff` basis becomes selectable only at ~1.25x its
column count. At `N = 2*d*nmax` the forced full basis is rank-deficient in
**100%** of runs — the `2*d*nmax` arithmetic counts the cos/sin pairs but omits
the global energy offset.

| | d=1 | d=2 | d=3 |
|---|---|---|---|
| thesis's hard minimum `2*d*nmax` | 10 | 20 | 30 |
| N for the full basis to be *selectable*, `nominal` | **14** | **27** | **39** |
| … `shared` (the shipped default) | **39** | **89** | **64** |

*(The d=3 values 39 / 64 are from `reports/changes/item3_linearity.md`;
they are not in `linearity_ccssco.json`.)*

True at every fold count tested, including leave-one-out. More folds is the
wrong fix: `k=5` is best or tied-best in all four cells tested and LOO is never
better, because its noisy single-point test sets make the forward search
over-select.

---

## 3. Joint versus separate, both versions

The Phase 3 comparison used **fixed slices** of the `d`-dimensional grid,
with the other torsions pinned. That is a strawman, and it **is not what v1
does**: v1 relaxes them. Below are both, re-measured on the current grids
(2026-12-10) with the shipped fitter on both sides, at five CV seeds
(`random_state` 0-4).

- Every separate protocol is reported; none is selected as "best".
- The separate side carries its own spread: over `random_state`, and for
  single start over the four starts as well.
- Both sides use the production reference policy (each point's lowest
  `E_ref` over its own four starts).
- Everything is scored on the full grid.

Equal points, joint (25 draws x 5 seeds) − separate, medians, with the
paired joint win rate:

| separate protocol | butanol `nominal` | butanol `shared` | ccssco `nominal` | ccssco `shared` |
|---|---|---|---|---|
| fixed slice | +0.23 (100%) | +0.28 (100%) | +1.10 (100%) | +0.99 (100%) |
| relaxed, 4-start lowest `E_ref` | +0.16 (100%) | +0.36 (100%)\* | +0.63 (98%)\* | +0.91 (94%)\* |
| relaxed, 4-start in-basin | +0.24 (100%) | +0.52 (100%) | +0.63 (98%) | +0.69 (92%)\* |
| relaxed, single start (4 starts pooled) | +0.23 (100%) | +0.36 (98%) | **−0.52 (26%)**\* | **−0.55 (26%)**\* |
| v1 warm-start chain | +0.23 (100%) | +0.37 (100%) | +1.85 (100%) | +1.85 (100%) |

\* within 2 pooled sd.

On the **primary cost axis, equal reference optimisations**, the 4-start
protocols give the same comparison as above (one grid node is four
optimisations). It differs only against the two protocols that spend one
optimisation per point:

- there the joint side gets 12 points (butanol) or 13 (ccssco), and it
  **loses 6 of 8 cells and ties 2**;
- butanol, single start and v1 chain: −0.76 to −0.82, joint winning 10-16%
  of pairs;
- ccssco, single start: −2.37 / −2.39, 14-15%;
- ccssco, v1 chain: **tie** (−0.001 / +0.002).

Every one of those eight cells is within 2 pooled sd, because 12- and
13-point joint fits scatter by 0.5-1.9 kcal/mol.

**So: joint wins at equal points against every protocol except ccssco's
single-start relaxed scan, and loses or ties at equal reference
optimisations against the one-call-per-point protocols.**

The two claims struck before stay struck:

- "At d=3 the separate fit is worse than doing nothing" holds for the
  production-policy fixed slice (3.21 / 3.14 against the 2.29 GAFF2 bar). It
  is false for the single-start relaxed scan (median 1.64 / 1.65, beating
  GAFF2 in 75% of realisations).
- "In `shared` mode the separate approach breaks outright" fails on both
  molecules. On butanol every separate protocol except relaxed in-basin
  beats GAFF2 in at least one realisation. On ccssco the single-start scan
  beats it.

**Which branch the reference data sit on moves ccssco more than the method
does.** On the current grid's branch-consistent values, the joint fit and
the fixed slice at the same 52 nodes **tie** (1.70 against 1.70). Under the
production policy the joint fit moves 1.67-1.70 -> 2.11-2.20 and the fixed
slice 1.70 -> 3.14-3.21, so the policy moves either side by 0.5-1.5
kcal/mol, as much as or more than any joint-vs-separate gap there. The
current-grid values are data no production run produces.

*Re-measured on the current grids, 2026-12-10
(`reports/changes/final_remeasurement.md` §2,
`reports/data/remeasure_joint_vs_separate_{butanol,ccssco}.json`). Not
re-measured: the type-level configuration (it needs relaxed scans with
`atom_types` zeroing), and relaxed scans under the branch-consistent
policy.*

### As published before the re-measurement

*Kept as the record. Measured on the single-start grids of 2026-11-23 with
`grid_n_starts = 1` and the ridge off (`joint_vs_separate_fair_*.json`);
superseded by the table above. Until 2026-12-10 this section said "All
numbers in this section are on the **superseded** grids and were not redone
on the rebuilt ones."*

| | butanol `nominal` | butanol `shared` | ccssco `nominal` | ccssco `shared` |
|---|---|---|---|---|
| joint − **fixed-slice** separate (as published) | +0.104 | +1.835 | +0.748 | +1.664 |
| joint − separate **at its best** (relaxed, 4 protocols, best taken) | **+0.047** | +0.791 | **+0.142** | **+0.088** |
| joint win rate (was reported 95–100%) | **80%** | 100% | **90%** | **75%** |

On the **primary cost axis — equal reference optimizations**, which is the
expense the method exists to avoid — against v1's cheap sequential warm-start
chain, **butanol `nominal` is a tie**: gap +0.0195 against a draw SD of 0.047
and a resampling jitter of 0.028. So: **three decisive cells plus one null
result, not four wins.** The other three are +0.70 to +0.93 at 100%.

**Two claims struck outright.** "At d=3 the separate fit is worse than doing
nothing" is true of a fixed slice (3.267 vs 3.198) and **false** of a relaxed
4-start scan (2.661). "In `shared` mode the separate approach breaks outright"
holds on butanol, where a relaxed scan reaches 1.322 and does not beat default
GAFF2 at all, and **fails on ccssco**, where it reaches 2.659, beats GAFF2 and
comes within 0.088 of the joint median.

> *Note 2026-12-10 (audit item 12): which GAFF2 bar.* Every "beats GAFF2" in
> this subsection is against the bar of the grids it was measured on, 0.7538
> (1-butanol) and 3.1982 (ccssco) - the same bars as the first §2
> crossing-point study. The ccssco relaxed separate `shared` fit's 2.659
> clears that bar by 0.54. It would clear the rebuilt grid's 2.6769 by only
> 0.018, and the current grid's 2.2917 not at all - but the 2.659 itself has
> not been measured on either grid, so no verdict against the newer bars is
> drawn here. *(The re-measurement above scores every protocol against the
> current bar.)*

---

## 4. Ground-truth noise floor — quote this next to any RMSE

> The reference surfaces are relaxed ANI-2x scans built **multi-start**
> (`conformers.make_generator`, `n_starts = 4`, lowest `E_ref` kept), so the
> non-driven coordinates are minimized out at every node rather than frozen at
> one embedding's value. Residual reference error, measured on a seeded 10% of
> each grid against three *independent* fresh starts: **< 1e-07 kcal/mol for
> butane (d=1) and 1-butanol (d=2)** *(measured on the grids of 2026-11-24,
> before the branch fixes; it is a one-sided determinism check, see "CORRECTION:
> both reference noise floors" above, item 2)*.
> For CH3CH2SSCH2OH (d=3) the mirror-symmetry
> violation of an achiral molecule is **0.1248 kcal/mol RMS** on `E_ref` - but
> the floors are RMSEs of `delta = E_ref - E_MM`, and **`E_MM` makes its own
> branch choice**, so the violation of the *fitted* quantity is **0.5442**.
> **The d=3 floor is therefore ~0.54 kcal/mol, not ~0.12**, and d=3 differences
> below **0.54** are not resolved. (An earlier version of this block quoted
> 0.12, i.e. the wrong surface, and was ~4.4x too permissive.) The two d=3
> grids differ by orders of magnitude and must not share a figure: glycol's own
> surfaces are clean to **0.0002**, and it had been given ccssco's number by
> analogy, penalising it 600x. `do_not_resolve_below_kcal` is now floored at
> **0.05** regardless, because the mirror test is a *detector* and is blind to
> error that is itself mirror-symmetric. This figure is a property of how the grids were generated — not of
> ANI-2x, and not of `parametrizani2`, whose own generator never had the defect.
>
> The grids committed before 2026-11-24 were built single-**template** and
> carried **0.005 / 0.472 / 2.144** instead — larger, at d=2 and d=3, than the
> full-grid-fit floors they were used to measure. Every RMSE published against
> them is superseded.

> **Fixed since (2026-12-09 / 2026-12-10).** The 0.5442 above was the
> branch error of the two sides of `delta`, and both sides are now
> branch-consistent (`E_MM` 2026-12-09, `E_ref` 2026-12-10). The mirror
> violation of the fitted `delta` is now **0.0006 / 0.0011 / 0.0021 / 0.0008 /
> 0.0002** kcal/mol RMS (butane / 1-butanol / ccssco / acetanilide / glycol;
> `reports/data/mirror_by_surface.json`), with no pair above tolerance on any
> grid. So the "~0.54 at d=3" figure is retired, and what now binds on every
> grid is the **0.05** detector limit: the mirror test certifies nothing below
> it, and it is blind to error that is itself mirror-symmetric.

Floors and baselines **on the current grids** (2026-12-10: branch-consistent
`E_ref` and `E_MM`, multi-start `E_GAFF2`; fully consistent `shared`
configuration: type-level zeroing + type-level instance list;
`reports/data/floor_definition.json`, `branch_consistent_eref_floors.json`,
`auto_ridge_table.json`):

| | butane | 1-butanol | ccssco | acetanilide | glycol |
|---|---|---|---|---|---|
| `d` | 1 | 2 | 3 | 2 | 3 |
| default GAFF2 | 0.0697 | 0.7126 | 2.2917 | 1.5534 | 1.1635 |
| **full-grid fit (the floor)** | **0.0039** | **0.1872** | **1.0055** | **0.2917** | **0.5991** |
| improvement available (GAFF2 - floor) | 0.066 | 0.525 | 1.286 | 1.262 | 0.564 |
| greedy fit, ridge off, `random_state = 0` | 0.0168 | 0.2092 | 1.0076 | 0.4215 | 0.6432 |
| shipped `shared` + auto ridge, `random_state = 0` | 0.0168 | 0.2265 | 1.0439 | 0.4354 | 0.6914 |
| ... across `random_state` 0-4 | 0.0153-0.0168 | 0.2255-0.2326 | 1.0439-1.0443 | 0.3413-0.5537 | 0.6914-0.6923 |
| basis columns / nodes | 31 / 36 | 71 / 576 | 51 / 5832 | 61 / 144 | 51 / 1728 |
| `cond` of the bound | **4.3e6** | 7.2e4 | 2.0e2 | **2.0e4** | 1.2e5 |

The improvement row is what a perfect fit in this basis could deliver, not
what the shipped fit delivers: the shipped fit sits above the floor by
0.013 / 0.039 / 0.038 / 0.144 / 0.092 at seed 0. Every number is in-sample on
the full grid.

The 2026-12-06 record, kept for the history (rebuilt grids, before the
2026-12-08 / 09 / 10 floor changes):

> **Two qualifications. The second one used to be wrong and is now fixed.**
> (a) These are **energy-surface** numbers; the `shared` export is not
> integrable (§0). (b) ~~**They are the optimistic end of a distribution.**~~
> **Corrected 2026-12-06: the floor is now the basis minimum, so it is not a
> draw from any distribution** — and the old caveat was wrong as well as
> unnecessary, because the stored row order was at the *pessimistic* end on
> two of the five (ccssco and glycol, 70th and 80th percentile over 10
> orders). The floor is `term_search="none"`: unregularized least squares with
> every periodicity present, which is a lower bound on every term set the
> greedy search could pick. It does not move with the row order — spread
> 3.6e-15 to 1.5e-12 kcal/mol over 10 permutations, against 1e-2 for the
> number it replaced — and no row order, out of 150 permuted fits, put the
> greedy value below it. Fold keying on row position is still a defect of the
> *shipped greedy fitter* (§7 item 10's `cv_tol` paragraph); it no longer qualifies a
> published floor. *(Fixed 2026-12-10: the folds are keyed on the points,
> `fitting._fold_order`, so the shipped fitter selects the same terms and λ under
> any row permutation, with parameters bit-identical with Accelerate or OpenBLAS
> and equal to about 1e-11 with MKL; it still depends on `random_state`.)* See `benchmarks/validation/floor_definition.py` and DESIGN
> 3.2a.

| | butane | 1-butanol | ccssco | acetanilide | glycol |
|---|---|---|---|---|---|
| `d` | 1 | 2 | 3 | 2 | 3 |
| default GAFF2 | 0.0693 | 0.7615 | 2.6769 | 1.9104 | 1.1635 |
| **full-grid fit (the floor)** | **0.0039** | **0.2024** | **1.4986** | **0.6591** | **0.5991** |
| improvement delivered | 0.065 | 0.559 | 1.178 | **1.251** | **0.564** |
| *superseded floor (greedy, stored row order)* | *0.0154* | *0.2182* | *1.5006* | *0.7806* | *0.6545* |
| basis columns / nodes | 31 / 36 | 71 / 576 | 51 / 5832 | 61 / 144 | 51 / 1728 |
| `cond` of the bound | **4.3e6** | 6.0e4 | 1.9e2 | **1.9e4** | 1.2e5 |

The last two columns are the **unseen** molecules (§7a). Note the two `d = 3`
points differ by more than 2x (1.178 vs 0.564), so `d` alone does not predict
how much the method buys.

**At d=3 that improvement is 25% smaller than published** (1.576 -> 1.178),
because the contaminated reference had made *default GAFF2* look worse than it
is, not because the fit got worse.

> *2026-12-10:* on the current grids the d=3 improvement is **1.286, 18%
> smaller than the published 1.576**, and the two `d = 3` points differ by
> 2.3x (1.286 vs 0.564). The direction of the correction is unchanged: the
> published d=3 improvement was overstated.

**Two things to read off the last two rows.** (i) The bound is
ill-conditioned, worse than the greedy fit it replaced, on all five. That does
not make it untrustworthy — a floor is a **residual**, not a parameter set, and
the residual is bit-identical across every `rcond` from 1e-14 to 1e-6 that
keeps the solve at full rank — but the *coefficients* of a floor fit are
meaningless and must never be exported (§0 is what happens when they are). The
argument and its measurement are in DESIGN 3.2a. (ii) **butane's bound uses 31
columns on 36 nodes**, so it is close to an interpolation and therefore a weak
bound; it is a valid one, but "0.0050 above its floor" at `d = 1` carries much
less than the same sentence at `d = 3`. These are the only two caveats the five
numbers carry, and no molecule's floor is withheld: all five residuals are
stable to the solver's last bit.

---

## 5. What is solid

* **`d = 1` backward compatibility: exact.** 1.8e-15 worst case on the fitted
  coefficients, against a frozen baseline, the live installed v1, and an
  independent re-derivation, on four data sets.
* *2026-12-10:* the export now writes **7 PK / 6 PHASE decimals** (decided
  2026-12-09), and the worst `E_fit` against exported-energy deviation over
  every configuration is **1.6694e-06 kcal/mol** (`reports/data/
  export_faithfulness.json`), 29951x inside the 0.05 target (and 36x inside
  the old 6e-05 claim). The 1.27e-03
  line below is the record at the old 4/4 decimals.
* **The force-field export is faithful to 1.27e-03 kcal/mol** — ~39x inside
  the 0.05 target. *(An earlier version of this line said 6e-05 and "800x
  inside", from auditor A: that was one configuration's best case quoted as
  the general figure. Still comfortably inside the target, but 21x looser than
  claimed.)* Superseding:
* ~~The force-field export is faithful to 6e-05 kcal/mol — 800x inside the
  0.05 target. frcmod, type-level zeroing, `PN` signs, `IDIVF` and `tleap` all
  behave; `E_fit` and the exported AMBER energy differ by a pure constant
  (1e-11), as designed.
* **The type-level zeroing invariant holds per torsion term** on all three
  molecules — and is now actually asserted (see §6).
* **Multi-start conformer generation is the right default**, by the metric that
  discriminates: gap to the lowest branch found at the same target is 0.001
  (d=2) and 0.066 (d=3) at `n_starts=4`, versus 0.280 / 0.160 single-start.
  **Warm start is a trap**: ~0.000 hysteresis yet 0.369 kcal/mol above the best
  branch, because it faithfully propagates whichever branch it was handed.
* **Two fitted torsions in one ring are refused**, on four independent lines of
  evidence (the pair occupies ~11% of the 2D torus; ring size does not rescue
  it).

---

## 6. Bugs found, and one that made a guard vacuous

Ten bookkeeping/correctness bugs were found pre-audit; nine are fixed. Full
table in `CHANGES_PRE_AUDIT.md` §3. The three worth naming here:

1. **The grids were built single-template**, freezing the non-driven rotamer
   across the whole surface (§4). The shipped package never had this defect —
   two code paths did the same job and only the benchmark's was wrong.
2. **Instance angles were keyed by position** in a list nothing carried.
   Permuting only the *non-driven* positions passed the guard **silently**:
   true error 2.37 -> **134.83 kcal/mol** on ccssco with the training RMSE
   **unchanged**. Now every instance is re-measured from its own `(i,j,k,l)`
   when geometry is present, and the absence of geometry warns.
3. **Twenty invariant tests were silently skipping on every clean checkout** —
   including all 14 that assert the §6.1 zeroing invariant, the requirement
   DESIGN.md calls the most important cross-module consistency property in the
   project. Their fixture lived under a gitignored path, `cached_only()`
   returned `None`, and the suite reported success. The *measurements* were
   real; the permanent guards were not. Fixed and committed as fixtures.

**A live bug mutation testing found and the suite could not (auditor F, M11).**
`conformers.angle_errors` dropped a periodic wrap. Every grid contains the
`-180.0` node (producers step with a half-open `arange`), while the achieved
angle is measured by `arctan2` into `(-180, 180]` - so a geometry a hair past
that node reads as a **359.8 deg** error instead of **0.1**. `max_angle_error`
feeds three acceptance gates (`gen_`/`ref_`/`mm_target_not_reached`), so
**converged points at the seam were discarded as failed optimizations: silent
data loss on one node of every axis of every grid.**

Why the suite was blind to it is the point: **there are two implementations.**
The benchmark twin in `benchmarks/conformer_bench/geometry.py` *is* pinned at
the seam; the shipped `parametrizani2/conformers.py` had nothing. **The suite
tested the copy, not the original.** That is the third defect in this project
traceable to two definitions of one thing - after finding 11's instance lists
and the floor's definition - and a test now ties the twins together so the
tested one cannot drift from the one that ships. Neither function needed
changing; what was missing was any statement that they have to be correct.

**New permanent guards, both cheap and reference-free:** `E(-phi) = E(phi)` for
an achiral molecule, and "the non-driven torsions must not be constant across a
grid's nodes". Either would have caught the single-template defect on day one.

---

## 7. Known limitations

> *Numbering corrected 2026-12-10 (audit item 12).* The items used to run
> 1, 2, 3, 4, 7, 8, 5, 6, 9, ...; old 7 and 8 are now 5 and 6, old 5 and 6 are
> now 7 and 8. Every other number is unchanged, so "§7 item 3", "item 9",
> "item 10" and "item 12" elsewhere in this report still point to the right
> place.

1. **Five molecules, still no ring system, no charge, no stereocentre, and
   `d = 4` untouched.** Two unseen molecules were run end to end: **acetanilide**
   (`CC(=O)Nc1ccccc1`, d=2, amide + anilide twist, 19 atoms, aromatic `ca` in a
   driven quartet) and **ethylene glycol** (`OCCO`, d=3, all three torsions
   driven, two of them **tied into one parameter set**). 1,872 nodes, 7,488
   ANI-2x optimizations, zero failures.

### 7a. What the unseen molecules exposed

**`parametrizani2 fit` could not run at all** — not "ran badly"; it stopped
before any chemistry in a complete checkout. **15 manual fixes, 5 blocking:**
no stage factory existed (`cli.STAGE_MODULES` looked for names none of
`conformers`/`reference`/`mm` defined, so all three reported MISSING while
being present and complete); the `e_ref` start selector had no scorer; **every
parallel run died** on an unpicklable worker factory, including the
quickstart's own `--workers 4` example; there was **no entry point**; and three
documented CLI spellings had no counterpart. Also found: no documented way to
build a grid for a new molecule, and ~~**the CLI's ring refusal is dead code**
(`in_ring` is never derived)~~ — **retracted:** the audit found the refusal
**alive**; `docs/limitations.md` is right and this line was stale. Agent F had flagged that no point had ever been
computed through the CLI; this is what that was hiding.

> *2026-12-10:* the two defective acetanilide nodes below were reference
> branch error, and the branch-consistent `E_ref` removed them: the 30 deg
> grid now **passes** the mirror guard (0.0006 kcal/mol RMS on `E_ref`,
> 0.0008 on `delta`, no pair above tolerance; `mirror_by_surface.json`), and
> the 30 deg export's aliased `PK*|sin(PHASE)|` content is 0.0005 (raw) and
> 0.0041 (ridged), not 2.45 (§0's "Current state of the acetanilide grids").
> The `recommended_n_starts` criticism stands as a statement about the
> heuristic.

**`n_starts = 4` is not enough on a drug-like fragment, and the project's
heuristic for choosing it is backwards.** The acetanilide grid **fails the
mirror-symmetry guard at 0.4805 kcal/mol RMS** (limit 0.178, max 3.121), all of
it from **2 of 144 nodes** — and nothing in the pipeline acts on `branch_gap`,
which flags them. Meanwhile the glycol `d = 3` grid is the **cleanest in the
project** (0.0001 RMS). Both molecules have **zero non-driven rotamers**, so
neither `d` nor the rotamer count predicts branch risk — and the rotamer count
is exactly the input to DESIGN 4.1's `recommended_n_starts`, which would
therefore prescribe the *fewest* starts for the molecule that needed more.

**A 30 deg step aliases `n = 6` and it bites the fit, not just the grid.** No
rank loss (the design matrix uses achieved angles), but `PK*|sin(PHASE)|` —
zero at every node, so neither fitted nor scored — totals **2.45 kcal/mol** in
acetanilide's exported model, 3x its floor. The fix is a 24 deg step; not done,
because the item specified 30.
2. **`n_starts = 4` is unvalidated at `d = 3`.** The rebuilt d=3 grid still
   violates mirror symmetry by 0.1248 RMS with a maximum of 4.055, so
   individual nodes remain on the wrong branch. The 4-vs-8-start check that
   would bound the residual **was not run**.

   > *2026-12-10: superseded rather than run.* Since the fourth floor change
   > every node's `E_ref` is the lowest constrained ANI-2x minimum over its own
   > starts and its neighbours' (`branch_consistent_eref.md` §2), and the
   > ccssco grid's mirror violation is 0.0006 on `E_ref` and 0.0021 on `delta`
   > (`mirror_by_surface.json`). The residual is now bounded by the 0.05
   > detector limit, not by a start count; 16 ccssco candidate starts failed
   > and are listed in `branch_consistent_eref.md` §2. A 4-vs-8 comparison on
   > ccssco itself has still not been run.
3. **The stopping rule is SOLVED, by a held-out rule — but the point count it
   certifies is set as much by its own settings as by the data.** A held-out
   stop (reserve 1/6 of sampled points, never fitted; stop when their RMSE has
   plateaued) fires **40/40 at d=3**, where the specified correction-change
   rule fires **2/8** (at `N` = 454, against a 480 cap). Re-measured on the
   current grids, 2026-12-10; each held-out cell is 100 runs at d=1 and
   d=2 (20 point sequences x 5 CV seeds) and 40 at d=3:

   | | fires | stop N, median [IQR] | gap, like for like |
   |---|---|---|---|
   | d=3, specified rule (`random_state` 0) | **2/8** | 454 | +0.029 to the `nominal` basis minimum |
   | d=3, held-out (`nominal`) | **40/40** | 209.5 [205–229.75] | +0.064 to the `nominal` basis minimum |
   | d=3, held-out (`shared`, shipped) | **40/40** | 223 [207.25–240.25] | **+0.153** to the shipped full-grid fit (+0.192 to the basis minimum) |
   | d=2, specified rule (`random_state` 0) | **20/20** | 140 [121–160] | +0.015 |
   | d=2, held-out (`nominal`) | **100/100** | 196 [196–198] | +0.011 |
   | d=2, held-out (`shared`, shipped) | **100/100** | 198 [196–202.5] | **+0.034** to the shipped full-grid fit (+0.075 to the basis minimum) |
   | d=1, held-out, shipped settings | **0/100** | cannot fire on a 36-node grid | — |

   *Gaps are like for like (audit item 13). A shipped-configuration stop is
   measured against the shipped configuration fitted on every node at the
   same `random_state`. A `nominal` stop is measured against the `nominal`
   basis minimum: `ridge_auto` never applies in `nominal`, so that is like
   for like as well. The mixed "gap to the basis minimum", the convention
   before, is given in brackets. With the ridge off, a `shared` stop lands
   +0.074 (d=2) and +0.186 (d=3) from the basis minimum.
   `reports/changes/final_remeasurement.md` §4,
   `reports/data/remeasure_heldout_{butane,butanol,ccssco}.json`.*

   *Until 2026-12-10 this table read, on the multi-start grids of 2026-11-24
   with positional folds and before `ridge_auto`: d=3 specified 0/8; d=3
   held-out `nominal` 8/8, 216 [213–225], +0.121; `shared` 8/8, 223
   [210–230], +0.276; d=2 specified 14/20, 234 [192–326], +0.010; d=2
   held-out `nominal` 20/20, 197 [196–198], +0.016; d=1 0/20. Those gaps were
   all taken to the basis minimum.*

   It watches *prediction* rather than model churn, which is the mechanism
   claim and it is verified: stop-N moves **under 3%** between `cv_tol = 1e-4`
   and `0.01`, where the specified rule's certification point moved **46%**
   (234 -> 126). No leakage, asserted three ways including poisoning every
   held-out energy and checking the fitted `pk`/`phase` are **bit-identical**.
   *(The under-3% figure was measured on the multi-start grids of 2026-11-24
   and not re-measured; 234 -> 126 is the Phase-1 five-seed table, on one
   molecule and the single-start grid, with no committed record.)*

   **Caveats, all of which matter.** The criterion cannot fire before
   `N_min = max_heldout/fraction + window*batch` (196 at d=2, 204 at d=3; the
   first `N` a d=3 run reaches past it is 205). At the first `N` they are
   allowed to stop:

   - at d=2, 73 of 100 `nominal` and 40 of 100 `shared` stops;
   - at d=3, 15 of 40 and 10 of 40.

   The rule adapts at d=3 and mostly does not at d=2. It **cannot fire at all
   at d=1** on a 36-node grid with shipped settings. The d=3 `nominal` gap is
   now +0.064. *(Until 2026-12-10 this paragraph said that at d=2 "6 of 8
   runs stop exactly at `N_min`", which did not match its own record: that
   had 20 runs, 10 (`nominal`) and 5 (`shared`) of them at the first eligible
   `N`. It also compared the d=3 gap of +0.121 with a reference noise floor
   of ~0.1248; the current grid's reference residual is bounded only by the
   0.05 detector limit (item 2 above), so that comparison is not redone.)*

   **I previously told you the specified rule "fires at d=2, having missed by
   0.0003".** That described **one seed on one grid**. Measured on the
   multi-start grid of 2026-11-24 it fired **14 of 20** times with stop-N
   ranging 114–396. On the current grid it fires **20 of 20** times at d=2
   (stop-N 140 [121–160]) and **2 of 8** at d=3 (both at 454). It is better
   than on that grid, but at d=3 it still fails to fire in 6 of 8 runs inside
   a 480-point budget.

4. **The per-free-parameter budget the brief asked for does not work as one
   number.** Measured factors are 0.8 / 1.8 / 6.2 (`nominal`, d=1/2/3) and
   0.2 / 1.8 / *never* (`shared`). The reason is structural: points scale with
   **torus volume** while `n_free_params` scales with the **torsion
   inventory**, and the inventory is *not monotone in d* — 1-butanol has 71
   `shared` columns at d=2, CH3CH2SSCH2OH only 51 at d=3.
   `RECOMMENDED_POINT_BUDGET_FACTOR = 4.0` ships as a labelled compromise and
   is **deliberately not** the default, so no run's point count moves during
   the audit for unrelated reasons. Factors below 1.25 are refused. *(The
   factors were measured on the multi-start grids of 2026-11-24. The stop `N`
   values above would give them on the current grids, but `n_free_params` was
   not recomputed there.)*

5. ~~**At d=3 the `shared` fit never comes within 0.1 kcal/mol of its own floor
   at any budget tested** … a ceiling, not a schedule.~~ **RETRACTED (audit
   finding 20): it is a schedule, and the probe stopped at 8% of the grid.**
   Measured gap to floor on the committed 5,832-node grid:

   | N | 240 | 360 | 480 | **600** | 720 | 2000 | 4000 | **5832** |
   |---|---|---|---|---|---|---|---|---|
   | gap | +0.1808 | +0.1080 | +0.1100 | **+0.0740** | +0.0558 | +0.0131 | +0.0025 | **+0.0000** |

   The gap closes **to exactly 0.0000** at the full grid; the published probe
   stopped at **N = 480**, which is 8% of it. The closure to zero is a property
   of the fit and is sampler-independent (at the full grid the subset fit
   **is** the floor), while the budget at which 0.1 is first crossed depends on
   the draw: **N = 600**, 10% of the grid. So the retraction stands — the
   "ceiling" is a schedule — and 0.1808 -> 0.0000 is the whole of it.

   > **Re-measured 2026-12-06 at the corrected floor definition, and the
   > sharper half of this retraction did not survive.** This curve is
   > like-for-like with the floor by design, so forcing the full basis moved
   > the subset fits as well as the bound. Two consequences, both against me:
   > the crossing moved **480 -> 600**, so *"never within 0.1 at any budget
   > tested" is literally true at the budget the probe stopped at* — where I
   > had said it was not; and the closure is **no longer strictly monotone**,
   > rising +0.0020 at N = 480, which on a best-of-3 statistic is draw noise
   > but is not nothing. The probe's own 1.6485 at N = 480 is still beaten
   > (1.6086), so the probe was still pessimistic — by less. A third thing is
   > worth keeping: the full basis is a **worse estimator at small N** (51
   > columns on 480 points), which is positive evidence for keeping
   > `term_search="greedy"` in production and is why the floor change was
   > confined to the benchmark harness.

   > **Re-measured again 2026-12-10, on the current grid (branch-consistent
   > `E_ref` and `E_MM`, floor 1.0055, keyed folds, best of 3 seeds;
   > `reports/data/d3_learning_curve.json`):**
   >
   > | N | 240 | 360 | 480 | 600 | 720 | 1000 | 2000 | 4000 | 5832 |
   > |---|---|---|---|---|---|---|---|---|---|
   > | gap | +0.2430 | **+0.0994** | +0.0818 | +0.0573 | +0.0348 | +0.0306 | +0.0095 | +0.0021 | **+0.0000** |
   >
   > The curve is monotone again, and 0.1 is first crossed at **N = 360**
   > (6% of the grid), marginally. The retraction stands, and on this grid
   > the probe's N = 480 was already inside 0.1.

   **This was the third finding of one shape, and the shape is the lesson: an
   instrument's limit mistaken for a result.** The 0.5 ps equilibration (§-1),
   the row-order lottery (the floor correction above) and this probe were all
   read as properties of the method. Three coincidences would be bad luck;
   three of one shape is a habit — and the fix was identical every time:
   **state where you stopped.** That is the most transferable thing to carry
   out of this audit, because it predicts where the next error will be.
6. **The `nominal`-converges / `shared`-ships gap is CLOSED**, and DESIGN 5.2's
   reasoning was half right. Its *premise* is correct — a `shared` correction is
   a function of all instance angles, which are outputs of relaxation — so
   `ProductionFitter.evaluate` now **raises** in `shared` mode rather than
   silently substituting. But "unknowable" was too strong: a surrogate
   regressing the shared columns on the driven-only basis reaches R² median
   0.9993 (min 0.8256). It is nonetheless **useless for this purpose**: out of
   sample it is off by RMS 0.306 / max 1.11 kcal/mol at d=2 against a 0.05
   tolerance — **44x** — and **226x** at d=3, because small column residuals are
   amplified ~13x by the fitted `PK`. The fix is instead that the held-out
   points of limitation 3 *are* computed points carrying every instance angle,
   so the loop can converge on the model it ships. A test asserts the driver's
   shared path reproduces `gtfit.consistent_full_grid_fit` exactly on all three
   molecules.

   One thing got **worse** on re-measurement: the cost of stopping on the
   `nominal` model is now **+0.0407** kcal/mol (was +0.0368) with the margin
   ratio **4.7x thinner** (was 3.0x) and a worst seed of +0.0977 against a 0.1
   budget — 9.7x at d=1. *(+0.0407 was measured on the multi-start grids of
   2026-11-24 and +0.0368 on the single-start grids of 2026-11-23; neither is
   re-measured — `reports/data/SUPERSEDED.md` G2, G3. For comparison, a
   held-out `nominal` stop on the current grids lands +0.011 (d=2) and +0.064
   (d=3) from its floor, item 3.)*
7. **The joint-versus-separate and crossing-point numbers (§2, §3) were
   re-measured on the current grids on 2026-12-10**
   (`reports/changes/final_remeasurement.md`).

   - The joint-vs-separate structure changed: joint loses at equal reference
     optimisations against one-call-per-point scans.
   - The crossing medians: see §2.
   - The "match the full-grid fit" row and the coupling/coverage
     decomposition are still on superseded grids
     (`reports/data/SUPERSEDED.md`).

   *(Until 2026-12-10 this item said they "were not redone on the rebuilt
   grids" and that their structure was "not expected to change". The
   joint-vs-separate structure did change.)*
8. **`zero_wildcards=False` produces a wrong force field** on a baseline with a
   non-zero wildcard on a fitted bond: `tleap` resolves the wildcard/specific
   merge by **file order** and 26 of butane's 27 `c3-c3` terms keep 1.100
   kcal/mol. Not fixed; warned and pinned by three tests.
9. **The <= 0.05 kcal/mol end-to-end target applies to the export only.**
   Re-minimizing under the new parameters moves the driven angles by 1–7 deg and
   gives 0.37–0.69 kcal/mol. That is physics, not a defect — and it is also the
   explanation for v1's unexplained 0.30 kcal/mol verification gap (relaxation,
   dominant, plus restraint-energy contamination that ParametrizANI2 removes).
   *(Measured on the single-start grids of 2026-11-23, before the multi-start
   rebuild and the branch fixes; not re-measured — `reports/data/SUPERSEDED.md`
   G6.)*
10. **Defaults, decided on unseen-molecule evidence.** `SamplingSettings.mode`
   is **`sobol`** (`grid-random` kept and documented as "the mode that
   reproduces Hopkins"). Re-measured on the current grids (2026-12-10),
   `sobol` is better or equal in **41 of 42** cell means, and in all 14 at
   the shipped `cv_tol`. No adverse `N` point is resolved: 38 adverse points,
   none resolved.

   The one adverse cell is 1-butanol, `nominal`, `cv_tol = 0.05`: mean
   difference +0.0032 kcal/mol, with no adverse point resolved beyond noise.
   It is not at the shipped settings, which are `shared` with
   `cv_tol = 1e-4`. **So the pre-registered criterion, "better or equal in
   every case", was not met as written**: it holds at every `N` but not in
   every cell. **`sobol` stays the default by owner decision (2026-12-10).**
   Source: `reports/data/remeasure_item8_defaults_decision.json`;
   `reports/changes/final_remeasurement.md` §5.

   *(Until 2026-12-10 this item read "42 of 42 cell means favour sobol over
   391 matched comparisons, and the largest adverse point is 1.39 SE",
   measured on the multi-start grids of 2026-11-24.)* Caveats from that
   earlier study, not re-measured: at `d = 3` the advantage (0.05-0.10) is
   **below the 0.12 noise floor**; sobol moves the mean, not the variance;
   and **"the advantage grows with `d`" does not survive** — the largest of
   five is a `d = 2` molecule. "6 points saved at d=2" reproduces exactly;
   **"74 at d=3" does not reproduce** on the rebuilt grid.

   **`cv_tol` stays at `1e-4`, overturning DESIGN 5.1's recommendation of 0.01
   — which I had pushed for.** 0.01 looks free in the sparse regime, but on
   the current grids it lands further from the achievable fit on every
   molecule. Measured as the shipped fit on the full grid over five CV seeds,
   it costs **+0.017** (glycol) and **+0.218** (acetanilide, 0.000-0.352
   depending on the CV seed), and +0.002 to +0.062 on the development
   molecules. On held-out nodes at the largest sampled `N` the comparison is
   mixed: `1e-4` is better in 17 of 28 cells, equal in 3 and worse in 8, at one CV seed. `cv_tol`
   thresholds *cross-validated improvement*, not physical accuracy. The
   full-grid cost of `cv_tol = 0.05` is +0.092 (butanol) and +0.103 (ccssco).
   (Re-measured on the current grids, 2026-12-10:
   `remeasure_cvtol_floors.json`, `remeasure_item8_defaults.json`.)

   *(Until 2026-12-10 this read: worse on held-out nodes in 26 of 28 cells,
   +0.054 (glycol) and +0.356 (acetanilide) on the full-grid `shared` fit,
   discarding 35-73% of the selected terms, and "0.05 costs 0.10-0.22 in
   shared mode" confirmed as +0.177 butanol / +0.182 ccssco; all measured on
   the multi-start grids of 2026-11-24. It concluded that the terms `1e-4`
   admits "generalise". At 17 of 28 the held-out evidence for that is mixed,
   and the case for `1e-4` now rests on the full-grid fit.)*

   > **This claim was published as a cost "on the achievable floor" and that
   > label was wrong**; the numbers are right and reproduce exactly. A
   > `cv_tol` is a *model-selection* tolerance, and the floor — now the basis
   > minimum — has no model selection, so `cv_tol` cannot move it at all:
   > measured identically to six decimals at `1e-4`, `0.01` and `0.05` on all
   > four molecules. What the measurement actually shows is the **gap to the
   > floor widening**: +0.0543 (glycol) and +0.3560 (acetanilide) further from
   > the bound at `0.01`. Same evidence, same conclusion, correctly named — and
   > it is now a gap to something achievable, which it was not before.
   > *(Re-measured 2026-12-10: +0.017 (glycol) and +0.218 (acetanilide;
   > paired medians over `random_state` 0-4) further from the shipped `1e-4`
   > full-grid fit at `0.01`.)*
11. **The MD population check ran and split in two**: the ensemble question is
   answered favourably (§1a, JS divergence 0.1718 -> 0.0226 bits) but **on
   exact Boltzmann populations, not on trajectories**, because the exported
   `shared` force field is not integrable (§0). So the method improves a
   *population* derived from the energy surface; it has **not** been shown to
   improve a property obtained by actually running dynamics. Its agent was
   stopped before reporting, so that fragment has not had a hand-back review.

   > *2026-12-10:* since 2026-11-25 `shared` ships with an automatically
   > selected ridge, and that export integrates (§0). What is still not
   > measured is a *population* taken from trajectories of the shipped export:
   > the MD work after 2026-11-25 measured stability and temperature only
   > (item 9b/9c, `branch_consistent_eref.md` §9), and its thermal-fidelity
   > verdicts at 0.5 ps were retracted (§-1).
12. **A probable ~27x unit bug in v1's AIMNet2 path** (`_calc_aimnet2` applies
    `HARTREE_TO_KCAL` to an eV-valued `atoms.get_potential_energy()`), found by
    code reading across all four backends and **not executable here** for want
    of a model file. Worth checking before trusting any v1 AIMNet2 number.
