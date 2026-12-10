# Branch-consistent reference side, MM re-run and multi-start `E_GAFF2` (2026-12-09 / 2026-12-10)

## 1. Summary

**This is the fourth change to the floors.** The first three were:

1. the floor definition (2026-12-06, `DESIGN 3.2a`);
2. the A-P1 sidecar definition (2026-12-08, `reports/changes/ap1_sidecar.md`);
3. the branch-consistent `E_MM` (2026-12-09, `reports/changes/branch_consistent_emm.md`).

On 2026-12-09 the owner decided to **regenerate the reference side of all
seven grids with the same branch-consistency fix**. The production
`mm_starts` default stays `"single"` for 0.1.0 and was not touched. No
production code changed.

Three things moved in the grids, in this order. Each has its own section:

1. **The reference side** (`E_ref`, its angles and `geom_ref`). At every node,
   `E_ref` is now the lowest constrained ANI-2x minimum found from:
   - the node's own `geom_ref`;
   - its `geom_mm`;
   - every grid neighbour's `geom_ref`.

   The search is swept to a fixed point (§2).
2. **The MM side, re-run.** `geom_ref` seeds the MM sweep, so the MM sweep of
   the third change was re-run to its fixed point on the new geometries. It
   moved nothing (§3).
3. **`E_GAFF2`.** It was recomputed with the same multi-start policy as
   `E_MM`, from exactly `E_MM`'s starts, so the fit is compared with GAFF2 on
   equal terms. The GAFF2 geometries are now stored as `geom_gaff2` (§4).

A fourth thing moved under every re-derived number, and it is not part of
this change. `audit` was merged twice while this change ran:

- 8ad4278, the CLI floor;
- f9c0b86, the CV folds keyed on the points (`reports/changes/row_order_invariance.md`).

So every production RMSE below uses the keyed folds. Each is given with its
range over `random_state` 0-4 (§5). Wherever a number moved because of the
keyed folds and not because of the grids, this fragment says so. On butane,
whose grid did not change at all, that is the only cause.

`mm_mode` is still `"relaxed"`. As in the third change, this fix corrects the
optimiser, not the definition. A relaxed scan's energy at a node is meant to
be the **lowest** minimum at the node's target angles. On five of the seven
grids the reference side was not.

**In one paragraph.** 1,043 of 8,766 reference nodes were off the lowest
branch, by up to 9.76 kcal/mol. The mirror-symmetry guard could see almost
none of them. With them fixed:

- every grid passes the mirror guard on `E_ref` (the three acetanilide grids
  failed it before);
- the two independently built 24° grids agree to 0.0003 kcal/mol RMS, where
  they disagreed by 0.650;
- the acetanilide floors fall by 0.20-0.44 kcal/mol (30°: 0.6564 → 0.2917).

ccssco's floor falls only 0.020 (1.0258 → 1.0055), even though 860 of its
nodes moved: it is limited by its basis. The GAFF2 baseline had the same
defect as the MM side on four grids, so several "improvements over GAFF2"
were overstated and are now smaller (§11). The MD story of item 9c changed
direction for the fourth time (§9). Several earlier findings did not survive,
and §11 lists them.

## 2. The reference side, made branch-consistent on all seven grids

**What was wrong.** Each node's `E_ref` came only from the starts that node
was given:

- the generator's multi-start selection, which keeps the lowest of `n_starts`
  constrained minima (§6);
- for the development grids, the rebuild's own starts.

A coordinate that nothing drives can have several constrained ANI-2x minima
at the same target angles. A node could therefore keep a higher minimum than
one its own neighbour had found. Part C of the third change measured this on
two grids (`reports/data/reference_branch_check.json`). This change fixes it
on all seven.

**The fix** is `benchmarks/ground_truth/branch_consistent_eref.py --side ref`.
It is the Part C machinery (`reference_branch_check._Worker`) with a writer.

- At every node, the grid's own constrained optimisation is re-run from:
  - the node's own `geom_ref` (the control);
  - its `geom_mm`;
  - the `geom_ref` of each grid neighbour, using periodic lattice adjacency
    along every driven dihedral.
- The run uses `ReferenceOptimizer` with the settings in `meta["reference"]`:
  - ANI-2x, CPU, float64;
  - `fmax` 0.01 eV/Å, 500 steps;
  - `FixInternals` on every driven dihedral;
  - LBFGS on the development grids, BFGS on the unseen ones.
- Each start is first put exactly on target with `SetDihedralDeg`.
- `FixInternals` holds the driven angles exactly, so the objective is `E_ref`
  itself.
- Jacobi sweeps run to a fixed point. A node is replaced only where the best
  candidate beats the committed `E_ref` by more than **0.01 kcal/mol**.

**Why 0.01 and not the MM side's 1e-3.** This is a choice, and it was
measured before any grid was written:

- ANI-2x is converged only to `fmax` = 0.01 eV/Å, so two starts that end in
  the same basin stop slightly apart.
- Butane has no non-driven rotamer, so no start can change its branch. Yet at
  1e-3, **23 of its 36 nodes "improve"** in sweep 1, all by 0.0010-0.0084.
  Writing them takes butane's `E_ref` mirror violation from 7.7e-7 to 3.0e-4,
  so it makes the surface *less* consistent.
- At 0.01, no butane node moves.

The choice leaves something behind. On acetanilide, 45 nodes improve by
between 1e-3 and 1e-2 and are not written. Each record keeps the sweep-1
counts at every threshold from 1e-4 to 5, so the choice can be redone without
a rerun.

| grid | nodes replaced | sweeps | wall | improvement median / p95 / max (kcal/mol) | `E_ref` mirror RMS before → after | restart control max | candidates failed |
|---|---|---|---|---|---|---|---|
| butane | 0 / 36 | 1 | 9 s | — | 0.0000 → 0.0000 | 4.2e-8 | 0 |
| butanol | 1 / 576 | 2 | 310 s | 0.128 / 0.128 / 0.128 | 0.0075 → 0.0001 | 7.0e-8 | 0 |
| acetanilide | 42 / 144 | 2 | 227 s | 0.138 / 3.343 / 5.490 | 0.4805 → 0.0006 | 1.1e-7 | 0 |
| acetanilide24 | 71 / 225 | 3 | 350 s | 0.127 / 3.316 / 9.755 | 1.0049 → 0.0006 | 1.1e-7 | 0 |
| acetanilide24s8 | 69 / 225 | 3 | 335 s | 0.122 / 2.802 / 4.128 | 0.4006 → 0.0006 | 1.1e-7 | 0 |
| glycol | 0 / 1728 | 1 | 728 s | — | 0.0001 → 0.0001 | 5.2e-8 | 0 |
| ccssco | 860 / 5832 | 5 (632 / 196 / 46 / 2 / 0) | 66,195 s | 0.272 / 0.791 / 4.056 | 0.1248 → 0.0006 | **9.4e-5** | **16** |

Every replacement is downward; no node went up. Records:

- `reports/data/branch_consistent_eref.json`;
- the grid's `meta["branch_consistent_eref"]`;
- the replaced reference side, at `superseded/pre_eref_fix/<name>_ref_side.npz`
  (`branch_consistent_eref.superseded_path(name, "ref")`).

`load_superseded_state(name, "pre_eref_fix", ...)` rebuilds the full
2026-12-09 grid from the archive. The tests use it to keep every 2026-12-09
pin checkable.

**Which start won.**

| grid | from `geom_mm` | from a neighbour's `geom_ref` |
|---|---|---|
| acetanilide | 14 | 28 |
| acetanilide24 | 17 | 54 |
| acetanilide24s8 | 16 | 53 |
| ccssco | 28 | 832 |

On butanol the one replaced node was won by `geom_mm`. The node's own
`geom_ref` never won anywhere, which is the control.

**The control.** On every grid but ccssco, each node's own `geom_ref` gives
back its own committed `E_ref` to < 2e-7 kcal/mol. A lower candidate is
therefore a different minimum, not the same optimisation run again.

ccssco is worse on both columns:

- **Restart control.** One node of 5832 restarts 9.4e-5 kcal/mol away from
  itself. The p95 is still < 1e-7.
- **Failed candidates.** 16 candidates failed in sweep 1 with
  `ref_constraint_shake_failed`: `FixInternals` could not hold the target
  from that start. They cannot win, so at those nodes the minimum is over
  fewer starts.

`tests/test_branch_consistent_eref.py` pins the outlier bound at 1e-4 and the
16 failures.

**What changed geometrically.** On acetanilide no RDKit rotamer is
non-driven, and the corrections are not small ones. At (120, 120), corrected
by 5.49 kcal/mol, two hidden coordinates switched branch:

- the acetyl methyl rotated about 60° (H–C–C=O −68° → −133°);
- the amide N–H moved to the other face of the twisted amide (C–C–N–H −120°
  → −12°, O=C–N–H 56° → 172°).

Neither coordinate is in `nondriven_rotamer_torsions`, so neither the rotamer
count nor DESIGN 4.1's `recommended_n_starts` can see it. Kabsch RMSD old → new:

- 0.04-0.81 Å on acetanilide;
- 0.04-0.89 Å on the 24° grids;
- median 0.95 Å and max 1.26 Å on ccssco, where 628 of the 860 replaced
  nodes changed a non-driven rotamer by more than 60°.

**The mirror test saw almost none of it.** On an achiral molecule
`E(phi) = E(-phi)`, and the guard checks exactly that. Most corrected nodes
had a mirror partner that was wrong **by the same amount**, so the pair
agreed before the fix:

| grid | corrected | mirror pair corrected equally (invisible) | visible to the mirror test | own mirror (invisible) |
|---|---|---|---|---|
| acetanilide | 42 | **38** (max 5.490) | 2 (max 3.121) | 2 |
| acetanilide24 | 71 | **64** (max 3.831) | 6 (max 9.755) | 1 |
| acetanilide24s8 | 69 | **66** (max 3.830) | 2 (max 4.128) | 1 |
| ccssco | 860 | **806** | 52 | 2 |

So the "2 defective nodes of 144" of item 7 were **2 of 42**. The two largest
corrections, 5.49 kcal/mol at (±120, ±120), were a mirror pair in which both
members were wrong. `md_extension.NOISE_FLOORS` already warned about this
blind spot ("says nothing about error that is itself mirror-symmetric"), and
it held the largest error in the project.

**And 8 starts did not fix it.** Item 9c's follow-up reported that
`n_starts = 8` "more than halves" the 24° grid's mirror violation (1.0049 →
0.4006, 5 → 2 defective nodes). That is true of the visible part. The number
of nodes off the lowest branch is **71 at 4 starts and 69 at 8**.

**The two 24° grids now agree.** `acetanilide24` and `acetanilide24s8` are the
same molecule on the same lattice, built by separate CLI runs at 4 and 8
starts. Before the fix their `E_ref` disagreed by **0.650 kcal/mol RMS**.
After it they agree to **0.0003**. This is the strongest single piece of
evidence that the new `E_ref` is the lowest branch rather than another
arbitrary one: two independent searches reached the same surface.

## 3. The MM side, re-run to its fixed point on the new geometries

The third change's MM sweep seeds every node from its own `geom_ref`, and §2
replaced `geom_ref` at the corrected nodes. So the MM fixed point of the
third change was no longer guaranteed, and the sweep was re-run unchanged:

- `branch_consistent_emm.py`, same seeds, same 1e-3 tolerance, CPU;
- with a new `--superseded-tag pre_eref_fix`.

The MM side it replaced went to `superseded/pre_eref_fix/<name>_mm_side.npz`,
leaving the first archive, `superseded/pre_branch_fix/`, untouched. Records:

- `reports/data/branch_consistent_emm_after_eref.json`;
- the grid's `meta`, as `branch_consistent_emm_pre_eref_fix`.

**It moved 0 nodes on every grid.** A separate verification sweep found 0
improvable nodes on every grid (`branch_consistent_emm_verify.json`,
regenerated). The type-level sidecars were rebuilt (`type_level_emm.py`,
CPU). Where they came back identical apart from `wall_time`, the committed
file was kept (ccssco).

## 4. `E_GAFF2`, recomputed with `E_MM`'s multi-start policy

**What was wrong.** On every grid the GAFF2 column was one restrained
default-GAFF2 minimisation per node, from one start:

- on the development grids, the generator's geometry, which was never stored;
- on the unseen grids, the build-time `geom_mm`.

The third change made `E_MM` the lowest restrained minimum over many starts.
It did not do the same for the GAFF2 baseline. So "fit vs GAFF2" compared a
branch-consistent `delta` with a GAFF2 column that still made a single-start
branch choice. The third change flagged this as open.

**The fix** is `branch_consistent_eref.py --side gaff2`. It runs the grid's
own GAFF2 protocol with the GAFF2 torsions intact:

- development grids: `generate.OpenMMEngine("default")`;
- unseen grids: `mm.RestrainedMinimizer(zero_driven=False)`.

Both use k = 1000 kJ/mol, on CPU. The run keeps the **lowest restrained
objective** (`E_GAFF2` + penalty) among candidates within 1° of target.

- **The seeds are exactly `E_MM`'s:** the node's `geom_mm`, its `geom_ref` and
  every grid neighbour's `geom_mm`.
- Sweep 0 adds the node's pre-branch-fix `geom_mm`. The unseen grids' column
  was computed from it, and it was `E_MM`'s own seed in the third change.
- Jacobi sweeps then add each neighbour's GAFF2 geometry, until nothing moves
  by more than 1e-3.
- No GAFF2 geometry was ever stored, so sweep 0 **recomputes the whole
  column**. The geometries are now stored as `geom_gaff2` in
  `<name>_geoms.npz`, so the column can be reproduced and the fixed point
  re-checked.

Production's `mm_starts = "all_available"` (merged from `audit` at 8ad4278)
applies the same rule per point: `E_GAFF2` from exactly `E_MM`'s starts, with
the lowest restrained objective.

**The first seed set lacked the neighbours' `geom_mm`.** Five grids were
written with that seed set before the coordinator restated the rule. Those
writes were undone exactly:

1. The archived GAFF2 side was put back and checked against git `e66aab1`.
2. `geom_gaff2` and the archive were removed.
3. Every grid was rerun with the full seed set.

The two seed sets reach the same fixed point:

- the same nodes move on every grid;
- every baseline agrees to ≤ 1.6e-4 kcal/mol (butanol 0.71265 / 0.71264,
  acetanilide24 1.66121 / 1.66118).

The rerun is what is committed. The first run's record is not.

| grid | nodes moved | improvement median / p95 / max (kcal/mol) | `E_GAFF2` mirror RMS before → after | GAFF2 baseline at e66aab1 → after §2 → now |
|---|---|---|---|---|
| butane | 0 / 36 | — | 0.0009 → 0.0001 | 0.0693 → 0.0693 → **0.0697** |
| butanol | 244 / 576 | 0.145 / 0.591 / 1.005 | 0.0013 → 0.0003 | 0.7615 → 0.7616 → **0.7126** |
| acetanilide | 2 / 144 | 0.091 / 0.091 / 0.091 | 0.0013 → 0.0007 | 1.9104 → 1.5530 → **1.5534** |
| acetanilide24 | 26 / 225 | 5.455 / 6.469 / 6.477 | 0.0015 → 0.0007 | 2.7501 → 2.3806 → **1.6612** |
| acetanilide24s8 | 26 / 225 | 5.455 / 6.469 / 6.477 | 0.0015 → 0.0010 | 2.6294 → 2.3804 → **1.6611** |
| glycol | 0 / 1728 | — | 0.0003 → 0.0003 | 1.1635 → 1.1635 → **1.1635** |
| ccssco | 1406 / 5832 | 3.125 / 4.791 / 4.990 | **0.5456 → 0.0007** | 2.6769 → 2.6545 → **2.2917** |

The baseline is the RMSE of `E_ref − E_GAFF2`, so it moves with both columns.
The middle value isolates §2: on acetanilide almost the whole move
(1.9104 → 1.5530) is the reference side, not GAFF2.

**What it found.**

- **butanol.** The GAFF2 column had the same defect `E_MM` had: 244 nodes,
  240 of them with the hydroxyl rotamer on another branch (> 60°). The third
  change moved 254 `E_MM` nodes on this grid.
- **ccssco.** 1406 nodes, median 3.13 kcal/mol, and the GAFF2 column's mirror
  violation was 0.5456 (now 0.0007). It was the most branch-inconsistent
  column in the project, and nothing checked it.
- **The two 24° acetanilide grids.** Their GAFF2 columns were off by
  **5.45 kcal/mol median, 6.48 max**, at the same 26 of 225 nodes on both
  grids. That is why their GAFF2 baselines read 2.38 against 1.55 at 30°.
  After the fix they read 1.661, beside 1.553 at 30°.
- **butane and glycol: nothing moved.** The butane column still changed
  below the tolerance, because it was recomputed whole. Its baseline moved
  0.0693 → 0.0697. That is a convergence-level shift, not a branch. It is
  reported here because `ground-truth --list` prints it.

**What this does to the comparison.** Every "improvement over GAFF2" in this
project is `baseline − fit`. Where the GAFF2 column was too high, the
improvement was **overstated**. The GAFF2 column's share of each baseline
(after §2 → now) was:

- 0.049 on butanol;
- 0.36 on ccssco;
- 0.72 on the 24° acetanilides.

That is a claim getting worse, and §11 lists it.

## 5. Floors and production fits

Measured by `benchmarks/validation/branch_consistent_eref_floors.py` on three
stages: the grids at e66aab1, the reference fix alone, and the committed
grids. Record: `reports/data/branch_consistent_eref_floors.json`. The MM
re-run and `E_GAFF2` moved no floor. All of the movement below comes from the
reference fix.

**The published floor** (`shared` basis minimum, DESIGN 3.2a):

| grid | e66aab1 | now | `nominal` basis minimum, e66aab1 → now |
|---|---|---|---|
| butane | 0.0039 | 0.0039 | unchanged |
| butanol | 0.1877 | **0.1872** | unchanged at 4 decimals |
| ccssco | 1.0258 | **1.0055** | 1.2376 → 1.2129 |
| acetanilide | 0.6564 | **0.2917** | 1.6056 → 1.2456 |
| acetanilide24 | 0.8345 | **0.3902** | 1.7325 → 1.3203 |
| acetanilide24s8 | 0.5905 | **0.3907** | 1.5736 → 1.3203 |
| glycol | 0.5991 | 0.5991 | unchanged |

The two 24° grids now have the same floor to 5e-4 and the same `nominal`
floor to 4 decimals. Before, they differed by 0.24 and 0.16.

**The production fit** (`FitSettings()`, ridge on, the greedy search, so the
number depends on the CV folds). Each row shows four values:

- the value published at e66aab1, under the positional folds;
- the same e66aab1 grid under the keyed folds, which is the audit merge alone;
- the committed grid at `random_state` 0;
- the range over `random_state` 0-4 on the committed grid.

| grid | published (e66aab1, positional) | e66aab1, keyed | **now, seed 0** | `random_state` 0-4 |
|---|---|---|---|---|
| butane | 0.0154 | 0.0168 | **0.0168** | 0.0153-0.0168 (seed 0 is the worst) |
| butanol | 0.2268 | 0.2270 | **0.2265** | 0.2255-0.2326 |
| ccssco | 1.0664 | 1.0666 | **1.0439** | 1.0439-1.0443 |
| acetanilide | 0.8524 | 0.8416 | **0.4354** | 0.3413-0.5537 (seed 0 ranks 2nd) |
| acetanilide24 | 1.0009 | 1.1203 | **0.6404** | 0.5610-0.6619 |
| acetanilide24s8 | 0.7412 | 0.9549 | **0.6605** | 0.5175-0.6605 (seed 0 is the worst) |
| glycol | 0.6916 | 0.6914 | **0.6914** | 0.6914-0.6923 |

**Read the last column before comparing two rows.** On acetanilide the seed
alone moves the shipped RMSE by 0.21 kcal/mol. That is half the value, and
larger than most differences this project has reported between
configurations. The keyed folds removed the row-order lottery, not the
dependence on which folds are drawn (§8). On acetanilide24 the audit merge
alone moved the shipped value +0.12 and the reference fix then moved it
-0.48.

**The unregularised greedy fit** (what `forcefield.reference_fit` exports,
and what item 9 runs dynamics with), at seed 0: butane 0.0168, butanol
0.2092, ccssco 1.0076, acetanilide 0.4215, acetanilide24 0.4523,
acetanilide24s8 0.4243, glycol 0.6432.

## 6. Production's reference relaxation: lowest of its own starts, never of its neighbours'

The brief asked whether production's reference relaxation already picks the
lowest of its `n_starts` at each point. I checked the code and changed
nothing in production.

**Yes, per point.** With the default `--conformer-strategy multistart`,
`conformers.make_geometry_source` (`conformers.py` lines 2036-2135) builds a
`MultiStartGenerator`:

- `n_starts = 4` (`--n-starts`, default 4), plus a warm-start member where
  one applies;
- its `scorer` is `refopt.score`, where `refopt` is the process-wide
  `shared_reference_optimizer`.

From there:

1. `ReferenceOptimizer.score` runs the **full constrained ANI-2x
   optimisation** from each candidate start and returns its `E_ref`. A failed
   start scores `None` and cannot win.
2. `MultiStartGenerator.generate` sorts the usable candidates by that score
   and returns the **start geometry** of the lowest.
3. `driver.PointComputer.compute` calls `reference.optimize(target,
   positions)` on that start.
4. The reference stage factory (`reference.make_reference_engine`) returns
   the same shared optimizer, so the call is a memo hit on
   `(target, positions)`. Its `cache_size` is `max(8, 2 * n_starts)`.

So the stored `E_ref` is exactly the lowest of the `n_starts` constrained
minima, and `meta["gen_branch_gap"]` records the gap to the runner-up.

**It is not branch-consistent across the grid, and it cannot be from inside
one point.** Each point sees only its own starts: fresh ETKDG seeds, with a
preset of every non-driven rotamer. It never sees a neighbour's relaxed
geometry.

The four unseen grids were built through the shipped CLI, so their reference
sides *are* this production policy, at `n_starts = 4` (8 for
`acetanilide24s8`). §2 shows what that leaves behind:

- acetanilide: 42 of 144 nodes, up to 5.49 kcal/mol;
- acetanilide24: 71 of 225 nodes, up to 9.76 kcal/mol;
- acetanilide24s8: 69 of 225 nodes, up to 4.13 kcal/mol.

Two other strategies do less:

- With `--conformer-strategy single`, `n_starts` is forced to 1 and nothing is
  selected.
- With `warm`, the start is the MM warm start alone.

The production MM side is unchanged. `mm_starts` stays `"single"` for 0.1.0,
as the owner decided.

## 7. The noise floors and the mirror records

`NOISE_FLOORS` in `md_extension.py` quotes the mirror violation of
`delta = e_ref - e_mm`, the quantity the fit sees. That violation fell on
every grid the fix moved:

| grid | `delta` mirror RMS | `do_not_resolve_below_kcal` |
|---|---|---|
| ccssco | 0.1249 → **0.0021** | 0.12 → **0.05** |
| acetanilide | 0.4872 → **0.0008** | 0.5 → **0.05** |
| acetanilide24 | 1.0071 → **0.0009** | 1.0 → **0.05** |
| acetanilide24s8 | 0.4015 → **0.0009** | 0.4 → **0.05** |
| glycol | 0.0002 (unchanged) | 0.05 (unchanged) |

Every floor is now the 0.05 minimum. That is not because the error is now
below 0.05. The mirror test cannot certify anything below it: on acetanilide
38 of the 42 replaced nodes had a mirror partner wrong by the same amount
(§2).

- `reports/data/mirror_by_surface.json` is regenerated. The 2026-12-09 state
  is kept in `mirror_by_surface_pre_eref_fix.json` (`--state pre_eref_fix`),
  which reproduces the old record to 4 decimals.
- Finding 9 (geometry rotamers failing the mirror test) is now 2 on both
  sides of ccssco: `geom_ref` 92 → 2, the same as `geom_mm`.

## 8. The lottery, the floor definition and the other floor dependents

**The lottery is gone from the shipped code.** Since audit f9c0b86 the CV
folds are keyed on the points, so permuting the rows changes nothing.
`floor_lottery.json` (keyed) records a permuted spread of 0 on every grid.

The lottery is still measured, on purpose and labelled, under the positional
folds used until 2026-12-10, in `floor_lottery_positional_folds.json`. On the
current grids:

| grid | published (positional) | basis minimum | spread over 50 orders | published percentile |
|---|---|---|---|---|
| acetanilide | 0.3174 | 0.2917 | **0.4577** (sd 0.1004) | 16 |
| butane | 0.0154 | 0.0039 | 0.0066 | 48 |
| butanol | 0.2081 | 0.1872 | 0.0353 | 42 |
| ccssco | 1.0076 | 1.0055 | 0.0005 | 28 |
| glycol | 0.6545 | 0.5991 | 0.0152 | 76 |

`floor_lottery_pre_eref_fix.json` is the 2026-12-09 record, byte-identical,
so every 2026-12-09 pin stays checkable.

**What the keyed folds did not remove is the seed.** The greedy value still
depends on `random_state`. On acetanilide the greedy value spreads 0.1161 over
seeds 0-4 and the production fit spreads 0.2124 (§5). Finding 21 (ridged −
published, keyed): acetanilide 0.0027 → 0.0139, butanol 0.0181 → 0.0173,
ccssco 0.0369 → 0.0363, glycol 0.0371 → 0.0481.

**Other floor dependents, regenerated:**

- `floor_definition.json`:
  - the basis minima of §5;
  - `row_order.greedy`, whose spread is now 0 everywhere;
  - two new blocks for the contrasts that remain: `greedy_positional_folds`
    and `greedy_by_seed`.
- `d3_learning_curve.json`: the ccssco floor 1.0258 → 1.0055. The first
  budget within 0.1 of it moved 480 → 360. That crossing is marginal: the
  gap is +0.0994, inside the 0.1 by 6e-4. At N = 480, `rmse_best` went
  1.1124 → 1.0873.
- `unseen_grid_checks.json` (`check_grid.py --molecule all`; the 2026-11-26
  record is `unseen_grid_checks_pre_branch_fix.json`):
  - no acetanilide grid has a discordant mirror pair any more (2 / 5 / 2 →
    0 / 0 / 0);
  - `shared_consistent` is the basis minimum.
- `floor_dependents.json`: the reflection repair and the drop-defective
  sensitivity are both exactly 0 on all three acetanilide grids. At e66aab1
  they were +0.0104 / −0.7% (30°), −0.2580 / −32.1% (24°) and −0.0128 /
  −3.1% (24°, 8 starts). `floor_dependents.py` now records the floor itself
  when there is no defective node, instead of raising `KeyError`.
- `shared_metric_{butane,butanol,ccssco}.json`: ccssco's out-of-sample
  surrogate error falls (RMS 0.711 → 0.696 at seed 0). butane moves only by
  round-off.

## 9. The MD/export cluster, regenerated whole at 7/6

The coordinator asked for the cluster to be "regenerated whole, at 7/6". It
ran in one pass (commit 71d404a) on the committed grids:

- at the shipped `DEFAULT_PK_DECIMALS` / `DEFAULT_PHASE_DECIMALS` = 7 / 6;
- under the keyed CV folds, at `random_state` 0;
- on CPU, `OMP_NUM_THREADS=1` per worker, at most 6 processes.

It wrote:

- all 16 frcmods in `benchmarks/md_populations/exported/`;
- `md_populations_{butane,butanol,ccssco}_{forces,stability}.json`;
- `item9b_md_*` (4), `item9c_*` (3), `item9d_*` (3), `item9e_*` (1);
- `auto_ridge_table.json`, `cancellation_table.json`,
  `export_faithfulness.json` and `cancellation_invariance.json`.

`butane_fitted_nominal.frcmod` came out byte-identical. The commands are in
§14.

**Two causes are mixed in this cluster, and only one of them was split.**
Every fit in it moved for two reasons:

- the grids, which is this change;
- the keyed folds, which is audit f9c0b86.

The split was measured only where a test needed it:

- **butane's cancellation row**: the butane grid did not change, so the keyed
  folds are the whole cause. Positional folds reproduce the old row exactly.
- **the butanol shared row**: positional folds on the current grid give
  38829.620 / 3925.42 / 986.87, the old cond with the new grid's amplitudes.

Everywhere else the two causes are reported together.

**The GAFF2 MD legs did not move.** The GAFF2 force field does not depend on
the grid, and every GAFF2 trajectory reproduces to the last digit. Only the
GAFF2 *baseline RMSE* moved, by §4.

### 9a. Item 9b, the four-molecule table

Columns: RMSE / cancellation ratio / λ / L-BFGS bond strain / sustained 300 K
mean / max (0.5 ps equilibration, single replica). Each cell is old → new.

| molecule | leg | RMSE | ratio | λ | strain | sustained mean / max |
|---|---|---|---|---|---|---|
| 1-butanol | GAFF2 | 0.7615 → **0.7126** | - | - | 1.0000 | 323.4 / 547.3 (unchanged) |
| | raw | 0.2087 → 0.2092 | 590 → **570** | 0 | **1.354 → 1.0002** | blew up → **blew up** |
| | + ridge | 0.2268 → 0.2265 | 8.54 → 8.50 | 1e-5 | 1.0024 | 299.9 / 664.6 → 294.6 / 532.1 |
| ccssco | GAFF2 | 2.6769 → **2.2917** | - | - | 1.0000 | 312.6 / 591.2 (unchanged) |
| | raw | 1.0295 → **1.0076** | 13.74 → 13.58 | 0 | 1.0373 → 1.0375 | 303.7 / 458.4 → 318.5 / 533.8 |
| | + ridge | 1.0664 → **1.0439** | 8.63 → 8.52 | 1e-4 | 1.0009 → 1.0008 | 283.0 / 444.2 → 291.1 / 440.8 |
| glycol | GAFF2 | 1.1635 | - | - | 1.0000 | 289.6 / 510.9 (unchanged) |
| | raw | 0.6545 → **0.6432** | 1068 → **810** | 0 | 1.0000 → 1.0014 | blew up → **blew up** |
| | + ridge | 0.6916 → 0.6914 | 2.65 → 2.86 | **1e-6 → 1e-5** | 1.0000 | 301.8 / 622.9 → 287.5 / 464.1 |
| acetanilide | GAFF2 | 1.9104 → **1.5534** | - | - | 1.0000 | 305.1 / 486.6 (unchanged) |
| | raw | 0.8498 → **0.4215** | 10.82 → 12.48 | 0 | 1.0039 → 1.0002 | 322.1 / 777.7 → 311.9 / 824.5 |
| | + ridge | 0.8524 → **0.4354** | 9.57 → 9.90 | 1e-5 | 1.0070 → 1.0002 | 309.5 / 793.0 → **330.9 / 871.8** |

Every verdict is the same as before: the two raw `shared` fits with ratios in
the hundreds still blow up, and every other leg integrates and stays inside
the 15% band.

**1-butanol raw no longer breaks a bond, and still blows up.**

- Its L-BFGS probe now converges, with the molecule intact: strain 1.354 →
  1.0002, 500 → 12 steps.
- Its ladder still fails at every target. At 1 K it reaches 2.6e8 K, where it
  reached 1.4e10 K.

So the bond-breaking was a property of the old fit. The blow-up does not
depend on it: it is the 570x cancellation.

### 9b. Item 9c: 24° against 30°, which changed direction for the fourth time

**Read this subsection with SUMMARY §-1 in mind.** Every number here uses
the published 0.5 ps equilibration. SUMMARY §-1 retracted that protocol as a
thermal-fidelity verdict. These numbers are re-pinned because tests pin them,
not because they are findings. §9c gives the 5 ps numbers that are.

48 paired replicas, sustained 10 ps at 300 K, mean ± sd (outside the 15%
band). Each cell is old → new:

| leg | 30° | 24° / 4 starts | 24° / 8 starts |
|---|---|---|---|
| GAFF2 | 288.0 ± 19.1 (1) | 288.0 ± 19.1 (1) | 289.1 ± 19.3 (1) |
| ridged | 316.3 ± 19.1 (4) → **325.8 ± 15.8 (2)** | 327.9 ± 16.6 (5) → **295.3 ± 18.0 (1)** | 296.9 ± 18.3 (1) → **306.3 ± 14.0 (1)** |
| raw | 330.1 ± 17.0 (8) → 332.1 ± 17.8 (10) | 368.0 ± 20.1 (40) → 365.9 ± 23.8 (39) | 314.9 ± 34.7 (5) → 322.3 ± 14.3 (5) |

Paired differences:

- ridged 24° − 30°: **+11.6 K (t +3.65) → −30.5 K (t −8.76)**. On 2026-12-09
  the 24° ridged leg was hotter; it is now cooler, and resolved;
- raw 24° − 30°: +37.9 (t +10.86) → +33.9 (t +8.39);
- ridged 24°/8 − GAFF2: +7.8 (t 2.08) → **+17.1 (t 4.88)**.

**The 30° alias disappeared with the reference error.**

- The 30° export's aliased content `PK·|sin PHASE|` went 0.2805 → **0.0005**
  (raw) and 0.2869 → **0.0041** (ridged).
- Its `n = 6` terms went from 3 to 1 (sum 3.136 → 1.012, on-axis at 0.23°).

So on the branch-consistent 30° grid the fit puts almost nothing on the
unidentifiable direction. The alias that §3.8b/c of DESIGN measured is
consistent with fitting a reference that was off its branch at 42 nodes,
38 of them in mirror pairs. That inference was **not separately measured**:
the keyed folds also changed the term search.

Two things follow:

- The 24° ridged leg is now 30 K cooler than the 30° one at 0.5 ps, but this
  can no longer be credited to the alias: the alias is now negligible at 30°
  too. Test renamed
  `test_the_alias_is_negligible_on_every_shipped_export`.
- The de-alias probe now runs **cooler** than the sustained run (287.0
  against 330.9 K). It was hotter before (366.5 against 309.5). That
  comparison was never like-for-like:
  - the probe's ladder uses `ladder_settings`' default equilibration;
  - the record's sustained run uses 0.5 ps, and the record's own 0.5 ps
    ladder row reads 639.3 K.

  So neither the old "snapping makes it worse" reading nor its reversal is
  evidence.

**The 8-start grid lost its distinctions.** The 24°/4 and 24°/8 grids are now
the same surface (§2, 0.0003 RMS), so the 8-start legs no longer differ from
the 4-start legs in kind:

| | 24°/8 old → new | 24°/4 now | 30° now |
|---|---|---|---|
| cancellation ratio (ridged) | 8.77 → 9.17 | 5.99 | 9.90 |
| max \|PK\| (ridged) | 42.49 → 50.11 | 27.00 | 54.75 |
| max node force (ridged) | 0.795 → 1.932 | 0.244 | 3.242 |
| shipped RMSE, seed 0 | 0.7412 → 0.6605 | 0.6404 | 0.4354 |

DESIGN 3.8d's "neither half of the fix works alone" now holds only for the
raw leg (`test_the_recipe_needs_both_halves_only_for_the_raw_leg`). On the
ridged leg, 24°/4 and 24°/8 both beat 30°, and they differ from each other by
less than one standard error.

**Worst instantaneous excursion** (any replica), old → new:

- ridged 30° 793.0 → 871.8;
- ridged 24° 986.8 → **565.9**, now level with GAFF2's 567.9;
- raw 24° 1523.4 → 1441.1.

### 9c. The equilibration sweeps (items 9d, 9e): the 5 ps numbers

12 replicas each, paired against GAFF2 at the same equilibration; Δ in K
(t). Old → new.

| grid | leg | 0.5 ps | **5 ps** | 10 ps |
|---|---|---|---|---|
| 30° | raw | +39.1 (6.60) → +36.0 (6.16) | +6.5 (0.94) → **−7.5 (−1.05)** | +15.2 (1.88) → +2.7 (0.41) |
| | ridged | +31.8 (6.56) → +38.2 (12.58) | +1.0 (0.25) → **−2.5 (−0.41)** | +0.1 (0.01) → +7.8 (0.79) |
| 24°/4 | raw | +83.0 (17.64) → +86.0 (20.46) | +10.3 (1.63) → **+6.5 (1.51)** | +12.6 (1.51) → +6.0 (0.90) |
| | ridged | +42.2 (9.01) → +10.8 (1.91) | −2.6 (−0.41) → **−0.6 (−0.09)** | +0.2 (0.03) → +8.6 (1.50) |
| 24°/8 | raw | +19.7 (1.95) → +25.5 (4.82) | −1.1 (−0.23) → **−12.4 (−2.07)** | −0.8 (−0.17) → −1.0 (−0.17) |
| | ridged | +3.6 (0.48) → +12.2 (1.54) | −13.0 (−3.23) → **−8.6 (−1.16)** | −0.6 (−0.08) → −0.3 (−0.05) |

**At 5 ps nothing is resolved hotter than GAFF2, on any grid or leg, before
or after.** The one 5 ps contrast now resolved from zero is 24°/8 raw at
−12.4 K (t −2.07, 12 replicas). It is *colder* and well inside the band.
Before, the resolved one was 24°/8 ridged (−13.0, t −3.23). Out-of-band at
5 ps is 0 for every leg, before and after.

**At the 1 K target (item 9e, 30°)** the published 0.5 ps protocol now reads
**44.2 K** (raw) and **38.9 K** (ridged), where it read 41.9 and 28.1. At
5 ps all 12 replicas of both fitted legs are still outside the band (12 / 12,
where it was 12 / 11). At 10 ps every leg is at 1.0 K. So the "a 1 K target
needs ≥ 10 ps" finding stands, and the test is renamed
`..._reads_forty_four_kelvin_...`.

### 9d. The cancellation table and its invariance

`cancellation_table.json`: cond / sum|PK| / max|PK| / range / ratio, old → new.

| row | old | new |
|---|---|---|
| butane `shared` | 1.17e3 / 26.29 / 17.51 / 3.16 / 8.33 | **1.45e2 / 1.54 / 1.30 / 3.15 / 0.49** |
| 1-butanol `shared` | 3.88e4 / 3921.12 / 985.64 / 6.64 / 590 | 3.88e4 / 3770.14 / 946.90 / 6.62 / **570** |
| ccssco `shared` | 1.85e2 / 199.79 / 44.67 / 14.54 / 13.74 | 1.85e2 / 195.28 / 44.08 / 14.38 / **13.58** |
| ccssco `nominal` | 1.062 / 9.76 / 2.54 / 13.66 / 0.714 | 1.063 / 9.70 / 2.51 / 13.51 / 0.718 |
| butane / 1-butanol `nominal` ratio | 0.537 / 0.652 | 0.537 / 0.652 (butane unchanged; 1-butanol sum, max and range within 1.5e-3) |

The table no longer separates the two populations. The lowest `shared` ratio
(butane, 0.49) is now *below* the highest `nominal` one (ccssco, 0.72). So "the
table sets `cancellation_warn`" holds only for the two `shared` rows above
it: ccssco 13.6 and 1-butanol 570. The per-type range trap on butane
(35.01 against a total of 3.16) is gone (2.67 against 3.15).

`cancellation_invariance.json`:

- The node force **no longer separates the blow-ups**: the separation went
  1.0637 → 0.1914, and `blowup_perfectly_separated` went True → False. The
  reason is glycol raw, a blow-up whose recorded node force fell 63.1 → 6.9.
- The ratio gap between the worst integrable fit (19.8, acetanilide24 raw)
  and the mildest blow-up (570, 1-butanol raw) is **28.8x**, where it was 37x.

The ratio still separates the blow-ups; the force does not.

### 9e. Export faithfulness

`export_faithfulness.json`: the worst max |ΔE| of an export against its fit,
over every configuration.

- **At the shipped 7/6**: 1.0752e-05 → **1.6694e-06** (butanol raw). The
  margin to the 6e-05 claim went 4650x → **29951x**.
- **At 4 / 4** (the pre-2026-12-09 decimals): 7.6169e-04 → 9.4953e-04 (butanol
  raw again). The margin went 65.6x → 52.7x.
  - Butane now meets 6e-05 at 4 decimals (5.4957e-05).
  - "No configuration was faithful at four decimals" no longer holds. Test
    renamed `test_at_four_decimals_only_butane_now_meets_6e_05`.

The 2026-12-09 record is kept byte-identical as
`export_faithfulness_pre_eref_fix.json`, and every 2026-12-09 pin is still
asserted on it.

### 9f. The md_populations records (butane, 1-butanol, ccssco)

- **butane.** The keyed folds alone moved the fit, because the grid did not
  move. The torsion-only force RMS of the exported fit went 5.46 → 0.79
  kcal/mol/Å, and max |PK| 17.51 → 1.30. The ladder stays integrable.
- **1-butanol.** The raw fit's L-BFGS now converges, with the molecule intact
  (§9a). The ladder still blows up at every target. The nominal and ridged
  legs are unchanged in verdict.
- **ccssco.** Every leg moved by < 5% in force, and every verdict is
  unchanged.

## 10. Docs: what was edited, and what is proposed

### Edited (commit 8d661e4)

These are the test-pinned blocks the brief allowed.

- **`docs/quickstart.md`.**
  - The `--list` block: 0.0693 / 0.7615 / 2.6769 → **0.0697 / 0.7126 /
    2.2917**, with a "changed on 2026-11-24, and again on 2026-12-10" note.
  - The refit block:
    - training 0.2270 → **0.2265**;
    - CV 0.2467 → **0.2461**;
    - unridged CV 0.2300 → 0.2293;
    - GAFF2 0.7615 (+0.5345) → **0.7126 (+0.4862)**;
    - constant −146582.3346 → −146582.3393.
  - The provisional note under the refit block is replaced by "re-derived on
    2026-12-10". It gives the range over `random_state` 0-4: **0.2255-0.2326
    kcal/mol, 29-47 free parameters**. One seed keeps a 29-parameter model
    the ridge does not touch.
- **`docs/limitations.md`.**
  - The cancellation table (§9d), with a "Re-measured 2026-12-10" note.
  - The ridge-cost table, old → new:

    | grid | raw | ridged | λ | cost | floor | shipped / floor |
    |---|---|---|---|---|---|---|
    | 30° | 0.8498 → 0.4215 | 0.8524 → 0.4354 | 1e-5 | 1.00x → 1.03x | 0.6564 → 0.2917 | 1.30 → 1.49 |
    | 24°/4 | 0.9035 → 0.4523 | 1.0009 → 0.6404 | 1e-4 | 1.11x → **1.42x** | 0.8345 → 0.3902 | 1.20 → 1.64 |
    | 24°/8 | 0.6696 → 0.4243 | 0.7412 → 0.6605 | 1e-4 | 1.11x → **1.56x** | 0.5905 → 0.3907 | 1.26 → 1.69 |

  - The paragraph that reads the ridge-cost table now quotes the seed ranges:
    0.3413-0.5537, 0.5610-0.6619 and 0.5175-0.6605.

### Proposed, not edited

The brief does not allow edits to `DESIGN.md`, `reports/SUMMARY.md` or
`README.md`. `README.md` quotes nothing this change moved. Each proposal
below gives the current text and the proposed text. The values come from
the regenerated records named.

**Proposals in files the brief left closed.** These lie outside the pinned
blocks.

1. `docs/limitations.md`, the 1-butanol raw prose:
   - "stretches a bond by 35%" → "converges with every bond intact (strain
     1.0002), and its dynamics still blow up at every ladder target (2.6e8 K
     at 1 K)";
   - "1.4e10 K" → "2.6e8 K";
   - "0.2087" → "0.2092".

   Source: `md_populations_butanol_stability.json`, `item9b_md_butanol.json`.
2. `docs/limitations.md`, "9.42 at n_starts=4, 4.06 at 8" → "5.99 at
   n_starts=4, 9.17 at 8".

   The direction reverses, so the sentence around it should say that 8 starts
   no longer lower the ratio. Source: `item9c_md_acetanilide24{,s8}.json`.
3. `docs/sampling.md` l. 149, "the current baseline is **0.7615**" → "the
   baseline was 0.7615 on the 2026-11-24 grid and is **0.7126** since
   2026-12-10 (multi-start `E_GAFF2`)".

**`DESIGN.md`.**

4. §3.2a floor table (l. 289-295). This change moved the basis minima:
   - 1-butanol → 0.1872;
   - ccssco → 1.0055;
   - acetanilide → 0.2917.

   Add the 24° grids (0.3902 / 0.3907). The "greedy, stored order" row has no
   meaning under keyed folds. Propose relabelling it "greedy, seed 0
   (published until 2026-12-10)": butane 0.0168, 1-butanol 0.2092, ccssco
   1.0076, acetanilide 0.4215, glycol 0.6432. Then give the seed range from
   `floor_definition.json` `greedy_by_seed`.
5. §3.8a cancellation table (l. 485-490). Replace the rows with §9d's.
   Replace "a ratio of 8.33 which is *below* `cancellation_warn`" with "a
   ratio of 0.49, below every `nominal` row (re-measured 2026-12-10: the keyed
   CV folds alone moved it)". Replace "(559x and 18.2x)" with "(570x and
   13.6x)".
6. §3.8a auto-ridge table (l. 629-632). From `auto_ridge_table.json`:

   | molecule | GAFF2 | `nominal` | `shared` + auto ridge | λ | ratio | max\|PK\| | `shared` raw |
   |---|---|---|---|---|---|---|---|
   | butane | 0.0697 | 0.0173 | 0.0168 | 0 (none) | 0.49 | 1.30 | 0.0168 @ 0.49x |
   | 1-butanol | 0.7126 | 0.2792 | 0.2265 | 1e-5 | 8.50 | 9.68 | 0.2092 @ 570x |
   | ccssco | 2.2917 | 1.2138 | 1.0439 | 1e-4 | 8.52 | 25.00 | 1.0076 @ 13.6x |

7. §3.8a item 9b table (l. 706-718): replace with §9a's new column. The
   three claims below it were already stale before this change, and they
   now read:
   - "Three of four confirmed": all four molecules now integrate with the
     ridge and are faithful at 0.5 ps.
   - The ccssco raw leg is no longer "42% too hot" (318.5 K).
   - acetanilide is no longer "a genuine failure" at 0.5 ps (311.9 / 330.9 K).
     SUMMARY §-1 already retracts 0.5 ps verdicts.
8. §3.8c (l. 754-790). The 30° / 24° table's mirror row should read "0.0006,
   0 nodes | 0.0006, 0 nodes" (`branch_consistent_eref.json`). Add a note:
   - the grid did not "get worse": both grids were off-branch (42 and 71
     nodes), and the mirror test saw 2 and 6 of them (§2);
   - the 30° alias content is 0.0041 on the current export;
   - the paired 24° − 30° ridged difference is −30.5 K at 0.5 ps, and is not
     resolved at 5 ps (§9c).
9. §3.8d (l. 849-876). The confound that 8 starts "decoupled" was the visible
   part of the branch error only: 71 → 69 off-branch nodes (§2). Replace the
   48-replica table with §9b's. Replace "Three firsts on this molecule" with
   the current numbers. The 8-start ratio is 9.17, not 4.06, and it no longer
   clears the threshold by a margin. Its node force is 1.93, not 3.4, against
   0.24 at 4 starts.
10. §3.8e repair table (l. 947-961). No discordant pair remains (§8,
    `floor_dependents.json`), so the repair is now 0 on every grid. Add a
    "Re-measured 2026-12-10" note saying the repair priced a fix that
    branch-consistency made unnecessary.
11. l. 1039, "fails the mirror-symmetry guard at 0.4805 kcal/mol RMS" → "failed
    the mirror-symmetry guard at 0.4805 kcal/mol RMS until 2026-12-10. On the
    branch-consistent grid it passes at 0.0006."

**`reports/SUMMARY.md`.**

12. l. 399, "a GAFF2 bar of **0.7615**" → "a GAFF2 bar of 0.7615 (0.7126 since
    2026-12-10)". This is a claim change. "It beats the bar" still holds,
    but by 0.0023 instead of 0.051. Also, 0.7103 was measured on an earlier
    grid and was not re-derived here.
13. l. 418-423 (finding 9 / finding 2). Add: "Since 2026-12-10, `geom_ref`
    fails at 2 pairs, the same as `geom_mm`, and `delta`'s mirror RMS is
    0.0021 (`mirror_by_surface.json`)."
14. l. 503, "default GAFF2 reaches 0.7615" → "0.7126".
15. l. 558-562 (auto-ridge table): as in proposal 6.
16. l. 623-668 (24° / 8 starts):
    - "mirror violation 1.0049 -> 0.4006" and "cancellation 9.42 -> 4.06" →
      the §2 / §9b numbers;
    - "The alias was isolated to one molecule ... acetanilide at 30 deg is
      the only real case (2.4543)" → "On the current exports no grid carries
      a material alias (acetanilide 30° 0.0041, glycol 0.0014)";
    - the repair paragraph, as in proposal 10.
17. l. 875-882 (floor table). Default GAFF2 → 0.0697 / 0.7126 / 2.2917 /
    1.5534 / 1.1635. The full-grid fit → 0.0039 / 0.1872 / 1.0055 / 0.2917 /
    0.5991. Improvement delivered → 0.066 / 0.525 / 1.286 / 1.262 / 0.564.
    The "d=3 improvement is 25% smaller than published" sentence needs
    re-deriving: 1.576 → 1.286 is 18% smaller.
18. l. 1002-1004, "fails the mirror-symmetry guard at 0.4805 kcal/mol RMS ...
    all of it from 2 of 144 nodes" → "failed it at 0.4805 from 2 visible nodes
    of 42 off-branch ones (§2 of `reports/changes/branch_consistent_eref.md`);
    it passes at 0.0006 since 2026-12-10".

## 11. What got worse

This list is the change's own ledger. Nothing here was tuned away.

**Claims that are smaller or no longer hold**

- **Every "improvement over GAFF2" shrank.** The GAFF2 column was
  branch-inconsistent too, so the improvement was overstated by:
  - 0.049 on 1-butanol;
  - 0.36 on ccssco;
  - 0.72 on the 24° acetanilides (§4).
- **SUMMARY l. 399's margin is nearly gone.** butanol's best separate
  protocol (0.7103, from an earlier grid, not re-derived) beats the GAFF2 bar
  by 0.0023, against the 0.7126 bar. Against the old 0.7615 bar it was 0.051.
- **The cancellation threshold no longer separates the populations**: butane
  `shared` is 0.49, below ccssco `nominal`'s 0.72. The keyed folds alone
  caused this (§9d).
- **The node-force separation of blow-ups is gone** (1.06 → 0.19). The ratio
  gap between integrable and blow-up fits narrowed from 37x to 28.8x.
- **The 8-start story is gone.** 8 starts did not reduce the off-branch count
  (71 → 69). On the ridged leg the 8-start grid is no longer the coldest, and
  it is +17.1 K over GAFF2 (t 4.88) at 0.5 ps. Its node-force advantage over
  30° went from < 0.3x to 0.60x. "The recipe needs both halves" holds only
  for the raw leg.
- **The alias explanation lost its evidence.** The alias is negligible on the
  current 30° export, so the 24°-vs-30° difference cannot be credited to it.
  The de-alias probe comparison was never like-for-like (§9b).
- **"No configuration was faithful at 4 decimals" no longer holds**: butane
  is (§9e). Butanol raw is phase-limited again at 4 decimals (phase/pk 2.18).
- **"The 24° raw export has larger max |PK| than 30°"** no longer holds
  (76.10 against 82.49).
- **The unseen-molecule gap is weaker.** The 2.6x separation is 2.0x at seed 0
  and reverses at 2 of 5 seeds (§8, `test_floor_is_not_a_floor.py`).

**Things that are weaker, or newly marginal**

- **The ridge costs more on acetanilide**: 1.00x / 1.11x / 1.11x →
  **1.03x / 1.42x / 1.56x**. Shipped / floor went 1.30 / 1.20 / 1.26 →
  1.49 / 1.64 / 1.69.
- **glycol's ridge rose a decade** (1e-6 → 1e-5), and finding 21's gap widened
  0.0371 → 0.0481.
- **The seed matters more than most reported differences.** Seed 0 is the
  worst of five on butane and acetanilide24s8. On acetanilide the shipped
  RMSE spans 0.3413-0.5537 over five seeds (§5).
- **The d=3 learning-curve crossing at N = 360 is marginal**: inside 0.1 by
  6e-4 (§8).
- **The positional-fold lottery records are uneven.** They leave acetanilide
  `nominal` flat (4.4e-16), and ccssco's lowest permuted order ties the
  published one (1.3e-15).
- **The butane GAFF2 baseline got worse by 4e-4** (0.0693 → 0.0697), a
  convergence-level shift from recomputing the column.

**Quality of the runs**

- **ccssco's reference run is the weakest of the seven.**
  - One restart-control outlier at 9.4e-5 kcal/mol.
  - 16 candidates failed the constraint shake, so at those nodes the minimum
    is over fewer starts.
  - Its 18.4 h wall time hides a machine sleep. About 2.1 h of it was awake
    compute, against the ~3 h estimate.
- **The reference tolerance leaves sub-0.01 improvements unwritten**: 45
  acetanilide nodes improve by 1e-3 to 1e-2 and are not written (§2).
- **The noise floors say less.** They are all 0.05 now, but that is the
  minimum the mirror test can certify, not a measured error (§7).
- **The MD protocol is still the retracted one.** The 0.5 ps verdicts in §9b
  are pinned for continuity. The 5 ps sweep resolves only one contrast,
  24°/8 raw at −12.4 K (t −2.07): colder than GAFF2, inside the band (§9c).

## 12. Every pin, and every test conversion and rename

**No test was weakened, skipped or deleted.** Over this change's commits:

- 20 test functions were added:
  - 3 in `test_reference_noise_floor.py` / `test_items_3_and_4_remeasured.py`;
  - 16 in the new `test_branch_consistent_eref.py`;
  - 1 in `test_floor_lottery_result.py`.
- 8 were renamed, each because its name had become false. Old → new:
  1. `test_floor_is_not_a_floor.py::test_the_gap_is_still_worse_on_the_unseen_molecules_but_only_by_2p6x`
     → `test_the_gap_is_worse_on_the_unseen_molecules_at_seed_0_but_not_at_every_seed`
  2. `test_acetanilide_24deg.py::test_the_paired_48_replica_24_deg_ridged_leg_is_12_kelvin_hotter_not_cooler`
     → `test_the_paired_48_replica_24_deg_ridged_leg_is_30_kelvin_cooler`
  3. `test_acetanilide_24deg.py::test_the_worst_instantaneous_excursion_is_larger_at_24_deg_than_at_30`
     → `test_the_worst_instantaneous_excursion_is_lower_at_24_deg_than_at_30`
  4. `test_acetanilide_24deg.py::test_the_recipe_needs_both_halves`
     → `test_the_recipe_needs_both_halves_only_for_the_raw_leg`
  5. `test_acetanilide_24deg.py::test_the_alias_is_confined_to_acetanilide`
     → `test_the_alias_is_negligible_on_every_shipped_export`
  6. `test_cold_target_equilibration.py::test_the_published_protocol_reads_forty_two_kelvin_at_a_one_kelvin_target`
     → `test_the_published_protocol_reads_forty_four_kelvin_at_a_one_kelvin_target`
  7. `test_export_faithfulness.py::test_no_configuration_was_faithful_to_6e_05_at_four_decimals`
     → `test_at_four_decimals_only_butane_now_meets_6e_05`
  8. `test_export_faithfulness.py::test_the_margin_was_about_50x_and_is_now_about_4650x`
     → `test_the_margin_was_about_50x_and_is_now_about_30000x`
- No function was removed except by these renames. The `(file, test name)` sets
  were compared tree against tree for every commit.
- The skip lines that were added are availability guards: "the superseded …
  side is not in this checkout", "… is not here". They skip only when an
  archive file is missing, and the suite skips none of them.

**Where an earlier value was still worth checking, it is still checked.**
Either its record is archived, or its grid is rebuilt with
`load_superseded_state(name, "pre_eref_fix")`. The archives are:

- `export_faithfulness_pre_eref_fix.json` and `floor_lottery_pre_eref_fix.json`,
  byte-identical to the 2026-12-09 records;
- `mirror_by_surface_pre_eref_fix.json`, regenerated by `--state pre_eref_fix`.
  It matches the 2026-12-09 record to 4 decimals;
- `unseen_grid_checks_pre_branch_fix.json`, the record as last written on
  2026-11-26.

Where the old value was a constant, it is kept under a `_PRE_EREF` name and
asserted on the archive.

The pins follow, commit by commit, as each commit message lists them.

### 5d03047: Phase 1, six grids (no test pins)

```text
Branch-consistent reference side, MM re-run and multi-start E_GAFF2 on six grids

The fourth floor change, Phase 1, for butane, butanol, acetanilide,
acetanilide24, acetanilide24s8 and glycol. ccssco's reference run is still
going and follows in its own commit.

- benchmarks/ground_truth/branch_consistent_eref.py (new). --side ref makes
  E_ref the lowest constrained ANI-2x minimum. Starts: the node's own
  geom_ref, its geom_mm and every grid neighbour's geom_ref. Jacobi sweeps run
  to a fixed point, and a node is replaced only where the gain exceeds
  0.01 kcal/mol. --side gaff2 recomputes E_GAFF2, with GAFF2 torsions intact,
  from a seed set that contains E_MM's: own geom_mm, own geom_ref and
  neighbours' geom_mm, plus the pre-branch-fix geom_mm and neighbours' GAFF2
  geometries, to a fixed point. It keeps the lowest restrained objective and
  stores geom_gaff2.
- Reference side moved: butane 0/36, butanol 1/576 (0.128), acetanilide
  42/144 (max 5.490), acetanilide24 71/225 (max 9.755), acetanilide24s8
  69/225 (max 4.128), glycol 0/1728.
- The MM sweep was re-run on the new geom_ref seeds with
  branch_consistent_emm.py --superseded-tag pre_eref_fix (new option). It
  moved 0 nodes on every one of these grids and wrote nothing. The verify
  sweep also moved 0 nodes. The type-level sidecars were rebuilt and came out
  array-identical (only wall_time differed), so the committed files were
  kept.
- E_GAFF2 moved (> 1e-3): butanol 244/576 (max 1.005), acetanilide 2/144,
  acetanilide24 and acetanilide24s8 26/225 each (max 6.48), butane and
  glycol 0.
- Superseded sides are in benchmarks/ground_truth/superseded/pre_eref_fix/.
- Records: reports/data/branch_consistent_eref.json,
  branch_consistent_gaff2.json, branch_consistent_emm_after_eref.json and
  branch_consistent_emm_verify.json (re-verified).
```

### 8a0ea8e: tests that describe an earlier grid read it from the archives

```text
Tests that describe an earlier grid now read that grid, rebuilt from the archives

The reference side moved (fourth floor change). Swapping back only the MM side
no longer reproduces the pre-branch-fix grid. Every test that describes an
earlier state now loads it through
branch_consistent_eref.load_superseded_state. That function rebuilds the grid
exactly as committed at that commit; test_branch_consistent_eref checks it
array for array against git.

- test_validation_invariance._grid(superseded_mm_side=True),
  test_validation_linearity._grid_superseded_mm_side and
  test_items_3_and_4_remeasured._rotamer_mirror_failures(superseded=True)
  now use the full pre_branch_fix state instead of an MM-side swap. Their
  assertions are unchanged.
- test_reference_noise_floor._mirror_rms gains state=. The superseded
  measurement uses the full state.
- mirror_by_surface.py gains --state {pre_eref_fix,pre_branch_fix}.
  --superseded is now the old spelling of pre_branch_fix.
- unseen_grid_checks.json will be regenerated (Phase 2). The record as it
  stood was last written 2026-11-26, i.e. on the grids before b3f46a5. It is
  kept as reports/data/unseen_grid_checks_pre_branch_fix.json, and the item 7
  / 9c tests in test_unseen_grids.py and test_acetanilide_24deg.py read it
  (CHECKS_JSON). check_grid.py carries the uncommitted branch-gap
  distribution over, labelled, so the file can be regenerated.
- test_acetanilide_24deg::test_the_higher_member_of_a_discordant_pair_is_the_defective_one:
  the five pairs (worst 9.7559) are asserted on the pre_eref_fix state. New
  assertion: the current 24 deg grid has no discordant pair.
- test_referee_reproducibility::test_the_computed_baseline_reproduces_a_committed_grid_column:
  e_gaff2 is now multi-start, with its start stored as geom_gaff2. Asserted:
  (1) from geom_gaff2 the CLI reproduces the committed column (max 0.0013);
  (2) from the pre-branch-fix geom_mm it reproduces the superseded column
  (max 0.0064, the old assertion on its own data); (3) from the current
  geom_mm it is never below the committed column. It is above it at four
  nodes: (+-90, -+150) 0.143 as before, plus (-90, 30) 0.208 and (90, -30)
  0.212, the two nodes multi-start lowered. The one-start baseline RMSE still
  matches the grid's to 2e-3 (1.5527 vs 1.5534).
```

### 8a59a00: Phase 1, ccssco (no test pins)

```text
Branch-consistent reference side, MM re-run and multi-start E_GAFF2 on ccssco

The fourth floor change, Phase 1, for the last grid. Same scripts and
policy as 5d03047, capped at 6 workers (OMP_NUM_THREADS=1 each).

- Reference side: 860 of 5832 nodes replaced, in 5 sweeps (632, 196, 46,
  2, 0 updates). Improvement median 0.2715, p95 0.7912, max 4.0562
  kcal/mol. Won by: mm 28, prev_d1 60, next_d1 55, prev_d2 125,
  next_d2 149, prev_d3 226, next_d3 217. Mirror RMS of E_ref 0.1248 ->
  0.0006 (max 4.055 -> 0.009). Of the 860, 806 had a mirror partner
  corrected by the same amount (invisible to the mirror test), 52 were
  visible and 2 are their own mirror.
- What is worse than on the other six grids: the restart control has one
  outlier at 9.4e-5 kcal/mol (the restart came out lower; p95 5e-8), and
  16 of the 46,656 sweep-1 candidates failed the constraint shake. No
  later sweep failed, and every node kept a good candidate.
- Runtime: 66,195 s wall (18.4 h). The machine was in Low Power Sleep
  from 22:29 to 14:48 and swapping, so about 2.1 h of that was awake
  compute, inside the ~3 h estimate.
- MM re-run on the new geom_ref seeds: 0 of 5832 nodes improved
  (46,656 minimisations, 127 s), so nothing was written. The MM side is
  byte-identical to e66aab1. The verify sweep also moved 0 nodes. The
  type-level sidecar was rebuilt and came out array-identical (only
  wall_time differed), so the committed file was kept.
- E_GAFF2: 1406 of 5832 nodes moved (all lower), in 2 sweeps, by median
  3.125 and max 4.990 kcal/mol. Mirror RMS of E_GAFF2 0.5456 -> 0.0007.
  The GAFF2 baseline against the new E_ref is 2.6545 with the old column
  and 2.2917 with the new one.
- Superseded sides: benchmarks/ground_truth/superseded/pre_eref_fix/
  ccssco_ref_side.npz and ccssco_gaff2_side.npz.
- Records: reports/data/branch_consistent_eref.json,
  branch_consistent_gaff2.json, branch_consistent_emm_after_eref.json and
  branch_consistent_emm_verify.json.
```

### f04004f: noise floors and mirror records

```text
Noise floors on the branch-consistent reference side: every entry is 0.05

The fourth floor change made every grid's E_ref the lowest constrained
ANI-2x minimum at its node. The mirror violation of delta = e_ref - e_mm,
which is what NOISE_FLOORS quotes, fell on every grid it had moved:

  grid             delta mirror RMS     do_not_resolve_below_kcal
  ccssco           0.1249 -> 0.0021     0.12 -> 0.05
  acetanilide      0.4872 -> 0.0008     0.5  -> 0.05
  acetanilide24    1.0071 -> 0.0009     1.0  -> 0.05
  acetanilide24s8  0.4015 -> 0.0009     0.4  -> 0.05
  glycol           0.0002 (unchanged)   0.05 (unchanged)

reference_noise_kcal old -> new: ccssco 0.1249 -> 0.0021; acetanilide
0.4805 -> 0.0008; acetanilide24 1.0049 -> 0.0009; acetanilide24s8
0.4006 -> 0.0009; glycol 0.0002 unchanged. Every floor is now the 0.05
minimum, which the mirror test cannot certify below: on acetanilide 38 of
the 42 replaced nodes had a mirror partner wrong by the same amount.

- reports/data/mirror_by_surface.json regenerated (mirror_by_surface.py).
  The 2026-12-09 state is kept in mirror_by_surface_pre_eref_fix.json
  (--state pre_eref_fix), which reproduces the old record to 4 decimals.
- tests/test_reference_noise_floor.py:
  - test_the_branch_fix_removed_the_mm_sides_share_of_the_floor now
    measures the pre_eref_fix state (same pins: 0.1249 / 0.0021 / 0.1249).
  - new test_the_eref_fix_removed_the_reference_sides_share_of_the_floor:
    current ccssco e_ref 0.0006, e_mm 0.0021, delta 0.0021.
  - test_the_noise_floor_entries_describe_the_fitted_quantity pins old ->
    new: ccssco 0.1249 -> 0.0021, acetanilide 0.4872 -> 0.0008,
    acetanilide24 1.0071 -> 0.0009, acetanilide24s8 0.4016 -> 0.0009,
    glycol 0.0002 unchanged.
  - new test_the_entries_before_the_fourth_floor_change_are_reproduced
    (4 cases) pins the replaced values on the pre_eref_fix state.
  - test_the_two_entries_that_were_wrong_moved_in_opposite_directions:
    the live ccssco pin 0.1249 -> 0.0021, and the entry must now also
    quote 0.1249. The ratio "ccssco / glycol > 100" no longer holds on
    the live entries (0.0021 / 0.0002 = 10). It is now asserted where it
    held, measured on the pre_eref_fix state (0.1249 / 0.0002).
  - test_the_per_surface_measurement_is_recorded: ccssco delta
    0.1249 -> 0.0021, n_above 90 -> 0; the three acetanilides < 0.001
    with n_above 0. The old 0.1249 / 90 are asserted on
    mirror_by_surface_pre_eref_fix.json.
- tests/test_items_3_and_4_remeasured.py:
  - _rotamer_mirror_failures takes state=.
  - test_the_branch_fix_removed_finding_9 measures the pre_eref_fix state
    (same pins: mm 2, ref 92).
  - new test_the_eref_fix_removed_the_reference_sides_share: on the
    current grid geom_ref's rotamer failures are 2 (were 92), the same as
    geom_mm's.
  - test_finding_9_and_finding_2_are_the_same_defect reads the
    2026-12-09 values (e_ref 0.1249, delta 0.1249) from
    mirror_by_surface_pre_eref_fix.json and pins the current record:
    e_mm 0.0021, e_ref 0.0006, delta 0.0021.
```

### 8069f2b: floors and their dependents

```text
Floors on the branch-consistent reference side, and their dependents

Phase 2 of the fourth floor change, first part. All producers ran with
OMP_NUM_THREADS=1, at most 6 processes, on the committed grids.

reports/data/branch_consistent_eref_floors.json (new;
branch_consistent_eref_floors.py). shared basis minimum, e66aab1 -> now
(the MM re-run and E_GAFF2 moved no floor; all of it is the reference fix):

  butane          0.0039 -> 0.0039
  butanol         0.1877 -> 0.1872
  ccssco          1.0258 -> 1.0055
  acetanilide     0.6564 -> 0.2917
  acetanilide24   0.8345 -> 0.3902
  acetanilide24s8 0.5905 -> 0.3907
  glycol          0.5991 -> 0.5991

Production fit (FitSettings(), random_state 0). Published at e66aab1
(positional folds) -> e66aab1 with keyed folds -> now; then the range over
random_state 0-4 on the committed grid:

  butane          0.0154 -> 0.0168 -> 0.0168   0.0153-0.0168 (seed 0 worst)
  butanol         0.2268 -> 0.2270 -> 0.2265   0.2255-0.2326
  ccssco          1.0664 -> 1.0666 -> 1.0439   1.0439-1.0443
  acetanilide     0.8524 -> 0.8416 -> 0.4354   0.3413-0.5537
  acetanilide24   1.0009 -> 1.1203 -> 0.6404   0.5610-0.6619
  acetanilide24s8 0.7412 -> 0.9549 -> 0.6605   0.5175-0.6605 (seed 0 worst)
  glycol          0.6916 -> 0.6914 -> 0.6914   0.6914-0.6923

GAFF2 baseline, e66aab1 -> now: butane 0.0693 -> 0.0697 (worse by 4e-4),
butanol 0.7615 -> 0.7126, ccssco 2.6769 -> 2.2917, acetanilide 1.9104 ->
1.5534, acetanilide24 2.7501 -> 1.6612, acetanilide24s8 2.6294 -> 1.6611,
glycol 1.1635 unchanged.

- reports/data/d3_learning_curve.json: the ccssco floor 1.0258 -> 1.0055.
  The first budget within 0.1 of it moved 480 -> 360 (gap +0.0994, inside
  by 6e-4, so marginal). At N = 480 rmse_best is 1.1124 -> 1.0873.
  tests/test_d3_is_a_schedule.py pins old -> new: first_budget_within_0.1
  480 -> 360; rows[480]["rmse_best"] 1.1124 -> 1.0873; floor
  1.0258 -> 1.0055.
- reports/data/unseen_grid_checks.json (check_grid.py --molecule all): no
  acetanilide grid has a discordant mirror pair any more (2 / 5 / 2 ->
  0 / 0 / 0). shared_consistent is now the basis minimum: acetanilide
  0.2917, acetanilide24 0.3902, acetanilide24s8 0.3907, glycol 0.5991.
- benchmarks/validation/floor_dependents.py: with no defective node,
  mirror_pairs writes no floor_without_defective_*; the script now records
  the floor itself (dropping nothing changes nothing) and says so, instead
  of a KeyError. reports/data/floor_dependents.json: the reflection repair
  and the drop-defective sensitivity are both exactly 0 on all three
  acetanilide grids. At e66aab1 they were +0.0104 / -0.7% (30 deg),
  -0.2580 / -32.1% (24 deg) and -0.0128 / -3.1% (24 deg, 8 starts).
- reports/data/shared_metric_{butane,butanol,ccssco}.json regenerated.
  ccssco's surrogate error falls (RMS out of sample 0.711 -> 0.696 at seed
  0); butane moves only by round-off.
- tests/test_branch_consistent_eref.py (new): the measurement, the
  invariant and the provenance of the fourth change (see its docstring).
```

### 36fee73: floor definition and lottery records

```text
Floor definition and lottery records: keyed folds, positional on purpose

Phase 2 of the fourth floor change, second part: the records that measure
the row-order lottery, on the current grids. The CV folds are keyed on the
points since audit f9c0b86, so the shipped code has no lottery any more.
The lottery is still measured, on purpose and labelled, under the
positional folds.

Records:
- reports/data/floor_lottery.json: keyed (the shipped folds). permuted
  spread 0 on every grid. Greedy / basis minimum at random_state 0:
  butane 0.0168 / 0.0039, butanol 0.2092 / 0.1872, ccssco 1.0076 /
  1.0055, acetanilide 0.4215 / 0.2917, glycol 0.6432 / 0.5991.
- reports/data/floor_lottery_positional_folds.json (new): the same sweep,
  50 orders, under fold_scheme("positional"). Spread: acetanilide 0.4577,
  butane 0.0066, butanol 0.0353, ccssco 0.0005, glycol 0.0152.
- reports/data/floor_lottery_pre_eref_fix.json (new): the 2026-12-09
  floor_lottery.json, byte-identical, so its pins stay checkable.
- reports/data/floor_definition.json: basis minima (shared) butane
  0.0039, butanol 0.1877 -> 0.1872, ccssco 1.0258 -> 1.0055, acetanilide
  0.6564 -> 0.2917, acetanilide24 0.8345 -> 0.3902, acetanilide24s8
  0.5905 -> 0.3907, glycol 0.5991. row_order.greedy spread is now 0
  everywhere; the new blocks greedy_positional_folds and greedy_by_seed
  carry the two remaining contrasts.

Tests converted (old -> new):
- tests/test_floor_is_not_a_floor.py
  - test_the_published_floor_is_not_the_minimum_of_its_basis:
    AUDITOR_FLOORS (2026-12-09) renamed AUDITOR_FLOORS_PRE_EREF and
    checked on floor_lottery_pre_eref_fix.json. New AUDITOR_FLOORS on the
    keyed record: butane (0.0154, 0.0039) -> (0.0168, 0.0039); butanol
    (0.2087, 0.1877) -> (0.2092, 0.1872); ccssco (1.0295, 1.0258) ->
    (1.0076, 1.0055); acetanilide (0.8498, 0.6564) -> (0.4215, 0.2917);
    glycol (0.6545, 0.5991) -> (0.6432, 0.5991). The identity checks for
    grids no fix touched compare the greedy value on the 2026-12-09 record
    and the basis minimum on the current one (the keyed folds moved the
    greedy value on every grid).
  - test_the_gap_is_still_worse_on_the_unseen_molecules_but_only_by_2p6x
    renamed test_the_gap_is_worse_on_the_unseen_molecules_at_seed_0_but_not_at_every_seed.
    The 2.6x is still asserted on the 2026-12-09 record. Now:
    max(development) 0.0210 -> 0.0220; min(unseen) > 0.05 -> 0.0441;
    separation 2.5x-3x -> 1.8x-2.2x (2.0x). Over random_state 0-4 the
    separation is 2.01, 0.76, 0.70, 1.94, 2.68: it reverses at 2 of 5
    seeds, which is pinned.
  - test_the_floor_moves_with_the_row_order and
    test_butanols_disclosed_spread_is_the_small_case read the positional
    record and the 2026-12-09 one (acetanilide spread 0.4577 / 0.4802),
    and assert the keyed record's spread < 1e-9.
- tests/test_floor_lottery_result.py: every 2026-12-09 pin is checked on
  floor_lottery_pre_eref_fix.json; the row-order results are re-pinned on
  the positional record; finding 21 on the keyed record.
  - new test_the_shipped_folds_have_no_lottery: spread < 1e-9, min equals
    the stored value, percentile 100, on all five.
  - all five measured: on all three records, with their fold schemes.
  - a row order beats the published floor: on the positional record, four
    of five by > 1e-9; ccssco ties (lowest order 1.3e-15 below, spread
    5.4e-5 -> 5.2e-4).
  - percentiles (positional) acetanilide 16, butane 48, butanol
    36 -> 42, ccssco 0 -> 28, glycol 76.
  - acetanilide median / published (positional) 0.8873 / 0.8498 ->
    0.3345 / 0.3174.
  - spreads (positional) acetanilide 0.4802 -> 0.4577, butanol
    0.0319 -> 0.0353 (13.0x).
  - acetanilide gap to the basis (positional) 0.1933 -> 0.0257; added:
    the seed spread of the greedy value 0.1161 and of the production fit
    0.2124 (0.3413-0.5537), which is the noise a difference now has to
    beat.
  - finding 21 (keyed) acetanilide 0.0027 -> 0.0139, butanol
    0.0181 -> 0.0173, ccssco 0.0369 -> 0.0363, glycol 0.0371 -> 0.0481.
- tests/test_floor_is_the_basis_minimum.py
  test_the_greedy_value_moves_wherever_the_search_had_a_choice: "every
  choosing cell moves under row permutation" -> the keyed row-order spread
  is < 1e-9 in every cell; every choosing cell moves under the positional
  lottery or the seed; the cells that move under only one are exactly
  acetanilide nominal / nominal_typelevel (positional flat, 4.4e-16) and
  butane nominal_typelevel (seed flat, 2.6e-16). Only butane nominal now
  keeps the whole basis at seed 0 (three cells did).
- tests/test_mm_mode_default_is_unchanged.py: new POST_EREF_SHARED_FLOORS
  (butane 0.003868676421583819, butanol 0.18722587729962684) is what
  floor_definition.json publishes. POST_BRANCH_SHARED_FLOORS is now
  checked on branch_consistent_eref_floors.json's "before" stage, to
  1e-12: the same surface, refitted after the audit merges, is 8.6e-13
  (butane) and 1.5e-13 (butanol) away.
```

### 71d404a: the MD/export cluster

#### tests/test_acetanilide_24deg.py (item 9c records)

Module docstring: new paragraph on the fourth floor change.

- `test_the_28x_n6_inflation_at_30_deg_did_not_survive_the_branch_fix` (name kept):
  - 30 deg ridged n=6 sum: 3.136 (abs 0.5) -> 1.012 (abs 0.05).
  - 24 deg sum: 7.275 -> 5.085.
  - New pin: 30 deg n_terms == 1 (was 3).
  - Largest: 2.69 / 3.77 -> 1.01 / 2.50. `10 > a > b` still holds.
- `test_the_24_deg_ridged_export_is_thermally_faithful` (name kept):
  - 24 deg mean 311.8 -> 300.6; max 893.4 -> 519.2.
  - 30 deg mean 309.5 -> 330.9 (still inside the band).
  - New assertion: 24 deg is the closer to target (it was 30 deg, by 2.3 K).
- `test_the_unregularised_export_is_unfaithful_at_24_and_worse_than_at_30` (name kept):
  - Means 397.0 / 322.1 -> 365.4 / 311.9.
  - Cancellation ratio 15.96 / 10.82 -> 19.76 / 12.48.
  - max |PK|: `new > old` (90.3 > 49.6) -> `new < old` (76.10 < 82.49), both pinned.
- `test_there_is_nothing_left_for_the_de_alias_diagnostic_to_do` (name kept), 30 deg probe:
  - Probe 300 K row `> sustained` (366.5 > 309.5) -> `<` (287.0 < 330.9), pinned 287.0.
  - New pins: n_terms_snapped == 1 (was 3); grid RMSE moved < 1e-4.
  - New pin: the record's own 0.5 ps ladder row 639.3 K; ladder equilibration_ps == 0.5.
  - Finding: the probe ladder uses ladder_settings' default equilibration, not 0.5 ps, so the comparison was never like-for-like.
- `test_the_24_deg_ridged_export_holds_the_thermostat_over_48_replicas` (name kept):
  - Mean 327.9 -> 295.3; sd 16.6 -> 18.0.
  - Outside the band 5 -> 1. `outside > gaff_outside` -> `outside == gaff_outside` (1 = 1).
  - New pin: paired gap to GAFF2 7.3 (was 39.9, unpinned).
- RENAMED `test_the_paired_48_replica_24_deg_ridged_leg_is_12_kelvin_hotter_not_cooler` -> `test_the_paired_48_replica_24_deg_ridged_leg_is_30_kelvin_cooler`:
  - Delta +11.6 -> -30.5; t +3.65 -> -8.76; `t > 2` -> `t < -2`.
  - Raw delta 37.9 -> 33.9.
- `test_the_single_replica_and_48_replica_verdicts_now_agree_at_30_deg` (name kept):
  - Replica 0: 309.5 -> 330.9.
  - z: `-1 < z < 0` (-0.36) -> `0 < z < 1` (+0.32).
  - outside30 / outside24: 4 / 5 -> 2 / 1. `outside24 > outside30` -> `<`.
  - New pin: 48-replica mean 325.8.
- RENAMED `test_the_worst_instantaneous_excursion_is_larger_at_24_deg_than_at_30` -> `test_the_worst_instantaneous_excursion_is_lower_at_24_deg_than_at_30`:
  - r30 793.0 -> 871.8; r24 986.8 -> 565.9; raw24 1523.4 -> 1441.1.
  - `r24 > r30` -> `r24 < 0.75 r30`.
  - Ordering `gaff < r30 < r24 < raw24` -> `|r24 - gaff| < 10` and `max(gaff, r24) < r30 < raw24`.
- `test_the_30_deg_md_run_uses_the_branch_fixed_30_deg_fit` (name kept):
  - fit RMSE 0.8498 / 0.8524 -> 0.4215 / 0.4354.
  - GAFF2 baseline 1.9104 -> 1.5534.
  - Unconstrained amplitude 0.2805 (abs 0.01) -> 0.0005 (abs 0.001).
  - New: the item9b record agrees to 1e-9.
- `test_both_legs_are_faithful_on_the_8_start_grid` (name kept):
  - Replica 0: raw 321.8 -> 315.2, ridged 291.6 -> 307.1.
  - 48-replica: ridged 296.9 -> 306.3, raw 314.9 -> 322.3.
  - New pins:
    - no longer the coldest ridged leg (24/4 is colder) but colder than 30 deg;
    - paired ridged - GAFF2 17.1 (was 7.8), t 4.88 (was 2.08).
- `test_the_cancellation_ratio_no_longer_halves_on_the_8_start_grid` (name kept):
  - s8 8.77 -> 9.17; s4 8.97 -> 5.99; s30 9.57 -> 9.90.
  - Ordering `s8 < s4 < s30 < 10` -> `s4 < s8 < s30 < 10`.
  - s8 max |PK| 42.49 -> 50.11. `s8 > s30` -> `s8 < s30`.
  - s8 node force 0.795 -> 1.932. `< 0.3 x s30` -> `== 0.60 x s30` (abs 0.1).
  - New pins: s4 force 0.244, and s4 < s8.
- RENAMED `test_the_recipe_needs_both_halves` -> `test_the_recipe_needs_both_halves_only_for_the_raw_leg`:
  - Ridged `r88 < r30 < r24` -> `r24 < r30` and `r88 < r30`, with |r24| vs |r88| deviation difference < min standard error.
  - Raw assertions unchanged.
- RENAMED `test_the_alias_is_confined_to_acetanilide` -> `test_the_alias_is_negligible_on_every_shipped_export`:
  - acetanilide 0.2869 (abs 0.05) -> 0.0041 (abs 0.002), and < 0.01 like glycol (0.0014).

#### tests/test_md_equilibration.py (item9d_md_acetanilide30_eqsweep.json)
- `test_the_too_hot_verdict_is_an_equilibration_artefact` (name kept): paired t at 0.5 ps went fitted 6.60 -> 6.16 and fitted_ridge 6.56 -> 12.58. At 5 ps, raw is -7.5 K (t -1.05) and ridged -2.5 K (t -0.41). Neither 5 ps value is resolved from zero, and the assertions on it hold.
- `test_once_equilibrated_every_leg_holds_the_thermostat` (name kept): out-of-band at 0.5 ps went {gaff2 1, fitted 2, fitted_ridge 1} -> {1, 1, 1}, so the sum is 4 -> 3. At 5 ps it is still 0 / 0 / 0.

#### tests/test_cold_target_equilibration.py (item9e_md_acetanilide30_1K.json)
- Module docstring: new paragraph with the 2026-12-10 table.
- `test_five_picoseconds_is_not_enough_at_one_kelvin` (name kept): out-of-band at 5 ps went {fitted 12, fitted_ridge 11} -> {12, 12}, which matches the count before the branch fix again.
- RENAMED `test_the_published_protocol_reads_forty_two_kelvin_at_a_one_kelvin_target` -> `test_the_published_protocol_reads_forty_four_kelvin_at_a_one_kelvin_target`: at 0.5 ps raw 41.87 -> 44.23 and ridged 28.13 -> 38.93.

#### tests/test_cancellation_table.py (cancellation_table.json, md_populations_*_forces.json)

- MEASURED (cond, sum, max, range, ratio): all six rows re-pinned at full precision; old -> new is in the comment.
  - butane shared 1165.1348 / 26.291552 / 17.511287 / 3.1566823 / 8.3288560 -> 145.36185 / 1.5358838 / 1.2972189 / 3.1458245 / 0.48822933. This is the keyed folds: positional folds reproduce the old row exactly.
  - butanol shared 38829.620 / 3921.1171 / 985.63797 / 6.6411721 / 590.42547 -> 38776.497 / 3770.1431 / 946.90394 / 6.6154367 / 569.90086. Positional folds on the current grids give 38829.620 / 3925.42 / 986.87.
  - butanol nominal: sum 4.2260972 -> 4.2252823; max 1.4472289 -> 1.4467669; range 6.4821580 -> 6.4807374.
  - ccssco nominal 1.0618825 / 9.7559728 / 2.5399675 / 13.661831 / 0.7141044 -> 1.0633370 / 9.6979366 / 2.5118057 / 13.507300 / 0.71797743.
  - ccssco shared: sum 199.78930 -> 195.28389; max 44.672450 -> 44.078884; range 14.536499 -> 14.381329; ratio 13.743977 -> 13.578987.
- KNOWN_WRONG: still 26, the same cells. 15 replacement strings changed value; they are listed in the comment.
- `test_butanes_per_type_range_is_not_the_total` (name kept):
  - per-type range 35.0103881376 -> 2.6698346357; total 3.1567 -> 3.1458.
  - `per_type / total > 10` -> `== 0.849` (abs 0.005), plus `|per_type - total| > 0.4`.
- `test_the_thresholds_the_table_is_said_to_set_still_follow_from_it` (name kept):
  - max nominal ratio 0.7141044 -> 0.71797743.
  - min shared 8.3288560 -> 0.48822933.
  - `min(shared) > max(nominal)` -> `<`: the warning threshold no longer separates the two populations.
  - Top two shared [13.7439766, 590.4254663] -> [13.5789874, 569.9008598].
  - Added: the second-highest shared ratio > cancellation_warn.
- `test_twentysix_cells_...` docstring: "still 26 on 2026-12-10".

#### tests/test_export_faithfulness.py (export_faithfulness.json; new archive export_faithfulness_pre_eref_fix.json = 2026-12-09 record, byte-identical)

Every 2026-12-09 pin is still asserted, on the archived record. The new pins are on the current record.

- MEASURED (7/6), old -> new:
  - butanol raw 1.0752e-05 -> 1.6694e-06
  - butanol + ridge 3.3142e-07 -> 5.7363e-07
  - butanol nominal 1.3304e-07 -> 1.5050e-07
  - butane raw / + ridge 2.7098e-07 -> 1.9264e-07
  - ccssco raw 5.1184e-07 -> 6.3495e-07
  - ccssco + ridge 3.9567e-07 -> 6.1521e-07
  - The old dict is renamed MEASURED_PRE_EREF.
- MEASURED_AT_4, old -> new:
  - butanol raw 7.6169e-04 -> 9.4953e-04
  - butanol + ridge 3.6556e-04 -> 2.2847e-04
  - butanol nominal 1.4425e-04 -> 1.3712e-04
  - butane 2.7087e-04 -> 5.4957e-05
  - ccssco raw 3.9521e-04 -> 2.8510e-04
  - ccssco + ridge 2.3195e-04 -> 3.4027e-04
  - The old dict is renamed MEASURED_AT_4_PRE_EREF.
- RENAMED `test_no_configuration_was_faithful_to_6e_05_at_four_decimals` -> `test_at_four_decimals_only_butane_now_meets_6e_05`:
  - The current-record assertion `min(at4) > 6e-05` (min 1.4425e-04) -> the set inside 6e-05 == {butane raw, butane + auto ridge}.
  - min 5.4957e-05; the next lowest 1.3712e-04.
  - The old assertion is kept on the 2026-12-09 record.
- `test_every_configuration_is_faithful_to_6e_05_at_the_shipped_decimals` (name kept): worst 1.0752e-05 -> 1.6694e-06; the old value is checked on the archive.
- RENAMED `test_the_margin_was_about_50x_and_is_now_about_4650x` -> `test_the_margin_was_about_50x_and_is_now_about_30000x`:
  - 65.6x -> 52.66x at 4 decimals.
  - 4650x -> 29951x at 7/6.
  - The old values are checked on the archive.
- `test_pk_rounding_dominates_every_ridged_fit` (name kept): PK/phase at 4 decimals, butanol + ridge 21.15 -> 12.53; ccssco + ridge 10.30 -> 26.28.
- `test_phase_rounding_attribution_of_the_raw_fits` (name kept), butanol raw:
  - At 4 decimals, `pk/phase == 1.22` -> `phase/pk == 2.18`, within 1.5-3x like the audit's record.
  - At 7/6, `phase > 30 pk` -> `phase/pk == 3.13`.
  - `both ~= phase (rel 0.02)` -> `phase/both == 0.926` (abs 0.01).
  - The old assertions are kept on the archive.
- `test_the_error_tracks_the_term_count_not_the_amplitude` (name kept):
  - `raw max|PK| > 100 x ridged` on each record -> pinned per record (169.0, 100.88, 97.85; rel 0.01) and `> 90x`.
  - The 2026-12-10 ratio is 97.85x.
- `test_seven_decimals_beat_the_published_claim` (name kept): sweep 4 / 7 / gain 7.6169e-04 / 1.0752e-05 / 70.8 -> 9.4953e-04 / 1.6694e-06 / 568.8; the old values are checked on the archive.
- `test_it_reproduces_the_audits_independent_measurement`, `test_every_configuration_improves_at_seven_decimals`: now also run on the archive.

#### tests/test_md_populations.py (butanol reference fit, live)
- REFERENCE_FIT_RMSE went 0.2098 -> 0.2092. The 0.2098 value was the provisional keyed-fold value on the old grids.
- NOMINAL_FIT_RMSE went 0.2796 -> 0.2792.
- GAFF2_BASELINE_RMSE went 0.7615 -> 0.7126.
- Docstrings now give: max|PK| 946.90, sum 3770.14, cancellation 570x. Every bound in `test_reference_shared_fit_is_near_degenerate_and_nominal_is_not` still holds.

#### tests/test_cancellation_what_it_predicts.py (cancellation_invariance.json)
- `test_force_magnitude_does_not_predict_blowup` (name kept). The recorded node force changed:
  - `blowup_perfectly_separated` went True -> False.
  - The separation went 1.0637 -> 0.1914.
  - Cause: glycol raw (a blow-up) has a node force of 6.9, where it was 63.1. Its keyed-fold fit is a different fit: ratio 1068 -> 810.
- Also in that test, the ratio gap is newly pinned at 28.84. It was 37.0 and was not pinned before.
- Module docstring: the gap is now 28.8x (worst integrable 19.8, mildest blow-up 570), and the 1.06x node-force separation is withdrawn.

### 66bda9b: live re-derived pins, and 71d404a's butane docstring

#### tests/test_cv_ridge_consistency.py (live production fit, resolves the 2026-12-10 provisional note)
- `test_the_reported_cv_is_scored_at_the_penalty_the_fit_used` (name kept):
  - butanol train / CV / unridged CV: 0.2335 / 0.2454 / 0.2455 -> 0.2330 / 0.2448 / 0.2449. Penalty is 1e-8 (unchanged).
  - ccssco train / CV / unridged CV: 1.0666 / 1.0776 / 1.0430 -> 1.0443 / 1.0555 / 1.0216. Penalty is 1e-4. Difference 0.0346 -> 0.0339.

#### tests/test_figure_reports_the_fit.py
- Butanol rmse_train 0.2335 -> 0.2330.

#### tests/test_validation_linearity.py (live; resolves the provisional note)
- `test_leave_one_out_lifts_the_cap_and_over_selects` (name kept):
  - ccssco 5-fold median 1.9285 -> 1.9032; LOO median 2.0357 -> 1.9360.
  - Both still keep 13 columns.
  - Still within a quarter-sd: 0.033 against 0.078.

#### tests/test_validation_heldout.py
- REFERENCE_FLOORS {0.0039, 0.1877, 1.0258} -> {0.0039, 0.1872, 1.0055}.

#### tests/test_validation_invariance.py (passed; resolves the provisional note)
- butanol rmse_good 0.2478 -> 0.2473; rmse_bad 0.4714 -> 0.4712. Damage is 0.2239 and training move 0.0074.
- ccssco damage 55.67, ratio 47.0.

#### tests/test_md_populations.py
- The butane `shared` / `nominal` docstring confirms the values are unchanged (the provisional note is resolved).

### 8d661e4: docs

#### tests/test_docs_accuracy.py + docs/quickstart.md
- GAFF2 baselines pinned 0.0693 / 0.7615 / 2.6769 -> 0.0697 / 0.7126 / 2.2917. The `--list` block is updated, with a 2026-12-10 history note.
- Refit block:
  - training 0.2270 -> 0.2265; CV 0.2467 -> 0.2461; unridged CV 0.2300 -> 0.2293.
  - constant -146582.3346 -> -146582.3393.
  - GAFF2 line 0.7615 (improvement +0.5345) -> 0.7126 (+0.4862).
  - 43 parameters and cond 3.88e+04 are unchanged.
- The provisional note is replaced by a "re-derived on 2026-12-10" note giving the random_state 0-4 range 0.2255-0.2326 (29-47 parameters), which is pinned.
- Old block lines are added to the stale list.

#### tests/test_docs_limitations.py + docs/limitations.md
- Cancellation table (frcmod parsed):
  - butanol 3921.12 / 985.64 / 6.64 / 590x -> 3770.14 / 946.90 / 6.62 / 570x
  - butane 26.29 / 17.51 / 3.16 / 8.3x -> 1.54 / 1.30 / 3.15 / 0.5x
  - ccssco 199.79 / 44.67 / 14.54 / 13.7x -> 195.28 / 44.08 / 14.38 / 13.6x
  - butanol nominal unchanged
  - A "Re-measured 2026-12-10" note was added.
- Ridge-cost table:
  - 30 deg 0.8498 / 0.8524 / 1.00x -> 0.4215 / 0.4354 / 1.03x
  - 24/4 0.9035 / 1.0009 / 1.11x -> 0.4523 / 0.6404 / 1.42x
  - 24/8 0.6696 / 0.7412 / 1.11x -> 0.4243 / 0.6605 / 1.56x
  - Floors 0.6564 / 0.8345 / 0.5905 -> 0.2917 / 0.3902 / 0.3907
  - shipped / floor 1.30 / 1.20 / 1.26 -> 1.49 / 1.64 / 1.69
  - The paragraph now gives the shipped random_state 0-4 ranges.
  - Pins `"1.00x" and "1.11x"` -> `"1.03x", "1.42x", "1.56x"` and `"0.3413-0.5537"`.

## 13. Not regenerated

The following records were measured on earlier grids and were **not**
regenerated by this change. None was in the brief's list. Every number in them
describes the grid of its own date, not the current one. Where a test reads
one, the test pins that historical value.

- `item8_defaults*.json`;
- the held-out, convergence, linearity, stopping and end-to-end records
  (`benchmarks/validation/`). Their *tests* compute the floors and the
  production fit live and are re-pinned (commit 66bda9b);
- `joint_vs_separate*.json`, `item4r_fair*.json`, `relaxed_scans*.json`,
  `mm_mode_*.json`, the `ap1_sidecar*` records and `hysteresis*.json`;
- `reference_branch_check.json`. This is Part C of the third change: the
  measurement that motivated this fix, on the pre-fix grids. It stays as
  measured.

  **Its counts are at a different tolerance from this fix.** Part C counted
  every improvement above 1e-3 kcal/mol, after four sweeps: 91 of 144
  acetanilide nodes and 305 of 576 1-butanol nodes. Sweep 1 of this fix
  records the same quantity at every threshold:
  - acetanilide: 87 above 1e-3, **42** above 0.01;
  - 1-butanol: 275 above 1e-3, 48 above 3e-3, **1** above 0.01.

  So Part C's 1-butanol count is almost entirely ANI-2x convergence spread,
  not branch error.
- `unseen_grids.json`. Its sizes and branch-gap distribution need the
  uncommitted `work/item7` stores. `unseen_grid_checks.json` *is*
  regenerated (§8).

## 14. Reproduction

CPU only. Fixed seeds: `random_state` 0, and the seeds already in each
script. `OMP_NUM_THREADS=1` per worker.

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
cd <repo>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$PWD
V=benchmarks/validation
MDX=benchmarks/md_populations/md_extension.py

# --- Phase 1: the grids (ccssco ~2.1 h awake compute at 6-10 workers; the rest < 15 min each)
$PY benchmarks/ground_truth/branch_consistent_eref.py --side ref --molecule all --workers 10 --write
$PY benchmarks/ground_truth/branch_consistent_emm.py --molecule all --workers 10 --write \
    --superseded-tag pre_eref_fix --out reports/data/branch_consistent_emm_after_eref.json
$PY benchmarks/ground_truth/branch_consistent_emm.py --molecule all --workers 10 \
    --out reports/data/branch_consistent_emm_verify.json        # must move 0 nodes
$PY benchmarks/ground_truth/type_level_emm.py --molecule all --workers 8
$PY benchmarks/ground_truth/branch_consistent_eref.py --side gaff2 --molecule all --workers 10 --write

# --- Phase 2a: floors and their dependents (at most 6 processes; ~8 min wall)
$PY $V/branch_consistent_eref_floors.py --molecule all
$PY $V/floor_dependents.py
$PY $V/floor_definition.py --molecule all --permutations 10
$PY $V/floor_lottery.py --molecule all --permutations 50
$PY $V/floor_lottery.py --molecule all --permutations 50 --fold-scheme positional \
    --json reports/data/floor_lottery_positional_folds.json
$PY $V/mirror_by_surface.py
$PY $V/mirror_by_surface.py --state pre_eref_fix --json reports/data/mirror_by_surface_pre_eref_fix.json
$PY benchmarks/unseen/check_grid.py --molecule all
$PY $V/d3_learning_curve.py
$PY $V/shared_metric.py --molecule butane  --no-cross --n-train 24  --seeds 5 --json reports/data/shared_metric_butane.json
$PY $V/shared_metric.py --molecule butanol --no-cross --n-train 200 --seeds 5 --json reports/data/shared_metric_butanol.json
$PY $V/shared_metric.py --molecule ccssco  --no-cross --n-train 400 --seeds 5 --json reports/data/shared_metric_ccssco.json

# --- Phase 2b: the MD/export cluster at 7/6 (at most 6 processes; ~40 min wall)
$PY $MDX --molecule acetanilide --equilibration-ps 0.5
$PY $MDX --molecule acetanilide --replicas 48 --equilibration-ps 0.5 --out reports/data/item9c_md_acetanilide30_replicas.json
$PY $MDX --molecule acetanilide --replicas 12 --sweep-replicas 12 --out reports/data/item9d_md_acetanilide30_eqsweep.json
$PY $MDX --molecule acetanilide --ladder 1 --ladder-ps 0.1 --sustained-K 1 --replicas 12 --sweep-replicas 12 \
    --out reports/data/item9e_md_acetanilide30_1K.json
$PY $MDX --molecule acetanilide24 --replicas 48 --equilibration-ps 0.5 --out reports/data/item9c_md_acetanilide24.json
$PY $MDX --molecule acetanilide24 --replicas 12 --sweep-replicas 12 --out reports/data/item9d_md_acetanilide24_eqsweep.json
$PY $MDX --molecule acetanilide24s8 --replicas 48 --equilibration-ps 0.5 --out reports/data/item9c_md_acetanilide24s8.json
$PY $MDX --molecule acetanilide24s8 --replicas 12 --sweep-replicas 12 --out reports/data/item9d_md_acetanilide24s8_eqsweep.json
$PY benchmarks/md_populations/forces.py --molecule butane
$PY -c "from benchmarks.md_populations.forcefield import build_force_fields as b; b('butane', legs=['fitted_ridge'])"
$PY benchmarks/md_populations/stability.py --molecule butane
$PY $MDX --molecule glycol --equilibration-ps 0.5
for m in butanol ccssco; do
  $PY benchmarks/md_populations/forces.py --molecule $m
  $PY benchmarks/md_populations/stability.py --molecule $m
  $PY $MDX --molecule $m
done
$PY benchmarks/md_populations/auto_ridge_table.py --note "<the note in the committed record>"
$PY $V/cancellation_table.py
$PY $V/export_faithfulness.py
$PY $V/cancellation_invariance.py --part all --out reports/data/cancellation_invariance.json

# --- checks
$PY $V/v1_regression.py --json /tmp/v1.json     # worst |delta| 5.556e-07; 180 leaves, 0 changed vs reports/data/v1_regression.json
$PY -m pytest -q -p no:randomly                  # 1520 passed, 4 skipped; leaves the tree clean
```

`export_faithfulness_pre_eref_fix.json` and `floor_lottery_pre_eref_fix.json`
are `git show e66aab1:reports/data/<name>.json`, byte for byte.

## 15. Audit merges, the v1 regression and the suite

- **Audit moved twice while this change ran.** Both merges came before any
  Phase 2 re-derivation:
  - 8ad4278, the CLI floor, merged at b2adc46;
  - f9c0b86, the CV folds keyed on the points, merged at 4e3682e.

  Every Phase 2 number is on the keyed folds. The suite-rewritten butanol
  frcmods were restored before the second merge.
- **The `d = 1` v1 regression is exact.** On the final tree:
  - worst |delta| over every comparison is **5.556e-07**, against the 1e-6
    requirement;
  - compared with the committed `reports/data/v1_regression.json`, 180
    leaves, **0 changed**.
- **The suite**, on the committed tree: **1520 passed, 4 skipped, 0 failed**.
  The four skips are environmental and predate this change:
  - no fit run tree for the 24° rerun;
  - the chemistry stages are present;
  - docs dependencies are not installed;
  - butane has no non-driven rotamer.
- **A full suite run leaves the tree clean.** Checked twice with
  `git status` after the run: no frcmod or record rewritten.
- **Production code is unchanged.** Nothing under `parametrizani2/` changed
  in this change. `mm_starts` stays `"single"` and `mm_mode` stays
  `"relaxed"`.
