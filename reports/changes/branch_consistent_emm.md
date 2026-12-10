# Branch-consistent `E_MM`: the MM side is now the lowest restrained minimum at every node (2026-12-09)

**This is the third change to the floors.** The first was the floor
definition (2026-12-06, `DESIGN 3.2a`). The second was the A-P1 sidecar
definition (2026-12-08, `reports/changes/ap1_sidecar.md`). Every delta below
says which change it belongs to. Two more causes moved in the same pass, and
each is kept on rows of its own:

- **the platform switch**: the type-level sidecar is now single-pointed on
  OpenMM's CPU platform instead of whatever OpenMM picked (OpenCL, single
  precision, on the development machine);
- **the export decimals**: `topology.DEFAULT_PK_DECIMALS` / `DEFAULT_PHASE_DECIMALS`
  went 4 / 4 → 7 / 6, an owner decision of 2026-12-09 (DESIGN 3.8h).

`mm_mode` is still `"relaxed"`. This is an optimiser-correctness fix to the
relaxed scan, not a change of definition: a relaxed scan's `E_MM` at a node is
meant to be the **lowest** restrained MM minimum at the node's target angles,
and on two of the seven grids it was not.

## 1. The defect, measured on all seven grids (Part A)

**What was wrong.** Each grid node's MM side was minimised from one start. For
the three development grids that start was the generator's start, chosen for
the lowest *reference* energy. For the four `unseen` grids it was
`parametrizani2.mm` from the same single start.

- On the zeroed-torsion MM surface, a coordinate that nothing drives can have
  several restrained minima at the same target angles. Examples: the hydroxyl
  rotor of 1-butanol (2,3,4,14) and of ccssco (3,4,5,13), and acetanilide's
  acetyl methyl.
- So a node could keep a higher minimum than its own neighbours had found.
- On an achiral molecule this shows up as a mirror-symmetry violation of
  `e_mm`. That is the mechanism of audit findings 2 and 9.

**The fix** is `benchmarks/ground_truth/branch_consistent_emm.py`, a
neighbour-seeded multi-start.

- At every node, the restrained MM minimisation is re-run from:
  - the node's own `geom_mm`;
  - its `geom_ref`;
  - the `geom_mm` of each grid neighbour, using periodic lattice adjacency
    along every driven dihedral.
- Each start is first put exactly on target.
- The run uses the grid's own engine and settings:
  - `generate.OpenMMEngine` at index level for the three development grids;
  - `mm.RestrainedMinimizer` at type level for the four `unseen` grids;
  - k = 1000 kJ/mol, CPU platform, `angle_tol_deg` 10.
- It keeps the **lowest restrained objective** (`E_MM` + restraint penalty, the
  function the minimiser minimises) among the candidates within tolerance. A
  node is replaced only if this beats the stored value by more than
  `IMPROVE_TOL_KCAL` = 1e-3.
- Sweeps are Jacobi sweeps: every node is seeded from the previous sweep's
  geometries. They run to a fixed point.
- A separate verification sweep over the written grids then improves **0
  nodes on every grid**
  (`reports/data/branch_consistent_emm_verify.json`).

| grid | d | nodes improved / usable | sweeps to fixed point (with updates) | `E_MM` gain median / p95 / max (kcal/mol) | won by | wall (8 workers) |
|---|---|---|---|---|---|---|
| butane | 1 | **0 / 36** | 1 (0) | — | — | 1 s |
| 1-butanol | 2 | **254 / 576** (44%) | 4 (3) | **0.150 / 0.577 / 1.001** | neighbours 254, self/ref 0 | 15 s |
| ccssco | 3 | **1398 / 5832** (24%) | 3 (2) | **3.214 / 4.798 / 4.997** | `geom_ref` 342, neighbours 1054, self 2 | 177 s |
| acetanilide (30°) | 2 | **2 / 144** | 2 (1) | 0.298 / 0.298 / 0.298 | neighbours 2 | 4 s |
| acetanilide24 | 2 | **2 / 225** | 2 (1) | 0.230 / 0.230 / 0.230 | `geom_ref` 1, neighbour 1 | 6 s |
| acetanilide24s8 | 2 | **2 / 225** | 2 (1) | 0.172 / — / 0.229 | neighbours 2 | 6 s |
| glycol | 3 | **0 / 1728** | 1 (0) | — | — | 30 s |

No grid came near the 2 h stop. The whole measurement, verification included,
is under 10 minutes.

How to read the gain column:

- Selection is by the objective, so `E_MM` itself can rise at a replaced node.
  It did at 2 butanol nodes (max +0.0031) and 7 ccssco nodes (max +0.026), in
  each case with the objective lower.
- Conversely, the verification sweep sees ccssco candidates whose `E_MM` is up
  to 0.436 lower but whose objective is not. These are not taken.

The geometry change at a replaced node is a different rotamer, not a nudge:
Kabsch RMSD old → new median 1.15 Å (butanol), 1.03 Å (ccssco) and 0.40–0.53 Å
(acetanilides).

**Mirror symmetry**, RMS over mirror pairs, from
`reports/data/branch_consistent_emm.json`:

| grid | `e_mm` before → after | `delta` before → after |
|---|---|---|
| ccssco | **0.5432 → 0.0021** | **0.5438 → 0.1248** |
| 1-butanol | 0.0007 → 0.0006 | 0.0075 → 0.0075 |
| acetanilide24s8 | 0.0055 → 0.0007 | 0.4007 → 0.4006 |
| others | unchanged | unchanged |

The ccssco `delta` mirror violation that remains (0.125) is the **reference
side's** own, which is untouched; see §5. The tolerance was checked rather than
assumed:

- Restart noise (a node re-minimised from its own `geom_mm`) has p95
  2.3e-4–2.7e-4 and max 6.3e-4 on the committed grids, and 9.9e-4 after the
  fix (ccssco).
- Improved counts are flat between tolerances 1e-3 and 3e-3: butanol 161/161
  in sweep 1, ccssco 1367/1359.

**What was regenerated**, for the five grids that changed:

- `geom_mm`;
- the MM angles, driven and per-instance;
- `e_mm` and `e_mm_restraint`;
- the type-level sidecar, by `type_level_emm.py --emm-at geom_mm`, now on CPU.

**The superseded MM side is kept diffable**, per grid, in
`benchmarks/ground_truth/superseded/pre_branch_fix/<name>_mm_side.npz`:

- the index-level arrays and `geom_mm`;
- the superseded type-level sidecar.

`e_ref`, `geom_ref` and `e_gaff2` did not move on any grid, and the GAFF2
baselines are byte-identical.

**The guards.** Every ground-truth guard passes on the new grids:

- the `E_MM` mirror guard (limit 0.01, measured max 0.0021). It **rejects**
  the superseded ccssco at 0.543, so it would have caught this;
- the surface checks;
- the hysteresis bounds;
- unseen identity sidecars;
- superseded-diff provenance.

`tests/test_branch_consistent_emm.py` pins:

- the counts;
- the fixed point;
- the tolerance plateau;
- the mirror guard;
- the platform-switch deltas;
- the shared floors.

## 2. The platform switch, separated

The committed development sidecars were single points on **OpenCL, single
precision**, which is what OpenMM picks by default on the development machine.

- `type_level_emm.py` now pins `--platform CPU` (`PLATFORM_DEFAULT`) and
  records the platform in the sidecar metadata.
- `branch_consistent_floors.py` measures the switch on its own. It re-single-
  points the **superseded** `geom_mm` on CPU and fits that (stage
  `platform_only`).
- Effect: the sidecar moves by at most 3e-5 kcal/mol (butanol max 9.6e-6) and
  no floor moves by more than 6e-7. Butane, which the branch fix did not touch,
  moves by the platform switch only: shared floor +1.9e-7, production +1.8e-7.

**Collateral.** `benchmarks/validation/ap1_sidecar.py` and `mm_mode_butane.py`
build their single points through the same minimiser class, so they now also
get CPU by default. Their committed records are frozen, as stated in their
docstrings, and were not re-run.

The index-level `e_mm` of the **unimproved** development-grid nodes are still
the OpenCL values the grids were generated with. Only replaced nodes are CPU
values. The restart noise above (≤ 1e-3) bounds the mismatch.

## 3. Floors and production fits, old → new

Source: `benchmarks/validation/branch_consistent_floors.py` →
`reports/data/branch_consistent_floors.json`. It has three stages per grid:

| stage | what it is |
|---|---|
| `superseded` | the grids at `e941c86` |
| `platform_only` | the superseded `geom_mm`, sidecar single-pointed on CPU |
| `branch_fix` | the grids as committed now |

`floor_definition.json`, regenerated, agrees with `branch_fix` to the last bit.

### Floors

- The shared floor is the basis minimum (DESIGN 3.2a), with
  `gtfit.FLOOR_SETTINGS_OVERRIDES` ridge-off.
- The platform switch moved no floor by more than 6e-7. Every delta below is
  the branch-consistency fix, except butane's, which is the platform switch
  alone.

| grid | `shared` floor | Δ | `nominal` (index) | `nominal` (type) | GAFF2 baseline |
|---|---|---|---|---|---|
| butane | 0.0039 → **0.0039** | +1.9e-7 (platform only) | 0.0171 → 0.0171 | 0.0170 → 0.0170 | 0.0693 (unchanged) |
| 1-butanol | 0.2024 → **0.1877** | **−0.0147** (7.3% tighter) | 0.2979 → **0.2651** | 0.3195 → **0.2782** | 0.7615 (unchanged) |
| ccssco | 1.4986 → **1.0258** | **−0.4727** (31.5% tighter) | 1.7536 → **1.2376** | 1.7536 → **1.2376** | 2.6769 (unchanged) |
| acetanilide (30°) | 0.6591 → **0.6564** | −0.0027 | 1.6125 → 1.6056 | 1.6125 → 1.6056 | 1.9104 (unchanged) |
| acetanilide24 | 0.7979 → **0.8345** | **+0.0366 (looser)** | 1.7352 → 1.7325 | 1.7352 → 1.7325 | 2.7501 (unchanged) |
| acetanilide24s8 | 0.5355 → **0.5905** | **+0.0551 (looser)** | 1.5760 → 1.5736 | 1.5760 → 1.5736 | 2.6294 (unchanged) |
| glycol | 0.5991 | 0 (no node improved) | 0.6955 | 0.6955 | 1.1635 (unchanged) |

**Why two floors got looser.** A lower `E_MM` at a node does not have to lower
the floor.

- The floor is a least-squares fit of `delta = E_ref − E_MM`. Lowering `E_MM`
  at a node *raises* `delta` there, and whether that fits better depends on
  whether `E_ref` is consistent with the new branch.
- On the 24° acetanilide grids, the 2 replaced nodes put the acetyl methyl
  into a lower MM rotamer. Their reference side stayed in the old basin, and
  the reference side of those grids is the part this task did not touch (§5).
- So `delta` got *less* smooth there, and the floor rose by 0.037 / 0.055.
- This is a reference-limited floor reporting that it is reference-limited,
  not a regression in the MM side.

### Production fits

Production is `FitSettings()`: greedy term search, automatic ridge, on the
consistent set. The gap is production minus floor.

| grid | production fit | Δ | ridge λ | cancellation ratio | max\|PK\| | `cond` | gap to floor |
|---|---|---|---|---|---|---|---|
| butane | 0.0154 → 0.0154 | +1.8e-7 (platform) | 0 → 0 | 8.33 → 8.33 | 17.51 | 1.17e3 | 0.0115 → 0.0115 |
| 1-butanol | 0.2579 → **0.2268** | **−0.0312** | 1e-4 → **1e-5** | 4.43 → **8.54** | 5.63 → 9.77 | 3.25e4 → 3.88e4 | 0.0555 → **0.0391** |
| ccssco | 1.6886 → **1.0664** | **−0.6221** | 1e-3 → **1e-4** | 3.23 → **8.63** | 6.20 → 25.37 | 176 → 185 | 0.1900 → **0.0406** |
| acetanilide (30°) | 0.7875 → **0.8524** | **+0.0649 (worse)** | 1e-5 → 1e-5 | 9.63 → 9.57 | 48.46 → 41.11 | 456 → 844 | 0.1284 → **0.1960** |
| acetanilide24 | 1.0183 → **1.0009** | −0.0173 | 1e-4 → 1e-4 | 9.42 → 8.97 | 41.11 → 35.47 | 452 → 872 | 0.2204 → 0.1665 |
| acetanilide24s8 | 1.2155 → **0.7412** | **−0.4743** | 1e-3 → **1e-4** | 4.06 → **8.77** | 15.03 → 42.49 | 368 → 324 | 0.6801 → **0.1507** |
| glycol | 0.6916 | 0 | — | — | — | — | — |

What changed:

- **The automatic ridge now fires an order of magnitude weaker** on butanol,
  ccssco and acetanilide24s8. `ridge_auto` picks the smallest λ that brings the
  cancellation ratio under `cancellation_warn = 10`. On a cleaner surface a
  smaller λ suffices, so the shipped ratios now sit at 8.5–8.8, just under the
  threshold, where they were 3–4.
- That is the threshold doing what it says. It is still worth stating, because
  the shipped amplitudes grew: butanol max\|PK\| 5.63 → 9.77, ccssco 6.20 →
  25.37.
- **acetanilide production got worse by 0.065**, while its floor got slightly
  better. Same mechanism as the looser 24° floors. The greedy term search at
  the same λ lands on a different, worse subset once the two replaced nodes
  moved. It is reported, not tuned.

## 4. Part B — production had the same defect; the fix ships as an opt-in knob

**Production had the defect.** `driver.PointComputer.compute` minimised the MM
side of a `relax` point from one start: the geometry the conformer generator
picked for the reference side. The reference-relaxed geometry and the
generator's other usable candidates were already in hand and were thrown away.
That is the single-start minimisation that produced the grids' defect.

**What was implemented:**

- `mm.MMSettings.mm_starts`, with choices `MM_STARTS_CHOICES = ("single", "all_available")`.
  The default is `DEFAULT_MM_STARTS = "single"`, which is the behaviour before
  this change, bit for bit.
- `RestrainedMinimizer.run(..., extra_starts=None)`. Under `"all_available"` it
  minimises from the caller's start and from every extra start. It keeps the
  lowest restrained objective (`E_MM` + restraint penalty), which is the
  selection the grids now use.
- Duplicate starts are not minimised twice.
- Under `"single"`, extra starts are ignored. The result records
  `meta["n_extra_starts_ignored"]` and nothing else.
- `meta` records `mm_starts`, `n_starts_tried`, `selected_start` and
  `objective_gain_over_generator`.
- `single_point_at_reference` ignores extra starts, because there is nothing to
  minimise.
- `driver.PointComputer.compute` passes `reference` (the reference-relaxed
  geometry) plus every `ok` candidate as `candidate:<label>`. It does so only to
  engines that declare `accepts_extra_starts`. An engine without that attribute
  is called exactly as before.
- Tests: `tests/test_mm_starts.py` (9).
  - Default and choices are pinned.
  - On four 1-butanol nodes, `all_available` returns exactly the lowest of
    three independently minimised starts.
  - The default ignores extra starts.
  - Duplicates are minimised once.
  - `single_point_at_reference` is unchanged.
  - The driver passes the right starts, and only to engines that accept them.
- No CLI flag was added, because `cli.py` is not this change's to edit. The
  methods.md text is in §9.

**Measured** with `benchmarks/validation/mm_starts_production.py` →
`reports/data/mm_starts_production.json`. This is a fresh small production fit
on 1-butanol:

- 96 Sobol points at a 15° grid step, seed 0, 4 generator starts.
- ANI-2x on CPU, `OMP_NUM_THREADS=1`, 4 workers.
- Two runs that differ only in `mm_starts`.
- The reference side was identical in both runs (`e_ref_identical: True`), so
  every difference is the MM side.

| | `single` | `all_available` |
|---|---|---|
| points ok | 96/96 | 96/96 |
| starts minimised per point | 1 | **5** (all 96) |
| restrained objective, single − all | — | **never higher** (0 points > 1e-6); lower at 71; lower by > 1e-3 at 36; median 1.1e-5, p95 0.341, max 0.666 kcal/mol |
| `E_MM`, single − all | — | lower at 62 points (> 1e-3 at 36, > 0.01 at 33, > 0.1 at 18); **higher at 13 points, by more than 1e-4 at 8 and more than 1e-3 at 1** (0.0025 kcal/mol) |
| start that won | — | generator 20, reference 27, other candidates 49 |
| MM wall time per point, median | 0.019 s | 0.093 s (**×4.95**) |
| whole point wall time (ANI-2x dominates) | 7.14 s mean | 7.31 s mean (**×1.023**) |
| fit: `rmse_train` / `rmse_cv` | 0.2431 / 0.3106 | 0.2808 / 0.3373 |
| fit scored on the full 576-node branch-consistent grid | 0.3483 | **0.3067** |
| fit: free parameters, cancellation ratio | 21, 3.12 | 15, 1.74 |

**Decision: the default stays `"single"`.** The bar for making it the default
was lower-or-equal `E_MM` with the same restraint. It is not met at every
point. One point at (−15°, −30°) has `E_MM` higher by 0.0025 kcal/mol.

- At that point the two objectives differ by only 1.2e-5. The winning start
  (`reference`) traded 0.0025 of restraint penalty for 0.0025 of `E_MM`.
- That looks like two stopping points in one flat valley at the minimiser's
  0.001 kJ/mol/nm tolerance, not two basins.
- It is still the measured result. Changing the selection rule to pass it
  would be tuning, so I did not.

The other reasons are not small either:

1. **The GAFF2 baseline would not get the same policy.** `cli._gaff2_twin`
   builds a second `RestrainedMinimizer` from the same `MMSettings`, so it
   inherits `mm_starts`. But `cli._compute_gaff2_baseline` calls
   `twin.run(p.target, geom_mm)` with no extra starts.
   - Under `"all_available"`, `E_GAFF2` would be single-start from `geom_mm`
     while `E_MM` is best-of-5. The reported "improvement over GAFF2" would then
     compare a corrected surface with an uncorrected one.
   - **It is not one code path.** Parity needs `cli.py` to pass the same starts.
     It also needs the generator's candidates kept on the point, since today they
     are not stored on `PointResult`, or `E_GAFF2` computed inside
     `PointComputer`. That is not this change's file.
   - The module docstring of `mm.py` says this. `meta["n_starts_tried"]` on the
     twin's result shows it.
2. **The training-set numbers get worse while the true error gets better.**
   `rmse_train` rises 0.2431 → 0.2808 and `rmse_cv` 0.3106 → 0.3373. Against
   the full branch-consistent grid the fit improves, 0.3483 → 0.3067.
   - A user who compares runs by CV RMSE, which is what the CLI prints, would
     read the fix as a regression.
   - That needs saying in the docs before it ships as a default.

**What it would cost if adopted:** ×4.95 MM time per point, which is ×1.023
of a whole point, because ANI-2x dominates. At `d = 2` with 4 starts that is
about 0.07 s per point.

**Rerun:**
`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/validation/mm_starts_production.py --molecule butanol --n-points 96 --workers 4`
(wall time 363 s).

## 5. The reference side: measured, not fixed (Part C)

`benchmarks/validation/reference_branch_check.py` runs the same check on the
**reference** side → `reports/data/reference_branch_check.json`.

- At every node, the grid's own constrained ANI-2x protocol is run from:
  - the node's `geom_ref`, as a control;
  - its `geom_mm`;
  - each grid neighbour's `geom_ref`.
- The protocol is `ReferenceOptimizer` with the settings in the grid's
  `meta["reference"]`, on CPU, float64.
- Each start is placed exactly on target by `SetDihedralDeg`, because
  `FixInternals` cannot drive a torsion.
- Jacobi sweeps run to a fixed point.
- **No reference-side data was regenerated.**

| | acetanilide (30°, 144 nodes) | 1-butanol (576 nodes) |
|---|---|---|
| control: self-restart − stored | exactly 0.0 at every node | exactly 0.0 at every node |
| nodes above the best found, sweep 1, > 1e-3 | 87 | 275 |
| ... > 0.01 | **42** | **1** |
| ... > 0.1 | 28 | 1 |
| ... > 0.5 | **16** | 0 |
| ... > 1 / > 2 / > 5 | 8 / 8 / 2 | 0 / 0 / 0 |
| improved at the fixed point (> 1e-3), sweeps | 91, 4 sweeps | 305, 5 sweeps |
| improvement median / p95 / max | 0.0094 / 2.874 / **5.490** | 0.0017 / 0.0040 / **0.128** |
| won by | `geom_mm` 26, neighbours 65 | `geom_mm` 29, neighbours 276 |
| wall time | 274 s at 8 workers (825 s at 4 on the recorded rerun) | 385 s at 8 (748 s at 4) |

**Reading the counts.**

- The control reproduces the stored energy exactly.
- Different starts that converge into the *same* basin still differ by about
  1e-3–5e-3, because they are converged to `fmax` 0.01 from different sides.
  So the counts at 1e-3 measure convergence spread.
- The counts at **0.01 and above are the branch defects.**
- 1-butanol's reference side is clean: one node above 0.01, at (30°, 0°),
  0.128 kcal/mol.

**The audit's acetanilide node is found.** At (120°, 120°) the stored `E_ref`
is **5.4901** kcal/mol above the best found, against the audit's 5.4934.

- Its mirror (−120°, −120°) is 5.4890 above.
- Both are found by the node's own `geom_mm` and by 3 of its 4 neighbours, so
  the lower basin is not hard to reach.
- The 0.0033 difference from the audit's figure is the convergence spread
  above.

**Mirror symmetry of the reference side with every improvement applied** is
recorded per grid in the JSON (`mirror_symmetry`). This is what a
branch-consistent reference side would give. It is a measurement, not a
regenerated grid.

| mirror RMS over all nodes (kcal/mol) | acetanilide | 1-butanol |
|---|---|---|
| `e_ref` as stored | 0.4805 (max 3.121) | 0.0075 (max 0.128) |
| `e_ref` with every improvement applied | **0.0003** (max 0.0015) | **0.0002** (max 0.0025) |
| `delta` as stored | 0.4804 | 0.0075 |
| `delta` with every improvement applied | **0.0006** | **0.0007** |

So acetanilide's whole 0.48 kcal/mol mirror violation is reference-side
branch selection, and it is removable by the protocol's own optimiser from
starts the grid already has. `mirror_by_surface.json` quotes acetanilide's
`e_ref` at 0.4873. That is the same quantity over the 140 nodes that are not
their own mirror image. This table counts all 144.

What this means for the floors: acetanilide's `shared` floor is
**reference-limited**. Sixteen nodes are more than 0.5 kcal/mol above a
minimum the protocol itself reaches from a neighbour. Fixing that side is a
separate task. It needs ANI-2x reruns, and it moves `e_ref`, which this task
was told not to touch.

## 6. The MD/export cluster, regenerated once, at 7/6 decimals

The whole cluster was regenerated in one pass on the branch-consistent grids
at the new export precision:

- 17 frcmods;
- `md_populations_{butane,butanol,ccssco}_{forces,stability}.json`;
- `item9b_md_{acetanilide,butanol,ccssco,glycol}.json`;
- `item9c_md_acetanilide{30_replicas,24,24s8}.json`;
- `item9d_md_acetanilide{30,24,24s8}_eqsweep.json`;
- `item9e_md_acetanilide30_1K.json`;
- `auto_ridge_table.json`, `cancellation_table.json`,
  `export_faithfulness.json`, `cancellation_invariance.json`.

The protocols are unchanged. The item 9 records were run with the flags that
produced the published ones (`--equilibration-ps 0.5`, 48 or 12 replicas).

**The protocol was reproduced.** Every GAFF2 leg is bit-identical to its
previous record, and GAFF2 does not depend on the fit.

**Integrity checks after the run:**

- All 17 frcmods are at 7 PK / 6 PHASE decimals.
- `cancellation_table.py`'s three-way cross-check agrees on all six rows: live
  refit, frcmod on disk, and `md_populations_*_forces.json`.
- `export_faithfulness`'s 7-decimal sweep point equals the read-back of every
  committed frcmod (rel 1e-9).
- A re-run of the butane, butanol and glycol groups reproduced every JSON
  except `elapsed_s`, and all 17 frcmods byte for byte.

**One defect in the first pass was found and fixed:**

- `ccssco_fitted_nominal.frcmod` came out at **4** decimals, and the first
  `stability_ccssco` run used 4-decimal ccssco frcmods for its `fitted` and
  `fitted_nominal` legs.
- That run started inside the seven seconds of a `git merge`
  (12:35:22–12:35:29, which rewrote every modified file in the worktree). I
  could not establish the exact mechanism.
- The whole ccssco group and its consumers were re-run.
  - `md_populations_ccssco_forces.json`, `item9b_md_ccssco.json`,
    `export_faithfulness.json` and `cancellation_invariance.json` came out
    identical.
  - `md_populations_ccssco_stability.json` changed in its `fitted` ladder
    (100 K mean 121.9 → 127.1 K). The committed file is the clean re-run.

### Amplitudes and auto-ridge

| quantity | before | **after** | cause |
|---|---|---|---|
| auto ridge 1-butanol: λ / ratio / max\|PK\| / fit | 1e-4 / 4.43 / 5.63 / 0.2579 | **1e-5 / 8.54 / 9.77 / 0.2268** | branch |
| auto ridge ccssco | 1e-3 / 3.23 / 6.20 / 1.6886 | **1e-4 / 8.63 / 25.37 / 1.0664** | branch |
| auto ridge butane | 0 / 8.33 / 17.51 / 0.0154 | 0 / 8.33 / 17.51 / 0.0154 (2e-7) | platform |
| nominal export RMSE 1-butanol / ccssco | 0.3220 / 1.7546 | **0.2796 / 1.2388** | branch |
| 1-butanol `shared` raw: cond / sum\|PK\| / max\|PK\| / range / ratio | 3.25e4 / 3864.79 / 951.30 / 6.92 / 559x | **3.88e4 / 3921.12 / 985.64 / 6.64 / 590x** | branch |
| ccssco `shared` raw | 1.76e2 / 291.73 / 75.47 / 15.99 / 18.2x | **1.85e2 / 199.79 / 44.67 / 14.54 / 13.7x** | branch |
| ccssco `nominal` | 1.059 / 11.24 / 2.58 / 15.04 / 0.75 | **1.062 / 9.76 / 2.54 / 13.66 / 0.71** | branch |
| 1-butanol `nominal` | 1.033 / 4.28 / 1.53 / 6.62 / 0.65 | **1.034 / 4.23 / 1.45 / 6.48 / 0.65** | branch |
| butane `shared` max\|PK\| | 17.511491 | 17.511287 | platform (cond 1165 amplifies the 3e-5 sidecar shift) |
| butane per-type vs total correction range | 35.0108 vs 3.1567 | 35.0104 vs 3.1567 | platform |
| cells of the original DESIGN 3.8a table disagreeing | 21 of 30 | **26 of 30** | branch: 2 butanol cells right again, 7 ccssco cells wrong |

### Export faithfulness (the decimals row is separate)

| configuration | before (4/4, old fit) | regenerated fit at 4/4 (**branch only**) | **shipped 7/6** (branch + decimals) |
|---|---|---|---|
| 1-butanol raw (reference) | 9.9571e-04 | 7.6169e-04 | **1.0752e-05** |
| 1-butanol + auto ridge (ships) | 3.2323e-04 | 3.6556e-04 | **3.3142e-07** |
| 1-butanol nominal | 1.1381e-04 | 1.4425e-04 | **1.3304e-07** |
| butane raw = + ridge | 2.5692e-04 | 2.7087e-04 (platform) | **2.7098e-07** |
| ccssco raw | 3.2489e-04 | 3.9521e-04 | **5.1184e-07** |
| ccssco + auto ridge | 3.8788e-04 | 2.3195e-04 | **3.9567e-07** |
| margin of the reference config inside 0.05 | 50.2x | 65.6x | **4650x** |

DESIGN 3.8h predicted 8.08e-06 for the reference configuration at 7
decimals. It measures **1.08e-05**, because the regenerated raw 1-butanol fit
is PHASE-limited at 6 decimals:

- phase-only 1.07e-05 against PK-only 2.9e-07;
- `max|PK|` 986.

Every configuration is inside the published 6e-05.

### MD verdicts

The single-replica 10 ps sustained mean is **not a precise instrument**, and
this regeneration measured how imprecise it is.

- Glycol's grid did not change at all. Its ridge leg moved
  **322.8 → 301.8 K** from the decimals change alone: a 1e-4 kcal/mol
  re-rounding of the parameters puts the trajectory on a different path.
- So a single-replica sustained mean carries about ±20 K of
  trajectory-to-trajectory spread.
- Single-replica differences of that size, in either direction, are not
  attributable to the branch fix. The 48-replica rows (item 9c) are the ones
  to read.

| record / leg | before | **after** | cause |
|---|---|---|---|
| butane stability, `fitted` (5/10 ps equilibration) | **fails at 1 K** (3.0e9 K), minimisation 500 steps, bond 1.46 (pre-A-P1 record) | **every target 1–300 K ok**; minimisation 8 steps, bond 1.001, intact | A-P1 (the record was stale) |
| 1-butanol stability, `fitted` | fails at every target; bond 1.188, intact | fails at every target; **bond 1.354, broken** | branch |
| ccssco stability, all legs | ok at every target | ok at every target (`fitted` bond 1.005 → 1.037) | branch |
| item 9b 1-butanol `fitted_ridge` sustained | 305.1 K | 299.9 K | branch (single replica) |
| item 9b ccssco `fitted` / `fitted_ridge` sustained | 311.4 / 323.6 K | 303.7 / 283.0 K | branch (single replica) |
| item 9b acetanilide `fitted` / `fitted_ridge` sustained (0.5 ps) | 352.0 / 354.1 K, **unfaithful** | 322.1 / 309.5 K, **faithful** | branch (2 nodes) + decimals; single replica |
| item 9b glycol `fitted_ridge` sustained | 322.8 K | 301.8 K | **decimals only** (grid unchanged) |
| item 9c acetanilide 30°, 48 replicas: `fitted` / `fitted_ridge` | 332.5 / 322.1 K | 330.1 / 316.3 K | branch |
| item 9c acetanilide 24°, 48 replicas | 372.7 / 309.9 K | 368.0 / **327.9 K** | branch |
| item 9c acetanilide 24°/8 starts, 48 replicas | 310.1 / 292.2 K | 314.9 / 296.9 K; ridge `every_replica_faithful` **True → False** | branch (λ 1e-3 → 1e-4) |
| item 9d equilibration sweep, acetanilide 30° at 5 ps: `fitted` / `ridge` | 296.7 / 303.7 K | 302.8 / 297.2 K | branch |
| item 9d acetanilide 24° at 5 ps | 298.9 / 295.8 K | 306.5 / 293.6 K | branch |
| item 9d acetanilide 24°/8 at 5 ps | 298.9 / 298.9 K | 299.9 / 288.0 K | branch |
| item 9e acetanilide 30° at 1 K: `fitted` / `ridge` sustained | 1.536 / 1.392 K | 1.499 / 1.379 K | branch |

The 9d/9e conclusions hold at every equilibration length: by 5 ps every leg is
within the 15% band, and at a 1 K target both fitted legs read 1.4–1.5 K
against GAFF2's 1.0.

### `cancellation_invariance.json`: what each diagnostic predicts, re-measured

`benchmarks/validation/cancellation_invariance.py` was re-run on the
regenerated cluster. The blow-up outcome now has 3 positives and **14**
negatives (13 before). The extra negative is butane's current export,
which had no recorded outcome until its stability record was re-run (§6).

| diagnostic | fit-time? | blow-up gap, before → **after** | separates? | ρ vs 0.5 ps excess, before → **after** |
|---|---|---|---|---|
| **cancellation ratio** | yes | 30.4x → **37.0x** | yes | 0.92 → **0.82** |
| max\|Z\| | yes | 6.6x → 10.9x | yes | 0.82 → 0.55 |
| max single-torsion torque | yes | 4.0x → 6.6x | yes | 0.60 → 0.13 |
| torque / reference gradient | yes | 10.8x → 20.4x | yes | 0.62 → 0.13 |
| summed-correction gradient / reference gradient | yes | 0.80 → 0.80 | no | 0.40 → −0.07 |
| max Cartesian force, any node | yes | 0.22 → 0.23 | no | 0.65 → 0.25 |
| Cartesian force at the MD start node | yes | 0.19 → 0.86 | no | 0.68 → 0.17 |
| recorded total force at the MD start node | no | 0.24 → **1.06** | **no → yes, by 6%** | 0.68 → 0.17 |
| recorded bond strain under minimisation | no | **31.4x → 0.0009** | **yes → no** | 0.53 → 0.62 |

Spearman(ratio, max Cartesian force) over all 17 legs went 0.71 → 0.68.

**The verdict "no fit-time diagnostic predicts the recorded failures better
than the ratio" holds, more clearly than before.** The ratio is first on
both outcomes. Nothing needs adding to `FitResult`.

Two statements in `reports/changes/cancellation_invariance.md` §3 no longer
hold.

1. **"Recorded bond strain under plain minimisation separates the blow-ups
   with a 31.4x gap" is false at the shipped decimals.**
   - Glycol's raw export blows up (its ladder now reaches 4e9–5e11 K), yet
     its bond strain under minimisation went **0.1544 → 3.3e-5**.
   - Glycol's grid did not change, so this is the **decimals change alone**.
   - The 15% stretch was 4-decimal rounding of a 1068x-cancelling series: an
     error of about 1e-4 per term across 3285 kcal/mol of amplitude.
   - So that separation was partly an artefact of the old writer.
   - The statement "the only diagnostic that matches the ratio is not
     available to a fit" now has no diagnostic to refer to.
2. **"The recorded node force does not separate the blow-ups" is now false,
   narrowly.**
   - 1-butanol's raw export (the mildest blow-up) rose 15.5 → 39.4
     kcal/mol/Å.
   - ccssco's raw export (the strongest integrable one) fell 65.0 → 37.1.
   - The gap is 1.06x over three positives, against the ratio's 37x. The
     test now asserts that rather than the old statement.

SUMMARY §-1's "the transient ranks exactly with the node force" is weaker
again: node-force ρ against the 0.5 ps excess went 0.68 → **0.17**, while
the ratio's is 0.82.

## 7. Claims that did not survive, or got worse

Plainly, and with the numbers:

1. **Two floors got looser.**
   - acetanilide24 shared went 0.7979 → **0.8345** and acetanilide24s8
     0.5355 → **0.5905**.
   - On each grid the fix lowered `E_MM` at two nodes. It did not touch their
     `E_REF`, whose own branch error Part C measures, so `delta` got rougher
     there.
2. **acetanilide's production fit got worse**, 0.7875 → **0.8524**. Its gap
   to the floor went 0.1284 → 0.1960, and the greedy-minus-basis gap
   0.1215 → 0.1933.
3. **"The greedy-minus-basis gap is several times worse on the unseen
   molecules" weakened again**, from 3.5x to **2.6x**.
   - Butanol's gap rose 0.0158 → 0.0210, so the development gaps are no longer
     all under 0.02.
4. **Finding 19's sharpest form, "some row order beats the published floor on
   all five grids", holds on four.**
   - ccssco's lottery collapsed: the spread went 0.0103 → **5.4e-5**.
   - The stored order is now below all 50 permutations.
5. **The ccssco d=3 noise floor fell from 0.54 to 0.12 kcal/mol.**
   - 0.5442 of reference "noise" was the MM side's own branch error. `e_mm`'s
     mirror RMS went 0.5436 → 0.0021.
   - So differences between 0.12 and 0.54 kcal/mol on ccssco are now
     resolvable. The claims that used 0.54 as a "do not resolve below" bar were
     conservative, not wrong.
6. **The d=3 learning curve crosses 0.1 at N = 480, the probe's own stopping
   point** (it crossed at 600 before).
   - So "never within 0.1 of its floor at any budget tested" is again not
     literally true at the budget the probe stopped at.
   - The curve is also monotone now.
7. **Finding 12's "2.09x ridge cost at 1e-3" has no acetanilide grid behind it
   any more.** The 8-start 24° grid's ridge stops at 1e-4, so the largest
   cost on the acetanilide grids is **1.11x**.
8. **The ridge got weaker where it fires.** The shipped cancellation ratios
   are now 8.5–8.8 on butanol, ccssco and acetanilide24s8, against 3.2–4.4.
   - Each is the first ladder rung under `cancellation_warn = 10`.
   - ccssco's shipped `max|PK|` rose 6.20 → **25.37** kcal/mol.
   - All three still integrate and hold the thermostat (§6).
9. **"Leave-one-out fits a worse surface on ccssco" did not survive.** On the
   20-run N = 30 sample, LOO 2.0357 against 5-fold 2.0620 is within noise
   (sds 0.47 / 0.55). LOO still takes wider models.
10. **"A non-driven instance permutation is costly" weakened on 1-butanol.**
    - The damage went 1.1765 → **0.2229** kcal/mol and the ratio 5.2x → 1.9x.
    - It is still 4.5x the 0.05 convergence tolerance, and still invisible in
      training (0.018).
11. **1-butanol's raw export now breaks a bond under plain minimisation**:
    bond ratio 1.188 → 1.354, `intact` True → False. It already failed every
    MD target, so the verdict is unchanged, but the minimisation symptom is
    worse.
12. **acetanilide24s8's ridge leg is no longer faithful on every one of 48
    replicas** (`every_replica_faithful` True → False). This follows λ
    1e-3 → 1e-4.
13. **The 0.5 ps single-replica "declared failure" on acetanilide 30° no
    longer reproduces.**
    - Both fitted legs now read faithful at 0.5 ps: 352.0 → 322.1 K and
      354.1 → 309.5 K.
    - The finding it illustrated (finding 18, the 0.5 ps transient) is carried
      by the 48-replica and equilibration-sweep records, which still show it.
    - Glycol shows that a single replica moves by about 20 K from a 1e-4
      re-rounding alone (§6).
14. **The export decimals bought 71x on the reference configuration, not
    160x.** The raw 1-butanol fit is PHASE-limited at 6 decimals. It is still
    inside 6e-05 by 5.6x.
15. **"No shipped configuration is faithful to 6e-05" is inverted.** Every
    configuration is, at the shipped 7/6. The audit's claim is still true of
    the 4-decimal writer, on both the old and the regenerated fits.
16. **"PK rounding dominates every ridged fit by >20x" (at 4 decimals) holds
    only at >10x on ccssco** (10.3x). The audit's "phase dominates the raw
    fits" is now gone from 1-butanol raw at 4 decimals too: PK leads 1.2x.
17. **Production keeps the defect by default.** See §4: `mm_starts="single"`
    stays the default, and the GAFF2 twin is a separate code path.


### Acetanilide MD: claims in the 24 deg / equilibration / cold-target tests

Re-read from the regenerated item 9b/9c/9d/9e records when the three
test files were re-pinned:

- `tests/test_acetanilide_24deg.py`;
- `tests/test_md_equilibration.py`;
- `tests/test_cold_target_equilibration.py`.

**The 24 deg step is now a significant regression for the force field
the package ships** (item 22).

18. **The n=6 collapse in the shipped frcmods (30 -> 24 deg).** The 30 deg ridged export's summed n=6 PK fell from 50.86 to 3.14 kcal/mol (largest term 15.47 -> 2.69), and the 24 deg one rose from 1.27 to 7.27 (0.67 -> 3.77). The 30 deg export is now the smaller one, so on the branch-fixed grid the alias alone does not inflate n=6; the 28x seen in the pre-fix `unseen_grid_checks.json` (52.1 vs 1.83, not regenerated) also needed the branch defect.
19. **"The 30 deg ridged export is unfaithful" (single published replica).** It moved from 354.1 K (ratio 1.18, outside the band) to 309.5 K (1.03, inside). The 24 deg "headline" contrast is gone: both steps pass, and the 24 deg leg (311.8 K) is 2.3 K further from the target.
20. **"The raw export is unfaithful at both steps."** The 30 deg raw export moved from 352.0 K to 322.1 K (ratio 1.074) and is now faithful. Only the 24 deg raw export (397.0 K) is outside the band. "Worse at 24 deg" still holds.
21. **"The 24 deg ridged export matches GAFF2's exceedance rate exactly, 22 K above it."** Over 48 replicas it now has 5 of 48 outside the band against GAFF2's 1 of 48, and is 39.9 K above GAFF2 on the paired mean (was 1 of 48 and 21.9 K). Its mean is still inside the band (ratio 1.093, was 1.033).
22. **"The 24 deg ridged export is measurably cooler than the 30 deg one" (paired, 48 replicas).** The sign flipped: -12.2 K (t = -3.37) became +11.6 K (t = +3.65). On the branch-fixed grids the 24 deg step is a significant regression for the force field the package ships. The raw export now moves the same way (+37.9 K, t = +10.86), not "the other way".
23. **"The single-replica verdict overstated the 30 deg defect."** Replica 0 now reads 309.5 K (inside the band) and agrees with the 48-replica mean of 316.3 K (ratio 1.055). It sits 0.36 SD below the mean, where it was 1.57 SD above. The exceedance rate no longer favours 24 deg: 4 of 48 at 30 deg against 5 of 48 at 24 deg (was 8 against 1).
24. **"The worst instantaneous excursion is halved at 24 deg."** The 30 deg ridged worst fell from 952.3 to 793.0 K and the 24 deg one rose from 659.9 to 986.8 K, so 24 deg is now 24% higher. The raw 24 deg worst (2142.1 -> 1523.4 K) is 2.7x GAFF2's 567.9 K (was 3.8x), so "more than 3x GAFF2" also failed. Only the ordering GAFF2 < 30 ridged < 24 ridged < 24 raw remains.
25. **"The published 30 deg MD numbers are reproducible; the frcmods came back byte for byte."** This was superseded on purpose. Fit RMSE moved 0.7806 -> 0.8498 (raw) and 0.7875 -> 0.8524 (ridged), unconstrained amplitude 2.4543 -> 0.2805, and the frcmods were rewritten at 7/6 decimals. The regenerated item 9b record agrees with the new values, and the GAFF2 baseline (1.9104) is unchanged.
26. **8-start grid: "on the 30 deg grid neither fitted leg was faithful", "no ridged replica leaves the band, better than GAFF2", "statistically indistinguishable from GAFF2".** The 30 deg legs are now faithful (309.5 / 322.1 K). One ridged replica of 48 leaves the band (was 0), the same as GAFF2's 1 of 48. The paired difference from GAFF2 is +7.8 K, t = +2.08 (was +3.1 K, t = +0.89). Both 8-start legs are still faithful.
27. **"The cancellation ratio finally drops below the warning threshold on 8 starts."** The 8-start ridged ratio rose from 4.06 to 8.77, just under 10 like 30 deg (9.57) and 24/4 (8.97). It is still the lowest, but by 0.2 rather than by half. Its max |PK| rose from 15.03 to 42.49, now above the 30 deg export's 41.11 rather than under 0.4x of it. The node-force part survives: 0.795 against 7.09 kcal/mol/A.
28. **Recipe: "the ridged leg improves monotonically 30 -> 24/4 -> 24/8" and "only 24/8 has both legs inside the band".** The step alone now moves the ridged leg away from the target (deviation 5.5% -> 9.3%; was 7.4% -> 3.3%). The 30 deg legs are also inside the band (1.055, 1.100). The recipe now buys closeness to the target (1.0% / 5.0% deviation), not faithfulness itself.
29. **"acetanilide is where an aliasing step met large n=6 amplitudes, which is why its MD failed."** Its worst unconstrained amplitude fell from 2.4543 to 0.2869 kcal/mol and its shipped n=6 content from ~51 to 3.1 kcal/mol, and its 30 deg MD no longer fails. The alias is still confined to acetanilide (glycol 0.0012, others 0).
30. **(md_equilibration) "The published 0.5 ps protocol puts several (>= 5) replicas out of band."** It now puts 4 of 36 replica-legs out (GAFF2 1, raw 2, ridged 1; was 6), against 0 at 5 ps. The equilibration-artefact finding itself holds: 31-39 K excess at 0.5 ps with t > 6, against +1.0 / +6.5 K with |t| < 1 at 5 ps.
31. **(md_equilibration) "The transient scales with the node force" (docstring of a passing test).** On the 24/4 grid the node force (5.2-6.2 kcal/mol/A) is now below 30 deg's (7.1-7.5), yet its 0.5 -> 5 ps shift (38-66 K) is above 30 deg's (24-26 K). The asserted part (GAFF2 moves least on every grid; 30 deg shifts > 20 / 15 K) still holds.
32. **(cold target) "At 5 ps every fitted leg is still 12/12 outside the band at 1 K."** The ridged leg is now 11/12 (raw still 12/12). 5 ps is still inadequate at 1 K, and 10 ps still brings both legs to 0/12.
33. **(cold target) "The 0.5 ps figures reproduce the auditor's 48.0 and 30.1."** They now read 41.87 and 28.13 K, because the auditor measured the pre-fix exports. The test name changed from "forty_eight" to "forty_two". The published protocol still reads tens of kelvin at a 1 K target.

### Elsewhere

34. **"Recorded bond strain under minimisation separates the blow-ups, 31.4x"**
    (`cancellation_invariance.md` §3) **does not survive the decimals.**
    - Glycol's raw export's 15% bond stretch was 4-decimal rounding. It is
      3.3e-5 at 7/6, and the export still blows up.
    - See the `cancellation_invariance.json` table in §6.
35. **"The recorded node force does not separate the blow-ups" is now false,
    by 6%.** The gap is 1.06x, against the ratio's 37x.
36. **audit item 4's CV-at-the-penalty demonstration no longer shows on
    1-butanol.**
    - The shipped index-level fit there now stops at λ = 1e-7, with 29
      parameters: train 0.2325, CV 0.2442, unpenalised CV 0.2442, a
      difference of 1e-5.
    - It still shows on ccssco, 1.0782 against 1.0421, which the test now
      also pins.
37. **The unseen acetanilide grid's committed `e_gaff2` is no longer
    reproduced from the stored `geom_mm` at two nodes.**
    - At (−90, −150) and (90, 150) the fix replaced `geom_mm` and,
      deliberately, not `e_gaff2`.
    - From the new `geom_mm`, `cli._compute_gaff2_baseline` gives 0.143
      kcal/mol *higher* at those two nodes, and only those. The lower MM
      basin is a higher GAFF2 basin.
    - From the superseded `geom_mm` it still reproduces the column to 0.0064.
    - The baseline RMSE moves by 1.6e-4 (1.9104 against 1.9105), so no
      published number changes.
    - `tests/test_referee_reproducibility.py` now asserts both.

What got better and should not be lost in the list:

- Every 1-butanol and ccssco number that depends on the MM side moved toward
  the reference.
- The ccssco floor fell by a third, 1.4986 → **1.0258**.
- The shipped ccssco fit improved 1.6886 → **1.0664**, and its gap to the
  floor fell 0.1900 → 0.0406.
- 8-start acetanilide24's shipped fit improved 1.2155 → **0.7412**.
- Butane's stability record, which was stale, now shows the shipped butane
  force field passing every ladder target.

## 8. Not regenerated, and why

| file(s) | why not |
|---|---|
| `heldout_*.json`, `convergence*.json`, `linearity*.json`, `stopping*.json`, `end_to_end*.json` | Sweeps of minutes to hours, measured against the floor of their day. They record their own floor, and the floor restatement is the arithmetic in the tables above. Already documented as not regenerated after 2026-12-06 and 2026-12-08. |
| `joint_vs_separate*.json`, `item4r_fair*.json`, `relaxed_scans*.json`, `item8_defaults*.json` | Same reason. Each is a self-contained comparison on the surface of its day. |
| `mm_mode_{butane,butanol}.json`, `ap1_sidecar.json` | Frozen by A-P1 as the measurement that justified it. A rerun would compare a surface with itself. |
| `hysteresis_*.json` | It measures the scan protocol's hysteresis. The grids it describes are now branch-consistent, so it is the record of why. |
| `ground_truth_*.json` | Reference-side provenance, untouched by this task. |
| `unseen_grids.json` | Its sizes are stale. Regenerating it needs the `work/item7` store, which is not in this tree. |
| `unseen_grid_checks.json` | Not regenerable here. Its tests read reference-side and alias properties that did not move. |
| `md_stability_ridge_vs_raw.json`, `md_sustained_300K_ridge.json` | Superseded by the item 9b 1-butanol record. There is no producer. |
| the reference side of every grid | Out of scope by instruction (Part C measures it). |

Also recorded:

- `benchmarks/validation/ap1_sidecar.py` and `mm_mode_butane.py` now get the
  CPU platform by default, through the sidecar's new default.
- The `NOISE_FLOORS["acetanilide24"/"acetanilide24s8"]` comments in
  `md_extension.py` still quote the old floors (0.5807 / 0.5325 and
  0.8484 / 0.5362), because those strings are also stored in the item 9c
  records as provenance. Only ccssco's floor value was changed.

## 9. Proposed text for files this change does not own

None of these were edited. Each is old → new, to be applied by the owner.

### DESIGN 3.8h — the decision is taken

Heading:

- **old:** `### 3.8h OPEN DECISION: the export writes 4 decimals, and 7 is format-safe`
- **new:** `### 3.8h The export writes 7 PK and 6 PHASE decimals (decided 2026-12-09)`

The paragraph beginning **"The decision is not mine to take, and it is not
taken."** is replaced in full:

> **Decided 2026-12-09 (owner-approved):** `topology.DEFAULT_PK_DECIMALS` is
> **7** and `DEFAULT_PHASE_DECIMALS` is **6**, the precision
> `fitting.frcmod_dihe_lines` already wrote. The two writers now agree.
>
> - Every committed frcmod under `benchmarks/md_populations/exported/` was
>   re-exported at 7/6 in the same regeneration as the branch-consistency fix,
>   so there is no seam between old and new exports.
> - Every one of the 17 went through `tleap` in its own export
>   (`forcefield._export` → `generate_amber`) and passed
>   `verify_frcmod_round_trip` against the resulting prmtop, which raises on
>   failure. That is in addition to the dedicated `tleap` round trip above.
> - On the regenerated grids the reference configuration's export error is
>   **1.08e-05** (7.62e-04 at 4 decimals on the same fit). Every configuration
>   is inside the originally published 6e-05. The worst is that same reference
>   configuration, and the shipped one (1-butanol + auto ridge) is at
>   **3.3e-07**.
> - The gain on the reference configuration is **71x, not the 160x** this
>   section predicted. The unregularised 1-butanol fit (`max|PK|` 986) is
>   **PHASE-limited** at 6 decimals: phase-only 1.07e-05 against PK-only
>   2.9e-07. Every other configuration is at 1.3e-07 to 5.1e-07.
> - The line is one column wider (55 against the classic 54). Everything after
>   the 11-character type field is free-format, and `tleap` reads it.
> - 4/4 is still available explicitly (`pk_decimals=4, phase_decimals=4`).

The first paragraph's numbers (1.27e-03, "~39x", "1.37e-04") are pre-A-P1 and
pre-branch-fix. They should read as history:

> "was 1.27e-03 when filed; 9.96e-04 after A-P1; 7.62e-04 on the regenerated
> grids at 4 decimals; **1.08e-05 at the shipped 7/6**".

### `docs/methods.md` § Export

- **old:** "`PK` is written with 4 decimals (1e-4 kcal/mol, which keeps
  AMBER's 54-column layout), `PHASE` likewise, and terms below
  `export_pk_tol = 1e-10` are not written."
- **new:** "`PK` is written with 7 decimals and `PHASE` with 6
  (`topology.DEFAULT_PK_DECIMALS` / `DEFAULT_PHASE_DECIMALS`, decided
  2026-12-09). A text round trip then costs ~1e-6 kcal/mol instead of
  ~1e-3, and the line is one column wider than AMBER's classic 54, which
  `tleap` reads without complaint. Terms below `export_pk_tol = 1e-10` are not
  written."

### `docs/methods.md` § The MM side — a new row for the new knob

| knob | default | note |
|---|---|---|
| `mm_starts` | `single` | which starts a `relax` point's MM side is minimised from. `single` uses the generator's chosen start, the behaviour before 2026-12-09. `all_available` also uses the reference-relaxed geometry and every other usable generator candidate, and keeps the lowest restrained objective (`E_MM` + restraint penalty). It is not a global search, only the best of the starts the point already has, and it costs up to `n_starts + 1` MM minimisations per point. It is ignored by `single_point_at_reference`. There is no CLI flag; set it with `mm.make_mm_engine(..., mm_starts=...)` or `MMSettings(mm_starts=...)`. Measured in `reports/data/mm_starts_production.json`. |

And one sentence under the table:

> "On the ground-truth grids the single-start MM side was not
> branch-consistent: 254 of 576 1-butanol nodes and 1398 of 5832 ccssco nodes
> sat above the lowest minimum their neighbours reached. The grids were fixed
> (`benchmarks/ground_truth/branch_consistent_emm.py`); production keeps
> `single` as the default, for the reasons in
> `reports/changes/branch_consistent_emm.md` §4."

### `docs/quickstart.md` — the refit block (lines 207–217)

This is what `tests/test_docs_accuracy.py::test_the_refit_output_block_matches_a_real_refit`
now checks. It fails until this is applied.

```
  final fit (shared design mode)
    points            576
    free parameters   29
    rank / cond       29 / 4.9e+03
    training RMSE     0.2325 kcal/mol (relative energies)
    CV RMSE           0.2442 kcal/mol
    default GAFF2     0.7615 kcal/mol on the same 576 points (fit 0.2325, improvement +0.5290)
    fitted constant   -146583.5086 kcal/mol -- NOT exportable (DESIGN 3.3)
```

Lines 412–413 ("0.0038 against 0.0039 on butane, 0.2131 against 0.2024 on
1-butanol") compare the CLI's index-level floor with the published type-level
one. Both moved:

- published type-level: **0.0039 / 0.1877**;
- CLI index-level: **0.0038 / 0.1919** (reproduced: the same call on the superseded MM side gives the quoted 0.2131).

The coordinator is changing the loader so these agree, so these values are
for that change to replace.

### `docs/limitations.md` — cancellation and ridge tables

`tests/test_docs_limitations.py` now checks these values. Two of its tests
fail until this text is applied:

- `test_the_documented_cancellation_table_matches_the_committed_frcmods`;
- `test_the_documented_ridge_costs_match_the_committed_runs`.

The cancellation table rows, old → new:

| fit | `sum(abs PK)/IDIVF` | `max(abs PK)` | correction range | ratio |
|---|---|---|---|---|
| 1-butanol `shared` | 3864.79 → **3921.12** | 951.30 → **985.64** | 6.92 → **6.64** | 559x → **590x** |
| butane `shared` | 26.29 | 17.51 | 3.16 | 8.3x (unchanged) |
| CH3CH2SSCH2OH `shared` | 291.73 → **199.79** | 75.47 → **44.67** | 15.99 → **14.54** | 18.2x → **13.7x** |
| 1-butanol `nominal` | 4.28 → **4.23** | 1.53 → **1.45** | 6.62 → **6.48** | 0.6x → **0.7x** |

Add a note under it:

> **Re-measured 2026-12-09.** Every grid's `E_MM` is now the lowest
> restrained MM minimum at its node, and the exports are at 7/6 decimals.

The prose paragraph after the table needs these changes:

- "reproduces the reference surface to 0.2182" → **0.2087**.
- "reaches 3.9e12 K at the 1 K target" stays as the historic figure. The
  committed stability record now reads **1.4e10 K** at 1 K.
- "strains a bond by 19% under plain minimisation" → **35%**. The molecule is
  now *broken* by minimisation (`intact: False`), where before it was only
  strained.
- The verdict is unchanged: the fit fails at every ladder target in the first
  20 fs frame.

The ridge-cost table rows, old → new:

| molecule / grid | unregularised | shipped | penalty | cost | *floor* | shipped / floor |
|---|---|---|---|---|---|---|
| acetanilide, 30 deg | 0.7806 → **0.8498** | 0.7875 → **0.8524** | 1e-5 | 1.01x → **1.00x** | *0.6591 → 0.6564* | *1.19x → 1.30x* |
| acetanilide, 24 deg / 4 starts | 0.8484 → **0.9035** | 1.0183 → **1.0009** | 1e-4 | 1.20x → **1.11x** | *0.7979 → 0.8345* | *1.28x → 1.20x* |
| acetanilide, 24 deg / 8 starts | 0.5807 → **0.6696** | 1.2155 → **0.7412** | 1e-3 → **1e-4** | 2.09x → **1.11x** | *0.5355 → 0.5905* | *2.27x → 1.26x* |

The guaiacol and 2-fluoroethanol rows are the auditor's own runs and are
unchanged.

The sentence "So 'the ridge costs almost no accuracy' holds only where the
penalty lands at 1e-5" should become:

> "On the three acetanilide grids the ridge now costs at most 1.11x (it lands
> at 1e-5 or 1e-4). The large costs on record, 2.5x and 2.9x, are the
> auditor's guaiacol and 2-fluoroethanol runs."

The test looks for the strings "1.00x" and "1.11x" on the page.

### `DESIGN.md` — proposed old → new

Line numbers refer to `DESIGN.md` on this branch, which is `audit` at
`088f975`. Every value comes from a regenerated file in `reports/data/`. A
**claim** entry means a sentence's meaning changes, not just a digit.

**§3.2a, the floor table (l. 289–295).**

| row | butane | 1-butanol | ccssco | acetanilide | glycol |
|---|---|---|---|---|---|
| basis minimum | 0.0039 | 0.2024 → **0.1877** | 1.4986 → **1.0258** | 0.6591 → **0.6564** | 0.5991 |
| greedy, stored order | 0.0154 | 0.2182 → **0.2087** | 1.5006 → **1.0295** | 0.7806 → **0.8498** | 0.6545 |
| columns / nodes | 31 / 36 | 71 / 576 | 51 / 5832 | 61 / 144 | 51 / 1728 |
| `cond` | 4.3e6 | 6.0e4 → **7.2e4** | 1.9e2 → **2.0e2** | 1.9e4 → **2.0e4** | 1.2e5 |
| row-order spread | 1.6e-12 → 1.8e-12 | 2.4e-13 → 2.1e-13 | 1.8e-15 → 1.1e-15 | 8.5e-14 → 1.1e-13 | 3.5e-13 |

Add a note after the A-P1 note:

> The 1-butanol, ccssco and acetanilide columns moved again on **2026-12-09**.
> On those grids, and on the two 24° acetanilide grids, the relaxed scan's
> `E_MM` had not been the lowest restrained minimum at every node. The fix
> (`reports/changes/branch_consistent_emm.md`) replaced the MM side at 254,
> 1398 and 2 nodes. Butane and glycol had no such node.

`FLOOR_SETTINGS_OVERRIDES` is unchanged. It is a settings dict, not a
measured number.

**l. 528–535 (the reference configuration):**

- "reaches **0.2182**" → **0.2087**. Add "(0.2182 before the
  branch-consistency fix of 2026-12-09)".
- "survives export at 0.2381" → "survives export at **0.2087** (the rebuilt
  prmtop agrees with the analytic fit to 8e-10 at 7/6 decimals)". 0.2381 has
  no producer in `reports/data/`. At HEAD the 4-decimal export read 0.21823.
- "floor is lower still, 0.2024 … at `cond` 6.0e4 against this fit's 5.3e4" →
  "**0.1877** … at `cond` **7.2e4** against this fit's **3.9e4**".

**§3.8, the auto-ridge table (l. 629–632).**

| row | old | new |
|---|---|---|
| 1-butanol | 0.7615 / 0.2997 / **0.2579** / 1e-4 / 4.43 / 5.63 / 0.2182 @ 559x | 0.7615 / **0.2796** / **0.2268** / **1e-5** / **8.54** / **9.77** / **0.2087 @ 590x** |
| ccssco | 2.6769 / 1.7546 / **1.6886** / 1e-3 / 3.23 / 6.20 / 1.5006 @ 18x | 2.6769 / **1.2388** / **1.0664** / **1e-4** / **8.63** / **25.37** / **1.0295 @ 13.7x** |

- In the 1-butanol row, `nominal` 0.2997 is stale: the archive read 0.3220
  before this change.
- In the l. 645 note, "0.0039 / 0.2024 / 1.4986" → "0.0039 / **0.1877** /
  **1.0258**".

**§3.8b, the four-molecule MD table (l. 706–719).**

| row | old | new |
|---|---|---|
| 1-butanol raw | 0.2158 / 1043 / 0 / 1.1876 / blew up | **0.2087 / 590 / 0 / 1.3539 (broken) / blew up** |
| 1-butanol +ridge | 0.2677 / 4.9 / 1e-4 / 1.0014 / 306.4 / 487.3 | **0.2268 / 8.5 / 1e-5 / 1.0024 / 299.9 / –** |
| ccssco raw | 1.5006 / 18.2 / 0 / 1.0050 / **424.9 / 1712.1 / NO** | **1.0295 / 13.7 / 0 / 1.0373 / 303.7 / – / yes** |
| ccssco +ridge | 1.6886 / 3.2 / 1e-3 / 1.0007 / 286.9 / 531.6 | **1.0664 / 8.6 / 1e-4 / 1.0009 / 283.0 / –** |
| glycol raw | strain 1.1544 | strain **1.0000** (decimals alone; it still blows up) |
| glycol +ridge | 322.8 / 600.7 | **301.8 / 622.9** (decimals alone) |
| acetanilide raw | 0.7806 / 11.7 / 1.0003 / 352.0 / 820.4 / **NO** | **0.8498 / 10.8 / 1.0039 / 322.1 / – / yes** |
| acetanilide +ridge | 0.7875 / 9.6 / 1.0010 / 354.1 / 709.2 / **NO** | **0.8524 / 9.6 / 1.0070 / 309.5 / – / yes** |

"–" marks a value to be read from the regenerated `item9b_md_*.json`
`verdict.<leg>.sustained_max_K`, which this fragment does not restate.

The table's first rows were already a historic, pre-A-P1 record (0.2158).

**Claim:** "Three of four confirmed … the two-tier threshold is validated by
ccssco: its raw fit … is NOT faithful" no longer holds on the regenerated
record.

- ccssco raw now reads 303.7 K, faithful, on the single-replica 0.5 ps
  protocol. §-1 retracted that protocol in any case.
- The two-tier claim now rests on the 5 ps records alone (§6 of this
  fragment).

**§3.8c, items 2–3 (l. 798–808).**

- "Raw cancellation is 18.39 at 24 deg against 11.7 at 30 deg" →
  **15.96 against 10.82**.
- `PK = 143.4` (raw) / `41.1` (ridged) → **90.29 / 35.47**.
- "dropping the defective nodes moves it `0.7979 -> 0.5113` (**-36%**),
  against `0.6591 -> 0.6539` (**-0.8%**)" → "`0.8345 -> 0.5664` (**-32%**),
  against `0.6564 -> 0.6516` (**-0.7%**)".

**§3.8d table (l. 854–857).**

- 4 starts: `shared` floor 0.7979 → **0.8345**; dropping defective nodes
  0.5113 (-0.29) → **0.5664 (-0.27)**.
- 8 starts: 0.5355 → **0.5905**, still best on this molecule; 0.5097 (-0.03)
  → **0.5720 (-0.019)**.
- l. 845's "(0.6591 / 0.7979 / 0.5355 / 0.5991)" → "(**0.6564 / 0.8345 /
  0.5905** / 0.5991)".

**The reflection-repair table (l. 947–949).**

| grid | old `shared` | new `shared` | old `nominal` | new `nominal` |
|---|---|---|---|---|
| acetanilide, 30° | 0.6591 → 0.6690 | **0.6564 → 0.6669** | 1.6125 → 1.5843 | **1.6056 → 1.5779** |
| acetanilide24, 24/4 | 0.7979 → 0.5195 | **0.8345 → 0.5765** | 1.7352 → 1.5636 | **1.7325 → 1.5610** |
| acetanilide24s8, 24/8 | 0.5355 → 0.5142 | **0.5905 → 0.5777** | 1.5760 → 1.5634 | **1.5736 → 1.5610** |

- l. 961, "(0.5195 against 0.5355 …)" → "(**0.5765 against 0.5905** …)". The
  claim "within 0.05 kcal/mol of the 8-start grid" still holds, at 0.014.
- **Claim, l. 938–940:** "acetanilide is where an aliasing step met large
  `n = 6` amplitudes — which is exactly why it was the only molecule whose MD
  failed" no longer holds.
  - The shipped 30° export's summed n = 6 PK fell 50.86 → 3.14.
  - Its MD no longer fails, single-replica or 48-replica.
  - See §7, items 18–33.

**§3.8a / 3.8b (cancellation table) and §3.8h (decimals):** see §9 of this
fragment.

### `reports/SUMMARY.md` — proposed old → new

| line(s) | old | new | claim? |
|---|---|---|---|
| 53–54 | "`refit --ground-truth` still gives butanol 0.2660 / 0.2832 and ccssco 1.6886 / 1.6990" | Keep this as the historic statement. Append "(2026-12-09, after the branch-consistency fix: **0.2325 / 0.2442** and **1.0664 / 1.0782**)". | no |
| 111–112 | "**0.6591 -> 0.6690** at the corrected floor definition, same sign, 9x smaller" | "**0.6564 -> 0.6669** … 8.5x smaller" | no |
| 155–159 | "The violation of `delta` is **0.5439**, because **`E_MM` makes its own branch choice at 256 of 5,832 nodes** … reference noise is **25-36%** … **4x too permissive**" | "**was** 0.5439 … **fixed 2026-12-09**: the `E_MM` mirror violation is now 0.0021, the `delta` violation **0.1249**, against a d=3 floor of **1.0258**. The 0.12 caveat was right for the fixed grid." | **yes** |
| 167 | "the floor (0.2024)" | "the floor (**0.1877**)" | no |
| 221–227 | the floor-history table | Add a column "after 2026-12-09": butane 0.0039, butanol **0.1877**, ccssco **1.0258**, acetanilide **0.6564**, glycol 0.5991. | no |
| 287–292 | lottery: acetanilide 0.7806 / 0.8368 / 0.4379 / 0.0963 / 12%; ccssco 1.5006 / 1.4989 / 0.0103 / 0.0028 / 78% | Add a "2026-12-09" note: acetanilide **0.8498 / 0.8873 / 0.4802** / 16%; 1-butanol 36%; ccssco **spread 5.4e-5, 0th percentile** (the lottery collapsed). See §7 item 4. | **yes (ccssco)** |
| 322–323 | "**1.19x** its floor (0.7875 against 0.6591)" | "**1.30x** (0.8524 against 0.6564)" | no |
| 504–507 | "0.2158 … survives export (0.2381 …) … the floor proper … is 0.2024 … `cond` 6.0e4 against the greedy fit's 5.3e4" | Add "(2026-12-09: **0.2087**, survives export at **0.2087**; floor **0.1877**, `cond` **7.2e4** against **3.9e4**)". | no |
| 558–562 | the historic auto-ridge table | Leave it; it is already superseded by DESIGN 3.8. Add a pointer. | no |
| 626–630 | "`shared` floor **0.7979 -> 0.5355** … cancellation **9.42 -> 4.06** (clearing the threshold for the first time) … **292.2 +- 13.1 K, 0/48 outside the band** - better than GAFF2's 1/48" | "**0.8345 -> 0.5905** … cancellation **8.97 -> 8.77** (no longer the step that clears it: every shipped ratio is now 8.5–9.6) … **296.9 K, 1/48 outside, the same as GAFF2**" | **yes** |
| 643–645 | "(0.5195 against 0.5355, and 2.6166 against 2.6294)" | "(**0.5765 against 0.5905**, …)" — still within 0.05 | no |
| 653–656 | the repair table, "is now" column: 0.6591 / 0.6690 / +0.0099 | Add a column: **0.6564 / 0.6669 / +0.0104** | no |
| 667–669 | "-36% on dropping 5 of 225 nodes, 0.7979 -> 0.5113, against -0.8%" | "**-32%**, **0.8345 -> 0.5664**, against **-0.7%**" | no |
| 836–841 | "the violation of the *fitted* quantity is **0.5442**. **The d=3 floor is therefore ~0.54 kcal/mol, not ~0.12**" | "… **was** 0.5442 because `E_MM` made its own branch choice. **Fixed 2026-12-09: 0.1249.** d=3 differences below ~0.12 are not resolved." | **yes** |
| 877–882 | the headline table: floors 0.2024 / 1.4986 / 0.6591; improvement 0.559 / 1.178 / 1.251; greedy 0.2182 / 1.5006 / 0.7806; `cond` 6.0e4 / 1.9e2 / 1.9e4 | floors **0.1877 / 1.0258 / 0.6564**; improvement **0.574 / 1.651 / 1.254**; greedy **0.2087 / 1.0295 / 0.8498**; `cond` **7.2e4 / 2.0e2 / 2.0e4** | no |
| 1083–1088 | "the budget at which 0.1 is first crossed … **N = 600**, 10% of the grid … 0.1808 -> 0.0000" | "**N = 480**, the probe's own stopping point … **0.2541 -> 0.0000** (from N = 240)". The 2026-12-06 note's "the crossing moved 480 -> 600" is reversed: it is back at 480, and the curve is monotone again. | **yes** |
| §-1 / §0 MD text | acetanilide 30° "declared failure"; "ranks exactly with the node force" | See §7 items 13 and 18–33 and the `cancellation_invariance.json` table in §6. Node-force ρ is now 0.17. | **yes** |
| `-1` 24° recipe | "the 24 deg ridged export is 12 K cooler, t = −3.37" | "**11.6 K hotter, t = +3.65**". On the branch-fixed grids the 24° step is a regression for the shipped force field. | **yes** |

## 10. Every pinned test value that changed, old → new

No test was weakened, skipped or deleted. Where a test's statement became
false on the new record, it was rewritten to state what the record now says,
and renamed. Where the old assertion is still a true statement about the
superseded data, it was kept and runs on that data, through
`superseded/pre_branch_fix/*_mm_side.npz` or a `*_pre_branch_fix.json`.

The causes are tagged as in §1:

- **BF**: the branch fix;
- **DEC**: the export decimals;
- **PLAT**: the platform switch.

### Production code and constants

| what | old | new | cause |
|---|---|---|---|
| `topology.DEFAULT_PK_DECIMALS` | 4 | **7** | DEC (owner decision) |
| `topology.DEFAULT_PHASE_DECIMALS` | 4 | **6** | DEC |
| `MMSettings.mm_starts` | — | `"single"` (new, default; `"all_available"` opt-in) | Part B |
| `md_extension.NOISE_FLOORS["ccssco"]` | 0.5442 | **0.1249** | BF |

### Tests, by file

- **`test_topology.py`**
  - The default line is now 7/6: `0.1234000 30.000000`, at 55 columns.
  - `test_dihe_line_default_precision_keeps_the_layout` was renamed to
    `…_is_seven_pk_and_six_phase_decimals`.
  - New: `test_dihe_line_at_four_decimals_still_keeps_the_classic_layout`.
  - DEC.
- **`test_mm_starts.py`** (new, 9 tests): the knob, its default, its
  validation, that `"all_available"` returns exactly the lowest start, and that by default the driver passes no extra start (so `"single"` is the old code path, and old-protocol engines still work).
- **`test_mm_mode_default_is_unchanged.py`**
  - New `POST_BRANCH_SHARED_FLOORS`: butane 0.0038686764 (PLAT, +1.9e-7) and
    butanol 0.1877132620 (BF).
  - The floor history (superseded → branch fix) is checked through
    `branch_consistent_floors.json`.
  - `mm_mode` default `"relaxed"`: unchanged.
- **`test_validation_heldout.py`**: `REFERENCE_FLOORS` butanol 0.2024 →
  **0.1877**, ccssco 1.4986 → **1.0258** (BF).
- **`test_d3_is_a_schedule.py`** (BF)
  - `first_budget_within_0.1` 600 → **480**.
  - `rows[480].rmse_best` 1.6086 → **1.1124**.
  - New: `rows[480].gap_best < 0.1`.
  - floor 1.4986 → **1.0258**.
- **`test_floor_is_not_a_floor.py`** (BF)
  - `AUDITOR_FLOORS`:
    - butanol (0.2182, 0.2024) → **(0.2087, 0.1877)**;
    - ccssco (1.5006, 1.4986) → **(1.0295, 1.0258)**;
    - acetanilide (0.7806, 0.6591) → **(0.8498, 0.6564)**;
    - butane and glycol unchanged.
  - The old values are kept as `AUDITOR_FLOORS_POST_AP1` and checked against
    the superseded floors.
  - Renamed `…_but_only_by_3x` → **`…_but_only_by_2p6x`**.
  - `max(development) < 0.02` → `== 0.0210 ± 5e-4`.
  - `3x < ratio < 5x` → **`2.5x < ratio < 3.0x`**.
- **`test_floor_lottery_result.py`** (BF)
  - Pre-fix assertions moved to `floor_lottery_pre_branch_fix.json`.
  - Current percentiles {acetanilide 16, butane 48, butanol 36, ccssco 0,
    glycol 76}; pre-fix {12, 40, 76, 90, 76}.
  - ccssco now asserts `min(permuted) > published` and `spread < 1e-4`.
  - acetanilide median 0.8368 → **0.8873**, published 0.7806 → **0.8498**.
  - Spreads: acetanilide 0.4379 → **0.4802**, butanol 0.0245 → **0.0319**.
  - `published_above_full_basis` 0.1215 → **0.1933**.
  - Finding 21:
    - ccssco gap 0.1879 → **0.0369**;
    - all four gaps pinned at 5e-4: {0.0027, 0.0181, 0.0369, 0.0371};
    - `min > 0.005` → each gap pinned exactly, plus `min > 0`, because
      butane's gap is 0.0027.
- **`test_reference_noise_floor.py`** (BF)
  - ccssco noise floor 0.5442 → **0.1249**.
  - `delta.n_above` `>= 250` → **`== 90`**.
  - New:
    - `test_the_branch_fix_removed_the_mm_sides_share_of_the_floor` (e_mm
      mirror 0.0021);
    - `test_the_per_surface_producer_reproduces_the_pre_fix_record` (0.5442 /
      0.5436 on the superseded side).
- **`test_items_3_and_4_remeasured.py`** (BF)
  - Finding 9's 250-failure assertion now runs on the superseded `geom_mm`.
  - New `test_the_branch_fix_removed_finding_9`: 2 MM failures against about
    92 reference failures.
  - Per-surface mirror on the current grid: e_mm **0.0021**, e_ref 0.1249,
    delta **0.1249**.
- **`test_validation_invariance.py`** (BF)
  - 1-butanol permutation:
    - good / bad 0.2779 / 1.4544 → **0.2456 / 0.4686**;
    - damage > 0.5 → `> 4 × 0.05`;
    - ccssco keeps `> 0.5` and `> 3x`.
  - New `test_the_butanol_permutation_was_costly_on_the_superseded_mm_side`
    keeps the old assertion on the old data.
- **`test_validation_linearity.py`** (BF)
  - ccssco N = 30 LOO vs 5-fold: `loo > k5` → **k5 2.0620, LOO 2.0357,
    |diff| < 0.25 sd**.
  - The original `loo > k5` still runs on the superseded MM side.
- **`test_cv_ridge_consistency.py`** (BF)
  - 1-butanol train 0.2660 → **0.2325**, CV 0.2832 → **0.2442**, unpenalised
    0.2485 → **0.2442**.
  - New `ridge_used == 1e-7`.
  - New ccssco block: λ 1e-4, train **1.0664**, CV **1.0782**, unpenalised
    **1.0421**, gap > 0.03.
- **`test_figure_reports_the_fit.py`**: 1-butanol `rmse_train` 0.2660 →
  **0.2325** (BF). The 7-sets / 2-driven and `> 2x` assertions are unchanged.
- **`test_docs_accuracy.py`** (BF)
  - Refit block: free parameters 47 → **29**, train 0.2660 → **0.2325**, CV
    0.2832 → **0.2442**, unpenalised 0.2485 → **0.2442**, constant
    −146583.7268 → **−146583.5086**.
  - **Fails until `docs/quickstart.md` is updated** (§9).
- **`test_docs_limitations.py`** (BF + DEC)
  - frcmod sums:
    - butanol_fitted (3864.79, 951.30) → **(3921.12, 985.64)**;
    - ccssco (291.73, 75.47) → **(199.79, 44.67)**;
    - butanol nominal (4.28, 1.53) → **(4.23, 1.45)**.
  - Ridge rows:
    - (0.7806, 0.7875) → **(0.8498, 0.8524)**;
    - (0.8484, 1.0183) → **(0.9035, 1.0009)**;
    - (0.5807, 1.2155, 1e-3) → **(0.6696, 0.7412, 1e-4)**.
  - Text `"1.01x"`/`"2.09x"` → **`"1.00x"`/`"1.11x"`**.
  - **Two tests fail until `docs/limitations.md` is updated** (§9).
- **`test_md_populations.py`** (BF)
  - `REFERENCE_FIT_RMSE` 0.2182 → **0.2087**.
  - `NOMINAL_FIT_RMSE` 0.3220 → **0.2796**.
  - The amplitude bounds (`> 900`, `> 3500`) are unchanged and still hold at
    985.64 / 3921.12.
- **`test_cancellation_table.py`** (BF + DEC)
  - `MEASURED` re-pinned; the old values are in its comment.
  - `KNOWN_WRONG` 21 → **26** cells:
    - butanol nominal sum/max/range;
    - all of butanol shared;
    - ccssco nominal cond/sum/max/range;
    - all of ccssco shared;
    - butane's 9.
  - Renamed `test_twentyone_cells…` → **`test_twentysix_cells…`**.
  - `n_right` 9 → 4.
  - The rounding quantum is now `0.5·10^-DEFAULT_PK_DECIMALS`, and the test
    asserts 7.
  - Per-type 35.0107977 → **35.0103881** (PLAT).
  - Nominal max ratio 0.7473048 → **0.7141044**.
  - Shared min ratio 8.3289464 → **8.3288560** (PLAT).
  - ccssco cond 175.9482813 → **185.4956893**.
- **`test_cancellation_what_it_predicts.py`** (BF + DEC)
  - The node-force entry `not perfectly separated` → **separated, gap
    1.0637, and the ratio's gap > 30x it**.
  - Module docstring: 13 → 14 negatives, gap 30x → 37x.
- **`test_export_faithfulness.py`** (DEC + BF), rewritten.
  - There are three pin sets:
    - `MEASURED` (7/6, shipped);
    - `MEASURED_AT_4` (regenerated fits at 4/4);
    - `MEASURED_PRE_FIX` (from `export_faithfulness_pre_branch_fix.json`).
  - Renames, each with the old assertion kept on the 4-decimal or pre-fix
    record:
    - `test_no_shipped_configuration_is_faithful_to_6e_05` →
      `test_no_configuration_was_faithful_to_6e_05_at_four_decimals`;
    - `test_the_margin_is_about_50x_not_800x` →
      `test_the_margin_was_about_50x_and_is_now_about_4650x` (65.6x at 4/4,
      4650x at 7/6);
    - `test_the_two_writers_disagree_about_precision` →
      `test_the_two_writers_agree_about_precision`;
    - `test_seven_decimals_would_beat_the_published_claim` →
      `test_seven_decimals_beat_the_published_claim` (ratio 70.8; pre-fix
      > 100 kept).
  - New: `test_every_configuration_is_faithful_to_6e_05_at_the_shipped_decimals`,
    worst 1.0752e-05.
  - Attribution:
    - ridged PK/phase 21.15 / 10.30, bound > 10x (pre-fix > 20x kept);
    - 1-butanol raw at 4/4: PK leads 1.22x; at 7/6: phase > 30x PK.
  - The 3.1e-04 audit cross-check is pinned on the pre-fix record.
- **`test_referee_reproducibility.py`** (BF)
  - The computed GAFF2 baseline is now checked from the start it was
    computed from (the superseded `geom_mm`, max |diff| < 0.02, measured
    0.0064).
  - From the current `geom_mm`, exactly the two replaced nodes are pinned:
    +0.143 ± 0.002.
  - The baseline RMSE stays 1.9104 ± 2e-3 both ways.
- **The acetanilide MD tests**, re-pinned by a delegated pass and reviewed
  here; the full list follows:
  - `test_acetanilide_24deg.py`;
  - `test_md_equilibration.py`;
  - `test_cold_target_equilibration.py`.

#### tests/test_acetanilide_24deg.py

**Module docstring**: item 1 gains a re-measured note (shipped 30 deg ridged
frcmod: unconstrained amplitude 2.397 -> 0.287, summed n=6 PK 50.86 -> 3.14;
24 deg 1.27 -> 7.27). Item 3 rewritten: ridged 354.1 -> 320.6 K became
309.5 / 311.8 K (both in band); raw 352.0 / 418.9 K became 322.1 / 397.0 K;
paired 24-30 ridged -12.2 K (t -3.37) became +11.6 K (t +3.65).

- `::test_the_alias_was_inflating_the_n6_amplitudes_by_a_factor_of_28`
  **renamed** -> `::test_the_28x_n6_inflation_at_30_deg_did_not_survive_the_branch_fix`
  - grid-check pins (unseen_grid_checks.json: 52.11, 16.531, 1.830, 1.038, (5, 3), ratio > 20): unchanged
  - MD30 `n6_content.fitted_ridge.sum_abs_pk`: 50.861 -> 3.136 (abs 0.5) [BF+DEC]
  - MD24 `n6_content.fitted_ridge.sum_abs_pk`: 1.270 -> 7.275 (abs 0.05) [BF+DEC]
  - `b.max > 10 > a.max` (15.47 > 10 > 0.67) -> `10 > a.max > b.max` (3.77 > 2.69)
- `::test_the_24_deg_ridged_export_is_thermally_faithful` (name kept)
  - 24 ridged `sustained_mean_K`: 320.6 -> 311.8 (abs 1.5) [BF]
  - 24 ridged `sustained_max_K`: 659.9 -> 893.4 (abs 5.0) [BF]
  - 30 ridged `sustained_mean_K`: 354.1 -> 309.5 (abs 1.5) [BF]
  - 30 ridged band check `> BAND` -> `<= BAND`; `thermostat_faithful_vs_target` False -> True
- `::test_the_unregularised_export_is_unfaithful_at_both_steps_and_worse_at_24`
  **renamed** -> `::test_the_unregularised_export_is_unfaithful_at_24_and_worse_than_at_30`
  - 24 raw `sustained_mean_K`: 418.9 -> 397.0 (abs 2.0) [BF]
  - 30 raw `sustained_mean_K`: 352.0 -> 322.1 (abs 2.0) [BF]
  - 30 raw `thermostat_faithful_vs_target`: False -> True
  - 24 raw `cancellation_ratio`: 18.39 -> 15.96 (abs 0.2) [BF+DEC]
  - 30 raw `cancellation_ratio`: 11.68 -> 10.82 (abs 0.2) [BF+DEC]
  - `new.max_abs_pk > old.max_abs_pk` kept (90.3 > 49.6; was 143.4 > 68.1)
- `::test_there_is_nothing_left_for_the_de_alias_diagnostic_to_do` (passing; docstring only)
  - snapped vs un-snapped 30 deg: "567.6 against 354.1" -> "366.5 against 309.5"
- `::test_the_24_deg_ridged_export_holds_the_thermostat_over_48_replicas` (name kept)
  - 48-replica mean: 309.9 -> 327.9 (abs 2.0) [BF]
  - 48-replica SD: 17.8 -> 16.6 (abs 2.0) [BF]
  - replicas outside band: `<= 2` (1) -> `== 5`; GAFF2 pinned `== 1` (unchanged)
  - `outside <= gaff_outside + 1` -> `outside > gaff_outside`
  - GAFF2 identical across runs (allclose): unchanged
- `::test_the_paired_48_replica_improvement_is_12_kelvin_and_significant`
  **renamed** -> `::test_the_paired_48_replica_24_deg_ridged_leg_is_12_kelvin_hotter_not_cooler`
  - paired ridged 24-30 mean: -12.2 -> +11.6 (abs 2.5) [BF]
  - paired t: -3.37 -> +3.65 (abs 0.6) [BF]
  - `t < -2.0` -> `t > 2.0`
  - paired raw 24-30 mean: 40.3 -> 37.9 (abs 4.0) [BF] (old pin would still have passed; re-pinned to the measured value)
  - `t_raw > 2.0` kept (5.87 -> 10.86)
- `::test_the_single_replica_verdict_overstated_the_30_deg_defect`
  **renamed** -> `::test_the_single_replica_and_48_replica_verdicts_now_agree_at_30_deg`
  - replica 0 (30 ridged): 354.1 -> 309.5 (abs 1.5) [BF]
  - replica 0 band check `> BAND` -> `<= BAND`
  - 48-replica mean in band: kept (ratio 1.074 -> 1.055)
  - `z > 1.0` (1.57) -> `-1.0 < z < 0.0` (-0.36)
  - `outside30 >= 5` (8) -> `outside30 == 4`; added `outside24 == 5`
  - `outside24 < outside30` (1 < 8) -> `outside24 > outside30` (5 > 4)
- `::test_the_worst_instantaneous_excursion_is_halved_at_24_deg`
  **renamed** -> `::test_the_worst_instantaneous_excursion_is_larger_at_24_deg_than_at_30`
  - 30 ridged worst max T: 952.3 -> 793.0 (abs 10) [BF]
  - 24 ridged worst max T: 659.9 -> 986.8 (abs 10) [BF]
  - 24 raw worst max T: 2142.1 -> 1523.4 (abs 25) [BF]
  - `r24 < 0.75 * r30` -> `r24 > r30`
  - GAFF2 worst 567.9: unchanged
  - `raw24 > 3 * gaff` (3.8x) -> `gaff < r30 < r24 < raw24` (raw24 is now 2.7x GAFF2)
- `::test_the_published_30_deg_md_numbers_are_reproducible`
  **renamed** -> `::test_the_30_deg_md_run_uses_the_branch_fixed_30_deg_fit`
  - fitted `fit_rmse`: 0.7806 -> 0.8498 (abs 0.001) [BF]
  - ridged `fit_rmse`: 0.7875 -> 0.8524 (abs 0.001) [BF]
  - `gaff2_baseline_rmse` 1.9104: unchanged
  - fitted `total_unconstrained_amplitude_kcal`: 2.4543 -> 0.2805 (abs 0.01) [BF+DEC]
  - (checked, not asserted: the regenerated item9b_md_acetanilide.json carries the same 0.8498 / 0.8524)
- `::test_both_legs_are_faithful_on_the_8_start_grid` (name kept)
  - s8 raw `sustained_mean_K`: 317.6 -> 321.8 (abs 2.0) [BF]
  - s8 ridged `sustained_mean_K`: 285.9 -> 291.6 (abs 2.0) [BF]
  - s8 ridged 48-replica mean: 292.2 -> 296.9 (abs 2.0) [BF]
  - s8 raw 48-replica mean: 310.1 -> 314.9 (abs 2.5) [BF]
  - ridged replicas outside band: `== 0` -> `== 1`; GAFF2 `>= 1` kept verbatim; added `ridged_out == gaff_out`
- `::test_the_cancellation_ratio_finally_drops_below_the_warning_threshold`
  **renamed** -> `::test_the_cancellation_ratio_no_longer_halves_on_the_8_start_grid`
  - s8 ridged `cancellation_ratio`: 4.06 -> 8.77 (abs 0.15) [BF+DEC]
  - `s8 < 10.0 < s4 + 1.0` -> `s8 < s4 < s30 < 10.0`
  - s4 (24/4) ridged `cancellation_ratio`: 9.42 -> 8.97 (abs 0.15) [BF+DEC]
  - s30 ridged `cancellation_ratio`: 9.63 -> 9.57 (abs 0.15) [BF+DEC] (old pin would still have passed; re-pinned)
  - s8 ridged `max_abs_pk`: 15.03 -> 42.49 (abs 0.3) [BF+DEC]
  - `s8.max_abs_pk < 0.4 * s30.max_abs_pk` -> `s8.max_abs_pk > s30.max_abs_pk` (42.49 > 41.11)
  - s8 ridged `max_abs_force_at_node_kcal_per_A`: 3.415 -> 0.795 (abs 0.2) [BF]
  - `s8.force < 0.3 * s30.force` kept (0.795 < 0.3 x 7.09)
- `::test_the_recipe_needs_both_halves` (name kept; still true: the step alone makes both legs worse than 30 deg, and only step + starts improves on it)
  - `|r88-1| < |r24-1| < |r30-1|` -> `|r88-1| < |r30-1| < |r24-1|`
  - raw-leg comparisons and 24/8 band checks kept verbatim
  - added `|r30-1| <= BAND and |w30-1| <= BAND`
  - docstring ratios: r30 1.074 -> 1.055, w30 1.108 -> 1.100, r24 1.033 -> 1.093, w24 1.242 -> 1.227, r88 0.974 -> 0.990, w88 1.034 -> 1.050; 30 deg ridged out of band 8/48 -> 4/48
- `::test_the_alias_is_confined_to_acetanilide` (name kept)
  - acetanilide worst unconstrained amplitude over its exports: 2.4543 -> 0.2869 (abs 0.05) [BF+DEC]
  - glycol `< 0.01` (0.0012) and alias-free `== 0.0`: unchanged

#### tests/test_md_equilibration.py

**Module docstring**: the table (30 deg, leg minus GAFF2, K (t)) was replaced by the
re-measured one, with the old one kept under "Before the fix (was)":
0.5 ps ridged +32.5 (3.79) -> +31.8 (6.56), raw +40.8 (7.04) -> +39.1 (6.60);
2 ps ridged +8.0 (0.99) -> +9.6 (2.47), raw +7.8 (1.40) -> +8.9 (1.50);
5 ps ridged +7.5 (0.94) -> +1.0 (0.25), raw +0.5 (0.07) -> +6.5 (0.94);
10 ps ridged +4.7 (0.54) -> +0.1 (0.01), raw +8.5 (1.14) -> +15.2 (1.88).

- `::test_the_too_hot_verdict_is_an_equilibration_artefact` (name kept)
  - 0.5 ps raw `paired_t`: 7.04 -> 6.60 (abs 1.2) [BF] (old pin would still have passed; re-pinned)
  - 0.5 ps ridged `paired_t`: 3.79 -> 6.56 (abs 1.2) [BF]
  - all other thresholds unchanged and still met
- `::test_once_equilibrated_every_leg_holds_the_thermostat` (name kept)
  - 0.5 ps out-of-band count: `sum >= 5` (6 = 1+3+2) -> per leg `{gaff2: 1, fitted: 2, fitted_ridge: 1}` and `sum == 4`
  - docstring 5 ps ratios (GAFF2/raw/ridged): 0.987 / 0.989 / 1.012 -> 0.987 / 1.009 / 0.991
- `::test_the_artefact_is_largest_where_the_export_is_roughest` (passing; docstring only)
  - 30 deg node force ~15 -> 7.1-7.5 kcal/mol/A; 30 deg 0.5->5 ps shift 30-40 (actually 19-34) -> 24-26 K
  - 24/8 node force 2.5-3.4 -> 0.8-2.2; shift "a few K" (actually 4-16) -> 8-13 K
  - re-measured paragraph added on the 24/4 grid (see below)

#### tests/test_cold_target_equilibration.py

**Module docstring**: table re-measured with old values in parentheses: raw 48.03 / 11.52 / 1.51 / 1.00 -> 41.87 / 10.20 / 1.47 / 1.00 K; ridged 29.19 / 7.25 / 1.31 / 0.98 -> 28.13 / 7.13 / 1.28 / 0.97 K; 5 ps out of band 12/12 and 12/12 -> 12/12 and 11/12; GAFF2 column unchanged.

- `::test_five_picoseconds_is_not_enough_at_one_kelvin` (name kept)
  - 5 ps ridged `n_outside_band`: 12 -> 11 [BF]; raw stays 12; 10 ps both stay 0
- `::test_the_published_protocol_reads_forty_eight_kelvin_at_a_one_kelvin_target`
  **renamed** -> `::test_the_published_protocol_reads_forty_two_kelvin_at_a_one_kelvin_target`
  - 0.5 ps raw `mean_K`: 48.03 -> 41.87 (abs 1.5) [BF]
  - 0.5 ps ridged `mean_K`: 29.19 -> 28.13 (abs 1.5) [BF] (old pin would still have passed; re-pinned)
  - `ratio_to_target > 30` kept (41.87)

#### Renamed tests (old -> new)

- test_acetanilide_24deg.py: `test_the_alias_was_inflating_the_n6_amplitudes_by_a_factor_of_28` -> `test_the_28x_n6_inflation_at_30_deg_did_not_survive_the_branch_fix`
- test_acetanilide_24deg.py: `test_the_unregularised_export_is_unfaithful_at_both_steps_and_worse_at_24` -> `test_the_unregularised_export_is_unfaithful_at_24_and_worse_than_at_30`
- test_acetanilide_24deg.py: `test_the_paired_48_replica_improvement_is_12_kelvin_and_significant` -> `test_the_paired_48_replica_24_deg_ridged_leg_is_12_kelvin_hotter_not_cooler`
- test_acetanilide_24deg.py: `test_the_single_replica_verdict_overstated_the_30_deg_defect` -> `test_the_single_replica_and_48_replica_verdicts_now_agree_at_30_deg`
- test_acetanilide_24deg.py: `test_the_worst_instantaneous_excursion_is_halved_at_24_deg` -> `test_the_worst_instantaneous_excursion_is_larger_at_24_deg_than_at_30`
- test_acetanilide_24deg.py: `test_the_published_30_deg_md_numbers_are_reproducible` -> `test_the_30_deg_md_run_uses_the_branch_fixed_30_deg_fit`
- test_acetanilide_24deg.py: `test_the_cancellation_ratio_finally_drops_below_the_warning_threshold` -> `test_the_cancellation_ratio_no_longer_halves_on_the_8_start_grid`
- test_cold_target_equilibration.py: `test_the_published_protocol_reads_forty_eight_kelvin_at_a_one_kelvin_target` -> `test_the_published_protocol_reads_forty_two_kelvin_at_a_one_kelvin_target`

Each renamed test records its old name in its docstring. The old names of the
seven acetanilide tests also appear in `audit/data/F_vacuous.json` (an
auditor's record; no test or code reads it). It was left untouched as out of
scope.

## 11. Reproduce

Everything was run on CPU with fixed seeds. OpenMM contexts are pinned to the
CPU platform and asserted. ANI-2x was run on torch CPU.

```bash
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
cd <repo>
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=$PWD

# Part A: measure (writes only --out), regenerate, rebuild the sidecars, verify
$PY benchmarks/ground_truth/branch_consistent_emm.py --molecule all --workers 8
$PY benchmarks/ground_truth/branch_consistent_emm.py --molecule all --workers 8 --write
$PY benchmarks/ground_truth/type_level_emm.py --molecule all --workers 8
$PY benchmarks/ground_truth/branch_consistent_emm.py --molecule all --workers 8 \
    --out reports/data/branch_consistent_emm_verify.json   # 0 nodes improve, every grid

# floors (three stages), and every floor-derived record
$PY benchmarks/validation/branch_consistent_floors.py
$PY benchmarks/validation/floor_definition.py --molecule all --permutations 10
$PY benchmarks/validation/floor_lottery.py --molecule all --permutations 50
$PY benchmarks/validation/d3_learning_curve.py
$PY benchmarks/validation/floor_dependents.py
$PY benchmarks/validation/shared_metric.py --molecule butane --no-cross --n-train 24 --seeds 5 --json reports/data/shared_metric_butane.json
$PY benchmarks/validation/shared_metric.py --molecule butanol --no-cross --n-train 200 --seeds 5 --json reports/data/shared_metric_butanol.json
$PY benchmarks/validation/shared_metric.py --molecule ccssco --no-cross --n-train 400 --seeds 5 --json reports/data/shared_metric_ccssco.json
$PY benchmarks/validation/mirror_by_surface.py              # mirror_by_surface.json
$PY benchmarks/validation/mirror_by_surface.py --superseded # the pre-fix record, to compare

# the MD/export cluster, once, at 7/6 decimals. The seven groups ran in
# parallel (about 75 min wall); each writes only its own frcmods.
MDX=benchmarks/md_populations/md_extension.py
$PY benchmarks/md_populations/forces.py --molecule butane
$PY -c "from benchmarks.md_populations.forcefield import build_force_fields as b; b('butane', legs=['fitted_ridge'])"
$PY benchmarks/md_populations/stability.py --molecule butane
for m in butanol ccssco; do
  $PY benchmarks/md_populations/forces.py --molecule $m
  $PY benchmarks/md_populations/stability.py --molecule $m
  $PY $MDX --molecule $m
done
$PY $MDX --molecule acetanilide --equilibration-ps 0.5
$PY $MDX --molecule acetanilide --replicas 48 --equilibration-ps 0.5 --out reports/data/item9c_md_acetanilide30_replicas.json
$PY $MDX --molecule acetanilide --replicas 12 --sweep-replicas 12 --out reports/data/item9d_md_acetanilide30_eqsweep.json
$PY $MDX --molecule acetanilide --ladder 1 --ladder-ps 0.1 --sustained-K 1 --replicas 12 --sweep-replicas 12 --out reports/data/item9e_md_acetanilide30_1K.json
for g in acetanilide24 acetanilide24s8; do
  $PY $MDX --molecule $g --replicas 48 --equilibration-ps 0.5 --out reports/data/item9c_md_$g.json
  $PY $MDX --molecule $g --replicas 12 --sweep-replicas 12 --out reports/data/item9d_md_${g}_eqsweep.json
done
$PY $MDX --molecule glycol --equilibration-ps 0.5
# then the cross-molecule consumers:
$PY benchmarks/md_populations/auto_ridge_table.py --note "re-archived 2026-12-09 ..."
$PY benchmarks/validation/cancellation_table.py
$PY benchmarks/validation/export_faithfulness.py
$PY benchmarks/validation/cancellation_invariance.py --part all \
    --out reports/data/cancellation_invariance.json

# Part B (about 30 min at 4 workers)
$PY benchmarks/validation/mm_starts_production.py --molecule butanol --n-points 96 --workers 4

# Part C: measurement only, no grid is written (825 s / 748 s at 4 workers)
$PY benchmarks/validation/reference_branch_check.py --molecule acetanilide --workers 4 --sweeps 10
$PY benchmarks/validation/reference_branch_check.py --molecule butanol --workers 4 --sweeps 10

$PY -m pytest -q -p no:randomly
```

The ccssco group (forces, stability, `md_extension`) and the four consumers
were run a second time after the 4-decimal incident in §6. The committed files
come from that second run.
