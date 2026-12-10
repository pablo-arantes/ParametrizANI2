# The CLI's ground-truth floor is the published floor; `E_GAFF2` follows `E_MM`'s starts; d = 1 runs say "full grid computed" (2026-12-09)

Three CLI defects, each fixed in `parametrizani2/cli.py`. **No published
number in `reports/data/` moves** and nothing there was regenerated: the grids'
reference side is being regenerated in parallel, and every published number
and the pinned docs refit block will be re-derived after it. The acceptance
tests are therefore **structural** (the CLI against the published floor's own
function, computed live), not freshly pinned numbers. The one pin this change
had to move -- the `docs/quickstart.md` section 5 refit block -- is listed
below old → new and marked **provisional**.

Rerun commands are at the end. CPU, `OMP_NUM_THREADS=1`, fixed seeds.

## 1. `refit --ground-truth` did not fit the published floor's design

**What was wrong.** The published floor is
`benchmarks/validation/gtfit.py::consistent_full_grid_fit`: the grid loaded
with `zeroing="type"` and geometries, the instance list rebuilt as **every
proper torsion on a driven central type bond** (`instances_on_zeroed_type_bonds`:
the set `E_MM` zeroes and the frcmod overwrites, 27 on 1-butanol), and their
angles measured from the stored `geom_mm`. DESIGN 6.1 and pre-audit item 5 say
why that is the specification. The CLI instead fitted the grid's stored
**index**-level `e_mm` with the grid's stored index-level instance list (18 on
1-butanol).

Swapping only the surface (type-level `E_MM`, still the 18-instance list) was
measured by the coordinator and is *worse* -- 0.2117 on 1-butanol -- because
nine zeroed torsions then have no column. Both CLI numbers were a second
implementation of "the floor" disagreeing with the first: the seven-times
defect pattern of this project.

**The repair: one implementation.**

- `instances_on_zeroed_type_bonds`, `measure_instance_angles`,
  `points_with_instances`, `angle_blocks_for` and `specs_from_grid` moved from
  `benchmarks/validation/gtfit.py` to a new module next to the loader,
  **`benchmarks/ground_truth/consistent.py`**, together with
  `consistent_design(gt, sysinfo)` (the whole design: specs, instance list,
  points, angle table, blocks) and `grid_system(name)` (the topology the list is
  enumerated from: `systems.cached_only` for the development grids,
  `export_grid.unseen_system` for the unseen ones).
- `gtfit` imports them from there and re-exports them, so every
  `gtfit.<name>` caller is unchanged, and
  `consistent_full_grid_fit` now builds its design through
  `consistent_design`. `floor_definition._system` and `floor_lottery._system`
  delegate to `grid_system` instead of repeating its dispatch.
- The CLI's ground-truth path (`_ground_truth_design`) calls
  `consistent_design` -- the function the floor calls -- and fits the
  resulting points, specs and instance list as they stand
  (`_InventoryView(..., consistent_set=True)`; `_final_fit` does not try to
  re-derive or reduce them). It is a test, not a claim, that the CLI goes
  through these functions: `test_the_cli_and_the_floor_share_one_implementation`
  asserts `gtfit.X is consistent.X` and spies on the call.
- `--zeroing {auto,type,index}` on `refit` and `plot`. `auto` (default) is the
  type-level design when the grid has `NAME_emm_typelevel.npz`, its geometries
  and its topology, else the grid's own single surface, with the reason printed
  and recorded. `type` refuses rather than falling back. `index` is the old
  behaviour, kept for comparison and labelled "NOT the published floors'
  design" wherever it is printed.
- The command prints which surface and how many instances it used, and
  `run.json` records it under `fit.ground_truth_design`
  (`zeroing_requested`, `zeroing_used`, `n_instances`,
  `is_published_floor_design`, `auto_fallback_reason`).

Published-floor reproduction after the move, bit for bit:
`consistent_full_grid_fit` gives butane 0.0038686764207223395 and 1-butanol
0.18771326252200443, the values in `reports/data/floor_definition.json`.

### The numbers: CLI floor against the published floor

`refit --ground-truth NAME --term-search none --no-ridge-auto` (CLI) against
`consistent_full_grid_fit` computed live (published; equal to
`reports/data/floor_definition.json` on every grid). kcal/mol.

| grid | CLI before | published | CLI − published, before | CLI after | CLI − published, after |
|---|---|---|---|---|---|
| butane | 0.0037898 | 0.0038687 | −7.9e-05 | 0.0038687 | −8.4e-13 |
| butanol | 0.1919341 | 0.1877133 | **+4.2e-03** | 0.1877133 | +1.4e-12 |
| ccssco | 1.0258229 | 1.0258229 | −1.3e-08 | 1.0258229 | −1.0e-12 |
| acetanilide | 0.6564205 | 0.6564207 | −2.8e-07 | 0.6564207 | −4.3e-12 |
| glycol | 0.5991252 | 0.5991253 | −9.7e-08 | 0.5991253 | +4.5e-13 |
| acetanilide24 | 0.8344726 | 0.8344729 | −3.4e-07 | 0.8344729 | +2.5e-12 |
| acetanilide24s8 | 0.5905167 | 0.5905169 | −2.2e-07 | 0.5905169 | −1.2e-14 |

The unseen grids (built by `fit`, single `E_MM`) already agreed to the 1e-6
of `test_the_cli_floor_is_the_benchmark_floor`; they now agree to 1e-12
because the CLI measures the instance angles from the stored geometries
exactly as the floor does, rather than reading the stored float table. ccssco
agreed before because its index- and type-level surfaces differ by 3e-6 RMS
and its lists coincide (7 torsions). Butane and 1-butanol are where the two
designs differ.

**Acceptance test:** `tests/test_cli_floor_is_the_published_floor.py`, one
case per committed grid with a sidecar (discovered, not listed: the three
development grids and the four under `unseen/`; a guard asserts the list is
not empty), CLI floor == `consistent_full_grid_fit` to 1e-6, plus the
instance count. The `fit --full-grid` → `refit --store` route is still
covered by `test_referee_reproducibility.py`.

### `plot`, `ground-truth --list` and `--info`

- **`plot --ground-truth`** fitted with the driver's in-loop fitter, which has
  no instance list and so fitted `nominal` on the index-level surface whatever
  `--design-mode` said -- a third fit of the same grid. It now resolves the
  same `--zeroing` source and fits through the same `_design_inputs` /
  `_final_fit` as `refit`; its "fit" surface is `E_MM` plus the exported
  AMBER correction on the fitted blocks. With `--term-search none
  --no-ridge-auto` on butane its full-grid RMSE is the published floor
  (0.0038686764207223395). `settings.json` records the fit
  (`ground_truth_fit`).
- **`ground-truth --info`** prints the summary of the surface `refit`/`plot`
  use by default, the stored (index-level) instance count, and the surface
  and instance count `--zeroing auto` resolves to.
- **`ground-truth --list`** is unchanged per grid: every column (d, step,
  nodes, GAFF2 RMSE) is independent of the `E_MM` surface (`e_gaff2` has no
  torsion zeroed). One footer line says how many grids carry the type-level
  design.

### What moved because of it

The default `refit --ground-truth butanol` (production settings) now fits the
type-level design. Its documented block, **provisional** (the reference side is
being regenerated):

| quantity | old (index-level, 18 instances) | new (type-level, 27 instances) |
|---|---|---|
| free parameters | 29 | **43** |
| rank / cond | 29 / 4.9e+03 | **43 / 3.88e+04** |
| training RMSE | 0.2325 | **0.2268** |
| CV RMSE | 0.2442 | **0.2448** |
| unridged CV | 0.2442 | **0.2283** |
| fitted constant | −146583.5086 | **−146582.3404** |
| ridge selected | 1e-7 | **1e-5** |
| GAFF2 / improvement | 0.7615 / +0.5290 | 0.7615 / **+0.5347** |

Pinned in `tests/test_docs_accuracy.py::test_the_refit_output_block_matches_a_real_refit`
with this old → new, which now also runs the documented command itself. The
default command prints two warnings instead of four: with geometries loaded
the instance keying is fully verified (no "PARTIALLY verified"), and the list
is already the consistent one (no "could not reduce"). Both still appear with
`--zeroing index`, and the page explains them there.

Other pins: none moved. The index-level pins elsewhere
(`test_cv_ridge_consistency.py`, `test_figure_reports_the_fit.py`, 0.2325) are
`gtfit.full_grid_fit` on the index-level grid, which this change does not
touch. One test was made like-for-like rather than changed in strength:
`test_referee_reproducibility.py::test_a_store_carries_its_baseline_into_refit_and_says_when_it_has_none`
builds a store from the **index-level** grid and compares it with a grid
refit at 1e-12; that refit is now `--zeroing index`, since the default is a
different surface.

## 2. `E_GAFF2` under `mm_starts = "all_available"`

**What was wrong.** `cli._gaff2_twin` rebuilds the run's `E_MM` minimizer with
`zero_driven=False`, inheriting `MMSettings.mm_starts`, but
`_compute_gaff2_baseline` called it with one start (`geom_mm`). Under
`"all_available"` `E_MM` is the lowest restrained objective over the
generator's start, the reference-relaxed geometry and every usable candidate,
so `E_GAFF2` did not get the same branch selection and the improvement over
GAFF2 was biased upward.

**The repair.** Those starts exist only while a point is computed (the store
keeps `geom_mm` and `geom_ref`, not the candidates), so when the `E_MM` engine
multi-starts the stage factory wraps it (`_MMWithGaff2Twin`): each
`minimize(target, positions, extra_starts)` runs `E_MM`, then the twin's
`RestrainedMinimizer.run(target, positions, extra_starts=extra_starts)` -- the
same method, on the same arguments -- and the result rides in the point's meta
(`mm_gaff2`). `_compute_gaff2_baseline` reads those records under a separate
protocol string (`GAFF2_PROTOCOL_ALL_STARTS`), checks that each record's start
labels equal `E_MM`'s (`mm_start_objectives`), and fails a point without one
loudly instead of falling back to one start.

**`mm_starts = "single"` (the production default) is untouched**: the engine
is not wrapped, and `E_GAFF2` keeps its documented protocol (`GAFF2_PROTOCOL`,
one start from `geom_mm`). The CLI still has no `--mm-starts` flag, so a CLI
run reaches the new path only through a context that sets `mm_starts`.

**Test:** `tests/test_cli_gaff2_start_parity.py` (OpenMM): three butane nodes
through a real `PointComputer`, generator + reference + two candidate starts,
so both sides try 4 starts. Asserted: same start labels and count; the
recorded `E_GAFF2` equals an independent `twin.run` on the same arguments to
1e-9 and equals the lowest-objective single-start minimum among those starts to
1e-6; the baseline returns exactly the records; a point without a record
fails; the single default returns the unwrapped engine and the old protocol.
On butane the two surfaces select different starts at two of three nodes
(e.g. node −120°: `E_MM` from a candidate, `E_GAFF2` from the reference), with
sub-1e-4 kcal/mol effect -- butane has no branch problem; the test is about
parity, not magnitude.

**Not changed, flagged:** the notebook builds its own engine factory and does
not use the wrapper (it never sets `mm_starts`); `parametrizani2/mm.py`'s
module docstring ("Which minimum", the paragraph on the CLI's twin) still
describes the pre-fix state and is not this change's file.

## 3. A default `d = 1` run reads as a failure

At `d = 1` the defaults are a 15 deg grid (24 nodes) and `n_min` 22, so a
default `fit` computes the whole grid with one fit and ended with `converged:
False` / "sampler exhausted". No default changed. The printed report now adds,
under the loop report and again above the final fit,

```
full grid computed (all 24 nodes of the 15 deg grid attempted, 24 usable); convergence not tested: the stopping rule needs a window of refits and the grid ran out first. Not a failure: there is nothing left to sample, and the final fit uses every usable node
```

and `run.json` carries `loop.full_grid_computed`, `loop.convergence_tested`
and `loop.outcome` next to the unchanged `converged` and `stop_reason`.
"Tested" means the correction window was full at the last refit (or the
held-out plateau had a window), as `ConvergenceMonitor` decides it -- so 10 deg
(four refits, three changes) is still "not tested", and 7.5 deg converges on
the synthetic surface. Documented in `docs/limitations.md`. Test:
`tests/test_cli_full_grid_outcome.py` (synthetic surface, CLI defaults).

## 4. Hard rules

- d = 1 v1 regression: `benchmarks/validation/v1_regression.py` worst
  |delta| **5.556e-07**, and element by element identical to
  `reports/data/v1_regression.json` (180 leaves, 0 differences).
- Test suite: **1406 passed, 4 skipped, 0 failed** (`-q -p no:randomly`,
  `OMP_NUM_THREADS=1`), against 1383 / 4 / 0 on `audit`: the 23 new tests
  are 15 + 3 + 5 in the three new files. No test skipped, weakened or deleted.

## 5. Rerun

```bash
export OMP_NUM_THREADS=1
PY=/Users/pabloarantes/miniforge3/envs/parametrizani2/bin/python
for g in butane butanol ccssco; do
  $PY -m parametrizani2 refit --ground-truth $g --term-search none \
      --no-ridge-auto --no-plots --no-export --out /tmp/floor_$g
done
for g in acetanilide glycol acetanilide24 acetanilide24s8; do
  $PY -m parametrizani2 refit --ground-truth $g --root benchmarks/ground_truth/unseen \
      --term-search none --no-ridge-auto --no-plots --no-export --out /tmp/floor_$g
done
$PY -m pytest -q -p no:randomly tests/test_cli_floor_is_the_published_floor.py \
    tests/test_cli_gaff2_start_parity.py tests/test_cli_full_grid_outcome.py
$PY benchmarks/validation/v1_regression.py --json /tmp/v1.json
```

Env: `/Users/pabloarantes/miniforge3/envs/parametrizani2` (Python, NumPy,
OpenMM on the CPU platform), seeds as in the CLI defaults (`--fit-seed 0`).

## 6. Changed numbers (fragment format)

| report | quantity | old | new | reason |
|---|---|---|---|---|
| docs/quickstart.md §5 | `refit --ground-truth butanol` free parameters | 29 | 43 (provisional) | CLI now fits the type-level design (27 instances) |
| docs/quickstart.md §5 | rank / cond | 29 / 4.9e+03 | 43 / 3.88e+04 (provisional) | same |
| docs/quickstart.md §5 | training RMSE | 0.2325 | 0.2268 (provisional) | same |
| docs/quickstart.md §5 | CV RMSE | 0.2442 | 0.2448 (provisional) | same |
| docs/quickstart.md §5 | improvement over GAFF2 | +0.5290 | +0.5347 (provisional) | same |
| docs/quickstart.md §5 | fitted constant | −146583.5086 | −146582.3404 (provisional) | same |
| docs/quickstart.md §5 | warning: cond / ridge / ratio | 4.496e+04 / 0.0001 / 721 → 4.29 | 3.883e+04 / 1e-05 / 590 → 8.54 | same; the old values were already stale (pre branch-consistency fix) |
| docs/quickstart.md §9 | CLI floor vs published, butane / butanol | 0.0038 vs 0.0039 / 0.2131 vs 0.2024 | equal to 1e-6 (measured ≤ 4.3e-12) | the CLI floor is now the published floor; the old page numbers predated the branch-consistency fix (measured before this change: 0.0038 vs 0.0039 / 0.1919 vs 0.1877) |

No number in `reports/data/`, `reports/SUMMARY.md`, `DESIGN.md` or
`README.md` moves; none of those files was edited.

## 7. What got worse, or does not reconcile

- **CV RMSE of the documented production refit is 0.0006 worse** (0.2442 →
  0.2448) while the training RMSE is 0.0057 better: a different surface and
  14 more parameters, and the ridge the fit stops at is 100x larger (1e-7 →
  1e-5). That is the specification change, not a tuning result.
- **The quickstart's §9 numbers were already stale before this change.** It
  said "0.2131 against 0.2024" for 1-butanol; the measured pre-fix values on
  the current grids were 0.1919 against 0.1877. Reported, and replaced.
- **The unseen grids' agreement was 1e-7, not 1e-12, before.** Not a
  defect (inside the 1e-6 the old test asked for), but the source is worth
  stating: the old CLI read the stored float table of instance angles, the
  floor measures them from the stored geometries. Now both measure.
- **`mm.py`'s docstring is now stale** on the `E_GAFF2` start policy (it
  says the twin is called with one start); not this change's file.
- **`--zeroing` is documented in `--help` and `docs/quickstart.md` only.**
  `docs/api/cli.md` has no per-flag list for `refit`, so nothing there is
  wrong, but it does not mention the flag; not this change's file.
