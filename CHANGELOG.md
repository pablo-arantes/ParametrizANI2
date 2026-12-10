# Changelog

All notable changes to ParametrizANI2. Dates are ISO 8601. The detailed,
old -> new record of every correction is `reports/CHANGES_PRE_AUDIT.md` and
`reports/changes/`; the state of the science is `reports/SUMMARY.md`
("State at 0.1.0").

## [0.1.0] - 2026-12-10

First public beta, released on GitHub. It is not on PyPI; install from the
repository (`docs/installation.md`).

### What the package does

- Fits the AMBER/GAFF2 torsion terms of `d >= 1` dihedrals **together**
  against a relaxed reference surface (ANI-2x by default; AIMNet2, MACE and
  GFN2-xTB are also wired in), sampling the `d`-dimensional surface sparsely
  and refitting analytically after every batch.
- Exports an frcmod covering several quartets at once, with the sibling
  zeroes, and rebuilds AMBER, GROMACS and OpenMM topologies from it.
- `basis="v1"` reproduces ParametrizANI v1 at `d = 1`: worst |delta| 5.556e-07
  against a 1e-6 requirement (`reports/data/v1_regression.json`).
- Command line: `fit`, `refit`, `ground-truth`, `plot`, `info`. A Colab
  notebook (it installs from the GitHub repository, so it works once the
  repository is published) and an mkdocs site.
- Seven committed relaxed ANI-2x reference grids: butane (`d = 1`), 1-butanol
  and acetanilide at 30 deg, 24 deg / 4 starts and 24 deg / 8 starts
  (`d = 2`), CH3CH2SSCH2OH and ethylene glycol (`d = 3`).

### Added during the pre-audit revision and the audit

- Automatic ridge selection for `shared` fits (`FitSettings.ridge_auto`, on by
  default) and the amplitude-health diagnostics `cond_warn = 1e3`,
  `cancellation_warn = 10`, `cancellation_severe = 100` on `FitResult`.
- A ridge that cannot make a fit integrable raises a `RuntimeWarning`
  ("RIDGE FAILED") and sets `FitResult.ridge_failed` (it was logged at INFO).
- A held-out stopping rule, alongside the specified convergence criterion.
- `MMSettings.mm_starts` (`"single"`, the default, or `"all_available"`);
  under `"all_available"` the CLI computes `E_GAFF2` from the same starts as
  `E_MM`.
- `MMSettings.on_zeroing_mismatch = "raise"`: the MM side refuses to run when
  the torsions it zeroes are not the ones the frcmod will overwrite.
- CLI flags `--ridge LAMBDA`, `--no-ridge-auto`, `--zeroing {auto,type,index}`,
  `--full-grid` (build a reference grid for your own molecule) and `--root`
  (find the committed grids from a non-editable install). Every `fit` and
  `refit` reports default GAFF2 on the same points (`fit.gaff2_baseline`).
- Tests of `reference.energy_scale` against `scipy.constants` / ASE and
  against ANI-2x's ethane rotational barrier (3.04 kcal/mol, checked in a
  2-4 kcal/mol window), proven by mutation; a `record_pin` marker on tests
  that only re-read a committed record; `docs/testing.md`.

### Changed

- **Sampling default** `SamplingSettings.mode = "sobol"` (was `grid-random`,
  which stays available as the mode that reproduces Hopkins). Re-measured on
  the current grids, `sobol` is better or equal in 41 of 42 cells; the
  pre-registered "every cell" criterion was not met as written (one cell,
  1-butanol `nominal` at `cv_tol = 0.05`, +0.0032 kcal/mol, not at the
  shipped settings), and `sobol` stays the default by owner decision
  (2026-12-10). `cv_tol` stays `1e-4`.
- **Export precision**: 7 `PK` / 6 `PHASE` decimals (was 4 / 4). Worst
  export error over every configuration 1.6694e-06 kcal/mol
  (`reports/data/export_faithfulness.json`).
- **CV folds are keyed on the points** (`fitting._fold_order`), so a fit is
  selects the same terms, folds and ridge under any permutation of its
  rows. Its parameters are bit-identical with Accelerate (macOS) or
  OpenBLAS, and equal to about 1e-11 with MKL (the conda stack on Linux).
  It still depends on `random_state` (`--fit-seed`).
- **The cancellation ratio is computed on the canonical series** (one phasor
  per torsion type and periodicity), so rewriting the same potential cannot
  move it.
- `shared` fits only the quartets `mm.py` zeroes, so no aromatic ring bond
  gets a fitted record.
- The benchmark MD harness (`benchmarks/md_populations/stability.py`)
  equilibrates for 5 ps, 10 ps below 100 K (was 0.5 ps).
- **The reference grids were corrected four times**, and every dependent
  number re-measured: the floor is the basis minimum (2026-12-06); the
  type-level `E_MM` is a single point at the shipped geometry (2026-12-08);
  `E_MM` is the lowest restrained minimum at each node (2026-12-09); `E_ref`
  is the lowest constrained minimum and `E_GAFF2` is multi-start
  (2026-12-10).

### Fixed

- `conformers.angle_errors` dropped a periodic wrap, so converged points at
  the -180 deg seam were discarded as failed optimizations.
- Instance angles were keyed by list position; they are re-measured from each
  instance's own atoms.
- `parametrizani2 fit` could not run end to end (no stage factory, an
  unpicklable worker factory, no entry point).
- `refit --ground-truth` fitted a different design from the published floor;
  it now equals it to 1e-12.
- Twenty invariant tests skipped on every clean checkout because their
  fixture lived under a gitignored path.

### Retracted or corrected claims

- Every "runs N% too hot" MD verdict: an artefact of the 0.5 ps
  equilibration.
- "Points to beat GAFF2 are linear in `d`": censored at the first `N` fitted.
- The d=3 "ceiling": it is a schedule.
- The 95-100% joint-fit win rate. Re-measured on the current grids: at
  equal points the joint fit wins against every separate protocol except
  the single-start relaxed scan on the `d = 3` molecule (−0.52 / −0.55
  kcal/mol, 26% of pairs); at equal reference optimisations it loses 6 of 8
  cells against scans that spend one optimisation per point, and ties 2.
- The headline point counts to beat GAFF2: 12 / 14.5 / 21 on the superseded
  grids. On the current grids the first-passage medians are 12 / 13 / 16.5
  (`nominal`) and 15 / 15 / 19 in the shipped `shared` design; staying below
  GAFF2 takes 14 / 17 / 28.5 (19 / 19 / 29.5). The CLI's dry-run banner now
  prints the shipped-design value.
- Export faithfulness of 6e-05 at 4 decimals: it was 1.27e-03.
- The improvement over GAFF2 at `d = 3`: 18% smaller than first published
  (1.576 -> 1.286 kcal/mol).

### Known limitations

Five molecules; no ring torsion, charge or stereocentre fitted; `d = 4`
untested; MD in the gas phase only; charges are never refitted. The
unregularised `shared` export is not integrable on two of the molecules (the
shipped ridge fixes it). Results depend on `random_state`. The point count
to match the full-grid fit was measured on grids since corrected and has not
been re-measured. See `docs/limitations.md` and `reports/SUMMARY.md`.
