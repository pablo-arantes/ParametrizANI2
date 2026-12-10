# Referee reproducibility: audit item 10, and the user-facing release check

Branch `worktree-agent-a222f351d61950243`, from `audit` at `e941c86`, with
`refs/heads/audit` merged in at `0e4e2d0` (for `ca5f0d1`: `environment.yml`,
`CITATION.cff`, CI). Nothing pushed or published.

| commit | what |
|---|---|
| `0b23810` | `--ridge` and `--no-ridge-auto` on `fit`/`refit`/`plot` (audit H-8) |
| `0d093fa` | `environment.yml` is the one definition of the environment |
| `966e792` | README and `docs/index.md` headline say only what was measured; 0.1.0 beta |
| `b4403cb` | `mkdocs build --strict` passes, with a guard |
| `3ff716a` | item 10 in the CLI: GAFF2 in every run, `fit --full-grid`, `--root` |
| `2727686` | notebook: publication notice, working fallback, GAFF2, API test |
| `f355e9c` | quickstart section 9, and every block corrected against a real run |

**No fit numerics changed.** No change to `fitting.py`, `mm.py` or `driver.py`,
and no number in `reports/` was touched. `reports/SUMMARY.md` and `DESIGN.md`
were not edited; proposed text for them is at the end.

## Audit item 10, before and after

> "A referee cannot reproduce the headline on their own molecule: no way to
> build a grid, no GAFF2 baseline in any run output, and `--ground-truth`
> fails from every directory."

| part | before | after |
|---|---|---|
| **build a grid** | No user path. `ground-truth --generate` accepts only `butane`, `butanol`, `ccssco`. The item 7 route (`fit` with hand-set flags, then `benchmarks/unseen/export_grid.py`) is bound to that script's own two molecules and writes into the repository. | `fit --full-grid` is the item 7 recipe as one flag: `--mode grid-random`, `max_points = max_attempts = nodes`, `n_min = nodes + 1`, so no in-loop fit and no convergence test can stop the loop. It changes which points are computed, not how (pinned: identical `fit_settings` and chemistry flags with and without it). Contradicting explicit flags, and a step that does not divide 360, are refused. Its floor is `refit --store OUT/store --term-search none --no-ridge-auto`. On the unseen acetanilide grid (built by `fit`), that refit equals `gtfit.consistent_full_grid_fit` to 1e-6, and GAFF2 equals the grid's `gaff2_baseline_rmse` to 1e-12. There is one floor, reached two ways. |
| **GAFF2 in run output** | Absent from every `run.json` and every log. | Every `fit` and `refit` prints `default GAFF2 X kcal/mol on the same N points (fit Y, improvement +Z)` under the training RMSE, and writes `fit.gaff2_baseline` to `run.json`. Both RMSEs are mean-centred and taken over the fit's **scored** points, after `--energy-cap` and periodic de-duplication; a cap moves both to the same subset. `fit` computes E_GAFF2 after the loop with the run's own `E_MM` minimizer rebuilt `zero_driven=False` (the `export_grid.py` protocol) and stores it in the store's meta, so `refit --store` and `--resume` reuse it. Against the unseen grids' committed `e_gaff2`: max \|diff\| 0.0064 kcal/mol over 144 acetanilide nodes, from float32-rounded starts. `refit --ground-truth` reads the grid's column. |
| **`--ground-truth` from any directory** | It already worked for an editable install and from inside a checkout (finding 14's locator). It failed for a **non-editable** install (a wheel) from any directory outside a checkout, unless `PYTHONPATH` pointed at a checkout, which then runs the checkout's copy instead of the installed package. | `--root DIR` (on `ground-truth`, `plot`, and now `refit`) pointed at a checkout's `benchmarks/ground_truth` also locates the loader. A wheel install now works from any directory without shadowing itself. Tested from a temp cwd both ways: package imported from the checkout, and package copied away from it (wheel-like), where it fails with a message listing where it looked and naming `--root`, then succeeds with `--root`. Also run from the real wheel install: `ground-truth --list --root ...` and `refit --ground-truth butanol --root ...` exit 0 from a directory outside the repository. |

## Fresh-install smoke test

Clean tree of `3ff716a`, built and installed outside the repository:

```bash
git archive HEAD | tar -x -C rel/src
$ENV_PY -m pip wheel ./src --no-deps --no-build-isolation -w dist
$ENV_PY -m venv --system-site-packages venv        # ENV_PY = the project interpreter
venv/bin/python -m pip install dist/parametrizani2-0.1.0.dev0-py3-none-any.whl
cd rel/work                                        # not inside any checkout
parametrizani2 --help                              # exit 0
parametrizani2 --version                           # parametrizani2 0.1.0.dev0
parametrizani2 info --defaults                     # exit 0
```

The wheel holds the 14 modules of `parametrizani2/` and nothing else. The
grids and `benchmarks/` are not in it, by design.

`info` from that venv reported **AmberTools missing**:
`topology.amber_executable` looks in `PATH`, then `$AMBERHOME/bin`, then next
to `sys.executable`, and a venv's interpreter is not where conda put
`antechamber`. With the conda environment's `bin` on `PATH` (what
`conda activate` does) all three tools and all three stages are `ok`. The
documented install, `pip install -e .` inside the conda environment, does not
hit this.

### One real end-to-end fit on a molecule no benchmark uses

Methoxyethane, `CCOC`, `d = 1`, torsion `0,1,2,3`. Confirmed absent from
every grid and registry in the repository. All runs used the wheel install,
from the temp directory, on an Apple M3 Pro, CPU only, fixed default seeds.

| command | wall (real) | result |
|---|---|---|
| `fit --smiles CCOC --dihedrals 0,1,2,3 --out run_ccoc` (every default) | 41.6 s | exit 0; 24/24 usable; `sampler exhausted`; `converged: False`; training 0.1215, CV 0.2588, **GAFF2 0.4751 on the same 24 points** |
| `fit ... --full-grid --grid-step 10 --out mygrid` | 82.4 s (1 worker, the default); 41.7 s (`--workers 4`) | exit 0; 36/36 usable; shipped fit 0.2223, **GAFF2 0.4754 on the same 36 points**; identical numbers at both worker counts |
| `refit --store mygrid/store --term-search none --no-ridge-auto --out myfloor` | 1.9 s | exit 0; **floor 0.0123**, rank 21/21, cond 1.05e5, GAFF2 0.4754 on the same 36 points; warns of 103x cancellation |

`tests/test_referee_reproducibility.py::test_a_new_molecule_end_to_end_grid_fit_floor_and_gaff2`
runs the same path at 30 deg and one start per node (about 10 s), marked
`slow`, `needs_ml` and `needs_ambertools`.

## Every README and quickstart command, run as written

Run in a fresh editable install of the clean tree (`pip install -e
".[plots,test]"` into a `--system-site-packages` venv), from the checkout
root, unless noted.

| command | result |
|---|---|
| `git clone https://github.com/pablo-arantes/ParametrizANI2.git` | **fails until the repository is published** (release blocker 1) |
| `conda env create -f environment.yml` | Not installed (it would download several GB). `conda env create -f environment.yml -n <throwaway> --dry-run` **solves** in 22 s. `mamba` crashed in this sandbox at startup (libcurl/CFPreferences), before reading the file. |
| `pip install -e ".[plots,test]"` | ok |
| `parametrizani2 info` | ok |
| `parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run_butanol` | exit 0 after **762 s** (one worker); `hard cap on points reached (max_points=300)`, `converged: False`, 300 usable; training 0.2690, CV 0.3252, GAFF2 0.7612 on the same 300 points. The page said this was a 4-worker run; the audit's 1135.6 s was **one** worker, the default. Fixed. |
| `parametrizani2 fit ... --dry-run` | ok; the documented block was stale (old guideline labels, wrong output path, missing lines). Fixed. |
| `parametrizani2 fit ... --out run_butanol --resume` | ok, 10.6 s; reuses the stored GAFF2 energies |
| `refit --store run_butanol/store --out refit_symmetric --phase-mode symmetric` | ok (0.2618) |
| `refit --store run_butanol/store --out refit_cheap --cv-tol 0.05` | ok (0.2884) |
| `refit --store run_butanol/store --out refit_full --term-search none` | ok (0.4521) |
| `ground-truth --list`, `ground-truth --info butanol` | ok |
| `refit --ground-truth butanol --out refit_gt` | ok; the block matches (47 params, 0.2660 / 0.2832). It prints **four** warnings; the page said three. Fixed, and the fourth is explained. |
| `plot --ground-truth butanol --out figs` | ok |
| `plot --ground-truth ccssco --out figs3 --slice-dim 2 --n-slices 5` | ok |
| `python benchmarks/preliminary_convergence.py --json study.json` | ok, 48 s |
| `plot --convergence study.json --which convergence --out figs` | ok |
| section 9: `fit --full-grid ...`, `refit --store mygrid/store ...` | ok (table above) |
| `pip install -r docs/requirements.txt`, `mkdocs build --strict` | ok in `.venv-docs` (below) |

`tests/test_notebook_api.py` also parses every `parametrizani2` command line
in `README.md`, `docs/**/*.md` and the notebook (40 of them). Each must name
a real subcommand and real flags, and each fenced command without a
placeholder must parse in full.

## Docs build

Before: `mkdocs build --strict` failed on 13 griffe warnings. They came from
prose after a `Parameters` section in three `plots.py` docstrings
(`surface_panels`, `convergence_curves`, `sampled_points`). The fix was text
only: a `Notes` section header.

After: exit 0, 0 warnings. The build ran in a throwaway venv in the worktree
(`.venv-docs/`, untracked, never committed: mkdocs 1.6.1, mkdocs-material
9.8.2, mkdocstrings 1.0.8). The project environment was not touched. The
guard is `tests/test_docs_build.py`:

- the strict build, which skips cleanly when mkdocs is absent;
- an AST lint for prose directly under `Parameters` / `Other Parameters`,
  which always runs;
- a test that the lint catches the pattern that broke the build.

CI (`ca5f0d1`) runs the strict build as its own job.

## Notebook

- **Added, near the top:** "Before you run this notebook: it needs the
  published repository … That repository is not public yet, so until it is,
  the install cell stops with an error and nothing after it can run." The URL
  `git+https://github.com/pablo-arantes/ParametrizANI2.git` is unchanged
  (pinned by a test).
- **Bug fixed: the benchmark fallback could not work on Colab.** It did
  `from benchmarks.ground_truth.loader import load_ground_truth`, but
  `pip install git+…` does not install `benchmarks/`. The install cell now
  keeps a shallow clone of the same repository. The fallback loads through
  `cli._load_ground_truth(name, root=benchmark_root)`, with
  `benchmark_root` as a form field.
- **GAFF2 on the same points** is printed next to the fit and written to the
  notebook's `run.json`, through the CLI's own `_gaff2_comparison` and
  `_compute_gaff2_baseline` (one implementation).
- The withdrawn "grows roughly **linearly** in *d*" sentence and the
  "reliably beats default GAFF" guideline label are replaced. The guidelines
  are labelled the thesis's rules of thumb.
- **The new check found no API drift.** `tests/test_notebook_api.py`
  statically resolves every `parametrizani2` import, `module.attr` chain,
  keyword argument and positional count, and every attribute read off a value
  whose type it can infer (constructors, return annotations, field
  annotations, loop variables over typed sequences). It found 0 errors in the
  notebook and in the quickstart's Python block. A planted-drift test proves
  it catches each kind of error, and a coverage test proves the attribute
  check really reached `FitResult`, `DriverResult`, `IterationRecord`,
  `MoleculePrep`, `FrcmodUpdate`, `TorsionInventory` and the settings classes.
  It also pins two more things:
  - The notebook's `CONTEXT` keys equal `cmd_fit`'s `ctx` keys, and every
    non-structural key is a named parameter of some stage factory. The
    factories take `**_unused`, so a misspelt knob would otherwise vanish
    silently.
  - The notebook reads only keys `_env_report()` has.

## Tests

New files:

- `tests/test_referee_reproducibility.py` (14 tests, item 10).
- `tests/test_notebook_api.py` (12 tests).
- `tests/test_cli_ridge_flags.py` (ridge flags).
- `tests/test_docs_build.py` (3 tests).
- `tests/test_installation_environment.py` (every conda package
  `installation.md` names is in `environment.yml`).

Every CLI run in them writes under `tmp_path`.

**One test was replaced, legitimately.**
`tests/test_cli_backend_names.py::test_there_really_is_no_ridge_cli_flag`
asserted that the CLI had no ridge flag. Audit H-8 asked for one, so the test
became `test_the_ridge_cli_flags_exist_and_are_documented_in_help`. Its
docs assertion was inverted to require the new `docs/methods.md` text. No
other test was weakened, skipped or deleted.

Full-suite result and the v1 regression: see "Suite" at the end.

## Findings, stated plainly

1. **Quickstart timing said "4 workers"**; the measured 1135.6 s run used one
   (the default). Fixed.
2. **Quickstart said `refit --ground-truth` prints three warnings**; it
   prints four. Fixed, and the fourth ("could not reduce the instance list
   …") is explained.
3. **The notebook's benchmark fallback was broken** after a pip install.
   Fixed (above).
4. **`run.json` lacked `ridge_used`, `ridge_auto` and `cancellation_ratio`**.
   Added in `0b23810`.
5. **On the three development grids, the CLI floor is index-level.**
   `refit --ground-truth X --term-search none --no-ridge-auto` fits the
   grid's stored `e_mm` (index-level zeroing) and gives butane 0.0038 and
   1-butanol 0.2131. The published floors use the type-level `E_MM`
   (`*_emm_typelevel.npz`): 0.0039 and 0.2024. GAFF2 is the same either way.
   The unseen grids agree exactly. Documented in quickstart section 9; not
   changed, because `benchmarks/ground_truth/` and the loader are not mine.
6. **A floor on too few nodes is not a floor.** On methoxyethane at 30 deg
   (12 nodes, 21 columns): rank 12/21 and RMSE 0.0000. The refit warns
   ("rank deficient", "fewer points than parameters"). Documented.
7. **The floor parameters are not exportable.** 103x cancellation and
   max\|PK\| 80 kcal/mol on methoxyethane. Documented as "an instrument, not a
   parameter set".
8. **The shipped fit sits far above the floor on methoxyethane**: 0.2223
   against 0.0123, with GAFF2 at 0.4754. On butane it is 0.0116 against
   0.0038 (GAFF2 0.0693). It still beats GAFF2 on both, but on the new
   molecule the gap is 18x. No change made (fit numerics are out of scope);
   flagged for whoever owns the defaults.
9. **At `d = 1`, a default `fit` computes the whole 15 deg grid.** `n_min` is
   22 and the grid has 24 nodes. The loop fits once, exhausts the sampler and
   reports `converged: False`, so there is no sparse sampling at `d = 1` with
   the defaults. Driver defaults are not mine; flagged.
10. **`preliminary_convergence.py` cannot reproduce 12 / 14.5 / 21.** Its
    first fit is at `2*d*nmax + 1`, so its "N to beat GAFF2" is censored
    (it prints 22 on 1-butanol). The headline comes from
    `benchmarks/validation/linearity.py` with `n_min = 4`, `nominal`, Sobol,
    on the superseded grids (SUMMARY section 2). This is now said next to
    the command.
11. **No documented command runs the crossing-point study on a new
    molecule.** `linearity.py --root` reads `*_grid.npz`, and nothing
    documented turns a `fit --full-grid` store into one: `export_grid.py`
    serves only its own two molecules. Stated in quickstart section 9.
12. A venv layered on the conda environment does not find AmberTools unless
    the environment's `bin` is on `PATH` (above).
13. The driver's loop report still prints "(hard minimum) / (beats GAFF) /
    (reasonable without exception)". They are labelled "thesis guidelines",
    so they are attributed, but they are not this project's measurements.
    `driver.py` is not mine.
14. `conformers.check_ring_policy` has prose under `Raises` that renders as a
    fake exception entry. griffe does not warn there. Not mine.

## Release blockers that need the owner's decision

1. **Publish the repository.** Until
   `https://github.com/pablo-arantes/ParametrizANI2` is public, these fail:
   - the README's first command (`git clone`);
   - the notebook's install cell (`pip install git+…`, and the clone);
   - the Colab badge link.

   Both the README and the notebook now say so up front. Only the owner can
   decide this.
2. **The AIMNet2 fork** the notebook clones
   (`https://github.com/pablo-arantes/AIMNet2.git`) must also be public for
   the install cell to complete. Not verified here.
3. **Version string.** `pyproject.toml` says `0.1.0.dev0`, and the README
   says "0.1.0 beta". Not bumped, as instructed; choose the release version.
4. **The README's headline medians (12 / 14.5 / 21) were measured on
   superseded grids**, with `n_min = 4`, `nominal` design and Sobol (SUMMARY
   section 2). The README sentence does not carry that caveat. Re-measure on
   the rebuilt grids before release, or add the caveat.
5. **Grids are not in the wheel.** A non-editable install needs a checkout
   (`--root`) for every `--ground-truth` command. Either ship them as package
   data or a download, or accept GitHub-only installs.
6. **`environment.yml` pins are lower bounds**, and today they resolve to
   untested newer releases:
   | package | resolves to | tested |
   |---|---|---|
   | numpy | 2.5.5 | 2.4.6 |
   | pytorch | 2.15.0 | 2.8.0 |
   | openmm | 8.6.1 | 8.5.1 |
   | ambertools | 26.0 | 24.8 |
   | rdkit | 2026.09.3 | 2025.09.5 |

   Decide whether the release ships a lock file or upper bounds.
7. **Whether a referee must be able to run the crossing-point study on their
   own molecule** (finding 11). If so, a documented store-to-grid export is
   needed. It belongs to the `benchmarks/` owners, not the CLI.

## Proposed text for `reports/SUMMARY.md` and `DESIGN.md` (not applied)

For SUMMARY (a CLOSED entry):

> **CLOSED: audit item 10, a referee can reproduce the headline on their own
> molecule.** `parametrizani2 fit --full-grid` builds the full ground-truth
> grid for any molecule (the item 7 recipe as one flag), and
> `refit --store OUT/store --term-search none --no-ridge-auto` gives its
> floor. On the unseen acetanilide grid, this equals the harness floor to
> 1e-6. Every `fit` and `refit` now records default GAFF2 on the same scored
> points as the fit, in the printed report and in `run.json`
> (`fit.gaff2_baseline`). `--root` lets a non-editable install find the
> grids from any directory. Not closed: the crossing-point study on a new
> molecule has no documented store-to-grid export. On the development grids
> the CLI floor is index-level (0.0038 / 0.2131 against the published
> type-level 0.0039 / 0.2024). See `reports/changes/referee_reproducibility.md`.

For DESIGN (CLI section):

> `fit --full-grid` sets `mode = grid-random`,
> `max_points = max_attempts = (360/step)^d` and `n_min = max_points + 1`,
> and changes nothing else. After the loop, `fit` evaluates E_GAFF2 at every
> usable point with the run's own `RestrainedMinimizer` rebuilt with
> `zero_driven=False`. Relaxed mode starts from `geom_mm`;
> `single_point_at_reference` evaluates at `geom_ref`. The energies are
> stored in the store's meta under `gaff2_baseline`. The reported GAFF2 RMSE
> is mean-centred and taken over the fit's own scored point set, after
> `fitting.preprocess`.

## Suite

Full suite, project environment, `python -m pytest -q -p no:randomly`:
**1277 passed, 4 skipped, 0 failed** in 139 s. The baseline was 1228 passed,
3 skipped, 0 failed.

- The three baseline skips are unchanged.
- The fourth skip is `tests/test_docs_build.py::test_mkdocs_strict_build`,
  which skips cleanly because mkdocs is not in the project environment. In
  `.venv-docs` all 3 tests in that file pass.
- The d=1 v1 regression is exact: `tests/test_v1_regression.py` and
  `test_mm_mode_default_is_unchanged.py::test_the_d1_v1_regression_is_still_exact`
  give 16 passed, none skipped.
- After the run, `git status` shows no stray `pani2_*` directory.
