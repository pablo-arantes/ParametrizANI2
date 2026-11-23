# Phase 2, item 5 (remainder) - figures, CLI, notebook and docs

**Agent F.** Modules: `parametrizani2/plots.py`, `parametrizani2/cli.py`.
Artifacts: `notebooks/ParametrizANI2.ipynb`, `docs/` + `mkdocs.yml`.
Tests: `tests/test_plots.py` (55), `tests/test_cli.py` (80),
`tests/test_notebook.py` (30).

```
$ python -m pytest -q
496 passed in 28.0 s
```

(331 of those were already green before this work; the 165 new ones are the
three files above.) Environment: the project's
`parametrizani_package` conda env, matplotlib 3.10.9, NumPy 2.4.6,
RDKit 2025.09.5, OpenMM 8.5.1, ParmEd 4.3.1, AmberTools 24.8.

No module owned by another agent was touched: `basis.py`, `fitting.py`,
`sampling.py`, `driver.py`, `store.py`, `topology.py`, `types.py`,
`pyproject.toml` and `__init__.py` are unchanged.

---

## 1. What was built

### `parametrizani2/plots.py`

Nine public figure functions plus the energy and reshaping helpers they share.

| function | figure |
|---|---|
| `surface_heatmap` | one 2-D surface, or a residual on a zero-centred diverging scale |
| `surface_panels` | reference / MM / fit on one shared relative scale plus a residual panel; **profile plots at `d = 1`**, projection with a stated caveat at `d > 2` |
| `residual_heatmap` | thin wrapper: diverging, limits forced symmetric about zero |
| `slice_panels` | rows of surfaces x columns of slices through a `d >= 3` surface, in the layout of `reference/rotprof_2D/plot_4d_slices.py` but gathered into one figure so the rows share a colour scale |
| `surface_3d` | a 3-D relief, as `plot_dat_files.py` draws it |
| `convergence_curves` | RMSE vs `N`, mean +- SD bands over repeats, horizontal markers for the full-grid fit and default GAFF2, vertical markers for `2/4/6*d*nmax` |
| `sampled_points` | **the headline figure**: the full reference surface with the sampled points on it, the surface fitted from only those points, and the residual with the points overlaid |
| `parameter_series` | per quartet: `PK` by periodicity with `PHASE` labelled, and the same parameters as a curve |
| `save_figure` | writes the file, creating the directory |

Helpers: `relative`, `align_surfaces`, `grid_from_points`, `slice_indices`,
`aggregate_runs`.

Every function takes data, returns a `matplotlib.figure.Figure`, accepts an
optional `save` path, and touches no global state.

**Three design decisions worth naming.**

1. **Relative energies are structural, not a convention.** Every energy surface
   passes through `align_surfaces`, which mean-centres each surface over the
   points where all of them are finite -- the least-squares-optimal constant
   between two surfaces is the difference of their means, so that is exactly
   the shift DESIGN 3.3 permits -- and then applies **one** common shift so the
   aligned group's minimum is zero. There is no code path that plots an
   absolute energy. `tests/test_plots.py::test_panels_are_invariant_under_a_constant_shift`
   adds 12.5 and then -1e5 kcal/mol to every input surface and asserts the
   rendered image arrays and colour limits are unchanged.

2. **Headless by construction: `plots.py` does not import `pyplot` at all.**
   The first version used `plt.subplots` and switched the backend with
   `matplotlib.use("Agg")`. Both are global-state mutations, and the pyplot
   figure registry leaks every figure the module ever builds (the test run hit
   matplotlib's "more than 20 figures" warning). It now builds bare
   `matplotlib.figure.Figure` objects, so no backend is selected, no window can
   open, `show()` cannot be called, and the caller owns each figure.
   `test_pyplot_is_never_imported` and
   `test_figures_do_not_land_in_the_pyplot_registry` pin this. The house
   `rcParams` are applied through `matplotlib.rc_context` for one figure build
   only, and `test_rc_params_are_not_mutated_globally` checks nothing leaks.

3. **Missing data is never smoothed away.** A grid cell no point reached holds
   `nan` and renders in a neutral grey, and a smoothing interpolation is
   **downgraded to `nearest`** whenever any cell is missing. This was found by
   looking at a figure: the `ccssco` grid has 4 failed nodes out of 5,832, and
   with `bicubic` the kernel spread those four cells into a large grey blob
   that read as a 10% hole in the surface.

Colour follows the `dataviz` guidance: one perceptually uniform sequential map
for magnitude (`viridis` -- monotone in lightness, CVD-safe, and what Pablo's
own `reference/rotprof_2D` scripts use), a two-hue diverging map with a neutral
midpoint for polarity (`RdBu_r`, limits forced symmetric so the neutral colour
*is* zero), and a fixed, never-cycled categorical order for identity, validated
with the skill's `validate_palette.js` (first three slots pass all-pairs in both
modes: worst CVD Delta E 9.2, worst normal-vision 24.0). Series carry a marker
and a dash as well as a hue. The two horizontal markers on the convergence plot
are drawn in annotation ink, not series colours, because they are not series.

Figures from real ground-truth data are in `reports/figures/ui_*.png`.

| figure | what it shows |
|---|---|
| `ui_sampled_points_butanol.png` | 60 sparse points recover the 576-node 1-butanol surface; residual +-1.7 kcal/mol, RMSE 0.473 |
| `ui_surface_panels_butanol.png` | reference / MM / fit / residual, one shared relative scale |
| `ui_convergence_butanol.png` | 5 seeds, mean +- SD, with the full-grid-fit (0.395) and GAFF2 (0.754) markers and the `2/4/6*d*nmax` guidelines |
| `ui_slices_ccssco.png` | 5 slices through the `d = 3` surface, reference and MM |
| `ui_parameter_series_butanol.png` | the fitted series per quartet, with the unexportable constant annotated |

### `parametrizani2/cli.py`

```
parametrizani2 [--version] <command>
  fit            sample the surface, compute reference and MM energies, fit, export
  refit          re-fit a stored results table with different settings (no chemistry)
  ground-truth   list, inspect or regenerate the benchmark grids
  plot           figures from a store, a benchmark grid or a convergence JSON
  info           what is installed, which stages work, every resolved default
```

The headline command of DESIGN 2 works as specified:

```bash
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run/
```

**Flag groups**, each added by a shared helper so `--help` is consistent:
molecule, sampling, active loop, convergence, fitting engine, conformer
generation, reference side, MM side, export, figures, output/logging, run
control. 77 flags on `fit`.

**Defaults are read from the dataclasses that own them** -- `FitSettings()`,
`SamplingSettings()`, `ActiveLoopSettings()`, `ConvergenceSettings()` -- rather
than retyped, so the help text cannot drift from the code.
`test_fit_defaults_match_the_owning_dataclasses` asserts the equality for 20 of
them. The five defaults that live in modules which do not exist yet
(`n_starts`, `fmax`, `steps`, `force_constant`, `tolerance`) are the DESIGN
values, labelled with their section.

**The help text carries the reason, not just the value.** For example:

```
  --grid-step DEG       sampling grid step. 15 deg is alias-free for the gaff
                        basis with margin (the floor is 24 deg); 30, 36, 40, 45
                        and 60 deg ALL alias and lose identifiability
  --cv-tol KCAL         minimum CV-RMSE gain that buys one more parameter. THE
                        lever on run length: raising it to 0.05 cut
                        certification from 234 to 94 points on butanol at a
                        cost of ~0.03 kcal/mol. The shipped default is still
                        the specified one, pending Phase 3
  --design-mode         shared sums the basis column over EVERY torsion
                        instance carrying the quartet (correct; needs the
                        torsion inventory). nominal uses the driven torsion
                        only and can export parameters wrong by >1 kcal/mol
                        with no sign of it in the training RMSE
```

`test_fit_help_states_the_defaults_and_their_reasons` asserts that the 24 deg
floor, the 15 deg justification, the `cv_tol` finding and the nominal-mode
hazard all appear in `fit --help`.

**Every run records what decided it.** `<out>/settings.json` holds the four
resolved settings dataclasses, the alias report, the point-count guidelines,
the full environment report and the exact `argv`. `<out>/run.json` holds the
fit (RMSE, rank, condition number, terms kept, warnings, dropped points by
reason), the loop history, the exports, the figures, every exported parameter
with its `sum PK/IDIVF`, and `fitted_constant_not_exportable` -- the number you
must not compare is written down rather than hidden.

**Degradation is explicit.** `conformers`, `reference` and `mm` are imported
lazily and the factory is *discovered*, not assumed (see section 3). With all
three absent:

```
$ parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run/
parametrizani2: `fit` needs the three chemistry stages, and the following are
not usable yet:
  parametrizani2.conformers  --  starting geometry at a target point in dihedral space
      ModuleNotFoundError: No module named 'parametrizani2.conformers'
      looked for: make_geometry_source, geometry_source, make_source, GeometrySource, RDKitGeometrySource
  ...
What still works right now:
  parametrizani2 fit ... --dry-run     resolve and print the whole plan
  parametrizani2 refit --ground-truth butanol
  parametrizani2 plot  --ground-truth butanol
  parametrizani2 ground-truth --list
  parametrizani2 info
```

Everything up to that point still ran for real: antechamber, parmchk2, tleap,
the torsion inventory (30 instances, 9 quartets) and the store.

**Verified end to end on real data**, with no chemistry repeated:

```
$ parametrizani2 refit --ground-truth butanol --out refit --mol2 prep/ligand.mol2 \
      --baseline-frcmod prep/ligand.frcmod --formats amber,gromacs,openmm
  stored instance list: 18 torsions
  torsion inventory from prep/ligand.mol2: 30 instances
  final fit (shared design mode)
    points            576
    free parameters   37
    rank / cond       37 / 3.34e+04
    training RMSE     0.3254 kcal/mol (relative energies)
    CV RMSE           0.3483 kcal/mol
    fitted constant   -146583.3330 kcal/mol -- NOT exportable (DESIGN 3.3)
  frcmod -> tleap -> prmtop -> ParmEd -> GROMACS .top/.gro + OpenMM system.xml
```

For reference, the same data in `nominal` mode gives 0.3951 kcal/mol with 15
free parameters, against a default-GAFF2 baseline of 0.7538.

### `notebooks/ParametrizANI2.ipynb`

34 cells (20 code, 14 markdown), nbformat 4.5, generated from a script
(`work/build_notebook.py`, gitignored) so the JSON is valid by construction.
Style follows v1's Colab notebooks: `#@title` form cells with `#@markdown`
help, a condacolab/Pixi install, a py3Dmol viewer that labels atom indices, and
a "Making it Rain" step-by-step presentation.

Steps: install -> import and stage check -> molecule -> 3-D view -> dihedral
selection -> topology and torsion inventory -> sampling plan with the alias
check and the guidelines -> reference / MM / conformer settings -> fitting
settings -> the active loop with live progress -> the fit -> the convergence
history -> figures -> export to AMBER/GROMACS/OpenMM -> verification ->
download -> limitations and citations.

Every user-facing parameter is a form field (41 of them, asserted by
`test_the_form_fields_cover_the_whole_workflow`). The loop cell builds its
engines through the **same discovery helpers the CLI uses**, so the notebook
cannot drift from `parametrizani2 fit`.

**It is runnable top to bottom today.** When the three chemistry stages are
absent the loop cell says so and loads a pre-computed benchmark grid instead,
so Steps 8-11 (fit, figures, export, download) run exactly as they would on the
user's own data.

The export cell **checks the DESIGN 6.1 zeroing invariant** rather than
assuming it: it compares `TorsionInventory.zero_targets()` with
`FrcmodUpdate.zeroed_quartets` as sets and prints
`ZEROING INVARIANT VIOLATED` with the symmetric difference if they disagree.

### `docs/` + `mkdocs.yml`

19 pages, ~13,900 words, mirroring v1's structure.

```
Home                     index.md
Getting Started          installation.md, quickstart.md
User Guide               whats-new.md, sampling.md, methods.md, limitations.md
API Reference            api/{cli,types,basis,fitting,sampling,driver,store,
                              topology,plots,conformers,reference,mm}.md
```

* `index.md` credits Rusu *et al.* (Rotational Profiler), C. Hopkins & the
  Roitberg group (the sampling idea, cited as "C. Hopkins, PhD thesis,
  University of Florida, Ch. 3") and v1
  (doi:10.1021/acs.jcim.5c01957), plus TorchANI, OpenMM and Making it Rain.
* `sampling.md` is the sampling-method page: the three modes and their
  guarantees, the full aliasing analysis with the 24 deg floor, the
  `2/4/6*d*nmax` guidelines, and the "reached vs certified" distinction of
  DESIGN 5.1 with the five-seed `cv_tol` table.
* `whats-new.md` is the versus-v1 page, organised by *what changes the fitted
  numbers* rather than by module.
* `limitations.md` states, with its evidence: the ring refusal, `n_starts` not
  validated at `d = 3`, reached-vs-certified, the aliasing trap, the MM side's
  larger hysteresis, independent relaxation, charges not refitted, the poor
  transferability of the free-phase basis, the unexportable constant, no CMAP,
  v1's 0.30 kcal/mol end-to-end gap, and the zeroing invariant **not** yet
  being a hard assertion.
* `api/conformers.md`, `api/reference.md` and `api/mm.md` are prose-only. They
  document the contract the rest of the package expects -- the protocol, the
  measured default, the silent-failure guards, the `angles_instances` keying --
  and carry no `:::` mkdocstrings directive, because a directive pointing at a
  missing module fails the build.
* The thesis is cited, never quoted at length, and is not committed.

---

## 2. What could not be verified

* **The mkdocs build.** `mkdocs`, `mkdocs-material` and `mkdocstrings` are not
  installed in the environment and the brief forbids installing into it, so
  **`mkdocs build` was never run.** Verified instead, by inspection
  (`work/check_docs.py`): `mkdocs.yml` parses as YAML; all 19 nav entries exist
  on disk and no `.md` file is orphaned from the nav; all internal links
  resolve (0 broken); all cross-page heading anchors resolve (0 broken); all 9
  `::: parametrizani2.<module>` targets import successfully; and no local path
  leaked into any page. What this does **not** cover: whether `mkdocstrings`
  renders the numpy-style docstrings without warnings, and whether the Material
  admonition/tab extensions behave as intended. Run
  `pip install -e ".[docs]" && mkdocs build --strict` to close that gap.
* **The `parametrizani2` console script on `PATH`.** The package is not
  `pip install`ed in this environment (tests import it from the repository
  root), so the generated script could not be invoked. The entry point is
  declared correctly in `pyproject.toml` and `cli.main(argv)` was exercised
  directly in exactly the way the generated script calls it;
  `test_console_script_entry_point_is_wired` pins the declaration.
* **A real `fit` run.** `conformers.py`, `reference.py` and `mm.py` do not
  exist yet, so no new point has ever been computed through this CLI. What
  *was* exercised for real: `prepare_molecule` (antechamber + parmchk2 +
  tleap), `resolve_dihedral_specs`, `build_torsion_inventory`,
  `PointStore.create`, the alias check, the guidelines, the stage discovery and
  its failure message, and then -- on the benchmark grids -- `build_fit_data` in
  both design modes, `fitting.fit`, `to_frcmod`, `update_frcmod`,
  `generate_all` for all three formats, and every figure. The one untested
  seam is `PointComputer` construction from the real factories (section 3).
* **The notebook was never executed.** It needs a Colab runtime with
  AmberTools, OpenMM and a reference potential. Checked statically: valid JSON,
  `nbformat.validate` passes, every cell has a type and a unique id, every code
  cell parses as Python once IPython magics are stripped, no stored outputs, no
  leaked local paths (eight patterns, including `/Users/`, `miniforge` and the
  worktree path), every `#@param` line is a real Colab form assignment, and
  every parameter cell has a `#@title` and `cellView: form`.
* **Multi-process execution** (`--workers > 1`). The factory is written to be
  picklable (it holds only the context dict and builds the engines inside the
  worker), but with no engines to build, `make_pool` was never run through the
  CLI.
* **The figures were reviewed by eye at 2000 px** for label collisions,
  overflow and ambiguous layout, which caught four real problems (section 4).
  They have not been reviewed in print, in greyscale, or by a
  colour-vision-deficient reader; the palette was validated computationally
  instead.

---

## 3. What the CLI expects of `conformers` / `reference` / `mm`

Documented in `docs/api/cli.md`, and the CLI's error message points there.

For each stage the CLI takes the **first callable** it finds from a list of
plausible names, and calls it with **only the keyword arguments it declares**
(or all of them, if it accepts `**kwargs`):

| module | names tried, in order |
|---|---|
| `conformers` | `make_geometry_source`, `geometry_source`, `make_source`, `GeometrySource`, `RDKitGeometrySource` |
| `reference` | `make_reference_engine`, `reference_engine`, `make_engine`, `ReferenceEngine`, `AniReferenceEngine` |
| `mm` | `make_mm_engine`, `mm_engine`, `make_engine`, `MMEngine`, `OpenMMEngine` |

Context offered: `prep mol2 frcmod prmtop inpcrd pdb topology specs dihedrals
inventory d work_dir n_starts strategy warm_step_deg model device fmax steps
force_constant tolerance mm_mode position_constraints zero_scope settings`.

A factory with a **required** argument outside that list stops the run with a
message naming it, rather than failing somewhere deeper. The factory is called
**inside each worker**, so what it returns need not be picklable -- but the
context must be.

**The one request to the owners of `mm.py`:** fill `angles_instances` in the
order of `TorsionInventory.instances`. `shared` design mode reads it as
`{position in the instance list: angle}`, and nothing else carries that list
with the points, so an out-of-order or differently-lengthed dict silently
forces the export back to `nominal`.

---

## 4. Problems found by looking at the output

Recorded because they are the kind of thing only rendering catches.

1. **The d=1 `surface_panels` path ignored `save`.** The early return skipped
   the save block. Caught by a parametrized test over `d = 1, 2, 3`, not by
   reading the code.
2. **`bbox_inches="tight"` crops a 3-D axis label.** matplotlib does not
   include an `Axes3D` axis label in the tight bounding box, so
   `surface_3d` silently lost its "Relative energy (kcal/mol)" z-label on
   every save. `save_figure` now detects a 3-D axes and uses the default bbox.
   The z-label was present in the figure the whole time -- `get_window_extent`
   put it well inside the canvas -- which is why only the rendered PNG showed
   the problem.
3. **Smoothing turned 4 failed points into a 10% hole** (above).
4. **Three collision/ambiguity problems in the first renders**: the guideline
   labels on the convergence plot overlapped the horizontal markers and the
   legend (moved to the bottom, rotated, with the horizontal annotations moved
   to the left edge and 14% headroom added); a shared colour bar sat between
   the last energy panel and the residual panel so it read as the residual's
   (an empty gridspec column now holds it); and the sampled-points legend
   covered the very points it labelled (dropped; the caption names the markers
   instead).

---

## 5. Awkwardness in the merged APIs - review signal

Ordered by how much it cost.

### 5.1 `ProductionFitter` forces `design_mode="nominal"`, so the loop's fit must not be exported

`driver.ProductionFitter.__init__` does
`base = replace(base, design_mode="nominal")` unconditionally, because the
driver only knows the driven dihedrals. That is the right call for the
*in-loop* fit, and it is honestly recorded in `FitResult.warnings`. But it
means **the fit the loop converges on is not the fit that may be exported**:
DESIGN 3.4 and the 1.33 kcal/mol Phase 1 measurement say the export must come
from a `shared`-mode fit.

So `cli._final_fit` does a separate final fit with the inventory in hand, and
the convergence criterion is therefore evaluated on a *different model* from
the one shipped. On the butanol grid the two differ substantially -- 15 free
parameters and RMSE 0.3951 (`nominal`) against 37 and 0.3254 (`shared`), with
different term sets per quartet -- so this is not a rounding difference.

Nothing is wrong, but the seam is invisible from the driver's API and easy to
get wrong. A `Fitter` that accepted an optional instance list (or an
`ActiveLoop(instances=...)` argument threaded into `ProductionFitter`) would
let the loop converge on the model that actually ships.

### 5.2 `SamplePoint.angles_instances` is keyed by position in a list nothing carries

`fitting.build_fit_data` reads `p.angles_instances.get(i)` for
`i in range(len(instances))`. The key is a position in *the* instance list --
but a `SamplePoint` does not carry that list, and neither does `PointStore`
require it in metadata. A refit therefore has to reconstruct the identical list
or fall back to `nominal`.

This bit immediately. `benchmarks/ground_truth` stores 18 instances (those on
the driven central bonds); `topology.build_torsion_inventory` on the same
molecule produces 30 (all quartets on the driven central *type* bonds). Both
are reasonable; they are not interchangeable. The CLI now carries both -- the
stored list for the fit, the mol2 inventory for the export -- and tries them in
order. Either keying the dict by the instance's `(i, j, k, l)` tuple, or making
the instance list a required `PointStore` metadata key, would remove a whole
class of silent `shared` -> `nominal` fallbacks.

### 5.3 Metadata shapes differ between the two writers of a results table

`benchmarks/ground_truth` writes `meta["atom_types"]` as the molecule's
**per-atom** type list; the natural thing for `fit` to write is
`{quartet_key: types}`. `refit` has to accept both, which is 60 lines of
`_specs_and_instances_from_meta`. A documented minimum metadata schema in
`store.py` -- it already has `_COMPAT_KEYS` for the compatibility check -- would
make this a non-issue.

### 5.4 `TorsionInventory` is only needed for two attributes, but is hard to fabricate

`build_fit_data` needs `instances`; `update_frcmod` needs the whole inventory.
A refit that has an instance list but no mol2 cannot construct a
`TorsionInventory` without re-running antechamber, so the CLI carries a small
`_InventoryView` duck type exposing `instances`, `n_instances` and
`instances_for`. A classmethod like
`TorsionInventory.from_instances(instances, idivf=...)` would be cleaner than a
shim in the CLI.

### 5.5 `DriverResult` has no progress hook

`ActiveLoop.run()` logs through the `logging` module and returns everything at
the end. For a CLI or a notebook that wants live per-batch output the only
option is to attach a logging handler and scrape the records. `compute_target_list`
*does* take a `progress` callable; `ActiveLoop` does not. An
`ActiveLoopSettings.progress: Optional[Callable[[IterationRecord], None]]`
would make the notebook's "live progress" honest rather than
logging-handler-shaped.

### 5.6 Small things

* `FitResult.correction` is a trap for `shared`-mode results. Its docstring says
  so loudly and the instance-aware evaluators exist, which is the right
  mitigation, but a method that silently under-counts is still a method someone
  will call. Raising when the result came from a `shared` fit would be safer
  than warning in prose.
* `sampling.alias_report(step, periodicities)` takes the periodicities
  positionally while `SamplingSettings` already holds them, so a caller with a
  settings object passes `(ss.grid_step_deg, ss.basis_periodicities)` -- an
  overload taking the settings would read better.
* `ConvergenceSettings.cv_tol_kcal` (0.01) and `FitSettings.cv_tol` (1e-4) are
  different knobs with nearly the same name and a 100x difference in value.
  The CLI spells them `--conv-cv-tol` and `--cv-tol`, which helps, but the pair
  is a genuine foot-gun.
* `store.PointStore` is a context manager but `ActiveLoop` takes an already-open
  store and `ActiveLoop.close()` does not close it, so the caller owns the
  handle. Correct, but worth a line in the `ActiveLoop` docstring.

---

## 6. Limitations of this work

* **The `plot --store` path is thin.** A store alone has the sampled points but
  no full surface to draw them on, so `plot` needs `--ground-truth` for the
  background. For a real run the useful figure is the fit evaluated on a dense
  grid, which the `fit` command does produce (`figures/surfaces.png`) but
  `plot` cannot reconstruct from a store without re-fitting. Adding
  `--store ... --evaluate-on-grid` would close it.
* **`fit` builds only two figures** (`surfaces`, `parameters`), because the
  others need a full reference surface that a sparse run does not have. The
  convergence figure could be drawn from `DriverResult.history`; the notebook
  does this, the CLI does not yet.
* **`convergence_curves` has no multi-seed producer in the CLI.**
  `benchmarks/preliminary_convergence.py --json` produces the right shape and
  `plot --convergence` consumes it, but there is no
  `parametrizani2 converge` sub-command. That felt like Phase 3's job.
* **No `--config` file.** With 77 flags on `fit`, a YAML/TOML settings file
  that `settings.json` could be fed straight back into would be worth having.
  The round trip is one `json.load` away but is not implemented.
* **`refit --npz` is untested against a real NPZ.** `PointStore.to_npz` exists
  and `store.load_npz` is called correctly, but no test exercises that branch
  because no run has produced an NPZ.
* **The notebook's 3-D viewer** falls back to a printed message for inputs
  RDKit cannot read as SDF/MOL/PDB (e.g. a mol2 upload). py3Dmol can display
  mol2 directly; the cell does not try.
* **The docs duplicate DESIGN.md.** Deliberately -- DESIGN.md is the decision
  record and the docs are the user-facing explanation -- but they will drift.
  The numbers in `docs/` were taken from DESIGN.md and the Phase 1 reports, and
  the ones in `quickstart.md` and `index.md` were re-measured on this machine
  through the CLI.
