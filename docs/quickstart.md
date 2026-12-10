# Quick Start

Everything on this page reports **relative** energies. The fitted global
constant is not exportable, so an absolute energy from this package has no
transferable meaning -- see [Methods](methods.md#the-energy-reference).

## 1. Check the installation

```bash
parametrizani2 info
```

## 2. The headline command

Fit the two torsions of 1-butanol **simultaneously**:

```bash
parametrizani2 fit \
    --smiles "CCCCO" \
    --dihedrals "0,1,2,3;1,2,3,4" \
    --out run_butanol
```

Atom indices are **0-based**. `d` is the number of torsions you list, so this
is a `d = 2` run. `--dihedrals` also accepts `8-9-10-15 9-10-15-16`.

!!! warning "What this command actually does, measured"
    **It takes 13 to 19 minutes on a laptop CPU and it stops on the point
    cap, not on convergence.** Verbatim from the end of the run (every
    default: `d = 2`, one worker):

    ```
    stop reason : hard cap on points reached (max_points=300)
    converged   : False
    wall time   : 1135.6 s      points usable (ok) : 300
    ```

    A second run of the same command, on an Apple M3 Pro, stopped the same way
    after 762 s. The default is **one** worker process; `--workers N` runs the
    points of a batch in parallel.

    Exit status is 0 and the fit it prints is usable -- `converged: False`
    means the **stopping rule** never certified the fit, not that anything
    failed. The rule needs the held-out error and the parameter drift to
    settle together, and on this molecule at the default `sobol` sampler they
    do not within 300 points.

    Two levers, and **`--max-points` is the one that stopped you**:

    * `--max-points N` raises (or lowers) the cap. It is the only thing
      standing between this run and more sampling.
    * `--conv-tol`, `--conv-window`, `--conv-cv-tol` and `--no-require-cv`
      loosen what "converged" means. Read
      [the convergence test](sampling.md#the-convergence-test) before touching them: the shipped
      values are the ones the convergence study measured.

    The `N = 234` median in [sampling](sampling.md#the-convergence-test) was measured
    under `--mode grid-random`; the shipped default is `sobol`, and that
    median does not transfer to it. *(Five seeds, one molecule, single-start
    grid; no committed record.)*

### Look before you leap

```bash
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --dry-run
```

```
parametrizani2 0.1.0  --  fit, d = 2
  molecule   smiles = CCCCO
  torsions   0,1,2,3; 1,2,3,4
  output     /your/working/directory/pani2_fit
  grid       15 deg, 576 full-grid nodes (alias-free)
  guidelines 2*d*nmax = 20, 4*d*nmax = 40, 6*d*nmax = 60   (thesis rules of thumb, not measured here)
  measured   beat default GAFF2 at a median of 15 points at d=2 (shipped design, first passage; reports/SUMMARY.md section 2)
  settings   /your/working/directory/pani2_fit/settings.json

dry run: nothing was computed.
  stage conformers  ok   make_geometry_source
  stage reference   ok   make_reference_engine
  stage mm          ok   make_mm_engine
```

With no `--out`, output goes to `./pani2_fit`; a dry run writes only
`settings.json` there, never a store.

`--dry-run` resolves every setting, checks the sampling grid for
[aliasing](sampling.md#the-grid-step-decides-which-periodicities-exist), prints
the point-count guidelines and writes `settings.json` -- without computing any
chemistry. It also reports whether the three chemistry stages
(`conformers`, `reference`, `mm`) resolved, so a configuration error costs a
second rather than an hour.

!!! tip "Not installed? `python -m parametrizani2` is the same entry point"
    `pip install -e .` puts a `parametrizani2` executable on `PATH`. In a bare
    checkout that was never installed, every command on this page also works
    as `python -m parametrizani2 ...` from the repository root.

    The `--ground-truth` commands of sections 5 and 6 need the repository's
    `benchmarks/` directory, which is **not** part of the installed package.
    An **editable** install (`pip install -e .`, what
    [Installation](installation.md) does) finds it from any working
    directory. A **non-editable** install (a wheel, `pip install .`) cannot
    know where your checkout is: add `--root /path/to/ParametrizANI2/benchmarks/ground_truth`
    to `ground-truth`, `refit` or `plot` and it works from anywhere. Inside a
    checkout, or with `PYTHONPATH=/path/to/ParametrizANI2`, it also works
    without `--root` (but `PYTHONPATH` then runs that checkout's copy of the
    package, not the installed one). If the grids cannot be found, the error
    lists every directory it looked in.

## 3. What a run produces

```
run_butanol/
  settings.json        every resolved setting, the environment, the argv
  prep/                antechamber / parmchk2 / tleap output (mol2, frcmod, prmtop)
  store/               the append-only results table: resume from it, refit from it
  fitted.frcmod        the fitted torsion terms alone
  updated.frcmod       the full frcmod: fitted terms inserted, siblings zeroed
  topology/            rebuilt topologies; `amber/` only by default --
                       GROMACS and OpenMM need `--formats amber,gromacs,openmm`
  figures/             surfaces.png, parameters.png
  run.json             the fit, the loop history, the exports, the figures
```

`run.json` records `rmse_train_kcal_relative`, `rmse_cv_kcal_relative`, the
rank and condition number, the terms kept per quartet, the penalty the fit
used (`ridge_used`, `ridge_auto`) and its `cancellation_ratio`, every warning,
and `fitted_constant_not_exportable` so the number you must not compare is
written down rather than hidden.

It also records **default GAFF2 on the same points** under
`fit.gaff2_baseline`, and the run prints it under the training RMSE:

```
    training RMSE     0.2690 kcal/mol (relative energies)
    CV RMSE           0.3252 kcal/mol
    default GAFF2     0.7612 kcal/mol on the same 300 points (fit 0.2690, improvement +0.4922)
```

After the sampling loop, `fit` evaluates GAFF2 at every usable point with
the run's own `E_MM` minimizer, rebuilt with every GAFF2 torsion left intact
(same prmtop, restraint, tolerance and `mm_mode`; relaxed runs start from the
stored `geom_mm`). It is an MM-only pass that costs seconds, and it is kept in
the store, so `refit --store` reports it too. "Same points" means the points
the fit is **scored** on, after `--energy-cap` and the periodic
de-duplication. The two numbers are mean-centred RMSEs over the same set
(`metric` in the record), so they are directly comparable. If some points
have no GAFF2 energy, the record says how many and which.

## 4. Resume, and refit for free

A run resumes from its store, and **no reference calculation is ever
repeated**:

```bash
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" \
    --out run_butanol --resume
```

A refit with different fitting settings costs nothing but linear algebra --
this is what `store.py` exists for:

```bash
# transferable 5-parameter form instead of the 10-parameter free phase
parametrizani2 refit --store run_butanol/store --out refit_symmetric \
    --phase-mode symmetric

# the looser model-selection tolerance of DESIGN 5.1
parametrizani2 refit --store run_butanol/store --out refit_cheap --cv-tol 0.05

# no model selection at all: keep the whole basis
parametrizani2 refit --store run_butanol/store --out refit_full \
    --term-search none
```

## 5. Try it without computing anything

The benchmark grids are full reference surfaces that ship with the repository,
so you can exercise the fit, the figures and the export today:

```bash
parametrizani2 ground-truth --list
```

```
ground-truth grids:
  butane     d=1  step=10 deg  36 nodes  GAFF2 RMSE 0.0697 kcal/mol
  butanol    d=2  step=15 deg  576 nodes  GAFF2 RMSE 0.7126 kcal/mol
  ccssco     d=3  step=20 deg  5832 nodes  GAFF2 RMSE 2.2917 kcal/mol
  (3 of 3 carry the type-level E_MM that refit/plot --ground-truth fit by default, the published floors' design; `ground-truth --info NAME` shows which surface is used)
```

!!! note "These three numbers changed on 2026-11-24, and again on 2026-12-10"
    The grids were rebuilt multi-start to fix a single-template defect, so the
    GAFF2 baselines moved: they were 0.0705 / 0.7538 / 3.1982 on the old
    single-template grids, 0.0693 / 0.7615 / 2.6769 on the rebuilt grids
    until 2026-12-10, and are 0.0697 / 0.7126 / 2.2917 since `E_GAFF2` became
    the lowest restrained GAFF2 minimum over `E_MM`'s own starts. Every RMSE
    published against a superseded grid is superseded with it. *(Corrected
    2026-12-10: this note used to call 0.005 / 0.472 / 2.144 the baselines
    "against the ones before those". Those are the single-template grids'
    reference error, not GAFF2 baselines, and there was no earlier grid.)* If your
    output disagrees with the block above, run `ground-truth --info <name>`
    and trust the command, not this page.

    On 2026-12-10 each grid's `e_gaff2` became the lowest restrained GAFF2
    minimum over the same starts as its `e_mm`, in the same regeneration that
    made `e_ref` the lowest restrained ANI-2x minimum at each node: they were
    0.0693 / 0.7615 / 2.6769 before it.

```bash
parametrizani2 refit --ground-truth butanol --out refit_gt
parametrizani2 plot  --ground-truth butanol --out figs
```

On 1-butanol that refit gives, in `shared` design mode, on the **type-level**
`E_MM` with all 27 torsions on the driven central type bonds -- the design
every published floor uses, built by the same functions
(`benchmarks/ground_truth/consistent.py`):

```
  E_MM surface      type-level (the published floors' design: gtfit.consistent_full_grid_fit)
  instance list     27 torsions, every proper torsion on a driven central type bond

  final fit (shared design mode)
    points            576
    free parameters   43
    rank / cond       43 / 3.88e+04
    training RMSE     0.2265 kcal/mol (relative energies)
    CV RMSE           0.2461 kcal/mol
    default GAFF2     0.7126 kcal/mol on the same 576 points (fit 0.2265, improvement +0.4862)
    fitted constant   -146582.3393 kcal/mol -- NOT exportable (DESIGN 3.3)
```

!!! note "This block changed on 2026-12-09 and was re-derived on 2026-12-10"
    Until 2026-12-09 `refit --ground-truth` fitted the grid's stored
    *index*-level `e_mm` with its stored 18-instance list, which is not the
    design the published floors use (29 parameters, training 0.2325, CV
    0.2442, constant -146583.5086 on that surface). `--zeroing index` still
    runs the old index-level fit, for comparison only -- it is not a floor.

    The block above was re-derived on 2026-12-10, after the grids' reference
    side was regenerated (every `e_ref` the lowest restrained ANI-2x minimum
    at its node) and the CV folds were keyed on the points rather than on
    their row order. The greedy term search draws its folds from
    `random_state`, so the training RMSE is not one number: over
    `random_state` 0-4 it is 0.2255-0.2326 kcal/mol (29-47 free parameters;
    one of the five seeds keeps a 29-parameter model the ridge does not
    touch), and the block shows seed 0, the default.

`--zeroing auto` (the default) uses the type-level design wherever the grid
ships its `*_emm_typelevel.npz` sidecar, its geometries and its topology --
all three development grids and the four under `unseen/` -- and otherwise
the grid's own single surface, printing why. `plot --ground-truth` fits the
same design, and `ground-truth --info NAME` says which one a grid gets.

The GAFF2 line is the grid's own `e_gaff2` column, scored on the points the
fit was scored on. For `nominal` mode -- the driven torsions only -- see
[why `shared` is the default](methods.md#the-design-matrix).

**This command also prints two warnings, and both are expected here.**
A reader who cannot tell them from a broken run has no way to use the output,
so they are listed:

1. *"ill-conditioned design matrix: condition number 3.878e+04 … exceeds
   `cond_warn=1.0e+03`"* — inherent to `shared` mode, whose instance-sum
   columns are near-collinear on a central bond. Expected, and the reason for
   warning 2.
2. *"`ridge=1e-05` was selected automatically …"* — `FitSettings.ridge_auto`
   finding the unregularised fit's cancellation ratio at 569 (not integrable)
   and taking the smallest penalty that brings it to 8.51. This is the
   production path; add `--no-ridge-auto` to see the unregularised fit
   instead, and `--term-search none` as well to see the **floor**, which is
   the basis minimum.

With `--zeroing index` two more appear, and both are expected **for that
comparison run**:

3. *"shared-mode instance keying is only PARTIALLY verified: no point carried
   a usable `geom_mm` …"* — the alarming one: the index-level grid is loaded
   without geometries, so its instance columns cannot be checked against the
   structures, and the fitter says so rather than implying a check it did not
   make. The warning quotes what an undetected permutation would cost
   (full-grid RMSE 0.376 → 24.20 on 1-butanol), which is why it is loud.
   Pass geometries (`PointStore(..., load_geometries=True)`, or
   `load_ground_truth(..., with_geometries=True)`) to get the full geometric
   check; the type-level design and the benchmark harness always do.
4. *"could not reduce the instance list to the driven central type bonds
   (the inventory carries no topology …); using the stored list instead"* —
   the index-level grid carries its instance list but not the molecule's
   topology, so the refit cannot re-derive the list and uses the stored one.

## 6. Figures

```bash
parametrizani2 plot --ground-truth butanol --out figs
parametrizani2 plot --ground-truth ccssco  --out figs3 --slice-dim 2 --n-slices 5
parametrizani2 plot --convergence study.json --which convergence --out figs
```

| figure | what it shows |
|---|---|
| `surfaces` | reference / MM / fit on one shared relative scale, plus the residual on a diverging scale centred at zero. At `d = 1` these become profile plots. |
| `sampled` | the full reference surface with the sampled points on it, the surface fitted from **only those points**, and the residual -- the figure that shows the method working |
| `slices` | rows of surfaces x columns of slices through a `d >= 3` surface |
| `surface3d` | a 3-D relief of the reference surface |
| `params` | per quartet: `PK` by periodicity with `PHASE` labelled, and the same parameters as a curve. The token is `params`; the file it writes is `parameters.png` |
| `convergence` | RMSE against the full grid versus `N`, mean +- SD over repeats, with the full-grid-fit and default-GAFF2 markers and the `2/4/6*d*nmax` guidelines. Needs a study JSON, which **no `parametrizani2` subcommand writes**: produce it with `python benchmarks/preliminary_convergence.py --json study.json` (about a minute, linear algebra only), then `plot --convergence study.json --which convergence` |

!!! note "That study cannot reproduce the 12 / 13 / 16.5 headline"
    `preliminary_convergence.py` attempts its first fit at
    `2*d*nmax + 1` points, so the "N to beat GAFF2" it prints is censored
    from below: on 1-butanol it reports 22, because 22 is the first `N` it
    looks at. The headline medians come from
    `benchmarks/validation/crossing_current.py`. It starts at `n_min = 4`;
    read the conditions in `reports/SUMMARY.md` section 2 (`nominal` or
    shipped `shared` design, Sobol, current grids) before comparing a number
    with them. *(Until 2026-12-10 the headline was 12 / 14.5 / 21, from
    `benchmarks/validation/linearity.py` on the superseded grids.)*

## 7. The Python API

```python
import numpy as np
from parametrizani2 import fitting, plots, sampling, store, topology
from parametrizani2.driver import ActiveLoop, ActiveLoopSettings, make_fitter
from parametrizani2.types import DihedralSpec, FitSettings

# --- molecule, torsions, inventory
prep = topology.prepare_molecule("CCCCO", "work/prep")
specs = topology.resolve_dihedral_specs(prep.topology, [
    DihedralSpec(indices=(0, 1, 2, 3)),
    DihedralSpec(indices=(1, 2, 3, 4)),
])
inventory = topology.build_torsion_inventory(prep.topology, specs)
keys = [s.quartet_key for s in specs]

# --- the active loop (needs conformers/reference/mm)
settings = FitSettings()                     # every default of DESIGN 3
loop = ActiveLoop(
    d=2,
    fitter=make_fitter(2, quartet_keys=keys, settings=settings),
    computer_factory=my_factory,             # see api/cli.md for the contract
    sampler=sampling.Sampler(2, sampling.SamplingSettings()),
    store=store.PointStore.open_or_create("work/store", meta=meta, natoms=15),
    settings=ActiveLoopSettings(n_workers=4),
)
result = loop.run()
print(result.report())

# --- the final fit, in `shared` mode, which is what gets exported
points = [p for p in loop.points if p.ok]
data = fitting.build_fit_data(points, specs, inventory.instances, settings)
fit = fitting.fit(data, settings, specs=specs)

# --- export
topology.update_frcmod(prep.frcmod, fit.parameter_sets, "updated.frcmod",
                       inventory=inventory, mol2_file=prep.mol2,
                       dihedrals=specs)
topology.generate_all(prep.mol2, "updated.frcmod", "topology/",
                      formats=("amber", "gromacs", "openmm"))

# --- figures (headless, no pyplot, each returns a Figure)
fig = plots.parameter_series(fit.parameter_sets)
plots.save_figure(fig, "figures/parameters.png")
```

!!! note "Why the final fit is separate from the loop"
    The driver's in-loop fitter only knows the *driven* torsions, so it fits in
    `nominal` design mode. The export must come from a `shared`-mode fit,
    which needs the `TorsionInstance` list. The CLI does this final refit for
    you and records any fallback in `run.json`; in your own code, call
    `build_fit_data(points, specs, inventory.instances, settings)` as above.

## 8. Google Colab

The [notebook](https://colab.research.google.com/github/pablo-arantes/ParametrizANI2/blob/main/notebooks/ParametrizANI2.ipynb)
walks the same flow with a form field for every parameter, a 3-D viewer that
labels atom indices, live progress from the sampling loop, and a one-click
download of the frcmod, the topologies and the figures.

## 9. Reproduce the headline on your own molecule

The headline comparison is three numbers on one molecule's **full**
reference surface: the shipped fit, the best any fit in the basis can reach
(the **floor**), and **default GAFF2**, all on the same points. For a
molecule of your own it takes two commands and the chemistry stages
(`parametrizani2 info` must show all three `ok`).

**1. Build the grid.** `--full-grid` makes `fit` compute every node of the
grid instead of sampling it:

```bash
parametrizani2 fit --smiles "CCOC" --dihedrals "0,1,2,3" \
    --full-grid --grid-step 10 --out mygrid
```

It is the recipe the two unseen benchmark grids were built with
(`benchmarks/unseen/export_grid.py`), packaged as one flag: `--mode
grid-random`, a point cap and attempt budget equal to the node count, and an
`n_min` above it, so no in-loop fit, and therefore no convergence test, can
stop the loop early. It changes **which** points are computed, never
**how**: conformers, reference, MM side and every other flag are `fit`'s own,
with their defaults. It refuses an explicit `--mode`, `--max-points`,
`--n-min` or `--max-attempts` that contradicts it, and a `--grid-step` that
does not divide 360. The cost is one constrained reference optimization per
start per node, `(360/step)^d` nodes: 36 at `d = 1` and 10 deg, 576 at
`d = 2` and 15 deg, 5,832 at `d = 3` and 20 deg.

The run ends with the shipped fit on every node, and default GAFF2 next to it:

```
    training RMSE     0.2223 kcal/mol (relative energies)
    default GAFF2     0.4754 kcal/mol on the same 36 points (fit 0.2223, improvement +0.2531)
```

**2. Its floor.** Refit the stored grid with no model selection and no
penalty:

```bash
parametrizani2 refit --store mygrid/store --term-search none --no-ridge-auto \
    --out myfloor
```

```
    training RMSE     0.0123 kcal/mol (relative energies)
    default GAFF2     0.4754 kcal/mol on the same 36 points (fit 0.0123, improvement +0.4631)
```

That is the least-squares minimum of the full basis on these points, which
is how the published floors are defined (`FLOOR_SETTINGS_OVERRIDES` in
`benchmarks/validation/gtfit.py`). On the unseen acetanilide grid, which was
itself built by `fit`, this command returns the published floor to 1e-6
(`tests/test_referee_reproducibility.py`).

Both blocks above are methoxyethane (`CCOC`, `d = 1`), a molecule no
benchmark uses, run as written from a wheel install outside the repository:
36 of 36 nodes usable, 82 s for the grid with the default single worker and
42 s with `--workers 4` (Apple M3 Pro; the numbers are identical either way),
and 2 s for the floor. Read them with these four caveats:

* **The floor is an instrument, not a parameter set.** Its refit warns of
  103x cancellation (`max|PK|` 80 kcal/mol for a correction 2.4 kcal/mol
  wide). It measures how far the basis can go; do not export it.
* **A floor needs more nodes than columns.** Check `rank / cond` in the
  refit: the rank must equal the free-parameter count, and the node count
  must be well above it. Methoxyethane's full basis has 21 columns; a 30 deg
  grid has 12 nodes, and its "floor" is rank 12 of 21 with a training RMSE of
  0.0000, because it passes through every node (the refit says so: "rank
  deficient", "fewer points (12) than parameters (21)"). Use a finer step.
* **On the benchmark grids the CLI floor is the published floor.**
  `refit --ground-truth NAME --term-search none --no-ridge-auto` fits the
  type-level `E_MM` (`*_emm_typelevel.npz`) with every torsion on a driven
  central type bond, measured on the stored geometries, through the same
  functions as `gtfit.consistent_full_grid_fit`, and returns its floor to
  1e-6 on every grid that ships a sidecar
  (`tests/test_cli_floor_is_the_published_floor.py`). Until 2026-12-09 it
  fitted the grid's stored index-level `e_mm` instead and disagreed: 0.0038
  against 0.0039 on butane, 0.1919 against 0.1877 on 1-butanol.
  `--zeroing index` still runs that fit, for comparison only; it is not a
  floor. The default-GAFF2 RMSE is the same either way.
* **The crossing point is not wired for a new molecule.** "Points to beat
  GAFF2" needs a sampling experiment. The headline comes from
  `benchmarks/validation/crossing_current.py`, which runs on the committed
  grids only; `benchmarks/validation/linearity.py` (`--root` takes any
  directory of `*_grid.npz` grids) is the one that reads other grids. No
  documented command turns a `fit --full-grid` store into that format;
  `benchmarks/unseen/export_grid.py` does it only for its own two molecules.

## Next

* [What is new versus v1](whats-new.md) -- if you know ParametrizANI already
* [Sampling and convergence](sampling.md) -- how many points, and why
* [Methods and settings](methods.md) -- every knob and its default
* [Limitations](limitations.md) -- read this before trusting a number
