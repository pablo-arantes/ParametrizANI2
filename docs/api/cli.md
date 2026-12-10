# cli -- the `parametrizani2` command

## Commands

| command | what it does | needs chemistry? |
|---|---|---|
| `fit` | the whole pipeline: prepare, sample, compute, refit, export. With `--full-grid`, every node instead: a ground-truth grid for a new molecule | yes (`--dry-run` does not) |
| `refit` | re-fit a stored results table with different settings | **no** |
| `ground-truth` | list, inspect or regenerate the three development grids (for a new molecule, `fit --full-grid`) | only `--generate` |
| `plot` | figures from a store, a benchmark grid or a convergence JSON | **no** |
| `info` | what is installed, which stages work, every resolved default | **no** |

```bash
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run/
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --dry-run
parametrizani2 refit --store run/store --out refit/ --phase-mode symmetric
parametrizani2 refit --ground-truth butanol --out refit_gt/
parametrizani2 ground-truth --list
parametrizani2 ground-truth --info butanol
parametrizani2 plot --ground-truth ccssco --out figs/ --slice-dim 2
parametrizani2 plot --convergence study.json --which convergence --out figs/
parametrizani2 info --defaults
parametrizani2 fit --smiles "CCOC" --dihedrals "0,1,2,3" --full-grid --grid-step 10 --out mygrid/
parametrizani2 refit --store mygrid/store --term-search none --no-ridge-auto --out myfloor/
```

The last two are the headline comparison for a molecule of your own (the
shipped fit, its floor and default GAFF2 on the same points); see
[Quick Start, section 9](../quickstart.md#9-reproduce-the-headline-on-your-own-molecule).
`ground-truth`, `refit --ground-truth` and `plot --ground-truth` take
`--root DIR`, the directory holding the grids; pointed at a checkout's
`benchmarks/ground_truth`, it also lets a non-editable install find the
loader from any working directory.

## Flags that change what a fit means

These change the model that ships, the surface it is fitted to, or how many
points are computed. Their defaults leave the shipped behaviour unchanged.

| flag | commands | what it does |
|---|---|---|
| `--ridge LAMBDA` | `fit`, `refit`, `plot` | a **fixed** ridge penalty on the column-scaled cos/sin coefficients (never on the constant), `LAMBDA >= 0`. Giving it turns the automatic selection off, so the fit uses exactly this value; `0` is plain least squares. Default: not fixed (`FitSettings.ridge = 0` with `ridge_auto = True`) |
| `--no-ridge-auto` | `fit`, `refit`, `plot` | do not escalate the ridge automatically when a `shared` fit's cancellation ratio exceeds `cancellation_warn = 10`. With `--term-search none` this is the unregularised full-basis fit, i.e. the published floor. Read `cancellation_ratio`, `ridge_used` and `ridge_failed` in `run.json` before running dynamics with what it exports |
| `--zeroing {auto,type,index}` | `refit --ground-truth`, `plot --ground-truth` | which `E_MM` surface and instance list a committed grid is fitted with. `type`: the type-level `E_MM` with every torsion on a driven central **type** bond (the set `E_MM` zeroes and the frcmod overwrites), angles measured on the stored geometries -- the design every published floor uses. `index`: the grid's stored index-level `e_mm` with its stored instance list, kept for comparison and **not** a floor. `auto` (default): `type` when the grid has the type-level sidecar, its geometries and its topology, else the grid's own single surface |
| `--full-grid` | `fit` | compute **every** node of the `--grid-step` grid instead of sampling it: the reference ground truth for your molecule, built by the same pipeline. Sets `--mode grid-random`, `--max-points = --max-attempts = (360/step)^d` and `--n-min` above that, so neither an in-loop fit nor the convergence test can stop it early, and changes nothing else. Costs `(360/step)^d x --n-starts` reference optimizations. `run.json` then holds the shipped fit and default GAFF2 on the whole grid; `refit --store OUT/store --term-search none --no-ridge-auto` gives its floor |
| `--root DIR` | `ground-truth`, `refit --ground-truth`, `plot --ground-truth` | the directory holding `NAME_grid.npz` (default: `benchmarks/ground_truth/` of the checkout; the unseen molecules are in its `unseen/` subdirectory). Lets a non-editable install find the committed grids from any working directory |
| `--fit-seed N` | `fit`, `refit`, `plot` | `FitSettings.random_state`, the seed of the CV fold partition (default 0). The folds are keyed on the points, so the fit does not depend on row order, but it does depend on this seed: quote a range over seeds with any RMSE you compare |

`--help` on any sub-command lists every flag with its default **and the reason
for it**. The defaults are read from the dataclasses that own them, so the help
text cannot drift from the code.

## Every run records what decided it

| file | contents |
|---|---|
| `<out>/settings.json` | the fully resolved `FitSettings`, `SamplingSettings`, `ActiveLoopSettings` and `ConvergenceSettings`, the alias report, the point-count guidelines, the environment, and the exact `argv` |
| `<out>/run.json` | the fit (RMSE, rank, condition number, terms kept, warnings, dropped points, `ridge_used`, `ridge_auto`, `cancellation_ratio`), **default GAFF2 on the same points** (`fit.gaff2_baseline`), the loop history, the exports, the figures, and `fitted_constant_not_exportable` |
| `<out>/store/` | the append-only results table: resume from it, refit from it. Its meta keeps the per-point GAFF2 energies, so a `refit --store` reports GAFF2 too |

## `--dihedrals`

0-based atom indices. `;` or whitespace separates torsions; `,`, `-` or
whitespace separates indices. Within one torsion `-` is a separator **unless**
commas are also present, in which case it is a sign and a negative index is
rejected.

```
--dihedrals "0,1,2,3"                 # d = 1
--dihedrals "0,1,2,3;1,2,3,4"         # d = 2
--dihedrals "8-9-10-15 9-10-15-16"    # d = 2, dash form
```

## What the CLI expects of the chemistry stages

`fit` is the only command that needs `conformers`, `reference` and `mm`. They
are imported **lazily**, and the CLI discovers the factory rather than assuming
it: for each stage it takes the **first callable** it finds from

| module | names tried, in order |
|---|---|
| `parametrizani2.conformers` | `make_geometry_source`, `geometry_source`, `make_source`, `GeometrySource`, `RDKitGeometrySource` |
| `parametrizani2.reference` | `make_reference_engine`, `reference_engine`, `make_engine`, `ReferenceEngine`, `AniReferenceEngine` |
| `parametrizani2.mm` | `make_mm_engine`, `mm_engine`, `make_engine`, `MMEngine`, `OpenMMEngine` |

The names the three modules ship, and which the CLI therefore resolves, are
`conformers.make_geometry_source`, `reference.make_reference_engine` and
`mm.make_mm_engine`. `parametrizani2 info` prints which one was found for each
stage.

!!! warning "The conformer selector needs the reference engine"
    `conformers.make_generator(selection="e_ref")` keeps the start with the
    lowest *reference* energy, so it needs a scorer from the reference side --
    and the CLI builds the two stages independently and passes no such thing.
    `make_geometry_source` therefore obtains it from
    `reference.shared_reference_optimizer`, a per-process cache keyed on the
    full configuration, which `make_reference_engine` calls with the same
    arguments and so receives the **same object**. That is what makes the
    winning start's constrained optimization come out of the optimizer's memo:
    a point costs `n_starts` reference optimizations, not `n_starts + 1`.

Each factory is called with **only the keyword arguments it declares** (or
everything, if it accepts `**kwargs`). The context offered is:

```
prep mol2 frcmod prmtop inpcrd pdb topology       # from topology.prepare_molecule
specs dihedrals inventory d work_dir              # the driven torsions and the inventory
n_starts strategy warm_step_deg                   # conformers
model device fmax steps                           # reference
force_constant tolerance mm_mode
position_constraints zero_scope                   # mm
settings                                          # the resolved FitSettings
```

A factory with a **required** argument outside that list stops the run with a
message naming it, rather than failing somewhere deeper. The returned objects
must satisfy the `driver.GeometrySource`, `driver.ReferenceEngine` and
`driver.MMEngine` protocols -- see [driver](driver.md).

The factory is called **inside each worker process**, so the object it returns
need not be picklable (an ANI model and an OpenMM context are not), but the
context must be -- and so must the factory wrapper itself, which is why it is
the module-level `cli._StageFactory` and not a closure.

Three flags are configured by the CLI but spelled differently (or not
implemented) by the module they reach, and the factory translates or refuses
rather than ignoring them:

| flag | what happens |
|---|---|
| `--mm-mode relax` | translated to `MMSettings.mm_mode="relaxed"` |
| `--zero-scope central_bond` | translated to `MMSettings.zeroing="atom_types"`, the DESIGN 6.1 invariant |
| `--zero-scope exact` | **refused**: zeroing only the literal driven quartets would break that invariant, and `mm.py` does not implement it |
| `--position-constraints` | **refused**: `mm.py` has no such knob. v1's position constraints live in `ConformerSettings.position_constraints`, on the MMFF pre-minimization, and the Phase 1 benchmark recommends leaving them off for acyclic systems |

When a stage is missing, `fit` prints exactly what it looked for, what it
found, and which commands still work. `parametrizani2 info` reports the same
thing without starting a run.

!!! note "`mm` must key `angles_instances` by the inventory order"
    `shared` design mode reads `SamplePoint.angles_instances` as
    `{position in the TorsionInstance list: angle}`. The MM side must fill it
    in the order of `TorsionInventory.instances`, and the store must record
    that list, or a later refit cannot reproduce the fit.

## API reference

::: parametrizani2.cli
    options:
      show_root_heading: true
      heading_level: 2
      members_order: source
      show_signature_annotations: true
      separate_signature: true
      docstring_style: numpy
