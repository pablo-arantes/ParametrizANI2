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

### Look before you leap

```bash
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --dry-run
```

```
parametrizani2 0.1.0.dev0  --  fit, d = 2
  molecule   smiles = CCCCO
  torsions   0,1,2,3; 1,2,3,4
  grid       15 deg, 576 full-grid nodes (alias-free)
  guidelines 2*d*nmax = 20, 4*d*nmax = 40, 6*d*nmax = 60   (hard minimum / beats GAFF / reliable)
  settings   run_butanol/settings.json
```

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

## 3. What a run produces

```
run_butanol/
  settings.json        every resolved setting, the environment, the argv
  prep/                antechamber / parmchk2 / tleap output (mol2, frcmod, prmtop)
  store/               the append-only results table: resume from it, refit from it
  fitted.frcmod        the fitted torsion terms alone
  updated.frcmod       the full frcmod: fitted terms inserted, siblings zeroed
  topology/            rebuilt AMBER / GROMACS / OpenMM topologies
  figures/             surfaces.png, parameters.png
  run.json             the fit, the loop history, the exports, the figures
```

`run.json` records `rmse_train_kcal_relative`, `rmse_cv_kcal_relative`, the
rank and condition number, the terms kept per quartet, every warning, and
`fitted_constant_not_exportable` so the number you must not compare is written
down rather than hidden.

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
  butane     d=1  step=10 deg  36 nodes    GAFF2 RMSE 0.0705 kcal/mol
  butanol    d=2  step=15 deg  576 nodes   GAFF2 RMSE 0.7538 kcal/mol
  ccssco     d=3  step=20 deg  5832 nodes  GAFF2 RMSE 3.1982 kcal/mol
```

```bash
parametrizani2 refit --ground-truth butanol --out refit_gt
parametrizani2 plot  --ground-truth butanol --out figs
```

On 1-butanol that refit gives, in `shared` design mode over all 18 torsion
instances on the two driven central bonds:

```
  final fit (shared design mode)
    points            576
    free parameters   37
    rank / cond       37 / 3.34e+04
    training RMSE     0.3254 kcal/mol (relative energies)
    CV RMSE           0.3483 kcal/mol
    fitted constant   -146583.3330 kcal/mol -- NOT exportable (DESIGN 3.3)
```

against a default-GAFF2 RMSE of 0.7538 kcal/mol. In `nominal` mode -- the
driven torsions only -- the same data gives 0.3951 kcal/mol with 15 free
parameters; see [why `shared` is the default](methods.md#the-design-matrix).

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
| `parameters` | per quartet: `PK` by periodicity with `PHASE` labelled, and the same parameters as a curve |
| `convergence` | RMSE against the full grid versus `N`, mean +- SD over repeats, with the full-grid-fit and default-GAFF2 markers and the `2/4/6*d*nmax` guidelines |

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

## Next

* [What is new versus v1](whats-new.md) -- if you know ParametrizANI already
* [Sampling and convergence](sampling.md) -- how many points, and why
* [Methods and settings](methods.md) -- every knob and its default
* [Limitations](limitations.md) -- read this before trusting a number
