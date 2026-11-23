# ParametrizANI2

**Simultaneous n-dimensional torsion parameterization, sampled sparsely instead
of scanned**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

---

## The problem

A relaxed grid scan of `d` torsions at step `h` costs `(360/h)**d` constrained
reference optimizations:

| `d` | nodes at 10 deg | nodes at 15 deg |
|---|---|---|
| 1 | 36 | 24 |
| 2 | 1,296 | 576 |
| 3 | **46,656** | 13,824 |

That cost is why simultaneous fits of three or more torsions are essentially
absent from the literature. The usual workaround -- fit each torsion from its
own 1-D scan -- throws away exactly the coupling a joint fit is for.

## The claim this package implements and tests

Points chosen **at random off the `d`-dimensional grid**, with an analytic
refit after each new point, converge to the full-grid parameters with a number
of points that grows roughly **linearly in `d`**. The guidelines, from
C. Hopkins, PhD thesis, University of Florida, Ch. 3:

| points | what it buys |
|---|---|
| `2*d*nmax` | the hard minimum -- it is the parameter count |
| `4*d*nmax` | reliably beats default GAFF |
| `6*d*nmax` | reasonable parameters without exception |

On the 1-butanol 2-D ground truth (576 nodes, `nmax = 5`) a sparse fit beats
default GAFF2 at the hard minimum of 22 points and lands within 0.1 kcal/mol of
the full-grid fit at a median of 34 points -- a 17x saving. See
[Sampling and convergence](sampling.md) for the number that is *not* that
cheap.

## The physics does not change

The torsion form stays **AMBER/GAFF additive**: one Fourier series per
atom-type quartet, **no cross terms**.

```
E_fit(phi_1..phi_d) = c0 + E_MM_zeroed(phi_1..phi_d)
                      + sum_q sum_n A_{q,n} cos(n*phi_q - delta_{q,n})
```

What makes a joint fit different from `d` separate 1-D fits enters through two
channels only:

1. **`E_MM_zeroed`** -- the MM energy with the fitted torsions removed still
   contains 1-4 electrostatics, van der Waals and angle/bond strain that depend
   on *all* the torsions at once.
2. **Geometry relaxation** -- the constrained optimization at
   `(phi_1..phi_d)` relaxes every other degree of freedom, and the result
   depends on the whole vector, not on one angle at a time.

!!! warning "Relative energies only"
    The fitted global constant `c0` **is not exportable**. The AMBER energy
    `sum PK (1 + cos(PN*phi - PHASE))` has constant part `sum PK`, so
    `E_fit - E_amber` is a constant by construction. Every energy this package
    reports, plots or validates is therefore a **relative** energy. For
    1-butanol at `d = 2` that unexportable constant is 3.5573 kcal/mol -- a
    measurement, not a rounding error.

## Quick example

```bash
parametrizani2 fit --smiles "CCCCO" --dihedrals "0,1,2,3;1,2,3,4" --out run/
```

```python
from parametrizani2 import fitting, plots, topology
from parametrizani2.types import DihedralSpec, FitSettings

prep = topology.prepare_molecule("CCCCO", "work/")
specs = topology.resolve_dihedral_specs(
    prep.topology,
    [DihedralSpec(indices=(0, 1, 2, 3)), DihedralSpec(indices=(1, 2, 3, 4))],
)
inventory = topology.build_torsion_inventory(prep.topology, specs)

# ... run the active loop, or load an existing results table ...

data = fitting.build_fit_data(points, specs, inventory.instances, FitSettings())
result = fitting.fit(data, FitSettings(), specs=specs)
print(fitting.to_frcmod(result))

fig = plots.surface_panels(angles, {"reference": e_ref, "MM": e_mm, "fit": e_fit})
```

See the [Quick Start](quickstart.md) for the whole flow.

## Google Colab notebook

| Notebook | What it does |
|---|---|
| [**ParametrizANI2**](https://colab.research.google.com/github/pablo-arantes/ParametrizANI2/blob/main/notebooks/ParametrizANI2.ipynb) | End to end: install, molecule, torsions, sparse sampling with live progress, the fit, the figures, and export to AMBER / GROMACS / OpenMM |

## Modules

| Module | Responsibility |
|---|---|
| [`types`](api/types.md) | shared dataclasses and angle wrapping |
| [`basis`](api/basis.md) | term definitions and design-matrix columns |
| [`fitting`](api/fitting.md) | the least-squares engine, CV model selection, AMBER export |
| [`sampling`](api/sampling.md) | `grid-random`, `sobol`, `continuous-random`, and the alias check |
| [`driver`](api/driver.md) | the active loop, batches, checkpoint/resume, convergence |
| [`store`](api/store.md) | the append-only results table |
| [`topology`](api/topology.md) | molecule prep, torsion inventory, frcmod, AMBER/GROMACS/OpenMM |
| [`conformers`](api/conformers.md) | geometry at an arbitrary n-D dihedral target |
| [`reference`](api/reference.md) | n-D constrained reference optimization |
| [`mm`](api/mm.md) | n-D restrained MM minimization with the torsions zeroed |
| [`plots`](api/plots.md) | heatmaps, slices, convergence curves, sampled-point overlays |
| [`cli`](api/cli.md) | the `parametrizani2` command |

## Supported reference methods

Unchanged from v1: TorchANI (ANI-2x default, ANI-1x, ANI-1ccx, ANI-2xr,
ANI-2dr, ANI-2xr-Snn, ANI-mbis), AIMNet2 (wB97M-D3, B97-3c), MACE-OFF and
GFN2-xTB. See [Methods and settings](methods.md).

## Credits

* **Rotational Profiler** -- Rusu *et al.*, <https://rotprof.lncc.br> -- for the
  analytic linear-least-squares torsion fit this engine generalizes.
* **C. Hopkins & A. E. Roitberg** -- C. Hopkins, PhD thesis, University of
  Florida, Ch. 3 (Roitberg group) -- for the sparse `n`-dimensional sampling
  idea and the `2/4/6 * d * nmax` convergence guidelines.
* **ParametrizANI v1** -- Arantes *et al.*, *J. Chem. Inf. Model.* (2025),
  doi:[10.1021/acs.jcim.5c01957](https://pubs.acs.org/doi/abs/10.1021/acs.jcim.5c01957)
  -- for the reference backends, the MM machinery and the export paths
  generalized here. v1 remains the right tool for a single torsion, and
  ParametrizANI2 reproduces its fitted parameters to 5e-11 in `basis="v1"`
  mode.
* **TorchANI** -- Gao *et al.*, *J. Chem. Inf. Model.* (2020),
  doi:[10.1021/acs.jcim.0c00451](https://doi.org/10.1021/acs.jcim.0c00451).
* **OpenMM** -- Eastman *et al.*, *PLOS Comput. Biol.* (2017),
  doi:[10.1371/journal.pcbi.1005659](https://doi.org/10.1371/journal.pcbi.1005659).
* Thanks to the [Making it Rain](https://github.com/pablo-arantes/making-it-rain)
  team, whose notebooks the Colab notebook is modelled on.

## Citation

If you use ParametrizANI2, please cite ParametrizANI v1 (above) and the
Rotational Profiler and Hopkins thesis work it builds on.

## Honesty

Please read [Limitations](limitations.md) before you trust a number. In
particular: two fitted torsions in the same ring are **refused**, `n_starts` is
validated at `d = 2` but not at `d = 3`, and "reached a good surface" and
"certified convergence" are two different point counts that this package
reports separately and never averages into one headline.
