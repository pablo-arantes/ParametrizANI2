# ParametrizANI2

Simultaneous **n-dimensional** torsion parameterization against an ML or QM
reference surface, using **sparse random sampling** of dihedral space instead
of a full grid scan.

ParametrizANI [v1](https://github.com/pablo-arantes/ParametrizANI) fits one
dihedral at a time from a 1D relaxed scan. ParametrizANI2 fits `d >= 1`
torsions *together* on the full `d`-dimensional surface, where a full grid
costs `(360/step)^d` constrained optimizations (46,656 for three torsions at
10 degrees).

<!-- REMEASURE: linearity -->
Sampled sparsely, with an analytic refit after every new point, the fit beat
default GAFF2 on the full reference surface at a median of 12, 14.5 and 21
points for `d` = 1, 2 and 3 (one molecule at each `d`; the GAFF2 bar is
different at each, so this is not a scaling law). Those medians were measured
on reference grids that have since been corrected, and are being re-measured
on the current ones. On the current grids the shipped fit, fitted to every
node, beats default GAFF2 by 1.7x to 4.2x in RMSE on all five test molecules
at the default seed (`reports/SUMMARY.md`, "State at 0.1.0", which also gives
the range over seeds).

Status: **0.1.0, first public beta** (2026-12-11). An independent audit has
been run against this code; the 14 things it would not yet tell a referee, and
where each stands, are in `reports/SUMMARY.md` ("State at 0.1.0"). Read
[Limitations](docs/limitations.md) for what is still open before you trust a
number. Changes: `CHANGELOG.md`. Design: `DESIGN.md`.

## Getting started

```bash
git clone https://github.com/pablo-arantes/ParametrizANI2.git   # not published yet
cd ParametrizANI2
conda env create -f environment.yml && conda activate parametrizani2
pip install -e ".[plots,test]"

parametrizani2 info                     # what is installed
parametrizani2 ground-truth --list      # the shipped reference grids
parametrizani2 refit --ground-truth butanol --out refit_gt   # a fit, no chemistry
```

Then [the quick start](docs/quickstart.md) for a real fit, and
[reproducing the headline on your own molecule](docs/quickstart.md#9-reproduce-the-headline-on-your-own-molecule).

## Credits

* **Rotational Profiler** (Rusu *et al.*, <https://rotprof.lncc.br>) - the
  analytic linear-least-squares torsion fit this engine generalizes.
* **C. Hopkins, PhD thesis, University of Florida, Ch. 3** (Roitberg group) -
  the sparse n-dimensional sampling idea and its convergence guidelines.
* **ParametrizANI v1** - Arantes *et al.*, *J. Chem. Inf. Model.* **2025**,
  doi:[10.1021/acs.jcim.5c01957](https://doi.org/10.1021/acs.jcim.5c01957).

MIT licensed.
