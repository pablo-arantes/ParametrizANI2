# ParametrizANI2

Simultaneous **n-dimensional** torsion parameterization against an ML or QM
reference surface, using **sparse random sampling** of dihedral space instead
of a full grid scan.

ParametrizANI [v1](https://github.com/pablo-arantes/ParametrizANI) fits one
dihedral at a time from a 1D relaxed scan. ParametrizANI2 fits `d >= 1`
torsions *together* on the full `d`-dimensional surface. A full grid costs
`(360/step)^d` constrained optimizations (46,656 for three torsions at 10
degrees); random sampling off that grid, with an analytic refit after every
new point, reaches the same parameters with a number of points that grows
roughly *linearly* in `d`.

Status: **in development**. See `DESIGN.md`.

## Credits

* **Rotational Profiler** (Rusu *et al.*, <https://rotprof.lncc.br>) - the
  analytic linear-least-squares torsion fit this engine generalizes.
* **C. Hopkins, PhD thesis, University of Florida, Ch. 3** (Roitberg group) -
  the sparse n-dimensional sampling idea and its convergence guidelines.
* **ParametrizANI v1** - Arantes *et al.*, *J. Chem. Inf. Model.* **2025**,
  doi:[10.1021/acs.jcim.5c01957](https://doi.org/10.1021/acs.jcim.5c01957).

MIT licensed.
