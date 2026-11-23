# v1 regression baselines (captured 2026-11-23)

Frozen ParametrizANI **v1** outputs. ParametrizANI2 must reproduce the
`d = 1` fit to **1e-6** (DESIGN.md §7); Phase 3 item 1 consumes this directory.

## Which v1?

The `parametrizani` 1.0.0 **installed in the conda env** is a local dev copy at
`~/Downloads/parametrizani_package_v3/ParametrizANI_package/` and has
**diverged** from the GitHub repo. Divergence, measured by `diff`:

| file | installed dev copy | GitHub clone |
|---|---|---|
| `dihedral_optimizer.py` | **identical** | **identical** |
| `topology_gen.py`, `utils.py`, `validation.py` | identical | identical |
| `energy_minimization.py` | has `sequential=True` adiabatic warm-start scan | no warm start |
| `reference_energy.py` | `calculate_energy(atoms=...)` warm-start inlet, returns final `atoms` | no warm start |
| `conformer_gen.py` | no ring handling | ring-aware: skips `SetDihedralDeg` for ring bonds, weakened ring position constraints |

**The fitting code is byte-identical in both**, so the 1e-6 fit regression is
unambiguous. The full-workflow *energies* are not: warm-starting changes which
local minimum each scan point lands in. Everything here was produced with the
**GitHub clone** (`PYTHONPATH` pinned to it), since that is the published v1.

## Files

| file | contents |
|---|---|
| `qm_mm_baseline.json` | `optimize_dihedral` on v1's `examples/qm.dat` + `mm.dat`, `max_terms=6`: per-run RMSEs, coefficients, best fit, normalized profiles |
| `torchani_scan.dat` | reference ANI-2x profile, relative (angle, kcal/mol) |
| `mm_energies_zeroed.dat` | `E_MM` with all central-bond torsions zeroed |
| `mm_energies_default.dat` | default GAFF2 `E_MM`, torsions **not** zeroed |
| `optimized_dihedral.dat` | v1's fitted curve `E_fit` |
| `ligand_new.frcmod` | v1's updated frcmod |

## Case 1 - `examples/qm.dat` + `mm.dat`, `max_terms=6`

```
per-run RMSE   15.1485146183  0.9832011437  0.9503921376  0.9436546957  0.9410542761  0.9410509143
run-6 coeffs   13.3994021651  -0.0998976926  -0.0042753956  -13.9554717043  0.3725592957  -0.1088336021
best RMSE      0.941050914286
```

## Case 2 - full workflow, vinyl acetate

`C=CC(=O)OC`, dihedral atoms `[0,1,2,3]`, types `c2-ce-c-o`, 30 deg step
(13 points), `torchani` (ANI-2x), `fmax=0.001`, `max_terms=4`, `IDIVF=1`,
restraint `k=1000`, MM tol `0.001`.

```
per-run RMSE  3.8719  0.4571  0.4500  0.4474
best RMSE (4 terms)                       0.4474 kcal/mol
R^2                                       0.9653
verification RMSE (ref vs new topology)   0.7450 kcal/mol
```

frcmod written by v1 (note: types written **reversed**, `o-c-ce-c2`; negative
`PK`; and only three lines, because the `mult=0` coefficient is dropped):

```
o-c-ce-c2   1      -3.1681      0.00    -2.0
o-c-ce-c2   1       0.1051      0.00    -3.0
o-c-ce-c2   1      -0.0494      0.00     6.0
c2-ce-c-os  1       0.000       0.000    1.0
ha-ce-c-o   1       0.000       0.000    1.0
ha-ce-c-os  1       0.000       0.000    1.0
```

## The gap Phase 3 item 3 must explain

v1's own end-to-end verification RMSE is **0.745** kcal/mol while its fit RMSE
is **0.447** - a 0.30 kcal/mol discrepancy *in v1*, against ParametrizANI2's
<= 0.05 kcal/mol target. Candidate causes, to be separated rather than
averaged:

1. **Relaxation differences.** Step 10 re-minimizes with `zero_dihedral=False`,
   so geometries relax under the *new* parameters and differ from those at
   which `E_MM` was computed. The task brief requires this contribution to be
   reported, not hidden.
2. **Sibling-quartet zeroing.** `update_frcmod` zeroes the three other quartets
   on the `ce-c` central bond and puts the whole fit on one quartet. That is
   self-consistent with how `E_MM` was computed, but it means the fitted series
   has to carry what four quartets used to, and IDIVF/multiplicity bookkeeping
   must be exactly right.
3. **Restraint-energy contamination.** v1 reports the *total* potential energy
   from `minimize_scan`, including the `k=1000` restraint penalty, on both the
   zeroed and verification runs (DESIGN.md §6).
4. **The dropped constant.** Harmless for relative energies, but it means
   `E_fit` and the AMBER energy differ by a constant (DESIGN.md §3.3).
