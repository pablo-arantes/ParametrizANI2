# mm -- the restrained MM side

!!! info "Implemented"
    `parametrizani2/mm.py` ships. This page documents the **contract** the
    rest of the package expects; `RestrainedMinimizer` implements it and
    `make_mm_engine` is the factory
    [the CLI resolves](cli.md#what-the-cli-expects-of-the-chemistry-stages),
    which is also where the two refused flags (`--zero-scope exact`,
    `--position-constraints`) are explained.

## What it must do

```python
class MMEngine(Protocol):
    name: str
    def minimize(self, target: Sequence[float],
                 positions: np.ndarray) -> MMOutcome: ...
```

`MMOutcome` carries `ok`, `e_mm` (kcal/mol, **restraint penalty removed**),
`e_restraint` (kept as a diagnostic), `positions`, the achieved `angles`,
`angles_instances`, a `reason` and `meta`.

## How

Generalize v1's `minimize_scan`. For **each** fitted dihedral, every torsion
sharing its central **type** bond is zeroed (`k = 0`), matching exactly what the
frcmod modification will do. `CustomTorsionForce` restraints
`k*(1 - cos(theta - theta0))` on all `d` torsions, `k = 1000` kJ/mol,
`tolerance = 0.001` kJ/mol/nm.

## Three things that change the fitted numbers

1. **Subtract the restraint energy from `e_mm`.** v1 reports the total
   potential energy, which includes the penalty. With `d` restraints and more
   strain in `n` dimensions that contaminates `E_MM`. Give the restraint force
   its own force group, subtract it, and keep the penalty as a diagnostic -- a
   large penalty means the point was not reached and must be flagged.
2. **`constraints=None`**, not `HBonds`, so `E_MM` is evaluated on the same
   unconstrained X-H surface as the reference.
3. **Match the central bond only.** v1's `_contains_central_pattern` matches the
   **outer** bond as well, so fitting the `C-C-O-H` torsion of 1-butanol also
   zeroes `c3-c3-c3-oh`, whose central bond is `c3-c3` -- torsion energy removed
   from the force field that `minimize_scan` never removed from `E_MM`.

## `angles_instances` is keyed by position

`shared` design mode reads `SamplePoint.angles_instances` as
`{position in the TorsionInstance list: angle}`. Fill it **in the order of
`TorsionInventory.instances`**, measure it on the geometry the fit will use
(`angle_source`, `mm` by default), and make sure the store records that
instance list -- otherwise a later refit cannot reproduce the fit.

## The invariant this module is half of

The set of quartets zeroed here must **equal** `FrcmodUpdate.zeroed_quartets`.
If the two differ, `E_MM` is missing energy the force field still contains (or
vice versa) and the fitted series silently absorbs the difference. See
[Methods](../methods.md#the-type-level-zeroing-invariant).

## Guards

Assert finite coordinates and finite energies after every minimization, as the
reference side does. And note that **the MM side's own hysteresis is larger
than the reference side's**: at `d = 3`, warm start shows `E_ref` hysteresis of
0.001 kcal/mol but `E_MM` hysteresis of **2.70 at p95**, because
reference-degenerate geometries relax to different minima on the
*zeroed-torsion* MM surface, which has less structure to hold them.
