# reference -- the constrained reference optimization

!!! info "Not yet implemented"
    `parametrizani2/reference.py` is Phase 2.2 work. This page documents the
    **contract** the rest of the package expects; the API reference appears
    here once the module lands.

## What it must do

```python
class ReferenceEngine(Protocol):
    name: str
    def optimize(self, target: Sequence[float],
                 positions: np.ndarray) -> ReferenceOutcome: ...
```

`ReferenceOutcome` carries `ok`, `e_ref` (kcal/mol, **absolute** -- nothing is
shifted), `positions`, the **achieved** `angles`, a `reason` and `meta`.

## How

Generalize v1's `_apply_dihedral_constraint` from one dihedral to `d` via a
**single** `FixInternals(dihedrals_deg=[...])` holding all `d` entries, then
BFGS. Defaults: `fmax = 0.01` eV/A, `steps = 500`.

Backends, unchanged from v1: TorchANI (ANI-2x default, ANI-1x, ANI-1ccx,
ANI-2xr, ANI-2dr, ANI-2xr-Snn, ANI-mbis), AIMNet2 (wB97M-D3, B97-3c), MACE-OFF
and GFN2-xTB.

## The silent-failure class it must guard

!!! danger "A diverging SHAKE iteration does not raise"
    ASE emits a `RuntimeWarning: overflow`, continues with **NaN coordinates**,
    and because `nan > tol` is `False` the optimizer **reports success**. The
    point then arrives with `ok=True` and a NaN energy. This was hit for real on
    a ring system.

    So: assert **finite coordinates** and **finite energies** after every
    optimization, verify the achieved angles against the target, and treat
    non-convergence (`opt.run()` returning `False`) as a **hard failure** --
    never a warning.

## Position constraints

v1's position constraints on non-driven atoms **measurably hurt acyclic
systems** (p95 deviation 1.69 against 1.50, and 3.70 against 2.78). They are
**off by default** and enabled only for ring torsions.

## Hysteresis is physical

ANI-2x energies are bit-identical under random rigid motion in float32 and
float64, so the numerical noise floor is ~0. Any spread in the energy at a
"same" target measures the fact that a `d`-dimensional surface is a
**projection** -- the non-driven rotamers are hidden variables. More precision
does not help; more starts do.
