# conformers -- geometry at an n-D target

!!! info "Implemented"
    `parametrizani2/conformers.py` ships. This page documents the **contract**
    the rest of the package expects; `make_generator` is the decided default
    (DESIGN 4.1) and `make_geometry_source` is the factory
    [the CLI resolves](cli.md#what-the-cli-expects-of-the-chemistry-stages).

## What it must do

Produce a starting structure at an arbitrary target point in dihedral space:

```python
class GeometrySource(Protocol):
    name: str
    def geometry_at(self, target: Sequence[float],
                    hint: Optional[GeometryHint] = None) -> np.ndarray:
        """(natoms, 3) positions in Angstrom at `target`."""
```

Raise any exception to signal failure; the driver turns it into a stored
`SamplePoint(ok=False, reason=...)`.

`hint` is an already-computed neighbour (its target, its positions and the
periodic distance) for warm start. Sources are free to ignore it, and the
driver only supplies it when `ActiveLoopSettings.use_warm_start_hint` is on --
which it is **not** by default.

## The measured default

**Multi-start RDKit sequential embedding**: ETKDG embed with a fresh seed,
`SetDihedralDeg` on each acyclic driven torsion in turn, MMFF minimization with
`MMFFAddTorsionConstraint` on all `d` torsions. `n_starts = 4`, varying both the
ETKDG seed *and* a preset of every non-driven rotatable torsion, keeping the
lowest reference energy.

`SetDihedralDeg` on one bond leaves other acyclic dihedrals unchanged --
verified to <= 1.1e-13 deg across 24 embeddings per system, with the target hit
to 5.7e-14 deg and order-independence to machine precision. Torsions sharing the
central bond *do* move, by up to 180 deg, and must. A ring bond raises
`bond (j,k) must not belong to a ring`.

## It must land on the target

`FixInternals` **cannot drive**. Its usable pull range is **45 deg at `d = 2`
and 30 deg at `d = 3`**; beyond that it fails with `constraint_shake_failed` on
the first optimizer step. Worse, inside the range the starting offset still
changes the answer, and at 45 deg on `d = 3` it can return dihedrals correct to
1e-8 with an energy **62 kcal/mol too high**.

The mean nearest-neighbour gap on a 15 deg grid is 3.0 deg at `d = 1` and
`N = 40` -- literally the adjacent node, which is why 1-D warm start works --
but 25.0 deg at `d = 2`, **48.8 deg at `d = 3`** (falling only to 33.5 by
`N = 120`), and 67.2 deg at `d = 4`. At `d = 3` that is already outside the pull
range, so a single snap-to-target must become a multi-step driven path.

## The fallback chain

1. Multi-start RDKit sequential (above).
2. **Ring torsions:** keep v1's ring branch -- skip `SetDihedralDeg` for a
   driven torsion whose central bond is in a ring, let
   `MMFFAddTorsionConstraint` do the work, weaken the position constraints on
   ring atoms -- but apply it **per torsion, not per molecule**, and add warm
   start to the multi-start set.
3. **Warm start as an extra member of the multi-start set, never a
   replacement.** It is the only thing that reaches targets a fresh embed cannot
   (+48 percentage points of a ring grid) and the cheapest way to stay inside
   the pull range at high `d`. Drive from the nearest already-optimized point in
   steps of at most 15 deg with restraints on all `d` torsions, twisting with
   `rdMolTransforms.SetDihedralDeg` or letting the restraint pull -- **not** with
   `ase.Atoms.set_dihedral`.
4. **Failure is a logged outcome, not a retry loop.**

## It must refuse

Two or more fitted torsions sharing an SSSR ring: see
[Limitations](../limitations.md#two-fitted-torsions-in-the-same-ring-are-refused).
