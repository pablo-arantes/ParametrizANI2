"""Pre-audit item 9: the physical check.

Short gas-phase MD of 1-butanol under three potentials -- default GAFF2, the
force field exported from the project's reference fit, and ANI-2x itself --
compared through the 2-D population map over the two driven torsions.

The modules are deliberately separated so that each stage can be rerun on its
own:

``forcefield``
    fit the rebuilt butanol grid in the reference (consistent ``shared``)
    configuration, export it through ``topology.update_frcmod`` +
    ``generate_amber``, and verify the round trip.
``engine``
    one Langevin integrator, three ASE calculators.  The MM legs go through
    an OpenMM-backed ASE calculator so that *every* leg uses the same
    integrator, timestep, friction and seed; the only thing that changes
    between legs is the potential.
``analyze``
    2-D histograms, Jensen-Shannon / total-variation distances, well
    populations, and the sampling diagnostics (transition counts, per-replica
    spread, and the same-potential null distance that says how much of a
    cross-potential distance is real).
``run``
    the CLI that produced ``reports/data/md_populations_*.json``.
"""
