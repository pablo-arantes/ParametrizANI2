"""n-dimensional OpenMM restrained minimization, generalizing v1's
``EnergyMinimizer.minimize_scan``.

What is generalized
-------------------
* restraints on **all d** driven torsions at once (one ``CustomTorsionForce``
  with a per-torsion ``theta0``), instead of a single torsion;
* **for each** driven dihedral, every ``PeriodicTorsionForce`` term sharing its
  central bond is zeroed, instead of only the one central bond.

Two deliberate deviations from v1, both of which change the fitted numbers
-------------------------------------------------------------------------
1. the restraint force gets its **own force group** and its energy is
   **subtracted** from the reported ``E_MM`` (v1 reports the total potential
   energy, restraint penalty included);
2. ``constraints=None`` instead of ``constraints=HBonds``, so X-H stretches are
   on the same footing as in the reference optimization.

A second system is built for *driving*: identical restraints but with the
driven torsions **left in place**, used by the warm-start strategy to twist a
geometry towards a target without the MM surface being artificially flat.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import compare_structures, dihedrals_deg, max_angle_error

__all__ = ["MMResult", "RestrainedMinimizer", "KJ_PER_KCAL"]

KJ_PER_KCAL = 4.184


@dataclass
class MMResult:
    ok: bool = False
    reason: str = ""
    e_kcal: float = float("nan")          # restraint energy REMOVED
    e_total_kcal: float = float("nan")    # what v1 would have reported
    e_restraint_kcal: float = float("nan")
    angles: Tuple[float, ...] = ()
    max_err: float = float("nan")
    positions: Optional[np.ndarray] = None
    wall_time: float = 0.0
    diff: Optional[object] = None


_RESTRAINT_GROUP = 31


class RestrainedMinimizer:
    """Reusable OpenMM minimizer with torsion restraints on d dihedrals.

    Parameters
    ----------
    prmtop_file
        AMBER prmtop whose atom order matches the RDKit molecule.
    dihedral_indices
        The ``d`` driven torsion quartets (0-based).
    zero_driven
        Zero every torsion term sharing a driven central bond (the production
        behaviour).  ``False`` keeps the full GAFF torsions, which is what the
        warm-start *driver* wants.
    force_constant
        kJ/mol, applied as ``k*(1 - cos(theta - theta0))``.
    """

    def __init__(
        self,
        prmtop_file: str,
        dihedral_indices: Sequence[Sequence[int]],
        zero_driven: bool = True,
        force_constant: float = 1000.0,
        tolerance: float = 0.001,
        max_iterations: int = 0,
    ):
        import openmm as mm
        from openmm import app, unit

        self.dihedral_indices = [tuple(int(i) for i in q) for q in dihedral_indices]
        self.force_constant = float(force_constant)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)

        prmtop = app.AmberPrmtopFile(prmtop_file)
        system = prmtop.createSystem(
            nonbondedMethod=app.NoCutoff,
            constraints=None,          # deviation 2 from v1 (v1: HBonds)
            rigidWater=False,
            removeCMMotion=False,
        )
        self.n_zeroed = 0
        if zero_driven:
            central = set()
            for q in self.dihedral_indices:
                central.add((q[1], q[2]))
                central.add((q[2], q[1]))
            for force in system.getForces():
                if isinstance(force, mm.PeriodicTorsionForce):
                    for j in range(force.getNumTorsions()):
                        p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(j)
                        if (p2, p3) in central:
                            force.setTorsionParameters(j, p1, p2, p3, p4, 1, 0.0, 0.0)
                            self.n_zeroed += 1

        restraint = mm.CustomTorsionForce("k*(1-cos(theta-theta0))")
        restraint.addGlobalParameter("k", self.force_constant)
        restraint.addPerTorsionParameter("theta0")
        for q in self.dihedral_indices:
            restraint.addTorsion(q[0], q[1], q[2], q[3], [0.0])
        system.addForce(restraint)

        # distinct force groups so the restraint energy can be read alone
        for f in system.getForces():
            f.setForceGroup(0)
        restraint.setForceGroup(_RESTRAINT_GROUP)
        self._restraint = restraint

        integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
        platform = mm.Platform.getPlatformByName("CPU")
        self.simulation = app.Simulation(prmtop.topology, system, integrator, platform)
        self._unit = unit

    # -- API --------------------------------------------------------------
    def set_targets(self, target: Sequence[float]) -> None:
        for i, t in enumerate(target):
            q = self.dihedral_indices[i]
            self._restraint.setTorsionParameters(
                i, q[0], q[1], q[2], q[3], [math.radians(float(t))]
            )
        self._restraint.updateParametersInContext(self.simulation.context)

    def minimize(
        self,
        positions: np.ndarray,
        target: Sequence[float],
        mol=None,
        ref_fingerprint=None,
        tol_deg: float = 1.0,
        tolerance: Optional[float] = None,
        max_iterations: Optional[int] = None,
        parity_atoms=None,
    ) -> MMResult:
        unit = self._unit
        t0 = time.time()
        res = MMResult()
        self.set_targets(target)
        self.simulation.context.setPositions(
            np.asarray(positions, float) * 0.1 * unit.nanometer
        )
        try:
            self.simulation.minimizeEnergy(
                tolerance=(self.tolerance if tolerance is None else tolerance)
                * unit.kilojoule_per_mole / unit.nanometer,
                maxIterations=self.max_iterations if max_iterations is None else max_iterations,
            )
        except Exception as exc:  # pragma: no cover
            res.reason = f"mm_exception:{type(exc).__name__}"
            res.wall_time = time.time() - t0
            return res

        st = self.simulation.context.getState(getEnergy=True, getPositions=True)
        e_tot = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
        st_r = self.simulation.context.getState(getEnergy=True, groups={_RESTRAINT_GROUP})
        e_res = st_r.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
        P = np.asarray(st.getPositions().value_in_unit(unit.angstrom), float)

        if not np.all(np.isfinite(P)):
            res.reason = "mm_geometry_not_finite"
            res.wall_time = time.time() - t0
            return res
        res.positions = P
        res.e_total_kcal = float(e_tot)
        res.e_restraint_kcal = float(e_res)
        res.e_kcal = float(e_tot - e_res)      # deviation 1 from v1
        res.angles = dihedrals_deg(P, self.dihedral_indices)
        res.max_err = max_angle_error(res.angles, target)

        if mol is not None and ref_fingerprint is not None:
            res.diff = compare_structures(mol, P, ref_fingerprint, parity_atoms=parity_atoms)
            probs = res.diff.problems
            if probs:
                res.reason = "mm_" + probs[0]
                res.wall_time = time.time() - t0
                return res

        if not (np.isfinite(res.e_kcal) and np.isfinite(res.max_err)):
            res.reason = "mm_energy_nan"
        elif res.max_err > tol_deg:
            res.reason = "mm_target_not_reached"
        else:
            res.ok = True
        res.wall_time = time.time() - t0
        return res

    # -- warm-start driving ----------------------------------------------
    def drive(
        self,
        positions: np.ndarray,
        start_angles: Sequence[float],
        target: Sequence[float],
        max_step_deg: float = 15.0,
        tolerance: float = 0.5,
        max_iterations: int = 500,
    ) -> Tuple[np.ndarray, List[float], int]:
        """Twist ``positions`` from ``start_angles`` to ``target`` in steps of at
        most ``max_step_deg`` degrees, restrained-minimizing at every step.

        Returns the final coordinates, the achieved angles, and the number of
        steps taken.  Intermediate minimizations are deliberately loose
        (``tolerance=0.5`` kJ/mol/nm, capped iterations): they only have to
        follow the restraint, the accurate relaxation happens later.
        """
        from parametrizani2.types import wrap_deg

        unit = self._unit
        start = np.asarray(start_angles, float)
        delta = np.asarray(wrap_deg(np.asarray(target, float) - start), float)
        n_steps = int(max(1, math.ceil(float(np.max(np.abs(delta))) / max_step_deg)))
        P = np.asarray(positions, float).copy()
        self.simulation.context.setPositions(P * 0.1 * unit.nanometer)
        for s in range(1, n_steps + 1):
            inter = wrap_deg(start + delta * (s / n_steps))
            self.set_targets(inter)
            tol = tolerance if s < n_steps else self.tolerance
            iters = max_iterations if s < n_steps else self.max_iterations
            self.simulation.minimizeEnergy(
                tolerance=tol * unit.kilojoule_per_mole / unit.nanometer,
                maxIterations=iters,
            )
        st = self.simulation.context.getState(getPositions=True)
        P = np.asarray(st.getPositions().value_in_unit(unit.angstrom), float)
        return P, list(dihedrals_deg(P, self.dihedral_indices)), n_steps
