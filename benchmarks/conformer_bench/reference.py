"""n-dimensional constrained reference optimization (ANI-2x + ASE).

Generalizes v1's ``ReferenceEnergyCalculator._apply_dihedral_constraint``,
which constrains **one** dihedral at its *current* value, to

* **all d** dihedrals at once, via a single ``FixInternals(dihedrals_deg=...)``,
* held at the **requested target**, not at whatever the input geometry happens
  to have.

Two facts about ``FixInternals`` that the benchmark exposes and that the
production code must respect:

1. ``adjust_positions`` is a SHAKE-style iteration capped at 50 sweeps with
   ``epsilon = 1e-7``.  If the input geometry is too far from the target it
   raises ``ValueError: FixInternals.adjust_positions did not converge`` on the
   very first optimizer step.  The reference optimizer therefore **cannot** be
   used to drive a geometry to a target; the conformer generator has to land
   there first.  ``measure_pull_range()`` in ``probes.py`` quantifies how far
   is too far.
2. When it does converge it holds the dihedrals to ~1e-8 deg, so "final
   dihedral error" is a *binary* quantity in practice: either ~0 or the point
   failed.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("TORCHANI_NO_WARN_EXTENSIONS", "1")

from .geometry import compare_structures, dihedrals_deg, max_angle_error

__all__ = ["RefResult", "ReferenceOptimizer", "HARTREE_TO_KCAL", "EV_TO_KCAL"]

HARTREE_TO_KCAL = 627.5094740631
EV_TO_KCAL = 23.060547830619


@dataclass
class RefResult:
    ok: bool = False
    reason: str = ""
    e_kcal: float = float("nan")
    angles: Tuple[float, ...] = ()
    max_err: float = float("nan")
    positions: Optional[np.ndarray] = None
    n_steps: int = 0
    wall_time: float = 0.0
    converged: bool = False
    diff: Optional[object] = None


class ReferenceOptimizer:
    """ANI-2x constrained optimization holding ``d`` dihedrals at once."""

    def __init__(
        self,
        dihedral_indices: Sequence[Sequence[int]],
        fmax: float = 0.01,
        steps: int = 500,
        dtype: str = "float64",
        n_threads: int = 1,
        optimizer: str = "BFGS",
    ):
        self.dihedral_indices = [tuple(int(i) for i in q) for q in dihedral_indices]
        self.fmax = float(fmax)
        self.steps = int(steps)
        self.dtype = dtype
        self.optimizer = optimizer
        self._calc = None
        self._n_threads = int(n_threads)

    # -- lazy model -------------------------------------------------------
    @property
    def calc(self):
        if self._calc is None:
            import torch
            import torchani

            torch.set_num_threads(self._n_threads)
            model = torchani.models.ANI2x(periodic_table_index=True)
            if self.dtype == "float64":
                model = model.double()
            self._calc = model.ase()
        return self._calc

    # -- single point -----------------------------------------------------
    def energy(self, numbers, positions) -> float:
        from ase import Atoms

        at = Atoms(numbers=list(numbers), positions=np.asarray(positions, float))
        at.calc = self.calc
        return float(at.get_potential_energy()) * EV_TO_KCAL

    # -- constrained optimization ----------------------------------------
    def run(
        self,
        numbers: Sequence[int],
        positions: np.ndarray,
        target: Sequence[float],
        mol=None,
        ref_fingerprint=None,
        tol_deg: float = 1.0,
        parity_atoms=None,
    ) -> RefResult:
        from ase import Atoms
        from ase.constraints import FixInternals
        from ase.optimize import BFGS, LBFGS

        t0 = time.time()
        res = RefResult()
        at = Atoms(numbers=list(numbers), positions=np.asarray(positions, float).copy())
        at.calc = self.calc
        cons = FixInternals(
            dihedrals_deg=[[float(t), list(q)] for t, q in zip(target, self.dihedral_indices)]
        )
        at.set_constraint(cons)
        Opt = BFGS if self.optimizer.upper() == "BFGS" else LBFGS
        try:
            opt = Opt(at, logfile=None)
            res.converged = bool(opt.run(fmax=self.fmax, steps=self.steps))
            res.n_steps = int(opt.get_number_of_steps())
        except ValueError as exc:
            res.reason = "constraint_shake_failed" if "did not converge" in str(exc) else f"ase_error:{exc}"
            res.wall_time = time.time() - t0
            return res
        except Exception as exc:  # pragma: no cover - defensive
            res.reason = f"ref_exception:{type(exc).__name__}"
            res.wall_time = time.time() - t0
            return res

        P = at.get_positions()
        res.positions = P
        # A diverging FixInternals SHAKE iteration does not raise: it overflows
        # and leaves NaN/inf coordinates behind (ASE emits RuntimeWarnings from
        # ase/geometry/geometry.py and carries on).  NaN then propagates into
        # the achieved angles, and `nan > tol` is False, so without this guard
        # a blown-up point would be reported as ok.  This is exactly the
        # silent-failure class DESIGN section 9.5 forbids.
        if not np.all(np.isfinite(P)):
            res.reason = "ref_geometry_not_finite"
            res.wall_time = time.time() - t0
            return res
        res.angles = dihedrals_deg(P, self.dihedral_indices)
        res.max_err = max_angle_error(res.angles, target)
        if not np.isfinite(res.max_err):
            res.reason = "ref_angle_undefined"
            res.wall_time = time.time() - t0
            return res
        try:
            res.e_kcal = float(at.get_potential_energy()) * EV_TO_KCAL
        except Exception as exc:  # pragma: no cover
            res.reason = f"energy_failed:{type(exc).__name__}"
            res.wall_time = time.time() - t0
            return res

        if mol is not None and ref_fingerprint is not None:
            res.diff = compare_structures(mol, P, ref_fingerprint, parity_atoms=parity_atoms)
            probs = res.diff.problems
            if probs:
                res.reason = "ref_" + probs[0]
                res.wall_time = time.time() - t0
                return res

        if not np.isfinite(res.e_kcal):
            res.reason = "ref_energy_not_finite"
        elif not res.converged:
            res.reason = "ref_not_converged"
        elif res.max_err > tol_deg:
            res.reason = "target_not_reached"
        else:
            res.ok = True
        res.wall_time = time.time() - t0
        return res
