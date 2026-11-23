"""Candidate strategies for producing a geometry at an arbitrary n-D target.

(a) :class:`RdkitSequential` - ETKDG embed, ``SetDihedralDeg`` for each of the
    ``d`` torsions in turn, verify all ``d``, then MMFF minimization with
    ``MMFFAddTorsionConstraint`` on all of them.  This is v1's
    ``generate_dihedral_conformers`` generalized from 1 to ``d`` torsions,
    including v1's ring branch (skip ``SetDihedralDeg``, weaken the position
    constraints on ring atoms, let the torsion constraint do the work).

(b) :class:`WarmStart` - start from the nearest already-optimized point in
    dihedral space (``parametrizani2.types.periodic_distance``) and drive to the
    target in steps of at most ``max_step_deg`` with MM restraints on all ``d``
    torsions.  Three *twisting* variants, because this is exactly where the
    installed ParametrizANI dev copy differs from what is correct:

    ``mm``
        no explicit rotation at all; the OpenMM restraint pulls the geometry
        to each intermediate target (``RestrainedMinimizer.drive``).
    ``rdkit``
        at every step, ``rdMolTransforms.SetDihedralDeg`` rigidly rotates the
        *whole branch* on one side of each central bond, then restrained
        minimization cleans up.  This is the correct n-D generalization of the
        1D ``sequential=True`` adiabatic scan in the installed dev copy of
        ParametrizANI (``EnergyMinimizer.minimize_scan`` /
        ``ReferenceEnergyCalculator.scan_dihedral``).
    ``ase_a4``
        bug-faithful port of that dev copy, which calls
        ``ase.Atoms.set_dihedral(a1,a2,a3,a4,angle)`` **with no mask**.  ASE
        then moves *only atom a4* (see ``ase/atoms.py``: "if not provided, set
        mask to the last atom in the dihedral description"), leaving every
        substituent of ``a4`` behind.  Kept as a control so the cost of that
        bug can be put in kcal/mol.

(c) :class:`MultiStart` - run (a) or (b) from several seeds / rotamers and keep
    the lowest reference energy.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from parametrizani2.types import periodic_distance, wrap_deg

from .geometry import compare_structures, dihedrals_deg, max_angle_error
from .systems import BenchSystem

__all__ = ["GenResult", "RdkitSequential", "WarmStart", "MultiStart", "Anchor"]


@dataclass
class GenResult:
    """Output of a conformer-generation strategy, *before* the reference opt."""

    ok: bool = False
    reason: str = ""
    positions: Optional[np.ndarray] = None
    angles: Tuple[float, ...] = ()
    max_err: float = float("nan")
    # angles right after the geometric set, before any minimization; this is
    # the SetDihedralDeg verification data
    angles_after_set: Optional[Tuple[float, ...]] = None
    max_err_after_set: float = float("nan")
    wall_time: float = 0.0
    start_distance: float = float("nan")   # warm start only, degrees on the torus
    n_twist_steps: int = 0
    meta: Dict[str, object] = field(default_factory=dict)


@dataclass
class Anchor:
    """An already-optimized point, usable as a warm-start predecessor."""

    angles: Tuple[float, ...]
    positions: np.ndarray
    e_ref: float = float("nan")


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _set_conformer(mol, positions: np.ndarray):
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, [float(x) for x in positions[i]])
    return conf


def _is_ring_bond(mol, q) -> bool:
    b = mol.GetBondBetweenAtoms(int(q[1]), int(q[2]))
    return bool(b is not None and b.IsInRing())


def _mmff_restrained_minimize(
    mol,
    quartets: Sequence[Sequence[int]],
    targets: Sequence[float],
    force: float = 1000.0,
    position_constraints: bool = False,
    ring_atoms: Optional[set] = None,
    ring_pos_force: float = 20.0,
    ring_pos_tol: float = 0.5,
    max_rounds: int = 10,
) -> bool:
    """MMFF94 minimization with torsion constraints on every driven torsion.

    ``position_constraints`` reproduces v1's behaviour (every atom pinned with
    ``MMFFAddPositionConstraint(idx, 0.05, 200)``, ring atoms weakened when a
    ring torsion is driven).  It is **off** by default here: with a freshly
    embedded conformer there is nothing worth pinning, and pinning everything
    stops MMFF from relieving the clashes that ``SetDihedralDeg`` creates.
    """
    from rdkit.Chem import rdForceFieldHelpers

    mp = rdForceFieldHelpers.MMFFGetMoleculeProperties(mol)
    if mp is None:
        return False
    ff = rdForceFieldHelpers.MMFFGetMoleculeForceField(mol, mp)
    if ff is None:
        return False
    for q, t in zip(quartets, targets):
        ff.MMFFAddTorsionConstraint(
            int(q[0]), int(q[1]), int(q[2]), int(q[3]), False, float(t), float(t), float(force)
        )
    if position_constraints:
        ring_atoms = ring_atoms or set()
        for a in mol.GetAtoms():
            i = a.GetIdx()
            if i in ring_atoms:
                ff.MMFFAddPositionConstraint(i, ring_pos_tol, ring_pos_force)
            else:
                ff.MMFFAddPositionConstraint(i, 0.05, 200)
    rounds = max_rounds
    while ff.Minimize(maxIts=1000) and rounds > 0:
        rounds -= 1
    return True


# --------------------------------------------------------------------------
# (a) RDKit sequential
# --------------------------------------------------------------------------


class RdkitSequential:
    """ETKDG embed -> SetDihedralDeg per torsion -> MMFF with torsion constraints."""

    name = "rdkit_seq"

    def __init__(
        self,
        system: BenchSystem,
        seed: int = 0,
        order: Optional[Sequence[int]] = None,
        rotamer: Optional[int] = None,
        v1_position_constraints: bool = False,
        mmff: bool = True,
        tol_deg: float = 1.0,
    ):
        self.system = system
        self.quartets = [tuple(int(i) for i in q) for q in system.dihedral_indices]
        self.seed = int(seed)
        self.order = list(order) if order is not None else list(range(len(self.quartets)))
        self.rotamer = rotamer
        self.v1_position_constraints = bool(v1_position_constraints)
        self.mmff = bool(mmff)
        self.tol_deg = float(tol_deg)
        self._template = system.mol(embed_seed=None, mmff=False)
        self._ring_atoms = {a.GetIdx() for a in self._template.GetAtoms() if a.IsInRing()}
        self._ring_driven = any(_is_ring_bond(self._template, q) for q in self.quartets)

    def __call__(self, target: Sequence[float], anchors: Optional[List[Anchor]] = None) -> GenResult:
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolTransforms

        t0 = time.time()
        res = GenResult()
        mol = Chem.AddHs(Chem.MolFromSmiles(self.system.smiles))
        ps = AllChem.ETKDGv3()
        ps.randomSeed = self.seed
        if AllChem.EmbedMolecule(mol, ps) != 0:
            res.reason = "embed_failed"
            res.wall_time = time.time() - t0
            return res
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        conf = mol.GetConformer()

        # optional non-driven rotamer preset -> genuinely different start
        if self.rotamer is not None and self.system.rotamer_values:
            vals = self.system.rotamer_values[self.rotamer % len(self.system.rotamer_values)]
            for q, v in zip(self.system.rotamer_torsions, vals):
                try:
                    rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in q], float(v))
                except Exception:
                    pass

        n_ring_skipped = 0
        for k in self.order:
            q = self.quartets[k]
            if _is_ring_bond(mol, q):
                # v1's ring path: SetDihedralDeg refuses ring bonds, so skip it
                # and let MMFFAddTorsionConstraint do the work below.
                n_ring_skipped += 1
                continue
            try:
                rdMolTransforms.SetDihedralDeg(conf, *q, float(target[k]))
            except Exception as exc:
                res.reason = f"set_dihedral_failed:{type(exc).__name__}"
                res.wall_time = time.time() - t0
                return res

        P_set = conf.GetPositions()
        res.angles_after_set = dihedrals_deg(P_set, self.quartets)
        res.max_err_after_set = max_angle_error(res.angles_after_set, target)
        res.meta["n_ring_skipped"] = n_ring_skipped

        if self.mmff:
            okff = _mmff_restrained_minimize(
                mol, self.quartets, target,
                position_constraints=self.v1_position_constraints or self._ring_driven,
                ring_atoms=self._ring_atoms if self._ring_driven else set(),
            )
            if not okff:
                res.reason = "mmff_setup_failed"
                res.wall_time = time.time() - t0
                return res

        P = mol.GetConformer().GetPositions()
        res.positions = P
        res.angles = dihedrals_deg(P, self.quartets)
        res.max_err = max_angle_error(res.angles, target)
        res.ok = res.max_err <= self.tol_deg
        if not res.ok:
            res.reason = "gen_target_not_reached"
        res.wall_time = time.time() - t0
        return res


# --------------------------------------------------------------------------
# (b) warm start
# --------------------------------------------------------------------------


class WarmStart:
    """Drive from the nearest already-optimized point to the target."""

    def __init__(
        self,
        system: BenchSystem,
        minimizer,                      # RestrainedMinimizer with zero_driven=False
        mode: str = "mm",               # mm | rdkit | ase_a4
        max_step_deg: float = 15.0,
        neighbour_rank: int = 0,        # 0 = nearest, 1 = second nearest, ...
        tol_deg: float = 1.0,
    ):
        self.system = system
        self.quartets = [tuple(int(i) for i in q) for q in system.dihedral_indices]
        self.minimizer = minimizer
        self.mode = mode
        self.max_step_deg = float(max_step_deg)
        self.neighbour_rank = int(neighbour_rank)
        self.tol_deg = float(tol_deg)
        self._template = system.mol(embed_seed=0xC0FFEE, mmff=True)
        self._ring_driven = any(_is_ring_bond(self._template, q) for q in self.quartets)
        self._numbers = [a.GetAtomicNum() for a in self._template.GetAtoms()]
        self._symbols = [a.GetSymbol() for a in self._template.GetAtoms()]

    @property
    def name(self) -> str:
        return f"warm_{self.mode}"

    def _pick(self, target, anchors: List[Anchor]) -> Anchor:
        order = sorted(anchors, key=lambda a: periodic_distance(a.angles, target))
        return order[min(self.neighbour_rank, len(order) - 1)]

    def __call__(self, target: Sequence[float], anchors: Optional[List[Anchor]] = None) -> GenResult:
        t0 = time.time()
        res = GenResult()
        if not anchors:
            res.reason = "no_anchor"
            res.wall_time = time.time() - t0
            return res
        anc = self._pick(target, anchors)
        res.start_distance = periodic_distance(anc.angles, target)

        if self.mode == "mm":
            try:
                P, ang, nsteps = self.minimizer.drive(
                    anc.positions, anc.angles, target, max_step_deg=self.max_step_deg
                )
            except Exception as exc:  # pragma: no cover
                res.reason = f"drive_failed:{type(exc).__name__}"
                res.wall_time = time.time() - t0
                return res
        else:
            P, ang, nsteps = self._twist_then_minimize(anc, target)
            if P is None:
                res.reason = ang  # error string
                res.wall_time = time.time() - t0
                return res

        res.positions = P
        res.angles = tuple(ang)
        res.max_err = max_angle_error(res.angles, target)
        res.n_twist_steps = nsteps
        res.ok = res.max_err <= self.tol_deg
        if not res.ok:
            res.reason = "gen_target_not_reached"
        res.wall_time = time.time() - t0
        return res

    # explicit-rotation variants -----------------------------------------
    def _twist_then_minimize(self, anc: Anchor, target):
        from rdkit import Chem
        from rdkit.Chem import rdMolTransforms

        start = np.asarray(anc.angles, float)
        delta = np.asarray(wrap_deg(np.asarray(target, float) - start), float)
        n_steps = int(max(1, math.ceil(float(np.max(np.abs(delta))) / self.max_step_deg)))
        P = np.asarray(anc.positions, float).copy()

        mol = Chem.Mol(self._template)
        for s in range(1, n_steps + 1):
            inter = wrap_deg(start + delta * (s / n_steps))
            if self.mode == "rdkit":
                conf = _set_conformer(mol, P)
                for k, q in enumerate(self.quartets):
                    if _is_ring_bond(mol, q):
                        continue      # cannot be set rigidly; restraint handles it
                    try:
                        rdMolTransforms.SetDihedralDeg(conf, *q, float(inter[k]))
                    except Exception as exc:
                        return None, f"set_dihedral_failed:{type(exc).__name__}", s
                P = conf.GetPositions()
            elif self.mode == "ase_a4":
                from ase import Atoms

                at = Atoms(symbols=self._symbols, positions=P)
                for k, q in enumerate(self.quartets):
                    # v1-dev as written: no mask -> ASE moves ONLY atom q[3]
                    at.set_dihedral(int(q[0]), int(q[1]), int(q[2]), int(q[3]), float(inter[k]))
                P = at.get_positions()
            else:
                raise ValueError(f"unknown twist mode {self.mode!r}")

            tol = 0.5 if s < n_steps else self.minimizer.tolerance
            iters = 500 if s < n_steps else self.minimizer.max_iterations
            r = self.minimizer.minimize(P, inter, tolerance=tol, max_iterations=iters,
                                        tol_deg=180.0)
            if r.positions is None:
                return None, "mm_step_failed", s
            P = r.positions
        return P, list(dihedrals_deg(P, self.quartets)), n_steps


# --------------------------------------------------------------------------
# (c) multi-start
# --------------------------------------------------------------------------


class MultiStart:
    """Run a list of generators at the same target; the caller keeps the lowest
    reference energy.  Returns every attempt, which is also exactly the data the
    hysteresis measurement needs."""

    def __init__(self, generators: Sequence[Callable], name: str = "multistart"):
        self.generators = list(generators)
        self.name = name

    def __call__(self, target, anchors=None) -> List[GenResult]:
        return [g(target, anchors) for g in self.generators]
