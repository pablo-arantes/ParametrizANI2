#!/usr/bin/env python
"""
Pre-audit item 4: v1-style **relaxed** 1-D torsion scans.

Why this exists
---------------
``benchmarks/validation/joint_vs_separate.py`` builds its "``d`` separate 1-D
fits" by **slicing the d-dimensional ground-truth grid**: ``scan_indices``
keeps the nodes whose *other* ``d-1`` angles sit at a chosen value
(``np.isclose``), so every other torsion is **pinned at an arbitrary fixed
angle** for the whole scan.

That is not what anyone fitting torsions one at a time does, and it is not
what ParametrizANI v1 does.  v1 restrains **one** torsion and lets the rest of
the molecule relax.  A fixed slice is therefore a strawman: it charges the
separate approach for a choice ("hold the other torsions at -165 deg") that no
practitioner would make.

This module produces the honest comparator: for each driven torsion ``q`` and
each angle on the same 1-D grid the slice-based scan used, a constrained
reference optimization and a restrained MM minimization with **only ``q``
restrained**.

Fairness choices, all deliberate and all recorded
-------------------------------------------------
1. **Multi-start.** Each scan point is computed from ``n_starts`` independent
   ETKDGv3 conformers (default 4), matching how the ground-truth grids are
   built.  Comparing a multi-start joint fit against single-start separate
   scans would be the mirror image of the strawman this module exists to fix.
   **Every start is stored**, so the selection rule ("lowest ``E_ref``" by
   default) is a post-processing choice that can be changed without
   recomputing anything.
2. **The separate approach gets its best shot, not an average one.** Every
   start has the other ``d-1`` torsions pre-set to the slice through the
   **global ANI-2x minimum** of the ground-truth grid before ``q`` is twisted
   and the geometry relaxed, i.e. the scan begins in the global-minimum basin
   -- what a careful person doing this by hand would do.  The other torsions
   are then free.
3. **Same ``E_MM`` reference as the grid.** ``zeroing="atom_indices"``
   reproduces the grid's own zeroing (every proper torsion on a driven central
   *index* bond), so the fitted series from a relaxed scan is additively
   combinable with the grid's ``E_MM`` and the comparison isolates *which
   points you sample*, not which force field you sampled them on.
   :func:`check_consistency` measures that this holds, on the grid's own
   nodes, before any scan is generated.
4. **Same backend settings as the grid**: ANI-2x, ``LBFGS``, ``fmax = 0.01``
   eV/A, 500 steps, ``angle_tol_deg = 1.0``; OpenMM ``k = 1000`` kJ/mol,
   ``tolerance = 0.001`` kJ/mol/nm, restraint energy subtracted.

Everything goes through the documented package API
(:class:`parametrizani2.reference.ReferenceOptimizer`,
:class:`parametrizani2.mm.RestrainedMinimizer`) rather than a bespoke
reimplementation; the topology is built by the ground-truth generator's own
:func:`benchmarks.ground_truth.generate.build_topology`.

    # does our rebuilt topology reproduce the grid's own E_MM / E_ref?
    python benchmarks/validation/relaxed_scans.py --molecule butanol --check-only

    # generate the scans
    python benchmarks/validation/relaxed_scans.py --molecule butanol \
        --n-starts 4 --workers 3 \
        --json reports/data/relaxed_scans_butanol.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.generate import (  # noqa: E402
    GRIDS,
    build_topology,
    torsion_instances,
)
from benchmarks.validation.linearity import (  # noqa: E402
    DEFAULT_E_MM_FIELD,
    E_MM_ZEROING,
    grid_identity,
    load_grid,
)

logger = logging.getLogger("relaxed_scans")

__all__ = [
    "REFERENCE_KW",
    "MM_KW",
    "ZEROING_CHOICES",
    "mm_kw",
    "minimum_slice",
    "scan_angles",
    "slice_template_molblock",
    "ScanWorker",
    "V1ChainWorker",
    "check_consistency",
    "generate",
    "generate_v1_chain",
    "select_starts",
    "SELECTION_RULES",
]

#: Reference-side settings that reproduce the ground-truth grids
#: (``meta["reference"]``): ANI-2x, ASE ``LBFGS``, ``fmax`` 0.01 eV/A, 500
#: steps, 1 deg angle tolerance.  ``check_structure`` is off because no
#: ``MoleculeContext`` is carried here; the angle tolerance is the acceptance
#: test, as in the grid.
REFERENCE_KW: Dict[str, Any] = {
    "backend": "ani2x",
    "optimizer": "LBFGS",
    "fmax": 0.01,
    "steps": 500,
    "angle_tol_deg": 1.0,
    "check_structure": False,
    "n_threads": 1,
}

#: MM-side settings that reproduce the grids (``meta["mm"]``).
#:
#: ``zeroing`` is a **parameter**, not a constant, because which ``E_MM`` the
#: scan is on has to match which ``E_MM`` the grid is scored against:
#: ``"atom_indices"`` reproduces the grids as originally built, while
#: ``"atom_types"`` is what ``mm.py`` ships (DESIGN 6.1).  On 1-butanol the
#: two differ by ~0.1 kcal/mol centred RMS -- comparable to the full-grid
#: floor -- so pairing them wrongly would bias the comparison.  Index-level
#: zeroing cannot satisfy the DESIGN 6.1 invariant, which is why the mismatch
#: is demoted to a warning for that choice only.
MM_KW: Dict[str, Any] = {
    "zeroing": "atom_indices",
    "on_zeroing_mismatch": "warn",
    "check_structure": False,
    "angle_tol_deg": 10.0,
    "force_constant_kj": 1000.0,
    "tolerance_kj_nm": 0.001,
    "platform": "CPU",
    "cpu_threads": 1,
}

#: ``zeroing`` values and the stored grid ``E_MM`` each one pairs with.
ZEROING_CHOICES: Tuple[str, ...] = ("atom_indices", "atom_types")


def mm_kw(zeroing: str = "atom_indices") -> Dict[str, Any]:
    """:data:`MM_KW` with the requested zeroing, validated."""
    if zeroing not in ZEROING_CHOICES:
        raise ValueError(
            f"zeroing must be one of {ZEROING_CHOICES}, got {zeroing!r}"
        )
    out = dict(MM_KW)
    out["zeroing"] = zeroing
    # type-level zeroing IS the invariant, so a mismatch there is a real bug
    out["on_zeroing_mismatch"] = "warn" if zeroing == "atom_indices" else "raise"
    return out


# --------------------------------------------------------------------------
# where the scans are taken
# --------------------------------------------------------------------------


def minimum_slice(gt) -> List[float]:
    """The grid node with the lowest ``E_ref``: the global ANI-2x minimum.

    The same slice ``joint_vs_separate.compare`` calls ``minimum_slice``, so
    the fixed-slice and relaxed versions are taken through the same point and
    differ *only* in whether the other torsions are pinned.
    """
    usable = np.flatnonzero(gt.mask())
    best = usable[int(np.argmin(np.asarray(gt.e_ref)[usable]))]
    return [float(x) for x in np.asarray(gt.target, dtype=float)[best]]


def scan_angles(gt) -> List[float]:
    """The 1-D grid of angles, i.e. the grid's own nodes in one dimension."""
    target = np.asarray(gt.target, dtype=float)
    return sorted(set(float(x) for x in np.round(target[:, 0], 6)))


def slice_template_molblock(
    molblock: str, dihedrals: Sequence[Sequence[int]], slice_at: Sequence[float],
    embed_seed: Optional[int] = None,
) -> str:
    """A template conformer with every driven dihedral set to ``slice_at``.

    ``embed_seed`` of ``None`` reuses the molblock's own conformer (start 0);
    an integer re-embeds with that ETKDGv3 seed, which is how the independent
    multi-start replicas are produced.  In both cases an unrestrained MMFF94
    minimization precedes the twist, and the twist itself is a plain
    ``SetDihedralDeg`` -- the relaxation of the *other* torsions happens later,
    with only the scanned torsion restrained.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms

    mol = Chem.MolFromMolBlock(molblock, removeHs=False)
    if mol is None:
        raise RuntimeError("could not rebuild the molecule from its molblock")
    if embed_seed is not None:
        mol = Chem.Mol(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = int(embed_seed)
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise RuntimeError(f"ETKDG embedding failed for seed {embed_seed}")
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    conf = mol.GetConformer()
    for quad, ang in zip(dihedrals, slice_at):
        rdMolTransforms.SetDihedralDeg(
            conf, *[int(i) for i in quad], float(ang)
        )
    return Chem.MolToMolBlock(mol)


# --------------------------------------------------------------------------
# one scan point, one start
# --------------------------------------------------------------------------


class ScanWorker:
    """Picklable worker: one relaxed scan point per call.

    Restrains **only** the scanned torsion on both sides.  The other ``d-1``
    driven torsions are measured, not held -- that is the whole point of a
    relaxed scan -- and come back in ``angles_all``.
    """

    def __init__(
        self,
        name: str,
        numbers: Sequence[int],
        prmtop: str,
        dihedrals: Sequence[Sequence[int]],
        instances: Sequence[Sequence[int]],
        atom_types: Sequence[str],
        templates: Sequence[str],
        zeroing: str = "atom_indices",
        mmff_force_constant: float = 1.0e4,
        mmff_max_iters: int = 1000,
        mmff_tol_deg: float = 1.0,
    ) -> None:
        self.name = name
        self.numbers = tuple(int(z) for z in numbers)
        self.prmtop = str(prmtop)
        self.dihedrals = tuple(tuple(int(i) for i in q) for q in dihedrals)
        self.instances = tuple(tuple(int(i) for i in q) for q in instances)
        self.atom_types = tuple(str(t) for t in atom_types)
        self.templates = tuple(str(t) for t in templates)
        self.zeroing = str(zeroing)
        self.mmff_force_constant = float(mmff_force_constant)
        self.mmff_max_iters = int(mmff_max_iters)
        self.mmff_tol_deg = float(mmff_tol_deg)
        self._ref: Dict[int, Any] = {}
        self._mm: Dict[int, Any] = {}

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_ref"] = {}
        state["_mm"] = {}
        return state

    # -- engines, built on first use in the worker process ---------------

    def _reference(self, dim: int):
        if dim not in self._ref:
            from parametrizani2.reference import ReferenceOptimizer

            self._ref[dim] = ReferenceOptimizer(
                dihedrals=[self.dihedrals[dim]],
                numbers=self.numbers,
                instances=self.instances,
                **REFERENCE_KW,
            )
        return self._ref[dim]

    def _minimizer(self, dim: int):
        """MM minimizer restraining only ``dim``, but zeroing **all** ``d``.

        The restraint set and the zeroing set are independent: the restraint
        is what makes this a 1-D scan, the zeroing is what makes the fitted
        series combinable with the grid's ``E_MM``.  ``zero_dihedrals``
        therefore stays the full driven set.
        """
        if dim not in self._mm:
            from parametrizani2.mm import RestrainedMinimizer

            # zeroing='atom_indices' cannot satisfy the DESIGN 6.1 type-level
            # invariant and says so on every build.  That is deliberate and
            # documented in MM_KW; silence the repeat in the worker.
            logging.getLogger("parametrizani2.mm").setLevel(logging.ERROR)
            mmin = RestrainedMinimizer(
                self.prmtop,
                dihedrals=[self.dihedrals[dim]],
                instances=self.instances,
                atom_types=self.atom_types,
                **mm_kw(self.zeroing),
            )
            self._mm[dim] = mmin
        return self._mm[dim]

    # -- geometry --------------------------------------------------------

    def _geometry(self, dim: int, angle: float, start: int) -> np.ndarray:
        """Twist torsion ``dim`` to ``angle``; MMFF-relax with only it held."""
        from benchmarks.ground_truth.generate import RDKitGeometrySource

        src = RDKitGeometrySource(
            self.templates[start],
            (self.dihedrals[dim],),
            tol_deg=self.mmff_tol_deg,
            force_constant=self.mmff_force_constant,
            max_iters=self.mmff_max_iters,
        )
        return src.geometry_at((float(angle),))

    # -- the call --------------------------------------------------------

    def __call__(self, job) -> Dict[str, Any]:
        from parametrizani2.topology import measure_dihedrals

        dim, angle, start = int(job[0]), float(job[1]), int(job[2])
        t0 = time.time()
        rec: Dict[str, Any] = {
            "dim": dim, "angle": angle, "start": start,
            "ok": False, "reason": "", "e_ref": None, "e_mm": None,
            "e_mm_restraint": None,
            "angles_all_ref": None, "angles_all_mm": None,
            "angles_instances_ref": None, "angles_instances_mm": None,
        }
        try:
            P0 = self._geometry(dim, angle, start)
        except Exception as exc:  # noqa: BLE001 - recorded as data
            rec["reason"] = f"geometry:{type(exc).__name__}: {exc}"
            rec["wall_s"] = time.time() - t0
            return rec

        ref = self._reference(dim).run([angle], P0)
        if not ref.ok:
            rec["reason"] = f"reference:{ref.reason}"
            rec["wall_s"] = time.time() - t0
            return rec
        mmr = self._minimizer(dim).run([angle], P0)
        if not mmr.ok:
            rec["reason"] = f"mm:{mmr.reason}"
            rec["wall_s"] = time.time() - t0
            return rec

        quartets = [tuple(int(i) for i in q) for q in self.dihedrals]
        rec.update(
            ok=True,
            e_ref=float(ref.e_ref),
            e_mm=float(mmr.e_mm),
            e_mm_restraint=float(mmr.e_restraint),
            angles_all_ref=[
                float(x) for x in measure_dihedrals(
                    np.asarray(ref.positions, dtype=float), quartets
                )
            ],
            angles_all_mm=[
                float(x) for x in measure_dihedrals(
                    np.asarray(mmr.positions, dtype=float), quartets
                )
            ],
            angles_instances_ref=[
                float(ref.angles_instances[i])
                for i in range(len(self.instances))
            ],
            angles_instances_mm=[
                float(mmr.angles_instances[i])
                for i in range(len(self.instances))
            ],
            n_steps_ref=int(ref.n_steps),
            angle_err_ref=float(ref.max_err),
            angle_err_mm=float(mmr.max_err),
        )
        rec["wall_s"] = time.time() - t0
        return rec


class V1ChainWorker(ScanWorker):
    """v1's actual 1-D scan protocol: a **sequential warm-start chain**.

    ``parametrizani/conformer_gen.py`` walks the requested angles in order on
    one conformer that it mutates in place, so each angle starts from the
    previous angle's geometry; at every step it does
    ``SetDihedralDeg`` on the one driven torsion, then an MMFF minimization
    with ``MMFFAddTorsionConstraint`` on that torsion **and**
    ``MMFFAddPositionConstraint(idx, 0.05, 200)`` on every atom
    (:data:`parametrizani2.conformers.V1_POSITION_CONSTRAINT`).  The reference
    step is then ``parametrizani/reference_energy.py``'s
    ``_apply_dihedral_constraint``: ``FixInternals`` on that one torsion,
    everything else free -- its own docstring says "the dihedral must be kept
    fixed while all other degrees of freedom are relaxed".

    One call therefore produces a **whole scan**, not one point: the chain is
    sequential by construction and cannot be parallelized within a dimension.
    The ANI and MM steps go through the same
    :class:`~parametrizani2.reference.ReferenceOptimizer` and
    :class:`~parametrizani2.mm.RestrainedMinimizer` as every other variant, so
    only the geometry source differs.
    """

    def __call__(self, job) -> List[Dict[str, Any]]:  # type: ignore[override]
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolTransforms

        from parametrizani2.conformers import V1_POSITION_CONSTRAINT
        from parametrizani2.topology import measure_dihedrals
        from parametrizani2.types import wrap_deg

        dim, angles = int(job[0]), [float(a) for a in job[1]]
        quad = [int(i) for i in self.dihedrals[dim]]
        tol, force = V1_POSITION_CONSTRAINT

        mol = Chem.MolFromMolBlock(self.templates[0], removeHs=False)
        if mol is None:
            raise RuntimeError("could not rebuild the molecule from its molblock")
        conf = mol.GetConformer()
        quartets = [tuple(int(i) for i in q) for q in self.dihedrals]

        out: List[Dict[str, Any]] = []
        for angle in angles:
            t0 = time.time()
            rec: Dict[str, Any] = {
                "dim": dim, "angle": angle, "start": 0,
                "ok": False, "reason": "",
            }
            try:
                # --- v1's geometry step, on the mutated-in-place conformer ---
                rdMolTransforms.SetDihedralDeg(conf, *quad, float(angle))
                props = AllChem.MMFFGetMoleculeProperties(mol)
                if props is None:
                    raise RuntimeError("MMFF typing failed")
                ff = AllChem.MMFFGetMoleculeForceField(mol, props)
                ff.MMFFAddTorsionConstraint(
                    *quad, False, float(angle), float(angle),
                    float(self.mmff_force_constant),
                )
                for idx in range(mol.GetNumAtoms()):
                    ff.MMFFAddPositionConstraint(int(idx), float(tol), float(force))
                ff.Minimize(maxIts=int(self.mmff_max_iters))
                P0 = np.asarray(conf.GetPositions(), dtype=float)
                err = float(abs(wrap_deg(
                    rdMolTransforms.GetDihedralDeg(conf, *quad) - float(angle)
                )))
                if err > self.mmff_tol_deg:
                    raise RuntimeError(
                        f"MMFF torsion restraint held only to {err:.2f} deg"
                    )
            except Exception as exc:  # noqa: BLE001 - recorded as data
                rec["reason"] = f"geometry:{type(exc).__name__}: {exc}"
                rec["wall_s"] = time.time() - t0
                out.append(rec)
                continue

            ref = self._reference(dim).run([angle], P0)
            if not ref.ok:
                rec["reason"] = f"reference:{ref.reason}"
                rec["wall_s"] = time.time() - t0
                out.append(rec)
                continue
            mmr = self._minimizer(dim).run([angle], P0)
            if not mmr.ok:
                rec["reason"] = f"mm:{mmr.reason}"
                rec["wall_s"] = time.time() - t0
                out.append(rec)
                continue
            rec.update(
                ok=True,
                e_ref=float(ref.e_ref),
                e_mm=float(mmr.e_mm),
                e_mm_restraint=float(mmr.e_restraint),
                angles_all_ref=[
                    float(x) for x in measure_dihedrals(
                        np.asarray(ref.positions, dtype=float), quartets
                    )
                ],
                angles_all_mm=[
                    float(x) for x in measure_dihedrals(
                        np.asarray(mmr.positions, dtype=float), quartets
                    )
                ],
                angles_instances_ref=[
                    float(ref.angles_instances[i])
                    for i in range(len(self.instances))
                ],
                angles_instances_mm=[
                    float(mmr.angles_instances[i])
                    for i in range(len(self.instances))
                ],
                n_steps_ref=int(ref.n_steps),
                angle_err_ref=float(ref.max_err),
                angle_err_mm=float(mmr.max_err),
                mmff_angle_err_deg=err,
            )
            rec["wall_s"] = time.time() - t0
            out.append(rec)
        return out


class _NodeWorker(ScanWorker):
    """Same engines, but holding **all** ``d`` torsions: the grid's own job.

    Used only by :func:`check_consistency`, to re-compute grid nodes with the
    rebuilt topology and settings and compare against the stored numbers.
    """

    def _reference(self, dim: int):
        if "all" not in self._ref:
            from parametrizani2.reference import ReferenceOptimizer

            self._ref["all"] = ReferenceOptimizer(
                dihedrals=self.dihedrals, numbers=self.numbers,
                instances=self.instances, **REFERENCE_KW,
            )
        return self._ref["all"]

    def _minimizer(self, dim: int):
        if "all" not in self._mm:
            from parametrizani2.mm import RestrainedMinimizer

            logging.getLogger("parametrizani2.mm").setLevel(logging.ERROR)
            self._mm["all"] = RestrainedMinimizer(
                self.prmtop, dihedrals=self.dihedrals,
                instances=self.instances, atom_types=self.atom_types,
                **mm_kw(self.zeroing),
            )
        return self._mm["all"]

    def _geometry(self, dim, angle, start):
        from benchmarks.ground_truth.generate import RDKitGeometrySource

        src = RDKitGeometrySource(
            self.templates[start], self.dihedrals, tol_deg=self.mmff_tol_deg,
            force_constant=self.mmff_force_constant,
            max_iters=self.mmff_max_iters,
        )
        return src.geometry_at(tuple(float(a) for a in angle))

    def __call__(self, job) -> Dict[str, Any]:
        target = tuple(float(a) for a in job[1])
        t0 = time.time()
        rec: Dict[str, Any] = {"target": list(target), "ok": False, "reason": ""}
        try:
            P0 = self._geometry(0, target, int(job[2]))
        except Exception as exc:  # noqa: BLE001
            rec["reason"] = f"geometry:{type(exc).__name__}: {exc}"
            return rec
        ref = self._reference(0).run(list(target), P0)
        mmr = self._minimizer(0).run(list(target), P0)
        rec.update(
            ok=bool(ref.ok and mmr.ok),
            reason=("" if ref.ok else f"reference:{ref.reason}")
                   or ("" if mmr.ok else f"mm:{mmr.reason}"),
            e_ref=float(ref.e_ref) if np.isfinite(ref.e_ref) else None,
            e_mm=float(mmr.e_mm) if np.isfinite(mmr.e_mm) else None,
            wall_s=time.time() - t0,
        )
        return rec


# --------------------------------------------------------------------------
# is the rebuilt topology the grid's topology?
# --------------------------------------------------------------------------


def _require_matching_e_mm(zeroing: str, e_mm_field: str) -> None:
    """Refuse to pair a scan-side zeroing with the wrong grid ``E_MM``."""
    want = E_MM_ZEROING.get(e_mm_field)
    if want is None:
        raise ValueError(
            f"e_mm_field={e_mm_field!r} has no declared zeroing; add it to "
            "benchmarks.validation.linearity.E_MM_ZEROING so the pairing is "
            "recorded rather than assumed"
        )
    if want != zeroing:
        raise ValueError(
            f"grid field {e_mm_field!r} is {want} zeroing but the scans were "
            f"asked for {zeroing!r}.  The fitted series would be referenced "
            "to a different force field than the surface it is scored on "
            "(~0.1 kcal/mol on 1-butanol, comparable to the full-grid floor)."
        )


def _topology(name: str, work_root: Optional[str] = None) -> Tuple[Any, Dict]:
    spec = GRIDS[name]
    work = os.path.join(
        work_root or os.path.join(REPO, "benchmarks", "validation", "work"), name
    )
    info = build_topology(spec, work)
    return spec, info


def check_consistency(
    name: str,
    n_nodes: int = 12,
    root: Optional[str] = None,
    work_root: Optional[str] = None,
    workers: int = 3,
    seed: int = 20260101,
    zeroing: str = "atom_indices",
    e_mm_field: str = DEFAULT_E_MM_FIELD,
) -> Dict[str, Any]:
    """Re-compute ``n_nodes`` grid nodes and compare with the stored numbers.

    The relaxed scans are only comparable with the grid if the rebuilt
    topology and settings put ``E_MM`` on the *same* surface the grid's
    ``E_MM`` is on.  This measures that, as a mean-centred RMS over the
    sampled nodes (an additive constant is not physics; DESIGN 3.3), and it is
    reported whatever it comes out as.

    ``zeroing`` and ``e_mm_field`` must describe the **same** ``E_MM``; they
    are checked against :data:`benchmarks.validation.linearity.E_MM_ZEROING`
    and a mismatch raises rather than silently comparing two force fields.
    """
    _require_matching_e_mm(zeroing, e_mm_field)
    spec, info = _topology(name, work_root)
    gt = load_grid(name, root=root, e_mm_field=e_mm_field)
    atom_types_match = list(info["atom_types"]) == list(gt.meta["atom_types"])
    instances = torsion_instances(info["molblock"], spec.dihedrals)
    inst_match = [list(q) for q in instances] == [list(q) for q in gt.meta["instances"]]

    usable = np.flatnonzero(gt.mask())
    pick = np.random.default_rng(seed).choice(
        usable, size=min(n_nodes, usable.size), replace=False
    )
    pick = np.sort(pick)
    target = np.asarray(gt.target, dtype=float)

    worker = _NodeWorker(
        name, info["numbers"], info["prmtop"], spec.dihedrals, instances,
        info["atom_types"], (info["molblock"],), zeroing=zeroing,
    )
    jobs = [(0, tuple(target[i]), 0) for i in pick]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            recs = list(pool.map(worker, jobs))
    else:
        recs = [worker(j) for j in jobs]

    def _cmp(key: str) -> Dict[str, Any]:
        stored, got = [], []
        for i, rec in zip(pick, recs):
            if not rec.get("ok") or rec.get(key) is None:
                continue
            s = float(np.asarray(gt.arrays[key])[i])
            if not np.isfinite(s):
                continue
            stored.append(s)
            got.append(float(rec[key]))
        if len(stored) < 2:
            return {"n": len(stored), "rms_centred": None, "max_abs_centred": None,
                    "mean_offset": None}
        a = np.array(stored) - np.mean(stored)
        b = np.array(got) - np.mean(got)
        return {
            "n": len(stored),
            "rms_centred": float(np.sqrt(np.mean((a - b) ** 2))),
            "max_abs_centred": float(np.max(np.abs(a - b))),
            "mean_offset": float(np.mean(np.array(got) - np.array(stored))),
        }

    return {
        "molecule": name,
        "grid": grid_identity(name, root, e_mm_field),
        "zeroing": zeroing,
        "e_mm_field": e_mm_field,
        "n_nodes_checked": int(len(pick)),
        "node_indices": [int(i) for i in pick],
        "atom_types_match": bool(atom_types_match),
        "atom_types_rebuilt": list(info["atom_types"]),
        "atom_types_grid": list(gt.meta["atom_types"]),
        "instance_list_match": bool(inst_match),
        "n_ok": int(sum(1 for r in recs if r.get("ok"))),
        "e_mm": _cmp("e_mm"),
        "e_ref": _cmp("e_ref"),
        "reference_settings": dict(REFERENCE_KW),
        "mm_settings": mm_kw(zeroing),
        "note": "mean-centred RMS between the recomputed and stored energies "
                "over the sampled nodes; relative energies only (DESIGN 3.3)",
    }


# --------------------------------------------------------------------------
# generation
# --------------------------------------------------------------------------


def generate(
    name: str,
    n_starts: int = 4,
    root: Optional[str] = None,
    work_root: Optional[str] = None,
    workers: int = 3,
    embed_seed_base: int = 0xF00D,
    slice_at: Optional[Sequence[float]] = None,
    zeroing: str = "atom_indices",
    e_mm_field: str = DEFAULT_E_MM_FIELD,
) -> Dict[str, Any]:
    """Relaxed 1-D scans of every driven torsion, ``n_starts`` starts each."""
    _require_matching_e_mm(zeroing, e_mm_field)
    spec, info = _topology(name, work_root)
    gt = load_grid(name, root=root, e_mm_field=e_mm_field)
    instances = torsion_instances(info["molblock"], spec.dihedrals)
    origin = list(slice_at) if slice_at is not None else minimum_slice(gt)
    angles = scan_angles(gt)

    # start 0 reuses the grid's own ETKDG seed; 1..n-1 are independent
    templates = [
        slice_template_molblock(
            info["molblock"], spec.dihedrals, origin,
            embed_seed=None if s == 0 else embed_seed_base + 1000 * (s + 1),
        )
        for s in range(int(n_starts))
    ]

    worker = ScanWorker(
        name, info["numbers"], info["prmtop"], spec.dihedrals, instances,
        info["atom_types"], templates, zeroing=zeroing,
    )
    jobs = [
        (dim, ang, s)
        for dim in range(spec.d)
        for ang in angles
        for s in range(int(n_starts))
    ]
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            recs = list(pool.map(worker, jobs, chunksize=1))
    else:
        recs = [worker(j) for j in jobs]
    wall = time.time() - t0

    n_ok = sum(1 for r in recs if r["ok"])
    reasons: Dict[str, int] = {}
    for r in recs:
        if not r["ok"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    return {
        "molecule": name,
        "d": int(spec.d),
        "grid": grid_identity(name, root, e_mm_field),
        "zeroing": zeroing,
        "e_mm_field": e_mm_field,
        "env": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "dihedrals": [list(q) for q in spec.dihedrals],
        "dihedral_labels": list(spec.labels),
        "instances": [list(q) for q in instances],
        "atom_types": list(info["atom_types"]),
        "numbers": list(info["numbers"]),
        "grid_step_deg": float(spec.step_deg),
        "scan_angles": list(angles),
        "n_starts": int(n_starts),
        "embed_seed_base": int(embed_seed_base),
        "slice_origin": origin,
        "slice_origin_note": "the other d-1 torsions are PRE-SET here and "
                             "then left free; this is the global ANI-2x "
                             "minimum of the ground-truth grid",
        "reference_settings": dict(REFERENCE_KW),
        "mm_settings": mm_kw(zeroing),
        "selection_rule_default": "lowest e_ref among the ok starts",
        "n_points": len(recs),
        "n_ok": int(n_ok),
        "failure_reasons": reasons,
        "wall_s": float(wall),
        "n_reference_optimizations": len(recs),
        "records": recs,
    }


#: Start-selection rules.  See :func:`select_starts`.
SELECTION_RULES: Tuple[str, ...] = ("lowest_e_ref", "first", "in_basin")


def generate_v1_chain(
    name: str,
    root: Optional[str] = None,
    work_root: Optional[str] = None,
    workers: int = 3,
    slice_at: Optional[Sequence[float]] = None,
    zeroing: str = "atom_indices",
    e_mm_field: str = DEFAULT_E_MM_FIELD,
) -> Dict[str, Any]:
    """v1's protocol verbatim: one sequential warm-start chain per torsion.

    Single-start by construction (a chain has one start), so the output has
    ``n_starts = 1`` and every record has ``start = 0``.  The chain begins at
    the slice through the global ANI-2x minimum, so this is v1's protocol
    given the best starting conformer -- again the separate approach's best
    shot rather than an average one.
    """
    _require_matching_e_mm(zeroing, e_mm_field)
    spec, info = _topology(name, work_root)
    gt = load_grid(name, root=root, e_mm_field=e_mm_field)
    instances = torsion_instances(info["molblock"], spec.dihedrals)
    origin = list(slice_at) if slice_at is not None else minimum_slice(gt)
    angles = scan_angles(gt)
    template = slice_template_molblock(
        info["molblock"], spec.dihedrals, origin, embed_seed=None
    )

    worker = V1ChainWorker(
        name, info["numbers"], info["prmtop"], spec.dihedrals, instances,
        info["atom_types"], (template,), zeroing=zeroing,
    )
    # the chain is sequential within a dimension; the d dimensions are not
    jobs = [(dim, angles) for dim in range(spec.d)]
    t0 = time.time()
    if workers > 1 and spec.d > 1:
        with ProcessPoolExecutor(max_workers=min(int(workers), spec.d)) as pool:
            chains = list(pool.map(worker, jobs))
    else:
        chains = [worker(j) for j in jobs]
    recs = [r for chain in chains for r in chain]
    wall = time.time() - t0

    reasons: Dict[str, int] = {}
    for r in recs:
        if not r["ok"]:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    return {
        "molecule": name,
        "d": int(spec.d),
        "scan_mode": "v1-warm-start-chain",
        "grid": grid_identity(name, root, e_mm_field),
        "zeroing": zeroing,
        "e_mm_field": e_mm_field,
        "env": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "dihedrals": [list(q) for q in spec.dihedrals],
        "dihedral_labels": list(spec.labels),
        "instances": [list(q) for q in instances],
        "atom_types": list(info["atom_types"]),
        "numbers": list(info["numbers"]),
        "grid_step_deg": float(spec.step_deg),
        "scan_angles": list(angles),
        "n_starts": 1,
        "embed_seed_base": 0xF00D,
        "slice_origin": origin,
        "slice_origin_note": "the chain starts at the global ANI-2x minimum "
                             "slice; each later angle starts from the "
                             "previous angle's MMFF geometry, as v1 does",
        "reference_settings": dict(REFERENCE_KW),
        "mm_settings": mm_kw(zeroing),
        "v1_position_constraint": [0.05, 200.0],
        "selection_rule_default": "first (a chain has one start)",
        "n_points": len(recs),
        "n_ok": int(sum(1 for r in recs if r["ok"])),
        "failure_reasons": reasons,
        "wall_s": float(wall),
        "n_reference_optimizations": len(recs),
        "records": recs,
    }


def select_starts(
    scans: Dict[str, Any], rule: str = "lowest_e_ref", max_starts: Optional[int] = None
) -> Dict[Tuple[int, float], Dict[str, Any]]:
    """Collapse the multi-start records to one point per ``(dim, angle)``.

    ``rule``

    ``lowest_e_ref`` (default)
        the start whose constrained ANI-2x energy is lowest -- the best
        estimate of the true constrained minimum, and what a multi-start
        ground-truth *grid* means.  On a **relaxed** scan it has a cost the
        grid does not have: the global constrained minimum may sit in a
        different basin of the *unrestrained* torsions, so the profile stops
        being a function of the scanned angle alone and acquires a step.  On
        1-butanol this happens at exactly one of the 48 scan points.
    ``first``
        start 0 only: the single-start behaviour, kept so the effect of
        multi-starting can be isolated.
    ``in_basin``
        the start whose **unscanned** torsions stay closest to the slice
        origin.  This is what a warm-started 1-D scan does and what keeps the
        profile smooth, so it is the separate approach's best shot at a
        fittable curve while still being multi-start.

    ``max_starts`` truncates the pool, so the same records answer "what would
    2 starts have given?" without recomputation.
    """
    if rule not in SELECTION_RULES:
        raise ValueError(
            f"unknown selection rule {rule!r}; expected one of {SELECTION_RULES}"
        )
    pools: Dict[Tuple[int, float], List[Dict[str, Any]]] = {}
    for rec in scans["records"]:
        if not rec["ok"]:
            continue
        if max_starts is not None and int(rec["start"]) >= int(max_starts):
            continue
        if rule == "first" and int(rec["start"]) != 0:
            continue
        pools.setdefault((int(rec["dim"]), float(rec["angle"])), []).append(rec)

    origin = np.asarray(scans["slice_origin"], dtype=float)

    def _drift(rec: Dict[str, Any]) -> float:
        """Largest departure of an *unscanned* torsion from the origin."""
        from parametrizani2.types import wrap_deg

        got = np.asarray(rec["angles_all_mm"], dtype=float)
        keep = [j for j in range(got.size) if j != int(rec["dim"])]
        if not keep:
            return 0.0
        return float(np.max(np.abs(wrap_deg(got[keep] - origin[keep]))))

    key_fn = _drift if rule == "in_basin" else (lambda r: float(r["e_ref"]))
    out: Dict[Tuple[int, float], Dict[str, Any]] = {}
    for key, pool in pools.items():
        out[key] = min(pool, key=key_fn)
    return out


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--root", default=None,
                    help="directory holding <name>_grid.npz (the only grid knob)")
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--check-nodes", type=int, default=12)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--v1-chain", action="store_true",
                    help="generate v1's sequential warm-start chain instead "
                         "of the independent multi-start scans")
    ap.add_argument("--zeroing", default="atom_indices",
                    choices=list(ZEROING_CHOICES),
                    help="which torsions E_MM zeroes. 'atom_indices' is the "
                         "grids' original E_MM, 'atom_types' is what mm.py "
                         "ships; must match --e-mm-field")
    ap.add_argument("--e-mm-field", default=DEFAULT_E_MM_FIELD,
                    help="the grid's E_MM array these scans will be compared "
                         "against; checked against --zeroing")
    ap.add_argument("--json", default=None)
    ap.add_argument("--check-json", default=None)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.ERROR)

    if not args.skip_check:
        chk = check_consistency(
            args.molecule, n_nodes=args.check_nodes, root=args.root,
            work_root=args.work_root, workers=args.workers,
            zeroing=args.zeroing, e_mm_field=args.e_mm_field,
        )
        print(
            f"topology consistency, {args.molecule}: "
            f"atom types match={chk['atom_types_match']}, "
            f"instance list match={chk['instance_list_match']}, "
            f"{chk['n_ok']}/{chk['n_nodes_checked']} nodes recomputed\n"
            f"  E_MM  vs stored: RMS(centred) "
            f"{chk['e_mm']['rms_centred']}, max {chk['e_mm']['max_abs_centred']}, "
            f"mean offset {chk['e_mm']['mean_offset']}\n"
            f"  E_ref vs stored: RMS(centred) "
            f"{chk['e_ref']['rms_centred']}, max {chk['e_ref']['max_abs_centred']}, "
            f"mean offset {chk['e_ref']['mean_offset']}"
        )
        if args.check_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.check_json)),
                        exist_ok=True)
            with open(args.check_json, "w") as fh:
                json.dump(chk, fh, indent=2)
            print(f"wrote {args.check_json}")
        if args.check_only:
            return 0

    if args.v1_chain:
        res = generate_v1_chain(
            args.molecule, root=args.root, work_root=args.work_root,
            workers=args.workers, zeroing=args.zeroing,
            e_mm_field=args.e_mm_field,
        )
    else:
        res = generate(
            args.molecule, n_starts=args.n_starts, root=args.root,
            work_root=args.work_root, workers=args.workers,
            zeroing=args.zeroing, e_mm_field=args.e_mm_field,
        )
    res["command"] = " ".join(
        [os.path.relpath(os.path.abspath(__file__), REPO)] + list(sys.argv[1:])
    )
    print(
        f"relaxed scans ({res.get('scan_mode', 'independent multi-start')}), "
        f"{res['molecule']} (d={res['d']}): "
        f"{res['n_ok']}/{res['n_points']} ok "
        f"({len(res['scan_angles'])} angles x {res['d']} torsions x "
        f"{res['n_starts']} starts) in {res['wall_s']:.0f} s"
    )
    if res["failure_reasons"]:
        for k, v in sorted(res["failure_reasons"].items(), key=lambda kv: -kv[1]):
            print(f"  {v:5d}  {k}")
    sel = select_starts(res)
    print(f"  distinct scan points after start selection: {len(sel)}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
