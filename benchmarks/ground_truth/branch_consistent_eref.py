#!/usr/bin/env python
"""Make the reference side and the GAFF2 baseline branch-consistent.

This is the fourth change to the floors. ``branch_consistent_emm.py`` made
every grid's ``E_MM`` the lowest restrained MM minimum at its node.
``benchmarks/validation/reference_branch_check.py`` then measured the same
defect on the reference side:

- acetanilide had 91 of 144 nodes improvable, up to 5.49 kcal/mol;
- 1-butanol had 305 of 576, up to 0.128.

This script applies the fix to both remaining surfaces of every grid.

``--side ref``
    ``E_ref`` at a node becomes the **lowest constrained ANI-2x minimum**
    found from these starts:

    - the node's own ``geom_ref``;
    - its ``geom_mm``;
    - the ``geom_ref`` of every grid neighbour, using the periodic lattice
      adjacency of ``mm_mode_butane.grid_neighbours``.

    Jacobi sweeps run to a fixed point. The protocol is the grid's own
    ``ReferenceOptimizer`` with the settings in ``meta["reference"]``, on CPU
    in float64. Each start is first placed exactly on target by
    ``SetDihedralDeg``. All of this is exactly the machinery of
    ``reference_branch_check.py``.

    ``FixInternals`` holds the driven angles exactly, so the objective is
    ``E_ref`` itself. A node is replaced only where the best start beats the
    committed value by more than ``IMPROVE_TOL_KCAL["ref"]``, which is 0.01.
    The tolerance is wider than the MM side's 1e-3 for a measured reason.
    ANI-2x is converged only to ``fmax`` = 0.01 eV/A, so two starts that fall
    into the *same* basin stop up to about 0.008 kcal/mol apart. On butane,
    which has no non-driven rotamer and so no branch to change, a 1e-3
    tolerance "improves" 25 of 36 nodes by 0.0010–0.0084. Doing so takes the
    e_ref mirror violation from 7.7e-7 to 3.0e-4. Those updates are
    convergence spread, not branch content. Each record keeps the sweep-1
    counts at every threshold from 1e-4 to 5 kcal/mol.

``--side gaff2``
    ``E_GAFF2``, the default-GAFF2 baseline, gets **the same multi-start
    policy as** ``E_MM``. It is the same restrained minimisation with the
    GAFF2 torsions left intact:

    - for the three development grids, ``generate.OpenMMEngine`` in its
      ``"default"`` mode;
    - for the four unseen grids, ``mm.RestrainedMinimizer(zero_driven=False)``,
      as ``benchmarks/unseen/export_grid.py`` built it.

    Both use k = 1000 kJ/mol on the CPU platform. The selection is the lowest
    restrained objective (``E_GAFF2`` + restraint penalty) among candidates
    within ``ANGLE_TOL_DEG``. The starts contain exactly ``E_MM``'s: the node's
    ``geom_mm``, its ``geom_ref`` and every grid neighbour's ``geom_mm``. To
    these sweep 0 adds the superseded pre-branch-fix ``geom_mm``. That is what
    the unseen grids' column was computed from, and it was ``E_MM``'s own seed
    in the third change. The sweeps after it add every neighbour's GAFF2
    geometry, to a fixed point. Production's ``mm_starts="all_available"``
    applies the same rule per point: ``E_GAFF2`` comes from exactly ``E_MM``'s
    starts, with the lowest restrained objective.

    The grids never stored a GAFF2 geometry, so there is no state to seed
    neighbours from until one exists. Sweep 0 therefore takes the lowest of
    each node's own starts and **replaces the whole column**. The Jacobi
    sweeps that follow move a node only by more than ``IMPROVE_TOL_KCAL["gaff2"]``
    (1e-3, as on the MM side: OpenMM is converged to 1e-3 kJ/mol/nm).
    The record counts the nodes that end above the committed value, which can
    only happen where that value came from a start the grid did not keep (the
    development grids' generator geometry). The geometry is now stored as
    ``geom_gaff2`` in ``<name>_geoms.npz``, so the fixed point can be
    re-checked.

Writing
-------
``--write`` replaces the side's arrays. Before it does, the whole superseded
side is copied to ``superseded/pre_eref_fix/<name>_{ref,gaff2}_side.npz``. The
pre-branch-fix MM side stays where it was, in ``superseded/pre_branch_fix/``.
Everything else in the grid stays byte for byte.

**Order matters.** ``geom_ref`` seeds the MM side, so after ``--side ref
--write`` the MM sweep must be re-run to its fixed point, followed by the
type-level sidecars, and only then ``--side gaff2``:

    OMP_NUM_THREADS=1 python benchmarks/ground_truth/branch_consistent_eref.py \\
        --side ref --molecule all --workers 10 --write
    OMP_NUM_THREADS=1 python benchmarks/ground_truth/branch_consistent_emm.py \\
        --molecule all --workers 10 --write --superseded-tag pre_eref_fix \\
        --out reports/data/branch_consistent_emm_after_eref.json
    OMP_NUM_THREADS=1 python benchmarks/ground_truth/type_level_emm.py \\
        --molecule all --workers 8
    OMP_NUM_THREADS=1 python benchmarks/ground_truth/branch_consistent_eref.py \\
        --side gaff2 --molecule all --workers 10 --write

Everything runs on the CPU with one thread per worker. ANI-2x runs in
float64, and OpenMM contexts are pinned to the CPU platform and asserted.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.branch_consistent_emm import (  # noqa: E402
    ALL_GRIDS,
    ANGLE_TOL_DEG,
    PLATFORM,
    _assert_cpu,
    _dev_grids,
    _pin_platform,
    _stats,
    _unseen_grids,
    grid_root,
)

logger = logging.getLogger("branch_consistent_eref")

#: as on the MM side
IMPROVE_TOL_KCAL = {"ref": 1e-2, "gaff2": 1e-3}

#: where the superseded reference and GAFF2 sides are kept
SUPERSEDED_DIR = os.path.join(HERE, "superseded", "pre_eref_fix")
PRE_BRANCH_DIR = os.path.join(HERE, "superseded", "pre_branch_fix")

DEFAULT_OUT = {
    "ref": os.path.join(REPO, "reports", "data", "branch_consistent_eref.json"),
    "gaff2": os.path.join(REPO, "reports", "data", "branch_consistent_gaff2.json"),
}

REF_KEYS = ("e_ref", "angles_ref", "angles_instances_ref", "ref_steps",
            "ref_fmax_reached", "ref_angle_error_deg")
GAFF2_KEYS = ("e_gaff2", "e_gaff2_restraint", "angles_gaff2", "gaff2_angle_error_deg")


def _loader_root(name: str) -> Optional[str]:
    return None if name in _dev_grids() else grid_root(name)


# ==========================================================================
# the two surfaces
# ==========================================================================


class RefSurface:
    """The grid's own constrained ANI-2x protocol (reference_branch_check)."""

    def __init__(self, name: str) -> None:
        from benchmarks.validation.reference_branch_check import _Worker

        self.w = _Worker(name)

    def minimize(self, target, start) -> Dict[str, Any]:
        try:
            P = self.w.place(start, target)
            res = self.w.opt.run(target, P, use_cache=False)
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
        if not res.ok or not math.isfinite(res.e_ref):
            return {"ok": False, "reason": str(res.reason) or "not ok"}
        n_inst = len(self.w.opt.instances) if hasattr(self.w.opt, "instances") else 0
        inst = [float(res.angles_instances.get(j, np.nan)) for j in range(n_inst)]
        return {
            "ok": True, "reason": "",
            "objective": float(res.e_ref), "e_ref": float(res.e_ref),
            "positions": np.asarray(res.positions, dtype=float),
            "angles": [float(x) for x in res.angles],
            "angles_instances": inst,
            "n_steps": int(res.n_steps),
            "fmax_reached": float(res.fmax_reached),
            "max_err": float(res.max_err),
        }


class Gaff2Surface:
    """The grid's own default-GAFF2 restrained minimisation, on the CPU."""

    def __init__(self, name: str) -> None:
        from benchmarks.ground_truth.loader import load_ground_truth, prmtop_path

        _pin_platform()
        gt = load_ground_truth(name, root=_loader_root(name))
        self.dihedrals = tuple(tuple(int(i) for i in q) for q in gt.meta["dihedrals"])
        self.instances = tuple(tuple(int(i) for i in q) for q in gt.meta["instances"])
        self.kind = "index" if name in _dev_grids() else "mmpy"
        if self.kind == "index":
            from benchmarks.ground_truth.generate import OpenMMEngine

            self.engine = OpenMMEngine(prmtop_path=prmtop_path(name),
                                       dihedrals=self.dihedrals,
                                       instances=self.instances)
            _assert_cpu(self.engine._build()["default"][0].context)
        else:
            from parametrizani2.conformers import MoleculeContext
            from parametrizani2.mm import MMSettings, RestrainedMinimizer
            from parametrizani2.topology import (
                build_torsion_inventory,
                read_mol2,
                resolve_dihedral_specs,
            )
            from parametrizani2.types import DihedralSpec

            from benchmarks.unseen.molecules import MOLECULES, TEMPLATE_SEED

            mol = MOLECULES[name]
            ctx = MoleculeContext.from_smiles(mol.smiles, mol.dihedrals, mol.labels,
                                              random_seed=TEMPLATE_SEED)
            topo = read_mol2(os.path.join(HERE, "topology", f"{name}.mol2"))
            specs = resolve_dihedral_specs(
                topo, [DihedralSpec(indices=tuple(q), name=str(lab))
                       for q, lab in zip(mol.dihedrals, mol.labels)])
            inventory = build_torsion_inventory(topo, specs)
            # export_grid._Gaff2Worker: zero_driven=False, no structure check
            self.engine = RestrainedMinimizer(
                prmtop_path(name), inventory=inventory, ctx=ctx,
                dihedrals=self.dihedrals, instances=self.instances,
                zero_driven=False,
                settings=MMSettings(platform=PLATFORM, cpu_threads=1,
                                    check_structure=False),
            )
            _assert_cpu(self.engine.simulation.context)

    def minimize(self, target, start) -> Dict[str, Any]:
        from parametrizani2.types import wrap_deg

        try:
            if self.kind == "index":
                from ase import Atoms

                e, pen, pos = self.engine._minimize("default", target, start)
                atoms = Atoms(numbers=[1] * len(pos), positions=pos)
                angles = [float(wrap_deg(atoms.get_dihedral(*[int(i) for i in q])))
                          for q in self.dihedrals]
                err = float(np.max(np.abs(wrap_deg(
                    np.asarray(angles) - np.asarray(target, float)))))
                reason = ""
                if not (math.isfinite(e) and math.isfinite(pen)):
                    reason = "non-finite MM energy"
                elif err > ANGLE_TOL_DEG:
                    reason = f"restrained minimum sits {err:.2f} deg from the target"
            else:
                res = self.engine.run(np.asarray(target, float), np.asarray(start, float))
                e, pen, pos = float(res.e_mm), float(res.e_restraint), res.positions
                angles = [float(x) for x in res.angles]
                err = float(res.max_err)
                reason = "" if res.ok else (res.reason or "not ok")
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
        if reason:
            return {"ok": False, "reason": reason}
        return {"ok": True, "reason": "", "objective": float(e) + float(pen),
                "e_gaff2": float(e), "e_restraint": float(pen),
                "positions": np.asarray(pos, dtype=float), "angles": angles,
                "angle_error_deg": err}


_W: Any = None


def _init(name: str, side: str) -> None:
    global _W
    _pin_platform()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    logging.basicConfig(level=logging.ERROR)
    logging.getLogger("parametrizani2").setLevel(logging.CRITICAL)
    import warnings

    warnings.filterwarnings("ignore")
    if side == "ref":
        import torch

        torch.set_num_threads(1)
        _W = RefSurface(name)
    else:
        _W = Gaff2Surface(name)


def _task(t):
    i, lab, target, start = t
    return i, lab, _W.minimize(target, start)


# ==========================================================================
# the fixed point
# ==========================================================================


def _pre_branch_geom_mm(name: str, n: int) -> Optional[np.ndarray]:
    path = os.path.join(PRE_BRANCH_DIR, f"{name}_mm_side.npz")
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=True) as z:
        g = np.asarray(z["geom_mm"])
    return g if g.shape[0] == n else None


def fixed_point(name: str, side: str, workers: int = 10,
                improve_tol: Optional[float] = None, max_sweeps: int = 100,
                limit: Optional[int] = None) -> Dict[str, Any]:
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.ground_truth.surface_checks import as_cube, grid_index, mirror_symmetry
    from benchmarks.validation.mm_mode_butane import grid_neighbours

    _pin_platform()
    if improve_tol is None:
        improve_tol = IMPROVE_TOL_KCAL[side]
    t_all = time.time()
    gt = load_ground_truth(name, root=_loader_root(name), with_geometries=True)
    n = gt.n_points
    a = gt.arrays
    usable = gt.mask().copy()
    if limit is not None:
        usable[int(limit):] = False
    targets = np.asarray(a["target"], dtype=float)
    gref = np.asarray(gt.geometries["geom_ref"])
    gmm = np.asarray(gt.geometries["geom_mm"])
    info, neigh = grid_neighbours(gt)
    natoms = gref.shape[1]

    if side == "ref":
        own = {"self": gref, "mm": gmm}
        stored_obj = np.asarray(a["e_ref"], dtype=float).copy()
        geom = np.array(gref, dtype=np.float32, copy=True)
        have_geom = np.ones(n, dtype=bool)
    else:
        pre = _pre_branch_geom_mm(name, n)
        own = {"mm": gmm, "ref": gref}
        if pre is not None:
            differs = np.any(np.abs(np.asarray(pre, float) - np.asarray(gmm, float)) > 0, axis=(1, 2))
            own["pre_branch_mm"] = np.where(differs[:, None, None], pre, np.nan)
        stored_obj = (np.asarray(a["e_gaff2"], dtype=float)
                      + np.asarray(a["e_gaff2_restraint"], dtype=float))
        geom = np.full((n, natoms, 3), np.nan, dtype=np.float32)
        have_geom = np.zeros(n, dtype=bool)
    # E_MM's own starts include every grid neighbour's geom_mm; sweep 0 of the
    # GAFF2 side starts from all of them too, so its seed set contains E_MM's
    own_nb = ({f"mm_{lab}": nb for lab, nb in neigh.items()}
              if side == "gaff2" else {})
    labels = tuple(own) + tuple(own_nb) + tuple(neigh)
    obj = np.full(n, np.inf) if side == "gaff2" else stored_obj.copy()
    best: Dict[int, Dict[str, Any]] = {}
    won = np.array([""] * n, dtype=object)
    changed_sweep = np.full(n, -1, dtype=int)
    sweeps: List[Dict[str, Any]] = []
    s1: Dict[int, Dict[str, Dict[str, Any]]] = {}

    import multiprocessing as mp

    pool = (mp.get_context("spawn").Pool(int(workers), initializer=_init,
                                         initargs=(name, side))
            if workers > 1 else None)
    if pool is None:
        _init(name, side)
    changed_last = np.zeros(n, dtype=bool)
    first = 0 if side == "gaff2" else 1
    try:
        for s in range(first, max_sweeps + 1):
            t0 = time.time()
            tasks = []
            for i in np.flatnonzero(usable):
                tgt = tuple(float(x) for x in targets[i])
                if s == first:
                    for lab, arr in own.items():
                        if np.all(np.isfinite(arr[i])):
                            tasks.append((int(i), lab, tgt, np.asarray(arr[i], float)))
                    for lab, nb in own_nb.items():
                        j = int(nb[i])
                        if usable[j] and np.all(np.isfinite(gmm[j])):
                            tasks.append((int(i), lab, tgt, np.asarray(gmm[j], float)))
                if s >= 1:
                    for lab, nb in neigh.items():
                        j = int(nb[i])
                        if usable[j] and have_geom[j] and (s == 1 or changed_last[j]):
                            tasks.append((int(i), lab, tgt, np.asarray(geom[j], float)))
            if not tasks:
                break
            results = (pool.map(_task, tasks, chunksize=1) if pool is not None
                       else [_task(t) for t in tasks])
            by: Dict[int, Dict[str, Dict[str, Any]]] = {}
            for i, lab, r in results:
                by.setdefault(i, {})[lab] = r
            if s == 1 or (s == 0):
                for i, c in by.items():
                    s1.setdefault(i, {}).update(
                        {lab: {k: v for k, v in r.items() if k not in ("positions",)}
                         for lab, r in c.items()})
            updates = {}
            for i, c in by.items():
                good = sorted(((r["objective"], labels.index(lab), lab, r)
                               for lab, r in c.items() if r.get("ok")),
                              key=lambda g: (g[0], g[1]))
                if not good:
                    continue
                if s == 0 or good[0][0] < obj[i] - improve_tol:
                    updates[i] = good[0]
            changed_last = np.zeros(n, dtype=bool)
            for i, (o, _k, lab, r) in updates.items():
                obj[i] = o
                best[i] = {k: v for k, v in r.items()}
                geom[i] = np.asarray(r["positions"], dtype=np.float32)
                have_geom[i] = True
                won[i] = lab
                changed_sweep[i] = s
                changed_last[i] = True
            sweeps.append({"sweep": s, "n_optimisations": len(tasks),
                           "n_failed": int(sum(1 for _i, _l, r in results if not r.get("ok"))),
                           "n_updated": len(updates), "wall_time_s": time.time() - t0})
            logger.info("%s %s sweep %d: %d optimisations, %d nodes updated, %.0f s",
                        name, side, s, len(tasks), len(updates), time.time() - t0)
            if s >= 1 and not updates:
                break
        else:
            raise RuntimeError(f"{name}: no fixed point within {max_sweeps} sweeps")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # what moved, against the committed value
    fin = np.isfinite(obj) & usable
    gain = np.where(fin, stored_obj - obj, np.nan)
    if side == "ref":
        moved = changed_sweep > 0
    else:
        moved = fin & (np.abs(gain) > improve_tol)
    lower = moved & (gain > 0)
    higher = moved & (gain < 0)

    # the control: the start the committed value was computed from, where the
    # grid kept it -- the node's own geom_ref (reference side), or the
    # pre-branch-fix geom_mm the unseen grids' GAFF2 column started from.  The
    # development grids' GAFF2 start (the generator's geometry) was never stored.
    noise = []
    for i, c in s1.items():
        if side == "ref":
            ctrl = c.get("self")
        elif name in _unseen_grids():
            ctrl = c.get("pre_branch_mm", c.get("mm"))
        else:
            ctrl = None
        if ctrl and ctrl.get("ok"):
            noise.append(ctrl["objective"] - stored_obj[i])
    # stored minus the best sweep-1 candidate, per node, at several thresholds:
    # where the branch content separates from convergence spread
    per_node_s1 = {}
    for i, c in s1.items():
        good = [r["objective"] for r in c.values() if r.get("ok")]
        if good and np.isfinite(stored_obj[i]):
            per_node_s1[i] = float(stored_obj[i] - min(good))
    sens = {f"{t:g}": int(sum(1 for v in per_node_s1.values() if v > t))
            for t in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.5, 1.0, 2.0, 5.0)}

    # did the moved nodes change basin?  Kabsch RMSD old -> new geometry and the
    # largest change of any non-driven rotamer dihedral
    from benchmarks.ground_truth.branch_consistent_emm import _kabsch_rmsd, _nondriven
    from parametrizani2.topology import measure_dihedrals

    nondriven = _nondriven(gt)
    old_g = (np.asarray(gref, float) if side == "ref"
             else np.asarray(own.get("pre_branch_mm", gmm), float))
    rmsd = np.full(n, np.nan)
    rot = np.full(n, np.nan)
    for i in np.flatnonzero(moved):
        o = old_g[i] if np.all(np.isfinite(old_g[i])) else np.asarray(gmm[i], float)
        rmsd[i] = _kabsch_rmsd(np.asarray(geom[i], float), o)
        if nondriven:
            dd = np.asarray(measure_dihedrals(np.asarray(geom[i], float), nondriven)) - \
                np.asarray(measure_dihedrals(o, nondriven))
            rot[i] = float(np.max(np.abs((dd + 180.0) % 360.0 - 180.0)))

    reasons: Dict[str, int] = {}
    for c in s1.values():
        for r in c.values():
            if not r.get("ok"):
                key = str(r.get("reason", "")).split(":")[0][:60]
                reasons[key] = reasons.get(key, 0) + 1

    idx = grid_index(gt)
    col = "e_ref" if side == "ref" else "e_gaff2"
    after_arrays = dict(gt.arrays)
    new_col = np.asarray(a[col], dtype=float).copy()
    for i, r in best.items():
        new_col[i] = r["e_ref"] if side == "ref" else r["e_gaff2"]
    after_arrays[col] = new_col
    from dataclasses import replace as _replace

    after = _replace(gt, arrays=after_arrays)
    mirror = {f"{col}_before": mirror_symmetry(as_cube(gt, col, idx)),
              f"{col}_after": mirror_symmetry(as_cube(after, col, idx))}
    if side == "ref":
        mirror["delta_before"] = mirror_symmetry(as_cube(gt, "delta", idx))
        mirror["delta_after"] = mirror_symmetry(as_cube(after, "delta", idx))
    baseline = None
    if side == "gaff2":
        baseline = {"before": float(gt.gaff2_baseline_rmse()),
                    "after": float(after.gaff2_baseline_rmse())}

    out: Dict[str, Any] = {
        "molecule": name, "side": side, "d": int(gt.d), "n_nodes": int(n),
        "n_usable": int(usable.sum()), "grid": info, "start_labels": list(labels),
        "improve_tol_kcal": float(improve_tol),
        "protocol": (self_protocol(gt) if side == "ref" else
                     ("generate.OpenMMEngine default (index-level, GAFF2 intact)"
                      if name in _dev_grids() else
                      "parametrizani2.mm.RestrainedMinimizer zero_driven=False, "
                      "check_structure=False")),
        "platform": "torch CPU float64" if side == "ref" else PLATFORM,
        "selection": ("lowest constrained E_ref" if side == "ref" else
                      "lowest restrained objective (E_GAFF2 + restraint penalty) "
                      f"within {ANGLE_TOL_DEG} deg"),
        "sweeps": sweeps, "n_sweeps": len(sweeps),
        "n_optimisations": int(sum(s["n_optimisations"] for s in sweeps)),
        "wall_time_s": time.time() - t_all,
        "n_moved": int(moved.sum()),
        "n_lower": int(lower.sum()), "n_higher": int(higher.sum()),
        "improvement": _stats(gain[lower]),
        "rise_where_higher": _stats(-gain[higher]),
        "change_all_usable": _stats(gain[fin]),
        "n_without_any_ok_candidate": int(np.sum(usable & ~np.isfinite(obj))),
        "won_by": {lab: int(np.sum(won[moved] == lab)) for lab in labels},
        "sweep1": {
            "restart_noise_self_minus_stored": _stats(noise),
            "restart_noise_abs": _stats(np.abs(noise)) if noise else {"n": 0},
            "n_failed_candidates": int(sum(1 for c in s1.values() for r in c.values()
                                           if not r.get("ok"))),
            "failure_reasons": reasons,
            "stored_minus_best_found": _stats(list(per_node_s1.values())),
            "n_nodes_stored_minus_best_above": sens,
        },
        "nondriven_rotamers": [list(q) for q in nondriven],
        "moved_kabsch_rmsd_A": _stats(rmsd[moved]),
        "moved_max_rotamer_change_deg": _stats(rot[moved]),
        "n_moved_rotamer_change_over_60deg": int(np.sum(rot[moved] > 60.0)),
        "n_moved_kabsch_over_0p1A": int(np.sum(rmsd[moved] > 0.1)),
        "mirror_symmetry": mirror,
        "gaff2_baseline_rmse": baseline,
        "per_node": {
            "moved_indices": [int(i) for i in np.flatnonzero(moved)],
            "targets": [targets[i].tolist() for i in np.flatnonzero(moved)],
            "change": [float(gain[i]) for i in np.flatnonzero(moved)],
            "won_by": [str(won[i]) for i in np.flatnonzero(moved)],
            "sweep": [int(changed_sweep[i]) for i in np.flatnonzero(moved)],
            "kabsch_rmsd_A": [float(rmsd[i]) for i in np.flatnonzero(moved)],
            "max_rotamer_change_deg": [None if not np.isfinite(rot[i]) else float(rot[i])
                                       for i in np.flatnonzero(moved)],
        },
    }
    out["_state"] = {"best": best, "geom": geom, "moved": moved, "obj": obj}
    return out


def self_protocol(gt) -> Dict[str, Any]:
    from benchmarks.validation.reference_branch_check import protocol

    return protocol(gt)


# ==========================================================================
# the superseded grid, reconstructed
# ==========================================================================


def superseded_path(name: str, side: str, tag: str = "pre_eref_fix") -> str:
    """``superseded/<tag>/<name>_<side>_side.npz`` (side: ref, mm, gaff2)."""
    return os.path.join(HERE, "superseded", tag, f"{name}_{side}_side.npz")


#: the states a grid can be rebuilt in, newest first, and the commit each one
#: was committed at
STATES = {
    "pre_eref_fix": "e66aab1",    # after the MM branch fix, before this one
    "pre_branch_fix": "e941c86",  # as first committed (MM side single-start)
}


def load_superseded_state(name: str, tag: str = "pre_eref_fix",
                          zeroing: str = "index", with_geometries: bool = False):
    """A grid **exactly as it was** at an earlier state, rebuilt from its archives.

    ``tag="pre_eref_fix"`` is the grid at ``e66aab1``, after the MM-side branch
    fix and before the reference side, the MM re-run and ``E_GAFF2`` were made
    branch-consistent. The committed grid is loaded and every side the fourth
    floor change replaced is swapped back from ``superseded/pre_eref_fix/``:

    - the reference side, with ``geom_ref``;
    - the index-level MM side, with ``geom_mm``;
    - with ``zeroing="type"``, the type-level sidecar as it was;
    - the GAFF2 side.

    A side with no archive did not change on that grid.

    ``tag="pre_branch_fix"`` goes one step further back, to ``e941c86``. The
    MM side (index level, ``geom_mm`` and the type-level sidecar as it then
    was) is swapped again, this time from ``superseded/pre_branch_fix/``. The
    reference and GAFF2 sides are the ``pre_eref_fix`` ones, because the MM
    fix did not touch them.

    ``tests/test_branch_consistent_eref.py`` checks both states against the
    files in git at those commits, where git is available.
    """
    from dataclasses import replace as _replace

    from benchmarks.ground_truth.branch_consistent_emm import MM_KEYS
    from benchmarks.ground_truth.loader import load_ground_truth

    if tag not in STATES:
        raise ValueError(f"tag must be one of {sorted(STATES)}, got {tag!r}")
    gt = load_ground_truth(name, root=_loader_root(name), zeroing=zeroing,
                           with_geometries=with_geometries)
    arrays = dict(gt.arrays)
    geoms = dict(gt.geometries) if gt.geometries is not None else None
    ok = np.asarray(arrays["ok"], dtype=bool)

    def _read(side, t="pre_eref_fix"):
        path = superseded_path(name, side, t)
        if not os.path.exists(path):
            return None
        with np.load(path, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}

    def _swap_mm(mm):
        nonlocal ok
        if zeroing == "type":
            for k in ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm"):
                arrays[k] = mm[f"typelevel_{k}"]
            arrays["mm_angle_error_deg"] = mm["mm_angle_error_deg"]
            ok = np.asarray(mm["ok"], bool) & np.asarray(mm["typelevel_ok"], bool)
        else:
            for k in MM_KEYS:
                arrays[k] = mm[k]
            ok = np.asarray(mm["ok"], bool)
        if geoms is not None:
            geoms["geom_mm"] = mm["geom_mm"]

    ref = _read("ref")
    if ref is not None:
        for k in REF_KEYS:
            arrays[k] = ref[k]
        if geoms is not None:
            geoms["geom_ref"] = ref["geom_ref"]
    for t in (("pre_eref_fix", "pre_branch_fix") if tag == "pre_branch_fix"
              else ("pre_eref_fix",)):
        mm = _read("mm", t)
        if mm is not None:
            _swap_mm(mm)
    gaff2 = _read("gaff2")
    if gaff2 is not None:
        for k in GAFF2_KEYS:
            arrays[k] = gaff2[k]
    arrays["ok"] = ok
    meta = dict(gt.meta)
    meta["state"] = f"{tag} ({STATES[tag]}), rebuilt from superseded/"
    return _replace(gt, arrays=arrays, geometries=geoms, meta=meta)


def load_pre_eref_fix(name: str, zeroing: str = "index", with_geometries: bool = False):
    """:func:`load_superseded_state` at ``pre_eref_fix``."""
    return load_superseded_state(name, "pre_eref_fix", zeroing, with_geometries)


# ==========================================================================
# writing
# ==========================================================================


def write_grid(name: str, side: str, result: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    root = grid_root(name)
    st = result["_state"]
    best = st["best"]
    moved = np.asarray(st["moved"], dtype=bool)
    if side == "ref" and not moved.any():
        return {"written": False, "why": "no node improved"}
    table = os.path.join(root, f"{name}_grid.npz")
    geoms = os.path.join(root, f"{name}_geoms.npz")
    with np.load(table, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    with np.load(geoms, allow_pickle=True) as z:
        garrays = {k: z[k] for k in z.files}
    os.makedirs(SUPERSEDED_DIR, exist_ok=True)
    keep = os.path.join(SUPERSEDED_DIR, f"{name}_{side}_side.npz")
    if os.path.exists(keep) and not force:
        raise FileExistsError(f"{keep} exists; refusing to overwrite the superseded side")
    meta = json.loads(str(arrays["meta_json"].item()))
    keys = REF_KEYS if side == "ref" else GAFF2_KEYS
    extra = {"geom_ref": garrays["geom_ref"]} if side == "ref" else (
        {"geom_gaff2": garrays["geom_gaff2"]} if "geom_gaff2" in garrays else {})
    np.savez_compressed(
        keep, **{k: arrays[k] for k in keys}, **extra,
        ok=arrays["ok"], point_id=arrays["point_id"], target=arrays["target"],
        meta_json=np.array(json.dumps({
            "molecule": name,
            "what": f"the {side} side of this grid BEFORE the 2026-12-09 "
                    "branch-consistency fix of that side "
                    "(benchmarks/ground_truth/branch_consistent_eref.py)",
            "superseded_on": "2026-12-09",
        }), dtype=object),
    )
    n = len(arrays["point_id"])
    if side == "ref":
        rows = [i for i in np.flatnonzero(moved)]
        for i in rows:
            r = best[int(i)]
            arrays["e_ref"][i] = r["e_ref"]
            arrays["angles_ref"][i] = r["angles"]
            m = len(r["angles_instances"])
            arrays["angles_instances_ref"][i, :m] = r["angles_instances"]
            arrays["ref_steps"][i] = r["n_steps"]
            arrays["ref_fmax_reached"][i] = r["fmax_reached"]
            arrays["ref_angle_error_deg"][i] = r["max_err"]
        g = np.asarray(garrays["geom_ref"]).copy()
        for i in rows:
            g[i] = np.asarray(st["geom"][i], dtype=g.dtype)
        garrays["geom_ref"] = g
        meta["branch_consistent_eref"] = {
            "applied": "2026-12-09",
            "script": "benchmarks/ground_truth/branch_consistent_eref.py --side ref",
            "definition": "E_ref at a node is the LOWEST constrained ANI-2x minimum "
                          "found from the node's own geom_ref, its geom_mm and "
                          "every grid neighbour's geom_ref, swept to a fixed point; "
                          "nodes updated only where lower than the committed value "
                          "by more than improve_tol_kcal",
            "improve_tol_kcal": result["improve_tol_kcal"],
            "n_improved": int(moved.sum()), "n_sweeps": result["n_sweeps"],
            "improved_point_ids": [int(arrays["point_id"][i]) for i in rows],
            "superseded_ref_side": os.path.relpath(keep, REPO),
        }
    else:
        rows = sorted(best)
        for i in rows:
            r = best[int(i)]
            arrays["e_gaff2"][i] = r["e_gaff2"]
            arrays["e_gaff2_restraint"][i] = r["e_restraint"]
            arrays["angles_gaff2"][i] = r["angles"]
            arrays["gaff2_angle_error_deg"][i] = r["angle_error_deg"]
        g = np.asarray(st["geom"], dtype=np.float32)
        garrays["geom_gaff2"] = g
        meta["branch_consistent_gaff2"] = {
            "applied": "2026-12-09",
            "script": "benchmarks/ground_truth/branch_consistent_eref.py --side gaff2",
            "definition": "E_GAFF2 at a node is the LOWEST restrained default-GAFF2 "
                          "minimum (objective E_GAFF2 + penalty) found from "
                          "E_MM's starts (the node's geom_mm, its geom_ref and "
                          "every grid neighbour's geom_mm), the node's "
                          "pre-branch-fix geom_mm, and every grid neighbour's "
                          "GAFF2 geometry, swept to a fixed point -- the same "
                          "multi-start policy as E_MM; the "
                          "whole column was recomputed (sweep 0) and the GAFF2 "
                          "geometries are stored as geom_gaff2",
            "improve_tol_kcal": result["improve_tol_kcal"],
            "n_recomputed": len(rows), "n_moved_vs_committed": int(moved.sum()),
            "n_lower": result["n_lower"], "n_higher": result["n_higher"],
            "n_sweeps": result["n_sweeps"],
            "superseded_gaff2_side": os.path.relpath(keep, REPO),
        }
    mj = np.array(json.dumps(meta), dtype=object)
    arrays["meta_json"] = mj
    garrays["meta_json"] = mj
    np.savez_compressed(table, **arrays)
    np.savez_compressed(geoms, **garrays)
    return {"written": True, "superseded": os.path.relpath(keep, REPO),
            "n_rows_written": len(rows), "n": n}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", required=True, choices=("ref", "gaff2"))
    ap.add_argument("--molecule", default="all", choices=list(ALL_GRIDS) + ["all"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--improve-tol", type=float, default=None,
                    help="default: 0.01 for --side ref, 1e-3 for --side gaff2")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("parametrizani2").setLevel(logging.WARNING)
    out_path = args.out or DEFAULT_OUT[args.side]
    names = list(ALL_GRIDS) if args.molecule == "all" else [args.molecule]
    payload: Dict[str, Any] = {}
    if os.path.exists(out_path):
        with open(out_path) as fh:
            payload = json.load(fh)
    payload.update({
        "generated_by": "benchmarks/ground_truth/branch_consistent_eref.py",
        "side": args.side,
        "improve_tol_kcal": float(args.improve_tol if args.improve_tol is not None
                                  else IMPROVE_TOL_KCAL[args.side]),
    })
    payload.setdefault("grids", {})
    payload.setdefault("commands", {})
    for name in names:
        res = fixed_point(name, args.side, workers=args.workers,
                          improve_tol=args.improve_tol, limit=args.limit)
        if args.write:
            if args.limit is not None:
                raise SystemExit("--write with --limit would regenerate a partial grid")
            res["write"] = write_grid(name, args.side, res, force=args.force)
        res.pop("_state")
        payload["grids"][name] = res
        payload["commands"][name] = " ".join(
            ["python", "benchmarks/ground_truth/branch_consistent_eref.py"]
            + list(argv if argv is not None else sys.argv[1:]))
        logger.info("%s %s: %d moved (%d lower, %d higher) of %d in %d sweeps, %.0f s; "
                    "improvement %s", name, args.side, res["n_moved"], res["n_lower"],
                    res["n_higher"], res["n_usable"], res["n_sweeps"], res["wall_time_s"],
                    res["improvement"])
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as fh:
            json.dump(payload, fh, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
