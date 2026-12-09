#!/usr/bin/env python
"""Is the committed ``E_ref`` the lowest constrained minimum reachable from a neighbour?

    OMP_NUM_THREADS=1 python benchmarks/validation/reference_branch_check.py \
        --molecule acetanilide --workers 8

**Measurement only.  No grid, sidecar or published number is written.**

``benchmarks/ground_truth/branch_consistent_emm.py`` found that the MM side of
the grids was not branch-consistent and fixed it.  This is the same check on
the **reference** side, where nothing has been fixed: at every node the grid's
own constrained ANI-2x protocol (``ReferenceOptimizer`` with the settings
recorded in the grid's ``meta["reference"]`` -- optimizer, ``fmax``, step cap,
dtype, angle tolerance, structure checks) is run from

``self``     the node's own ``geom_ref`` (the control: it must come back to
             its own energy),
``mm``       the node's ``geom_mm``,
``prev_d<k>``/``next_d<k>``
             the ``geom_ref`` of the node one grid step away along each driven
             dihedral (the periodic lattice adjacency of
             ``mm_mode_butane.grid_neighbours``).

``FixInternals`` cannot drive a torsion -- ``ReferenceOptimizer`` refuses any
input more than 1 deg off target -- so every start is first put **exactly** on
the node's target by ``rdMolTransforms.SetDihedralDeg`` on each driven
dihedral, the rigid branch rotation the grid's own generator applies.  Every
other internal coordinate, and so the branch of every non-driven coordinate
(including which face of a ring points where), is the start's own.

As on the MM side, the comparison is the restrained objective -- here the
constrained ANI-2x energy, since ``FixInternals`` holds the angles exactly --
against the committed ``e_ref``; a node counts as improvable when the best
start is lower by more than ``--improve-tol``.  ``--sweeps`` > 1 repeats with
the improved geometries as seeds (Jacobi, as on the MM side) until nothing
improves; the committed data are never modified.

Audit item 1 (``audit/findings_C.md`` section 4.2) constructed one such error
by hand: acetanilide at ``(120, 120)`` (and its mirror ``(-120, -120)``) is
**5.4934 kcal/mol** above a constrained minimum reached by relabelling the
``(120, -60)`` geometry under the phenyl ring automorphism.  Whether this
neighbour-seeded check finds it is reported under ``audit_node``.

**Reading the counts.**  The ``self`` restart returns the committed energy to
~1e-7 kcal/mol (it is already converged, so the optimiser takes no step), but
a *different* start that falls into the same basin stops wherever ``fmax``
(0.01 eV/A) is first met, which is up to a few 1e-3 kcal/mol away.  So the
``--improve-tol`` of 1e-3 counts that convergence spread as well as genuine
branch errors: read ``n_nodes_stored_minus_best_above`` at 0.01 kcal/mol and
up for the branch content, not ``n_improved``.

CPU only (``torch.set_num_threads(1)`` per worker), float64, no GPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("reference_branch_check")

DEFAULT_OUT = os.path.join(REPO, "reports", "data", "reference_branch_check.json")

#: as on the MM side: an improvement must exceed this to count, kcal/mol
IMPROVE_TOL_KCAL = 1e-3

#: the node audit item 1 constructed by hand, and its mirror image
AUDIT_NODES = {"acetanilide": [(120.0, 120.0), (-120.0, -120.0)]}
AUDIT_ERROR_KCAL = 5.4934


def _root(name: str) -> Optional[str]:
    from benchmarks.ground_truth.generate import GRIDS

    if name in GRIDS:
        return None
    from benchmarks.unseen.molecules import UNSEEN_DIR

    return UNSEEN_DIR


def protocol(gt) -> Dict[str, Any]:
    """The grid's own reference protocol, from its ``meta["reference"]``."""
    ref = gt.meta["reference"]
    # "ase.optimize.BFGS (the shipped default; the project's own grids used
    # LBFGS, ...)" is BFGS: the class is the first token, not any substring
    optimizer = str(ref.get("optimizer", "")).split()[0].rsplit(".", 1)[-1]
    if optimizer not in ("BFGS", "LBFGS"):
        raise ValueError(f"{gt.name}: unrecognised reference optimizer {ref.get('optimizer')!r}")
    return dict(
        backend="ani2x",
        optimizer=optimizer,
        fmax=float(ref.get("fmax_eV_per_A", 0.01)),
        steps=int(ref.get("max_steps", 500)),
        dtype=str(ref.get("dtype", "float64")),
        n_threads=1,
        angle_tol_deg=float(ref.get("angle_tol_deg", 1.0)),
        check_structure=bool(ref.get("check_structure", True)),
        cache_size=0,
    )


class _Worker:
    def __init__(self, name: str) -> None:
        import torch

        from benchmarks.ground_truth.loader import load_ground_truth
        from parametrizani2.reference import ReferenceOptimizer, ReferenceSettings

        torch.set_num_threads(1)
        gt = load_ground_truth(name, root=_root(name))
        self.ctx = gt.molecule_context()
        self.dihedrals = [tuple(int(i) for i in q) for q in gt.meta["dihedrals"]]
        self.settings = protocol(gt)
        self.opt = ReferenceOptimizer(
            self.ctx,
            instances=[tuple(int(i) for i in q) for q in gt.meta["instances"]],
            settings=ReferenceSettings(**self.settings),
        )

    def place(self, start: np.ndarray, target: Sequence[float]) -> np.ndarray:
        """``start`` with every driven dihedral set exactly to ``target``."""
        from rdkit import Chem
        from rdkit.Chem import rdMolTransforms
        from rdkit.Geometry import Point3D

        mol = Chem.Mol(self.ctx.mol)
        conf = mol.GetConformer()
        P = np.asarray(start, dtype=float)
        for a in range(P.shape[0]):
            conf.SetAtomPosition(a, Point3D(*[float(x) for x in P[a]]))
        for _ in range(2):  # a second pass in case one rotation moved another
            for q, v in zip(self.dihedrals, target):
                rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in q], float(v))
        return np.asarray(conf.GetPositions(), dtype=float)

    def run(self, target, start) -> Dict[str, Any]:
        try:
            P = self.place(start, target)
            res = self.opt.run(target, P, use_cache=False)
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
        return {
            "ok": bool(res.ok),
            "reason": str(res.reason),
            "e_ref": float(res.e_ref) if math.isfinite(res.e_ref) else None,
            "n_steps": int(res.n_steps),
            "positions": None if res.positions is None else np.asarray(res.positions),
        }


_W: Optional[_Worker] = None


def _init(name: str) -> None:
    global _W
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    logging.basicConfig(level=logging.ERROR)
    logging.getLogger("parametrizani2").setLevel(logging.CRITICAL)
    import warnings

    warnings.filterwarnings("ignore")
    _W = _Worker(name)


def _task(t):
    i, lab, target, start = t
    assert _W is not None
    return i, lab, _W.run(target, start)


def _stats(v) -> Dict[str, Any]:
    a = np.asarray([x for x in v if x is not None], dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(np.max(a)),
            "min": float(np.min(a)), "mean": float(np.mean(a))}


def check(name: str, workers: int = 8, sweeps: int = 1,
          improve_tol: float = IMPROVE_TOL_KCAL, limit: Optional[int] = None,
          nodes: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation.mm_mode_butane import grid_neighbours

    t_all = time.time()
    gt = load_ground_truth(name, root=_root(name), with_geometries=True)
    n = gt.n_points
    usable = gt.mask().copy()
    if limit is not None:
        usable[int(limit):] = False
    targets = np.asarray(gt.arrays["target"], dtype=float)
    stored = np.asarray(gt.arrays["e_ref"], dtype=float)
    gref = np.array(gt.geometries["geom_ref"], dtype=float)
    gmm = np.asarray(gt.geometries["geom_mm"], dtype=float)
    info, neigh = grid_neighbours(gt)
    labels = ("self", "mm") + tuple(neigh)
    focus = set(range(n)) if nodes is None else {int(i) for i in nodes}

    best = stored.copy()
    geom = gref.copy()
    won = np.array([""] * n, dtype=object)
    changed_sweep = np.zeros(n, dtype=int)
    changed_last = np.zeros(n, dtype=bool)
    sweep_log: List[Dict[str, Any]] = []
    s1: Dict[int, Dict[str, Dict[str, Any]]] = {}

    import multiprocessing as mp

    pool = mp.get_context("spawn").Pool(int(workers), initializer=_init,
                                        initargs=(name,)) if workers > 1 else None
    if pool is None:
        _init(name)
    try:
        for s in range(1, int(sweeps) + 1):
            t0 = time.time()
            tasks = []
            for i in np.flatnonzero(usable):
                if int(i) not in focus:
                    continue
                tgt = tuple(float(x) for x in targets[i])
                if s == 1:
                    tasks.append((int(i), "self", tgt, gref[i]))
                    tasks.append((int(i), "mm", tgt, gmm[i]))
                for lab, nb in neigh.items():
                    j = int(nb[i])
                    if usable[j] and (s == 1 or changed_last[j]):
                        tasks.append((int(i), lab, tgt, geom[j]))
            if not tasks:
                break
            results = (pool.map(_task, tasks, chunksize=4) if pool is not None
                       else [_task(t) for t in tasks])
            by: Dict[int, Dict[str, Dict[str, Any]]] = {}
            for i, lab, r in results:
                by.setdefault(i, {})[lab] = r
            if s == 1:
                s1 = {i: {lab: {k: v for k, v in r.items() if k != "positions"}
                          for lab, r in c.items()} for i, c in by.items()}
            changed_last = np.zeros(n, dtype=bool)
            n_up = 0
            for i, c in by.items():
                good = sorted(((r["e_ref"], labels.index(lab), lab, r)
                               for lab, r in c.items()
                               if r.get("ok") and r.get("e_ref") is not None),
                              key=lambda g: (g[0], g[1]))
                if good and good[0][0] < best[i] - improve_tol:
                    best[i] = good[0][0]
                    geom[i] = good[0][3]["positions"]
                    won[i] = good[0][2]
                    changed_sweep[i] = s
                    changed_last[i] = True
                    n_up += 1
            sweep_log.append({"sweep": s, "n_optimisations": len(tasks),
                              "n_failed": sum(1 for _i, _l, r in results if not r.get("ok")),
                              "n_improved": n_up, "wall_time_s": time.time() - t0})
            logger.info("%s sweep %d: %d optimisations, %d nodes improved, %.0f s",
                        name, s, len(tasks), n_up, time.time() - t0)
            if not n_up:
                break
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    improved = changed_sweep > 0
    gain = stored - best
    noise = [c["self"]["e_ref"] - stored[i] for i, c in s1.items()
             if c.get("self", {}).get("ok")]
    reasons: Dict[str, int] = {}
    for c in s1.values():
        for r in c.values():
            if not r.get("ok"):
                key = str(r.get("reason", "")).split(":")[0]
                reasons[key] = reasons.get(key, 0) + 1
    per_node_s1 = {}
    for i, c in s1.items():
        good = [r["e_ref"] for r in c.values() if r.get("ok") and r.get("e_ref") is not None]
        if good:
            per_node_s1[i] = float(stored[i] - min(good))
    sens = {f"{t:g}": int(sum(1 for v in per_node_s1.values() if v > t))
            for t in (1e-4, 1e-3, 1e-2, 1e-1, 0.5, 1.0, 2.0, 5.0)}

    # E_ref(-phi) = E_ref(phi) on an achiral molecule: the committed surface
    # and the surface with every improvement applied, which is what the grid
    # would be if its reference side were made branch-consistent
    from dataclasses import replace as _replace

    from benchmarks.ground_truth.surface_checks import as_cube, grid_index, mirror_symmetry

    idx = grid_index(gt)
    after_arrays = dict(gt.arrays)
    after_arrays["e_ref"] = best.copy()
    after = _replace(gt, arrays=after_arrays)
    mirror = {
        "e_ref_before": mirror_symmetry(as_cube(gt, "e_ref", idx)),
        "e_ref_after": mirror_symmetry(as_cube(after, "e_ref", idx)),
        "delta_before": mirror_symmetry(as_cube(gt, "delta", idx)),
        "delta_after": mirror_symmetry(as_cube(after, "delta", idx)),
    } if nodes is None and limit is None else None

    audit = []
    for tgt in AUDIT_NODES.get(name, []):
        hit = np.flatnonzero(np.all(np.isclose(targets, np.asarray(tgt)), axis=1))
        for i in hit:
            i = int(i)
            audit.append({
                "target": list(tgt), "index": i,
                "stored_e_ref": float(stored[i]),
                "best_found_e_ref": float(best[i]),
                "improvement": float(gain[i]),
                "found_by": str(won[i]) or None,
                "sweep1_candidates": {lab: {k: r.get(k) for k in ("ok", "reason", "e_ref")}
                                      for lab, r in s1.get(i, {}).items()},
                "audit_error_kcal": AUDIT_ERROR_KCAL,
            })
    return {
        "molecule": name,
        "n_nodes": int(n),
        "n_checked": int(sum(1 for i in np.flatnonzero(usable) if int(i) in focus)),
        "grid": info,
        "start_labels": list(labels),
        "improve_tol_kcal": float(improve_tol),
        "reference_protocol": protocol(gt),
        "sweeps": sweep_log,
        "n_sweeps": len(sweep_log),
        "wall_time_s": time.time() - t_all,
        "n_improved": int(improved.sum()),
        "improvement": _stats(gain[improved]),
        "won_by": {lab: int(np.sum(won[improved] == lab)) for lab in labels},
        "sweep1": {
            "restart_noise_self_minus_stored": _stats(noise),
            "restart_noise_abs": _stats(np.abs(noise)),
            "stored_minus_best_found": _stats(list(per_node_s1.values())),
            "n_nodes_stored_minus_best_above": sens,
            "n_failed_starts": int(sum(1 for c in s1.values() for r in c.values()
                                       if not r.get("ok"))),
            "failure_reasons": reasons,
        },
        "per_node": {
            "improved_indices": [int(i) for i in np.flatnonzero(improved)],
            "targets": [targets[i].tolist() for i in np.flatnonzero(improved)],
            "improvement": [float(gain[i]) for i in np.flatnonzero(improved)],
            "won_by": [str(won[i]) for i in np.flatnonzero(improved)],
            "sweep": [int(changed_sweep[i]) for i in np.flatnonzero(improved)],
        },
        "mirror_symmetry": mirror,
        "audit_node": audit,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sweeps", type=int, default=1)
    ap.add_argument("--improve-tol", type=float, default=IMPROVE_TOL_KCAL)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    res = check(args.molecule, workers=args.workers, sweeps=args.sweeps,
                improve_tol=args.improve_tol, limit=args.limit)
    payload: Dict[str, Any] = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            payload = json.load(fh)
    payload["generated_by"] = "benchmarks/validation/reference_branch_check.py"
    payload.setdefault("grids", {})
    payload["grids"][args.molecule] = res
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=1)
    logger.info("%s: %d/%d nodes improvable, improvement %s; audit node %s",
                args.molecule, res["n_improved"], res["n_checked"],
                res["improvement"], res["audit_node"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
