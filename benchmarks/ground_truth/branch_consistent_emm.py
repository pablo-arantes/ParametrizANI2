#!/usr/bin/env python
"""
Branch-consistent ``E_MM``: the lowest restrained MM minimum at every node.

The defect
----------
A relaxed scan's ``E_MM`` at a node is defined as the restrained MM minimum at
that node's target angles (DESIGN 6).  Where the zeroed-torsion MM surface has
more than one restrained minimum -- a soft **non-driven** coordinate such as
butanol's hydroxyl ``C-C-O-H`` -- "the" minimum means the **lowest** one.  The
committed grids do not satisfy that: every node was minimised from **one**
start (the generator's geometry, chosen by its *reference* energy), so each
node reports whichever branch that start fell into.
``reports/changes/ap1_mm_mode_butanol.md`` section 6 measured it on butanol:
``stored - best branch found`` p95 **0.5518**, max **0.9965** kcal/mol, and the
MM hysteresis is entirely branch switching.

This is an **optimiser-correctness** fix, not a modelling change: the restraint,
the zeroing, the tolerance, the acceptance rule and ``mm_mode = "relaxed"`` are
all unchanged.  Only the number of starts changes.

The fix: neighbour-seeded multi-start, swept to a fixed point
--------------------------------------------------------------
At every usable node ``i`` the grid's **own** restrained MM system is minimised
from

``self``        node ``i``'s current ``geom_mm`` (the control: it must return
                its own minimum),
``ref``         node ``i``'s ``geom_ref`` (the ANI minimum at the same target),
``prev_d<k>``/``next_d<k>``
                the current ``geom_mm`` of the node one grid step away along
                each driven dihedral -- the periodic lattice adjacency of
                ``benchmarks/validation/mm_mode_butane.py:grid_neighbours``
                (``prev``/``next`` at ``d = 1``),

and the node keeps the **lowest restrained objective** -- ``E_MM`` plus the
restraint penalty, the function the minimiser actually minimises -- among the
candidates whose driven angles sit within :data:`ANGLE_TOL_DEG` of the target
(the grid's own acceptance rule).  Selecting on the objective rather than on
``E_MM`` alone matters: ``E_MM`` excludes the restraint, so ranking on it would
reward a minimum that slid further off its target.  ``E_MM`` at the selected
minimum is reported, and whether it went down too is checked, not assumed.

A node is updated only if the winner is lower than its current objective by
more than :data:`IMPROVE_TOL_KCAL`, so that restart noise (the committed grids
were minimised on a different OpenMM platform, see below) cannot churn the
surface.  An update changes the node's geometry, so its neighbours are retried
from it on the next sweep.  **Sweeps repeat until no node improves** -- a fixed
point of "no committed neighbour's geometry leads anywhere lower" -- and the
number of sweeps is reported.  Sweeps are Jacobi (every node of sweep ``s``
seeds from the state at the end of sweep ``s - 1``), so the result does not
depend on node order or worker count; after the first sweep only starts that
are actually new (a neighbour changed) are minimised.

Which system
------------
Each grid's own ``E_MM`` system, exactly:

* ``butane``, ``butanol``, ``ccssco`` -- ``generate.OpenMMEngine``'s
  ``zeroed`` system **verbatim** (index-level zeroing, ``k = 1000`` kJ/mol,
  ``tolerance = 0.001`` kJ/mol/nm), angles measured exactly as that engine
  measures them.  The type-level sidecar is then re-derived as a single point
  at the new ``geom_mm`` by ``type_level_emm.py --emm-at geom_mm``, unchanged.
* the four ``unseen`` grids -- ``parametrizani2.mm.RestrainedMinimizer`` with
  the shipped defaults (type-level zeroing, structure checks), which is what
  produced them; their identity sidecar is rewritten as a copy.

Platform -- a finding
---------------------
Neither ``generate.OpenMMEngine`` nor ``type_level_emm._Minimizer`` names an
OpenMM platform, and on the development machine the default is **OpenCL in
single precision** (the GPU).  The committed development grids reproduce best
on OpenCL (single point at ``geom_mm``: 1.5e-6 kcal/mol, against 6.4e-6 on CPU).
This script pins ``CPU`` with one thread (``OPENMM_DEFAULT_PLATFORM`` is set
before any context is built, and the platform of every context is asserted).

Writing
-------
``--write`` replaces the MM side of each grid that has an improved node --
``e_mm``, ``e_mm_restraint``, ``angles_mm``, ``angles_instances_mm``,
``mm_angle_error_deg`` and ``geom_mm`` -- **at the improved nodes only**; every
other node keeps its committed values byte for byte.  Before it does, the whole
superseded MM side (and the superseded type-level sidecar) is copied to
``superseded/pre_branch_fix/<name>_mm_side.npz`` so the two stay diffable
(:func:`load_superseded`).  ``e_gaff2`` -- a different surface, the GAFF2
baseline -- and everything on the reference side are not touched.

Usage
-----
    # measure (no file in the repository is written except --out)
    OMP_NUM_THREADS=1 python benchmarks/ground_truth/branch_consistent_emm.py \\
        --molecule all --workers 8

    # regenerate the affected grids, then the development sidecars
    OMP_NUM_THREADS=1 python benchmarks/ground_truth/branch_consistent_emm.py \\
        --molecule all --workers 8 --write
    OMP_NUM_THREADS=1 python benchmarks/ground_truth/type_level_emm.py \\
        --molecule all --workers 8

    # verify: on the regenerated grids no node improves in the first sweep
    OMP_NUM_THREADS=1 python benchmarks/ground_truth/branch_consistent_emm.py \\
        --molecule all --workers 8 --out reports/data/branch_consistent_emm_verify.json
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
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("branch_consistent_emm")

#: the OpenMM platform every minimisation here runs on (see "Platform")
PLATFORM = "CPU"

#: a candidate counts only if its restrained minimum sits within this many
#: degrees of the target -- the grids' own acceptance rule
#: (``generate.OpenMMEngine.angle_tol_deg``, ``mm.DEFAULT_ANGLE_TOL_DEG``)
ANGLE_TOL_DEG = 10.0

#: a node is updated only when the best candidate's restrained objective is
#: lower than the current one by more than this, kcal/mol.  Chosen from the
#: measured restart noise (``sweep1.restart_noise_abs`` in the output):
#: re-minimising a node's own committed ``geom_mm`` on CPU returns its own
#: objective to p95 2.3e-4..2.7e-4 and max 6.3e-4 on the committed grids (the
#: dev grids were minimised on OpenCL in single precision, the unseen ones on
#: CPU; the restart itself is not bit-stable either), apart from one genuine
#: ccssco improvement of 0.355; after the fix the largest restart residual on
#: any grid is 9.9e-4 (ccssco, ``branch_consistent_emm_verify.json``).  The
#: number of improved nodes is flat between 1e-3 and 3e-3 on every grid
#: (butanol 161/161, ccssco 1367/1359 in sweep 1), so the result does not hang
#: on this value.  It is still 4x below the smallest published floor.
IMPROVE_TOL_KCAL = 1e-3

#: where the superseded MM side of a regenerated grid is kept
SUPERSEDED_DIR = os.path.join(HERE, "superseded", "pre_branch_fix")

#: the default JSON record
DEFAULT_OUT = os.path.join(REPO, "reports", "data", "branch_consistent_emm.json")


def _dev_grids() -> Tuple[str, ...]:
    from benchmarks.ground_truth.generate import GRIDS

    return tuple(sorted(GRIDS))


def _unseen_grids() -> Tuple[str, ...]:
    from benchmarks.unseen.molecules import MOLECULES

    return tuple(MOLECULES)


ALL_GRIDS = ("butane", "butanol", "ccssco", "acetanilide", "acetanilide24",
             "acetanilide24s8", "glycol")


def grid_root(name: str) -> str:
    """The directory a grid lives in."""
    if name in _dev_grids():
        return HERE
    from benchmarks.unseen.molecules import UNSEEN_DIR

    if name in _unseen_grids():
        return UNSEEN_DIR
    raise KeyError(f"unknown grid {name!r}; known: {ALL_GRIDS}")


def _pin_platform() -> None:
    """Make OpenMM's default platform the CPU, single-threaded, everywhere."""
    os.environ["OPENMM_DEFAULT_PLATFORM"] = PLATFORM
    os.environ["OPENMM_CPU_THREADS"] = "1"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def _assert_cpu(context) -> None:
    plat = context.getPlatform()
    if plat.getName() != PLATFORM:
        raise RuntimeError(
            f"OpenMM context is on {plat.getName()!r}, not {PLATFORM!r}; this "
            "script must run CPU-only"
        )
    threads = plat.getPropertyValue(context, "Threads")
    if str(threads) != "1":
        raise RuntimeError(f"OpenMM CPU context uses {threads} threads, not 1")


# ==========================================================================
# the grid's own E_MM system
# ==========================================================================


class Surface:
    """One grid's ``E_MM`` system on the CPU: ``minimize(target, start)``."""

    def __init__(self, name: str) -> None:
        from benchmarks.ground_truth.loader import load_ground_truth, prmtop_path

        _pin_platform()
        self.name = name
        gt = load_ground_truth(name, root=grid_root(name))
        self.dihedrals = tuple(tuple(int(i) for i in q) for q in gt.meta["dihedrals"])
        self.instances = tuple(tuple(int(i) for i in q) for q in gt.meta["instances"])
        keys = [int(k) for k in gt.meta.get("instance_keys", [])]
        if keys and keys != list(range(len(self.instances))):
            raise ValueError(
                f"{name}: instance_keys {keys} is not 0..{len(self.instances) - 1}; "
                "the instance columns could not be rewritten safely"
            )
        self.kind = "index" if name in _dev_grids() else "mmpy"
        if self.kind == "index":
            from benchmarks.ground_truth.generate import OpenMMEngine

            self.engine = OpenMMEngine(
                prmtop_path=prmtop_path(name),
                dihedrals=self.dihedrals,
                instances=self.instances,
            )
            sims = self.engine._build()
            _assert_cpu(sims["zeroed"][0].context)
            self.n_zeroed = int(sims.get("n_zeroed", 0))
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
            ctx = MoleculeContext.from_smiles(
                mol.smiles, mol.dihedrals, mol.labels, random_seed=TEMPLATE_SEED
            )
            topo = read_mol2(os.path.join(HERE, "topology", f"{name}.mol2"))
            specs = resolve_dihedral_specs(
                topo,
                [DihedralSpec(indices=tuple(q), name=str(lab))
                 for q, lab in zip(mol.dihedrals, mol.labels)],
            )
            inventory = build_torsion_inventory(topo, specs)
            self.engine = RestrainedMinimizer(
                prmtop_path(name),
                inventory=inventory,
                ctx=ctx,
                dihedrals=self.dihedrals,
                instances=self.instances,
                settings=MMSettings(platform=PLATFORM, cpu_threads=1),
            )
            _assert_cpu(self.engine.simulation.context)
            self.n_zeroed = int(self.engine.zeroing.n_zeroed_terms)

    def minimize(self, target: Sequence[float], start: np.ndarray) -> Dict[str, Any]:
        """One restrained minimisation; failures come back as data."""
        from parametrizani2.types import wrap_deg

        out: Dict[str, Any] = {"ok": False, "reason": ""}
        try:
            if self.kind == "index":
                from ase import Atoms

                e_mm, pen, pos = self.engine._minimize("zeroed", target, start)
                # measured exactly as generate.OpenMMEngine.minimize measures
                atoms = Atoms(numbers=[1] * len(pos), positions=pos)
                angles = [
                    float(wrap_deg(atoms.get_dihedral(*[int(i) for i in q])))
                    for q in self.dihedrals
                ]
                inst = [
                    float(wrap_deg(atoms.get_dihedral(*[int(a) for a in q])))
                    for q in self.instances
                ]
                err = float(np.max(np.abs(wrap_deg(
                    np.asarray(angles) - np.asarray(target, float)))))
                reason = ""
                if not (math.isfinite(e_mm) and math.isfinite(pen)):
                    reason = "non-finite MM energy"
                elif not np.all(np.isfinite(inst)):
                    reason = "undefined instance angle"
                elif err > ANGLE_TOL_DEG:
                    reason = f"restrained minimum sits {err:.2f} deg from the target"
            else:
                res = self.engine.run(np.asarray(target, float), np.asarray(start, float))
                e_mm, pen, pos = float(res.e_mm), float(res.e_restraint), res.positions
                angles = list(res.angles)
                inst = [float(res.angles_instances.get(j, np.nan))
                        for j in range(len(self.instances))]
                err = float(res.max_err)
                reason = "" if res.ok else (res.reason or "not ok")
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            out["reason"] = f"{type(exc).__name__}: {exc}"
            return out
        out.update(
            ok=not reason,
            reason=reason,
            e_mm=float(e_mm),
            e_restraint=float(pen),
            objective=float(e_mm) + float(pen),
            positions=None if pos is None else np.asarray(pos, dtype=float),
            angles=[float(a) for a in angles],
            angles_instances=[float(a) for a in inst],
            angle_error_deg=float(err),
        )
        return out


_WORKER: Optional[Surface] = None


def _init_worker(name: str) -> None:
    global _WORKER
    _pin_platform()
    logging.basicConfig(level=logging.ERROR)
    logging.getLogger("parametrizani2").setLevel(logging.ERROR)
    _WORKER = Surface(name)


def _run_task(task):
    i, label, target, start = task
    assert _WORKER is not None
    return i, label, _WORKER.minimize(target, start)


# ==========================================================================
# the fixed point
# ==========================================================================


def _nondriven(gt) -> List[tuple]:
    try:
        return gt.nondriven_rotamer_quartets()
    except Exception:  # noqa: BLE001 - diagnostics only (needs RDKit)
        return []


def _stats(v) -> Dict[str, Any]:
    a = np.asarray([x for x in v if x is not None], dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "max": float(np.max(a)),
        "min": float(np.min(a)),
        "mean": float(np.mean(a)),
    }


def fixed_point(
    name: str,
    workers: int = 8,
    improve_tol: float = IMPROVE_TOL_KCAL,
    max_sweeps: int = 100,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Sweep neighbour-seeded multi-start minimisation until nothing improves."""
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation.mm_mode_butane import grid_neighbours
    from parametrizani2.topology import measure_dihedrals

    _pin_platform()
    t_all = time.time()
    gt = load_ground_truth(name, root=grid_root(name), with_geometries=True)
    n = gt.n_points
    a = gt.arrays
    usable = gt.mask().copy()
    if limit is not None:
        usable[int(limit):] = False
    targets = np.asarray(a["target"], dtype=float)
    gref = np.asarray(gt.geometries["geom_ref"])           # float32, as stored
    info, neigh = grid_neighbours(gt)

    # current state: the committed MM side, exactly
    geom = np.array(gt.geometries["geom_mm"], copy=True)   # float32
    e_mm = np.asarray(a["e_mm"], dtype=float).copy()
    pen = np.asarray(a["e_mm_restraint"], dtype=float).copy()
    obj = e_mm + pen
    angles = np.asarray(a["angles_mm"], dtype=float).copy()
    inst = np.asarray(a["angles_instances_mm"], dtype=float).copy()
    err = np.asarray(a["mm_angle_error_deg"], dtype=float).copy()
    stored_e_mm, stored_obj = e_mm.copy(), obj.copy()
    won_by = np.array([""] * n, dtype=object)
    changed_sweep = np.zeros(n, dtype=int)
    n_updates = np.zeros(n, dtype=int)

    labels = ("self", "ref") + tuple(neigh)
    sweep1: Dict[int, Dict[str, Dict[str, Any]]] = {}
    sweeps: List[Dict[str, Any]] = []
    changed_last = np.zeros(n, dtype=bool)

    pool = None
    if workers > 1:
        import multiprocessing as mp

        pool = mp.get_context("spawn").Pool(
            processes=int(workers), initializer=_init_worker, initargs=(name,)
        )
    else:
        _init_worker(name)

    try:
        for s in range(1, max_sweeps + 1):
            t0 = time.time()
            tasks = []
            for i in np.flatnonzero(usable):
                tgt = tuple(float(x) for x in targets[i])
                if s == 1:
                    tasks.append((int(i), "self", tgt, geom[i]))
                    tasks.append((int(i), "ref", tgt, gref[i]))
                for lab, nb in neigh.items():
                    j = int(nb[i])
                    if not usable[j]:
                        continue
                    if s == 1 or changed_last[j]:
                        tasks.append((int(i), lab, tgt, geom[j]))
            if not tasks:
                sweeps.append({"sweep": s, "n_minimisations": 0, "n_updated": 0,
                               "wall_time_s": 0.0})
                break
            if pool is not None:
                results = pool.map(_run_task, tasks, chunksize=32)
            else:
                results = [_run_task(t) for t in tasks]
            by_node: Dict[int, Dict[str, Dict[str, Any]]] = {}
            for i, lab, r in results:
                by_node.setdefault(i, {})[lab] = r
            if s == 1:
                sweep1 = {
                    i: {lab: {k: v for k, v in r.items() if k != "positions"}
                        for lab, r in cands.items()}
                    for i, cands in by_node.items()
                }
            # Jacobi: decide every node against the state at the sweep's start
            updates = {}
            for i, cands in by_node.items():
                good = [(r["objective"], labels.index(lab), lab, r)
                        for lab, r in cands.items() if r.get("ok")]
                if not good:
                    continue
                good.sort(key=lambda g: (g[0], g[1]))
                best_obj, _k, lab, r = good[0]
                if best_obj < obj[i] - improve_tol:
                    updates[i] = (lab, r)
            changed_last = np.zeros(n, dtype=bool)
            for i, (lab, r) in updates.items():
                geom[i] = np.asarray(r["positions"], dtype=np.float32)
                e_mm[i] = r["e_mm"]
                pen[i] = r["e_restraint"]
                obj[i] = r["objective"]
                angles[i] = r["angles"]
                inst[i, : len(r["angles_instances"])] = r["angles_instances"]
                err[i] = r["angle_error_deg"]
                won_by[i] = lab
                changed_sweep[i] = s
                n_updates[i] += 1
                changed_last[i] = True
            n_fail = sum(1 for _i, _l, r in results if not r.get("ok"))
            sweeps.append({
                "sweep": s,
                "n_minimisations": len(tasks),
                "n_failed_minimisations": int(n_fail),
                "n_updated": len(updates),
                "wall_time_s": float(time.time() - t0),
            })
            logger.info("%s sweep %d: %d minimisations, %d nodes improved, %.1f s",
                        name, s, len(tasks), len(updates), time.time() - t0)
            if not updates:
                break
        else:
            raise RuntimeError(f"{name}: no fixed point within {max_sweeps} sweeps")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    improved = changed_sweep > 0
    d_obj = stored_obj - obj
    d_emm = stored_e_mm - e_mm

    # sweep-1 diagnostics: the restart noise, the spread, stored minus best
    noise_self = []
    spread = []
    stored_minus_best_emm = []
    stored_minus_best_obj = []
    per_node_s1 = np.full(n, np.nan)
    for i, cands in sweep1.items():
        ok = {lab: r for lab, r in cands.items() if r.get("ok")}
        if "self" in ok:
            noise_self.append(ok["self"]["objective"] - stored_obj[i])
        if len(ok) > 1:
            objs = [r["objective"] for r in ok.values()]
            spread.append(max(objs) - min(objs))
        if ok:
            stored_minus_best_obj.append(stored_obj[i] - min(r["objective"] for r in ok.values()))
            stored_minus_best_emm.append(stored_e_mm[i] - min(r["e_mm"] for r in ok.values()))
            per_node_s1[i] = stored_minus_best_obj[-1]
    # how the count of first-sweep updates depends on the tolerance: the
    # threshold must sit in a gap between restart noise and real branch moves
    sensitivity = {
        f"{t:g}": int(np.sum(per_node_s1[np.isfinite(per_node_s1)] > t))
        for t in (1e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
    }

    nondriven = _nondriven(gt)
    nd_old = nd_new = None
    if nondriven:
        old_geom = np.asarray(gt.geometries["geom_mm"], dtype=float)
        nd_old = np.full((n, len(nondriven)), np.nan)
        nd_new = np.full((n, len(nondriven)), np.nan)
        for i in np.flatnonzero(improved):
            nd_old[i] = measure_dihedrals(old_geom[i], nondriven)
            nd_new[i] = measure_dihedrals(np.asarray(geom[i], float), nondriven)
    rms_disp = np.full(n, np.nan)
    for i in np.flatnonzero(improved):
        rms_disp[i] = _kabsch_rmsd(
            np.asarray(geom[i], float), np.asarray(gt.geometries["geom_mm"][i], float))

    from benchmarks.ground_truth.surface_checks import as_cube, grid_index, mirror_symmetry

    idx = grid_index(gt)
    mirror_before = mirror_symmetry(as_cube(gt, "e_mm", idx))
    after = _with_arrays(gt, {"e_mm": e_mm})
    mirror_after = mirror_symmetry(as_cube(after, "e_mm", idx))
    delta_before = mirror_symmetry(as_cube(gt, "delta", idx))
    delta_after = mirror_symmetry(as_cube(after, "delta", idx))

    n_usable = int(usable.sum())
    e_mm_up = improved & (e_mm > stored_e_mm)
    out: Dict[str, Any] = {
        "molecule": name,
        "kind": "generate.OpenMMEngine zeroed (index-level)"
        if name in _dev_grids() else "parametrizani2.mm.RestrainedMinimizer (type-level)",
        "d": int(gt.d),
        "n_nodes": int(n),
        "n_usable": n_usable,
        "grid": info,
        "start_labels": list(labels),
        "platform": PLATFORM,
        "improve_tol_kcal": float(improve_tol),
        "angle_tol_deg": ANGLE_TOL_DEG,
        "selection": "lowest restrained objective (E_MM + restraint penalty) "
                     "among candidates within angle_tol_deg of the target",
        "nondriven_rotamers": [list(q) for q in nondriven],
        "sweeps": sweeps,
        "n_sweeps": len(sweeps),
        "n_sweeps_with_updates": int(sum(1 for s in sweeps if s["n_updated"])),
        "n_minimisations": int(sum(s["n_minimisations"] for s in sweeps)),
        "wall_time_s": float(time.time() - t_all),
        "n_improved": int(improved.sum()),
        "fraction_improved": float(improved.sum() / max(1, n_usable)),
        "improvement_objective": _stats(d_obj[improved]),
        "improvement_e_mm": _stats(d_emm[improved]),
        "improvement_e_mm_all_usable_nodes": _stats(d_emm[usable]),
        "n_improved_where_e_mm_rose": int(e_mm_up.sum()),
        "e_mm_rise_where_it_rose": _stats((e_mm - stored_e_mm)[e_mm_up]),
        "won_by": {lab: int(np.sum(won_by[improved] == lab)) for lab in labels},
        "updates_per_node_max": int(n_updates.max()) if n else 0,
        "kabsch_rmsd_old_to_new_A": _stats(rms_disp[improved]),
        "sweep1": {
            "restart_noise_self_minus_stored_objective": _stats(noise_self),
            "restart_noise_abs": _stats(np.abs(noise_self)),
            "spread_over_starts_objective": _stats(spread),
            "stored_minus_best_found_objective": _stats(stored_minus_best_obj),
            "stored_minus_best_found_e_mm": _stats(stored_minus_best_emm),
            "n_candidates_failed": int(sum(
                1 for c in sweep1.values() for r in c.values() if not r.get("ok"))),
            "failure_reasons": _reasons(sweep1),
            "n_nodes_stored_minus_best_objective_above_tol": sensitivity,
            "stored_minus_best_objective_per_node": [
                None if not np.isfinite(x) else float(x) for x in per_node_s1],
        },
        "mirror_symmetry": {
            "e_mm_before": mirror_before,
            "e_mm_after": mirror_after,
            "delta_before": delta_before,
            "delta_after": delta_after,
        },
        "per_node": {
            "improved_indices": [int(i) for i in np.flatnonzero(improved)],
            "old_e_mm": [float(stored_e_mm[i]) for i in np.flatnonzero(improved)],
            "new_e_mm": [float(e_mm[i]) for i in np.flatnonzero(improved)],
            "old_objective": [float(stored_obj[i]) for i in np.flatnonzero(improved)],
            "new_objective": [float(obj[i]) for i in np.flatnonzero(improved)],
            "won_by": [str(won_by[i]) for i in np.flatnonzero(improved)],
            "sweep": [int(changed_sweep[i]) for i in np.flatnonzero(improved)],
            "nondriven_old_deg": (
                None if nd_old is None
                else [nd_old[i].tolist() for i in np.flatnonzero(improved)]),
            "nondriven_new_deg": (
                None if nd_new is None
                else [nd_new[i].tolist() for i in np.flatnonzero(improved)]),
        },
    }
    out["_state"] = {
        "geom_mm": geom, "e_mm": e_mm, "e_mm_restraint": pen, "angles_mm": angles,
        "angles_instances_mm": inst, "mm_angle_error_deg": err, "improved": improved,
    }
    return out


def _kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD after optimal superposition (rigid-body motion removed)."""
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    u, _s, vt = np.linalg.svd(a.T @ b)
    sign = np.sign(np.linalg.det(u @ vt))
    dmat = np.diag([1.0, 1.0, sign])
    rot = u @ dmat @ vt
    return float(np.sqrt(np.mean(np.sum((a @ rot - b) ** 2, axis=1))))


def _reasons(sweep1) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for c in sweep1.values():
        for r in c.values():
            if not r.get("ok"):
                key = str(r.get("reason", ""))
                key = key.split(" deg")[0].rsplit(" ", 1)[0] if "deg from" in key else key
                out[key] = out.get(key, 0) + 1
    return out


def _with_arrays(gt, replace: Dict[str, np.ndarray]):
    from copy import copy

    g = copy(gt)
    g.arrays = dict(gt.arrays)
    g.arrays.update(replace)
    return g


# ==========================================================================
# writing
# ==========================================================================


def load_superseded(name: str, tag: str = "pre_branch_fix") -> Dict[str, Any]:
    """The MM side of ``name`` as it was before a branch-consistency pass.

    ``tag="pre_branch_fix"`` (the default) is the MM side as first committed,
    before ``E_MM`` was made branch-consistent; ``tag="pre_eref_fix"`` is the
    MM side after that first pass and before it was re-run on the
    branch-consistent reference geometries (``branch_consistent_eref.py``).
    """
    path = os.path.join(HERE, "superseded", tag, f"{name}_mm_side.npz")
    with np.load(path, allow_pickle=True) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out.pop("meta_json").item()))
    return out


MM_KEYS = ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm",
           "mm_angle_error_deg")


def write_grid(name: str, result: Dict[str, Any], force: bool = False,
               superseded_tag: str = "pre_branch_fix") -> Dict[str, Any]:
    """Replace the improved nodes' MM side; keep the superseded one diffable.

    ``superseded_tag`` names the ``superseded/<tag>/`` directory the MM side
    being replaced is copied to.  The first application (2026-12-09) used
    ``pre_branch_fix``; the re-run after the reference side was made
    branch-consistent (``branch_consistent_eref.py``) uses ``pre_eref_fix``,
    so the first archive is never overwritten.
    """
    root = grid_root(name)
    sup_dir = os.path.join(HERE, "superseded", superseded_tag)
    meta_key = ("branch_consistent_emm" if superseded_tag == "pre_branch_fix"
                else f"branch_consistent_emm_{superseded_tag}")
    state = result["_state"]
    improved = np.asarray(state["improved"], dtype=bool)
    if not improved.any():
        return {"written": False, "why": "no node improved"}
    table = os.path.join(root, f"{name}_grid.npz")
    geoms = os.path.join(root, f"{name}_geoms.npz")
    side = os.path.join(root, f"{name}_emm_typelevel.npz")
    with np.load(table, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    with np.load(geoms, allow_pickle=True) as z:
        garrays = {k: z[k] for k in z.files}
    with np.load(side, allow_pickle=True) as z:
        sarrays = {k: z[k] for k in z.files}

    os.makedirs(sup_dir, exist_ok=True)
    keep = os.path.join(sup_dir, f"{name}_mm_side.npz")
    if os.path.exists(keep) and not force:
        raise FileExistsError(
            f"{keep} exists: the superseded MM side is already recorded, and "
            "overwriting it would replace the pre-fix surface with this one. "
            "Pass --force only if you know the grid on disk is still pre-fix."
        )
    meta = json.loads(str(arrays["meta_json"].item()))
    np.savez_compressed(
        keep,
        **{k: arrays[k] for k in MM_KEYS},
        geom_mm=garrays["geom_mm"],
        ok=arrays["ok"],
        point_id=arrays["point_id"],
        target=arrays["target"],
        **{f"typelevel_{k}": sarrays[k]
           for k in ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm", "ok")},
        meta_json=np.array(json.dumps({
            "molecule": name,
            "what": ("the MM side of this grid BEFORE the branch-consistency fix "
                     "(benchmarks/ground_truth/branch_consistent_emm.py): one "
                     "restrained minimisation per node, from the generator's start. "
                     "typelevel_* is the type-level sidecar as it was."
                     if superseded_tag == "pre_branch_fix" else
                     "the MM side of this grid AFTER the first branch-consistency "
                     "pass and BEFORE it was re-run to its fixed point on the "
                     "branch-consistent reference geometries "
                     f"(superseded tag {superseded_tag!r}). "
                     "typelevel_* is the type-level sidecar as it was."),
            "superseded_tag": superseded_tag,
            "superseded_on": "2026-12-09",
            "grid_meta_mm": meta.get("mm"),
            "sidecar_meta": json.loads(str(sarrays["meta_json"].item())),
        }), dtype=object),
    )

    for k in MM_KEYS:
        new = np.asarray(arrays[k]).copy()
        new[improved] = np.asarray(state[k])[improved]
        arrays[k] = new
    g = np.asarray(garrays["geom_mm"]).copy()
    g[improved] = np.asarray(state["geom_mm"], dtype=g.dtype)[improved]
    garrays["geom_mm"] = g

    meta[meta_key] = {
        "applied": "2026-12-09",
        "superseded_tag": superseded_tag,
        "script": "benchmarks/ground_truth/branch_consistent_emm.py",
        "definition": "E_MM at a node is the LOWEST restrained MM minimum found "
                      "from the node's own geom_mm, its geom_ref and every grid "
                      "neighbour's geom_mm, swept to a fixed point; nodes are "
                      "updated only where that is lower than the committed "
                      "objective by more than improve_tol_kcal",
        "selection": result["selection"],
        "improve_tol_kcal": result["improve_tol_kcal"],
        "platform": PLATFORM,
        "n_improved": result["n_improved"],
        "n_sweeps": result["n_sweeps"],
        "improved_point_ids": [int(arrays["point_id"][i]) for i in np.flatnonzero(improved)],
        "unchanged": "e_gaff2, angles_gaff2 and every reference-side array; the "
                     "MM side of every other node is byte-identical to before",
        "superseded_mm_side": os.path.relpath(keep, REPO),
    }
    if name in _unseen_grids() and superseded_tag == "pre_branch_fix":
        meta[meta_key]["gaff2_note"] = (
            "e_gaff2 was started from the PRE-fix geom_mm (mm.gaff2_started_from) "
            "and is not recomputed here; at the improved nodes it was therefore "
            "started from the superseded geometry"
        )
    mj = np.array(json.dumps(meta), dtype=object)
    arrays["meta_json"] = mj
    garrays["meta_json"] = mj
    np.savez_compressed(table, **arrays)
    np.savez_compressed(geoms, **garrays)

    if name in _unseen_grids():
        # the identity sidecar (benchmarks/unseen/export_grid.py), re-copied
        smeta = json.loads(str(sarrays["meta_json"].item()))
        smeta[meta_key] = "re-copied from the regenerated grid, 2026-12-09"
        for k in ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm"):
            sarrays[k] = arrays[k]
        sarrays["meta_json"] = np.array(json.dumps(smeta), dtype=object)
        np.savez_compressed(side, **sarrays)
    return {"written": True, "superseded": os.path.relpath(keep, REPO),
            "n_improved": int(improved.sum())}


# ==========================================================================
# CLI
# ==========================================================================


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--molecule", default="all", choices=list(ALL_GRIDS) + ["all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--improve-tol", type=float, default=IMPROVE_TOL_KCAL)
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N nodes (timing probes)")
    ap.add_argument("--write", action="store_true",
                    help="regenerate the MM side of every grid with an improved node")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--superseded-tag", default="pre_branch_fix",
                    help="superseded/<tag>/ receives the MM side being replaced "
                         "(pre_eref_fix for the re-run after the reference fix)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("parametrizani2").setLevel(logging.WARNING)
    _pin_platform()

    names = list(ALL_GRIDS) if args.molecule == "all" else [args.molecule]
    payload: Dict[str, Any] = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            payload = json.load(fh)
    payload.update({
        "generated_by": "benchmarks/ground_truth/branch_consistent_emm.py",
        "command": " ".join(["python", "benchmarks/ground_truth/branch_consistent_emm.py"]
                            + list(argv if argv is not None else sys.argv[1:])),
        "platform": PLATFORM,
        "improve_tol_kcal": float(args.improve_tol),
        "angle_tol_deg": ANGLE_TOL_DEG,
    })
    payload.setdefault("grids", {})
    for name in names:
        res = fixed_point(name, workers=args.workers, improve_tol=args.improve_tol,
                          limit=args.limit)
        if args.write:
            if args.limit is not None:
                raise SystemExit("--write with --limit would regenerate a partial grid")
            res["write"] = write_grid(name, res, force=args.force,
                                      superseded_tag=args.superseded_tag)
        res.pop("_state")
        payload["grids"][name] = res
        logger.info(
            "%s: %d/%d nodes improved in %d sweep(s) (%d minimisations, %.0f s); "
            "E_MM improvement median %s p95 %s max %s",
            name, res["n_improved"], res["n_usable"], res["n_sweeps"],
            res["n_minimisations"], res["wall_time_s"],
            res["improvement_e_mm"].get("median"), res["improvement_e_mm"].get("p95"),
            res["improvement_e_mm"].get("max"))
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=1, default=float)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
