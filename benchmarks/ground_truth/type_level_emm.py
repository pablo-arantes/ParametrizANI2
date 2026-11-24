#!/usr/bin/env python
"""
Add a **type-level-zeroed** ``E_MM`` alongside each grid's index-level one.

``reports/SUMMARY.md`` limitation 6, from the other direction.  The grids'
``E_MM`` comes from ``generate.OpenMMEngine``, which zeroes every torsion whose
**atom-index** central bond matches a driven one.  ``parametrizani2.mm`` ships
``zeroing="atom_types"`` as its default and zeroes every torsion whose
**atom-type** quartet rides on a driven central type bond, and that is also
what ``topology.update_frcmod`` writes ``k = 0`` for.  On 1-butanol the two
sets are 18 and 27 torsions.

``emm_reproduction.py`` measures the single-point difference between the two
systems at the stored geometry: on butanol mean ``+0.0494`` kcal/mol but
**centred RMS 0.1026**, max ``0.665``.  It is therefore *not* a constant that
``c0`` absorbs -- the "harmless by methyl symmetry" reading is only true of the
mean -- and against the rebuilt grid's 0.2253 ``shared`` floor it is 46% in
quadrature.  So the ground truth as shipped is inconsistent with the
production MM path by an amount that matters.

This script computes the type-level surface **as an extra**, never a
replacement, into a sidecar ``<name>_emm_typelevel.npz``.  The loader reads it
on request (``load_ground_truth(name, zeroing="type")``), so every floor can
be reported both ways and the one-variable-at-a-time attribution of the
multi-start rebuild survives intact.

Starting geometry
-----------------
The generator's output geometry -- the one both minimizations started from --
is **not** stored in the grids (only ``geom_ref`` and ``geom_mm`` are), and
reproducing it would mean re-running the multi-start reference optimizations.
So the type-level minimization starts from ``geom_mm``, the converged
index-level restrained minimum at the same target.  The two systems differ
only in 9 methyl torsion terms on a non-driven bond, so the type-level minimum
is the one adjacent to it; starting there rather than at the original
geometry is a second-order difference, and it is recorded in the sidecar's
metadata rather than glossed over.

No ANI-2x: this is OpenMM restrained minimizations only, which is why 6,444
nodes take minutes.

Usage
-----
    python benchmarks/ground_truth/type_level_emm.py --molecule all --workers 8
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

from benchmarks.ground_truth.generate import GRIDS  # noqa: E402
from benchmarks.ground_truth.loader import (  # noqa: E402
    load_ground_truth,
    prmtop_path,
)
from parametrizani2.topology import (  # noqa: E402
    build_torsion_inventory,
    canonical_quartet_key,
    read_mol2,
    resolve_dihedral_specs,
)
from parametrizani2.types import DihedralSpec, wrap_deg  # noqa: E402

logger = logging.getLogger("type_level_emm")

RESTRAINT_GROUP = 31
FORCE_CONSTANT_KJ = 1000.0
TOLERANCE_KJ_NM = 0.001
MAX_ITERATIONS = 1_000_000
ANGLE_TOL_DEG = 10.0


def zero_target_keys(name: str) -> Tuple[List[str], List[str]]:
    """``(driven_quartet_keys, zero_target_quartet_keys)`` for one grid."""
    spec = GRIDS[name]
    topo = read_mol2(os.path.join(HERE, "topology", f"{name}.mol2"))
    specs = resolve_dihedral_specs(
        topo,
        [
            DihedralSpec(indices=tuple(int(i) for i in q), name=str(label))
            for q, label in zip(spec.dihedrals, spec.labels)
        ],
    )
    inv = build_torsion_inventory(topo, specs)
    return list(inv.driven_quartet_keys), list(
        inv.zero_targets(inv.driven_quartet_keys)
    )


class _Minimizer:
    """One OpenMM simulation with the **type-level** zeroing, plus restraints."""

    def __init__(self, name: str, variant: str = "default") -> None:
        import openmm as mm
        from openmm import unit
        from openmm.app import AmberPrmtopFile

        self.name = name
        spec = GRIDS[name]
        self.dihedrals = tuple(tuple(int(i) for i in q) for q in spec.dihedrals)
        gt = load_ground_truth(name, variant=variant)
        self.instances = tuple(
            tuple(int(i) for i in q) for q in gt.meta["instances"]
        )
        atom_types = [str(t) for t in gt.meta["atom_types"]]
        _driven, zero_keys = zero_target_keys(name)
        zero_set = set(zero_keys)

        prmtop = AmberPrmtopFile(prmtop_path(name))
        system = prmtop.createSystem(constraints=None, removeCMMotion=False)
        for force in system.getForces():
            force.setForceGroup(0)
        n_zeroed = 0
        for force in system.getForces():
            if not isinstance(force, mm.PeriodicTorsionForce):
                continue
            for j in range(force.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(j)
                key = canonical_quartet_key(
                    [atom_types[p1], atom_types[p2], atom_types[p3], atom_types[p4]]
                )
                if key in zero_set:
                    force.setTorsionParameters(j, p1, p2, p3, p4, 1, 0.0, 0.0)
                    n_zeroed += 1
        self.n_zeroed = n_zeroed
        restraint = mm.CustomTorsionForce("k*(1-cos(theta-theta0))")
        restraint.addGlobalParameter("k", FORCE_CONSTANT_KJ)
        restraint.addPerTorsionParameter("theta0")
        for quad in self.dihedrals:
            restraint.addTorsion(*[int(i) for i in quad], [0.0])
        restraint.setForceGroup(RESTRAINT_GROUP)
        system.addForce(restraint)
        integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
        self.sim = mm.app.Simulation(prmtop.topology, system, integrator)
        self.restraint = restraint
        self.unit = unit

    def minimize(self, target: Sequence[float], positions: np.ndarray):
        unit = self.unit
        for i, quad in enumerate(self.dihedrals):
            self.restraint.setTorsionParameters(
                i, *[int(a) for a in quad], [float(math.radians(float(target[i])))]
            )
        self.restraint.updateParametersInContext(self.sim.context)
        self.sim.context.setPositions(
            np.asarray(positions, dtype=float) * 0.1 * unit.nanometer
        )
        self.sim.minimizeEnergy(
            tolerance=TOLERANCE_KJ_NM * unit.kilojoule_per_mole / unit.nanometer,
            maxIterations=MAX_ITERATIONS,
        )
        state = self.sim.context.getState(getEnergy=True, getPositions=True)
        total = state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
        pen = (
            self.sim.context.getState(getEnergy=True, groups={RESTRAINT_GROUP})
            .getPotentialEnergy()
            .value_in_unit(unit.kilocalorie_per_mole)
        )
        pos = np.asarray(
            state.getPositions(asNumpy=True).value_in_unit(unit.angstrom), dtype=float
        )
        return float(total - pen), float(pen), pos


_WORKER: Optional[_Minimizer] = None


def _init_worker(name: str, variant: str = "default") -> None:
    global _WORKER
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    logging.basicConfig(level=logging.ERROR)
    _WORKER = _Minimizer(name, variant=variant)


def _node(task):
    from parametrizani2.topology import measure_dihedrals

    assert _WORKER is not None
    i, target, positions = task
    if positions is None or not np.all(np.isfinite(positions)):
        return i, None, None, None, None, "no_geometry"
    try:
        e, pen, pos = _WORKER.minimize(target, positions)
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
        return i, None, None, None, None, f"{type(exc).__name__}: {exc}"
    angles = measure_dihedrals(pos, list(_WORKER.dihedrals))
    inst = measure_dihedrals(pos, list(_WORKER.instances))
    err = float(
        np.max(np.abs(wrap_deg(np.asarray(angles) - np.asarray(target, float))))
    )
    reason = ""
    if not math.isfinite(e):
        reason = "non-finite MM energy"
    elif err > ANGLE_TOL_DEG:
        reason = f"restrained minimum sits {err:.2f} deg from the target"
    return i, e, pen, list(angles), list(inst), reason


def build(
    name: str,
    workers: int = 8,
    limit: Optional[int] = None,
    variant: str = "default",
) -> Dict[str, Any]:
    """Compute and write the type-level sidecar for one grid."""
    from benchmarks.ground_truth.loader import _resolve_root

    out_root = _resolve_root(None, variant)
    gt = load_ground_truth(name, variant=variant, with_geometries=True)
    n = gt.n_points if limit is None else min(int(limit), gt.n_points)
    targets = np.asarray(gt.arrays["target"], dtype=float)
    geoms = np.asarray(gt.geometries["geom_mm"], dtype=float)
    driven, zero_keys = zero_target_keys(name)
    tasks = [(i, tuple(targets[i]), geoms[i]) for i in range(n)]

    probe = _Minimizer(name, variant=variant)
    n_zeroed = probe.n_zeroed
    del probe

    d = gt.d
    n_inst = len(gt.meta["instances"])
    # this script measures instance j as meta["instances"][j], while the grid's
    # own columns are ordered by meta["instance_keys"].  They coincide on a
    # complete grid, but assert it rather than assume it: a mismatch would make
    # the sidecar's instance columns silently disagree with the grid's, which
    # is the DESIGN 5.2 failure mode all over again.
    keys = [int(k) for k in gt.meta.get("instance_keys", [])]
    if keys and keys != list(range(n_inst)):
        raise ValueError(
            f"{name}: meta['instance_keys'] is {keys}, not 0..{n_inst - 1}, so "
            "the sidecar's instance columns would not line up with the grid's. "
            "Refusing to write a file whose keying cannot be trusted."
        )
    e_mm = np.full(gt.n_points, np.nan)
    pen = np.full(gt.n_points, np.nan)
    ang = np.full((gt.n_points, d), np.nan)
    inst = np.full((gt.n_points, max(n_inst, 1)), np.nan)
    ok = np.zeros(gt.n_points, dtype=bool)
    reasons = np.array([""] * gt.n_points, dtype=object)

    t0 = time.time()
    rows = []
    if workers > 1:
        import multiprocessing as mp

        pctx = mp.get_context("spawn")
        with pctx.Pool(
            processes=int(workers),
            initializer=_init_worker,
            initargs=(name, variant),
        ) as pool:
            for j, row in enumerate(pool.imap_unordered(_node, tasks, chunksize=16), 1):
                rows.append(row)
                if j % max(1, n // 10) == 0:
                    logger.info("  %s: %d/%d", name, j, n)
    else:
        _init_worker(name, variant)
        rows = [_node(t) for t in tasks]

    for i, e, p, a, s, reason in rows:
        reasons[i] = reason
        if e is None:
            continue
        e_mm[i] = e
        pen[i] = p
        ang[i] = a
        inst[i, : len(s)] = s
        ok[i] = not reason

    # the comparison that matters, over the nodes usable on both surfaces
    m = gt.mask() & ok
    diff = np.where(m, np.asarray(gt.arrays["e_mm"], float) - e_mm, np.nan)
    fin = diff[np.isfinite(diff)]
    stats = {
        "n": int(fin.size),
        "mean": float(np.mean(fin)) if fin.size else None,
        "median": float(np.median(fin)) if fin.size else None,
        "centred_rms": (
            float(np.sqrt(np.mean((fin - np.mean(fin)) ** 2))) if fin.size else None
        ),
        "max_abs": float(np.max(np.abs(fin))) if fin.size else None,
    }
    meta = {
        "molecule": name,
        "zeroing": "atom_types",
        "note": "type-level-zeroed E_MM, computed as an EXTRA alongside the "
                "grid's index-level e_mm; see this script's docstring",
        "driven_quartet_keys": driven,
        "zero_target_quartet_keys": zero_keys,
        "n_zeroed_terms": int(n_zeroed),
        "started_from": "geom_mm (the index-level restrained minimum at the "
                        "same target); the generator's own output geometry is "
                        "not stored in the grids",
        "instances": [list(map(int, q)) for q in gt.meta["instances"]],
        "instance_keys": list(gt.meta.get("instance_keys", [])),
        "instance_level": "atom_index",
        "instance_level_note": "the instance list is the grid's own atom-INDEX "
                               "list, measured on the type-level-zeroed "
                               "geometry; the type-level list that MATCHES "
                               "this zeroing is "
                               "in topology/<name>_instances.json and is "
                               "what a fully consistent shared fit needs",
        "n_instances": int(n_inst),
        "instance_quartets_note": (
            "instance_quartets[j] is the (i,j,k,l) atom-index quartet of "
            "column j of angles_instances_mm. Key by this array, not by "
            "position in any list you happen to hold."
        ),
        "restraint": "CustomTorsionForce k*(1-cos(theta-theta0)), k=1000 kJ/mol",
        "tolerance_kJ_per_mol_nm": TOLERANCE_KJ_NM,
        "accept_angle_tol_deg": ANGLE_TOL_DEG,
        "index_minus_type_e_mm": stats,
        "n_ok": int(np.sum(ok)),
        "n_points": int(gt.n_points),
        "wall_time": time.time() - t0,
        "grid_strategy": gt.meta.get("geometry", {}).get("strategy"),
        "grid_variant": variant,
    }
    out = os.path.join(out_root, f"{name}_emm_typelevel.npz")
    np.savez_compressed(
        out,
        e_mm=e_mm,
        e_mm_restraint=pen,
        angles_mm=ang,
        angles_instances_mm=inst,
        instance_quartets=np.asarray(
            [list(map(int, q)) for q in gt.meta["instances"]], dtype=np.int64
        ).reshape(-1, 4),
        ok=ok,
        reason=reasons,
        point_id=np.asarray(gt.arrays["point_id"]),
        target=targets,
        meta_json=np.array(json.dumps(meta), dtype=object),
    )
    logger.info(
        "%s: %d/%d ok, %d terms zeroed (vs %d index-level); index-minus-type "
        "E_MM mean %+.4f, centred RMS %.4f, max %.4f; %.1f s -> %s",
        name,
        meta["n_ok"],
        gt.n_points,
        n_zeroed,
        len(gt.meta["instances"]),
        stats["mean"] or float("nan"),
        stats["centred_rms"] or float("nan"),
        stats["max_abs"] or float("nan"),
        meta["wall_time"],
        os.path.relpath(out, REPO),
    )
    return meta


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=sorted(GRIDS) + ["all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--variant",
        default="default",
        help="which grid to build the sidecar for: default (multi-start) or "
        "singlestart (the superseded grids, for the comparison table)",
    )
    ap.add_argument(
        "--out",
        default=os.path.join(
            REPO, "reports", "data", "ground_truth_type_level_emm.json"
        ),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    names = sorted(GRIDS) if args.molecule == "all" else [args.molecule]
    results = {
        n: build(n, workers=args.workers, limit=args.limit, variant=args.variant)
        for n in names
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload: Dict[str, Any] = {
        "generated_by": "benchmarks/ground_truth/type_level_emm.py",
        "grids": {},
    }
    if os.path.exists(args.out):
        try:
            with open(args.out) as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            pass
    payload.setdefault("grids", {})
    for n, r in results.items():
        payload["grids"][f"{n}/{args.variant}"] = r
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
