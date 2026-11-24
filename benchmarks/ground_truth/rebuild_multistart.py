#!/usr/bin/env python
"""
Rebuild the ground-truth dihedral grids **multi-start**.

The committed grids were generated single-start: one ETKDG+MMFF geometry per
node, one constrained ANI-2x optimization.  ``hysteresis.py`` measures what
that costs on the grid nodes themselves -- on butanol ``d=2`` the committed
``E_ref`` sits a *target-dependent* 0.47 kcal/mol (mean-centred RMS) above the
lowest branch reachable at the same target, which is larger than the
full-grid-fit floor those grids are used to measure.  A reference surface with
more error than the thing it measures is not a reference surface.

This script regenerates every node with the project's decided default
(DESIGN.md 4.1): ``conformers.make_generator`` with ``n_starts = 4`` genuinely
different starts, selecting the lowest ``E_ref`` through
``reference.ReferenceOptimizer.score``.  **Exactly one thing changes** -- the
geometry handed to the three expensive stages:

* reference: ``reference.ReferenceOptimizer``, ``optimizer="LBFGS"``,
  ``fmax=0.01`` eV/A, ``steps=500``, ``angle_tol=1`` deg -- the old grids'
  protocol, in the shipped class rather than ``generate.AniReferenceEngine``.
  The only difference is model precision (float64 here, TorchANI's float32
  default there), which ``hysteresis.py`` measures directly as
  ``stored_minus_replica``, and the shipped class's extra guards
  (non-convergence, non-finite, stereo flip) which the old engine lacked.
* MM: ``generate.OpenMMEngine`` **verbatim**, so ``E_MM``, ``E_GAFF2``, the
  restraint convention and the index-level zeroing are untouched.  The
  index-vs-type zeroing defect is *documented and quantified* elsewhere
  (``ship_topology.py``, ``emm_reproduction.py``), deliberately **not** fixed
  here: changing two things at once would make the old->new delta
  unattributable.
* the target list, its order and the export schema are
  ``generate.export_grid``'s, so node ``i`` of the new grid is node ``i`` of
  the old one and a node-by-node difference map is well defined.

The multi-start branch gap lands in each point's metadata for free
(``gen_branch_gap``, ``gen_n_usable``, ``gen_selected``), because
``driver.PointComputer`` pulls the generator's ``last_result``.

Usage
-----
    python benchmarks/ground_truth/rebuild_multistart.py --molecule butane --workers 10
    python benchmarks/ground_truth/rebuild_multistart.py --molecule all --workers 10

Resumable: every point is appended to a ``PointStore`` under
``work/ground_truth_ms/<name>/store`` and fsync-ed, so killing the job is
safe and a re-run recomputes nothing.  The NPZ pair is written to
``work/ground_truth_ms/export`` (a staging directory); promoting it over the
committed grids is a separate, explicit step (``--promote``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.generate import (  # noqa: E402
    GRIDS,
    OpenMMEngine,
    build_topology,
    export_grid,
    torsion_instances,
)
from parametrizani2.conformers import (  # noqa: E402
    ConformerSettings,
    MoleculeContext,
    make_generator,
    nondriven_rotamer_torsions,
)
from parametrizani2.driver import PointComputer, compute_target_list  # noqa: E402
from parametrizani2.reference import ReferenceOptimizer, ReferenceSettings  # noqa: E402
from parametrizani2.sampling import full_grid  # noqa: E402
from parametrizani2.store import PointStore  # noqa: E402
from parametrizani2.types import DihedralSpec  # noqa: E402

logger = logging.getLogger("rebuild_multistart")

#: the grids' ETKDG template seed, so the molecule template is theirs
TEMPLATE_SEED = 0xF00D

#: staging tree, gitignored
WORK_ROOT = os.path.join(REPO, "work", "ground_truth_ms")
STAGING = os.path.join(WORK_ROOT, "export")

#: where the single-start grids are preserved
LEGACY_DIR = os.path.join(HERE, "singlestart")


# ==========================================================================
# the reference adapter
# ==========================================================================


@dataclass
class ReferenceAdapter:
    """``ReferenceOptimizer`` with the old NPZ's metadata spelling.

    ``generate.export_grid`` reads the per-node reference instance angles from
    ``meta['ref_instance_angles']``, which is what
    ``generate.AniReferenceEngine`` produced.  ``ReferenceOptimizer.optimize``
    calls the same list ``angles_instances``.  This adapter adds the old alias
    so the exported NPZ keeps **exactly** the committed schema, and nothing
    downstream has to know which engine produced the grid.
    """

    optimizer: ReferenceOptimizer

    @property
    def name(self) -> str:
        return self.optimizer.name

    def optimize(self, target, positions):
        out = self.optimizer.optimize(target, positions)
        meta = dict(out.meta or {})
        if "angles_instances" in meta:
            meta["instance_angles"] = list(meta["angles_instances"])
        out.meta = meta
        return out

    def score(self, target, positions):
        return self.optimizer.score(target, positions)


# ==========================================================================
# the picklable factory
# ==========================================================================


@dataclass
class MultiStartFactory:
    """One :class:`PointComputer` per worker, multi-start geometry source."""

    name: str
    molblock: str
    numbers: Tuple[int, ...]
    prmtop_path: str
    dihedrals: Tuple[Tuple[int, int, int, int], ...]
    labels: Tuple[str, ...]
    instances: Tuple[Tuple[int, int, int, int], ...]
    n_starts: int = 4
    base_seed: int = 1000
    fmax: float = 0.01
    steps: int = 500

    def __call__(self) -> PointComputer:
        ctx = MoleculeContext(
            molblock=self.molblock, dihedrals=self.dihedrals, names=self.labels
        )
        refopt = ReferenceOptimizer(
            ctx,
            instances=self.instances,
            settings=ReferenceSettings(
                backend="ani2x",
                optimizer="LBFGS",
                fmax=self.fmax,
                steps=self.steps,
                dtype="float64",
                n_threads=1,
                angle_tol_deg=1.0,
                check_structure=True,
                # must exceed n_starts so the winning start's optimization is
                # still memoized when PointComputer asks for it: a complete
                # point then costs n_starts reference optimizations, not n+1
                cache_size=max(8, 2 * int(self.n_starts)),
            ),
        )
        adapter = ReferenceAdapter(refopt)
        settings = ConformerSettings(
            n_starts=int(self.n_starts),
            base_seed=int(self.base_seed),
            selection="e_ref",
        )
        generator = make_generator(ctx, settings=settings, scorer=refopt.score)
        mm_engine = OpenMMEngine(
            prmtop_path=self.prmtop_path,
            dihedrals=self.dihedrals,
            instances=self.instances,
        )
        return PointComputer(
            generator,
            adapter,
            mm_engine,
            strategy=f"multi-start/rdkit-sequential(n_starts={self.n_starts})",
        )


# ==========================================================================
# the driver
# ==========================================================================


def rebuild(
    name: str,
    workers: int = 8,
    n_starts: int = 4,
    base_seed: int = 1000,
    limit: Optional[int] = None,
    out_dir: str = STAGING,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Regenerate one grid multi-start and export it to ``out_dir``."""
    spec = GRIDS[name]
    work_dir = os.path.join(WORK_ROOT, name)
    os.makedirs(work_dir, exist_ok=True)
    topo = build_topology(spec, os.path.join(REPO, "work", "ground_truth", name))
    instances = torsion_instances(topo["molblock"], spec.dihedrals)
    targets = full_grid(spec.d, spec.step_deg)
    if limit:
        targets = targets[: int(limit)]

    ctx = MoleculeContext.from_smiles(
        spec.smiles,
        [tuple(int(i) for i in q) for q in spec.dihedrals],
        list(spec.labels),
        random_seed=TEMPLATE_SEED,
    )
    rotamers = nondriven_rotamer_torsions(ctx)
    logger.info(
        "%s: d=%d, step=%.0f deg, %d nodes, %d starts, %d non-driven rotamer(s) %s",
        name,
        spec.d,
        spec.step_deg,
        len(targets),
        n_starts,
        len(rotamers),
        [tuple(int(i) for i in q) for q in rotamers],
    )
    if dry_run:
        return {
            "spec": name,
            "n_points": len(targets),
            "n_starts": n_starts,
            "dry_run": True,
        }

    specs = [
        DihedralSpec(
            indices=tuple(int(i) for i in quad),
            atom_types=tuple(topo["atom_types"][int(i)] for i in quad),
            name=label,
        )
        for quad, label in zip(spec.dihedrals, spec.labels)
    ]
    meta = {
        "molecule": spec.name,
        "smiles": spec.smiles,
        "d": spec.d,
        "grid_step_deg": spec.step_deg,
        "n_grid_points": int(round(360.0 / spec.step_deg)) ** spec.d,
        "dihedrals": [list(map(int, q)) for q in spec.dihedrals],
        "dihedral_labels": list(spec.labels),
        "quartet_keys": [s.quartet_key for s in specs],
        "atom_types": topo["atom_types"],
        "numbers": topo["numbers"],
        "natoms": topo["natoms"],
        "instances": [list(map(int, q)) for q in instances],
        "instance_level": "atom_index (quartets sharing a driven central "
                          "bond). The set mm.py zeroes is the atom-TYPE level "
                          "one; both are shipped in "
                          "benchmarks/ground_truth/topology/<name>_instances.json",
        "topology_shipped": f"benchmarks/ground_truth/topology/{spec.name}.prmtop",
        "reference": {
            "backend": "torchani ANI-2x (CPU)",
            "engine": "parametrizani2.reference.ReferenceOptimizer",
            "constraint": "ase.constraints.FixInternals, all d dihedrals",
            "optimizer": "ase.optimize.LBFGS",
            "fmax_eV_per_A": 0.01,
            "max_steps": 500,
            "angle_tol_deg": 1.0,
            "dtype": "float64",
            "check_structure": True,
        },
        "mm": {
            "force_field": "gaff2 (antechamber AM1-BCC + parmchk2 + tleap)",
            "engine": "benchmarks.ground_truth.generate.OpenMMEngine (verbatim)",
            "constraints": None,
            "nonbonded": "NoCutoff (gas phase)",
            "restraint": "CustomTorsionForce k*(1-cos(theta-theta0)), k=1000 kJ/mol",
            "restraint_energy": "removed from e_mm; kept as e_mm_restraint",
            "zeroed": "all torsions sharing a driven central bond BY ATOM INDEX "
                      "(unchanged from the single-start grids; mm.py's default "
                      "is the atom-TYPE level, see instance_level)",
            "tolerance_kJ_per_mol_nm": 0.001,
            "gaff2_baseline": "same minimization with torsions NOT zeroed (e_gaff2)",
            "accept_angle_tol_deg": 10.0,
            "penalty_warn_kcal": 0.5,
        },
        "geometry": {
            "strategy": "multi-start/rdkit-sequential",
            "n_starts": int(n_starts),
            "base_seed": int(base_seed),
            "selection": "e_ref (lowest reference energy over the starts)",
            "nondriven_rotamers": [
                [int(i) for i in q] for q in rotamers
            ],
            "detail": "parametrizani2.conformers.make_generator: n_starts "
                      "RDKitSequentialGenerator members, each a fresh ETKDGv3 "
                      "embed (seed base_seed + 97*k) with a preset of every "
                      "non-driven rotamer, SetDihedralDeg per driven dihedral, "
                      "restrained MMFF on all d torsions; the member with the "
                      "lowest constrained ANI-2x energy wins (DESIGN.md 4.1)",
            "supersedes": "rdkit-sequential (single start); the single-start "
                          "grids are kept in benchmarks/ground_truth/singlestart/",
        },
        "note": spec.note,
    }

    store_dir = os.path.join(work_dir, "store")
    store = PointStore.open_or_create(
        store_dir, meta=meta, natoms=topo["natoms"], check_compatible=True
    )
    store.update_meta(meta)
    factory = MultiStartFactory(
        name=name,
        molblock=ctx.molblock,
        numbers=tuple(int(z) for z in topo["numbers"]),
        prmtop_path=topo["prmtop"],
        dihedrals=tuple(tuple(int(i) for i in q) for q in spec.dihedrals),
        labels=tuple(str(x) for x in spec.labels),
        instances=tuple(tuple(int(i) for i in q) for q in instances),
        n_starts=int(n_starts),
        base_seed=int(base_seed),
    )
    t0 = time.time()
    stats = compute_target_list(
        targets,
        computer_factory=factory,
        computer=None if workers > 1 else factory(),
        store=store,
        n_workers=int(workers),
        batch_size=max(8, int(workers) * 4),
        progress_every=max(20, int(workers) * 8),
    )
    stats["wall_time_total"] = time.time() - t0
    stats["molecule"] = name
    stats["n_starts"] = int(n_starts)
    stats["n_in_store"] = len(store)
    stats["n_ok_in_store"] = len(store.ok_points())
    stats["n_failed_in_store"] = len(store.failed_points())
    stats["failure_summary"] = store.failure_summary()
    stats["total_point_cpu_seconds"] = float(sum(p.wall_time for p in store.points))
    gaps = [
        float(p.meta["gen_branch_gap"])
        for p in store.points
        if p.meta and p.meta.get("gen_branch_gap") is not None
    ]
    if gaps:
        g = np.asarray(gaps, dtype=float)
        stats["branch_gap"] = {
            "n": int(g.size),
            "mean": float(np.mean(g)),
            "median": float(np.median(g)),
            "p95": float(np.percentile(g, 95)),
            "max": float(np.max(g)),
        }
    store.update_meta({"generation_stats": stats})
    paths = export_grid(store, spec, out_dir)
    stats["exported"] = paths
    stats["sizes"] = {
        k: (os.path.getsize(v) if v and os.path.exists(v) else None)
        for k, v in paths.items()
    }
    store.update_meta({"export": {"paths": paths, "sizes": stats["sizes"]}})
    store.close()
    logger.info("%s: %s", name, json.dumps(
        {k: v for k, v in stats.items() if k != "exported"}, indent=2, default=str
    ))
    return stats


def promote(names: Sequence[str], staging: str = STAGING) -> Dict[str, Any]:
    """Move the single-start grids aside and install the multi-start ones.

    The old files go to ``benchmarks/ground_truth/singlestart/`` -- a
    subdirectory, so ``loader.available()`` does not pick them up as extra
    grids, and ``load_ground_truth(name, root=...)`` reads them unchanged.
    """
    os.makedirs(LEGACY_DIR, exist_ok=True)
    moved: Dict[str, Any] = {}
    for name in names:
        for suffix in ("_grid.npz", "_geoms.npz"):
            cur = os.path.join(HERE, f"{name}{suffix}")
            old = os.path.join(LEGACY_DIR, f"{name}{suffix}")
            new = os.path.join(staging, f"{name}{suffix}")
            if not os.path.exists(new):
                raise FileNotFoundError(f"nothing staged at {new}")
            if os.path.exists(cur) and not os.path.exists(old):
                shutil.move(cur, old)
                moved[f"{name}{suffix}"] = os.path.relpath(old, REPO)
            shutil.copyfile(new, cur)
    return moved


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=sorted(GRIDS) + ["all"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default=STAGING)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--promote",
        action="store_true",
        help="install the staged grids over the committed ones, keeping the "
        "single-start files in benchmarks/ground_truth/singlestart/",
    )
    ap.add_argument(
        "--stats-out",
        default=os.path.join(REPO, "reports", "data", "ground_truth_rebuild.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    names = sorted(GRIDS) if args.molecule == "all" else [args.molecule]
    if args.promote:
        moved = promote(names, staging=args.out_dir)
        logger.info("promoted %s; preserved %s", names, json.dumps(moved, indent=2))
        return 0

    os.makedirs(args.out_dir, exist_ok=True)
    out: Dict[str, Any] = {}
    for name in names:
        out[name] = rebuild(
            name,
            workers=args.workers,
            n_starts=args.n_starts,
            base_seed=args.base_seed,
            limit=args.limit,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
        )
    if not args.dry_run:
        os.makedirs(os.path.dirname(args.stats_out), exist_ok=True)
        existing: Dict[str, Any] = {}
        if os.path.exists(args.stats_out):
            try:
                with open(args.stats_out) as fh:
                    existing = json.load(fh)
            except (OSError, json.JSONDecodeError):
                existing = {}
        grids = dict(existing.get("grids", {}))
        grids.update(out)
        with open(args.stats_out, "w") as fh:
            json.dump(
                {
                    "generated_by": "benchmarks/ground_truth/rebuild_multistart.py",
                    "n_starts": int(args.n_starts),
                    "base_seed": int(args.base_seed),
                    "grids": grids,
                },
                fh,
                indent=2,
                default=str,
            )
        logger.info("wrote %s", args.stats_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
