#!/usr/bin/env python
"""Production's MM side, one start against every available start, on a fresh fit.

    OMP_NUM_THREADS=1 python benchmarks/validation/mm_starts_production.py \
        --molecule butanol --n-points 96 --workers 8

The ground-truth grids' MM side was not branch-consistent
(``benchmarks/ground_truth/branch_consistent_emm.py``): each node was
minimised from one start, chosen for its reference energy.  The production
pipeline has the same structure.  ``driver.PointComputer.compute`` hands the
MM engine the geometry the multi-start generator selected on ``E_ref``, and
``mm.RestrainedMinimizer`` minimises from it alone.  The other generator
candidates and the reference-relaxed geometry are computed and discarded.

``mm.MMSettings.mm_starts = "all_available"`` minimises from all of them and
keeps the lowest restrained objective.  This script measures what that does
on a **fresh** run of the production stages -- the CLI's own factories
(``conformers.make_geometry_source``, ``reference.make_reference_engine``,
``mm.make_mm_engine``) on a molecule prepared by
``topology.prepare_molecule`` exactly as ``parametrizani2 fit`` prepares it,
at the first ``--n-points`` targets of the production sampler
(``SamplingSettings()``: Sobol, 15 deg, seed 0):

* per point, ``single`` against ``all_available``: ``E_MM``, the restrained
  objective, which start won, and the MM-side and whole-point wall time;
* ``E_ref`` must be identical between the two runs (the reference side does
  not see the knob), which is asserted;
* the production fit (``FitSettings()``, ``shared`` mode through the
  inventory) on each point set, scored on the full ground-truth grid of the
  same molecule (type-level ``E_MM`` at ``geom_mm``, as the published floors
  are) -- the "fresh small fit" comparison.

Nothing here changes a default.  CPU, one thread per worker.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
import warnings
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("mm_starts_production")

DEFAULT_OUT = os.path.join(REPO, "reports", "data", "mm_starts_production.json")

MOLECULES = {
    "butanol": ("CCCCO", ((0, 1, 2, 3), (1, 2, 3, 4))),
    "ccssco": ("CCSSCO", ((0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5))),
}


class _Factory:
    """Picklable ``PointComputer`` factory: the CLI's three stage factories."""

    def __init__(self, context: Dict[str, Any], mm_starts: str) -> None:
        self.context = context
        self.mm_starts = mm_starts

    def __call__(self):
        from parametrizani2.conformers import make_geometry_source
        from parametrizani2.driver import PointComputer
        from parametrizani2.mm import make_mm_engine
        from parametrizani2.reference import make_reference_engine

        logging.getLogger("parametrizani2").setLevel(logging.ERROR)
        warnings.filterwarnings("ignore")
        geometry = make_geometry_source(**self.context)
        reference = make_reference_engine(**self.context)
        mm = make_mm_engine(**self.context, mm_starts=self.mm_starts)
        return PointComputer(geometry, reference, mm)


def prepare(name: str, work: str):
    from parametrizani2 import topology as topo
    from parametrizani2.types import DihedralSpec

    smiles, quartets = MOLECULES[name]
    prep = topo.prepare_molecule(smiles, os.path.join(work, "prep"))
    specs = topo.resolve_dihedral_specs(
        prep.topology, [DihedralSpec(indices=q, name="") for q in quartets])
    inventory = topo.build_torsion_inventory(prep.topology, specs)
    ctx = {
        "prep": prep, "mol2": prep.mol2, "frcmod": prep.frcmod,
        "prmtop": prep.prmtop, "inpcrd": prep.inpcrd, "pdb": prep.pdb,
        "topology": prep.topology, "specs": specs, "dihedrals": specs,
        "inventory": inventory, "d": len(quartets), "work_dir": work,
        # the CLI's defaults (parametrizani2 fit --help)
        "n_starts": 4, "strategy": "multistart", "warm_step_deg": 15.0,
        "model": "ani2x", "device": "cpu", "fmax": 0.01, "steps": 500,
        "force_constant": 1000.0, "tolerance": 0.001, "mm_mode": "relax",
        "position_constraints": False, "zero_scope": "central_bond",
    }
    return prep, specs, inventory, ctx


def _grid_score(name: str, res) -> float:
    """The fit's correction on the full ground-truth grid, as the floors are."""
    from parametrizani2.fitting import amber_correction

    from benchmarks.validation import gtfit
    from benchmarks.validation.floor_definition import _load, _system

    gt = _load(name, "type")
    sysinfo = _system(name)
    instances = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
    blocks = gtfit.angle_blocks_for(
        instances, gtfit.measure_instance_angles(gt, instances, side="mm"))
    model = np.asarray(gt.e_mm, dtype=float) + amber_correction(res.parameter_sets, blocks)
    return float(gt.rmse_against_reference(model))


def _fit(points, d, specs, inventory, name) -> Dict[str, Any]:
    from parametrizani2.driver import make_fitter
    from parametrizani2.types import FitSettings

    fitter = make_fitter(d, [s.quartet_key for s in specs], FitSettings(),
                         prefer="production", instances=list(inventory.instances),
                         specs=list(specs))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = fitter.fit([p for p in points if p.ok])
    return {
        "design_mode": (str(res.settings.design_mode)
                        if res.settings is not None else None),
        "n_points": int(res.n_points),
        "rmse_train": float(res.rmse_train),
        "rmse_cv": float(res.rmse_cv) if res.rmse_cv is not None else None,
        "term_sets": {k: list(v) for k, v in res.term_sets.items()},
        "n_params": int(res.n_params),
        "ridge_used": float(getattr(res, "ridge_used", 0.0) or 0.0),
        "cancellation_ratio": float(res.cancellation_ratio),
        "rmse_on_full_grid": _grid_score(name, res),
        "warnings": [str(w) for w in (getattr(res, "warnings", None) or [])],
    }


def _stats(a) -> Dict[str, Any]:
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "max": float(a.max()),
            "min": float(a.min()), "mean": float(a.mean()), "sum": float(a.sum())}


def run(name: str, n_points: int, workers: int, work: Optional[str]) -> Dict[str, Any]:
    from parametrizani2.driver import compute_points
    from parametrizani2.sampling import Sampler, SamplingSettings

    work = work or tempfile.mkdtemp(prefix=f"mm_starts_{name}_")
    t0 = time.time()
    prep, specs, inventory, ctx = prepare(name, work)
    d = len(specs)
    ss = SamplingSettings()
    targets = Sampler(d, ss).next_batch(int(n_points))
    ids = list(range(len(targets)))
    out: Dict[str, Any] = {
        "molecule": name, "n_points": len(targets), "sampling": asdict(ss),
        "stage_settings": {k: v for k, v in ctx.items()
                           if isinstance(v, (int, float, str, bool))},
        "prepare_wall_time_s": time.time() - t0, "runs": {},
    }
    points: Dict[str, List[Any]] = {}
    for mode in ("single", "all_available"):
        t1 = time.time()
        pts = compute_points(targets, ids, computer_factory=_Factory(ctx, mode),
                             n_workers=int(workers))
        wall = time.time() - t1
        points[mode] = pts
        out["runs"][mode] = {
            "wall_time_s": wall,
            "n_ok": int(sum(p.ok for p in pts)),
            "reasons": sorted({p.reason for p in pts if not p.ok}),
            "point_wall_time": _stats([p.wall_time for p in pts]),
            "mm_wall_time": _stats([p.meta.get("mm_wall_time") for p in pts]),
            "fit": _fit(pts, d, specs, inventory, name),
        }
        logger.info("%s %s: %d/%d ok, %.0f s", name, mode,
                    out["runs"][mode]["n_ok"], len(pts), wall)

    a, b = points["single"], points["all_available"]
    both = [i for i in range(len(a)) if a[i].ok and b[i].ok]
    e_ref_diff = [abs(a[i].e_ref - b[i].e_ref) for i in both]
    assert max(e_ref_diff, default=0.0) == 0.0, "the reference side moved"
    obj = lambda p: p.e_mm + p.e_mm_restraint  # noqa: E731
    d_obj = np.array([obj(a[i]) - obj(b[i]) for i in both])
    d_emm = np.array([a[i].e_mm - b[i].e_mm for i in both])
    won = [b[i].meta.get("mm_selected_start") for i in both]
    out["comparison"] = {
        "n_both_ok": len(both),
        "e_ref_identical": True,
        "objective_single_minus_all": _stats(d_obj),
        "e_mm_single_minus_all": _stats(d_emm),
        "n_objective_lower_by_more_than_1e-3": int(np.sum(d_obj > 1e-3)),
        "n_objective_higher_by_more_than_1e-6": int(np.sum(d_obj < -1e-6)),
        "n_e_mm_lower_by_more_than_1e-3": int(np.sum(d_emm > 1e-3)),
        "n_e_mm_higher_by_more_than_1e-3": int(np.sum(d_emm < -1e-3)),
        "e_mm_rise_where_it_rose": _stats(-d_emm[d_emm < -1e-3]),
        "won_by": {k: won.count(k) for k in sorted(set(map(str, won)))},
        "n_starts_tried": _stats([b[i].meta.get("mm_n_starts_tried") for i in both]),
        "mm_wall_time_ratio": (
            out["runs"]["all_available"]["mm_wall_time"].get("sum", float("nan"))
            / out["runs"]["single"]["mm_wall_time"].get("sum", float("nan"))),
        "point_wall_time_ratio": (
            out["runs"]["all_available"]["point_wall_time"].get("sum", float("nan"))
            / out["runs"]["single"]["point_wall_time"].get("sum", float("nan"))),
        "per_point": {
            "targets": [list(targets[i]) for i in both],
            "objective_single_minus_all": d_obj.tolist(),
            "e_mm_single_minus_all": d_emm.tolist(),
            "won_by": [str(w) for w in won],
        },
    }
    out["wall_time_s"] = time.time() - t0
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol", choices=sorted(MOLECULES))
    ap.add_argument("--n-points", type=int, default=96)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--work", default=None,
                    help="preparation directory (default: a fresh temp dir)")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("parametrizani2").setLevel(logging.ERROR)
    res = run(args.molecule, args.n_points, args.workers, args.work)
    payload: Dict[str, Any] = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            payload = json.load(fh)
    payload["generated_by"] = "benchmarks/validation/mm_starts_production.py"
    payload.setdefault("molecules", {})
    res["command"] = (f"OMP_NUM_THREADS=1 python benchmarks/validation/"
                      f"mm_starts_production.py --molecule {args.molecule} "
                      f"--n-points {args.n_points} --workers {args.workers}")
    payload["molecules"][args.molecule] = res
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=1, default=str)
    c = res["comparison"]
    logger.info("%s: objective single-all %s; E_MM single-all %s; won_by %s; "
                "MM time x%.2f, point time x%.3f", args.molecule,
                c["objective_single_minus_all"], c["e_mm_single_minus_all"],
                c["won_by"], c["mm_wall_time_ratio"], c["point_wall_time_ratio"])
    for mode, r in res["runs"].items():
        logger.info("%s %s fit: %s", args.molecule, mode, r["fit"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
