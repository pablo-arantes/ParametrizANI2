#!/usr/bin/env python
"""Points to beat default GAFF2, re-measured on the current grids with the
shipped fitter (final re-measurement, 2026-12-10/11).

    caffeinate -i env OMP_NUM_THREADS=1 python \\
        benchmarks/validation/crossing_current.py --molecule all --runs 20 \\
        --seeds 0,1,2,3,4 --workers 6

Writes ``reports/data/remeasure_crossing_<molecule>.json``.

The published headline (README, SUMMARY §2) is "12 / 14.5 / 21 median points
to beat default GAFF2 at d = 1 / 2 / 3", from ``linearity.py``'s crossing
study: ``nominal`` + Sobol, 20 sampling seeds, ``n_min = 4``, batch 1,
measured on grids that predate the branch fixes (butane/butanol 739e5f6,
ccssco **single-start** -- ``linearity_ccssco.json`` records a GAFF2 bar of
3.198, the superseded single-start grid's).  The GAFF2 column carried the
branch defect too, so the bar moved on every grid.

What this script does
---------------------
The same experiment, the same sampler and the same ``n_min``, with three
changes:

* **the current grids** (fourth floor change);
* **the shipped fitter at five CV seeds**: ``FitSettings(random_state=r)``,
  ``r`` in ``--seeds``, greedy search, ``ridge_auto`` on, keyed folds.  So
  each cell is ``runs x seeds`` runs, and the spread reported is over both;
* **two crossing definitions**, both reported:

  ``first_passage``
      the first ``N`` whose full-grid RMSE is below the GAFF2 bar (the
      published definition);
  ``sustained``
      the first ``N`` from which every later refit up to ``n_max`` stays
      below the bar.  Right-censored at ``n_max``: a run that is above the
      bar at ``n_max`` has no sustained crossing and is counted as such.

Censoring from below is stated per cell: ``n_at_n_min`` counts runs whose
first fit (at ``N = n_min``) already beat the bar, which the study cannot
distinguish from an earlier crossing.

Configurations (cells)
----------------------
``index``: the grids' index-level ``e_mm`` and (for ``shared``) the grid's
index-level instance list, exactly as the published study; ``nominal`` and
``shared`` x ``sobol`` and ``grid-random``.

``consistent``: the shipped force-field configuration -- type-level ``E_MM``
with the type-level instance list (``gtfit.consistent_full_grid_fit``'s
design, the one the published floors use) -- ``shared`` x ``sobol``.

Scoring is the full grid (every usable node) against ANI-2x, mean-centred,
with the exported parameter sets, as in ``linearity.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

N_MAX = {"butane": 36, "butanol": 120, "ccssco": 150}
N_MIN = 4  # linearity.genuine_n_min(), the published study's n_min

CELLS = [
    ("index", "nominal", "sobol"),
    ("index", "nominal", "grid-random"),
    ("index", "shared", "sobol"),
    ("index", "shared", "grid-random"),
    ("consistent", "shared", "sobol"),
]

DEFAULT_OUT = os.path.join(REPO, "reports", "data",
                           "remeasure_crossing_{molecule}.json")

_CTX: Dict[Any, Any] = {}


class _Ctx:
    """One molecule x configuration x design mode: points, scorer, fitter."""

    def __init__(self, name: str, config: str, mode: str) -> None:
        from benchmarks.validation import gtfit
        from benchmarks.validation.linearity import load_grid

        self.name, self.config, self.mode = name, config, mode
        if config == "index":
            gt = load_grid(name)
            self.gt = gt
            self.points = gt.as_points()
            self.blocks = gtfit.angle_blocks(gt, mode, "mm")
            self.specs = gtfit.specs_from_grid(gt)
            self.instances = (gtfit.instances_from_grid(gt)
                              if mode == "shared" else None)
        elif config == "consistent":
            from benchmarks.ground_truth.loader import load_ground_truth
            from benchmarks.validation.systems import cached_only

            assert mode == "shared"
            gt = load_ground_truth(name, zeroing="type", with_geometries=True)
            sysinfo = cached_only(name)
            self.gt = gt
            self.specs = gtfit.specs_from_grid(gt)
            self.instances = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
            table = gtfit.measure_instance_angles(gt, self.instances, "mm")
            self.blocks = gtfit.angle_blocks_for(self.instances, table)
            self.points = gtfit.points_with_instances(
                gt, self.instances, "mm", include_geometries=True)
        else:
            raise ValueError(config)
        self.e_mm = np.asarray(self.gt.e_mm, dtype=float)
        self.mask = self.gt.mask()
        self.lookup = {tuple(np.round(r, 6)): i
                       for i, r in enumerate(self.gt.target)}
        self.gaff = float(self.gt.gaff2_baseline_rmse())

    def rmse(self, idx: Sequence[int], random_state: int) -> Dict[str, Any]:
        from dataclasses import replace

        from parametrizani2 import fitting
        from parametrizani2.types import FitSettings

        s = replace(FitSettings(random_state=int(random_state)),
                    design_mode=self.mode, angle_source="mm")
        data = fitting.build_fit_data([self.points[i] for i in idx],
                                      self.specs, self.instances, s)
        res = fitting.fit(data, s)
        model = self.e_mm + fitting.amber_correction(res.parameter_sets,
                                                     self.blocks)
        return {
            "rmse": float(self.gt.rmse_against_reference(model)),
            "n_terms": int(sum(len(p.terms)
                               for p in res.parameter_sets.values())),
            "ridge": float(getattr(res, "ridge_used", 0.0) or 0.0),
        }


def _ctx(name, config, mode) -> _Ctx:
    key = (name, config, mode)
    if key not in _CTX:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _CTX[key] = _Ctx(name, config, mode)
    return _CTX[key]


def _run(args) -> Dict[str, Any]:
    name, config, mode, sampling, seed, rs, n_min, n_max = args
    import logging

    logging.disable(logging.WARNING)
    from parametrizani2.sampling import Sampler, SamplingSettings

    c = _ctx(name, config, mode)
    sampler = Sampler(c.gt.d, SamplingSettings(
        mode=sampling, grid_step_deg=c.gt.step_deg, seed=int(seed)))
    chosen: List[int] = []
    ns: List[int] = []
    rmses: List[float] = []
    nterms: List[int] = []
    while len(chosen) < n_max and not sampler.exhausted:
        for target in sampler.next_batch(1):
            idx = c.lookup.get(tuple(np.round(np.asarray(target), 6)))
            if idx is None or not c.mask[idx]:
                continue
            chosen.append(idx)
        if len(chosen) < n_min:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                r = c.rmse(chosen, rs)
            except Exception:  # noqa: BLE001 - a failed fit is a non-crossing
                r = {"rmse": float("nan"), "n_terms": 0, "ridge": float("nan")}
        ns.append(len(chosen))
        rmses.append(r["rmse"])
        nterms.append(r["n_terms"])
    below = [bool(np.isfinite(v) and v < c.gaff) for v in rmses]
    first = next((n for n, b in zip(ns, below) if b), None)
    sustained = None
    for k in range(len(ns)):
        if all(below[k:]):
            sustained = ns[k]
            break
    return {
        "config": config, "design_mode": mode, "sampling": sampling,
        "seed": int(seed), "random_state": int(rs),
        "first_passage": first, "sustained": sustained,
        "n": ns, "rmse": rmses, "n_terms": nterms,
    }


def _dist(vals: Sequence[Optional[int]]) -> Dict[str, Any]:
    got = np.asarray([v for v in vals if v is not None], dtype=float)
    out: Dict[str, Any] = {"n_runs": len(vals), "n_crossed": int(got.size),
                           "n_never": int(len(vals) - got.size)}
    if got.size:
        out.update({
            "median": float(np.median(got)),
            "p25": float(np.percentile(got, 25)),
            "p75": float(np.percentile(got, 75)),
            "min": int(got.min()), "max": int(got.max()),
            "mean": float(got.mean()), "sd": float(got.std(ddof=1))
            if got.size > 1 else 0.0,
        })
    return out


def run(name: str, runs: int, seeds: Sequence[int], workers: int,
        cells=CELLS) -> Dict[str, Any]:
    from benchmarks.validation.linearity import grid_identity

    n_max = N_MAX[name]
    jobs = [(name, cfg, mode, smp, s, rs, N_MIN, n_max)
            for (cfg, mode, smp) in cells
            for rs in seeds for s in range(runs)]
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            raw = list(pool.map(_run, jobs, chunksize=4))
    else:
        raw = [_run(j) for j in jobs]
    gaff = _ctx(name, "index", "nominal").gaff
    out_cells: Dict[str, Any] = {}
    for (cfg, mode, smp) in cells:
        rr = [r for r in raw if (r["config"], r["design_mode"], r["sampling"])
              == (cfg, mode, smp)]
        fp = [r["first_passage"] for r in rr]
        su = [r["sustained"] for r in rr]
        per_rs = {}
        for rs in seeds:
            sub = [r["first_passage"] for r in rr if r["random_state"] == rs]
            per_rs[str(rs)] = _dist(sub)
        out_cells[f"{cfg}|{mode}|{smp}"] = {
            "config": cfg, "design_mode": mode, "sampling": smp,
            "first_passage": _dist(fp),
            "sustained": _dist(su),
            "first_passage_by_random_state": per_rs,
            "median_of_per_random_state_medians": {
                "min": float(min(v["median"] for v in per_rs.values()
                                 if "median" in v)),
                "max": float(max(v["median"] for v in per_rs.values()
                                 if "median" in v)),
            },
            # censored from below: the first fit already beat the bar
            "n_at_n_min": int(sum(1 for v in fp if v == N_MIN)),
            # censored from above: still above the bar at n_max
            "n_above_bar_at_n_max": int(sum(1 for v in su if v is None)),
        }
    return {
        "molecule": name,
        "generated_by": "benchmarks/validation/crossing_current.py",
        "grid": grid_identity(name),
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "platform": platform.platform()},
        "rmse_gaff2_baseline": gaff,
        "n_min": N_MIN, "n_max": n_max, "batch": 1,
        "runs_per_random_state": int(runs),
        "random_states": [int(s) for s in seeds],
        "fit_settings": "FitSettings(random_state=r) with design_mode and "
                        "angle_source='mm'; periodicities (1,2,3,4,6), "
                        "greedy, ridge_auto on, keyed folds",
        "cells": out_cells,
        "runs_raw": raw,
        "wall_s": time.time() - t0,
    }


def report(res: Dict[str, Any]) -> str:
    lines = [f"{res['molecule']}: GAFF2 bar {res['rmse_gaff2_baseline']:.4f}, "
             f"n_min {res['n_min']}, n_max {res['n_max']}, "
             f"{res['runs_per_random_state']} runs x seeds "
             f"{res['random_states']}"]
    for key, c in res["cells"].items():
        f, s = c["first_passage"], c["sustained"]
        fm = (f"{f['median']:.1f} [{f['p25']:.1f}-{f['p75']:.1f}] min "
              f"{f['min']}" if "median" in f else "-")
        sm = (f"{s['median']:.1f} [{s['p25']:.1f}-{s['p75']:.1f}]"
              if "median" in s else "-")
        pr = c["median_of_per_random_state_medians"]
        lines.append(
            f"  {key:32s} first {fm} (never {f['n_never']}/{f['n_runs']}; "
            f"per-seed medians {pr['min']:.1f}-{pr['max']:.1f}) | sustained "
            f"{sm} (never {s['n_never']}) | at n_min {c['n_at_n_min']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all",
                    choices=["butane", "butanol", "ccssco", "all"])
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--json", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    names = (["butane", "butanol", "ccssco"] if args.molecule == "all"
             else [args.molecule])
    for name in names:
        res = run(name, args.runs, seeds, args.workers)
        res["command"] = " ".join(
            [os.path.relpath(os.path.abspath(__file__), REPO)]
            + list(sys.argv[1:] if argv is None else argv))
        print(report(res), flush=True)
        path = args.json.format(molecule=name)
        with open(path, "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"wrote {os.path.relpath(path, REPO)} ({res['wall_s']:.0f} s)",
              flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
