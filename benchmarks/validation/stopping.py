#!/usr/bin/env python
"""
Phase 3, task 5: settle ``FitSettings.cv_tol``, and test the DESIGN 5.2 gap.

Two questions, one run, because they need the same loop.

**cv_tol (DESIGN 5.1).** Phase 1 measured, on five seeds of butanol only,
that raising ``cv_tol`` from ``1e-4`` to ``0.05`` kcal/mol cut term-set
switches ~10x and the certification point from median N=234 to 94, costing
~0.03 kcal/mol of RMSE.  DESIGN says Phase 3 must settle the default on
**both** the 2-D and 3-D ground truths before it moves.  Done here.

**The nominal/shared gap (DESIGN 5.2).** The loop converges on a ``nominal``
model and ships a ``shared`` one, because the convergence metric cannot be
evaluated in ``shared`` mode on an analytic grid at all (the instance angles
at an uncomputed node are unknowable).  DESIGN lists option (i) -- "accept it
and verify empirically that a nominal-mode stop also certifies the
shared-mode fit" -- and says Phase 3 must at minimum quantify whether (i)
holds.  So at every certification point this script *also* fits the same
points in ``shared`` mode and records how far that fit is from the
shared-mode floor.

The real ``driver.ConvergenceMonitor`` is used, with the shipped
``ConvergenceSettings``, so this is the actual stopping rule and not a
re-implementation of it.

Two numbers are always reported separately, never conflated:
  * **points to reach a good fit** -- within ``--within`` of the floor;
  * **points to certify convergence** -- the monitor fires.

    python benchmarks/validation/stopping.py --molecule butanol
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.validation.gtfit import (  # noqa: E402
    angle_blocks,
    fit_grid,
    full_grid_fit,
)
from parametrizani2.driver import (  # noqa: E402
    ConvergenceMonitor,
    ConvergenceSettings,
    make_fitter,
)
from parametrizani2.sampling import Sampler, SamplingSettings  # noqa: E402
from parametrizani2.types import FitSettings  # noqa: E402

TOLS = (1e-4, 0.01, 0.05)


def _index_by_target(gt) -> Dict[tuple, int]:
    return {tuple(np.round(row, 6)): i for i, row in enumerate(gt.target)}


def run_one(
    gt,
    cv_tol: float,
    seed: int,
    mode: str = "grid-random",
    batch: Optional[int] = None,
    n_max: int = 320,
    reset_window: bool = True,
    corr_statistic: str = "max",
    also_shared: bool = True,
) -> Dict[str, Any]:
    """One run of the real stopping rule, with the shared-mode shadow fit."""
    from parametrizani2.fitting import amber_correction

    d = gt.d
    batch = int(batch or d)
    fs = FitSettings(design_mode="nominal", angle_source="mm", cv_tol=cv_tol)
    fitter = make_fitter(d, quartet_keys=gt.quartet_keys, settings=fs,
                         prefer="production")
    monitor = ConvergenceMonitor(
        d,
        ConvergenceSettings(
            reset_window_on_term_switch=reset_window,
            corr_statistic=corr_statistic,
        ),
    )
    lookup = _index_by_target(gt)
    allp = gt.as_points()
    mask = gt.mask()
    e_mm = np.asarray(gt.e_mm, dtype=float)
    blk_nom = angle_blocks(gt, "nominal", "mm")
    blk_sha = angle_blocks(gt, "shared", "mm") if also_shared else None

    sampler = Sampler(d, SamplingSettings(mode=mode, grid_step_deg=gt.step_deg,
                                          seed=seed))
    chosen: List[int] = []
    n_min = 2 * d * len(fitter.periodicities)
    switches = 0
    prev_terms = None
    certified_at: Optional[int] = None
    rec: Dict[str, Any] = {
        "cv_tol": cv_tol, "seed": seed, "mode": mode,
        "n": [], "rmse_nominal": [], "rmse_shared": [],
        "corr_change": [], "cv": [], "n_terms": [],
    }
    while len(chosen) < n_max and not sampler.exhausted:
        for target in sampler.next_batch(batch):
            idx = lookup.get(tuple(np.round(np.asarray(target), 6)))
            if idx is None or not mask[idx]:
                continue
            chosen.append(idx)
        if len(chosen) < n_min:
            continue
        pts = [allp[i] for i in chosen]
        fit = fitter.fit(pts)
        state = monitor.update(fit, fitter, len(chosen))

        terms = {k: tuple(sorted(v)) for k, v in fit.term_sets.items()}
        if prev_terms is not None and terms != prev_terms:
            switches += 1
        prev_terms = terms

        rmse_nom = float(gt.rmse_against_reference(
            e_mm + amber_correction(fit.parameter_sets, blk_nom)
        ))
        rec["n"].append(len(chosen))
        rec["rmse_nominal"].append(rmse_nom)
        rec["corr_change"].append(
            None if state.corr_change is None else float(state.corr_change)
        )
        rec["cv"].append(None if state.cv_rmse is None else float(state.cv_rmse))
        rec["n_terms"].append(
            int(sum(len(p.terms) for p in fit.parameter_sets.values()))
        )
        if also_shared:
            try:
                sh = fit_grid(gt, pts, None, "shared", "mm", cv_tol=cv_tol)
                rmse_sha = float(gt.rmse_against_reference(
                    e_mm + amber_correction(sh.parameter_sets, blk_sha)
                ))
            except Exception:  # noqa: BLE001
                rmse_sha = float("nan")
            rec["rmse_shared"].append(rmse_sha)

        if state.converged and certified_at is None:
            certified_at = len(chosen)
            rec["certified_at"] = certified_at
            rec["rmse_nominal_at_certification"] = rmse_nom
            if also_shared:
                rec["rmse_shared_at_certification"] = rec["rmse_shared"][-1]
            rec["term_switches_before_certification"] = switches
            rec["n_terms_at_certification"] = rec["n_terms"][-1]
            break
    rec["term_switches_total"] = switches
    rec.setdefault("certified_at", None)
    return rec


def _worker(args):
    (name, root, cv_tol, seed, mode, batch, n_max, reset, stat, shared) = args
    gt = load_ground_truth(name, root=root)
    return run_one(gt, cv_tol, seed, mode, batch, n_max, reset, stat, shared)


def study(
    name: str,
    tols: Sequence[float] = TOLS,
    runs: int = 10,
    mode: str = "grid-random",
    n_max: int = 320,
    within: float = 0.1,
    root: Optional[str] = None,
    workers: int = 9,
    variants: bool = True,
) -> Dict[str, Any]:
    gt = load_ground_truth(name, root=root)
    _nom, floor_nom = full_grid_fit(gt, "nominal", "mm")
    _sha, floor_sha = full_grid_fit(gt, "shared", "mm")
    out: Dict[str, Any] = {
        "molecule": name,
        "d": gt.d,
        "n_grid_nodes": gt.n_points,
        "gaff2": float(gt.gaff2_baseline_rmse()),
        "floor_nominal": floor_nom,
        "floor_shared": floor_sha,
        "within": within,
        "runs": runs,
        "mode": mode,
        "n_max": n_max,
        "tols": list(tols),
        "by_tol": {},
        "variants": {},
    }

    jobs = [
        (name, root, t, s, mode, None, n_max, True, "max", True)
        for t in tols for s in range(runs)
    ]
    results: Dict[float, List[Dict]] = {t: [] for t in tols}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for rec in pool.map(_worker, jobs):
                results[rec["cv_tol"]].append(rec)
    else:
        for job in jobs:
            rec = _worker(job)
            results[rec["cv_tol"]].append(rec)

    for t in tols:
        recs = results[t]
        cert = [r["certified_at"] for r in recs]
        fired = [c for c in cert if c is not None]
        sw = [r["term_switches_total"] for r in recs]
        rn = [r.get("rmse_nominal_at_certification") for r in recs]
        rs = [r.get("rmse_shared_at_certification") for r in recs]
        rn = [v for v in rn if v is not None]
        rs = [v for v in rs if v is not None and np.isfinite(v)]
        # "points to reach a good fit", same runs, for the side-by-side
        reach_nom, reach_sha = [], []
        for r in recs:
            got = None
            for n, v in zip(r["n"], r["rmse_nominal"]):
                if v <= floor_nom + within:
                    got = n
                    break
            reach_nom.append(got)
            got = None
            for n, v in zip(r["n"], r.get("rmse_shared", [])):
                if np.isfinite(v) and v <= floor_sha + within:
                    got = n
                    break
            reach_sha.append(got)
        out["by_tol"][str(t)] = {
            "n_fired": len(fired),
            "n_runs": len(recs),
            "certify_median": None if not fired else float(np.median(fired)),
            "certify_min": None if not fired else int(min(fired)),
            "certify_max": None if not fired else int(max(fired)),
            "term_switches_min": int(min(sw)) if sw else None,
            "term_switches_max": int(max(sw)) if sw else None,
            "term_switches_median": float(np.median(sw)) if sw else None,
            "rmse_nominal_at_cert_median": None if not rn else float(np.median(rn)),
            "rmse_nominal_at_cert_range": None if not rn else [float(min(rn)), float(max(rn))],
            "rmse_shared_at_cert_median": None if not rs else float(np.median(rs)),
            "rmse_shared_at_cert_range": None if not rs else [float(min(rs)), float(max(rs))],
            "excess_nominal_at_cert": None if not rn else float(np.median(rn)) - floor_nom,
            "excess_shared_at_cert": None if not rs else float(np.median(rs)) - floor_sha,
            "reach_nominal_median": None if not [x for x in reach_nom if x] else float(
                np.median([x for x in reach_nom if x])),
            "reach_shared_median": None if not [x for x in reach_sha if x] else float(
                np.median([x for x in reach_sha if x])),
            "reach_shared_failed": sum(1 for x in reach_sha if x is None),
            "runs": recs,
        }

    # the two criterion variants DESIGN 5.1 tabulates, at the shipped cv_tol
    if variants:
        for label, kw in (
            ("no_window_reset", dict(reset=False, stat="max")),
            ("corr_statistic_median", dict(reset=True, stat="median")),
        ):
            jobs = [
                (name, root, TOLS[0], s, mode, None, n_max,
                 kw["reset"], kw["stat"], False)
                for s in range(runs)
            ]
            recs = []
            if workers > 1:
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    recs = list(pool.map(_worker, jobs))
            else:
                recs = [_worker(j) for j in jobs]
            fired = [r["certified_at"] for r in recs if r["certified_at"]]
            out["variants"][label] = {
                "n_fired": len(fired),
                "n_runs": len(recs),
                "certify_median": None if not fired else float(np.median(fired)),
                "term_switches_median": float(
                    np.median([r["term_switches_total"] for r in recs])
                ),
            }
    return out


def report(res: Dict) -> str:
    lines = [
        f"Stopping rule and cv_tol: {res['molecule']} (d={res['d']}, "
        f"{res['n_grid_nodes']} nodes, {res['mode']}, {res['runs']} runs, "
        f"cap N={res['n_max']})",
        f"  GAFF2 {res['gaff2']:.4f}   floor nominal {res['floor_nominal']:.4f}"
        f"   floor shared {res['floor_shared']:.4f}",
        "",
        "  cv_tol    fired  certify N (med/min/max)  switches(med,range)  "
        "RMSE@cert nom   shared   reach nom  reach shared",
    ]
    for t, m in res["by_tol"].items():
        def g(x, p=4):
            return "   -  " if x is None else f"{x:.{p}f}"
        lines.append(
            f"  {t:<9s} {m['n_fired']}/{m['n_runs']}   "
            f"{str(m['certify_median']):>6s} {str(m['certify_min']):>5s} "
            f"{str(m['certify_max']):>5s}      "
            f"{str(m['term_switches_median']):>5s} "
            f"[{m['term_switches_min']},{m['term_switches_max']}]      "
            f"{g(m['rmse_nominal_at_cert_median'])}  "
            f"{g(m['rmse_shared_at_cert_median'])}   "
            f"{str(m['reach_nominal_median']):>8s}  "
            f"{str(m['reach_shared_median']):>8s}"
        )
    lines.append("")
    lines.append("  DESIGN 5.2: does a nominal-mode stop certify the shared fit?")
    for t, m in res["by_tol"].items():
        exc_s = m["excess_shared_at_cert"]
        exc_n = m["excess_nominal_at_cert"]
        s_txt = "   -   " if exc_s is None else f"{exc_s:+.4f}"
        n_txt = "   -   " if exc_n is None else f"{exc_n:+.4f}"
        lines.append(
            f"    cv_tol={t:<8s} at certification the SHARED fit sits {s_txt} "
            f"kcal/mol above its own floor (nominal sits {n_txt} above its own)"
        )
    if res.get("variants"):
        lines.append("")
        lines.append("  criterion variants at cv_tol=1e-4:")
        for label, v in res["variants"].items():
            lines.append(
                f"    {label:24s} fired {v['n_fired']}/{v['n_runs']}  "
                f"certify median {v['certify_median']}  "
                f"switches median {v['term_switches_median']}"
            )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--n-max", type=int, default=320)
    ap.add_argument("--mode", default="grid-random")
    ap.add_argument("--within", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--no-variants", action="store_true")
    ap.add_argument("--root", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    res = study(
        args.molecule, runs=args.runs, mode=args.mode, n_max=args.n_max,
        within=args.within, root=args.root, workers=args.workers,
        variants=not args.no_variants,
    )
    print(report(res))
    if args.json:
        slim = json.loads(json.dumps(res))
        for m in slim["by_tol"].values():
            m.pop("runs", None)
        with open(args.json, "w") as fh:
            json.dump(slim, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
