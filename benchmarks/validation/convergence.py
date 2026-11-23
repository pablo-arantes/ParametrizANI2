#!/usr/bin/env python
"""
Phase 3, task 2: the Hopkins-style convergence study.

For each molecule, each sampling mode (``grid-random``, ``sobol``) and each
design mode (``nominal``, ``shared``), 20 independent sampling runs are built
up one batch at a time from the thesis's hard minimum ``2*d*nmax``.  After
every batch the surface is refitted and scored against the **full** ANI-2x
ground-truth grid, as an RMSE of relative energies.

Reported per run: the ``N`` at which it first beats default GAFF2, and the
``N`` at which it first comes within ``--within`` kcal/mol of the full-grid
fit.  These are "points to reach a good fit".  They are **not** "points to
certify convergence", which is a separate and much larger number measured in
``benchmarks/validation/stopping.py`` -- conflating the two misstates the
method by an order of magnitude (DESIGN 5.1).

Guidelines: C. Hopkins, PhD thesis, University of Florida, Ch. 3 --
``2*d*nmax`` hard minimum, ``4*d*nmax`` beats default GAFF, ``6*d*nmax``
reliable.

    python benchmarks/validation/convergence.py --molecule butanol --runs 20
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.validation.gtfit import (  # noqa: E402
    angle_blocks,
    fit_grid,
    full_grid_fit,
    specs_from_grid,
)
from parametrizani2.sampling import Sampler, SamplingSettings  # noqa: E402
from parametrizani2.types import FitSettings  # noqa: E402


def _index_by_target(gt) -> Dict[tuple, int]:
    return {tuple(np.round(row, 6)): i for i, row in enumerate(gt.target)}


def _nmax(settings: FitSettings) -> int:
    from parametrizani2.basis import basis_periodicities

    return len(
        settings.periodicities if settings.basis != "gaff"
        else basis_periodicities("gaff")
    )


# --------------------------------------------------------------------------
# one sampling run
# --------------------------------------------------------------------------


def run_one(
    gt,
    mode: str,
    design_mode: str,
    seed: int,
    batch: int,
    n_min: int,
    n_max: int,
    angle_source: str = "mm",
    cv_tol: Optional[float] = None,
) -> Dict[str, List]:
    """One sampling run: RMSE against the full grid as points are added."""
    from parametrizani2.fitting import amber_correction

    lookup = _index_by_target(gt)
    all_points = gt.as_points()
    mask = gt.mask()
    e_mm_full = np.asarray(gt.e_mm, dtype=float)
    blocks = angle_blocks(gt, design_mode, angle_source)

    overrides = {} if cv_tol is None else {"cv_tol": float(cv_tol)}
    sampler = Sampler(
        gt.d, SamplingSettings(mode=mode, grid_step_deg=gt.step_deg, seed=seed)
    )
    chosen: List[int] = []
    out: Dict[str, List] = {
        "n": [], "rmse": [], "cv": [], "n_terms": [], "rank_deficient": [],
        "cond": [], "term_sets": [],
    }
    while len(chosen) < n_max and not sampler.exhausted:
        for target in sampler.next_batch(batch):
            idx = lookup.get(tuple(np.round(np.asarray(target), 6)))
            if idx is None or not mask[idx]:
                continue  # a failed node cannot be used and is not retried
            chosen.append(idx)
        if len(chosen) < n_min:
            continue
        res = fit_grid(
            gt, [all_points[i] for i in chosen], None, design_mode,
            angle_source, **overrides
        )
        model = e_mm_full + amber_correction(res.parameter_sets, blocks)
        out["n"].append(len(chosen))
        out["rmse"].append(float(gt.rmse_against_reference(model)))
        out["cv"].append(None if res.rmse_cv is None else float(res.rmse_cv))
        out["n_terms"].append(
            int(sum(len(ps.terms) for ps in res.parameter_sets.values()))
        )
        out["rank_deficient"].append(bool(res.rank_deficient))
        out["cond"].append(float(res.condition_number))
        out["term_sets"].append(
            {k: sorted(v) for k, v in res.term_sets.items()}
        )
    return out


def _worker(args):
    (name, root, mode, design_mode, seed, batch, n_min, n_max,
     angle_source, cv_tol) = args
    gt = load_ground_truth(name, root=root)
    return (mode, design_mode, seed,
            run_one(gt, mode, design_mode, seed, batch, n_min, n_max,
                    angle_source, cv_tol))


# --------------------------------------------------------------------------
# the study
# --------------------------------------------------------------------------


def _median(values):
    vals = [v for v in values if v is not None]
    return None if not vals else float(np.median(vals))


def _first_n(curve, predicate):
    for n, r in zip(curve["n"], curve["rmse"]):
        if predicate(r):
            return n
    return None


def study(
    name: str,
    modes: Sequence[str] = ("grid-random", "sobol"),
    design_modes: Sequence[str] = ("nominal", "shared"),
    runs: int = 20,
    batch: Optional[int] = None,
    n_max: int = 200,
    within: float = 0.1,
    root: Optional[str] = None,
    angle_source: str = "mm",
    cv_tol: Optional[float] = None,
    workers: int = 8,
) -> Dict:
    gt = load_ground_truth(name, root=root)
    settings = FitSettings()
    nmax = _nmax(settings)
    d = gt.d
    # the thesis adds d points at a time; batch = d keeps the N grid fine
    batch = int(batch or d)
    n_min = 2 * d * nmax  # the thesis's hard minimum

    out: Dict = {
        "molecule": name,
        "d": d,
        "grid_step_deg": gt.step_deg,
        "n_grid_nodes": gt.n_points,
        "n_usable_nodes": int(np.sum(gt.mask())),
        "nmax": nmax,
        "batch": batch,
        "n_min": n_min,
        "n_max": n_max,
        "within_kcal": within,
        "runs": runs,
        "angle_source": angle_source,
        "cv_tol": cv_tol if cv_tol is not None else settings.cv_tol,
        "guidelines": {
            "2*d*nmax": 2 * d * nmax,
            "4*d*nmax": 4 * d * nmax,
            "6*d*nmax": 6 * d * nmax,
        },
        "rmse_gaff2_baseline": float(gt.gaff2_baseline_rmse()),
        "design_modes": {},
    }

    # the floor in each design mode
    floors = {}
    for dm in design_modes:
        res, rmse = full_grid_fit(gt, dm, angle_source)
        floors[dm] = {
            "rmse_full_grid_fit": float(rmse),
            "n_params_fitted": int(
                sum(len(ps.terms) for ps in res.parameter_sets.values())
            ),
            "term_sets": {k: sorted(v) for k, v in res.term_sets.items()},
            "n_columns": int(res.n_params),
        }
    out["full_grid_fit"] = floors

    jobs = [
        (name, root, mode, dm, seed, batch, n_min, n_max, angle_source, cv_tol)
        for dm in design_modes for mode in modes for seed in range(runs)
    ]
    results: Dict = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for mode, dm, seed, curve in pool.map(_worker, jobs):
                results.setdefault((dm, mode), {})[seed] = curve
    else:
        for job in jobs:
            mode, dm, seed, curve = _worker(job)
            results.setdefault((dm, mode), {})[seed] = curve

    for dm in design_modes:
        floor = floors[dm]["rmse_full_grid_fit"]
        gaff = out["rmse_gaff2_baseline"]
        out["design_modes"][dm] = {}
        for mode in modes:
            curves = [results[(dm, mode)][s] for s in sorted(results[(dm, mode)])]
            grid_n = sorted({n for c in curves for n in c["n"]})
            mean, sd, count, terms, rankdef = [], [], [], [], []
            for n in grid_n:
                idxs = [(c, c["n"].index(n)) for c in curves if n in c["n"]]
                vals = [c["rmse"][i] for c, i in idxs]
                mean.append(float(np.mean(vals)))
                sd.append(float(np.std(vals)))
                count.append(len(vals))
                terms.append(float(np.mean([c["n_terms"][i] for c, i in idxs])))
                rankdef.append(
                    float(np.mean([c["rank_deficient"][i] for c, i in idxs]))
                )
            beats = [_first_n(c, lambda r: r < gaff) for c in curves]
            close = [_first_n(c, lambda r: r <= floor + within) for c in curves]
            out["design_modes"][dm][mode] = {
                "n": grid_n,
                "rmse_mean": mean,
                "rmse_sd": sd,
                "n_runs_at_n": count,
                "mean_terms_kept": terms,
                "frac_rank_deficient": rankdef,
                "n_beats_gaff2": beats,
                "n_within_full": close,
                "n_beats_gaff2_median": _median(beats),
                "n_within_full_median": _median(close),
                "n_beats_gaff2_min": _median([min(x for x in beats if x)]) if any(beats) else None,
                "n_beats_gaff2_max": max([b for b in beats if b], default=None),
                "n_within_full_max": max([b for b in close if b], default=None),
                "n_beats_gaff2_failed": sum(1 for b in beats if b is None),
                "n_within_full_failed": sum(1 for b in close if b is None),
            }
    return out


def report(res: Dict) -> str:
    g = res["guidelines"]
    lines = [
        f"Convergence study: {res['molecule']} (d={res['d']}, "
        f"{res['n_grid_nodes']} nodes at {res['grid_step_deg']:g} deg, "
        f"{res['n_usable_nodes']} usable)",
        f"  nmax={res['nmax']}  batch={res['batch']}  first N fitted="
        f"{res['n_min']}  runs/mode={res['runs']}  cv_tol={res['cv_tol']}",
        "  guidelines: " + ", ".join(f"{k}={v}" for k, v in g.items()),
        f"  GAFF2 baseline RMSE : {res['rmse_gaff2_baseline']:.4f} kcal/mol"
        "  (to beat)",
    ]
    for dm, f in res["full_grid_fit"].items():
        lines.append(
            f"  full-grid fit ({dm:7s}): {f['rmse_full_grid_fit']:.4f} kcal/mol"
            f"   {f['n_params_fitted']} exported terms, {f['n_columns']} columns"
        )
    for dm, modes in res["design_modes"].items():
        lines.append(f"\n  === design_mode = {dm} ===")
        for mode, m in modes.items():
            lines.append(f"  {mode}:")
            lines.append(
                f"    N to beat GAFF2         : median {m['n_beats_gaff2_median']}"
                f"  range [{min([b for b in m['n_beats_gaff2'] if b], default=None)}, "
                f"{m['n_beats_gaff2_max']}]"
                f"  failed {m['n_beats_gaff2_failed']}/{res['runs']}"
            )
            lines.append(
                f"    N within {res['within_kcal']} of full fit : median "
                f"{m['n_within_full_median']}"
                f"  worst {m['n_within_full_max']}"
                f"  failed {m['n_within_full_failed']}/{res['runs']}"
            )
            marks = {min(m["n"], key=lambda n: abs(n - v)) for v in g.values()}
            shown = sorted(set(m["n"][:2]) | set(m["n"][::12]) | marks
                           | {m["n"][-1]})
            lines.append("    N      RMSE mean +- SD      terms  rank-def")
            for n in shown:
                i = m["n"].index(n)
                tag = ""
                for label, value in g.items():
                    if n == min(m["n"], key=lambda x: abs(x - value)):
                        tag = f"   <- {label}={value}"
                lines.append(
                    f"    {n:5d}  {m['rmse_mean'][i]:.4f} +- "
                    f"{m['rmse_sd'][i]:.4f}   {m['mean_terms_kept'][i]:5.1f}"
                    f"   {m['frac_rank_deficient'][i]:5.0%}{tag}"
                )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--n-max", type=int, default=200)
    ap.add_argument("--within", type=float, default=0.1)
    ap.add_argument("--modes", default="grid-random,sobol")
    ap.add_argument("--design-modes", default="nominal,shared")
    ap.add_argument("--angle-source", default="mm")
    ap.add_argument("--cv-tol", type=float, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--root", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    res = study(
        args.molecule,
        modes=tuple(m.strip() for m in args.modes.split(",") if m.strip()),
        design_modes=tuple(
            m.strip() for m in args.design_modes.split(",") if m.strip()
        ),
        runs=args.runs,
        batch=args.batch,
        n_max=args.n_max,
        within=args.within,
        root=args.root,
        angle_source=args.angle_source,
        cv_tol=args.cv_tol,
        workers=args.workers,
    )
    print(report(res))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
