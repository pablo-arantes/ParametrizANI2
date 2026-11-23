#!/usr/bin/env python
"""
PRELIMINARY convergence study: RMSE vs number of sampled points.

This is a **first look**, not the Phase 3 validation.  It uses
``driver.MinimalLLSFitter`` -- the small least-squares fit that exists only
to drive the convergence test -- not Agent B's production engine, and it
makes no attempt at model selection.  Phase 3 redoes this properly.

Method (follows C. Hopkins, PhD thesis, University of Florida, Ch. 3)
---------------------------------------------------------------------
A ground-truth grid is a full relaxed scan, so "sampling" is just choosing a
subset of its nodes -- exactly what the thesis did.  For each sampling mode
and each of ``--runs`` independent seeds we build the point set up one batch
at a time, refit after every batch, and score the fitted surface

    E_fit(phi) = E_MM(phi) + E_corr(phi)

against the ANI-2x reference over **every** node of the full grid, as an
RMSE of relative energies (the optimal constant offset is removed; see
DESIGN section 3.3).

Reported:
* mean +- SD RMSE vs N per mode;
* the full-grid fit RMSE (the floor this method can reach);
* the default GAFF2 baseline RMSE (the number to beat, the thesis's "GAFF
  point");
* the N at which each run first beats GAFF2 and first comes within
  ``--within`` kcal/mol of the full-grid fit, against the ``4*d*nmax`` and
  ``6*d*nmax`` guidelines.

Usage
-----
    python benchmarks/preliminary_convergence.py --molecule butanol
    python benchmarks/preliminary_convergence.py --molecule butanol --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from parametrizani2.driver import make_fitter  # noqa: E402
from parametrizani2.sampling import Sampler, SamplingSettings  # noqa: E402
from parametrizani2.types import FitSettings  # noqa: E402


def _index_by_target(gt) -> Dict[tuple, int]:
    return {tuple(np.round(row, 6)): i for i, row in enumerate(gt.target)}


def build_fitter(gt, term_search: str = "greedy", angle_source: str = "mm",
                 engine: str = "auto"):
    """The fitter the study uses: Agent B's engine unless pinned otherwise."""
    return make_fitter(
        gt.d,
        quartet_keys=gt.quartet_keys,
        settings=FitSettings(angle_source=angle_source, term_search=term_search),
        prefer=engine,
    )


def run_one(
    gt,
    mode: str,
    seed: int,
    batch: int,
    n_max: int,
    angle_source: str = "mm",
    n_min: Optional[int] = None,
    term_search: str = "greedy",
    engine: str = "auto",
) -> Dict[str, List[float]]:
    """One sampling run: RMSE against the full grid as points are added."""
    lookup = _index_by_target(gt)
    fitter = build_fitter(gt, term_search, angle_source, engine)
    all_points = gt.as_points()
    mask = gt.mask()
    angles_full = gt.angles_for_fit(angle_source)
    e_mm_full = np.asarray(gt.e_mm, dtype=float)

    sampler = Sampler(
        gt.d, SamplingSettings(mode=mode, grid_step_deg=gt.step_deg, seed=seed)
    )
    chosen: List[int] = []
    ns: List[int] = []
    rmses: List[float] = []
    cvs: List[Optional[float]] = []
    n_terms: List[int] = []
    rank_deficient: List[bool] = []
    # the *study* starts at the hard minimum (the parameter count, so the
    # linear system is just overdetermined), which is lower than the
    # driver's own n_min default of 2 * n_free_params: the point of the study
    # is to see what happens in that under-sampled region.
    n_min = int(n_min or fitter.n_free_params)
    while len(chosen) < n_max and not sampler.exhausted:
        for target in sampler.next_batch(batch):
            idx = lookup.get(tuple(np.round(np.asarray(target), 6)))
            if idx is None or not mask[idx]:
                continue  # a failed node cannot be used, and is not retried
            chosen.append(idx)
        if len(chosen) < n_min:
            continue
        fit = fitter.fit([all_points[i] for i in chosen])
        model = e_mm_full + fitter.evaluate(fit, angles_full)
        ns.append(len(chosen))
        rmses.append(gt.rmse_against_reference(model))
        cvs.append(fit.rmse_cv)
        n_terms.append(sum(len(ps.terms) for ps in fit.parameter_sets.values()))
        rank_deficient.append(bool(fit.rank_deficient))
    return {
        "n": ns,
        "rmse": rmses,
        "cv": cvs,
        "n_terms": n_terms,
        "rank_deficient": rank_deficient,
    }


def study(
    name: str,
    modes: Sequence[str] = ("grid-random", "sobol"),
    runs: int = 20,
    batch: int = 2,
    n_max: int = 160,
    within: float = 0.1,
    root: Optional[str] = None,
    n_min: Optional[int] = None,
    term_search: str = "greedy",
    engine: str = "auto",
) -> Dict:
    gt = load_ground_truth(name, root=root)
    fitter = build_fitter(gt, term_search, engine=engine)
    nmax = len(fitter.periodicities)

    # the floor: fit on every usable node of the full grid
    full_fit = fitter.fit(gt.as_points())
    full_model = gt.e_mm + fitter.evaluate(full_fit, gt.angles_for_fit("mm"))
    rmse_full = gt.rmse_against_reference(full_model)
    rmse_gaff2 = gt.gaff2_baseline_rmse()

    out: Dict = {
        "molecule": name,
        "d": gt.d,
        "grid_step_deg": gt.step_deg,
        "n_grid_nodes": gt.n_points,
        "n_usable_nodes": int(np.sum(gt.mask())),
        "nmax": nmax,
        "n_free_params": fitter.n_free_params,
        "guidelines": {
            "2*d*nmax": 2 * gt.d * nmax,
            "4*d*nmax": 4 * gt.d * nmax,
            "6*d*nmax": 6 * gt.d * nmax,
        },
        "rmse_full_grid_fit": rmse_full,
        "rmse_gaff2_baseline": rmse_gaff2,
        "within_kcal": within,
        "runs": runs,
        "n_min_study": int(n_min or fitter.n_free_params),
        "modes": {},
        "fitter": type(fitter).__name__,
        "term_search": term_search,
        "full_fit_terms": {
            k: [t.periodicity for t in ps.terms]
            for k, ps in full_fit.parameter_sets.items()
        },
    }

    for mode in modes:
        curves = [
            run_one(gt, mode, seed, batch, n_max, n_min=n_min,
                    term_search=term_search, engine=engine)
            for seed in range(runs)
        ]
        grid_n = sorted({n for c in curves for n in c["n"]})
        mean, sd, count, terms, rankdef = [], [], [], [], []
        for n in grid_n:
            idxs = [(c, c["n"].index(n)) for c in curves if n in c["n"]]
            vals = [c["rmse"][i] for c, i in idxs]
            mean.append(float(np.mean(vals)))
            sd.append(float(np.std(vals)))
            count.append(len(vals))
            terms.append(float(np.mean([c["n_terms"][i] for c, i in idxs])))
            rankdef.append(float(np.mean([c["rank_deficient"][i] for c, i in idxs])))

        def first_n(curve, predicate):
            for n, r in zip(curve["n"], curve["rmse"]):
                if predicate(r):
                    return n
            return None

        beats = [first_n(c, lambda r: r < rmse_gaff2) for c in curves]
        close = [
            first_n(c, lambda r: r <= rmse_full + within) for c in curves
        ]
        out["modes"][mode] = {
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
            "n_beats_gaff2_failed": sum(1 for b in beats if b is None),
            "n_within_full_failed": sum(1 for b in close if b is None),
        }
    return out


def _median(values):
    vals = [v for v in values if v is not None]
    return None if not vals else float(np.median(vals))


def report(res: Dict) -> str:
    lines = [
        f"PRELIMINARY convergence study: {res['molecule']} "
        f"(d={res['d']}, {res['n_grid_nodes']} grid nodes at "
        f"{res['grid_step_deg']:g} deg, {res['n_usable_nodes']} usable)",
        f"  fitter              : {res['fitter']}",
        f"  free parameters     : {res['n_free_params']}  (nmax={res['nmax']})",
        "  guidelines          : "
        + ", ".join(f"{k}={v}" for k, v in res["guidelines"].items()),
        f"  full-grid fit RMSE  : {res['rmse_full_grid_fit']:.4f} kcal/mol  (the floor)",
        f"  GAFF2 baseline RMSE : {res['rmse_gaff2_baseline']:.4f} kcal/mol  (to beat)",
        f"  runs per mode       : {res['runs']}",
        f"  first N fitted      : {res['n_min_study']}",
        f"  engine / term search: {res['fitter']} / {res['term_search']}",
        f"  full-grid fit terms : {res['full_fit_terms']}",
        "",
    ]
    for mode, m in res["modes"].items():
        lines.append(f"  {mode}:")
        lines.append(
            f"    N to beat GAFF2        : median {m['n_beats_gaff2_median']}"
            f"  (failed in {m['n_beats_gaff2_failed']}/{res['runs']} runs)"
        )
        lines.append(
            f"    N within {res['within_kcal']} of full fit: median "
            f"{m['n_within_full_median']}"
            f"  (failed in {m['n_within_full_failed']}/{res['runs']} runs)"
        )
        lines.append("    N      RMSE mean +- SD")
        marks = set()
        for target in res["guidelines"].values():
            closest = min(m["n"], key=lambda n: abs(n - target))
            marks.add(closest)
        shown = set(m["n"][:3]) | set(m["n"][::10]) | marks | {m["n"][-1]}
        for n in sorted(shown):
            i = m["n"].index(n)
            tag = ""
            for label, value in res["guidelines"].items():
                if n == min(m["n"], key=lambda x: abs(x - value)):
                    tag = f"   <- {label}={value}"
            lines.append(
                f"    {n:5d}  {m['rmse_mean'][i]:.4f} +- {m['rmse_sd'][i]:.4f}"
                f"   terms {m['mean_terms_kept'][i]:4.1f}"
                f"   rank-def {m['frac_rank_deficient'][i]:.0%}{tag}"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=2,
                    help="points added per refit (the thesis adds d at a time)")
    ap.add_argument("--n-max", type=int, default=160)
    ap.add_argument("--within", type=float, default=0.1)
    ap.add_argument("--n-min", type=int, default=None,
                    help="first N that is fitted (default: the parameter count)")
    ap.add_argument("--term-search", default="greedy",
                    choices=["greedy", "ladder", "exhaustive", "none"],
                    help="FitSettings.term_search (default greedy, the engine default)")
    ap.add_argument("--engine", default="auto",
                    choices=["auto", "production", "minimal"],
                    help="which Fitter to use (default auto = fitting.py when present)")
    ap.add_argument("--modes", default="grid-random,sobol")
    ap.add_argument("--root", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    res = study(
        args.molecule,
        modes=tuple(m.strip() for m in args.modes.split(",") if m.strip()),
        runs=args.runs,
        batch=args.batch,
        n_max=args.n_max,
        within=args.within,
        root=args.root,
        n_min=args.n_min,
        term_search=args.term_search,
        engine=args.engine,
    )
    print(report(res))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
