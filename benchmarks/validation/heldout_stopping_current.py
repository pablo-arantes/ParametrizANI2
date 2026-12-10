#!/usr/bin/env python
"""Audit item 13 re-measured on the current grids: the held-out stop gaps,
like for like (final re-measurement, 2026-12-10/11).

    caffeinate -i env OMP_NUM_THREADS=1 python \\
        benchmarks/validation/heldout_stopping_current.py --molecule all \\
        --seeds 0,1,2,3,4 --workers 6

Writes ``reports/data/remeasure_heldout_<molecule>.json``.

The published table (SUMMARY §7 item 3) quotes each held-out stop's gap "to
its floor", where the floor is the **basis minimum** (ridge off, no model
selection) and the stop is the **shipped** fitter (greedy, ``ridge_auto`` on
in ``shared``).  That mixes two estimators (audit item 13;
``reports/changes/row_order_invariance.md`` §5).  It was also measured on the
grids before the branch fixes and under the positional folds.

This script runs ``heldout_stopping.run_one`` -- the committed harness,
unchanged -- on the current grids with the shipped code, and adds what a
like-for-like gap needs:

``heldout/shared`` (ridge on, the shipped configuration)
    gap to the **shipped configuration fitted on the full grid** at the same
    ``random_state`` (greedy + ``ridge_auto``), and, for context, to the full
    basis with ``ridge_auto`` (``term_search="none"``).
``heldout/shared`` with ``ridge_auto=False, ridge=0``
    gap to the **basis minimum** (the published floor).
``heldout/nominal``
    ``ridge_auto`` never applies in ``nominal`` (``FitSettings.ridge_auto``),
    so its gap to the nominal basis minimum is already ridge-consistent; the
    greedy-search full-grid fit is recorded too.
``corr_change/nominal`` (the specified rule, kept for the table's row)
    at ``random_state`` 0 only: it is the most expensive arm and is not the
    shipped rule.

Every arm is run at ``random_state`` in ``--seeds`` (the CV folds the
greedy search and the ridge use), over the committed number of sampling
seeds per molecule (butane 20, butanol 20, ccssco 8), ``cv_tol = 1e-4``
(shipped), shipped ``HeldOutSettings`` -- except butane, whose 36-node grid
cannot hold the shipped reserve; it is run with the shipped settings too,
so it reports that the rule cannot fire (as published).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import types
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

RUNS = {"butane": 20, "butanol": 20, "ccssco": 8}
#: the committed records' caps on sampled points (heldout_<name>.json n_max)
N_MAX = {"butane": 36, "butanol": 400, "ccssco": 480}
CV_TOL = 1.0e-4
DEFAULT_OUT = os.path.join(REPO, "reports", "data",
                           "remeasure_heldout_{molecule}.json")


def _settings(mode: str, cv_tol: float, rs: int, ridge_on: bool):
    from parametrizani2.types import FitSettings

    kw: Dict[str, Any] = dict(design_mode=mode, angle_source="mm",
                              cv_tol=float(cv_tol), random_state=int(rs))
    if not ridge_on:
        kw.update(ridge_auto=False, ridge=0.0)
    return FitSettings(**kw)


def _configure(b, rs: int, ridge_on: bool) -> None:
    """Point the cached Bench's fitter at ``random_state`` and the ridge flag.

    ``heldout_stopping.run_one`` builds every fitter through
    ``Bench.fitter(mode, cv_tol)``; this replaces that one method on the
    instance and changes nothing else in the harness.
    """
    from parametrizani2.driver import ProductionFitter

    def fitter(self, mode, cv_tol):
        base = _settings(mode, cv_tol, rs, ridge_on)
        if mode == "shared":
            return ProductionFitter(self.d, settings=base,
                                    instances=self.instances, specs=self.specs)
        return ProductionFitter(
            self.d, quartet_keys=[s.quartet_key for s in self.specs],
            settings=base)

    b.fitter = types.MethodType(fitter, b)


def _task(args) -> Dict[str, Any]:
    name, seed, rs, ridge_on, modes, corr = args
    n_max = N_MAX[name]
    warnings.simplefilter("ignore")
    import logging

    logging.disable(logging.WARNING)
    from benchmarks.validation import heldout_stopping as hs
    from parametrizani2.driver import HeldOutSettings

    b = hs.bench(name)
    _configure(b, rs, ridge_on)
    t0 = time.time()
    rec = hs.run_one(name, seed, modes=tuple(modes), heldout=HeldOutSettings(),
                     cv_tol=CV_TOL, n_max=n_max, with_corr_arm=bool(corr))
    rec["random_state"] = int(rs)
    rec["ridge_on"] = bool(ridge_on)
    rec["wall_s"] = time.time() - t0
    # keep the record small: the per-N curves are not needed for the gaps
    for a in rec["arms"].values():
        for k in ("rmse_heldout", "rmse_heldout_centred", "heldout_improvement",
                  "n_train", "n_heldout", "n_terms", "corr_change_window",
                  "rmse_full_shared_shadow"):
            a.pop(k, None)
    return rec


def _references(name: str, rs: int) -> Dict[str, float]:
    """Full-grid fits at ``random_state``: the right end of every gap."""
    warnings.simplefilter("ignore")
    from benchmarks.validation import gtfit
    from benchmarks.validation import heldout_stopping as hs
    from benchmarks.validation.systems import cached_only
    from parametrizani2.types import FitSettings

    b = hs.bench(name)
    sysinfo = cached_only(name)
    out: Dict[str, float] = {
        "basis_minimum_shared": float(b.floor_shared),
        "basis_minimum_nominal": float(b.floor_nominal),
    }
    _r, out["shipped_full_grid_shared"] = gtfit.consistent_full_grid_fit(
        b.gt, sysinfo, settings=FitSettings(random_state=int(rs)))
    out["shipped_full_grid_shared_ridge"] = float(
        getattr(_r, "ridge_used", 0.0) or 0.0)
    _r, out["full_basis_ridge_auto_shared"] = gtfit.consistent_full_grid_fit(
        b.gt, sysinfo, settings=FitSettings(random_state=int(rs),
                                            term_search="none"))
    _r, out["greedy_ridge_off_full_grid_shared"] = gtfit.consistent_full_grid_fit(
        b.gt, sysinfo, settings=FitSettings(random_state=int(rs),
                                            ridge_auto=False, ridge=0.0))
    _r, out["greedy_full_grid_nominal"] = gtfit.full_grid_fit(
        b.gt, "nominal", "mm",
        settings=FitSettings(random_state=int(rs), design_mode="nominal"))
    return {k: float(v) for k, v in out.items()}


def _stats(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    from benchmarks.validation.heldout_stopping import _stats as f

    return f(vals)


def summarise(recs: List[Dict[str, Any]], refs: Dict[str, Dict[str, float]],
              seeds: Sequence[int]) -> Dict[str, Any]:
    rows: Dict[str, Any] = {}

    def arm_rows(arm: str, ridge_on: bool, gap_defs: Dict[str, str]):
        got = [(r, r["arms"][arm]) for r in recs
               if r["ridge_on"] == ridge_on and arm in r["arms"]]
        if not got:
            return None
        stop = [a["stop_n"] for _, a in got]
        full = [a["rmse_full_at_stop"] for _, a in got]
        out: Dict[str, Any] = {
            "n_runs": len(got),
            "n_fired": int(sum(1 for s in stop if s is not None)),
            "stop_n": _stats(stop),
            "rmse_full_at_stop": _stats(full),
            "reach_n": _stats([a.get("reach_n") for _, a in got]),
            "first_eligible_n": _stats([a.get("first_eligible_n")
                                        for _, a in got]),
            "n_stopped_at_first_eligible": int(sum(
                1 for _, a in got if a["stop_n"] is not None
                and a.get("first_eligible_n") is not None
                and a["stop_n"] <= a["first_eligible_n"])),
            "random_states": sorted({int(r["random_state"]) for r, _ in got}),
            "gaps": {},
        }
        for gname, refkey in gap_defs.items():
            vals = [None if a["rmse_full_at_stop"] is None else
                    float(a["rmse_full_at_stop"])
                    - refs[str(r["random_state"])][refkey]
                    for r, a in got]
            out["gaps"][gname] = {"reference": refkey, **_stats(vals)}
            per = {}
            for rs in sorted({int(r["random_state"]) for r, _ in got}):
                v = [None if a["rmse_full_at_stop"] is None else
                     float(a["rmse_full_at_stop"]) - refs[str(rs)][refkey]
                     for r, a in got if int(r["random_state"]) == rs]
                st = _stats(v)
                per[str(rs)] = st.get("median")
            out["gaps"][gname]["median_by_random_state"] = per
        return out

    rows["heldout/shared (shipped, ridge on)"] = arm_rows(
        "heldout/shared", True, {
            "like_for_like_vs_shipped_full_grid": "shipped_full_grid_shared",
            "vs_full_basis_ridge_auto": "full_basis_ridge_auto_shared",
            "mixed_vs_basis_minimum_as_published": "basis_minimum_shared",
        })
    rows["heldout/shared (ridge off)"] = arm_rows(
        "heldout/shared", False, {
            "like_for_like_vs_basis_minimum": "basis_minimum_shared",
            "vs_greedy_ridge_off_full_grid": "greedy_ridge_off_full_grid_shared",
        })
    rows["heldout/nominal (ridge never applies)"] = arm_rows(
        "heldout/nominal", True, {
            "vs_basis_minimum_nominal": "basis_minimum_nominal",
            "vs_greedy_full_grid_nominal": "greedy_full_grid_nominal",
        })
    rows["corr_change/nominal (specified rule, random_state 0)"] = arm_rows(
        "corr_change/nominal", True, {
            "vs_basis_minimum_nominal": "basis_minimum_nominal",
            "vs_greedy_full_grid_nominal": "greedy_full_grid_nominal",
        })
    return {k: v for k, v in rows.items() if v is not None}


def run(name: str, seeds: Sequence[int], workers: int,
        runs: Optional[int] = None) -> Dict[str, Any]:
    runs = int(runs or RUNS[name])
    jobs = []
    for rs in seeds:
        for s in range(runs):
            jobs.append((name, s, int(rs), True, ("nominal", "shared"),
                         int(rs) == int(seeds[0])))
            jobs.append((name, s, int(rs), False, ("shared",), False))
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            recs = list(pool.map(_task, jobs, chunksize=1))
            refs = dict(zip([str(s) for s in seeds],
                            pool.map(_references, [name] * len(seeds),
                                     [int(s) for s in seeds])))
    else:
        recs = [_task(j) for j in jobs]
        refs = {str(s): _references(name, int(s)) for s in seeds}
    from benchmarks.validation import heldout_stopping as hs
    from benchmarks.validation.linearity import grid_identity

    b = hs.bench(name)
    return {
        "molecule": name,
        "d": int(b.d),
        "generated_by": "benchmarks/validation/heldout_stopping_current.py",
        "grid": grid_identity(name),
        "configuration": "type-level E_MM + type-level instance list "
                         "(heldout_stopping.Bench, the published floors' "
                         "design)",
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "platform": platform.platform()},
        "cv_tol": CV_TOL,
        "n_max": N_MAX[name],
        "runs_per_random_state": runs,
        "random_states": [int(s) for s in seeds],
        "gaff2": float(b.gaff2),
        "references_by_random_state": refs,
        "summary": summarise(recs, refs, seeds),
        "runs_raw": recs,
        "wall_s": time.time() - t0,
    }


def report(res: Dict[str, Any]) -> str:
    lines = [f"{res['molecule']} (d={res['d']}): GAFF2 {res['gaff2']:.4f}; "
             f"refs rs0 " + ", ".join(
                 f"{k} {v:.4f}" for k, v in
                 res["references_by_random_state"][
                     str(res["random_states"][0])].items())]
    for arm, a in res["summary"].items():
        st = a["stop_n"]
        sn = (f"{st['median']:.0f} [{st['q1']:.0f}-{st['q3']:.0f}]"
              if st.get("n") else "-")
        lines.append(f"  {arm}: fired {a['n_fired']}/{a['n_runs']}, stop N "
                     f"{sn}, at first eligible "
                     f"{a['n_stopped_at_first_eligible']}")
        for g, v in a["gaps"].items():
            if not v.get("n"):
                continue
            lines.append(f"      {g:40s} median {v['median']:+.4f} "
                         f"[{v['q1']:+.4f},{v['q3']:+.4f}] "
                         f"min {v['min']:+.4f} max {v['max']:+.4f}; by seed "
                         + " ".join("-" if x is None else f"{x:+.4f}"
                                    for x in v["median_by_random_state"]
                                    .values()))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all",
                    choices=["butane", "butanol", "ccssco", "all"])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--json", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    names = (["butane", "butanol", "ccssco"] if args.molecule == "all"
             else [args.molecule])
    for name in names:
        res = run(name, seeds, args.workers, args.runs)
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
