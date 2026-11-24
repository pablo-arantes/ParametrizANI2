#!/usr/bin/env python
"""Derived numbers from the convergence JSONs: crossovers, scaling, savings.

Separate from ``convergence.py`` so the expensive study is run once and the
analysis can be re-run freely.

    python benchmarks/validation/summarize_convergence.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(REPO, "reports", "data")


def _trim(m: Dict[str, Any], min_frac: float = 0.9) -> Dict[str, Any]:
    """Drop ``N`` values only a few runs reached (see figures.trim)."""
    runs = m.get("n_runs_at_n")
    if not runs:
        return m
    need = max(runs) * float(min_frac)
    keep = [i for i, c in enumerate(runs) if c >= need]
    out = dict(m)
    for key in ("n", "rmse_mean", "rmse_sd", "mean_terms_kept",
                "n_runs_at_n", "frac_rank_deficient"):
        if key in m and len(m[key]) == len(m["n"]):
            out[key] = [m[key][i] for i in keep]
    return out


def _at(curve: Dict[str, Any], n: int) -> Optional[float]:
    """Mean RMSE at the N closest to ``n``."""
    ns = curve["n"]
    if not ns:
        return None
    i = int(np.argmin([abs(x - n) for x in ns]))
    return float(curve["rmse_mean"][i])


def _first_n_below(curve: Dict[str, Any], threshold: float) -> Optional[int]:
    for n, r in zip(curve["n"], curve["rmse_mean"]):
        if r <= threshold:
            return int(n)
    return None


def summarize(res: Dict[str, Any]) -> Dict[str, Any]:
    d = res["d"]
    gaff = res["rmse_gaff2_baseline"]
    out: Dict[str, Any] = {
        "molecule": res["molecule"],
        "d": d,
        "n_grid_nodes": res["n_grid_nodes"],
        "gaff2": gaff,
        "guidelines": res["guidelines"],
        "floors": {
            dm: f["rmse_full_grid_fit"]
            for dm, f in res["full_grid_fit"].items()
        },
        "columns": {
            dm: f["n_columns"] for dm, f in res["full_grid_fit"].items()
        },
        "modes": {},
        "crossover": {},
    }
    for dm, modes in res["design_modes"].items():
        floor = res["full_grid_fit"][dm]["rmse_full_grid_fit"]
        for mode, m_raw in modes.items():
            m = _trim(m_raw)
            out["modes"][f"{dm}/{mode}"] = {
                "n_beats_gaff2_median": m["n_beats_gaff2_median"],
                "n_beats_gaff2_worst": m["n_beats_gaff2_max"],
                "n_beats_gaff2_failed": m["n_beats_gaff2_failed"],
                "n_within_0.1_median": m["n_within_full_median"],
                "n_within_0.1_worst": m["n_within_full_max"],
                "n_within_0.1_failed": m["n_within_full_failed"],
                "floor": floor,
                "absolute_target_within_0.1": floor + 0.1,
                "rmse_at_2dn": _at(m, res["guidelines"]["2*d*nmax"]),
                "rmse_at_4dn": _at(m, res["guidelines"]["4*d*nmax"]),
                "rmse_at_6dn": _at(m, res["guidelines"]["6*d*nmax"]),
                "rmse_at_max_n": m["rmse_mean"][-1],
                "n_max": m["n"][-1],
                "saving_vs_grid_median": (
                    None if m["n_within_full_median"] is None
                    else res["n_grid_nodes"] / m["n_within_full_median"]
                ),
                "excess_over_floor_at_6dn": (
                    None if _at(m, res["guidelines"]["6*d*nmax"]) is None
                    else _at(m, res["guidelines"]["6*d*nmax"]) - floor
                ),
            }
    # where does `shared` overtake `nominal` in ABSOLUTE accuracy?
    for mode in ("grid-random", "sobol"):
        try:
            nom = _trim(res["design_modes"]["nominal"][mode])
            sha = _trim(res["design_modes"]["shared"][mode])
        except KeyError:
            continue
        common = sorted(set(nom["n"]) & set(sha["n"]))
        cross = None
        for n in common:
            a = nom["rmse_mean"][nom["n"].index(n)]
            b = sha["rmse_mean"][sha["n"].index(n)]
            if b < a:
                cross = int(n)
                break
        out["crossover"][mode] = {
            "n_shared_overtakes_nominal": cross,
            "nominal_at_max": nom["rmse_mean"][-1],
            "shared_at_max": sha["rmse_mean"][-1],
        }
        # and the N at which each mode reaches a FIXED absolute RMSE, so the
        # two modes are compared on the same target rather than on their own
        # (different) floors
        shared_floor = out["floors"]["shared"]
        fixed = round(shared_floor + 0.1, 4)
        out["crossover"][mode]["fixed_target"] = fixed
        out["crossover"][mode]["n_nominal_reaches_fixed"] = _first_n_below(nom, fixed)
        out["crossover"][mode]["n_shared_reaches_fixed"] = _first_n_below(sha, fixed)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecules", default="butanol,ccssco")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    allout: List[Dict[str, Any]] = []
    for name in [m.strip() for m in args.molecules.split(",") if m.strip()]:
        path = os.path.join(DATA, f"convergence_{name}.json")
        if not os.path.isfile(path):
            print(f"missing {path}")
            continue
        with open(path) as fh:
            res = json.load(fh)
        s = summarize(res)
        allout.append(s)
        print("=" * 78)
        print(f"{s['molecule']}  d={s['d']}  {s['n_grid_nodes']} grid nodes   "
              f"GAFF2 {s['gaff2']:.4f}")
        print(f"  floors: " + ", ".join(
            f"{k} {v:.4f} ({s['columns'][k]} cols)" for k, v in s["floors"].items()))
        print(f"  guidelines: {s['guidelines']}")
        print(f"  {'mode':22s} {'GAFF2':>7s} {'w/in .1':>8s} {'fail':>5s} "
              f"{'@2dn':>7s} {'@4dn':>7s} {'@6dn':>7s} {'6dn-floor':>10s} "
              f"{'saving':>7s}")
        for k, m in s["modes"].items():
            def f(x, w=7, p=4):
                return f"{x:{w}.{p}f}" if isinstance(x, float) else f"{'-':>{w}s}"
            print(f"  {k:22s} {str(m['n_beats_gaff2_median']):>7s} "
                  f"{str(m['n_within_0.1_median']):>8s} "
                  f"{m['n_within_0.1_failed']:>5d} "
                  f"{f(m['rmse_at_2dn'])} {f(m['rmse_at_4dn'])} "
                  f"{f(m['rmse_at_6dn'])} {f(m['excess_over_floor_at_6dn'],10)} "
                  f"{f(m['saving_vs_grid_median'],7,1)}")
        for mode, c in s["crossover"].items():
            print(f"  crossover ({mode}): shared overtakes nominal at N="
                  f"{c['n_shared_overtakes_nominal']}; at N={0}"
                  .replace("; at N=0", ""))
            print(f"    fixed target {c['fixed_target']:.4f} reached by "
                  f"nominal at N={c['n_nominal_reaches_fixed']}, "
                  f"shared at N={c['n_shared_reaches_fixed']}")
    # scaling in d
    if len(allout) == 2:
        a, b = allout
        print("=" * 78)
        print("scaling in d (is the point count linear in d, as claimed?)")
        for key in ("nominal/sobol", "nominal/grid-random",
                    "shared/sobol", "shared/grid-random"):
            if key not in a["modes"] or key not in b["modes"]:
                continue
            for metric, label in (
                ("n_beats_gaff2_median", "beats GAFF2"),
                ("n_within_0.1_median", "within 0.1 of the full-grid fit"),
            ):
                x, y = a["modes"][key][metric], b["modes"][key][metric]
                if x and y:
                    ratio = y / x
                    lin = b["d"] / a["d"]
                    print(f"  {key:20s} {label:34s} d=2 {x:6.1f} -> d=3 "
                          f"{y:6.1f}   ratio {ratio:4.2f}  (linear would be "
                          f"{lin:.2f}, grid is "
                          f"{b['n_grid_nodes'] / a['n_grid_nodes']:.1f})")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(allout, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
