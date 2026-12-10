#!/usr/bin/env python
"""Audit item 8 re-measured on the current grids: joint vs separate, both sides
with error bars, every protocol reported (final re-measurement, 2026-12-10/11).

    caffeinate -i env OMP_NUM_THREADS=1 python \\
        benchmarks/validation/joint_vs_separate_current.py --molecule all \\
        --draws 25 --seeds 0,1,2,3,4 --workers 6

Writes ``reports/data/remeasure_joint_vs_separate_<molecule>.json``.

What it changes relative to ``joint_vs_separate_relaxed.py`` (item 4r)
-----------------------------------------------------------------------
* **The grids.** The current committed grids (fourth floor change:
  branch-consistent ``E_MM`` and ``E_ref``, multi-start ``E_GAFF2``).
  The ``item4r_fair_*`` records were measured on the first multi-start
  rebuild (butanol 739e5f6, ccssco e87055a), before any branch fix.
* **The shipped fitter on both sides, at every seed.** Every fit, joint or
  separate, is ``FitSettings(random_state=r)`` with only ``design_mode`` and
  ``angle_source`` set: greedy search, ``ridge_auto`` on, keyed CV folds.
  ``r`` runs over ``--seeds`` (0-4), so the CV variance the keyed folds leave
  is an error bar on **both** sides.
* **Every separate protocol is reported**, none is selected:
  fixed slice at the grid minimum, relaxed multi-start (lowest ``E_ref``),
  relaxed in-basin, relaxed single-start **from each of the four ETKDG
  starts** (its sampling spread), and v1's warm-start chain.  There is no
  "separate at its best" row.
* **Equal reference optimisations uses floor division**, so the joint side
  never spends more than the separate protocol it is compared with:
  one grid node = ``grid_n_starts`` (4) constrained reference optimisations.
* **Scored on the full grid** (every usable node, training nodes included),
  with the held-out score (training nodes excluded) stored alongside.
* **A production-policy control for the joint side.** The current grids'
  ``E_ref``/``E_MM`` are branch-consistent: each node's minimum was searched
  from its neighbours' geometries as well as its own starts, which no
  production run does (``reports/changes/branch_consistent_eref.md`` §6), and
  which the separate side's relaxed scans did not get either.  So the joint
  side is fitted twice at the same nodes: on the current grid's values, and
  on the values the **first multi-start rebuild** stored there (butanol
  739e5f6, ccssco e87055a), which is the production policy -- lowest of the
  node's own four starts, single-start MM from that geometry -- the same
  policy the relaxed scans were computed under.  Both are scored on the
  current grid.  Neither is preferred; both are reported.

Configuration that did **not** change, and why
-----------------------------------------------
``E_MM`` is the grids' index-level ``e_mm`` and ``shared`` uses the grid's
(index-level) instance list, as in every earlier joint-vs-separate record.
The committed relaxed scans were computed with ``atom_indices`` zeroing and
carry instance angles keyed by that list, so this is the only configuration
in which the separate side's ``E_MM`` and the scoring surface's ``E_MM``
agree (``joint_vs_separate_relaxed._require_same_e_mm``).  The type-level
configuration would need the scans regenerated (ANI-2x compute) and is not
measured here.

The relaxed scans themselves were **not** regenerated.  Their slice origin is
the mirror image of the current grid's minimum node (an achiral molecule's
two equivalent global minima; the record states the ``E_ref`` of both).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: the first multi-start rebuild of each grid: E_ref the lowest of the node's
#: own four starts, E_MM a single restrained MM minimisation from that
#: geometry.  This is what the shipped CLI's multistart policy produces per
#: point, and what the item4r_fair records were measured on.
PRODUCTION_POLICY_COMMIT = {"butanol": "739e5f6", "ccssco": "e87055a"}

DEFAULT_OUT = os.path.join(REPO, "reports", "data",
                           "remeasure_joint_vs_separate_{molecule}.json")


def _git_bytes(commit: str, rel: str) -> bytes:
    return subprocess.run(["git", "-C", REPO, "show", f"{commit}:{rel}"],
                          check=True, capture_output=True).stdout


def _sha(path: str) -> str:
    import hashlib

    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _scans_for_start(scans: Dict[str, Any], start: int) -> Dict[str, Any]:
    from benchmarks.validation.separate_side_spread import _scans_for_start as f

    return f(scans, start)


# --------------------------------------------------------------------------
# one task: (molecule, design mode, random_state)
# --------------------------------------------------------------------------


def _task(args) -> Dict[str, Any]:
    (name, mode, rs, draws, prod_root, all_slices, max_slices) = args
    warnings.simplefilter("ignore")
    import logging

    logging.disable(logging.WARNING)
    from benchmarks.validation.gtfit import angle_blocks, fit_grid
    from benchmarks.validation.joint_vs_separate import (
        scan_node_set,
        separate_fit,
    )
    from benchmarks.validation.joint_vs_separate_relaxed import (
        score,
        separate_fit_relaxed,
    )
    from benchmarks.validation.linearity import _quiet, load_grid
    from benchmarks.validation.relaxed_scans import minimum_slice
    from parametrizani2.types import FitSettings

    t0 = time.time()
    gt = load_grid(name)
    gtp = load_grid(name, root=prod_root)
    assert np.array_equal(np.asarray(gt.target), np.asarray(gtp.target)), name
    usable = np.flatnonzero(gt.mask() & gtp.mask())
    blocks = angle_blocks(gt, mode, "mm")
    grid_n_starts = int(gt.meta.get("geometry", {}).get("n_starts", 1) or 1)
    settings = FitSettings(random_state=int(rs))

    with open(os.path.join(REPO, "reports", "data",
                           f"relaxed_scans_{name}.json")) as fh:
        scans = json.load(fh)
    with open(os.path.join(REPO, "reports", "data",
                           f"relaxed_scans_v1chain_{name}.json")) as fh:
        chain = json.load(fh)

    out: Dict[str, Any] = {"molecule": name, "design_mode": mode,
                           "random_state": int(rs), "separate": {},
                           "joint": {}}

    # ---- the full-grid fit, shipped settings, for scale -------------------
    with _quiet():
        full = fit_grid(gt, gt.as_points(), settings, mode, "mm")
    out["full_grid_shipped_fit"] = {
        "rmse_full": score(gt, full.parameter_sets, blocks),
        "ridge_used": float(getattr(full, "ridge_used", 0.0) or 0.0),
    }

    # ---- separate protocols, every one ------------------------------------
    min_slice = minimum_slice(gt)
    with _quiet():
        fx = separate_fit(gt, min_slice, mode, "mm", settings=settings)
    nodes = scan_node_set(gt, min_slice)
    out["separate"]["fixed_slice"] = {
        "rmse_full": score(gt, fx["parameter_sets"], blocks),
        "rmse_heldout": score(gt, fx["parameter_sets"], blocks, exclude=nodes),
        "n_points": int(len(nodes)),
        "n_reference_calls": int(len(nodes) * grid_n_starts),
    }
    # the same slice trained on the production-policy values at those nodes,
    # scored on the current grid: the fixed slice's counterpart of the
    # joint side's production-policy control
    with _quiet():
        fxp = separate_fit(gtp, min_slice, mode, "mm", settings=settings)
    out["separate"]["fixed_slice_production_values"] = {
        "rmse_full": score(gt, fxp["parameter_sets"], blocks),
        "rmse_heldout": score(gt, fxp["parameter_sets"], blocks, exclude=nodes),
        "n_points": int(len(nodes)),
        "n_reference_calls": int(len(nodes) * grid_n_starts),
    }
    n_starts = int(scans["n_starts"])
    variants: List[Tuple[str, Dict[str, Any], str, int, int]] = [
        (f"relaxed_multistart_{n_starts}", scans, "lowest_e_ref", n_starts,
         n_starts),
        (f"relaxed_in_basin_{n_starts}", scans, "in_basin", n_starts,
         n_starts),
    ]
    starts = sorted({int(r.get("start", 0)) for r in scans["records"]})
    for s in starts:
        variants.append((f"relaxed_singlestart_start{s}",
                         _scans_for_start(scans, s), "first", 1, 1))
    variants.append(("relaxed_v1_warm_start_chain", chain, "first", 1, 1))
    for tag, src, rule, max_starts, calls_per_point in variants:
        with _quiet():
            srel = separate_fit_relaxed(gt, src, mode, "mm", settings=settings,
                                        rule=rule, max_starts=max_starts)
        sc = score(gt, srel["parameter_sets"], blocks)
        out["separate"][tag] = {
            # off-grid training points: the full-grid score is held out
            "rmse_full": sc,
            "rmse_heldout": sc,
            "n_points": int(srel["n_scan_points_total"]),
            "n_reference_calls": int(srel["n_scan_points_total"]
                                     * calls_per_point),
            "start_rule": rule,
        }

    # ---- the fixed slice over every slice position (its sampling spread) --
    if all_slices:
        import itertools

        target = np.asarray(gt.target, dtype=float)
        per_dim = sorted(set(np.round(target[:, 0], 6)))
        combos = list(itertools.product(per_dim, repeat=gt.d))
        if len(combos) > max_slices:
            sel = np.random.default_rng(1234).choice(len(combos),
                                                     size=max_slices,
                                                     replace=False)
            combos = [combos[i] for i in sorted(sel)]
        vals = []
        for combo in combos:
            with _quiet():
                s = separate_fit(gt, list(combo), mode, "mm", settings=settings)
            if s["parameter_sets"]:
                vals.append(score(gt, s["parameter_sets"], blocks))
        out["fixed_slice_over_slices"] = {
            "n_slices": int(len(vals)),
            "slice_sample_seed": 1234,
            "values": [float(v) for v in vals],
        }

    # ---- joint, at every budget a separate protocol pays for --------------
    budgets = set()
    for v in out["separate"].values():
        budgets.add(int(v["n_points"]))                          # equal points
        budgets.add(int(v["n_reference_calls"] // grid_n_starts))  # equal calls
    budgets = sorted(min(int(b), int(usable.size)) for b in budgets if b >= 1)
    allp_cur = gt.as_points()
    allp_prod = gtp.as_points()
    for nb in budgets:
        rec = {"n_points": int(nb), "n_reference_calls": int(nb * grid_n_starts),
               "current_grid_values": {"rmse_full": [], "rmse_heldout": []},
               "production_policy_values": {"rmse_full": [], "rmse_heldout": []}}
        for d in range(int(draws)):
            pick = np.sort(np.random.default_rng(d).choice(
                usable, size=nb, replace=False))
            for key, allp in (("current_grid_values", allp_cur),
                              ("production_policy_values", allp_prod)):
                try:
                    with _quiet():
                        res = fit_grid(gt, [allp[i] for i in pick], settings,
                                       mode, "mm")
                    f = score(gt, res.parameter_sets, blocks)
                    h = score(gt, res.parameter_sets, blocks, exclude=pick)
                except Exception:  # noqa: BLE001 - a failed fit is recorded
                    f = h = float("nan")
                rec[key]["rmse_full"].append(float(f))
                rec[key]["rmse_heldout"].append(float(h))
        out["joint"][str(nb)] = rec
    out["grid_n_starts"] = grid_n_starts
    out["wall_s"] = time.time() - t0
    return out


# --------------------------------------------------------------------------
# summaries: both sides with error bars, per cell
# --------------------------------------------------------------------------


def _stats(a: Sequence[float]) -> Dict[str, Any]:
    x = np.asarray([v for v in a if np.isfinite(v)], dtype=float)
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "median": float(np.median(x)),
        "mean": float(np.mean(x)),
        "sd": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
        "p25": float(np.percentile(x, 25)),
        "p75": float(np.percentile(x, 75)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def summarise(name: str, tasks: List[Dict[str, Any]], gaff: float) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    modes = sorted({t["design_mode"] for t in tasks})
    for mode in modes:
        ts = sorted([t for t in tasks if t["design_mode"] == mode],
                    key=lambda t: t["random_state"])
        gns = ts[0]["grid_n_starts"]
        protocols = list(ts[0]["separate"])
        # the single-start protocol is one protocol whose realisations are
        # the four starts: pool them as its sampling spread
        groups: Dict[str, List[str]] = {}
        for p in protocols:
            g = "relaxed_singlestart" if p.startswith(
                "relaxed_singlestart_start") else p
            groups.setdefault(g, []).append(p)
        cells: Dict[str, Any] = {}
        for g, members in groups.items():
            n_points = ts[0]["separate"][members[0]]["n_points"]
            n_calls = ts[0]["separate"][members[0]]["n_reference_calls"]
            for scoring in ("rmse_full", "rmse_heldout"):
                # separate realisations: (random_state x start) where it has
                # starts, random_state alone otherwise
                sep_by_rs = {
                    t["random_state"]: [t["separate"][m][scoring]
                                        for m in members]
                    for t in ts
                }
                sep_all = [v for vs in sep_by_rs.values() for v in vs]
                for axis, nb in (("equal_points", n_points),
                                 ("equal_reference_calls", n_calls // gns)):
                    for variant in ("current_grid_values",
                                    "production_policy_values"):
                        # a fixed slice is trained on grid nodes, so it is
                        # paired with the joint side trained on the SAME
                        # policy's values; the relaxed scans exist only
                        # under the production policy and are paired with
                        # both
                        if g == "fixed_slice" and variant != \
                                "current_grid_values":
                            continue
                        if g == "fixed_slice_production_values" and \
                                variant != "production_policy_values":
                            continue
                        joint_by_rs = {
                            t["random_state"]:
                                t["joint"][str(nb)][variant][scoring]
                            for t in ts
                        }
                        joint_all = [v for vs in joint_by_rs.values()
                                     for v in vs]
                        # paired at the same random_state: every joint draw
                        # against every separate realisation at that seed
                        wins = ties = total = 0
                        for r in joint_by_rs:
                            for j in joint_by_rs[r]:
                                for s in sep_by_rs[r]:
                                    total += 1
                                    wins += int(j < s)
                        js, ss = _stats(joint_all), _stats(sep_all)
                        gap = ss["median"] - js["median"]
                        gap_mean = ss["mean"] - js["mean"]
                        pooled = float(np.hypot(js["sd"], ss["sd"]))
                        key = f"{g}|{axis}|{variant}|{scoring}"
                        cells[key] = {
                            "protocol": g,
                            "axis": axis,
                            "joint_variant": variant,
                            "scoring": scoring,
                            "separate_n_points": int(n_points),
                            "separate_n_reference_calls": int(n_calls),
                            "joint_n_points": int(nb),
                            "joint_n_reference_calls": int(nb * gns),
                            "separate": ss,
                            "separate_by_random_state": {
                                str(r): v for r, v in sep_by_rs.items()},
                            "joint": js,
                            "joint_median_by_random_state": {
                                str(r): float(np.nanmedian(v))
                                for r, v in joint_by_rs.items()},
                            "gap_separate_median_minus_joint_median":
                                float(gap),
                            "gap_separate_mean_minus_joint_mean":
                                float(gap_mean),
                            "pooled_sd": pooled,
                            "gap_over_pooled_sd": float(gap / pooled)
                            if pooled > 0 else float("inf"),
                            "joint_win_rate_paired": float(wins / total),
                            "n_pairs": int(total),
                            "joint_frac_beating_gaff2": float(np.mean(
                                np.asarray(joint_all) < gaff)),
                            "separate_frac_beating_gaff2": float(np.mean(
                                np.asarray(sep_all) < gaff)),
                            # stated per cell from the paired win rate and
                            # the median gap; when they disagree it is split
                            "verdict": (
                                "joint wins" if gap > 0 and wins / total > 0.5
                                else "separate wins"
                                if gap < 0 and wins / total < 0.5
                                else "split"),
                            # a sign is a verdict only if it clears the
                            # combined spread of the two sides
                            "resolved_at_2_pooled_sd": bool(
                                abs(gap) > 2.0 * pooled),
                        }
        out[mode] = {
            "cells": cells,
            "full_grid_shipped_fit": _stats(
                [t["full_grid_shipped_fit"]["rmse_full"] for t in ts]),
            "fixed_slice_over_slices_random_state_0": (
                _stats(ts[0]["fixed_slice_over_slices"]["values"])
                if "fixed_slice_over_slices" in ts[0] else None),
        }
        if "fixed_slice_over_slices" in ts[0]:
            v = np.asarray(ts[0]["fixed_slice_over_slices"]["values"])
            out[mode]["fixed_slice_over_slices_random_state_0"][
                "frac_beating_gaff2"] = float(np.mean(v < gaff))
    return out


def run(name: str, seeds: Sequence[int], draws: int, workers: int,
        all_slices: bool, max_slices: int) -> Dict[str, Any]:
    from benchmarks.validation.linearity import grid_identity, load_grid
    from benchmarks.validation.relaxed_scans import minimum_slice

    commit = PRODUCTION_POLICY_COMMIT[name]
    tmp = tempfile.mkdtemp(prefix=f"jvs_prod_{name}_")
    try:
        rel = f"benchmarks/ground_truth/{name}_grid.npz"
        path = os.path.join(tmp, f"{name}_grid.npz")
        with open(path, "wb") as fh:
            fh.write(_git_bytes(commit, rel))
        prod_sha = _sha(path)
        jobs = [(name, mode, int(rs), int(draws), tmp,
                 bool(all_slices and int(rs) == int(seeds[0])), int(max_slices))
                for mode in ("nominal", "shared") for rs in seeds]
        if workers > 1:
            with ProcessPoolExecutor(max_workers=int(workers)) as pool:
                tasks = list(pool.map(_task, jobs, chunksize=1))
        else:
            tasks = [_task(j) for j in jobs]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gt = load_grid(name)
            gtp = load_grid(name, root=tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    with open(os.path.join(REPO, "reports", "data",
                           f"relaxed_scans_{name}.json")) as fh:
        scans = json.load(fh)
    target = np.asarray(gt.target, dtype=float)
    ms = minimum_slice(gt)
    so = list(scans["slice_origin"])

    def _eref_at(t):
        i = int(np.flatnonzero(np.all(np.isclose(target, t), axis=1))[0])
        return float(gt.e_ref[i] - np.min(gt.e_ref[gt.mask()]))

    gaff = float(gt.gaff2_baseline_rmse())
    delta_prod = np.asarray(gtp.e_ref, float) - np.asarray(gtp.e_mm, float)
    delta_cur = np.asarray(gt.e_ref, float) - np.asarray(gt.e_mm, float)
    dd = (delta_prod - delta_prod.mean()) - (delta_cur - delta_cur.mean())
    return {
        "molecule": name,
        "d": int(gt.d),
        "generated_by": "benchmarks/validation/joint_vs_separate_current.py",
        "grid": grid_identity(name),
        "production_policy_grid": {
            "commit": commit,
            "sha256": prod_sha,
            "delta_rms_difference_vs_current_kcal": float(np.sqrt(np.mean(dd ** 2))),
            "n_nodes_delta_moved_above_0.01": int(np.sum(np.abs(dd) > 0.01)),
            "note": "E_ref = lowest of the node's own starts, E_MM a single "
                    "restrained MM minimisation from that geometry: the "
                    "policy the shipped CLI runs per point and the relaxed "
                    "scans were computed under",
        },
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "platform": platform.platform()},
        "e_mm_field": "e_mm",
        "e_mm_zeroing": "atom_indices",
        "instance_list": "grid",
        "fit_settings": "FitSettings(random_state=r), design_mode and "
                        "angle_source='mm' set; everything else shipped "
                        "(greedy, ridge_auto=True, keyed folds)",
        "random_states": [int(s) for s in seeds],
        "joint_draws_per_random_state": int(draws),
        "joint_sampler": "numpy default_rng(draw).choice(usable nodes, N, "
                         "replace=False), draws 0..draws-1, as in item 4r",
        "grid_n_starts": int(tasks[0]["grid_n_starts"]),
        "equal_reference_calls_rule": "joint N = floor(separate calls / "
                                      "grid_n_starts): the joint side never "
                                      "spends more",
        "rmse_gaff2_baseline": gaff,
        "minimum_slice_current_grid": ms,
        "relaxed_scan_slice_origin": so,
        "e_ref_rel_at_minimum_slice": _eref_at(ms),
        "e_ref_rel_at_scan_origin": _eref_at(so),
        "scans_files": [f"reports/data/relaxed_scans_{name}.json",
                        f"reports/data/relaxed_scans_v1chain_{name}.json"],
        "summary": summarise(name, tasks, gaff),
        "tasks_raw": tasks,
    }


def report(res: Dict[str, Any]) -> str:
    lines = [f"{res['molecule']} (d={res['d']}): GAFF2 bar "
             f"{res['rmse_gaff2_baseline']:.4f}; production-policy grid "
             f"{res['production_policy_grid']['commit']} "
             f"(delta differs by "
             f"{res['production_policy_grid']['delta_rms_difference_vs_current_kcal']:.4f}"
             f" RMS)"]
    for mode, m in res["summary"].items():
        fg = m["full_grid_shipped_fit"]
        lines.append(f"  [{mode}] full-grid shipped fit {fg['median']:.4f} "
                     f"[{fg['min']:.4f}-{fg['max']:.4f}]")
        for key, c in m["cells"].items():
            if c["scoring"] != "rmse_full":
                continue
            s, j = c["separate"], c["joint"]
            lines.append(
                f"    {c['protocol']:30s} {c['axis']:22s} "
                f"{c['joint_variant'][:10]:10s} sep {s['median']:.4f} "
                f"(mean {s['mean']:.4f}+-{s['sd']:.4f})"
                f" (n={s['n']}) @{c['separate_n_reference_calls']:4d} | joint@"
                f"{c['joint_n_points']:<3d} {j['median']:.4f} "
                f"[{j['p25']:.4f}-{j['p75']:.4f}] sd {j['sd']:.4f} | gap "
                f"{c['gap_separate_median_minus_joint_median']:+.4f} "
                f"({c['gap_over_pooled_sd']:+.2f} sd) win "
                f"{c['joint_win_rate_paired']:.0%}  -> {c['verdict']}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all",
                    choices=["butanol", "ccssco", "all"])
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--draws", type=int, default=25)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-all-slices", action="store_true")
    ap.add_argument("--max-slices", type=int, default=400)
    ap.add_argument("--json", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    names = ["butanol", "ccssco"] if args.molecule == "all" else [args.molecule]
    for name in names:
        t0 = time.time()
        res = run(name, seeds, args.draws, args.workers,
                  not args.no_all_slices, args.max_slices)
        res["wall_s"] = time.time() - t0
        res["command"] = " ".join(
            [os.path.relpath(os.path.abspath(__file__), REPO)]
            + list(sys.argv[1:] if argv is None else argv))
        print(report(res))
        path = args.json.format(molecule=name)
        with open(path, "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"wrote {os.path.relpath(path, REPO)} ({res['wall_s']:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
