#!/usr/bin/env python
"""Does the shipped fit depend on the order its points are stored in?

    OMP_NUM_THREADS=1 python benchmarks/validation/row_order_invariance.py \
        --molecule all --permutations 10 --seed 12345 \
        --json reports/data/row_order_invariance.json

Audit referee items 5 and 13 (A-P3, S-P3).  Until 2026-12-10
``fitting._fold_indices`` drew the CV folds as ``rng.permutation(n)`` over row
**positions**, so the same points stored in a different order fell into
different folds.  The greedy term search scores every candidate on those folds,
so it selected different terms, and ``ridge_auto`` -- deterministic *given* the
term set -- then selected a different lambda for the different term set: 2 of
10 orders gave butane no penalty at all and 4 of 10 acetanilide (A-P3).

The folds are now keyed on the points themselves (a salted hash of each
point's wrapped, rounded driven angles; see ``fitting._fold_order``), and
``fitting.fit`` solves on that canonical order.  This script measures both
schemes on the **same** row orders:

* ``keyed`` -- the shipped code as it stands;
* ``positional`` -- the superseded ``_fold_indices``, re-implemented verbatim
  below and patched in for the duration of the measurement, so the "before"
  column is reproducible from this commit without checking out another one.

Each scheme is run in two configurations: ``shipped`` (``FitSettings()``:
``shared``, greedy, ``ridge_auto=True``) and ``ridge_off`` (the same with
``ridge_auto=False``, the auditor's "raw").  Order 0 is the stored order; the
other ``--permutations - 1`` come from ``default_rng(--seed)``, the auditor's
own seed (``audit/A1b_row_order.py``).

**Item 13** is a reporting fix: the published floors are the unregularised
basis minimum while the shipped fitter is ridged, so a "gap to the floor" mixes
two estimators.  ``--like-for-like`` (on by default) records, at the stored
order, the four full-grid fits a like-for-like gap needs: the shipped
configuration and the full basis *with* ``ridge_auto``, and the greedy search
and the full basis (the published floor) *without* it.

Writes the JSON and changes nothing else.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import platform
import sys
import time
import warnings
from dataclasses import replace
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("row_order_invariance")

#: the five headline grids: three development molecules, two unseen
MOLECULES = ("butane", "butanol", "ccssco", "acetanilide", "glycol")
DEVELOPMENT = ("butane", "butanol", "ccssco")

SCHEMES = ("keyed", "positional")
CONFIGS = ("shipped", "ridge_off")


# --------------------------------------------------------------------------
# the superseded fold assignment, verbatim (fitting.py before 2026-12-10)
# --------------------------------------------------------------------------


def _positional_fold_indices(n: int, settings) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Train/test splits for the requested model-selection scheme (OLD)."""
    rng = np.random.default_rng(settings.random_state)
    order = rng.permutation(n)
    if settings.model_selection == "holdout":
        n_test = max(1, int(round(settings.holdout_frac * n)))
        test = order[:n_test]
        train = order[n_test:]
        return [(np.sort(train), np.sort(test))]
    k = int(settings.n_folds)
    if k < 2:
        raise ValueError(f"n_folds must be >= 2, got {k}")
    k = min(k, n)
    folds = np.array_split(order, k)
    out = []
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        out.append((np.sort(train), np.sort(test)))
    return out


@contextlib.contextmanager
def fold_scheme(scheme: str) -> Iterator[None]:
    """Run the package under ``scheme`` (``keyed`` is the shipped code)."""
    from parametrizani2 import fitting

    if scheme == "keyed":
        yield
        return
    if scheme != "positional":
        raise ValueError(scheme)
    saved_folds = fitting._fold_indices
    saved_order = fitting._fold_order
    # the old cv_rmse passed n; the new one passes the FitData.  The old fit()
    # also solved on the stored order, so the canonical reordering is undone
    # by making the fold order the identity.
    fitting._fold_indices = (                                  # type: ignore
        lambda data, settings: _positional_fold_indices(
            data if isinstance(data, int) else data.n_points, settings)
    )
    fitting._fold_order = (                                    # type: ignore
        lambda data, settings: np.arange(data.n_points)
    )
    try:
        yield
    finally:
        fitting._fold_indices = saved_folds                    # type: ignore
        fitting._fold_order = saved_order                      # type: ignore


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------


def _load(name: str):
    from benchmarks.validation.floor_definition import _load as fd_load
    from benchmarks.validation.floor_definition import _system

    return fd_load(name, "type"), _system(name)


def _params(res) -> Dict[str, List[Tuple[int, float, float]]]:
    return {
        k: [(int(t.periodicity), float(t.pk), float(t.phase)) for t in ps.terms]
        for k, ps in sorted(res.parameter_sets.items())
    }


def _describe(res, rmse: float) -> Dict[str, Any]:
    return {
        "rmse_full_grid": float(rmse),
        "ridge_used": float(res.ridge_used),
        "ridge_failed": bool(getattr(res, "ridge_failed", False)),
        "n_columns": int(res.n_params),
        "term_sets": {k: sorted(int(n) for n in v)
                      for k, v in sorted(res.term_sets.items())},
        "rmse_cv": None if res.rmse_cv is None else float(res.rmse_cv),
        "rmse_train": float(res.rmse_train),
        "cancellation_ratio": float(res.cancellation_ratio),
        "max_abs_pk": float(res.max_abs_pk),
    }


def _max_param_delta(a, b) -> Optional[float]:
    """max |dPK| over matching terms, or None if the term sets differ."""
    pa, pb = _params(a), _params(b)
    if {k: [t[0] for t in v] for k, v in pa.items()} != \
            {k: [t[0] for t in v] for k, v in pb.items()}:
        return None
    worst = 0.0
    for k in pa:
        for (_n, pk1, _p1), (_n2, pk2, _p2) in zip(pa[k], pb[k]):
            worst = max(worst, abs(pk1 - pk2))
    return worst


def _max_coeff_delta(a, b) -> Optional[float]:
    ca = np.asarray(a.coefficients, float)
    cb = np.asarray(b.coefficients, float)
    if ca.shape != cb.shape or list(a.column_labels) != list(b.column_labels):
        return None
    return float(np.max(np.abs(ca - cb))) if ca.size else 0.0


def _summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    rmse = np.asarray([r["rmse_full_grid"] for r in rows], float)
    lams = [r["ridge_used"] for r in rows]
    terms = [json.dumps(r["term_sets"], sort_keys=True) for r in rows]
    deltas = [r["max_abs_dpk_vs_stored_order"] for r in rows[1:]]
    cdeltas = [r["max_abs_dcoeff_vs_stored_order"] for r in rows[1:]]
    # the mechanism: the ladder is deterministic given the term set, so every
    # order that selected the same terms must have selected the same lambda
    lam_by_terms: Dict[str, set] = {}
    for t, lam in zip(terms, lams):
        lam_by_terms.setdefault(t, set()).add(lam)
    return {
        "lambda_is_a_function_of_the_term_set": all(
            len(v) == 1 for v in lam_by_terms.values()),
        "n": int(rmse.size),
        "lambdas": lams,
        "distinct_lambdas": sorted(set(lams)),
        "n_orders_with_no_ridge": int(sum(1 for x in lams if x == 0.0)),
        "n_ridge_failed": int(sum(1 for r in rows if r["ridge_failed"])),
        "distinct_term_sets": len(set(terms)),
        "n_columns": [r["n_columns"] for r in rows],
        "rmse_full_grid": {
            "stored_order": float(rmse[0]),
            "mean": float(rmse.mean()),
            "sd": float(rmse.std(ddof=1)) if rmse.size > 1 else 0.0,
            "min": float(rmse.min()),
            "max": float(rmse.max()),
            "spread": float(rmse.max() - rmse.min()),
        },
        "orders_with_different_terms_than_stored": int(
            sum(1 for d in deltas if d is None)),
        "max_abs_dpk_vs_stored_order": (
            None if any(d is None for d in deltas)
            else float(max(deltas, default=0.0))),
        "max_abs_dcoeff_vs_stored_order": (
            None if any(d is None for d in cdeltas)
            else float(max(cdeltas, default=0.0))),
    }


# --------------------------------------------------------------------------
# the measurement
# --------------------------------------------------------------------------


def permutation_sweep(name: str, permutations: int, seed: int,
                      schemes: Sequence[str] = SCHEMES) -> Dict[str, Any]:
    from benchmarks.validation import gtfit
    from parametrizani2.types import FitSettings

    gt, sysinfo = _load(name)
    n = int(gt.n_points)
    configs = {
        "shipped": FitSettings(),
        "ridge_off": FitSettings(ridge_auto=False),
    }
    out: Dict[str, Any] = {"n_points": n, "d": int(gt.d)}
    for scheme in schemes:
        out[scheme] = {}
        for cname, settings in configs.items():
            rng = np.random.default_rng(seed)     # same orders for every cell
            rows: List[Dict[str, Any]] = []
            first = None
            t0 = time.time()
            with fold_scheme(scheme), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                for p in range(int(permutations)):
                    order = np.arange(n) if p == 0 else rng.permutation(n)
                    shuffled = gtfit.permute_grid(gt, order)
                    res, rmse = gtfit.consistent_full_grid_fit(
                        shuffled, sysinfo, settings=settings)
                    row = {"perm": p, "stored_order": p == 0,
                           **_describe(res, rmse)}
                    if first is None:
                        first = res
                        row["max_abs_dpk_vs_stored_order"] = 0.0
                        row["max_abs_dcoeff_vs_stored_order"] = 0.0
                    else:
                        row["max_abs_dpk_vs_stored_order"] = _max_param_delta(
                            first, res)
                        row["max_abs_dcoeff_vs_stored_order"] = _max_coeff_delta(
                            first, res)
                    rows.append(row)
            out[scheme][cname] = {"summary": _summary(rows), "rows": rows,
                                  "seconds": round(time.time() - t0, 1)}
            s = out[scheme][cname]["summary"]
            print(f"{name:12s} {scheme:10s} {cname:9s} "
                  f"lambda {s['distinct_lambdas']} none={s['n_orders_with_no_ridge']} "
                  f"terms={s['distinct_term_sets']} rmse "
                  f"{s['rmse_full_grid']['mean']:.4f}+-{s['rmse_full_grid']['sd']:.4f} "
                  f"[{s['rmse_full_grid']['min']:.4f},{s['rmse_full_grid']['max']:.4f}] "
                  f"stored {s['rmse_full_grid']['stored_order']:.4f} "
                  f"max|dPK| {s['max_abs_dpk_vs_stored_order']}", flush=True)
    return out


def seed_sweep(name: str, seeds: Sequence[int]) -> Dict[str, Any]:
    """``random_state`` still means something: different seeds, valid folds."""
    from benchmarks.validation import gtfit
    from parametrizani2.types import FitSettings

    gt, sysinfo = _load(name)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in seeds:
            res, rmse = gtfit.consistent_full_grid_fit(
                gt, sysinfo, settings=FitSettings(random_state=int(s)))
            rows.append({"random_state": int(s), **_describe(res, rmse)})
    rm = np.asarray([r["rmse_full_grid"] for r in rows])
    return {
        "rows": rows,
        "distinct_lambdas": sorted({r["ridge_used"] for r in rows}),
        "distinct_term_sets": len({json.dumps(r["term_sets"], sort_keys=True)
                                   for r in rows}),
        "rmse_full_grid": {"mean": float(rm.mean()),
                           "sd": float(rm.std(ddof=1)) if rm.size > 1 else 0.0,
                           "min": float(rm.min()), "max": float(rm.max())},
    }


def like_for_like(name: str) -> Dict[str, Any]:
    """Item 13: the four full-grid fits a like-for-like gap needs."""
    from benchmarks.validation import gtfit
    from parametrizani2.types import FitSettings

    gt, sysinfo = _load(name)
    cells = {
        # what ships
        "shipped_greedy_ridge_on": FitSettings(),
        # its like-for-like floor: every column, same automatic penalty
        "full_basis_ridge_on": FitSettings(term_search="none"),
        # the shipped search with the penalty off
        "greedy_ridge_off": FitSettings(ridge_auto=False),
        # the published floor (gtfit.FLOOR_SETTINGS_OVERRIDES)
        "full_basis_ridge_off": replace(FitSettings(),
                                        **gtfit.FLOOR_SETTINGS_OVERRIDES),
    }
    out: Dict[str, Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for label, s in cells.items():
            res, rmse = gtfit.consistent_full_grid_fit(gt, sysinfo, settings=s)
            out[label] = _describe(res, rmse)
        # the integrable alternative the ridge is ranked against
        # (benchmarks/md_populations/forcefield.nominal_fit: greedy, nominal,
        # on the same type-level grid), before and after, at the stored order
        res, rmse = gtfit.full_grid_fit(gt, design_mode="nominal",
                                        term_search="greedy")
        nominal = {"keyed": _describe(res, rmse)}
        with fold_scheme("positional"):
            res, rmse = gtfit.full_grid_fit(gt, design_mode="nominal",
                                            term_search="greedy")
            nominal["positional"] = _describe(res, rmse)
            res, rmse = gtfit.consistent_full_grid_fit(
                gt, sysinfo, settings=FitSettings())
            shipped_positional = _describe(res, rmse)
    r = {k: v["rmse_full_grid"] for k, v in out.items()}
    out["shipped_vs_nominal"] = {
        "keyed": {
            "shipped": r["shipped_greedy_ridge_on"],
            "nominal": nominal["keyed"]["rmse_full_grid"],
            "shipped_minus_nominal": r["shipped_greedy_ridge_on"]
            - nominal["keyed"]["rmse_full_grid"],
        },
        "positional_stored_order": {
            "shipped": shipped_positional["rmse_full_grid"],
            "shipped_ridge_used": shipped_positional["ridge_used"],
            "nominal": nominal["positional"]["rmse_full_grid"],
            "shipped_minus_nominal": shipped_positional["rmse_full_grid"]
            - nominal["positional"]["rmse_full_grid"],
        },
        "nominal_fits": nominal,
    }
    out["gaps"] = {
        "shipped_minus_full_basis_ridge_on": r["shipped_greedy_ridge_on"]
        - r["full_basis_ridge_on"],
        "greedy_ridge_off_minus_basis_minimum": r["greedy_ridge_off"]
        - r["full_basis_ridge_off"],
        "shipped_minus_basis_minimum_mixed": r["shipped_greedy_ridge_on"]
        - r["full_basis_ridge_off"],
        "ridge_cost_greedy": r["shipped_greedy_ridge_on"] - r["greedy_ridge_off"],
        "ridge_cost_full_basis": r["full_basis_ridge_on"]
        - r["full_basis_ridge_off"],
    }
    g = out["gaps"]
    print(f"{name:12s} item13 shipped {r['shipped_greedy_ridge_on']:.4f} "
          f"(lam {out['shipped_greedy_ridge_on']['ridge_used']:g}) | "
          f"full+ridge {r['full_basis_ridge_on']:.4f} "
          f"(lam {out['full_basis_ridge_on']['ridge_used']:g}) | "
          f"greedy off {r['greedy_ridge_off']:.4f} | "
          f"basis min {r['full_basis_ridge_off']:.4f} || like-for-like "
          f"{g['shipped_minus_full_basis_ridge_on']:+.4f} / "
          f"{g['greedy_ridge_off_minus_basis_minimum']:+.4f}; mixed "
          f"{g['shipped_minus_basis_minimum_mixed']:+.4f}", flush=True)
    sv = out["shipped_vs_nominal"]
    print(f"{name:12s} vs nominal: keyed shipped {sv['keyed']['shipped']:.4f} "
          f"nominal {sv['keyed']['nominal']:.4f} | positional shipped "
          f"{sv['positional_stored_order']['shipped']:.4f} nominal "
          f"{sv['positional_stored_order']['nominal']:.4f}", flush=True)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--molecule", default="all",
                    help="one of %s, or 'all'" % ", ".join(MOLECULES))
    ap.add_argument("--permutations", type=int, default=10)
    ap.add_argument("--seed", type=int, default=12345,
                    help="row-order seed (the auditor's A1b seed)")
    ap.add_argument("--schemes", default="keyed,positional")
    ap.add_argument("--fit-seeds", default="0,1,2,3,4",
                    help="random_state values for the seed sweep ('' = skip)")
    ap.add_argument("--no-like-for-like", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    names = MOLECULES if args.molecule == "all" else (args.molecule,)
    schemes = tuple(s for s in args.schemes.split(",") if s)
    fit_seeds = [int(s) for s in args.fit_seeds.split(",") if s.strip()]
    payload: Dict[str, Any] = {
        "what": "row-order invariance of the shipped fit (audit items 5, 13)",
        "command": "OMP_NUM_THREADS=1 python benchmarks/validation/"
                   "row_order_invariance.py " + " ".join(
                       argv if argv is not None else sys.argv[1:]),
        "permutations": int(args.permutations),
        "row_order_seed": int(args.seed),
        "schemes": list(schemes),
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        },
        "molecules": {},
    }
    for name in names:
        rec: Dict[str, Any] = permutation_sweep(
            name, args.permutations, args.seed, schemes)
        if fit_seeds and "keyed" in schemes:
            rec["random_state_sweep"] = seed_sweep(name, fit_seeds)
        if not args.no_like_for_like:
            rec["item13_like_for_like"] = like_for_like(name)
        payload["molecules"][name] = rec
        if args.json:
            with open(args.json, "w") as fh:
                json.dump(payload, fh, indent=1, default=float)
    if args.json:
        print("wrote", args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
