#!/usr/bin/env python
"""Is "the floor" a floor?  Two measurements the audit says it is not.

    python benchmarks/validation/floor_lottery.py --molecule all --permutations 50

**This script measures the SUPERSEDED floor definition, on purpose.**  Since
2026-12-06 ``gtfit.FLOOR_SETTINGS_OVERRIDES`` carries ``term_search="none"``,
so ``consistent_full_grid_fit`` now returns the basis minimum and the defect
below is fixed rather than merely disclosed -- see
``benchmarks/validation/floor_definition.py``, which measures the *current*
floor and its invariance.  Everything here therefore passes
``term_search="greedy"`` **explicitly**: the ``published`` column keeps naming
the number the reports carried before the change, so the correction can be
audited instead of taken on trust, and so the findings below stay reproducible.

**Audit findings 19 and 21.**  Every "gap to the floor" in this project was a
gap to ``gtfit.consistent_full_grid_fit``, which ``gtfit.py`` documented as
"the best energy fit the basis can achieve on every node".  The auditor
showed it was neither a minimum nor a stable number:

1. **It is not the minimum of its own basis.**  The published value comes from
   a *greedy term search*; forcing the full basis (``term_search="none"``) is
   the real least-squares minimum, and on acetanilide it reaches **0.6591**
   against the published **0.7806**.

2. **It is a lottery.**  ``fitting._fold_indices`` permutes row *positions*
   with a fixed ``random_state``, so which point lands in which CV fold --
   and hence which model the search selects -- depends on the order the rows
   happen to be in.  This project already disclosed that (item 7 finding 15:
   the same 144 acetanilide points gave 0.8368 in draw order and 0.7806 in C
   order), but disclosed its *magnitude* from butanol, where the spread is
   0.0152.  On a drug-like molecule it is ~25x larger.

3. **And the published floors are unregularised while the shipped fitter is
   ridged** (finding 21), so no published "gap to floor" describes the
   configuration that ships.  Measured here as a fourth column.

This script measures all four quantities per molecule so the numbers are
reproducible rather than quoted:

* ``published`` -- the greedy search at the stored row order, i.e. the number
  the reports carried before 2026-12-06;
* ``full_basis`` -- ``term_search="none"``, the real minimum of the basis,
  which is what ``consistent_full_grid_fit`` now returns by default;
* ``permuted`` -- the greedy search over ``--permutations`` random row orders,
  reported as min / median / max / spread;
* ``ridged`` -- the same greedy search with the production ridge on, which is
  what the package actually exports.

**Finding 2 is fixed in the shipped code since 2026-12-10.** The CV folds are
keyed on the points (``fitting._fold_order``,
``reports/changes/row_order_invariance.md``), so under the default
``--fold-scheme keyed`` the ``permuted`` spread is 0 on every grid. To keep
measuring the lottery itself, ``--fold-scheme positional`` runs everything
under the folds the package used until then
(``row_order_invariance.fold_scheme``). Every record carries the scheme it
was measured under. The two runs are committed separately:

    python benchmarks/validation/floor_lottery.py --molecule all --permutations 50
    python benchmarks/validation/floor_lottery.py --molecule all --permutations 50 \
        --fold-scheme positional --json reports/data/floor_lottery_positional_folds.json

It writes ``reports/data/floor_lottery.json`` (or ``--json``) and changes
nothing else.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("floor_lottery")

#: the five molecules with a committed grid, and where each one lives
MOLECULES: Dict[str, Optional[str]] = {
    "butane": None,
    "butanol": None,
    "ccssco": None,
    "acetanilide": "unseen",
    "glycol": "unseen",
}

__all__ = ["floors_for", "main"]


def _load(name: str):
    from benchmarks.ground_truth.loader import load_ground_truth

    kw: Dict[str, Any] = {"zeroing": "type", "with_geometries": True}
    if MOLECULES.get(name) == "unseen":
        from benchmarks.unseen.molecules import UNSEEN_DIR

        kw["root"] = UNSEEN_DIR
    return load_ground_truth(name, **kw)


def _system(name: str):
    # one resolver, shared with `parametrizani2 refit --ground-truth`
    # (benchmarks/ground_truth/consistent.py): dev grids from the cached
    # topology, unseen grids from unseen_system -- as this function did inline
    from benchmarks.ground_truth.consistent import grid_system

    return grid_system(name)


def _permuted_floor(gt, sysinfo, order: np.ndarray) -> float:
    """The greedy floor with the grid's rows in ``order``."""
    from benchmarks.validation import gtfit

    _res, rmse = gtfit.consistent_full_grid_fit(
        gtfit.permute_grid(gt, order), sysinfo, term_search="greedy"
    )
    return float(rmse)


def floors_for(name: str, permutations: int = 50, seed: int = 20261130,
               scheme: str = "keyed") -> Dict[str, Any]:
    """All four floor measurements for one molecule, under one fold scheme."""
    from benchmarks.validation.row_order_invariance import fold_scheme

    with fold_scheme(scheme):
        out = _floors_for(name, permutations, seed)
    out["fold_scheme"] = scheme
    if "note" in out:
        out["note"] += (
            " fold_scheme: " + (
                "positional, i.e. the CV folds the package used until "
                "2026-12-10, run on purpose to measure that lottery; the "
                "shipped code is the keyed scheme, under which no row order "
                "moves the fit." if scheme == "positional" else
                "keyed, i.e. the shipped CV folds since 2026-12-10, keyed on "
                "the points, so the permuted spread is 0 and the sentence "
                "above describes the positional scheme, not this record."))
    return out


def _floors_for(name: str, permutations: int, seed: int) -> Dict[str, Any]:
    from benchmarks.validation import gtfit
    from parametrizani2.types import FitSettings

    gt = _load(name)
    sysinfo = _system(name)
    if sysinfo is None:
        return {"molecule": name, "skipped": "no cached topology"}

    out: Dict[str, Any] = {
        "molecule": name,
        "n_points": int(gt.n_points),
        "d": int(gt.d),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # term_search is explicit on BOTH calls: the floor default is now
        # "none", and the point of this script is the contrast.
        res, published = gtfit.consistent_full_grid_fit(
            gt, sysinfo, term_search="greedy"
        )
        out["published"] = float(published)
        out["published_n_params"] = int(res.n_params)

        res_full, full = gtfit.consistent_full_grid_fit(
            gt, sysinfo, term_search="none"
        )
        out["full_basis"] = float(full)
        out["full_basis_n_params"] = int(res_full.n_params)
        out["published_above_full_basis"] = float(published - full)

        # the configuration that actually ships
        res_ridge, ridged = gtfit.consistent_full_grid_fit(
            gt, sysinfo,
            settings=FitSettings(design_mode="shared", angle_source="mm"),
        )
        out["ridged"] = float(ridged)
        out["ridge_used"] = float(res_ridge.ridge_used)
        out["ridged_minus_published"] = float(ridged - published)

        rng = np.random.default_rng(seed)
        n = int(gt.n_points)
        values: List[float] = []
        for _ in range(int(permutations)):
            order = rng.permutation(n)
            try:
                values.append(_permuted_floor(gt, sysinfo, order))
            except Exception as exc:  # noqa: BLE001
                logger.debug("%s: a permutation failed (%s)", name, exc)
    arr = np.asarray(values, dtype=float)
    if arr.size:
        out["permuted"] = {
            "n": int(arr.size),
            "min": float(arr.min()),
            "median": float(np.median(arr)),
            "max": float(arr.max()),
            "spread": float(arr.max() - arr.min()),
            "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "published_percentile": float(
                100.0 * np.mean(arr <= float(published))
            ),
        }
    out["note"] = (
        "published = the greedy term search at the stored row order, i.e. the "
        "number in the reports. full_basis = term_search='none', the real "
        "least-squares minimum of the same basis. permuted = the same greedy "
        "search over random row orders; fitting._fold_indices permutes row "
        "POSITIONS with a fixed random_state, so the fold partition and "
        "therefore the selected model depend on the row order. ridged = the "
        "production configuration, which is what the package exports and what "
        "no published gap-to-floor describes."
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all",
                    choices=sorted(MOLECULES) + ["all"])
    ap.add_argument("--permutations", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument(
        "--fold-scheme", default="keyed", choices=("keyed", "positional"),
        help="keyed: the shipped CV folds (since 2026-12-10), under which no "
             "row order moves the fit; positional: the folds the package "
             "used until then, which is the lottery this script was written "
             "to measure")
    ap.add_argument(
        "--json",
        default=os.path.join(REPO, "reports", "data", "floor_lottery.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    names = sorted(MOLECULES) if args.molecule == "all" else [args.molecule]
    out: Dict[str, Any] = {}
    header = (f'{"molecule":14s} {"published":>10s} {"full basis":>11s} '
              f'{"ridged":>8s} {"perm min":>9s} {"perm max":>9s} '
              f'{"spread":>8s}')
    print(header)
    for name in names:
        rec = floors_for(name, args.permutations, args.seed, args.fold_scheme)
        out[name] = rec
        if rec.get("skipped"):
            print(f'{name:14s} skipped: {rec["skipped"]}')
            continue
        p = rec.get("permuted") or {}
        print(
            f'{name:14s} {rec["published"]:10.4f} {rec["full_basis"]:11.4f} '
            f'{rec["ridged"]:8.4f} {p.get("min", float("nan")):9.4f} '
            f'{p.get("max", float("nan")):9.4f} '
            f'{p.get("spread", float("nan")):8.4f}'
        )
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(
                {"generated_by": "benchmarks/validation/floor_lottery.py",
                 "permutations": int(args.permutations),
                 "seed": int(args.seed),
                 "fold_scheme": args.fold_scheme,
                 "molecules": out}, fh, indent=2, default=str,
            )
        print(f"\nwrote {os.path.relpath(args.json, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
