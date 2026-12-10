#!/usr/bin/env python
"""The published floor, as a bound: measure it, and show it is one.

    python benchmarks/validation/floor_definition.py --molecule all \
        --permutations 10

**Audit finding 1, the half about the floor itself.**  Until 2026-12-06 the
published "floor" was ``gtfit.consistent_full_grid_fit`` with ``term_search``
left at its production default, i.e. *the greedy term search at whichever row
order the grid happened to be stored in*.  ``fitting._fold_indices`` partitions
the CV folds by row **position**, so the fold split -- and therefore the model
the greedy search selects -- moves with that order.  The published number was
one draw of a lottery, and on all five grids some reordering of the same points
gets below it.  ``floor_lottery.py`` measures that defect; this script measures
its replacement.

``gtfit.FLOOR_SETTINGS_OVERRIDES`` now carries ``term_search="none"``, so the
floor is the **minimum of the basis**: ordinary least squares with every
periodicity present, no penalty, on every usable node.  Two properties follow,
and this script checks both rather than asserting them:

1. **It is a bound.**  Every term set the search could have selected is a
   subset of the full basis, so its OLS residual cannot be below the full
   basis's.  Checked here as ``greedy_above_basis_minimum >= 0`` on every
   molecule and every design mode, and as
   ``row_order.greedy.min >= basis_minimum`` -- no row order, favourable or
   not, beats the bound.
2. **It does not depend on the row order.**  An OLS solution is invariant
   under a permutation of its rows and there is no search left to perturb, so
   the only residual movement is solver noise.  Measured over
   ``--permutations`` random orders, reported next to the greedy spread over
   *the same* orders so the contrast is like-for-like.

**Conditioning.**  The full basis is collinear, so the coefficient vector is
unstable (``cond`` up to 4e6; DESIGN 3.9).  A floor is a residual, not a
parameter set, so this does not by itself make the number untrustworthy -- but
"does not by itself" is a claim, so the residual's own stability is measured:
``rcond`` is swept over 1e-14..1e-6, which moves where the solver truncates the
small singular values, and the spread of the resulting floor is reported per
molecule and per design mode.  A molecule whose ``rcond`` spread is a
meaningful fraction of its floor would be one whose floor should not be
published; ``flags`` names any such case.

Both design modes are measured, because the project publishes both -- and
``nominal`` twice, because the project publishes it on both ``E_MM`` surfaces
and the two are different numbers:

* ``shared`` -- ``gtfit.consistent_full_grid_fit`` on the type-level grid with
  the type-level instance list, which is the reference configuration (item 5)
  and the source of every headline floor;
* ``nominal`` -- ``gtfit.full_grid_fit`` on the **index-level** grid, which is
  what ``benchmarks/unseen/check_grid.py`` publishes beside the ``shared``
  floor (item 7's "Floors and baselines" tables);
* ``nominal_typelevel`` -- the same fit on the **type-level** grid, which is
  the ``nominal`` floor ``heldout_stopping.py`` scores its stopping rule
  against (``reports/validation.md``, ``reports/data/heldout_*.json``).

**Since 2026-12-10 the CV folds are keyed on the points**
(``fitting._fold_order``, ``reports/changes/row_order_invariance.md``), so
under the shipped code the greedy search no longer moves with the row order
either: ``row_order.greedy`` has spread 0. Two blocks keep the record
informative:

* ``row_order.greedy_positional_folds`` re-runs the greedy search over the
  same orders under the positional folds the package used until then
  (``row_order_invariance.fold_scheme("positional")``). That is the
  superseded lottery, measured on purpose and labelled as such.
* ``greedy_by_seed`` is the greedy search at the stored order over
  ``random_state`` 0-4. That is the CV variance that remains.

It writes ``reports/data/floor_definition.json`` and changes nothing else.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("floor_definition")

#: Every committed grid, and where each one lives.  The first five are the
#: headline set -- the molecules whose floors the SUMMARY table publishes.  The
#: two item 9c acetanilide regenerations are measured as well, because
#: ``reports/`` quotes their floors too and those numbers move with the
#: definition; they are not a sixth and seventh molecule.
MOLECULES: Dict[str, Optional[str]] = {
    "butane": None,
    "butanol": None,
    "ccssco": None,
    "acetanilide": "unseen",
    "glycol": "unseen",
    "acetanilide24": "unseen",
    "acetanilide24s8": "unseen",
}

#: the five whose floors are the published headline numbers
HEADLINE = ("butane", "butanol", "ccssco", "acetanilide", "glycol")

#: ``rcond`` values swept to probe the residual's stability.  1e-10 is
#: ``FitSettings.rcond``'s default and is included so the sweep brackets it.
RCOND_SWEEP = (1.0e-14, 1.0e-12, 1.0e-10, 1.0e-8, 1.0e-6)

#: a floor whose ``rcond`` spread exceeds this fraction of itself is reported
#: as unstable rather than published
RCOND_SPREAD_FRACTION = 0.01

__all__ = ["floors_for", "main", "MOLECULES", "HEADLINE",
           "RCOND_SWEEP", "MODES"]


def _load(name: str, zeroing: Optional[str]):
    from benchmarks.ground_truth.loader import load_ground_truth

    kw: Dict[str, Any] = {"with_geometries": True}
    if zeroing is not None:
        kw["zeroing"] = zeroing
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


def _fitter(name: str, mode: str, sysinfo) -> Callable[[Any], Any]:
    """``gt -> (result, rmse)`` for one molecule in one design mode."""
    from benchmarks.validation import gtfit

    if mode == "shared":
        return lambda gt, **kw: gtfit.consistent_full_grid_fit(
            gt, sysinfo, **kw
        )
    if mode in ("nominal", "nominal_typelevel"):
        return lambda gt, **kw: gtfit.full_grid_fit(gt, "nominal", "mm", **kw)
    raise ValueError(mode)


#: design mode -> the ``zeroing`` the grid must be loaded with.  ``None`` means
#: the loader's index-level default.
MODES: Dict[str, Optional[str]] = {
    "shared": "type",
    "nominal": None,
    "nominal_typelevel": "type",
}


def _describe(res, rmse: float) -> Dict[str, Any]:
    return {
        "rmse": float(rmse),
        "n_columns": int(res.n_params),
        "rank": int(res.rank),
        "rank_deficient": bool(res.rank_deficient),
        "cond": float(res.condition_number),
        "ridge_used": float(getattr(res, "ridge_used", 0.0) or 0.0),
    }


def _or_nan(value) -> float:
    """``float(value)``, or NaN -- so that a true 0.0 prints as 0.0."""
    return float("nan") if value is None else float(value)


def _spread(values: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(list(values), dtype=float)
    if not arr.size:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "max": float(arr.max()),
        "spread": float(arr.max() - arr.min()),
        "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
    }


def _one_mode(name: str, mode: str, sysinfo, permutations: int, seed: int
              ) -> Dict[str, Any]:
    from benchmarks.validation import gtfit

    gt = _load(name, MODES[mode])
    fit = _fitter(name, mode, sysinfo)
    out: Dict[str, Any] = {"n_points": int(gt.n_points), "d": int(gt.d)}

    # 1. the floor itself: the harness default, which must BE the basis minimum
    res_default, floor = fit(gt)
    out["floor"] = _describe(res_default, floor)
    res_forced, forced = fit(gt, term_search="none")
    out["basis_minimum"] = _describe(res_forced, forced)
    out["default_is_the_basis_minimum"] = bool(
        abs(float(floor) - float(forced)) < 1e-10
    )

    # 2. the superseded quantity, for contrast
    res_greedy, greedy = fit(gt, term_search="greedy")
    out["greedy_stored_order"] = _describe(res_greedy, greedy)
    out["greedy_above_basis_minimum"] = float(greedy - forced)

    # 3. row-order invariance, both definitions over the SAME orders
    rng = np.random.default_rng(seed)
    basis_vals: List[float] = []
    greedy_vals: List[float] = []
    orders: List[np.ndarray] = []
    for _ in range(int(permutations)):
        order = rng.permutation(int(gt.n_points))
        orders.append(order)
        shuffled = gtfit.permute_grid(gt, order)
        try:
            basis_vals.append(float(fit(shuffled, term_search="none")[1]))
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s/%s: a basis permutation failed (%s)",
                         name, mode, exc)
        try:
            greedy_vals.append(float(fit(shuffled, term_search="greedy")[1]))
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s/%s: a greedy permutation failed (%s)",
                         name, mode, exc)
    row = {"basis_minimum": _spread(basis_vals), "greedy": _spread(greedy_vals)}
    if greedy_vals:
        row["greedy"]["stored_order_percentile"] = float(
            100.0 * np.mean(np.asarray(greedy_vals) <= float(greedy))
        )
        row["greedy_orders_below_the_bound"] = int(
            np.sum(np.asarray(greedy_vals) < float(forced) - 1e-12)
        )
    if basis_vals:
        row["basis_minimum"]["max_abs_deviation_from_stored_order"] = float(
            np.max(np.abs(np.asarray(basis_vals) - float(forced)))
        )

    # 3b. Since 2026-12-10 the CV folds are keyed on the points
    # (reports/changes/row_order_invariance.md), so under the shipped code
    # ``row_order.greedy`` no longer moves. The lottery the basis-minimum
    # definition replaced is still measured, explicitly, by re-running the
    # same greedy search over the same orders under the positional folds the
    # package used until then (``row_order_invariance.fold_scheme``). What is
    # left of the CV variance is the seed, measured at the stored order over
    # random_state 0-4.
    from benchmarks.validation.row_order_invariance import fold_scheme

    pos_vals: List[float] = []
    with fold_scheme("positional"):
        res_gp, greedy_pos = fit(gt, term_search="greedy")
        for order in orders:
            try:
                pos_vals.append(float(fit(gtfit.permute_grid(gt, order),
                                          term_search="greedy")[1]))
            except Exception as exc:  # noqa: BLE001
                logger.debug("%s/%s: a positional-fold permutation failed (%s)",
                             name, mode, exc)
    out["greedy_stored_order_positional_folds"] = _describe(res_gp, greedy_pos)
    row["greedy_positional_folds"] = _spread(pos_vals)
    row["greedy_positional_folds"]["fold_scheme"] = (
        "positional: the CV folds the package used until 2026-12-10, kept to "
        "measure the superseded lottery; not the shipped code")
    if pos_vals:
        row["greedy_positional_folds"]["stored_order_percentile"] = float(
            100.0 * np.mean(np.asarray(pos_vals) <= float(greedy_pos)))
        row["greedy_positional_folds_orders_below_the_bound"] = int(
            np.sum(np.asarray(pos_vals) < float(forced) - 1e-12))
    by_seed: List[float] = []
    for rs in range(5):
        try:
            by_seed.append(float(fit(gt, term_search="greedy", random_state=rs)[1]))
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s/%s: greedy at random_state %d failed (%s)",
                         name, mode, rs, exc)
    out["greedy_by_seed"] = dict(_spread(by_seed), values=by_seed,
                                 random_state=list(range(5)))
    out["greedy_by_seed_below_the_bound"] = int(
        np.sum(np.asarray(by_seed) < float(forced) - 1e-12))
    out["row_order"] = row

    # 4. does the RESIDUAL inherit the coefficient vector's instability?
    #
    # Read this sweep with its two regimes kept apart.  ``rcond`` is the
    # threshold below which ``solve_lls`` treats a scaled singular value as
    # zero, so while ``rcond < 1/cond`` every direction is kept and the solver
    # is solving the SAME problem -- any movement there is numerical noise and
    # is the stability the ill-conditioned basis puts in question.  Once
    # ``rcond`` rises above ``1/cond`` the solver drops a real direction, which
    # is truncated-SVD regularization: the residual then rises for a
    # mathematical reason, not an unstable one, and a bound measured that way
    # is a different (and higher) bound.  So the flag is driven by
    # ``spread_full_rank``, and the truncating values are reported separately
    # rather than averaged in.
    rows: List[Dict[str, Any]] = []
    for rc in RCOND_SWEEP:
        rec: Dict[str, Any] = {"rcond": float(rc)}
        try:
            r, v = fit(gt, rcond=float(rc))
            rec.update(rmse=float(v), rank=int(r.rank),
                       n_columns=int(r.n_params),
                       rank_deficient=bool(r.rank_deficient))
        except Exception as exc:  # noqa: BLE001
            logger.debug("%s/%s: rcond=%g failed (%s)", name, mode, rc, exc)
            rec.update(rmse=float("nan"), error=str(exc))
        rows.append(rec)
    full_rank = [r["rmse"] for r in rows
                 if np.isfinite(r.get("rmse", float("nan")))
                 and not r.get("rank_deficient", True)]
    truncating = [r["rcond"] for r in rows if r.get("rank_deficient")]
    out["rcond"] = {
        "sweep": rows,
        "full_rank": _spread(full_rank),
        "spread_full_rank": (
            float(max(full_rank) - min(full_rank)) if full_rank else None
        ),
        "spread_full_rank_as_fraction_of_floor": (
            float((max(full_rank) - min(full_rank)) / abs(float(floor)))
            if full_rank and float(floor) != 0.0 else None
        ),
        "truncates_at_rcond": (min(truncating) if truncating else None),
        "reciprocal_cond": (
            float(1.0 / out["floor"]["cond"]) if out["floor"]["cond"] else None
        ),
    }
    return out


def floors_for(name: str, permutations: int = 10, seed: int = 20261206
               ) -> Dict[str, Any]:
    """The floor, its invariance and its conditioning, in both design modes."""
    sysinfo = _system(name)
    if sysinfo is None:
        return {"molecule": name, "skipped": "no cached topology"}
    out: Dict[str, Any] = {"molecule": name}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mode in MODES:
            out[mode] = _one_mode(name, mode, sysinfo, permutations, seed)

    flags: List[str] = []
    for mode in MODES:
        rec = out[mode]
        frac = rec["rcond"].get("spread_full_rank_as_fraction_of_floor")
        if frac is not None and frac > RCOND_SPREAD_FRACTION:
            flags.append(
                f"{mode}: the floor moves by "
                f"{rec['rcond']['spread_full_rank']:.4g} "
                f"({100.0 * frac:.1f}% of itself) across rcond values that all "
                "keep the solve at full rank, so the residual itself is not "
                "stable and this number should not be published"
            )
        if rec["row_order"]["basis_minimum"].get("spread", 0.0) > 1e-6:
            flags.append(
                f"{mode}: the basis minimum moved by "
                f"{rec['row_order']['basis_minimum']['spread']:.3g} under row "
                "permutation, which it must not"
            )
        if rec["basis_minimum"]["rank_deficient"]:
            flags.append(
                f"{mode}: the full basis is rank deficient "
                f"(rank {rec['basis_minimum']['rank']} of "
                f"{rec['basis_minimum']['n_columns']} columns), so the bound "
                "is the minimum of a smaller basis than it names"
            )
        cols = rec["basis_minimum"]["n_columns"]
        if cols > 0.75 * rec["n_points"]:
            flags.append(
                f"{mode}: {cols} columns on {rec['n_points']} nodes -- the "
                "bound is close to interpolation and so weak as a bound, even "
                "though it is still a bound"
            )
        if not rec["default_is_the_basis_minimum"]:
            flags.append(
                f"{mode}: the harness default is NOT the basis minimum, so "
                "gtfit.FLOOR_SETTINGS_OVERRIDES and this script disagree"
            )
    out["flags"] = flags
    out["note"] = (
        "floor = gtfit's harness default, which is now the basis minimum "
        "(term_search='none', ridge off) on every usable node. basis_minimum "
        "= the same thing with term_search forced explicitly, so that "
        "default_is_the_basis_minimum checks the default rather than assuming "
        "it. greedy_stored_order = the SUPERSEDED definition, the greedy term "
        "search at the stored row order. row_order = both definitions over "
        "the same random permutations of the stored order. rcond = the floor "
        "refitted with the solver's rank-truncation threshold swept, which is "
        "the stability the ill-conditioned full basis puts in question."
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all",
                    choices=sorted(MOLECULES) + ["all"])
    ap.add_argument("--permutations", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--mode", default="shared", choices=sorted(MODES),
                    help="which design mode the printed table shows")
    ap.add_argument(
        "--json",
        default=os.path.join(REPO, "reports", "data", "floor_definition.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)

    names = sorted(MOLECULES) if args.molecule == "all" else [args.molecule]
    out: Dict[str, Any] = {}
    print(f"design mode: {args.mode}")
    print(f'{"molecule":14s} {"floor":>9s} {"cols":>5s} {"cond":>9s} '
          f'{"perm spread":>12s} {"rcond spread":>13s} {"greedy":>9s} '
          f'{"greedy spread":>14s}')
    for name in names:
        rec = floors_for(name, args.permutations, args.seed)
        out[name] = rec
        if rec.get("skipped"):
            print(f'{name:14s} skipped: {rec["skipped"]}')
            continue
        m = rec[args.mode]
        print(
            f'{name:14s} {m["floor"]["rmse"]:9.4f} '
            f'{m["floor"]["n_columns"]:5d} {m["floor"]["cond"]:9.2e} '
            f'{m["row_order"]["basis_minimum"]["spread"]:12.2e} '
            f'{_or_nan(m["rcond"]["spread_full_rank"]):13.2e} '
            f'{m["greedy_stored_order"]["rmse"]:9.4f} '
            f'{m["row_order"]["greedy"]["spread"]:14.4f}'
        )
        for flag in rec["flags"]:
            print(f'{"":14s} FLAG {flag}')
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(
                {"generated_by": "benchmarks/validation/floor_definition.py",
                 "permutations": int(args.permutations),
                 "seed": int(args.seed),
                 "rcond_sweep": [float(v) for v in RCOND_SWEEP],
                 "molecules": out}, fh, indent=2, default=str,
            )
        print(f"\nwrote {os.path.relpath(args.json, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
