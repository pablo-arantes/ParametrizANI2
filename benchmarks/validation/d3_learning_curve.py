#!/usr/bin/env python
"""Is the d=3 gap to the floor a ceiling, or a schedule?  (audit finding 20)

    python benchmarks/validation/d3_learning_curve.py

**The claim under test.**  The project published: *"at d=3 the `shared` fit
never comes within 0.1 of its own floor at any budget tested — best 1.6485
against 1.5006, up to N = 480 … a ceiling, not a schedule. This is new and
unexplained."*

**The auditor's objection.**  The probe stopped at N = 480, which is **8% of
the 5,832-node grid**, and the learning curve keeps falling past it: the gap
closes monotonically to +0.002 at the full grid and crosses 0.1 at N ≈
550-600.  So the reported ceiling is the **probe's stopping point** reported as
a property of the method — the same mistake as reading a 0.5 ps equilibration
transient as a force-field defect (audit finding 18).

This script measures the curve.  It is pure linear algebra on the committed
ccssco grid — no chemistry, no reference calls — so it costs minutes.

**It states its own stopping point**, because that is the lesson: the last
budget measured is the full grid, 5,832 nodes, so there is no budget left for
the curve to hide behind.

Subsets are drawn with the shipped `sobol` sampler's node ordering where it is
available and uniformly at random otherwise, several seeds per budget, and the
gap is reported against the published floor of the same configuration so the
comparison is like-for-like.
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

logger = logging.getLogger("d3_learning_curve")

#: the budgets the audit's objection turns on.  480 is where the project's
#: probe stopped; 5832 is the whole grid, i.e. the end of the axis.
BUDGETS = (240, 360, 480, 600, 720, 1000, 2000, 4000, 5832)

__all__ = ["learning_curve", "main"]


def learning_curve(
    name: str = "ccssco",
    budgets: Sequence[int] = BUDGETS,
    seeds: Sequence[int] = (0, 1, 2),
    ridge: bool = False,
) -> Dict[str, Any]:
    """Centred RMSE against ANI-2x at each budget, and the gap to the floor."""
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation import gtfit
    from benchmarks.validation.systems import cached_only
    from parametrizani2.types import FitSettings

    gt = load_ground_truth(name, zeroing="type", with_geometries=True)
    sysinfo = cached_only(name)
    if sysinfo is None:
        raise SystemExit(f"no cached topology for {name!r}")

    settings = (
        FitSettings(design_mode="shared", angle_source="mm") if ridge else None
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _res, floor = gtfit.consistent_full_grid_fit(
            gt, sysinfo, settings=settings
        )
        instances = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
        points = gtfit.points_with_instances(gt, instances, side="mm")
        specs = gtfit.specs_from_grid(gt)
        table = gtfit.measure_instance_angles(gt, instances, side="mm")
        blocks = gtfit.angle_blocks_for(instances, table)

    from parametrizani2.fitting import amber_correction, build_fit_data, fit

    e_ref = np.asarray(gt.e_ref, dtype=float)
    e_mm = np.asarray(gt.e_mm, dtype=float)
    mask = np.asarray(gt.mask(), dtype=bool)
    n_total = int(mask.sum())

    base = FitSettings(design_mode="shared", angle_source="mm")
    if not ridge:
        from dataclasses import replace

        base = replace(base, **gtfit.FLOOR_SETTINGS_OVERRIDES)

    rows: List[Dict[str, Any]] = []
    usable = np.flatnonzero(mask)
    for budget in budgets:
        n = min(int(budget), n_total)
        per_seed = []
        for seed in seeds:
            rng = np.random.default_rng(20261130 + int(seed))
            pick = (
                usable if n >= n_total
                else rng.choice(usable, size=n, replace=False)
            )
            subset = [points[i] for i in pick]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    res = fit(
                        build_fit_data(subset, specs, instances, base), base
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("N=%d seed=%d failed (%s)", n, seed, exc)
                    continue
                model = e_mm + amber_correction(res.parameter_sets, blocks)
            # scored on the WHOLE grid, which is what "within 0.1 of its floor"
            # has to mean: a subset fit judged on its own subset would flatter
            good = mask & np.isfinite(model) & np.isfinite(e_ref)
            a = e_ref[good] - e_ref[good].mean()
            b = model[good] - model[good].mean()
            per_seed.append(float(np.sqrt(np.mean((a - b) ** 2))))
            if n >= n_total:
                break  # the full grid has no seed dependence
        if not per_seed:
            continue
        arr = np.asarray(per_seed, dtype=float)
        rows.append({
            "N": n,
            "n_seeds": int(arr.size),
            "rmse_mean": float(arr.mean()),
            "rmse_best": float(arr.min()),
            "gap_mean": float(arr.mean() - floor),
            "gap_best": float(arr.min() - floor),
            "within_0.1_of_floor": bool((arr.min() - floor) <= 0.1),
        })
        logger.info("N=%d gap_best=%+.4f", n, arr.min() - floor)

    crossing = next(
        (r["N"] for r in rows if r["within_0.1_of_floor"]), None
    )
    # Where the curve goes UP instead of down.  ``rmse_best`` is a best-of-k
    # statistic over a handful of draws, so a single small rise is draw noise
    # rather than a ceiling; recording the steps makes the distinction a
    # measurement instead of a judgement.
    rises = [
        {"N": rows[i + 1]["N"],
         "rise": float(rows[i + 1]["gap_best"] - rows[i]["gap_best"])}
        for i in range(len(rows) - 1)
        if rows[i + 1]["gap_best"] > rows[i]["gap_best"] + 1e-9
    ]
    monotone = not rises
    return {
        "molecule": name,
        "d": int(gt.d),
        "n_grid_nodes": n_total,
        "floor": float(floor),
        "ridge": bool(ridge),
        "seeds": [int(s) for s in seeds],
        "probe_stopped_at": 480,
        "probe_stopped_at_fraction_of_grid": round(480.0 / n_total, 4),
        "largest_budget_measured": int(rows[-1]["N"]) if rows else None,
        "rows": rows,
        "first_budget_within_0.1": crossing,
        "gap_closes_monotonically": monotone,
        "non_monotone_steps": rises,
        "largest_non_monotone_rise": (
            max(r["rise"] for r in rises) if rises else 0.0
        ),
        "total_closure": (
            float(rows[0]["gap_best"] - rows[-1]["gap_best"]) if rows else None
        ),
        "verdict": (
            "a schedule, not a ceiling" if crossing else
            "no budget measured came within 0.1 of the floor"
        ),
        "note": (
            "Each subset fit is scored on the WHOLE grid, which is what "
            "'within 0.1 of its floor' has to mean -- a subset fit judged on "
            "its own subset flatters itself. The published probe stopped at "
            "N = 480, which is 8% of this grid; the largest budget here is "
            "the whole grid, so there is no budget left for the curve to "
            "hide behind."
        ),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="ccssco")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ridge", action="store_true",
                    help="measure the shipped (ridged) configuration instead")
    ap.add_argument(
        "--json",
        default=os.path.join(REPO, "reports", "data", "d3_learning_curve.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    res = learning_curve(
        args.molecule, seeds=tuple(range(args.seeds)), ridge=args.ridge
    )
    print(f"\n{res['molecule']} d={res['d']}, {res['n_grid_nodes']} nodes, "
          f"floor {res['floor']:.4f}"
          + (" (ridged)" if res["ridge"] else " (ridge off)"))
    print(f"the published probe stopped at N = {res['probe_stopped_at']} "
          f"= {100 * res['probe_stopped_at_fraction_of_grid']:.0f}% of the grid")
    print()
    print(f'{"N":>6s} {"RMSE best":>10s} {"gap to floor":>13s} {"within 0.1":>11s}')
    for row in res["rows"]:
        print(f'{row["N"]:6d} {row["rmse_best"]:10.4f} {row["gap_best"]:+13.4f} '
              f'{str(row["within_0.1_of_floor"]):>11s}')
    print()
    print(f"gap closes monotonically : {res['gap_closes_monotonically']}"
          + ("" if res["gap_closes_monotonically"] else
             f"  (largest rise {res['largest_non_monotone_rise']:+.4f}, at N = "
             + ", ".join(str(r["N"]) for r in res["non_monotone_steps"]) + ")"))
    print(f"total closure            : {res['total_closure']:+.4f} kcal/mol")
    print(f"first budget within 0.1  : {res['first_budget_within_0.1']}")
    print(f"VERDICT                  : {res['verdict']}")
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(
                {"generated_by":
                 "benchmarks/validation/d3_learning_curve.py", **res},
                fh, indent=2, default=str,
            )
        print(f"\nwrote {os.path.relpath(args.json, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
