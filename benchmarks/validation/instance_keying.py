#!/usr/bin/env python
"""
Phase 3, task 5: the ``SamplePoint.angles_instances`` positional-keying hazard.

DESIGN 5.2 flags it: ``angles_instances`` is a ``{position: angle}`` dict
keyed by index into a ``TorsionInstance`` list that **nothing carries
alongside the point**.  The ground-truth grids store 18 instances per butanol
point while ``topology.build_torsion_inventory`` yields 30 for the same
molecule -- both defensible, not interchangeable.

This script measures the three possible outcomes of handing a refit the
wrong list:

1. **wrong length, longer** -- the missing positions make every point
   unusable, ``build_fit_data`` raises, and the CLI falls back to
   ``nominal``.  Loud enough, though the fallback is only a warning.
2. **wrong length, shorter** -- the extra stored angles are ignored; the fit
   silently uses a *subset* of the instances.  No error at all.
3. **same length, different content** -- every position resolves, so the fit
   succeeds and assigns measured angles to the **wrong quartet keys**.
   Total, silent corruption of the exported parameters.

Case 3 is the dangerous one, and the CLI makes it reachable: ``_final_fit``
de-duplicates its candidate instance lists **by length**, i.e. it treats
"same length" as "same list".

    python benchmarks/validation/instance_keying.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.validation.gtfit import (  # noqa: E402
    angle_blocks,
    instances_from_grid,
    specs_from_grid,
)
from parametrizani2.types import FitSettings, TorsionInstance  # noqa: E402

__all__ = ["keying_audit"]


def _fit_with(gt, points, instances, settings):
    from parametrizani2 import fitting

    data = fitting.build_fit_data(points, specs_from_grid(gt), instances, settings)
    return fitting.fit(data, settings)


def _score(gt, result, blocks) -> float:
    from parametrizani2.fitting import amber_correction

    model = np.asarray(gt.e_mm, dtype=float) + amber_correction(
        result.parameter_sets, blocks
    )
    return float(gt.rmse_against_reference(model))


def keying_audit(name: str = "butanol", n_points: int = 120,
                 seed: int = 0) -> Dict[str, Any]:
    gt = load_ground_truth(name)
    # a *spread* subset, not the first N in lexicographic grid order (which
    # would cover only a handful of phi_1 values and give a misleadingly bad
    # reference RMSE)
    allpts = gt.as_points()
    usable = np.flatnonzero(gt.mask())
    pick = np.random.default_rng(seed).choice(
        usable, size=min(n_points, usable.size), replace=False
    )
    points = [allpts[i] for i in sorted(pick)]
    settings = FitSettings(design_mode="shared", angle_source="mm")
    correct = instances_from_grid(gt)
    blocks = angle_blocks(gt, "shared", "mm")

    out: Dict[str, Any] = {
        "molecule": name,
        "n_points_fitted": len(points),
        "n_instances_stored_with_the_grid": len(correct),
        "cases": {},
    }

    # --- the inventory the topology code would rebuild --------------------
    try:
        from benchmarks.validation.systems import cached_only

        sysinfo = cached_only(name)
        inv = None if sysinfo is None else list(sysinfo.inventory.instances)
    except Exception:  # noqa: BLE001
        inv = None
    out["n_instances_from_build_torsion_inventory"] = None if inv is None else len(inv)

    # --- reference: the correct list --------------------------------------
    ref = _fit_with(gt, points, correct, settings)
    rmse_ref = _score(gt, ref, blocks)
    out["reference"] = {
        "rmse_vs_full_grid": rmse_ref,
        "n_parameter_sets": len(ref.parameter_sets),
        "n_terms": int(sum(len(p.terms) for p in ref.parameter_sets.values())),
        "train_rmse": float(ref.rmse_train),
        "keys": sorted(ref.parameter_sets),
    }

    # --- case 1: a longer list (the real inventory) ------------------------
    if inv is not None and len(inv) != len(correct):
        rec: Dict[str, Any] = {"n_instances": len(inv)}
        try:
            res = _fit_with(gt, points, inv, settings)
            rec["raised"] = None
            rec["rmse_vs_full_grid"] = _score(gt, res, blocks)
            rec["train_rmse"] = float(res.rmse_train)
            rec["silent"] = True
        except Exception as exc:  # noqa: BLE001
            rec["raised"] = f"{type(exc).__name__}: {exc}"
            rec["silent"] = False
        out["cases"]["longer_list_from_build_torsion_inventory"] = rec

    # --- case 2: a shorter list (drop the last instance) -------------------
    short = correct[:-1]
    rec = {"n_instances": len(short)}
    try:
        res = _fit_with(gt, points, short, settings)
        rec["raised"] = None
        rec["rmse_vs_full_grid"] = _score(gt, res, blocks)
        rec["train_rmse"] = float(res.rmse_train)
        rec["silent"] = True
        rec["n_warnings"] = len(res.warnings)
    except Exception as exc:  # noqa: BLE001
        rec["raised"] = f"{type(exc).__name__}: {exc}"
        rec["silent"] = False
    out["cases"]["shorter_list_one_instance_dropped"] = rec

    # --- case 3: SAME length, permuted content (the dangerous one) --------
    rng = np.random.default_rng(0)
    perm = list(rng.permutation(len(correct)))
    permuted: List[TorsionInstance] = [correct[i] for i in perm]
    rec = {"n_instances": len(permuted), "permutation": [int(i) for i in perm]}
    try:
        res = _fit_with(gt, points, permuted, settings)
        rec["raised"] = None
        rec["rmse_vs_full_grid"] = _score(gt, res, blocks)
        rec["train_rmse"] = float(res.rmse_train)
        rec["silent"] = True
        rec["n_warnings"] = len(res.warnings)
        rec["warnings"] = list(res.warnings)
        rec["rmse_penalty_vs_reference"] = (
            rec["rmse_vs_full_grid"] - rmse_ref
        )
        # did the parameters actually change?
        rec["max_abs_pk_change"] = float(
            max(
                abs(
                    sum(t.pk for t in res.parameter_sets[k].terms)
                    - sum(t.pk for t in ref.parameter_sets.get(k, ref.parameter_sets[k]).terms)
                )
                for k in res.parameter_sets
                if k in ref.parameter_sets
            )
        )
    except Exception as exc:  # noqa: BLE001
        rec["raised"] = f"{type(exc).__name__}: {exc}"
        rec["silent"] = False
    out["cases"]["same_length_permuted"] = rec

    # --- how the CLI chooses between candidate lists ----------------------
    out["cli_dedups_candidates_by_length"] = True
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecules", default="butanol,ccssco")
    ap.add_argument("--n-points", type=int, default=120)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    out = {"audits": []}
    for name in [m.strip() for m in args.molecules.split(",") if m.strip()]:
        rec = keying_audit(name, args.n_points)
        out["audits"].append(rec)
        print("=" * 74)
        print(f"{name}: {rec['n_points_fitted']} points, "
              f"{rec['n_instances_stored_with_the_grid']} instances stored with "
              f"the grid, {rec['n_instances_from_build_torsion_inventory']} from "
              f"build_torsion_inventory")
        r = rec["reference"]
        print(f"  correct list : full-grid RMSE {r['rmse_vs_full_grid']:.4f}, "
              f"train {r['train_rmse']:.4f}  "
              f"({r['n_parameter_sets']} sets, {r['n_terms']} terms)")
        for label, c in rec["cases"].items():
            if c.get("raised"):
                print(f"  {label}:\n      RAISED -> {c['raised'][:100]}")
            else:
                worse = c["rmse_vs_full_grid"] - r["rmse_vs_full_grid"]
                print(f"  {label}:\n      *** SILENT *** full-grid RMSE "
                      f"{c['rmse_vs_full_grid']:.4f} ({worse:+.4f}), "
                      f"train {c['train_rmse']:.4f} "
                      f"({'LOWER' if c['train_rmse'] < r['train_rmse'] else 'higher'}"
                      f" than the correct fit), "
                      f"{c.get('n_warnings', 0)} warning(s)")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
