#!/usr/bin/env python
"""
Phase 3, task 5: the remaining audit items.

* ``angle_source="mm"`` vs ``"ref"`` (DESIGN 11.1).  The two sides relax
  independently from the same start, so their achieved angles differ.  DESIGN
  says Phase 3 must quantify the inconsistency the default introduces -- the
  angle spread between the two relaxed geometries and its energy consequence
  -- and report it rather than hide it.

* ``FitSettings.cv_tol`` at the **floor** (DESIGN 5.1).  The certification
  cost is measured in ``stopping.py``; what is measured here is the price in
  fitted-surface quality, on both ground truths and in both design modes,
  which is what decides whether the default should move.

* The silent-failure sweep: no NaN or garbage anywhere in a fit, failed
  points logged and excluded.

    python benchmarks/validation/audit.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.validation.gtfit import (  # noqa: E402
    angle_blocks,
    angle_blocks_for,
    fit_grid,
    full_grid_fit,
    instances_on_zeroed_type_bonds,
    measure_instance_angles,
    points_with_instances,
    specs_from_grid,
)
from parametrizani2.types import FitSettings, wrap_deg  # noqa: E402

CV_TOLS = (1e-4, 0.01, 0.05)


# --------------------------------------------------------------------------
# angle_source: mm vs ref
# --------------------------------------------------------------------------


def angle_source_audit(name: str) -> Dict[str, Any]:
    """How far apart are the two relaxed geometries, and does it matter?"""
    from parametrizani2 import fitting as F

    gt = load_ground_truth(name, with_geometries=True)
    m = gt.mask()
    a_ref = np.asarray(gt.arrays["angles_ref"], dtype=float)[m]
    a_mm = np.asarray(gt.arrays["angles_mm"], dtype=float)[m]
    tgt = np.asarray(gt.target, dtype=float)[m]
    d_between = np.abs(wrap_deg(a_ref - a_mm))
    d_ref_tgt = np.abs(wrap_deg(a_ref - tgt))
    d_mm_tgt = np.abs(wrap_deg(a_mm - tgt))

    out: Dict[str, Any] = {
        "molecule": name,
        "d": gt.d,
        "n_usable": int(np.sum(m)),
        "angle_spread_ref_vs_mm_deg": {
            "mean": float(np.mean(d_between)),
            "p95": float(np.percentile(d_between, 95)),
            "max": float(np.max(d_between)),
            "per_dihedral_mean": [float(x) for x in np.mean(d_between, axis=0)],
        },
        "angle_error_ref_vs_target_deg": {
            "mean": float(np.mean(d_ref_tgt)), "max": float(np.max(d_ref_tgt)),
        },
        "angle_error_mm_vs_target_deg": {
            "mean": float(np.mean(d_mm_tgt)), "max": float(np.max(d_mm_tgt)),
        },
    }

    # energy consequence: the same fit, scored on the same reference surface,
    # with the series evaluated on each side's own geometry
    sysinfo = None
    try:
        from benchmarks.validation.systems import cached_only

        sysinfo = cached_only(name)
    except Exception:  # noqa: BLE001
        sysinfo = None

    out["fits"] = {}
    for dm in ("nominal", "shared"):
        for src in ("mm", "ref"):
            try:
                if dm == "shared":
                    if sysinfo is None:
                        continue
                    inst = instances_on_zeroed_type_bonds(gt, sysinfo)
                    table = measure_instance_angles(gt, inst, src)
                    blocks = angle_blocks_for(inst, table)
                    pts = points_with_instances(gt, inst, src)
                    fs = FitSettings(design_mode=dm, angle_source=src)
                    res = F.fit(
                        F.build_fit_data(pts, specs_from_grid(gt), inst, fs), fs
                    )
                else:
                    blocks = angle_blocks(gt, dm, src)
                    res = fit_grid(gt, gt.as_points(), None, dm, src)
                model = np.asarray(gt.e_mm, dtype=float) + F.amber_correction(
                    res.parameter_sets, blocks
                )
                out["fits"][f"{dm}/{src}"] = {
                    "rmse_vs_ani2x": float(gt.rmse_against_reference(model)),
                    "rmse_train": float(res.rmse_train),
                    "n_terms": int(sum(
                        len(p.terms) for p in res.parameter_sets.values()
                    )),
                }
            except Exception as exc:  # noqa: BLE001
                out["fits"][f"{dm}/{src}"] = {"error": repr(exc)}
    return out


# --------------------------------------------------------------------------
# cv_tol at the floor
# --------------------------------------------------------------------------


def cv_tol_floors(name: str, tols=CV_TOLS) -> Dict[str, Any]:
    """What loosening ``cv_tol`` costs the full-grid **greedy** fit.

    ``term_search="greedy"`` is explicit here, and has to be.  ``cv_tol`` is
    the threshold the term search accepts a candidate by, so it can only move a
    number that *has* a term search in it.  Since 2026-12-06 the published
    floor is the basis minimum (``term_search="none"``,
    ``gtfit.FLOOR_SETTINGS_OVERRIDES``), which has no model selection and is
    therefore **identical at every ``cv_tol`` to six decimals** -- measured on
    butanol, ccssco, acetanilide and glycol at 1e-4, 0.01 and 0.05.

    So "what loosening ``cv_tol`` costs the best achievable surface", which is
    what this function used to say it measured, is **zero by construction**.
    What it measures, and what every published number from it describes, is how
    much further from that bound the shipped greedy fit lands: on the full grid
    +0.0543 (glycol) and +0.3560 (acetanilide) at ``0.01``, and +0.177
    (butanol) / +0.182 (ccssco) at ``0.05``.  Same evidence, correctly named --
    and now a gap to something achievable, which it was not before.  The
    ``floor`` key keeps its name because it is still the best this
    *configuration* reaches on the whole grid; ``term_search`` is recorded
    beside it so the configuration is never in doubt.
    """
    gt = load_ground_truth(name)
    out: Dict[str, Any] = {
        "molecule": name,
        "d": gt.d,
        "gaff2": float(gt.gaff2_baseline_rmse()),
        "term_search": "greedy",
        "note": (
            "floor = the full-grid fit of the GREEDY term search at this "
            "cv_tol, not the basis minimum. A model-selection tolerance "
            "cannot move the basis minimum, which is what the published floor "
            "now is (DESIGN 3.2a)."
        ),
        "by_tol": {},
    }
    for t in tols:
        rec: Dict[str, Any] = {}
        for dm in ("nominal", "shared"):
            res, rmse = full_grid_fit(
                gt, dm, "mm", cv_tol=t, term_search="greedy"
            )
            rec[dm] = {
                "floor": float(rmse),
                "n_terms": int(sum(
                    len(p.terms) for p in res.parameter_sets.values()
                )),
                "n_keys_with_terms": int(sum(
                    1 for p in res.parameter_sets.values() if p.terms
                )),
                "n_keys": len(res.parameter_sets),
            }
        rec["shared_collapsed_onto_nominal"] = bool(
            abs(rec["shared"]["floor"] - rec["nominal"]["floor"]) < 1e-9
        )
        out["by_tol"][str(t)] = rec
    base = out["by_tol"][str(tols[0])]
    for t in tols:
        r = out["by_tol"][str(t)]
        for dm in ("nominal", "shared"):
            r[dm]["cost_vs_tightest"] = (
                r[dm]["floor"] - base[dm]["floor"]
            )
    return out


# --------------------------------------------------------------------------
# silent-failure sweep
# --------------------------------------------------------------------------


def silent_failure_audit(name: str) -> Dict[str, Any]:
    """Failed points must be logged and excluded, never fitted."""
    from parametrizani2 import fitting as F

    gt = load_ground_truth(name)
    pts = gt.as_points()
    n_bad = sum(1 for p in pts if not p.ok)
    fs = FitSettings(design_mode="nominal", angle_source="mm")
    data = F.build_fit_data(pts, specs_from_grid(gt), None, fs)
    res = F.fit(data, fs)
    arrays_finite = all(
        np.all(np.isfinite(v)) for v in data.angles.values()
    ) and np.all(np.isfinite(data.e_ref)) and np.all(np.isfinite(data.e_mm))
    coeffs = np.asarray(res.coefficients, dtype=float)
    return {
        "molecule": name,
        "n_points_in_grid": len(pts),
        "n_not_ok": n_bad,
        "n_points_fitted": int(data.n_points),
        "n_dropped_reported": dict(data.n_dropped),
        "dropped_total": int(sum(data.n_dropped.values())),
        "dropped_equals_not_ok": int(sum(data.n_dropped.values())) == n_bad,
        "design_matrix_all_finite": bool(arrays_finite),
        "coefficients_all_finite": bool(np.all(np.isfinite(coeffs))),
        "rmse_train_finite": bool(np.isfinite(res.rmse_train)),
        "exported_pk_all_nonnegative": bool(all(
            t.pk >= 0 for p in res.parameter_sets.values() for t in p.terms
        )),
        "exported_phase_in_range": bool(all(
            0.0 <= t.phase < 360.0
            for p in res.parameter_sets.values() for t in p.terms
        )),
        "rank_deficient": bool(res.rank_deficient),
        "n_warnings": len(res.warnings),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecules", default="butanol,ccssco")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    out: Dict[str, Any] = {"angle_source": [], "cv_tol": [], "silent": []}
    for name in [m.strip() for m in args.molecules.split(",") if m.strip()]:
        print("=" * 76)
        a = angle_source_audit(name)
        out["angle_source"].append(a)
        sp = a["angle_spread_ref_vs_mm_deg"]
        print(f"{name}: angle_source mm vs ref (DESIGN 11.1)")
        print(f"  |angles_ref - angles_mm|  mean {sp['mean']:.3f}  "
              f"p95 {sp['p95']:.3f}  max {sp['max']:.3f} deg"
              f"   per dihedral mean "
              f"{[round(x,3) for x in sp['per_dihedral_mean']]}")
        print(f"  |ref - target| mean {a['angle_error_ref_vs_target_deg']['mean']:.3f}"
              f"  |mm - target| mean {a['angle_error_mm_vs_target_deg']['mean']:.3f}")
        for k, v in a["fits"].items():
            if "error" in v:
                print(f"  {k:16s} ERROR {v['error'][:70]}")
            else:
                print(f"  {k:16s} full-grid RMSE {v['rmse_vs_ani2x']:.4f}"
                      f"   train {v['rmse_train']:.4f}   {v['n_terms']} terms")

        c = cv_tol_floors(name)
        out["cv_tol"].append(c)
        print(f"\n{name}: cv_tol at the floor (DESIGN 5.1)")
        print(f"  {'cv_tol':<9s} {'nominal':>9s} {'cost':>8s} "
              f"{'shared':>9s} {'cost':>8s}  shared keys  collapsed?")
        for t, r in c["by_tol"].items():
            print(f"  {t:<9s} {r['nominal']['floor']:9.4f} "
                  f"{r['nominal']['cost_vs_tightest']:+8.4f} "
                  f"{r['shared']['floor']:9.4f} "
                  f"{r['shared']['cost_vs_tightest']:+8.4f}  "
                  f"{r['shared']['n_keys_with_terms']}/{r['shared']['n_keys']}"
                  f"          {r['shared_collapsed_onto_nominal']}")

        s = silent_failure_audit(name)
        out["silent"].append(s)
        print(f"\n{name}: silent-failure sweep")
        for k in ("n_not_ok", "dropped_total", "dropped_equals_not_ok",
                  "design_matrix_all_finite", "coefficients_all_finite",
                  "exported_pk_all_nonnegative", "exported_phase_in_range",
                  "rank_deficient"):
            print(f"  {k:32s} {s[k]}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
