#!/usr/bin/env python
"""
Pre-audit item 2: is DESIGN 5.2's obstruction real, or merely inconvenient?

DESIGN 5.2 argues that the in-loop convergence metric cannot be evaluated in
``shared`` design mode at all:

    ``shared`` columns are sums over *every* torsion instance, using angles
    measured on the relaxed geometry.  At a hypothetical grid node that has
    never been computed, the angles of the non-driven instances are unknown
    and unknowable without doing the chemistry.

"Unknowable" is a strong word, and it is testable.  The metric does not need
the individual instance angles -- it needs the **column values**

    C_{q,n}(node) = sum_{i in q} cos(n * phi_i(node))
    S_{q,n}(node) = sum_{i in q} sin(n * phi_i(node))

If those were a smooth function of the ``d`` *driven* angles, one could
learn the map once from the computed points and then evaluate the shared
correction analytically on any grid, and DESIGN 5.2's conclusion would be
wrong even though its premise is right.

So this script regresses every shared column on the **nominal** design
matrix at the same node -- the same Fourier basis the fit uses, in the driven
angles only -- over the whole ground-truth grid, and reports the fraction of
each column's variance that the driven angles explain.  An ``R^2`` near 1
means the column is a function of the driven angles and the obstruction is
removable; an ``R^2`` well below 1 means it is not, and the honest route is
to evaluate the metric on computed points, which is what the held-out stop
does.

This is a **best case** for the optimistic answer, in two ways that both
favour it: the regression is fitted on *all* 5,832 nodes (a loop would have
a few hundred), and it is scored in-sample.  Whatever R^2 comes out is an
upper bound on what any in-loop analytic surrogate could achieve.

    python benchmarks/validation/shared_metric.py --molecule ccssco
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
from benchmarks.validation import gtfit  # noqa: E402
from benchmarks.validation.systems import cached_only  # noqa: E402

PERIODICITIES = (1, 2, 3, 4, 6)


def driven_basis(angles: np.ndarray, periodicities=PERIODICITIES) -> np.ndarray:
    """The ``nominal`` design matrix: ``[1, cos/sin(n phi_j)]``, no cross terms.

    This is exactly what an analytic in-loop metric has available at an
    uncomputed node: the node's own ``d`` driven angles, and nothing else.
    """
    angles = np.atleast_2d(np.asarray(angles, dtype=float))
    cols = [np.ones(angles.shape[0])]
    for j in range(angles.shape[1]):
        rad = np.radians(angles[:, j])
        for n in periodicities:
            cols.append(np.cos(n * rad))
            cols.append(np.sin(n * rad))
    return np.column_stack(cols)


def driven_basis_with_cross(
    angles: np.ndarray, periodicities=PERIODICITIES
) -> np.ndarray:
    """The additive basis **plus** every pairwise product of its columns.

    A deliberately over-generous surrogate: the fitted model has no cross
    terms, so if even this cannot predict the shared columns, nothing an
    analytic metric could reasonably build will.
    """
    base = driven_basis(angles, periodicities)
    extra = []
    k = base.shape[1]
    for i in range(1, k):
        for j in range(i + 1, k):
            extra.append(base[:, i] * base[:, j])
    if not extra:
        return base
    return np.column_stack([base] + extra)


def _r2(y: np.ndarray, X: np.ndarray) -> float:
    """In-sample ``R^2`` of the least-squares fit of ``y`` on ``X``."""
    y = np.asarray(y, dtype=float)
    var = float(np.var(y))
    if var <= 1e-24:
        # a constant column is trivially "predictable" and carries no
        # information either way; reported as such rather than as R^2 = 1
        return float("nan")
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    return float(1.0 - np.var(resid) / var)


def analyse(name: str, with_cross: bool = True) -> Dict[str, Any]:
    gt = load_ground_truth(name, zeroing="type", with_geometries=True)
    sysinfo = cached_only(name)
    if sysinfo is None:
        raise RuntimeError(f"no cached GAFF2 topology for {name!r}")
    instances = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
    table = gtfit.measure_instance_angles(gt, instances, "mm")
    mask = gt.mask()
    driven = gt.angles_for_fit("mm")[mask]
    X = driven_basis(driven)
    Xc = driven_basis_with_cross(driven) if with_cross else None

    by_key: Dict[str, List[int]] = {}
    for j, ins in enumerate(instances):
        by_key.setdefault(str(ins.quartet_key), []).append(j)
    driven_keys = {str(s.quartet_key) for s in gtfit.specs_from_grid(gt)}

    out: Dict[str, Any] = {
        "molecule": name,
        "d": gt.d,
        "n_nodes_used": int(mask.sum()),
        "n_instances": len(instances),
        "n_parameter_sets": len(by_key),
        "basis_columns_additive": int(X.shape[1]),
        "basis_columns_with_cross": None if Xc is None else int(Xc.shape[1]),
        "periodicities": list(PERIODICITIES),
        "columns": [],
    }
    for key, cols in sorted(by_key.items()):
        block = table[mask][:, cols]
        n_driven_here = sum(
            1 for j in cols if instances[j].is_driven
        )
        for n in PERIODICITIES:
            rad = np.radians(n * block)
            for label, series in (
                ("cos", np.sum(np.cos(rad), axis=1)),
                ("sin", np.sum(np.sin(rad), axis=1)),
            ):
                rec = {
                    "key": key,
                    "periodicity": n,
                    "part": label,
                    "n_instances": len(cols),
                    "n_driven_instances": n_driven_here,
                    "is_driven_key": key in driven_keys,
                    "sd": float(np.std(series)),
                    "r2_additive": _r2(series, X),
                }
                if Xc is not None:
                    rec["r2_with_cross"] = _r2(series, Xc)
                rec["residual_rms_additive"] = float(
                    rec["sd"] * np.sqrt(max(0.0, 1.0 - rec["r2_additive"]))
                    if np.isfinite(rec["r2_additive"])
                    else 0.0
                )
                out["columns"].append(rec)

    # the headline: the worst column, and the split by whether the parameter
    # set contains any driven torsion at all
    live = [c for c in out["columns"] if np.isfinite(c["r2_additive"])
            and c["sd"] > 1e-8]
    out["n_live_columns"] = len(live)
    out["n_constant_columns"] = len(out["columns"]) - len(live)
    for tag, sel in (
        ("all", live),
        ("driven_keys", [c for c in live if c["is_driven_key"]]),
        ("nondriven_keys", [c for c in live if not c["is_driven_key"]]),
    ):
        if not sel:
            out[f"r2_{tag}"] = None
            continue
        r = np.array([c["r2_additive"] for c in sel])
        rc = np.array(
            [c.get("r2_with_cross", np.nan) for c in sel], dtype=float
        )
        out[f"r2_{tag}"] = {
            "n": int(r.size),
            "median": float(np.median(r)),
            "min": float(np.min(r)),
            "max": float(np.max(r)),
            "n_above_0.99": int(np.sum(r > 0.99)),
            "n_below_0.9": int(np.sum(r < 0.9)),
            "median_with_cross": (
                None if not np.any(np.isfinite(rc))
                else float(np.nanmedian(rc))
            ),
            "min_with_cross": (
                None if not np.any(np.isfinite(rc))
                else float(np.nanmin(rc))
            ),
        }
    return out


def surrogate_correction_error(
    name: str,
    n_train: int = 200,
    seed: int = 0,
    with_cross: bool = False,
) -> Dict[str, Any]:
    """What a learned analytic surrogate would cost the convergence metric.

    The column-by-column ``R^2`` of :func:`analyse` is not the quantity that
    matters.  The metric compares **corrections**, in kcal/mol, against a
    0.05 kcal/mol tolerance, and the correction is those columns weighted by
    the fitted ``PK/IDIVF``.  A column predicted to ``R^2 = 0.83`` with a
    standard deviation of 3.1 still carries a residual of 1.3 in column
    units, which the fitted amplitude then converts into kcal/mol.

    So: fit the shared model on the full grid, learn the column map from
    ``n_train`` randomly chosen nodes, predict the correction on **the nodes
    the map never saw**, and report the error against the true correction --
    mean-centred, because the metric is.  That error is what an analytic
    shared-mode metric would be reading instead of the truth, and 2x it is
    what it could report as a spurious "change" between two refits.
    """
    from parametrizani2.fitting import amber_correction

    gt = load_ground_truth(name, zeroing="type", with_geometries=True)
    sysinfo = cached_only(name)
    if sysinfo is None:
        raise RuntimeError(f"no cached GAFF2 topology for {name!r}")
    instances = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
    res, floor = gtfit.consistent_full_grid_fit(gt, sysinfo)
    table = gtfit.measure_instance_angles(gt, instances, "mm")
    mask = gt.mask()
    idx = np.flatnonzero(mask)
    driven = gt.angles_for_fit("mm")[mask]
    build = driven_basis_with_cross if with_cross else driven_basis
    X = build(driven)

    rng = np.random.default_rng(int(seed))
    n_train = int(min(n_train, idx.size - 10))
    train = rng.choice(idx.size, size=n_train, replace=False)
    test = np.setdiff1d(np.arange(idx.size), train)

    by_key: Dict[str, List[int]] = {}
    for j, ins in enumerate(instances):
        by_key.setdefault(str(ins.quartet_key), []).append(j)

    true_blocks = {
        k: table[mask][:, cols] for k, cols in by_key.items()
        if k in res.parameter_sets
    }
    true_corr = amber_correction(res.parameter_sets, true_blocks)

    # the surrogate: predict each (key, n, cos/sin) column from the driven
    # basis, learned on `train` only
    surrogate = np.zeros(idx.size, dtype=float)
    per_column = []
    for key, ps in res.parameter_sets.items():
        cols = by_key.get(key)
        if cols is None:
            continue
        block = table[mask][:, cols]
        for t in ps.terms:
            n = int(t.periodicity)
            rad = np.radians(n * block)
            c_true = np.sum(np.cos(rad), axis=1)
            s_true = np.sum(np.sin(rad), axis=1)
            preds = {}
            for label, y in (("cos", c_true), ("sin", s_true)):
                coef, *_ = np.linalg.lstsq(X[train], y[train], rcond=None)
                yhat = X @ coef
                preds[label] = yhat
                per_column.append(
                    {
                        "key": key, "periodicity": n, "part": label,
                        "sd": float(np.std(y)),
                        "residual_rms_out_of_sample": float(
                            np.sqrt(np.mean((y[test] - yhat[test]) ** 2))
                        ),
                    }
                )
            # (PK/IDIVF) * sum_i (1 + cos(n phi_i - PHASE))
            #   = (PK/IDIVF) * (n_inst + cos(PHASE)*C + sin(PHASE)*S)
            ph = np.radians(float(t.phase))
            amp = float(t.pk) / float(t.idivf)
            surrogate += amp * (
                len(cols)
                + np.cos(ph) * preds["cos"]
                + np.sin(ph) * preds["sin"]
            )

    def centred(a, sel):
        v = np.asarray(a, dtype=float)[sel]
        return v - np.mean(v)

    err_test = centred(surrogate, test) - centred(true_corr, test)
    err_all = centred(surrogate, slice(None)) - centred(true_corr, slice(None))
    return {
        "molecule": name,
        "d": gt.d,
        "floor_shared": float(floor),
        "n_nodes": int(idx.size),
        "n_train_nodes": n_train,
        "n_test_nodes": int(test.size),
        "with_cross": bool(with_cross),
        "basis_columns": int(X.shape[1]),
        "seed": int(seed),
        "n_terms_in_fit": int(
            sum(len(p.terms) for p in res.parameter_sets.values())
        ),
        "correction_sd": float(np.std(centred(true_corr, slice(None)))),
        "surrogate_error_rms_out_of_sample": float(np.sqrt(np.mean(err_test ** 2))),
        "surrogate_error_max_out_of_sample": float(np.max(np.abs(err_test))),
        "surrogate_error_rms_all_nodes": float(np.sqrt(np.mean(err_all ** 2))),
        "surrogate_error_max_all_nodes": float(np.max(np.abs(err_all))),
        "metric_tolerance_kcal": 0.05,
        "worst_columns": sorted(
            per_column, key=lambda c: -c["residual_rms_out_of_sample"]
        )[:6],
    }


def surrogate_report(res: Dict[str, Any]) -> str:
    tol = res["metric_tolerance_kcal"]
    rms = res["surrogate_error_rms_out_of_sample"]
    mx = res["surrogate_error_max_out_of_sample"]
    lines = [
        f"What an analytic shared-mode metric would cost: {res['molecule']} "
        f"(d={res['d']})",
        f"  surrogate learned on {res['n_train_nodes']} of {res['n_nodes']} "
        f"nodes ({res['basis_columns']} driven-basis columns"
        + (", with cross terms" if res["with_cross"] else "")
        + f"), scored on the {res['n_test_nodes']} it never saw",
        f"  the true shared correction has sd "
        f"{res['correction_sd']:.4f} kcal/mol "
        f"({res['n_terms_in_fit']} exported terms)",
        f"  surrogate minus truth, mean-centred, OUT OF SAMPLE: "
        f"RMS {rms:.4f}, max {mx:.4f} kcal/mol",
        f"  the convergence metric's tolerance is {tol} kcal/mol, and it is a "
        f"MAX over nodes of the change between two refits, so this surrogate "
        f"can inject up to {2 * mx:.3f} kcal/mol of spurious change "
        f"({2 * mx / tol:.0f}x the tolerance)",
        "",
        "  the columns it predicts worst (out of sample, column units):",
    ]
    for c in res["worst_columns"]:
        lines.append(
            f"    {c['key']:<24s} {c['periodicity']} {c['part']:<4s} "
            f"sd {c['sd']:6.3f}  residual RMS "
            f"{c['residual_rms_out_of_sample']:6.3f}"
        )
    return "\n".join(lines)


def report(res: Dict[str, Any]) -> str:
    lines = [
        f"Can the shared columns be predicted from the driven angles? "
        f"{res['molecule']} (d={res['d']})",
        f"  {res['n_nodes_used']} nodes, {res['n_instances']} torsion "
        f"instances in {res['n_parameter_sets']} parameter set(s); surrogate "
        f"basis {res['basis_columns_additive']} additive columns"
        + (
            ""
            if res["basis_columns_with_cross"] is None
            else f" / {res['basis_columns_with_cross']} with cross terms"
        ),
        f"  {res['n_live_columns']} varying column(s), "
        f"{res['n_constant_columns']} identically constant "
        "(those carry no information either way)",
        "",
        "  group             n   R^2 median    min     >0.99  <0.90   "
        "R^2 median (cross)   min",
    ]
    for tag in ("all", "driven_keys", "nondriven_keys"):
        m = res.get(f"r2_{tag}")
        if m is None:
            lines.append(f"  {tag:<16s} -")
            continue
        mc = m["median_with_cross"]
        mnc = m["min_with_cross"]
        lines.append(
            f"  {tag:<16s} {m['n']:>3d}   {m['median']:+.4f}  "
            f"{m['min']:+.4f}   {m['n_above_0.99']:>3d}   "
            f"{m['n_below_0.9']:>3d}      "
            + ("   -   " if mc is None else f"{mc:+.4f}")
            + "            "
            + ("   -   " if mnc is None else f"{mnc:+.4f}")
        )
    worst = sorted(
        (c for c in res["columns"] if np.isfinite(c["r2_additive"])
         and c["sd"] > 1e-8),
        key=lambda c: c["r2_additive"],
    )[:8]
    lines.append("")
    lines.append("  the eight least predictable columns:")
    lines.append(
        "    key                       n  part  inst  driven   sd      R^2"
    )
    for c in worst:
        lines.append(
            f"    {c['key']:<24s} {c['periodicity']}  {c['part']:<4s}  "
            f"{c['n_instances']:>3d}  {c['n_driven_instances']:>5d}   "
            f"{c['sd']:6.3f}  {c['r2_additive']:+.4f}"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--no-cross", action="store_true")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    res = analyse(args.molecule, with_cross=not args.no_cross)
    print(report(res))
    print()
    surr = [
        surrogate_correction_error(
            args.molecule, n_train=args.n_train, seed=s,
            with_cross=not args.no_cross,
        )
        for s in range(args.seeds)
    ]
    print(surrogate_report(surr[0]))
    if len(surr) > 1:
        rms = [s["surrogate_error_rms_out_of_sample"] for s in surr]
        mx = [s["surrogate_error_max_out_of_sample"] for s in surr]
        print(
            f"  across {len(surr)} seeds: RMS "
            f"{np.median(rms):.4f} [{min(rms):.4f},{max(rms):.4f}], max "
            f"{np.median(mx):.4f} [{min(mx):.4f},{max(mx):.4f}] kcal/mol"
        )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(
                {"predictability": res, "surrogate": surr}, fh, indent=2,
                sort_keys=True,
            )
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
