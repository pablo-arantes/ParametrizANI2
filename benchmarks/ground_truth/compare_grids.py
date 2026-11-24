#!/usr/bin/env python
"""
Old (single-start) versus new (multi-start) ground-truth grids: every headline
number that depends on them, and the node-by-node difference map.

The two grids have the same molecules, the same driven torsions, the same grid
steps, the same node order and the same export schema, so node ``i`` means the
same target on both and every comparison here is paired.

What is reported per grid
-------------------------
**headline numbers** -- the GAFF2 baseline RMSE and the full-grid-fit floor in
both design modes, through ``benchmarks.validation.gtfit.full_grid_fit``, i.e.
the same code that produced ``reports/validation.md``; plus the fitted
parameter sets so that a parameter-level delta can be quoted.

**difference map** -- ``old - new`` on every node, for ``e_ref``, ``e_mm``,
``e_gaff2`` and ``delta``.  Its *mean* is the part a global constant absorbs
(DESIGN.md 3.3) and is therefore harmless; its **mean-centred RMS** is the
part that is not absorbed and that inflated every RMSE measured against the
old grid.

The difference map is then decomposed once more, because "target-dependent"
is not the end of the story: the part of it that the **fit basis itself** can
represent would have been partly soaked up by the fitted parameters (making
the *parameters* wrong rather than the RMSE large), while the part orthogonal
to the basis could only ever show up as RMSE.  Both fractions are reported.

Usage
-----
    python benchmarks/ground_truth/compare_grids.py --figures
    python benchmarks/ground_truth/compare_grids.py --molecule butanol
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.ground_truth.surface_checks import (  # noqa: E402
    as_cube,
    grid_index,
    neighbour_differences,
)
from benchmarks.validation import gtfit  # noqa: E402

logger = logging.getLogger("compare_grids")

SURFACES = ("e_ref", "e_mm", "e_gaff2", "delta")
DESIGN_MODES = ("nominal", "shared")


def _stats(v: np.ndarray) -> Dict[str, Any]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "sd": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "p95_abs": float(np.percentile(np.abs(v), 95)),
        "max_abs": float(np.max(np.abs(v))),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "centred_rms": float(np.sqrt(np.mean((v - np.mean(v)) ** 2))),
        "frac_above_0.05": float(np.mean(np.abs(v - np.mean(v)) > 0.05)),
    }


def _basis_decomposition(gt, diff: np.ndarray, mask: np.ndarray) -> Dict[str, Any]:
    """How much of ``diff`` the fit's own Fourier basis can represent.

    Least-squares projection of the mean-centred difference onto the
    ``nominal``-mode design columns (``cos(n phi)``/``sin(n phi)`` for every
    driven torsion and every default periodicity, plus a constant).  The
    explained fraction is of the *centred* variance, so a pure offset does not
    count as explained structure.
    """
    from parametrizani2.basis import GAFF_PERIODICITIES as DEFAULT_PERIODICITIES

    angles = np.asarray(gt.angles_for_fit("mm"), dtype=float)[mask]
    y = np.asarray(diff, dtype=float)[mask]
    good = np.isfinite(y) & np.all(np.isfinite(angles), axis=1)
    y = y[good] - np.mean(y[good])
    angles = angles[good]
    cols: List[np.ndarray] = [np.ones(y.size)]
    for j in range(angles.shape[1]):
        phi = np.radians(angles[:, j])
        for n in DEFAULT_PERIODICITIES:
            cols.append(np.cos(n * phi))
            cols.append(np.sin(n * phi))
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, y, rcond=1e-10)
    resid = y - A @ coef
    tot = float(np.sum(y**2))
    return {
        "n_columns": int(A.shape[1]),
        "periodicities": [int(n) for n in DEFAULT_PERIODICITIES],
        "centred_rms": float(np.sqrt(np.mean(y**2))),
        "explained_fraction_of_variance": (
            float(1.0 - np.sum(resid**2) / tot) if tot > 0 else None
        ),
        "residual_rms": float(np.sqrt(np.mean(resid**2))),
    }


def _fits(gt, name: str) -> Dict[str, Any]:
    """GAFF2 baseline and the full-grid-fit floor in both design modes."""
    out: Dict[str, Any] = {"gaff2_baseline_rmse": gt.gaff2_baseline_rmse()}
    for mode in DESIGN_MODES:
        try:
            res, rmse = gtfit.full_grid_fit(gt, design_mode=mode)
        except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
            out[mode] = {"error": f"{type(exc).__name__}: {exc}"}
            logger.error("%s %s fit failed: %s", name, mode, exc)
            continue
        out[mode] = {
            "rmse_full_grid_fit": float(rmse),
            "rmse_train": float(res.rmse_train),
            "rmse_cv": None if res.rmse_cv is None else float(res.rmse_cv),
            "n_points": int(res.n_points),
            "n_params": int(res.n_params),
            "rank": int(res.rank),
            "condition_number": float(res.condition_number),
            "constant": float(res.constant),
            "parameter_sets": {
                key: [
                    {
                        "periodicity": int(t.periodicity),
                        "pk": float(t.pk),
                        "phase": float(t.phase),
                        "idivf": int(t.idivf),
                    }
                    for t in sorted(ps.terms, key=lambda t: t.periodicity)
                ]
                for key, ps in sorted(res.parameter_sets.items())
            },
        }
    return out


def _fits_type_consistent(gt, name: str, label: str) -> Dict[str, Any]:
    """The ``shared`` floor with type-level zeroing **and** the matching list.

    Substituting the type-level ``E_MM`` alone is not the consistent fit: the
    grid's stored instance list is the *index*-level one, so with type-level
    zeroing nine butanol torsions have their GAFF energy removed from ``E_MM``
    and receive exported fitted terms while contributing **no column** to the
    ``shared`` design matrix -- the inconsistency ``gtfit``'s own comment
    describes.  Here the instance list is rebuilt from the torsions whose
    energy ``E_MM`` actually removed
    (``gtfit.instances_on_zeroed_type_bonds``) and their angles are measured
    on the stored ``geom_mm``, so the design matrix and the zeroing finally
    describe the same set.

    ``nominal`` mode does not use an instance list at all, so only ``shared``
    can differ; it is reported for both so the two tables line up.
    """
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only(name)
    if sysinfo is None:
        return {"unavailable": f"no cached topology for {name}"}
    try:
        inst = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
        pts = gtfit.points_with_instances(gt, inst, side="mm")
        table = gtfit.measure_instance_angles(gt, inst, side="mm")
        blocks = gtfit.angle_blocks_for(inst, table)
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
        return {"error": f"{type(exc).__name__}: {exc}"}

    out: Dict[str, Any] = {
        "n_instances_index_level": len(gt.meta["instances"]),
        "n_instances_type_level": len(inst),
        "gaff2_baseline_rmse": gt.gaff2_baseline_rmse(),
        # the instance list only enters ``shared`` mode, so the ``nominal``
        # floor is identical to the plain type-level one by construction
        "nominal": {"same_as": "typelevel_zeroing"},
    }
    try:
        from parametrizani2 import fitting
        from parametrizani2.types import FitSettings

        base = FitSettings(design_mode="shared", angle_source="mm")
        data = fitting.build_fit_data(pts, gtfit.specs_from_grid(gt), inst, base)
        res = fitting.fit(data, base)
        model = np.asarray(gt.e_mm, dtype=float) + fitting.amber_correction(
            res.parameter_sets, blocks
        )
        rmse = gt.rmse_against_reference(model)
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
        out["shared"] = {"error": f"{type(exc).__name__}: {exc}"}
        logger.error("%s shared type-consistent fit failed: %s", label, exc)
        return out
    out["shared"] = {
        "rmse_full_grid_fit": float(rmse),
        "rmse_train": float(res.rmse_train),
        "n_params": int(res.n_params),
        "rank": int(res.rank),
        "condition_number": float(res.condition_number),
    }
    logger.info(
        "%s: type-consistent shared floor %.4f (%d type-level instances vs the "
        "grid's %d index-level)",
        label,
        rmse,
        out["n_instances_type_level"],
        out["n_instances_index_level"],
    )
    return out


def _parameter_delta(old: Dict[str, Any], new: Dict[str, Any]) -> Dict[str, Any]:
    """Per (quartet, periodicity): old and new ``pk``/``phase``, and the shift."""
    rows: List[Dict[str, Any]] = []
    keys = sorted(set(old) | set(new))
    for key in keys:
        o = {t["periodicity"]: t for t in old.get(key, [])}
        n = {t["periodicity"]: t for t in new.get(key, [])}
        for per in sorted(set(o) | set(n)):
            ot, nt = o.get(per), n.get(per)
            rows.append(
                {
                    "quartet_key": key,
                    "periodicity": int(per),
                    "pk_old": None if ot is None else ot["pk"],
                    "pk_new": None if nt is None else nt["pk"],
                    "d_pk": (
                        None if (ot is None or nt is None) else nt["pk"] - ot["pk"]
                    ),
                    "phase_old": None if ot is None else ot["phase"],
                    "phase_new": None if nt is None else nt["phase"],
                    "d_phase": (
                        None
                        if (ot is None or nt is None)
                        else float(
                            (nt["phase"] - ot["phase"] + 180.0) % 360.0 - 180.0
                        )
                    ),
                }
            )
    dpk = [abs(r["d_pk"]) for r in rows if r["d_pk"] is not None]
    return {
        "n_terms_old": sum(len(v) for v in old.values()),
        "n_terms_new": sum(len(v) for v in new.values()),
        "n_terms_only_old": sum(
            1 for r in rows if r["pk_old"] is not None and r["pk_new"] is None
        ),
        "n_terms_only_new": sum(
            1 for r in rows if r["pk_new"] is not None and r["pk_old"] is None
        ),
        "max_abs_d_pk": float(max(dpk)) if dpk else None,
        "mean_abs_d_pk": float(np.mean(dpk)) if dpk else None,
        "terms": rows,
    }


def compare(name: str) -> Dict[str, Any]:
    """Everything, for one grid."""
    new = load_ground_truth(name, variant="default")
    old = load_ground_truth(name, variant="singlestart")

    t_new = np.asarray(new.arrays["target"], dtype=float)
    t_old = np.asarray(old.arrays["target"], dtype=float)
    if t_new.shape != t_old.shape or not np.allclose(t_new, t_old):
        raise RuntimeError(
            f"{name}: the two grids do not share a node order; a paired "
            "comparison would be meaningless"
        )
    mask = new.mask() & old.mask()

    out: Dict[str, Any] = {
        "molecule": name,
        "d": new.d,
        "step_deg": new.step_deg,
        "n_points": new.n_points,
        "n_usable_old": int(np.sum(old.mask())),
        "n_usable_new": int(np.sum(new.mask())),
        "n_usable_both": int(np.sum(mask)),
        "strategy_old": old.meta.get("geometry", {}).get("strategy"),
        "strategy_new": new.meta.get("geometry", {}).get("strategy"),
        "n_starts_new": new.meta.get("geometry", {}).get("n_starts"),
        "failures_old": old.meta.get("generation_stats", {}).get("failure_summary"),
        "failures_new": new.meta.get("generation_stats", {}).get("failure_summary"),
        "branch_gap_new": new.meta.get("generation_stats", {}).get("branch_gap"),
        "difference_map": {},
        "fits": {},
    }

    idx = grid_index(new)
    for key in SURFACES:
        if key == "delta":
            vo, vn = old.delta(), new.delta()
        else:
            vo = np.asarray(old.arrays[key], dtype=float)
            vn = np.asarray(new.arrays[key], dtype=float)
        diff = np.where(mask, vo - vn, np.nan)
        entry = {
            "old_minus_new": _stats(diff),
            "basis_decomposition": _basis_decomposition(new, diff, mask),
            "range_old": float(
                np.nanmax(vo[old.mask()]) - np.nanmin(vo[old.mask()])
            ),
            "range_new": float(
                np.nanmax(vn[new.mask()]) - np.nanmin(vn[new.mask()])
            ),
        }
        # how structured is the difference map itself?
        cube = np.full(idx["n_per_axis"] ** idx["d"], np.nan)
        cube[idx["_flat"]] = diff
        cube = cube.reshape((idx["n_per_axis"],) * idx["d"])
        nd = neighbour_differences(cube)
        entry["difference_map_smoothness"] = {
            "nn_bulk_median": nd["bulk"].get("median"),
            "nn_bulk_p95": nd["bulk"].get("p95"),
            "nn_bulk_max": nd["bulk"].get("max"),
            "range": nd["energy_range"],
        }
        out["difference_map"][key] = entry

    out["fits"]["old"] = _fits(old, f"{name}/old")
    out["fits"]["new"] = _fits(new, f"{name}/new")

    # the same floors with the force field's own (atom-TYPE) zeroing, which is
    # what mm.py and update_frcmod use: DESIGN.md 6.1 from the other direction.
    # Reported as an extra so the multi-start delta above stays a
    # one-variable comparison.
    for which, grid_variant in (("old", "singlestart"), ("new", "default")):
        try:
            gt_type = load_ground_truth(
                name, variant=grid_variant, zeroing="type", with_geometries=True
            )
        except FileNotFoundError as exc:
            out["fits"][f"{which}_typelevel_zeroing"] = {"unavailable": str(exc)}
            continue
        out["fits"][f"{which}_typelevel_zeroing"] = _fits(
            gt_type, f"{name}/{which}/type-level"
        )
        out["fits"][f"{which}_typelevel_consistent"] = _fits_type_consistent(
            gt_type, name, f"{name}/{which}/type-level-consistent"
        )
    out["parameter_delta"] = {}
    for mode in DESIGN_MODES:
        o = out["fits"]["old"].get(mode, {})
        n = out["fits"]["new"].get(mode, {})
        if "parameter_sets" in o and "parameter_sets" in n:
            out["parameter_delta"][mode] = _parameter_delta(
                o["parameter_sets"], n["parameter_sets"]
            )

    # the headline table, pre-chewed
    out["headline"] = {
        "gaff2_baseline_rmse": {
            "old": out["fits"]["old"]["gaff2_baseline_rmse"],
            "new": out["fits"]["new"]["gaff2_baseline_rmse"],
        },
        **{
            f"full_grid_fit_floor_{mode}": {
                "old": out["fits"]["old"].get(mode, {}).get("rmse_full_grid_fit"),
                "new": out["fits"]["new"].get(mode, {}).get("rmse_full_grid_fit"),
                "n_params_old": out["fits"]["old"].get(mode, {}).get("n_params"),
                "n_params_new": out["fits"]["new"].get(mode, {}).get("n_params"),
            }
            for mode in DESIGN_MODES
        },
        "e_ref_old_minus_new": {
            "mean": out["difference_map"]["e_ref"]["old_minus_new"]["mean"],
            "centred_rms": out["difference_map"]["e_ref"]["old_minus_new"][
                "centred_rms"
            ],
            "max_abs": out["difference_map"]["e_ref"]["old_minus_new"]["max_abs"],
        },
        **{
            f"full_grid_fit_floor_{mode}_{tag}": {
                "old": out["fits"]
                .get(f"old_{tag}", {})
                .get(mode, {})
                .get("rmse_full_grid_fit"),
                "new": out["fits"]
                .get(f"new_{tag}", {})
                .get(mode, {})
                .get("rmse_full_grid_fit"),
            }
            for mode in DESIGN_MODES
            for tag in ("typelevel_zeroing", "typelevel_consistent")
        },
    }
    h = out["headline"]
    logger.info(
        "%s: GAFF2 %.4f -> %.4f | floor nominal %.4f -> %.4f | floor shared "
        "%.4f -> %.4f | E_ref old-new mean %+.4f, centred RMS %.4f, max %.4f",
        name,
        h["gaff2_baseline_rmse"]["old"],
        h["gaff2_baseline_rmse"]["new"],
        h["full_grid_fit_floor_nominal"]["old"] or float("nan"),
        h["full_grid_fit_floor_nominal"]["new"] or float("nan"),
        h["full_grid_fit_floor_shared"]["old"] or float("nan"),
        h["full_grid_fit_floor_shared"]["new"] or float("nan"),
        h["e_ref_old_minus_new"]["mean"],
        h["e_ref_old_minus_new"]["centred_rms"],
        h["e_ref_old_minus_new"]["max_abs"],
    )
    return out


def make_figures(results: Dict[str, Any], out_dir: str) -> List[str]:
    """The old-minus-new difference map, per grid."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    names = [n for n in ("butane", "butanol", "ccssco") if n in results]
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.0),
                             squeeze=False)
    for col, name in enumerate(names):
        new = load_ground_truth(name, variant="default")
        old = load_ground_truth(name, variant="singlestart")
        mask = new.mask() & old.mask()
        diff = np.where(
            mask,
            np.asarray(old.arrays["e_ref"], float)
            - np.asarray(new.arrays["e_ref"], float),
            np.nan,
        )
        ax = axes[0][col]
        d = new.d
        idx = grid_index(new)
        n = idx["n_per_axis"]
        cube = np.full(n**d, np.nan)
        cube[idx["_flat"]] = diff
        cube = cube.reshape((n,) * d)
        if d == 1:
            ax.plot(np.linspace(-180, 180 - new.step_deg, n), cube, "o-", ms=3)
            ax.set_xlabel("driven torsion (deg)")
            ax.set_ylabel("E_ref(old) - E_ref(new) (kcal/mol)")
        else:
            plane = cube if d == 2 else np.nanmax(cube, axis=2)
            im = ax.imshow(
                plane.T,
                origin="lower",
                extent=[-180, 180, -180, 180],
                aspect="equal",
                cmap="inferno",
            )
            fig.colorbar(im, ax=ax, label="kcal/mol")
            ax.set_xlabel("torsion 1 (deg)")
            ax.set_ylabel("torsion 2 (deg)")
        st = results[name]["difference_map"]["e_ref"]["old_minus_new"]
        ax.set_title(
            f"{name}: single-start minus multi-start\n"
            f"mean {st['mean']:+.3f}, centred RMS {st['centred_rms']:.3f}, "
            f"max {st['max_abs']:.2f} kcal/mol"
            + ("" if d < 3 else "  (max over torsion 3)"),
            fontsize=9,
        )
    fig.suptitle(
        "How much the single-start ground truth was above the multi-start one",
        fontsize=11,
    )
    fig.tight_layout()
    path = os.path.join(out_dir, "ground_truth_single_vs_multistart.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument(
        "--out",
        default=os.path.join(REPO, "reports", "data", "ground_truth_old_vs_new.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from benchmarks.ground_truth.loader import LEGACY_DIR, available

    names = (
        available(LEGACY_DIR) if args.molecule == "all" else [args.molecule]
    )
    results = {n: compare(n) for n in names}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(
            {
                "generated_by": "benchmarks/ground_truth/compare_grids.py",
                "grids": results,
            },
            fh,
            indent=2,
            default=str,
        )
    logger.info("wrote %s", args.out)
    if args.figures:
        for p in make_figures(results, os.path.join(REPO, "reports", "figures")):
            logger.info("wrote %s", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
