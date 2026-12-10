#!/usr/bin/env python
"""The floors and production fits before and after the reference-side fix.

    OMP_NUM_THREADS=1 python benchmarks/validation/branch_consistent_eref_floors.py

This is the **fourth floor change**. ``benchmarks/ground_truth/branch_consistent_eref.py``
made every grid's ``E_ref`` the lowest constrained ANI-2x minimum at its node.
``geom_ref`` seeds the MM side, so the MM sweep (``branch_consistent_emm.py``)
was then re-run to its fixed point, followed by the type-level sidecars. Last,
``E_GAFF2`` was recomputed with the same multi-start policy as ``E_MM``.

This script measures what that did to every floor and separates the steps.

``before``
    The grids exactly as committed at :data:`BASE_COMMIT`. All three files
    (grid, geometries, type-level sidecar) are read out of git, not
    reconstructed.
``ref_fix``
    ``before`` with only the reference side (``E_ref``, its angles and
    ``geom_ref``) replaced by the committed one. This is the reference fix
    alone.
``after``
    The committed grids as they are now: the reference fix, the MM re-run on
    the new ``geom_ref`` and the recomputed ``E_GAFF2``.

``ref_fix - before`` is the reference fix alone. ``after - ref_fix`` is the
MM re-run, and for the GAFF2 baseline, the ``E_GAFF2`` recompute as well.

For every grid and stage the script reports:

- the ``shared`` basis minimum (DESIGN 3.2a, ``gtfit.FLOOR_SETTINGS_OVERRIDES``)
  with its conditioning;
- the production fit (``FitSettings()``);
- the index-level and type-level ``nominal`` basis minima;
- the GAFF2 baseline.

The production fit is the only row that depends on the CV folds. Since
2026-12-10 the shipped folds are keyed on the points
(``reports/changes/row_order_invariance.md``). So each grid also records:

``shared_production_before_positional_folds``
    The production fit on the ``before`` grids under the old positional
    folds, i.e. the value published before both changes.
``shared_production_seed_spread``
    The production fit on the committed grid over ``random_state`` 0-4.
    That is the CV variance the keyed folds leave, and a single-seed number
    is one draw from it.

It does no minimisation: only least squares, on the CPU.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from typing import Any, Dict, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("branch_consistent_eref_floors")

DEFAULT_OUT = os.path.join(REPO, "reports", "data", "branch_consistent_eref_floors.json")

#: the commit the reference-side fix was applied on top of (``audit``)
BASE_COMMIT = "e66aab1"

#: the reference-side arrays ``branch_consistent_eref.py --side ref`` writes
REF_KEYS = ("e_ref", "angles_ref", "angles_instances_ref", "ref_steps",
            "ref_fmax_reached", "ref_angle_error_deg")
KEYS = ("shared_floor", "shared_production", "nominal_floor_index_level",
        "nominal_floor_type_level", "gaff2_baseline")


def _git_bytes(path: str) -> bytes:
    rel = os.path.relpath(path, REPO)
    return subprocess.run(["git", "-C", REPO, "show", f"{BASE_COMMIT}:{rel}"],
                          check=True, capture_output=True).stdout


def _before_root(name: str, tmp: str) -> str:
    """The three grid files at :data:`BASE_COMMIT`, laid out as a grid root."""
    from benchmarks.ground_truth.branch_consistent_emm import grid_root

    root = grid_root(name)
    for suffix in ("_grid.npz", "_geoms.npz", "_emm_typelevel.npz"):
        with open(os.path.join(tmp, name + suffix), "wb") as fh:
            fh.write(_git_bytes(os.path.join(root, name + suffix)))
    return tmp


def _load(name: str, zeroing: Optional[str], root: Optional[str] = None):
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation.floor_definition import _load as fd_load

    if root is None:
        return fd_load(name, zeroing)
    kw: Dict[str, Any] = {"with_geometries": True, "root": root}
    if zeroing is not None:
        kw["zeroing"] = zeroing
    return load_ground_truth(name, **kw)


def _with_ref_side(gt_old, gt_new):
    arrays = dict(gt_old.arrays)
    for k in REF_KEYS:
        arrays[k] = gt_new.arrays[k]
    geoms = dict(gt_old.geometries)
    geoms["geom_ref"] = gt_new.geometries["geom_ref"]
    return replace(gt_old, arrays=arrays, geometries=geoms)


def grid(name: str) -> Dict[str, Any]:
    from benchmarks.validation.branch_consistent_floors import _fits
    from benchmarks.validation.floor_definition import _system

    t0 = time.time()
    sysinfo = _system(name)
    if sysinfo is None:
        raise RuntimeError(f"{name}: no cached topology for the validation system")
    tmp = tempfile.mkdtemp(prefix=f"eref_floors_{name}_")
    try:
        old_root = _before_root(name, tmp)
        old_t, old_i = _load(name, "type", old_root), _load(name, None, old_root)
        new_t, new_i = _load(name, "type"), _load(name, None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for g in (old_t, old_i, new_t, new_i):
        assert np.all(g.arrays["ok"]), (name, "a failed node")
    assert np.array_equal(old_i.arrays["point_id"], new_i.arrays["point_id"])

    def moved(a, b, key):
        x, y = np.asarray(a.arrays[key], float), np.asarray(b.arrays[key], float)
        d = ~np.isclose(x, y, rtol=0, atol=0, equal_nan=True)
        if d.ndim > 1:
            d = d.any(axis=tuple(range(1, d.ndim)))
        return int(d.sum())

    out: Dict[str, Any] = {
        "molecule": name,
        "n_nodes": int(len(new_i.arrays["point_id"])),
        "n_nodes_changed": {
            "e_ref": moved(old_i, new_i, "e_ref"),
            "e_mm_index_level": moved(old_i, new_i, "e_mm"),
            "e_mm_type_level": moved(old_t, new_t, "e_mm"),
            "e_gaff2": moved(old_i, new_i, "e_gaff2"),
        },
    }
    stages = {
        "before": _fits(old_t, old_i, sysinfo),
        "ref_fix": _fits(_with_ref_side(old_t, new_t), _with_ref_side(old_i, new_i), sysinfo),
        "after": _fits(new_t, new_i, sysinfo),
    }
    out["stages"] = stages

    def val(stage, key):
        v = stages[stage][key]
        return v if isinstance(v, float) else v["rmse"]

    out["deltas"] = {
        key: {
            "before": val("before", key),
            "after_ref_fix": val("ref_fix", key),
            "after": val("after", key),
            "ref_fix": val("ref_fix", key) - val("before", key),
            "mm_rerun_and_gaff2": val("after", key) - val("ref_fix", key),
            "total": val("after", key) - val("before", key),
        }
        for key in KEYS
    }
    # The production fit is the only CV-dependent row. Every stage above uses
    # the shipped CV folds, which since 2026-12-10 are keyed on the points
    # (reports/changes/row_order_invariance.md). The value published before
    # is the same fit under the old positional folds on the "before" grids, so
    # it is recorded too, which separates the fold change from this one.
    from benchmarks.validation.row_order_invariance import fold_scheme

    with fold_scheme("positional"):
        out["shared_production_before_positional_folds"] = _production(old_t, sysinfo)
    # what is left of CV variance under the keyed folds is the seed: the
    # shipped fit over random_state 0-4 on the committed grid
    out["shared_production_seed_spread"] = seed_spread(new_t, sysinfo)
    out["wall_time_s"] = time.time() - t0
    return out


def _production(gt_type, sysinfo, random_state: int = 0) -> Dict[str, Any]:
    import warnings

    from benchmarks.validation import gtfit
    from parametrizani2.types import FitSettings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, rmse = gtfit.consistent_full_grid_fit(
            gt_type, sysinfo, settings=FitSettings(random_state=int(random_state)))
    return {
        "random_state": int(random_state),
        "rmse": float(rmse),
        "cv_rmse": float(res.rmse_cv) if res.rmse_cv is not None else float("nan"),
        "ridge_used": float(getattr(res, "ridge_used", 0.0) or 0.0),
        "n_columns": int(res.n_params),
        "cond": float(res.condition_number),
        "cancellation_ratio": float(res.cancellation_ratio),
    }


def seed_spread(gt_type, sysinfo, seeds: Sequence[int] = (0, 1, 2, 3, 4)) -> Dict[str, Any]:
    """The production fit over ``random_state`` in ``seeds``."""
    runs = [_production(gt_type, sysinfo, s) for s in seeds]
    r = np.array([x["rmse"] for x in runs])
    return {
        "seeds": [int(s) for s in seeds],
        "runs": runs,
        "rmse_min": float(r.min()),
        "rmse_max": float(r.max()),
        "rmse_median": float(np.median(r)),
        "seed0_rank_of_5": int(1 + np.sum(r < r[0] - 1e-12)),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from benchmarks.validation.floor_definition import MOLECULES

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=sorted(MOLECULES) + ["all"])
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("parametrizani2").setLevel(logging.ERROR)
    names = list(MOLECULES) if args.molecule == "all" else [args.molecule]
    payload: Dict[str, Any] = {}
    if os.path.exists(args.out):
        with open(args.out) as fh:
            payload = json.load(fh)
    payload["generated_by"] = "benchmarks/validation/branch_consistent_eref_floors.py"
    payload["command"] = ("OMP_NUM_THREADS=1 python "
                          "benchmarks/validation/branch_consistent_eref_floors.py "
                          f"--molecule {args.molecule}")
    payload["base_commit"] = BASE_COMMIT
    payload.setdefault("grids", {})
    for name in names:
        res = grid(name)
        payload["grids"][name] = res
        for key, d in res["deltas"].items():
            logger.info("%s %-26s %.6f -> %.6f -> %.6f (ref %+.6f, mm+gaff2 %+.6f)",
                        name, key, d["before"], d["after_ref_fix"], d["after"],
                        d["ref_fix"], d["mm_rerun_and_gaff2"])
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
