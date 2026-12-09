#!/usr/bin/env python
"""The floors and production fits before and after the branch-consistency fix.

    OMP_NUM_THREADS=1 python benchmarks/validation/branch_consistent_floors.py

``benchmarks/ground_truth/branch_consistent_emm.py`` replaced the MM side of
the grids whose committed ``E_MM`` was not the lowest restrained minimum at a
node.  That moves every floor computed on those grids.  This script measures by
how much, and **separates the two causes** that moved at the same time:

``superseded``
    the grids as committed at :data:`BASE_COMMIT`: the index-level MM side and
    ``geom_mm`` read back from
    ``benchmarks/ground_truth/superseded/pre_branch_fix/<name>_mm_side.npz``,
    and the type-level sidecar read out of git at :data:`BASE_COMMIT` (a
    single point at ``geom_mm`` on OpenMM's default platform -- OpenCL in
    single precision on the development machine).  Where the superseded file
    also carries the sidecar, the two are asserted identical;
``platform_only``
    the superseded ``geom_mm`` with the type-level sidecar re-single-pointed on
    the **CPU** platform, which is what ``type_level_emm.py`` now pins.  Dev
    grids only: the unseen grids' sidecars are identity copies of an ``E_MM``
    that ``parametrizani2.mm`` already minimised on CPU.  Only the type-level
    surface changes here (the index-level ``E_MM`` is a stored minimisation
    result, not recomputed), so ``nominal`` cannot move;
``branch_fix``
    the committed grids as they are now.

So ``platform_only - superseded`` is the platform switch alone and
``branch_fix - platform_only`` is the branch-consistency fix alone.  butane
had no improvable node, so it moves by the platform switch only; glycol moved
not at all and is reported once.

For every grid and stage: the ``shared`` basis minimum (DESIGN 3.2a,
``gtfit.FLOOR_SETTINGS_OVERRIDES``) with its conditioning, the production fit
(``FitSettings()``: greedy term search, automatic ridge), the index-level and
type-level ``nominal`` basis minima, and the GAFF2 baseline (which reads
``e_gaff2`` and must not move).  No minimisation: single points and least
squares only, CPU, a couple of minutes for all seven grids.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from dataclasses import replace
from typing import Any, Dict, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("branch_consistent_floors")

DEFAULT_OUT = os.path.join(REPO, "reports", "data", "branch_consistent_floors.json")

#: the commit the branch-consistency fix was applied on top of (``audit``)
BASE_COMMIT = "2992cff"

#: the type-level sidecar keys the loader substitutes
SIDECAR_KEYS = ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm")


def _base_sidecar(name: str) -> Optional[Dict[str, np.ndarray]]:
    """The ``<name>_emm_typelevel.npz`` committed at :data:`BASE_COMMIT`."""
    import io
    import subprocess

    from benchmarks.ground_truth.branch_consistent_emm import grid_root

    path = os.path.relpath(
        os.path.join(grid_root(name), f"{name}_emm_typelevel.npz"), REPO)
    blob = subprocess.run(["git", "-C", REPO, "show", f"{BASE_COMMIT}:{path}"],
                          check=True, capture_output=True).stdout
    with np.load(io.BytesIO(blob), allow_pickle=True) as z:
        out = {k: z[k] for k in z.files}
    out["meta"] = json.loads(str(out.pop("meta_json").item()))
    return out


def _superseded(name: str) -> Optional[Dict[str, Any]]:
    from benchmarks.ground_truth.branch_consistent_emm import SUPERSEDED_DIR, load_superseded

    if not os.path.exists(os.path.join(SUPERSEDED_DIR, f"{name}_mm_side.npz")):
        return None
    return load_superseded(name)


def _swap(gt, arrays: Dict[str, np.ndarray], geom_mm: Optional[np.ndarray]):
    new_arrays = dict(gt.arrays)
    new_arrays.update(arrays)
    geoms = gt.geometries
    if geom_mm is not None:
        geoms = dict(gt.geometries)
        geoms["geom_mm"] = geom_mm
    return replace(gt, arrays=new_arrays, geometries=geoms)


def _cpu_single_points(name: str, geom_mm: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Type-level single points on the CPU, exactly as ``type_level_emm`` does."""
    from benchmarks.ground_truth.type_level_emm import _Minimizer

    mz = _Minimizer(name, platform="CPU")
    out = np.full(geom_mm.shape[0], np.nan)
    pen = np.full(geom_mm.shape[0], np.nan)
    for i in range(geom_mm.shape[0]):
        if np.all(np.isfinite(geom_mm[i])):
            out[i], pen[i], _ = mz.single_point(tuple(targets[i]), geom_mm[i])
    return out, pen


def _fits(gt_type, gt_index, sysinfo) -> Dict[str, Any]:
    from parametrizani2.types import FitSettings

    from benchmarks.validation import gtfit

    def describe(res, rmse):
        return {
            "rmse": float(rmse),
            "cond": float(res.condition_number),
            "rank": int(res.rank),
            "n_columns": int(res.n_params),
            "ridge_used": float(getattr(res, "ridge_used", 0.0) or 0.0),
            "cancellation_ratio": float(res.cancellation_ratio),
            "max_abs_pk": float(res.max_abs_pk),
            "sum_abs_pk": float(res.sum_abs_pk),
        }

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        floor = gtfit.consistent_full_grid_fit(gt_type, sysinfo)
        prod = gtfit.consistent_full_grid_fit(gt_type, sysinfo, settings=FitSettings())
        nom = gtfit.full_grid_fit(gt_index, "nominal", "mm")
        nom_t = gtfit.full_grid_fit(gt_type, "nominal", "mm")
    return {
        "shared_floor": describe(*floor),
        "shared_production": describe(*prod),
        "nominal_floor_index_level": describe(*nom),
        "nominal_floor_type_level": describe(*nom_t),
        "gaff2_baseline": float(gt_index.gaff2_baseline_rmse()),
    }


def grid(name: str) -> Dict[str, Any]:
    from benchmarks.validation.floor_definition import _load, _system

    t0 = time.time()
    sysinfo = _system(name)
    if sysinfo is None:
        raise RuntimeError(f"{name}: no cached topology for the validation system")
    gt_type = _load(name, "type")
    gt_index = _load(name, None)
    is_identity = bool(
        (gt_type.meta.get("type_level_emm") or {}).get("identity_sidecar"))
    out: Dict[str, Any] = {"molecule": name, "identity_sidecar": is_identity}
    sup = _superseded(name)
    base_side = _base_sidecar(name)
    # nothing failed on any grid before or after; asserted, not assumed, since
    # the loader ANDs the grid's ok with the sidecar's
    assert np.all(gt_type.arrays["ok"]) and np.all(base_side["ok"]), name
    if sup is not None:
        assert np.all(sup["ok"]) and np.all(sup["typelevel_ok"]), name
        for k in SIDECAR_KEYS:
            assert np.array_equal(sup[f"typelevel_{k}"], base_side[k]), (name, k)
        old_geom = np.asarray(sup["geom_mm"])
        index_old = {k: sup[k] for k in ("e_mm", "e_mm_restraint", "angles_mm",
                                         "angles_instances_mm", "mm_angle_error_deg")}
    else:
        old_geom = np.asarray(gt_type.geometries["geom_mm"])
        index_old = {}
    type_old = {k: base_side[k] for k in SIDECAR_KEYS}
    sidecar_moved = any(
        not np.array_equal(base_side[k], gt_type.arrays[k]) for k in SIDECAR_KEYS)
    out["changed"] = bool(sup is not None or sidecar_moved)
    if not out["changed"]:
        out["current"] = _fits(gt_type, gt_index, sysinfo)
        out["wall_time_s"] = time.time() - t0
        return out
    stages: Dict[str, Any] = {}
    stages["superseded"] = _fits(
        _swap(gt_type, type_old, old_geom), _swap(gt_index, index_old, old_geom), sysinfo)
    if not is_identity:
        targets = np.asarray(gt_type.arrays["target"], dtype=float)
        e_cpu, pen_cpu = _cpu_single_points(name, np.asarray(old_geom, float), targets)
        type_cpu = dict(type_old, e_mm=e_cpu, e_mm_restraint=pen_cpu)
        stages["platform_only"] = _fits(
            _swap(gt_type, type_cpu, old_geom), _swap(gt_index, index_old, old_geom),
            sysinfo)
        out["platform_only_sidecar_shift"] = {
            "e_mm_max_abs": float(np.nanmax(np.abs(e_cpu - type_old["e_mm"]))),
            "e_mm_centred_rms": float(np.sqrt(np.nanmean(
                ((e_cpu - type_old["e_mm"]) - np.nanmean(e_cpu - type_old["e_mm"])) ** 2))),
            "restraint_max_abs": float(np.nanmax(np.abs(pen_cpu - type_old["e_mm_restraint"]))),
        }
        if sup is None:
            # no node moved, so the platform switch is the whole change and
            # the committed sidecar must be exactly this recomputation
            assert np.array_equal(e_cpu, gt_type.arrays["e_mm"]), name
    stages["branch_fix"] = _fits(gt_type, gt_index, sysinfo)
    out["stages"] = stages
    base = "platform_only" if "platform_only" in stages else "superseded"
    out["deltas"] = {}
    for key in ("shared_floor", "shared_production", "nominal_floor_index_level",
                "nominal_floor_type_level", "gaff2_baseline"):
        def val(stage):
            v = stages[stage][key]
            return v if isinstance(v, float) else v["rmse"]
        old, mid, new = val("superseded"), val(base), val("branch_fix")
        out["deltas"][key] = {
            "superseded": old,
            "after_platform_switch": mid,
            "after_branch_fix": new,
            "platform_switch": mid - old,
            "branch_fix": new - mid,
            "total": new - old,
        }
    out["wall_time_s"] = time.time() - t0
    return out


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
    payload["generated_by"] = "benchmarks/validation/branch_consistent_floors.py"
    payload["command"] = ("OMP_NUM_THREADS=1 python "
                          "benchmarks/validation/branch_consistent_floors.py "
                          f"--molecule {args.molecule}")
    payload["base_commit"] = BASE_COMMIT
    payload.setdefault("grids", {})
    for name in names:
        res = grid(name)
        payload["grids"][name] = res
        if res["changed"]:
            for key, d in res["deltas"].items():
                logger.info("%s %-26s %.6f -> %.6f -> %.6f (platform %+.2e, branch %+.6f)",
                            name, key, d["superseded"], d["after_platform_switch"],
                            d["after_branch_fix"], d["platform_switch"], d["branch_fix"])
        else:
            logger.info("%s unchanged: shared floor %.6f", name,
                        res["current"]["shared_floor"]["rmse"])
        with open(args.out, "w") as fh:
            json.dump(payload, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
