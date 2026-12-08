#!/usr/bin/env python
"""Audit finding A-P1: what single-pointing the type-level sidecar is worth.

    OMP_NUM_THREADS=1 python benchmarks/validation/ap1_sidecar.py

**The defect.**  ``benchmarks/ground_truth/type_level_emm.py`` used to produce
the type-level ``E_MM`` by *re-minimizing* the type-level-zeroed system from
``geom_mm`` and **not shipping the geometry it reached**, while every design
matrix built on that sidecar went on measuring its angles on ``geom_mm``.
``E_MM`` and the angles therefore described two different geometries.  The
auditor reported the gap as a target-error sd of 0.0494 on butane and 0.1260 on
butanol (``audit/findings_A.md`` section 4.3), against published floors of
0.0042 and 0.2085 -- 12x and 0.6x the quantity those floors are used to
measure.  The superseded script's own docstring called the displacement
"second-order".

**The fix, and why it is this one.**  ``--emm-at geom_mm`` is now the default:
one single point of the same zeroed system **at** ``geom_mm``.  ``E_MM`` and
the angles then describe one geometry, and the surface is exactly reproducible
from committed files, which is what A-P1 asked for.

``mm_mode`` is **not** the lever and did not move.  Production ``mm.py`` in
``relaxed`` mode already measures ``res.angles`` on the geometry it minimized
to, so it never had this defect; that was settled by measurement on two grids
(``reports/changes/ap1_mm_mode_butane.md``,
``reports/changes/ap1_mm_mode_butanol.md``) and ``mm_mode`` stays ``"relaxed"``,
pinned by ``tests/test_mm_mode_default_is_unchanged.py``.  This script is
benchmark-scoped and changes no production default.

What is measured
----------------
For each grid whose sidecar re-minimized -- butane, butanol, ccssco; the four
``unseen`` grids ship **identity** sidecars and never had the defect, which
this script asserts rather than assumes -- both surfaces are recomputed in one
process, so the comparison is like-for-like:

1. ``surfaces`` -- the two definitions, per node, with ``old`` preserved in
   full so the two can still be diffed after the replacement.  Plus the
   reproducibility question A-P1 actually turns on: does the committed sidecar
   equal a fresh single point at ``geom_mm`` (now: exactly), and was the
   superseded surface reproducible from committed files before it was replaced
   (measured as a repeat of its own minimization).
2. ``displacement`` -- how far the superseded re-minimization moved off
   ``geom_mm``: driven-angle shift, torsion-instance shift, RMS Cartesian.
   This is the defect itself, in geometric units.
3. ``fits`` -- the floor (``gtfit.FLOOR_SETTINGS_OVERRIDES``, the basis
   minimum, DESIGN 3.2a) and the production fit (``FitSettings()`` as shipped),
   on both surfaces, in ``shared`` and ``nominal`` mode.  Conditioning, rank,
   ridge and the exported-amplitude diagnostics come out with each.

Note which arrays each mode reads, because it is why the two modes move by
different amounts: ``shared`` measures its angles from the ``geom_mm``
geometry stack, so the only thing that changes there is ``E_MM`` itself;
``nominal`` reads the sidecar's own ``angles_mm``, which under the superseded
definition were the re-minimized geometry's, so both the target and the design
matrix move.

The fit helpers are imported from ``mm_mode_butane.py`` rather than
reimplemented -- this project already carries defects traceable to two
implementations of one quantity.

Fixed seeds, CPU only, no ANI-2x.  Writes ``reports/data/ap1_sidecar.json``
and changes nothing else.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("ap1_sidecar")

#: The grids whose type-level sidecar was a re-minimization, i.e. the ones the
#: fix changes.  ``ccssco`` is included although its artefact is tiny, because
#: "it barely moved" is a result and has to be measured rather than assumed.
AFFECTED = ("butane", "butanol", "ccssco")

#: The grids that ship an identity sidecar (``benchmarks/unseen/export_grid.py``)
#: because the shipped ``mm.py`` already zeroes at the atom-type level, so
#: their ``E_MM`` is the grid's own and never carried the A-P1 displacement.
IDENTITY = ("acetanilide", "acetanilide24", "acetanilide24s8", "glycol")

__all__ = ["surfaces_for", "fits_for", "measure", "main", "AFFECTED", "IDENTITY"]


def _stats(v: Sequence[float], floor: Optional[float] = None) -> Dict[str, Any]:
    """Reuses the mm_mode harness's statistics, so the two records compare."""
    from benchmarks.validation.mm_mode_butane import _stats as _s

    return _s(v, floor if floor is not None else 1.0)


# ---------------------------------------------------------------------------
# the two surfaces
# ---------------------------------------------------------------------------


def _recompute(name: str, emm_at: str, repeat: bool = False):
    """``(e_mm, restraint, angles, instances, ok, positions)`` for one definition.

    Single process and serial, because the point here is determinism rather
    than speed and the whole of the largest grid is seconds at ``geom_mm``.
    """
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.ground_truth.type_level_emm import _Minimizer, ANGLE_TOL_DEG
    from parametrizani2.topology import measure_dihedrals
    from parametrizani2.types import wrap_deg

    gt = load_ground_truth(name, with_geometries=True)
    targets = np.asarray(gt.arrays["target"], dtype=float)
    geoms = np.asarray(gt.geometries["geom_mm"], dtype=float)
    mz = _Minimizer(name)
    n, d = gt.n_points, gt.d
    n_inst = len(mz.instances)

    e = np.full(n, np.nan)
    pen = np.full(n, np.nan)
    ang = np.full((n, d), np.nan)
    inst = np.full((n, n_inst), np.nan)
    ok = np.zeros(n, dtype=bool)
    reached = np.full(geoms.shape, np.nan)

    for i in range(n):
        pos = geoms[i]
        if not np.all(np.isfinite(pos)):
            continue
        if emm_at == "geom_mm":
            ei, pi, pz = mz.single_point(targets[i], pos)
        else:
            ei, pi, pz = mz.minimize(targets[i], pos)
        e[i], pen[i] = ei, pi
        reached[i] = pz
        a = measure_dihedrals(pz, list(mz.dihedrals))
        ang[i] = a
        inst[i] = measure_dihedrals(pz, list(mz.instances))
        err = float(np.max(np.abs(wrap_deg(np.asarray(a) - targets[i]))))
        ok[i] = np.isfinite(ei) and err <= ANGLE_TOL_DEG
    return {
        "e_mm": e, "e_mm_restraint": pen, "angles_mm": ang,
        "angles_instances_mm": inst, "ok": ok, "positions": reached,
        "n_zeroed": int(mz.n_zeroed),
    }


def _with_surface(gt, surf):
    """``gt`` carrying ``surf``'s arrays -- exactly what the loader substitutes.

    ``load_ground_truth(..., zeroing="type")`` replaces four arrays and ANDs the
    two ``ok`` flags; replicated here so an in-process surface is indistinguish-
    able from a loaded one.
    """
    from copy import copy

    out = copy(gt)
    out.arrays = dict(gt.arrays)
    for key in ("e_mm", "e_mm_restraint", "angles_mm", "angles_instances_mm"):
        out.arrays[key] = np.asarray(surf[key], dtype=float)
    out.arrays["ok"] = np.asarray(gt.arrays["ok"], bool) & np.asarray(surf["ok"], bool)
    out.meta = dict(gt.meta)
    out.meta["zeroing"] = "atom_types"
    return out


def surfaces_for(name: str) -> Dict[str, Any]:
    """Both definitions, the committed sidecar, and the checks between them."""
    from benchmarks.ground_truth.loader import load_ground_truth
    from parametrizani2.topology import measure_dihedrals

    t0 = time.time()
    new = _recompute(name, "geom_mm")
    t1 = time.time()
    old = _recompute(name, "reminimise")
    t2 = time.time()
    # determinism of the superseded surface: the same minimization again
    old2 = _recompute(name, "reminimise")
    t3 = time.time()

    committed = load_ground_truth(name, zeroing="type", with_geometries=True)
    idx = load_ground_truth(name, with_geometries=True)
    gmm = np.asarray(idx.geometries["geom_mm"], dtype=float)

    m = np.isfinite(old["e_mm"]) & np.isfinite(new["e_mm"])
    diff = old["e_mm"][m] - new["e_mm"][m]

    # the displacement the superseded definition hid, in geometric units
    q_driven = [tuple(int(i) for i in q) for q in idx.meta["dihedrals"]]
    q_inst = [tuple(int(i) for i in q) for q in idx.meta["instances"]]
    from parametrizani2.types import wrap_deg

    dshift, ishift, cart = [], [], []
    for i in range(idx.n_points):
        if not (m[i] and np.all(np.isfinite(old["positions"][i]))):
            continue
        a0 = measure_dihedrals(gmm[i], q_driven)
        a1 = measure_dihedrals(old["positions"][i], q_driven)
        dshift.append(float(np.max(np.abs(wrap_deg(np.asarray(a1) - np.asarray(a0))))))
        b0 = measure_dihedrals(gmm[i], q_inst)
        b1 = measure_dihedrals(old["positions"][i], q_inst)
        ishift.append(float(np.max(np.abs(wrap_deg(np.asarray(b1) - np.asarray(b0))))))
        cart.append(float(np.sqrt(np.mean(np.sum((old["positions"][i] - gmm[i]) ** 2, axis=1)))))

    return {
        "n_points": int(idx.n_points),
        "n_zeroed_terms": new["n_zeroed"],
        "wall_time_s": {
            "single_point_at_geom_mm": t1 - t0,
            "reminimise": t2 - t1,
            "reminimise_repeat": t3 - t2,
        },
        "committed_sidecar_is_the_new_definition": {
            "definition": "committed sidecar e_mm  -  a fresh single point at "
            "geom_mm, recomputed in this process",
            "max_abs": float(
                np.nanmax(np.abs(np.asarray(committed.arrays["e_mm"], float) - new["e_mm"]))
            ),
            "n_exactly_zero": int(
                np.sum(np.asarray(committed.arrays["e_mm"], float) == new["e_mm"])
            ),
            "n": int(idx.n_points),
            "emm_at_in_sidecar_meta": committed.meta["type_level_emm"].get("emm_at"),
        },
        "superseded_surface_was_reproducible": {
            "definition": "the superseded re-minimisation, run twice in this "
            "process: max |run1 - run2|.  Exactly 0 means the surface it "
            "published was deterministic and reproducible from committed "
            "files -- the displacement was real, not solver noise",
            "max_abs": float(np.nanmax(np.abs(old["e_mm"] - old2["e_mm"]))),
            "n_exactly_zero": int(np.sum(old["e_mm"] == old2["e_mm"])),
            "n": int(idx.n_points),
        },
        "old_minus_new": {
            "definition": "superseded re-minimised e_mm  -  single point at "
            "geom_mm.  This is audit A-P1's target error, quantity (i) of "
            "reports/changes/ap1_mm_mode_butane.md",
            "stats": _stats(diff),
        },
        "displacement": {
            "definition": "how far the superseded re-minimisation moved off "
            "geom_mm, the geometry the design matrix measures angles on",
            "driven_angle_shift_deg": _stats(dshift),
            "instance_angle_shift_deg": _stats(ishift),
            "rms_cartesian_angstrom": _stats(cart),
        },
        "_arrays": {"old_e_mm": old["e_mm"], "new_e_mm": new["e_mm"]},
        "_surfaces": {"old": old, "new": new},
    }


# ---------------------------------------------------------------------------
# the fits
# ---------------------------------------------------------------------------


def fits_for(name: str, surf: Dict[str, Any]) -> Dict[str, Any]:
    """Floor and production fit on both surfaces, ``shared`` and ``nominal``."""
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation.mm_mode_butane import (
        _describe,
        _production_settings,
        nominal_fit,
        shared_fit,
    )
    from benchmarks.validation.systems import cached_only

    base = load_ground_truth(name, with_geometries=True)
    sysinfo = cached_only(name)
    out: Dict[str, Any] = {"shared": {}, "nominal_typelevel": {}}
    for label in ("old", "new"):
        gt = _with_surface(base, surf["_surfaces"][label])
        res, rmse = shared_fit(gt, sysinfo, "mm")
        pres, prmse = shared_fit(gt, sysinfo, "mm", settings=_production_settings())
        out["shared"][label] = {
            "basis_minimum": _describe(res, rmse),
            "production": _describe(pres, prmse),
        }
        nres, nrmse = nominal_fit(gt, "mm")
        npres, nprmse = nominal_fit(gt, "mm", settings=_production_settings())
        out["nominal_typelevel"][label] = {
            "basis_minimum": _describe(nres, nrmse),
            "production": _describe(npres, nprmse),
        }
    for mode in out:
        o = out[mode]["old"]["basis_minimum"]["rmse_scored_against_ani"]
        n = out[mode]["new"]["basis_minimum"]["rmse_scored_against_ani"]
        po = out[mode]["old"]["production"]["rmse_scored_against_ani"]
        pn = out[mode]["new"]["production"]["rmse_scored_against_ani"]
        out[mode]["floor_change"] = {
            "old": o, "new": n, "delta": n - o,
            "relative": (n - o) / o if o else None,
            "tighter": bool(n < o),
        }
        out[mode]["production_change"] = {
            "old": po, "new": pn, "delta": pn - po,
            "relative": (pn - po) / po if po else None,
            "better": bool(pn < po),
        }
    return out


def identity_check() -> Dict[str, Any]:
    """The four ``unseen`` grids never had the defect -- assert it, don't assume."""
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.unseen.molecules import UNSEEN_DIR

    out: Dict[str, Any] = {}
    for name in IDENTITY:
        base = load_ground_truth(name, root=UNSEEN_DIR)
        typed = load_ground_truth(name, root=UNSEEN_DIR, zeroing="type")
        d = np.asarray(base.arrays["e_mm"], float) - np.asarray(typed.arrays["e_mm"], float)
        a = np.asarray(base.arrays["angles_mm"], float) - np.asarray(
            typed.arrays["angles_mm"], float
        )
        out[name] = {
            "identity_sidecar": bool(
                typed.meta["type_level_emm"].get("identity_sidecar", False)
            ),
            "max_abs_e_mm_difference": float(np.nanmax(np.abs(d))),
            "max_abs_angles_mm_difference": float(np.nanmax(np.abs(a))),
            "n_points": int(base.n_points),
            "note": "the shipped mm.py zeroes at the atom-type level already, "
            "so E_MM IS the type-level surface at the grid's own geometry; "
            "nothing to single-point and nothing A-P1 touches",
        }
    return out


def measure(names: Sequence[str] = AFFECTED) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "generated_by": "benchmarks/validation/ap1_sidecar.py",
        "finding": "A-P1",
        "change": "the type-level E_MM sidecar is now a single point at "
        "geom_mm (the geometry the design matrix uses) instead of a "
        "re-minimisation to a geometry it did not ship",
        "production_defaults_changed": "none -- mm_mode is still 'relaxed'; "
        "this is benchmark-scoped",
        "grids_with_identity_sidecars": identity_check(),
        "grids": {},
    }
    for name in names:
        logger.info("%s ...", name)
        surf = surfaces_for(name)
        fits = fits_for(name, surf)
        arrays = surf.pop("_arrays")
        surf.pop("_surfaces")
        payload["grids"][name] = {
            "molecule": name,
            "surfaces": surf,
            "fits": fits,
            "preserved_e_mm": {
                "note": "the superseded (pre-A-P1) surface and its replacement, "
                "per node, so the two definitions stay diffable after the "
                "sidecar was replaced",
                "old_reminimised": [
                    None if not np.isfinite(v) else float(v) for v in arrays["old_e_mm"]
                ],
                "new_single_point_at_geom_mm": [
                    None if not np.isfinite(v) else float(v) for v in arrays["new_e_mm"]
                ],
            },
        }
        f = fits["shared"]["floor_change"]
        p = fits["shared"]["production_change"]
        logger.info(
            "  %s: shared floor %.6f -> %.6f (%+.6f)   production %.6f -> %.6f (%+.6f)",
            name, f["old"], f["new"], f["delta"], p["old"], p["new"], p["delta"],
        )
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=list(AFFECTED) + ["all"])
    ap.add_argument(
        "--out",
        default=os.path.join(REPO, "reports", "data", "ap1_sidecar.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    warnings.simplefilter("ignore")

    names = list(AFFECTED) if args.molecule == "all" else [args.molecule]
    payload = measure(names)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    logger.info("wrote %s", args.out)

    print(f'\n{"grid":10s} {"mode":18s} {"floor old":>12s} {"floor new":>12s} '
          f'{"delta":>12s} {"prod old":>12s} {"prod new":>12s} {"delta":>12s}')
    for name, rec in payload["grids"].items():
        for mode in ("shared", "nominal_typelevel"):
            f = rec["fits"][mode]["floor_change"]
            p = rec["fits"][mode]["production_change"]
            print(f'{name:10s} {mode:18s} {f["old"]:12.6f} {f["new"]:12.6f} '
                  f'{f["delta"]:+12.6f} {p["old"]:12.6f} {p["new"]:12.6f} '
                  f'{p["delta"]:+12.6f}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
