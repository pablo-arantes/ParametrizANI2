#!/usr/bin/env python
"""Measure, on butane only, what ``mm_mode`` actually trades (audit A-P1).

    OMP_NUM_THREADS=1 python benchmarks/validation/mm_mode_butane.py

**This script measures. It decides nothing and changes no default.**
``MMSettings.mm_mode`` stays ``"relaxed"`` (DESIGN 11.1, decided 2026-11-23);
``tests/test_mm_mode_default_is_unchanged.py`` pins that.

The question
------------

``mm.py``'s module docstring states two definitions of ``E_MM`` and says the
choice between them is a trade:

* ``mm_mode="relaxed"`` -- the default.  The MM side is restrained-minimized
  independently from the same starting geometry as the reference side, so
  ``E_MM`` is at a true MM minimum, but at a geometry that is **not** the one
  ``E_ref`` was evaluated at.
* ``mm_mode="single_point_at_reference"`` -- one single point of the same
  zeroed system at the reference-relaxed geometry.  No two-geometry
  inconsistency left, but ``E_MM`` is no longer at an MM minimum, so the
  fitted series has to absorb whatever MM strain the reference geometry
  carries.

Which error is bigger has never been measured.  Butane (``d = 1``, 36 nodes)
is the cheapest grid and is measured first so the owner can decide on data.

Three different geometry inconsistencies, kept apart
----------------------------------------------------

They are routinely conflated, and only the second one is what ``mm_mode``
controls:

(i)  **The type-level sidecar's own re-minimization.**  The published
     ``shared`` floor pairs ``E_MM`` from ``<name>_emm_typelevel.npz`` -- which
     ``type_level_emm.py`` produced by *re-minimizing* from ``geom_mm`` under
     type-level zeroing, and whose geometry is **not shipped** -- with a design
     matrix whose angles are measured on ``geom_mm``.  This is the quantity the
     auditor reported as butane target-error sd **0.0494**
     (``audit/findings_A.md`` section 4.3).  It is a property of the *benchmark
     sidecar*, not of ``mm_mode``, and relaxing the MM side differently does
     not touch it.
(ii) **MM-relaxed geometry vs reference geometry.**  ``E_MM`` at ``geom_mm``
     against ``E_MM`` at ``geom_ref``.  This is exactly the quantity
     ``mm_mode`` chooses between, and it is the same per-node array that
     measures the strain: *centred* it is the target error the fit cannot
     absorb into ``c0``, *uncentred* it is how far above its MM minimum
     ``E_MM`` would sit under ``single_point_at_reference``.
(iii) **Index-level vs type-level zeroing**, already measured
     (``emm_reproduction.py``, ``reports/changes/item5_ground_truth.md``) and
     reported here only so the three can be ranked against each other.

Note what (ii) does to (i): a single point at ``geom_ref`` is taken at a
**shipped** geometry with no minimization, so choosing
``single_point_at_reference`` removes (i) and (ii) at once and makes ``E_MM``
exactly reproducible from committed files.  That is an argument about
specification, and it is reported separately from the scores.

What is computed
----------------

Everything is a **single point** of the shipped GAFF2 prmtop at an already
committed geometry, except the hysteresis section, which is 4 restrained
minimizations per node.  Minutes, CPU, no ANI-2x.

1. ``reproduction`` -- the zeroed GAFF2 single point at ``geom_mm``
   reproduces the grid's stored ``e_mm``, which is what makes the rest of the
   numbers trustworthy.
2. ``inconsistency_and_strain`` -- the three quantities above, each as mean /
   median / p95 / max / sd / centred RMS, and each as a ratio to the current
   published butane floor 0.0041950 (the basis minimum,
   ``reports/data/floor_definition.json``).
3. ``floors`` -- the basis-minimum floor (``gtfit.FLOOR_SETTINGS_OVERRIDES``,
   ``term_search="none"``) and the production-settings fit, in ``shared`` and
   ``nominal`` mode, for several definitions of ``E_MM``: the published one,
   the relaxed-but-reproducible one (single point at ``geom_mm``, which removes
   (i) alone), and the ``single_point_at_reference`` one.  Conditioning, rank
   and the exported-amplitude cancellation come out with each.
4. ``mm_hysteresis`` -- the MM side's own hysteresis at ``d = 1``: the spread
   in restrained-minimized ``E_MM`` at the same node from four starts drawn
   from committed geometries (``geom_mm`` itself, ``geom_ref``, and the two
   neighbouring nodes' ``geom_mm``, which is the warm-start mechanism that
   produced the ``d = 3`` p95 of 2.70).  Butane only; this is **not** a
   ``d = 3`` study.
5. ``v1_regression`` -- the ``d = 1`` v1 regression, re-run, because butane is
   the ``d = 1`` molecule and it is the one grid where it could be at risk.

Fixed seeds, CPU only.  Writes ``reports/data/mm_mode_butane.json`` and
touches nothing else.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
import warnings
from copy import copy
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("mm_mode_butane")

MOLECULE = "butane"

#: The current published butane ``shared`` floor: the **basis minimum**, after
#: the 2026-12-06 redefinition (``reports/data/floor_definition.json``,
#: ``gtfit.FLOOR_SETTINGS_OVERRIDES``).  The superseded value was 0.0091526,
#: the greedy search at the stored row order; every ratio below is to the
#: current one, as audit finding A-P1's re-measurement requires.
PUBLISHED_FLOOR = 0.0041950298910432135

#: The superseded one, quoted only so the re-measured ratio can be compared
#: with the auditor's 5.4x, which was taken against it.
SUPERSEDED_FLOOR = 0.00915264529460745

#: ``audit/findings_A.md`` section 4.3, butane row, "stored ``e_mm`` - force
#: field at ``geom_mm``": sd 0.0494, max deviation 0.111.
AUDITOR_SD = 0.0494
AUDITOR_MAX_DEV = 0.111

__all__ = [
    "measure",
    "main",
    "single_points",
    "floors",
    "mm_hysteresis",
    "shared_fit",
    "nominal_fit",
    "PUBLISHED_FLOOR",
    "SUPERSEDED_FLOOR",
    "AUDITOR_SD",
]


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def _stats(v: Sequence[float], floor: float = PUBLISHED_FLOOR) -> Dict[str, Any]:
    """Full distribution of one per-node quantity, plus its ratio to a floor.

    Both the signed location (``mean``, ``median``) and the dispersion
    (``sd``, ``centred_rms``) are reported because they answer different
    questions: a constant offset in ``E_MM`` is absorbed by the fitted ``c0``
    (DESIGN 3.3) and costs the fit nothing, while the *centred* spread is the
    part no constant can remove.  The ``abs_*`` figures are the uncentred
    magnitude, which is what "how far above its MM minimum" means.
    """
    a = np.asarray(v, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0}
    centred = a - np.mean(a)
    out: Dict[str, Any] = {
        "n": int(a.size),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "p95": float(np.percentile(a, 95)),
        "sd": float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
        "centred_rms": float(np.sqrt(np.mean(centred**2))),
        "abs_median": float(np.median(np.abs(a))),
        "abs_p95": float(np.percentile(np.abs(a), 95)),
        "abs_max": float(np.max(np.abs(a))),
        "max_abs_centred": float(np.max(np.abs(centred))),
    }
    if floor:
        out["sd_over_floor"] = out["sd"] / float(floor)
        out["centred_rms_over_floor"] = out["centred_rms"] / float(floor)
        out["abs_max_over_floor"] = out["abs_max"] / float(floor)
        out["abs_p95_over_floor"] = out["abs_p95"] / float(floor)
    return out


# ---------------------------------------------------------------------------
# single points
# ---------------------------------------------------------------------------


def single_points(name: str = MOLECULE) -> Dict[str, Any]:
    """Zeroed GAFF2 single points at both committed geometries.

    Reuses ``emm_reproduction._build_systems`` rather than re-deriving the
    zeroing sets, so the index/type/default systems here are provably the same
    three the published reproduction check already validates.

    The restraint force is absent from these systems, which is exactly the
    quantity ``e_mm`` claims to be (``mm.py`` deviation 1: the restraint
    penalty is not part of ``E_MM``).  ``mm_mode="single_point_at_reference"``
    computes ``e_total - e_restraint`` on a system that does carry the
    restraint, which is the same number.
    """
    from openmm import unit

    from benchmarks.ground_truth.emm_reproduction import _build_systems
    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth(name, with_geometries=True)
    sims, counts, info = _build_systems(name)
    n = gt.n_points
    out: Dict[str, np.ndarray] = {}
    for side, key in (("mm", "geom_mm"), ("ref", "geom_ref")):
        stack = np.asarray(gt.geometries[key], dtype=float)
        for mode in sims:
            out[f"{mode}@{side}"] = np.full(n, np.nan)
        for i in range(n):
            pos = stack[i]
            if not np.all(np.isfinite(pos)):
                continue
            for mode, sim in sims.items():
                sim.context.setPositions(pos * 0.1 * unit.nanometer)
                out[f"{mode}@{side}"][i] = (
                    sim.context.getState(getEnergy=True)
                    .getPotentialEnergy()
                    .value_in_unit(unit.kilocalorie_per_mole)
                )
    return {
        "values": out,
        "n_zeroed_terms": counts,
        "driven_quartet_keys": info["driven_quartet_keys"],
        "zero_target_quartet_keys": info["zero_keys"],
        "n_points": n,
    }


# ---------------------------------------------------------------------------
# refits
# ---------------------------------------------------------------------------


def _with_emm(gt, e_mm: np.ndarray):
    """A shallow copy of ``gt`` carrying a substituted ``E_MM`` column."""
    out = copy(gt)
    out.arrays = dict(gt.arrays)
    out.arrays["e_mm"] = np.asarray(e_mm, dtype=float)
    return out


def _describe(res, scored_rmse: float) -> Dict[str, Any]:
    return {
        "rmse_scored_against_ani": float(scored_rmse),
        "rmse_train": float(res.rmse_train),
        "n_columns": int(res.n_params),
        "rank": int(res.rank),
        "rank_deficient": bool(res.rank_deficient),
        "cond": float(res.condition_number),
        "ridge_used": float(res.ridge_used),
        "term_sets": {k: [int(t) for t in v] for k, v in res.term_sets.items()},
        "sum_abs_pk": float(res.sum_abs_pk),
        "max_abs_pk": float(res.max_abs_pk),
        "correction_range": float(res.correction_range),
    }


def shared_fit(gt, sysinfo, side: str, settings=None, **overrides):
    """``gtfit.consistent_full_grid_fit``, but at a chosen geometry side.

    ``consistent_full_grid_fit`` hardcodes ``side="mm"``.  Everything else here
    is its body verbatim: the type-level instance list, the angles measured
    from that side's geometry, and the model surface scored with the
    **exported** parameter sets.  ``side="ref"`` is the
    ``single_point_at_reference`` configuration -- ``E_MM`` and the design
    matrix both at ``geom_ref``.
    """
    from dataclasses import replace

    from parametrizani2.fitting import amber_correction, build_fit_data, fit
    from parametrizani2.types import FitSettings

    from benchmarks.validation import gtfit

    instances = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
    points = gtfit.points_with_instances(
        gt, instances, side=side, include_geometries=True
    )
    table = gtfit.measure_instance_angles(gt, instances, side=side)
    blocks = gtfit.angle_blocks_for(instances, table)

    floor_kw = (
        {
            k: v
            for k, v in gtfit.FLOOR_SETTINGS_OVERRIDES.items()
            if k not in overrides
        }
        if settings is None
        else {}
    )
    base = settings or FitSettings()
    base = replace(
        base, design_mode="shared", angle_source=side, **floor_kw, **overrides
    )
    res = fit(
        build_fit_data(points, gtfit.specs_from_grid(gt), instances, base), base
    )
    model = np.asarray(gt.e_mm, dtype=float) + amber_correction(
        res.parameter_sets, blocks
    )
    return res, float(gt.rmse_against_reference(model))


def nominal_fit(gt, side: str, settings=None, **overrides):
    """``gtfit.full_grid_fit`` in ``nominal`` mode at a chosen geometry side."""
    from benchmarks.validation import gtfit

    return gtfit.full_grid_fit(gt, "nominal", side, settings=settings, **overrides)


def _production_settings():
    """``FitSettings()`` defaults -- greedy term search and the automatic ridge.

    This is the "fitted RMSE" as opposed to the floor: the number a user
    running ``parametrizani2`` would actually get on this grid.
    """
    from parametrizani2.types import FitSettings

    return FitSettings()


def floors(sp: Dict[str, Any]) -> Dict[str, Any]:
    """Every floor and fitted RMSE, for each definition of ``E_MM``."""
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation import gtfit
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only(MOLECULE)
    if sysinfo is None:
        raise RuntimeError(
            "butane's cached topology is not in this checkout "
            "(benchmarks/ground_truth/work/butane/topology.json); build it "
            "with benchmarks/ground_truth/ship_topology.py"
        )
    vals = sp["values"]

    gt_idx = load_ground_truth(MOLECULE, with_geometries=True)
    gt_type = load_ground_truth(MOLECULE, zeroing="type", with_geometries=True)

    shared_cases = {
        # (i) + (ii) both present: what is published today
        "published_relaxed_typelevel_sidecar": (gt_type, "mm"),
        # (i) removed, (ii) kept: relaxed, but E_MM reproducible at a shipped
        # geometry.  Isolates the sidecar artefact from the mm_mode trade.
        "relaxed_single_point_at_geom_mm": (_with_emm(gt_type, vals["type@mm"]), "mm"),
        # (i) + (ii) both removed: mm_mode="single_point_at_reference"
        "single_point_at_reference": (_with_emm(gt_type, vals["type@ref"]), "ref"),
    }

    out: Dict[str, Any] = {"shared": {}, "nominal": {}}
    for label, (gt, side) in shared_cases.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_f, rmse_f = shared_fit(gt, sysinfo, side)
            res_p, rmse_p = shared_fit(
                gt, sysinfo, side, settings=_production_settings()
            )
        out["shared"][label] = {
            "geometry_side": side,
            "basis_minimum": _describe(res_f, rmse_f),
            "production_fit": _describe(res_p, rmse_p),
        }
    out["n_type_instances"] = len(
        gtfit.instances_on_zeroed_type_bonds(gt_type, sysinfo)
    )

    nominal_cases = {
        "published_index_at_geom_mm": (gt_idx, "mm"),
        "index_single_point_at_geom_mm": (_with_emm(gt_idx, vals["index@mm"]), "mm"),
        "index_single_point_at_reference": (
            _with_emm(gt_idx, vals["index@ref"]),
            "ref",
        ),
        "typelevel_sidecar_at_geom_mm": (gt_type, "mm"),
        "typelevel_single_point_at_reference": (
            _with_emm(gt_type, vals["type@ref"]),
            "ref",
        ),
    }
    for label, (gt, side) in nominal_cases.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_f, rmse_f = nominal_fit(gt, side)
            res_p, rmse_p = nominal_fit(gt, side, settings=_production_settings())
        out["nominal"][label] = {
            "geometry_side": side,
            "basis_minimum": _describe(res_f, rmse_f),
            "production_fit": _describe(res_p, rmse_p),
        }

    out["gaff2_baseline_rmse"] = float(gt_idx.gaff2_baseline_rmse())
    out["n_usable_nodes"] = {
        "index": int(gt_idx.mask().sum()),
        "type": int(gt_type.mask().sum()),
    }
    return out


# ---------------------------------------------------------------------------
# the MM side's own hysteresis, at d = 1
# ---------------------------------------------------------------------------


def mm_hysteresis(name: str = MOLECULE) -> Dict[str, Any]:
    """Spread in restrained-minimized ``E_MM`` from four committed starts.

    The ``d = 3`` figure the docstring flags (``E_MM`` p95 2.70) came from a
    **warm-start** drive: reference-degenerate geometries relax to different
    minima on the zeroed-torsion MM surface.  The cheapest honest analogue at
    ``d = 1`` is to re-run the same type-level restrained minimization at every
    node from four starts that are already on disk:

    ``self``       ``geom_mm[i]`` -- the grid's own converged minimum; it must
                   return its own energy, so it is the control;
    ``ref``        ``geom_ref[i]`` -- a genuinely independent start (the ANI
                   minimum at the same node);
    ``prev``/``next``
                   ``geom_mm[i-1]`` / ``geom_mm[i+1]`` -- one warm-start step
                   of 10 deg in each direction, which is the mechanism under
                   suspicion.

    ``spread`` is ``max - min`` over the starts that reached the target.  No
    new chemistry and no ANI-2x: 4 x 36 OpenMM minimizations.
    """
    from parametrizani2.topology import measure_dihedrals
    from parametrizani2.types import wrap_deg

    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.ground_truth.type_level_emm import ANGLE_TOL_DEG, _Minimizer

    gt = load_ground_truth(name, zeroing="type", with_geometries=True)
    targets = np.asarray(gt.arrays["target"], dtype=float)
    gmm = np.asarray(gt.geometries["geom_mm"], dtype=float)
    gref = np.asarray(gt.geometries["geom_ref"], dtype=float)
    sidecar = np.asarray(gt.arrays["e_mm"], dtype=float)
    n = gt.n_points
    mz = _Minimizer(name)

    labels = ("self", "ref", "prev", "next")
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for i in range(n):
        starts = {
            "self": gmm[i],
            "ref": gref[i],
            "prev": gmm[(i - 1) % n],
            "next": gmm[(i + 1) % n],
        }
        energies: Dict[str, Optional[float]] = {}
        errs: Dict[str, Optional[float]] = {}
        for lab in labels:
            try:
                e, _pen, pos = mz.minimize(tuple(targets[i]), starts[lab])
            except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
                energies[lab] = None
                errs[lab] = None
                logger.error("node %d start %s: %s", i, lab, exc)
                continue
            ang = measure_dihedrals(pos, list(mz.dihedrals))
            err = float(
                np.max(np.abs(wrap_deg(np.asarray(ang) - np.asarray(targets[i]))))
            )
            errs[lab] = err
            energies[lab] = (
                float(e) if math.isfinite(e) and err <= ANGLE_TOL_DEG else None
            )
        good = [v for v in energies.values() if v is not None]
        rows.append(
            {
                "index": i,
                "target": [float(x) for x in targets[i]],
                "e_mm": {k: energies[k] for k in labels},
                "angle_error_deg": {k: errs[k] for k in labels},
                "n_ok": len(good),
                "spread": float(max(good) - min(good)) if len(good) > 1 else None,
                "self_minus_best": (
                    float(energies["self"] - min(good))
                    if energies["self"] is not None and good
                    else None
                ),
                "sidecar_minus_self": (
                    float(sidecar[i] - energies["self"])
                    if energies["self"] is not None
                    else None
                ),
            }
        )
    return {
        "molecule": name,
        "d": int(gt.d),
        "n_nodes": int(n),
        "n_starts": len(labels),
        "start_labels": list(labels),
        "zeroing": "atom_types",
        "wall_time_s": float(time.time() - t0),
        "distributions": {
            "spread": _stats([r["spread"] for r in rows if r["spread"] is not None]),
            "self_minus_best_branch": _stats(
                [r["self_minus_best"] for r in rows if r["self_minus_best"] is not None]
            ),
            "sidecar_minus_self_restart": _stats(
                [r["sidecar_minus_self"] for r in rows if r["sidecar_minus_self"] is not None]
            ),
        },
        "n_nodes_all_starts_ok": int(sum(1 for r in rows if r["n_ok"] == len(labels))),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# the d = 1 v1 regression
# ---------------------------------------------------------------------------


def v1_regression() -> Dict[str, Any]:
    """Re-run the ``d = 1`` v1 regression and diff it against the published JSON.

    Butane is the ``d = 1`` molecule, so this is the one grid where the
    project's strongest claim -- ``d = 1`` reproduces ParametrizANI v1 to
    1e-6 -- could be put at risk by anything done here.  It is re-run and
    compared element by element with ``reports/data/v1_regression.json``
    rather than asserted.
    """
    from benchmarks.validation.v1_regression import (
        compare_case,
        load_cases,
        phase_convention_report,
    )

    cases = load_cases()
    if not cases:
        return {"status": "skipped", "reason": "no d=1 reference data in checkout"}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fresh = [
            compare_case(name, case, int(case.get("max_terms", 6)))
            for name, case in cases.items()
        ]
        pc = phase_convention_report(cases[list(cases)[0]]["angles"])

    worst = 0.0
    for res in fresh:
        for v in res["deltas"].values():
            if isinstance(v, float):
                worst = max(worst, v)

    frozen_path = os.path.join(REPO, "reports", "data", "v1_regression.json")
    diff: Dict[str, Any] = {}
    frozen_worst = None
    if os.path.exists(frozen_path):
        with open(frozen_path) as fh:
            frozen = json.load(fh)
        frozen_worst = frozen.get("worst_delta_overall")
        by_name = {c["case"]: c for c in frozen["cases"]}
        for res in fresh:
            old = by_name.get(res["case"])
            if old is None:
                diff[res["case"]] = {"status": "not in the frozen record"}
                continue
            diff[res["case"]] = {
                "best_rmse_now": res["independent"]["best_rmse"],
                "best_rmse_frozen": old["independent"]["best_rmse"],
                "best_rmse_abs_change": abs(
                    res["independent"]["best_rmse"] - old["independent"]["best_rmse"]
                ),
                "max_abs_coeff_change": float(
                    np.max(
                        np.abs(
                            np.asarray(res["independent"]["best_coeffs"], float)
                            - np.asarray(old["independent"]["best_coeffs"], float)
                        )
                    )
                ),
                "max_abs_per_run_rmse_change": float(
                    np.max(
                        np.abs(
                            np.asarray(res["independent"]["all_rmse"], float)
                            - np.asarray(old["independent"]["all_rmse"], float)
                        )
                    )
                ),
                "pani2_vs_independent_now": res["deltas"].get("pani2_rmse"),
            }
    return {
        "status": "run",
        "tolerance": 1e-6,
        "worst_delta_overall_now": worst,
        "worst_delta_overall_frozen": frozen_worst,
        "passes": bool(worst <= 1e-6),
        "phase_convention": pc,
        "vs_frozen": diff,
        "cases": fresh,
        "frozen_path": os.path.relpath(frozen_path, REPO),
    }


# ---------------------------------------------------------------------------
# the whole measurement
# ---------------------------------------------------------------------------


def measure(with_hysteresis: bool = True, with_v1: bool = True) -> Dict[str, Any]:
    """Every number this script exists to produce."""
    from parametrizani2.types import wrap_deg

    from benchmarks.ground_truth.loader import load_ground_truth

    sp = single_points(MOLECULE)
    vals = sp["values"]

    gt_idx = load_ground_truth(MOLECULE, with_geometries=True)
    gt_type = load_ground_truth(MOLECULE, zeroing="type")
    stored_idx = np.asarray(gt_idx.arrays["e_mm"], dtype=float)
    stored_type = np.asarray(gt_type.arrays["e_mm"], dtype=float)
    m = gt_idx.mask() & gt_type.mask()

    out: Dict[str, Any] = {
        "generated_by": "benchmarks/validation/mm_mode_butane.py",
        "molecule": MOLECULE,
        "mm_mode_default_unchanged": "relaxed",
        "published_floor_basis_minimum": PUBLISHED_FLOOR,
        "superseded_floor_greedy_stored_order": SUPERSEDED_FLOOR,
        "auditor": {
            "source": "audit/findings_A.md section 4.3, butane row",
            "quantity": "stored e_mm (type-level sidecar) minus force-field "
            "single point at geom_mm",
            "sd": AUDITOR_SD,
            "max_dev": AUDITOR_MAX_DEV,
            "ratio_quoted": 5.4,
            "ratio_quoted_against_floor": SUPERSEDED_FLOOR,
        },
        "n_zeroed_terms": sp["n_zeroed_terms"],
        "zero_target_quartet_keys": sp["zero_target_quartet_keys"],
        "n_usable_nodes": int(m.sum()),
        "n_nodes": int(sp["n_points"]),
    }

    # --- reproduction controls: the harness itself -------------------------
    out["reproduction"] = {
        "index_single_point_at_geom_mm_minus_stored_index_e_mm": _stats(
            (vals["index@mm"] - stored_idx)[m], floor=0.0
        ),
        "type_single_point_at_geom_mm_minus_sidecar_type_e_mm": _stats(
            (vals["type@mm"] - stored_type)[m], floor=0.0
        ),
        "note": "the first must be ~0 (geom_mm IS the index-level restrained "
        "minimum, to float32 coordinate precision); the second is "
        "inconsistency (i), the sidecar's unshipped re-minimisation, and is "
        "the auditor's A-P1 quantity with the sign flipped",
    }

    # --- the three inconsistencies ----------------------------------------
    incon: Dict[str, Any] = {}

    incon["i_sidecar_reminimisation"] = {
        "definition": "sidecar type-level e_mm  -  type-level single point at "
        "geom_mm (the geometry the design matrix uses)",
        "controlled_by_mm_mode": False,
        "stats": _stats((stored_type - vals["type@mm"])[m]),
    }
    incon["ii_relaxed_vs_reference_geometry"] = {
        "definition": "type-level single point at geom_ref  -  type-level "
        "single point at geom_mm.  Centred: the target error "
        "mm_mode='single_point_at_reference' would remove.  Uncentred: the MM "
        "strain it would add.",
        "controlled_by_mm_mode": True,
        "stats": _stats((vals["type@ref"] - vals["type@mm"])[m]),
    }
    incon["ii_index_level_variant"] = {
        "definition": "same, on the index-level zeroed system (the surface the "
        "nominal floor publishes)",
        "controlled_by_mm_mode": True,
        "stats": _stats((vals["index@ref"] - vals["index@mm"])[m]),
    }
    incon["ii_vs_published_emm"] = {
        "definition": "type-level single point at geom_ref  -  the sidecar "
        "e_mm the published floor actually uses.  The full change to the "
        "target surface, (i) and (ii) at once.",
        "controlled_by_mm_mode": True,
        "stats": _stats((vals["type@ref"] - stored_type)[m]),
    }
    incon["iii_index_vs_type_zeroing"] = {
        "definition": "index-level minus type-level single point, both at "
        "geom_mm (already published, quoted for ranking)",
        "controlled_by_mm_mode": False,
        "stats": _stats((vals["index@mm"] - vals["type@mm"])[m]),
    }

    strain_type = (vals["type@ref"] - vals["type@mm"])[m]
    strain_idx = (vals["index@ref"] - vals["index@mm"])[m]
    incon["mm_strain_above_the_minimum"] = {
        "definition": "how far E_MM sits above its own restrained MM minimum "
        "when evaluated at the reference geometry, per node",
        "type_level": _stats(strain_type),
        "index_level": _stats(strain_idx),
        "n_nodes_below_the_minimum": int(np.sum(strain_type < 0)),
        "note": "a value below zero would mean geom_ref is a lower point of "
        "the zeroed MM surface than the restrained minimum found at that node, "
        "i.e. the MM minimization did not reach the global restrained minimum",
    }

    # the geometric displacement that produces all of it
    disp = np.asarray(gt_idx.geometries["geom_ref"], dtype=float) - np.asarray(
        gt_idx.geometries["geom_mm"], dtype=float
    )
    incon["geometry_displacement"] = {
        "driven_angle_ref_minus_mm_deg": _stats(
            wrap_deg(
                np.asarray(gt_idx.arrays["angles_ref"], dtype=float)
                - np.asarray(gt_idx.arrays["angles_mm"], dtype=float)
            )[m].ravel(),
            floor=0.0,
        ),
        "instance_angle_ref_minus_mm_deg": _stats(
            wrap_deg(
                np.asarray(gt_idx.arrays["angles_instances_ref"], dtype=float)
                - np.asarray(gt_idx.arrays["angles_instances_mm"], dtype=float)
            )[m].ravel(),
            floor=0.0,
        ),
        "rms_cartesian_displacement_angstrom": _stats(
            np.sqrt(np.mean(np.sum(disp**2, axis=2), axis=1))[m], floor=0.0
        ),
    }
    out["inconsistency_and_strain"] = incon

    # the raw per-node table, so nothing has to be taken on trust
    out["per_node"] = {
        "target": np.asarray(gt_idx.arrays["target"], dtype=float)[:, 0].tolist(),
        "e_ref": np.asarray(gt_idx.arrays["e_ref"], dtype=float).tolist(),
        "stored_e_mm_index": stored_idx.tolist(),
        "sidecar_e_mm_type": stored_type.tolist(),
        **{k: v.tolist() for k, v in vals.items()},
    }

    out["floors"] = floors(sp)
    if with_hysteresis:
        out["mm_hysteresis"] = mm_hysteresis(MOLECULE)
    if with_v1:
        out["v1_regression"] = v1_regression()
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-hysteresis", action="store_true")
    ap.add_argument("--no-v1", action="store_true")
    ap.add_argument(
        "--out",
        default=os.path.join(REPO, "reports", "data", "mm_mode_butane.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    data = measure(with_hysteresis=not args.no_hysteresis, with_v1=not args.no_v1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(data, fh, indent=2, default=str)
    logger.info("wrote %s", os.path.relpath(args.out, REPO))

    inc = data["inconsistency_and_strain"]
    logger.info(
        "(i)   sidecar re-minimisation: sd %.4f  max |%.4f|  (auditor sd %.4f, "
        "max dev %.4f)",
        inc["i_sidecar_reminimisation"]["stats"]["sd"],
        inc["i_sidecar_reminimisation"]["stats"]["abs_max"],
        AUDITOR_SD,
        AUDITOR_MAX_DEV,
    )
    logger.info(
        "(ii)  relaxed vs reference   : sd %.4f  centred RMS %.4f  "
        "median %+.4f  p95 %.4f  max %.4f",
        inc["ii_relaxed_vs_reference_geometry"]["stats"]["sd"],
        inc["ii_relaxed_vs_reference_geometry"]["stats"]["centred_rms"],
        inc["ii_relaxed_vs_reference_geometry"]["stats"]["median"],
        inc["ii_relaxed_vs_reference_geometry"]["stats"]["p95"],
        inc["ii_relaxed_vs_reference_geometry"]["stats"]["max"],
    )
    logger.info(
        "(iii) index vs type zeroing  : sd %.4f  centred RMS %.4f",
        inc["iii_index_vs_type_zeroing"]["stats"]["sd"],
        inc["iii_index_vs_type_zeroing"]["stats"]["centred_rms"],
    )
    for mode in ("shared", "nominal"):
        for label, row in data["floors"][mode].items():
            logger.info(
                "%-8s %-40s floor %.6f  cond %.3e  production %.6f",
                mode,
                label,
                row["basis_minimum"]["rmse_scored_against_ani"],
                row["basis_minimum"]["cond"],
                row["production_fit"]["rmse_scored_against_ani"],
            )
    if "mm_hysteresis" in data:
        h = data["mm_hysteresis"]["distributions"]["spread"]
        logger.info(
            "MM hysteresis (d=1, 4 starts): median %.4f  p95 %.4f  max %.4f",
            h["median"],
            h["p95"],
            h["max"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
