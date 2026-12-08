#!/usr/bin/env python
"""Measure what ``mm_mode`` actually trades -- butane, then butanol (A-P1).

    OMP_NUM_THREADS=1 python benchmarks/validation/mm_mode_butane.py
    OMP_NUM_THREADS=1 python benchmarks/validation/mm_mode_butane.py \
        --molecule butanol

**One harness, two molecules.**  This file was written for butane (``d = 1``,
36 nodes) and is now parameterised by molecule rather than copied, because this
project already carries defects traceable to two implementations of one
quantity.  Everything molecule-specific lives in :data:`MOLECULES`; the butane
entry point, its output path and every number it writes are unchanged, which is
asserted by re-running it and diffing ``reports/data/mm_mode_butane.json``
element by element.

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
is the cheapest grid and was measured first so the owner could decide on data.
Butanol (``d = 2``, 576 nodes) is the test butane could not be: its floor is
50x larger, so the same *ratio* there is a chemically meaningful absolute
number; the sidecar artefact (i) is largest on it; it has a non-driven rotamer,
so the MM side can switch branch between adjacent nodes, which is the one
mechanism that can make the strain *un*absorbable; and it is the grid whose
exported ``shared`` field destroys the molecule in 20 fs, so it is the only one
that can weigh integrability against the floor.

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
5. ``strain_absorbability`` -- how much of the strain is a smooth function of
   the driven angles, i.e. how much of it the fitted series can swallow by
   writing MM strain into exported torsion parameters.  Least squares of the
   strain on ``{cos,sin}(n phi)``, ``n = 1..6``, additively in each driven
   angle and (for ``d > 1``) with the cross terms as well.
6. ``nondriven_branches`` -- the non-driven rotamers' angles on the committed
   geometries: how often the MM side and the reference side sit on different
   branches, how often the branch jumps between adjacent grid nodes, and the
   strain split by that.  Butane has no non-driven rotamer, so this is empty
   there by construction, and it is the measurement butanol exists to add.
7. ``v1_regression`` -- the ``d = 1`` v1 regression, re-run for the ``d = 1``
   molecule, because butane is that molecule and it is the one grid where the
   project's strongest claim could be at risk.  Skipped for ``d > 1``.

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
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("mm_mode_butane")

@dataclass(frozen=True)
class MoleculeConfig:
    """Everything this measurement needs that is specific to one grid.

    ``published_floor`` is the **basis minimum** of
    ``reports/data/floor_definition.json`` as published between 2026-12-06 (the
    floor redefinition, ``gtfit.FLOOR_SETTINGS_OVERRIDES``) and 2026-12-08 (the
    A-P1 sidecar fix); every ratio in the output is to that number, as audit
    finding A-P1's re-measurement required.

    **These are now historical values and this harness is frozen.**  A-P1 was
    fixed on 2026-12-08 by single-pointing the type-level sidecar at
    ``geom_mm`` (``benchmarks/ground_truth/type_level_emm.py --emm-at
    geom_mm``), which is the change §5 of both fragments recommended.  The
    quantity this harness calls (i) -- the sidecar's re-minimisation
    displacement -- is therefore identically zero now, so **re-running this
    script no longer measures what its record contains**: it would report
    (i) = 0 and compare a surface against itself.  The records
    ``reports/data/mm_mode_{butane,butanol}.json`` are kept as the measurement
    that justified the fix, the floors below are kept as the denominators those
    ratios actually used, and
    ``tests/test_mm_mode_default_is_unchanged.py`` pins both them and the
    post-fix floors so the staleness is explicit.  The current floors are
    butane **0.0038684826653928557** and butanol **0.20243576096284266**
    (``reports/changes/ap1_sidecar.md``).  The recommendation itself -- keep
    ``mm_mode = "relaxed"`` -- is unaffected: it rests on the strain being
    larger than the inconsistency, and neither quantity is a floor.
    ``superseded_floor`` is the greedy search at the stored row order, quoted
    only so a re-measured ratio can be compared with the auditor's, which was
    taken against it.  The ``auditor_*`` fields are that molecule's row of
    ``audit/findings_A.md`` section 4.3.  ``v1_regression`` is true only for
    the ``d = 1`` grid, the only one the v1 claim covers.
    """

    name: str
    published_floor: float
    superseded_floor: float
    auditor_sd: float
    auditor_max_dev: float
    auditor_ratio_quoted: float
    v1_regression: bool


#: The grids this harness has been run on.  Adding one is a table entry.
MOLECULES: Dict[str, "MoleculeConfig"] = {
    "butane": MoleculeConfig(
        name="butane",
        published_floor=0.0041950298910432135,
        superseded_floor=0.00915264529460745,
        # "stored e_mm - force field at geom_mm": sd 0.0494, max dev 0.111
        auditor_sd=0.0494,
        auditor_max_dev=0.111,
        # the auditor's "5.4x more error than the floor it is used to
        # measure", taken against the superseded floor
        auditor_ratio_quoted=5.4,
        v1_regression=True,
    ),
    "butanol": MoleculeConfig(
        name="butanol",
        published_floor=0.20848411962364335,
        superseded_floor=0.2158395093951357,
        # "stored e_mm - force field at geom_mm": sd 0.1260, max dev 0.719
        auditor_sd=0.1260,
        auditor_max_dev=0.719,
        # the auditor's "0.126 against a 0.2158 floor (58%)"
        auditor_ratio_quoted=0.58,
        v1_regression=False,
    ),
}

#: The molecule measured when none is named -- unchanged, so that the command
#: in ``reports/changes/ap1_mm_mode_butane.md`` still means what it did.
MOLECULE = "butane"

#: Butane's constants, kept as module-level names because they were this
#: module's public API before it was parameterised.
PUBLISHED_FLOOR = MOLECULES["butane"].published_floor
SUPERSEDED_FLOOR = MOLECULES["butane"].superseded_floor
AUDITOR_SD = MOLECULES["butane"].auditor_sd
AUDITOR_MAX_DEV = MOLECULES["butane"].auditor_max_dev

#: Periodicities the strain is projected on in :func:`strain_absorbability`:
#: the same ``n = 1..6`` ladder ``FitSettings`` offers the fit, so
#: "absorbable" means absorbable by a basis that is actually available.
ABSORB_N_MAX = 6

#: Two non-driven rotamer angles are the same branch when they agree to better
#: than this.  A rotamer well is ~120 deg wide, so 60 deg separates "the same
#: minimum, relaxed differently" from "a different minimum".
BRANCH_TOL_DEG = 60.0

__all__ = [
    "measure",
    "main",
    "single_points",
    "floors",
    "mm_hysteresis",
    "nondriven_branches",
    "strain_absorbability",
    "shared_fit",
    "nominal_fit",
    "config",
    "MOLECULES",
    "MoleculeConfig",
    "PUBLISHED_FLOOR",
    "SUPERSEDED_FLOOR",
    "AUDITOR_SD",
]


def config(name: str) -> MoleculeConfig:
    """The table entry for ``name``, with a usable error when there is none."""
    try:
        return MOLECULES[name]
    except KeyError:
        raise SystemExit(
            f"no MoleculeConfig for {name!r}; this harness has been run on "
            f"{sorted(MOLECULES)}. Adding a grid means adding its published "
            "floor and its audit/findings_A.md row to MOLECULES, not copying "
            "this file."
        ) from None


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------


def _stats(v: Sequence[float], floor: float) -> Dict[str, Any]:
    """Full distribution of one per-node quantity, plus its ratio to a floor.

    ``floor`` is explicit and has no default: a ratio to the wrong molecule's
    floor would be wrong by a factor of 50 and would look perfectly plausible.
    Pass ``0.0`` for a quantity whose ratio to a floor is meaningless.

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
        # fitting._cancellation_diagnostics' own ratio, not a seventh
        # implementation of it: sum|PK|/IDIVF over the peak-to-peak range of
        # the correction those terms produce.  > 10 is the project's warning
        # threshold and > 100 its "do not run dynamics with this" threshold.
        "cancellation_ratio": float(res.cancellation_ratio),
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


def floors(sp: Dict[str, Any], cfg: MoleculeConfig) -> Dict[str, Any]:
    """Every floor and fitted RMSE, for each definition of ``E_MM``."""
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation import gtfit
    from benchmarks.validation.systems import cached_only

    sysinfo = cached_only(cfg.name)
    if sysinfo is None:
        raise RuntimeError(
            f"{cfg.name}'s cached topology is not in this checkout "
            f"(benchmarks/ground_truth/work/{cfg.name}/topology.json); build "
            "it with benchmarks/ground_truth/ship_topology.py"
        )
    vals = sp["values"]

    gt_idx = load_ground_truth(cfg.name, with_geometries=True)
    gt_type = load_ground_truth(cfg.name, zeroing="type", with_geometries=True)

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
# which nodes are adjacent, and where the non-driven rotamers sit
# ---------------------------------------------------------------------------


def grid_neighbours(gt):
    """``(description, {label: flat indices})`` of each node's grid neighbours.

    The hysteresis section needs "one grid step away", which at ``d = 1`` is
    the flat index plus one and at ``d > 1`` is not: butanol's 576 rows are a
    24 x 24 lattice stored in C order, so the neighbour along the *second*
    dihedral is ``i + 1`` while the neighbour along the first is ``i + 24``,
    and a flat ``i + 1`` at the end of a row is a 345-degree jump in the
    second angle rather than a step.  The layout is derived from the stored
    targets and **verified** to be the C-order ravel of its own axes instead
    of assumed; if it is not, this falls back to the flat neighbour and says
    so in ``is_c_order_ravel_of_its_axes``.

    At ``d = 1`` the labels are ``prev``/``next`` and the indices are
    ``(i -+ 1) % n``, which is exactly what the butane run used.
    """
    t = np.asarray(gt.arrays["target"], dtype=float)
    n, d = t.shape
    axes = [np.unique(t[:, k]) for k in range(d)]
    shape = tuple(int(a.size) for a in axes)
    idx = np.column_stack([np.searchsorted(axes[k], t[:, k]) for k in range(d)])
    c_order = bool(
        int(np.prod(shape)) == n
        and np.array_equal(
            np.ravel_multi_index(tuple(idx.T), shape), np.arange(n)
        )
    )
    offsets = (
        [("prev", (-1,)), ("next", (1,))]
        if d == 1
        else [
            (f"{lab}_d{a + 1}", tuple(s if b == a else 0 for b in range(d)))
            for a in range(d)
            for lab, s in (("prev", -1), ("next", 1))
        ]
    )
    neigh: Dict[str, np.ndarray] = {}
    for lab, off in offsets:
        if c_order:
            shifted = (idx + np.asarray(off)) % np.asarray(shape)
            neigh[lab] = np.ravel_multi_index(tuple(shifted.T), shape)
        else:
            neigh[lab] = (np.arange(n) + int(sum(off))) % n
    info = {
        "shape": list(shape),
        "step_deg": float(gt.meta["grid_step_deg"]),
        "is_c_order_ravel_of_its_axes": c_order,
        "neighbour_offsets": {lab: list(off) for lab, off in offsets},
    }
    return info, neigh


def _nondriven_quartets(gt) -> List[tuple]:
    """The non-driven rotamers the grid's geometry generator presets.

    Butane has none, which is exactly why it cannot show branch switching;
    butanol has one, the hydroxyl ``C-C-O-H``.
    """
    rot = gt.meta.get("geometry", {}).get("nondriven_rotamers", []) or []
    return [tuple(int(i) for i in q) for q in rot]


def nondriven_branches(cfg: MoleculeConfig, strain: np.ndarray) -> Dict[str, Any]:
    """Where the non-driven rotamers sit on the committed geometries.

    This is the mechanism butane structurally cannot exhibit
    (``n_nondriven_rotamers: 0``) and the reason its result may not
    generalise.  With a soft non-driven coordinate present, two things can
    happen that change the ``mm_mode`` trade:

    * the MM side and the reference side can relax to **different** branches
      of that rotamer at the same node, so the strain at that node is not a
      small displacement but a different conformer;
    * the branch can **switch between adjacent nodes**, and a quantity that
      jumps between adjacent nodes is not a smooth function of the driven
      angles, so the fitted series cannot absorb it into its torsion
      parameters the way butane's 87%-smooth strain was absorbed.

    Both are counted here from committed geometries only -- no minimization,
    no ANI-2x -- and the strain is reported split by the first of them.
    """
    from parametrizani2.topology import measure_dihedrals
    from parametrizani2.types import wrap_deg

    from benchmarks.ground_truth.loader import load_ground_truth

    gt = load_ground_truth(cfg.name, with_geometries=True)
    quartets = _nondriven_quartets(gt)
    info, neigh = grid_neighbours(gt)
    out: Dict[str, Any] = {
        "molecule": cfg.name,
        "d": int(gt.d),
        "grid": info,
        "nondriven_rotamers": [list(q) for q in quartets],
        "n_nondriven_rotamers": len(quartets),
        "branch_tol_deg": BRANCH_TOL_DEG,
    }
    if not quartets:
        out["note"] = (
            "no non-driven rotamer: this grid cannot switch branch, so every "
            "number below is structurally absent rather than measured small"
        )
        return out

    m = gt.mask()
    angles: Dict[str, np.ndarray] = {}
    for side, key in (("mm", "geom_mm"), ("ref", "geom_ref")):
        stack = np.asarray(gt.geometries[key], dtype=float)
        tab = np.full((gt.n_points, len(quartets)), np.nan)
        for i in range(gt.n_points):
            if m[i] and np.all(np.isfinite(stack[i])):
                tab[i] = measure_dihedrals(np.asarray(stack[i], float), quartets)
        angles[side] = tab

    # (a) the two sides on different branches at the same node
    gap = wrap_deg(angles["ref"] - angles["mm"])
    mismatch = np.any(np.abs(gap) > BRANCH_TOL_DEG, axis=1) & m
    out["ref_vs_mm"] = {
        "definition": "non-driven rotamer angle at geom_ref minus at geom_mm, "
        "per node; |value| > branch_tol_deg means the two sides relaxed to "
        "different branches of that rotamer",
        "angle_gap_deg": _stats(np.abs(gap[m].ravel()), floor=0.0),
        "n_nodes_on_different_branches": int(mismatch.sum()),
        "fraction_on_different_branches": float(mismatch.sum() / max(1, int(m.sum()))),
    }

    # (b) the branch switching between adjacent nodes
    jumps: Dict[str, Any] = {}
    for side in ("mm", "ref"):
        per_label = {}
        for lab, nb in neigh.items():
            step = wrap_deg(angles[side] - angles[side][nb])
            ok = m & m[nb]
            big = np.any(np.abs(step) > BRANCH_TOL_DEG, axis=1) & ok
            per_label[lab] = {
                "n_adjacent_pairs": int(ok.sum()),
                "n_branch_switches": int(big.sum()),
                "max_abs_step_deg": float(np.nanmax(np.abs(step[ok]))) if ok.any() else None,
            }
        jumps[side] = per_label
    out["adjacent_node_branch_switches"] = {
        "definition": "pairs of grid-adjacent nodes whose non-driven rotamer "
        "differs by more than branch_tol_deg.  Counted once per direction, so "
        "prev and next each see the same switch from one side.",
        "per_side": jumps,
    }

    # (c) what the strain looks like, split by (a)
    s = np.asarray(strain, dtype=float)
    out["strain_split_by_branch_mismatch"] = {
        "definition": "the type-level MM strain (single point at geom_ref "
        "minus the restrained MM minimum), split by whether the two sides sit "
        "on the same branch of the non-driven rotamer",
        "same_branch": _stats(s[m & ~mismatch], floor=cfg.published_floor),
        "different_branch": _stats(s[m & mismatch], floor=cfg.published_floor),
    }
    out["per_node"] = {
        "nondriven_deg_mm": angles["mm"].tolist(),
        "nondriven_deg_ref": angles["ref"].tolist(),
        "different_branch": mismatch.tolist(),
    }
    return out


# ---------------------------------------------------------------------------
# how much of the strain the series can absorb
# ---------------------------------------------------------------------------


def _series_columns(angles_deg: np.ndarray, n_max: int, cross: bool) -> np.ndarray:
    """``{1} u {cos,sin}(n phi_k)`` for ``n = 1..n_max``, over ``d`` angles.

    ``cross=False`` is the **additive** series -- a sum of one-angle cosine
    terms, which is exactly the functional form an AMBER torsion correction
    has, and the form butane's 87% figure was computed in.  ``cross=True``
    takes the full tensor product, which is a much richer basis than any
    force field can export; it is measured only as a diagnostic, because if
    even *that* cannot absorb the strain then the strain is not a smooth
    function of the driven angles at all.
    """
    a = np.asarray(angles_deg, dtype=float)
    per_axis = []
    for k in range(a.shape[1]):
        phi = np.radians(a[:, k])
        cols = [np.ones(a.shape[0])]
        for n in range(1, n_max + 1):
            cols.append(np.cos(n * phi))
            cols.append(np.sin(n * phi))
        per_axis.append(np.column_stack(cols))
    if not cross:
        out = [per_axis[0]]
        for block in per_axis[1:]:
            out.append(block[:, 1:])  # one constant column is enough
        return np.column_stack(out)
    design = per_axis[0]
    for block in per_axis[1:]:
        design = np.einsum("ij,ik->ijk", design, block).reshape(a.shape[0], -1)
    return design


def _project(values: np.ndarray, design: np.ndarray) -> Dict[str, Any]:
    """Least-squares residual of ``values`` on ``design``."""
    beta, *_ = np.linalg.lstsq(design, values, rcond=None)
    resid = values - design @ beta
    rms = float(np.sqrt(np.mean(resid**2)))
    centred = values - np.mean(values)
    base = float(np.sqrt(np.mean(centred**2)))
    return {
        "n_columns": int(design.shape[1]),
        "residual_rms": rms,
        "residual_max_abs": float(np.max(np.abs(resid))),
        "absorbed_fraction_of_rms": float(1.0 - rms / base) if base else float("nan"),
        "absorbed_fraction_of_variance": (
            float(1.0 - (rms / base) ** 2) if base else float("nan")
        ),
    }


def strain_absorbability(
    cfg: MoleculeConfig, strain: np.ndarray, gt, n_max: int = ABSORB_N_MAX
) -> Dict[str, Any]:
    """How much of the MM strain the fitted torsion series can swallow.

    The floor does not degrade by the size of the strain, it degrades by the
    size of the part of the strain the series **cannot** represent: anything
    that is a smooth periodic function of the driven angles gets written into
    the exported torsion parameters instead, where it is not torsional
    physics but where it does not show up in the RMSE either.  On butane 87%
    of the strain was absorbable that way, which is why a 0.093 centred-RMS
    strain cost the floor only 0.0057.  That is the number this function
    exists to re-measure on a grid that can switch branch.
    """
    # the strain is NaN wherever either zeroing level lost a node, and a NaN
    # in a least-squares target silently poisons every coefficient
    m = gt.mask() & np.isfinite(np.asarray(strain, dtype=float))
    s = np.asarray(strain, dtype=float)[m]
    sources = {
        "target": np.asarray(gt.arrays["target"], dtype=float)[m],
        "angles_mm": np.asarray(gt.arrays["angles_mm"], dtype=float)[m],
        "angles_ref": np.asarray(gt.arrays["angles_ref"], dtype=float)[m],
    }
    out: Dict[str, Any] = {
        "n_max": int(n_max),
        "n_nodes": int(m.sum()),
        "strain_centred_rms": float(np.sqrt(np.mean((s - np.mean(s)) ** 2))),
        "projections": {},
    }
    for src, ang in sources.items():
        if not np.all(np.isfinite(ang)):
            continue
        out["projections"][f"{src}/additive"] = _project(
            s, _series_columns(ang, n_max, cross=False)
        )
        if ang.shape[1] > 1:
            out["projections"][f"{src}/with_cross_terms"] = _project(
                s, _series_columns(ang, n_max, cross=True)
            )
    return out


# ---------------------------------------------------------------------------
# the MM side's own hysteresis
# ---------------------------------------------------------------------------


def mm_hysteresis(cfg: MoleculeConfig) -> Dict[str, Any]:
    """Spread in restrained-minimized ``E_MM`` from the committed starts.

    The ``d = 3`` figure the docstring flags (``E_MM`` p95 2.70) came from a
    **warm-start** drive: reference-degenerate geometries relax to different
    minima on the zeroed-torsion MM surface.  The cheapest honest analogue is
    to re-run the same type-level restrained minimization at every node from
    starts that are already on disk:

    ``self``       ``geom_mm[i]`` -- the grid's own converged minimum; it must
                   return its own energy, so it is the control;
    ``ref``        ``geom_ref[i]`` -- a genuinely independent start (the ANI
                   minimum at the same node);
    ``prev``/``next``
                   ``geom_mm`` at one grid step in each direction **along each
                   driven dihedral** (:func:`grid_neighbours`), which is the
                   warm-start mechanism under suspicion.  At ``d = 1`` that is
                   two starts and the labels are ``prev``/``next``; at
                   ``d = 2`` it is four, labelled by axis.

    ``spread`` is ``max - min`` over the starts that reached the target.  The
    non-driven rotamer each start landed on is recorded too, so a spread can
    be attributed to branch switching rather than to solver noise.  No new
    chemistry and no ANI-2x: ``n_starts x n_nodes`` OpenMM minimizations.
    """
    from parametrizani2.topology import measure_dihedrals
    from parametrizani2.types import wrap_deg

    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.ground_truth.type_level_emm import ANGLE_TOL_DEG, _Minimizer

    gt = load_ground_truth(cfg.name, zeroing="type", with_geometries=True)
    targets = np.asarray(gt.arrays["target"], dtype=float)
    gmm = np.asarray(gt.geometries["geom_mm"], dtype=float)
    gref = np.asarray(gt.geometries["geom_ref"], dtype=float)
    sidecar = np.asarray(gt.arrays["e_mm"], dtype=float)
    n = gt.n_points
    mz = _Minimizer(cfg.name)

    grid_info, neigh = grid_neighbours(gt)
    nondriven = _nondriven_quartets(gt)
    labels = ("self", "ref") + tuple(neigh)
    rows: List[Dict[str, Any]] = []
    t0 = time.time()
    for i in range(n):
        starts = {"self": gmm[i], "ref": gref[i]}
        for lab, nb in neigh.items():
            starts[lab] = gmm[int(nb[i])]
        energies: Dict[str, Optional[float]] = {}
        errs: Dict[str, Optional[float]] = {}
        branch: Dict[str, Optional[List[float]]] = {}
        for lab in labels:
            try:
                e, _pen, pos = mz.minimize(tuple(targets[i]), starts[lab])
            except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
                energies[lab] = None
                errs[lab] = None
                branch[lab] = None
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
            branch[lab] = (
                [float(x) for x in measure_dihedrals(pos, nondriven)]
                if nondriven
                else []
            )
        good = [v for v in energies.values() if v is not None]
        landed = [branch[k] for k in labels if energies[k] is not None and branch[k]]
        n_branches = None
        if landed:
            seen: List[List[float]] = []
            for cand in landed:
                if not any(
                    np.all(
                        np.abs(wrap_deg(np.asarray(cand) - np.asarray(s)))
                        <= BRANCH_TOL_DEG
                    )
                    for s in seen
                ):
                    seen.append(cand)
            n_branches = len(seen)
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
                "nondriven_deg": branch,
                "n_branches_reached": n_branches,
            }
        )
    floor = cfg.published_floor
    multi = [
        r["spread"]
        for r in rows
        if r["spread"] is not None and (r["n_branches_reached"] or 0) > 1
    ]
    single = [
        r["spread"]
        for r in rows
        if r["spread"] is not None and (r["n_branches_reached"] or 0) == 1
    ]
    return {
        "molecule": cfg.name,
        "d": int(gt.d),
        "n_nodes": int(n),
        "n_starts": len(labels),
        "start_labels": list(labels),
        "zeroing": "atom_types",
        "grid": grid_info,
        "nondriven_rotamers": [list(q) for q in nondriven],
        "wall_time_s": float(time.time() - t0),
        "distributions": {
            "spread": _stats(
                [r["spread"] for r in rows if r["spread"] is not None], floor=floor
            ),
            "self_minus_best_branch": _stats(
                [r["self_minus_best"] for r in rows if r["self_minus_best"] is not None],
                floor=floor,
            ),
            "sidecar_minus_self_restart": _stats(
                [r["sidecar_minus_self"] for r in rows if r["sidecar_minus_self"] is not None],
                floor=floor,
            ),
            "spread_where_all_starts_same_branch": _stats(single, floor=floor),
            "spread_where_starts_reached_different_branches": _stats(
                multi, floor=floor
            ),
        },
        "n_nodes_all_starts_ok": int(sum(1 for r in rows if r["n_ok"] == len(labels))),
        "n_nodes_starts_reached_different_branches": len(multi),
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


def measure(
    name: str = MOLECULE, with_hysteresis: bool = True, with_v1: bool = True
) -> Dict[str, Any]:
    """Every number this script exists to produce, for one molecule."""
    from parametrizani2.types import wrap_deg

    from benchmarks.ground_truth.loader import load_ground_truth

    cfg = config(name)
    sp = single_points(cfg.name)
    vals = sp["values"]

    gt_idx = load_ground_truth(cfg.name, with_geometries=True)
    gt_type = load_ground_truth(cfg.name, zeroing="type")
    stored_idx = np.asarray(gt_idx.arrays["e_mm"], dtype=float)
    stored_type = np.asarray(gt_type.arrays["e_mm"], dtype=float)
    m = gt_idx.mask() & gt_type.mask()

    out: Dict[str, Any] = {
        "generated_by": "benchmarks/validation/mm_mode_butane.py",
        "molecule": cfg.name,
        "mm_mode_default_unchanged": "relaxed",
        "published_floor_basis_minimum": cfg.published_floor,
        "superseded_floor_greedy_stored_order": cfg.superseded_floor,
        "auditor": {
            "source": f"audit/findings_A.md section 4.3, {cfg.name} row",
            "quantity": "stored e_mm (type-level sidecar) minus force-field "
            "single point at geom_mm",
            "sd": cfg.auditor_sd,
            "max_dev": cfg.auditor_max_dev,
            "ratio_quoted": cfg.auditor_ratio_quoted,
            "ratio_quoted_against_floor": cfg.superseded_floor,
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
        "stats": _stats((stored_type - vals["type@mm"])[m], floor=cfg.published_floor),
    }
    incon["ii_relaxed_vs_reference_geometry"] = {
        "definition": "type-level single point at geom_ref  -  type-level "
        "single point at geom_mm.  Centred: the target error "
        "mm_mode='single_point_at_reference' would remove.  Uncentred: the MM "
        "strain it would add.",
        "controlled_by_mm_mode": True,
        "stats": _stats(
            (vals["type@ref"] - vals["type@mm"])[m], floor=cfg.published_floor
        ),
    }
    incon["ii_index_level_variant"] = {
        "definition": "same, on the index-level zeroed system (the surface the "
        "nominal floor publishes)",
        "controlled_by_mm_mode": True,
        "stats": _stats(
            (vals["index@ref"] - vals["index@mm"])[m], floor=cfg.published_floor
        ),
    }
    incon["ii_vs_published_emm"] = {
        "definition": "type-level single point at geom_ref  -  the sidecar "
        "e_mm the published floor actually uses.  The full change to the "
        "target surface, (i) and (ii) at once.",
        "controlled_by_mm_mode": True,
        "stats": _stats((vals["type@ref"] - stored_type)[m], floor=cfg.published_floor),
    }
    incon["iii_index_vs_type_zeroing"] = {
        "definition": "index-level minus type-level single point, both at "
        "geom_mm (already published, quoted for ranking)",
        "controlled_by_mm_mode": False,
        "stats": _stats(
            (vals["index@mm"] - vals["type@mm"])[m], floor=cfg.published_floor
        ),
    }

    strain_type = (vals["type@ref"] - vals["type@mm"])[m]
    strain_idx = (vals["index@ref"] - vals["index@mm"])[m]
    incon["mm_strain_above_the_minimum"] = {
        "definition": "how far E_MM sits above its own restrained MM minimum "
        "when evaluated at the reference geometry, per node",
        "type_level": _stats(strain_type, floor=cfg.published_floor),
        "index_level": _stats(strain_idx, floor=cfg.published_floor),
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

    out["floors"] = floors(sp, cfg)

    # how much of the strain the series can absorb, and the mechanism that
    # decides it: a branch that switches between adjacent nodes is not a
    # smooth function of the driven angles, so it cannot be absorbed
    full_strain = np.full(gt_idx.n_points, np.nan)
    full_strain[m] = strain_type
    out["strain_absorbability"] = strain_absorbability(cfg, full_strain, gt_idx)
    out["nondriven_branches"] = nondriven_branches(cfg, full_strain)

    if with_hysteresis:
        out["mm_hysteresis"] = mm_hysteresis(cfg)
    if with_v1:
        out["v1_regression"] = (
            v1_regression()
            if cfg.v1_regression
            else {
                "status": "skipped",
                "reason": "the v1 regression covers the d = 1 grid only, and "
                f"{cfg.name} is d = {int(gt_idx.d)}; it is re-run by the "
                "butane entry point of this same harness",
            }
        )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--molecule",
        default=MOLECULE,
        choices=sorted(MOLECULES),
        help="which grid to measure (default: %(default)s)",
    )
    ap.add_argument("--no-hysteresis", action="store_true")
    ap.add_argument("--no-v1", action="store_true")
    ap.add_argument(
        "--out",
        default=None,
        help="output JSON (default: reports/data/mm_mode_<molecule>.json)",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")

    out_path = args.out or os.path.join(
        REPO, "reports", "data", f"mm_mode_{args.molecule}.json"
    )
    data = measure(
        args.molecule,
        with_hysteresis=not args.no_hysteresis,
        with_v1=not args.no_v1,
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(data, fh, indent=2, default=str)
    logger.info("wrote %s", os.path.relpath(out_path, REPO))

    inc = data["inconsistency_and_strain"]
    logger.info(
        "(i)   sidecar re-minimisation: sd %.4f  max |%.4f|  (auditor sd %.4f, "
        "max dev %.4f)",
        inc["i_sidecar_reminimisation"]["stats"]["sd"],
        inc["i_sidecar_reminimisation"]["stats"]["abs_max"],
        data["auditor"]["sd"],
        data["auditor"]["max_dev"],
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
    absorb = data["strain_absorbability"]["projections"]
    for label, row in absorb.items():
        logger.info(
            "absorbable (%s, %d cols): %.1f%% of the strain's RMS, "
            "residual %.4f",
            label,
            row["n_columns"],
            100.0 * row["absorbed_fraction_of_rms"],
            row["residual_rms"],
        )
    nb = data["nondriven_branches"]
    if nb.get("n_nondriven_rotamers"):
        logger.info(
            "non-driven branches: %d/%d nodes have the two sides on different "
            "branches",
            nb["ref_vs_mm"]["n_nodes_on_different_branches"],
            data["n_usable_nodes"],
        )
    for mode in ("shared", "nominal"):
        for label, row in data["floors"][mode].items():
            logger.info(
                "%-8s %-40s floor %.6f  cond %.3e  production %.6f  "
                "cancellation %.2fx  max|PK| %.2f  ridge %g",
                mode,
                label,
                row["basis_minimum"]["rmse_scored_against_ani"],
                row["basis_minimum"]["cond"],
                row["production_fit"]["rmse_scored_against_ani"],
                row["production_fit"]["cancellation_ratio"],
                row["production_fit"]["max_abs_pk"],
                row["production_fit"]["ridge_used"],
            )
    if "mm_hysteresis" in data:
        hy = data["mm_hysteresis"]
        h = hy["distributions"]["spread"]
        logger.info(
            "MM hysteresis (d=%d, %d starts): median %.4f  p95 %.4f  max %.4f  "
            "(%d nodes reached more than one branch)",
            hy["d"],
            hy["n_starts"],
            h["median"],
            h["p95"],
            h["max"],
            hy["n_nodes_starts_reached_different_branches"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
