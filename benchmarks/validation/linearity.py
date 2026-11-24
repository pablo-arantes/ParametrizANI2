#!/usr/bin/env python
"""
Pre-audit item 3: is "points to beat GAFF2 are exactly linear in ``d``" a
measurement, or an artifact of where the measurement was allowed to start?

The claim under test
--------------------
``reports/SUMMARY.md`` reports 20 points at ``d = 2`` and 30 at ``d = 3`` to
beat default GAFF2, and calls the scaling "exactly linear (= ``2*d*nmax``)".

Both numbers are identically ``2*d*nmax``, and ``2*d*nmax`` is also
``benchmarks/validation/convergence.py``'s ``n_min`` -- **the first ``N`` at
which any fit is attempted at all**.  The crossing point is therefore
*censored from below*: the study could not have observed a crossing earlier
than the number it reports, so the two numbers cannot demonstrate linearity.
They demonstrate only that the crossing happens *at or before* ``2*d*nmax``.

What this module measures instead
---------------------------------
1. :func:`determinacy` -- what the fit at ``N = 2*d*nmax`` is actually doing:
   the full-basis column count, the *selected* model's column count, rank,
   condition number, and the hard column cap the k-fold cross-validation
   imposes (``n - ceil(n/k)``).  Also a forced full-basis fit at the same
   ``N``, which is the underdetermined object the thesis's arithmetic
   describes.
2. :func:`crossing` -- the same convergence experiment with ``n_min`` lowered
   to the genuine floor (the smallest ``N`` at which a one-term model can be
   cross-validated), optionally with a reduced periodicity set or a fixed
   term set, at batch size 1 so the crossing point is resolved to a single
   point.  Reported as a **distribution over runs** -- median, IQR, min, max,
   and the fraction that never cross -- not a single number.
3. A control: the RMSE of the **zero-correction** surface (``E_MM`` alone, no
   fitted terms).  If that already beat default GAFF2 the bar would be
   meaningless; it does not, on any of the three molecules.

Run for ``d = 1, 2, 3`` (``butane``, ``butanol``, ``ccssco``) so a scaling
statement has three points rather than two.

The grid source is a single parameter (``--root``) and the grid's SHA256 goes
into the output, so every number can be regenerated against a rebuilt grid
with one command.

    python benchmarks/validation/linearity.py --molecule butanol \
        --json reports/data/linearity_butanol.json
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import platform
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import HERE as GT_HERE  # noqa: E402
from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.validation.gtfit import (  # noqa: E402
    angle_blocks,
    fit_grid,
    full_grid_fit,
)
from parametrizani2.sampling import Sampler, SamplingSettings  # noqa: E402
from parametrizani2.types import FitSettings  # noqa: E402

__all__ = [
    "TERM_CONFIGS",
    "DEFAULT_E_MM_FIELD",
    "E_MM_ZEROING",
    "load_grid",
    "grid_identity",
    "cv_column_cap",
    "genuine_n_min",
    "determinacy",
    "fold_sensitivity",
    "crossing",
    "study",
]


# --------------------------------------------------------------------------
# which E_MM a number was measured against
# --------------------------------------------------------------------------

#: The grids' original ``E_MM``: every proper torsion on a driven central
#: **index** bond zeroed, which is what ``benchmarks/ground_truth/generate.py``
#: did and what ``mm.RestrainedMinimizer(zeroing="atom_indices")`` reproduces.
DEFAULT_E_MM_FIELD = "e_mm"

#: Which ``mm.MMSettings.zeroing`` each stored ``E_MM`` array corresponds to.
#: ``mm.py`` *ships* ``"atom_types"`` (DESIGN 6.1) while the grids were built
#: index-level, so a fit is only self-consistent when the grid field and the
#: scan-side zeroing agree.  Any field not listed here must be paired
#: explicitly by the caller.
E_MM_ZEROING: Dict[str, str] = {
    "e_mm": "atom_indices",
    "e_mm_types": "atom_types",
    "e_mm_atom_types": "atom_types",
    "e_mm_indices": "atom_indices",
}


#: Candidate names for a **type-level** torsion-instance list shipped with a
#: rebuilt grid, and for the angle table keyed by it.  ``meta["instances"]``
#: as originally written is the *index*-level list (every torsion on a driven
#: central index bond), which is not the set type-level zeroing removes --
#: ``reports/SUMMARY.md`` limitation 6.  The fully consistent ``shared``
#: configuration pairs type-level zeroing with the type-level list.
TYPE_INSTANCE_KEYS: Tuple[str, ...] = (
    "instances_types", "instances_atom_types", "type_instances",
)
TYPE_INSTANCE_ANGLE_KEYS: Tuple[str, ...] = (
    "angles_instances_types_mm", "angles_instances_mm_types",
    "angles_type_instances_mm",
)


def _resolve_type_instances(gt, instances_key, angles_key):
    """Point the grid's instance list and angle table at the type-level pair.

    ``gtfit.instances_from_grid`` and ``gtfit.angle_blocks`` read
    ``meta["instances"]``, ``meta["instance_keys"]`` and
    ``arrays["angles_instances_mm"]``, so swapping those three here makes
    every downstream ``shared``-mode fit use the type-level list without any
    other change -- the same trick ``e_mm_field`` uses.

    The names are not yet fixed in the rebuilt grids, so a candidate list is
    tried and anything unfound is reported explicitly rather than guessed.
    """
    ik = instances_key or next(
        (k for k in TYPE_INSTANCE_KEYS if k in gt.meta), None
    )
    ak = angles_key or next(
        (k for k in TYPE_INSTANCE_ANGLE_KEYS if k in gt.arrays), None
    )
    if ik is None or ak is None:
        raise KeyError(
            "instance_list='type' needs a type-level instance list and the "
            "angle table keyed by it.  Looked for "
            f"meta{list(TYPE_INSTANCE_KEYS)} (found: {ik!r}) and "
            f"arrays{list(TYPE_INSTANCE_ANGLE_KEYS)} (found: {ak!r}).  "
            f"meta has {sorted(gt.meta)}; arrays has {sorted(gt.arrays)}.  "
            "Pass instances_key=/instance_angles_key= explicitly, or rebuild "
            "the grid with the type-level list."
        )
    inst = [list(int(i) for i in q) for q in gt.meta[ik]]
    gt.meta["instances"] = inst
    gt.meta["instance_keys"] = list(range(len(inst)))
    gt.arrays["angles_instances_mm"] = np.asarray(gt.arrays[ak], dtype=float)
    ref_key = ak.replace("_mm", "_ref")
    if ref_key in gt.arrays:
        gt.arrays["angles_instances_ref"] = np.asarray(
            gt.arrays[ref_key], dtype=float
        )
    gt.meta["instance_list_source"] = ik
    gt.meta["instance_angles_source"] = ak
    return gt


def load_grid(
    name: str,
    root: Optional[str] = None,
    e_mm_field: str = DEFAULT_E_MM_FIELD,
    with_geometries: bool = False,
    instance_list: str = "grid",
    instances_key: Optional[str] = None,
    instance_angles_key: Optional[str] = None,
):
    """Load a grid with ``e_mm`` pointed at a named stored array.

    The grids carry more than one ``E_MM`` once the type-level variant is
    shipped alongside the index-level one, and **which one a number was
    measured against changes the number**: the two differ by ~0.1 kcal/mol
    centred RMS on 1-butanol, comparable to the full-grid floor itself.  So
    the field is a parameter, exactly like ``--root``, and it is recorded in
    every output rather than assumed.

    Everything downstream (``as_points``, ``delta``, the scorers) reads
    ``arrays["e_mm"]``, so the swap is done once, here.
    """
    gt = load_ground_truth(name, root=root, with_geometries=with_geometries)
    if e_mm_field != "e_mm":
        if e_mm_field not in gt.arrays:
            raise KeyError(
                f"grid {name!r} has no array {e_mm_field!r}; available: "
                f"{sorted(gt.arrays)}.  The type-level E_MM is only present "
                "in grids rebuilt with it."
            )
        gt.arrays["e_mm"] = np.asarray(gt.arrays[e_mm_field], dtype=float)
    gt.meta = dict(gt.meta)
    gt.meta["e_mm_field"] = e_mm_field
    gt.meta["e_mm_zeroing"] = E_MM_ZEROING.get(e_mm_field, "unknown")
    if instance_list not in ("grid", "type"):
        raise ValueError(
            f"instance_list must be 'grid' or 'type', got {instance_list!r}"
        )
    if instance_list == "type":
        _resolve_type_instances(gt, instances_key, instance_angles_key)
    gt.meta["instance_list"] = instance_list
    return gt


# --------------------------------------------------------------------------
# term-set configurations
# --------------------------------------------------------------------------

#: The configurations compared.  ``gaff`` is what the project ships and what
#: the published numbers used; the others exist so that a fit is *possible*
#: at genuinely smaller ``N``, which is the only way to see whether the
#: crossing point was censored.
TERM_CONFIGS: Dict[str, Dict[str, Any]] = {
    # the shipped default: 5 periodicities, forward-stepwise search
    "gaff": {"periodicities": (1, 2, 3, 4, 6), "term_search": "greedy"},
    # nmax = 3, so 2*d*nmax is 6 / 12 / 18 instead of 10 / 20 / 30
    "n123": {"periodicities": (1, 2, 3), "term_search": "greedy"},
    # the smallest honest model: one fixed term per parameter set, no search
    "n3fixed": {"periodicities": (3,), "term_search": "none"},
}


@contextlib.contextmanager
def _quiet():
    """Silence the fitter's rank/underdetermination chatter.

    Rank deficiency and underdetermination are *expected* here -- measuring
    them at small ``N`` is the point -- and they are recorded per fit in the
    output, so the warning stream would only be noise.  Nothing is swallowed
    that is not also reported.
    """
    lvl = logging.getLogger("parametrizani2.fitting").level
    logging.getLogger("parametrizani2.fitting").setLevel(logging.ERROR)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        logging.getLogger("parametrizani2.fitting").setLevel(lvl)


def grid_identity(
    name: str,
    root: Optional[str] = None,
    e_mm_field: str = DEFAULT_E_MM_FIELD,
) -> Dict[str, Any]:
    """Which grid file *and which ``E_MM``* a number came from.

    Path, SHA256, node count, geometry strategy (single- vs multi-start) and
    the ``E_MM`` variant, so a reader can tell whether a number predates or
    postdates a grid rebuild and which zeroing it assumed.
    """
    root = root or GT_HERE
    path = os.path.join(root, f"{name}_grid.npz")
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    gt = load_ground_truth(name, root=root)
    return {
        "name": name,
        "path": os.path.relpath(path, REPO),
        "sha256": h.hexdigest(),
        "n_nodes": int(gt.n_points),
        "n_usable": int(np.sum(gt.mask())),
        "d": int(gt.d),
        "grid_step_deg": float(gt.step_deg),
        "geometry_strategy": gt.meta.get("geometry", {}).get("strategy"),
        "geometry_detail": gt.meta.get("geometry", {}).get("detail"),
        "e_mm_field": e_mm_field,
        "e_mm_zeroing": E_MM_ZEROING.get(e_mm_field, "unknown"),
        "e_mm_fields_present": sorted(
            k for k in gt.arrays if k.startswith("e_mm") and "restraint" not in k
        ),
    }


# --------------------------------------------------------------------------
# what the fit can and cannot do at a given N
# --------------------------------------------------------------------------


def cv_column_cap(n: int, n_folds: int = 5) -> int:
    """Largest column count ``cv_rmse`` will score at ``n`` points.

    :func:`parametrizani2.fitting.cv_rmse` returns ``inf`` as soon as **any**
    fold's training set has fewer rows than the candidate has columns, so a
    candidate model with more than ``n - ceil(n/k)`` columns can never be
    selected, however well it would fit.  This is a hard, and previously
    unreported, ceiling on the model the data are allowed to support.
    """
    k = min(int(n_folds), int(n))
    if k < 2:
        return 0
    largest_fold = int(math.ceil(n / k))
    return max(0, int(n) - largest_fold)


def genuine_n_min(n_folds: int = 5, n_columns: int = 3) -> int:
    """Smallest ``N`` at which a model of ``n_columns`` can be scored at all.

    With the default ``n_folds = 5`` and the smallest non-trivial model
    (global constant + one cos/sin pair = 3 columns) this is 4.  That -- not
    ``2*d*nmax`` -- is the floor the convergence study could have started at.
    """
    for n in range(2, 10_000):
        if cv_column_cap(n, n_folds) >= n_columns:
            return n
    raise RuntimeError("unreachable")


def _full_basis_columns(gt, design_mode: str, periodicities: Sequence[int],
                        angle_source: str = "mm") -> int:
    """``1 + 2*|N|*n_parameter_sets``: the whole basis, before any search."""
    blocks = angle_blocks(gt, design_mode, angle_source)
    return 1 + 2 * len(tuple(periodicities)) * len(blocks)


def determinacy(
    gt,
    design_mode: str,
    sampling_mode: str,
    n: int,
    runs: int = 20,
    angle_source: str = "mm",
    term_config: str = "gaff",
) -> Dict[str, Any]:
    """Rank and conditioning of the fit at exactly ``n`` points.

    Two fits per run at the same points:

    ``selected``
        the shipped path -- forward-stepwise term search scored by 5-fold CV.
    ``full_basis``
        ``term_search="none"``: every periodicity on every parameter set,
        which is the object the ``2*d*nmax`` parameter count refers to.
    """
    cfg = TERM_CONFIGS[term_config]
    base = FitSettings(periodicities=tuple(cfg["periodicities"]),
                       term_search=str(cfg["term_search"]))
    all_points = gt.as_points()
    mask = gt.mask()
    lookup = {tuple(np.round(row, 6)): i for i, row in enumerate(gt.target)}

    rows: List[Dict[str, Any]] = []
    for seed in range(runs):
        sampler = Sampler(
            gt.d,
            SamplingSettings(mode=sampling_mode, grid_step_deg=gt.step_deg,
                             seed=seed),
        )
        chosen: List[int] = []
        while len(chosen) < n and not sampler.exhausted:
            for target in sampler.next_batch(1):
                idx = lookup.get(tuple(np.round(np.asarray(target), 6)))
                if idx is None or not mask[idx]:
                    continue
                chosen.append(idx)
        pts = [all_points[i] for i in chosen[:n]]
        with _quiet():
            sel = fit_grid(gt, pts, base, design_mode, angle_source)
            full = fit_grid(gt, pts, replace(base, term_search="none"),
                            design_mode, angle_source)
        rows.append({
            "seed": seed,
            "n_points_used": int(sel.n_points),
            "selected_columns": int(sel.n_params),
            "selected_rank": int(sel.rank),
            "selected_cond": float(sel.condition_number),
            "selected_rank_deficient": bool(sel.rank_deficient),
            "selected_terms": int(
                sum(len(ps.terms) for ps in sel.parameter_sets.values())
            ),
            "full_basis_columns": int(full.n_params),
            "full_basis_rank": int(full.rank),
            "full_basis_cond": float(full.condition_number),
            "full_basis_rank_deficient": bool(full.rank_deficient),
        })

    def col(k):
        return [r[k] for r in rows]

    return {
        "n_requested": int(n),
        "design_mode": design_mode,
        "sampling_mode": sampling_mode,
        "term_config": term_config,
        "periodicities": list(cfg["periodicities"]),
        "n_parameter_sets": len(angle_blocks(gt, design_mode, angle_source)),
        "full_basis_columns": _full_basis_columns(
            gt, design_mode, cfg["periodicities"], angle_source
        ),
        "cv_column_cap": cv_column_cap(n, base.n_folds),
        "n_folds": int(base.n_folds),
        "runs": int(runs),
        "selected_columns_median": float(np.median(col("selected_columns"))),
        "selected_columns_min": int(min(col("selected_columns"))),
        "selected_columns_max": int(max(col("selected_columns"))),
        "selected_rank_deficient_frac": float(
            np.mean(col("selected_rank_deficient"))
        ),
        "selected_cond_median": float(np.median(col("selected_cond"))),
        "selected_cond_max": float(max(col("selected_cond"))),
        "full_basis_rank_median": float(np.median(col("full_basis_rank"))),
        "full_basis_rank_deficient_frac": float(
            np.mean(col("full_basis_rank_deficient"))
        ),
        "per_run": rows,
    }


def fold_sensitivity(
    gt,
    design_mode: str,
    sampling_mode: str = "sobol",
    n: int = 20,
    runs: int = 20,
    folds: Sequence[Any] = (3, 5, 10, "loo"),
    angle_source: str = "mm",
    term_config: str = "gaff",
) -> Dict[str, Any]:
    """Is the cross-validation column cap *binding*, or only latent?

    :func:`cv_column_cap` is a hard ceiling on the model k-fold CV can
    select.  Whether it matters depends on whether the search ever wants a
    model above it.  This measures that directly: the same points, the same
    search, only ``n_folds`` changed.  ``"loo"`` is leave-one-out
    (``n_folds = n``), which maximises the reachable model width at
    ``n - 1`` columns and costs ``n`` solves per candidate.

    If the selected column count and the resulting RMSE do not move with
    ``n_folds``, the cap is latent at this ``N`` and the binding constraint
    is ``cv_tol``; if they do move, the cap is silently capping the physics.
    """
    cfg = TERM_CONFIGS[term_config]
    all_points = gt.as_points()
    mask = gt.mask()
    lookup = {tuple(np.round(row, 6)): i for i, row in enumerate(gt.target)}
    blocks = angle_blocks(gt, design_mode, angle_source)
    e_mm = np.asarray(gt.e_mm, dtype=float)

    from parametrizani2.fitting import amber_correction

    picks: List[List[int]] = []
    for seed in range(runs):
        sampler = Sampler(
            gt.d,
            SamplingSettings(mode=sampling_mode, grid_step_deg=gt.step_deg,
                             seed=seed),
        )
        chosen: List[int] = []
        while len(chosen) < n and not sampler.exhausted:
            for target in sampler.next_batch(1):
                idx = lookup.get(tuple(np.round(np.asarray(target), 6)))
                if idx is None or not mask[idx]:
                    continue
                chosen.append(idx)
        picks.append(chosen[:n])

    out: Dict[str, Any] = {
        "n": int(n), "design_mode": design_mode,
        "sampling_mode": sampling_mode, "runs": int(runs),
        "term_config": term_config,
        "full_basis_columns": _full_basis_columns(
            gt, design_mode, cfg["periodicities"], angle_source
        ),
        "by_folds": {},
    }
    for k in folds:
        kk = int(n) if k == "loo" else int(k)
        base = FitSettings(
            periodicities=tuple(cfg["periodicities"]),
            term_search=str(cfg["term_search"]), n_folds=kk,
        )
        cols, rmses, terms = [], [], []
        for chosen in picks:
            with _quiet():
                res = fit_grid(gt, [all_points[i] for i in chosen], base,
                               design_mode, angle_source)
            model = e_mm + amber_correction(res.parameter_sets, blocks)
            cols.append(int(res.n_params))
            rmses.append(float(gt.rmse_against_reference(model)))
            terms.append(
                int(sum(len(p.terms) for p in res.parameter_sets.values()))
            )
        out["by_folds"][str(k)] = {
            "n_folds": kk,
            "cv_column_cap": cv_column_cap(n, kk),
            "selected_columns_median": float(np.median(cols)),
            "selected_columns_max": int(max(cols)),
            "any_at_the_cap": bool(max(cols) >= cv_column_cap(n, kk)),
            "n_terms_median": float(np.median(terms)),
            "rmse_median": float(np.median(rmses)),
            "rmse_mean": float(np.mean(rmses)),
            "rmse_sd": float(np.std(rmses)),
        }
    meds = [v["rmse_median"] for v in out["by_folds"].values()]
    out["rmse_spread_over_folds"] = float(max(meds) - min(meds))
    cmeds = [v["selected_columns_median"] for v in out["by_folds"].values()]
    out["columns_spread_over_folds"] = float(max(cmeds) - min(cmeds))
    out["cap_is_binding"] = bool(
        any(v["any_at_the_cap"] for v in out["by_folds"].values())
    )
    return out


# --------------------------------------------------------------------------
# the crossing point, uncensored
# --------------------------------------------------------------------------


def _crossing_one(args) -> Tuple[str, str, str, int, Dict[str, Any]]:
    (name, root, e_mm_field, instance_list, term_config, design_mode,
     sampling_mode, seed, n_min, n_max, batch, angle_source, gaff, floor,
     within) = args
    gt = load_grid(name, root=root, e_mm_field=e_mm_field,
                   instance_list=instance_list)
    cfg = TERM_CONFIGS[term_config]
    base = FitSettings(periodicities=tuple(cfg["periodicities"]),
                       term_search=str(cfg["term_search"]))
    all_points = gt.as_points()
    mask = gt.mask()
    lookup = {tuple(np.round(row, 6)): i for i, row in enumerate(gt.target)}
    blocks = angle_blocks(gt, design_mode, angle_source)
    e_mm = np.asarray(gt.e_mm, dtype=float)

    from parametrizani2.fitting import amber_correction

    sampler = Sampler(
        gt.d,
        SamplingSettings(mode=sampling_mode, grid_step_deg=gt.step_deg,
                         seed=seed),
    )
    chosen: List[int] = []
    ns: List[int] = []
    rmses: List[float] = []
    ranks: List[int] = []
    rankdef: List[bool] = []
    nterms: List[int] = []
    first_beat: Optional[int] = None
    first_within: Optional[int] = None
    while len(chosen) < n_max and not sampler.exhausted:
        for target in sampler.next_batch(batch):
            idx = lookup.get(tuple(np.round(np.asarray(target), 6)))
            if idx is None or not mask[idx]:
                continue
            chosen.append(idx)
        if len(chosen) < n_min:
            continue
        with _quiet():
            res = fit_grid(gt, [all_points[i] for i in chosen], base,
                           design_mode, angle_source)
        model = e_mm + amber_correction(res.parameter_sets, blocks)
        rmse = float(gt.rmse_against_reference(model))
        ns.append(len(chosen))
        rmses.append(rmse)
        ranks.append(int(res.rank))
        rankdef.append(bool(res.rank_deficient))
        nterms.append(int(sum(len(ps.terms) for ps in res.parameter_sets.values())))
        if first_beat is None and rmse < gaff:
            first_beat = len(chosen)
        if first_within is None and rmse <= floor + within:
            first_within = len(chosen)
    return (term_config, design_mode, sampling_mode, seed, {
        "n": ns, "rmse": rmses, "rank": ranks, "rank_deficient": rankdef,
        "n_terms": nterms,
        "n_beats_gaff2": first_beat, "n_within_full": first_within,
    })


def _dist(values: Sequence[Optional[int]], runs: int) -> Dict[str, Any]:
    """Distribution summary that states the censoring explicitly."""
    got = [int(v) for v in values if v is not None]
    if not got:
        return {
            "n_runs": int(runs), "n_crossed": 0, "frac_never_crossed": 1.0,
            "median": None, "mean": None, "sd": None, "min": None, "max": None,
            "p25": None, "p75": None, "iqr": None, "values": list(values),
        }
    arr = np.array(got, dtype=float)
    return {
        "n_runs": int(runs),
        "n_crossed": int(arr.size),
        "frac_never_crossed": float(1.0 - arr.size / runs),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr)),
        "min": int(np.min(arr)),
        "max": int(np.max(arr)),
        "p25": float(np.percentile(arr, 25)),
        "p75": float(np.percentile(arr, 75)),
        "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "values": [None if v is None else int(v) for v in values],
    }


def crossing(
    name: str,
    term_configs: Sequence[str] = tuple(TERM_CONFIGS),
    design_modes: Sequence[str] = ("nominal", "shared"),
    sampling_modes: Sequence[str] = ("grid-random", "sobol"),
    runs: int = 20,
    n_min: Optional[int] = None,
    n_max: int = 120,
    batch: int = 1,
    within: float = 0.1,
    angle_source: str = "mm",
    root: Optional[str] = None,
    e_mm_field: str = DEFAULT_E_MM_FIELD,
    instance_list: str = "grid",
    workers: int = 4,
) -> Dict[str, Any]:
    """Distribution of the crossing point, with ``n_min`` at the real floor."""
    gt = load_grid(name, root=root, e_mm_field=e_mm_field,
                   instance_list=instance_list)
    gaff = float(gt.gaff2_baseline_rmse())
    floors = {}
    for dm in design_modes:
        with _quiet():
            _res, rmse = full_grid_fit(gt, dm, angle_source)
        floors[dm] = float(rmse)
    n_min = int(n_min if n_min is not None else genuine_n_min())

    jobs = []
    for tc in term_configs:
        for dm in design_modes:
            for sm in sampling_modes:
                for seed in range(runs):
                    jobs.append((name, root, e_mm_field, instance_list, tc,
                                 dm, sm, seed, n_min, n_max, batch,
                                 angle_source, gaff, floors[dm], within))

    collected: Dict[Tuple[str, str, str], Dict[int, Dict]] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            for tc, dm, sm, seed, curve in pool.map(_crossing_one, jobs,
                                                    chunksize=1):
                collected.setdefault((tc, dm, sm), {})[seed] = curve
    else:
        for job in jobs:
            tc, dm, sm, seed, curve = _crossing_one(job)
            collected.setdefault((tc, dm, sm), {})[seed] = curve

    out: Dict[str, Any] = {}
    for tc in term_configs:
        out[tc] = {}
        nmax_terms = len(TERM_CONFIGS[tc]["periodicities"])
        for dm in design_modes:
            out[tc][dm] = {}
            for sm in sampling_modes:
                curves = collected[(tc, dm, sm)]
                beats = [curves[s]["n_beats_gaff2"] for s in sorted(curves)]
                close = [curves[s]["n_within_full"] for s in sorted(curves)]
                out[tc][dm][sm] = {
                    "nmax": nmax_terms,
                    "published_n_min_2_d_nmax": 2 * gt.d * nmax_terms,
                    "n_beats_gaff2": _dist(beats, runs),
                    "n_within_full": _dist(close, runs),
                    "n_crossed_below_published_n_min": int(sum(
                        1 for b in beats
                        if b is not None and b < 2 * gt.d * nmax_terms
                    )),
                    "curves": {str(s): curves[s] for s in sorted(curves)},
                }
    return {
        "e_mm_field": e_mm_field,
        "e_mm_zeroing": E_MM_ZEROING.get(e_mm_field, "unknown"),
        "instance_list": instance_list,
        "n_min_used": n_min,
        "n_max": int(n_max),
        "batch": int(batch),
        "within_kcal": float(within),
        "runs": int(runs),
        "rmse_gaff2_baseline": gaff,
        "rmse_full_grid_fit": floors,
        "by_term_config": out,
    }


# --------------------------------------------------------------------------
# the whole study for one molecule
# --------------------------------------------------------------------------


def study(
    name: str,
    runs: int = 20,
    n_max: int = 120,
    batch: int = 1,
    within: float = 0.1,
    term_configs: Sequence[str] = tuple(TERM_CONFIGS),
    design_modes: Sequence[str] = ("nominal", "shared"),
    sampling_modes: Sequence[str] = ("grid-random", "sobol"),
    angle_source: str = "mm",
    root: Optional[str] = None,
    e_mm_field: str = DEFAULT_E_MM_FIELD,
    instance_list: str = "grid",
    workers: int = 4,
    n_min: Optional[int] = None,
) -> Dict[str, Any]:
    gt = load_grid(name, root=root, e_mm_field=e_mm_field,
                   instance_list=instance_list)
    gaff = float(gt.gaff2_baseline_rmse())
    zero = float(gt.rmse_against_reference(np.asarray(gt.e_mm, dtype=float)))

    out: Dict[str, Any] = {
        "grid": grid_identity(name, root, e_mm_field),
        "env": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "rmse_gaff2_baseline": gaff,
        "control_zero_correction": {
            "rmse": zero,
            "beats_gaff2": bool(zero < gaff),
            "note": "E_MM alone (every driven torsion zeroed, no fitted "
                    "terms).  If this beat default GAFF2 the 'beats GAFF2' "
                    "bar would be vacuous; it does not.",
        },
        "cv_column_cap_at_published_n_min": {},
        "determinacy": {},
    }

    # determinacy at the published n_min = 2*d*nmax of the shipped basis
    nmax_gaff = len(TERM_CONFIGS["gaff"]["periodicities"])
    published_n_min = 2 * gt.d * nmax_gaff
    out["published_n_min_2_d_nmax"] = int(published_n_min)
    out["cv_column_cap_at_published_n_min"] = {
        "n": int(published_n_min),
        "cap": cv_column_cap(published_n_min, FitSettings().n_folds),
        "n_folds": int(FitSettings().n_folds),
    }
    for dm in design_modes:
        out["determinacy"][dm] = {}
        for sm in sampling_modes:
            out["determinacy"][dm][sm] = determinacy(
                gt, dm, sm, published_n_min, runs=runs,
                angle_source=angle_source, term_config="gaff",
            )

    # is the CV column cap binding at 2*d*nmax, or only latent?
    out["fold_sensitivity"] = {
        dm: fold_sensitivity(
            gt, dm, "sobol", n=published_n_min, runs=runs,
            angle_source=angle_source,
        )
        for dm in design_modes
    }
    # the smallest N at which the FULL basis is selectable at all, per mode
    out["n_min_for_full_basis"] = {}
    for dm in design_modes:
        cols = _full_basis_columns(
            gt, dm, TERM_CONFIGS["gaff"]["periodicities"], angle_source
        )
        k = FitSettings().n_folds
        need_k = next(
            (m for m in range(2, 100_000) if cv_column_cap(m, k) >= cols), None
        )
        need_loo = next(
            (m for m in range(2, 100_000) if cv_column_cap(m, m) >= cols), None
        )
        out["n_min_for_full_basis"][dm] = {
            "full_basis_columns": cols,
            f"n_min_at_n_folds_{k}": need_k,
            "n_min_at_leave_one_out": need_loo,
            "published_n_min": int(published_n_min),
        }

    out["crossing"] = crossing(
        name, term_configs=term_configs, design_modes=design_modes,
        sampling_modes=sampling_modes, runs=runs, n_min=n_min, n_max=n_max,
        batch=batch, within=within, angle_source=angle_source, root=root,
        e_mm_field=e_mm_field, instance_list=instance_list, workers=workers,
    )
    return out


def report(res: Dict[str, Any]) -> str:
    g = res["grid"]
    c = res["control_zero_correction"]
    lines = [
        f"Item 3 -- linearity of the crossing point: {g['name']} "
        f"(d={g['d']}, {g['n_nodes']} nodes at {g['grid_step_deg']:g} deg, "
        f"{g['n_usable']} usable)",
        f"  grid sha256         : {g['sha256'][:16]}...",
        f"  geometry / E_MM     : {g.get('geometry_strategy')} / "
        f"{g['e_mm_field']} ({g['e_mm_zeroing']} zeroing)",
        f"  GAFF2 baseline RMSE : {res['rmse_gaff2_baseline']:.4f} kcal/mol "
        "(the bar)",
        f"  zero-correction RMSE: {c['rmse']:.4f}  beats GAFF2: {c['beats_gaff2']}",
        f"  published n_min     : {res['published_n_min_2_d_nmax']} "
        f"(= 2*d*nmax, nmax=5), CV column cap there: "
        f"{res['cv_column_cap_at_published_n_min']['cap']}",
        "",
        "  --- what the fit at N = 2*d*nmax is actually doing ---",
    ]
    for dm, modes in res["determinacy"].items():
        for sm, dd in modes.items():
            lines.append(
                f"  {dm:8s} {sm:12s}: full basis {dd['full_basis_columns']:3d} "
                f"cols ({dd['n_parameter_sets']} param sets) | selected "
                f"{dd['selected_columns_min']}-{dd['selected_columns_max']} "
                f"cols (median {dd['selected_columns_median']:.0f}), "
                f"rank-deficient {dd['selected_rank_deficient_frac']:.0%}, "
                f"cond median {dd['selected_cond_median']:.3g} | forced full "
                f"basis: rank median {dd['full_basis_rank_median']:.0f}, "
                f"rank-deficient {dd['full_basis_rank_deficient_frac']:.0%}"
            )
    if "fold_sensitivity" in res:
        lines += ["", "  --- is the CV column cap binding at 2*d*nmax? ---"]
        for dm, fs in res["fold_sensitivity"].items():
            nm = res.get("n_min_for_full_basis", {}).get(dm, {})
            lines.append(
                f"  {dm:8s}: full basis {fs['full_basis_columns']} cols; "
                f"N for the full basis to be selectable: "
                f"{nm.get('n_min_at_n_folds_5')} at k=5, "
                f"{nm.get('n_min_at_leave_one_out')} at leave-one-out "
                f"(vs 2*d*nmax = {nm.get('published_n_min')})"
            )
            for k, v in fs["by_folds"].items():
                lines.append(
                    f"    n_folds={k:>4s} (cap {v['cv_column_cap']:3d}): "
                    f"selected {v['selected_columns_median']:.0f} cols "
                    f"(max {v['selected_columns_max']}), "
                    f"RMSE median {v['rmse_median']:.4f} "
                    f"+- {v['rmse_sd']:.4f}"
                    + ("   <- a run hit the cap" if v["any_at_the_cap"] else "")
                )
            lines.append(
                f"    spread over n_folds: {fs['columns_spread_over_folds']:.0f} "
                f"columns, {fs['rmse_spread_over_folds']:.4f} kcal/mol; "
                f"cap binding: {fs['cap_is_binding']}"
            )
    cr = res["crossing"]
    lines += [
        "",
        f"  --- crossing point, n_min lowered to {cr['n_min_used']} "
        f"(batch {cr['batch']}, n_max {cr['n_max']}, {cr['runs']} runs) ---",
        "  config   design    sampling      2*d*nmax  median  IQR        "
        "min  max  never  below 2*d*nmax",
    ]
    for tc, dms in cr["by_term_config"].items():
        for dm, sms in dms.items():
            for sm, r in sms.items():
                b = r["n_beats_gaff2"]
                med = "-" if b["median"] is None else f"{b['median']:.1f}"
                iqr = ("-" if b["p25"] is None
                       else f"{b['p25']:.0f}-{b['p75']:.0f}")
                lines.append(
                    f"  {tc:8s} {dm:9s} {sm:12s} "
                    f"{r['published_n_min_2_d_nmax']:8d}  {med:>6s}  {iqr:9s}  "
                    f"{str(b['min']):>4s} {str(b['max']):>4s}  "
                    f"{b['frac_never_crossed']:5.0%}  "
                    f"{r['n_crossed_below_published_n_min']}/{b['n_runs']}"
                )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol",
                    help="butane (d=1), butanol (d=2) or ccssco (d=3)")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--n-min", type=int, default=None,
                    help="default: genuine_n_min() = 4")
    ap.add_argument("--n-max", type=int, default=120)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--within", type=float, default=0.1)
    ap.add_argument("--term-configs", default=",".join(TERM_CONFIGS))
    ap.add_argument("--design-modes", default="nominal,shared")
    ap.add_argument("--sampling-modes", default="grid-random,sobol")
    ap.add_argument("--angle-source", default="mm")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--root", default=None,
                    help="directory holding <name>_grid.npz; with "
                         "--e-mm-field, the only knobs that select the "
                         "evaluation surface")
    ap.add_argument("--instance-list", default="grid",
                    choices=["grid", "type"],
                    help="shared-mode torsion-instance list: 'grid' is the "
                         "index-level list the grids shipped, 'type' is the "
                         "type-level one that matches type-level zeroing "
                         "(the fully consistent shared configuration)")
    ap.add_argument("--e-mm-field", default=DEFAULT_E_MM_FIELD,
                    help="stored E_MM array to score against. 'e_mm' is the "
                         "grids' index-level zeroing; a type-level variant "
                         "(e.g. e_mm_types) is what mm.py ships by default, "
                         "and the two differ by ~0.1 kcal/mol centred RMS")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    res = study(
        args.molecule,
        runs=args.runs,
        n_min=args.n_min,
        n_max=args.n_max,
        batch=args.batch,
        within=args.within,
        term_configs=tuple(
            t.strip() for t in args.term_configs.split(",") if t.strip()
        ),
        design_modes=tuple(
            m.strip() for m in args.design_modes.split(",") if m.strip()
        ),
        sampling_modes=tuple(
            m.strip() for m in args.sampling_modes.split(",") if m.strip()
        ),
        angle_source=args.angle_source,
        root=args.root,
        e_mm_field=args.e_mm_field,
        instance_list=args.instance_list,
        workers=args.workers,
    )
    res["command"] = " ".join(
        [os.path.relpath(os.path.abspath(__file__), REPO)] + list(sys.argv[1:])
    )
    print(report(res))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
