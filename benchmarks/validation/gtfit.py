"""Fit a ground-truth grid in either design mode, and score it on the grid.

The ground-truth NPZs carry everything a refit needs -- ``e_ref``, ``e_mm``,
achieved angles on both sides, and every torsion-instance angle -- so every
Phase 3 analysis task is a refit of stored numbers rather than new chemistry.

The one subtlety this module exists to handle is DESIGN 3.4/5.2: a ``shared``
fit needs a ``TorsionInstance`` list, and ``SamplePoint.angles_instances`` is
keyed by **position** in that list.  The grid stores its own instance list in
``meta["instances"]``, and that is the list the stored angles are keyed by --
*not* the one ``topology.build_torsion_inventory`` would produce.  So the
instance list is always rebuilt from the grid's own metadata here, and the
mismatch is a measured quantity (see ``benchmarks/validation/audit.py``),
not something to paper over.

No AmberTools or OpenMM needed: ``meta["atom_types"]`` gives the GAFF2 type
of every atom, which is enough to derive every quartet key.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from parametrizani2.topology import canonical_quartet_key  # noqa: E402
from parametrizani2.types import DihedralSpec, FitSettings, TorsionInstance  # noqa: E402

# The consistent ``shared`` design -- the type-level instance list, its
# angles and the points that carry them -- lives next to the loader since
# 2026-12-09, so that ``parametrizani2 refit --ground-truth`` builds its fit
# through these same functions instead of a copy
# (reports/changes/cli_floor_consistency.md).  Re-exported here: every
# ``gtfit.<name>`` caller keeps working.
from benchmarks.ground_truth.consistent import (  # noqa: E402,F401
    angle_blocks_for,
    consistent_design,
    instances_on_zeroed_type_bonds,
    measure_instance_angles,
    points_with_instances,
    specs_from_grid,
)

__all__ = [
    "specs_from_grid",
    "instances_from_grid",
    "angle_blocks",
    "fit_grid",
    "model_surface",
    "full_grid_fit",
    "consistent_full_grid_fit",
    "instances_on_zeroed_type_bonds",
    "measure_instance_angles",
    "points_with_instances",
    "angle_blocks_for",
    "permute_grid",
]


def permute_grid(gt, order):
    """A shallow copy of ``gt`` with its node rows in ``order``.

    Permuting the rows of the *grid* is the cleanest way to permute the rows of
    the design matrix, because every downstream index -- the instance angle
    table, the geometries, the mask -- is derived from the same leading axis.
    Used to measure whether a floor depends on the order its points happen to
    be stored in (``benchmarks/validation/floor_definition.py``).
    """
    from copy import copy

    order = np.asarray(order)

    def _rows(mapping):
        return {
            k: (v[order]
                if isinstance(v, np.ndarray) and v.shape[:1] == order.shape
                else v)
            for k, v in mapping.items()
        }

    shuffled = copy(gt)
    shuffled.arrays = _rows(gt.arrays)
    if getattr(gt, "geometries", None):
        shuffled.geometries = _rows(gt.geometries)
    return shuffled


def instances_from_grid(gt) -> List[TorsionInstance]:
    """The instance list the stored ``angles_instances`` are keyed by.

    Order and length come from ``meta["instances"]`` / ``meta["instance_keys"]``
    verbatim, because the stored angle columns are positional.
    """
    at = list(gt.meta["atom_types"])
    driven = {tuple(int(i) for i in q) for q in gt.meta["dihedrals"]}
    driven |= {tuple(reversed(q)) for q in driven}
    out = []
    for q in gt.meta["instances"]:
        idx = tuple(int(i) for i in q)
        key = canonical_quartet_key([str(at[i]) for i in idx])
        out.append(
            TorsionInstance(
                indices=idx, quartet_key=key, idivf=1, is_driven=idx in driven
            )
        )
    return out


def angle_blocks(
    gt, design_mode: str = "shared", angle_source: str = "mm"
) -> Dict[str, np.ndarray]:
    """``{quartet_key: (N, n_columns)}`` angles over **every** grid node.

    ``shared`` sums over every stored torsion instance of a key;
    ``nominal`` uses only the driven dihedrals' own achieved angles.
    This is the basis the fitted surface is evaluated on when scoring.
    """
    if design_mode == "nominal":
        angles = gt.angles_for_fit(angle_source)
        blocks: Dict[str, List[np.ndarray]] = {}
        for i, spec in enumerate(specs_from_grid(gt)):
            blocks.setdefault(spec.quartet_key, []).append(angles[:, i])
        return {k: np.column_stack(v) for k, v in blocks.items()}
    if design_mode != "shared":
        raise ValueError(design_mode)
    key_name = {
        "mm": "angles_instances_mm",
        "ref": "angles_instances_ref",
    }.get(angle_source)
    if key_name is None:
        raise ValueError(
            f"angle_source={angle_source!r} has no stored per-instance angles; "
            "use 'mm' or 'ref'"
        )
    table = np.asarray(gt.arrays[key_name], dtype=float)
    inst = instances_from_grid(gt)
    blocks2: Dict[str, List[np.ndarray]] = {}
    for j, ins in enumerate(inst):
        blocks2.setdefault(ins.quartet_key, []).append(table[:, j])
    return {k: np.column_stack(v) for k, v in blocks2.items()}


#: The published full-grid "floor" is a **benchmark** quantity, and it is the
#: **minimum of the basis**: the unregularized least-squares fit with every
#: periodicity of the basis present, on every usable node.  Two settings make
#: it that, and each is doing a job:
#:
#: * ``term_search="none"`` -- no model selection.  The full basis contains
#:   every term set the search could have chosen, so its ordinary-least-squares
#:   residual is **a lower bound on the residual of every one of them**.  That
#:   is what makes the number a bound instead of a sample.
#: * ``ridge_auto=False, ridge=0.0`` -- no penalty.  A residual minimised
#:   subject to a penalty on the coefficients is not the minimum of the
#:   residual.
#:
#: Production (``fitting.fit`` / ``FitSettings``) keeps ``term_search="greedy"``
#: and ``ridge_auto=True``; this harness overrides both.  The two objects are
#: different on purpose: the unregularized shared fit reaches 0.2085 kcal/mol
#: on 1-butanol and its exported force field destroys the molecule in 20 fs, so
#: "best achievable energy fit" and "force field you can run" must be reported
#: separately, and a gap between them is a real cost rather than a defect in
#: the measurement.
#:
#: **Why the definition changed** (audit finding 1, the half about the floor
#: itself).  Until 2026-12-06 this dict left ``term_search`` at its production
#: default, so the published floor was the *greedy search at whichever row
#: order the grid happened to be stored in*.  That is not a floor:
#:
#: 1. The greedy search's residual is above the basis minimum everywhere --
#:    by 0.002-0.007 on the development molecules but by 0.0553 on glycol and
#:    0.1215 on acetanilide, i.e. it was least trustworthy exactly where it was
#:    used to support a new claim.
#: 2. ``fitting._fold_indices`` partitions by row *position* with a fixed
#:    ``random_state``, so the fold split -- and therefore which model the
#:    greedy search selects -- moves with the stored row order.  Over 10 random
#:    orders the greedy residual spans 0.0163 (butane) to 0.3044 (acetanilide),
#:    and on all five grids some order gets *below* the published value.
#:
#: Both go away here, and for the same reason: an OLS solution is invariant
#: under a permutation of its rows, and there is no search left to perturb.
#: Measured, not asserted: ``benchmarks/validation/floor_definition.py``
#: permutes the stored row order and shows the basis minimum fixed to ~1e-12
#: while the greedy value moves (``reports/data/floor_definition.json``,
#: ``tests/test_floor_is_the_basis_minimum.py``).  The superseded quantity is
#: still measured, as ``greedy_stored_order``, so the change can be audited.
#:
#: **The basis minimum is ill-conditioned, and that is not a reason to
#: distrust it.**  The full basis is collinear (``cond`` 1.9e4 on acetanilide,
#: 4.3e6 on butane; see DESIGN 3.9) so the coefficient *vector* is unstable.
#: But a floor is a **residual**, not a parameter set: every solution of a
#: near-singular system in the same solution set gives the same residual, which
#: is why the number is reproducible to 1e-12 under both row permutation and a
#: 1e-14..1e-6 ``rcond`` sweep while the coefficients are not reproducible at
#: all.  Do not export it.
FLOOR_SETTINGS_OVERRIDES = {
    "term_search": "none",
    "ridge_auto": False,
    "ridge": 0.0,
}


def _floor_settings(settings, overrides):
    """Settings for a floor measurement: caller's, with the ridge disabled.

    Explicit ``settings`` are respected untouched; the floor defaults apply
    only when the caller passed none.
    """
    from parametrizani2.types import FitSettings as _FS
    from dataclasses import replace as _replace

    if settings is not None:
        return settings, dict(overrides)
    base = _FS()
    merged = dict(FLOOR_SETTINGS_OVERRIDES)
    merged.update({k: v for k, v in overrides.items() if k in base.__dataclass_fields__})
    return _replace(base, **merged), {
        k: v for k, v in overrides.items() if k not in base.__dataclass_fields__
    }


def fit_grid(
    gt,
    points: Sequence,
    settings: Optional[FitSettings] = None,
    design_mode: str = "shared",
    angle_source: str = "mm",
    **overrides,
):
    """Fit the given subset of grid points, in the requested design mode."""
    from dataclasses import replace

    from parametrizani2 import fitting

    base = settings or FitSettings()
    base = replace(base, design_mode=design_mode, angle_source=angle_source,
                   **overrides)
    data = fitting.build_fit_data(
        points,
        specs_from_grid(gt),
        instances_from_grid(gt) if design_mode == "shared" else None,
        base,
    )
    return fitting.fit(data, base)


def model_surface(
    gt, result, design_mode: str = "shared", angle_source: str = "mm"
) -> np.ndarray:
    """``E_MM + exported AMBER correction`` on every node of the full grid.

    Uses the *exported* parameter sets (``fitting.amber_correction``), i.e.
    the terms that would actually be written to a frcmod, not the raw linear
    coefficients.  Differs from ``E_fit`` by a constant, which is why every
    comparison downstream is mean-centred.
    """
    from parametrizani2.fitting import amber_correction

    blocks = angle_blocks(gt, design_mode, angle_source)
    corr = amber_correction(result.parameter_sets, blocks)
    return np.asarray(gt.e_mm, dtype=float) + corr


def full_grid_fit(
    gt, design_mode: str = "shared", angle_source: str = "mm",
    settings: Optional[FitSettings] = None, **overrides
) -> Tuple[object, float]:
    """The floor: fit on every usable node, and its RMSE against ANI-2x.

    Uses the grid's own (atom-**index**) instance list, which is what the
    stored ``angles_instances`` columns are keyed by.  For the floor that is
    consistent with what the exported force field actually zeroes, use
    :func:`consistent_full_grid_fit` instead -- see
    :func:`instances_on_zeroed_type_bonds` for why that is a specification
    question rather than a choice between numbers.
    """
    settings, overrides = _floor_settings(settings, overrides)
    res = fit_grid(gt, gt.as_points(), settings, design_mode, angle_source,
                   **overrides)
    rmse = gt.rmse_against_reference(
        model_surface(gt, res, design_mode, angle_source)
    )
    return res, float(rmse)


def consistent_full_grid_fit(
    gt, sysinfo, settings: Optional[FitSettings] = None, **overrides
) -> Tuple[object, float]:
    """The ``shared`` floor whose design matrix matches the zeroing.

    Requires ``gt`` to carry geometries and to have been loaded with
    ``zeroing="type"``, so that ``E_MM`` and the instance list refer to the
    same set of torsions.  This is the reference floor (pre-audit item 5).

    Raises
    ------
    ValueError
        If ``gt`` was loaded with index-level ``E_MM``, since pairing the
        type-level instance list with an index-level ``E_MM`` is the mirror
        image of the inconsistency this function exists to remove.
    """
    from parametrizani2.fitting import amber_correction, build_fit_data, fit

    # one implementation of the design (benchmarks/ground_truth/consistent.py),
    # shared with `parametrizani2 refit --ground-truth`.  With the geometries
    # attached the instance keying of the reference floor is verified
    # geometrically rather than taken on trust (item 6).  Raises on an
    # index-level grid.
    design = consistent_design(gt, sysinfo, include_geometries=True)
    instances, points, blocks = design.instances, design.points, design.blocks

    from dataclasses import replace

    # A floor is a benchmark quantity, so the production ridge is off by
    # default here (FLOOR_SETTINGS_OVERRIDES).  But only when the caller
    # expressed no preference: explicit ``settings`` are respected, otherwise
    # there would be no way to measure a regularized fit through this helper.
    floor_kw = (
        {k: v for k, v in FLOOR_SETTINGS_OVERRIDES.items() if k not in overrides}
        if settings is None
        else {}
    )
    base = settings or FitSettings()
    base = replace(base, design_mode="shared", angle_source="mm",
                   **floor_kw, **overrides)
    res = fit(build_fit_data(points, design.specs, instances, base), base)
    model = np.asarray(gt.e_mm, dtype=float) + amber_correction(
        res.parameter_sets, blocks
    )
    return res, float(gt.rmse_against_reference(model))
