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


def specs_from_grid(gt) -> List[DihedralSpec]:
    """``DihedralSpec`` per driven dihedral, typed from the grid's metadata."""
    at = list(gt.meta["atom_types"])
    out = []
    for q, label in zip(gt.meta["dihedrals"], gt.meta["dihedral_labels"]):
        idx = tuple(int(i) for i in q)
        out.append(
            DihedralSpec(
                indices=idx,
                atom_types=tuple(str(at[i]) for i in idx),
                name=str(label),
            )
        )
    return out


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

    if str(gt.meta.get("zeroing")) != "atom_types":
        raise ValueError(
            "consistent_full_grid_fit needs the type-level E_MM surface: load "
            f"with load_ground_truth({gt.name!r}, zeroing='type', "
            "with_geometries=True). This grid carries "
            f"zeroing={gt.meta.get('zeroing')!r}."
        )
    instances = instances_on_zeroed_type_bonds(gt, sysinfo)
    # with the geometries attached the instance keying of the reference floor
    # is verified geometrically rather than taken on trust (item 6)
    points = points_with_instances(
        gt, instances, side="mm", include_geometries=True
    )
    table = measure_instance_angles(gt, instances, side="mm")
    blocks = angle_blocks_for(instances, table)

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
    res = fit(build_fit_data(points, specs_from_grid(gt), instances, base), base)
    model = np.asarray(gt.e_mm, dtype=float) + amber_correction(
        res.parameter_sets, blocks
    )
    return res, float(gt.rmse_against_reference(model))


# ==========================================================================
# the CORRECTED instance list (a Phase 3 task 3 finding)
# ==========================================================================
#
# The grids' ``meta["instances"]`` lists every torsion on a driven central
# **index** bond.  But zeroing is unavoidably at the level of atom **types**
# (DESIGN 6.1), so ``E_MM`` has every torsion on a driven central *type*
# bond zeroed -- which on 1-butanol reaches a third ``c3-c3`` bond (the
# terminal methyl) that the stored list omits.  Nine torsion terms therefore
# have their GAFF energy removed from ``E_MM`` and receive the exported
# fitted terms, while contributing **nothing** to the ``shared`` design
# matrix.
#
# The end-to-end check measures the damage: 0.126 kcal/mol of irreducible
# disagreement between the fitted surface and the force field built from it.
# These helpers rebuild the correct list and measure its angles from the
# stored geometries, so the inconsistency can be removed.


def instances_on_zeroed_type_bonds(gt, sysinfo) -> List[TorsionInstance]:
    """Every proper torsion whose GAFF energy ``E_MM`` actually removed.

    That is: central **type** bond equal to a driven dihedral's.  This --
    not ``meta["instances"]``, and not the full inventory -- is the correct
    ``shared``-mode instance list, because it is exactly the set the frcmod
    zeroes or overwrites.

    **Why this is the reference configuration** (pre-audit item 5): the
    argument is specification, not score.  ``E_MM`` has the GAFF torsion
    energy of every torsion on a driven central *type* bond removed -- 27 of
    them on 1-butanol -- because that is what ``mm.py``'s default
    ``zeroing="atom_types"`` and ``update_frcmod`` do.  A ``shared`` design
    matrix built from the grid's stored 18-instance *index*-level list
    therefore has **no column** for nine of the torsions whose energy was
    taken out, so the fit is asked to reproduce energy it has no basis
    function for.  That is a misspecified model whatever RMSE it reports, and
    pairing this list with ``load_ground_truth(name, zeroing="type")`` is what
    makes the design matrix and the zeroing describe the same set of torsions.

    That the consistent fit also happens to give the lowest floor of the five
    conventions measured (butanol 0.2158, against 0.2253 index-level and
    0.2734 for type-level zeroing with the index-level list) is a
    *consequence* of removing the misspecification, not the reason to prefer
    it.  See ``reports/changes/item5_ground_truth.md`` section 5 for all five.
    """
    from parametrizani2.topology import canonical_bond_key

    at = list(sysinfo.atom_types)
    driven_bonds = {
        canonical_bond_key(at[q[1]], at[q[2]]) for q in sysinfo.dihedrals
    }
    driven_idx = {tuple(int(i) for i in q) for q in sysinfo.dihedrals}
    driven_idx |= {tuple(reversed(q)) for q in list(driven_idx)}
    out: List[TorsionInstance] = []
    for ins in sysinfo.inventory.instances:
        q = tuple(int(i) for i in ins.indices)
        if canonical_bond_key(at[q[1]], at[q[2]]) not in driven_bonds:
            continue
        out.append(
            TorsionInstance(
                indices=q, quartet_key=ins.quartet_key, idivf=1,
                is_driven=q in driven_idx,
            )
        )
    # driven torsions first, in the order the grid drives them
    order = {
        tuple(int(x) for x in d): i for i, d in enumerate(sysinfo.dihedrals)
    }
    out.sort(key=lambda ins: (order.get(ins.indices, 10_000), ins.indices))
    return out


def measure_instance_angles(gt, instances, side: str = "mm") -> np.ndarray:
    """``(N, n_instances)`` angles measured on the stored geometries."""
    from parametrizani2.topology import measure_dihedrals

    if gt.geometries is None:
        raise ValueError(
            "geometries are needed to measure the corrected instance angles; "
            "load with load_ground_truth(name, with_geometries=True)"
        )
    key = {"mm": "geom_mm", "ref": "geom_ref"}[side]
    stack = gt.geometries[key]
    quartets = [tuple(int(i) for i in ins.indices) for ins in instances]
    out = np.full((stack.shape[0], len(quartets)), np.nan)
    ok = gt.mask()
    for i in range(stack.shape[0]):
        if not ok[i]:
            continue
        out[i] = measure_dihedrals(np.asarray(stack[i], dtype=float), quartets)
    return out


def points_with_instances(
    gt, instances, side: str = "mm", include_geometries: bool = False
) -> List:
    """``SamplePoint``s whose ``angles_instances`` match ``instances``.

    ``include_geometries=True`` attaches ``geom_ref``/``geom_mm`` to every
    point, which lets ``build_fit_data`` verify the instance keying
    **geometrically** -- re-measuring each instance from its own quartet
    instead of trusting its position (item 6).  Without it the keying is only
    partially verified and a permutation that leaves the driven positions
    alone is undetectable.  Costs memory, not time.
    """
    table = measure_instance_angles(gt, instances, side)
    pts = gt.as_points(include_geometries=include_geometries)
    out = []
    for i, p in enumerate(pts):
        row = table[i]
        p.angles_instances = {
            j: float(row[j]) for j in range(len(instances))
            if np.isfinite(row[j])
        }
        out.append(p)
    return out


def angle_blocks_for(instances, table) -> Dict[str, np.ndarray]:
    """``{quartet_key: (N, n_cols)}`` from a measured angle table."""
    blocks: Dict[str, List[np.ndarray]] = {}
    for j, ins in enumerate(instances):
        blocks.setdefault(ins.quartet_key, []).append(table[:, j])
    return {k: np.column_stack(v) for k, v in blocks.items()}
