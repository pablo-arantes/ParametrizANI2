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
]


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
    """The floor: fit on every usable node, and its RMSE against ANI-2x."""
    res = fit_grid(gt, gt.as_points(), settings, design_mode, angle_source,
                   **overrides)
    rmse = gt.rmse_against_reference(
        model_surface(gt, res, design_mode, angle_source)
    )
    return res, float(rmse)
