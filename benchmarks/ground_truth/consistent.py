"""The consistent ``shared`` design of a ground-truth grid -- one implementation.

Every published floor is a ``shared`` fit whose design matrix and ``E_MM``
describe **the same set of torsions**: ``E_MM`` from the type-level sidecar
(``load_ground_truth(name, zeroing="type")``), and the instance list rebuilt
as every proper torsion on a driven central **type** bond, with its angles
measured on the stored ``geom_mm``.  DESIGN 6.1 and pre-audit item 5 say why
that is the specification and not a choice between numbers; the docstring of
:func:`instances_on_zeroed_type_bonds` repeats the argument.

These functions lived in ``benchmarks/validation/gtfit.py`` until 2026-12-09.
They moved here so that ``parametrizani2 refit --ground-truth`` and
``plot --ground-truth`` can build their points and instance list through
**the same code** the published floor uses, rather than through a copy: the
CLI already imports ``benchmarks.ground_truth.loader`` next to this module,
and ``gtfit`` now imports everything below from here and re-exports it, so
``gtfit.instances_on_zeroed_type_bonds`` and the rest keep working.

**Why it had to be one implementation.**  Until this move the CLI's
ground-truth refit fitted the grid's *index*-level ``e_mm`` with its stored
18-instance list on 1-butanol (0.1919 kcal/mol against the published
0.1877), and swapping only the ``E_MM`` surface paired type-level zeroing with
the 18-instance list -- nine zeroed torsions with no column -- and got worse
(0.2117).  Both numbers are a second implementation of "the floor" disagreeing
with the first; see ``reports/changes/cli_floor_consistency.md``.

No AmberTools or OpenMM needed: the torsion inventory comes from the grid's
own mol2 (committed under ``benchmarks/ground_truth/work/`` for the
development grids and ``topology/`` for the unseen ones), and the angles from
the stored geometries.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

__all__ = [
    "ConsistentDesign",
    "consistent_design",
    "specs_from_grid",
    "instances_on_zeroed_type_bonds",
    "measure_instance_angles",
    "points_with_instances",
    "angle_blocks_for",
    "grid_system",
    "typelevel_files",
]


def specs_from_grid(gt) -> List[Any]:
    """``DihedralSpec`` per driven dihedral, typed from the grid's metadata."""
    from parametrizani2.types import DihedralSpec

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


def instances_on_zeroed_type_bonds(gt, sysinfo) -> List[Any]:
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
    from parametrizani2.types import TorsionInstance

    at = list(sysinfo.atom_types)
    driven_bonds = {
        canonical_bond_key(at[q[1]], at[q[2]]) for q in sysinfo.dihedrals
    }
    driven_idx = {tuple(int(i) for i in q) for q in sysinfo.dihedrals}
    driven_idx |= {tuple(reversed(q)) for q in list(driven_idx)}
    out: List[Any] = []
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
    gt, instances, side: str = "mm", include_geometries: bool = False,
    table: Optional[np.ndarray] = None,
) -> List:
    """``SamplePoint``s whose ``angles_instances`` match ``instances``.

    ``include_geometries=True`` attaches ``geom_ref``/``geom_mm`` to every
    point, which lets ``build_fit_data`` verify the instance keying
    **geometrically** -- re-measuring each instance from its own quartet
    instead of trusting its position (item 6).  Without it the keying is only
    partially verified and a permutation that leaves the driven positions
    alone is undetectable.  Costs memory, not time.

    ``table`` is :func:`measure_instance_angles`'s output for the same
    ``instances`` and ``side``, when the caller already has it; it is measured
    here otherwise.  Passing it changes nothing but the cost.
    """
    if table is None:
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


# ==========================================================================
# the whole design, as the published floor builds it
# ==========================================================================


@dataclass
class ConsistentDesign:
    """Everything a consistent ``shared`` fit of one grid needs.

    ``points`` carry the type-level ``E_MM`` and ``angles_instances`` keyed by
    position in ``instances``; ``table`` is those angles on every node (NaN
    where the node failed) and ``blocks`` the same table grouped by quartet,
    which is what the model surface is evaluated on.
    """

    specs: List[Any]
    instances: List[Any]
    points: List[Any]
    table: np.ndarray
    blocks: Dict[str, np.ndarray]

    @property
    def n_instances(self) -> int:
        return len(self.instances)


def consistent_design(
    gt, sysinfo, include_geometries: bool = True
) -> ConsistentDesign:
    """The published floor's specs, instance list, points and angle blocks.

    ``gt`` must have been loaded with ``zeroing="type"`` and geometries, so
    that ``E_MM`` and the instance list refer to the same set of torsions.
    ``include_geometries=True`` (the reference floor's setting) lets
    ``build_fit_data`` verify the instance keying geometrically (item 6).

    Raises
    ------
    ValueError
        If ``gt`` was loaded with index-level ``E_MM``, since pairing the
        type-level instance list with an index-level ``E_MM`` is the mirror
        image of the inconsistency this exists to remove.
    """
    if str(gt.meta.get("zeroing")) != "atom_types":
        raise ValueError(
            "consistent_full_grid_fit needs the type-level E_MM surface: load "
            f"with load_ground_truth({gt.name!r}, zeroing='type', "
            "with_geometries=True). This grid carries "
            f"zeroing={gt.meta.get('zeroing')!r}."
        )
    instances = instances_on_zeroed_type_bonds(gt, sysinfo)
    table = measure_instance_angles(gt, instances, side="mm")
    points = points_with_instances(
        gt, instances, side="mm", include_geometries=include_geometries,
        table=table,
    )
    return ConsistentDesign(
        specs=specs_from_grid(gt),
        instances=instances,
        points=points,
        table=table,
        blocks=angle_blocks_for(instances, table),
    )


# ==========================================================================
# where a grid's topology and type-level surface are
# ==========================================================================


def typelevel_files(name: str, root: Optional[str] = None) -> Tuple[bool, str]:
    """Whether grid ``name`` has a type-level ``E_MM`` sidecar and geometries.

    Returns ``(available, reason)``; ``reason`` names the missing file.
    ``root`` is resolved exactly as :func:`loader.load_ground_truth` does.
    """
    from benchmarks.ground_truth.loader import _resolve_root

    where = _resolve_root(root, "default")
    side = os.path.join(where, f"{name}_emm_typelevel.npz")
    geoms = os.path.join(where, f"{name}_geoms.npz")
    if not os.path.isfile(side):
        return False, f"no type-level E_MM sidecar ({side})"
    if not os.path.isfile(geoms):
        return False, f"no stored geometries ({geoms})"
    return True, ""


def grid_system(name: str):
    """The ``ValidationSystem`` a grid's consistent instance list is built from.

    The development grids (``generate.GRIDS``) use the topology cached under
    ``benchmarks/ground_truth/work/`` (:func:`systems.cached_only`); the item
    7 grids (``benchmarks/unseen/molecules.py``) use
    :func:`export_grid.unseen_system`, which falls back to the shipped
    ``topology/`` files.  Returns ``None`` for a name in neither list, or
    when the topology is not on disk.

    This is the one resolver: ``benchmarks/validation/floor_definition.py``
    and ``floor_lottery.py`` call it too, so the published floors and the
    CLI's are built on the same system.
    """
    from benchmarks.ground_truth.generate import GRIDS

    if name in GRIDS:
        from benchmarks.validation.systems import cached_only

        return cached_only(name)
    from benchmarks.unseen.molecules import MOLECULES

    if name in MOLECULES:
        from benchmarks.unseen.export_grid import unseen_system

        return unseen_system(name)
    return None
