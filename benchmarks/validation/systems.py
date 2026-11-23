"""Shared, cached topologies for the Phase 3 validation.

The ground-truth grids were generated against a specific GAFF2 topology whose
atom order is ``Chem.AddHs(Chem.MolFromSmiles(smiles))`` and is *verified* to
survive into the prmtop.  Every Phase 3 task that touches the MM side or the
export side has to use that same topology, otherwise the stored dihedral
indices address different atoms.

So this module reuses ``benchmarks.ground_truth.generate.build_topology``
rather than re-deriving one, and caches into the gitignored
``benchmarks/ground_truth/work/<name>/`` the generator already uses.

    from benchmarks.validation.systems import get_system
    sysinfo = get_system("butanol")
    sysinfo.prmtop, sysinfo.inventory, sysinfo.specs
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

WORK_ROOT = os.path.join(REPO, "benchmarks", "ground_truth", "work")

__all__ = ["ValidationSystem", "get_system", "available_systems"]


@dataclass
class ValidationSystem:
    """One molecule, built exactly as the ground-truth grid was built."""

    name: str
    smiles: str
    work_dir: str
    prmtop: str
    inpcrd: str
    mol2: str
    frcmod: str
    atom_types: List[str]
    numbers: List[int]
    dihedrals: Tuple[Tuple[int, int, int, int], ...]
    labels: Tuple[str, ...]
    step_deg: float
    info: Dict[str, Any] = field(default_factory=dict)
    _specs: Optional[List[Any]] = None
    _inventory: Optional[Any] = None

    @property
    def d(self) -> int:
        return len(self.dihedrals)

    @property
    def specs(self) -> List[Any]:
        """``DihedralSpec`` per driven dihedral, typed from the mol2."""
        if self._specs is None:
            from parametrizani2.topology import read_mol2, resolve_dihedral_specs
            from parametrizani2.types import DihedralSpec

            topo = read_mol2(self.mol2)
            bare = [
                DihedralSpec(indices=q, name=label)
                for q, label in zip(self.dihedrals, self.labels)
            ]
            self._specs = list(resolve_dihedral_specs(topo, bare))
        return self._specs

    @property
    def inventory(self) -> Any:
        """``TorsionInventory`` over the whole molecule."""
        if self._inventory is None:
            from parametrizani2.topology import build_torsion_inventory, read_mol2

            topo = read_mol2(self.mol2)
            self._inventory = build_torsion_inventory(topo, self.specs)
        return self._inventory

    @property
    def quartet_keys(self) -> List[str]:
        return [s.quartet_key for s in self.specs]


def available_systems() -> List[str]:
    from benchmarks.ground_truth.generate import GRIDS

    return sorted(GRIDS)


def get_system(name: str, force: bool = False) -> ValidationSystem:
    """Build (or reuse) the GAFF2 topology for one ground-truth molecule."""
    from benchmarks.ground_truth.generate import GRIDS, build_topology

    if name not in GRIDS:
        raise KeyError(f"unknown system {name!r}; have {sorted(GRIDS)}")
    spec = GRIDS[name]
    work_dir = os.path.join(WORK_ROOT, name)
    info = build_topology(spec, work_dir, force=force)
    return ValidationSystem(
        name=name,
        smiles=spec.smiles,
        work_dir=work_dir,
        prmtop=info["prmtop"],
        inpcrd=info["inpcrd"],
        mol2=info["mol2"],
        frcmod=info["frcmod"],
        atom_types=list(info["atom_types"]),
        numbers=list(info["numbers"]),
        dihedrals=tuple(tuple(int(i) for i in q) for q in spec.dihedrals),
        labels=tuple(spec.labels),
        step_deg=float(spec.step_deg),
        info=info,
    )


def have_ambertools() -> bool:
    from parametrizani2.topology import ambertools_available

    return bool(ambertools_available())


def cached_only(name: str) -> Optional[ValidationSystem]:
    """Return the system **only if** its topology is already on disk.

    Used by tests, so that a bare checkout skips instead of spending a
    minute of ``sqm`` time inside the test suite.
    """
    import json

    work_dir = os.path.join(WORK_ROOT, name)
    cached = os.path.join(work_dir, "topology.json")
    if not os.path.isfile(cached):
        return None
    try:
        with open(cached) as fh:
            info = json.load(fh)
        if not all(os.path.exists(info[k]) for k in ("prmtop", "mol2", "frcmod")):
            return None
    except Exception:  # noqa: BLE001
        return None
    return get_system(name)
