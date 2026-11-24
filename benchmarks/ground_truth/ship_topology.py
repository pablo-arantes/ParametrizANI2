#!/usr/bin/env python
"""
Build, verify and **ship** the ground-truth topologies, and the type-level
torsion-instance list.

Two defects of the benchmark are fixed here (``reports/SUMMARY.md``
limitation 6):

1. **The grids did not ship their topology.** They stored ``E_MM``, measured
   on a GAFF2 prmtop built from AM1-BCC charges, without shipping the prmtop.
   Reproducing ``E_MM`` at the stored geometry therefore required re-running
   ``antechamber``, and a 0.134 kcal/mol discrepancy on butanol was left
   unexplained.  ``benchmarks/ground_truth/topology/`` now carries the
   ``prmtop``, ``mol2`` and ``frcmod`` of each grid, and
   ``loader.prmtop_path(name)`` returns it.

2. **The stored instance list is the atom-INDEX set, while zeroing is at the
   atom-TYPE level.** ``generate.torsion_instances`` enumerates the quartets
   sharing a driven *central bond* (18 on butanol).  ``mm.py`` zeroes every
   torsion whose *type* quartet matches a driven one, which on butanol is 27
   torsions: the extra 9 are the ``hc-c3-c3-hc``-type terms on the **other**
   C-C bonds of the chain, which share the type quartet without sharing the
   bond.  Nothing was wrong so far only because the methyl hydrogens are
   symmetric, so those nine terms contribute a constant.  The type-level list
   is computed here with ``topology.build_torsion_inventory`` -- the same code
   ``mm.py`` zeroes with -- and shipped next to the prmtop.

This script computes nothing physical: ``antechamber``/``parmchk2``/``tleap``
are deterministic given the same input geometry, and the input geometry is the
grids' own ETKDGv3 seed ``0xF00D`` template, so the rebuilt topology is
verified against the atom types recorded inside each committed NPZ and the
script refuses to ship a mismatch.

Usage
-----
    python benchmarks/ground_truth/ship_topology.py
    python benchmarks/ground_truth/ship_topology.py --molecule butanol
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.generate import (  # noqa: E402
    GRIDS,
    build_topology,
    torsion_instances,
)
from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from parametrizani2.topology import (  # noqa: E402
    build_torsion_inventory,
    read_mol2,
    resolve_dihedral_specs,
)
from parametrizani2.types import DihedralSpec  # noqa: E402

logger = logging.getLogger("ship_topology")

#: where the committed topologies live
TOPOLOGY_DIR = os.path.join(HERE, "topology")

#: the resumable work tree (gitignored)
WORK_ROOT = os.path.join(REPO, "work", "ground_truth")


def type_level_instances(spec, mol2_path: str, molblock: str) -> Dict[str, Any]:
    """The instance list ``mm.py`` actually zeroes, at the atom-TYPE level.

    ``index_level`` is what the committed NPZ stores: the quartets sharing a
    driven **central bond by atom index**, which is also what
    ``generate.OpenMMEngine`` zeroed (``(p2, p3) in central``).

    ``type_level`` is ``inventory.zero_targets(driven_quartet_keys)`` expanded
    to instances - every torsion whose atom-type quartet rides on a driven
    central **type** bond.  This is the set ``mm.RestrainedMinimizer`` zeroes
    at its default ``zeroing="atom_types"`` and the set ``update_frcmod``
    writes ``k = 0`` for, so it is the set the exported force field actually
    flattens.
    """
    topology = read_mol2(mol2_path)
    specs = resolve_dihedral_specs(
        topology,
        [
            DihedralSpec(indices=tuple(int(i) for i in q), name=str(label))
            for q, label in zip(spec.dihedrals, spec.labels)
        ],
    )
    inv = build_torsion_inventory(topology, specs)
    driven_keys = inv.driven_quartet_keys
    zero_keys = inv.zero_targets(driven_keys)
    type_level = [
        inst for inst in inv.instances if inst.quartet_key in set(zero_keys)
    ]
    index_level = torsion_instances(molblock, spec.dihedrals)
    index_canon = {
        min(tuple(q), tuple(reversed(tuple(q)))) for q in index_level
    }
    return {
        "quartet_keys": [s.quartet_key for s in specs],
        "driven_quartet_keys": list(driven_keys),
        "zero_target_quartet_keys": list(zero_keys),
        "atom_types": list(topology.atom_types),
        "n_all_proper_torsions": inv.n_instances,
        "n_index_level": len(index_level),
        "index_level": [list(map(int, q)) for q in index_level],
        "n_type_level": len(type_level),
        "type_level": [
            {
                "indices": [int(i) for i in inst.indices],
                "quartet_key": inst.quartet_key,
                "is_driven": bool(inst.is_driven),
                "in_index_level": bool(
                    min(tuple(inst.indices), tuple(reversed(tuple(inst.indices))))
                    in index_canon
                ),
            }
            for inst in type_level
        ],
        "n_type_level_not_in_index_level": int(
            sum(
                1
                for inst in type_level
                if min(tuple(inst.indices), tuple(reversed(tuple(inst.indices))))
                not in index_canon
            )
        ),
        "instances_per_quartet": {
            k: len(v) for k, v in sorted(inv.by_quartet.items())
        },
    }


def ship(name: str, force: bool = False) -> Dict[str, Any]:
    """Build the topology for one grid, verify it, copy it next to the NPZ."""
    spec = GRIDS[name]
    work_dir = os.path.join(WORK_ROOT, name)
    topo = build_topology(spec, work_dir, force=force)

    gt = load_ground_truth(name)
    want_types = [str(t) for t in gt.meta["atom_types"]]
    want_numbers = [int(z) for z in gt.meta["numbers"]]
    got_types = [str(t) for t in topo["atom_types"]]
    got_numbers = [int(z) for z in topo["numbers"]]
    if got_numbers != want_numbers:
        raise RuntimeError(
            f"{name}: rebuilt topology has a different atom order than the "
            f"committed grid.\n  grid  : {want_numbers}\n  rebuilt: {got_numbers}"
        )
    if got_types != want_types:
        raise RuntimeError(
            f"{name}: rebuilt topology has different GAFF2 atom types than the "
            f"committed grid; refusing to ship it.\n"
            f"  grid   : {want_types}\n  rebuilt: {got_types}"
        )

    os.makedirs(TOPOLOGY_DIR, exist_ok=True)
    shipped: Dict[str, str] = {}
    for key, ext in (("prmtop", "prmtop"), ("mol2", "mol2"), ("frcmod", "frcmod")):
        src = topo[key]
        dst = os.path.join(TOPOLOGY_DIR, f"{name}.{ext}")
        shutil.copyfile(src, dst)
        shipped[key] = os.path.relpath(dst, REPO)

    inst = type_level_instances(spec, topo["mol2"], topo["molblock"])
    inst_path = os.path.join(TOPOLOGY_DIR, f"{name}_instances.json")
    with open(inst_path, "w") as fh:
        json.dump(
            {
                "molecule": name,
                "smiles": spec.smiles,
                "dihedrals": [list(map(int, q)) for q in spec.dihedrals],
                "dihedral_labels": list(spec.labels),
                "note": (
                    "index_level is what the committed NPZ stores in "
                    "meta['instances'] (quartets sharing a driven central "
                    "bond); type_level is what mm.py zeroes (every torsion "
                    "whose atom-type quartet matches a driven one). They "
                    "differ, and the difference is the defect "
                    "reports/SUMMARY.md limitation 6 records."
                ),
                **inst,
            },
            fh,
            indent=2,
        )
    shipped["instances"] = os.path.relpath(inst_path, REPO)

    out = {
        "molecule": name,
        "natoms": topo["natoms"],
        "atom_types": got_types,
        "atom_types_match_grid": True,
        "n_index_level_instances": inst["n_index_level"],
        "n_type_level_instances": inst["n_type_level"],
        "quartet_keys": inst["quartet_keys"],
        "shipped": shipped,
        "sizes": {
            k: os.path.getsize(os.path.join(REPO, v)) for k, v in shipped.items()
        },
    }
    logger.info(
        "%s: %d atoms, %d index-level vs %d type-level instances, shipped %s",
        name,
        out["natoms"],
        out["n_index_level_instances"],
        out["n_type_level_instances"],
        ", ".join(sorted(shipped)),
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=sorted(GRIDS) + ["all"])
    ap.add_argument("--force", action="store_true", help="rebuild, do not reuse cache")
    ap.add_argument(
        "--out",
        default=os.path.join(REPO, "reports", "data", "ground_truth_topology.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    names = sorted(GRIDS) if args.molecule == "all" else [args.molecule]
    results = {n: ship(n, force=args.force) for n in names}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(
            {
                "generated_by": "benchmarks/ground_truth/ship_topology.py",
                "topology_dir": os.path.relpath(TOPOLOGY_DIR, REPO),
                "grids": results,
            },
            fh,
            indent=2,
        )
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
