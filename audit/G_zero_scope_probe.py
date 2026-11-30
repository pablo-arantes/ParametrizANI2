#!/usr/bin/env python
"""Auditor G: which quartets does `shared` export that `mm` never zeroed?

DESIGN 6.1: "The fit is only correct if mm.py zeroes exactly the same set that
topology.py zeroes in the frcmod ... If the two sets differ, E_MM is missing
energy the force field still contains (or vice versa) and the fitted series
silently absorbs the difference."

`shared` design mode fits -- and `update_frcmod` writes a DIHE record for --
EVERY quartet in the torsion inventory, while `TorsionInventory.zero_targets()`
(what mm.py zeroes, zero_scope="central_bond") covers only the quartets whose
CENTRAL BOND TYPE is driven.  A frcmod DIHE record replaces the gaff2.dat
value, so any quartet in the first set but not the second has its default
GAFF2 torsion removed from the exported force field while E_MM still
contained it.

This probe prints both sets for several molecules, using only
topology.prepare_molecule / resolve_dihedral_specs / build_torsion_inventory.

usage: python G_zero_scope_probe.py <out.json>
"""
from __future__ import annotations

import json
import os
import sys

REPO = "/Users/pabloarantes/Downloads/ParametrizANI2"
sys.path.insert(0, REPO)

from parametrizani2 import topology  # noqa: E402
from parametrizani2.types import DihedralSpec  # noqa: E402

CASES = [
    # name, smiles, driven index quartets  (as the project's own reports give them)
    ("butane",          "CCCC",              [(0, 1, 2, 3)]),
    ("butanol",         "CCCCO",             [(0, 1, 2, 3), (1, 2, 3, 4)]),
    ("ccssco",          "CCSSCO",            [(0, 1, 2, 3), (1, 2, 3, 4), (2, 3, 4, 5)]),
    ("glycol",          "OCCO",              [(4, 0, 1, 2), (0, 1, 2, 3), (1, 2, 3, 9)]),
    ("acetanilide",     "CC(=O)Nc1ccccc1",   [(0, 1, 3, 4), (1, 3, 4, 5)]),
    ("guaiacol_G",      "COc1ccccc1O",       [(0, 1, 2, 7), (2, 7, 8, 16)]),
    ("fluoroethanol_G", "OCCF",              [(0, 1, 2, 3), (4, 0, 1, 2)]),
]


def main():
    out_json = os.path.abspath(sys.argv[1])
    work = os.path.join(REPO, "audit", "G_runs", "zero_scope_probe")
    os.makedirs(work, exist_ok=True)
    res = {}
    for name, smiles, dih in CASES:
        try:
            prep = topology.prepare_molecule(smiles, os.path.join(work, name))
            specs = topology.resolve_dihedral_specs(
                prep.topology, [DihedralSpec(indices=q) for q in dih])
            inv = topology.build_torsion_inventory(prep.topology, specs)
            keys = sorted({i.quartet_key for i in inv.instances})
            zkeys = sorted(inv.zero_targets([s.quartet_key for s in specs]))
            res[name] = {
                "smiles": smiles,
                "dihedrals": [list(q) for q in dih],
                "driven_quartets": [s.quartet_key for s in specs],
                "n_instances": int(inv.n_instances),
                "inventory_quartets": keys,
                "zero_target_quartets": zkeys,
                "exported_but_not_zeroed": sorted(set(keys) - set(zkeys)),
                "n_exported_but_not_zeroed": len(set(keys) - set(zkeys)),
            }
            print(name, "inventory", len(keys), "zeroed", len(zkeys),
                  "-> exported-but-not-zeroed",
                  res[name]["exported_but_not_zeroed"])
        except Exception as exc:  # noqa: BLE001
            res[name] = {"error": f"{type(exc).__name__}: {exc}"}
            print(name, "ERROR", exc)
    json.dump(res, open(out_json, "w"), indent=2)
    print("wrote", out_json)


if __name__ == "__main__":
    main()
