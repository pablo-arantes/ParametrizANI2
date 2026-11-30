#!/usr/bin/env python
"""Auditor G: what the EXPORTED force field does to the aromatic ring.

The shipped `shared` design mode fits every torsion instance in the molecule,
including the six ca-ca-ca-ca ring torsions, which never move on a scan of two
exocyclic torsions.  This minimises the molecule under (a) default GAFF2 and
(b) the exported topology, and reports how far the ring moves.

usage: python G_ringcheck.py <run_dir> <out.json>
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

REPO = "/Users/pabloarantes/Downloads/ParametrizANI2"
sys.path.insert(0, REPO)


def dihedral(p0, p1, p2, p3):
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(y, x)))


def minimize(prmtop, inpcrd_positions):
    import openmm
    from openmm import app, unit

    prm = app.AmberPrmtopFile(prmtop)
    system = prm.createSystem(nonbondedMethod=app.NoCutoff, constraints=None,
                              rigidWater=False, removeCMMotion=False)
    integ = openmm.VerletIntegrator(0.001)
    ctx = openmm.Context(system, integ,
                         openmm.Platform.getPlatformByName("CPU"))
    ctx.setPositions(np.asarray(inpcrd_positions) * unit.angstrom)
    e0 = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilocalorie_per_mole)
    openmm.LocalEnergyMinimizer.minimize(ctx, 1e-6, 20000)
    st = ctx.getState(getPositions=True, getEnergy=True)
    pos = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    e1 = st.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)
    return np.asarray(pos), e0, e1


def ring_quartets(mol2):
    """Every proper torsion whose four atoms are all aromatic ring carbons."""
    from parametrizani2 import topology as topo

    top = topo.read_mol2(mol2)
    types = list(top.atom_types)
    ring = [i for i, t in enumerate(types) if t == "ca"]
    bonds = set()
    for a, b in top.bonds:
        bonds.add((min(a, b), max(a, b)))

    def bonded(x, y):
        return (min(x, y), max(x, y)) in bonds

    out = []
    for a in ring:
        for b in ring:
            if not bonded(a, b):
                continue
            for c in ring:
                if c in (a, b) or not bonded(b, c):
                    continue
                for dd in ring:
                    if dd in (a, b, c) or not bonded(c, dd):
                        continue
                    q = (a, b, c, dd)
                    if q[::-1] in out:
                        continue
                    out.append(q)
    return out, types


def main():
    run = os.path.abspath(sys.argv[1])
    out_json = os.path.abspath(sys.argv[2])
    from parametrizani2 import store as st_mod

    st = st_mod.PointStore.open(os.path.join(run, "store"),
                                load_geometries=True)
    meta = st.meta
    mol2 = meta["mol2"]
    if not os.path.exists(mol2):
        mol2 = os.path.join(run, "prep", "ligand.mol2")
    default_prmtop = meta["prmtop"]
    if not os.path.exists(default_prmtop):
        default_prmtop = os.path.join(run, "prep", "amber", "SYS.prmtop")
    fitted_prmtop = os.path.join(run, "topology", "amber", "SYS.prmtop")

    quartets, types = ring_quartets(mol2)
    pts = [p for p in st.points if p.ok and p.geom_mm is not None]
    start = np.asarray(pts[0].geom_mm, dtype=float)

    res = {"run": run, "mol2": mol2,
           "default_prmtop": default_prmtop, "fitted_prmtop": fitted_prmtop,
           "ring_quartets": [list(q) for q in quartets],
           "start_target": [float(x) for x in pts[0].target]}

    for tag, prm in (("default_gaff2", default_prmtop), ("fitted", fitted_prmtop)):
        if not os.path.exists(prm):
            res[tag] = {"error": "missing " + prm}
            continue
        pos, e0, e1 = minimize(prm, start)
        ang = [dihedral(*[pos[i] for i in q]) for q in quartets]
        ang0 = [dihedral(*[start[i] for i in q]) for q in quartets]
        dev = [min(abs(a), abs(abs(a) - 180.0)) for a in ang]
        rmsd = float(np.sqrt(np.mean(np.sum((pos - start) ** 2, axis=1))))
        res[tag] = {
            "e_start_kcal": e0,
            "e_min_kcal": e1,
            "rmsd_to_start_A": rmsd,
            "ring_dihedrals_start_deg": [round(a, 3) for a in ang0],
            "ring_dihedrals_min_deg": [round(a, 3) for a in ang],
            "max_out_of_plane_deg": float(max(dev)) if dev else None,
            "rms_out_of_plane_deg": (float(np.sqrt(np.mean(np.square(dev))))
                                     if dev else None),
        }

    # the exported torsion table, default vs fitted, per atom-type quartet
    import parmed
    tab = {}
    for tag, prm in (("default_gaff2", default_prmtop), ("fitted", fitted_prmtop)):
        if not os.path.exists(prm):
            continue
        s = parmed.load_file(prm)
        d = {}
        for dih in s.dihedrals:
            if dih.improper:
                continue
            key = "-".join(sorted([dih.atom1.type, dih.atom4.type])
                           + sorted([dih.atom2.type, dih.atom3.type]))
            d.setdefault(key, set()).add(
                (int(dih.type.per), round(float(dih.type.phi_k), 4),
                 round(float(dih.type.phase), 2)))
        tab[tag] = {k: sorted(v) for k, v in sorted(d.items())}
    res["torsion_table"] = tab

    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2)
    for tag in ("default_gaff2", "fitted"):
        r = res.get(tag, {})
        print(tag, "max out-of-plane", r.get("max_out_of_plane_deg"),
              "rmsd", r.get("rmsd_to_start_A"),
              "dE", None if "e_min_kcal" not in r else
              round(r["e_min_kcal"] - r["e_start_kcal"], 3))
    print("wrote", out_json)


if __name__ == "__main__":
    main()
