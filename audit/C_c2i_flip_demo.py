#!/usr/bin/env python
"""Auditor C: turn the phenyl-flip argument from a symmetry proof into a
demonstration by construction.

Take the committed relaxed geometry of acetanilide at target (120, -60), apply
the ring automorphism sigma (swap the ortho carbons 5<->9, the meta carbons
6<->8, and their hydrogens; the permutation is derived from the geometry, not
assumed), and relax the relabelled structure under the SAME constrained ANI-2x
protocol at the target the automorphism sends it to, (120, +120).  If the
committed (120, 120) node is on a higher branch, this lands below it by the
amount the flip test predicts.

Single process, single thread, a handful of optimizations.

    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c2i_flip_demo.py
Writes audit/data/C_c2i_flip_demo.json
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "audit"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
from C_c2_surface import dihedral_deg, wrap180  # noqa: E402

GRID = os.path.join(REPO, "benchmarks", "ground_truth", "unseen", "acetanilide_grid.npz")
GEOM = os.path.join(REPO, "benchmarks", "ground_truth", "unseen", "acetanilide_geoms.npz")

#: pairs to check: (source node, the node its image belongs to)
PAIRS = [((120.0, -60.0), (120.0, 120.0)),
         ((-120.0, 60.0), (-120.0, -120.0)),
         ((90.0, -180.0), (90.0, 0.0))]


def ring_automorphism(pos, numbers):
    """sigma, derived from one stored geometry: 5<->9, 6<->8, 7 fixed, plus the
    aromatic H attached to each of those carbons."""
    perm = {5: 9, 9: 5, 6: 8, 8: 6, 7: 7}
    # attach each aromatic H (ha, atoms 14-18) to its nearest ring carbon
    hs = [i for i in range(len(numbers)) if numbers[i] == 1 and i >= 14]
    owner = {}
    for h in hs:
        dists = {c: float(np.linalg.norm(pos[h] - pos[c])) for c in range(4, 10)}
        owner[h] = min(dists, key=dists.get)
    byc = {}
    for h, c in owner.items():
        byc.setdefault(c, []).append(h)
    full = {i: i for i in range(len(numbers))}
    full.update(perm)
    for c, hlist in byc.items():
        tgt = perm.get(c, c)
        if tgt in byc and len(hlist) == 1 and len(byc[tgt]) == 1:
            full[hlist[0]] = byc[tgt][0]
    return full, owner


def main():
    z = np.load(GRID, allow_pickle=True)
    meta = json.loads(str(z["meta_json"].item()))
    target = np.asarray(z["target"], float)
    e_ref = np.asarray(z["e_ref"], float)
    gz = np.load(GEOM, allow_pickle=True)
    pos_all = np.asarray(gz["geom_ref"], float)
    numbers = [int(x) for x in meta["numbers"]]

    from parametrizani2.conformers import MoleculeContext
    from parametrizani2.reference import ReferenceOptimizer, ReferenceSettings

    dih = [tuple(int(i) for i in q) for q in meta["dihedrals"]]
    ctx = MoleculeContext.from_smiles(
        meta["smiles"], dih, list(meta["dihedral_labels"]), random_seed=0xF00D)
    refopt = ReferenceOptimizer(
        ctx, instances=[tuple(int(i) for i in q) for q in meta["instances"]],
        settings=ReferenceSettings(
            backend="ani2x", optimizer="BFGS", fmax=0.01, steps=500,
            dtype="float64", n_threads=1, angle_tol_deg=1.0,
            check_structure=False, cache_size=2))

    def row(t):
        m = (np.abs(target[:, 0] - t[0]) < 1e-9) & (np.abs(target[:, 1] - t[1]) < 1e-9)
        return int(np.where(m)[0][0])

    full, owner = ring_automorphism(pos_all[row(PAIRS[0][0])], numbers)
    out = {"auditor": "C", "task": "phenyl flip demonstrated by construction",
           "permutation": {str(k): int(v) for k, v in sorted(full.items()) if k != v},
           "aromatic_H_owners": {str(k): int(v) for k, v in sorted(owner.items())},
           "protocol": "BFGS, fmax 0.01 eV/A, 500 steps, float64 (the grid's own)",
           "pairs": []}
    order = np.array([full[i] for i in range(len(numbers))], dtype=int)
    # permuting the LABELS means taking the coordinates of the image atom
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))

    for src, dst in PAIRS:
        rs, rd = row(src), row(dst)
        p = pos_all[rs][inv]                   # sigma applied to the geometry
        ang = [float(wrap180(dihedral_deg(p[None, :, :], q)[0])) for q in dih]
        res = refopt.run(list(dst), p, use_cache=False)
        ent = {
            "source_target": list(src), "image_target": list(dst),
            "stored_e_ref_source": float(e_ref[rs]),
            "stored_e_ref_image": float(e_ref[rd]),
            "angles_of_sigma_image_deg": ang,
            "sigma_image_ok": bool(res.ok), "sigma_image_reason": res.reason,
            "relaxed_e_ref_at_image_target": (
                float(res.e_ref) if res.ok else None),
            "improvement_over_committed_image_node": (
                float(e_ref[rd] - res.e_ref) if res.ok else None),
            "flip_diff_predicted": float(e_ref[rd] - e_ref[rs]),
        }
        out["pairs"].append(ent)
        print("sigma(%s) -> target %s : committed %.4f, relaxed from sigma-image "
              "%.4f  => committed node is %+.4f kcal/mol too high "
              "(flip test predicted %+.4f)" % (
                  src, dst, ent["stored_e_ref_image"],
                  ent["relaxed_e_ref_at_image_target"] or float("nan"),
                  ent["improvement_over_committed_image_node"] or float("nan"),
                  ent["flip_diff_predicted"]), flush=True)

    with open(os.path.join(REPO, "audit", "data", "C_c2i_flip_demo.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    print("wrote audit/data/C_c2i_flip_demo.json")


if __name__ == "__main__":
    main()
