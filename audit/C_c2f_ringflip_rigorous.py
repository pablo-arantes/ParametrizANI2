#!/usr/bin/env python
"""Auditor C: the phenyl-flip symmetry violation, net of the test's own slack.

The 180 deg rotation of acetanilide's mono-substituted ring is a graph
automorphism sigma (it swaps the ortho carbons 5 and 9).  An ANI energy is
invariant under relabelling identical atoms, so for every relaxed structure x
at phi2 = t there is a structure sigma(x) of **identical energy** whose driven
angle, measured on the same quartet (1,3,4,5), is

    dihedral(1,3,4,9)[x] = t + 180 + eps(x),

where eps is the ring's relaxed internal asymmetry.  So the exact statement is
``E(t + 180 + eps) = E(t)``, not ``E(t + 180) = E(t)``: the test carries a
slack of ``|eps| * |dE/dphi2|``.  Measured here per node:

    eps_i      from the stored geometry
    g_i        |dE/dphi2| from the larger one-sided difference / step
    slack_i    |eps_i| * max(g_i, g_partner)
    excess_i   max(|E(partner) - E(i)| - slack_i, 0)

``excess`` is a symmetry violation that the ring's own distortion cannot
explain.  ``E_MM`` is carried through as a control: its ring is symmetric by
construction and its mirror violation is 6e-04, so whatever excess it shows is
residual slack in the method itself.

    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c2f_ringflip_rigorous.py
Writes audit/data/C_c2f_ringflip.json
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "audit"))
from C_c2_surface import GRIDS, GEOMS, dihedral_deg, wrap180, node_index, flat_of, stats  # noqa: E402

GT = os.path.join(REPO, "benchmarks", "ground_truth")


def main():
    res = {"auditor": "C", "task": "phenyl-flip violation net of slack", "grids": {}}
    for name in ("acetanilide",):   # only the 30 deg grid has 180 deg on a node
        z = np.load(GRIDS[name], allow_pickle=True)
        meta = json.loads(str(z["meta_json"].item()))
        step = float(meta["grid_step_deg"])
        d = int(meta["d"])
        target = np.asarray(z["target"], float)
        ok = np.asarray(z["ok"], bool)
        k, n, _ = node_index(target, step)
        lut = {int(f): r for r, f in enumerate(flat_of(k, n))}

        def sh(ax, s):
            kp = k.copy()
            kp[:, ax] = np.mod(kp[:, ax] + s, n)
            return np.array([lut[int(f)] for f in flat_of(kp, n)], dtype=np.int64)

        shift = int(round(180.0 / step))
        kp = k.copy()
        kp[:, 1] = np.mod(kp[:, 1] + shift, n)
        part = np.array([lut[int(f)] for f in flat_of(kp, n)], dtype=np.int64)

        gz = np.load(GEOMS[name], allow_pickle=True)
        pos = np.asarray(gz["geom_ref"], float)
        eps = wrap180(dihedral_deg(pos, (1, 3, 4, 9))
                      - dihedral_deg(pos, (1, 3, 4, 5)) - 180.0)

        zt = np.load(os.path.join(GT, "unseen", f"{name}_emm_typelevel.npz"),
                     allow_pickle=True)
        surfaces = {
            "e_ref": np.where(ok, np.asarray(z["e_ref"], float), np.nan),
            "e_mm_control": np.where(ok, np.asarray(zt["e_mm"], float), np.nan),
        }
        surfaces["delta_type"] = surfaces["e_ref"] - surfaces["e_mm_control"]

        entry = {"step_deg": step, "n_nodes": int(target.shape[0]),
                 "eps_deg": stats(eps, extra_thresholds=(1.0, 3.0, 6.0))}
        up, dn = sh(1, 1), sh(1, -1)
        for key, vals in surfaces.items():
            g = np.maximum(np.abs(vals[up] - vals), np.abs(vals - vals[dn])) / step
            slack = np.abs(eps) * np.maximum(g, g[part])
            flip = vals[part] - vals
            excess = np.maximum(np.abs(flip) - slack, 0.0)
            entry[key] = {
                "flip_diff": stats(flip),
                "slack_kcal": stats(slack, extra_thresholds=(0.05, 0.5)),
                "excess": stats(excess, extra_thresholds=(0.05, 0.5)),
                "excess_rms": float(np.sqrt(np.nanmean(excess ** 2))),
                "n_excess_above_0.05": int(np.nansum(excess > 0.05)),
                "n_excess_above_0.5": int(np.nansum(excess > 0.5)),
                "worst": [
                    {"row": int(r), "target": [round(float(x), 1) for x in target[r]],
                     "partner_target": [round(float(x), 1) for x in target[part[r]]],
                     "flip_diff": float(flip[r]), "slack": float(slack[r]),
                     "excess": float(excess[r]), "eps_deg": float(eps[r])}
                    for r in np.argsort(-np.nan_to_num(excess))[:8]],
            }
        res["grids"][name] = entry
        print("eps deg: rms %.3f max %.3f" % (
            entry["eps_deg"]["rms"], entry["eps_deg"]["max_abs"]))
        for key in ("e_ref", "delta_type", "e_mm_control"):
            e = entry[key]
            print("%-14s |flip| rms %7.4f | slack rms %7.4f max %7.4f | EXCESS rms "
                  "%7.4f max %7.4f, >0.05 at %3d nodes, >0.5 at %3d" % (
                      key, e["flip_diff"]["rms"], e["slack_kcal"]["rms"],
                      e["slack_kcal"]["max_abs"], e["excess_rms"],
                      e["excess"]["max_abs"], e["n_excess_above_0.05"],
                      e["n_excess_above_0.5"]))
    with open(os.path.join(REPO, "audit", "data", "C_c2f_ringflip.json"), "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    print("wrote audit/data/C_c2f_ringflip.json")


if __name__ == "__main__":
    main()
