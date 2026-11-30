#!/usr/bin/env python
"""Auditor C: assumption-light LOWER BOUNDS on each grid's reference error.

A committed ``e_ref`` is the lowest constrained ANI-2x minimum that `n_starts`
embeddings reached, so its error against the true relaxed surface is
**one-sided**: ``e_ref = E_true + e`` with ``e >= 0``.  Given an exact symmetry
that maps node i to node p(i) with ``E_true(i) = E_true(p(i))``, the member of
the pair with the HIGHER stored energy is provably wrong by at least the
difference:

    if e_ref(i) > e_ref(p(i)) then  e_i >= e_ref(i) - e_ref(p(i)) - slack_i.

Two exact symmetries are used: the mirror (every grid; slack 0, reflection is
exact) and acetanilide's phenyl 180 deg flip (30 deg grid only; slack from the
ring's relaxed internal asymmetry, see C_c2f_ringflip_rigorous.py).

The bound is reported as an RMS over all nodes, so it is directly comparable
with a full-grid-fit RMSE.  It is a LOWER bound: errors shared by both members
of every pair are invisible to it.

    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c2g_error_bounds.py
Writes audit/data/C_c2g_error_bounds.json
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "audit"))
from C_c2_surface import GRIDS, GEOMS, dihedral_deg, wrap180, node_index, flat_of  # noqa: E402

GT = os.path.join(REPO, "benchmarks", "ground_truth")
#: the floor reports/SUMMARY.md s4 quotes for each molecule
FLOOR = {"butane": 0.0092, "butanol": 0.2158, "ccssco": 1.5006,
         "acetanilide": 0.7806, "glycol": 0.6545}


def bound(vals, part, slack=None):
    """RMS over all nodes of the provable per-node error, from one symmetry."""
    diff = vals[part] - vals            # E(partner) - E(node)
    lb = -diff                          # positive where this node is the higher one
    if slack is not None:
        lb = lb - slack
    lb = np.where(np.isfinite(lb), np.maximum(lb, 0.0), 0.0)
    return {
        "rms": float(np.sqrt(np.mean(lb ** 2))),
        "centred_rms": float(np.sqrt(np.mean((lb - lb.mean()) ** 2))),
        "max": float(lb.max()),
        "mean": float(lb.mean()),
        "n_nodes_provably_wrong_above_0.05": int(np.sum(lb > 0.05)),
        "n_nodes_provably_wrong_above_0.5": int(np.sum(lb > 0.5)),
        "n_nodes_provably_wrong_above_2.0": int(np.sum(lb > 2.0)),
        "_lb": lb,
    }


def main():
    res = {"auditor": "C", "task": "lower bounds on the reference error", "grids": {}}
    for name in GRIDS:
        z = np.load(GRIDS[name], allow_pickle=True)
        meta = json.loads(str(z["meta_json"].item()))
        step = float(meta["grid_step_deg"])
        target = np.asarray(z["target"], float)
        ok = np.asarray(z["ok"], bool)
        k, n, _ = node_index(target, step)
        lut = {int(f): r for r, f in enumerate(flat_of(k, n))}
        mpart = np.array([lut[int(f)] for f in flat_of(np.mod(-k, n), n)], dtype=np.int64)
        e_ref = np.where(ok, np.asarray(z["e_ref"], float), np.nan)
        e_mm = np.where(ok, np.asarray(z["e_mm"], float), np.nan)
        entry = {"n_nodes": int(target.shape[0]),
                 "reported_floor": FLOOR.get(name),
                 "mirror_bound_e_ref": bound(e_ref, mpart),
                 "mirror_bound_e_mm": bound(e_mm, mpart)}

        if name == "acetanilide":
            sh = int(round(180.0 / step))
            kp = k.copy()
            kp[:, 1] = np.mod(kp[:, 1] + sh, n)
            fpart = np.array([lut[int(f)] for f in flat_of(kp, n)], dtype=np.int64)
            gz = np.load(GEOMS[name], allow_pickle=True)
            pos = np.asarray(gz["geom_ref"], float)
            eps = wrap180(dihedral_deg(pos, (1, 3, 4, 9))
                          - dihedral_deg(pos, (1, 3, 4, 5)) - 180.0)
            kup, kdn = k.copy(), k.copy()
            kup[:, 1] = np.mod(kup[:, 1] + 1, n)
            kdn[:, 1] = np.mod(kdn[:, 1] - 1, n)
            up = np.array([lut[int(f)] for f in flat_of(kup, n)], dtype=np.int64)
            dn = np.array([lut[int(f)] for f in flat_of(kdn, n)], dtype=np.int64)
            g = np.maximum(np.abs(e_ref[up] - e_ref), np.abs(e_ref - e_ref[dn])) / step
            slack = np.abs(eps) * np.maximum(g, g[fpart])
            entry["flip_bound_e_ref"] = bound(e_ref, fpart, slack)
            # the two symmetries together: a node is at least as wrong as the
            # worst single-symmetry witness
            comb = np.maximum(entry["mirror_bound_e_ref"]["_lb"],
                              entry["flip_bound_e_ref"]["_lb"])
            entry["combined_bound_e_ref"] = {
                "rms": float(np.sqrt(np.mean(comb ** 2))),
                "centred_rms": float(np.sqrt(np.mean((comb - comb.mean()) ** 2))),
                "max": float(comb.max()),
                "n_above_0.05": int(np.sum(comb > 0.05)),
                "n_above_0.5": int(np.sum(comb > 0.5)),
                "n_above_2.0": int(np.sum(comb > 2.0)),
                "worst": [
                    {"target": [round(float(x), 1) for x in target[r]],
                     "provable_error_at_least": float(comb[r])}
                    for r in np.argsort(-comb)[:10]],
            }
        for v in list(entry.values()):
            if isinstance(v, dict):
                v.pop("_lb", None)
        res["grids"][name] = entry
        fl = FLOOR.get(name)
        print("%-16s mirror bound on e_ref: RMS %7.4f (max %7.3f, %3d nodes > 0.5)%s" % (
            name, entry["mirror_bound_e_ref"]["rms"],
            entry["mirror_bound_e_ref"]["max"],
            entry["mirror_bound_e_ref"]["n_nodes_provably_wrong_above_0.5"],
            ("  vs floor %.4f -> %.0f%% of it" % (fl, 100 * entry["mirror_bound_e_ref"]["rms"] / fl)) if fl else ""),
            flush=True)
        if "combined_bound_e_ref" in entry:
            c = entry["combined_bound_e_ref"]
            print("%-16s mirror+flip combined:   RMS %7.4f (max %7.3f, %3d nodes > 0.5)"
                  "  vs floor %.4f -> %.0f%% of it" % (
                      "", c["rms"], c["max"], c["n_above_0.5"], fl, 100 * c["rms"] / fl))
    with open(os.path.join(REPO, "audit", "data", "C_c2g_error_bounds.json"), "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    print("wrote audit/data/C_c2g_error_bounds.json")


if __name__ == "__main__":
    main()
