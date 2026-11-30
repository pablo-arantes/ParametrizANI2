#!/usr/bin/env python
"""Auditor C: `acetanilide24` and `acetanilide24s8` are the same molecule, the
same atom order and the *same 225 targets* (verified), differing only in
n_starts (4 vs 8).  So one run of my 3 fresh independent starts bounds both
grids: `stored_bias` is recomputed against each grid's own `e_ref`.

    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c1_cross24.py
Writes audit/data/C_c1_cross24.json
"""
from __future__ import annotations
import json, os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")
run = json.load(open(os.path.join(REPO, "audit", "data", "C_c1_acetanilide24.json")))

out = {"auditor": "C",
       "task": "one 3-start run bounding both 24 deg grids",
       "source_run": "audit/data/C_c1_acetanilide24.json",
       "n_starts_mine": run["n_starts"],
       "start_base_seed": run["start_base_seed"], "grids": {}}

ta = np.load(os.path.join(GT, "acetanilide24_grid.npz"), allow_pickle=True)["target"]
tb = np.load(os.path.join(GT, "acetanilide24s8_grid.npz"), allow_pickle=True)["target"]
out["targets_identical"] = bool(np.array_equal(ta, tb))

for name, nst in (("acetanilide24", 4), ("acetanilide24s8", 8)):
    z = np.load(os.path.join(GT, f"{name}_grid.npz"), allow_pickle=True)
    e = np.asarray(z["e_ref"], float)
    bias, worst = [], []
    for r in run["rows"]:
        if r["best"] is None:
            continue
        b = float(e[r["index"]] - r["best"])
        bias.append(b)
        worst.append((b, r["index"], r["target"]))
    v = np.asarray(bias)
    pos = np.maximum(v, 0.0)
    worst.sort(key=lambda x: -x[0])
    out["grids"][name] = {
        "grid_n_starts": nst, "n_nodes_compared": int(v.size),
        "max_positive_bias": float(v.max()), "min_bias": float(v.min()),
        "rms_of_positive_part": float(np.sqrt(np.mean(pos ** 2))),
        "n_bias_above_0.05": int(np.sum(v > 0.05)),
        "n_bias_above_0.5": int(np.sum(v > 0.5)),
        "n_bias_above_1e-07": int(np.sum(v > 1e-07)),
        "frac_on_or_below_my_best": float(np.mean(v <= 1e-06)),
        "worst": [{"target": [round(x, 1) for x in t], "bias": b, "row": int(i)}
                  for b, i, t in worst[:6]],
    }
    g = out["grids"][name]
    print("%-18s (grid n_starts %d): max bias +%.4f, RMS of positive part %.4f, "
          "%d nodes > 0.05, %d > 0.5" % (
              name, nst, g["max_positive_bias"], g["rms_of_positive_part"],
              g["n_bias_above_0.05"], g["n_bias_above_0.5"]))
    for w in g["worst"][:3]:
        print("      target %s  bias %+.4f" % (w["target"], w["bias"]))

with open(os.path.join(REPO, "audit", "data", "C_c1_cross24.json"), "w") as fh:
    json.dump(out, fh, indent=1, sort_keys=True)
print("targets identical:", out["targets_identical"])
print("wrote audit/data/C_c1_cross24.json")
