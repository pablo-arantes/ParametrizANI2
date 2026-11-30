"""E: the coupling-vs-coverage decomposition, re-measured.

For each training set T (the fixed-slice grid lines, the relaxed multi-start
scan points, v1's warm-start chain points):

  separate            d independent 1-D fits on T
  joint_same_points   one d-dimensional fit on exactly T
  joint_random        one d-dimensional fit on |T| random usable nodes
                      (median over --draws seeds)

  effect of FITTING JOINTLY = separate - joint_same_points
  effect of COVERAGE        = joint_same_points - joint_random

Scored held out (the grid-line training nodes are excluded from the
evaluation set; relaxed scan points are off-grid, so nothing to exclude).
Both fitter configurations, both design modes, both grid variants -- which
also tests the project's pre-registered prediction that the coverage term
shrinks on the rebuilt (multi-start) grids.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import E_lib as L

REPO = L.REPO
DRAWS = int(os.environ.get("E_DRAWS", "25"))
SCANS = {
    ("butanol", "singlestart"): ("reports/data/relaxed_scans_butanol.json",
                                 "reports/data/relaxed_scans_v1chain_butanol.json"),
    ("ccssco", "singlestart"): ("reports/data/relaxed_scans_ccssco.json",
                                "reports/data/relaxed_scans_v1chain_ccssco.json"),
    ("butanol", "default"): ("audit/data/E_scans_butanol_default_ms4.json",
                             "audit/data/E_scans_butanol_default_v1chain.json"),
    ("ccssco", "default"): ("audit/data/E_scans_ccssco_default_ms4.json",
                            "audit/data/E_scans_ccssco_default_v1chain.json"),
}
out = {"draws": DRAWS, "cells": {}}
for (mol, variant), (sp, cp) in SCANS.items():
    if not os.path.exists(os.path.join(REPO, sp)):
        print(f"skip {mol}/{variant}: {sp} missing", flush=True)
        continue
    g = L.load_grid(mol, variant=variant)
    base = g.mask(); usable = np.flatnonzero(base)
    ms = L.minimum_slice(g); nodes = L.slice_node_set(g, ms)
    scans = json.load(open(os.path.join(REPO, sp)))
    chain = json.load(open(os.path.join(REPO, cp)))
    tsets = {
        "fixed_slice_lines": ({q: L.points_of(g, L.slice_rows(g, q, ms))
                               for q in range(g.d)}, [int(i) for i in nodes]),
        "relaxed_multistart": (L.scan_points(scans, "lowest_e_ref",
                                             int(scans["n_starts"])), []),
        "relaxed_v1_chain": (L.scan_points(chain, "first", 1), []),
    }
    for dm in ("nominal", "shared"):
        blocks = L.blocks_of(g, dm, "mm")
        for fitter, kw in (("shipped_default", {}),
                           ("ridge_off", {"ridge_auto": False, "ridge": 0.0})):
            for tag, (by_dim, train) in tsets.items():
                pooled = [p for v in by_dim.values() for p in v]
                n = len(pooled)
                emask = L.exclude(base, train)
                s = L.separate_fit(g, by_dim, dm, **kw)
                sep = L.score_on(g, s["parameter_sets"], blocks, emask)
                jsp = L.joint_fit_points(g, pooled, dm, **kw)
                jsame = L.score_on(g, jsp.parameter_sets, blocks, emask)
                rnd = []
                for seed in range(DRAWS):
                    pick = np.sort(np.random.default_rng(seed).choice(
                        usable, size=min(n, usable.size), replace=False))
                    r = L.joint_fit(g, pick, dm, **kw)
                    rnd.append(L.score_on(g, r.parameter_sets, blocks,
                                          L.exclude(base, list(pick) + list(train))))
                jrnd = float(np.median(rnd))
                key = f"{mol}|{variant}|{dm}|{fitter}|{tag}"
                out["cells"][key] = {
                    "n_training_points": n, "separate": sep,
                    "joint_same_points": jsame, "joint_random_median": jrnd,
                    "joint_random_sd": float(np.std(rnd)),
                    "effect_fitting_jointly": sep - jsame,
                    "effect_coverage": jsame - jrnd,
                    "rank": int(jsp.rank), "n_columns": int(jsp.n_params),
                    "rank_deficient": bool(jsp.rank_deficient),
                    "condition_number": float(jsp.condition_number),
                    "ridge_used": float(jsp.ridge_used),
                    "gaff2": L.gaff2_rmse_on(g, emask),
                }
                c = out["cells"][key]
                print(f"{mol:8s} {variant:11s} {dm:8s} {fitter:16s} {tag:19s} "
                      f"n={n:3d} sep {sep:7.4f} jsame {jsame:7.4f} jrnd "
                      f"{jrnd:7.4f} | jointly {c['effect_fitting_jointly']:+7.4f} "
                      f"coverage {c['effect_coverage']:+7.4f} | rank "
                      f"{c['rank']}/{c['n_columns']} cond "
                      f"{c['condition_number']:.3g}", flush=True)
json.dump(out, open(os.path.join(REPO, "audit/data/E_cvc.json"), "w"), indent=2)
print("wrote audit/data/E_cvc.json")
