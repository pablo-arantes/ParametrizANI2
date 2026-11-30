"""E: uncertainty on BOTH sides of the comparison.

The published comparison gives the joint side a draw SD and the separate side
no error bar at all: "joint win rate" is the fraction of joint draws below one
single separate number.  But that separate number is itself one realization --
one ETKDG start, one slice origin.  Here:

* **separate side**: the single-start relaxed scan re-run from each of the
  ``n_starts`` independent starts (the records are already in hand), giving
  the protocol's own spread;
* **joint side**: ``--draws`` (default 60) random samples, with a bootstrap
  standard error of the median, so the "resampling jitter" is an actual
  resampling estimate rather than the difference between two budgets.

Scored paired: for every (start, draw) pair the evaluation set excludes both
sides' training nodes.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import E_lib as L

REPO = L.REPO
DRAWS = int(os.environ.get("E_DRAWS", "60"))
BOOT = 2000
CASES = [
    ("butanol", "singlestart", "reports/data/relaxed_scans_butanol.json",
     "reports/data/relaxed_scans_v1chain_butanol.json"),
    ("ccssco", "singlestart", "reports/data/relaxed_scans_ccssco.json",
     "reports/data/relaxed_scans_v1chain_ccssco.json"),
    ("butanol", "default", "audit/data/E_scans_butanol_default_ms4.json",
     "audit/data/E_scans_butanol_default_v1chain.json"),
    ("ccssco", "default", "audit/data/E_scans_ccssco_default_ms4.json",
     "audit/data/E_scans_ccssco_default_v1chain.json"),
]


def single_start_arm(scans, k):
    """The relaxed scan using ONLY start k (a genuine single-start protocol)."""
    sub = {"records": [dict(r, start=0) for r in scans["records"]
                       if int(r["start"]) == k],
           "slice_origin": scans["slice_origin"]}
    return L.scan_points(sub, rule="first", max_starts=1)


out = {"draws": DRAWS, "bootstrap": BOOT, "cells": {}}
rng = np.random.default_rng(12345)
for mol, variant, sp, cp in CASES:
    if not os.path.exists(os.path.join(REPO, sp)):
        print(f"skip {mol}/{variant}")
        continue
    g = L.load_grid(mol, variant=variant)
    base = g.mask(); usable = np.flatnonzero(base)
    scans = json.load(open(os.path.join(REPO, sp)))
    chain = json.load(open(os.path.join(REPO, cp)))
    ns = int(scans["n_starts"])
    npts = len(L.scan_points(scans, "first", 1)[0]) * g.d
    budgets = sorted({min(usable.size, npts),
                      min(usable.size, max(1, npts // g.n_starts))})
    arms = {f"single_start_{k}": single_start_arm(scans, k) for k in range(ns)}
    arms["v1_chain"] = L.scan_points(chain, "first", 1)
    arms[f"multistart_{ns}"] = L.scan_points(scans, "lowest_e_ref", ns)
    for dm in ("nominal", "shared"):
        blocks = L.blocks_of(g, dm, "mm")
        sep_ps = {}
        for tag, by_dim in arms.items():
            s = L.separate_fit(g, by_dim, dm)
            sep_ps[tag] = s["parameter_sets"]
        for nb in budgets:
            picks = [np.sort(np.random.default_rng(seed).choice(
                usable, size=min(nb, usable.size), replace=False))
                for seed in range(DRAWS)]
            jps = [L.joint_fit(g, p, dm).parameter_sets for p in picks]
            cell = {"n_separate_arms": len(arms), "joint_budget": nb,
                    "grid_n_starts": g.n_starts, "separate": {}, "joint": {}}
            # joint, scored on each draw's own held-out set
            jv = np.array([L.score_on(g, ps, blocks, L.exclude(base, p))
                           for ps, p in zip(jps, picks)])
            med_boot = np.array([np.median(rng.choice(jv, jv.size, replace=True))
                                 for _ in range(BOOT)])
            cell["joint"] = {
                "median": float(np.median(jv)), "mean": float(np.mean(jv)),
                "sd": float(np.std(jv)),
                "median_bootstrap_se": float(np.std(med_boot)),
                "median_ci95": [float(np.percentile(med_boot, 2.5)),
                                float(np.percentile(med_boot, 97.5))],
                "values": [float(x) for x in jv],
            }
            for tag, ps in sep_ps.items():
                sv = np.array([L.score_on(g, ps, blocks, L.exclude(base, p))
                               for p in picks])
                gaps = sv - jv
                cell["separate"][tag] = {
                    "rmse_mean_over_draw_masks": float(np.mean(sv)),
                    "gap_median": float(np.median(gaps)),
                    "gap_mean": float(np.mean(gaps)),
                    "joint_win_rate": float(np.mean(jv < sv)),
                }
            ss = [cell["separate"][f"single_start_{k}"]["rmse_mean_over_draw_masks"]
                  for k in range(ns)]
            cell["single_start_spread"] = {
                "values": ss, "min": float(np.min(ss)), "max": float(np.max(ss)),
                "sd": float(np.std(ss)), "mean": float(np.mean(ss)),
                "range": float(np.max(ss) - np.min(ss)),
            }
            out["cells"][f"{mol}|{variant}|{dm}|N={nb}"] = cell
            print(f"{mol:8s} {variant:11s} {dm:8s} N={nb:<4d} "
                  f"joint {cell['joint']['median']:.4f} (sd "
                  f"{cell['joint']['sd']:.4f}, median SE "
                  f"{cell['joint']['median_bootstrap_se']:.4f})  "
                  f"single-start separate {np.min(ss):.4f}..{np.max(ss):.4f} "
                  f"(sd {np.std(ss):.4f})  v1chain "
                  f"{cell['separate']['v1_chain']['rmse_mean_over_draw_masks']:.4f} "
                  f"gap {cell['separate']['v1_chain']['gap_median']:+.4f} win "
                  f"{cell['separate']['v1_chain']['joint_win_rate']:.0%}",
                  flush=True)
json.dump(out, open(os.path.join(REPO, "audit/data/E_jitter.json"), "w"), indent=2)
print("wrote audit/data/E_jitter.json")
