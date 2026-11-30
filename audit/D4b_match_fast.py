"""D4b: the match-the-floor criterion on a coarse schedule, so it finishes.

Same definitions as D4 part B but 6 seeds and a coarser N schedule (step 1 to
30, then step 6 to 384), which resolves the d=2 answer (~60) to 6 points and
the d=3 answer (~258) to 6 points.  Reported with its resolution stated.
"""
import json
import logging
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/Users/pabloarantes/Downloads/ParametrizANI2")
sys.path.insert(0, HERE)
import D_lib as L  # noqa: E402

warnings.simplefilter("ignore")
logging.getLogger("parametrizani2.fitting").setLevel(logging.CRITICAL)

SEEDS = list(range(6))
NOISE_D3 = 0.1248


def sched(n_avail):
    ns = list(range(4, min(30, n_avail) + 1))
    n = 36
    while n <= min(384, n_avail):
        ns.append(n)
        n += 6
    return ns


def firstn(ns, v, t):
    for a, b in zip(ns, v):
        if b <= t:
            return a
    return None


def sust(ns, v, t):
    best = None
    for i in range(len(ns) - 1, -1, -1):
        if v[i] <= t:
            best = ns[i]
        else:
            break
    return best


def dist(vals):
    got = [x for x in vals if x is not None]
    if not got:
        return {"median": None, "frac_never": 1.0, "values": vals}
    return {"median": float(np.median(got)), "min": min(got), "max": max(got),
            "frac_never": 1 - len(got) / len(vals), "values": vals}


out = {"seeds": SEEDS, "resolution": "step 1 to N=30, step 6 above",
       "tolerances": {"project_abs": 0.1, "mine_rel_10pct": 0.10,
                      "d3_noise_floor_abs": NOISE_D3},
       "molecules": {}}
t0 = time.time()
for name in ("butanol", "ccssco"):
    g = L.load_grid(name)
    pts = L.points_of(g)
    usable = np.where(g.mask())[0]
    ns_s = sched(int(usable.size))
    rec = {"d": g.d, "n_nodes": g.n, "n_schedule": len(ns_s),
           "max_N": ns_s[-1], "bar": g.gaff2_bar(), "modes": {}}
    for dm in ("nominal", "shared"):
        blocks = L.blocks_of(g, dm)
        st = L.settings_for("gaff", dm)
        res = L.fit_subset(g, pts, list(usable), st)
        floor = g.rmse_full(L.model_of(g, res, blocks))
        thr = {"project_abs": floor + 0.1, "mine_rel_10pct": floor * 1.10,
               "d3_noise_floor_abs": floor + NOISE_D3}
        F = {k: [] for k in thr}
        S = {k: [] for k in thr}
        best = []
        for seed in SEEDS:
            order = L.sample_order(g, "sobol", seed, ns_s[-1])
            ns, rm = [], []
            for n in ns_s:
                if n > len(order):
                    break
                r = L.fit_subset(g, pts, order[:n], st)
                ns.append(n)
                rm.append(g.rmse_full(L.model_of(g, r, blocks)))
            best.append(float(min(rm)))
            for k, t in thr.items():
                F[k].append(firstn(ns, rm, t))
                S[k].append(sust(ns, rm, t))
        rec["modes"][dm] = {
            "floor": floor, "thresholds": thr,
            "best_rmse_median": float(np.median(best)),
            "first": {k: dist(v) for k, v in F.items()},
            "sustained": {k: dist(v) for k, v in S.items()},
        }
        f = rec["modes"][dm]["first"]
        s = rec["modes"][dm]["sustained"]
        print(f"{name:8s} {dm:8s} floor={floor:.4f} best={np.median(best):.4f}"
              f" | abs0.1 first={f['project_abs']['median']} "
              f"(never {f['project_abs']['frac_never']:.0%}) sust="
              f"{s['project_abs']['median']}"
              f" | rel10% first={f['mine_rel_10pct']['median']} "
              f"(never {f['mine_rel_10pct']['frac_never']:.0%})"
              f" | abs{NOISE_D3} first={f['d3_noise_floor_abs']['median']} "
              f"(never {f['d3_noise_floor_abs']['frac_never']:.0%})"
              f" [{time.time() - t0:.0f}s]", flush=True)
    out["molecules"][name] = rec

with open(os.path.join(HERE, "data", "D4b_match_fast.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("wrote audit/data/D4b_match_fast.json", round(time.time() - t0), "s")
