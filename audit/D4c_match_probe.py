"""D4c: the match-the-floor criterion probed at a fixed ladder of N.

A full step-1 sweep in ``shared`` mode out to N=384 does not finish in the time
I have, so the criterion is evaluated at a ladder of candidate N instead and
the answer is reported as "the first ladder rung at which the criterion is
met", with the rung spacing stated.  That is enough to say whether the
published 60 (d=2) and 258 (d=3) reproduce on the rebuilt grids.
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

SEEDS = list(range(8))
LADDER = [24, 30, 36, 48, 60, 72, 90, 120, 150, 180, 210, 240, 258, 300, 360]
NOISE_D3 = 0.1248

out = {"seeds": SEEDS, "ladder": LADDER,
       "note": "first rung meeting the criterion; rung spacing 6-60 points",
       "tolerances": {"project_abs": 0.1, "mine_rel_10pct": 0.10,
                      "d3_noise_floor_abs": NOISE_D3},
       "molecules": {}}
t0 = time.time()
for name in ("butanol", "ccssco"):
    g = L.load_grid(name)
    pts = L.points_of(g)
    usable = np.where(g.mask())[0]
    rec = {"d": g.d, "n_nodes": g.n, "bar": g.gaff2_bar(), "modes": {}}
    for dm in ("nominal", "shared"):
        blocks = L.blocks_of(g, dm)
        st = L.settings_for("gaff", dm)
        res = L.fit_subset(g, pts, list(usable), st)
        floor = g.rmse_full(L.model_of(g, res, blocks))
        thr = {"project_abs": floor + 0.1, "mine_rel_10pct": floor * 1.10,
               "d3_noise_floor_abs": floor + NOISE_D3}
        curves = []
        for seed in SEEDS:
            order = L.sample_order(g, "sobol", seed, max(LADDER))
            row = {}
            for n in LADDER:
                if n > len(order):
                    break
                r = L.fit_subset(g, pts, order[:n], st)
                row[n] = g.rmse_full(L.model_of(g, r, blocks))
            curves.append(row)
        res_cell = {"floor": floor, "thresholds": thr,
                    "rmse_median_by_N": {
                        str(n): float(np.median([c[n] for c in curves
                                                 if n in c]))
                        for n in LADDER if any(n in c for c in curves)},
                    "first_rung": {}, "per_seed_rmse": [
                        {str(k): round(v, 5) for k, v in c.items()}
                        for c in curves]}
        for k, t in thr.items():
            firsts = []
            for c in curves:
                hit = next((n for n in LADDER if n in c and c[n] <= t), None)
                firsts.append(hit)
            got = [x for x in firsts if x is not None]
            res_cell["first_rung"][k] = {
                "values": firsts,
                "median": float(np.median(got)) if got else None,
                "frac_never": 1 - len(got) / len(firsts),
            }
        rec["modes"][dm] = res_cell
        fr = res_cell["first_rung"]
        print(f"{name:8s} {dm:8s} floor={floor:.4f} | "
              f"abs0.1 rung={fr['project_abs']['median']} "
              f"(never {fr['project_abs']['frac_never']:.0%}) | "
              f"rel10% rung={fr['mine_rel_10pct']['median']} "
              f"(never {fr['mine_rel_10pct']['frac_never']:.0%}) | "
              f"abs{NOISE_D3} rung={fr['d3_noise_floor_abs']['median']} "
              f"(never {fr['d3_noise_floor_abs']['frac_never']:.0%}) "
              f"[{time.time() - t0:.0f}s]", flush=True)
    out["molecules"][name] = rec

with open(os.path.join(HERE, "data", "D4c_match_probe.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("wrote audit/data/D4c_match_probe.json", round(time.time() - t0), "s")
