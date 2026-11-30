"""S2: `sobol` vs `grid-random`, measured by auditor S.

Matched comparison: one draw order per (seed, mode), nested prefixes, every
fit scored on the WHOLE grid against ANI-2x (the published convention).
Negative difference favours sobol.

Seeds 0..runs-1 (sampler seed). Fold seed = FitSettings.random_state = 0.
Ridge OFF (matching how the floors and item 8 were measured).
"""
import argparse, json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, floor_settings
from parametrizani2 import fitting
import audit.S1_stopping as S1
warnings.filterwarnings("ignore")

LADDER = {
    "butane": [8, 12, 16, 20, 24, 27],
    "butanol": [24, 48, 72, 120, 180, 240, 300, 360, 432],
    "ccssco": [30, 60, 120, 240, 360, 420],
    "acetanilide": [12, 24, 36, 48, 72, 96, 108],
    "glycol": [24, 48, 96, 192, 384, 600, 900, 1296],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecules", nargs="+", default=["butanol", "ccssco", "acetanilide"])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--cv-tols", nargs="+", type=float, default=[1e-4])
    ap.add_argument("--modes", nargs="+", default=["nominal", "shared"])
    ap.add_argument("--out", default="audit/data/S2_sobol.json")
    a = ap.parse_args()
    out = {"runs": a.runs, "cells": {}, "per_n": {}}
    for name in a.molecules:
        g = Grid(name, zeroing="type", with_geoms=True)
        inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
        ns = [n for n in LADDER[name] if n <= 0.75 * g.mask().sum()]
        orders = {sm: [S1.draw_order(g, s, max(ns), sm) for s in range(a.runs)]
                  for sm in ("grid-random", "sobol")}
        for mode in a.modes:
            for cv in a.cv_tols:
                st = floor_settings(mode, cv_tol=cv)
                dfull, _, _ = make_data(g, None, mode, inst, tab)
                floor = score_on_grid(g, fitting.fit(dfull, st), mode, inst, tab)
                curves = {}
                for sm in ("grid-random", "sobol"):
                    arr = np.full((a.runs, len(ns)), np.nan)
                    for s in range(a.runs):
                        o = orders[sm][s]
                        for j, n in enumerate(ns):
                            if o.size < n:
                                continue
                            d, _, _ = make_data(g, o[:n], mode, inst, tab)
                            try:
                                r = fitting.fit(d, st)
                            except Exception:
                                continue
                            arr[s, j] = score_on_grid(g, r, mode, inst, tab)
                    curves[sm] = arr
                diff = curves["sobol"] - curves["grid-random"]
                key = f"{name}/{mode}/cv{cv:g}"
                per_n = []
                for j, n in enumerate(ns):
                    dj = diff[:, j][np.isfinite(diff[:, j])]
                    if dj.size < 2:
                        continue
                    se = float(dj.std(ddof=1) / np.sqrt(dj.size))
                    per_n.append(dict(N=n, mean_diff=float(dj.mean()), se=se,
                                      t=float(dj.mean()/se) if se > 0 else 0.0,
                                      sd_gridrandom=float(np.nanstd(curves["grid-random"][:, j], ddof=1)),
                                      sd_sobol=float(np.nanstd(curves["sobol"][:, j], ddof=1))))
                # N to come within 0.1 of the floor, median over seeds
                reach = {}
                for sm in ("grid-random", "sobol"):
                    rs = []
                    for s in range(a.runs):
                        hit = [ns[j] for j in range(len(ns))
                               if np.isfinite(curves[sm][s, j]) and curves[sm][s, j] <= floor + 0.1]
                        rs.append(min(hit) if hit else None)
                    got = [x for x in rs if x is not None]
                    reach[sm] = dict(n_reached=len(got),
                                     median=None if not got else float(np.median(got)))
                out["cells"][key] = dict(
                    molecule=name, d=g.d, design_mode=mode, cv_tol=cv, floor=floor,
                    ns=ns, mean_diff=float(np.nanmean(diff)),
                    favours_sobol=bool(np.nanmean(diff) < 0),
                    n_points=int(np.isfinite(diff).sum()),
                    n_points_favouring_sobol=int((diff[np.isfinite(diff)] < 0).sum()),
                    worst_adverse_t=float(max([p["t"] for p in per_n], default=0.0)),
                    reach_within_0p1=reach, per_n=per_n)
                m = out["cells"][key]
                print(f"{key:34s} d={g.d} floor={floor:.4f} meandiff={m['mean_diff']:+.4f} "
                      f"sobol wins {m['n_points_favouring_sobol']}/{m['n_points']} pts  "
                      f"worst adverse t={m['worst_adverse_t']:+.2f}  "
                      f"reach: gr={reach['grid-random']['median']} sobol={reach['sobol']['median']}",
                      flush=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print("->", a.out)
