"""S3b: the `n_folds` claim, on the protocol the project used.

SUMMARY section 2: "k=5 is best or tied-best in all four cells tested and LOO
is never better."  reports/changes/item3_linearity.md gives SIX cells, at
N = 2*d*nmax, 20 runs, median full-grid RMSE. This re-runs that protocol.
Seeds: grid-random draw, sampler seed = run index 0..19.
"""
import json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, floor_settings
from parametrizani2 import fitting
import audit.S1_stopping as S1
warnings.filterwarnings("ignore")

REPORTED = {  # item3_linearity.md, k3 / k5 / k10 / loo
    "butane/nominal": [0.0783, 0.0764, 0.0796, 0.0796],
    "butane/shared": [0.0799, 0.0852, 0.0819, 0.0819],
    "butanol/nominal": [0.7130, 0.5624, 0.5931, 0.5652],
    "butanol/shared": [0.6779, 0.6203, 0.7614, 0.8251],
    "ccssco/nominal": [3.4440, 2.9110, 3.3245, 3.5688],
    "ccssco/shared": [3.4901, 3.0710, 3.4462, 3.6345],
}
NMAX_PER = 5
out = {}
for name in ["butane", "butanol", "ccssco"]:
    g = Grid(name, zeroing="type", with_geoms=True)
    inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
    N = 2 * g.d * NMAX_PER
    orders = [S1.draw_order(g, s, N, "grid-random") for s in range(20)]
    for mode in ("nominal", "shared"):
        row = {}
        for lbl, k in (("k3", 3), ("k5", 5), ("k10", 10), ("loo", N)):
            st = floor_settings(mode, n_folds=min(k, N))
            vals = []
            for o in orders:
                if o.size < N:
                    continue
                d, _, _ = make_data(g, o[:N], mode, inst, tab)
                try:
                    r = fitting.fit(d, st)
                except Exception:
                    continue
                vals.append(score_on_grid(g, r, mode, inst, tab))
            row[lbl] = dict(n=len(vals), median=float(np.median(vals)),
                            mean=float(np.mean(vals)))
        key = f"{name}/{mode}"
        meds = {k: row[k]["median"] for k in ("k3", "k5", "k10", "loo")}
        best = min(meds, key=meds.get)
        out[key] = dict(N=N, d=g.d, medians=meds, best=best,
                        k5_minus_best=meds["k5"] - meds[best],
                        loo_better_than_k5=bool(meds["loo"] < meds["k5"]),
                        reported=REPORTED.get(key))
        print(f"{key:18s} N={N:3d}  k3={meds['k3']:.4f} k5={meds['k5']:.4f} "
              f"k10={meds['k10']:.4f} loo={meds['loo']:.4f}  best={best} "
              f"(k5 is +{meds['k5']-meds[best]:.4f} above best)  "
              f"LOO better than k5: {meds['loo'] < meds['k5']}   "
              f"reported {REPORTED.get(key)}", flush=True)
json.dump(out, open("audit/data/S3b_nfolds.json", "w"), indent=2)
