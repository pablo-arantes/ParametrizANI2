"""S5b: is the d=3 `shared` 'ceiling' a ceiling or a schedule?

reports claim: "At d=3 the `shared` fit never comes within 0.1 kcal/mol of
its own floor at any budget tested -- best 1.6485 against a floor of 1.5006,
up to N = 480 ... a ceiling, not a schedule. This is new and unexplained."

The probe behind it stopped at N = 480 (8.2% of the 5,832-node grid). This
extends the learning curve to the whole grid, in both design modes, with the
ridge OFF (matching how the floors and the original probe were measured).

Subsets are uniform random subsets of the usable nodes -- the same object a
`grid-random` draw of that size is. Seeds 0..n_seeds-1 via
numpy.default_rng(20_000 + seed).
"""
import argparse, json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, floor_settings
from parametrizani2 import fitting
warnings.filterwarnings("ignore")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecule", default="ccssco")
    ap.add_argument("--modes", nargs="+", default=["shared", "nominal"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--ns", nargs="+", type=int,
                    default=[120, 240, 360, 480, 720, 1000, 1500, 2000, 3000, 4000, 5832])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    g = Grid(a.molecule, zeroing="type", with_geoms=True)
    inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
    ok = np.flatnonzero(g.mask())
    out = {"molecule": a.molecule, "d": g.d, "n_usable": int(ok.size),
           "ridge": "off", "curves": {}}
    for mode in a.modes:
        st = floor_settings(mode)
        full_data, _, _ = make_data(g, ok, mode, inst, tab)
        full = fitting.fit(full_data, st)
        floor = score_on_grid(g, full, mode, inst, tab)
        out["curves"][mode] = {"floor_full_grid": floor, "points": []}
        print(f"[{a.molecule} {mode}] floor (all {ok.size} nodes) = {floor:.4f}", flush=True)
        for N in a.ns:
            if N > ok.size:
                continue
            vals, nps = [], []
            for s in range(a.seeds):
                rows = np.random.default_rng(20_000 + s).choice(ok, size=N, replace=False)
                t0 = time.time()
                data, _, _ = make_data(g, rows, mode, inst, tab)
                res = fitting.fit(data, st)
                vals.append(score_on_grid(g, res, mode, inst, tab))
                nps.append(int(res.n_params))
            v = np.array(vals)
            rec = dict(N=N, mean=float(v.mean()), min=float(v.min()),
                       max=float(v.max()), gap_mean=float(v.mean()-floor),
                       gap_min=float(v.min()-floor),
                       n_params=[int(x) for x in nps], secs=round(time.time()-t0, 1))
            out["curves"][mode]["points"].append(rec)
            print(f"  N={N:5d}  rmse mean={v.mean():.4f} min={v.min():.4f}  "
                  f"gap_min={v.min()-floor:+.4f}  nparams={nps}", flush=True)
    path = a.out or f"audit/data/S5b_learning_{a.molecule}.json"
    json.dump(out, open(path, "w"), indent=2)
    print("->", path)
