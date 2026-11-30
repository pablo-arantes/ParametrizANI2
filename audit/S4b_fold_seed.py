"""S4b: the same defect reached through a SHIPPED knob.

`_fold_indices` seeds its permutation with `FitSettings.random_state`
(default 0). Sweeping that seed moves the fold membership exactly as a row
permutation does, so the published floors are one draw from this distribution
too -- and `random_state` is documented as a reproducibility seed, not as a
scientific parameter.

Seeds: random_state = 0 (shipped) .. 49.
"""
import json, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, floor_settings
from parametrizani2 import fitting
warnings.filterwarnings("ignore")

QUOTED = {"butane": 0.0092, "butanol": 0.2158, "ccssco": 1.5006,
          "acetanilide": 0.7806, "glycol": 0.6545}
out = {}
for name in ["butane", "butanol", "ccssco", "acetanilide", "glycol"]:
    t0 = time.time()
    g = Grid(name, zeroing="type", with_geoms=True)
    inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
    vals, nps = [], []
    for rs in range(50):
        st = floor_settings("shared", random_state=rs)
        data, _, _ = make_data(g, None, "shared", inst, tab)
        res = fitting.fit(data, st)
        vals.append(score_on_grid(g, res, "shared", inst, tab))
        nps.append(int(res.n_params))
    v = np.array(vals)
    out[name] = dict(d=g.d, quoted=QUOTED[name], rs0=float(v[0]),
                     mean=float(v.mean()), sd=float(v.std(ddof=1)),
                     min=float(v.min()), max=float(v.max()),
                     spread=float(v.max()-v.min()),
                     n_better_than_rs0=int((v < v[0]).sum()),
                     pct_of_quoted_spread=float(100*(v.max()-v.min())/QUOTED[name]),
                     n_params_min=int(min(nps)), n_params_max=int(max(nps)),
                     values=[float(x) for x in v])
    print(f"{name:13s} d={g.d} rs0={v[0]:.4f} (quoted {QUOTED[name]:.4f})  "
          f"mean={v.mean():.4f} sd={v.std(ddof=1):.4f} range=[{v.min():.4f},{v.max():.4f}] "
          f"spread={100*(v.max()-v.min())/QUOTED[name]:.1f}% of the quoted floor  "
          f"({time.time()-t0:.0f}s)", flush=True)
json.dump(out, open("audit/data/S4b_fold_seed.json", "w"), indent=2)
