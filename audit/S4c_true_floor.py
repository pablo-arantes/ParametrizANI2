"""S4c: how far is the published 'floor' from the real least-squares minimum?

The published floor is the result of a GREEDY, cv_tol-gated term search whose
outcome depends on row order (S4). `term_search="none"` uses the full basis
and so is the actual unconstrained least-squares minimum of the same model
family -- a quantity with no row-order dependence at all.
"""
import json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, floor_settings
from parametrizani2 import fitting
warnings.filterwarnings("ignore")

QUOTED = {"butane": 0.0092, "butanol": 0.2158, "ccssco": 1.5006,
          "acetanilide": 0.7806, "glycol": 0.6545}
out = {}
for name in QUOTED:
    g = Grid(name, zeroing="type", with_geoms=True)
    inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
    row = {}
    for label, kw in [("greedy_rs0 (published)", {}),
                      ("full_basis", dict(term_search="none"))]:
        st = floor_settings("shared", **kw)
        data, _, _ = make_data(g, None, "shared", inst, tab)
        res = fitting.fit(data, st)
        row[label] = dict(rmse=score_on_grid(g, res, "shared", inst, tab),
                          n_params=int(res.n_params),
                          cond=float(res.condition_number))
    row["quoted"] = QUOTED[name]
    row["d"] = g.d
    row["greedy_minus_full"] = row["greedy_rs0 (published)"]["rmse"] - row["full_basis"]["rmse"]
    out[name] = row
    print(f"{name:13s} d={g.d}  published(greedy)={row['greedy_rs0 (published)']['rmse']:.4f} "
          f"({row['greedy_rs0 (published)']['n_params']} params)   "
          f"full basis={row['full_basis']['rmse']:.4f} ({row['full_basis']['n_params']} params)   "
          f"greedy is {row['greedy_minus_full']:+.4f} above the unconstrained minimum")
json.dump(out, open("audit/data/S4c_true_floor.json", "w"), indent=2)
