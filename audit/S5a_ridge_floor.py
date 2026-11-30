"""S5a: the d=3 'ceiling' hypothesis.

The published floors are measured with the automatic ridge DISABLED
(benchmarks/validation/gtfit.FLOOR_SETTINGS_OVERRIDES = ridge_auto False).
The stopping-rule arms fit with `FitSettings(design_mode=..., angle_source=
'mm', cv_tol=...)`, i.e. the SHIPPED default `ridge_auto=True`. So every
"gap to its floor" in shared mode compares a ridge-regularised fit against
an unregularised floor.

This measures the full-grid shared fit in both regularisation states.
"""
import json, os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, settings
from parametrizani2 import fitting
warnings.filterwarnings("ignore")

out = {}
for name in ["butane", "butanol", "ccssco", "acetanilide", "glycol"]:
    g = Grid(name, zeroing="type", with_geoms=True)
    inst = g.instances(); tab = g.instance_angle_table(inst, "mm")
    row = {"d": g.d}
    for label, kw in [("floor_ridge_OFF (published)", dict(ridge_auto=False, ridge=0.0)),
                      ("full_grid_ridge_ON (shipped)", dict())]:
        st = settings(design_mode="shared", angle_source="mm", **kw)
        data, _, _ = make_data(g, None, "shared", inst, tab)
        res = fitting.fit(data, st)
        row[label] = dict(rmse=score_on_grid(g, res, "shared", inst, tab),
                          ridge_used=float(res.ridge_used),
                          cancellation_ratio=float(res.cancellation_ratio),
                          n_params=int(res.n_params))
    row["ridge_cost"] = (row["full_grid_ridge_ON (shipped)"]["rmse"]
                         - row["floor_ridge_OFF (published)"]["rmse"])
    out[name] = row
    print(f"{name:13s} d={g.d}  floor(ridge off)={row['floor_ridge_OFF (published)']['rmse']:.4f}   "
          f"full grid(ridge ON, shipped)={row['full_grid_ridge_ON (shipped)']['rmse']:.4f} "
          f"(lambda={row['full_grid_ridge_ON (shipped)']['ridge_used']:g})   "
          f"ridge costs {row['ridge_cost']:+.4f}")
json.dump(out, open("audit/data/S5a_ridge_floor.json", "w"), indent=2)
