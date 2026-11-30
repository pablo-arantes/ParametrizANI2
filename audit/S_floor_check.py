"""Harness validation: reproduce the five published 'full-grid fit (the floor)'
numbers of SUMMARY.md section 4 with auditor S's own code."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from audit.S_lib import Grid, make_data, score_on_grid, floor_settings, centred_rmse
from parametrizani2 import fitting

QUOTED = {"butane": 0.0092, "butanol": 0.2158, "ccssco": 1.5006,
          "acetanilide": 0.7806, "glycol": 0.6545}
GAFF2 = {"butane": 0.0693, "butanol": 0.7615, "ccssco": 2.6769,
         "acetanilide": 1.9104, "glycol": 1.1635}

out = {}
for name in ["butane", "butanol", "ccssco", "acetanilide", "glycol"]:
    t0 = time.time()
    g = Grid(name, zeroing="type", with_geoms=True)
    inst = g.instances()
    tab = g.instance_angle_table(inst, "mm")
    st = floor_settings("shared")
    data, _, _ = make_data(g, None, "shared", inst, tab)
    res = fitting.fit(data, st)
    rmse = score_on_grid(g, res, "shared", inst, tab)
    # my own GAFF2 baseline
    m = g.mask() & np.isfinite(g.a["e_gaff2"])
    gaff = centred_rmse(np.asarray(g.a["e_ref"], float)[m],
                        np.asarray(g.a["e_gaff2"], float)[m])
    out[name] = dict(d=g.d, n=g.n, n_usable=int(g.mask().sum()),
                     n_instances=len(inst), n_param_sets=len(data.angles),
                     floor_mine=rmse, floor_quoted=QUOTED[name],
                     gaff2_mine=gaff, gaff2_quoted=GAFF2[name],
                     n_free=int(res.n_free_params) if hasattr(res, "n_free_params") else None,
                     secs=round(time.time()-t0, 1))
    print(f"{name:14s} d={g.d} floor mine={rmse:.4f} quoted={QUOTED[name]:.4f} "
          f"| gaff2 mine={gaff:.4f} quoted={GAFF2[name]:.4f}  ({time.time()-t0:.0f}s)")

json.dump(out, open("audit/data/S_floor_check.json", "w"), indent=2)
