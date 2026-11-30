"""Smoke test: does my own harness reproduce the published bars and floors?"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, "/Users/pabloarantes/Downloads/ParametrizANI2")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import D_lib as L  # noqa: E402

out = {}
for name in ("butane", "butanol", "ccssco"):
    for field in ("grid", "type"):
        g = L.load_grid(name, e_mm_field=field)
        pts = L.points_of(g)
        usable = [i for i in range(g.n) if g.mask()[i]]
        rec = {
            "d": g.d, "n_nodes": g.n, "n_usable": len(usable),
            "step_deg": g.step_deg,
            "geometry_strategy": g.meta.get("geometry", {}).get("strategy"),
            "n_starts": g.meta.get("geometry", {}).get("n_starts"),
            "gaff2_bar": g.gaff2_bar(),
            "zero_correction_rmse": g.rmse_full(g.e_mm),
        }
        for dm in ("nominal", "shared"):
            t0 = time.time()
            st = L.settings_for("gaff", dm)
            res = L.fit_subset(g, pts, usable, st)
            model = L.model_of(g, res, L.blocks_of(g, dm))
            rec[f"floor_{dm}"] = g.rmse_full(model)
            rec[f"floor_{dm}_columns"] = int(res.n_params)
            rec[f"floor_{dm}_rank"] = int(res.rank)
            rec[f"floor_{dm}_cond"] = float(res.condition_number)
            rec[f"floor_{dm}_terms"] = int(
                sum(len(p.terms) for p in res.parameter_sets.values()))
            rec[f"floor_{dm}_n_param_sets"] = len(L.blocks_of(g, dm))
            rec[f"floor_{dm}_full_basis_cols"] = L.full_basis_columns(
                g, dm, (1, 2, 3, 4, 6))
            rec[f"floor_{dm}_secs"] = round(time.time() - t0, 2)
        out[f"{name}/{field}"] = rec
        print(name, field, json.dumps(rec), flush=True)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "data", "D_smoke.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("ok")
