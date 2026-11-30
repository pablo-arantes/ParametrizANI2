"""A1b: how much of the published floor is row order?

`_fold_indices` permutes row POSITIONS with a fixed seed, so the selected model
(and hence the floor) depends on the order of the training matrix.  SUMMARY
section 4 states this and quotes a distribution over 10 permutations.  Here it
is re-measured with my own fitter, plus what it does to the AUTOMATIC RIDGE
decision -- which the reports do not cover.

Writes audit/data/A1b_row_order.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from A_mylib import Grid, Problem, centred_rmse, make_problem  # noqa

MOLS = [("butane", False), ("butanol", False), ("ccssco", False),
        ("acetanilide", True), ("glycol", True)]
QUOTED = {"butane": 0.0092, "butanol": 0.2158, "ccssco": 1.5006,
          "acetanilide": 0.7806, "glycol": 0.6545}
N_PERM = 10


def main():
    out = {}
    for name, unseen in MOLS:
        g = Grid(name, zeroing="type", unseen=unseen)
        prob, _ = make_problem(g, "consistent")
        m = g.mask()
        e_ref_all = np.asarray(g.a["e_ref"], float)
        rows = []
        rng = np.random.default_rng(12345)
        for p in range(N_PERM):
            perm = np.arange(prob.n) if p == 0 else rng.permutation(prob.n)
            sub = Problem({k: v[perm] for k, v in prob.blocks.items()},
                          prob.e_ref[perm], prob.e_mm[perm], prob.driven_keys)
            for variant in ("raw", "ridge"):
                f = sub.fit(ridge_auto=(variant == "ridge"))
                model = prob.e_mm + prob.amber_correction(f["params"], prob.blocks)
                rmse = centred_rmse(e_ref_all[m], model)
                rows.append({"perm": p, "identity": p == 0, "variant": variant,
                             "rmse_full_grid": rmse, "lambda": f["ridge_used"],
                             "cancellation_ratio": f["cancellation_ratio"],
                             "n_columns": f["n_columns"]})
        raw = [r["rmse_full_grid"] for r in rows if r["variant"] == "raw"]
        rid = [r["rmse_full_grid"] for r in rows if r["variant"] == "ridge"]
        lams = [r["lambda"] for r in rows if r["variant"] == "ridge"]
        out[name] = {
            "quoted_floor": QUOTED[name],
            "identity_order_floor": raw[0],
            "raw_mean": float(np.mean(raw)), "raw_sd": float(np.std(raw, ddof=1)),
            "raw_min": float(np.min(raw)), "raw_max": float(np.max(raw)),
            "ridge_mean": float(np.mean(rid)), "ridge_sd": float(np.std(rid, ddof=1)),
            "ridge_min": float(np.min(rid)), "ridge_max": float(np.max(rid)),
            "lambdas_selected": lams,
            "n_perms_with_no_ridge": int(sum(1 for x in lams if x == 0.0)),
            "rows": rows,
        }
        print("%-12s quoted=%.4f identity=%.4f | raw %.4f +- %.4f [%.4f,%.4f] | "
              "ridge %.4f +- %.4f | lambdas %s"
              % (name, QUOTED[name], raw[0], np.mean(raw), np.std(raw, ddof=1),
                 np.min(raw), np.max(raw), np.mean(rid), np.std(rid, ddof=1),
                 sorted(set(lams))), flush=True)
        with open(os.path.join(HERE, "data", "A1b_row_order.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=float)
    print("wrote", os.path.join(HERE, "data", "A1b_row_order.json"))


if __name__ == "__main__":
    main()
