"""A1: my own fit vs the reported full-grid floors, GAFF2 baselines and the
five zeroing conventions.  Writes audit/data/A1_floors.json.

Run:
  cd /Users/pabloarantes/Downloads/ParametrizANI2
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/A1_floors.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from A_mylib import (Grid, centred_rmse, make_problem, score_full_grid,
                     instances_type_level, instances_type_level_from_mol2)

MOLS = [("butane", False), ("butanol", False), ("ccssco", False),
        ("acetanilide", True), ("glycol", True)]

CONVENTIONS = [
    ("index/nominal", "index", "nominal"),
    ("index/shared", "index", "shared"),
    ("type/nominal", "type", "nominal"),
    ("type/shared", "type", "shared"),
    ("consistent/shared", "type", "consistent"),
]


def main():
    out = {}
    for name, unseen in MOLS:
        rec = {"molecule": name}
        gi = Grid(name, zeroing="index", unseen=unseen)
        m = gi.mask()
        rec["n_points"] = gi.n
        rec["n_usable_index"] = int(m.sum())
        rec["grid_step_deg"] = gi.meta.get("grid_step_deg")
        rec["d"] = gi.meta.get("d")
        # GAFF2 baseline, computed by me straight from the npz
        mg = m & np.isfinite(gi.a["e_gaff2"])
        rec["gaff2_baseline"] = centred_rmse(gi.a["e_ref"][mg], gi.a["e_gaff2"][mg])
        rec["conventions"] = {}
        for label, zero, cfg in CONVENTIONS:
            if cfg == "consistent" and not os.path.exists(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                             "benchmarks", "ground_truth", "topology",
                             f"{name}_instances.json")):
                rec["conventions"][label] = {"error": "no shipped instance list"}
                continue
            try:
                g = Grid(name, zeroing=zero, unseen=unseen)
                t0 = time.time()
                prob, inst = make_problem(g, cfg)
                f = prob.fit()
                rmse = score_full_grid(g, prob, f)
                rec["conventions"][label] = {
                    "rmse_full_grid": rmse,
                    "rmse_train": f["rmse_train"],
                    "rmse_cv": f["rmse_cv"],
                    "n_fitted_points": prob.n,
                    "n_usable": int(g.mask().sum()),
                    "n_columns": f["n_columns"],
                    "rank": f["rank"],
                    "cond": f["cond"],
                    "constant": f["constant"],
                    "n_instances": (len(inst[1]) if inst else None),
                    "n_param_sets": len(prob.keys),
                    "term_sets": f["term_sets"],
                    "sum_abs_pk": f["sum_abs_pk"],
                    "max_abs_pk": f["max_abs_pk"],
                    "correction_range": f["correction_range"],
                    "cancellation_ratio": f["cancellation_ratio"],
                    "n_exported_terms": f["n_terms"],
                    "seconds": time.time() - t0,
                }
                print("%-12s %-18s rmse=%.4f cond=%.3e ratio=%.2f (%.1fs)"
                      % (name, label, rmse, f["cond"], f["cancellation_ratio"],
                         time.time() - t0), flush=True)
            except Exception as exc:  # pragma: no cover
                rec["conventions"][label] = {"error": f"{type(exc).__name__}: {exc}"}
                print("%-12s %-18s ERROR %s" % (name, label, exc), flush=True)
        # cross-check the shipped type-level instance list against the mol2
        try:
            g = Grid(name, zeroing="type", unseen=unseen)
            a = instances_type_level(g)
            b = instances_type_level_from_mol2(g)
            rec["type_level_list_matches_mol2"] = (a[0] == b[0] and a[1] == b[1])
            rec["n_type_level"] = len(a[0])
        except Exception as exc:
            rec["type_level_list_matches_mol2"] = f"error: {exc}"
        out[name] = rec

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data",
                        "A1_floors.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main()
