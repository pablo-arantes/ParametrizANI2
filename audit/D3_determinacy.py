"""D3: are those fits exactly determined?  And what does "selectable" mean?

Three independent checks, all with my own code through the public API:

 1. The forced FULL basis at N = 2*d*nmax: columns, rank, rank_deficient.
    Also whether this is a measurement or an arithmetic certainty.
 2. The "N for the full basis to be selectable" numbers (14/27/39 nominal,
    39/89/64 shared) from my own column counts and my own reproduction of
    the k-fold fold-size guard.
 3. What "selectable" actually guarantees: the guard in fitting.cv_rmse is
    ``train.size < A.shape[1] -> inf``, so the threshold is reached exactly
    when the smallest fold's training set is >= the column count, i.e. the
    boundary case is an EXACTLY DETERMINED fold fit (zero residual on its own
    rows).  Demonstrated by fitting at the selectability N with
    term_search="none" and reporting the training RMSE and the per-fold
    train size.
"""
import json
import logging
import math
import os
import sys
import warnings
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/Users/pabloarantes/Downloads/ParametrizANI2")
sys.path.insert(0, HERE)
import D_lib as L  # noqa: E402
from parametrizani2 import fitting  # noqa: E402

warnings.simplefilter("ignore")
logging.getLogger("parametrizani2.fitting").setLevel(logging.CRITICAL)

SEEDS = list(range(24))
out = {"seeds": SEEDS, "molecules": {}}


def min_train_size(n, k=5):
    """Smallest fold training-set size, reproducing np.array_split."""
    kk = min(k, n)
    sizes = [len(a) for a in np.array_split(np.arange(n), kk)]
    return n - max(sizes)


for name in ("butane", "butanol", "ccssco"):
    g = L.load_grid(name)
    pts = L.points_of(g)
    rec = {"d": g.d, "n_nodes": g.n, "modes": {}}
    for dm in ("nominal", "shared"):
        blocks = L.blocks_of(g, dm)
        cols_full = L.full_basis_columns(g, dm, (1, 2, 3, 4, 6))
        n_pub = 2 * g.d * 5
        # ---- 1. forced full basis at N = 2*d*nmax
        st_none = L.settings_for("gaff", dm, term_search="none")
        st_sel = L.settings_for("gaff", dm)
        rows = []
        for seed in SEEDS:
            order = L.sample_order(g, "sobol", seed, n_pub)
            idx = order[:n_pub]
            rfull = L.fit_subset(g, pts, idx, st_none)
            rsel = L.fit_subset(g, pts, idx, st_sel)
            rows.append({
                "seed": seed,
                "full_cols": int(rfull.n_params), "full_rank": int(rfull.rank),
                "full_rank_def": bool(rfull.rank_deficient),
                "full_cond": float(rfull.condition_number),
                "full_rmse_train": (None if rfull.rmse_train is None
                                    else float(rfull.rmse_train)),
                "sel_cols": int(rsel.n_params), "sel_rank": int(rsel.rank),
                "sel_rank_def": bool(rsel.rank_deficient),
                "sel_cond": float(rsel.condition_number),
                "sel_rmse_train": (None if rsel.rmse_train is None
                                   else float(rsel.rmse_train)),
                "sel_N_le_cols": bool(n_pub <= int(rsel.n_params)),
            })
        # ---- 2. selectability arithmetic, my own
        need_k5 = next(m for m in range(2, 100000)
                       if L.cv_column_cap(m, 5) >= cols_full)
        need_loo = next(m for m in range(2, 100000)
                        if L.cv_column_cap(m, m) >= cols_full)
        # ---- 3. what "selectable" buys at that N: a saturated fold fit
        order = L.sample_order(g, "sobol", 0, need_k5)
        rsat = L.fit_subset(g, pts, order[:need_k5], st_none)
        rec["modes"][dm] = {
            "n_param_sets": len(blocks),
            "full_basis_columns": cols_full,
            "published_n_min_2_d_nmax": n_pub,
            "cv_column_cap_at_2dnmax": L.cv_column_cap(n_pub, 5),
            "forced_full_basis_at_2dnmax": {
                "frac_rank_deficient": float(np.mean(
                    [r["full_rank_def"] for r in rows])),
                "rank_median": float(np.median([r["full_rank"] for r in rows])),
                "columns": int(rows[0]["full_cols"]),
                "columns_exceed_N": bool(cols_full > n_pub),
                "note": "columns > N makes rank <= N < columns, so "
                        "rank-deficiency at N = 2*d*nmax is an arithmetic "
                        "certainty, not an observation",
                "rmse_train_median": float(np.median(
                    [r["full_rmse_train"] for r in rows])),
            },
            "selected_model_at_2dnmax": {
                "columns_median": float(np.median(
                    [r["sel_cols"] for r in rows])),
                "columns_min": int(min(r["sel_cols"] for r in rows)),
                "columns_max": int(max(r["sel_cols"] for r in rows)),
                "rank_deficient_frac": float(np.mean(
                    [r["sel_rank_def"] for r in rows])),
                "cond_median": float(np.median(
                    [r["sel_cond"] for r in rows])),
                "cond_max": float(max(r["sel_cond"] for r in rows)),
                "frac_N_le_columns": float(np.mean(
                    [r["sel_N_le_cols"] for r in rows])),
                "rmse_train_median": float(np.median(
                    [r["sel_rmse_train"] for r in rows])),
            },
            "selectable_N": {
                "k5": need_k5, "loo": need_loo,
                "ratio_to_2dnmax": round(need_k5 / n_pub, 3),
                "ratio_to_columns": round(need_k5 / cols_full, 3),
                "min_fold_train_size_at_k5": min_train_size(need_k5, 5),
                "columns": cols_full,
                "fold_train_equals_columns": bool(
                    min_train_size(need_k5, 5) == cols_full),
                "fit_at_selectable_N": {
                    "n_points": int(rsat.n_points),
                    "columns": int(rsat.n_params),
                    "rank": int(rsat.rank),
                    "rank_deficient": bool(rsat.rank_deficient),
                    "cond": float(rsat.condition_number),
                    "rmse_train": (None if rsat.rmse_train is None
                                   else float(rsat.rmse_train)),
                    "rmse_cv": (None if rsat.rmse_cv is None
                                else float(rsat.rmse_cv)),
                    "full_grid_rmse": g.rmse_full(
                        L.model_of(g, rsat, blocks)),
                    "floor_note": "the whole-grid fit of the same basis is "
                                  "the floor reported in D2",
                },
            },
            "per_seed": rows,
        }
    out["molecules"][name] = rec
    for dm, v in rec["modes"].items():
        f = v["forced_full_basis_at_2dnmax"]
        s = v["selected_model_at_2dnmax"]
        sl = v["selectable_N"]
        print(f"{name:8s} {dm:8s} N=2dnmax={v['published_n_min_2_d_nmax']:2d} "
              f"cap={v['cv_column_cap_at_2dnmax']:2d} "
              f"full basis {v['full_basis_columns']:2d} cols -> "
              f"rankdef {f['frac_rank_deficient']:.0%} "
              f"(rank med {f['rank_median']:.0f}, train RMSE "
              f"{f['rmse_train_median']:.2e}) | selected "
              f"{s['columns_median']:.0f} cols "
              f"[{s['columns_min']}-{s['columns_max']}] rankdef "
              f"{s['rank_deficient_frac']:.0%} cond med {s['cond_median']:.3g} "
              f"N<=cols {s['frac_N_le_columns']:.0%} | selectable at "
              f"{sl['k5']} (loo {sl['loo']}), min fold train "
              f"{sl['min_fold_train_size_at_k5']} vs {sl['columns']} cols "
              f"-> saturated fold: {sl['fold_train_equals_columns']}",
              flush=True)

with open(os.path.join(HERE, "data", "D3_determinacy.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("wrote audit/data/D3_determinacy.json")
