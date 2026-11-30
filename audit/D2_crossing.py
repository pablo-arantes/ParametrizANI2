"""D2 + D3: re-measure the crossing myself, from the genuine floor, on the
REBUILT grids, and record the determinacy of every fit at and near it.

Seeds 0..23 (24 draws, so a median can land on .5 exactly as the published
14.5 does).  N swept from 4 (the smallest N at which the shipped 5-fold CV can
score the smallest non-trivial model: offset + one cos/sin pair = 3 columns,
and cv_column_cap(4,5) = 3) upwards in steps of 1.

Three scorings per fit, all as relative-energy RMSE against ANI-2x:
  full      every usable node (what the project uses)
  train     the N sampled nodes only
  heldout   every usable node NOT sampled

and two crossing definitions:
  first     smallest N whose fit beats the bar (what the project reports)
  sustained smallest N beyond which the fit never again rises above the bar
            within the sweep
"""
import json
import logging
import os
import sys
import time
import warnings
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/Users/pabloarantes/Downloads/ParametrizANI2")
sys.path.insert(0, HERE)
import D_lib as L  # noqa: E402

warnings.simplefilter("ignore")
logging.getLogger("parametrizani2.fitting").setLevel(logging.CRITICAL)

SEEDS = list(range(24))
NMAX = {"butane": 36, "butanol": 48, "ccssco": 56}
CELLS = [("gaff", "sobol"), ("gaff", "grid-random"), ("n123", "sobol")]
DESIGN = ("nominal", "shared")


def dist(vals, n_runs):
    got = np.array([v for v in vals if v is not None], dtype=float)
    if got.size == 0:
        return {"n_runs": n_runs, "n_crossed": 0, "frac_never": 1.0,
                "median": None, "p25": None, "p75": None, "min": None,
                "max": None, "values": list(vals)}
    return {"n_runs": n_runs, "n_crossed": int(got.size),
            "frac_never": float(1 - got.size / n_runs),
            "median": float(np.median(got)),
            "p25": float(np.percentile(got, 25)),
            "p75": float(np.percentile(got, 75)),
            "min": int(got.min()), "max": int(got.max()),
            "values": [None if v is None else int(v) for v in vals]}


def first_n(ns, vals, thr):
    for n, v in zip(ns, vals):
        if v < thr:
            return n
    return None


def sustained_n(ns, vals, thr):
    """Smallest n such that every value from n to the end of the sweep is
    below thr."""
    best = None
    for i in range(len(ns) - 1, -1, -1):
        if vals[i] < thr:
            best = ns[i]
        else:
            break
    return best


out = {
    "env": {"python": sys.version.split()[0], "numpy": np.__version__,
            "executable": sys.executable},
    "seeds": SEEDS,
    "n_min": 4,
    "n_min_justification":
        "cv_column_cap(4, n_folds=5) = 4 - ceil(4/5) = 3 >= 3 columns "
        "(global offset + one cos/sin pair); at N=3 the cap is 2, so no "
        "non-trivial model can be cross-validated and no fit is defined "
        "under the shipped model-selection path.",
    "batch": 1,
    "ridge": "ridge_auto=False (benchmark convention, and the condition the "
             "published 12/14.5 were measured under: the auto ridge postdates "
             "them)",
    "molecules": {},
}

t_start = time.time()
for name in ("butane", "butanol", "ccssco"):
    g = L.load_grid(name)
    pts = L.points_of(g)
    usable = np.where(g.mask())[0]
    bar = g.gaff2_bar()
    nmax = min(NMAX[name], int(usable.size))
    rec = {
        "d": g.d, "n_nodes": g.n, "n_usable": int(usable.size),
        "step_deg": g.step_deg,
        "geometry_strategy": g.meta.get("geometry", {}).get("strategy"),
        "n_starts": g.meta.get("geometry", {}).get("n_starts"),
        "gaff2_bar": bar,
        "zero_correction_rmse": g.rmse_full(g.e_mm),
        "zero_correction_beats_bar": bool(g.rmse_full(g.e_mm) < bar),
        "n_max_swept": nmax,
        "floors": {}, "cells": {},
    }
    for dm in DESIGN:
        blocks = L.blocks_of(g, dm)
        st_floor = L.settings_for("gaff", dm)
        res = L.fit_subset(g, pts, list(usable), st_floor)
        rec["floors"][dm] = {
            "rmse": g.rmse_full(L.model_of(g, res, blocks)),
            "columns": int(res.n_params), "rank": int(res.rank),
            "cond": float(res.condition_number),
            "n_terms": int(sum(len(p.terms)
                               for p in res.parameter_sets.values())),
            "n_param_sets": len(blocks),
            "full_basis_columns": L.full_basis_columns(g, dm, (1, 2, 3, 4, 6)),
        }

    for tc, sm in CELLS:
        for dm in DESIGN:
            st = L.settings_for(tc, dm)
            blocks = L.blocks_of(g, dm)
            floor = rec["floors"][dm]["rmse"]
            per_seed = []
            for seed in SEEDS:
                order = L.sample_order(g, sm, seed, nmax)
                ns, rf, rt, rh = [], [], [], []
                cols, ranks, conds, rdef, nterms = [], [], [], [], []
                for n in range(4, len(order) + 1):
                    idx = order[:n]
                    r = L.fit_subset(g, pts, idx, st)
                    model = L.model_of(g, r, blocks)
                    ho = np.setdiff1d(usable, np.array(idx))
                    ns.append(n)
                    rf.append(g.rmse_full(model))
                    rt.append(g.rmse_on(model, idx))
                    rh.append(g.rmse_on(model, ho))
                    cols.append(int(r.n_params))
                    ranks.append(int(r.rank))
                    conds.append(float(r.condition_number))
                    rdef.append(bool(r.rank_deficient))
                    nterms.append(int(sum(len(p.terms)
                                          for p in r.parameter_sets.values())))
                per_seed.append({
                    "seed": seed, "n": ns,
                    "rmse_full": [round(x, 6) for x in rf],
                    "rmse_train": [round(x, 6) for x in rt],
                    "rmse_heldout": [round(x, 6) for x in rh],
                    "columns": cols, "rank": ranks,
                    "cond": [round(x, 3) for x in conds],
                    "rank_deficient": rdef, "n_terms": nterms,
                    "first_full": first_n(ns, rf, bar),
                    "first_train": first_n(ns, rt, bar),
                    "first_heldout": first_n(ns, rh, bar),
                    "sustained_full": sustained_n(ns, rf, bar),
                    "sustained_heldout": sustained_n(ns, rh, bar),
                    "first_within_abs01": first_n(ns, rf, floor + 0.1 + 1e-15),
                    "sustained_within_abs01":
                        sustained_n(ns, rf, floor + 0.1 + 1e-15),
                    "first_within_rel10pct":
                        first_n(ns, rf, floor * 1.10 + 1e-15),
                })
            cell = {
                "term_config": tc, "sampling_mode": sm, "design_mode": dm,
                "floor": floor,
                "bar": bar,
                "first_full": dist([p["first_full"] for p in per_seed],
                                   len(SEEDS)),
                "first_train": dist([p["first_train"] for p in per_seed],
                                    len(SEEDS)),
                "first_heldout": dist([p["first_heldout"] for p in per_seed],
                                      len(SEEDS)),
                "sustained_full": dist([p["sustained_full"] for p in per_seed],
                                       len(SEEDS)),
                "sustained_heldout": dist(
                    [p["sustained_heldout"] for p in per_seed], len(SEEDS)),
                "first_within_abs01": dist(
                    [p["first_within_abs01"] for p in per_seed], len(SEEDS)),
                "sustained_within_abs01": dist(
                    [p["sustained_within_abs01"] for p in per_seed],
                    len(SEEDS)),
                "first_within_rel10pct": dist(
                    [p["first_within_rel10pct"] for p in per_seed],
                    len(SEEDS)),
                "per_seed": per_seed if sm == "sobol" and tc == "gaff"
                else None,
            }
            # determinacy at and around the crossing
            med = cell["first_full"]["median"]
            det = {}
            if med is not None:
                for nq in sorted({max(4, int(med) - 2), int(med),
                                  int(med) + 2, 2 * g.d * 5}):
                    rows = [p for p in per_seed if nq in p["n"]]
                    if not rows:
                        continue
                    i = [p["n"].index(nq) for p in rows]
                    det[str(nq)] = {
                        "n_params_median": float(np.median(
                            [p["columns"][j] for p, j in zip(rows, i)])),
                        "n_params_max": int(max(
                            p["columns"][j] for p, j in zip(rows, i))),
                        "rank_median": float(np.median(
                            [p["rank"][j] for p, j in zip(rows, i)])),
                        "cond_median": float(np.median(
                            [p["cond"][j] for p, j in zip(rows, i)])),
                        "cond_max": float(max(
                            p["cond"][j] for p, j in zip(rows, i))),
                        "frac_rank_deficient": float(np.mean(
                            [p["rank_deficient"][j]
                             for p, j in zip(rows, i)])),
                        "frac_N_le_n_params": float(np.mean(
                            [nq <= p["columns"][j] for p, j in zip(rows, i)])),
                        "frac_N_le_rank": float(np.mean(
                            [nq <= p["rank"][j] for p, j in zip(rows, i)])),
                        "cv_column_cap": L.cv_column_cap(nq, 5),
                    }
            cell["determinacy_near_crossing"] = det
            rec["cells"][f"{tc}/{dm}/{sm}"] = cell
            print(f"{name:8s} {tc:6s} {dm:8s} {sm:12s} "
                  f"first_full med={cell['first_full']['median']} "
                  f"IQR={cell['first_full']['p25']}-{cell['first_full']['p75']}"
                  f" min={cell['first_full']['min']} "
                  f"max={cell['first_full']['max']} | "
                  f"sustained med={cell['sustained_full']['median']} | "
                  f"heldout med={cell['first_heldout']['median']} | "
                  f"train med={cell['first_train']['median']} "
                  f"[{time.time() - t_start:.0f}s]", flush=True)
    out["molecules"][name] = rec

with open(os.path.join(HERE, "data", "D2_crossing.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("wrote audit/data/D2_crossing.json", time.time() - t_start, "s")
