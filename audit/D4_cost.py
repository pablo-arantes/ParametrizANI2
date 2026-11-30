"""D4: the cost ratio against a full scan, and a re-measurement of
"points to match the full-grid fit".

Part A: arithmetic on every cost/scaling ratio stated in reports/SUMMARY.md
        sections 2 and 4 and in reports/changes/item3_linearity.md, in points
        AND in reference optimizations (n_starts read from each grid's own
        metadata, so both sides of the ratio are counted in the same unit).

Part B: the match-the-floor criterion re-measured on the REBUILT grids with my
        own sampler and fit, three tolerances:
          abs 0.1    - the project's definition (floor + 0.1 kcal/mol)
          rel 10%    - my own: floor * 1.10
          abs 0.1248 - the project's own stated d=3 reference noise floor,
                       which is the resolution the d=3 grid actually has
        reported as first-passage AND as sustained.
"""
import json
import logging
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/Users/pabloarantes/Downloads/ParametrizANI2")
sys.path.insert(0, HERE)
import D_lib as L  # noqa: E402

warnings.simplefilter("ignore")
logging.getLogger("parametrizani2.fitting").setLevel(logging.CRITICAL)

out = {}

# ===================================================== Part A: the arithmetic
nodes = {"butane": 36, "butanol": 576, "ccssco": 5832}
starts = {}
for name in nodes:
    g = L.load_grid(name)
    starts[name] = int(g.meta.get("geometry", {}).get("n_starts", 0))
    assert g.n == nodes[name], (name, g.n)

A = {
    "grid_nodes": nodes,
    "n_starts_per_node_from_grid_meta": starts,
    "reference_optimizations_for_a_full_grid": {
        k: nodes[k] * starts[k] for k in nodes},
    "unseen_cross_check_from_SUMMARY_7":
        {"nodes": 1872, "optimizations": 7488, "ratio": 7488 / 1872},
    "ratios": {},
}


def R(label, num, den, stated):
    A["ratios"][label] = {
        "numerator": num, "denominator": den,
        "computed": round(num / den, 4) if den else None,
        "stated": stated,
        "agrees": (stated is None or
                   abs(num / den - stated) <= 0.05 * max(1.0, abs(stated))),
    }


# SUMMARY section 2 / item3 section 7: crossing vs full grid (points)
R("full_grid/crossing d=1 (36 / 12)", 36, 12, None)
R("full_grid/crossing d=2 (576 / 14.5)", 576, 14.5, None)
R("full_grid/crossing d=3 (5832 / 21)", 5832, 21, None)
# the same in reference optimizations - both sides x n_starts
R("refopt full_grid/crossing d=2 (2304 / 58)", 576 * 4, 14.5 * 4, None)
R("refopt full_grid/crossing d=3 (23328 / 84)", 5832 * 4, 21 * 4, None)

# SUMMARY section 2 / item3: match the floor
R("full_grid/match d=2 shared (576 / 60)", 576, 60, None)
R("full_grid/match d=3 shared (5832 / 258)", 5832, 258, None)
R("full_grid/match d=2 nominal (576 / 26)", 576, 26, None)
R("full_grid/match d=3 nominal (5832 / 145.5)", 5832, 145.5, None)

# item3 stated scalings
R("match d=3/d=2 shared 258/60  (stated 4.3x)", 258, 60, 4.3)
R("match d=3/d=2 nominal 145.5/26 (stated 5.6x)", 145.5, 26, 5.6)
R("grid d=3/d=2 5832/576 (stated 10.1x)", 5832, 576, 10.1)
R("crossing d=3/d=1 21/12 (stated 1.75x)", 21, 12, 1.75)
R("crossing min d=3/d=1 11/8 (stated 1.4x)", 11, 8, 1.4)
R("bar span superseded 3.1982/0.0705 (stated 45x)", 3.1982, 0.0705, 45.0)

# selectability ratios of item3 section 3
for lab, a, b, st in (("butane nominal 14/10", 14, 10, 1.40),
                      ("butane shared 39/10", 39, 10, 3.90),
                      ("butanol nominal 27/20", 27, 20, 1.35),
                      ("butanol shared 89/20", 89, 20, 4.45),
                      ("ccssco nominal 39/30", 39, 30, 1.30),
                      ("ccssco shared 64/30", 64, 30, 2.13)):
    R("selectable/2dnmax " + lab, a, b, st)
for lab, a, b in (("butane nominal 14/11", 14, 11), ("butane shared 39/31", 39, 31),
                  ("butanol nominal 27/21", 27, 21), ("butanol shared 89/71", 89, 71),
                  ("ccssco nominal 39/31", 39, 31), ("ccssco shared 64/51", 64, 51)):
    R("selectable/columns " + lab, a, b, 1.25)

# the "17-40x saving over a full relaxed scan" claim: every cell of the
# published convergence study, so the real range can be stated
conv = json.load(open("/Users/pabloarantes/Downloads/ParametrizANI2/"
                      "reports/data/convergence_summary.json"))
sav = {}
for mol in conv:
    for cell, v in mol["modes"].items():
        med = v["n_within_0.1_median"]
        sav[f"{mol['molecule']}/{cell}"] = {
            "match_median_points": med,
            "n_within_failed": v["n_within_0.1_failed"],
            "grid_nodes": mol["n_grid_nodes"],
            "saving": None if not med else round(mol["n_grid_nodes"] / med, 2),
            "saving_reported_in_json": v.get("saving_vs_grid_median"),
        }
vals = [v["saving"] for v in sav.values() if v["saving"]]
A["saving_vs_full_grid_all_cells"] = sav
A["saving_range_over_all_cells"] = [min(vals), max(vals)]
A["saving_claim_in_item3"] = "17-40x"
A["saving_claim_covers_all_cells"] = bool(min(vals) >= 17 * 0.95)
out["partA_arithmetic"] = A
print(json.dumps({"saving_range_all_cells": A["saving_range_over_all_cells"],
                  "claim": "17-40x"}, indent=1))
for k, v in A["ratios"].items():
    if v["stated"] is not None and not v["agrees"]:
        print("  RATIO MISMATCH:", k, v)

# ================================================= Part B: the match criterion
SEEDS = list(range(12))
NOISE_D3 = 0.1248  # SUMMARY section 4's own d=3 reference noise floor


def schedule(n_avail, fine_to=80, step=6, hard=420):
    ns = list(range(4, min(fine_to, n_avail) + 1))
    n = ns[-1] + step if ns else 4
    while n <= min(hard, n_avail):
        ns.append(n)
        n += step
    return ns


def first_n(ns, vals, thr):
    for n, v in zip(ns, vals):
        if v <= thr:
            return n
    return None


def sustained_n(ns, vals, thr):
    best = None
    for i in range(len(ns) - 1, -1, -1):
        if vals[i] <= thr:
            best = ns[i]
        else:
            break
    return best


def dist(vals):
    got = np.array([v for v in vals if v is not None], dtype=float)
    if got.size == 0:
        return {"n_crossed": 0, "n_runs": len(vals), "median": None,
                "frac_never": 1.0, "values": list(vals)}
    return {"n_crossed": int(got.size), "n_runs": len(vals),
            "frac_never": float(1 - got.size / len(vals)),
            "median": float(np.median(got)),
            "p25": float(np.percentile(got, 25)),
            "p75": float(np.percentile(got, 75)),
            "min": int(got.min()), "max": int(got.max()),
            "values": [None if v is None else int(v) for v in vals]}


B = {"seeds": SEEDS, "sampling_mode": "sobol", "term_config": "gaff",
     "tolerances": {"project_abs": 0.1, "mine_rel": 0.10,
                    "d3_noise_floor_abs": NOISE_D3},
     "molecules": {}}
t0 = time.time()
for name in ("butanol", "ccssco"):
    g = L.load_grid(name)
    pts = L.points_of(g)
    usable = np.where(g.mask())[0]
    ns_sched = schedule(int(usable.size))
    rec = {"d": g.d, "n_nodes": g.n, "schedule_first": ns_sched[:6],
           "schedule_last": ns_sched[-3:], "n_schedule": len(ns_sched),
           "gaff2_bar": g.gaff2_bar(), "modes": {}}
    for dm in ("nominal", "shared"):
        blocks = L.blocks_of(g, dm)
        st = L.settings_for("gaff", dm)
        res = L.fit_subset(g, pts, list(usable), st)
        floor = g.rmse_full(L.model_of(g, res, blocks))
        thr = {"project_abs": floor + 0.1,
               "mine_rel": floor * 1.10,
               "d3_noise_floor_abs": floor + NOISE_D3}
        firsts = {k: [] for k in thr}
        susts = {k: [] for k in thr}
        best_rmse = []
        for seed in SEEDS:
            order = L.sample_order(g, "sobol", seed, max(ns_sched))
            ns, rm = [], []
            for n in ns_sched:
                if n > len(order):
                    break
                r = L.fit_subset(g, pts, order[:n], st)
                ns.append(n)
                rm.append(g.rmse_full(L.model_of(g, r, blocks)))
            best_rmse.append(float(min(rm)))
            for k, t in thr.items():
                firsts[k].append(first_n(ns, rm, t))
                susts[k].append(sustained_n(ns, rm, t))
        rec["modes"][dm] = {
            "floor": floor, "thresholds": thr,
            "best_rmse_reached_median": float(np.median(best_rmse)),
            "first": {k: dist(v) for k, v in firsts.items()},
            "sustained": {k: dist(v) for k, v in susts.items()},
        }
        f = rec["modes"][dm]["first"]
        print(f"{name:8s} {dm:8s} floor={floor:.4f} | "
              f"abs0.1 first med={f['project_abs']['median']} "
              f"never={f['project_abs']['frac_never']:.0%} | "
              f"rel10% first med={f['mine_rel']['median']} "
              f"never={f['mine_rel']['frac_never']:.0%} | "
              f"abs{NOISE_D3} first med={f['d3_noise_floor_abs']['median']} "
              f"never={f['d3_noise_floor_abs']['frac_never']:.0%} "
              f"[{time.time() - t0:.0f}s]", flush=True)
    B["molecules"][name] = rec
out["partB_match_remeasured"] = B

with open(os.path.join(HERE, "data", "D4_cost.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print("wrote audit/data/D4_cost.json", round(time.time() - t0), "s")
