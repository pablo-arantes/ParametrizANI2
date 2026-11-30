"""E: the joint-vs-separate comparison, re-done with my own instruments.

For one grid (variant) and one pair of relaxed-scan files, this produces, for
every design mode and both fitter configurations (shipped default = ridge_auto
on, and ridge off = the configuration the published numbers were produced
with):

* every separate protocol, scored three ways -- full surface, own training
  nodes excluded, own training nodes ONLY;
* joint fits on random torus samples at every budget any protocol pays for,
  over ``--draws`` seeds, scored the same three ways;
* a **paired** head-to-head: for each (protocol, joint draw) the evaluation
  set is the usable nodes minus BOTH sides' training nodes, so the two RMSEs
  are computed on an identical set.  Gap, win rate and the GAFF2 bar are all
  on that same set;
* the cost accounting on both axes, with ``grid_n_starts`` taken from the
  grid's own metadata and also forced to 1.

    python audit/E_fair.py --variant default --molecule butanol \
        --scans audit/data/E_scans_butanol_default_ms4.json \
        --chain audit/data/E_scans_butanol_default_v1chain.json \
        --draws 25 --json audit/data/E_fair_butanol_default.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import E_lib as L  # noqa: E402

REPO = L.REPO

RIDGE_VARIANTS = {
    "shipped_default": {},
    "ridge_off": {"ridge_auto": False, "ridge": 0.0},
}


def three_scorings(g, psets, blocks, base, train_rows):
    tmask = np.zeros_like(base)
    if len(train_rows):
        tmask[np.asarray(list(train_rows), dtype=int)] = True
        tmask &= base
    return {
        "full": L.score_on(g, psets, blocks, base),
        "heldout_own": L.score_on(g, psets, blocks, L.exclude(base, train_rows)),
        "train_only": (L.score_on(g, psets, blocks, tmask)
                       if np.count_nonzero(tmask) >= 2 else None),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--variant", default="default")
    ap.add_argument("--scans", required=True)
    ap.add_argument("--chain", required=True)
    ap.add_argument("--draws", type=int, default=25)
    ap.add_argument("--design-modes", default="nominal,shared")
    ap.add_argument("--json", required=True)
    args = ap.parse_args(argv)

    g = L.load_grid(args.molecule, variant=args.variant)
    scans = json.load(open(args.scans))
    chain = json.load(open(args.chain))
    for tag, s in (("scans", scans), ("chain", chain)):
        if int(s["d"]) != g.d:
            raise SystemExit(f"{tag}: d mismatch")
        if str(s.get("mm_settings", {}).get("zeroing")) != "atom_indices":
            raise SystemExit(f"{tag}: zeroing is not atom_indices")
    base = g.mask()
    usable = np.flatnonzero(base)
    ms = L.minimum_slice(g)
    sep_nodes = L.slice_node_set(g, ms)
    budget = int(len(sep_nodes))
    gns = g.n_starts
    draws = int(args.draws)

    out: Dict[str, Any] = {
        "molecule": args.molecule, "variant": args.variant,
        "grid_path": os.path.relpath(g.path, REPO),
        "grid_geometry": g.meta.get("geometry", {}),
        "grid_n_starts": gns, "d": g.d, "step_deg": g.step_deg,
        "n_nodes": g.n, "n_usable": int(np.sum(base)),
        "minimum_slice": ms,
        "scan_slice_origin": list(scans["slice_origin"]),
        "slice_origin_matches": bool(np.allclose(ms, scans["slice_origin"])),
        "chain_slice_origin": list(chain["slice_origin"]),
        "fixed_slice_budget_nodes": budget,
        "fixed_slice_training_fraction": float(budget / max(1, np.sum(base))),
        "gaff2_full": L.gaff2_rmse_on(g, base),
        "scans_file": os.path.relpath(os.path.abspath(args.scans), REPO),
        "chain_file": os.path.relpath(os.path.abspath(args.chain), REPO),
        "draws": draws,
        "env": {"executable": sys.executable, "numpy": np.__version__},
        "command": " ".join([os.path.relpath(os.path.abspath(__file__), REPO)]
                            + list(sys.argv[1:])),
        "modes": {},
    }

    # ---- separate protocols: training point sets (shared across modes) ----
    protocols: Dict[str, Dict[str, Any]] = {
        "fixed_slice": {
            "by_dim": {q: L.points_of(g, L.slice_rows(g, q, ms)) for q in range(g.d)},
            "train_rows": [int(i) for i in sep_nodes],
            "n_points": budget,
            # a fixed slice REUSES grid nodes, so it pays the grid's own cost
            "n_calls": budget * gns,
            "n_calls_gns1": budget,
        },
    }
    ns = int(scans["n_starts"])
    for src, rule, starts, tag in (
        (scans, "lowest_e_ref", ns, f"relaxed_multistart_{ns}"),
        (scans, "in_basin", ns, f"relaxed_in_basin_{ns}"),
        (scans, "first", 1, "relaxed_singlestart"),
        (chain, "first", 1, "relaxed_v1_warm_start_chain"),
    ):
        by_dim = L.scan_points(src, rule=rule, max_starts=starts)
        npts = sum(len(v) for v in by_dim.values())
        protocols[tag] = {"by_dim": by_dim, "train_rows": [],
                          "n_points": npts,
                          "n_calls": npts * (starts or 1),
                          "n_calls_gns1": npts * (starts or 1)}

    budgets = {budget}
    for p in protocols.values():
        budgets.add(min(int(usable.size), max(1, p["n_points"])))
        budgets.add(min(int(usable.size), max(1, int(round(p["n_calls"] / gns)))))
        budgets.add(min(int(usable.size), max(1, int(round(p["n_calls_gns1"] / 1)))))
    budgets = sorted(budgets)
    out["joint_budgets"] = budgets
    out["cost_table"] = {k: {"n_points": v["n_points"], "n_calls": v["n_calls"],
                             "n_calls_if_gns1": v["n_calls_gns1"],
                             "joint_pts_at_equal_calls": min(
                                 int(usable.size),
                                 max(1, int(round(v["n_calls"] / gns)))),
                             "joint_pts_at_equal_calls_gns1": min(
                                 int(usable.size), max(1, v["n_calls_gns1"]))}
                         for k, v in protocols.items()}

    # pre-draw the joint samples so the SAME samples are used in every mode
    draw_rows = {nb: [np.sort(np.random.default_rng(seed).choice(
        usable, size=min(nb, usable.size), replace=False)) for seed in range(draws)]
        for nb in budgets}

    for dm in [m.strip() for m in args.design_modes.split(",") if m.strip()]:
        blocks = L.blocks_of(g, dm, "mm")
        mrec: Dict[str, Any] = {}
        for rv, kw in RIDGE_VARIANTS.items():
            t0 = time.time()
            rec: Dict[str, Any] = {"fitter": kw or "defaults(ridge_auto=True)"}
            fr = L.joint_fit(g, usable, dm, **kw)
            rec["floor_full"] = L.score_on(g, fr.parameter_sets, blocks, base)
            rec["floor_cancellation"] = float(fr.cancellation_ratio)
            rec["floor_ridge"] = float(fr.ridge_used)

            # --- separate protocols
            rec["separate"] = {}
            for tag, p in protocols.items():
                s = L.separate_fit(g, p["by_dim"], dm, **kw)
                e = three_scorings(g, s["parameter_sets"], blocks, base,
                                   p["train_rows"])
                e.update(n_points=p["n_points"], n_calls=p["n_calls"],
                         contested_keys=s["contested_keys"],
                         per_scan=s["per_scan"],
                         psets=sorted(s["parameter_sets"]))
                rec["separate"][tag] = e
                rec["separate"][tag]["_pset_obj_id"] = tag
                p[f"psets_{dm}_{rv}"] = s["parameter_sets"]

            # --- joint draws
            rec["joint"] = {}
            for nb in budgets:
                rows = []
                for seed, pick in enumerate(draw_rows[nb]):
                    r = L.joint_fit(g, pick, dm, **kw)
                    e = three_scorings(g, r.parameter_sets, blocks, base, pick)
                    e.update(seed=seed, rank=int(r.rank), n_cols=int(r.n_params),
                             cond=float(r.condition_number),
                             ridge=float(r.ridge_used),
                             cancellation=float(r.cancellation_ratio))
                    rows.append(e)
                    # keep the parameter sets for the paired comparison
                    e["_psets"] = r.parameter_sets
                stat = {}
                for k in ("full", "heldout_own"):
                    v = np.array([x[k] for x in rows], dtype=float)
                    stat[k] = {"median": float(np.median(v)),
                               "mean": float(np.mean(v)), "sd": float(np.std(v)),
                               "best": float(np.min(v)), "worst": float(np.max(v)),
                               "values": [float(x) for x in v],
                               "frac_beating_gaff2_fullbar": float(np.mean(
                                   v < out["gaff2_full"]))}
                rec["joint"][str(nb)] = {
                    "n_points": nb, "n_calls": nb * gns,
                    "stats": stat,
                    "rank_deficient_draws": int(sum(1 for x in rows
                                                    if x["rank"] < x["n_cols"])),
                    "cond_median": float(np.median([x["cond"] for x in rows])),
                    "ridge_median": float(np.median([x["ridge"] for x in rows])),
                }
                rec["joint"][str(nb)]["_rows"] = rows

            # --- PAIRED head-to-head on a common evaluation set
            rec["paired"] = {}
            for tag, p in protocols.items():
                sp = p[f"psets_{dm}_{rv}"]
                entry: Dict[str, Any] = {
                    "n_points": p["n_points"], "n_calls": p["n_calls"],
                }
                axes = {
                    "equal_points": min(int(usable.size), max(1, p["n_points"])),
                    "equal_calls": min(int(usable.size),
                                       max(1, int(round(p["n_calls"] / gns)))),
                    "equal_calls_gns1": min(int(usable.size),
                                            max(1, p["n_calls_gns1"])),
                }
                for axis, nb in axes.items():
                    gaps, wins, sepv, jointv, gaffbeat_j, gaffbeat_s = [], [], [], [], [], []
                    for row in rec["joint"][str(nb)]["_rows"]:
                        ex = sorted(set(int(i) for i in row["_psets"] and []) )
                        pick = draw_rows[nb][row["seed"]]
                        m = L.exclude(base, list(pick) + list(p["train_rows"]))
                        sv = L.score_on(g, sp, blocks, m)
                        jv = L.score_on(g, row["_psets"], blocks, m)
                        bar = L.gaff2_rmse_on(g, m)
                        sepv.append(sv); jointv.append(jv)
                        gaps.append(sv - jv); wins.append(jv < sv)
                        gaffbeat_j.append(jv < bar); gaffbeat_s.append(sv < bar)
                    entry[axis] = {
                        "joint_budget": nb,
                        "separate_rmse_mean": float(np.mean(sepv)),
                        "separate_rmse_sd": float(np.std(sepv)),
                        "joint_median": float(np.median(jointv)),
                        "joint_sd": float(np.std(jointv)),
                        "gap_median": float(np.median(gaps)),
                        "gap_mean": float(np.mean(gaps)),
                        "gap_sd": float(np.std(gaps)),
                        "joint_win_rate": float(np.mean(wins)),
                        "joint_frac_beating_gaff2": float(np.mean(gaffbeat_j)),
                        "separate_frac_beating_gaff2": float(np.mean(gaffbeat_s)),
                        "gaps": [float(x) for x in gaps],
                    }
                rec["paired"][tag] = entry

            # --- verdicts: separate at its best, per axis, paired
            rec["verdict"] = {}
            for axis in ("equal_points", "equal_calls", "equal_calls_gns1"):
                best = min(protocols,
                           key=lambda k: rec["paired"][k][axis]["separate_rmse_mean"])
                h = rec["paired"][best][axis]
                rec["verdict"][axis] = {
                    "separate_best_method": best,
                    "separate_rmse": h["separate_rmse_mean"],
                    "joint_median": h["joint_median"],
                    "joint_budget": h["joint_budget"],
                    "gap_median": h["gap_median"],
                    "gap_sd": h["gap_sd"],
                    "joint_win_rate": h["joint_win_rate"],
                    "joint_frac_beating_gaff2": h["joint_frac_beating_gaff2"],
                    "separate_frac_beating_gaff2": h["separate_frac_beating_gaff2"],
                }
            # strip the un-serializable parameter sets
            for nb in budgets:
                for row in rec["joint"][str(nb)]["_rows"]:
                    row.pop("_psets", None)
                rec["joint"][str(nb)]["_rows"] = [
                    {k: v for k, v in row.items() if k != "_psets"}
                    for row in rec["joint"][str(nb)]["_rows"]]
            for tag in rec["separate"]:
                rec["separate"][tag].pop("_pset_obj_id", None)
            rec["wall_s"] = time.time() - t0
            mrec[rv] = rec
            print(f"  {args.molecule}/{args.variant} {dm}/{rv}: "
                  f"floor {rec['floor_full']:.4f}  "
                  + "  ".join(
                      f"{a}: sep({rec['verdict'][a]['separate_best_method']})"
                      f" {rec['verdict'][a]['separate_rmse']:.4f} vs joint@"
                      f"{rec['verdict'][a]['joint_budget']}"
                      f" {rec['verdict'][a]['joint_median']:.4f} gap "
                      f"{rec['verdict'][a]['gap_median']:+.4f} win "
                      f"{rec['verdict'][a]['joint_win_rate']:.0%}"
                      for a in ("equal_points", "equal_calls"))
                  + f"  ({rec['wall_s']:.0f}s)", flush=True)
        out["modes"][dm] = mrec

    os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
