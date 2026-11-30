"""E: independent reproduction of the published joint-vs-separate numbers.

Instrument check.  Everything measured with audit/E_lib.py (my own code,
parametrizani2 public API only) on the SAME grid the published numbers used
(the superseded single-start grids) and the SAME stored relaxed-scan records.

    OMP_NUM_THREADS=2 python audit/E_repro.py
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import E_lib as L  # noqa: E402

REPO = L.REPO
OUT = os.path.join(REPO, "audit", "data")
DRAWS = int(os.environ.get("E_DRAWS", "20"))


def joint_draws(g, usable, nb, dm, draws, eval_masks):
    """draws independent joint fits on nb random usable nodes."""
    res = []
    for seed in range(draws):
        pick = np.sort(np.random.default_rng(seed).choice(
            usable, size=min(nb, usable.size), replace=False))
        r = L.joint_fit(g, pick, dm)
        row = {"seed": seed, "n": int(len(pick)),
               "rank": int(r.rank), "n_cols": int(r.n_params),
               "cond": float(r.condition_number),
               "ridge": float(r.ridge_used),
               "rows": [int(i) for i in pick]}
        blocks = eval_masks["blocks"]
        row["full"] = L.score_on(g, r.parameter_sets, blocks, eval_masks["full"])
        row["heldout_own"] = L.score_on(g, r.parameter_sets, blocks,
                                        L.exclude(eval_masks["full"], pick))
        tm = np.zeros_like(eval_masks["full"])
        tm[pick] = True
        row["train_only"] = L.score_on(g, r.parameter_sets, blocks, tm)
        row["common_heldout"] = L.score_on(g, r.parameter_sets, blocks,
                                           eval_masks["common"])
        res.append(row)
    return res


def main():
    out = {"note": "auditor E, independent reproduction on the SUPERSEDED "
                   "single-start grids with the stored relaxed-scan records",
           "draws": DRAWS, "molecules": {}}
    for mol in ("butanol", "ccssco"):
        g = L.load_grid(mol, variant="singlestart")
        scans = json.load(open(os.path.join(REPO, "reports/data",
                                            f"relaxed_scans_{mol}.json")))
        chain = json.load(open(os.path.join(REPO, "reports/data",
                                            f"relaxed_scans_v1chain_{mol}.json")))
        mslice = L.minimum_slice(g)
        base = g.mask()
        usable = np.flatnonzero(base)
        sep_nodes = L.slice_node_set(g, mslice)
        # the COMMON held-out set: every usable node that is nobody's training
        # node.  The fixed slice's lines plus every joint draw's nodes at the
        # budgets used below.
        budget = int(len(sep_nodes))
        all_train = set(int(i) for i in sep_nodes)
        for nb in sorted({budget, budget + g.d, 4 * (budget + g.d)}):
            for seed in range(DRAWS):
                pick = np.random.default_rng(seed).choice(
                    usable, size=min(nb, usable.size), replace=False)
                all_train |= set(int(i) for i in pick)
        common = L.exclude(base, sorted(all_train))
        rec = {"d": g.d, "grid_path": os.path.relpath(g.path, REPO),
               "grid_n_starts": g.n_starts,
               "n_usable": int(np.sum(base)),
               "minimum_slice": mslice,
               "scan_slice_origin": list(scans["slice_origin"]),
               "slice_matches": bool(np.allclose(mslice, scans["slice_origin"])),
               "budget_nodes": budget,
               "n_common_heldout": int(np.sum(common)),
               "gaff2_full": L.gaff2_rmse_on(g, base),
               "gaff2_heldout_fixedslice": L.gaff2_rmse_on(
                   g, L.exclude(base, sep_nodes)),
               "gaff2_common_heldout": L.gaff2_rmse_on(g, common),
               "modes": {}}
        for dm in ("nominal", "shared"):
            blocks = L.blocks_of(g, dm, "mm")
            em = {"full": base, "common": common, "blocks": blocks}
            m = {}
            # ---- floor
            fr = L.joint_fit(g, usable, dm)
            m["floor_full"] = L.score_on(g, fr.parameter_sets, blocks, base)
            # ---- fixed slice separate
            by_dim = {q: L.points_of(g, L.slice_rows(g, q, mslice))
                      for q in range(g.d)}
            for tag, kd in (("fixed_slice", False), ("fixed_slice_drivenkeys", True)):
                s = L.separate_fit(g, by_dim, dm, keep_driven=kd)
                tmask = np.zeros_like(base)
                tmask[sep_nodes] = True
                m[tag] = {
                    "n_points": s["n_points"],
                    "n_training_nodes": int(len(sep_nodes)),
                    "full": L.score_on(g, s["parameter_sets"], blocks, base),
                    "heldout_own": L.score_on(g, s["parameter_sets"], blocks,
                                              L.exclude(base, sep_nodes)),
                    "train_only": L.score_on(g, s["parameter_sets"], blocks, tmask),
                    "common_heldout": L.score_on(g, s["parameter_sets"], blocks,
                                                 common),
                    "contested_keys": s["contested_keys"],
                    "per_scan": s["per_scan"],
                }
            # ---- relaxed separate variants
            m["relaxed"] = {}
            for src, rule, starts, tag in (
                (scans, "lowest_e_ref", int(scans["n_starts"]),
                 f"multistart_{int(scans['n_starts'])}"),
                (scans, "in_basin", int(scans["n_starts"]),
                 f"in_basin_{int(scans['n_starts'])}"),
                (scans, "first", 1, "singlestart"),
                (chain, "first", 1, "v1_warm_start_chain"),
            ):
                pts = L.scan_points(src, rule=rule, max_starts=starts)
                for kd in (False, True):
                    s = L.separate_fit(g, pts, dm, keep_driven=kd)
                    key = tag + ("_drivenkeys" if kd else "")
                    m["relaxed"][key] = {
                        "n_points": s["n_points"],
                        "n_reference_calls": int(s["n_points"] * (starts or 1)),
                        "full": L.score_on(g, s["parameter_sets"], blocks, base),
                        "common_heldout": L.score_on(g, s["parameter_sets"],
                                                     blocks, common),
                        "per_scan": s["per_scan"],
                    }
            # ---- joint draws at several budgets
            m["joint"] = {}
            for nb in sorted({budget, budget + g.d, 4 * (budget + g.d)}):
                t0 = time.time()
                rows = joint_draws(g, usable, nb, dm, DRAWS, em)
                arr = {k: np.array([r[k] for r in rows]) for k in
                       ("full", "heldout_own", "train_only", "common_heldout")}
                m["joint"][str(nb)] = {
                    "n_points": nb,
                    "stats": {k: {"median": float(np.median(v)),
                                  "mean": float(np.mean(v)),
                                  "sd": float(np.std(v)),
                                  "best": float(np.min(v)),
                                  "worst": float(np.max(v))}
                              for k, v in arr.items()},
                    "values": {k: [float(x) for x in v] for k, v in arr.items()},
                    "rank_deficient_draws": int(sum(
                        1 for r in rows if r["rank"] < r["n_cols"])),
                    "cond_median": float(np.median([r["cond"] for r in rows])),
                    "ridge_median": float(np.median([r["ridge"] for r in rows])),
                    "wall_s": time.time() - t0,
                }
                print(f"  {mol} {dm} joint@{nb}: "
                      f"full {m['joint'][str(nb)]['stats']['full']['median']:.4f} "
                      f"held {m['joint'][str(nb)]['stats']['heldout_own']['median']:.4f} "
                      f"common {m['joint'][str(nb)]['stats']['common_heldout']['median']:.4f} "
                      f"({time.time()-t0:.0f}s)", flush=True)
            rec["modes"][dm] = m
        out["molecules"][mol] = rec
        print(f"== {mol} done", flush=True)
    with open(os.path.join(OUT, "E_repro_superseded.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("wrote audit/data/E_repro_superseded.json")


if __name__ == "__main__":
    main()
