"""E: is the published shared-mode number reproducible only with ridge off?"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import E_lib as L

REPO = L.REPO
res = {}
for mol, pub in (("butanol", {"j47_full": 0.5171, "j47_held": 0.5303,
                              "fs_full": 2.3212, "fs_held": 2.3650,
                              "ms4_full": 1.3215}),
                 ("ccssco", {"j52_full": 2.5626, "j52_held": 2.5708,
                             "fs_full": 4.2220, "fs_held": 4.2344,
                             "ms4_full": 2.6592})):
    g = L.load_grid(mol, variant="singlestart")
    scans = json.load(open(os.path.join(REPO, "reports/data", f"relaxed_scans_{mol}.json")))
    base = g.mask(); usable = np.flatnonzero(base)
    ms = L.minimum_slice(g); nodes = L.slice_node_set(g, ms)
    nb = int(len(nodes))
    blocks = L.blocks_of(g, "shared", "mm")
    row = {"published": pub, "variants": {}}
    for tag, kw in (("default_ridge_auto", {}),
                    ("ridge_off", {"ridge_auto": False, "ridge": 0.0})):
        vals_full, vals_held, ridges = [], [], []
        for seed in range(20):
            pick = np.sort(np.random.default_rng(seed).choice(usable, size=nb, replace=False))
            r = L.joint_fit(g, pick, "shared", **kw)
            vals_full.append(L.score_on(g, r.parameter_sets, blocks, base))
            vals_held.append(L.score_on(g, r.parameter_sets, blocks, L.exclude(base, pick)))
            ridges.append(float(r.ridge_used))
        by_dim = {q: L.points_of(g, L.slice_rows(g, q, ms)) for q in range(g.d)}
        s = L.separate_fit(g, by_dim, "shared", **kw)
        pts = L.scan_points(scans, rule="lowest_e_ref", max_starts=int(scans["n_starts"]))
        s4 = L.separate_fit(g, pts, "shared", **kw)
        row["variants"][tag] = {
            f"joint@{nb}_full_median": float(np.median(vals_full)),
            f"joint@{nb}_held_median": float(np.median(vals_held)),
            "joint_ridge_median": float(np.median(ridges)),
            "fixed_slice_full": L.score_on(g, s["parameter_sets"], blocks, base),
            "fixed_slice_held": L.score_on(g, s["parameter_sets"], blocks,
                                           L.exclude(base, nodes)),
            "multistart4_full": L.score_on(g, s4["parameter_sets"], blocks, base),
            "sep_ridges": [d["ridge_used"] for d in s["per_scan"]],
            "sep4_ridges": [d["ridge_used"] for d in s4["per_scan"]],
        }
    res[mol] = row
    print(f"=== {mol} (shared)  published joint@{nb} full {pub[f'j{nb}_full']}, "
          f"fixed slice full {pub['fs_full']}, ms4 {pub['ms4_full']}")
    for tag, v in row["variants"].items():
        print(f"  {tag:20s} joint {v[f'joint@{nb}_full_median']:.4f}/"
              f"{v[f'joint@{nb}_held_median']:.4f} (ridge {v['joint_ridge_median']:g})  "
              f"fixed_slice {v['fixed_slice_full']:.4f}/{v['fixed_slice_held']:.4f} "
              f"(ridge {v['sep_ridges']})  ms4 {v['multistart4_full']:.4f} "
              f"(ridge {v['sep4_ridges']})")
json.dump(res, open(os.path.join(REPO, "audit/data/E_ridge_probe.json"), "w"), indent=2)
