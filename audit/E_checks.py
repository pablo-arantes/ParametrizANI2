"""E: small structural checks.

(1) Is the published "separate 1-D scan" really a fixed slice?  Measured as
    the peak-to-peak range of every UNSCANNED target column along each scan,
    straight out of the grid NPZ.
(2) The grid's own node-selection rule picks the start with the lowest E_ref.
    When two starts are tied in E_ref their E_MM can differ a lot, and the
    fit target is Delta = E_ref - E_MM.  Quantified on the seeded node samples
    recomputed in E_scans.py --mode check.
(3) How much of the evaluation surface each method trains on, and the
    train/held-out flattery on each side.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import E_lib as L

REPO = L.REPO
out = {}

# ---- (1) the fixed slice really is a fixed slice -------------------------
out["fixed_slice_pinning"] = {}
for mol in ("butanol", "ccssco"):
    for variant in ("singlestart", "default"):
        g = L.load_grid(mol, variant=variant)
        ms = L.minimum_slice(g)
        t = np.asarray(g.arrays["target"], dtype=float)
        rows = {}
        for q in range(g.d):
            idx = L.slice_rows(g, q, ms)
            ptp_target = [float(np.ptp(t[idx, k])) for k in range(g.d)]
            am = np.asarray(g.arrays["angles_mm"], dtype=float)
            ptp_achieved = [float(np.ptp(am[idx, k])) for k in range(g.d)]
            rows[str(q)] = {"n_nodes": int(len(idx)),
                            "ptp_requested_per_dim": ptp_target,
                            "ptp_achieved_mm_per_dim": ptp_achieved}
        nodes = L.slice_node_set(g, ms)
        base = g.mask()
        out["fixed_slice_pinning"][f"{mol}/{variant}"] = {
            "minimum_slice": ms, "per_scan": rows,
            "n_distinct_training_nodes": int(len(nodes)),
            "n_usable": int(np.sum(base)),
            "training_fraction": float(len(nodes) / np.sum(base)),
        }
        print(f"{mol}/{variant}: slice {ms}; unscanned requested ptp per scan = "
              + str([[round(x, 6) for i, x in
                      enumerate(rows[str(q)]['ptp_requested_per_dim']) if i != q]
                     for q in range(g.d)])
              + f"; achieved(mm) ptp = "
              + str([[round(x, 3) for i, x in
                      enumerate(rows[str(q)]['ptp_achieved_mm_per_dim']) if i != q]
                     for q in range(g.d)])
              + f"; trains on {len(nodes)}/{int(np.sum(base))} = "
                f"{len(nodes)/np.sum(base):.1%} of the evaluation surface")

# ---- (2) tie-break instability of the multi-start node selection --------
out["node_selection_instability"] = {}
for mol in ("butanol", "ccssco"):
    p = os.path.join(REPO, "audit/data", f"E_check_{mol}_default.json")
    if not os.path.exists(p):
        continue
    j = json.load(open(p))
    ns = int(j["n_starts"])
    recs = j["records"]
    rows = []
    for k in range(len(j["node_indices"])):
        pool = [r for r in recs[k * ns:(k + 1) * ns] if r["ok"]]
        if len(pool) < 2:
            continue
        lo = min(r["e_ref"] for r in pool)
        near = [r for r in pool if r["e_ref"] - lo <= 0.01]
        rows.append({"node": j["node_indices"][k],
                     "n_starts_ok": len(pool),
                     "n_within_0.01_kcal_of_min_e_ref": len(near),
                     "e_mm_spread_among_those": (
                         float(max(r["e_mm"] for r in near)
                               - min(r["e_mm"] for r in near))
                         if len(near) > 1 else 0.0)})
    spreads = [r["e_mm_spread_among_those"] for r in rows]
    out["node_selection_instability"][mol] = {
        "n_nodes": len(rows), "per_node": rows,
        "max_e_mm_spread": float(np.max(spreads)) if spreads else None,
        "n_nodes_with_spread_gt_1kcal": int(sum(1 for s in spreads if s > 1.0)),
        "note": "among the starts whose constrained ANI energy is within 0.01 "
                "kcal/mol of the lowest, how far apart their E_MM values are; "
                "the grid's selection rule reads only E_ref, so Delta = "
                "E_ref - E_MM at such a node is decided by the tie-break",
    }
    print(f"{mol}: node-selection tie-break -> E_MM spread among ANI-tied "
          f"starts: max {np.max(spreads):.3f} kcal/mol, "
          f"{out['node_selection_instability'][mol]['n_nodes_with_spread_gt_1kcal']}"
          f"/{len(rows)} nodes above 1 kcal/mol")

json.dump(out, open(os.path.join(REPO, "audit/data/E_checks.json"), "w"), indent=2)
print("wrote audit/data/E_checks.json")
