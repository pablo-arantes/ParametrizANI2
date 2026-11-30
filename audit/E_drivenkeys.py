"""E: does the harness handicap the separate side by dropping driven_keys?

``joint_vs_separate._restrict`` rebuilds ``FitData`` WITHOUT ``driven_keys``,
so every separate 1-D fit runs its greedy term search in plain alphabetical
order, while every joint fit (through ``build_fit_data``) visits the driven
parameter sets first.  ``fitting.select_term_sets``' own docstring says the
visit order "is part of the answer" when columns alias.  This measures the
cost of that asymmetry, on both grids and both molecules, in ``shared`` mode
(in ``nominal`` the restricted set is a single key, so the order cannot
matter -- which is itself checked here).
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import E_lib as L

REPO = L.REPO
SCANS = {
    ("butanol", "singlestart"): ("reports/data/relaxed_scans_butanol.json",
                                 "reports/data/relaxed_scans_v1chain_butanol.json"),
    ("ccssco", "singlestart"): ("reports/data/relaxed_scans_ccssco.json",
                                "reports/data/relaxed_scans_v1chain_ccssco.json"),
    ("butanol", "default"): ("audit/data/E_scans_butanol_default_ms4.json",
                             "audit/data/E_scans_butanol_default_v1chain.json"),
    ("ccssco", "default"): ("audit/data/E_scans_ccssco_default_ms4.json",
                            "audit/data/E_scans_ccssco_default_v1chain.json"),
}
out = {}
for (mol, variant), (sp, cp) in SCANS.items():
    if not os.path.exists(os.path.join(REPO, sp)):
        print(f"skip {mol}/{variant}: {sp} missing")
        continue
    g = L.load_grid(mol, variant=variant)
    base = g.mask()
    ms = L.minimum_slice(g)
    nodes = L.slice_node_set(g, ms)
    scans = json.load(open(os.path.join(REPO, sp)))
    chain = json.load(open(os.path.join(REPO, cp)))
    sets = {"fixed_slice": ({q: L.points_of(g, L.slice_rows(g, q, ms))
                             for q in range(g.d)}, [int(i) for i in nodes]),
            "relaxed_multistart": (L.scan_points(scans, "lowest_e_ref",
                                                 int(scans["n_starts"])), []),
            "relaxed_v1_chain": (L.scan_points(chain, "first", 1), [])}
    key = f"{mol}/{variant}"
    out[key] = {}
    for dm in ("nominal", "shared"):
        blocks = L.blocks_of(g, dm, "mm")
        out[key][dm] = {}
        for tag, (by_dim, train) in sets.items():
            row = {}
            for fitter, kw in (("shipped_default", {}),
                               ("ridge_off", {"ridge_auto": False, "ridge": 0.0})):
                for kd in (False, True):
                    s = L.separate_fit(g, by_dim, dm, keep_driven=kd, **kw)
                    row[f"{fitter}/driven_keys={kd}"] = {
                        "full": L.score_on(g, s["parameter_sets"], blocks, base),
                        "heldout_own": L.score_on(g, s["parameter_sets"], blocks,
                                                  L.exclude(base, train)),
                        "keys": sorted(s["parameter_sets"]),
                    }
            out[key][dm][tag] = row
            a = row["shipped_default/driven_keys=False"]["heldout_own"]
            b = row["shipped_default/driven_keys=True"]["heldout_own"]
            c = row["ridge_off/driven_keys=False"]["heldout_own"]
            d = row["ridge_off/driven_keys=True"]["heldout_own"]
            print(f"{key:22s} {dm:8s} {tag:20s} shipped: {a:.4f} -> {b:.4f} "
                  f"(driven-first {b-a:+.4f})   ridge_off: {c:.4f} -> {d:.4f} "
                  f"({d-c:+.4f})")
json.dump(out, open(os.path.join(REPO, "audit/data/E_drivenkeys.json"), "w"), indent=2)
print("wrote audit/data/E_drivenkeys.json")
