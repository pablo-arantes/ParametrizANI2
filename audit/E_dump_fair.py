"""E: dump the published fair-comparison numbers from the stored JSON."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = {}
for mol in ("butanol", "ccssco"):
    p = os.path.join(ROOT, "reports/data", f"joint_vs_separate_fair_{mol}.json")
    with open(p) as fh:
        j = json.load(fh)
    rec = {"gaff2": j["rmse_gaff2_baseline"], "grid_sha": j["grid"]["sha256"][:16],
           "grid_strategy": j["grid"]["geometry_strategy"],
           "grid_n_starts": j["grid_n_starts"], "modes": {}}
    for dm, r in j["design_modes"].items():
        m = {"floor": r["rmse_full_grid_joint_fit"], "budget": r["budget_nodes"],
             "fixed_slice": {k: r["separate_fixed_slice"][k] for k in
                             ("rmse_full","rmse_heldout","n_training_nodes",
                              "n_reference_calls","gaff2_on_heldout","contested_keys")},
             "relaxed": {t: {k: v[k] for k in ("rmse_full","rmse_heldout",
                                               "n_training_points","n_reference_calls")}
                         for t, v in r["separate_relaxed"].items()},
             "separate_best": r["separate_best"],
             "verdict": r["verdict"],
             "coupling_vs_coverage": {k: v for k, v in r["coupling_vs_coverage"].items()
                                      if k != "note"},
             "joint_by_budget": {nb: {"n_points": v["n_points"],
                                      "n_reference_calls": v["n_reference_calls"],
                                      "full_median": v["full"]["median"],
                                      "full_sd": v["full"]["sd"],
                                      "full_frac_gaff2": v["full"]["frac_beating_gaff2"],
                                      "held_median": v["heldout"]["median"],
                                      "held_sd": v["heldout"]["sd"],
                                      "held_frac_gaff2": v["heldout"]["frac_beating_gaff2"]}
                                 for nb, v in r["joint_by_budget"].items()},
             "head_to_head": {t: {ax: v[ax] for ax in ("equal_reference_calls","equal_points")
                                  if ax in v} | {"sep_pts": v["separate_n_points"],
                                                 "sep_calls": v["separate_n_reference_calls"]}
                              for t, v in r["head_to_head"].items()},
             }
        if "separate_fixed_slice_over_all_slices" in r:
            m["all_slices"] = r["separate_fixed_slice_over_all_slices"]
        rec["modes"][dm] = m
    out[mol] = rec
with open(os.path.join(ROOT, "audit/data/E_published_fair.json"), "w") as fh:
    json.dump(out, fh, indent=2)
# compact print
for mol, rec in out.items():
    print(f"=== {mol}  GAFF2={rec['gaff2']:.4f}  grid={rec['grid_sha']} "
          f"({rec['grid_strategy']}) grid_n_starts={rec['grid_n_starts']}")
    for dm, m in rec["modes"].items():
        print(f"  -- {dm}: floor {m['floor']:.4f}, budget {m['budget']}")
        fs = m["fixed_slice"]
        print(f"     fixed_slice      full {fs['rmse_full']:.4f} held {fs['rmse_heldout']:.4f} "
              f"pts {fs['n_training_nodes']} calls {fs['n_reference_calls']} "
              f"gaff2_held {fs['gaff2_on_heldout']:.4f} contested {fs['contested_keys']}")
        for t, v in m["relaxed"].items():
            print(f"     relaxed {t:18s} full {v['rmse_full']:.4f} held {v['rmse_heldout']:.4f} "
                  f"pts {v['n_training_points']} calls {v['n_reference_calls']}")
        for nb, v in sorted(m["joint_by_budget"].items(), key=lambda kv: int(kv[0])):
            print(f"     joint@{nb:>4s}  calls {v['n_reference_calls']:>4d} "
                  f"full {v['full_median']:.4f}+-{v['full_sd']:.4f} (gaff2 {v['full_frac_gaff2']:.0%}) "
                  f"held {v['held_median']:.4f}+-{v['held_sd']:.4f} (gaff2 {v['held_frac_gaff2']:.0%})")
        for k, v in m["verdict"].items():
            print(f"     VERDICT {k:34s} sep_best={v['separate_best_method']:22s} "
                  f"{v['separate_best_rmse']:.4f} joint@{v['joint_budget']} {v['joint_median']:.4f} "
                  f"gap {v['gap']:+.4f} win {v['joint_win_rate']:.0%}")
        cvc = m["coupling_vs_coverage"]
        for k, v in cvc.items():
            print(f"     CVC {k:32s} n={v['n_training_points']:>3d} "
                  f"joint_full {v['joint_rmse_full']:.4f} joint_held {v['joint_rmse_heldout']:.4f} "
                  f"rank {v['rank']}/{v['n_columns']} cond {v['condition_number']:.3g}")
        if "all_slices" in m:
            a = m["all_slices"]
            print(f"     ALLSLICES n={a['n_slices']} held median {a['heldout']['median']:.4f} "
                  f"best {a['heldout']['best']:.4f} worst {a['heldout']['worst']:.4f} "
                  f"beats_gaff2 {a['heldout']['frac_beating_gaff2']:.0%}")
