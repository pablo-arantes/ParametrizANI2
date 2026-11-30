"""E: print the full per-protocol paired tables from an E_fair JSON."""
import json, sys, os
import numpy as np

def show(path):
    j = json.load(open(path))
    print("=" * 110)
    print(f"{j['molecule']}  variant={j['variant']}  grid={j['grid_path']}")
    print(f"  d={j['d']} step={j['step_deg']}  usable={j['n_usable']}  "
          f"grid_n_starts={j['grid_n_starts']}  GAFF2={j['gaff2_full']:.4f}  "
          f"min slice={j['minimum_slice']} (scan origin matches: "
          f"{j['slice_origin_matches']})  draws={j['draws']}")
    print("  cost table (protocol -> points / reference calls / joint points at equal calls):")
    for k, v in j["cost_table"].items():
        print(f"    {k:32s} pts {v['n_points']:4d}  calls {v['n_calls']:5d}  "
              f"joint@equal_calls {v['joint_pts_at_equal_calls']:4d}  "
              f"(if grid were 1-start: calls {v['n_calls_if_gns1']:5d} -> "
              f"joint@{v['joint_pts_at_equal_calls_gns1']:4d})")
    for dm, mv in j["modes"].items():
        for rv, r in mv.items():
            print(f"\n  --- {dm} / {rv}  (floor {r['floor_full']:.4f}, "
                  f"ridge {r['floor_ridge']:g}, cancel {r['floor_cancellation']:.3g}) ---")
            print(f"  {'separate protocol':32s} {'full':>8s} {'held_own':>9s} "
                  f"{'train':>8s} {'contested':>10s}")
            for tag, s in r["separate"].items():
                tr = "n/a" if s["train_only"] is None else f"{s['train_only']:.4f}"
                print(f"  {tag:32s} {s['full']:8.4f} {s['heldout_own']:9.4f} "
                      f"{tr:>8s} {len(s['contested_keys']):10d}")
            print(f"  {'joint budget':>14s} {'calls':>7s} {'full_med':>9s} "
                  f"{'held_med':>9s} {'sd':>7s} {'rankdef':>8s} {'cond':>9s} {'ridge':>8s}")
            for nb, v in sorted(r["joint"].items(), key=lambda kv: int(kv[0])):
                print(f"  {nb:>14s} {v['n_calls']:7d} "
                      f"{v['stats']['full']['median']:9.4f} "
                      f"{v['stats']['heldout_own']['median']:9.4f} "
                      f"{v['stats']['heldout_own']['sd']:7.4f} "
                      f"{v['rank_deficient_draws']:8d} {v['cond_median']:9.3g} "
                      f"{v['ridge_median']:8.3g}")
            print("  PAIRED head-to-head (both sides scored on usable \\ (joint draw u separate training)):")
            print(f"  {'protocol':32s} {'axis':18s} {'J@':>5s} {'sep':>8s} "
                  f"{'joint':>8s} {'gap':>8s} {'gapSD':>7s} {'Jwin':>5s} "
                  f"{'J>GAFF2':>8s} {'S>GAFF2':>8s}")
            for tag, h in r["paired"].items():
                for axis in ("equal_points", "equal_calls", "equal_calls_gns1"):
                    a = h[axis]
                    print(f"  {tag:32s} {axis:18s} {a['joint_budget']:5d} "
                          f"{a['separate_rmse_mean']:8.4f} {a['joint_median']:8.4f} "
                          f"{a['gap_median']:+8.4f} {a['gap_sd']:7.4f} "
                          f"{a['joint_win_rate']:5.0%} "
                          f"{a['joint_frac_beating_gaff2']:8.0%} "
                          f"{a['separate_frac_beating_gaff2']:8.0%}")
            print("  VERDICT (separate at its lowest RMSE on each axis):")
            for axis, v in r["verdict"].items():
                print(f"    {axis:18s} sep={v['separate_best_method']:32s} "
                      f"{v['separate_rmse']:.4f}  joint@{v['joint_budget']:<4d} "
                      f"{v['joint_median']:.4f}  gap {v['gap_median']:+.4f} "
                      f"+-{v['gap_sd']:.4f}  Jwin {v['joint_win_rate']:.0%}")
            # the protocol that is HARDEST to beat at equal cost
            worst = min(r["paired"],
                        key=lambda k: r["paired"][k]["equal_calls"]["gap_median"])
            a = r["paired"][worst]["equal_calls"]
            print(f"    hardest-to-beat at equal CALLS: {worst} "
                  f"(sep {a['separate_rmse_mean']:.4f} vs joint@{a['joint_budget']} "
                  f"{a['joint_median']:.4f}, gap {a['gap_median']:+.4f}, "
                  f"Jwin {a['joint_win_rate']:.0%})")

for p in sys.argv[1:]:
    show(p)
