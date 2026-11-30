"""Pull the tables I need out of my own D2/D3/D4 JSON."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = lambda n: json.load(open(os.path.join(HERE, "data", n)))  # noqa: E731

d2 = D("D2_crossing.json")
d3 = D("D3_determinacy.json")
sm = D("D_smoke.json")

print("=" * 78)
print("D2  crossing distributions, REBUILT grids, 24 seeds, N from 4 step 1")
print("=" * 78)
hdr = (f"{'mol':8s} {'cell':26s} {'bar':>6s} {'floor':>6s} | "
       f"{'first_full':>22s} | {'sust':>5s} | {'heldout':>7s} | {'train':>5s}")
print(hdr)
for mol, rec in d2["molecules"].items():
    for cell, v in rec["cells"].items():
        ff = v["first_full"]
        print(f"{mol:8s} {cell:26s} {v['bar']:6.4f} {v['floor']:6.4f} | "
              f"med {ff['median']:5.1f} IQR {ff['p25']:.1f}-{ff['p75']:.1f} "
              f"[{ff['min']},{ff['max']}] | "
              f"{v['sustained_full']['median']:5.1f} | "
              f"{v['first_heldout']['median']:7.1f} | "
              f"{v['first_train']['median']:5.1f}")

print()
print("=" * 78)
print("D2  determinacy at / near the crossing (gaff/sobol cells)")
print("=" * 78)
for mol, rec in d2["molecules"].items():
    for cell, v in rec["cells"].items():
        if not cell.endswith("/sobol") or not cell.startswith("gaff"):
            continue
        print(f"{mol} {cell}  floor cols="
              f"{rec['floors'][cell.split('/')[1]]['columns']} of full basis "
              f"{rec['floors'][cell.split('/')[1]]['full_basis_columns']}")
        for n, dd in v["determinacy_near_crossing"].items():
            print(f"   N={n:>3s} cap={dd['cv_column_cap']:3d} "
                  f"n_params med={dd['n_params_median']:.0f} "
                  f"max={dd['n_params_max']:2d} rank med={dd['rank_median']:.0f} "
                  f"cond med={dd['cond_median']:8.3g} max={dd['cond_max']:9.3g} "
                  f"rank-def={dd['frac_rank_deficient']:.0%} "
                  f"N<=n_params={dd['frac_N_le_n_params']:.0%}")

print()
print("=" * 78)
print("D2  max selected columns anywhere in the sweep vs the full basis")
print("=" * 78)
for mol, rec in d2["molecules"].items():
    for cell, v in rec["cells"].items():
        if v["per_seed"] is None:
            continue
        dm = cell.split("/")[1]
        mx = max(max(p["columns"]) for p in v["per_seed"])
        print(f"{mol:8s} {cell:26s} sweep max {mx:3d} | full-grid fit "
              f"{rec['floors'][dm]['columns']:3d} | full basis "
              f"{rec['floors'][dm]['full_basis_columns']:3d} | "
              f"selectable-N claim "
              f"{d3['molecules'][mol]['modes'][dm]['selectable_N']['k5']}")

print()
print("=" * 78)
print("D4  match-the-floor, re-measured (12 seeds, sobol, gaff)")
print("=" * 78)
try:
    d4 = D("D4_cost.json")
    for mol, rec in d4["partB_match_remeasured"]["molecules"].items():
        for dm, v in rec["modes"].items():
            print(f"{mol:8s} {dm:8s} floor={v['floor']:.4f} "
                  f"best reached={v['best_rmse_reached_median']:.4f}")
            for tol in ("project_abs", "mine_rel", "d3_noise_floor_abs"):
                f = v["first"][tol]
                s = v["sustained"][tol]
                print(f"    {tol:20s} thr={v['thresholds'][tol]:.4f} "
                      f"first med={f['median']} never={f['frac_never']:.0%} "
                      f"[{f.get('min')},{f.get('max')}] | sustained med="
                      f"{s['median']} never={s['frac_never']:.0%}")
    print()
    print("saving range over all published cells:",
          d4["partA_arithmetic"]["saving_range_over_all_cells"],
          "claim:", d4["partA_arithmetic"]["saving_claim_in_item3"])
    for k, v in d4["partA_arithmetic"]["ratios"].items():
        print(f"  {k:52s} computed={v['computed']} stated={v['stated']} "
              f"agrees={v['agrees']}")
    print(" saving per cell:")
    for k, v in d4["partA_arithmetic"]["saving_vs_full_grid_all_cells"].items():
        print(f"   {k:28s} match={v['match_median_points']} "
              f"failed={v['n_within_failed']}/20 grid={v['grid_nodes']} "
              f"saving={v['saving']}")
except FileNotFoundError:
    print("D4 not finished yet")
