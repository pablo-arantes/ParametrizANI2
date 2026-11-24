#!/usr/bin/env python
"""Markdown tables for the two pre-audit change fragments.

Reads only the JSON under ``reports/data/`` and prints the tables that go
into ``reports/changes/item3_linearity.md`` and
``reports/changes/item4_joint_vs_separate.md``, so after a grid rebuild the
fragments are re-derived rather than re-typed.

    python benchmarks/validation/preaudit_tables.py            # both items
    python benchmarks/validation/preaudit_tables.py --item 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "reports", "data")
MOLECULES = [("butane", 1), ("butanol", 2), ("ccssco", 3)]
TERMS = ["gaff", "n123", "n3fixed"]


def _load(name: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(DATA, name)
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def _f(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


# --------------------------------------------------------------------------
# item 3
# --------------------------------------------------------------------------


def item3() -> None:
    print("### Grid identity\n")
    print("| molecule | d | nodes | usable | sha256 (first 16) |")
    print("|---|---|---|---|---|")
    for name, d in MOLECULES:
        res = _load(f"linearity_{name}.json")
        if not res:
            print(f"| {name} | {d} | (not measured) | | |")
            continue
        g = res["grid"]
        print(f"| `{name}` | {d} | {g['n_nodes']} | {g['n_usable']} | "
              f"`{g['sha256'][:16]}` |")

    print("\n### What the fit at `N = 2*d*nmax` is doing\n")
    print("| molecule | d | N = 2·d·nmax | CV column cap | mode | "
          "parameter sets | full basis cols | selected cols (median, range) | "
          "cond (median) | full basis rank-deficient |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for name, d in MOLECULES:
        res = _load(f"linearity_{name}.json")
        if not res:
            continue
        n = res["published_n_min_2_d_nmax"]
        cap = res["cv_column_cap_at_published_n_min"]["cap"]
        for dm in ("nominal", "shared"):
            dd = res["determinacy"][dm]["sobol"]
            print(
                f"| `{name}` | {d} | {n} | {cap} | `{dm}` | "
                f"{dd['n_parameter_sets']} | {dd['full_basis_columns']} | "
                f"{dd['selected_columns_median']:.0f} "
                f"({dd['selected_columns_min']}-{dd['selected_columns_max']}) | "
                f"{dd['selected_cond_median']:.3g} | "
                f"{dd['full_basis_rank_deficient_frac']:.0%} |"
            )

    print("\n### Crossing point, uncensored (`n_min = 4`, batch 1, 20 runs)\n")
    print("| molecule | d | term set | 2·d·nmax | mode | sampling | "
          "median | IQR | min | max | never cross | runs below 2·d·nmax |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, d in MOLECULES:
        res = _load(f"linearity_{name}.json")
        if not res:
            continue
        cr = res["crossing"]["by_term_config"]
        for tc in TERMS:
            if tc not in cr:
                continue
            for dm in ("nominal", "shared"):
                for sm in ("grid-random", "sobol"):
                    r = cr[tc][dm].get(sm)
                    if r is None:
                        continue
                    b = r["n_beats_gaff2"]
                    iqr = ("-" if b["p25"] is None
                           else f"{b['p25']:.0f}-{b['p75']:.0f}")
                    print(
                        f"| `{name}` | {d} | `{tc}` | "
                        f"{r['published_n_min_2_d_nmax']} | `{dm}` | `{sm}` | "
                        f"{_f(b['median'], 1)} | {iqr} | {b['min']} | "
                        f"{b['max']} | {b['frac_never_crossed']:.0%} | "
                        f"{r['n_crossed_below_published_n_min']}/{b['n_runs']} |"
                    )

    print("\n### The bar at each d, and the zero-correction control\n")
    print("| molecule | d | default GAFF2 RMSE (the bar) | "
          "zero-correction RMSE (E_MM alone) | zeroing alone beats GAFF2? | "
          "full-grid floor nominal | shared |")
    print("|---|---|---|---|---|---|---|")
    for name, d in MOLECULES:
        res = _load(f"linearity_{name}.json")
        if not res:
            continue
        c = res["control_zero_correction"]
        fl = res["crossing"]["rmse_full_grid_fit"]
        print(
            f"| `{name}` | {d} | {res['rmse_gaff2_baseline']:.4f} | "
            f"{c['rmse']:.4f} | {'yes' if c['beats_gaff2'] else '**no**'} | "
            f"{_f(fl.get('nominal'))} | {_f(fl.get('shared'))} |"
        )


# --------------------------------------------------------------------------
# item 4
# --------------------------------------------------------------------------


def item4() -> None:
    files = {n: _load(f"joint_vs_separate_fair_{n}.json")
             for n in ("butanol", "ccssco")}
    files = {k: v for k, v in files.items() if v}
    if not files:
        print("(no joint_vs_separate_fair_*.json)")
        return

    print("### Grid identity and budgets\n")
    print("| molecule | d | usable nodes | equal-point budget | "
          "relaxed scan points | reference calls (multi-start) | "
          "fixed-slice training nodes (% of evaluation set) | sha256 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, res in files.items():
        ov = res["training_overlap"]
        b = res["design_modes"]["nominal"]["budget_nodes"]
        print(
            f"| `{name}` | {res['d']} | {res['n_usable_nodes']} | {b} | "
            f"{res['relaxed_scan_points']} | "
            f"{res['relaxed_scan_reference_calls']} | "
            f"{ov['fixed_slice_training_nodes']} "
            f"({ov['fixed_slice_training_fraction']:.1%}) | "
            f"`{res['grid']['sha256'][:16]}` |"
        )

    print("\n### Every method, both scorings (kcal/mol RMSE vs ANI-2x)\n")
    print("| molecule | mode | method | points | reference calls | "
          "rmse (full surface, as published) | rmse (own training nodes "
          "excluded) |")
    print("|---|---|---|---|---|---|---|")
    for name, res in files.items():
        for dm, r in res["design_modes"].items():
            s = r["separate_fixed_slice"]
            print(
                f"| `{name}` | `{dm}` | separate, **fixed slice** (published) "
                f"| {s['n_training_nodes']} | {s['n_reference_calls']} | "
                f"{s['rmse_full']:.4f} | {s['rmse_heldout']:.4f} |"
            )
            for tag, v in r["separate_relaxed"].items():
                print(
                    f"| `{name}` | `{dm}` | separate, relaxed `{tag}` | "
                    f"{v['n_training_points']} | {v['n_reference_calls']} | "
                    f"{v['rmse_full']:.4f} | {v['rmse_heldout']:.4f} |"
                )
            for tag, j in r["joint"].items():
                print(
                    f"| `{name}` | `{dm}` | joint, `{tag}` (median of 20) | "
                    f"{j['n_points']} | {j['n_reference_calls']} | "
                    f"{j['full']['median']:.4f} | {j['heldout']['median']:.4f} |"
                )
            print(
                f"| `{name}` | `{dm}` | full-grid joint fit (floor) | all | "
                f"all | {r['rmse_full_grid_joint_fit']:.4f} | - |"
            )
            print(
                f"| `{name}` | `{dm}` | default GAFF2 | 0 | 0 | "
                f"{res['rmse_gaff2_baseline']:.4f} | - |"
            )

    print("\n### The verdict against the separate approach at its best\n")
    print("| molecule | mode | separate at its best (held out) | which | "
          "joint median (held out, equal points) | gap | joint win rate | "
          "published win rate |")
    print("|---|---|---|---|---|---|---|---|")
    for name, res in files.items():
        for dm, r in res["design_modes"].items():
            best = r["separate_best"]["rmse_heldout"]
            j = r["joint"]["equal_points"]["heldout"]
            print(
                f"| `{name}` | `{dm}` | {best['rmse']:.4f} | "
                f"`{best['method']}` | {j['median']:.4f} | "
                f"{best['rmse'] - j['median']:+.4f} | "
                f"{j['frac_beating_separate_best']:.0%} | 95-100% |"
            )

    print("\n### Slice-position distribution (fixed slice only)\n")
    print("| molecule | mode | slices | median (full) | median (held out) | "
          "best | worst | fraction beating default GAFF2 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, res in files.items():
        for dm, r in res["design_modes"].items():
            a = r.get("separate_fixed_slice_over_all_slices")
            if not a:
                continue
            print(
                f"| `{name}` | `{dm}` | {a['n_slices']} | "
                f"{a['full']['median']:.4f} | {a['heldout']['median']:.4f} | "
                f"{a['heldout']['best']:.4f} | {a['heldout']['worst']:.4f} | "
                f"{a['heldout']['frac_beating_gaff2']:.0%} |"
            )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--item", default="both", choices=["3", "4", "both"])
    args = ap.parse_args(argv)
    if args.item in ("3", "both"):
        print("=" * 70)
        print("ITEM 3 -- linearity of the crossing point")
        print("=" * 70)
        item3()
    if args.item in ("4", "both"):
        print("\n" + "=" * 70)
        print("ITEM 4 -- joint vs separate")
        print("=" * 70)
        item4()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
