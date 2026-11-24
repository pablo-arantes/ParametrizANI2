#!/usr/bin/env python
"""Figures for the two pre-audit items.

``crossing_distribution.png`` (item 3)
    The crossing point as a **distribution** over runs, at ``d = 1, 2, 3``,
    under three term-set configurations, with each configuration's own
    ``2*d*nmax`` marked.  The published study could only ever report a value
    at or above that mark; the measured distributions straddle it.

``joint_vs_separate_fair.png`` (item 4)
    Every separate-fit variant and the joint fit's draw distribution, on one
    axis per molecule and design mode, scored with each method's own training
    nodes excluded.  The published fixed-slice value is marked separately
    from the honest best-of-the-separate-variants bar.

Reads only ``reports/data/linearity_*.json`` and
``reports/data/joint_vs_separate_fair_*.json``, so it reruns in a second
after the grids are rebuilt.

    python benchmarks/validation/figures_preaudit.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "reports", "data")
FIGS = os.path.join(REPO, "reports", "figures")

MOLECULES = [("butane", 1), ("butanol", 2), ("ccssco", 3)]
TERM_ORDER = ["gaff", "n123", "n3fixed"]
TERM_LABEL = {
    "gaff": "gaff {1,2,3,4,6}\n(shipped)",
    "n123": "{1,2,3}",
    "n3fixed": "{3} fixed",
}


def _load(name: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(DATA, name)
    if not os.path.isfile(path):
        print(f"  (missing {name}, skipping)")
        return None
    with open(path) as fh:
        return json.load(fh)


def _figure(nrows: int, ncols: int, size):
    from matplotlib.figure import Figure

    fig = Figure(figsize=size, dpi=150)
    axes = fig.subplots(nrows, ncols, squeeze=False)
    return fig, axes


# --------------------------------------------------------------------------
# item 3
# --------------------------------------------------------------------------


def crossing_distribution(out: str = "crossing_distribution.png") -> Optional[str]:
    data = {name: _load(f"linearity_{name}.json") for name, _ in MOLECULES}
    data = {k: v for k, v in data.items() if v}
    if not data:
        return None
    sampling = "sobol"
    names = [n for n, _ in MOLECULES if n in data]
    fig, axes = _figure(2, len(names), (4.4 * len(names), 7.2))

    for col, name in enumerate(names):
        res = data[name]
        d = res["grid"]["d"]
        cr = res["crossing"]["by_term_config"]
        for row, dm in enumerate(("nominal", "shared")):
            ax = axes[row][col]
            xs, labels = [], []
            for i, tc in enumerate(TERM_ORDER):
                if tc not in cr or dm not in cr[tc] or sampling not in cr[tc][dm]:
                    continue
                r = cr[tc][dm][sampling]
                vals = [v for v in r["n_beats_gaff2"]["values"] if v is not None]
                never = r["n_beats_gaff2"]["frac_never_crossed"]
                mark = r["published_n_min_2_d_nmax"]
                x = len(xs)
                xs.append(x)
                labels.append(
                    TERM_LABEL.get(tc, tc)
                    + (f"\n{never:.0%} never" if never else "")
                )
                if vals:
                    jitter = np.random.default_rng(7).normal(0, 0.06, len(vals))
                    ax.scatter(
                        x + jitter, vals, s=16, alpha=0.65, color="#2a6f97",
                        zorder=3, edgecolors="none",
                    )
                    ax.hlines(np.median(vals), x - 0.27, x + 0.27,
                              color="#013a63", lw=2.2, zorder=4)
                ax.hlines(mark, x - 0.36, x + 0.36, color="#c1121f", lw=1.6,
                          ls="--", zorder=2)
                ax.annotate(
                    f"2·d·nmax = {mark}", (x + 0.38, mark), fontsize=6.5,
                    color="#c1121f", va="center",
                )
            ax.set_xticks(xs)
            ax.set_xticklabels(labels, fontsize=7)
            ax.set_ylabel("N to first beat default GAFF2", fontsize=8)
            ax.set_title(
                f"{name}  d={d}  {dm}  ({sampling})\n"
                f"GAFF2 bar = {res['rmse_gaff2_baseline']:.3f} kcal/mol",
                fontsize=8.5,
            )
            ax.tick_params(labelsize=7)
            ax.grid(axis="y", alpha=0.25)
            ax.set_ylim(bottom=0)
    fig.suptitle(
        "Item 3: the crossing point is a distribution, and it straddles "
        "2·d·nmax\n"
        "(dashed red = the value the published study was structurally unable "
        "to go below)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = os.path.join(FIGS, out)
    fig.savefig(path)
    print(f"  wrote {path}")
    return path


# --------------------------------------------------------------------------
# item 4
# --------------------------------------------------------------------------


def joint_vs_separate_fair(
    out: str = "joint_vs_separate_fair.png",
) -> Optional[str]:
    data = {
        name: _load(f"joint_vs_separate_fair_{name}.json")
        for name in ("butanol", "ccssco")
    }
    data = {k: v for k, v in data.items() if v}
    if not data:
        return None
    names = list(data)
    short = {
        "singlestart": "relaxed, 1 start",
        "v1_warm_start_chain": "relaxed, v1 chain",
    }
    fig, axes = _figure(2, len(names), (7.4 * len(names), 8.6))

    for col, name in enumerate(names):
        res = data[name]
        for row, dm in enumerate(("nominal", "shared")):
            ax = axes[row][col]
            r = res["design_modes"][dm]
            rows: List = []
            rows.append(
                ("SEPARATE: fixed slice (published)",
                 r["separate_fixed_slice"]["rmse_heldout"], "#c1121f")
            )
            for tag, v in r["separate_relaxed"].items():
                label = "SEPARATE: " + short.get(
                    tag, "relaxed, " + tag.replace("multistart_", "")
                    .replace("in_basin_", "in-basin ") + (
                        " starts" if tag.startswith("multistart") else ""
                    )
                )
                rows.append((label, v["rmse_heldout"], "#e09f3e"))

            # the coupling-vs-coverage control: joint fitter, separate points
            cvc = r.get("coupling_vs_coverage", {})
            for ckey, clabel in (
                ("fixed_slice_lines", "JOINT on the fixed-slice lines"),
                ("relaxed_multistart", "JOINT on the relaxed scan points"),
            ):
                if ckey not in cvc:
                    continue
                rows.append(
                    (clabel, cvc[ckey]["joint_rmse_heldout"], "#8e7cc3")
                )
            x = np.arange(len(rows))
            ax.bar(x, [v for _l, v, _c in rows],
                   color=[c for _l, _v, c in rows], width=0.62, zorder=3)
            labels = [l for l, _v, _c in rows]

            # joint draw distributions, one per reference-call budget
            for nb in sorted(r.get("joint_by_budget", {}), key=int):
                jr = r["joint_by_budget"][nb]
                vals = jr["heldout"]["values"]
                xi = len(labels)
                labels.append(
                    f"JOINT random sample, {jr['n_points']} pts"
                )
                jitter = np.random.default_rng(11).normal(0, 0.07, len(vals))
                ax.scatter(xi + jitter, vals, s=18, color="#2a6f97", alpha=0.7,
                           zorder=4, edgecolors="none")
                ax.hlines(np.median(vals), xi - 0.3, xi + 0.3,
                          color="#013a63", lw=2.4, zorder=5)

            n = len(labels)
            ax.axhline(res["rmse_gaff2_baseline"], color="#6c757d", lw=1.4,
                       ls="--", zorder=2)
            ax.annotate("default GAFF2", (-0.45, res["rmse_gaff2_baseline"]),
                        fontsize=7, color="#6c757d", va="bottom", ha="left")
            ax.axhline(r["rmse_full_grid_joint_fit"], color="#2d6a4f", lw=1.4,
                       ls=":", zorder=2)
            ax.annotate("full-grid joint fit (floor)",
                        (-0.45, r["rmse_full_grid_joint_fit"]),
                        fontsize=7, color="#2d6a4f", va="bottom", ha="left")
            ax.set_xticks(np.arange(n))
            ax.set_xticklabels(labels, fontsize=7, rotation=32,
                               ha="right", rotation_mode="anchor")
            ax.set_xlim(-0.6, n - 0.4)
            ax.set_ylabel("RMSE vs ANI-2x, kcal/mol\n(own training nodes excluded)",
                          fontsize=8)
            v = r["verdict"]["equal_reference_calls|heldout"]
            ax.set_title(
                f"{name}   d={res['d']}   {dm}\n"
                f"separate at its best {v['separate_best_rmse']:.3f} "
                f"({v['separate_best_method'].replace('relaxed_', '')});  "
                f"joint wins {v['joint_win_rate']:.0%} at equal reference calls",
                fontsize=9,
            )
            ax.tick_params(labelsize=7)
            ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        "Item 4: joint vs separate, with relaxed 1-D scans, held-out scoring "
        "and the coupling-vs-coverage control\n"
        "red = the published fixed-slice strawman   |   orange = v1-style "
        "relaxed scans\n"
        "purple = the JOINT fitter on those same points (coupling alone)   |   "
        "blue = joint draws on a random torus sample (coupling + coverage)",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90), h_pad=4.0, w_pad=2.5)
    path = os.path.join(FIGS, out)
    fig.savefig(path)
    print(f"  wrote {path}")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None, choices=["item3", "item4"])
    args = ap.parse_args(argv)
    os.makedirs(FIGS, exist_ok=True)
    if args.only in (None, "item3"):
        print("item 3: crossing-point distributions")
        crossing_distribution()
    if args.only in (None, "item4"):
        print("item 4: joint vs separate, fair")
        joint_vs_separate_fair()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
