#!/usr/bin/env python
"""
Figures for pre-audit items 7 and 8, from the committed JSON only.

    python benchmarks/validation/figures_item8.py

Reads ``reports/data/item8_defaults.json``,
``reports/data/item8_defaults_row_order.json`` and
``reports/data/unseen_grid_checks.json``; writes into ``reports/figures/``.
No chemistry, no refitting: every number on these axes is already on disk.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "reports", "data")
FIGS = os.path.join(REPO, "reports", "figures")


def _load(path: str) -> Dict[str, Any]:
    with open(path) as fh:
        return json.load(fh)


def convergence_figure(studies: Dict[str, Any], out_dir: str,
                       design_mode: str = "shared") -> Optional[str]:
    """RMSE vs N, ``sobol`` against ``grid-random``, one panel per molecule."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [k for k in studies if "|" not in k] or list(studies)
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.6), squeeze=False)
    colours = {"grid-random": "#1f77b4", "sobol": "#d62728"}
    for ax, name in zip(axes[0], names):
        res = studies[name]
        floor = res["floors"].get(design_mode, {}).get("rmse")
        for mode in ("grid-random", "sobol"):
            key = f"{design_mode}|{mode}|0.0001"
            cur = res["curves"].get(key)
            if not cur:
                continue
            ns = [r["n"] for r in cur["rows"]]
            mean = np.array([r["rmse_mean"] for r in cur["rows"]])
            sd = np.array([r["rmse_sd"] for r in cur["rows"]])
            ax.plot(ns, mean, "-o", ms=3, color=colours[mode], label=mode)
            ax.fill_between(ns, mean - sd, mean + sd, color=colours[mode],
                            alpha=0.18, linewidth=0)
        if floor:
            ax.axhline(floor, color="k", ls="--", lw=1, label="full-grid fit")
        gaff = res.get("gaff2_baseline_rmse")
        if gaff:
            ax.axhline(gaff, color="0.5", ls=":", lw=1, label="default GAFF2")
        ax.set_title(
            f"{name}  (d={res['d']})\nfloor {floor:.3f}   GAFF2 {gaff:.3f}",
            fontsize=9,
        )
        ax.set_xlabel("N training points")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ticks = [n for i, n in enumerate(ns) if i % 2 == 0] or ns
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=7, rotation=45)
    axes[0][0].set_ylabel(
        f"RMSE vs ANI-2x on the full grid ({design_mode})\nkcal/mol"
    )
    axes[0][-1].legend(fontsize=7, loc="upper right")
    fig.suptitle(
        "Item 8: sampling mode at cv_tol = 1e-4, mean +- SD over seeds",
        fontsize=11,
    )
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"item8_convergence_{design_mode}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def cv_tol_figure(studies: Dict[str, Any], out_dir: str) -> Optional[str]:
    """Cost of each ``cv_tol``, in both design modes, as a gap to the floor."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [k for k in studies if "|" not in k] or list(studies)
    tols = sorted({c["cv_tol"] for r in studies.values()
                   for c in r["curves"].values()})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), squeeze=False)
    width = 0.8 / max(len(tols), 1)
    cmap = {1e-4: "#1f77b4", 0.01: "#2ca02c", 0.05: "#d62728"}
    for ax, dm in zip(axes[0], ("nominal", "shared")):
        for t, tol in enumerate(tols):
            xs, ys = [], []
            for i, name in enumerate(names):
                res = studies[name]
                cur = res["curves"].get(f"{dm}|grid-random|{tol:g}")
                floor = res["floors"].get(dm, {}).get("rmse")
                if not cur or floor is None:
                    continue
                # the gap at the largest N both tolerances reached
                last = cur["rows"][-1]
                xs.append(i + (t - (len(tols) - 1) / 2) * width)
                ys.append(last["rmse_mean"] - floor)
            ax.bar(xs, ys, width=width, label=f"cv_tol={tol:g}",
                   color=cmap.get(tol, "0.5"))
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
        ax.set_title(f"design_mode = {dm}", fontsize=10)
        ax.axhline(0, color="k", lw=0.8)
        ax.grid(alpha=0.3, axis="y")
    axes[0][0].set_ylabel("RMSE above the full-grid floor at the largest N\nkcal/mol")
    axes[0][1].legend(fontsize=8)
    fig.suptitle("Item 8: what each model-selection tolerance costs", fontsize=11)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "item8_cv_tol.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def row_order_figure(data: Dict[str, Any], out_dir: str) -> Optional[str]:
    """The full-grid floor under row permutations, by ``cv_tol``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mols = list(data.get("molecules", {}))
    if not mols:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    cmap = {"0.0001": "#1f77b4", "0.01": "#2ca02c", "0.05": "#d62728"}
    tols = sorted({t for m in mols for t in data["molecules"][m]["by_cv_tol"]})
    width = 0.8 / max(len(tols), 1)
    for t, tol in enumerate(tols):
        xs, ys = [], []
        for i, m in enumerate(mols):
            v = data["molecules"][m]["by_cv_tol"].get(tol)
            if not v:
                continue
            xs.append(i + (t - (len(tols) - 1) / 2) * width)
            ys.append(v["rmse_spread"])
        ax.bar(xs, ys, width=width, color=cmap.get(tol, "0.5"),
               label=f"cv_tol={tol}")
    ax.set_xticks(range(len(mols)))
    ax.set_xticklabels(mols, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("spread of the full-grid floor over row permutations\nkcal/mol")
    ax.set_title(
        "The same points, reordered: positional CV folds move the selected model",
        fontsize=10,
    )
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "item8_row_order.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=FIGS)
    args = ap.parse_args(argv)
    made: List[str] = []
    main_json = os.path.join(DATA, "item8_defaults.json")
    if os.path.isfile(main_json):
        studies = _load(main_json)["studies"]
        for dm in ("shared", "nominal"):
            p = convergence_figure(studies, args.out_dir, dm)
            if p:
                made.append(p)
        p = cv_tol_figure(studies, args.out_dir)
        if p:
            made.append(p)
    ro = os.path.join(DATA, "item8_defaults_row_order.json")
    if os.path.isfile(ro):
        p = row_order_figure(_load(ro), args.out_dir)
        if p:
            made.append(p)
    for p in made:
        print(os.path.relpath(p, REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
