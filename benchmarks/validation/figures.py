#!/usr/bin/env python
"""Figures for the Phase 3 validation report.

Built with ``parametrizani2.plots``, which constructs bare ``Figure``
objects (never imports pyplot) and enforces relative energies.

    python benchmarks/validation/figures.py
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


def _load(name: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(DATA, name)
    if not os.path.isfile(path):
        print(f"  (missing {name}, skipping)")
        return None
    with open(path) as fh:
        return json.load(fh)


def trim(m: Dict[str, Any], min_frac: float = 0.9) -> Dict[str, List[float]]:
    """Keep only the ``N`` values that most of the runs actually reached.

    Independent runs drift onto different ``N`` sequences (a draw that lands
    on a failed or duplicate node does not advance ``N``), so the union of
    all ``N`` contains values only one or two runs visited.  Plotting the
    mean at those points produces spikes that look like real behaviour and
    are not: they are a mean over a different, much smaller sample.
    """
    runs = m.get("n_runs_at_n")
    n = m["n"]
    if not runs:
        return {k: list(v) for k, v in m.items() if isinstance(v, list)}
    need = max(runs) * float(min_frac)
    keep = [i for i, c in enumerate(runs) if c >= need]
    out: Dict[str, List[float]] = {}
    for key in ("n", "rmse_mean", "rmse_sd", "mean_terms_kept",
                "n_runs_at_n", "frac_rank_deficient"):
        if key in m and len(m[key]) == len(n):
            out[key] = [m[key][i] for i in keep]
    return out


# --------------------------------------------------------------------------
# convergence
# --------------------------------------------------------------------------


def convergence_figures() -> List[str]:
    from parametrizani2.plots import convergence_curves, save_figure

    made = []
    for mol in ("butanol", "ccssco"):
        res = _load(f"convergence_{mol}.json")
        if res is None:
            continue
        # one figure per design mode, both sampling modes on it
        for dm, modes in res["design_modes"].items():
            curves = {f"{mode}": trim(m) for mode, m in modes.items()}
            fig = convergence_curves(
                curves,
                rmse_full_grid=res["full_grid_fit"][dm]["rmse_full_grid_fit"],
                rmse_gaff2=res["rmse_gaff2_baseline"],
                guidelines=res["guidelines"],
                d=res["d"],
                n_grid_nodes=res["n_grid_nodes"],
                title=(
                    f"{mol}  d={res['d']}  design_mode={dm}  "
                    f"({res['runs']} runs per mode, mean +- SD)"
                ),
            )
            out = os.path.join(FIGS, f"convergence_{mol}_{dm}.png")
            save_figure(fig, out)
            made.append(out)

        # and one figure comparing the two DESIGN modes directly, which is
        # the DESIGN 5.2 question
        for mode in ("grid-random", "sobol"):
            curves = {}
            for dm, modes in res["design_modes"].items():
                if mode not in modes:
                    continue
                curves[f"{dm}"] = trim(modes[mode])
            if len(curves) < 2:
                continue
            fig = convergence_curves(
                curves,
                rmse_full_grid=res["full_grid_fit"]["shared"][
                    "rmse_full_grid_fit"
                ],
                rmse_gaff2=res["rmse_gaff2_baseline"],
                guidelines=res["guidelines"],
                d=res["d"],
                n_grid_nodes=res["n_grid_nodes"],
                title=(
                    f"{mol}  d={res['d']}  {mode}  nominal vs shared "
                    f"(floor shown is the shared one)"
                ),
            )
            out = os.path.join(FIGS, f"designmode_{mol}_{mode}.png")
            save_figure(fig, out)
            made.append(out)
    return made


# --------------------------------------------------------------------------
# cv_tol
# --------------------------------------------------------------------------


def cvtol_figures() -> List[str]:
    from parametrizani2.plots import convergence_curves, save_figure

    made = []
    res = _load("cv_tol.json")
    if res is None:
        return made
    for mol, rec in res.get("molecules", {}).items():
        curves = {}
        for tol, m in rec.get("curves", {}).items():
            curves[f"cv_tol={tol}"] = {
                "n": m["n"],
                "rmse_mean": m["rmse_mean"],
                "rmse_sd": m["rmse_sd"],
            }
        if not curves:
            continue
        fig = convergence_curves(
            curves,
            rmse_full_grid=rec.get("floor"),
            rmse_gaff2=rec.get("gaff2"),
            d=rec.get("d"),
            n_grid_nodes=rec.get("n_grid_nodes"),
            title=f"{mol}: effect of FitSettings.cv_tol on the fitted surface",
        )
        out = os.path.join(FIGS, f"cv_tol_{mol}.png")
        save_figure(fig, out)
        made.append(out)
    return made


# --------------------------------------------------------------------------
# joint vs separate
# --------------------------------------------------------------------------


def joint_vs_separate_figure() -> List[str]:
    from parametrizani2.plots import _style, save_figure

    made = []
    recs = []
    for mol in ("butanol", "ccssco"):
        r = _load(f"joint_vs_separate_{mol}.json")
        if r is not None:
            recs.append(r)
    if not recs:
        return made

    from parametrizani2.plots import INK_MUTED, INK_SECONDARY, SERIES

    dms = [dm for dm in ("nominal", "shared")
           if all(dm in r["design_modes"] for r in recs)]
    with _style() as Figure:
        fig = Figure(figsize=(7.6, 3.4 * len(dms)))
        grid = fig.subplots(len(dms), len(recs), squeeze=False)
        pairs = [(grid[i][j], recs[j], dms[i])
                 for i in range(len(dms)) for j in range(len(recs))]
        for ax, res, dm in pairs:
            r = res["design_modes"][dm]
            sep_min = r["separate_at_minimum_slice"]["rmse"]
            joint = r["joint_at_same_budget"]
            labels, values, errs, colours = [], [], [], []

            labels.append("separate\n(min slice)")
            values.append(sep_min)
            errs.append(0.0)
            colours.append(SERIES[1])

            if "separate_over_all_slices" in r:
                a = r["separate_over_all_slices"]
                labels.append("separate\n(all slices)")
                values.append(a["median"])
                errs.append(a["sd"])
                colours.append(SERIES[2])

            labels.append(f"joint\n({joint['n_points']} pts)")
            values.append(joint["median"])
            errs.append(joint["sd"])
            colours.append(SERIES[0])

            x = np.arange(len(values))
            ax.bar(x, values, yerr=errs, color=colours, width=0.62,
                   capsize=3, lw=0)
            ax.axhline(res["rmse_gaff2_baseline"], color=INK_MUTED, lw=1.0,
                       ls="--")
            ax.annotate("default GAFF2",
                        xy=(0.98, res["rmse_gaff2_baseline"]),
                        xycoords=ax.get_yaxis_transform(),
                        xytext=(0, 2), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7,
                        color=INK_SECONDARY)
            ax.axhline(r["rmse_full_grid_joint_fit"], color=INK_MUTED, lw=1.0,
                       ls=":")
            ax.annotate("full-grid joint fit",
                        xy=(0.98, r["rmse_full_grid_joint_fit"]),
                        xycoords=ax.get_yaxis_transform(),
                        xytext=(0, 2), textcoords="offset points",
                        ha="right", va="bottom", fontsize=7,
                        color=INK_SECONDARY)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=7.5)
            ax.set_title(
                f"{res['molecule']}  d={res['d']}  ({dm})", fontsize=9
            )
            ax.set_ylabel("RMSE vs ANI-2x full grid (kcal/mol)", fontsize=8)
        fig.suptitle(
            "Joint n-D fit vs d separate 1-D fits, at equal point budget",
            fontsize=10,
        )
        fig.tight_layout()
    out = os.path.join(FIGS, "joint_vs_separate.png")
    save_figure(fig, out)
    made.append(out)
    return made


# --------------------------------------------------------------------------
# end to end
# --------------------------------------------------------------------------


def end_to_end_figure() -> List[str]:
    from parametrizani2.plots import (
        INK_MUTED,
        INK_SECONDARY,
        SERIES,
        _style,
        save_figure,
    )

    res = _load("end_to_end.json")
    if res is None:
        return []
    stages = res.get("stages", [])
    if not stages:
        return []
    with _style() as Figure:
        fig = Figure(figsize=(7.0, 4.2))
        ax = fig.subplots()
        labels = [s["label"] for s in stages]
        values = [s["rmse_relative"] for s in stages]
        x = np.arange(len(values))
        ax.bar(x, values, color=[SERIES[i % len(SERIES)] for i in x],
               width=0.6, lw=0)
        ax.axhline(0.05, color=INK_MUTED, lw=1.1, ls="--")
        ax.annotate("0.05 kcal/mol target", xy=(0.99, 0.05),
                    xycoords=ax.get_yaxis_transform(),
                    xytext=(0, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=7.5,
                    color=INK_SECONDARY)
        for xi, v in zip(x, values):
            ax.annotate(f"{v:.4f}", xy=(xi, v), xytext=(0, 2),
                        textcoords="offset points", ha="center",
                        va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_yscale("log")
        ax.set_ylabel("RMSE of RELATIVE energies (kcal/mol)", fontsize=8.5)
        ax.set_title(
            f"{res.get('molecule', '')}: where the end-to-end error enters "
            f"({res.get('n_heldout', '?')} held-out points)",
            fontsize=9.5,
        )
        fig.tight_layout()
    out = os.path.join(FIGS, "end_to_end_decomposition.png")
    save_figure(fig, out)
    return [out]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None,
                    help="convergence | cvtol | joint | endtoend")
    args = ap.parse_args(argv)
    os.makedirs(FIGS, exist_ok=True)

    made: List[str] = []
    which = args.only
    if which in (None, "convergence"):
        print("convergence figures")
        made += convergence_figures()
    if which in (None, "cvtol"):
        print("cv_tol figures")
        made += cvtol_figures()
    if which in (None, "joint"):
        print("joint vs separate figure")
        made += joint_vs_separate_figure()
    if which in (None, "endtoend"):
        print("end-to-end figure")
        made += end_to_end_figure()
    for p in made:
        print(f"  wrote {os.path.relpath(p, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
