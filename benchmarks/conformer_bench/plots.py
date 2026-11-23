"""Figures for the conformer-generation benchmark."""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = ["make_all"]

_ORDER = ["rdkit_seq", "rdkit_seq_v1pos", "warm_mm", "warm_rdkit", "warm_ase_a4"]
_LABEL = {
    "rdkit_seq": "(a) RDKit seq",
    "rdkit_seq_v1pos": "(a) + v1 pos.constr.",
    "warm_mm": "(b) warm, MM-driven",
    "warm_rdkit": "(b) warm, RDKit twist",
    "warm_ase_a4": "(b) warm, ASE a4-only\n(v1-dev as written)",
}


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.dpi": 130, "font.size": 9,
                         "axes.grid": True, "grid.alpha": 0.3})
    return plt


def _strats(summ):
    return [s for s in _ORDER if s in summ["per_strategy"]]


def fig_hysteresis(summaries: List[Dict], path: str, key: str = "hyst_ref_list",
                   title: str = "Energy hysteresis: same target, different starts"):
    plt = _mpl()
    n = len(summaries)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.0), squeeze=False)
    for ax, summ in zip(axes[0], summaries):
        strats = _strats(summ)
        data = [np.asarray(summ["per_strategy"][s][key], float) for s in strats]
        data = [d[np.isfinite(d)] for d in data]
        pos = np.arange(len(strats)) + 1
        ax.boxplot([d if d.size else [np.nan] for d in data], positions=pos,
                   widths=0.6, showfliers=False)
        for i, d in enumerate(data):
            if d.size:
                ax.plot(np.full(d.size, pos[i]) + np.random.uniform(-0.12, 0.12, d.size),
                        np.maximum(d, 1e-6), ".", ms=3, alpha=0.5)
        ax.set_yscale("log")
        ax.set_xticks(pos)
        ax.set_xticklabels([_LABEL.get(s, s) for s in strats], rotation=35,
                           ha="right", fontsize=7)
        ax.axhline(0.05, color="tab:red", ls="--", lw=1)
        ax.text(0.02, 0.05 * 1.15, "0.05 kcal/mol fit tolerance", color="tab:red",
                fontsize=7, transform=ax.get_yaxis_transform())
        ax.set_title(f"{summ['system']}  (d={summ['d']})")
        ax.set_ylabel("max-min over starts  (kcal/mol)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_branch_gap(summaries: List[Dict], path: str):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    systems = [s["system"] for s in summaries]
    strats = _strats(summaries[0])
    w = 0.8 / len(strats)
    x = np.arange(len(systems))
    for i, s in enumerate(strats):
        v = [summaries[j]["per_strategy"][s].get("e_above_best_mean", np.nan)
             for j in range(len(systems))]
        m = [summaries[j]["per_strategy"][s].get("ms_above_best_mean", np.nan)
             for j in range(len(systems))]
        ax.bar(x + i * w - 0.4, v, w * 0.46, label=_LABEL.get(s, s))
        ax.bar(x + i * w - 0.4 + w * 0.5, m, w * 0.46, alpha=0.45,
               color=ax.patches[-1].get_facecolor())
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels(systems)
    ax.set_ylabel("E_ref above best branch found (kcal/mol)")
    ax.set_title("Solid: single start.  Faded: best of 4 starts (multi-start, (c))")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_time_and_err(summaries: List[Dict], path: str):
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    systems = [s["system"] for s in summaries]
    strats = _strats(summaries[0])
    w = 0.8 / len(strats)
    x = np.arange(len(systems))
    for i, s in enumerate(strats):
        t = [summaries[j]["per_strategy"][s]["time_mean"] for j in range(len(systems))]
        f = [1.0 - summaries[j]["per_strategy"][s]["success_rate"]
             for j in range(len(systems))]
        axes[0].bar(x + i * w - 0.4, t, w * 0.9, label=_LABEL.get(s, s))
        axes[1].bar(x + i * w - 0.4, f, w * 0.9, label=_LABEL.get(s, s))
    for ax, lab, tit in ((axes[0], "wall time per point (s)", "Cost"),
                         (axes[1], "failure fraction", "Failure rate")):
        ax.set_xticks(x + 0.4 - w / 2)
        ax.set_xticklabels(systems)
        ax.set_ylabel(lab)
        ax.set_title(tit)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_warm_distance(summaries: List[Dict], nn: List[Dict], path: str):
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for summ in summaries:
        for s in _strats(summ):
            if not s.startswith("warm"):
                continue
            d = np.asarray(summ["per_strategy"][s].get("hyst_dist_list", []), float)
            h = np.asarray(summ["per_strategy"][s].get("hyst_ref_list", []), float)
            k = np.isfinite(d) & np.isfinite(h)
            if k.sum():
                axes[0].plot(d[k], np.maximum(h[k], 1e-6), ".",
                             label=f"{summ['system']} {s}", ms=5, alpha=0.7)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("mean distance to the warm-start predecessor (deg, torus)")
    axes[0].set_ylabel("hysteresis in E_ref (kcal/mol)")
    axes[0].set_title("Does a colder start hurt?")
    axes[0].legend(fontsize=6)

    for d in sorted({r["d"] for r in nn}):
        sub = [r for r in nn if r["d"] == d]
        axes[1].plot([r["n_points"] for r in sub], [r["maxcomp_mean"] for r in sub],
                     "o-", label=f"d={d} mean")
        axes[1].plot([r["n_points"] for r in sub], [r["maxcomp_p95"] for r in sub],
                     "s--", alpha=0.5, label=f"d={d} p95")
    axes[1].axhline(15.0, color="k", ls=":", lw=1)
    axes[1].text(0.02, 16, "one 15 deg twisting step", fontsize=7,
                 transform=axes[1].get_yaxis_transform())
    axes[1].set_xlabel("points already computed, N")
    axes[1].set_ylabel("max per-torsion gap to nearest point (deg)")
    axes[1].set_title("How warm is a nearest-neighbour start on a 15 deg grid?")
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_ring_grid(ring: Dict, path: str):
    plt = _mpl()
    systems = ring["systems"]
    nodes = np.asarray(ring["nodes"], float)
    gens = ["rdkit_ringpath", "warm_mm"]
    fig, axes = plt.subplots(len(systems), 2 * len(gens),
                             figsize=(4.0 * 2 * len(gens), 3.6 * len(systems)),
                             squeeze=False)
    for i, name in enumerate(systems):
        for j, which in enumerate(gens):
            sub = [r for r in ring["rows"] if r["system"] == name and r["gen"] == which]
            if not sub:
                continue
            E = np.full((nodes.size, nodes.size), np.nan)
            R = np.full((nodes.size, nodes.size), np.nan)
            idx = {v: k for k, v in enumerate(nodes)}
            for r in sub:
                a, b = r["target"]
                ia, ib = idx.get(a), idx.get(b)
                if ia is None or ib is None:
                    continue
                if r.get("ok"):
                    E[ia, ib] = r["e_ref"]
                R[ia, ib] = r.get("gen_max_err", np.nan)
            e0 = np.nanmin(E) if np.isfinite(E).any() else 0.0
            ax = axes[i][2 * j]
            im = ax.imshow((E - e0).T, origin="lower", cmap="viridis",
                           extent=[nodes[0], nodes[-1], nodes[0], nodes[-1]],
                           vmin=0, vmax=min(40.0, np.nanmax(E - e0) if np.isfinite(E).any() else 1))
            ax.set_title(f"{name} / {which}\nE_ref - min (kcal/mol); white = failed", fontsize=8)
            fig.colorbar(im, ax=ax, fraction=0.046)
            ax2 = axes[i][2 * j + 1]
            im2 = ax2.imshow(R.T, origin="lower", cmap="magma",
                             extent=[nodes[0], nodes[-1], nodes[0], nodes[-1]],
                             vmin=0, vmax=90)
            ax2.set_title(f"{name} / {which}\ngenerator |achieved-target| (deg)", fontsize=8)
            fig.colorbar(im2, ax=ax2, fraction=0.046)
            for a in (ax, ax2):
                a.set_xlabel("torsion 1 (deg)")
                a.set_ylabel("torsion 2 (deg)")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_ring_coupling(cp: Dict, path: str, manifold: Optional[List[Dict]] = None,
                      size_scan: Optional[List[Dict]] = None):
    plt = _mpl()
    A = np.array([r["achieved"] for r in cp["rows"]], float)
    err = np.array([r["err"] for r in cp["rows"]], float)
    dcol = int(cp.get("driven_column", 0))
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.2))

    for j in range(A.shape[1]):
        axes[0].plot(A[:, dcol], A[:, j], "." if j != dcol else "x", ms=5,
                     label=f"torsion {j}" + (" (driven)" if j == dcol else ""))
    axes[0].set_xlabel("driven ring torsion, achieved (deg)")
    axes[0].set_ylabel("ring torsions (deg)")
    axes[0].set_title(f"{cp['system']}: driving one ring torsion drags the\n"
                      f"others (max |corr| = {cp['max_abs_corr_other']:.2f}); "
                      f"worst miss {cp['max_target_err']:.0f} deg")
    axes[0].legend(fontsize=6, ncol=2)

    ax = axes[1]
    if manifold:
        for m in manifold:
            D = np.asarray(m["driven_values"], float)
            ax.plot(D[:, 0], D[:, 1], ".", ms=4, alpha=0.5,
                    label=f"{m['system']} ({m['coverage_frac']:.0%} of the torus)")
        ax.set_xlim(-180, 180)
        ax.set_ylim(-180, 180)
        ax.set_xticks([-180, -90, 0, 90, 180])
        ax.set_yticks([-180, -90, 0, 90, 180])
        ax.legend(fontsize=6)
    ax.set_xlabel("driven torsion 1 (deg)")
    ax.set_ylabel("driven torsion 2 (deg)")
    ax.set_title("Where an unrestrained MMFF ensemble actually lands\n"
                 "(600 conformers, no restraints, no driving)")

    ax = axes[2]
    if size_scan:
        x = [r["ring_size"] for r in size_scan]
        ax.plot(x, [r["coverage"] for r in size_scan], "o-", label="all conformers")
        ax.plot(x, [r["coverage_within_window"] for r in size_scan], "s--",
                label="within 10 kcal/mol")
        for r in size_scan:
            ax.annotate(r["label"].split(" (")[0], (r["ring_size"], r["coverage"]),
                        fontsize=6, textcoords="offset points", xytext=(4, 5))
        ax.set_ylim(0, 1)
        ax.legend(fontsize=7)
    ax.set_xlabel("ring size")
    ax.set_ylabel("reachable fraction of the 2D torus")
    ax.set_title("Two adjacent endocyclic torsions never span the torus")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_policies(summaries: List[Dict], path: str):
    """Cost (reference optimizations per surface point) against how far the
    kept point sits above the lowest branch anyone found."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    markers = ["o", "s", "^", "D"]
    for j, s in enumerate(summaries):
        pol = s.get("policies", {})
        if not pol:
            continue
        labels = list(pol)
        c = np.array([pol[k]["cost"] for k in labels], float)
        g = np.array([pol[k]["gap_mean"] for k in labels], float)
        e = np.array([pol[k]["gap_p95"] for k in labels], float)
        ax.errorbar(c + 0.04 * j, np.maximum(g, 3e-4),
                    yerr=[np.zeros_like(g), np.maximum(e - g, 0)],
                    fmt=markers[j % len(markers)], ms=6, capsize=3,
                    label=s["system"], alpha=0.85, lw=1)
        for k, x, y in zip(labels, c, g):
            if j == 0:
                ax.annotate(k, (x, max(y, 3e-4)), fontsize=6,
                            textcoords="offset points", xytext=(6, 4))
    ax.set_yscale("log")
    ax.axhline(0.05, color="tab:red", ls="--", lw=1)
    ax.text(0.02, 0.056, "0.05 kcal/mol convergence tolerance", color="tab:red",
            fontsize=7, transform=ax.get_yaxis_transform())
    ax.set_xlabel("reference optimizations per surface point")
    ax.set_ylabel("gap to the best branch found (kcal/mol)\nmean, whisker to p95")
    ax.set_title("Cost vs accuracy of generate-and-keep policies")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_setdihedral(reports: List[Dict], path: str):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    keys = ["max_change_same_bond", "max_change_other_driven",
            "max_change_other_bond_acyclic", "max_change_other_bond_ring",
            "max_order_spread_angle", "max_target_error"]
    nice = ["torsions on the SAME\ncentral bond", "the other DRIVEN\ntorsions",
            "torsions on other\nacyclic bonds", "torsions on other\nring bonds",
            "spread over the d!\nset orders", "error vs requested\ntarget"]
    x = np.arange(len(keys))
    w = 0.8 / max(1, len(reports))
    for i, rep in enumerate(reports):
        v = [max(rep.get(k, 0.0), 1e-16) for k in keys]
        ax.bar(x + i * w - 0.4, v, w * 0.9, label=rep["system"])
    ax.set_yscale("log")
    ax.axhline(1e-9, color="k", ls=":", lw=1)
    ax.text(0.01, 2e-9, "machine precision", fontsize=7,
            transform=ax.get_yaxis_transform())
    ax.set_xticks(x + 0.4 - w / 2)
    ax.set_xticklabels(nice, fontsize=7)
    ax.set_ylabel("max |change| (deg)")
    ax.set_title("What SetDihedralDeg actually changes")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_all(bundle: Dict, out_dir: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    made = []
    summaries = bundle.get("summaries", [])
    if summaries:
        p = os.path.join(out_dir, "hysteresis_eref.png")
        fig_hysteresis(summaries, p, "hyst_ref_list",
                       "Energy hysteresis in E_ref: same target, 4 different starts")
        made.append(p)
        p = os.path.join(out_dir, "hysteresis_delta.png")
        fig_hysteresis(summaries, p, "hyst_delta_list",
                       "Hysteresis in delta = E_ref - E_MM (the quantity that is fitted)")
        made.append(p)
        p = os.path.join(out_dir, "branch_gap.png")
        fig_branch_gap(summaries, p)
        made.append(p)
        p = os.path.join(out_dir, "time_and_failures.png")
        fig_time_and_err(summaries, p)
        made.append(p)
        if any(s.get("policies") for s in summaries):
            p = os.path.join(out_dir, "policy_cost_accuracy.png")
            fig_policies(summaries, p)
            made.append(p)
        if bundle.get("nn"):
            p = os.path.join(out_dir, "warm_start_distance.png")
            fig_warm_distance(summaries, bundle["nn"], p)
            made.append(p)
    if bundle.get("setdihedral"):
        p = os.path.join(out_dir, "setdihedral_verification.png")
        fig_setdihedral(bundle["setdihedral"], p)
        made.append(p)
    if bundle.get("ring_grid"):
        p = os.path.join(out_dir, "ring_grid.png")
        fig_ring_grid(bundle["ring_grid"], p)
        made.append(p)
    if bundle.get("ring_coupling"):
        p = os.path.join(out_dir, "ring_coupling.png")
        fig_ring_coupling(bundle["ring_coupling"], p,
                          manifold=bundle.get("ring_manifold"),
                          size_scan=bundle.get("ring_size_scan"))
        made.append(p)
    return made
