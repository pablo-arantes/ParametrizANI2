#!/usr/bin/env python
"""
Periodicity, completeness and smoothness checks on the ground-truth grids.

A relaxed dihedral scan on a full grid is a function on a ``d``-torus.  Three
things must therefore be true of every committed grid, and none of them was
checked when the grids were generated:

**completeness / indexing**
    the stored ``target`` rows must be exactly the ``n**d`` nodes of
    ``-180 + k*step``, each once.  If they are not, every reshape below -- and
    every slice plot in the reports -- is reading the surface transposed.

**periodicity**
    the grid stops at ``180 - step`` because ``+180`` *is* ``-180``.  So the
    torus is closed by construction and there is nothing to compare at the
    seam -- but the surface must not be *discontinuous* there.  The test is
    therefore statistical: the nearest-neighbour energy differences across the
    seam (index ``n-1`` to ``0``) must be drawn from the same distribution as
    the ``n-1`` interior ones.  A seam that is systematically worse means the
    scan was not actually periodic.

**smoothness**
    a relaxed scan is smooth: ``|dE|`` between adjacent nodes is bounded by
    the step times the surface's gradient.  An *isolated* node far from the
    median of its ``2d`` neighbours is not roughness, it is a **different
    branch** -- the optimizer fell into another conformer of the hidden
    (non-driven) degrees of freedom.  The spike score

        ``s_i = E_i - median(E over the 2d periodic neighbours of i)``

    detects exactly that, and its **sign asymmetry** is the signature: a
    single-start grid can only ever land *at or above* the lowest branch, so
    its spikes must be one-sidedly positive.  A multi-start grid should be
    symmetric.

Everything here is pure NumPy on the committed NPZ files: no backend, no
compute, seconds to run.

Usage
-----
    python benchmarks/ground_truth/surface_checks.py
    python benchmarks/ground_truth/surface_checks.py --molecule butanol --figures
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import available, load_ground_truth  # noqa: E402

logger = logging.getLogger("surface_checks")

#: surfaces checked on every grid
SURFACES = ("e_ref", "e_mm", "e_gaff2", "delta")

#: a spike bigger than this fraction of the surface's own energy range is
#: reported individually.  10 % of the range is far outside anything a
#: relaxed scan can do smoothly at these steps.
SPIKE_FRACTION = 0.10


# ==========================================================================
# indexing
# ==========================================================================


def grid_index(gt) -> Dict[str, Any]:
    """Map the stored rows onto the ``n**d`` torus nodes; report completeness."""
    step = gt.step_deg
    n = int(round(360.0 / step))
    d = gt.d
    target = np.asarray(gt.arrays["target"], dtype=float)
    # k = (angle + 180) / step, with the stored wrap convention [-180, 180)
    kk = np.rint((target + 180.0) / step).astype(int)
    on_node = float(np.max(np.abs(target - (-180.0 + kk * step))))
    kk_mod = np.mod(kk, n)
    flat = np.zeros(target.shape[0], dtype=np.int64)
    for j in range(d):
        flat = flat * n + kk_mod[:, j]
    uniq, counts = np.unique(flat, return_counts=True)
    return {
        "n_per_axis": n,
        "d": d,
        "expected_nodes": n**d,
        "stored_rows": int(target.shape[0]),
        "max_offset_from_node_deg": on_node,
        "n_distinct_nodes": int(uniq.size),
        "n_duplicated_nodes": int(np.sum(counts > 1)),
        "n_missing_nodes": int(n**d - uniq.size),
        "complete": bool(uniq.size == n**d and np.all(counts == 1)),
        "rows_in_c_order": bool(np.array_equal(flat, np.arange(target.shape[0]))),
        "any_node_at_plus_180": bool(np.any(np.isclose(target, 180.0))),
        "_flat": flat,
    }


def as_cube(gt, key: str, idx: Dict[str, Any]) -> np.ndarray:
    """One surface as an ``(n,)*d`` array, relative to its own minimum, NaN where failed."""
    if key == "delta":
        vals = gt.delta().astype(float)
    else:
        vals = np.asarray(gt.arrays[key], dtype=float).copy()
    m = gt.mask()
    vals = np.where(m, vals, np.nan)
    if np.any(np.isfinite(vals)):
        vals = vals - np.nanmin(vals)
    n, d = idx["n_per_axis"], idx["d"]
    cube = np.full(n**d, np.nan, dtype=float)
    cube[idx["_flat"]] = vals
    return cube.reshape((n,) * d)


# ==========================================================================
# the three checks
# ==========================================================================


def _stats(v: np.ndarray) -> Dict[str, Any]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
        "min": float(np.min(v)),
    }


def neighbour_differences(cube: np.ndarray) -> Dict[str, Any]:
    """Periodic nearest-neighbour ``|dE|`` per axis, seam separated from bulk."""
    d = cube.ndim
    n = cube.shape[0]
    rng = float(np.nanmax(cube) - np.nanmin(cube))
    per_axis: List[Dict[str, Any]] = []
    all_bulk: List[np.ndarray] = []
    all_seam: List[np.ndarray] = []
    for ax in range(d):
        diff = np.abs(np.diff(cube, axis=ax))              # the n-1 interior gaps
        seam = np.abs(
            np.take(cube, [0], axis=ax) - np.take(cube, [n - 1], axis=ax)
        )                                                   # the wrap gap
        bulk = diff.ravel()
        sm = seam.ravel()
        all_bulk.append(bulk)
        all_seam.append(sm)
        per_axis.append(
            {
                "axis": ax,
                "bulk": _stats(bulk),
                "seam": _stats(sm),
                "seam_p95_over_bulk_p95": (
                    float(
                        np.percentile(sm[np.isfinite(sm)], 95)
                        / np.percentile(bulk[np.isfinite(bulk)], 95)
                    )
                    if np.any(np.isfinite(sm)) and np.any(np.isfinite(bulk))
                    else None
                ),
            }
        )
    bulk = np.concatenate(all_bulk)
    seam = np.concatenate(all_seam)
    bf = bulk[np.isfinite(bulk)]
    sf = seam[np.isfinite(seam)]
    return {
        "energy_range": rng,
        "per_axis": per_axis,
        "bulk": _stats(bulk),
        "seam": _stats(seam),
        "max_bulk_over_range": (
            float(np.max(bf) / rng) if bf.size and rng > 0 else None
        ),
        "max_seam_over_range": (
            float(np.max(sf) / rng) if sf.size and rng > 0 else None
        ),
        # the periodicity verdict: is the seam worse than the interior?
        "seam_max_over_bulk_max": (
            float(np.max(sf) / np.max(bf)) if sf.size and bf.size else None
        ),
        "seam_median_over_bulk_median": (
            float(np.median(sf) / np.median(bf))
            if sf.size and bf.size and np.median(bf) > 0
            else None
        ),
    }


def spike_scores(cube: np.ndarray) -> np.ndarray:
    """``E_i - median(E over the 2d periodic neighbours)``, same shape as ``cube``."""
    d = cube.ndim
    stack = []
    for ax in range(d):
        stack.append(np.roll(cube, +1, axis=ax))
        stack.append(np.roll(cube, -1, axis=ax))
    nb = np.stack(stack, axis=0)
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(nb, axis=0)
    return cube - med


def spike_report(cube: np.ndarray, idx: Dict[str, Any], step: float) -> Dict[str, Any]:
    """Isolated-node report, with the sign asymmetry that identifies a branch flip."""
    s = spike_scores(cube)
    rng = float(np.nanmax(cube) - np.nanmin(cube))
    flat = s.ravel()
    fin = flat[np.isfinite(flat)]
    if fin.size == 0:
        return {"n": 0}
    pos = fin[fin > 0]
    neg = fin[fin < 0]
    thresh = SPIKE_FRACTION * rng if rng > 0 else np.inf
    hits = np.where(np.abs(flat) > thresh)[0]
    n_axis, d = idx["n_per_axis"], idx["d"]
    worst: List[Dict[str, Any]] = []
    order = hits[np.argsort(-np.abs(flat[hits]))][:25]
    for f in order:
        coords = np.unravel_index(int(f), (n_axis,) * d)
        worst.append(
            {
                "node": [int(c) for c in coords],
                "angles_deg": [float(-180.0 + int(c) * step) for c in coords],
                "spike_kcal": float(flat[int(f)]),
                "spike_over_range": float(abs(flat[int(f)]) / rng) if rng > 0 else None,
            }
        )
    return {
        "n": int(fin.size),
        "energy_range": rng,
        "abs": _stats(np.abs(fin)),
        "signed": _stats(fin),
        "rms": float(np.sqrt(np.mean(fin**2))),
        "n_positive": int(pos.size),
        "n_negative": int(neg.size),
        "p95_positive": float(np.percentile(pos, 95)) if pos.size else None,
        "p95_negative_abs": float(np.percentile(-neg, 95)) if neg.size else None,
        # > 1 means the surface is one-sidedly high at isolated nodes, which is
        # the fingerprint of a single start falling onto a higher branch
        "positive_over_negative_p95": (
            float(np.percentile(pos, 95) / np.percentile(-neg, 95))
            if pos.size and neg.size and np.percentile(-neg, 95) > 0
            else None
        ),
        "skew": (
            float(np.mean((fin - np.mean(fin)) ** 3) / (np.std(fin) ** 3 + 1e-30))
        ),
        "spike_threshold_kcal": float(thresh) if np.isfinite(thresh) else None,
        "n_above_threshold": int(hits.size),
        "worst": worst,
    }


def mirror_symmetry(cube: np.ndarray) -> Dict[str, Any]:
    """``E(-phi) - E(+phi)``: the symmetry a frozen hidden rotamer destroys.

    All three ground-truth molecules are achiral and have no stereocentre, so
    reflecting *every* driven dihedral maps the molecule to its mirror image,
    which is a different conformer of the **same** energy.  The relaxed
    surface must therefore satisfy ``E(-phi_1, ..., -phi_d) = E(phi_1, ...,
    phi_d)`` exactly, up to the optimizer's own convergence.  On the grid
    ``phi_k = -180 + k*h`` the mirror of node ``k`` is node ``(n - k) mod n``,
    so the test is a pure array operation.

    **This is the independent check on a frozen hidden coordinate.**  A
    non-driven rotamer pinned at, say, -60 deg is *not* mirrored when the
    driven angles are, so the projection loses the symmetry: the superseded
    single-start butanol grid breaks it by 0.65 kcal/mol RMS, and the
    multi-start rebuild restores it to 0.02.  It also explains the fitted
    phases: a symmetric surface has no sine content, so every phase must come
    out at 0 or 180 deg, and the old grid's did not.
    """
    d = cube.ndim
    n = cube.shape[0]
    idx = (np.arange(n) * -1) % n
    mirrored = cube
    for ax in range(d):
        mirrored = np.take(mirrored, idx, axis=ax)
    diff = mirrored - cube
    rng = float(np.nanmax(cube) - np.nanmin(cube))
    fin = diff[np.isfinite(diff)]
    if fin.size == 0:
        return {"n": 0}
    return {
        "n": int(fin.size),
        "rms": float(np.sqrt(np.mean(fin**2))),
        "max_abs": float(np.max(np.abs(fin))),
        "p95_abs": float(np.percentile(np.abs(fin), 95)),
        "energy_range": rng,
        "rms_over_range": float(np.sqrt(np.mean(fin**2)) / rng) if rng > 0 else None,
    }


def check_grid(name: str, root: Optional[str] = None) -> Dict[str, Any]:
    """Every check, on every surface, of one grid."""
    gt = load_ground_truth(name, root=root)
    idx = grid_index(gt)
    out: Dict[str, Any] = {
        "molecule": name,
        "d": gt.d,
        "step_deg": gt.step_deg,
        "n_points": gt.n_points,
        "n_usable": int(np.sum(gt.mask())),
        "n_failed": int(np.sum(~gt.mask())),
        "strategy": gt.meta.get("geometry", {}).get("strategy"),
        "indexing": {k: v for k, v in idx.items() if not k.startswith("_")},
        "gaff2_baseline_rmse": gt.gaff2_baseline_rmse(),
        "surfaces": {},
    }
    for key in SURFACES:
        cube = as_cube(gt, key, idx)
        out["surfaces"][key] = {
            "neighbour_differences": neighbour_differences(cube),
            "spikes": spike_report(cube, idx, gt.step_deg),
            "mirror_symmetry": mirror_symmetry(cube),
        }
    return out


# ==========================================================================
# figures
# ==========================================================================


def make_figures(results: Dict[str, Any], out_dir: str) -> List[str]:
    """One figure: seam-vs-bulk NN differences and the spike sign asymmetry."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    names = [n for n in ("butane", "butanol", "ccssco") if n in results]
    fig, axes = plt.subplots(2, len(names), figsize=(4.2 * len(names), 7.0), squeeze=False)
    for col, name in enumerate(names):
        r = results[name]["surfaces"]["e_ref"]
        nd = r["neighbour_differences"]
        ax = axes[0][col]
        ax.bar(
            [0, 1, 2, 3],
            [
                nd["bulk"]["median"],
                nd["seam"]["median"],
                nd["bulk"]["p95"],
                nd["seam"]["p95"],
            ],
            color=["#4878d0", "#ee854a", "#4878d0", "#ee854a"],
        )
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["bulk\nmedian", "seam\nmedian", "bulk\np95", "seam\np95"])
        ax.set_ylabel("|dE| between adjacent nodes (kcal/mol)")
        ax.set_title(f"{name}: periodicity at the seam")

        sp = results[name]["surfaces"]["e_ref"]["spikes"]
        ax = axes[1][col]
        vals = [
            sp.get("p95_positive") or 0.0,
            sp.get("p95_negative_abs") or 0.0,
            abs(sp["signed"]["max"]),
            abs(sp["signed"]["min"]),
        ]
        ax.bar(
            [0, 1, 2, 3], vals, color=["#d65f5f", "#6acc64", "#d65f5f", "#6acc64"]
        )
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["p95\nabove", "p95\nbelow", "max\nabove", "max\nbelow"])
        ax.set_ylabel("E - median(neighbours) (kcal/mol)")
        ax.set_title(f"{name}: isolated-node asymmetry")
    fig.suptitle(
        "Ground-truth grids: periodicity at the seam and one-sided isolated nodes",
        fontsize=11,
    )
    fig.tight_layout()
    path = os.path.join(out_dir, "ground_truth_smoothness.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all")
    ap.add_argument("--root", default=None, help="directory holding the NPZ files")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument(
        "--out",
        default=os.path.join(REPO, "reports", "data", "ground_truth_surface_checks.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    names = available(args.root) if args.molecule == "all" else [args.molecule]
    results = {n: check_grid(n, root=args.root) for n in names}
    for n, r in results.items():
        nd = r["surfaces"]["e_ref"]["neighbour_differences"]
        sp = r["surfaces"]["e_ref"]["spikes"]
        ms = r["surfaces"]["e_ref"]["mirror_symmetry"]
        logger.info(
            "%s: complete=%s | e_ref NN bulk median %.4f p95 %.4f max %.4f | "
            "seam median %.4f max %.4f (ratio %.2f) | spikes rms %.4f, "
            "max +%.4f / -%.4f, %d above %.3f | mirror rms %.4f max %.4f",
            n,
            r["indexing"]["complete"],
            nd["bulk"]["median"],
            nd["bulk"]["p95"],
            nd["bulk"]["max"],
            nd["seam"]["median"],
            nd["seam"]["max"],
            nd["seam_max_over_bulk_max"] or float("nan"),
            sp["rms"],
            sp["signed"]["max"],
            abs(sp["signed"]["min"]),
            sp["n_above_threshold"],
            sp["spike_threshold_kcal"] or float("nan"),
            ms.get("rms", float("nan")),
            ms.get("max_abs", float("nan")),
        )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload = {
        "generated_by": "benchmarks/ground_truth/surface_checks.py",
        "spike_fraction_of_range": SPIKE_FRACTION,
        "root": args.root or HERE,
        "grids": results,
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    logger.info("wrote %s", args.out)
    if args.figures:
        for p in make_figures(results, os.path.join(REPO, "reports", "figures")):
            logger.info("wrote %s", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
