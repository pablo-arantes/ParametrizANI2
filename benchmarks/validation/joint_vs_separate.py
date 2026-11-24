#!/usr/bin/env python
"""
Phase 3, task 4: the joint n-D fit against d separate 1-D fits.

This is the project's scientific claim, so the comparison is specified
explicitly and reported whichever way it comes out.

What "separate" means here
--------------------------
The v1 approach: scan one torsion at a time with the others held fixed, fit
each from its own 1-D profile, and add the resulting Fourier series.  On a
ground-truth grid a 1-D scan is the set of nodes with the other ``d-1``
angles pinned to a chosen slice position, so no new chemistry is needed.

Fairness choices, all deliberate
--------------------------------
1. **Same ``E_MM`` reference on both sides.** Both use the grid's ``E_MM``,
   which has every torsion on every driven central bond zeroed.  This
   isolates the difference to *which points you sample and how you fit
   them*.  It is also the **generous** choice for the separate approach:
   v1 zeroes one central bond at a time, so its ``d`` profiles are each
   referenced to a *different* ``E_MM`` and are not additively combinable at
   all.  Giving the separate method a consistent reference removes a
   confound that would otherwise flatter the joint fit.
2. **Equal point budget, and therefore equal wall time.** A ``d``-scan
   protocol at grid step ``h`` visits ``d*(360/h) - (d-1)`` distinct nodes
   (the scans intersect at the slice centre).  The joint fit is given
   exactly that many nodes, drawn at random, and the comparison is over 20
   independent draws so it is not one lucky sample.  Both sides cost the
   same number of constrained reference optimizations, which is the real
   currency.
3. **Where the slices are taken** changes the answer, so two numbers are
   reported: the slice through the global minimum of the ANI-2x surface
   (what a real workflow does -- generate a conformer, minimize, scan), and
   the full distribution over **every** possible slice position.
4. **Identical scoring.** ``E_MM`` + the *exported* AMBER correction against
   ANI-2x over every usable node of the full grid, mean-centred (relative
   energies only, DESIGN 3.3).
5. Both design modes are run.  ``nominal`` is v1's own basis and is the
   primary comparison; ``shared`` is what ParametrizANI2 exports.

    python benchmarks/validation/joint_vs_separate.py --molecule butanol
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.validation.gtfit import (  # noqa: E402
    angle_blocks,
    fit_grid,
    instances_from_grid,
    specs_from_grid,
)
from parametrizani2.types import FitSettings  # noqa: E402

__all__ = ["compare", "scan_indices", "separate_fit"]


# --------------------------------------------------------------------------
# slicing the grid
# --------------------------------------------------------------------------


def scan_indices(gt, dim: int, slice_at: Sequence[float]) -> np.ndarray:
    """Grid rows where every dimension except ``dim`` sits at ``slice_at``."""
    target = np.asarray(gt.target, dtype=float)
    keep = np.ones(target.shape[0], dtype=bool)
    for k in range(gt.d):
        if k == dim:
            continue
        keep &= np.isclose(target[:, k], slice_at[k], atol=1e-6)
    return np.flatnonzero(keep & gt.mask())


def scan_node_set(gt, slice_at: Sequence[float]) -> np.ndarray:
    """Union of the ``d`` 1-D scans through ``slice_at``: the v1 budget."""
    idx: List[int] = []
    for dim in range(gt.d):
        idx.extend(int(i) for i in scan_indices(gt, dim, slice_at))
    return np.array(sorted(set(idx)), dtype=int)


def _key_partition(gt, design_mode: str) -> Tuple[Dict[int, List[str]], List[str]]:
    """Which parameter sets each 1-D scan can identify.

    A scan of dihedral ``q`` only moves the torsions on ``q``'s central
    **index** bond, so only parameter sets carried by those instances are
    identifiable from it.  Returns the per-scan key lists and any key that
    more than one scan would claim -- an ambiguity the separate method has
    no principled way to resolve, and a structural argument for the joint
    fit (reported, not hidden).
    """
    specs = specs_from_grid(gt)
    if design_mode == "nominal":
        per_scan = {q: [s.quartet_key] for q, s in enumerate(specs)}
    else:
        inst = instances_from_grid(gt)
        per_scan = {}
        for q, spec in enumerate(specs):
            bond = tuple(sorted(spec.central_bond))
            keys: List[str] = []
            for ins in inst:
                if tuple(sorted((ins.indices[1], ins.indices[2]))) != bond:
                    continue
                if ins.quartet_key not in keys:
                    keys.append(ins.quartet_key)
            per_scan[q] = keys

    seen: Dict[str, int] = {}
    contested: List[str] = []
    for q in sorted(per_scan):
        kept = []
        for k in per_scan[q]:
            if k in seen:
                if k not in contested:
                    contested.append(k)
                continue  # first scan to claim a key keeps it
            seen[k] = q
            kept.append(k)
        per_scan[q] = kept
    return per_scan, contested


# --------------------------------------------------------------------------
# the two fits
# --------------------------------------------------------------------------


def _restrict(data, keys: Sequence[str]):
    """A copy of ``FitData`` carrying only the named parameter sets."""
    from parametrizani2.fitting import FitData

    keep = [k for k in keys if k in data.angles]
    return FitData(
        angles={k: data.angles[k] for k in keep},
        e_ref=data.e_ref,
        e_mm=data.e_mm,
        weights=data.weights,
        atom_types={k: data.atom_types.get(k) for k in keep},
        point_ids=data.point_ids,
    )


def separate_fit(
    gt, slice_at: Sequence[float], design_mode: str = "nominal",
    angle_source: str = "mm", settings: Optional[FitSettings] = None,
) -> Dict[str, Any]:
    """Fit each dihedral from its own 1-D scan, then add the series."""
    from parametrizani2 import fitting

    base = replace(settings or FitSettings(), design_mode=design_mode,
                   angle_source=angle_source)
    allp = gt.as_points()
    specs = specs_from_grid(gt)
    inst = instances_from_grid(gt) if design_mode == "shared" else None
    per_scan, contested = _key_partition(gt, design_mode)

    merged: Dict[str, Any] = {}
    n_nodes = 0
    per_scan_rmse = []
    for q in range(gt.d):
        rows = scan_indices(gt, q, slice_at)
        n_nodes += len(rows)
        keys = per_scan[q]
        if not keys or len(rows) == 0:
            continue
        data = fitting.build_fit_data([allp[i] for i in rows], specs, inst, base)
        res = fitting.fit(_restrict(data, keys), base)
        per_scan_rmse.append(float(res.rmse_train))
        for k, ps in res.parameter_sets.items():
            merged[k] = ps
    return {
        "parameter_sets": merged,
        "n_scan_nodes_total": int(n_nodes),
        "n_distinct_nodes": int(len(scan_node_set(gt, slice_at))),
        "per_scan_train_rmse": per_scan_rmse,
        "contested_keys": contested,
        "keys_per_scan": {str(q): v for q, v in per_scan.items()},
    }


def _score(gt, parameter_sets, blocks) -> float:
    from parametrizani2.fitting import amber_correction

    model = np.asarray(gt.e_mm, dtype=float) + amber_correction(
        parameter_sets, blocks
    )
    return float(gt.rmse_against_reference(model))


# --------------------------------------------------------------------------
# the comparison
# --------------------------------------------------------------------------


def compare(
    name: str,
    design_modes: Sequence[str] = ("nominal", "shared"),
    draws: int = 20,
    angle_source: str = "mm",
    root: Optional[str] = None,
    all_slices: bool = True,
    max_slices: int = 400,
) -> Dict[str, Any]:
    gt = load_ground_truth(name, root=root)
    target = np.asarray(gt.target, dtype=float)
    nodes_per_dim = sorted(set(np.round(target[:, 0], 6)))

    # the slice a real workflow would land on: through the global ANI minimum
    usable = np.flatnonzero(gt.mask())
    best = usable[int(np.argmin(np.asarray(gt.e_ref)[usable]))]
    min_slice = [float(x) for x in target[best]]

    out: Dict[str, Any] = {
        "molecule": name,
        "d": gt.d,
        "grid_step_deg": gt.step_deg,
        "n_grid_nodes": gt.n_points,
        "n_usable_nodes": int(np.sum(gt.mask())),
        "nodes_per_dimension": len(nodes_per_dim),
        "rmse_gaff2_baseline": float(gt.gaff2_baseline_rmse()),
        "minimum_slice": min_slice,
        "angle_source": angle_source,
        "draws": draws,
        "design_modes": {},
    }

    for dm in design_modes:
        blocks = angle_blocks(gt, dm, angle_source)
        rec: Dict[str, Any] = {}

        # the floor: joint fit on every node
        full = fit_grid(gt, gt.as_points(), None, dm, angle_source)
        rec["rmse_full_grid_joint_fit"] = _score(gt, full.parameter_sets, blocks)

        # --- separate, at the minimum slice -----------------------------
        sep = separate_fit(gt, min_slice, dm, angle_source)
        budget = sep["n_distinct_nodes"]
        rec["budget_nodes"] = budget
        rec["separate_at_minimum_slice"] = {
            "rmse": _score(gt, sep["parameter_sets"], blocks),
            "n_scan_nodes_total": sep["n_scan_nodes_total"],
            "n_distinct_nodes": budget,
            "contested_keys": sep["contested_keys"],
            "keys_per_scan": sep["keys_per_scan"],
            "n_terms": int(
                sum(len(p.terms) for p in sep["parameter_sets"].values())
            ),
        }

        # --- separate, over every slice position ------------------------
        if all_slices:
            rmses = []
            combos = list(itertools.product(nodes_per_dim, repeat=gt.d))
            exhaustive = len(combos) <= max_slices
            if not exhaustive:
                # d=3 has 18^3 = 5832 slice positions; a random sample of
                # max_slices of them characterises the distribution
                sel = np.random.default_rng(1234).choice(
                    len(combos), size=max_slices, replace=False
                )
                combos = [combos[i] for i in sorted(sel)]
            for combo in combos:
                s = separate_fit(gt, list(combo), dm, angle_source)
                if not s["parameter_sets"]:
                    continue
                rmses.append(_score(gt, s["parameter_sets"], blocks))
            arr = np.array(rmses, dtype=float)
            rec["separate_over_all_slices"] = {
                "exhaustive": bool(exhaustive),
                "n_slices": int(arr.size),
                "mean": float(np.mean(arr)),
                "sd": float(np.std(arr)),
                "median": float(np.median(arr)),
                "best": float(np.min(arr)),
                "worst": float(np.max(arr)),
                "p90": float(np.percentile(arr, 90)),
                "frac_beating_gaff2": float(
                    np.mean(arr < out["rmse_gaff2_baseline"])
                ),
            }

        # --- joint, at the same budget, over independent draws ----------
        allp = gt.as_points()
        joint = []
        for seed in range(draws):
            pick = np.random.default_rng(seed).choice(
                usable, size=min(budget, usable.size), replace=False
            )
            res = fit_grid(gt, [allp[i] for i in sorted(pick)], None, dm,
                           angle_source)
            joint.append(_score(gt, res.parameter_sets, blocks))
        arr = np.array(joint, dtype=float)
        rec["joint_at_same_budget"] = {
            "n_points": budget,
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr)),
            "median": float(np.median(arr)),
            "best": float(np.min(arr)),
            "worst": float(np.max(arr)),
            "frac_beating_gaff2": float(
                np.mean(arr < out["rmse_gaff2_baseline"])
            ),
            "frac_beating_separate_at_minimum_slice": float(
                np.mean(arr < rec["separate_at_minimum_slice"]["rmse"])
            ),
        }
        if all_slices:
            rec["joint_at_same_budget"]["frac_beating_median_slice"] = float(
                np.mean(arr < rec["separate_over_all_slices"]["median"])
            )
        out["design_modes"][dm] = rec
    return out


def report(res: Dict) -> str:
    lines = [
        f"Joint vs separate: {res['molecule']} (d={res['d']}, "
        f"{res['n_grid_nodes']} nodes at {res['grid_step_deg']:g} deg, "
        f"{res['n_usable_nodes']} usable)",
        f"  GAFF2 baseline RMSE : {res['rmse_gaff2_baseline']:.4f} kcal/mol",
        f"  minimum slice       : {res['minimum_slice']}",
    ]
    for dm, r in res["design_modes"].items():
        s = r["separate_at_minimum_slice"]
        j = r["joint_at_same_budget"]
        lines += [
            f"\n  === design_mode = {dm} ===",
            f"  full-grid joint fit (the floor)      : "
            f"{r['rmse_full_grid_joint_fit']:.4f}",
            f"  budget (distinct nodes a d-scan costs): {r['budget_nodes']}",
            f"  SEPARATE, minimum slice              : {s['rmse']:.4f}"
            f"   ({s['n_terms']} terms)",
        ]
        if s["contested_keys"]:
            lines.append(
                f"    !! {len(s['contested_keys'])} parameter set(s) claimed by "
                f"more than one scan: {s['contested_keys']}"
            )
        if "separate_over_all_slices" in r:
            a = r["separate_over_all_slices"]
            tagx = "all" if a.get("exhaustive") else "a sample of"
            lines.append(
                f"  SEPARATE, over {tagx} {a['n_slices']} slices  : "
                f"median {a['median']:.4f}, mean {a['mean']:.4f} +- {a['sd']:.4f}, "
                f"best {a['best']:.4f}, worst {a['worst']:.4f}"
            )
            lines.append(
                f"    slices beating GAFF2               : "
                f"{a['frac_beating_gaff2']:.0%}"
            )
        lines.append(
            f"  JOINT, same budget ({j['n_points']} pts, {res['draws']} draws) : "
            f"median {j['median']:.4f}, mean {j['mean']:.4f} +- {j['sd']:.4f}, "
            f"best {j['best']:.4f}, worst {j['worst']:.4f}"
        )
        lines.append(
            f"    draws beating the minimum-slice separate fit: "
            f"{j['frac_beating_separate_at_minimum_slice']:.0%}"
        )
        if "frac_beating_median_slice" in j:
            lines.append(
                f"    draws beating the median separate fit       : "
                f"{j['frac_beating_median_slice']:.0%}"
            )
        gain_min = s["rmse"] - j["median"]
        lines.append(
            f"  --> joint minus separate (minimum slice): {gain_min:+.4f} "
            f"kcal/mol ({'joint better' if gain_min > 0 else 'separate better'})"
        )
        if "separate_over_all_slices" in r:
            gain_med = r["separate_over_all_slices"]["median"] - j["median"]
            lines.append(
                f"  --> joint minus separate (median slice) : {gain_med:+.4f} "
                f"kcal/mol ({'joint better' if gain_med > 0 else 'separate better'})"
            )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--design-modes", default="nominal,shared")
    ap.add_argument("--angle-source", default="mm")
    ap.add_argument("--no-all-slices", action="store_true")
    ap.add_argument("--max-slices", type=int, default=400,
                    help="random sample size when the grid has more slice "
                         "positions than this (d=3 has 5832)")
    ap.add_argument("--root", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    res = compare(
        args.molecule,
        design_modes=tuple(
            m.strip() for m in args.design_modes.split(",") if m.strip()
        ),
        draws=args.draws,
        angle_source=args.angle_source,
        root=args.root,
        all_slices=not args.no_all_slices,
        max_slices=args.max_slices,
    )
    print(report(res))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
