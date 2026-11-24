#!/usr/bin/env python
"""
Pre-audit item 4: joint vs separate, done fairly.

What was wrong with the published comparison
--------------------------------------------
``benchmarks/validation/joint_vs_separate.py`` builds its "``d`` separate 1-D
fits" by slicing the ``d``-dimensional ground-truth grid with every *other*
torsion **pinned at a fixed angle** (``scan_indices`` -> ``np.isclose``).  No
one fitting torsions one at a time holds the others at an arbitrary fixed
value; ParametrizANI v1 **relaxes** them.  The published separate numbers
(0.559-0.597 butanol, 2.947-3.257 ccssco) are therefore a *fixed-slice
strawman*.

Second problem: both sides were scored on **every usable node of the full
grid**, which contains each method's own training points.  For the fixed-slice
separate fit those training points are ``d`` whole lines through the
evaluation surface -- 8% of the butanol grid -- fitted almost exactly.

What this module does
---------------------
Four methods, scored identically, side by side:

``separate_fixed_slice``
    the published method, reproduced here so the two versions share one
    scorer.
``separate_relaxed``
    v1-style relaxed 1-D scans from
    :mod:`benchmarks.validation.relaxed_scans` -- one torsion restrained, the
    rest of the molecule free, multi-start, started in the global-ANI-minimum
    basin (the separate approach's **best** shot, not an average one).
``joint_equal_points``
    a joint fit on the same number of points, drawn at random, over
    independent draws.
``joint_equal_reference_calls``
    a joint fit given ``n_starts`` times as many points, i.e. the same number
    of reference optimizations the multi-start separate scans consumed.  This
    is the comparison to make if the joint side were *not* multi-started; when
    both sides are multi-started, ``joint_equal_points`` is the equal-compute
    comparison.

and two scorings of each:

``rmse_full``
    every usable node, exactly as published (training points included).
``rmse_heldout``
    every usable node **except that method's own training nodes**.  A relaxed
    scan's points are not grid nodes at all, so for it the two are equal --
    which is itself part of the finding: a fixed slice gets 8% of the
    evaluation surface as free training data.

    python benchmarks/validation/joint_vs_separate_relaxed.py \
        --molecule butanol \
        --scans reports/data/relaxed_scans_butanol.json \
        --json reports/data/joint_vs_separate_fair_butanol.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import platform
import sys
import warnings
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.validation.gtfit import (  # noqa: E402
    angle_blocks,
    fit_grid,
    instances_from_grid,
    specs_from_grid,
)
from benchmarks.validation.joint_vs_separate import (  # noqa: E402
    _key_partition,
    _restrict,
    scan_node_set,
    separate_fit,
)
from benchmarks.validation.linearity import (  # noqa: E402
    DEFAULT_E_MM_FIELD,
    E_MM_ZEROING,
    _quiet,
    grid_identity,
    load_grid,
)
from benchmarks.validation.relaxed_scans import (  # noqa: E402
    minimum_slice,
    select_starts,
)
from parametrizani2.types import FitSettings, SamplePoint  # noqa: E402

__all__ = [
    "points_from_scans",
    "separate_fit_relaxed",
    "score",
    "compare",
    "training_overlap",
]


# --------------------------------------------------------------------------
# relaxed scan records -> SamplePoints
# --------------------------------------------------------------------------


def points_from_scans(
    scans: Dict[str, Any],
    rule: str = "lowest_e_ref",
    max_starts: Optional[int] = None,
) -> Dict[int, List[SamplePoint]]:
    """``{dihedral index: [SamplePoint, ...]}`` from relaxed scan records.

    ``angles_mm`` carries the **measured** angles of all ``d`` driven
    torsions on the MM-relaxed geometry -- in a relaxed scan only one of them
    was restrained, so the others are wherever the molecule put them, which
    is exactly the information a fixed slice throws away.
    """
    chosen = select_starts(scans, rule=rule, max_starts=max_starts)
    out: Dict[int, List[SamplePoint]] = {}
    pid = 0
    for (dim, angle), rec in sorted(chosen.items()):
        inst = {
            i: float(v) for i, v in enumerate(rec["angles_instances_mm"])
            if np.isfinite(v)
        }
        out.setdefault(dim, []).append(
            SamplePoint(
                point_id=pid,
                target=tuple(float(x) for x in rec["angles_all_mm"]),
                e_ref=float(rec["e_ref"]),
                angles_ref=tuple(float(x) for x in rec["angles_all_ref"]),
                e_mm=float(rec["e_mm"]),
                e_mm_restraint=float(rec["e_mm_restraint"]),
                angles_mm=tuple(float(x) for x in rec["angles_all_mm"]),
                angles_instances=inst,
                ok=True,
                reason="",
                strategy="relaxed-1d-scan",
            )
        )
        pid += 1
    return out


def separate_fit_relaxed(
    gt,
    scans: Dict[str, Any],
    design_mode: str = "nominal",
    angle_source: str = "mm",
    settings: Optional[FitSettings] = None,
    rule: str = "lowest_e_ref",
    max_starts: Optional[int] = None,
) -> Dict[str, Any]:
    """Fit each torsion from its own **relaxed** 1-D scan, then add the series.

    The parameter sets each scan is allowed to identify come from
    :func:`benchmarks.validation.joint_vs_separate._key_partition`, i.e. the
    identical rule the fixed-slice version uses, so the only difference
    between the two is the training geometries.
    """
    from parametrizani2 import fitting

    base = replace(settings or FitSettings(), design_mode=design_mode,
                   angle_source=angle_source)
    specs = specs_from_grid(gt)
    inst = instances_from_grid(gt) if design_mode == "shared" else None
    per_scan, contested = _key_partition(gt, design_mode)
    by_dim = points_from_scans(scans, rule=rule, max_starts=max_starts)

    merged: Dict[str, Any] = {}
    n_points = 0
    per_scan_rmse: List[float] = []
    for q in range(gt.d):
        pts = by_dim.get(q, [])
        n_points += len(pts)
        keys = per_scan[q]
        if not keys or not pts:
            continue
        with _quiet():
            data = fitting.build_fit_data(pts, specs, inst, base)
            res = fitting.fit(_restrict(data, keys), base)
        per_scan_rmse.append(float(res.rmse_train))
        for k, ps in res.parameter_sets.items():
            merged[k] = ps
    return {
        "parameter_sets": merged,
        "n_scan_points_total": int(n_points),
        "per_scan_train_rmse": per_scan_rmse,
        "contested_keys": contested,
        "keys_per_scan": {str(q): v for q, v in per_scan.items()},
        "n_terms": int(sum(len(p.terms) for p in merged.values())),
        "start_rule": rule,
        "max_starts": max_starts,
    }


# --------------------------------------------------------------------------
# scoring, with and without the method's own training points
# --------------------------------------------------------------------------


def score(
    gt,
    parameter_sets,
    blocks,
    exclude: Optional[Sequence[int]] = None,
) -> float:
    """RMSE of ``E_MM + exported AMBER correction`` against ANI-2x.

    Mean-centred (relative energies only, DESIGN 3.3).  ``exclude`` drops
    grid nodes -- the method's own training nodes -- from the evaluation set.
    """
    from parametrizani2.fitting import amber_correction

    model = np.asarray(gt.e_mm, dtype=float) + amber_correction(
        parameter_sets, blocks
    )
    m = gt.mask().copy()
    if exclude is not None and len(exclude):
        m[np.asarray(list(exclude), dtype=int)] = False
    a = np.asarray(gt.e_ref, dtype=float)[m]
    b = model[m]
    good = np.isfinite(a) & np.isfinite(b)
    if np.count_nonzero(good) < 2:
        return float("nan")
    a = a[good] - np.mean(a[good])
    b = b[good] - np.mean(b[good])
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _baseline(gt, exclude: Optional[Sequence[int]] = None) -> float:
    """Default-GAFF2 RMSE on the same evaluation set, so the bar moves too."""
    m = gt.mask() & np.isfinite(gt.arrays["e_gaff2"])
    m = m.copy()
    if exclude is not None and len(exclude):
        m[np.asarray(list(exclude), dtype=int)] = False
    a = np.asarray(gt.e_ref, dtype=float)[m]
    b = np.asarray(gt.arrays["e_gaff2"], dtype=float)[m]
    a = a - np.mean(a)
    b = b - np.mean(b)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def training_overlap(gt, scans: Dict[str, Any], slice_at: Sequence[float]) -> Dict:
    """How much of the evaluation surface each method trained on.

    The fixed-slice scan trains on ``d`` whole lines of grid nodes, i.e. on a
    measurable fraction of the surface it is then scored on.  A relaxed scan
    trains on geometries that are **not grid nodes**, so its overlap is zero
    by construction.
    """
    nodes = scan_node_set(gt, slice_at)
    n_usable = int(np.sum(gt.mask()))
    return {
        "n_usable_nodes": n_usable,
        "fixed_slice_training_nodes": int(len(nodes)),
        "fixed_slice_training_fraction": float(len(nodes) / max(1, n_usable)),
        "relaxed_training_nodes": 0,
        "relaxed_training_fraction": 0.0,
        "note": "a relaxed 1-D scan's points are off-grid, so none of them is "
                "in the evaluation set; a fixed slice's are all in it",
    }


# --------------------------------------------------------------------------
# the comparison
# --------------------------------------------------------------------------


def _require_same_e_mm(tag: str, scans: Dict[str, Any], e_mm_field: str) -> None:
    """A scan file and the grid field must be on the same ``E_MM``.

    The separate fit is referenced to the scans' own ``E_MM`` and then scored
    on the grid's; if the two zero different torsion sets the fitted series
    absorbs the difference and the comparison measures two force fields
    instead of two sampling strategies.  ~0.1 kcal/mol on 1-butanol, which is
    the size of the effect being measured, so this raises.
    """
    want = E_MM_ZEROING.get(e_mm_field, "unknown")
    got = str(scans.get("mm_settings", {}).get("zeroing", "unknown"))
    if got != want:
        raise ValueError(
            f"the {tag} file was generated with zeroing={got!r} but the grid "
            f"is being scored on {e_mm_field!r} ({want} zeroing). Regenerate "
            f"the scans with `--zeroing {want} --e-mm-field {e_mm_field}`."
        )


def compare(
    name: str,
    scans: Dict[str, Any],
    design_modes: Sequence[str] = ("nominal", "shared"),
    draws: int = 20,
    angle_source: str = "mm",
    root: Optional[str] = None,
    all_slices: bool = True,
    max_slices: int = 400,
    slice_seed: int = 1234,
    chain_scans: Optional[Dict[str, Any]] = None,
    e_mm_field: str = DEFAULT_E_MM_FIELD,
) -> Dict[str, Any]:
    gt = load_grid(name, root=root, e_mm_field=e_mm_field)
    for tag, src in (("scan", scans), ("chain", chain_scans)):
        if src is None:
            continue
        if int(src["d"]) != int(gt.d):
            raise ValueError(
                f"{tag} file is d={src['d']} but grid {name} is d={gt.d}"
            )
        _require_same_e_mm(tag, src, e_mm_field)
    target = np.asarray(gt.target, dtype=float)
    nodes_per_dim = sorted(set(np.round(target[:, 0], 6)))
    usable = np.flatnonzero(gt.mask())
    min_slice = minimum_slice(gt)
    n_starts = int(scans["n_starts"])

    out: Dict[str, Any] = {
        "molecule": name,
        "d": int(gt.d),
        "grid": grid_identity(name, root, e_mm_field),
        "e_mm_field": e_mm_field,
        "e_mm_zeroing": E_MM_ZEROING.get(e_mm_field, "unknown"),
        "scan_grid": scans.get("grid"),
        "env": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "grid_step_deg": float(gt.step_deg),
        "n_grid_nodes": int(gt.n_points),
        "n_usable_nodes": int(np.sum(gt.mask())),
        "nodes_per_dimension": len(nodes_per_dim),
        "rmse_gaff2_baseline": float(gt.gaff2_baseline_rmse()),
        "minimum_slice": min_slice,
        "scan_slice_origin": list(scans["slice_origin"]),
        "slice_origin_matches_minimum": bool(
            np.allclose(np.asarray(min_slice), np.asarray(scans["slice_origin"]),
                        atol=1e-6)
        ),
        "angle_source": angle_source,
        "draws": int(draws),
        "n_starts_in_scans": n_starts,
        "relaxed_scan_points": int(sum(
            len(v) for v in points_from_scans(scans).values()
        )),
        "relaxed_scan_reference_calls": int(scans["n_points"]),
        "training_overlap": training_overlap(gt, scans, min_slice),
        "design_modes": {},
    }

    for dm in design_modes:
        blocks = angle_blocks(gt, dm, angle_source)
        rec: Dict[str, Any] = {}

        with _quiet():
            full = fit_grid(gt, gt.as_points(), None, dm, angle_source)
        rec["rmse_full_grid_joint_fit"] = score(gt, full.parameter_sets, blocks)

        # ---- separate, fixed slice (the published method) ---------------
        with _quiet():
            sep = separate_fit(gt, min_slice, dm, angle_source)
        sep_nodes = scan_node_set(gt, min_slice)
        budget = int(len(sep_nodes))
        rec["budget_nodes"] = budget
        rec["separate_fixed_slice"] = {
            "rmse_full": score(gt, sep["parameter_sets"], blocks),
            "rmse_heldout": score(gt, sep["parameter_sets"], blocks,
                                  exclude=sep_nodes),
            "n_training_nodes": budget,
            "n_training_nodes_excluded": int(len(sep_nodes)),
            "n_reference_calls": budget,
            "n_terms": int(sum(len(p.terms)
                               for p in sep["parameter_sets"].values())),
            "contested_keys": sep["contested_keys"],
            "per_scan_train_rmse": sep["per_scan_train_rmse"],
            "gaff2_on_heldout": _baseline(gt, exclude=sep_nodes),
        }

        # ---- separate, relaxed scans (the honest comparator) ------------
        # three start-selection rules, because which one is "fair" is itself
        # a judgement: the global-minimum rule matches a multi-start grid but
        # can put consecutive scan points in different basins, the in-basin
        # rule is what a warm-started scan does, and single-start isolates
        # the effect of multi-starting at all.  The best of the three is the
        # number the joint fit has to beat.
        rec["separate_relaxed"] = {}
        variants = [
            (scans, "lowest_e_ref", n_starts, f"multistart_{n_starts}"),
            (scans, "in_basin", n_starts, f"in_basin_{n_starts}"),
            (scans, "first", 1, "singlestart"),
        ]
        if chain_scans is not None:
            # v1's own protocol: a sequential warm-start chain, one start
            variants.append((chain_scans, "first", 1, "v1_warm_start_chain"))
        for src, rule, starts, tag in variants:
            srel = separate_fit_relaxed(
                gt, src, dm, angle_source, rule=rule, max_starts=starts,
            )
            rec["separate_relaxed"][tag] = {
                "rmse_full": score(gt, srel["parameter_sets"], blocks),
                # off-grid training points: the full-surface score IS held out
                "rmse_heldout": score(gt, srel["parameter_sets"], blocks),
                "n_training_points": srel["n_scan_points_total"],
                "n_reference_calls": int(
                    srel["n_scan_points_total"] * (starts or 1)
                ),
                "n_terms": srel["n_terms"],
                "per_scan_train_rmse": srel["per_scan_train_rmse"],
                "contested_keys": srel["contested_keys"],
                "start_rule": rule,
                "max_starts": starts,
            }

        # the separate approach AT ITS BEST: best of every relaxed variant
        # and the fixed slice, per scoring.  This is the honest bar.
        cands = {f"relaxed_{k}": v for k, v in rec["separate_relaxed"].items()}
        cands["fixed_slice"] = rec["separate_fixed_slice"]
        rec["separate_best"] = {}
        for scoring in ("rmse_full", "rmse_heldout"):
            tag = min(cands, key=lambda k: float(cands[k][scoring]))
            rec["separate_best"][scoring] = {
                "method": tag, "rmse": float(cands[tag][scoring]),
            }

        # ---- separate, fixed slice, over every slice position -----------
        if all_slices:
            rmses_full, rmses_held = [], []
            combos = list(itertools.product(nodes_per_dim, repeat=gt.d))
            exhaustive = len(combos) <= max_slices
            if not exhaustive:
                sel = np.random.default_rng(slice_seed).choice(
                    len(combos), size=max_slices, replace=False
                )
                combos = [combos[i] for i in sorted(sel)]
            for combo in combos:
                with _quiet():
                    s = separate_fit(gt, list(combo), dm, angle_source)
                if not s["parameter_sets"]:
                    continue
                nodes = scan_node_set(gt, list(combo))
                rmses_full.append(score(gt, s["parameter_sets"], blocks))
                rmses_held.append(
                    score(gt, s["parameter_sets"], blocks, exclude=nodes)
                )
            af = np.array(rmses_full, dtype=float)
            ah = np.array(rmses_held, dtype=float)
            gaff = out["rmse_gaff2_baseline"]
            rec["separate_fixed_slice_over_all_slices"] = {
                "exhaustive": bool(exhaustive),
                "n_slices": int(af.size),
                "slice_sample_seed": int(slice_seed),
                "full": {
                    "mean": float(np.mean(af)), "sd": float(np.std(af)),
                    "median": float(np.median(af)), "best": float(np.min(af)),
                    "worst": float(np.max(af)),
                    "p90": float(np.percentile(af, 90)),
                    "frac_beating_gaff2": float(np.mean(af < gaff)),
                },
                "heldout": {
                    "mean": float(np.mean(ah)), "sd": float(np.std(ah)),
                    "median": float(np.median(ah)), "best": float(np.min(ah)),
                    "worst": float(np.max(ah)),
                    "p90": float(np.percentile(ah, 90)),
                    "frac_beating_gaff2": float(np.mean(ah < gaff)),
                },
            }

        # ---- joint, at two budgets --------------------------------------
        allp = gt.as_points()
        rec["joint"] = {}
        budgets = {
            "equal_points": budget,
            "equal_reference_calls": min(budget * n_starts, int(usable.size)),
        }
        for tag, nb in budgets.items():
            full_scores, held_scores = [], []
            for seed in range(draws):
                pick = np.random.default_rng(seed).choice(
                    usable, size=min(nb, usable.size), replace=False
                )
                pick = np.sort(pick)
                with _quiet():
                    res = fit_grid(gt, [allp[i] for i in pick], None, dm,
                                   angle_source)
                full_scores.append(score(gt, res.parameter_sets, blocks))
                held_scores.append(
                    score(gt, res.parameter_sets, blocks, exclude=pick)
                )
            af = np.array(full_scores, dtype=float)
            ah = np.array(held_scores, dtype=float)
            entry: Dict[str, Any] = {
                "n_points": int(nb),
                "n_reference_calls": int(nb * n_starts),
                "full": {
                    "mean": float(np.mean(af)), "sd": float(np.std(af)),
                    "median": float(np.median(af)), "best": float(np.min(af)),
                    "worst": float(np.max(af)),
                    "frac_beating_gaff2": float(
                        np.mean(af < out["rmse_gaff2_baseline"])
                    ),
                    "values": [float(x) for x in af],
                },
                "heldout": {
                    "mean": float(np.mean(ah)), "sd": float(np.std(ah)),
                    "median": float(np.median(ah)), "best": float(np.min(ah)),
                    "worst": float(np.max(ah)),
                    "frac_beating_gaff2": float(
                        np.mean(ah < out["rmse_gaff2_baseline"])
                    ),
                    "values": [float(x) for x in ah],
                },
            }
            # head-to-head fractions, like for like on each scoring
            for scoring, arr in (("full", af), ("heldout", ah)):
                entry[scoring]["frac_beating_separate_fixed_slice"] = float(
                    np.mean(arr < rec["separate_fixed_slice"][f"rmse_{scoring}"])
                )
                for stag, sval in rec["separate_relaxed"].items():
                    entry[scoring][f"frac_beating_separate_relaxed_{stag}"] = (
                        float(np.mean(arr < sval[f"rmse_{scoring}"]))
                    )
                best = rec["separate_best"][f"rmse_{scoring}"]
                entry[scoring]["frac_beating_separate_best"] = float(
                    np.mean(arr < best["rmse"])
                )
                entry[scoring]["gap_vs_separate_best"] = float(
                    best["rmse"] - float(np.median(arr))
                )
                entry[scoring]["separate_best_method"] = best["method"]
            rec["joint"][tag] = entry

        out["design_modes"][dm] = rec
    return out


def report(res: Dict[str, Any]) -> str:
    lines = [
        f"Joint vs separate, FAIR: {res['molecule']} (d={res['d']}, "
        f"{res['n_grid_nodes']} nodes at {res['grid_step_deg']:g} deg, "
        f"{res['n_usable_nodes']} usable)",
        f"  grid sha256          : {res['grid']['sha256'][:16]}...",
        f"  geometry / E_MM      : {res['grid'].get('geometry_strategy')} / "
        f"{res['e_mm_field']} ({res['e_mm_zeroing']} zeroing)",
        f"  GAFF2 baseline RMSE  : {res['rmse_gaff2_baseline']:.4f} kcal/mol",
        f"  slice / scan origin  : {res['minimum_slice']} "
        f"(global ANI-2x minimum; scans agree: "
        f"{res['slice_origin_matches_minimum']})",
        f"  relaxed scan points  : {res['relaxed_scan_points']} distinct "
        f"({res['relaxed_scan_reference_calls']} reference optimizations at "
        f"{res['n_starts_in_scans']} starts)",
        f"  training overlap     : fixed slice "
        f"{res['training_overlap']['fixed_slice_training_nodes']} of "
        f"{res['training_overlap']['n_usable_nodes']} evaluation nodes "
        f"({res['training_overlap']['fixed_slice_training_fraction']:.1%}); "
        f"relaxed 0 (off-grid)",
    ]
    for dm, r in res["design_modes"].items():
        lines += [
            f"\n  === design_mode = {dm} ===",
            f"  full-grid joint fit (the floor)        : "
            f"{r['rmse_full_grid_joint_fit']:.4f}",
            f"  equal-point budget                    : {r['budget_nodes']} points",
            "",
            "  method                                      rmse_full  rmse_heldout",
        ]
        s = r["separate_fixed_slice"]
        lines.append(
            f"  separate, FIXED slice (published)           "
            f"{s['rmse_full']:9.4f}  {s['rmse_heldout']:12.4f}"
        )
        for tag, v in r["separate_relaxed"].items():
            lines.append(
                f"  separate, RELAXED scans ({tag:16s})  "
                f"{v['rmse_full']:9.4f}  {v['rmse_heldout']:12.4f}"
            )
        for tag, j in r["joint"].items():
            lines.append(
                f"  joint, {tag:16s} ({j['n_points']:3d} pts) median  "
                f"{j['full']['median']:9.4f}  {j['heldout']['median']:12.4f}"
            )
        if "separate_fixed_slice_over_all_slices" in r:
            a = r["separate_fixed_slice_over_all_slices"]
            tagx = "all" if a["exhaustive"] else "a sample of"
            lines.append(
                f"  separate, FIXED, over {tagx} {a['n_slices']} slices: "
                f"median {a['full']['median']:.4f} (full) / "
                f"{a['heldout']['median']:.4f} (heldout), "
                f"beats GAFF2 {a['full']['frac_beating_gaff2']:.0%} / "
                f"{a['heldout']['frac_beating_gaff2']:.0%}"
            )
        lines.append("")
        for tag, j in r["joint"].items():
            for scoring in ("full", "heldout"):
                lines.append(
                    f"  joint {tag} ({scoring}): beats fixed-slice "
                    f"{j[scoring]['frac_beating_separate_fixed_slice']:.0%}, "
                    + ", ".join(
                        f"beats relaxed {k.split('separate_relaxed_')[-1]} "
                        f"{v:.0%}"
                        for k, v in j[scoring].items()
                        if k.startswith("frac_beating_separate_relaxed_")
                    )
                )
        jm = r["joint"]["equal_points"]["heldout"]["median"]
        best = r["separate_best"]["rmse_heldout"]
        gap = best["rmse"] - jm
        lines.append(
            f"  --> separate AT ITS BEST (held out) is {best['method']} at "
            f"{best['rmse']:.4f}; joint median {jm:.4f}, gap {gap:+.4f} "
            f"kcal/mol ({'joint better' if gap > 0 else 'SEPARATE better'}), "
            f"joint wins "
            f"{r['joint']['equal_points']['heldout']['frac_beating_separate_best']:.0%}"
            " of draws"
        )
        gapf = r["separate_fixed_slice"]["rmse_heldout"] - jm
        lines.append(
            f"  --> joint minus FIXED-slice separate (held out)           : "
            f"{gapf:+.4f} kcal/mol "
            f"({'joint better' if gapf > 0 else 'SEPARATE better'})"
        )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--scans", required=True,
                    help="relaxed_scans.py JSON for the same molecule")
    ap.add_argument("--v1-chain-scans", default=None,
                    help="relaxed_scans.py --v1-chain JSON, added as a fourth "
                         "relaxed variant (v1's own protocol)")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--design-modes", default="nominal,shared")
    ap.add_argument("--angle-source", default="mm")
    ap.add_argument("--no-all-slices", action="store_true")
    ap.add_argument("--max-slices", type=int, default=400)
    ap.add_argument("--root", default=None,
                    help="directory holding <name>_grid.npz; with "
                         "--e-mm-field, the only knobs that select the "
                         "evaluation surface")
    ap.add_argument("--e-mm-field", default=DEFAULT_E_MM_FIELD,
                    help="the grid's E_MM array to score against; must match "
                         "the zeroing the scan files were generated with")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.ERROR)
    with open(args.scans) as fh:
        scans = json.load(fh)
    chain = None
    if args.v1_chain_scans:
        with open(args.v1_chain_scans) as fh:
            chain = json.load(fh)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare(
            args.molecule, scans, chain_scans=chain,
            design_modes=tuple(
                m.strip() for m in args.design_modes.split(",") if m.strip()
            ),
            draws=args.draws,
            angle_source=args.angle_source,
            root=args.root,
            e_mm_field=args.e_mm_field,
            all_slices=not args.no_all_slices,
            max_slices=args.max_slices,
        )
    res["scans_file"] = os.path.relpath(os.path.abspath(args.scans), REPO)
    if args.v1_chain_scans:
        res["v1_chain_scans_file"] = os.path.relpath(
            os.path.abspath(args.v1_chain_scans), REPO
        )
    res["command"] = " ".join(
        [os.path.relpath(os.path.abspath(__file__), REPO)] + list(sys.argv[1:])
    )
    print(report(res))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
