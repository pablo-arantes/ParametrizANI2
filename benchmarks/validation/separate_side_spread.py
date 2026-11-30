#!/usr/bin/env python
"""The separate side's own uncertainty, which was never quoted (audit E F4).

    python benchmarks/validation/separate_side_spread.py --molecule all

**The gap this closes.** Every joint-vs-separate "win rate" in the project
compares **20 joint draws against a single separate realization**.  The joint
side therefore carries an error bar and the separate side does not — and the
auditor's point is that the separate side's uncertainty is the **dominant**
one: over four equally legitimate ETKDG starts the single-start separate
protocol spans 0.524-0.864 on butanol and 2.138-3.281 on ccssco, against a
bootstrap SE of 0.0088 for the joint median.

A gap of +0.0195 "against a draw SD of 0.047" is therefore being read against
the wrong quantity.

**What this measures.** The committed relaxed scans record every start
(`records[*]["start"]`), so the single-start separate protocol can be rebuilt
from **each** start in turn and its start-to-start spread measured directly,
with no new chemistry.  That spread is the error bar the comparison needs.

It writes ``reports/data/separate_side_spread.json`` and changes nothing else.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

logger = logging.getLogger("separate_side_spread")

__all__ = ["spread_for", "main"]


def _scans_for_start(scans: Dict[str, Any], start: int) -> Dict[str, Any]:
    """A copy of ``scans`` holding only the records of one start, renumbered.

    ``separate_fit_relaxed(..., rule="first", max_starts=1)`` takes the lowest
    ``start`` index present, so renumbering the kept records to 0 is what
    makes it select the start we asked for.
    """
    out = dict(scans)
    kept = [
        dict(r, start=0) for r in scans["records"]
        if int(r.get("start", 0)) == int(start)
    ]
    out["records"] = kept
    return out


def spread_for(
    name: str,
    scans_path: str,
    design_modes: Sequence[str] = ("nominal", "shared"),
    root: Optional[str] = None,
) -> Dict[str, Any]:
    """Single-start separate RMSE for every start, per design mode."""
    from benchmarks.validation.joint_vs_separate_relaxed import (
        separate_fit_relaxed,
    )
    from benchmarks.validation.linearity import load_grid

    with open(scans_path) as fh:
        scans = json.load(fh)
    starts = sorted({int(r.get("start", 0)) for r in scans["records"]})

    out: Dict[str, Any] = {
        "molecule": name,
        "scans_file": os.path.relpath(scans_path, REPO),
        "n_starts_in_scans": len(starts),
        "starts": starts,
        "design_modes": {},
    }
    from benchmarks.validation.joint_vs_separate_relaxed import score
    from benchmarks.validation.linearity import angle_blocks

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gt = load_grid(name, root=root)

    for mode in design_modes:
        values: List[float] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            blocks = angle_blocks(gt, mode, "mm")
            for s in starts:
                sub = _scans_for_start(scans, s)
                fit = separate_fit_relaxed(
                    gt, sub, mode, "mm", rule="first", max_starts=1
                )
                values.append(
                    float(score(gt, fit["parameter_sets"], blocks))
                )
        arr = np.asarray(values, dtype=float)
        out["design_modes"][mode] = {
            "per_start_rmse": [float(v) for v in arr],
            "min": float(arr.min()),
            "max": float(arr.max()),
            "spread": float(arr.max() - arr.min()),
            "mean": float(arr.mean()),
            "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        }
        logger.info("%s/%s: spread %.4f over %d starts",
                    name, mode, arr.max() - arr.min(), arr.size)
    out["note"] = (
        "Each value is the single-start separate protocol rebuilt from one "
        "ETKDG start of the committed relaxed scans, scored on the same "
        "surface the published comparison uses. The spread is the error bar "
        "the separate side never carried; every published joint win rate "
        "compares 20 joint draws against ONE of these numbers."
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all",
                    choices=["butanol", "ccssco", "all"])
    ap.add_argument("--root", default=None)
    ap.add_argument(
        "--json",
        default=os.path.join(
            REPO, "reports", "data", "separate_side_spread.json"
        ),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    names = ["butanol", "ccssco"] if args.molecule == "all" else [args.molecule]
    out: Dict[str, Any] = {}
    for name in names:
        scans = os.path.join(
            REPO, "reports", "data", f"relaxed_scans_{name}.json"
        )
        if not os.path.isfile(scans):
            print(f"{name}: no relaxed scans on disk, skipping")
            continue
        out[name] = spread_for(name, scans, root=args.root)

    print()
    print(f'{"molecule":10s} {"mode":8s} {"per-start RMSE":>34s} {"spread":>8s} {"sd":>7s}')
    for name, rec in out.items():
        for mode, m in rec["design_modes"].items():
            vals = " ".join(f"{v:.3f}" for v in m["per_start_rmse"])
            print(f'{name:10s} {mode:8s} {vals:>34s} {m["spread"]:8.4f} {m["sd"]:7.4f}')
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(
                {"generated_by":
                 "benchmarks/validation/separate_side_spread.py",
                 "molecules": out}, fh, indent=2, default=str,
            )
        print(f"\nwrote {os.path.relpath(args.json, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
