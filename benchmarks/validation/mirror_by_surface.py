#!/usr/bin/env python
"""Mirror-symmetry violation of every grid, per surface: ``e_ref``, ``e_mm``, ``delta``.

    OMP_NUM_THREADS=1 python benchmarks/validation/mirror_by_surface.py
    OMP_NUM_THREADS=1 python benchmarks/validation/mirror_by_surface.py --superseded

For a molecule whose driven torsions are all achiral, the target
``(phi_1, ..., phi_d)`` and its mirror ``(-phi_1, ..., -phi_d)`` describe
enantiomeric conformations and must carry the same energy on every surface.
Any difference is an inconsistent branch choice between the two relaxed
scans, so the RMS over mirror pairs is a detector for it (audit finding 2;
``reports/data/mirror_by_surface.json``).  ``delta = e_ref - e_mm`` is the
quantity the fit minimises, so its violation is what bounds what a fit can
resolve (``md_extension.NOISE_FLOORS``).

This is the producer of ``reports/data/mirror_by_surface.json``.  The file was
first written by hand (commit ``b6a7c6d``) with exactly the arithmetic of
``tests/test_reference_noise_floor.py::_mirror_rms``, which this script
reuses: the ``type``-zeroed grid (so ``e_mm`` is the type-level sidecar the
fits read), ordered pairs ``(i, mirror(i))`` with ``i != mirror(i)`` and both
usable, and ``n_above`` counting ordered pairs whose difference exceeds
:data:`ABOVE_KCAL`.

``--superseded`` substitutes the MM side archived in
``benchmarks/ground_truth/superseded/pre_branch_fix/<name>_mm_side.npz``
before the branch-consistency fix (``branch_consistent_emm.py``), so the
committed pre-fix file can be reproduced and the two diffed.  Grids with no
superseded file (butane, glycol) are measured as they are.

No minimisation; a few seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "reports", "data", "mirror_by_surface.json")
UNSEEN = os.path.join(REPO, "benchmarks", "ground_truth", "unseen")
SUPERSEDED = os.path.join(
    REPO, "benchmarks", "ground_truth", "superseded", "pre_branch_fix"
)

#: the grids, in the order the committed file lists them; ``True`` = unseen root
MOLECULES = (
    ("butane", False),
    ("butanol", False),
    ("ccssco", False),
    ("acetanilide", True),
    ("acetanilide24", True),
    ("acetanilide24s8", True),
    ("glycol", True),
)

#: the threshold ``n_above`` counts against (the file's original choice)
ABOVE_KCAL = 0.05


def _load(name: str, unseen: bool, superseded: bool):
    from benchmarks.ground_truth.loader import load_ground_truth

    kw: Dict[str, Any] = {"zeroing": "type"}
    if unseen:
        kw["root"] = UNSEEN
    gt = load_ground_truth(name, **kw)
    e_ref = np.asarray(gt.e_ref, dtype=float)
    e_mm = np.asarray(gt.e_mm, dtype=float)
    mask = np.asarray(gt.mask(), dtype=bool)
    source = "committed"
    path = os.path.join(SUPERSEDED, f"{name}_mm_side.npz")
    if superseded and os.path.exists(path):
        with np.load(path, allow_pickle=True) as z:
            if not np.array_equal(z["point_id"], gt.arrays["point_id"]):
                raise ValueError(f"{name}: superseded file is not in grid order")
            e_mm = np.asarray(z["typelevel_e_mm"], dtype=float)
            # usable exactly as ``loader`` + ``GroundTruth.mask`` decide it for
            # the type-level grid, with the superseded flags in place of the
            # current ones
            mask = (
                np.asarray(z["ok"], dtype=bool)
                & np.asarray(z["typelevel_ok"], dtype=bool)
                & np.isfinite(e_ref) & np.isfinite(e_mm)
            )
        source = os.path.relpath(path, REPO)
    return gt, e_ref, e_mm, mask, source


def mirror_stats(name: str, *, unseen: bool = False,
                 superseded: bool = False) -> Dict[str, Any]:
    gt, e_ref, e_mm, mask, source = _load(name, unseen, superseded)
    target = np.asarray(gt.arrays["target"], dtype=float)
    row = {tuple(np.round(t, 3)): i for i, t in enumerate(target)}
    surfaces = {"e_ref": e_ref, "e_mm": e_mm, "delta": e_ref - e_mm}
    pairs = []
    for i, t in enumerate(target):
        mirror = np.array([((-x + 180.0) % 360.0) - 180.0 for x in t])
        j = row.get(tuple(np.round(mirror, 3)))
        if j is None or j == i or not (mask[i] and mask[j]):
            continue
        pairs.append((i, j))
    out: Dict[str, Any] = {}
    for key, vals in surfaces.items():
        a = np.abs(np.asarray([vals[i] - vals[j] for i, j in pairs], dtype=float))
        out[key] = {
            "rms": float(np.sqrt(np.mean(a ** 2))),
            "max": float(np.max(a)),
            "n_above": int(np.sum(a > ABOVE_KCAL)),
            "n_pairs": int(a.size),
        }
    out["d"] = int(target.shape[1])
    out["n_points"] = int(target.shape[0])
    out["e_mm_source"] = source
    return out


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--superseded", action="store_true",
                    help="use the pre-branch-fix MM side where one is archived")
    ap.add_argument("--json", default=None,
                    help=f"output path (default {os.path.relpath(DATA, REPO)}; "
                         "with --superseded, stdout only unless given)")
    args = ap.parse_args(argv)

    res = {
        name: mirror_stats(name, unseen=unseen, superseded=args.superseded)
        for name, unseen in MOLECULES
    }
    print(f"{'molecule':16s} {'e_ref':>8s} {'e_mm':>8s} {'delta':>8s} "
          f"{'n>0.05':>7s}  e_mm from")
    for name, r in res.items():
        print(f"{name:16s} {r['e_ref']['rms']:8.4f} {r['e_mm']['rms']:8.4f} "
              f"{r['delta']['rms']:8.4f} {r['delta']['n_above']:7d}  "
              f"{r['e_mm_source']}")
    out = args.json or (None if args.superseded else DATA)
    if out:
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)
            fh.write("\n")
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
