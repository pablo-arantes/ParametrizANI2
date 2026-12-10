#!/usr/bin/env python
"""Mirror-symmetry violation of every grid, per surface: ``e_ref``, ``e_mm``, ``delta``.

    OMP_NUM_THREADS=1 python benchmarks/validation/mirror_by_surface.py
    OMP_NUM_THREADS=1 python benchmarks/validation/mirror_by_surface.py --superseded
    OMP_NUM_THREADS=1 python benchmarks/validation/mirror_by_surface.py --state pre_eref_fix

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

``--state`` measures a grid as it was at an earlier state, rebuilt exactly
from its archives by ``branch_consistent_eref.load_superseded_state``:

``pre_eref_fix``
    ``b38e5f2``: after the MM-side branch fix, before the reference side, the
    MM re-run and ``E_GAFF2`` were made branch-consistent (the fourth floor
    change, ``branch_consistent_eref.py``).
``pre_branch_fix``
    ``2992cff``: before the MM-side branch fix (``branch_consistent_emm.py``).
    ``--superseded`` is the old spelling of this state.

Until the fourth change, ``--superseded`` swapped only the MM side. The
reference side had not moved, so that was the whole state. Since the fourth
change, the pre-fix reference side is swapped back as well, so the state is
still the one the committed pre-fix numbers were measured on. A side with no
archive on a grid did not change on that grid.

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


def _load(name: str, unseen: bool, state: Optional[str]):
    from benchmarks.ground_truth.loader import load_ground_truth

    if state is None:
        kw: Dict[str, Any] = {"zeroing": "type"}
        if unseen:
            kw["root"] = UNSEEN
        gt = load_ground_truth(name, **kw)
        source = "committed"
    else:
        from benchmarks.ground_truth.branch_consistent_eref import (
            load_superseded_state,
            superseded_path,
        )

        gt = load_superseded_state(name, state, zeroing="type")
        # the archive the MM side came from, as the committed records name it
        source = "committed"
        for tag in ((state, "pre_eref_fix") if state == "pre_branch_fix" else (state,)):
            path = superseded_path(name, "mm", tag)
            if os.path.exists(path):
                source = os.path.relpath(path, REPO)
                break
    e_ref = np.asarray(gt.e_ref, dtype=float)
    e_mm = np.asarray(gt.e_mm, dtype=float)
    # usable exactly as ``loader`` + ``GroundTruth.mask`` decide it for the
    # type-level grid
    mask = np.asarray(gt.mask(), dtype=bool)
    return gt, e_ref, e_mm, mask, source


def mirror_stats(name: str, *, unseen: bool = False, superseded: bool = False,
                 state: Optional[str] = None) -> Dict[str, Any]:
    if superseded:
        state = state or "pre_branch_fix"
    gt, e_ref, e_mm, mask, source = _load(name, unseen, state)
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
                    help="the same as --state pre_branch_fix")
    ap.add_argument("--state", default=None, choices=("pre_eref_fix", "pre_branch_fix"),
                    help="measure the grids as they were at an earlier state")
    ap.add_argument("--json", default=None,
                    help=f"output path (default {os.path.relpath(DATA, REPO)}; "
                         "with --superseded, stdout only unless given)")
    args = ap.parse_args(argv)

    state = args.state or ("pre_branch_fix" if args.superseded else None)
    res = {
        name: mirror_stats(name, unseen=unseen, state=state)
        for name, unseen in MOLECULES
    }
    print(f"{'molecule':16s} {'e_ref':>8s} {'e_mm':>8s} {'delta':>8s} "
          f"{'n>0.05':>7s}  e_mm from")
    for name, r in res.items():
        print(f"{name:16s} {r['e_ref']['rms']:8.4f} {r['e_mm']['rms']:8.4f} "
              f"{r['delta']['rms']:8.4f} {r['delta']['n_above']:7d}  "
              f"{r['e_mm_source']}")
    out = args.json or (None if state else DATA)
    if out:
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)
            fh.write("\n")
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
