#!/usr/bin/env python
"""The acetanilide floor *sensitivities*, re-measured at the new definition.

    python benchmarks/validation/floor_dependents.py

Two published numbers are sensitivities **of the floor**, so both sides of each
of them moved when the floor became the basis minimum on 2026-12-06 (DESIGN
3.2a):

* ``mirror_repair.fit_effect`` -- what correcting the reference by reflection
  does to the floor.  This is where "correcting the 30 deg reference makes its
  ``shared`` floor **worse**" comes from.
* ``check_grid.mirror_pairs`` -- the ``floor_without_defective_*`` fields, i.e.
  what dropping the mirror-discordant nodes does to the floor.  This is where
  "the 30 deg floor is basis-limited, the 24 deg floor is reference-limited"
  comes from.

Both are computed here by calling the shipped functions, unchanged, so the
numbers are the functions' own output and not a re-derivation.  They are
**not** written back into ``reports/data/unseen_grid_checks.json``: that file
also carries the branch-gap distribution read out of the item 7 ``fit`` stores,
which are not in the repository, so it cannot be regenerated here.  Its
``floors`` and ``floor_without_defective_*`` fields are therefore **pre-change
(greedy) measurements** and are labelled as such in ``check_grid.py``; this
file is where the current-definition values live.

Measured (2026-12-06, ``--permutations`` is not relevant: no model selection is
involved and every number below is row-order invariant by construction):

====================  ===================  ===================  =============
grid                  shared floor         after reflection     drop-defective
====================  ===================  ===================  =============
acetanilide 30/4      0.7806 -> 0.6591     0.8688 -> 0.6690     0.8235 -> 0.6539
acetanilide24 24/4    0.8484 -> 0.7979     0.5716 -> 0.5195     0.5362 -> 0.5113
acetanilide24s8 24/8  0.5807 -> 0.5355     0.5593 -> 0.5142     0.5325 -> 0.5097
====================  ===================  ===================  =============

**One published claim gets much weaker and one is unchanged.**  The reflection
repair still makes the 30 deg floor *worse* -- the sign survives -- but by
**+0.0099 instead of +0.0882**, a factor of nine, because the two lucky nodes
were flattering the *greedy subset* far more than they flatter the full basis.
The basis-limited/reference-limited split is unchanged in substance and
slightly sharper: dropping the defective nodes moves the 30 deg floor by
**-0.8%** (it was +5%) against the 24 deg grid's **-36%**.

Writes ``reports/data/floor_dependents.json`` and changes nothing else.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import warnings
from typing import Any, Dict, Optional, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: the three acetanilide grids whose floor sensitivities the reports quote
GRIDS = ("acetanilide", "acetanilide24", "acetanilide24s8")

#: the fields of ``mirror_pairs`` this file exists to re-measure
KEEP = ("tol_kcal", "n_pairs", "n_discordant_pairs", "n_defective_nodes")

__all__ = ["dependents_for", "main", "GRIDS"]


def dependents_for(name: str, root: Optional[str] = None) -> Dict[str, Any]:
    """``fit_effect`` and the ``floor_without_defective_*`` fields for one grid."""
    from benchmarks.ground_truth.mirror_repair import fit_effect
    from benchmarks.unseen import check_grid
    from benchmarks.unseen.molecules import UNSEEN_DIR

    root = root or UNSEEN_DIR
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        effect = fit_effect(name, root)
        mp = check_grid.mirror_pairs(name, root)
    pairs = {k: v for k, v in mp.items()
             if k in KEEP or "floor_without_defective" in k}
    floor = float(effect["before"]["shared_consistent_rmse"])
    if int(pairs.get("n_defective_nodes", 0)) == 0:
        # Since the fourth floor change (2026-12-10) no acetanilide grid has a
        # mirror-defective node, and ``mirror_pairs`` records no
        # ``floor_without_defective_*``: dropping no node leaves the fit
        # unchanged, so the floor without them IS the floor.
        pairs["floor_without_defective_gaff"] = floor
        pairs["floor_without_defective_note"] = (
            "no mirror-defective node: nothing was dropped, so this is the "
            "floor itself")
    drop = float(pairs["floor_without_defective_gaff"])
    repaired = float(effect["after"]["shared_consistent_rmse"])
    return {
        "molecule": name,
        "floor_shared": floor,
        "floor_nominal": float(effect["before"]["nominal_rmse"]),
        "gaff2_baseline": float(effect["before"]["gaff2_baseline_rmse"]),
        "reflection_repair": effect,
        "repaired_minus_floor": repaired - floor,
        "mirror_pairs": pairs,
        "drop_defective_minus_floor": drop - floor,
        "drop_defective_relative": (drop - floor) / floor if floor else None,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=list(GRIDS) + ["all"])
    ap.add_argument(
        "--json",
        default=os.path.join(REPO, "reports", "data", "floor_dependents.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)

    names = GRIDS if args.molecule == "all" else [args.molecule]
    out: Dict[str, Any] = {}
    print(f'{"grid":18s} {"floor":>8s} {"repaired":>9s} {"delta":>8s} '
          f'{"drop-defective":>15s} {"relative":>9s}')
    for name in names:
        rec = dependents_for(name)
        out[name] = rec
        print(
            f'{name:18s} {rec["floor_shared"]:8.4f} '
            f'{rec["reflection_repair"]["after"]["shared_consistent_rmse"]:9.4f} '
            f'{rec["repaired_minus_floor"]:+8.4f} '
            f'{rec["mirror_pairs"]["floor_without_defective_gaff"]:15.4f} '
            f'{100.0 * (rec["drop_defective_relative"] or 0.0):+8.1f}%'
        )
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(
                {"generated_by": "benchmarks/validation/floor_dependents.py",
                 "floor_definition": "basis minimum (term_search='none'), "
                                     "gtfit.FLOOR_SETTINGS_OVERRIDES",
                 "grids": out}, fh, indent=2, default=str,
            )
        print(f"\nwrote {os.path.relpath(args.json, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
