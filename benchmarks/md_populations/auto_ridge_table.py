#!/usr/bin/env python
"""Archive the auto-ridge table (SUMMARY 0 / DESIGN 3.8b) cell by cell.

    OMP_NUM_THREADS=1 python benchmarks/md_populations/auto_ridge_table.py

``reports/data/auto_ridge_table.json`` exists so that every cell of the table
has data behind it (audit M 5.1).  It was first archived, and re-archived at
A-P1, by hand from :mod:`benchmarks.md_populations.forcefield`'s fits; this is
the same arithmetic as a script, so the next regeneration is a command rather
than a reconstruction.  Each cell is the fit the committed export of that leg
is written from:

``gaff2_baseline_rmse``
    ``GroundTruth.gaff2_baseline_rmse()`` of the type-level grid;
``nominal_export_rmse``
    :func:`forcefield.nominal_fit` (``nominal``, greedy) -- the
    ``<m>_fitted_nominal.frcmod`` leg;
``shared_ridged_rmse``, ``ridge_used``, ``cancellation_ratio_ridged``, ``max_abs_pk_ridged``
    :func:`forcefield.ridged_fit` (``shared`` + ``ridge_auto``) -- the
    ``<m>_fitted_ridge.frcmod`` leg;
``shared_raw_rmse``, ``cancellation_ratio_raw``
    :func:`forcefield.reference_fit` (``shared``, greedy, no ridge) -- the
    ``<m>_fitted.frcmod`` leg.

Least squares only; seconds.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DATA = os.path.join(REPO, "reports", "data", "auto_ridge_table.json")
MOLECULES = ("butane", "butanol", "ccssco")


def row(name: str) -> Dict[str, Any]:
    from benchmarks.md_populations import forcefield as ff

    gt, _sys, raw, raw_rmse = ff.reference_fit(name)
    _gt, _s, ridged, ridged_rmse = ff.ridged_fit(name)
    _g, _t, _nom, nom_rmse = ff.nominal_fit(name)
    return {
        "gaff2_baseline_rmse": float(gt.gaff2_baseline_rmse()),
        "nominal_export_rmse": float(nom_rmse),
        "shared_ridged_rmse": float(ridged_rmse),
        "ridge_used": float(ridged.ridge_used),
        "cancellation_ratio_ridged": float(ridged.cancellation_ratio),
        "max_abs_pk_ridged": float(ridged.max_abs_pk),
        "shared_raw_rmse": float(raw_rmse),
        "cancellation_ratio_raw": float(raw.cancellation_ratio),
    }


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default=DATA)
    ap.add_argument("--note", default=None,
                    help="replaces the file's 'note' (default: keep it)")
    args = ap.parse_args(argv)

    previous: Dict[str, Any] = {}
    if os.path.exists(args.json):
        with open(args.json) as fh:
            previous = json.load(fh)
    out = {
        "generated_by": "benchmarks/md_populations/auto_ridge_table.py",
        "what": previous.get(
            "what",
            "the auto-ridge table of SUMMARY section 0 / DESIGN section 3.8b, "
            "archived so every cell has data behind it (audit M 5.1)",
        ),
        "note": args.note if args.note is not None else previous.get("note", ""),
        "molecules": {m: row(m) for m in MOLECULES},
    }
    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=1)
        fh.write("\n")
    for m, r in out["molecules"].items():
        # %.4g, not round(v, 4): a ridge of 1e-5 must not print as 0.0
        print(m, {k: float(f"{v:.4g}") for k, v in r.items()})
    print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
