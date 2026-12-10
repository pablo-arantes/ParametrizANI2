#!/usr/bin/env python
"""Pre-audit item 8's "achievable floor" table, re-measured on the current
grids (final re-measurement, 2026-12-10/11).

    caffeinate -i env OMP_NUM_THREADS=1 python \\
        benchmarks/validation/cvtol_floors_current.py \\
        --molecule butane,butanol,ccssco,acetanilide,glycol

Writes ``reports/data/remeasure_cvtol_floors.json``.

``reports/changes/item8_defaults.md`` (b) decided ``cv_tol`` partly on the
full-grid consistent ``shared`` fit at each tolerance: "``cv_tol = 0.01``
costs +0.356 on acetanilide and +0.054 on glycol".  That table was measured
on the grids of 2026-11-24, before ``ridge_auto``, under the positional folds
and at ``random_state = 0``.

This script fits the same design (``defaults_study.Scorer``: type-level
``E_MM``, the type-level instance list, geometries attached) on every usable
node with the **shipped** settings, ``FitSettings(cv_tol=t, random_state=r)``
for ``t`` in {1e-4, 0.01, 0.05} and ``r`` = 0..4, and records the basis
minimum beside it.  Nothing else is varied.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

CV_TOLS = (1e-4, 0.01, 0.05)
RANDOM_STATES = (0, 1, 2, 3, 4)
DEFAULT_OUT = os.path.join(REPO, "reports", "data", "remeasure_cvtol_floors.json")


def measure(name: str) -> dict:
    from benchmarks.validation import defaults_study as ds
    from benchmarks.validation import gtfit
    from benchmarks.validation.linearity import grid_identity
    from parametrizani2.types import FitSettings

    sc = ds.Scorer(name)
    gt, si = sc.gt, sc.sysinfo
    t0 = time.time()
    _r, basis_min = gtfit.consistent_full_grid_fit(gt, si)
    row = {"basis_minimum": float(basis_min), "gaff2": float(sc.gaff2), "shipped": {}}
    for tol in CV_TOLS:
        vals, terms, ridge = [], [], []
        for rs in RANDOM_STATES:
            res, v = gtfit.consistent_full_grid_fit(
                gt, si, settings=FitSettings(cv_tol=tol, random_state=rs))
            vals.append(float(v))
            terms.append(int(sum(len(p.terms) for p in res.parameter_sets.values())))
            ridge.append(float(getattr(res, "ridge_used", 0.0) or 0.0))
        row["shipped"][f"{tol:g}"] = {
            "rmse_by_random_state": vals,
            "n_terms_by_random_state": terms,
            "ridge_by_random_state": ridge,
            "rmse_median": float(np.median(vals)),
            "rmse_min": float(np.min(vals)),
            "rmse_max": float(np.max(vals)),
        }
    row["grid"] = grid_identity(name, root=ds.root_for(name))
    row["wall_s"] = time.time() - t0
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butane,butanol,ccssco,acetanilide,glycol")
    ap.add_argument("--json", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    logging.disable(logging.WARNING)
    out = {
        "generated_by": "benchmarks/validation/cvtol_floors_current.py",
        "command": " ".join([os.path.relpath(os.path.abspath(__file__), REPO)]
                            + list(sys.argv[1:] if argv is None else argv)),
        "design": "defaults_study.Scorer: type-level E_MM, type-level instance "
                  "list, geometries attached; consistent_full_grid_fit",
        "settings": "FitSettings(cv_tol=t, random_state=r): greedy, ridge_auto "
                    "on, keyed folds; basis minimum = FLOOR_SETTINGS_OVERRIDES",
        "env": {"python": platform.python_version(), "numpy": np.__version__,
                "platform": platform.platform()},
        "molecules": {},
    }
    for name in [m.strip() for m in args.molecule.split(",") if m.strip()]:
        row = measure(name)
        out["molecules"][name] = row
        s = row["shipped"]
        print(f"{name}: basis min {row['basis_minimum']:.4f}; shipped median "
              + ", ".join(f"cv_tol {k} {v['rmse_median']:.4f} "
                          f"[{v['rmse_min']:.4f}-{v['rmse_max']:.4f}] "
                          f"terms {min(v['n_terms_by_random_state'])}-"
                          f"{max(v['n_terms_by_random_state'])}"
                          for k, v in s.items())
              + f" ({row['wall_s']:.0f} s)", flush=True)
    with open(args.json, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {os.path.relpath(args.json, REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
