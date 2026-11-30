"""A2b: coefficient-level agreement between my independent fitter and the
package's `fitting.fit`, like-for-like (package ridge_auto=False).

Writes audit/data/A2b_coefficients.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from A_mylib import Grid, make_problem, score_full_grid          # noqa: E402
from A2_collinearity_ridge import package_consistent_fit          # noqa: E402

MOLS = [("butane", False), ("butanol", False), ("ccssco", False),
        ("acetanilide", True), ("glycol", True)]


def main():
    out = {}
    for name, unseen in MOLS:
        gt = Grid(name, zeroing="type", unseen=unseen)
        pc, _ = make_problem(gt, "consistent")
        mine = pc.fit()
        rmse_mine = score_full_grid(gt, pc, mine)
        for tag, kw in (("unregularised", dict(ridge_auto=False)),
                        ("ridge_auto", dict())):
            res, rmse_pkg, _w, _g, _b = package_consistent_fit(name, unseen, **kw)
            ref = mine
            if tag == "ridge_auto":
                ref = pc.fit(term_sets={k: tuple(v) for k, v in mine["term_sets"].items()},
                             ridge_auto=True)
                rmse_ref = score_full_grid(gt, pc, ref)
            else:
                rmse_ref = rmse_mine
            lab = {l: i for i, l in enumerate(ref["labels"])}
            dco = 0.0
            nmatched = 0
            for i, l in enumerate(res.column_labels):
                if l in lab:
                    nmatched += 1
                    dco = max(dco, abs(float(res.coefficients[i])
                                       - float(ref["coeffs"][lab[l]])))
            theirs = {k: {t.periodicity: (t.pk / t.idivf, t.phase)
                          for t in ps.terms}
                      for k, ps in res.parameter_sets.items()}
            m = ref["params"]
            minep = {k: {n: (pk, ph) for n, pk, ph in v} for k, v in m.items()}
            dpk = dph = 0.0
            same = True
            for k in set(minep) | set(theirs):
                a, b = minep.get(k, {}), theirs.get(k, {})
                if set(a) != set(b):
                    same = False
                    continue
                for n in a:
                    dpk = max(dpk, abs(a[n][0] - b[n][0]))
                    dd = abs(a[n][1] - b[n][1]) % 360.0
                    dph = max(dph, min(dd, 360.0 - dd))
            out.setdefault(name, {})[tag] = {
                "n_columns_matched_by_label": nmatched,
                "n_columns_package": int(res.n_params),
                "max_abs_dcoeff": dco,
                "max_abs_dPK": dpk,
                "max_abs_dPHASE_deg": dph,
                "exported_term_sets_identical": same,
                "rmse_mine": rmse_ref,
                "rmse_package": rmse_pkg,
                "d_rmse": abs(rmse_ref - rmse_pkg),
                "lambda_package": float(res.ridge_used),
                "lambda_mine": ref["ridge_used"],
                "cond_package": float(res.condition_number),
                "cond_mine": ref["cond"],
            }
            print("%-12s %-14s |dc|=%.3g |dPK|=%.3g |dPHASE|=%.3g dRMSE=%.3g "
                  "lam %g/%g cond %.4g/%.4g"
                  % (name, tag, dco, dpk, dph, abs(rmse_ref - rmse_pkg),
                     res.ridge_used, ref["ridge_used"],
                     res.condition_number, ref["cond"]), flush=True)
    path = os.path.join(HERE, "data", "A2b_coefficients.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main()
