"""A2: collinearity / cancellation / ridge claims, plus a coefficient-level
cross-check of my independent fitter against the package's own `fitting.fit`.

The package is driven ONLY through its public API (parametrizani2.types /
parametrizani2.fitting); nothing from benchmarks/** or tests/** is imported.

Writes audit/data/A2_collinearity_ridge.json
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)          # so `import parametrizani2` finds the repo

from A_mylib import (Grid, centred_rmse, dihedrals_on_stack, make_problem,
                     instances_type_level, score_full_grid)

from parametrizani2 import fitting as pf                     # noqa: E402
from parametrizani2.types import (DihedralSpec, FitSettings,  # noqa: E402
                                  SamplePoint, TorsionInstance)

MOLS = [("butane", False), ("butanol", False), ("ccssco", False)]


# ---------------------------------------------------------------- package run
def package_consistent_fit(name, unseen=False, **over):
    """`fitting.fit` on the fully consistent shared configuration, built here."""
    g = Grid(name, zeroing="type", unseen=unseen)
    quartets, keys = instances_type_level(g)
    at = g.atom_types
    specs = [
        DihedralSpec(indices=q, atom_types=tuple(at[i] for i in q),
                     name=str(lab))
        for q, lab in zip(g.driven, g.meta["dihedral_labels"])
    ]
    instances = [
        TorsionInstance(indices=q, quartet_key=k, idivf=1,
                        is_driven=(q in set(g.driven) |
                                   {tuple(reversed(x)) for x in g.driven}))
        for q, k in zip(quartets, keys)
    ]
    stack = np.asarray(g.geoms["geom_mm"], float)
    table = dihedrals_on_stack(stack, quartets)
    a = g.a
    pts = []
    for i in range(g.n):
        pts.append(SamplePoint(
            point_id=int(a["point_id"][i]),
            target=tuple(float(x) for x in a["target"][i]),
            e_ref=float(a["e_ref"][i]), angles_ref=tuple(float(x) for x in a["angles_ref"][i]),
            e_mm=float(a["e_mm"][i]), angles_mm=tuple(float(x) for x in a["angles_mm"][i]),
            angles_instances={j: float(table[i, j]) for j in range(len(instances))
                              if np.isfinite(table[i, j])},
            geom_mm=np.asarray(stack[i], float),
            geom_ref=np.asarray(g.geoms["geom_ref"][i], float),
            ok=bool(a["ok"][i]), reason=str(a["reason"][i]),
        ))
    base = FitSettings(design_mode="shared", angle_source="mm", **over)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = pf.build_fit_data(pts, specs, instances, base)
        res = pf.fit(data, base)
    blocks = {}
    for j, k in enumerate(keys):
        blocks.setdefault(k, []).append(table[:, j])
    blocks = {k: np.column_stack(v) for k, v in blocks.items()}
    model = np.asarray(a["e_mm"], float) + pf.amber_correction(res.parameter_sets, blocks)
    m = g.mask()
    rmse = centred_rmse(a["e_ref"][m], model[m])
    return res, float(rmse), [str(w.message) for w in caught], g, blocks


def main():
    out = {"nominal": {}, "shared": {}, "ridge": {}, "package_vs_mine": {},
           "warnings_at_cond_warn_1e8": {}, "ladder_determinism": {}}

    for name, unseen in MOLS:
        # ---------------- my own numbers, both design modes ---------------
        gi = Grid(name, zeroing="index", unseen=unseen)
        pn, _ = make_problem(gi, "nominal")
        fn = pn.fit()
        gt = Grid(name, zeroing="type", unseen=unseen)
        pt_nom, _ = make_problem(gt, "nominal")
        ft_nom = pt_nom.fit()
        pc, inst = make_problem(gt, "consistent")
        fc = pc.fit()
        out["nominal"][name] = {
            "index_level": {"cond": fn["cond"], "sum_abs_pk": fn["sum_abs_pk"],
                            "max_abs_pk": fn["max_abs_pk"],
                            "correction_range": fn["correction_range"],
                            "cancellation_ratio": fn["cancellation_ratio"],
                            "rmse_full_grid": score_full_grid(gi, pn, fn)},
            "type_level": {"cond": ft_nom["cond"], "sum_abs_pk": ft_nom["sum_abs_pk"],
                           "max_abs_pk": ft_nom["max_abs_pk"],
                           "correction_range": ft_nom["correction_range"],
                           "cancellation_ratio": ft_nom["cancellation_ratio"],
                           "rmse_full_grid": score_full_grid(gt, pt_nom, ft_nom)},
        }
        out["shared"][name] = {
            "cond": fc["cond"], "rank": fc["rank"], "n_columns": fc["n_columns"],
            "full_rank": fc["rank"] == fc["n_columns"],
            "sum_abs_pk": fc["sum_abs_pk"], "max_abs_pk": fc["max_abs_pk"],
            "correction_range": fc["correction_range"],
            "cancellation_ratio": fc["cancellation_ratio"],
            "rmse_full_grid": score_full_grid(gt, pc, fc),
            "smallest_singular_value": float(fc["sv"][-1]),
            "largest_singular_value": float(fc["sv"][0]),
        }

        # ---------------- ridge ladder, my own implementation -------------
        ladder = [0.0, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        rows = []
        for lam in ladder:
            f = pc.fit(term_sets={k: tuple(v) for k, v in fc["term_sets"].items()},
                       ridge=lam)
            rows.append({"lambda": lam, "rmse_full_grid": score_full_grid(gt, pc, f),
                         "rmse_train": f["rmse_train"],
                         "cancellation_ratio": f["cancellation_ratio"],
                         "sum_abs_pk": f["sum_abs_pk"], "max_abs_pk": f["max_abs_pk"],
                         "correction_range": f["correction_range"]})
        auto = pc.fit(term_sets={k: tuple(v) for k, v in fc["term_sets"].items()},
                      ridge_auto=True)
        out["ridge"][name] = {
            "ladder": rows,
            "auto_selected_lambda": auto["ridge_used"],
            "auto_rmse_full_grid": score_full_grid(gt, pc, auto),
            "auto_cancellation_ratio": auto["cancellation_ratio"],
            "nominal_index_rmse": out["nominal"][name]["index_level"]["rmse_full_grid"],
            "nominal_type_rmse": out["nominal"][name]["type_level"]["rmse_full_grid"],
        }
        print("%-9s shared cond=%.4g ratio=%.2f rmse=%.4f | auto lam=%g rmse=%.4f "
              "ratio=%.2f | nominal idx=%.4f type=%.4f"
              % (name, fc["cond"], fc["cancellation_ratio"],
                 out["shared"][name]["rmse_full_grid"], auto["ridge_used"],
                 out["ridge"][name]["auto_rmse_full_grid"],
                 auto["cancellation_ratio"],
                 out["ridge"][name]["nominal_index_rmse"],
                 out["ridge"][name]["nominal_type_rmse"]), flush=True)

        # ------------- the package's own fit, same configuration ----------
        res, rmse_pkg, warn_msgs, g2, blocks = package_consistent_fit(name, unseen)
        # map my exported terms onto the package's for a term-by-term compare
        mine = fc["params"]
        theirs = {k: [(t.periodicity, t.pk / t.idivf, t.phase) for t in ps.terms]
                  for k, ps in res.parameter_sets.items()}
        dpk, dph, dco = 0.0, 0.0, 0.0
        for k in set(mine) | set(theirs):
            a = {n: (pk, ph) for n, pk, ph in mine.get(k, [])}
            b = {n: (pk, ph) for n, pk, ph in theirs.get(k, [])}
            if set(a) != set(b):
                dpk = float("nan")
                continue
            for n in a:
                dpk = max(dpk, abs(a[n][0] - b[n][0]))
                d = abs(a[n][1] - b[n][1]) % 360.0
                dph = max(dph, min(d, 360.0 - d))
        # raw coefficients, matched by label
        lab_mine = {lab: i for i, lab in enumerate(fc["labels"])}
        for i, lab in enumerate(res.column_labels):
            key = "const" if lab == "const" else lab
            if key in lab_mine:
                dco = max(dco, abs(float(res.coefficients[i])
                                   - float(fc["coeffs"][lab_mine[key]])))
        out["package_vs_mine"][name] = {
            "package_rmse_full_grid_ridge_on_default": rmse_pkg,
            "package_ridge_used": float(res.ridge_used),
            "package_cond": float(res.condition_number),
            "package_rank": int(res.rank), "package_n_params": int(res.n_params),
            "package_cancellation_ratio": float(res.cancellation_ratio),
            "package_sum_abs_pk": float(res.sum_abs_pk),
            "package_max_abs_pk": float(res.max_abs_pk),
            "package_correction_range": float(res.correction_range),
            "package_term_sets": {k: list(v) for k, v in res.term_sets.items()},
            "my_term_sets": fc["term_sets"],
            "term_sets_identical": ({k: sorted(v) for k, v in res.term_sets.items()}
                                    == {k: sorted(v) for k, v in fc["term_sets"].items()}),
            "max_abs_dPK_vs_mine_unregularised": dpk,
            "max_abs_dPHASE_deg_vs_mine_unregularised": dph,
            "max_abs_dcoeff_vs_mine_unregularised": dco,
            "n_warnings": len(res.warnings),
            "warnings": [w[:300] for w in res.warnings],
        }
        print("   package: lam=%g rmse=%.4f ratio=%.2f  |dPK|max=%.3g "
              "|dPHASE|max=%.3g  termsets_equal=%s"
              % (res.ridge_used, rmse_pkg, res.cancellation_ratio, dpk, dph,
                 out["package_vs_mine"][name]["term_sets_identical"]), flush=True)

        # ----- was FitResult.warnings empty at the old cond_warn = 1e8? ---
        res8, rmse8, _w, _g, _b = package_consistent_fit(
            name, unseen, cond_warn=1.0e8, ridge_auto=False, cancellation_warn=1e18,
            cancellation_severe=1e18)
        out["warnings_at_cond_warn_1e8"][name] = {
            "n_warnings": len(res8.warnings), "warnings": res8.warnings,
            "cond": float(res8.condition_number),
            "rank_deficient": bool(res8.rank_deficient),
            "rmse_full_grid": rmse8,
        }
        print("   cond_warn=1e8, cancellation checks off: %d warning(s)"
              % len(res8.warnings), flush=True)

        # ------------- is the ladder deterministic / seed-free? -----------
        seeds = {}
        for sd in (0, 1, 7, 12345):
            ts, _cv, _n = pc.greedy(seed=sd)
            f = pc.fit(term_sets=ts, ridge_auto=True)
            seeds[str(sd)] = {"lambda": f["ridge_used"],
                              "rmse_full_grid": score_full_grid(gt, pc, f),
                              "cancellation_ratio": f["cancellation_ratio"],
                              "n_cols": f["n_columns"]}
        # same term sets, repeated solves: bitwise identical?
        reps = [pc.fit(term_sets={k: tuple(v) for k, v in fc["term_sets"].items()},
                       ridge_auto=True)["ridge_used"] for _ in range(3)]
        out["ladder_determinism"][name] = {
            "lambda_by_cv_fold_seed": seeds,
            "lambda_repeats_same_termsets": reps,
            "identical_across_repeats": len(set(reps)) == 1,
        }
        print("   lambda by CV seed:",
              {k: v["lambda"] for k, v in seeds.items()}, flush=True)

    path = os.path.join(HERE, "data", "A2_collinearity_ridge.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", path)


if __name__ == "__main__":
    main()
