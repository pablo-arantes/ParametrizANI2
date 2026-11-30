"""A4b: where the export error comes from, and the analytic 1e-11 claim.

Three measurements, all mine:
 1. analytic: (c0 + sum a cos + b sin)  minus  sum (PK/IDIVF)(1+cos(n phi - PHASE))
    must be a pure constant.  This is the "1e-11" claim, stage 1 -> 2.
 2. text rounding: re-read the PK/PHASE values AS WRITTEN in the frcmod
    (4 decimals) and re-evaluate the series.  If the 1e-3 scatter against the
    rebuilt prmtop is the frcmod's text precision, this recovers it.
 3. the same for a deliberately sparse, small-amplitude fit (120 training
    nodes, like reports/validation.md section 3) so the published 6e-05 can be
    placed.

Writes audit/data/A4b_attribution.json
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SCRATCH = os.path.join(HERE, "scratch")
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from A_mylib import (TOPO, Grid, centred_rmse, dihedrals_on_stack,  # noqa
                     instances_type_level, make_problem, Problem, score_full_grid)
from A4_export import openmm_energies, run_tleap, write_frcmods  # noqa


def read_frcmod_dihe(path):
    """{quartet_key: [(per, pk/idivf, phase)]} exactly as the text says."""
    out = {}
    sect = None
    for line in open(path):
        s = line.strip()
        if s in ("MASS", "BOND", "ANGLE", "DIHE", "IMPROPER", "NONBON"):
            sect = s
            continue
        if sect != "DIHE" or not s:
            continue
        types = [t.strip() for t in line[:11].split("-")]
        rest = line[11:].split()
        idivf, pk, phase, pn = int(rest[0]), float(rest[1]), float(rest[2]), float(rest[3])
        key = min("-".join(types), "-".join(reversed(types)))
        out.setdefault(key, []).append((int(abs(pn)), pk / idivf, phase))
    return out


def case(name, variant, train_n=None, seed=0):
    g = Grid(name, zeroing="type")
    quartets, keys = instances_type_level(g)
    prob, _ = make_problem(g, "consistent")
    full = prob.fit()
    ts = {k: tuple(v) for k, v in full["term_sets"].items()}
    if train_n is None:
        f = prob.fit(term_sets=ts, ridge_auto=(variant == "ridge"))
        tag = f"{name}_{variant}_attr"
    else:
        # sparse fit: select AND solve on train_n random nodes only
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(prob.n, size=train_n, replace=False))
        sub = Problem({k: v[idx] for k, v in prob.blocks.items()},
                      prob.e_ref[idx], prob.e_mm[idx], prob.driven_keys)
        f = sub.fit(ridge_auto=(variant == "ridge"))
        ts = {k: tuple(v) for k, v in f["term_sets"].items()}
        tag = f"{name}_{variant}_n{train_n}_attr"

    out_dir = os.path.join(SCRATCH, tag)
    fit_f, flat_f, _r1, _r2, mol2, _inv = write_frcmods(name, f["params"],
                                                        out_dir, tag)
    p_fit = run_tleap(mol2, fit_f, out_dir, f"{tag}_fit")
    p_flat = run_tleap(mol2, flat_f, out_dir, f"{tag}_flat")

    stack = np.asarray(g.geoms["geom_mm"], float)
    e_new = openmm_energies(p_fit["prmtop"], stack)
    e_flat = openmm_energies(p_flat["prmtop"], stack)
    table = dihedrals_on_stack(stack, quartets)
    blocks = {}
    for j, k in enumerate(keys):
        blocks.setdefault(k, []).append(table[:, j])
    blocks = {k: np.column_stack(v) for k, v in blocks.items()}

    corr_fit = prob.fitted_correction(ts, f["coeffs"], blocks)
    corr_amber = prob.amber_correction(f["params"], blocks)
    rounded = read_frcmod_dihe(fit_f)
    corr_round = prob.amber_correction(rounded, blocks)

    m = g.mask() & np.isfinite(e_new) & np.isfinite(e_flat)

    def sp(x):
        v = np.asarray(x)[m]
        v = v[np.isfinite(v)]
        return {"mean": float(v.mean()), "sd": float(v.std()),
                "max_abs_dev_from_mean": float(np.max(np.abs(v - v.mean())))}

    return {
        "molecule": name, "variant": variant, "train_n": train_n,
        "lambda": f["ridge_used"], "n_exported_terms": f["n_terms"],
        "sum_abs_pk": f["sum_abs_pk"], "max_abs_pk": f["max_abs_pk"],
        "cancellation_ratio": f["cancellation_ratio"],
        # 1. analytic folding (the published 1e-11)
        "analytic_fit_minus_amber": sp(corr_fit - corr_amber),
        # 2. frcmod text rounding alone
        "rounding_only_amber_minus_rounded": sp(corr_amber - corr_round),
        # 3. prmtop vs the rounded text (should be ~machine precision)
        "prmtop_minus_rounded_text": sp((e_new - e_flat) - corr_round),
        # 4. prmtop vs the unrounded analytic series (the real export loss)
        "prmtop_minus_analytic_series": sp((e_new - e_flat) - corr_amber),
        "frcmod_pk_decimals_as_written": sorted(
            {len(re.split(r"\.", f"{pk:.10f}".rstrip('0'))[1])
             for v in rounded.values() for (_n, pk, _p) in v}),
        "rmse_vs_ani2x_analytic_fullgrid": None if train_n else score_full_grid(g, prob, f),
        "rmse_vs_ani2x_rebuilt_prmtop_fullgrid": centred_rmse(
            np.asarray(g.a["e_ref"], float)[m], e_new[m]),
        "frcmod": fit_f,
    }


def main():
    cases = [("butanol", "raw", None), ("butanol", "ridge", None),
             ("butanol", "raw", 120), ("butane", "raw", None),
             ("ccssco", "raw", None)]
    out = {}
    for name, variant, n in cases:
        key = f"{name}_{variant}" + (f"_n{n}" if n else "")
        print("===", key, flush=True)
        try:
            r = case(name, variant, n)
        except Exception as exc:
            import traceback
            traceback.print_exc()
            out[key] = {"error": str(exc)}
            continue
        out[key] = r
        print("   sum|PK|=%.2f max|PK|=%.2f ratio=%.1f nterm=%d"
              % (r["sum_abs_pk"], r["max_abs_pk"], r["cancellation_ratio"],
                 r["n_exported_terms"]))
        print("   analytic fold:      max|dev|=%.3g"
              % r["analytic_fit_minus_amber"]["max_abs_dev_from_mean"])
        print("   rounding alone:     max|dev|=%.3g"
              % r["rounding_only_amber_minus_rounded"]["max_abs_dev_from_mean"])
        print("   prmtop vs text:     max|dev|=%.3g"
              % r["prmtop_minus_rounded_text"]["max_abs_dev_from_mean"])
        print("   prmtop vs analytic: max|dev|=%.3g   (full-grid prmtop RMSE %.4f)"
              % (r["prmtop_minus_analytic_series"]["max_abs_dev_from_mean"],
                 r["rmse_vs_ani2x_rebuilt_prmtop_fullgrid"]), flush=True)
        with open(os.path.join(HERE, "data", "A4b_attribution.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=float)
    print("wrote", os.path.join(HERE, "data", "A4b_attribution.json"))


if __name__ == "__main__":
    main()
