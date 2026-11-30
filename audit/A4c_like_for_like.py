"""A4c: a like-for-like comparison of the exported force field and default
GAFF2, both evaluated as single points on the SAME stored geometries.

The published table compares a fitted surface built on the stored ``e_mm``
against a stored ``e_gaff2`` that came from a different relaxation.  Here both
force fields are built with tleap from the same mol2/charges and evaluated with
OpenMM at the same ``geom_mm`` nodes, so nothing but the torsion parameters
differs.

Writes audit/data/A4c_like_for_like.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
SCRATCH = os.path.join(HERE, "scratch")
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from A_mylib import (TOPO, Grid, centred_rmse, instances_type_level,  # noqa
                     make_problem, score_full_grid)
from A4_export import openmm_energies, run_tleap, write_frcmods  # noqa


def main():
    out = {}
    for name in ("butane", "butanol", "ccssco"):
        g = Grid(name, zeroing="type")
        prob, _ = make_problem(g, "consistent")
        full = prob.fit()
        ts = {k: tuple(v) for k, v in full["term_sets"].items()}
        stack = np.asarray(g.geoms["geom_mm"], float)
        m = g.mask()

        # default GAFF2 topology: the shipped (empty) frcmod, nothing changed
        d0 = os.path.join(SCRATCH, f"{name}_gaff2ref")
        p0 = run_tleap(os.path.join(TOPO, f"{name}.mol2"),
                       os.path.join(TOPO, f"{name}.frcmod"), d0, f"{name}_gaff2")
        e_g = openmm_energies(p0["prmtop"], stack)

        rec = {"molecule": name,
               "gaff2_baseline_stored_relaxed": centred_rmse(
                   g.a["e_ref"][m & np.isfinite(g.a["e_gaff2"])],
                   g.a["e_gaff2"][m & np.isfinite(g.a["e_gaff2"])]),
               "gaff2_singlepoint_on_geom_mm": centred_rmse(
                   g.a["e_ref"][m], e_g[m])}
        for variant in ("raw", "ridge"):
            f = prob.fit(term_sets=ts, ridge_auto=(variant == "ridge"))
            tag = f"{name}_{variant}_lfl"
            d = os.path.join(SCRATCH, tag)
            fit_f, flat_f, _a, _b, mol2, _c = write_frcmods(name, f["params"], d, tag)
            p = run_tleap(mol2, fit_f, d, f"{tag}_fit")
            e_f = openmm_energies(p["prmtop"], stack)
            rec[variant] = {
                "lambda": f["ridge_used"],
                "analytic_floor_published_style": score_full_grid(g, prob, f),
                "singlepoint_on_geom_mm": centred_rmse(g.a["e_ref"][m], e_f[m]),
            }
        out[name] = rec
        print("%-9s GAFF2 stored=%.4f  GAFF2 single-pt=%.4f | raw analytic=%.4f "
              "single-pt=%.4f | ridge analytic=%.4f single-pt=%.4f"
              % (name, rec["gaff2_baseline_stored_relaxed"],
                 rec["gaff2_singlepoint_on_geom_mm"],
                 rec["raw"]["analytic_floor_published_style"],
                 rec["raw"]["singlepoint_on_geom_mm"],
                 rec["ridge"]["analytic_floor_published_style"],
                 rec["ridge"]["singlepoint_on_geom_mm"]), flush=True)
        with open(os.path.join(HERE, "data", "A4c_like_for_like.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=float)
    print("wrote", os.path.join(HERE, "data", "A4c_like_for_like.json"))


if __name__ == "__main__":
    main()
