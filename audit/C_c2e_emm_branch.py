#!/usr/bin/env python
"""Auditor C: where ccssco's `delta` mirror violation comes from.

`delta = E_ref - E_MM` is the quantity the floors are RMSEs of.  On ccssco its
mirror violation is 0.544 kcal/mol RMS while `E_ref`'s is 0.125, so `E_MM` is
the dominant violator (0.543).  `E_MM` is a *separate* restrained GAFF2
minimization started from the same multi-start geometry
(`parametrizani2.driver.PointComputer.compute` passes `positions`, not
`geom_ref`, to `mm.minimize`), and the start is selected on lowest `E_ref`, not
lowest `E_MM`.  ccssco's one non-driven rotamer is the hydroxyl S-C-O-H
(3,4,5,13).  If the MM minimizer places it inconsistently between a node and
its mirror, that is the mechanism.

Test: for every mirror pair, the non-driven rotamer measured on `geom_mm`
must satisfy phi_rot(-phi_driven) = -phi_rot(phi_driven).  Report the deviation
and its correlation with |E_MM mirror diff|.

    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c2e_emm_branch.py
Writes audit/data/C_c2e_emm_branch.json
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "audit"))
from C_c2_surface import GRIDS, GEOMS, dihedral_deg, wrap180, node_index, flat_of, stats  # noqa: E402


def main():
    res = {"auditor": "C", "task": "mechanism of the E_MM mirror violation",
           "grids": {}}
    for name in ("butane", "butanol", "ccssco", "glycol", "acetanilide"):
        z = np.load(GRIDS[name], allow_pickle=True)
        meta = json.loads(str(z["meta_json"].item()))
        step, d = float(meta["grid_step_deg"]), int(meta["d"])
        target = np.asarray(z["target"], float)
        ok = np.asarray(z["ok"], bool)
        k, n, _ = node_index(target, step)
        lut = {int(f): r for r, f in enumerate(flat_of(k, n))}
        part = np.array([lut[int(f)] for f in flat_of(np.mod(-k, n), n)], dtype=np.int64)
        e_mm = np.where(ok, np.asarray(z["e_mm"], float), np.nan)
        e_ref = np.where(ok, np.asarray(z["e_ref"], float), np.nan)
        dmm = e_mm[part] - e_mm
        dref = e_ref[part] - e_ref
        gz = np.load(GEOMS[name], allow_pickle=True)
        entry = {
            "mirror_e_mm": stats(dmm), "mirror_e_ref": stats(dref),
            "mirror_e_mm_restraint": stats(
                np.asarray(z["e_mm_restraint"], float)[part]
                - np.asarray(z["e_mm_restraint"], float)),
            "rotamers": [],
        }
        nd = meta.get("geometry", {}).get("nondriven_rotamers") or []
        for q in nd:
            row = {"quartet": [int(x) for x in q]}
            for side, key in (("mm", "geom_mm"), ("ref", "geom_ref")):
                pos = np.asarray(gz[key], float)
                a = wrap180(dihedral_deg(pos, q))
                # mirror consistency of the hidden coordinate itself
                dev = wrap180(a[part] + a)
                row[side] = {
                    "mirror_asymmetry_deg": stats(np.abs(dev),
                                                  extra_thresholds=(1.0, 10.0, 60.0)),
                    "n_pairs_above_10deg": int(np.sum(np.abs(dev) > 10.0)),
                    "n_pairs_above_60deg": int(np.sum(np.abs(dev) > 60.0)),
                }
                if side == "mm":
                    big = np.abs(dev) > 10.0
                    row["e_mm_mirror_rms_where_rotamer_consistent"] = float(
                        np.sqrt(np.nanmean(dmm[~big] ** 2)))
                    row["e_mm_mirror_rms_where_rotamer_inconsistent"] = float(
                        np.sqrt(np.nanmean(dmm[big] ** 2))) if big.any() else None
                    row["n_rotamer_inconsistent"] = int(big.sum())
                    row["n_rotamer_consistent"] = int((~big).sum())
            entry["rotamers"].append(row)
        res["grids"][name] = entry
        print(name, "| e_mm mirror rms", round(entry["mirror_e_mm"]["rms"], 5),
              "| rotamers", len(nd), flush=True)
        for row in entry["rotamers"]:
            print("   rot", row["quartet"],
                  "mm mirror-asym deg: median",
                  round(row["mm"]["mirror_asymmetry_deg"]["median"], 3),
                  "max", round(row["mm"]["mirror_asymmetry_deg"]["max_abs"], 2),
                  "| >10deg at", row["mm"]["n_pairs_above_10deg"], "nodes",
                  "| e_mm mirror rms there",
                  row["e_mm_mirror_rms_where_rotamer_inconsistent"],
                  "vs", round(row["e_mm_mirror_rms_where_rotamer_consistent"], 5),
                  "elsewhere", flush=True)

    outp = os.path.join(REPO, "audit", "data", "C_c2e_emm_branch.json")
    with open(outp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    print("wrote", outp)


if __name__ == "__main__":
    main()
