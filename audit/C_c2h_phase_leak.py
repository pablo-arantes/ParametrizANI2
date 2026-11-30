#!/usr/bin/env python
"""Auditor C: the symmetry violation does not only inflate the RMSE - it is
absorbed into the exported PHASE values.

For an achiral molecule the relaxed surface satisfies E(-phi) = E(phi), so it
has no sine content and every fitted PHASE must come out at 0 or 180 deg.  A
GAFF term ``PK*(1 + cos(n*phi - PHASE))`` with free PHASE *can* represent sine
content, so an asymmetric reference does not merely raise the residual: it
licenses phases away from {0, 180}.  `CHANGES_PRE_AUDIT.md` s0 identifies this
exact mechanism for the superseded butanol grid ("the frozen rotamer was
manufacturing spurious sine content").

This script reads the **committed exported** force fields in
`benchmarks/md_populations/exported/` (data files, not code; no fit is re-run
here) and measures each term's distance from the nearest symmetry-allowed
phase, then ranks the molecules against my measured ground-truth asymmetry.

    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c2h_phase_leak.py
Writes audit/data/C_c2h_phase_leak.json
"""
from __future__ import annotations

import json
import os
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(REPO, "benchmarks", "md_populations", "exported")

#: my measured ground-truth asymmetry on the fitted surface (C_c3_verdict.json
#: field noise_estimate_on_delta); filled from that file at run time
NOISE_KEY = {
    "butane": "butane", "butanol": "butanol", "ccssco": "ccssco",
    "acetanilide": "acetanilide", "acetanilide24": "acetanilide24",
    "acetanilide24s8": "acetanilide24s8", "glycol": "glycol",
}


def phase_dev(p):
    """Distance in degrees from the nearest symmetry-allowed phase (0 or 180)."""
    p = float(p) % 360.0
    return min(abs(p - 0.0), abs(p - 180.0), abs(p - 360.0))


def read_dihe(path):
    """Fitted DIHE lines of an frcmod.  Columns are fixed width: the atom-type
    field is the first 11 characters, then IDIVF PK PHASE PN."""
    rows, inside = [], False
    for line in open(path):
        if line.startswith("DIHE"):
            inside = True
            continue
        if line.startswith(("IMPROPER", "NONBON", "MASS", "BOND", "ANGLE")):
            inside = False
        if not inside or "PANI2 fit" not in line:
            continue
        key = line[:11].strip()
        nums = line[11:].split()
        if len(nums) < 4:
            continue
        rows.append({"quartet": key, "idivf": float(nums[0]), "pk": float(nums[1]),
                     "phase": float(nums[2]), "pn": float(nums[3]),
                     "phase_dev_deg": phase_dev(nums[2])})
    return rows


def main():
    c3 = json.load(open(os.path.join(REPO, "audit", "data", "C_c3_verdict.json")))
    out = {"auditor": "C", "task": "spurious sine content in the shipped exports",
           "note": "committed frcmods read as data; no fit was re-run",
           "files": {}, "ranking": []}
    for fn in sorted(os.listdir(EXP)):
        if not fn.endswith(".frcmod"):
            continue
        rows = read_dihe(os.path.join(EXP, fn))
        if not rows:
            continue
        dev = np.array([r["phase_dev_deg"] for r in rows])
        pk = np.array([r["pk"] for r in rows])
        mol = fn.split("_fitted")[0]
        out["files"][fn] = {
            "molecule": mol,
            "n_fitted_terms": len(rows),
            "max_phase_dev_deg": float(dev.max()),
            "p90_phase_dev_deg": float(np.percentile(dev, 90)),
            "n_terms_above_5deg": int(np.sum(dev > 5.0)),
            "n_terms_above_20deg": int(np.sum(dev > 20.0)),
            # the energy actually carried by the forbidden sine component
            "sum_pk_abs_sin_phase": float(np.sum(
                pk * np.abs(np.sin(np.radians([r["phase"] for r in rows]))))),
            "worst": sorted(rows, key=lambda r: -r["phase_dev_deg"])[:5],
        }
    # rank the one shipped variant per molecule against my measured asymmetry
    variants = {}
    for fn, v in out["files"].items():
        if fn.endswith("_ridge.frcmod") or (
                fn.endswith("_nominal.frcmod") and v["molecule"] == "butane"):
            variants[v["molecule"]] = (fn, v)
    rank = []
    for mol, (fn, v) in variants.items():
        nz = c3["molecules"].get(NOISE_KEY.get(mol, mol), {}).get(
            "noise_estimate_on_delta")
        rank.append({"molecule": mol, "export": fn,
                     "my_ground_truth_asymmetry_on_delta": nz,
                     "max_phase_dev_deg": v["max_phase_dev_deg"],
                     "sum_pk_abs_sin_phase": v["sum_pk_abs_sin_phase"],
                     "n_terms_above_5deg": v["n_terms_above_5deg"]})
    rank.sort(key=lambda r: -(r["my_ground_truth_asymmetry_on_delta"] or 0))
    out["ranking"] = rank
    a = np.array([r["my_ground_truth_asymmetry_on_delta"] for r in rank], float)
    b = np.array([r["max_phase_dev_deg"] for r in rank], float)

    def rk(x):
        o = np.argsort(x)
        r = np.empty_like(o, dtype=float)
        r[o] = np.arange(len(x))
        return r
    ra, rb = rk(a), rk(b)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    out["spearman_rho_asymmetry_vs_max_phase_dev"] = rho
    out["n_molecules_ranked"] = len(rank)
    with open(os.path.join(REPO, "audit", "data", "C_c2h_phase_leak.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True, default=str)
    print("%-18s %-36s %10s %10s %8s" % (
        "molecule", "shipped export", "my noise", "max dphase", ">5deg"))
    for r in rank:
        print("%-18s %-36s %10.4f %10.2f %8d" % (
            r["molecule"], r["export"],
            r["my_ground_truth_asymmetry_on_delta"] or float("nan"),
            r["max_phase_dev_deg"], r["n_terms_above_5deg"]))
    print("\nSpearman rho (my measured asymmetry vs max phase deviation, n=%d): %.3f"
          % (len(rank), rho))


if __name__ == "__main__":
    main()
