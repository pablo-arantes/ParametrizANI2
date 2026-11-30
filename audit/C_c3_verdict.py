#!/usr/bin/env python
"""Auditor C, task C3: assemble the noise-floor-vs-reported-difference table
from my own measurements (audit/data/C_*.json) and the numbers the reports
quote.  Nothing here is computed from project code; the "reported" column is
transcribed from reports/SUMMARY.md and reports/CHANGES_PRE_AUDIT.md and is
labelled as such.

    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c3_verdict.py
Writes audit/data/C_c3_verdict.json
"""
from __future__ import annotations

import json
import math
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(REPO, "audit", "data")


def load(fn):
    p = os.path.join(D, fn)
    return json.load(open(p)) if os.path.exists(p) else None


#: transcribed from reports/SUMMARY.md s4 (floors), s2 (ridge), s7 (stopping)
REPORTED = {
    "butane":      {"floor": 0.0092, "gaff2": 0.0693, "d": 1,
                    "nominal": 0.0171, "ridge": 0.0170,
                    "claimed_ref_floor": 1e-07},
    "butanol":     {"floor": 0.2158, "gaff2": 0.7615, "d": 2,
                    "nominal": 0.2997, "ridge": 0.2677,
                    "claimed_ref_floor": 1e-07},
    "ccssco":      {"floor": 1.5006, "gaff2": 2.6769, "d": 3,
                    "nominal": 1.7546, "ridge": 1.6886,
                    "claimed_ref_floor": 0.1248},
    "acetanilide": {"floor": 0.7806, "gaff2": 1.9104, "d": 2,
                    "claimed_ref_floor": 0.4805},
    "glycol":      {"floor": 0.6545, "gaff2": 1.1635, "d": 3,
                    "claimed_ref_floor": 0.0001},
    "acetanilide24":   {"claimed_ref_floor": 1.0049},
    "acetanilide24s8": {"claimed_ref_floor": 0.4006},
}

#: reported differences whose resolvability is the question
DIFFERENCES = [
    ("ridge vs nominal, butane",      "butane", 0.0171 - 0.0170),
    ("ridge vs nominal, 1-butanol",   "butanol", 0.2997 - 0.2677),
    ("ridge vs nominal, ccssco",      "ccssco", 1.7546 - 1.6886),
    ("sobol vs grid-random at d=3 (low end)",  "ccssco", 0.05),
    ("sobol vs grid-random at d=3 (high end)", "ccssco", 0.10),
    ("sobol vs grid-random at d=3 (low end)",  "glycol", 0.05),
    ("sobol vs grid-random at d=3 (high end)", "glycol", 0.10),
    ("held-out stop gap, d=3 nominal (+0.120)", "ccssco", 0.120),
    ("held-out stop gap, d=3 shared (+0.274)",  "ccssco", 0.274),
    ("d=3 shared unreachable ceiling (1.6485 - 1.5006)", "ccssco", 0.1479),
    ("held-out stop gap, d=2 nominal (+0.014)", "butanol", 0.014),
    ("cost of the nominal stop, d=1 (+0.0407)", "butane", 0.0407),
    ("cv_tol cost, glycol (+0.054)",  "glycol", 0.054),
    ("cv_tol cost, acetanilide (+0.356)", "acetanilide", 0.356),
    ("acetanilide 24 deg vs 30 deg mirror RMS (1.0049 vs 0.4805)",
     "acetanilide", 1.0049 - 0.4805),
]


def main():
    sym = load("C_c2c_symmetry_extra.json")
    conc = load("C_c2d_smoothness.json")
    bnd = load("C_c2g_error_bounds.json")
    out = {"auditor": "C", "task": "C3 verdict table", "molecules": {}, "differences": []}

    for mol, rep in REPORTED.items():
        g = sym["grids"].get(mol) if sym else None
        c = conc["grids"].get(mol) if conc else None
        mir_ref = g["mirror_by_surface"]["e_ref"]["rms"] if g else None
        mir_dt = (g["mirror_by_surface"].get("delta_type")
                  or g["mirror_by_surface"]["delta_index"])["rms"] if g else None
        entry = dict(rep)
        entry["my_mirror_rms_e_ref"] = mir_ref
        entry["my_mirror_rms_delta"] = mir_dt
        # the fitted quantity is delta; a lower bound on its error RMS is
        # mirror_rms/2 (triangle inequality) and mirror_rms/sqrt(2) holds when
        # one member of each violating pair is correct
        entry["error_rms_lower_bound"] = mir_dt / 2.0 if mir_dt else None
        entry["error_rms_if_one_of_pair_correct"] = (
            mir_dt / math.sqrt(2.0) if mir_dt else None)
        if c:
            cc = c["mirror_concentration_delta"]
            entry["mirror_delta_rms_without_worst_pair"] = cc["rms_without_worst_pair"]
            entry["mirror_delta_entries_for_90pct_variance"] = cc["n_entries_for_90pct_variance"]
            entry["mirror_delta_entries_above_0.05"] = cc["n_entries_above_0.05"]
        if g and "odd_harmonic_axis1_delta_type" in g:
            o = g["odd_harmonic_axis1_delta_type"]
            ctrl = g["odd_harmonic_axis1_e_mm"]
            scale = o["even_rms_centred"] / ctrl["even_rms_centred"]
            slack = ctrl["odd_rms"] * scale
            entry["ringflip_odd_rms_delta"] = o["odd_rms"]
            entry["ringflip_control_slack"] = slack
            entry["ringflip_net_odd_rms"] = math.sqrt(
                max(o["odd_rms"] ** 2 - slack ** 2, 0.0))
        # Rigorous: delta = S + A with S mirror-symmetric and A antisymmetric;
        # RMS(A) = mirror_rms / 2 exactly, and for the ring flip RMS(A_flip) is
        # the odd-harmonic RMS.  A model that respects the symmetry (as the
        # true surface does) cannot fit A at all, so any such fit's RMSE is at
        # least this.  A model that can fit it (free PHASE) absorbs it into
        # spurious sine content instead - the mechanism the project itself
        # identified for the superseded butanol grid.
        cands_lb = [x for x in (entry.get("error_rms_lower_bound"),
                                entry.get("ringflip_net_odd_rms")) if x]
        entry["irreducible_antisymmetric_rms"] = max(cands_lb) if cands_lb else None
        # provable per-node lower bound on the reference error, from the
        # one-sidedness of a minimum plus the exact symmetries (C_c2g)
        if bnd and mol in bnd["grids"]:
            bg = bnd["grids"][mol]
            provable = max(
                bg["mirror_bound_e_ref"]["rms"],
                bg["mirror_bound_e_mm"]["rms"],
                bg.get("combined_bound_e_ref", {}).get("rms", 0.0),
            )
            entry["provable_error_rms_lower_bound"] = provable
        # the best single estimate of the ground-truth noise on delta
        cands = [x for x in (entry.get("error_rms_if_one_of_pair_correct"),
                             entry.get("ringflip_net_odd_rms"),
                             entry.get("provable_error_rms_lower_bound")) if x]
        entry["noise_estimate_on_delta"] = max(cands) if cands else None
        if rep.get("floor") and entry["noise_estimate_on_delta"]:
            nz = entry["noise_estimate_on_delta"]
            entry["noise_over_floor"] = nz / rep["floor"]
            entry["noise_variance_share_of_floor"] = (nz / rep["floor"]) ** 2
            entry["floor_net_of_noise_in_quadrature"] = math.sqrt(
                max(rep["floor"] ** 2 - nz ** 2, 0.0))
            if rep.get("gaff2"):
                entry["improvement_delivered"] = rep["gaff2"] - rep["floor"]
                entry["improvement_over_noise"] = (
                    (rep["gaff2"] - rep["floor"]) / nz)
        out["molecules"][mol] = entry

    for label, mol, diff in DIFFERENCES:
        nz = out["molecules"][mol].get("noise_estimate_on_delta")
        out["differences"].append({
            "difference": label, "molecule": mol, "magnitude": diff,
            "my_noise_on_delta": nz,
            "ratio_difference_over_noise": (diff / nz) if nz else None,
            "resolved": bool(nz and diff > 2.0 * nz),
        })

    with open(os.path.join(D, "C_c3_verdict.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)

    print("%-16s %8s %8s %9s %9s %9s %7s" % (
        "molecule", "floor", "claimed", "mine(ref)", "mine(delta)", "noise", "frac"))
    for m, e in out["molecules"].items():
        print("%-16s %8s %8s %9s %9s %9s %7s" % (
            m,
            f"{e.get('floor', float('nan')):.4f}" if e.get("floor") else "-",
            f"{e['claimed_ref_floor']:.4g}",
            f"{e['my_mirror_rms_e_ref']:.4g}",
            f"{e['my_mirror_rms_delta']:.4g}",
            f"{e['noise_estimate_on_delta']:.4g}" if e.get("noise_estimate_on_delta") else "-",
            f"{e['noise_over_floor']:.2f}" if e.get("noise_over_floor") else "-"))
    print()
    for r in out["differences"]:
        print("%-58s %-12s diff %7.4f  noise %7.4f  ratio %6.2f  %s" % (
            r["difference"][:58], r["molecule"], r["magnitude"],
            r["my_noise_on_delta"] or float("nan"),
            r["ratio_difference_over_noise"] or float("nan"),
            "RESOLVED" if r["resolved"] else "NOT RESOLVED"))


if __name__ == "__main__":
    main()
