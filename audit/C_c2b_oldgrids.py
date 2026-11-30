#!/usr/bin/env python
"""Auditor C, coordinator addendum: re-derive the single-template bias numbers
whose raw data (reports/data/ground_truth_old_vs_new.json etc.) was never
committed, from the superseded grids kept at
benchmarks/ground_truth/singlestart/.

Claims attacked (reports/CHANGES_PRE_AUDIT.md s0 and s2):
  * single-template bias (mean-centred RMS of old e_ref) 0.005 / 0.472 / 2.144
    for butane / butanol / ccssco;
  * old mirror-symmetry violation: butanol 0.797, ccssco 1.2745; rebuilt
    butanol 0.0075, "a 106x improvement"; rebuilt ccssco 0.1248 (max 4.055);
  * the old grids froze the non-driven rotamer: butanol C-C-O-H at -59.94 deg
    at every node, ccssco S-C-O-H at -175.83 at every node.

Run from the repo root:
    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c2b_oldgrids.py
Writes audit/data/C_c2b_oldgrids.json
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(REPO, "benchmarks", "ground_truth")
OLD = os.path.join(GT, "singlestart")

sys.path.insert(0, os.path.join(REPO, "audit"))
from C_c2_surface import dihedral_deg, wrap180, node_index, flat_of, stats  # noqa: E402

MOLS = ("butane", "butanol", "ccssco")

#: the non-driven rotamer the reports name for each molecule, as an atom-index
#: quartet taken from the NEW grid's meta["geometry"]["nondriven_rotamers"].
REPORTED_FROZEN = {"butanol": -59.94, "ccssco": -175.83}


def mirror(vals, k, n):
    lut = {int(f): r for r, f in enumerate(flat_of(k, n))}
    part = np.array([lut.get(int(f), -1) for f in flat_of(np.mod(-k, n), n)],
                    dtype=np.int64)
    diff = np.full(vals.shape[0], np.nan)
    good = part >= 0
    diff[good] = vals[part[good]] - vals[good]
    return diff, part


def load(path):
    z = np.load(path, allow_pickle=True)
    meta = json.loads(str(z["meta_json"].item()))
    return z, meta


def main():
    res = {
        "auditor": "C",
        "task": "C2 addendum: re-derivation of the uncommitted old-vs-new numbers",
        "interpreter": sys.executable,
        "missing_raw_files": [
            "reports/data/ground_truth_old_vs_new.json",
            "reports/data/ground_truth_emm_check.json",
            "reports/data/hysteresis_ccssco_8starts.json",
        ],
        "molecules": {},
    }
    for name in MOLS:
        zo, mo = load(os.path.join(OLD, f"{name}_grid.npz"))
        zn, mn = load(os.path.join(GT, f"{name}_grid.npz"))
        step_o = float(mo["grid_step_deg"])
        step_n = float(mn["grid_step_deg"])
        to = np.asarray(zo["target"], float)
        tn = np.asarray(zn["target"], float)
        ko, no, _ = node_index(to, step_o)
        kn, nn, _ = node_index(tn, step_n)
        fo, fn = flat_of(ko, no), flat_of(kn, nn)
        oko = np.asarray(zo["ok"], bool)
        okn = np.asarray(zn["ok"], bool)
        eo = np.asarray(zo["e_ref"], float)
        en = np.asarray(zn["e_ref"], float)

        # align the two grids node by node
        lut_o = {int(f): r for r, f in enumerate(fo)}
        rows_n = np.arange(tn.shape[0])
        rows_o = np.array([lut_o.get(int(f), -1) for f in fn], dtype=np.int64)
        both = (rows_o >= 0) & okn & np.where(rows_o >= 0, oko[rows_o], False)
        diff = en[rows_n[both]] - eo[rows_o[both]]
        centred = diff - diff.mean()

        entry = {
            "old_path": os.path.relpath(os.path.join(OLD, f"{name}_grid.npz"), REPO),
            "old_strategy": mo.get("geometry", {}).get("strategy"),
            "old_ref": mo.get("reference", {}),
            "new_strategy": mn.get("geometry", {}).get("strategy"),
            "new_ref": mn.get("reference", {}),
            "step_old": step_o, "step_new": step_n,
            "n_rows_old": int(to.shape[0]), "n_rows_new": int(tn.shape[0]),
            "n_ok_old": int(oko.sum()), "n_ok_new": int(okn.sum()),
            "n_aligned_both_ok": int(both.sum()),
            # the reported "bias": mean-centred RMS of (old - new) e_ref
            "old_minus_new_centred_rms": float(np.sqrt(np.mean(centred ** 2))),
            "old_minus_new_rms": float(np.sqrt(np.mean(diff ** 2))),
            "old_minus_new_mean": float(diff.mean()),
            "old_minus_new_max_abs": float(np.max(np.abs(diff))),
            "n_old_above_new": int(np.sum(eo[rows_o[both]] > en[rows_n[both]] + 1e-6)),
            "n_new_above_old": int(np.sum(en[rows_n[both]] > eo[rows_o[both]] + 1e-6)),
            "frac_old_on_or_below_new": float(np.mean(
                eo[rows_o[both]] <= en[rows_n[both]] + 1e-6)),
        }

        # mirror symmetry, old and new, my own implementation
        for tag, (vals, kk, nnn, okm) in {
            "old": (eo, ko, no, oko), "new": (en, kn, nn, okn)
        }.items():
            v = np.where(okm, vals, np.nan)
            dmir, part = mirror(v, kk, nnn)
            self_paired = (part == np.arange(v.shape[0]))
            fin = dmir[np.isfinite(dmir)]
            entry[f"mirror_{tag}"] = {
                "n": int(fin.size),
                "rms": float(np.sqrt(np.mean(fin ** 2))),
                "max_abs": float(np.max(np.abs(fin))),
                "p95_abs": float(np.percentile(np.abs(fin), 95)),
                "n_abs_above_0.05": int(np.sum(np.abs(fin) > 0.05)),
                "offdiag_rms": float(np.sqrt(np.mean(
                    dmir[np.isfinite(dmir) & ~self_paired] ** 2))),
            }
        if entry["mirror_new"]["rms"] > 0:
            entry["mirror_improvement_factor"] = (
                entry["mirror_old"]["rms"] / entry["mirror_new"]["rms"])

        # the frozen non-driven rotamer
        nd = mn.get("geometry", {}).get("nondriven_rotamers") or []
        rot = []
        for q in nd:
            row = {"quartet": [int(x) for x in q]}
            for tag, gpath, mask in (
                ("old", os.path.join(OLD, f"{name}_geoms.npz"), oko),
                ("new", os.path.join(GT, f"{name}_geoms.npz"), okn),
            ):
                gz = np.load(gpath, allow_pickle=True)
                pos = np.asarray(gz["geom_ref"], float)
                a = wrap180(dihedral_deg(pos, q))
                a = a[mask[: a.shape[0]]] if a.shape[0] == mask.shape[0] else a
                hist = np.histogram(a, bins=36, range=(-180, 180))[0]
                R = np.mean(np.exp(1j * np.radians(a)))
                cmean = float(np.degrees(np.angle(R)))
                row[tag] = {
                    "n": int(a.size),
                    "mean": float(np.mean(a)), "sd": float(np.std(a)),
                    "min": float(a.min()), "max": float(a.max()),
                    "range": float(a.max() - a.min()),
                    "median": float(np.median(a)),
                    "circular_mean_deg": cmean,
                    "circular_concentration_R": float(np.abs(R)),
                    "circular_sd_deg": (
                        float(np.degrees(np.sqrt(-2.0 * np.log(np.abs(R)))))
                        if np.abs(R) > 0 else None),
                    "n_distinct_1deg": int(np.unique(np.round(a)).size),
                    "n_occupied_10deg_bins": int(np.sum(hist > 0)),
                    "frac_in_modal_10deg_bin": float(hist.max() / a.size),
                    "frac_within_0.5deg_of_median": float(np.mean(
                        np.abs(wrap180(a - np.median(a))) < 0.5)),
                    "frac_within_10deg_of_circmean": float(np.mean(
                        np.abs(wrap180(a - cmean)) < 10.0)),
                }
                if name in REPORTED_FROZEN:
                    row[tag]["frac_within_1deg_of_reported"] = float(np.mean(
                        np.abs(wrap180(a - REPORTED_FROZEN[name])) < 1.0))
                    row[tag]["frac_within_10deg_of_reported"] = float(np.mean(
                        np.abs(wrap180(a - REPORTED_FROZEN[name])) < 10.0))
            if name in REPORTED_FROZEN:
                row["reported_frozen_value_deg"] = REPORTED_FROZEN[name]
                row["old_median_minus_reported"] = (
                    row["old"]["median"] - REPORTED_FROZEN[name])
            rot.append(row)
        entry["nondriven_rotamer"] = rot
        res["molecules"][name] = entry
        print(name, "centred RMS old-new =", round(entry["old_minus_new_centred_rms"], 4),
              "| mirror old", round(entry["mirror_old"]["rms"], 4),
              "new", round(entry["mirror_new"]["rms"], 4), flush=True)

    outp = os.path.join(REPO, "audit", "data", "C_c2b_oldgrids.json")
    with open(outp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    print("wrote", outp)


if __name__ == "__main__":
    main()
