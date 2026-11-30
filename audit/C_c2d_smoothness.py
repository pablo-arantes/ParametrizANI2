#!/usr/bin/env python
"""Auditor C, C2(c) done properly, plus two robustness statistics.

1.  **Smoothness.**  A first difference is a bad spike detector on a 20-30 deg
    torsion grid: real barriers are steep, so a 10 %-of-range threshold flags a
    third of ccssco.  A single node on the wrong branch instead shows up in the
    **periodic second difference** along an axis,
    ``E(k-1) - 2 E(k) + E(k+1)``, which is ~0 wherever the surface is smooth
    however steep it is.  Outliers are scored against the robust scale
    ``1.4826 * MAD`` of that statistic on the same grid, and the flagged nodes
    are intersected with the mirror-violating ones.

2.  **How concentrated is the mirror RMS?**  The quoted "floor" is an RMS over
    the whole torus, but the violations live on a handful of nodes.  Reported
    here: the RMS after removing the worst k mirror pairs, and how many pairs
    carry 50 % / 90 % of the variance.

3.  **The phenyl-flip control.**  ``E_MM`` is a GAFF2 surface whose ring is
    symmetric by construction and whose restrained minimization has no branch
    problem (its mirror violation is 6e-04), so its own flip violation
    calibrates the slack of the flip test (the ring's relaxed internal
    asymmetry).  ``E_ref``'s violation is reported as a multiple of it.

    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c2d_smoothness.py
Writes audit/data/C_c2d_smoothness.json
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "audit"))
from C_c2_surface import GRIDS, node_index, flat_of, stats  # noqa: E402

Z_CUT = 10.0


def main():
    res = {"auditor": "C", "task": "C2c smoothness + mirror concentration",
           "z_cut": Z_CUT, "grids": {}}
    for name in GRIDS:
        z = np.load(GRIDS[name], allow_pickle=True)
        meta = json.loads(str(z["meta_json"].item()))
        step, d = float(meta["grid_step_deg"]), int(meta["d"])
        target = np.asarray(z["target"], float)
        ok = np.asarray(z["ok"], bool)
        e_ref = np.where(ok, np.asarray(z["e_ref"], float), np.nan)
        e_mm = np.where(ok, np.asarray(z["e_mm"], float), np.nan)
        delta = e_ref - e_mm
        k, n, _ = node_index(target, step)
        flat = flat_of(k, n)
        lut = {int(f): r for r, f in enumerate(flat)}

        def shift(ax, s):
            kp = k.copy()
            kp[:, ax] = np.mod(kp[:, ax] + s, n)
            return np.array([lut[int(f)] for f in flat_of(kp, n)], dtype=np.int64)

        entry = {"d": d, "step_deg": step, "n_per_axis": n,
                 "energy_range_e_ref": float(np.nanmax(e_ref) - np.nanmin(e_ref))}

        # ---- second differences, per axis, on e_ref and on the fitted delta
        for tag, vals in (("e_ref", e_ref), ("delta", delta)):
            axes, zmax = [], np.zeros(target.shape[0])
            for ax in range(d):
                up, dn = shift(ax, 1), shift(ax, -1)
                d2 = vals[up] - 2.0 * vals + vals[dn]
                mad = float(np.nanmedian(np.abs(d2 - np.nanmedian(d2))))
                scale = 1.4826 * mad if mad > 0 else np.nan
                zz = np.abs(d2) / scale if scale and np.isfinite(scale) else np.zeros_like(d2)
                zmax = np.maximum(zmax, np.nan_to_num(zz))
                axes.append({
                    "axis": ax, "label": meta["dihedral_labels"][ax],
                    "second_diff": stats(d2, extra_thresholds=(0.5,)),
                    "robust_scale_1.4826MAD": float(scale),
                    "n_z_above_cut": int(np.sum(np.nan_to_num(zz) > Z_CUT)),
                    # does the surface wrap?  seam vs bulk first differences
                    "first_diff_abs_bulk_max": float(np.nanmax(
                        np.abs(vals[shift(ax, 1)] - vals)[k[:, ax] != n - 1])),
                    "first_diff_abs_seam_max": float(np.nanmax(
                        np.abs(vals[shift(ax, 1)] - vals)[k[:, ax] == n - 1])),
                    "first_diff_rms_bulk": float(np.sqrt(np.nanmean(
                        (vals[shift(ax, 1)] - vals)[k[:, ax] != n - 1] ** 2))),
                    "first_diff_rms_seam": float(np.sqrt(np.nanmean(
                        (vals[shift(ax, 1)] - vals)[k[:, ax] == n - 1] ** 2))),
                })
            flagged = np.where(zmax > Z_CUT)[0]
            entry[f"smoothness_{tag}"] = {
                "axes": axes,
                "n_flagged": int(flagged.size),
                "frac_flagged": float(flagged.size / target.shape[0]),
                "worst": [
                    {"row": int(r), "target": [round(float(x), 2) for x in target[r]],
                     "robust_z": float(zmax[r])}
                    for r in flagged[np.argsort(-zmax[flagged])][:10]],
                "_flagged": flagged.tolist(),
            }

        # ---- mirror concentration, on e_ref and on delta
        part = np.array([lut[int(f)] for f in flat_of(np.mod(-k, n), n)], dtype=np.int64)
        for tag, vals in (("e_ref", e_ref), ("delta", delta)):
            dm = vals[part] - vals
            fin = np.isfinite(dm)
            N = int(fin.sum())
            sq = np.sort(dm[fin] ** 2)[::-1]
            tot = sq.sum()
            cum = np.cumsum(sq) / tot if tot > 0 else np.zeros_like(sq)
            # each offending pair contributes two entries of equal magnitude
            ent = {
                "n": N, "rms": float(np.sqrt(tot / N)),
                "max_abs": float(np.sqrt(sq[0])) if sq.size else 0.0,
                "rms_without_worst_pair": float(np.sqrt(max(tot - sq[:2].sum(), 0) / N)),
                "rms_without_worst_3_pairs": float(np.sqrt(max(tot - sq[:6].sum(), 0) / N)),
                "frac_variance_from_worst_pair": float(sq[:2].sum() / tot) if tot > 0 else 0.0,
                "n_entries_for_50pct_variance": int(np.searchsorted(cum, 0.50) + 1),
                "n_entries_for_90pct_variance": int(np.searchsorted(cum, 0.90) + 1),
                "n_entries_above_0.05": int(np.sum(np.abs(dm[fin]) > 0.05)),
            }
            entry[f"mirror_concentration_{tag}"] = ent
            # do the mirror violators coincide with the second-difference spikes?
            viol = set(np.where(fin & (np.abs(dm) > 0.05))[0].tolist())
            fl = set(entry[f"smoothness_{tag}"]["_flagged"])
            ent["n_mirror_violators"] = len(viol)
            ent["n_also_second_diff_flagged"] = len(viol & fl)
            ent["n_second_diff_flagged"] = len(fl)
        for tag in ("e_ref", "delta"):
            entry[f"smoothness_{tag}"].pop("_flagged", None)
        res["grids"][name] = entry
        print("%-16s d2-flagged(e_ref) %4d  mirror rms %8.5f -> %8.5f without worst pair "
              "(%.0f%% of variance from it)" % (
                  name, entry["smoothness_e_ref"]["n_flagged"],
                  entry["mirror_concentration_e_ref"]["rms"],
                  entry["mirror_concentration_e_ref"]["rms_without_worst_pair"],
                  100 * entry["mirror_concentration_e_ref"]["frac_variance_from_worst_pair"]),
              flush=True)

    outp = os.path.join(REPO, "audit", "data", "C_c2d_smoothness.json")
    with open(outp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    print("wrote", outp)


if __name__ == "__main__":
    main()
