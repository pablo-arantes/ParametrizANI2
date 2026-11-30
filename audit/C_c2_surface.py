#!/usr/bin/env python
"""Auditor C, task C2: periodicity, exact symmetries and smoothness of the
committed ANI-2x ground-truth grids, measured from the stored NPZ files only.

Nothing from benchmarks/** or tests/** is imported or executed.  Every check
below is re-implemented here from the published description of the protocol
(reports/SUMMARY.md s4, reports/CHANGES_PRE_AUDIT.md s0/s2).

Run from the repo root:
    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c2_surface.py
Writes audit/data/C_c2_surface.json
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(REPO, "benchmarks", "ground_truth")

GRIDS = {
    "butane":          os.path.join(GT, "butane_grid.npz"),
    "butanol":         os.path.join(GT, "butanol_grid.npz"),
    "ccssco":          os.path.join(GT, "ccssco_grid.npz"),
    "acetanilide":     os.path.join(GT, "unseen", "acetanilide_grid.npz"),
    "acetanilide24":   os.path.join(GT, "unseen", "acetanilide24_grid.npz"),
    "acetanilide24s8": os.path.join(GT, "unseen", "acetanilide24s8_grid.npz"),
    "glycol":          os.path.join(GT, "unseen", "glycol_grid.npz"),
}
GEOMS = {k: v.replace("_grid.npz", "_geoms.npz") for k, v in GRIDS.items()}

# ---------------------------------------------------------------- geometry

def dihedral_deg(p: np.ndarray, quad) -> np.ndarray:
    """Signed dihedral in degrees, IUPAC sign convention, vectorised over rows.

    p: (n_rows, n_atoms, 3); quad: (i,j,k,l).
    """
    i, j, k, l = (int(x) for x in quad)
    b0 = p[:, i] - p[:, j]
    b1 = p[:, k] - p[:, j]
    b2 = p[:, l] - p[:, k]
    b1n = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - np.sum(b0 * b1n, axis=1, keepdims=True) * b1n
    w = b2 - np.sum(b2 * b1n, axis=1, keepdims=True) * b1n
    x = np.sum(v * w, axis=1)
    y = np.sum(np.cross(b1n, v) * w, axis=1)
    return np.degrees(np.arctan2(y, x))


def wrap180(a):
    return (np.asarray(a, dtype=float) + 180.0) % 360.0 - 180.0


def stats(v, extra_thresholds=(0.05, 0.12, 0.5)):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    out = {
        "n": int(v.size),
        "rms": float(np.sqrt(np.mean(v ** 2))),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "p99": float(np.percentile(v, 99)),
        "max_abs": float(np.max(np.abs(v))),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
        "sd": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
    }
    for t in extra_thresholds:
        out[f"frac_abs_above_{t}"] = float(np.mean(np.abs(v) > t))
        out[f"n_abs_above_{t}"] = int(np.sum(np.abs(v) > t))
    return out


# ------------------------------------------------------------- node indexing

def node_index(target, step):
    """Integer node coordinates k in [0,n) with angle = -180 + k*step."""
    n = int(round(360.0 / step))
    k = np.rint((np.asarray(target, dtype=float) + 180.0) / step).astype(int)
    off = float(np.max(np.abs(np.asarray(target, dtype=float) - (-180.0 + k * step))))
    return np.mod(k, n), n, off


def flat_of(k, n):
    f = np.zeros(k.shape[0], dtype=np.int64)
    for j in range(k.shape[1]):
        f = f * n + k[:, j]
    return f


def pair_check(vals, k, n, mapper, label, targets, topk=12):
    """Generic exact-symmetry check: compare vals[i] with vals[mapper(k_i)].

    mapper: (n_rows, d) int array -> (n_rows, d) int array of partner nodes.
    Returns stats of (vals[partner] - vals[i]) plus the worst offenders.
    """
    kp = np.mod(mapper(k), n)
    lut = {}
    for r, f in enumerate(flat_of(k, n)):
        lut[int(f)] = r
    partner = np.array([lut.get(int(f), -1) for f in flat_of(kp, n)], dtype=np.int64)
    have = partner >= 0
    diff = np.full(vals.shape[0], np.nan)
    diff[have] = vals[partner[have]] - vals[have]
    self_paired = have & (partner == np.arange(vals.shape[0]))
    s = stats(diff)
    s["label"] = label
    s["n_partner_missing"] = int(np.sum(~have))
    s["n_self_paired"] = int(np.sum(self_paired))
    off = np.where(~self_paired & have)[0]
    s_off = stats(diff[off])
    s["offdiag_rms"] = s_off.get("rms")
    s["offdiag_n"] = s_off.get("n")
    order = off[np.argsort(-np.abs(diff[off]))][:topk] if off.size else []
    s["worst"] = [
        {
            "row": int(r),
            "target": [round(float(x), 3) for x in targets[r]],
            "partner_row": int(partner[r]),
            "partner_target": [round(float(x), 3) for x in targets[partner[r]]],
            "diff": float(diff[r]),
        }
        for r in order
    ]
    s["_diff"] = diff
    return s


# --------------------------------------------------------- the per-grid work

def check(name):
    z = np.load(GRIDS[name], allow_pickle=True)
    meta = json.loads(str(z["meta_json"].item()))
    step = float(meta["grid_step_deg"])
    d = int(meta["d"])
    target = np.asarray(z["target"], dtype=float)
    ok = np.asarray(z["ok"], dtype=bool)
    e_ref = np.asarray(z["e_ref"], dtype=float)
    e_mm = np.asarray(z["e_mm"], dtype=float)
    delta = e_ref - e_mm
    k, n, off = node_index(target, step)
    flat = flat_of(k, n)
    uniq, counts = np.unique(flat, return_counts=True)

    out = {
        "molecule": name,
        "path": os.path.relpath(GRIDS[name], REPO),
        "d": d,
        "step_deg": step,
        "n_rows": int(target.shape[0]),
        "n_per_axis": n,
        "grid_strategy": meta.get("geometry", {}).get("strategy"),
        "grid_n_starts": meta.get("geometry", {}).get("n_starts"),
        "ref_optimizer": meta.get("reference", {}).get("optimizer"),
        "ref_dtype": meta.get("reference", {}).get("dtype"),
        # ---- (e) convergence bookkeeping
        "convergence": {
            "n_ok": int(np.sum(ok)),
            "n_not_ok": int(np.sum(~ok)),
            "reasons": {
                str(r): int(c)
                for r, c in zip(*np.unique(np.asarray(z["reason"], dtype=object), return_counts=True))
            },
            "ref_fmax_reached": stats(z["ref_fmax_reached"], extra_thresholds=(0.01,)),
            "n_fmax_above_0.01": int(np.sum(np.asarray(z["ref_fmax_reached"]) > 0.01)),
            "n_fmax_within_1pct_of_0.01": int(np.sum(np.asarray(z["ref_fmax_reached"]) > 0.0099)),
            "ref_angle_error_deg": stats(z["ref_angle_error_deg"], extra_thresholds=(1e-6, 1.0)),
            "ref_steps": stats(z["ref_steps"], extra_thresholds=(499,)),
            "n_steps_at_cap_500": int(np.sum(np.asarray(z["ref_steps"]) >= 500)),
            "e_mm_restraint": stats(z["e_mm_restraint"], extra_thresholds=(0.05, 0.5)),
            "n_mm_restraint_above_0.5": int(np.sum(np.asarray(z["e_mm_restraint"]) > 0.5)),
        },
        # ---- (b) torus completeness
        "indexing": {
            "expected_nodes": int(n ** d),
            "distinct_nodes": int(uniq.size),
            "duplicated_nodes": int(np.sum(counts > 1)),
            "missing_nodes": int(n ** d - uniq.size),
            "complete": bool(uniq.size == n ** d and np.all(counts == 1)),
            "max_offset_from_node_deg": off,
            "rows_in_c_order": bool(np.array_equal(flat, np.arange(target.shape[0]))),
            "target_min": float(target.min()),
            "target_max": float(target.max()),
            "any_target_at_plus180": bool(np.any(np.isclose(target, 180.0))),
            "any_target_at_minus180": bool(np.any(np.isclose(target, -180.0))),
        },
        "energy_range_e_ref": float(np.nanmax(e_ref[ok]) - np.nanmin(e_ref[ok])),
        "energy_range_delta": float(np.nanmax(delta[ok]) - np.nanmin(delta[ok])),
        "symmetries": {},
        "smoothness": {},
    }

    # ---- (a) mirror symmetry: E(-phi) = E(phi) for an achiral molecule
    mir = pair_check(e_ref, k, n, lambda kk: -kk, "mirror_e_ref", target)
    out["symmetries"]["mirror_e_ref"] = mir
    for key, vals in (("mirror_e_mm", e_mm), ("mirror_delta", delta)):
        out["symmetries"][key] = pair_check(vals, k, n, lambda kk: -kk, key, target)

    # ---- (b2) extra exact symmetries, molecule by molecule
    extra = {}
    if name.startswith("acetanilide") and abs(180.0 / step - round(180.0 / step)) < 1e-9:
        sh = int(round(180.0 / step))

        def ringflip(kk):
            out_ = kk.copy()
            out_[:, 1] = out_[:, 1] + sh
            return out_
        extra["ringflip_e_ref"] = pair_check(
            e_ref, k, n, ringflip, "phenyl 180 deg flip: E(phi1,phi2+180)=E(phi1,phi2)", target)
        extra["ringflip_e_mm"] = pair_check(e_mm, k, n, ringflip, "ringflip_e_mm", target)
    if name == "glycol":
        def swap(kk):
            out_ = kk.copy()
            out_[:, [0, 2]] = out_[:, [2, 0]]
            return out_
        extra["c2swap_e_ref"] = pair_check(
            e_ref, k, n, swap, "molecular C2: E(phi1,phi2,phi3)=E(phi3,phi2,phi1)", target)
        extra["c2swap_e_mm"] = pair_check(e_mm, k, n, swap, "c2swap_e_mm", target)

        def swapmirror(kk):
            out_ = -kk.copy()
            out_[:, [0, 2]] = out_[:, [2, 0]]
            return out_
        extra["c2swap_mirror_e_ref"] = pair_check(
            e_ref, k, n, swapmirror, "C2 x mirror: E(-phi3,-phi2,-phi1)=E(phi)", target)
    out["symmetries"].update(extra)

    # ---- (c) node-to-node smoothness along each axis, seam separated
    rng = out["energy_range_e_ref"]
    lut = {int(f): r for r, f in enumerate(flat)}
    sm = {"energy_range": rng, "axes": []}
    all_absdiff = []
    for ax in range(d):
        kp = k.copy()
        kp[:, ax] = np.mod(kp[:, ax] + 1, n)
        part = np.array([lut.get(int(f), -1) for f in flat_of(kp, n)], dtype=np.int64)
        dd = np.full(target.shape[0], np.nan)
        good = part >= 0
        dd[good] = e_ref[part[good]] - e_ref[good]
        seam = k[:, ax] == n - 1
        sm["axes"].append({
            "axis": ax,
            "label": meta["dihedral_labels"][ax],
            "all": stats(dd),
            "bulk": stats(dd[~seam]),
            "seam": stats(dd[seam]),
            "seam_rms_over_bulk_rms": (
                float(stats(dd[seam])["rms"] / stats(dd[~seam])["rms"])
                if stats(dd[~seam]).get("rms") else None),
        })
        all_absdiff.append(np.abs(dd))
    ad = np.nanmax(np.vstack(all_absdiff), axis=0)
    # project's own spike criterion: 10 % of the surface's energy range
    thr_project = 0.10 * rng
    q75, q25 = np.nanpercentile(ad, 75), np.nanpercentile(ad, 25)
    thr_robust = float(np.nanmedian(ad) + 10.0 * (q75 - q25))
    spikes = np.where(ad > thr_project)[0]
    spikes_rob = np.where(ad > thr_robust)[0]
    mird = np.abs(mir["_diff"])
    mir_bad = np.where(np.isfinite(mird) & (mird > 0.05))[0]
    sm["spike_threshold_project_10pct_range"] = float(thr_project)
    sm["spike_threshold_robust_med_plus_10iqr"] = thr_robust
    sm["n_spikes_project"] = int(spikes.size)
    sm["n_spikes_robust"] = int(spikes_rob.size)
    sm["n_mirror_violating_above_0.05"] = int(mir_bad.size)
    sm["n_spikes_robust_that_are_mirror_violating"] = int(
        np.intersect1d(spikes_rob, mir_bad).size)
    sm["n_mirror_violating_that_are_robust_spikes"] = int(
        np.intersect1d(spikes_rob, mir_bad).size)
    order = spikes_rob[np.argsort(-ad[spikes_rob])][:12]
    sm["worst_spikes"] = [
        {"row": int(r), "target": [round(float(x), 3) for x in target[r]],
         "max_abs_first_diff": float(ad[r]),
         "mirror_diff": (float(mird[r]) if np.isfinite(mird[r]) else None)}
        for r in order
    ]
    out["smoothness"] = sm

    # ---- (d) instances / non-driven rotamers, recomputed from the geometries
    gpath = GEOMS[name]
    geo = {}
    if os.path.exists(gpath):
        gz = np.load(gpath, allow_pickle=True)
        pos = np.asarray(gz["geom_ref"], dtype=float)
        numbers = np.asarray(gz["numbers"], dtype=int)
        geo["geom_dtype"] = str(gz["geom_ref"].dtype)
        geo["numbers_match_grid_meta"] = bool(
            np.array_equal(numbers, np.asarray(meta["numbers"], dtype=int)))
        geo["point_id_match"] = bool(np.array_equal(
            np.asarray(gz["point_id"]), np.asarray(z["point_id"])))
        geo["n_nonfinite_rows"] = int(np.sum(~np.isfinite(pos).all(axis=(1, 2))))

        # driven angles recomputed from the stored geometry
        drv = []
        for j, q in enumerate(meta["dihedrals"]):
            mine = dihedral_deg(pos, q)
            err_t = np.abs(wrap180(mine - target[:, j]))
            err_s = np.abs(wrap180(mine - np.asarray(z["angles_ref"], dtype=float)[:, j]))
            drv.append({
                "axis": j, "quartet": list(map(int, q)),
                "vs_target_deg": stats(err_t, extra_thresholds=(0.01, 1.0)),
                "vs_stored_angles_ref_deg": stats(err_s, extra_thresholds=(0.01, 1.0)),
            })
        geo["driven_angles_from_geometry"] = drv

        # every shipped instance column, keyed by instance_quartets
        iq = np.asarray(z["instance_quartets"], dtype=int)
        air = np.asarray(z["angles_instances_ref"], dtype=float)
        geo["instance_quartets_shape"] = list(iq.shape)
        geo["angles_instances_ref_shape"] = list(air.shape)
        geo["instance_quartets_match_meta_instances"] = bool(
            np.array_equal(iq, np.asarray(meta["instances"], dtype=int)))
        cols = []
        for j in range(iq.shape[0]):
            mine = dihedral_deg(pos, iq[j])
            err = np.abs(wrap180(mine - air[:, j]))
            # does this column actually vary across the grid?
            spread = float(np.nanmax(wrap180(mine)) - np.nanmin(wrap180(mine)))
            circ = float(np.abs(np.mean(np.exp(1j * np.radians(mine)))))
            cols.append({
                "col": j, "quartet": [int(x) for x in iq[j]],
                "recomputed_vs_stored_deg": stats(err, extra_thresholds=(0.01, 1.0)),
                "value_range_deg": spread,
                "circular_concentration": circ,
                "n_distinct_10deg_bins": int(np.unique(
                    np.floor((wrap180(mine) + 180.0) / 10.0).astype(int)).size),
            })
        geo["instance_columns"] = cols
        geo["max_instance_mismatch_deg"] = max(
            c["recomputed_vs_stored_deg"]["max_abs"] for c in cols)

        # the non-driven rotamers the single-template bug froze
        nd = meta.get("geometry", {}).get("nondriven_rotamers") or []
        nds = []
        for q in nd:
            mine = wrap180(dihedral_deg(pos, q))
            hist = np.histogram(mine, bins=36, range=(-180, 180))[0]
            nds.append({
                "quartet": [int(x) for x in q],
                "min": float(mine.min()), "max": float(mine.max()),
                "sd": float(np.std(mine)),
                "range": float(mine.max() - mine.min()),
                "circular_concentration": float(np.abs(np.mean(np.exp(1j * np.radians(mine))))),
                "n_occupied_10deg_bins": int(np.sum(hist > 0)),
                "n_distinct_rounded_1deg": int(np.unique(np.round(mine)).size),
                "frac_in_modal_10deg_bin": float(hist.max() / mine.size),
            })
        geo["nondriven_rotamers"] = nds
    out["geometry_checks"] = geo

    # strip private arrays
    for v in out["symmetries"].values():
        v.pop("_diff", None)
    return out


def main():
    res = {
        "auditor": "C",
        "task": "C2 (periodicity, exact symmetries, smoothness) from the stored grids",
        "interpreter": sys.executable,
        "numpy": np.__version__,
        "note": (
            "Re-implemented from the published protocol; no benchmarks/** or "
            "tests/** code imported or executed."
        ),
        "grids": {},
    }
    for name in GRIDS:
        print("checking", name, flush=True)
        res["grids"][name] = check(name)
    outp = os.path.join(REPO, "audit", "data", "C_c2_surface.json")
    with open(outp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    print("wrote", outp)


if __name__ == "__main__":
    main()
