#!/usr/bin/env python
"""Auditor C, C2 extension: two symmetry tests the project never ran.

1.  **The phenyl 180 deg flip.**  Acetanilide's second driven torsion is
    ``C(=O)-N-C(ar)-C(ar)`` = (1,3,4,5).  A 180 deg rotation of the
    mono-substituted ring about the N-C(ar) bond is a graph automorphism of
    the molecule (it swaps the two ortho carbons 5 and 9), so
    ``E(phi1, phi2 + 180) = E(phi1, phi2)`` **exactly**, independently of the
    mirror test.  Anchored here on the stored geometries by checking that
    dihedral(1,3,4,9) - dihedral(1,3,4,5) = 180 deg at every node.

    At a 30 deg step the shift is 6 nodes, so the test is a pure array
    operation.  At 24 deg it is not a node, so the same statement is tested
    **step-independently** in Fourier space: the symmetry is equivalent to the
    surface having **no odd harmonics** along axis 1, and the energy carried
    by the odd harmonics is the violation in kcal/mol.

2.  **The fitted surface is ``delta = E_ref - E_MM``, not ``E_ref``.**  The
    quoted floors are mean-centred RMSEs of ``delta - correction``
    (``benchmarks/validation/gtfit.full_grid_fit``), and the shipped floors use
    the **type-level** ``E_MM`` sidecar.  So the mirror violation is measured
    here on the type-level ``delta`` as well.

Run from the repo root:
    /Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python audit/C_c2c_symmetry_extra.py
Writes audit/data/C_c2c_symmetry_extra.json
"""
from __future__ import annotations

import json
import os
import sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GT = os.path.join(REPO, "benchmarks", "ground_truth")
sys.path.insert(0, os.path.join(REPO, "audit"))
from C_c2_surface import (  # noqa: E402
    GRIDS, GEOMS, dihedral_deg, wrap180, node_index, flat_of, stats,
)

TYPELEVEL = {
    "butane": os.path.join(GT, "butane_emm_typelevel.npz"),
    "butanol": os.path.join(GT, "butanol_emm_typelevel.npz"),
    "ccssco": os.path.join(GT, "ccssco_emm_typelevel.npz"),
    "acetanilide": os.path.join(GT, "unseen", "acetanilide_emm_typelevel.npz"),
    "acetanilide24": os.path.join(GT, "unseen", "acetanilide24_emm_typelevel.npz"),
    "acetanilide24s8": os.path.join(GT, "unseen", "acetanilide24s8_emm_typelevel.npz"),
    "glycol": os.path.join(GT, "unseen", "glycol_emm_typelevel.npz"),
}


def to_cube(vals, k, n, d):
    cube = np.full(n ** d, np.nan)
    cube[flat_of(k, n)] = vals
    return cube.reshape((n,) * d)


def odd_harmonic_energy(cube, axis):
    """RMS energy carried by the ODD harmonics along ``axis``.

    For a surface satisfying ``E(.., phi+180, ..) = E(.., phi, ..)`` every odd
    harmonic along that axis vanishes.  The odd part equals
    ``(E(phi) - E(phi+180)) / 2`` whenever ``phi+180`` is a node, and is the
    well-defined band-limited generalisation when it is not.
    """
    n = cube.shape[axis]
    F = np.fft.fft(cube, axis=axis)
    freqs = np.fft.fftfreq(n, d=1.0 / n).astype(int)
    keep = (np.abs(freqs) % 2) == 1
    shape = [1] * cube.ndim
    shape[axis] = n
    F_odd = F * keep.reshape(shape)
    odd = np.real(np.fft.ifft(F_odd, axis=axis))
    even = cube - odd
    sq = np.sort((odd ** 2).ravel())[::-1]
    cum = np.cumsum(sq) / sq.sum() if sq.sum() > 0 else np.zeros_like(sq)
    return {
        "n_nodes": int(cube.size),
        "odd_rms": float(np.sqrt(np.mean(odd ** 2))),
        "odd_max_abs": float(np.max(np.abs(odd))),
        "even_rms_centred": float(np.sqrt(np.mean((even - even.mean()) ** 2))),
        "odd_over_total_centred": float(
            np.sqrt(np.mean(odd ** 2))
            / np.sqrt(np.mean((cube - cube.mean()) ** 2))),
        "odd_harmonics_tested": sorted(set(np.abs(freqs[keep]).tolist())),
        # is the violation a handful of nodes, or the whole surface?
        "n_nodes_for_50pct_odd_variance": int(np.searchsorted(cum, 0.50) + 1),
        "n_nodes_for_90pct_odd_variance": int(np.searchsorted(cum, 0.90) + 1),
        "frac_odd_variance_from_worst_node": float(sq[0] / sq.sum()) if sq.sum() else 0.0,
    }


def mirror_diff(vals, k, n):
    lut = {int(f): r for r, f in enumerate(flat_of(k, n))}
    part = np.array([lut.get(int(f), -1) for f in flat_of(np.mod(-k, n), n)],
                    dtype=np.int64)
    out = np.full(vals.shape[0], np.nan)
    g = part >= 0
    out[g] = vals[part[g]] - vals[g]
    return out, part


def main():
    res = {
        "auditor": "C",
        "task": "C2 extension: phenyl-flip symmetry, odd-harmonic test, delta surfaces",
        "interpreter": sys.executable,
        "grids": {},
    }
    for name in GRIDS:
        z = np.load(GRIDS[name], allow_pickle=True)
        meta = json.loads(str(z["meta_json"].item()))
        step = float(meta["grid_step_deg"])
        d = int(meta["d"])
        target = np.asarray(z["target"], float)
        k, n, _ = node_index(target, step)
        ok = np.asarray(z["ok"], bool)
        e_ref = np.asarray(z["e_ref"], float)
        e_mm_idx = np.asarray(z["e_mm"], float)
        entry = {"d": d, "step_deg": step, "n_per_axis": n}

        # ---- the type-level E_MM surface the shipped floors are fitted against
        tl = TYPELEVEL.get(name)
        surfaces = {"e_ref": e_ref, "delta_index": e_ref - e_mm_idx}
        if tl and os.path.exists(tl):
            zt = np.load(tl, allow_pickle=True)
            e_mm_t = np.asarray(zt["e_mm"], float)
            same_order = bool(np.array_equal(
                np.asarray(zt["point_id"]), np.asarray(z["point_id"])))
            entry["typelevel_point_id_aligned"] = same_order
            entry["typelevel_zeroing"] = json.loads(
                str(zt["meta_json"].item())).get("zeroing")
            entry["index_minus_type_emm_centred_rms"] = float(np.sqrt(np.mean(
                ((e_mm_idx - e_mm_t) - np.mean(e_mm_idx - e_mm_t)) ** 2)))
            surfaces["e_mm_type"] = e_mm_t
            surfaces["delta_type"] = e_ref - e_mm_t
        mir = {}
        for key, vals in surfaces.items():
            v = np.where(ok, vals, np.nan)
            dm, _ = mirror_diff(v, k, n)
            mir[key] = stats(dm)
        entry["mirror_by_surface"] = mir

        # ---- the phenyl flip
        if name.startswith("acetanilide"):
            gz = np.load(GEOMS[name], allow_pickle=True)
            pos = np.asarray(gz["geom_ref"], float)
            a5 = dihedral_deg(pos, (1, 3, 4, 5))
            a9 = dihedral_deg(pos, (1, 3, 4, 9))
            entry["ring_automorphism_anchor"] = {
                "quartets": "dihedral(1,3,4,9) - dihedral(1,3,4,5)",
                "abs_dev_from_180_deg": stats(
                    np.abs(wrap180(a9 - a5)) - 180.0, extra_thresholds=(0.5, 2.0)),
                "note": ("a 180 deg offset at every node confirms atoms 5 and 9 "
                         "are the two ortho carbons, so the 180 deg ring "
                         "rotation is an exact automorphism"),
            }
            cube = to_cube(np.where(ok, e_ref, np.nan), k, n, d)
            entry["odd_harmonic_axis1_e_ref"] = odd_harmonic_energy(cube, 1)
            if "delta_type" in surfaces:
                cubed = to_cube(np.where(ok, surfaces["delta_type"], np.nan), k, n, d)
                entry["odd_harmonic_axis1_delta_type"] = odd_harmonic_energy(cubed, 1)
            cubem = to_cube(np.where(ok, e_mm_idx, np.nan), k, n, d)
            entry["odd_harmonic_axis1_e_mm"] = odd_harmonic_energy(cubem, 1)

            # the explicit node shift, where 180 deg is a whole number of nodes
            if abs(180.0 / step - round(180.0 / step)) < 1e-9:
                sh = int(round(180.0 / step))
                kp = k.copy()
                kp[:, 1] = np.mod(kp[:, 1] + sh, n)
                lut = {int(f): r for r, f in enumerate(flat_of(k, n))}
                part = np.array([lut[int(f)] for f in flat_of(kp, n)], dtype=np.int64)
                for key, vals in surfaces.items():
                    v = np.where(ok, vals, np.nan)
                    dd = v[part] - v
                    entry.setdefault("ringflip_by_surface", {})[key] = stats(dd)
                dd = np.where(ok, e_ref, np.nan)[part] - np.where(ok, e_ref, np.nan)
                order = np.argsort(-np.abs(np.nan_to_num(dd)))[:10]
                entry["ringflip_worst_e_ref"] = [
                    {"row": int(r), "target": [round(float(x), 2) for x in target[r]],
                     "partner_target": [round(float(x), 2) for x in target[part[r]]],
                     "diff": float(dd[r])} for r in order]
        res["grids"][name] = entry
        print(name, "mirror(delta_type) rms",
              round(mir.get("delta_type", mir["delta_index"])["rms"], 4),
              "| mirror(e_ref) rms", round(mir["e_ref"]["rms"], 4), flush=True)

    outp = os.path.join(REPO, "audit", "data", "C_c2c_symmetry_extra.json")
    with open(outp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    print("wrote", outp)


if __name__ == "__main__":
    main()
