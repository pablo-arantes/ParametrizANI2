"""A3: the d = 1 v1 regression, re-derived by me and then stress-probed.

My re-derivation (`my_v1`) is written from v1's documented model, not copied
from either implementation: the design matrix is assembled column-wise with
numpy, the weighting is applied as v1 applies it (rows x w, not sqrt(w)), and
the selection rule is "largest term set wins".

Compared against:
  * parametrizani2.fitting.fit_v1_profile          (the path under test)
  * the live installed v1 DihedralOptimizer         (ground truth)
  * benchmarks/v1_baseline/qm_mm_baseline.json      (read as DATA only)

Then probed for divergence outside the four published cases.

Writes audit/data/A3_v1_regression.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

V1_DIR = "/Users/pabloarantes/Downloads/parametrizani_package_v3/ParametrizANI_package"

MULT = (0, 1, 1, 2, 2, 3, 6)
OFFS = (0.0, 0.0, 120.0, 0.0, 120.0, 0.0, 0.0)
SHIFT = (1, 1, 1, 1, 1, 1, 1)
SEQ = ((3,), (0, 3), (0, 3, 5), (0, 3, 5, 6), (0, 1, 3, 5, 6), (0, 1, 2, 3, 5, 6))
SMALL_REAL = 1.0e-8


def my_v1(angles, e_ref, e_mm=None, weights=None, max_terms=6, seqs=SEQ,
          mult=MULT, offs=OFFS, shift=SHIFT):
    """My own re-derivation of v1's 1-D fit."""
    phi = np.asarray(angles, dtype=float).ravel()
    ref = np.asarray(e_ref, dtype=float).ravel()
    mm = np.zeros_like(ref) if e_mm is None else np.asarray(e_mm, float).ravel()
    w = np.ones(phi.size) if weights is None else np.asarray(weights, float).ravel()
    k = min(int(max_terms), len(seqs))
    ref_n = ref - ref.min()
    mm_min = mm.min()
    mm_n = (mm - mm_min) if abs(mm_min) > SMALL_REAL else mm.copy()
    rad = np.radians(phi)
    coeffs, rmses, fits = [], [], []
    for s in seqs[:k]:
        cols = []
        for j in s:
            sg = 1.0 if shift[j] == 1 else -1.0
            cols.append(1.0 + sg * np.cos(mult[j] * rad - math.radians(offs[j])))
        A = np.column_stack(cols)
        c, *_ = np.linalg.lstsq(A * w[:, None], (ref_n - mm_n) * w, rcond=None)
        fit = mm_n + A @ c
        coeffs.append(c)
        fits.append(fit)
        rmses.append(float(np.sqrt(np.mean((fit - ref_n) ** 2))))
    return {"all_rmse": rmses, "coefficients": coeffs, "fitted": fits,
            "best_index": k - 1, "best_rmse": rmses[k - 1],
            "best_coeffs": coeffs[k - 1], "best_fit": fits[k - 1],
            "ref_norm": ref_n, "mm_norm": mm_n}


def live_v1(angles, e_ref, e_mm=None, max_terms=6, weights=None):
    if V1_DIR not in sys.path:
        sys.path.insert(0, V1_DIR)
    from parametrizani.dihedral_optimizer import DihedralOptimizer
    with tempfile.TemporaryDirectory() as tmp:
        opt = DihedralOptimizer(max_terms=max_terms, work_dir=tmp)
        return opt.run_optimization(
            list(map(float, np.asarray(angles).ravel())),
            list(map(float, np.asarray(e_ref).ravel())),
            mm_energies=(None if e_mm is None
                         else list(map(float, np.asarray(e_mm).ravel()))),
            weights=(None if weights is None
                     else list(map(float, np.asarray(weights).ravel()))),
        )


def pani2_v1(angles, e_ref, e_mm=None, max_terms=6, weights=None, **kw):
    from parametrizani2.fitting import fit_v1_profile
    return fit_v1_profile(angles, e_ref, e_mm, max_terms=max_terms,
                          weights=weights, **kw)


def mx(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def compare(angles, e_ref, e_mm=None, max_terms=6, weights=None, label=""):
    mine = my_v1(angles, e_ref, e_mm, weights, max_terms)
    rec = {"label": label, "n_points": int(np.size(angles)),
           "max_terms": max_terms,
           "my_all_rmse": mine["all_rmse"], "my_best_rmse": mine["best_rmse"],
           "my_best_coeffs": [float(x) for x in mine["best_coeffs"]]}
    try:
        p2 = pani2_v1(angles, e_ref, e_mm, max_terms, weights)
        rec["pani2_best_rmse"] = float(p2.best_rmse)
        rec["d_pani2_all_rmse"] = mx(mine["all_rmse"], p2.all_rmse)
        rec["d_pani2_coeffs"] = max(mx(c, d) for c, d
                                    in zip(mine["coefficients"], p2.coefficients))
        rec["d_pani2_best_fit"] = mx(mine["best_fit"], p2.best_fit)
        rec["d_pani2_ref_norm"] = mx(mine["ref_norm"], p2.ref_norm)
        rec["d_pani2_mm_norm"] = mx(mine["mm_norm"], p2.mm_norm)
    except Exception as exc:
        rec["pani2_error"] = f"{type(exc).__name__}: {exc}"
    try:
        lv = live_v1(angles, e_ref, e_mm, max_terms, weights)
        rec["live_best_rmse"] = float(lv["all_rmse"][max_terms - 1])
        rec["d_live_all_rmse"] = mx(mine["all_rmse"], lv["all_rmse"])
        rec["d_live_coeffs"] = max(mx(c, d) for c, d
                                   in zip(mine["coefficients"], lv["coefficients"]))
        if "pani2_best_rmse" in rec:
            rec["d_live_vs_pani2_coeffs"] = max(
                mx(c, d) for c, d in zip(lv["coefficients"], p2.coefficients))
            rec["d_live_vs_pani2_all_rmse"] = mx(lv["all_rmse"], p2.all_rmse)
    except Exception as exc:
        rec["live_error"] = f"{type(exc).__name__}: {exc}"
    return rec


# ------------------------------------------------------------------ the data
def load_cases():
    ex = os.path.join(REPO, "reference", "ParametrizANI_v1", "examples")
    prof = np.loadtxt(os.path.join(REPO, "reference", "rotprof_2D",
                                   "ANI-2x_rotprof_8_9_10_15.dat"))
    qm = np.loadtxt(os.path.join(ex, "qm.dat"))
    mm = np.loadtxt(os.path.join(ex, "mm.dat"))
    ani = np.loadtxt(os.path.join(ex, "ani.dat"))
    ani_e = ani[:, 1] if ani.ndim == 2 else ani.ravel()
    base = os.path.join(REPO, "benchmarks", "v1_baseline")
    scan = np.loadtxt(os.path.join(base, "torchani_scan.dat"))
    mmz = np.loadtxt(os.path.join(base, "mm_energies_zeroed.dat"))
    return {
        "qm+mm": dict(angles=qm[:, 0], e_ref=qm[:, 1], e_mm=mm[:, 1], max_terms=6),
        "ani": dict(angles=prof[:, 0], e_ref=ani_e, e_mm=None, max_terms=6),
        "ani2x_rotprof_1d": dict(angles=prof[:, 0], e_ref=prof[:, 1], e_mm=None,
                                 max_terms=6),
        "vinyl_acetate_workflow": dict(angles=scan[:, 0], e_ref=scan[:, 1],
                                       e_mm=mmz[:, 1], max_terms=4),
    }


REPORTED = {
    "qm+mm": (0.941050914286,
              [15.1485146183, 0.9832011437, 0.9503921376, 0.9436546957,
               0.9410542761, 0.9410509143]),
    "ani": (0.594878937532,
            [2.1670349934, 0.6013122535, 0.5985456827, 0.5953538025,
             0.5948789376, 0.5948789375]),
    "ani2x_rotprof_1d": (0.595504058215,
                         [2.1660001232, 0.6020658562, 0.5992177367,
                          0.5959815099, 0.5955043076, 0.5955040582]),
    "vinyl_acetate_workflow": (0.447354346783,
                               [3.8718541226, 0.4571136759, 0.4500156027,
                                0.4473543468]),
}


def main():
    out = {"published_cases": {}, "probes": {}, "convention_check": {},
           "frozen_baseline": {}}
    cases = load_cases()

    for name, c in cases.items():
        rec = compare(label=name, **c)
        want_best, want_seq = REPORTED[name]
        rec["reported_best_rmse"] = want_best
        rec["d_reported_best_rmse"] = abs(rec["my_best_rmse"] - want_best)
        rec["reported_all_rmse"] = want_seq
        rec["d_reported_all_rmse_max"] = max(
            abs(a - b) for a, b in zip(rec["my_all_rmse"], want_seq))
        out["published_cases"][name] = rec
        print("%-24s best mine=%.12f reported=%.12f d=%.2g | d_pani2 coeff=%.2g "
              "rmse=%.2g | d_live coeff=%.2g rmse=%.2g | per-run d=%.2g"
              % (name, rec["my_best_rmse"], want_best,
                 rec["d_reported_best_rmse"], rec.get("d_pani2_coeffs", -1),
                 rec.get("d_pani2_all_rmse", -1), rec.get("d_live_coeffs", -1),
                 rec.get("d_live_all_rmse", -1),
                 rec["d_reported_all_rmse_max"]), flush=True)

    # ------- frozen baseline JSON, read as data only
    try:
        with open(os.path.join(REPO, "benchmarks", "v1_baseline",
                               "qm_mm_baseline.json")) as fh:
            fb = json.load(fh)
        out["frozen_baseline"]["keys"] = sorted(fb.keys())
        c = cases["qm+mm"]
        mine = my_v1(c["angles"], c["e_ref"], c["e_mm"], max_terms=6)
        for k in ("all_rmse", "rmse", "best_rmse", "coefficients", "best_coeffs"):
            if k in fb:
                try:
                    out["frozen_baseline"][f"d_{k}"] = mx(
                        fb[k], mine["all_rmse"] if "rmse" in k and
                        isinstance(fb[k], list) and len(fb[k]) == 6
                        else mine["best_coeffs"] if "coeff" in k
                        else mine["best_rmse"])
                except Exception as exc:
                    out["frozen_baseline"][f"d_{k}"] = f"error: {exc}"
    except Exception as exc:
        out["frozen_baseline"]["error"] = str(exc)

    # ---------------------------------------------------------- the probes
    c = cases["qm+mm"]
    ang, ref, emm = np.asarray(c["angles"], float), np.asarray(c["e_ref"], float), \
        np.asarray(c["e_mm"], float)
    probes = []
    for k in range(1, 7):
        probes.append(("max_terms=%d" % k, dict(angles=ang, e_ref=ref, e_mm=emm,
                                                max_terms=k)))
    probes += [
        ("mm shifted +5 (min(mm) non-trivial)",
         dict(angles=ang, e_ref=ref, e_mm=emm + 5.0, max_terms=6)),
        ("mm shifted -17.3",
         dict(angles=ang, e_ref=ref, e_mm=emm - 17.3, max_terms=6)),
        ("min(mm) = +1e-9 (just BELOW SMALL_REAL)",
         dict(angles=ang, e_ref=ref, e_mm=emm - emm.min() + 1e-9, max_terms=6)),
        ("min(mm) = +1e-7 (just ABOVE SMALL_REAL)",
         dict(angles=ang, e_ref=ref, e_mm=emm - emm.min() + 1e-7, max_terms=6)),
        ("min(mm) exactly 0",
         dict(angles=ang, e_ref=ref, e_mm=emm - emm.min(), max_terms=6)),
        ("duplicated points (each row twice)",
         dict(angles=np.repeat(ang, 2), e_ref=np.repeat(ref, 2),
              e_mm=np.repeat(emm, 2), max_terms=6)),
        ("unsorted angles (reversed)",
         dict(angles=ang[::-1], e_ref=ref[::-1], e_mm=emm[::-1], max_terms=6)),
        ("angles shuffled (seed 3)", None),
        ("angles wrapped +360",
         dict(angles=ang + 360.0, e_ref=ref, e_mm=emm, max_terms=6)),
        ("angles wrapped -720 on half", None),
        ("non-uniform weights (linear ramp)",
         dict(angles=ang, e_ref=ref, e_mm=emm, max_terms=6,
              weights=np.linspace(0.1, 2.0, ang.size))),
        ("Boltzmann-like weights",
         dict(angles=ang, e_ref=ref, e_mm=emm, max_terms=6,
              weights=np.exp(-(ref - ref.min()) / 0.593))),
        ("3 distinct angles only (rank deficient)",
         dict(angles=np.array([0.0, 120.0, 240.0] * 4),
              e_ref=np.asarray(ref[:12], float),
              e_mm=np.asarray(emm[:12], float), max_terms=6)),
        ("2 points only", dict(angles=ang[:2], e_ref=ref[:2], e_mm=emm[:2],
                               max_terms=6)),
        ("constant reference profile",
         dict(angles=ang, e_ref=np.full_like(ref, 3.0), e_mm=emm, max_terms=6)),
        ("e_mm omitted (None)", dict(angles=ang, e_ref=ref, e_mm=None,
                                     max_terms=6)),
        ("e_mm all zeros explicitly",
         dict(angles=ang, e_ref=ref, e_mm=np.zeros_like(ref), max_terms=6)),
    ]
    rng = np.random.default_rng(3)
    perm = rng.permutation(ang.size)
    half = ang.copy()
    half[: ang.size // 2] -= 720.0
    fixed = {"angles shuffled (seed 3)":
             dict(angles=ang[perm], e_ref=ref[perm], e_mm=emm[perm], max_terms=6),
             "angles wrapped -720 on half":
             dict(angles=half, e_ref=ref, e_mm=emm, max_terms=6)}
    for label, kw in probes:
        kw = kw if kw is not None else fixed[label]
        rec = compare(label=label, **kw)
        out["probes"][label] = rec
        print("  probe %-42s d_pani2 coeff=%-10.3g rmse=%-10.3g | d_live "
              "coeff=%-10.3g rmse=%-10.3g %s"
              % (label, rec.get("d_pani2_coeffs", -1),
                 rec.get("d_pani2_all_rmse", -1), rec.get("d_live_coeffs", -1),
                 rec.get("d_live_all_rmse", -1),
                 rec.get("pani2_error", "") or rec.get("live_error", "")),
              flush=True)

    # ------ float32 input: does the dtype promotion differ?
    try:
        a32, r32, m32 = ang.astype(np.float32), ref.astype(np.float32), \
            emm.astype(np.float32)
        p2 = pani2_v1(a32, r32, m32, 6)
        mine32 = my_v1(a32, r32, m32, max_terms=6)
        if V1_DIR not in sys.path:
            sys.path.insert(0, V1_DIR)
        from parametrizani.dihedral_optimizer import DihedralOptimizer
        with tempfile.TemporaryDirectory() as tmp:
            lv = DihedralOptimizer(max_terms=6, work_dir=tmp).run_optimization(
                a32, r32, mm_energies=m32)   # numpy arrays, NOT float() mapped
        out["probes"]["float32 arrays passed straight through"] = {
            "d_pani2_coeffs": max(mx(c, d) for c, d in zip(mine32["coefficients"],
                                                           p2.coefficients)),
            "d_live_coeffs": max(mx(c, d) for c, d in zip(mine32["coefficients"],
                                                          lv["coefficients"])),
            "d_live_vs_pani2_coeffs": max(mx(c, d) for c, d
                                          in zip(lv["coefficients"],
                                                 p2.coefficients)),
        }
        print("  probe float32 straight through:",
              out["probes"]["float32 arrays passed straight through"], flush=True)
    except Exception as exc:
        out["probes"]["float32 arrays passed straight through"] = {
            "error": f"{type(exc).__name__}: {exc}"}
        print("  probe float32:", exc, flush=True)

    # ------ error-handling divergences (where pani2 refuses and v1 does not)
    hard = {}
    bad = [("NaN in e_ref", np.where(np.arange(ref.size) == 3, np.nan, ref), emm),
           ("inf in e_mm", ref, np.where(np.arange(emm.size) == 2, np.inf, emm)),
           ]
    for label, r, m in bad:
        d = {}
        try:
            p2 = pani2_v1(ang, r, m, 6)
            d["pani2"] = "returned, best_rmse=%r" % float(p2.best_rmse)
        except Exception as exc:
            d["pani2"] = f"raised {type(exc).__name__}: {exc}"
        try:
            lv = live_v1(ang, r, m, 6)
            d["live_v1"] = "returned, best_rmse=%r" % float(lv["all_rmse"][-1])
        except Exception as exc:
            d["live_v1"] = f"raised {type(exc).__name__}: {exc}"
        hard[label] = d
    for label, kw in (("max_terms=0", dict(max_terms=0)),
                      ("max_terms=9", dict(max_terms=9))):
        d = {}
        try:
            p2 = pani2_v1(ang, ref, emm, **kw)
            d["pani2"] = "returned best_index=%d best_rmse=%.12f" % (
                p2.best_index, p2.best_rmse)
        except Exception as exc:
            d["pani2"] = f"raised {type(exc).__name__}: {exc}"
        try:
            lv = live_v1(ang, ref, emm, kw["max_terms"])
            d["live_v1"] = "returned n_runs=%d" % len(lv["all_rmse"])
        except Exception as exc:
            d["live_v1"] = f"raised {type(exc).__name__}: {exc}"
        hard[label] = d
    out["probes"]["error_handling"] = hard
    print(json.dumps(hard, indent=1), flush=True)

    # ------ the phase-convention claim, checked column by column
    rad = np.radians(ang)
    per_term = []
    for j in range(7):
        amber = 1.0 + np.cos(MULT[j] * rad - math.radians(OFFS[j]))
        rotp = 1.0 + np.cos(MULT[j] * (rad - math.radians(OFFS[j])))
        per_term.append({"index": j, "mult": MULT[j], "offset": OFFS[j],
                         "max_abs_column_diff": float(np.max(np.abs(amber - rotp)))})
    activated = sorted({j for s in SEQ for j in s})
    out["convention_check"] = {
        "per_term": per_term,
        "terms_that_would_differ": [t["index"] for t in per_term
                                    if t["max_abs_column_diff"] > 1e-12],
        "terms_never_activated": [j for j in range(7) if j not in activated],
        "max_abs_column_diff_over_activated": max(
            t["max_abs_column_diff"] for t in per_term if t["index"] in activated),
    }
    print("convention:", json.dumps(out["convention_check"]["terms_that_would_differ"]),
          json.dumps(out["convention_check"]["terms_never_activated"]),
          out["convention_check"]["max_abs_column_diff_over_activated"], flush=True)

    with open(os.path.join(HERE, "data", "A3_v1_regression.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", os.path.join(HERE, "data", "A3_v1_regression.json"))


if __name__ == "__main__":
    main()
