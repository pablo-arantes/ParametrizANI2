#!/usr/bin/env python
"""
Phase 3, task 1: INDEPENDENT re-derivation of the ``d = 1`` v1 regression.

Written from v1's published algorithm rather than from ParametrizANI2's
``basis="v1"`` code, so that agreement between the two is evidence rather
than a tautology.  Four implementations are compared on every data set:

1. ``_independent_v1_fit`` below -- a vectorized re-implementation written
   only from the documented model
   ``V(phi) = sum_j c_j (1 + cos(n_j phi - delta_j))`` plus v1's term list,
   run sequences, min-shifting and "largest term set wins" rule;
2. the **frozen** baseline in ``benchmarks/v1_baseline/``;
3. the **live installed** ``parametrizani.dihedral_optimizer`` (v1 itself);
4. ``parametrizani2.fitting.fit_v1_profile`` (the code under test).

It also checks, column by column, the DESIGN section 3.1 claim that v1's
``cos(n*phi - offset)`` and rotprof's ``cos(n*(phi - offset))`` conventions
produce *identical* design matrices on v1's six run sequences, and names
exactly which term would make them differ if it were ever activated.

    python benchmarks/validation/v1_regression.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# v1's own constants, re-typed here on purpose (not imported)
V1_MULT = (0, 1, 1, 2, 2, 3, 6)
V1_OFFSET = (0.0, 0.0, 120.0, 0.0, 120.0, 0.0, 0.0)
V1_SEQUENCES = (
    (3,),
    (0, 3),
    (0, 3, 5),
    (0, 3, 5, 6),
    (0, 1, 3, 5, 6),
    (0, 1, 2, 3, 5, 6),
)
SMALL_REAL = 1.0e-8


# ---------------------------------------------------------------------------
# 1. the independent re-implementation
# ---------------------------------------------------------------------------


def _v1_columns(angles_deg, sequence: Sequence[int],
                convention: str = "v1") -> np.ndarray:
    """Design matrix of one v1 run sequence.

    ``convention="v1"``      -> ``1 + cos(n*phi - offset)``   (the AMBER one)
    ``convention="rotprof"`` -> ``1 + cos(n*(phi - offset))``
    """
    phi = np.radians(np.asarray(angles_deg, dtype=float))
    cols = []
    for j in sequence:
        n = V1_MULT[j]
        off = math.radians(V1_OFFSET[j])
        if convention == "v1":
            cols.append(1.0 + np.cos(n * phi - off))
        elif convention == "rotprof":
            cols.append(1.0 + np.cos(n * (phi - off)))
        else:
            raise ValueError(convention)
    return np.column_stack(cols)


def _independent_v1_fit(
    angles_deg,
    e_ref,
    e_mm=None,
    max_terms: int = 6,
    weights=None,
    convention: str = "v1",
) -> Dict[str, object]:
    """v1's optimization, re-derived.  Per-run RMSE and coefficients."""
    ang = np.asarray(angles_deg, dtype=float)
    ref = np.asarray(e_ref, dtype=float)
    mm = np.zeros_like(ref) if e_mm is None else np.asarray(e_mm, dtype=float)
    w = np.ones_like(ref) if weights is None else np.asarray(weights, dtype=float)

    # v1 min-shifts the reference always, and the MM profile only when its
    # minimum is non-negligible (|min| > SMALL_REAL)
    ref_norm = ref - ref.min()
    mm_min = mm.min()
    mm_norm = mm - mm_min if abs(mm_min) > SMALL_REAL else mm.copy()

    all_rmse: List[float] = []
    all_coeffs: List[np.ndarray] = []
    all_fitted: List[np.ndarray] = []
    for sequence in V1_SEQUENCES[:max_terms]:
        A = _v1_columns(ang, sequence, convention)
        y = ref_norm - mm_norm
        # v1 multiplies *rows* by w (not sqrt(w)): it minimizes sum w^2 r^2
        coeffs, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        fitted = A @ coeffs + mm_norm
        all_coeffs.append(coeffs)
        all_fitted.append(fitted)
        all_rmse.append(float(np.sqrt(np.mean((fitted - ref_norm) ** 2))))
    best = max_terms - 1  # v1: largest term set wins, regardless of RMSE
    return {
        "all_rmse": all_rmse,
        "coefficients": [c.tolist() for c in all_coeffs],
        "best_rmse": all_rmse[best],
        "best_coeffs": all_coeffs[best].tolist(),
        "best_fit": all_fitted[best].tolist(),
        "ref_norm": ref_norm.tolist(),
        "mm_norm": mm_norm.tolist(),
    }


# ---------------------------------------------------------------------------
# 2. data
# ---------------------------------------------------------------------------


def find_v1_dir() -> Optional[str]:
    env = os.environ.get("PANI2_V1_DIR")
    cands = []
    if env:
        cands.append(env)
    cands.append(os.path.join(REPO, "reference", "ParametrizANI_v1"))
    up = REPO
    for _ in range(4):
        up = os.path.dirname(up)
        cands.append(os.path.join(up, "reference", "ParametrizANI_v1"))
    for c in cands:
        if os.path.isfile(os.path.join(c, "examples", "qm.dat")):
            return c
    return None


def load_cases() -> Dict[str, Dict]:
    """The ``d = 1`` data sets DESIGN section 7 names."""
    cases: Dict[str, Dict] = {}
    prof = os.path.join(REPO, "reference", "rotprof_2D",
                        "ANI-2x_rotprof_8_9_10_15.dat")
    ani_angles = None
    if os.path.isfile(prof):
        raw = np.loadtxt(prof)
        ani_angles = raw[:, 0]
    v1 = find_v1_dir()
    if v1:
        ex = os.path.join(v1, "examples")
        qm = np.loadtxt(os.path.join(ex, "qm.dat"))
        mm = np.loadtxt(os.path.join(ex, "mm.dat"))
        cases["qm+mm"] = {"angles": qm[:, 0], "e_ref": qm[:, 1], "e_mm": mm[:, 1]}
        # ani.dat is 25 energies with NO angle column; the matching grid is
        # the angle column of the 25-point ANI-2x_rotprof file (the same scan)
        ani = np.asarray(np.loadtxt(os.path.join(ex, "ani.dat")))
        ani_e = ani[:, 1] if ani.ndim == 2 else ani.ravel()
        if ani_angles is not None and ani_angles.size == ani_e.size:
            cases["ani"] = {"angles": ani_angles, "e_ref": ani_e, "e_mm": None}
        else:
            print(f"  skipping ani.dat: {ani_e.size} energies but no matching "
                  f"angle grid available")
    if ani_angles is not None:
        cases["ani2x_rotprof_1d"] = {
            "angles": ani_angles, "e_ref": raw[:, 1], "e_mm": None,
        }
    # v1's full workflow (vinyl acetate), re-fitted from the frozen profiles
    # v1 itself wrote.  max_terms = 4, as the captured baseline used.
    base = os.path.join(REPO, "benchmarks", "v1_baseline")
    scan = os.path.join(base, "torchani_scan.dat")
    zeroed = os.path.join(base, "mm_energies_zeroed.dat")
    if os.path.isfile(scan) and os.path.isfile(zeroed):
        ref = np.loadtxt(scan)
        mmz = np.loadtxt(zeroed)
        cases["vinyl_acetate_workflow"] = {
            "angles": ref[:, 0], "e_ref": ref[:, 1], "e_mm": mmz[:, 1],
            "max_terms": 4,
            "expect_all_rmse": [3.8719, 0.4571, 0.4500, 0.4474],
            "expect_best_fit_file": os.path.join(base, "optimized_dihedral.dat"),
        }
    return cases


# ---------------------------------------------------------------------------
# 3. the comparisons
# ---------------------------------------------------------------------------


def _live_v1(case, max_terms=6):
    """Call the installed v1 package directly."""
    import tempfile

    from parametrizani.dihedral_optimizer import DihedralOptimizer

    with tempfile.TemporaryDirectory() as tmp:
        opt = DihedralOptimizer(max_terms=max_terms, work_dir=tmp)
        mm = None if case["e_mm"] is None else list(map(float, case["e_mm"]))
        return opt.run_optimization(
            list(map(float, case["angles"])),
            list(map(float, case["e_ref"])),
            mm_energies=mm,
        )


def _pani2(case, max_terms=6):
    from parametrizani2.fitting import fit_v1_profile

    return fit_v1_profile(
        case["angles"], case["e_ref"], case["e_mm"], max_terms=max_terms
    )


def _maxabs(a, b) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def compare_case(name: str, case: Dict, max_terms: int = 6) -> Dict:
    mine = _independent_v1_fit(
        case["angles"], case["e_ref"], case["e_mm"], max_terms=max_terms
    )
    out: Dict[str, object] = {
        "case": name,
        "n_points": int(np.size(case["angles"])),
        "independent": {
            "all_rmse": mine["all_rmse"],
            "best_rmse": mine["best_rmse"],
            "best_coeffs": mine["best_coeffs"],
        },
        "deltas": {},
    }
    deltas: Dict[str, object] = out["deltas"]  # type: ignore[assignment]

    p2 = None
    try:
        p2 = _pani2(case, max_terms)
        deltas["pani2_rmse"] = _maxabs(mine["all_rmse"], p2.all_rmse)
        deltas["pani2_coeffs"] = max(
            _maxabs(c, d) for c, d in zip(mine["coefficients"], p2.coefficients)
        )
        deltas["pani2_best_fit"] = _maxabs(mine["best_fit"], p2.best_fit)
        out["pani2_best_rmse"] = float(p2.best_rmse)
    except Exception as exc:  # noqa: BLE001
        deltas["pani2_error"] = repr(exc)

    try:
        live = _live_v1(case, max_terms)
        deltas["live_v1_rmse"] = _maxabs(mine["all_rmse"], live["all_rmse"])
        deltas["live_v1_coeffs"] = max(
            _maxabs(c, d) for c, d in zip(mine["coefficients"], live["coefficients"])
        )
        deltas["live_v1_best_fit"] = _maxabs(mine["best_fit"], live["best_fit"])
        deltas["live_v1_ref_norm"] = _maxabs(mine["ref_norm"],
                                             live["energies_reference"])
        deltas["live_v1_mm_norm"] = _maxabs(mine["mm_norm"], live["energies_mm"])
        if p2 is not None:
            deltas["live_v1_vs_pani2_rmse"] = _maxabs(live["all_rmse"], p2.all_rmse)
            deltas["live_v1_vs_pani2_coeffs"] = max(
                _maxabs(c, d)
                for c, d in zip(live["coefficients"], p2.coefficients)
            )
    except Exception as exc:  # noqa: BLE001
        deltas["live_v1_error"] = repr(exc)

    exp = case.get("expect_all_rmse")
    if exp is not None:
        # the captured baseline is printed to 4 decimals, so that is the
        # tolerance this particular comparison can carry
        deltas["frozen_printed_rmse_4dp"] = _maxabs(
            np.round(mine["all_rmse"], 4), exp
        )
    ebf = case.get("expect_best_fit_file")
    if ebf and os.path.isfile(ebf):
        curve = np.loadtxt(ebf)
        from parametrizani2.fitting import rmse_relative

        out["v1_written_curve_relative_rmse"] = rmse_relative(
            mine["best_fit"], curve[:, 1]
        )
        deltas["v1_written_curve_abs"] = _maxabs(mine["best_fit"], curve[:, 1])

    frozen = os.path.join(REPO, "benchmarks", "v1_baseline", "qm_mm_baseline.json")
    if name == "qm+mm" and os.path.isfile(frozen):
        with open(frozen) as fh:
            base = json.load(fh)
        deltas["frozen_rmse"] = _maxabs(mine["all_rmse"], base["all_rmse"])
        deltas["frozen_coeffs"] = max(
            _maxabs(c, d) for c, d in zip(mine["coefficients"], base["coefficients"])
        )
        deltas["frozen_best_fit"] = _maxabs(mine["best_fit"], base["best_fit"])
        deltas["frozen_best_rmse"] = abs(mine["best_rmse"] - base["rmse"])
        deltas["frozen_ref_norm"] = _maxabs(mine["ref_norm"], base["ref_norm"])
        deltas["frozen_mm_norm"] = _maxabs(mine["mm_norm"], base["mm_norm"])
    return out


# ---------------------------------------------------------------------------
# 4. the phase-convention claim (DESIGN sections 3.1 and 7)
# ---------------------------------------------------------------------------


def phase_convention_report(angles_deg) -> Dict:
    """Are v1's and rotprof's conventions the same matrix on v1's sequences?

    Also: which ``(mult, offset)`` entries of v1's term list *would* differ
    if they were activated -- that is the actual content of the claim.
    """
    ang = np.asarray(angles_deg, dtype=float)
    per_sequence = []
    worst = 0.0
    for seq in V1_SEQUENCES:
        a = _v1_columns(ang, seq, "v1")
        b = _v1_columns(ang, seq, "rotprof")
        delta = float(np.max(np.abs(a - b)))
        worst = max(worst, delta)
        per_sequence.append({"sequence": list(seq), "max_abs_col_diff": delta})

    per_term = []
    phi = np.radians(ang)
    for j, (n, off) in enumerate(zip(V1_MULT, V1_OFFSET)):
        o = math.radians(off)
        a = 1.0 + np.cos(n * phi - o)
        b = 1.0 + np.cos(n * (phi - o))
        used = any(j in s for s in V1_SEQUENCES)
        per_term.append({
            "index": j, "mult": n, "offset": off,
            "max_abs_diff": float(np.max(np.abs(a - b))),
            "activated_in_any_v1_sequence": used,
        })
    return {
        "max_abs_column_difference_over_all_sequences": worst,
        "per_sequence": per_sequence,
        "per_term": per_term,
        "terms_never_activated": [
            t["index"] for t in per_term if not t["activated_in_any_v1_sequence"]
        ],
        "terms_that_would_differ": [
            {"index": t["index"], "mult": t["mult"], "offset": t["offset"],
             "max_abs_diff": t["max_abs_diff"],
             "activated": t["activated_in_any_v1_sequence"]}
            for t in per_term if t["max_abs_diff"] > 1e-12
        ],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", default=None)
    ap.add_argument("--max-terms", type=int, default=6)
    args = ap.parse_args(argv)

    cases = load_cases()
    if not cases:
        print("no d=1 data sets found (need reference/ParametrizANI_v1)")
        return 1

    results: Dict[str, object] = {"cases": [], "tolerance": 1e-6}
    print("=" * 74)
    print("Phase 3 task 1: independent d=1 v1 regression")
    print("=" * 74)
    worst_overall = 0.0
    for name, case in cases.items():
        res = compare_case(name, case, int(case.get("max_terms", args.max_terms)))
        results["cases"].append(res)  # type: ignore[attr-defined]
        print(f"\n{name}  ({res['n_points']} points)")
        print(f"  independent best RMSE : {res['independent']['best_rmse']:.12f}")
        print("  per-run RMSE          : "
              + "  ".join(f"{r:.10f}" for r in res["independent"]["all_rmse"]))
        for k, v in sorted(res["deltas"].items()):
            if isinstance(v, float):
                worst_overall = max(worst_overall, v)
                flag = "OK  " if v <= 1e-6 else "FAIL"
                print(f"    {flag} max|delta| {k:26s} {v:.3e}")
            else:
                print(f"    ??   {k}: {v}")

    pc = phase_convention_report(cases[list(cases)[0]]["angles"])
    results["phase_convention"] = pc
    results["worst_delta_overall"] = worst_overall
    print("\nphase convention: v1 'cos(n phi - off)' vs rotprof 'cos(n (phi - off))'")
    print("  max |column difference| over v1's six run sequences: "
          f"{pc['max_abs_column_difference_over_all_sequences']:.3e}")
    print("  v1 term indices never activated by any run sequence : "
          f"{pc['terms_never_activated']}")
    print("  terms whose columns WOULD differ if activated:")
    for t in pc["terms_that_would_differ"]:
        print(f"    index {t['index']}  mult={t['mult']} offset={t['offset']:g}"
              f"  max|diff| {t['max_abs_diff']:.4f}  activated={t['activated']}")
    print(f"\nworst |delta| over every comparison: {worst_overall:.3e}"
          f"  (requirement 1e-6)")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
