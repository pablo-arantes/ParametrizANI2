"""How faithful is the frcmod export, really? (audit A, finding P2)

`reports/SUMMARY.md` and `reports/validation.md` say the export is faithful
to **6e-05 kcal/mol, 800x inside the 0.05 target**. Audit A measures
**1.27e-03** for the reference configuration -- 21x larger, ~40x inside the
target rather than 800x -- and attributes all of it to the frcmod's
four-decimal text format.

This module re-measures it without needing `tleap` or OpenMM, by isolating
exactly the quantity in question. For each shipped export it evaluates the
torsion correction twice over the whole grid:

* from the **fitted** `ParameterSet` objects (full float precision), and
* from the parameters **as written in the frcmod** and read back.

A constant offset between the two is harmless -- the export cannot represent
the fit's additive constant `c0` and is not meant to -- so the error is the
**non-constant** part, `max|d - mean(d)|`, which is what "faithful to
6e-05" is a claim about.

This measures the text round trip only. It cannot see what `tleap` does to
`PHASE`, so it is a *lower* bound on total export error; audit A's prmtop
comparison found the residual beyond text precision to be 1.3e-05-5.4e-05,
i.e. negligible beside the rounding.

Run as ``python -m benchmarks.validation.export_faithfulness``.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

#: (config name) -> (molecule, fit builder, exported frcmod, design mode)
CONFIGS = (
    ("butanol raw (reference config)", "butanol", "reference_fit",
     "butanol_fitted.frcmod", "shared"),
    ("butanol + auto ridge (ships)", "butanol", "ridged_fit",
     "butanol_fitted_ridge.frcmod", "shared"),
    ("butanol nominal", "butanol", "nominal_fit",
     "butanol_fitted_nominal.frcmod", "nominal"),
    ("butane raw", "butane", "reference_fit",
     "butane_fitted.frcmod", "shared"),
    # Since A-P1 (2026-12-08) butane's automatic ridge does not fire -- its
    # unregularised shared fit already sits at a cancellation ratio of 8.33,
    # below cancellation_warn=10 -- so ``ridged_fit("butane")`` IS
    # ``reference_fit`` and this frcmod is byte-identical to
    # ``butane_fitted.frcmod``.  It is still exported and still committed,
    # because audit M 5.1 asked for a committed artefact behind every cell of
    # the auto-ridge table and the configuration is still offered:
    #     build_force_fields("butane", legs=["fitted_ridge"])
    ("butane + auto ridge", "butane", "ridged_fit",
     "butane_fitted_ridge.frcmod", "shared"),
    ("ccssco raw", "ccssco", "reference_fit",
     "ccssco_fitted.frcmod", "shared"),
    ("ccssco + auto ridge", "ccssco", "ridged_fit",
     "ccssco_fitted_ridge.frcmod", "shared"),
)

#: the claim under test, from reports/SUMMARY.md and reports/validation.md
PUBLISHED_CLAIM = 6e-05
#: the target both documents measure that claim against
TARGET = 0.05


def _repo_root() -> str:
    return os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )


def _series_total(parameter_sets, blocks) -> np.ndarray:
    """Total torsion correction over the grid, summed over every instance.

    ``blocks[key]`` is ``(N, n_instances)``: every instance carrying that
    quartet key gets the key's own series, which is what both the fit and
    AMBER do.
    """
    total: Optional[np.ndarray] = None
    for key, angles in blocks.items():
        ps = parameter_sets.get(key)
        if ps is None:
            continue
        contrib = np.zeros(angles.shape[0], dtype=float)
        for col in range(angles.shape[1]):
            contrib += np.asarray(ps.energy(angles[:, col]), dtype=float)
        total = contrib if total is None else total + contrib
    if total is None:
        raise AssertionError("no quartet key in the export matched the grid")
    return total


#: decimal counts to sweep (PHASE at ``max(4, PK - 1)``).  4 was
#: `topology.DEFAULT_PK_DECIMALS`, the path that writes the shipped exports,
#: until 2026-12-09; 7 (with 6 phase decimals) is what
#: `fitting.frcmod_dihe_lines` writes, whose docstring says it uses "more
#: digits than a hand-made frcmod so that a text round trip costs ~1e-7
#: kcal/mol rather than ~1e-5", and what the shipping path writes now (owner
#: decision of 2026-12-09, DESIGN 3.8h).  The sweep keeps both ends, so the
#: decimals change can be read off a row on its own.
DECIMAL_SWEEP = (4, 5, 6, 7, 8)


def _rounded_sets(parameter_sets, pk_decimals: int, phase_decimals: int):
    """The fitted sets as a text writer at this precision would store them."""
    from dataclasses import replace

    from parametrizani2.topology import fold_to_positive_pk, phase_in_range

    out = {}
    for key, ps in parameter_sets.items():
        terms = []
        for t in ps.terms:
            folded = fold_to_positive_pk(t)
            terms.append(replace(
                folded,
                pk=round(float(folded.pk), pk_decimals),
                phase=round(
                    phase_in_range(folded.phase, phase_decimals),
                    phase_decimals,
                ),
            ))
        out[key] = replace(ps, terms=terms)
    return out


def measure(label: str, molecule: str, builder: str, frcmod: str,
            design_mode: str) -> Dict[str, Any]:
    """One configuration: fitted series vs the same series read back."""
    from benchmarks.md_populations import forcefield
    from benchmarks.validation import gtfit
    from parametrizani2.topology import read_frcmod

    gt, _sysinfo, res, rmse = getattr(forcefield, builder)(molecule)
    path = os.path.join(
        _repo_root(), "benchmarks", "md_populations", "exported", frcmod
    )
    if not os.path.exists(path):
        return {"label": label, "error": f"missing export: {frcmod}"}

    written = read_frcmod(path)
    blocks = gtfit.angle_blocks(gt, design_mode, "mm")

    exact = _series_total(res.parameter_sets, blocks)
    rounded = _series_total(written, blocks)
    d = exact - rounded
    finite = np.isfinite(d)
    d = d[finite]

    # the representable quantum of the text format, for attribution
    from parametrizani2.topology import DEFAULT_PHASE_DECIMALS, DEFAULT_PK_DECIMALS

    n_terms = sum(len(ps.terms) for ps in written.values())
    max_pk = max(
        (abs(t.pk) for ps in written.values() for t in ps.terms), default=0.0
    )

    # what writing more digits would buy, measured rather than assumed
    def err_at(pk_dec: int, phase_dec: int) -> float:
        sim = _rounded_sets(res.parameter_sets, pk_dec, phase_dec)
        ds = exact - _series_total(sim, blocks)
        ds = ds[np.isfinite(ds)]
        return float(np.max(np.abs(ds - np.mean(ds))))

    sweep = {str(dec): err_at(dec, max(4, dec - 1)) for dec in DECIMAL_SWEEP}

    # Which of the two roundings dominates?  A 1e-4 deg phase error on a
    # 1633 kcal/mol amplitude is not the same size as a 1e-4 kcal/mol
    # amplitude error.  Measured at the precision the shipping writer uses
    # (`topology.DEFAULT_PK_DECIMALS` / `DEFAULT_PHASE_DECIMALS`, 7 / 6 since
    # the owner decision of 2026-12-09) and, separately, at the superseded
    # 4 / 4, so the decimals change can be read off on its own.
    attribution = {
        "pk_only": err_at(DEFAULT_PK_DECIMALS, 12),
        "phase_only": err_at(12, DEFAULT_PHASE_DECIMALS),
        "both": err_at(DEFAULT_PK_DECIMALS, DEFAULT_PHASE_DECIMALS),
    }
    attribution_at_4 = {
        "pk_only": err_at(4, 12),
        "phase_only": err_at(12, 4),
        "both": err_at(4, 4),
    }

    return {
        "label": label,
        "molecule": molecule,
        "builder": builder,
        "frcmod": frcmod,
        "design_mode": design_mode,
        "rmse": float(rmse),
        "decimal_sweep": sweep,
        "attribution": attribution,
        "attribution_at_4_decimals": attribution_at_4,
        "sum_abs_pk": float(res.sum_abs_pk),
        "max_abs_pk": float(res.max_abs_pk),
        "n_terms": int(n_terms),
        "max_pk_written": float(max_pk),
        "pk_decimals": int(DEFAULT_PK_DECIMALS),
        "phase_decimals": int(DEFAULT_PHASE_DECIMALS),
        # the number the documents claim: the committed frcmod, read back
        "nonconstant_error": float(np.max(np.abs(d - np.mean(d)))),
        # the same fit had it been written at the superseded 4 / 4
        "nonconstant_error_at_4_decimals": attribution_at_4["both"],
        "constant_offset": float(np.mean(d)),
        "offset_spread": float(np.max(d) - np.min(d)),
        "n_nodes": int(d.size),
    }


def run(configs=CONFIGS) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = [measure(*c) for c in configs]
    good = [r for r in rows if "error" not in r]
    worst = max((r["nonconstant_error"] for r in good), default=float("nan"))
    ref = next(
        (r for r in good if r["builder"] == "reference_fit"
         and r["molecule"] == "butanol"),
        None,
    )
    return {
        "rows": rows,
        "published_claim": PUBLISHED_CLAIM,
        "target": TARGET,
        "worst_nonconstant_error": float(worst),
        "reference_config_error": (
            float(ref["nonconstant_error"]) if ref else float("nan")
        ),
        "margin_claimed": TARGET / PUBLISHED_CLAIM,
        "margin_for_reference_config": (
            TARGET / ref["nonconstant_error"] if ref else float("nan")
        ),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="reports/data/export_faithfulness.json")
    args = ap.parse_args(argv)

    result = run()
    print(f"{'configuration':<34s} {'sum|PK|':>11s} {'max|PK|':>10s} "
          f"{'error':>10s} {'margin':>8s}")
    for r in result["rows"]:
        if "error" in r:
            print(f"{r['label']:<34s} {r['error']}")
            continue
        print(f"{r['label']:<34s} {r['sum_abs_pk']:11.2f} "
              f"{r['max_abs_pk']:10.2f} {r['nonconstant_error']:10.2e} "
              f"{TARGET / r['nonconstant_error']:8.0f}x")
    from parametrizani2.topology import DEFAULT_PHASE_DECIMALS, DEFAULT_PK_DECIMALS

    print(f"\nwhich rounding dominates (at the shipped {DEFAULT_PK_DECIMALS} PK / "
          f"{DEFAULT_PHASE_DECIMALS} PHASE decimals):")
    print(f"{'configuration':<34s} {'PK only':>10s} {'PHASE only':>11s} {'both':>10s}")
    for r in result["rows"]:
        if "error" in r:
            continue
        a = r["attribution"]
        print(f"{r['label']:<34s} {a['pk_only']:10.2e} "
              f"{a['phase_only']:11.2e} {a['both']:10.2e}")
    print("\ntext precision sweep (non-constant error by PK decimals):")
    print(f"{'configuration':<34s} " + " ".join(
        f"{d:>9d}" for d in DECIMAL_SWEEP))
    for r in result["rows"]:
        if "error" in r:
            continue
        print(f"{r['label']:<34s} " + " ".join(
            f"{r['decimal_sweep'][str(d)]:9.2e}" for d in DECIMAL_SWEEP))
    print(f"\npublished claim: {PUBLISHED_CLAIM:.0e} "
          f"({result['margin_claimed']:.0f}x inside the {TARGET} target)")
    print(f"reference config measures "
          f"{result['reference_config_error']:.2e} "
          f"({result['margin_for_reference_config']:.0f}x inside)")

    out = os.path.join(_repo_root(), args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
