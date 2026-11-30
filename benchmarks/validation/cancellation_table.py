"""Re-measure DESIGN 3.8a's cancellation table from the code and the frcmods.

Audit M 3.1 reports that six cells of the DESIGN 3.8a table disagree with the
committed data, all in the butane and 1-butanol rows.  The thresholds
``cancellation_warn`` and ``cancellation_severe`` are documented as "set from
that table", so the table is load-bearing and not decoration.

This module measures each row **twice, independently**:

1. from the fit itself -- ``FitResult.sum_abs_pk`` / ``max_abs_pk`` /
   ``correction_range`` / ``cancellation_ratio``, produced by re-running the
   published recipes in ``benchmarks.md_populations.forcefield``
   (``reference_fit`` for ``shared``, ``nominal_fit`` for ``nominal``);
2. from the **exported frcmod on disk**, by parsing it with
   ``topology.read_frcmod`` and recomputing ``sum|PK|/IDIVF`` and
   ``max|PK|/IDIVF`` the way ``fitting._cancellation_probe`` defines them.

Agreement between (1) and (2) is the point: it shows the number in the table
is a property of the shipped force field and not of a particular re-run.  The
correction range has no frcmod counterpart -- it is a property of the
surface, not of the parameters -- so it is reported from the fit alone and
cross-checked against the committed MD JSONs where those exist.

Run as ``python -m benchmarks.validation.cancellation_table``.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np

#: the three grid molecules DESIGN 3.8a tabulates, in its own row order
MOLECULES = ("butane", "butanol", "ccssco")

#: exported frcmod basenames: ``shared`` is the unsuffixed export
FRCMOD = {
    ("butane", "shared"): "butane_fitted.frcmod",
    ("butane", "nominal"): "butane_fitted_nominal.frcmod",
    ("butanol", "shared"): "butanol_fitted.frcmod",
    ("butanol", "nominal"): "butanol_fitted_nominal.frcmod",
    ("ccssco", "shared"): "ccssco_fitted.frcmod",
    ("ccssco", "nominal"): "ccssco_fitted_nominal.frcmod",
}

#: Committed records of the same diagnostics, as **explicit** paths.
#:
#: These have to be explicit.  A recursive "first key called
#: ``energy_range_over_grid``" search finds the *per-atom-type* sub-record
#: first -- for butane that is 2204.3770, the range of one type's own
#: contribution, not of the total correction -- and reports it as the table's
#: number.  The total lives under the ``__total__`` key, and the ``nominal``
#: variant under ``fitted_nominal``.
PUBLISHED: Dict[tuple, List[tuple]] = {
    ("butane", "shared"): [
        ("reports/data/md_populations_butane_forces.json",
         ("cancellation", "fitted", "__total__"),
         {"correction_range": "energy_range_over_grid",
          "sum_abs_pk": "sum_abs_pk",
          "cancellation_ratio": "cancellation_ratio"}),
    ],
    ("butane", "nominal"): [
        ("reports/data/md_populations_butane_forces.json",
         ("cancellation", "fitted_nominal", "__total__"),
         {"correction_range": "energy_range_over_grid",
          "sum_abs_pk": "sum_abs_pk",
          "cancellation_ratio": "cancellation_ratio"}),
    ],
    ("butanol", "shared"): [
        ("reports/data/md_populations_butanol_forces.json",
         ("cancellation", "fitted", "__total__"),
         {"correction_range": "energy_range_over_grid",
          "sum_abs_pk": "sum_abs_pk",
          "cancellation_ratio": "cancellation_ratio"}),
        ("reports/data/item9b_md_butanol.json",
         ("force_fields", "fitted", "diagnostics", "fit"),
         {"correction_range": "correction_range"}),
    ],
    ("butanol", "nominal"): [
        ("reports/data/md_populations_butanol_forces.json",
         ("cancellation", "fitted_nominal", "__total__"),
         {"correction_range": "energy_range_over_grid",
          "sum_abs_pk": "sum_abs_pk",
          "cancellation_ratio": "cancellation_ratio"}),
    ],
    ("ccssco", "shared"): [
        ("reports/data/md_populations_ccssco_forces.json",
         ("cancellation", "fitted", "__total__"),
         {"correction_range": "energy_range_over_grid",
          "sum_abs_pk": "sum_abs_pk",
          "cancellation_ratio": "cancellation_ratio"}),
        ("reports/data/item9b_md_ccssco.json",
         ("force_fields", "fitted", "diagnostics", "fit"),
         {"correction_range": "correction_range"}),
    ],
    ("ccssco", "nominal"): [
        ("reports/data/md_populations_ccssco_forces.json",
         ("cancellation", "fitted_nominal", "__total__"),
         {"correction_range": "energy_range_over_grid",
          "sum_abs_pk": "sum_abs_pk",
          "cancellation_ratio": "cancellation_ratio"}),
    ],
}

#: DESIGN 3.8a as it currently stands, **as the literal strings it prints**.
#: Keyed ``(molecule, mode) -> (sum|PK|, max|PK|, corr range, ratio)``.
#:
#: Strings and not floats, because the table prints its ratio column at three
#: different precisions ("991", "18.2", "0.5") and a fixed column precision
#: would convict "1043" of being wrong about 1042.7285.  Each cell is judged
#: at the precision that cell itself claims.
#: The ``cond`` column is included because DESIGN tabulates it and because
#: ``cond_warn`` is the other threshold documented as "set from that table".
#: The audit checked the four amplitude columns only.
DESIGN_TABLE: Dict[tuple, tuple] = {
    ("butane", "nominal"): ("1.015", "1.70", "1.50", "3.13", "0.5"),
    ("butane", "shared"): ("9.17e5", "3114.86", "1103.66", "3.66", "991"),
    ("butanol", "nominal"): ("1.034", "4.45", "1.51", "6.80", "0.7"),
    ("butanol", "shared"): ("5.29e4", "7123.86", "1632.96", "7.10", "1043"),
    ("ccssco", "nominal"): ("1.059", "11.24", "2.58", "15.04", "0.7"),
    ("ccssco", "shared"): ("1.76e2", "291.74", "75.46", "15.99", "18.2"),
}

COLUMNS = ("cond", "sum_abs_pk", "max_abs_pk", "correction_range",
           "cancellation_ratio")


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def exported_dir() -> str:
    return os.path.join(
        _repo_root(), "benchmarks", "md_populations", "exported"
    )


def pk_from_frcmod(path: str) -> Dict[str, float]:
    """``sum|PK|/IDIVF`` and ``max|PK|/IDIVF`` from an exported frcmod.

    Recomputed here the way ``fitting._cancellation_probe`` defines them --
    per term, divided by that term's own ``IDIVF`` -- so the frcmod is an
    independent witness to the fit's own diagnostic rather than a restatement
    of it.
    """
    from parametrizani2.topology import read_frcmod

    sets = read_frcmod(path)
    pks: List[float] = []
    for ps in sets.values():
        for term in ps.terms:
            idivf = max(1, int(getattr(term, "idivf", 1) or 1))
            pks.append(abs(float(term.pk)) / idivf)
    return {
        "sum_abs_pk": float(np.sum(pks)) if pks else 0.0,
        "max_abs_pk": float(np.max(pks)) if pks else 0.0,
        "n_terms": len(pks),
    }


def _dig(blob: Any, path) -> Optional[dict]:
    """Follow an explicit key path; None if any step is missing."""
    cur = blob
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur if isinstance(cur, dict) else None


def published_for(molecule: str, mode: str) -> List[Dict[str, Any]]:
    """Every committed record of this row's diagnostics, by explicit path."""
    out: List[Dict[str, Any]] = []
    for rel, path, mapping in PUBLISHED.get((molecule, mode), []):
        full = os.path.join(_repo_root(), rel)
        if not os.path.exists(full):
            continue
        with open(full) as fh:
            blob = json.load(fh)
        rec = _dig(blob, path)
        if rec is None:
            continue
        vals = {
            col: float(rec[key])
            for col, key in mapping.items()
            if isinstance(rec.get(key), (int, float))
        }
        if vals:
            out.append({
                "source": rel,
                "path": "/".join(path),
                "values": vals,
            })
    return out


def measure(molecule: str, mode: str) -> Dict[str, Any]:
    """One row of the table, measured from the fit and from the frcmod."""
    from benchmarks.md_populations import forcefield

    if mode == "shared":
        _gt, _sysinfo, res, rmse = forcefield.reference_fit(molecule)
    elif mode == "nominal":
        _gt, _sysinfo, res, rmse = forcefield.nominal_fit(molecule)
    else:
        raise ValueError(mode)

    row: Dict[str, Any] = {
        "molecule": molecule,
        "mode": mode,
        "rmse": float(rmse),
        "cond": float(getattr(res, "condition_number", float("nan"))),
        "fit": {
            "sum_abs_pk": float(res.sum_abs_pk),
            "max_abs_pk": float(res.max_abs_pk),
            "correction_range": float(res.correction_range),
            "cancellation_ratio": float(res.cancellation_ratio),
        },
    }

    name = FRCMOD.get((molecule, mode))
    path = os.path.join(exported_dir(), name) if name else None
    if path and os.path.exists(path):
        row["frcmod"] = pk_from_frcmod(path)
        row["frcmod"]["path"] = os.path.relpath(path, _repo_root())
        row["frcmod_agrees"] = {
            k: bool(
                abs(row["frcmod"][k] - row["fit"][k])
                <= 1e-3 + 1e-6 * abs(row["fit"][k])
            )
            for k in ("sum_abs_pk", "max_abs_pk")
        }
    else:
        row["frcmod"] = None
        row["frcmod_agrees"] = None

    pub = published_for(molecule, mode)
    row["published"] = pub
    row["published_agrees"] = {
        rec["source"]: {
            col: bool(abs(val - row["fit"][col])
                      <= 1e-6 + 1e-6 * abs(row["fit"][col]))
            for col, val in rec["values"].items()
        }
        for rec in pub
    }

    design = DESIGN_TABLE.get((molecule, mode))
    if design is not None:
        got = (row["cond"],) + tuple(row["fit"][c] for c in COLUMNS[1:])
        row["design_says"] = list(design)
        row["design_wrong"] = [
            not printable_as(g, s) for g, s in zip(got, design)
        ]
        row["design_should_say"] = [
            render_like(g, s) for g, s in zip(got, design)
        ]
    return row


def _decimals_of(printed: str) -> int:
    return len(printed.split(".")[1]) if "." in printed else 0


def _sigfigs_of(printed: str) -> int:
    """Significant digits in a scientific-notation cell: ``9.17e5`` -> 3."""
    mantissa = printed.split("e")[0].split("E")[0]
    return len(mantissa.replace("-", "").replace(".", "").lstrip("0")) or 1


def render_like(measured: float, printed: str) -> str:
    """``measured`` printed the way ``printed`` prints itself.

    DESIGN's ``cond`` column mixes fixed-point (``1.015``) with scientific
    notation (``9.17e5``), so the rendering has to follow the cell rather
    than the column.
    """
    if "e" in printed.lower():
        return f"{measured:.{_sigfigs_of(printed) - 1}e}"
    return f"{measured:.{_decimals_of(printed)}f}"


def printable_as(measured: float, printed: str) -> bool:
    """Is ``printed`` a defensible rendering of ``measured``?

    Generous to the document on purpose, in two ways.  The precision is taken
    from the cell itself, so "1043" is judged at 0 decimals and "0.5" at one.
    And a cell counts as right if it is the correctly **rounded** value *or*
    the correctly **truncated** one, because DESIGN 3.8a mixes those
    conventions (it prints 0.5 for 0.5511 but 991 for 990.98) and a
    formatting convention is not an error.

    So the count this produces is a **lower bound** on the discrepancy.
    """
    if "e" in printed.lower():
        # scientific notation: judge at the mantissa's significant digits
        sig = _sigfigs_of(printed)
        return f"{measured:.{sig - 1}e}" == f"{float(printed):.{sig - 1}e}"
    decimals = _decimals_of(printed)
    scale = 10.0 ** decimals
    want = float(printed)
    rounded = round(measured, decimals)
    truncated = int(measured * scale) / scale
    tol = 1e-9 * max(1.0, abs(measured))
    return (abs(want - rounded) <= tol) or (abs(want - truncated) <= tol)


def run(molecules=MOLECULES, modes=("nominal", "shared")) -> Dict[str, Any]:
    rows = [measure(m, mode) for m in molecules for mode in modes]
    n_wrong = sum(sum(r.get("design_wrong") or []) for r in rows)
    return {
        "rows": rows,
        "n_design_cells_wrong": int(n_wrong),
        "columns": list(COLUMNS),
    }


def _fmt(row: Dict[str, Any]) -> str:
    f = row["fit"]
    wrong = row.get("design_wrong") or [False] * len(COLUMNS)
    design = row.get("design_says") or ["?"] * len(COLUMNS)
    cells = []
    for val, d, bad in zip([row["cond"]] + [f[c] for c in COLUMNS[1:]],
                           design, wrong):
        mark = f" (DESIGN: {d})" if bad else ""
        cells.append(f"{val:.4f}{mark}")
    return (
        f"{row['molecule']:>8s} {row['mode']:>8s}  "
        + "  ".join(cells)
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="reports/data/cancellation_table.json")
    ap.add_argument("--molecules", nargs="*", default=list(MOLECULES))
    args = ap.parse_args(argv)

    result = run(tuple(args.molecules))
    print("molecule     mode  cond  sum|PK|/IDIVF  max|PK|  "
          "corr.range  ratio")
    for row in result["rows"]:
        print(_fmt(row))
        fa = row.get("frcmod_agrees")
        if fa is not None and not all(fa.values()):
            print(f"    !! frcmod disagrees with the fit: {fa}")
        elif fa is not None:
            print(f"    frcmod on disk agrees "
                  f"({row['frcmod']['n_terms']} terms): {row['frcmod']['path']}")
        for pr in row.get("published", []):
            agree = row["published_agrees"].get(pr["source"], {})
            flag = "agrees" if all(agree.values()) else f"DISAGREES {agree}"
            vals = ", ".join(f"{c}={v:.7f}" for c, v in sorted(pr["values"].items()))
            print(f"    {pr['source']} [{pr['path']}] {flag}: {vals}")
    print(f"\nDESIGN 3.8a cells wrong: {result['n_design_cells_wrong']}")

    out = os.path.join(_repo_root(), args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(result, fh, indent=2, sort_keys=True)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
