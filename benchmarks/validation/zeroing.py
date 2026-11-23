#!/usr/bin/env python
"""
Phase 3, task 5: the DESIGN 6.1 type-level zeroing invariant, measured.

The invariant: the set of torsions ``mm.py`` zeroes when it computes
``E_MM`` must equal the set ``topology.update_frcmod`` zeroes in the frcmod.
If they differ, ``E_MM`` is missing energy the force field still contains
(or vice versa) and the fitted series silently absorbs the difference -- a
failure no training RMSE reveals.

Stated **per torsion term**, not per quartet key.  The key-set version is
strictly weaker, and this script measures by how much: v1's index-level
zeroing hits the same key set on 1-butanol while leaving terms alive.

``mm.py`` already asserts a term-level invariant internally, but against
``TorsionInventory.zero_targets()`` -- the *predicted* set.  What was never
checked anywhere is the loop to the **actually written frcmod**
(``FrcmodUpdate.zeroed_quartets``), which is a different code path and the
thing that ships.  That is what this script closes.

    python benchmarks/validation/zeroing.py --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.validation.systems import get_system  # noqa: E402

__all__ = [
    "prmtop_proper_terms",
    "zeroing_audit",
    "fitted_sets_for",
]


def prmtop_proper_terms(prmtop_path: str) -> List[Tuple[Tuple[int, int, int, int], str]]:
    """``(atom index quartet, quartet key)`` of every **proper** torsion term.

    Impropers live in the same OpenMM ``PeriodicTorsionForce`` but are not
    proper torsions and are never touched by a frcmod ``DIHE`` record, so
    they are excluded exactly the way ``mm.py`` excludes them: a proper
    torsion's three consecutive pairs are all bonds.
    """
    import openmm as mm
    from openmm import app

    from parametrizani2.mm import read_prmtop_atom_types
    from parametrizani2.topology import canonical_quartet_key

    types = read_prmtop_atom_types(prmtop_path)
    prmtop = app.AmberPrmtopFile(prmtop_path)
    bonds: Set[Tuple[int, int]] = set()
    for a, b in prmtop.topology.bonds():
        i, j = int(a.index), int(b.index)
        bonds.add((min(i, j), max(i, j)))
    system = prmtop.createSystem(nonbondedMethod=app.NoCutoff, constraints=None)

    out: List[Tuple[Tuple[int, int, int, int], str]] = []
    for force in system.getForces():
        if not isinstance(force, mm.PeriodicTorsionForce):
            continue
        for index in range(force.getNumTorsions()):
            p1, p2, p3, p4, *_rest = force.getTorsionParameters(index)
            q = (int(p1), int(p2), int(p3), int(p4))
            ok = len(set(q)) == 4 and all(
                (min(q[k], q[k + 1]), max(q[k], q[k + 1])) in bonds
                for k in range(3)
            )
            if not ok:
                continue
            out.append((q, canonical_quartet_key([types[i] for i in q])))
    return out


def fitted_sets_for(sysinfo) -> Dict[str, Any]:
    """A plausible fitted ``ParameterSet`` per driven quartet.

    The *values* are irrelevant to the zeroing invariant -- what matters is
    which quartets the frcmod writes terms for, and therefore which it has
    to zero first.  One term per set keeps the frcmod readable.
    """
    from parametrizani2.types import FitTerm, ParameterSet

    out = {}
    for spec in sysinfo.specs:
        out[spec.quartet_key] = ParameterSet(
            quartet_key=spec.quartet_key,
            atom_types=sysinfo.inventory.quartet_atom_types.get(
                spec.quartet_key, spec.atom_types
            ),
            terms=[FitTerm(periodicity=3, pk=0.25, phase=0.0, idivf=1)],
            cos_coeffs={3: 0.25},
            sin_coeffs={3: 0.0},
        )
    return out


def zeroing_audit(name: str, zeroing: str = "atom_types") -> Dict[str, Any]:
    """Compare the MM side and the export side, per term and per key."""
    from parametrizani2.mm import MMSettings, RestrainedMinimizer
    from parametrizani2.topology import update_frcmod

    sysinfo = get_system(name)
    inv = sysinfo.inventory
    terms = prmtop_proper_terms(sysinfo.prmtop)

    # --- the MM side ------------------------------------------------------
    mm_error = None
    mm_zeroed_keys: Tuple[str, ...] = ()
    mm_n_zeroed_terms = 0
    mm_n_terms_on_zero_targets = 0
    mm_checked = False
    try:
        minimizer = RestrainedMinimizer(
            sysinfo.prmtop,
            inventory=inv,
            settings=MMSettings(
                zeroing=zeroing,
                # we want the report even when it mismatches, so that the
                # weakness of the key-set comparison can be measured
                on_zeroing_mismatch="warn",
                check_structure=False,
            ),
        )
        rep = minimizer.zeroing
        mm_zeroed_keys = tuple(rep.zeroed_quartet_keys)
        mm_n_zeroed_terms = int(rep.n_zeroed_terms)
        mm_n_terms_on_zero_targets = int(rep.n_terms_on_zero_targets)
        mm_checked = bool(rep.checked)
        n_torsion_terms = int(rep.n_torsion_terms)
        n_improper_terms = int(rep.n_improper_terms)
    except Exception as exc:  # noqa: BLE001
        mm_error = repr(exc)
        n_torsion_terms = len(terms)
        n_improper_terms = -1

    # --- the export side --------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        out_frcmod = os.path.join(tmp, "fitted.frcmod")
        upd = update_frcmod(
            sysinfo.frcmod,
            fitted_sets_for(sysinfo),
            out_frcmod,
            inventory=inv,
            zero_scope="central_bond",
        )
        frcmod_text = open(out_frcmod).read()

    frcmod_zeroed = set(upd.zeroed_quartets)
    frcmod_fitted = set(upd.fitted_quartets)
    expected = set(inv.zero_targets(inv.driven_quartet_keys))

    # The invariant is NOT `mm_zeroed == FrcmodUpdate.zeroed_quartets`:
    # update_frcmod reports the fitted quartets separately, because they get
    # fitted terms written rather than zeros.  Both sides nevertheless have
    # their GAFF energy removed, so the set E_MM must be missing is the
    # UNION.  See the report for why this matters.
    frcmod_gaff_removed = frcmod_zeroed | frcmod_fitted

    # --- the per-term comparison -----------------------------------------
    n_terms_frcmod_zeroes = sum(1 for _q, k in terms if k in frcmod_zeroed)
    n_terms_frcmod_fitted = sum(1 for _q, k in terms if k in frcmod_fitted)
    n_terms_gaff_removed = sum(1 for _q, k in terms if k in frcmod_gaff_removed)
    n_terms_expected = sum(1 for _q, k in terms if k in expected)
    mm_zeroed_set = set(mm_zeroed_keys)
    key_sets_equal = mm_zeroed_set == frcmod_gaff_removed
    key_sets_equal_naive = mm_zeroed_set == frcmod_zeroed

    # --- independent per-term reimplementation of the zeroing rule --------
    # Rather than deriving the per-term answer from mm.py's own counters,
    # re-decide every term here from the documented rule.  That makes the
    # count a cross-check of mm.py instead of a restatement of it.
    from parametrizani2.topology import canonical_bond_key

    at = list(sysinfo.atom_types)
    driven_type_bonds = {
        canonical_bond_key(at[q[1]], at[q[2]]) for q in sysinfo.dihedrals
    }
    driven_index_bonds = {
        tuple(sorted((int(q[1]), int(q[2])))) for q in sysinfo.dihedrals
    }

    def _mm_would_zero(q: Tuple[int, int, int, int]) -> bool:
        if zeroing == "atom_types":
            return canonical_bond_key(at[q[1]], at[q[2]]) in driven_type_bonds
        return tuple(sorted((q[1], q[2]))) in driven_index_bonds

    independent_hits = [(q, k) for q, k in terms if _mm_would_zero(q)]
    terms_left_alive = [
        (q, k) for q, k in terms
        if k in frcmod_gaff_removed and not _mm_would_zero(q)
    ]
    terms_over_zeroed = [
        (q, k) for q, k in terms
        if _mm_would_zero(q) and k not in frcmod_gaff_removed
    ]
    return {
        "molecule": name,
        "zeroing_mode": zeroing,
        "n_proper_torsion_terms": n_torsion_terms,
        "n_improper_terms": n_improper_terms,
        "n_instances_in_inventory": inv.n_instances,
        "driven_quartet_keys": list(inv.driven_quartet_keys),
        "mm_error": mm_error,
        "mm_checked": mm_checked,
        "mm_zeroed_quartet_keys": sorted(mm_zeroed_set),
        "mm_n_zeroed_terms": mm_n_zeroed_terms,
        "mm_n_terms_on_zero_targets": mm_n_terms_on_zero_targets,
        "frcmod_zeroed_quartets": sorted(frcmod_zeroed),
        "frcmod_fitted_quartets": sorted(frcmod_fitted),
        "frcmod_gaff_removed_quartets": sorted(frcmod_gaff_removed),
        "frcmod_added_zero_quartets": sorted(upd.added_zero_quartets),
        "frcmod_zeroed_wildcards": sorted(upd.zeroed_wildcards),
        "inventory_zero_targets": sorted(expected),
        "n_terms_the_frcmod_zeroes": n_terms_frcmod_zeroes,
        "n_terms_carrying_fitted_quartets": n_terms_frcmod_fitted,
        "n_terms_gaff_removed_by_frcmod": n_terms_gaff_removed,
        "n_terms_on_inventory_zero_targets": n_terms_expected,
        "key_sets_equal": key_sets_equal,
        "key_sets_equal_naive_zeroed_only": key_sets_equal_naive,
        "term_counts_equal": mm_n_zeroed_terms == n_terms_gaff_removed,
        "n_terms_independently_recomputed": len(independent_hits),
        "independent_count_matches_mm": len(independent_hits) == mm_n_zeroed_terms,
        "n_terms_left_alive_by_mm": len(terms_left_alive),
        "terms_left_alive_by_mm": [
            {"quartet": list(q), "key": k} for q, k in terms_left_alive
        ],
        "n_terms_over_zeroed_by_mm": len(terms_over_zeroed),
        "terms_over_zeroed_by_mm": [
            {"quartet": list(q), "key": k} for q, k in terms_over_zeroed
        ],
        "frcmod_warnings": list(upd.warnings),
        "frcmod_dihe_zero_lines": [
            ln for ln in frcmod_text.splitlines()
            if ln.strip() and "0.000" in ln and "-" in ln[:12]
        ][:40],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecules", default="butanol,ccssco,butane")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    out: Dict[str, Any] = {"audits": []}
    for name in [m.strip() for m in args.molecules.split(",") if m.strip()]:
        for mode in ("atom_types", "atom_indices"):
            rec = zeroing_audit(name, mode)
            out["audits"].append(rec)
            print("=" * 74)
            print(f"{name}  zeroing={mode}")
            print(f"  proper torsion terms in prmtop : "
                  f"{rec['n_proper_torsion_terms']}"
                  f"  (+{rec['n_improper_terms']} impropers)")
            print(f"  driven quartets                : "
                  f"{rec['driven_quartet_keys']}")
            print(f"  frcmod: zeroed {len(rec['frcmod_zeroed_quartets'])} + fitted "
                  f"{len(rec['frcmod_fitted_quartets'])} = GAFF removed from "
                  f"{len(rec['frcmod_gaff_removed_quartets'])} quartet(s)")
            print(f"    {rec['frcmod_gaff_removed_quartets']}")
            print(f"  mm.py zeroed quartets  ({len(rec['mm_zeroed_quartet_keys'])}) : "
                  f"{rec['mm_zeroed_quartet_keys']}")
            print(f"  KEY SETS EQUAL (union)         : {rec['key_sets_equal']}")
            print(f"  key sets equal (naive, zeroed only, as the brief states "
                  f"it): {rec['key_sets_equal_naive_zeroed_only']}")
            print(f"  terms: frcmod zeroes {rec['n_terms_the_frcmod_zeroes']}"
                  f" + fitted {rec['n_terms_carrying_fitted_quartets']}"
                  f" = {rec['n_terms_gaff_removed_by_frcmod']} GAFF-removed")
            print(f"  terms mm.py zeroed             : {rec['mm_n_zeroed_terms']}")
            print(f"  TERM COUNTS EQUAL              : {rec['term_counts_equal']}")
            if rec["n_terms_left_alive_by_mm"]:
                print(f"  *** {rec['n_terms_left_alive_by_mm']} term(s) carry GAFF "
                      f"energy in E_MM that the frcmod removes:")
                for t in rec["terms_left_alive_by_mm"]:
                    print(f"        {t['quartet']}  {t['key']}")
            if rec["mm_error"]:
                print(f"  mm side raised: {rec['mm_error']}")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
