#!/usr/bin/env python
"""Auditor F -- F1 addendum: glue mutants and the instance-keying un-fix.

Three mutants in ``benchmarks/validation/gtfit.py`` (the *measuring stick*
nine test modules use, which has no test of its own) and one that reverts the
pre-audit fix for bug 3 (instance angles keyed by position).  Same harness,
separate output file so it cannot race the main run.

Usage:
    PY=/Users/pabloarantes/miniforge3/envs/pani2-audit/bin/python
    $PY audit/F_mutate_extra.py [G01 ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import F_mutate as H  # noqa: E402

OUT = Path("/Users/pabloarantes/Downloads/ParametrizANI2/audit/data/F_mutations_extra.json")

MUTANTS = [
    (
        "R01", "parametrizani2/fitting.py", "_verify_instance_keying (check c)",
        "REVERTS the pre-audit fix for bug 3: drop check (c), the geometry "
        "re-measurement, which is the only check that sees a permutation of "
        "the NON-driven instances (claimed cost: butanol 0.376 -> 24.20, "
        "ccssco 2.37 -> 134.83 kcal/mol, training RMSE unchanged)",
        "    notes += _verify_instance_keying_against_geometry(\n"
        "        points, instances, settings, mode, tol\n"
        "    )\n"
        "    return notes",
        "    return notes",
    ),
    (
        "G01", "benchmarks/validation/gtfit.py", "angle_blocks (shared branch)",
        "GLUE: off-by-one in the instance -> column mapping of the shared-mode "
        "angle table every shared guard and every published floor is measured "
        "through (same bug class as package bug 3, one level up)",
        "        blocks2.setdefault(ins.quartet_key, []).append(table[:, j])",
        "        blocks2.setdefault(ins.quartet_key, []).append(table[:, j - 1])",
    ),
    (
        "G02", "benchmarks/validation/gtfit.py", "instances_on_zeroed_type_bonds",
        "GLUE: off-by-one on the central bond (q[0],q[1] instead of q[1],q[2]) "
        "in the instance list the DESIGN 6.1 zeroing guard compares against",
        "        if canonical_bond_key(at[q[1]], at[q[2]]) not in driven_bonds:",
        "        if canonical_bond_key(at[q[0]], at[q[1]]) not in driven_bonds:",
    ),
    (
        "G03", "benchmarks/validation/gtfit.py", "measure_instance_angles",
        "GLUE: swapped pair -- 'mm' returns the reference geometry and vice "
        "versa, so every re-measured instance angle comes off the wrong "
        "geometry",
        '    key = {"mm": "geom_mm", "ref": "geom_ref"}[side]',
        '    key = {"mm": "geom_ref", "ref": "geom_mm"}[side]',
    ),
    (
        "M13", "parametrizani2/reference.py", "ReferenceSettings.energy_scale",
        "wrong unit conversion factor: eV and Hartree swapped, a 27x error on "
        "every reference energy; reference.py's own docstring records that this "
        "exact mistake once made an energy 62 kcal/mol too high",
        '        if unit in ("ev", "electronvolt"):\n            return EV_TO_KCAL\n        if unit in ("hartree", "au", "ha"):\n            return HARTREE_TO_KCAL',
        '        if unit in ("ev", "electronvolt"):\n            return HARTREE_TO_KCAL\n        if unit in ("hartree", "au", "ha"):\n            return EV_TO_KCAL',
    ),
]


def main() -> None:
    H.ensure_workspace()
    want = set(sys.argv[1:])
    by_id = {}
    if OUT.is_file():
        by_id = {r["id"]: r for r in json.loads(OUT.read_text()).get("mutants", [])}
    for mid, rel, func, why, old, new in MUTANTS:
        if want and mid not in want:
            continue
        print(f"=== {mid} {rel}:{func}", flush=True)
        H.restore(rel)
        H.apply_bug(rel, old, new)
        try:
            res = H.run_suite(mid)
        finally:
            H.restore(rel)
        res.update(id=mid, module=rel, function=func, why=why,
                   old=old.strip(), new=new.strip())
        res["caught"] = bool(res["counts"].get("failed") or res["counts"].get("error"))
        by_id[mid] = res
        print(f"    {res['summary_line']}  ({res['wall_s']}s)  "
              f"caught={res['caught']}", flush=True)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(
            {"interpreter": H.PY, "base": str(H.BASE), "mutant_dir": str(H.MUT),
             "mutants": [by_id[k] for k in sorted(by_id)]}, indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
