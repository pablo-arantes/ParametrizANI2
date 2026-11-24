#!/usr/bin/env python
"""The three potentials of pre-audit item 9, built the way the package ships them.

Two of the three legs are AMBER topologies:

``gaff2``
    the **unmodified** GAFF2 topology the ground-truth grid was generated
    against -- ``benchmarks/ground_truth/work/butanol/butanol.prmtop``, i.e.
    ``antechamber -at gaff2 -c bcc`` + ``parmchk2`` + ``tleap``.  This is
    "default GAFF2" for the comparison: same atom order, same AM1-BCC charges,
    same Lennard-Jones, only the torsion terms on the driven central bonds
    differ from the fitted leg.

``fitted``
    the same mol2 and the same baseline frcmod, with the reference fit's
    parameter sets injected by :func:`parametrizani2.topology.update_frcmod`
    and rebuilt by :func:`parametrizani2.topology.generate_amber`.  **The
    point of going through the files is that the thing under test is the
    force field the package actually ships**, not an in-memory correction:
    everything the export can lose (a dropped constant, a wrong ``PN`` sign,
    a quartet that was never zeroed, ``tleap``'s wildcard merge) is in the
    loop.

The fit is the configuration ``reports/CHANGES_PRE_AUDIT.md`` section 2 names
as the reference floor: the fully consistent ``shared`` fit, type-level
zeroing with the type-level instance list, whose full-grid RMSE against ANI-2x
is **0.2158 kcal/mol** against GAFF2's 0.7615.

    python benchmarks/md_populations/forcefield.py --molecule butanol

What this module checks before handing a topology to the MD driver
------------------------------------------------------------------

1. :func:`parametrizani2.topology.verify_frcmod_round_trip` -- the fitted
   ``PK``/``PHASE``/``PN`` survived into both the frcmod and the prmtop, and
   every zeroed quartet really is zero in the prmtop.
2. the rebuilt topology reproduces the fit's **relative** energies over the
   whole 576-node grid (the fitted constant has no slot in an frcmod, so the
   comparison is mean-centred -- see ``topology.py``'s module docstring).

Both are recorded in the returned dict, so a bad export cannot be mistaken
for a bad potential downstream.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

#: where the rebuilt prmtop lands (gitignored: ``work/`` at any depth)
WORK_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "work")

#: the exported frcmod itself **is** committed, so the force field under test
#: is auditable without rerunning anything.  It is small, it is text, and a
#: rerun must reproduce it byte for byte.
EXPORTED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exported")

__all__ = ["FittedForceField", "build_force_fields", "reference_fit"]


@dataclass
class FittedForceField:
    """Everything the MD driver and the report need about one exported FF."""

    name: str
    prmtop: str
    inpcrd: str
    mol2: str
    frcmod: str
    #: fit RMSE against ANI-2x over the full grid, kcal/mol
    fit_rmse: Optional[float] = None
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def reference_fit(name: str = "butanol"):
    """The reference fit of the rebuilt grid: ``(gt, sysinfo, result, rmse)``.

    Exactly the three lines pre-audit item 9 specifies, kept in one place so
    the MD scripts and the tests cannot drift apart.
    """
    from benchmarks.ground_truth.loader import load_ground_truth
    from benchmarks.validation.gtfit import consistent_full_grid_fit
    from benchmarks.validation.systems import cached_only

    gt = load_ground_truth(name, zeroing="type", with_geometries=True)
    sysinfo = cached_only(name)
    if sysinfo is None:
        raise RuntimeError(
            f"no cached GAFF2 topology for {name!r}; build it with "
            f"`python benchmarks/ground_truth/ship_topology.py --molecule {name}`"
        )
    res, rmse = consistent_full_grid_fit(gt, sysinfo)
    return gt, sysinfo, res, float(rmse)


def _grid_export_check(gt, sysinfo, res, prmtop: str) -> Dict[str, Any]:
    """Does the rebuilt topology reproduce the fit over the whole grid?

    Compares, mean-centred over every usable node:

    * ``E_fit`` = ``E_MM`` + the exported AMBER correction, evaluated
      analytically from the fitted parameter sets, and
    * a **single point on the rebuilt prmtop** at the stored geometry.

    The two differ only by what the export loses.  Both are then scored
    against ANI-2x, which is the number the MD comparison inherits.
    """
    from parametrizani2.fitting import amber_correction, rmse_relative
    from parametrizani2.mm import MMSettings, RestrainedMinimizer
    from benchmarks.validation.gtfit import (
        angle_blocks_for,
        instances_on_zeroed_type_bonds,
        measure_instance_angles,
    )

    instances = instances_on_zeroed_type_bonds(gt, sysinfo)
    table = measure_instance_angles(gt, instances, side="mm")
    blocks = angle_blocks_for(instances, table)
    e_mm = np.asarray(gt.e_mm, dtype=float)
    e_analytic = e_mm + amber_correction(res.parameter_sets, blocks)

    # zero_driven=False: the rebuilt prmtop already carries the fitted terms
    # in place of GAFF's, so zeroing them again would undo the export.
    mini = RestrainedMinimizer(
        prmtop, inventory=sysinfo.inventory, zero_driven=False,
        settings=MMSettings(check_structure=False),
    )
    geoms = gt.geometries["geom_mm"]
    ok = gt.mask()
    e_sp = np.full(e_mm.shape, np.nan)
    for i in range(geoms.shape[0]):
        if not ok[i]:
            continue
        mini.set_targets([float(x) for x in gt.arrays["angles_mm"][i]])
        mini._set_positions(np.asarray(geoms[i], dtype=float))
        total, penalty, _ = mini._state()
        e_sp[i] = float(total - penalty)

    good = ok & np.isfinite(e_sp) & np.isfinite(e_analytic)
    e_ref = np.asarray(gt.e_ref, dtype=float)
    return {
        "n_nodes": int(good.sum()),
        "export_loss_rmse": float(
            rmse_relative(e_analytic[good], e_sp[good])
        ),
        "rmse_vs_ani_analytic": float(rmse_relative(e_ref[good], e_analytic[good])),
        "rmse_vs_ani_prmtop": float(rmse_relative(e_ref[good], e_sp[good])),
        "zeroing_on_rebuilt_prmtop": mini.zeroing.describe(),
    }


def build_force_fields(
    name: str = "butanol",
    work_root: Optional[str] = None,
    *,
    check_grid: bool = True,
) -> Dict[str, FittedForceField]:
    """``{"gaff2": ..., "fitted": ...}``, both as real AMBER topologies."""
    from parametrizani2.topology import (
        generate_amber,
        update_frcmod,
        verify_frcmod_round_trip,
    )

    gt, sysinfo, res, rmse = reference_fit(name)
    work = os.path.join(work_root or WORK_ROOT, name)
    os.makedirs(work, exist_ok=True)

    gaff2 = FittedForceField(
        name="gaff2",
        prmtop=sysinfo.prmtop,
        inpcrd=sysinfo.inpcrd,
        mol2=sysinfo.mol2,
        frcmod=sysinfo.frcmod,
        fit_rmse=float(gt.gaff2_baseline_rmse()),
        diagnostics={"source": "unmodified parmchk2/tleap GAFF2 topology"},
    )

    os.makedirs(EXPORTED_DIR, exist_ok=True)
    frcmod = os.path.join(EXPORTED_DIR, f"{name}_fitted.frcmod")
    upd = update_frcmod(
        sysinfo.frcmod, res.parameter_sets, frcmod,
        inventory=sysinfo.inventory, zero_scope="central_bond",
    )
    built = generate_amber(
        sysinfo.mol2, frcmod, os.path.join(work, "amber_fitted"),
        prefix=f"{name}_fitted", force_field="gaff2",
    )
    rt = verify_frcmod_round_trip(
        res.parameter_sets,
        frcmod_file=frcmod,
        prmtop_file=built["prmtop"],
        zeroed_quartets=[
            q for q in upd.zeroed_quartets if q not in res.parameter_sets
        ],
    )
    diag: Dict[str, Any] = {
        "fit": {
            "design_mode": "shared (consistent: type-level zeroing + type-level instances)",
            "rmse_train": float(res.rmse_train),
            "rmse_cv": float(res.rmse_cv),
            "n_params": int(res.n_params),
            "rank": int(res.rank),
            "condition_number": float(res.condition_number),
            "constant": float(res.constant),
            "sum_abs_pk": float(
                sum(abs(t.pk) for ps in res.parameter_sets.values() for t in ps.terms)
            ),
            "max_abs_pk": float(
                max(abs(t.pk) for ps in res.parameter_sets.values() for t in ps.terms)
            ),
            "n_terms": int(
                sum(len(ps.terms) for ps in res.parameter_sets.values())
            ),
            "warnings": list(res.warnings),
        },
        "frcmod_update": {
            "fitted_quartets": list(upd.fitted_quartets),
            "zeroed_quartets": list(upd.zeroed_quartets),
            "added_zero_quartets": list(upd.added_zero_quartets),
            "warnings": list(upd.warnings),
        },
        "round_trip": {"ok": bool(rt.ok), "messages": list(rt.messages)},
        "parameter_sets": {
            key: [
                {
                    "periodicity": int(t.periodicity),
                    "pk": float(t.pk),
                    "phase_deg": float(t.phase),
                    "idivf": int(t.idivf),
                }
                for t in ps.terms
            ]
            for key, ps in sorted(res.parameter_sets.items())
        },
    }
    if not rt.ok:
        raise RuntimeError(
            "fitted frcmod did not survive the round trip: "
            + "; ".join(rt.messages)
        )
    fitted = FittedForceField(
        name="fitted",
        prmtop=built["prmtop"],
        inpcrd=built["inpcrd"],
        mol2=sysinfo.mol2,
        frcmod=frcmod,
        fit_rmse=rmse,
        diagnostics=diag,
    )
    if check_grid:
        fitted.diagnostics["grid_export_check"] = _grid_export_check(
            gt, sysinfo, res, built["prmtop"]
        )
    return {"gaff2": gaff2, "fitted": fitted}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--work-root", default=None)
    ap.add_argument("--no-grid-check", action="store_true")
    ap.add_argument("--json", default=None, help="write the diagnostics here")
    args = ap.parse_args(argv)

    ffs = build_force_fields(
        args.molecule, args.work_root, check_grid=not args.no_grid_check
    )
    out = {
        key: {
            "prmtop": ff.prmtop,
            "frcmod": ff.frcmod,
            "fit_rmse": ff.fit_rmse,
            "diagnostics": ff.diagnostics,
        }
        for key, ff in ffs.items()
    }
    print(json.dumps(out, indent=2, default=str))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
