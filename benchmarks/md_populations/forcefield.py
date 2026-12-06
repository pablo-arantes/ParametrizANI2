#!/usr/bin/env python
"""The potentials of pre-audit item 9, built the way the package ships them.

Three of the four legs are AMBER topologies:

``gaff2``
    the **unmodified** GAFF2 topology the ground-truth grid was generated
    against -- ``benchmarks/ground_truth/work/butanol/butanol.prmtop``, i.e.
    ``antechamber -at gaff2 -c bcc`` + ``parmchk2`` + ``tleap``.  This is
    "default GAFF2" for the comparison: same atom order, same AM1-BCC charges,
    same Lennard-Jones, only the torsion terms on the driven central bonds
    differ from the fitted legs.

``fitted``
    the reference fit.  ``reports/CHANGES_PRE_AUDIT.md`` section 2 names it:
    the fully consistent ``shared`` fit, type-level zeroing with the
    type-level instance list, full-grid RMSE against ANI-2x **0.2158**
    kcal/mol where GAFF2 scores 0.7615.  This is the force field the project
    currently treats as its reference, and it is the primary subject here.

``fitted_nominal``
    **not** the reference configuration, and labelled as such everywhere.  The
    same grid fitted in ``nominal`` design mode -- only the driven dihedrals'
    own angles enter the design matrix, so the near-degeneracy that the
    instance sums create does not arise.  It is here because the primary
    ``fitted`` leg turns out not to be integrable at all, and without a
    second fitted leg the item would have no population comparison to make.

The fourth leg is ANI-2x itself, which needs no topology (``engine.py``).

    python benchmarks/md_populations/forcefield.py --molecule butanol

Why the export goes through the files
-------------------------------------

The point is to test **the force field the package actually ships**, not an
in-memory correction, so everything the export can lose is in the loop: the
dropped global constant, a wrong ``PN`` sign, a quartet that was never
zeroed, ``tleap``'s wildcard-versus-specific merge.  Two checks run before
the MD driver sees a topology, and both are recorded, so a bad export can
never be mistaken for a bad potential downstream:

1. :func:`parametrizani2.topology.verify_frcmod_round_trip` -- the fitted
   ``PK``/``PHASE``/``PN`` survived into both the frcmod and the prmtop, and
   every zeroed quartet really is zero in the prmtop.
2. the rebuilt topology reproduces the fit's **relative** energies over the
   whole 576-node grid (the fitted constant has no slot in an frcmod -- see
   ``topology.py``'s module docstring -- so the comparison is mean-centred).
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

#: the exported frcmods themselves **are** committed, so the force fields
#: under test are auditable without rerunning anything.  They are small, they
#: are text, and a rerun must reproduce them byte for byte.
EXPORTED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exported")

#: ``label -> human-readable description``, used by the report
LEG_DESCRIPTIONS = {
    "fitted_ridge": (
        "the shared fit WITH the production automatic ridge penalty "
        "(FitSettings.ridge_auto), i.e. the force field the package now "
        "ships. The unregularised shared export reproduces the surface to "
        "0.2158 kcal/mol and is not integrable; this one trades 0.05 kcal/mol "
        "of accuracy for amplitudes that are not 1,000x cancelling"
    ),
    "gaff2": "default GAFF2 (unmodified parmchk2/tleap topology)",
    "fitted": (
        "fitted, reference configuration: consistent `shared` fit "
        "(type-level zeroing + type-level instance list)"
    ),
    "fitted_nominal": (
        "fitted, `nominal` design mode -- NOT the project's reference "
        "configuration; included only because the reference export is not "
        "integrable"
    ),
}

__all__ = [
    "ExportedForceField",
    "build_force_fields",
    "reference_fit",
    "ridged_fit",
    "nominal_fit",
    "md_grid",
    "md_system",
    "unseen_names",
    "LEG_DESCRIPTIONS",
]


@dataclass
class ExportedForceField:
    """Everything the MD driver and the report need about one potential."""

    name: str
    prmtop: str
    inpcrd: str
    mol2: str
    frcmod: str
    #: RMSE against ANI-2x over the full grid, kcal/mol (analytic fit)
    fit_rmse: Optional[float] = None
    description: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "prmtop": self.prmtop,
            "frcmod": self.frcmod,
            "fit_rmse": self.fit_rmse,
            "diagnostics": self.diagnostics,
        }


# ==========================================================================
# the two fits
# ==========================================================================


def unseen_names() -> tuple:
    """The pre-audit item 7 molecules, i.e. the ones **not** in ``loader.available()``.

    Empty if the item 7 tree is absent, so a partial checkout degrades to the
    three development molecules instead of raising on import.
    """
    try:
        from benchmarks.unseen.molecules import MOLECULES
    except Exception:  # noqa: BLE001 - pragma: no cover
        return ()
    return tuple(sorted(MOLECULES))


def _development_names() -> tuple:
    """``butane``/``butanol``/``ccssco``: the grids ``loader.available()`` scans."""
    try:
        from benchmarks.ground_truth.generate import GRIDS
    except Exception:  # noqa: BLE001 - pragma: no cover
        return ()
    return tuple(sorted(GRIDS))


def md_grid(name: str):
    """The **type-level** ground-truth grid of either family, with geometries.

    The item 7 grids live in ``benchmarks/ground_truth/unseen/`` on purpose
    (see ``benchmarks/unseen/molecules.py``: the quality guards are
    parametrized over ``loader.available()``, which scans only the top level,
    and one of them demands a superseded single-start twin that these grids
    have no reason to have).  ``load_ground_truth`` therefore needs the
    explicit ``root=`` for them and must not get one for the shipped three.
    """
    from benchmarks.ground_truth.loader import load_ground_truth

    if name in unseen_names() and name not in _development_names():
        from benchmarks.unseen.molecules import UNSEEN_DIR

        return load_ground_truth(
            name, root=UNSEEN_DIR, zeroing="type", with_geometries=True
        )
    return load_ground_truth(name, zeroing="type", with_geometries=True)


def md_system(name: str):
    """The GAFF2 :class:`ValidationSystem` the grid's ``E_MM`` was computed on.

    Two sources, because there are two families of molecule and neither
    loader can serve the other:

    * the three development molecules come from
      ``benchmarks.validation.systems.cached_only``, which keys off
      ``generate.GRIDS`` and reads the committed ``topology.json`` fixture;
    * the item 7 molecules come from
      ``benchmarks.unseen.export_grid.unseen_system``, which was written for
      exactly this reason and falls back to the committed
      ``benchmarks/ground_truth/topology/<name>.{prmtop,mol2,frcmod}`` when
      the (gitignored) ``fit`` run tree is absent.

    ``cached_only`` is deliberately left alone: it is the function the
    validation suite parametrizes over ``available_systems()`` with, and
    teaching it a second, differently-shaped registry would change what those
    tests cover.  This dispatcher is additive instead.
    """
    if name in _development_names():
        from benchmarks.validation.systems import cached_only

        sysinfo = cached_only(name)
        if sysinfo is None:
            raise RuntimeError(
                f"no cached GAFF2 topology for {name!r}; build it with "
                f"`python benchmarks/ground_truth/ship_topology.py "
                f"--molecule {name}`"
            )
        return sysinfo
    if name in unseen_names():
        from benchmarks.unseen.export_grid import unseen_system

        return unseen_system(name)
    raise KeyError(
        f"unknown molecule {name!r}; have {sorted(_development_names() + unseen_names())}"
    )


def _load(name: str):
    return md_grid(name), md_system(name)


def reference_fit(name: str = "butanol"):
    """The reference fit of the rebuilt grid: ``(gt, sysinfo, result, rmse)``.

    Exactly the recipe pre-audit item 9 specifies, kept in one place so the
    MD scripts and the tests cannot drift apart.

    ``term_search="greedy"`` is explicit, and must stay explicit.  Item 9
    **exports this fit and runs dynamics with it**, so it has to be the fit
    whose frcmod is in ``benchmarks/md_populations/exported/`` and whose
    trajectories are in ``reports/data/item9*.json`` -- that is the production
    term search, unregularised.  Since 2026-12-06 ``gtfit``'s default is the
    basis minimum (``term_search="none"``, DESIGN 3.2a), which would give
    0.2085 here instead of 0.2158 and silently make every item 9 number
    incomparable with its own report.  It would also be incoherent: DESIGN
    3.2a's argument is that a *floor* fit's coefficient vector is meaningless
    because the full basis is ill-conditioned, so a floor fit is precisely the
    thing never to export.
    """
    from benchmarks.validation.gtfit import consistent_full_grid_fit

    gt, sysinfo = _load(name)
    res, rmse = consistent_full_grid_fit(gt, sysinfo, term_search="greedy")
    return gt, sysinfo, res, float(rmse)


def ridged_fit(name: str = "butanol"):
    """The ``shared`` fit WITH the production ridge: ``(gt, sysinfo, res, rmse)``.

    ``reference_fit`` deliberately measures the **unregularised** fit, because
    a surface regularised toward zero is not the best the fit can do.  This is
    the force field production actually ships (``FitSettings.ridge_auto``), and
    the one whose stability item 9 could not confirm because the unregularised
    export is not integrable.  Both are at the production term search; neither
    is the published floor, which is the basis minimum (DESIGN 3.2a) and is
    not exportable.
    """
    from benchmarks.validation.gtfit import consistent_full_grid_fit
    from parametrizani2.types import FitSettings

    gt, sysinfo = _load(name)
    settings = FitSettings(
        design_mode="shared", angle_source="mm", ridge_auto=True
    )
    res, rmse = consistent_full_grid_fit(gt, sysinfo, settings=settings)
    return gt, sysinfo, res, float(rmse)


def nominal_fit(name: str = "butanol"):
    """The same grid in ``nominal`` design mode: ``(gt, sysinfo, result, rmse)``.

    ``term_search="greedy"`` for the same reason as :func:`reference_fit`: this
    is the comparison leg of an **exported** force field, not a bound.
    """
    from benchmarks.validation.gtfit import full_grid_fit

    gt, sysinfo = _load(name)
    res, rmse = full_grid_fit(gt, design_mode="nominal", term_search="greedy")
    return gt, sysinfo, res, float(rmse)


# ==========================================================================
# export + verification
# ==========================================================================


def _fit_summary(res) -> Dict[str, Any]:
    pks = [abs(t.pk) for ps in res.parameter_sets.values() for t in ps.terms]
    return {
        "rmse_train": float(res.rmse_train),
        "rmse_cv": float(res.rmse_cv),
        "n_params": int(res.n_params),
        "rank": int(res.rank),
        "condition_number": float(res.condition_number),
        "rank_deficient": bool(res.rank_deficient),
        "constant": float(res.constant),
        "n_terms": int(sum(len(ps.terms) for ps in res.parameter_sets.values())),
        "sum_abs_pk": float(sum(pks)),
        "max_abs_pk": float(max(pks)) if pks else 0.0,
        # the exported-amplitude health block (FitResult, item "cancellation
        # ratio"). ``max_abs_pk`` above is max |PK| over the terms; these are
        # the fitter's own per-instance |PK|/IDIVF versions, and
        # ``cancellation_ratio`` is the number to read before dynamics.
        "sum_abs_pk_per_instance": float(res.sum_abs_pk),
        "max_abs_pk_per_instance": float(res.max_abs_pk),
        "correction_range": float(res.correction_range),
        "cancellation_ratio": float(res.cancellation_ratio),
        "ridge_used": float(res.ridge_used),
        "warnings": list(res.warnings),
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


def _grid_export_check(gt, sysinfo, res, prmtop: str, design_mode: str) -> Dict[str, Any]:
    """Does the rebuilt topology reproduce the fit over the whole grid?

    Compares, mean-centred over every usable node:

    * ``E_MM`` + the exported AMBER correction, evaluated analytically from
      the fitted parameter sets, and
    * a **single point on the rebuilt prmtop** at the stored geometry.

    The two differ only by what the export loses.  Both are then scored
    against ANI-2x, which is the number the MD comparison inherits.
    """
    from parametrizani2.fitting import amber_correction, rmse_relative
    from parametrizani2.mm import MMSettings, RestrainedMinimizer
    from benchmarks.validation.gtfit import (
        angle_blocks,
        angle_blocks_for,
        instances_on_zeroed_type_bonds,
        measure_instance_angles,
    )

    if design_mode == "shared":
        instances = instances_on_zeroed_type_bonds(gt, sysinfo)
        table = measure_instance_angles(gt, instances, side="mm")
        blocks = angle_blocks_for(instances, table)
    else:
        blocks = angle_blocks(gt, design_mode, "mm")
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
        "export_loss_rmse": float(rmse_relative(e_analytic[good], e_sp[good])),
        "rmse_vs_ani_analytic": float(rmse_relative(e_ref[good], e_analytic[good])),
        "rmse_vs_ani_prmtop": float(rmse_relative(e_ref[good], e_sp[good])),
    }


def _export(
    label: str,
    gt,
    sysinfo,
    res,
    rmse: float,
    design_mode: str,
    work: str,
    *,
    check_grid: bool,
) -> ExportedForceField:
    from parametrizani2.topology import (
        generate_amber,
        update_frcmod,
        verify_frcmod_round_trip,
    )

    os.makedirs(EXPORTED_DIR, exist_ok=True)
    frcmod = os.path.join(EXPORTED_DIR, f"{sysinfo.name}_{label}.frcmod")
    upd = update_frcmod(
        sysinfo.frcmod, res.parameter_sets, frcmod,
        inventory=sysinfo.inventory, zero_scope="central_bond",
    )
    built = generate_amber(
        sysinfo.mol2, frcmod, os.path.join(work, f"amber_{label}"),
        prefix=f"{sysinfo.name}_{label}", force_field="gaff2",
    )
    rt = verify_frcmod_round_trip(
        res.parameter_sets,
        frcmod_file=frcmod,
        prmtop_file=built["prmtop"],
        zeroed_quartets=[
            q for q in upd.zeroed_quartets if q not in res.parameter_sets
        ],
    )
    if not rt.ok:
        raise RuntimeError(
            f"{label}: frcmod did not survive the round trip: "
            + "; ".join(rt.messages)
        )
    diag: Dict[str, Any] = {
        "design_mode": design_mode,
        "fit": _fit_summary(res),
        "frcmod_update": {
            "fitted_quartets": list(upd.fitted_quartets),
            "zeroed_quartets": list(upd.zeroed_quartets),
            "added_zero_quartets": list(upd.added_zero_quartets),
            "warnings": list(upd.warnings),
        },
        "round_trip": {"ok": bool(rt.ok), "messages": list(rt.messages)},
    }
    if check_grid:
        diag["grid_export_check"] = _grid_export_check(
            gt, sysinfo, res, built["prmtop"], design_mode
        )
    return ExportedForceField(
        name=label,
        prmtop=built["prmtop"],
        inpcrd=built["inpcrd"],
        mol2=sysinfo.mol2,
        frcmod=frcmod,
        fit_rmse=rmse,
        description=LEG_DESCRIPTIONS[label],
        diagnostics=diag,
    )


def build_force_fields(
    name: str = "butanol",
    work_root: Optional[str] = None,
    *,
    check_grid: bool = True,
    legs: Optional[List[str]] = None,
) -> Dict[str, ExportedForceField]:
    """``{"gaff2": ..., "fitted": ..., "fitted_nominal": ...}``, real topologies."""
    wanted = list(legs or ("gaff2", "fitted", "fitted_nominal"))
    work = os.path.join(work_root or WORK_ROOT, name)
    os.makedirs(work, exist_ok=True)
    out: Dict[str, ExportedForceField] = {}

    gt, sysinfo, shared_res, shared_rmse = reference_fit(name)
    if "gaff2" in wanted:
        out["gaff2"] = ExportedForceField(
            name="gaff2",
            prmtop=sysinfo.prmtop,
            inpcrd=sysinfo.inpcrd,
            mol2=sysinfo.mol2,
            frcmod=sysinfo.frcmod,
            fit_rmse=float(gt.gaff2_baseline_rmse()),
            description=LEG_DESCRIPTIONS["gaff2"],
            diagnostics={"source": "unmodified parmchk2/tleap GAFF2 topology"},
        )
    if "fitted" in wanted:
        out["fitted"] = _export(
            "fitted", gt, sysinfo, shared_res, shared_rmse, "shared", work,
            check_grid=check_grid,
        )
    if "fitted_ridge" in wanted:
        _, _, rid_res, rid_rmse = ridged_fit(name)
        out["fitted_ridge"] = _export(
            "fitted_ridge", gt, sysinfo, rid_res, rid_rmse, "shared", work,
            check_grid=check_grid,
        )
    if "fitted_nominal" in wanted:
        _, _, nom_res, nom_rmse = nominal_fit(name)
        out["fitted_nominal"] = _export(
            "fitted_nominal", gt, sysinfo, nom_res, nom_rmse, "nominal", work,
            check_grid=check_grid,
        )
    return out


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
    out = {key: ff.as_dict() for key, ff in ffs.items()}
    print(json.dumps(out, indent=2, default=str))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
