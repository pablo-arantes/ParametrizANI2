#!/usr/bin/env python
"""
Phase 3, task 3: the end-to-end check, with the error sources SEPARATED.

Fit on a training subset of a ground-truth grid, write the frcmod, rebuild
the prmtop with ``tleap``, then re-run restrained MM minimizations at
**held-out** points with the new parameters and check that the energies
reproduce ``E_fit`` to <= 0.05 kcal/mol.

Two constraints from DESIGN, both honoured:

* **Relative energies only.** ``E_fit`` carries the fitted constant ``c0``
  while the exported AMBER energy carries ``sum(PK/IDIVF)``; they differ by a
  constant *by construction* (DESIGN 3.3). Every number below is
  ``fitting.rmse_relative``, i.e. mean-centred.
* **Relaxation differences are reported separately, never averaged in.**

v1's own end-to-end verification is off by 0.30 kcal/mol (fit RMSE 0.4474 vs
verification 0.7450 on vinyl acetate) and
``benchmarks/v1_baseline/README.md`` lists four candidate causes. This script
measures each one as its own stage rather than reporting a single number:

  1. ``E_fit`` (cos/sin coefficients + c0)      the fit's own prediction
  2. ``E_MM`` + exported AMBER terms            -> isolates **the dropped constant**
  3. single point on the NEW prmtop, at the
     geometry where ``E_MM`` was computed       -> isolates **export + zeroing + tleap**
  4. restrained re-minimization, restraint
     energy removed                             -> adds **relaxation differences**
  5. the same, restraint energy INCLUDED        -> adds **restraint contamination**

    python benchmarks/validation/end_to_end.py --molecule butanol
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.validation.gtfit import (  # noqa: E402
    angle_blocks,
    angle_blocks_for,
    fit_grid,
    instances_from_grid,
    instances_on_zeroed_type_bonds,
    measure_instance_angles,
    points_with_instances,
    specs_from_grid,
)
from benchmarks.validation.systems import get_system  # noqa: E402


def _single_point(minimizer, positions, target) -> float:
    """Pure MM energy (restraint removed) at a fixed geometry, kcal/mol."""
    minimizer.set_targets(target)
    minimizer._set_positions(np.asarray(positions, dtype=float))
    total, penalty, _P = minimizer._state()
    return float(total - penalty)


def run(
    name: str = "butanol",
    n_train: int = 120,
    n_heldout: int = 150,
    seed: int = 0,
    design_mode: str = "shared",
    work_root: Optional[str] = None,
    instance_mode: str = "corrected",
) -> Dict[str, Any]:
    from parametrizani2.fitting import (
        amber_correction,
        fitted_energies,
        rmse_relative,
    )
    from parametrizani2.mm import MMSettings, RestrainedMinimizer
    from parametrizani2.topology import generate_amber, update_frcmod

    gt = load_ground_truth(name, with_geometries=True)
    sysinfo = get_system(name)
    inv = sysinfo.inventory
    geoms = gt.geometries["geom_mm"]

    usable = np.flatnonzero(gt.mask())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(usable)
    train_idx = np.array(sorted(perm[:n_train]))
    held_idx = np.array(sorted(perm[n_train:n_train + n_heldout]))
    assert not set(train_idx) & set(held_idx)

    # Which TorsionInstance list?  "grid" is meta["instances"] (every torsion
    # on a driven central INDEX bond); "corrected" is every torsion on a
    # driven central TYPE bond, i.e. exactly the set E_MM zeroed and the
    # frcmod overwrites.  The difference is the subject of a Phase 3 finding.
    grid_instances = instances_from_grid(gt)
    corrected = instances_on_zeroed_type_bonds(gt, sysinfo)
    if design_mode != "shared":
        instances, blocks = None, angle_blocks(gt, design_mode, "mm")
        allp = gt.as_points()
    elif instance_mode == "grid":
        instances = grid_instances
        blocks = angle_blocks(gt, "shared", "mm")
        allp = gt.as_points()
    elif instance_mode == "corrected":
        instances = corrected
        table = measure_instance_angles(gt, corrected, "mm")
        blocks = angle_blocks_for(corrected, table)
        allp = points_with_instances(gt, corrected, "mm")
    else:
        raise ValueError(f"instance_mode must be grid|corrected, got {instance_mode!r}")

    from parametrizani2 import fitting as _f
    from parametrizani2.types import FitSettings

    fs = FitSettings(design_mode=design_mode, angle_source="mm")
    fit = _f.fit(
        _f.build_fit_data([allp[i] for i in train_idx], specs_from_grid(gt),
                          instances, fs),
        fs,
    )

    out: Dict[str, Any] = {
        "molecule": name,
        "d": gt.d,
        "design_mode": design_mode,
        "instance_mode": instance_mode,
        "n_instances_grid_list": len(grid_instances),
        "n_instances_on_zeroed_type_bonds": len(corrected),
        "n_instances_missing_from_grid_list": len(corrected) - len(grid_instances),
        "n_train": int(train_idx.size),
        "n_heldout": int(held_idx.size),
        "seed": seed,
        "fit_rmse_train": float(fit.rmse_train),
        "fit_rmse_cv": None if fit.rmse_cv is None else float(fit.rmse_cv),
        "constant_c0": float(fit.constant),
        "sum_pk_over_idivf": float(sum(
            t.pk / t.idivf for ps in fit.parameter_sets.values() for t in ps.terms
        )),
        "n_exported_terms": int(sum(
            len(ps.terms) for ps in fit.parameter_sets.values()
        )),
    }
    out["unexportable_constant"] = out["constant_c0"] - out["sum_pk_over_idivf"]

    # ---- the E_MM baseline ---------------------------------------------
    # The grids store geometries as float32 (see their README), so
    # re-evaluating E_MM at a stored geometry does not reproduce the stored
    # float64 energy: on 1-butanol the difference is 0.125 kcal/mol RMSE and
    # 0.45 kcal/mol peak-to-peak.  That is a *benchmark storage artefact*,
    # not an export error, and mixing it into the end-to-end number would
    # hide the thing being measured.  So E_MM is RE-EVALUATED here at the
    # stored geometry with the original zeroed topology -- float64, exactly
    # the basis the single point below uses -- and the storage artefact is
    # reported separately.
    from parametrizani2.mm import MMSettings as _MMS
    from parametrizani2.mm import RestrainedMinimizer as _RM

    zeroed = _RM(
        sysinfo.prmtop, inventory=inv, zero_driven=True,
        settings=_MMS(check_structure=False),
    )
    e_mm_stored = np.asarray(gt.e_mm, dtype=float)[held_idx]
    e_mm_ref = np.array([
        _single_point(zeroed, np.asarray(geoms[i], dtype=float),
                      [float(x) for x in gt.arrays["angles_mm"][i]])
        for i in held_idx
    ])

    # ---- stage 1 and 2: analytic ---------------------------------------
    held_blocks = {k: v[held_idx] for k, v in blocks.items()}
    e_fit = fitted_energies(fit, held_blocks, e_mm_ref)
    e_amber = e_mm_ref + amber_correction(fit.parameter_sets, held_blocks)

    # ---- write the frcmod and rebuild the prmtop ------------------------
    work = work_root or os.path.join(sysinfo.work_dir, "phase3_end_to_end")
    os.makedirs(work, exist_ok=True)
    new_frcmod = os.path.join(work, f"{name}_fitted.frcmod")
    upd = update_frcmod(
        sysinfo.frcmod, fit.parameter_sets, new_frcmod,
        inventory=inv, zero_scope="central_bond",
    )
    out["frcmod"] = {
        "path": new_frcmod,
        "fitted_quartets": list(upd.fitted_quartets),
        "zeroed_quartets": list(upd.zeroed_quartets),
        "added_zero_quartets": list(upd.added_zero_quartets),
        "warnings": list(upd.warnings),
    }
    built = generate_amber(
        sysinfo.mol2, new_frcmod, os.path.join(work, "amber"),
        prefix=f"{name}_fitted", force_field="gaff2",
    )
    out["new_prmtop"] = built["prmtop"]

    # ---- stage 3, 4, 5: on the new topology -----------------------------
    # zero_driven=False: the new prmtop already carries the fitted terms in
    # place of GAFF's, so zeroing them again would undo the whole export.
    minimizer = RestrainedMinimizer(
        built["prmtop"],
        inventory=inv,
        zero_driven=False,
        settings=MMSettings(check_structure=False),
    )
    out["zeroing_on_new_prmtop"] = minimizer.zeroing.describe()

    e_sp: List[float] = []
    e_relaxed: List[float] = []
    e_relaxed_total: List[float] = []
    penalties: List[float] = []
    angle_shift: List[float] = []
    failures: List[Dict[str, Any]] = []
    for i in held_idx:
        pos = np.asarray(geoms[i], dtype=float)
        tgt = [float(x) for x in gt.arrays["angles_mm"][i]]
        e_sp.append(_single_point(minimizer, pos, tgt))
        res = minimizer.run(tgt, pos)
        if not res.ok:
            failures.append({"point_id": int(i), "reason": res.reason})
            e_relaxed.append(float("nan"))
            e_relaxed_total.append(float("nan"))
            penalties.append(float("nan"))
            angle_shift.append(float("nan"))
            continue
        e_relaxed.append(float(res.e_mm))
        e_relaxed_total.append(float(res.e_total))
        penalties.append(float(res.e_restraint))
        from parametrizani2.types import wrap_deg

        angle_shift.append(float(np.max(np.abs(wrap_deg(
            np.asarray(res.angles, dtype=float) - np.asarray(tgt, dtype=float)
        )))))

    e_sp_a = np.asarray(e_sp, dtype=float)
    e_rel_a = np.asarray(e_relaxed, dtype=float)
    e_tot_a = np.asarray(e_relaxed_total, dtype=float)
    good = np.isfinite(e_rel_a)
    out["n_failed_minimizations"] = int(np.sum(~good))
    out["failures"] = failures

    def rr(a, b) -> float:
        a = np.asarray(a, dtype=float)[good]
        b = np.asarray(b, dtype=float)[good]
        return float(rmse_relative(a, b))

    # the staged decomposition, each against the fit's own prediction
    out["stages"] = [
        {"label": "E_fit\n(the fit itself)", "rmse_relative": 0.0,
         "what": "reference"},
        {"label": "exported AMBER\nterms (analytic)",
         "rmse_relative": rr(e_fit, e_amber),
         "what": "the dropped constant / cos-sin -> PK,PHASE folding"},
        {"label": "new prmtop\nsingle point",
         "rmse_relative": rr(e_fit, e_sp_a),
         "what": "+ frcmod export, type-level zeroing, tleap"},
        {"label": "new prmtop\nre-minimized",
         "rmse_relative": rr(e_fit, e_rel_a),
         "what": "+ relaxation under the new parameters"},
        {"label": "re-minimized,\nrestraint included",
         "rmse_relative": rr(e_fit, e_tot_a),
         "what": "+ restraint-energy contamination (what v1 reports)"},
    ]

    # the incremental contributions, which is what "separated" means
    out["increments"] = {
        "dropped_constant_only": rr(e_fit, e_amber),
        "export_and_tleap": rr(e_amber, e_sp_a),
        "relaxation": rr(e_sp_a, e_rel_a),
        "restraint_contamination": rr(e_rel_a, e_tot_a),
        "total_end_to_end": rr(e_fit, e_rel_a),
        "total_without_relaxation": rr(e_fit, e_sp_a),
    }
    # the benchmark's own float32 geometry storage, measured and quarantined
    out["benchmark_float32_storage_artefact"] = {
        "rmse_relative": float(rmse_relative(e_mm_stored, e_mm_ref)),
        "max_abs_spread": float(
            np.max((e_mm_ref - e_mm_stored)) - np.min(e_mm_ref - e_mm_stored)
        ),
        "note": (
            "re-evaluating E_MM at the float32 geometry the grid stores does "
            "not reproduce the stored float64 energy; this is a property of "
            "the benchmark files, not of the export path, and is excluded "
            "from the staged numbers above by re-evaluating E_MM in float64"
        ),
    }
    out["diagnostics"] = {
        "max_abs_constant_offset_fit_minus_amber": float(
            np.max(np.abs((e_fit - e_amber) - np.mean(e_fit - e_amber)))
        ),
        "mean_constant_offset_fit_minus_amber": float(np.mean(e_fit - e_amber)),
        "restraint_penalty_mean": float(np.nanmean(penalties)),
        "restraint_penalty_p95": float(np.nanpercentile(penalties, 95)),
        "restraint_penalty_max": float(np.nanmax(penalties)),
        "angle_shift_after_remin_mean": float(np.nanmean(angle_shift)),
        "angle_shift_after_remin_p95": float(np.nanpercentile(angle_shift, 95)),
        "angle_shift_after_remin_max": float(np.nanmax(angle_shift)),
        "relaxation_energy_drop_mean": float(np.nanmean(e_sp_a - e_rel_a)),
        "relaxation_energy_drop_max": float(np.nanmax(e_sp_a - e_rel_a)),
    }
    # how good the fit actually is at the held-out points, which is a
    # DIFFERENT question from whether the export is faithful
    out["model_error_at_heldout"] = {
        "rmse_vs_ani2x": rr(np.asarray(gt.e_ref)[held_idx], e_fit),
        "note": "model accuracy, not export fidelity; do not confuse the two",
    }
    return out


def report(res: Dict) -> str:
    inc = res["increments"]
    d = res["diagnostics"]
    lines = [
        f"End-to-end check: {res['molecule']} (d={res['d']}, "
        f"design_mode={res['design_mode']}, "
        f"instance_mode={res.get('instance_mode')})",
        f"  instance list: grid stores {res.get('n_instances_grid_list')}, "
        f"{res.get('n_instances_on_zeroed_type_bonds')} torsions are on zeroed "
        f"TYPE bonds "
        f"({res.get('n_instances_missing_from_grid_list')} missing from the grid list)",
        f"  trained on {res['n_train']} points, verified at "
        f"{res['n_heldout']} HELD-OUT points "
        f"({res['n_failed_minimizations']} minimization failure(s))",
        f"  fit train RMSE {res['fit_rmse_train']:.4f}   "
        f"exported terms {res['n_exported_terms']}",
        f"  c0 = {res['constant_c0']:.4f}, sum(PK/IDIVF) = "
        f"{res['sum_pk_over_idivf']:.4f}, unexportable constant = "
        f"{res['unexportable_constant']:.4f} kcal/mol",
        "",
        "  staged RMSE of RELATIVE energies against E_fit (kcal/mol):",
    ]
    for s in res["stages"]:
        lines.append(
            f"    {s['label'].replace(chr(10), ' '):38s} "
            f"{s['rmse_relative']:.6f}   {s['what']}"
        )
    lines += [
        "",
        "  incremental contributions (each stage minus the previous):",
        f"    dropped constant only        {inc['dropped_constant_only']:.3e}",
        f"    frcmod export + tleap        {inc['export_and_tleap']:.3e}",
        f"    relaxation                   {inc['relaxation']:.6f}"
        "   <- reported separately, never averaged in",
        f"    restraint contamination      {inc['restraint_contamination']:.6f}",
        f"    export only, no relaxation   {inc['total_without_relaxation']:.6f}"
        f"   <- the exportability question",
        f"    TOTAL end-to-end             {inc['total_end_to_end']:.6f}"
        f"   (target <= 0.05)",
        "",
        f"  benchmark float32 geometry storage (excluded above, reported "
        f"here): {res['benchmark_float32_storage_artefact']['rmse_relative']:.6f}"
        f" kcal/mol RMSE, "
        f"{res['benchmark_float32_storage_artefact']['max_abs_spread']:.4f}"
        f" peak-to-peak",
        "",
        "  diagnostics:",
        f"    E_fit - E_amber is constant to {d['max_abs_constant_offset_fit_minus_amber']:.3e}"
        f" kcal/mol (offset {d['mean_constant_offset_fit_minus_amber']:.4f})",
        f"    restraint penalty  mean {d['restraint_penalty_mean']:.4f}  "
        f"p95 {d['restraint_penalty_p95']:.4f}  max {d['restraint_penalty_max']:.4f}",
        f"    angle shift on re-min  mean {d['angle_shift_after_remin_mean']:.3f}  "
        f"p95 {d['angle_shift_after_remin_p95']:.3f}  "
        f"max {d['angle_shift_after_remin_max']:.3f} deg",
        f"    relaxation energy drop mean {d['relaxation_energy_drop_mean']:.4f}  "
        f"max {d['relaxation_energy_drop_max']:.4f} kcal/mol",
        "",
        f"  (separately: the model's own error at the held-out points vs "
        f"ANI-2x is {res['model_error_at_heldout']['rmse_vs_ani2x']:.4f} "
        f"kcal/mol -- model accuracy, NOT export fidelity)",
    ]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--n-train", type=int, default=120)
    ap.add_argument("--n-heldout", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--design-mode", default="shared")
    ap.add_argument("--instance-mode", default="corrected",
                    choices=["grid", "corrected"])
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    res = run(args.molecule, args.n_train, args.n_heldout, args.seed,
              args.design_mode, instance_mode=args.instance_mode)
    print(report(res))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
