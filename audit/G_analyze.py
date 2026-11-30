#!/usr/bin/env python
"""Auditor G: score a completed ParametrizANI2 run on its own full grid.

Uses only the documented public API (parametrizani2.{store,topology,fitting,
sampling}) plus OpenMM for the default-GAFF2 single points.  No benchmarks/**
or tests/** code is imported.

usage:  python G_analyze.py <run_dir> <label> <out.json> [n_seeds]
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace

import numpy as np

REPO = "/Users/pabloarantes/Downloads/ParametrizANI2"
sys.path.insert(0, REPO)

from parametrizani2 import fitting, sampling, store, topology  # noqa: E402
from parametrizani2.types import DihedralSpec, FitSettings  # noqa: E402


def default_gaff2_energies(prmtop_path, geoms):
    """Single-point energies of the UNMODIFIED (default GAFF2) topology."""
    import openmm
    from openmm import app, unit

    prm = app.AmberPrmtopFile(prmtop_path)
    system = prm.createSystem(nonbondedMethod=app.NoCutoff, constraints=None,
                              rigidWater=False, removeCMMotion=False)
    integ = openmm.VerletIntegrator(0.001)
    ctx = openmm.Context(system, integ,
                         openmm.Platform.getPlatformByName("CPU"))
    out = []
    for g in geoms:
        ctx.setPositions(np.asarray(g, dtype=float) * unit.angstrom)
        e = ctx.getState(getEnergy=True).getPotentialEnergy()
        out.append(e.value_in_unit(unit.kilocalorie_per_mole))
    return np.asarray(out, dtype=float)


def mirror_check(targets, e_ref, gaps=None):
    """E(-phi) == E(phi) for an achiral molecule, on the stored nodes."""
    key = {tuple(round(float(x), 6) for x in t): i for i, t in enumerate(targets)}

    def wrap(x):
        y = -float(x)
        while y <= -180.0 - 1e-9:
            y += 360.0
        while y > 180.0 + 1e-9:
            y -= 360.0
        if abs(y - 180.0) < 1e-6:
            y = -180.0
        return round(y, 6)

    pairs, diffs = [], []
    for t, i in key.items():
        m = tuple(wrap(x) for x in t)
        j = key.get(m)
        if j is None or j <= i:
            continue
        pairs.append((i, j))
        diffs.append(float(e_ref[i] - e_ref[j]))
    diffs = np.asarray(diffs) if diffs else np.zeros(0)
    return {
        "n_pairs": int(len(pairs)),
        "rms_kcal": float(np.sqrt(np.mean(diffs ** 2))) if diffs.size else None,
        "max_abs_kcal": float(np.max(np.abs(diffs))) if diffs.size else None,
        "worst": [
            {"i": int(pairs[k][0]), "j": int(pairs[k][1]),
             "target_i": [float(x) for x in targets[pairs[k][0]]],
             "target_j": [float(x) for x in targets[pairs[k][1]]],
             "d_kcal": float(diffs[k]),
             "branch_gap_i": (None if gaps is None else gaps[pairs[k][0]]),
             "branch_gap_j": (None if gaps is None else gaps[pairs[k][1]])}
            for k in np.argsort(-np.abs(diffs))[:6]
        ] if diffs.size else [],
    }


def fit_summary(fit, data, label):
    pred = fitting.fitted_energies(fit, data.angles, data.e_mm)
    pk_sin = 0.0
    n_terms = 0
    for ps in fit.parameter_sets.values():
        for t in ps.terms:
            n_terms += 1
            pk_sin += abs(t.pk) * abs(np.sin(np.radians(t.phase)))
    return {
        "label": label,
        "n_points": int(data.n_points),
        "n_free_params": int(getattr(fit, "n_params", 0) or 0),
        "rank": int(getattr(fit, "rank", 0) or 0),
        "ridge_used": float(getattr(fit, "ridge_used", 0.0) or 0.0),
        "cancellation_ratio": float(getattr(fit, "cancellation_ratio", float("nan"))),
        "sum_abs_pk": float(getattr(fit, "sum_abs_pk", float("nan"))),
        "max_abs_pk": float(getattr(fit, "max_abs_pk", float("nan"))),
        "warnings": list(getattr(fit, "warnings", []) or []),
        "cond": float(getattr(fit, "condition_number", float("nan"))),
        "rmse_train": float(fit.rmse_train),
        "rmse_cv": (None if fit.rmse_cv is None else float(fit.rmse_cv)),
        "rmse_fullgrid_relative": float(fitting.rmse_relative(data.e_ref, pred)),
        "n_terms_exported": n_terms,
        "sum_pk_abs_sin_phase": float(pk_sin),
        "terms": {k: [[t.periodicity, round(t.pk, 6), round(t.phase, 4)]
                      for t in ps.terms]
                  for k, ps in fit.parameter_sets.items()},
    }


def main():
    run = os.path.abspath(sys.argv[1])
    label = sys.argv[2]
    out_json = os.path.abspath(sys.argv[3])
    n_seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 5

    st = store.PointStore.open(os.path.join(run, "store"), load_geometries=True)
    meta = st.meta
    pts = [p for p in st.points if p.ok]
    d = int(meta["d"])
    dihedrals = [tuple(q) for q in meta["dihedrals"]]

    mol2 = meta.get("mol2")
    if not (mol2 and os.path.exists(mol2)):
        mol2 = os.path.join(run, "prep", os.path.basename(mol2 or "ligand.mol2"))
    prmtop = meta.get("prmtop")
    if not (prmtop and os.path.exists(prmtop)):
        cand = [os.path.join(run, "prep", f) for f in os.listdir(os.path.join(run, "prep"))
                if f.endswith(".prmtop")]
        prmtop = cand[0]

    top = topology.read_mol2(mol2)
    specs = topology.resolve_dihedral_specs(
        top, [DihedralSpec(indices=q) for q in dihedrals])
    inv = topology.build_torsion_inventory(top, specs)

    fs = FitSettings()                      # shipped defaults: shared, cv_tol 1e-4
    data = fitting.build_fit_data(pts, specs, inv.instances, fs)
    fs_nom = replace(fs, design_mode="nominal")
    data_nom = fitting.build_fit_data(pts, specs, inv.instances, fs_nom)

    res = {
        "label": label,
        "run_dir": run,
        "smiles": meta.get("molecule", {}).get("smiles"),
        "dihedrals": [list(q) for q in dihedrals],
        "quartet_keys": meta.get("quartet_keys"),
        "n_instances": int(inv.n_instances),
        "n_stored": int(len(st.points)),
        "n_ok": int(len(pts)),
        "grid_step_deg": float(meta.get("settings", {})
                               .get("sampling", {}).get("grid_step_deg", float("nan"))),
    }

    # ---- default GAFF2 baseline, on the same geometries the fit used
    geoms = [p.geom_mm for p in pts]
    have_geom = all(g is not None for g in geoms)
    res["geom_mm_present"] = bool(have_geom)
    if have_geom:
        e_def = default_gaff2_energies(prmtop, geoms)
        e_mm = np.asarray([p.e_mm for p in pts], dtype=float)
        e_ref = np.asarray([p.e_ref for p in pts], dtype=float)
        res["gaff2_default"] = {
            "prmtop": prmtop,
            "rmse_vs_ref_relative": float(fitting.rmse_relative(e_ref, e_def)),
            "mean_e_default_minus_e_mm": float(np.mean(e_def - e_mm)),
            "span_e_ref_relative": float(np.ptp(e_ref)),
            "span_e_def_relative": float(np.ptp(e_def)),
            "zeroed_mm_rmse_vs_ref_relative":
                float(fitting.rmse_relative(e_ref, e_mm)),
        }

    # ---- full-grid fits
    res["full_grid_shared"] = fit_summary(
        fitting.fit(data, fs, specs=specs), data, "shared")
    res["full_grid_nominal"] = fit_summary(
        fitting.fit(data_nom, fs_nom, specs=specs), data_nom, "nominal")

    # ---- mirror symmetry and branch_gap
    targets = [p.target for p in pts]
    def _gap(pt):
        if not isinstance(pt.meta, dict):
            return None
        for k in ("branch_gap", "gen_branch_gap"):
            if pt.meta.get(k) is not None:
                return float(pt.meta[k])
        return None

    gaps = [g for g in (_gap(p) for p in pts) if g is not None]
    gap_by_point = [(_gap(p), [float(x) for x in p.target]) for p in pts]
    res["branch_gap"] = {
        "n_points_with_gap": len(gaps),
        "n_points": len(pts),
        "max": (max(gaps) if gaps else None),
        "median": (float(np.median(gaps)) if gaps else None),
        "n_above_0.5": int(sum(1 for g in gaps if g > 0.5)) if gaps else None,
        "n_above_1.0": int(sum(1 for g in gaps if g > 1.0)) if gaps else None,
        "worst_points": [
            {"branch_gap": g, "target": t}
            for g, t in sorted((x for x in gap_by_point if x[0] is not None),
                               key=lambda x: -x[0])[:8]
        ],
    }
    errs = [float(p.meta.get("ref_angle_error_deg")) for p in pts
            if isinstance(p.meta, dict)
            and p.meta.get("ref_angle_error_deg") is not None]
    res["ref_angle_error_deg"] = {
        "max": (max(errs) if errs else None),
        "median": (float(np.median(errs)) if errs else None),
        "n": len(errs),
    }
    res["mirror"] = mirror_check(targets, np.asarray([p.e_ref for p in pts]),
                                 gaps=[_gap(p) for p in pts])
    res["point_meta_keys"] = sorted(
        {k for p in pts[:50] if isinstance(p.meta, dict) for k in p.meta})

    # ---- convergence curve: default sampler, several seeds, refit only
    step = res["grid_step_deg"]
    idx_of = {tuple(round(float(x), 6) for x in t): i for i, t in enumerate(targets)}
    schedule = [20, 40, 60, 100, 160, 240, 400, len(pts)]
    schedule = sorted({n for n in schedule if n <= len(pts)})
    curves = {}
    for mode in ("sobol", "grid-random"):
        for seed in range(n_seeds if mode == "sobol" else max(1, n_seeds - 1)):
            ss = sampling.SamplingSettings(mode=mode, grid_step_deg=step,
                                           seed=seed, on_alias="warn")
            smp = sampling.Sampler(d, ss)
            order = []
            while len(order) < max(schedule):
                try:
                    batch = smp.next_batch(16)
                except Exception:
                    break
                if not batch:
                    break
                for t in batch:
                    k = tuple(round(float(x), 6) for x in t)
                    if k in idx_of:
                        order.append(idx_of[k])
            pts_curve = []
            for n in schedule:
                if n > len(order):
                    break
                sub = data.take(order[:n])
                try:
                    f = fitting.fit(sub, fs, specs=specs)
                except Exception as exc:                      # pragma: no cover
                    pts_curve.append({"N": n, "error": repr(exc)})
                    continue
                pred = fitting.fitted_energies(f, data.angles, data.e_mm)
                pts_curve.append({
                    "N": n,
                    "rmse_train": float(f.rmse_train),
                    "rmse_cv": (None if f.rmse_cv is None else float(f.rmse_cv)),
                    "rmse_fullgrid": float(fitting.rmse_relative(data.e_ref, pred)),
                    "n_free_params": int(getattr(f, "n_params", 0) or 0),
                })
            curves[f"{mode}_seed{seed}"] = pts_curve
    res["convergence_curve"] = curves

    # ---- cv_tol: 1e-4 (shipped) vs 0.01 (DESIGN 5.1), scored on the FULL grid
    cvtol = {}
    for seed in range(min(n_seeds, 3)):
        ss = sampling.SamplingSettings(mode="sobol", grid_step_deg=step,
                                       seed=seed, on_alias="warn")
        smp = sampling.Sampler(d, ss)
        order = []
        while len(order) < 260:
            try:
                batch = smp.next_batch(16)
            except Exception:
                break
            if not batch:
                break
            for t in batch:
                k = tuple(round(float(x), 6) for x in t)
                if k in idx_of:
                    order.append(idx_of[k])
        for n in (60, 240):
            if n > len(order):
                continue
            sub = data.take(order[:n])
            for tol in (1e-4, 0.01, 0.05):
                f = fitting.fit(sub, replace(fs, cv_tol=tol), specs=specs)
                pred = fitting.fitted_energies(f, data.angles, data.e_mm)
                cvtol[f"seed{seed}_N{n}_tol{tol:g}"] = {
                    "rmse_fullgrid": float(fitting.rmse_relative(data.e_ref, pred)),
                    "rmse_train": float(f.rmse_train),
                    "n_free_params": int(getattr(f, "n_params", 0) or 0),
                }
    res["cv_tol_study"] = cvtol

    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2, sort_keys=False)
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("convergence_curve", "full_grid_shared",
                                   "full_grid_nominal")}, indent=2)[:3000])
    print("full grid shared :", res["full_grid_shared"]["rmse_fullgrid_relative"],
          "train", res["full_grid_shared"]["rmse_train"])
    print("full grid nominal:", res["full_grid_nominal"]["rmse_fullgrid_relative"],
          "train", res["full_grid_nominal"]["rmse_train"])
    print("wrote", out_json)


if __name__ == "__main__":
    main()
