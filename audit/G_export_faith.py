#!/usr/bin/env python
"""Auditor G: is the EXPORT faithful, and what does default GAFF2 score?

For every stored point (geometry `geom_mm`, the geometry the fit used):

  E_default   default GAFF2, single point on <run>/prep/amber/SYS.prmtop
  E_export    the run's own exported topology, <run>/topology/amber/SYS.prmtop
  E_fit       e_mm + c0 + fitted correction  (recomputed from the store with
              the shipped defaults, which is deterministic)
  E_ref       ANI-2x, from the store

and reports RMSE after removing the optimal constant (fitting.rmse_relative),
which is the comparison the package itself specifies.

usage: python G_export_faith.py <run_dir> <out.json>
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace

import numpy as np

REPO = "/Users/pabloarantes/Downloads/ParametrizANI2"
sys.path.insert(0, REPO)

from parametrizani2 import fitting, store, topology  # noqa: E402
from parametrizani2.types import DihedralSpec, FitSettings  # noqa: E402


def energies(prmtop, geoms):
    import openmm
    from openmm import app, unit

    prm = app.AmberPrmtopFile(prmtop)
    system = prm.createSystem(nonbondedMethod=app.NoCutoff, constraints=None,
                              rigidWater=False, removeCMMotion=False)
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001),
                         openmm.Platform.getPlatformByName("CPU"))
    out = []
    for g in geoms:
        ctx.setPositions(np.asarray(g, dtype=float) * unit.angstrom)
        out.append(ctx.getState(getEnergy=True).getPotentialEnergy()
                   .value_in_unit(unit.kilocalorie_per_mole))
    return np.asarray(out)


def main():
    run = os.path.abspath(sys.argv[1])
    out_json = os.path.abspath(sys.argv[2])
    st = store.PointStore.open(os.path.join(run, "store"), load_geometries=True)
    meta = st.meta
    pts = [p for p in st.points if p.ok and p.geom_mm is not None]
    mol2 = meta["mol2"] if os.path.exists(meta["mol2"]) else \
        os.path.join(run, "prep", "ligand.mol2")
    default_prmtop = meta["prmtop"] if os.path.exists(meta["prmtop"]) else \
        os.path.join(run, "prep", "amber", "SYS.prmtop")
    export_prmtop = os.path.join(run, "topology", "amber", "SYS.prmtop")

    top = topology.read_mol2(mol2)
    specs = topology.resolve_dihedral_specs(
        top, [DihedralSpec(indices=tuple(q)) for q in meta["dihedrals"]])
    inv = topology.build_torsion_inventory(top, specs)

    geoms = [p.geom_mm for p in pts]
    e_ref = np.asarray([p.e_ref for p in pts])
    e_mm = np.asarray([p.e_mm for p in pts])
    e_def = energies(default_prmtop, geoms)
    e_exp = energies(export_prmtop, geoms) if os.path.exists(export_prmtop) else None

    res = {"run": run, "n_points": len(pts),
           "smiles": meta.get("molecule", {}).get("smiles")}
    out = {}
    for mode in ("shared", "nominal"):
        fs = replace(FitSettings(), design_mode=mode)
        data = fitting.build_fit_data(pts, specs, inv.instances, fs)
        fit = fitting.fit(data, fs, specs=specs)
        e_fit = fitting.fitted_energies(fit, data.angles, data.e_mm)
        rec = {
            "rmse_train_reported_by_fit": float(fit.rmse_train),
            "rmse_cv": None if fit.rmse_cv is None else float(fit.rmse_cv),
            "n_params": int(getattr(fit, "n_params", 0) or 0),
            "cond": float(getattr(fit, "condition_number", float("nan"))),
            "rmse_fit_vs_ref": float(fitting.rmse_relative(e_ref, e_fit)),
            "warnings": list(getattr(fit, "warnings", []) or []),
            "sum_abs_pk": float(getattr(fit, "sum_abs_pk", float("nan")) or float("nan")),
            "cancellation_ratio": float(
                getattr(fit, "cancellation_ratio", float("nan")) or float("nan")),
            "n_quartets_exported": len(fit.parameter_sets),
        }
        if mode == "shared" and e_exp is not None:
            rec["rmse_export_vs_fit"] = float(fitting.rmse_relative(e_fit, e_exp))
            rec["rmse_export_vs_ref"] = float(fitting.rmse_relative(e_ref, e_exp))
        out[mode] = rec
    res["fits"] = out
    res["baselines"] = {
        "rmse_default_gaff2_vs_ref": float(fitting.rmse_relative(e_ref, e_def)),
        "rmse_zeroed_mm_vs_ref": float(fitting.rmse_relative(e_ref, e_mm)),
        "span_e_ref": float(np.ptp(e_ref)),
        "default_prmtop": default_prmtop,
        "export_prmtop": export_prmtop,
    }
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2)[:4000])
    print("wrote", out_json)


if __name__ == "__main__":
    main()
