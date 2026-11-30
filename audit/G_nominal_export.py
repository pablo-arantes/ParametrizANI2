#!/usr/bin/env python
"""Auditor G: is the export faithful in `nominal` design mode?

Control experiment for the `shared`-mode export failure.  `nominal` exports
only the driven quartets -- exactly the set `mm.py` zeroed -- so if the
mechanism is "the export overwrites GAFF2 terms that E_MM still contains",
`nominal` must be faithful and `shared` must not.

usage: python G_nominal_export.py <store_run_dir> <refit_dir> <mode> <out.json>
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
    run, refit, mode, out_json = sys.argv[1:5]
    run = os.path.abspath(run)
    st = store.PointStore.open(os.path.join(run, "store"), load_geometries=True)
    meta = st.meta
    pts = [p for p in st.points if p.ok and p.geom_mm is not None]
    mol2 = meta["mol2"] if os.path.exists(meta["mol2"]) else \
        os.path.join(run, "prep", "ligand.mol2")
    top = topology.read_mol2(mol2)
    specs = topology.resolve_dihedral_specs(
        top, [DihedralSpec(indices=tuple(q)) for q in meta["dihedrals"]])
    inv = topology.build_torsion_inventory(top, specs)
    fs = replace(FitSettings(), design_mode=mode)
    data = fitting.build_fit_data(pts, specs, inv.instances, fs)
    fit = fitting.fit(data, fs, specs=specs)
    e_fit = fitting.fitted_energies(fit, data.angles, data.e_mm)
    e_ref = np.asarray([p.e_ref for p in pts])
    prm = os.path.join(os.path.abspath(refit), "topology", "amber", "SYS.prmtop")
    e_exp = energies(prm, [p.geom_mm for p in pts])
    res = {
        "store_run": run, "refit_dir": refit, "mode": mode,
        "export_prmtop": prm, "n_points": len(pts),
        "n_quartets_exported": len(fit.parameter_sets),
        "quartets": sorted(fit.parameter_sets),
        "rmse_train": float(fit.rmse_train),
        "rmse_fit_vs_ref": float(fitting.rmse_relative(e_ref, e_fit)),
        "rmse_export_vs_fit": float(fitting.rmse_relative(e_fit, e_exp)),
        "rmse_export_vs_ref": float(fitting.rmse_relative(e_ref, e_exp)),
        "ridge_used": float(getattr(fit, "ridge_used", 0.0) or 0.0),
        "cancellation_ratio": float(getattr(fit, "cancellation_ratio", float("nan"))),
    }
    json.dump(res, open(out_json, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
