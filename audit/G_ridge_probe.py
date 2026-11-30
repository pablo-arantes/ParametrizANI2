#!/usr/bin/env python
"""Auditor G: what does the automatic ridge cost on an unseen molecule?

SUMMARY.md section 0 says the automatically selected ridge "costs almost no
accuracy".  This fits the same data with ridge_auto on (the shipped default)
and off, at several N drawn by the shipped sampler, and reports the full-grid
RMSE of each, plus the ridge that was selected and the cancellation ratio.

usage: python G_ridge_probe.py <run_dir> <out.json>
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


def main():
    run, out_json = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    st = store.PointStore.open(os.path.join(run, "store"), load_geometries=True)
    meta = st.meta
    pts = [p for p in st.points if p.ok]
    mol2 = meta["mol2"] if os.path.exists(meta["mol2"]) else \
        os.path.join(run, "prep", "ligand.mol2")
    top = topology.read_mol2(mol2)
    specs = topology.resolve_dihedral_specs(
        top, [DihedralSpec(indices=tuple(q)) for q in meta["dihedrals"]])
    inv = topology.build_torsion_inventory(top, specs)
    d = int(meta["d"])
    step = float(meta["settings"]["sampling"]["grid_step_deg"])

    fs = FitSettings()
    data = fitting.build_fit_data(pts, specs, inv.instances, fs)
    targets = [tuple(round(float(x), 6) for x in p.target) for p in pts]
    idx_of = {t: i for i, t in enumerate(targets)}

    smp = sampling.Sampler(d, sampling.SamplingSettings(
        mode="sobol", grid_step_deg=step, seed=0))
    order = []
    while len(order) < len(pts):
        try:
            b = smp.next_batch(16)
        except Exception:
            break
        if not b:
            break
        for t in b:
            k = tuple(round(float(x), 6) for x in t)
            if k in idx_of:
                order.append(idx_of[k])

    rows = []
    for n in (100, 200, 300, 400, 500, len(pts)):
        if n > len(order):
            continue
        sub = data.take(order[:n])
        for auto in (True, False):
            f = fitting.fit(sub, replace(fs, ridge_auto=auto), specs=specs)
            pred = fitting.fitted_energies(f, data.angles, data.e_mm)
            rows.append({
                "N": n, "ridge_auto": auto,
                "ridge_used": float(getattr(f, "ridge_used", 0.0) or 0.0),
                "cancellation_ratio": float(getattr(f, "cancellation_ratio",
                                                    float("nan"))),
                "sum_abs_pk": float(getattr(f, "sum_abs_pk", float("nan"))),
                "max_abs_pk": float(getattr(f, "max_abs_pk", float("nan"))),
                "rmse_train": float(f.rmse_train),
                "rmse_cv": None if f.rmse_cv is None else float(f.rmse_cv),
                "rmse_fullgrid": float(fitting.rmse_relative(data.e_ref, pred)),
                "n_params": int(f.n_params),
            })
            print(rows[-1])
    json.dump({"run": run, "n_points": len(pts), "rows": rows},
              open(out_json, "w"), indent=2)
    print("wrote", out_json)


if __name__ == "__main__":
    main()
