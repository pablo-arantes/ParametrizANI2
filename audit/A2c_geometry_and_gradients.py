"""A2c: three remaining section-10/11 claims, measured independently.

 11.6  the substituent-offset spread on 1-butanol's C3-C4 bond (1.17-3.85 deg sd)
 11.5  the gradient the exported series carries (the "201 kcal/mol/A" argument)
 10.9  the multi-start rebuild improves the d=2 floor under all five zeroing
       conventions by 16-31%

Writes audit/data/A2c_geometry_and_gradients.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from A_mylib import (GT, Grid, centred_rmse, dihedrals_on_stack,  # noqa
                     instances_type_level, make_problem, score_full_grid)

LEGACY = os.path.join(GT, "singlestart")


def substituent_offsets():
    """For each driven central bond, the sd over nodes of (phi_i - phi_driven)."""
    out = {}
    for name in ("butane", "butanol", "ccssco"):
        g = Grid(name, zeroing="type")
        quartets, keys = instances_type_level(g)
        stack = np.asarray(g.geoms["geom_mm"], float)
        m = g.mask()
        table = dihedrals_on_stack(stack, quartets)[m]
        rec = {}
        for di, dq in enumerate(g.driven):
            bond = tuple(sorted(dq[1:3]))
            cols = [j for j, q in enumerate(quartets)
                    if tuple(sorted(q[1:3])) == bond]
            # the driven column for this bond
            dcol = next(j for j in cols if tuple(quartets[j]) in
                        (tuple(dq), tuple(reversed(dq))))
            sds, offs = [], []
            for j in cols:
                d = (table[:, j] - table[:, dcol] + 180.0) % 360.0 - 180.0
                rad = np.radians(d)
                C, S = np.cos(rad).mean(), np.sin(rad).mean()
                R = float(np.hypot(C, S))
                sd = float(np.degrees(np.sqrt(-2.0 * np.log(max(R, 1e-15)))))
                sds.append(sd)
                offs.append(float(np.degrees(np.arctan2(S, C))))
            rec["-".join(map(str, dq))] = {
                "n_torsions_on_bond": len(cols),
                "circular_offsets_deg": offs,
                "circular_sd_deg": sds,
                "sd_min": min(sds), "sd_max": max(sds),
                "sd_min_nonzero": min([s for s in sds if s > 1e-9] or [0.0]),
            }
        out[name] = rec
    return out


def exported_gradients():
    """Peak |dE/dphi| of the exported series, per instance, kcal/mol/rad."""
    out = {}
    for name in ("butane", "butanol", "ccssco"):
        g = Grid(name, zeroing="type")
        prob, _ = make_problem(g, "consistent")
        base = prob.fit()
        ts = {k: tuple(v) for k, v in base["term_sets"].items()}
        rec = {}
        for variant in ("raw", "ridge"):
            f = prob.fit(term_sets=ts, ridge_auto=(variant == "ridge"))
            # dE/dphi of one instance of set k: sum_n -(PK) n sin(n phi - PHASE)
            worst = 0.0
            tot = np.zeros(prob.n)
            for k, terms in f["params"].items():
                b = prob.blocks[k]
                for (n, pk, ph) in terms:
                    gr = -pk * n * np.sin(np.radians(n * b - ph))
                    worst = max(worst, float(np.max(np.abs(gr))))
                    tot += gr.sum(axis=1)
            rec[variant] = {
                "lambda": f["ridge_used"],
                "max_abs_single_instance_dEdphi_kcal_per_rad": worst,
                "max_abs_total_dEdphi_kcal_per_rad": float(np.max(np.abs(tot))),
                "max_abs_pk": f["max_abs_pk"],
                "cancellation_ratio": f["cancellation_ratio"],
            }
        out[name] = rec
    return out


def rebuild_improvement():
    """Five zeroing conventions on the superseded single-start d=2 grid."""
    out = {}
    confs = [("index/nominal", "index", "nominal"),
             ("index/shared", "index", "shared"),
             ("type/nominal", "type", "nominal"),
             ("type/shared", "type", "shared"),
             ("consistent/shared", "type", "consistent")]
    for name in ("butane", "butanol"):
        rec = {}
        for label, zero, cfg in confs:
            try:
                gl = Grid.__new__(Grid)       # load the legacy grid by hand
                import json as _json
                with np.load(os.path.join(LEGACY, f"{name}_grid.npz"),
                             allow_pickle=True) as z:
                    gl.a = {k: z[k] for k in z.files}
                gl.meta = _json.loads(str(gl.a.pop("meta_json").item()))
                gl.name = name
                gl.zeroing = "atom_index"
                gl.side_meta = None
                if zero == "type":
                    with np.load(os.path.join(LEGACY, f"{name}_emm_typelevel.npz"),
                                 allow_pickle=True) as z:
                        e = {k: z[k] for k in z.files}
                    e.pop("meta_json", None)
                    gl.a["ok"] = gl.a["ok"].astype(bool) & e["ok"].astype(bool)
                    for k in ("e_mm", "e_mm_restraint", "angles_mm",
                              "angles_instances_mm"):
                        gl.a[k] = e[k]
                    gl.zeroing = "atom_types"
                with np.load(os.path.join(LEGACY, f"{name}_geoms.npz"),
                             allow_pickle=True) as z:
                    gl.geoms = {"geom_ref": z["geom_ref"], "geom_mm": z["geom_mm"]}
                p, _ = make_problem(gl, cfg)
                f = p.fit()
                old = score_full_grid(gl, p, f)
                gn = Grid(name, zeroing=zero)
                pn, _ = make_problem(gn, cfg)
                fn = pn.fit()
                new = score_full_grid(gn, pn, fn)
                rec[label] = {"singlestart": old, "multistart": new,
                              "improvement_pct": 100.0 * (old - new) / old}
            except Exception as exc:
                rec[label] = {"error": f"{type(exc).__name__}: {exc}"}
        out[name] = rec
    return out


def main():
    out = {"substituent_offsets_11_6": substituent_offsets(),
           "exported_gradients_11_5": exported_gradients(),
           "rebuild_improvement_10_9": rebuild_improvement()}
    print(json.dumps(out["substituent_offsets_11_6"].get("butanol"), indent=1)[:1400])
    print(json.dumps(out["exported_gradients_11_5"], indent=1))
    print(json.dumps(out["rebuild_improvement_10_9"], indent=1))
    with open(os.path.join(HERE, "data", "A2c_geometry_and_gradients.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print("wrote", os.path.join(HERE, "data", "A2c_geometry_and_gradients.json"))


if __name__ == "__main__":
    main()
