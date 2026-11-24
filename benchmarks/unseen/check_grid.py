#!/usr/bin/env python
"""
Quality and floors of the item 7 grids, with the project's own guards.

Runs, on each unseen grid:

* every check in ``benchmarks/ground_truth/surface_checks.py`` -- torus
  completeness, seam continuity, isolated-node spikes and **mirror symmetry**,
  the one detector that needs no reference recomputation;
* the branch-gap distribution the multi-start generator recorded at every node
  (``gen_branch_gap``), read out of the ``fit`` store, which is the direct
  measure of "did ``n_starts = 4`` find the lowest branch";
* the non-driven rotamer coverage guard (both molecules have *no* non-driven
  rotamer, which is reported rather than skipped silently);
* the full-grid-fit floors, in ``nominal`` and in the fully consistent
  ``shared`` configuration, with the default ``gaff`` basis **and** with the
  alias-free ``{1,2,3,4}`` set -- which is what a 30 deg grid can actually
  identify (DESIGN 3.9: ``6 * 30 = 180``, so ``sin(6 phi) = 0`` at every node
  and the ``n = 6`` phase is unidentifiable however many points are added).

    python benchmarks/unseen/check_grid.py --molecule all
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.ground_truth.surface_checks import check_grid  # noqa: E402
from benchmarks.unseen.export_grid import unseen_system  # noqa: E402
from benchmarks.unseen.molecules import MOLECULES, UNSEEN_DIR  # noqa: E402
from benchmarks.validation import gtfit  # noqa: E402
from parametrizani2.sampling import alias_report, coarsest_alias_free_step  # noqa: E402
from parametrizani2.types import FitSettings  # noqa: E402

logger = logging.getLogger("check_grid")

#: the alias-free subset of the ``gaff`` basis at a 30 deg step
ALIAS_FREE = (1, 2, 3, 4)


def _dist(values) -> Dict[str, Any]:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
        "frac_above_0.05": float(np.mean(v > 0.05)),
        "frac_above_0.5": float(np.mean(v > 0.5)),
    }


def branch_gaps(run_dir: str) -> Dict[str, Any]:
    """The multi-start branch gap at every node, from the ``fit`` store.

    ``driver.PointComputer`` copies the generator's diagnostics into the
    point's metadata, so this costs nothing: ``gen_branch_gap`` is the energy
    gap between the start that won and the best *other* start at the same
    target.  It is the quantity ``reports/conformer_benchmark.md`` used to
    validate ``n_starts = 4`` at d=2 and explicitly **not** at d=3.
    """
    from parametrizani2.store import PointStore

    store_dir = os.path.join(run_dir, "store")
    if not os.path.isdir(store_dir):
        return {"available": False, "reason": f"no store at {store_dir}"}
    store = PointStore.open(store_dir, load_geometries=False)
    gaps, usable, selected = [], [], []
    for p in store.points:
        meta = p.meta or {}
        if meta.get("gen_branch_gap") is not None:
            gaps.append(float(meta["gen_branch_gap"]))
        if meta.get("gen_n_usable") is not None:
            usable.append(int(meta["gen_n_usable"]))
        if meta.get("gen_selected") is not None:
            selected.append(str(meta["gen_selected"]))
    store.close()
    out = {"available": bool(gaps), "branch_gap": _dist(gaps)}
    if usable:
        out["n_usable_starts"] = _dist(usable)
        out["min_usable_starts"] = int(min(usable))
    if selected:
        names, counts = np.unique(np.asarray(selected, dtype=object), return_counts=True)
        order = np.argsort(-counts)
        out["selected_start_counts"] = {
            str(names[i]): int(counts[i]) for i in order
        }
        out["n_distinct_winning_starts"] = int(len(names))
        out["fraction_won_by_the_most_frequent_start"] = float(
            counts[order[0]] / len(selected)
        )
    return out


def floors(name: str, root: str = UNSEEN_DIR) -> Dict[str, Any]:
    """Full-grid-fit floors, four configurations."""
    sysinfo = unseen_system(name)
    index = load_ground_truth(name, root=root, with_geometries=True)
    typed = load_ground_truth(
        name, root=root, with_geometries=True, zeroing="type"
    )
    out: Dict[str, Any] = {
        "gaff2_baseline_rmse": float(index.gaff2_baseline_rmse()),
        "n_usable": int(np.sum(index.mask())),
    }
    for label, periodicities in (("gaff", None), ("alias_free", ALIAS_FREE)):
        extra = {} if periodicities is None else {"periodicities": periodicities}
        res_n, rmse_n = gtfit.full_grid_fit(index, "nominal", "mm", **extra)
        res_s, rmse_s = gtfit.consistent_full_grid_fit(typed, sysinfo, **extra)
        out[label] = {
            "periodicities": list(periodicities or (1, 2, 3, 4, 6)),
            "nominal": {
                "rmse": float(rmse_n),
                "n_columns": int(res_n.n_params),
                "rank": int(res_n.rank),
                "rank_deficient": bool(res_n.rank_deficient),
                "cond": float(res_n.condition_number),
                "n_terms": int(
                    sum(len(ps.terms) for ps in res_n.parameter_sets.values())
                ),
            },
            "shared_consistent": {
                "rmse": float(rmse_s),
                "n_columns": int(res_s.n_params),
                "rank": int(res_s.rank),
                "rank_deficient": bool(res_s.rank_deficient),
                "cond": float(res_s.condition_number),
                "n_terms": int(
                    sum(len(ps.terms) for ps in res_s.parameter_sets.values())
                ),
                "term_sets": {k: sorted(v) for k, v in res_s.term_sets.items()},
            },
        }
        # the same fit with no model selection, to expose the rank loss the
        # alias costs on the *forced* full basis
        res_full, rmse_full = gtfit.consistent_full_grid_fit(
            typed, sysinfo, term_search="none", **extra
        )
        out[label]["shared_consistent_full_basis"] = {
            "rmse": float(rmse_full),
            "n_columns": int(res_full.n_params),
            "rank": int(res_full.rank),
            "rank_deficient": bool(res_full.rank_deficient),
            "cond": float(res_full.condition_number),
        }
    return out


def mirror_pairs(name: str, root: str = UNSEEN_DIR, tol: float = 0.05
                 ) -> Dict[str, Any]:
    """Which nodes carry the mirror-symmetry violation, and what it costs.

    ``E(-phi) = E(phi)`` holds exactly for an achiral molecule, and a relaxed
    scan can only ever *over*estimate the minimum at a node.  So for a
    discordant mirror pair the **higher** member is the defective one, and
    counting the pairs says whether the violation is diffuse noise (many small
    discrepancies, i.e. optimizer convergence) or a handful of nodes on the
    wrong branch (a multi-start failure).

    The floor is then recomputed with the higher member of every discordant
    pair dropped, which bounds how much of the measured floor is reference
    error rather than basis error.
    """
    from benchmarks.ground_truth.surface_checks import grid_index

    gt = load_ground_truth(name, root=root, with_geometries=True, zeroing="type")
    idx = grid_index(gt)
    n, d = idx["n_per_axis"], idx["d"]
    flat = np.asarray(idx["_flat"])
    e = np.asarray(gt.arrays["e_ref"], float)
    row_of = np.full(n**d, -1, dtype=np.int64)
    row_of[flat] = np.arange(flat.size)
    sub = np.array(np.unravel_index(np.arange(n**d), (n,) * d)).T
    mirror_flat = np.ravel_multi_index(
        tuple(((-sub[:, j]) % n) for j in range(d)), (n,) * d
    )
    worse: List[int] = []
    diffs: List[float] = []
    for cell in range(n**d):
        i, j = int(row_of[cell]), int(row_of[int(mirror_flat[cell])])
        if i < 0 or j < 0 or i == j:
            continue
        if not (gt.mask()[i] and gt.mask()[j]):
            continue
        diff = float(e[i] - e[j])
        if cell < int(mirror_flat[cell]):
            diffs.append(diff)
        if diff > tol:
            worse.append(i)
    worse = sorted(set(worse))
    out = {
        "tol_kcal": tol,
        "n_pairs": len(diffs),
        "n_discordant_pairs": int(sum(1 for x in diffs if abs(x) > tol)),
        "n_defective_nodes": len(worse),
        "defective_nodes": [
            {
                "row": int(i),
                "target": [float(x) for x in gt.arrays["target"][i]],
                "excess_kcal": float(
                    e[i] - e[int(row_of[int(mirror_flat[int(flat[i])])])]
                ),
                "branch_gap": None,
            }
            for i in worse[:20]
        ],
        "max_pair_diff": float(np.max(np.abs(diffs))) if diffs else 0.0,
        "rms_pair_diff": float(np.sqrt(np.mean(np.square(diffs)))) if diffs else 0.0,
    }
    # the floor with the defective nodes dropped: a sensitivity, not a fix
    if worse:
        sysinfo = unseen_system(name)
        instances = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
        points = gtfit.points_with_instances(
            gt, instances, side="mm", include_geometries=True
        )
        table = gtfit.measure_instance_angles(gt, instances, side="mm")
        blocks = gtfit.angle_blocks_for(instances, table)
        from parametrizani2.fitting import amber_correction, build_fit_data, fit

        keep = np.asarray(gt.mask()).copy()
        keep[worse] = False
        for label, periodicities in (("gaff", None), ("alias_free", ALIAS_FREE)):
            fs = FitSettings(design_mode="shared", angle_source="mm")
            if periodicities:
                from dataclasses import replace

                fs = replace(fs, periodicities=tuple(periodicities))
            kept_points = [p for i, p in enumerate(points) if keep[i]]
            res = fit(build_fit_data(kept_points, gtfit.specs_from_grid(gt),
                                     instances, fs), fs)
            model = np.asarray(gt.e_mm, float) + amber_correction(
                res.parameter_sets, blocks
            )
            ref = np.asarray(gt.arrays["e_ref"], float)
            a, b = ref[keep], model[keep]
            good = np.isfinite(a) & np.isfinite(b)
            da = a[good] - np.mean(a[good])
            db = b[good] - np.mean(b[good])
            out[f"floor_without_defective_{label}"] = float(
                np.sqrt(np.mean((da - db) ** 2))
            )
    return out


def alias_cost(name: str, root: str = UNSEEN_DIR) -> Dict[str, Any]:
    """What the ``n = 6`` alias leaves unconstrained **in the fitted model**.

    DESIGN 3.9 states the alias as a rank loss on the ideal grid.  The fit does
    not use the ideal grid: ``angle_source="mm"`` builds the design matrix on
    the *achieved* angles, which miss their node by a fraction of a degree, so
    ``sin(6 phi)`` is tiny rather than exactly zero and the solver sees a
    nearly collinear column it keeps instead of a zero column it would report.

    The consequence is exact and worth stating in the AMBER form.  With
    ``PK (1 + cos(n phi - PHASE))`` at ``phi = k * 30``:

        cos(6 phi - PHASE) = cos(180 k - PHASE) = (-1)^k cos(PHASE)

    so every grid node sees only ``cos(PHASE)``, while at the mid-points
    ``phi = 15 + k * 30`` it sees only ``sin(PHASE)``.  The ``sin(PHASE)``
    half of every ``n = 6`` term is therefore **fitted to nothing and scored
    on nothing**: ``PK * |sin(PHASE)|`` is an excursion of the exported force
    field that this grid can neither constrain nor detect.
    """
    sysinfo = unseen_system(name)
    gt = load_ground_truth(name, root=root, with_geometries=True, zeroing="type")
    res, rmse = gtfit.consistent_full_grid_fit(gt, sysinfo)
    rows = []
    for key, ps in res.parameter_sets.items():
        for term in ps.terms:
            n = int(getattr(term, "periodicity", getattr(term, "n", 0)))
            if n != 6:
                continue
            pk = float(term.pk)
            phase = float(term.phase)
            rows.append({
                "quartet_key": key,
                "pk": pk,
                "phase_deg": phase,
                "on_node_amplitude": abs(pk * np.cos(np.radians(phase))),
                "unconstrained_amplitude": abs(pk * np.sin(np.radians(phase))),
            })
    return {
        "rmse_shared_consistent": float(rmse),
        "n6_terms_kept": len(rows),
        "terms": rows,
        "total_unconstrained_amplitude": float(
            sum(r["unconstrained_amplitude"] for r in rows)
        ),
        "note": "unconstrained_amplitude is PK*|sin(PHASE)|: the part of each "
                "n=6 term that is zero at every node of a 30 deg grid, so it "
                "is neither fitted nor scored, and is free to be wrong in the "
                "exported frcmod.",
    }


def rotamers(name: str, root: str = UNSEEN_DIR) -> Dict[str, Any]:
    gt = load_ground_truth(name, root=root, with_geometries=True)
    from parametrizani2.conformers import potential_stereocenters

    quartets = [list(q) for q in gt.nondriven_rotamer_quartets()]
    return {
        "nondriven_rotamer_quartets": quartets,
        "coverage": gt.nondriven_rotamer_coverage(source="ref", n_bins=3),
        "potential_stereocenters": sorted(
            int(i) for i in potential_stereocenters(gt.molecule_context().mol)
        ),
    }


def instance_keying(name: str, root: str = UNSEEN_DIR) -> Dict[str, Any]:
    """Measure each stored instance column's quartet on its own geometry."""
    from parametrizani2.topology import measure_dihedrals

    gt = load_ground_truth(name, root=root, with_geometries=True)
    q = [tuple(int(x) for x in row) for row in gt.instance_quartets()]
    stored = np.asarray(gt.arrays["angles_instances_mm"], dtype=float)
    geoms = np.asarray(gt.geometries["geom_mm"], dtype=float)
    usable = np.flatnonzero(gt.mask())
    rng = np.random.default_rng(20261124)
    pick = rng.choice(usable, size=min(16, usable.size), replace=False)
    worst = 0.0
    for i in pick:
        measured = measure_dihedrals(geoms[i], q)
        for m, s in zip(measured, stored[i]):
            if np.isfinite(m) and np.isfinite(s):
                worst = max(worst, abs((m - s + 180.0) % 360.0 - 180.0))
    return {
        "n_columns": len(q),
        "n_nodes_checked": int(pick.size),
        "worst_disagreement_deg": float(worst),
    }


def aliasing(name: str) -> Dict[str, Any]:
    mol = MOLECULES[name]
    fs = FitSettings()
    rep = alias_report(mol.step_deg, fs.periodicities)
    clean = alias_report(mol.step_deg, ALIAS_FREE)
    return {
        "step_deg": mol.step_deg,
        "gaff_basis": {
            "clean": bool(rep.clean),
            "message": rep.message(),
            "coarsest_alias_free_step": float(
                coarsest_alias_free_step(fs.periodicities)
            ),
        },
        "alias_free_subset": {
            "periodicities": list(ALIAS_FREE),
            "clean": bool(clean.clean),
            "coarsest_alias_free_step": float(coarsest_alias_free_step(ALIAS_FREE)),
        },
    }


def report(name: str, root: str = UNSEEN_DIR) -> Dict[str, Any]:
    run_dir = os.path.join(REPO, "work", "item7", name)
    out = {
        "molecule": name,
        "smiles": MOLECULES[name].smiles,
        "dihedrals": [list(q) for q in MOLECULES[name].dihedrals],
        "labels": list(MOLECULES[name].labels),
        "surface_checks": check_grid(name, root=root),
        "aliasing": aliasing(name),
        "alias_cost": alias_cost(name, root=root),
        "generator": branch_gaps(run_dir),
        "rotamers": rotamers(name, root=root),
        "instance_keying": instance_keying(name, root=root),
        "mirror_pairs": mirror_pairs(name, root=root),
        "floors": floors(name, root=root),
    }
    return out


def text_report(res: Dict[str, Any]) -> str:
    sc = res["surface_checks"]
    ms = sc["surfaces"]["e_ref"]["mirror_symmetry"]
    g = res["generator"].get("branch_gap", {})
    f = res["floors"]
    lines = [
        f"{res['molecule']}: d={sc['d']}, step={sc['step_deg']:g} deg, "
        f"{sc['n_points']} nodes, {sc['n_usable']} usable, {sc['n_failed']} failed",
        f"  strategy            : {sc['strategy']}",
        f"  complete torus      : {sc['indexing']['complete']}",
        f"  mirror violation    : {ms.get('rms', float('nan')):.4f} kcal/mol RMS "
        f"(max {ms.get('max_abs', float('nan')):.3f}, "
        f"{100 * (ms.get('rms_over_range') or 0):.2f}% of the "
        f"{ms.get('energy_range', float('nan')):.2f} kcal/mol range)",
        f"  stereocentres       : {res['rotamers']['potential_stereocenters']} "
        "(the mirror symmetry applies only if empty)",
        f"  non-driven rotamers : {res['rotamers']['nondriven_rotamer_quartets']}",
        f"  branch gap          : median {g.get('median', float('nan')):.2e}, "
        f"p95 {g.get('p95', float('nan')):.3f}, max {g.get('max', float('nan')):.3f} "
        f"kcal/mol; {100 * g.get('frac_above_0.05', 0):.1f}% above 0.05",
        f"  instance keying     : worst "
        f"{res['instance_keying']['worst_disagreement_deg']:.4f} deg over "
        f"{res['instance_keying']['n_columns']} columns",
        f"  GAFF2 baseline      : {f['gaff2_baseline_rmse']:.4f} kcal/mol",
        f"  aliasing at {res['aliasing']['step_deg']:g} deg: "
        f"gaff clean={res['aliasing']['gaff_basis']['clean']}, "
        f"alias-free subset {res['aliasing']['alias_free_subset']['periodicities']}"
        f" clean={res['aliasing']['alias_free_subset']['clean']}",
    ]
    mp = res.get("mirror_pairs") or {}
    if mp:
        lines.append(
            f"  mirror pairs        : {mp['n_discordant_pairs']}/{mp['n_pairs']} "
            f"discordant above {mp['tol_kcal']} kcal/mol, "
            f"{mp['n_defective_nodes']} defective node(s), worst excess "
            f"{mp['max_pair_diff']:.3f}"
        )
        for key in ("floor_without_defective_gaff",
                    "floor_without_defective_alias_free"):
            if key in mp:
                lines.append(f"    {key:<36s} {mp[key]:.4f}")
    ac = res.get("alias_cost") or {}
    if ac:
        lines.append(
            f"  n=6 terms kept      : {ac['n6_terms_kept']}, total "
            f"PK*|sin(PHASE)| unconstrained by this grid "
            f"{ac['total_unconstrained_amplitude']:.4f} kcal/mol"
        )
        for r in ac["terms"]:
            lines.append(
                f"    {r['quartet_key']:<16s} PK {r['pk']:.4f} PHASE "
                f"{r['phase_deg']:8.3f}  on-node {r['on_node_amplitude']:.4f}"
                f"  unconstrained {r['unconstrained_amplitude']:.4f}"
            )
    for label in ("gaff", "alias_free"):
        b = f[label]
        lines.append(f"  basis {label} {b['periodicities']}:")
        for mode in ("nominal", "shared_consistent", "shared_consistent_full_basis"):
            m = b[mode]
            lines.append(
                f"    {mode:<30s} RMSE {m['rmse']:.4f}  rank {m['rank']}/"
                f"{m['n_columns']}  cond {m['cond']:.3g}"
                + ("  RANK DEFICIENT" if m["rank_deficient"] else "")
            )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=sorted(MOLECULES) + ["all"])
    ap.add_argument("--root", default=UNSEEN_DIR)
    ap.add_argument(
        "--json",
        default=os.path.join(REPO, "reports", "data", "unseen_grid_checks.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    names = sorted(MOLECULES) if args.molecule == "all" else [args.molecule]
    out: Dict[str, Any] = {}
    for name in names:
        out[name] = report(name, root=args.root)
        print(text_report(out[name]))
        print()
    if args.json:
        os.makedirs(os.path.dirname(args.json), exist_ok=True)
        existing: Dict[str, Any] = {}
        if os.path.exists(args.json):
            try:
                with open(args.json) as fh:
                    existing = json.load(fh)
            except (OSError, json.JSONDecodeError):
                existing = {}
        grids = dict(existing.get("grids", {}))
        grids.update(out)
        with open(args.json, "w") as fh:
            json.dump(
                {"generated_by": "benchmarks/unseen/check_grid.py",
                 "grids": grids}, fh, indent=2, default=str,
            )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
