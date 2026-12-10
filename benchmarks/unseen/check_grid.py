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

#: the alias-free subset of the ``gaff`` basis at a 30 deg step.  Kept as a
#: module constant because every 30 deg number in the reports was measured
#: against it; :func:`alias_free_subset` derives the same thing from the step
#: so that a grid at another step gets the subset *its* step identifies.
ALIAS_FREE = (1, 2, 3, 4)


def alias_free_subset(step_deg: float, periodicities: Optional[Sequence[int]] = None
                      ) -> tuple:
    """The largest subset of the basis a ``step_deg`` grid can identify.

    At 30 deg and the ``gaff`` basis this is ``ALIAS_FREE`` -- ``sin(6 phi)``
    vanishes at every node, so ``n = 6`` must go.  At any alias-free step (5,
    10, 12, 15, 18, 20, 24 deg for ``gaff``; DESIGN 3.9) it is the whole
    basis, and the ``alias_free`` control leg of :func:`floors` becomes an
    exact duplicate of the ``gaff`` leg -- which is itself the finding.
    """
    ns = tuple(int(n) for n in (periodicities or FitSettings().periodicities))
    rep = alias_report(float(step_deg), ns)
    bad = set(rep.sin_vanishes) | set(rep.cos_is_constant)
    for a, b, _kind in rep.collinear_pairs:
        bad.add(max(int(a), int(b)))
    return tuple(n for n in sorted(set(ns)) if n not in bad)


def aliased_periodicities(step_deg: float, n_max: int = 24) -> tuple:
    """Every ``n <= n_max`` whose sine vanishes on a ``step_deg`` grid.

    ``n * step`` a multiple of 180 deg collapses
    ``cos(n phi - PHASE)`` onto ``(-1)^k cos(PHASE)`` at every node, so the
    ``sin(PHASE)`` half of such a term is fitted to nothing and scored on
    nothing.  Same arithmetic as
    ``benchmarks/md_populations/md_extension.py:alias_audit``, which reads the
    exported frcmod rather than the in-memory fit.
    """
    step = float(step_deg)
    return tuple(n for n in range(1, int(n_max) + 1)
                 if abs((n * step) % 180.0) < 1e-9)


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
    free = alias_free_subset(MOLECULES[name].step_deg)
    out["alias_free_subset_of_this_step"] = list(free)
    for label, periodicities in (("gaff", None), ("alias_free", free)):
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
        free = alias_free_subset(MOLECULES[name].step_deg)
        for label, periodicities in (("gaff", None), ("alias_free", free)):
            # Two variants, because they answer different questions and the
            # pair is the only honest comparison:
            #
            # DECIDED (coordinator, 2026-11-25): the **un-suffixed** field is
            # the ridge-OFF one.
            #
            # This field is a *floor* sensitivity -- "does dropping the
            # defective nodes move the floor?" -- so it is only meaningful
            # against ``floors[label]["shared_consistent"]["rmse"]``, which
            # ``floors()`` measures with ``gtfit.FLOOR_SETTINGS_OVERRIDES``
            # (the penalty off, because a floor regularised toward zero is not
            # a floor).  Measuring the numerator with the production ridge and
            # the denominator without it compares two different quantities.
            #
            # It also removes a live reproducibility trap.  Every recorded
            # ``floor_without_defective_*`` number in ``reports/data/`` was
            # produced before ``ridge_auto`` existed, i.e. with no penalty at
            # all -- so the stored values are ridge-off while the field had
            # come to be *recomputed* ridge-on.  Regenerating
            # ``unseen_grid_checks.json`` would therefore have changed
            # acetanilide's 0.8235 / 0.9571 to 0.9430 / 1.0832 and broken
            # ``test_acetanilide_floor_is_basis_limited_not_reference_limited``
            # **with no change to the underlying data**.
            #
            # ``_unridged`` is kept as a back-compatible alias of the
            # un-suffixed field (identical by construction), and the
            # production-ridge variant is available as ``_ridged`` for anyone
            # who wants it -- though it is not comparable with any floor.
            #
            # THE SAME TRAP FIRED AGAIN, 2026-12-06.  ``FLOOR_SETTINGS_OVERRIDES``
            # now also carries ``term_search="none"`` (the floor is the basis
            # minimum, DESIGN 3.2a), so recomputing these fields gives
            # acetanilide 0.6539 / 0.8354 where ``reports/data/
            # unseen_grid_checks.json`` stores 0.8235 / 0.9571.  That file
            # was then NOT regenerable here -- it also reads the item 7 ``fit``
            # stores for the branch-gap distribution and ``work/item7/`` is not
            # committed -- so its ``floors`` and ``floor_without_defective_*``
            # fields stayed **pre-change greedy measurements**.
            #
            # REGENERATED 2026-12-09 (the fourth floor change, the reference
            # side made branch-consistent, reports/changes/
            # branch_consistent_eref.md).  ``main`` now carries the recorded
            # branch-gap distribution over, labelled, when the store is absent,
            # and recomputes every other field from the committed grid, so
            # the file describes today's grids at today's floor definition.
            # The file as it stood before, last written 2026-11-26 and so
            # describing the grids as they were before the MM-side fix
            # (31d4abb), is kept as
            # ``reports/data/unseen_grid_checks_pre_branch_fix.json``; the
            # assertions about the item 7 / item 9c grids read that one.
            for suffix, extra in (
                ("", dict(gtfit.FLOOR_SETTINGS_OVERRIDES)),
                ("_unridged", dict(gtfit.FLOOR_SETTINGS_OVERRIDES)),
                ("_ridged", {}),
            ):
                from dataclasses import replace

                fs = FitSettings(design_mode="shared", angle_source="mm")
                if periodicities:
                    fs = replace(fs, periodicities=tuple(periodicities))
                if extra:
                    fs = replace(fs, **extra)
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
                out[f"floor_without_defective_{label}{suffix}"] = float(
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

    **Step-aware (pre-audit item 9c).**  Which periodicities a step aliases is
    now derived from the step (:func:`aliased_periodicities`) instead of being
    hard-coded to ``n = 6``, so that the same report can be run on an
    alias-free grid.  ``total_unconstrained_amplitude`` sums only the terms
    *this* step aliases, which at 30 deg is exactly the ``n = 6`` set it
    always was; ``n = 6`` is additionally reported whatever the step, because
    it is the amplitude the 30-vs-24 deg comparison turns on.
    """
    sysinfo = unseen_system(name)
    step = float(MOLECULES[name].step_deg)
    aliased = aliased_periodicities(step)
    gt = load_ground_truth(name, root=root, with_geometries=True, zeroing="type")
    res, rmse = gtfit.consistent_full_grid_fit(gt, sysinfo)
    rows = []
    for key, ps in res.parameter_sets.items():
        for term in ps.terms:
            n = int(getattr(term, "periodicity", getattr(term, "n", 0)))
            if n != 6 and n not in aliased:
                continue
            pk = float(term.pk)
            phase = float(term.phase)
            rows.append({
                "quartet_key": key,
                "periodicity": n,
                "aliased_by_this_step": bool(n in aliased),
                "pk": pk,
                "phase_deg": phase,
                "on_node_amplitude": abs(pk * np.cos(np.radians(phase))),
                "unconstrained_amplitude": abs(pk * np.sin(np.radians(phase))),
            })
    n6 = [r for r in rows if r["periodicity"] == 6]
    alias_rows = [r for r in rows if r["aliased_by_this_step"]]
    return {
        "rmse_shared_consistent": float(rmse),
        "grid_step_deg": step,
        "aliased_periodicities": list(aliased),
        "n6_terms_kept": len(n6),
        "n_aliased_terms_kept": len(alias_rows),
        "terms": rows,
        "total_unconstrained_amplitude": float(
            sum(r["unconstrained_amplitude"] for r in alias_rows)
        ),
        # reported at every step, aliased or not: these are the amplitudes the
        # 30 deg grid could not constrain the phase of (10-16 kcal/mol each on
        # acetanilide), so their size at an alias-free step is the comparison
        "n6_sum_abs_pk": float(sum(r["pk"] for r in n6)),
        "n6_max_abs_pk": float(max((r["pk"] for r in n6), default=0.0)),
        "n6_sum_sin_amplitude": float(
            sum(r["unconstrained_amplitude"] for r in n6)
        ),
        "note": "unconstrained_amplitude is PK*|sin(PHASE)|: the part of a "
                f"term that is zero at every node of a {step:g} deg grid, so "
                "it is neither fitted nor scored, and is free to be wrong in "
                "the exported frcmod. It is summed over the periodicities "
                f"this step aliases, {list(aliased)}; n=6 rows are listed "
                "whatever the step and carry aliased_by_this_step to say "
                "which case they are.",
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
    free = alias_free_subset(mol.step_deg)
    clean = alias_report(mol.step_deg, free)
    return {
        "step_deg": mol.step_deg,
        "aliased_periodicities": list(aliased_periodicities(mol.step_deg)),
        "gaff_basis": {
            "clean": bool(rep.clean),
            "message": rep.message(),
            "coarsest_alias_free_step": float(
                coarsest_alias_free_step(fs.periodicities)
            ),
        },
        "alias_free_subset": {
            "periodicities": list(free),
            "clean": bool(clean.clean),
            "coarsest_alias_free_step": float(coarsest_alias_free_step(free)),
            "is_the_whole_gaff_basis": bool(
                tuple(free) == tuple(sorted(set(int(n) for n in fs.periodicities)))
            ),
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
                    "floor_without_defective_gaff_unridged",
                    "floor_without_defective_alias_free",
                    "floor_without_defective_alias_free_unridged"):
            if key in mp:
                lines.append(f"    {key:<44s} {mp[key]:.4f}")
    ac = res.get("alias_cost") or {}
    if ac:
        lines.append(
            f"  n=6 terms kept      : {ac['n6_terms_kept']} "
            f"(sum PK {ac.get('n6_sum_abs_pk', float('nan')):.3f}, max "
            f"{ac.get('n6_max_abs_pk', float('nan')):.3f} kcal/mol); "
            f"{ac.get('n_aliased_terms_kept', ac['n6_terms_kept'])} term(s) at "
            f"an ALIASED periodicity "
            f"{ac.get('aliased_periodicities', [6])}, total PK*|sin(PHASE)| "
            f"unconstrained by this grid "
            f"{ac['total_unconstrained_amplitude']:.4f} kcal/mol"
        )
        for r in ac["terms"]:
            lines.append(
                f"    {r['quartet_key']:<16s} n={r.get('periodicity', 6)} "
                f"PK {r['pk']:.4f} PHASE "
                f"{r['phase_deg']:8.3f}  on-node {r['on_node_amplitude']:.4f}"
                f"  PK|sin| {r['unconstrained_amplitude']:.4f}"
                + ("  ALIASED" if r.get("aliased_by_this_step", True) else "")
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
        for name, res in out.items():
            # The branch-gap distribution is read out of the item 7 ``fit``
            # stores (``work/item7/<name>/store``), which are not committed.
            # Where the store is absent, the recorded distribution is carried
            # over and labelled; it describes the generator's own multi-start
            # selection at build time, which no later change to the grid
            # touches. Every other field is recomputed from the committed grid.
            old_gen = (grids.get(name) or {}).get("generator") or {}
            if not res["generator"].get("available") and old_gen.get("available"):
                res["generator"] = dict(old_gen)
                res["generator"]["carried_over"] = (
                    "the item 7 fit store is not in this checkout; this is the "
                    "distribution recorded when the grid was built, carried "
                    "over unchanged by benchmarks/unseen/check_grid.py"
                )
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
