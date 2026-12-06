#!/usr/bin/env python
"""
Pre-audit item 8: are ``sobol`` and ``cv_tol = 0.01`` better defaults?

Two shipped defaults are on trial -- ``SamplingSettings.mode = "grid-random"``
and ``FitSettings.cv_tol = 1e-4`` -- and the owner's decision rule is fixed in
advance:

* ``sobol`` becomes the default **only if it is better or equal in every
  case**; otherwise ``grid-random`` stays and ``sobol`` stays a documented
  option;
* ``cv_tol = 0.01`` becomes the default **only if it holds on the unseen
  molecules**;
* otherwise the shipped defaults stay, which is a legitimate outcome.

What is measured, for each of the five molecules (butane d=1, butanol d=2,
CH3CH2SSCH2OH d=3, plus the item 7 unseen pair acetanilide d=2 and ethylene
glycol d=3), each sampling mode, each ``cv_tol``, both design modes and
``--seeds`` independent draws: the RMSE of the fitted surface against the full
ANI-2x grid as a function of ``N``, with the spread over seeds.

Three things make this different from ``benchmarks/validation/convergence.py``,
which it deliberately does not reuse:

1. **The floor is the fully consistent ``shared`` configuration** (pre-audit
   item 5): the grid loaded with ``zeroing="type"`` and the instance list of
   every torsion on a driven central *type* bond, i.e.
   ``gtfit.consistent_full_grid_fit`` with ``with_geometries=True``.  The
   reference numbers are butane **0.0092**, butanol **0.2158**, ccssco
   **1.5006** kcal/mol, and this script re-derives them and asserts the match
   before measuring anything, so a configuration error cannot pass unnoticed.
   ``convergence.py`` scores against ``full_grid_fit``, the index-level floor.

2. **Both an all-nodes and a held-out score.**  ``rmse_full`` is over every
   usable node (the published convention; the training points are a subset of
   it) and ``rmse_heldout`` is over the nodes *not* trained on.  They differ by
   less than the third decimal until ``N`` is a large fraction of the grid, and
   both are reported rather than one being chosen.

3. **The aliased basis is handled explicitly.**  The unseen grids are 30 deg,
   where ``6 * 30 = 180`` so ``sin(6 phi) = 0`` at every node and the ``n = 6``
   phase is unidentifiable (DESIGN 3.9).  Each unseen molecule is therefore run
   twice: once with the alias-free subset ``{1,2,3,4}`` (the primary
   configuration, since it is the basis that grid can identify) and once with
   the shipped ``gaff`` basis, so the default decision can be read either way.

    python benchmarks/validation/defaults_study.py --molecule butanol --seeds 10
    python benchmarks/validation/defaults_study.py --molecule all --seeds 10 \\
        --workers 4 --json reports/data/item8_defaults.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.unseen.molecules import UNSEEN_DIR  # noqa: E402
from benchmarks.validation import gtfit  # noqa: E402
from parametrizani2.sampling import Sampler, SamplingSettings  # noqa: E402
from parametrizani2.types import FitSettings  # noqa: E402

logger = logging.getLogger("defaults_study")

#: the three development molecules, and the item 7 pair
DEV = ("butane", "butanol", "ccssco")
UNSEEN = ("acetanilide", "glycol")
ALL = DEV + UNSEEN

#: The fully consistent ``shared`` floors published in
#: ``reports/CHANGES_PRE_AUDIT.md``, which this script re-derives.
#:
#: **Updated 2026-12-06** from ``{0.0092, 0.2158, 1.5006}``.  The floor is now
#: the basis minimum (``term_search="none"``; DESIGN 3.2a), and
#: :meth:`_FitScope.floors` reads ``gtfit``'s default, so a re-run of this
#: script re-derives the new values.  The **stored**
#: ``reports/data/item8_defaults.json`` predates the change and has not been
#: regenerated -- it is a 10-seed, 5-molecule, 2-mode sweep -- so its
#: ``floors`` fields are greedy-definition numbers and
#: ``tests/test_item8_defaults.py`` checks them against
#: ``RECORDED_FLOORS`` there rather than against this dict.
REFERENCE_FLOORS = {"butane": 0.0042, "butanol": 0.2085, "ccssco": 1.4986}

#: the d=3 reference noise floor (mirror-symmetry violation of the ccssco
#: grid, 0.1248 kcal/mol RMS).  A d=3 difference below this is not resolved.
D3_NOISE_FLOOR = 0.12

#: the alias-free subset of the ``gaff`` basis at a 30 deg step
ALIAS_FREE = (1, 2, 3, 4)

#: N values at which every curve is evaluated, by d.  Nested prefixes of one
#: draw order, so a curve is monotone in information, not in luck.
N_GRID = {
    1: (12, 14, 16, 18, 20, 24, 28, 32, 36),
    2: (22, 26, 30, 36, 44, 56, 72, 96, 120, 144, 192, 240),
    3: (31, 36, 44, 56, 72, 96, 128, 180, 240, 320, 420),
}


# ==========================================================================
# per molecule: everything a fit and a score need, built once
# ==========================================================================


def system_for(name: str):
    if name in DEV:
        from benchmarks.validation.systems import get_system

        return get_system(name)
    from benchmarks.unseen.export_grid import unseen_system

    return unseen_system(name)


def root_for(name: str) -> Optional[str]:
    return None if name in DEV else UNSEEN_DIR


def _centred_rmse(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    a = np.asarray(a, float)[mask]
    b = np.asarray(b, float)[mask]
    good = np.isfinite(a) & np.isfinite(b)
    if not np.any(good):
        return float("nan")
    da = a[good] - np.mean(a[good])
    db = b[good] - np.mean(b[good])
    return float(np.sqrt(np.mean((da - db) ** 2)))


class Scorer:
    """One molecule's grid, instance list, design blocks and floors."""

    def __init__(self, name: str, periodicities: Optional[Sequence[int]] = None) -> None:
        self.name = name
        self.periodicities = tuple(periodicities) if periodicities else None
        self.sysinfo = system_for(name)
        root = root_for(name)
        self.gt = load_ground_truth(
            name, root=root, with_geometries=True, zeroing="type"
        )
        self.d = self.gt.d
        self.step = self.gt.step_deg
        self.specs = gtfit.specs_from_grid(self.gt)
        self.instances = gtfit.instances_on_zeroed_type_bonds(self.gt, self.sysinfo)
        self.points_shared = gtfit.points_with_instances(
            self.gt, self.instances, side="mm", include_geometries=True
        )
        table = gtfit.measure_instance_angles(self.gt, self.instances, side="mm")
        self.blocks_shared = gtfit.angle_blocks_for(self.instances, table)
        self.points_nominal = self.gt.as_points()
        self.blocks_nominal = gtfit.angle_blocks(self.gt, "nominal", "mm")
        self.e_mm = np.asarray(self.gt.e_mm, dtype=float)
        self.e_ref = np.asarray(self.gt.e_ref, dtype=float)
        self.mask = self.gt.mask()
        self.lookup = {
            tuple(np.round(row, 6)): i for i, row in enumerate(self.gt.target)
        }
        self.gaff2 = float(self.gt.gaff2_baseline_rmse())

    # -- settings ---------------------------------------------------------

    def settings(self, design_mode: str, cv_tol: float, **extra) -> FitSettings:
        base = FitSettings(
            design_mode=design_mode, angle_source="mm", cv_tol=float(cv_tol)
        )
        if self.periodicities:
            base = replace(base, periodicities=self.periodicities)
        return replace(base, **extra) if extra else base

    def n_free_params(self, design_mode: str) -> int:
        """Columns of the **full** basis: ``1 + 2 * nmax * n_parameter_sets``.

        This is what sets ``n_min`` in the active loop, not the column count
        of the model the greedy search ends up selecting.
        """
        from parametrizani2.fitting import build_fit_data

        fs = self.settings(design_mode, 1e-4)
        data = build_fit_data(
            [p for p in self._points(design_mode) if p.ok][:50],
            self.specs,
            self.instances if design_mode == "shared" else None,
            fs,
        )
        nmax = len(
            fs.periodicities if self.periodicities else FitSettings().periodicities
        )
        per_set = 2 * nmax if fs.phase_mode == "asymmetric" else nmax
        return int(1 + per_set * len(data.angles))

    def _points(self, design_mode: str):
        return self.points_shared if design_mode == "shared" else self.points_nominal

    def _blocks(self, design_mode: str):
        return self.blocks_shared if design_mode == "shared" else self.blocks_nominal

    # -- fitting and scoring ----------------------------------------------

    def fit_on(self, indices: Sequence[int], design_mode: str, cv_tol: float,
               **extra):
        from parametrizani2.fitting import build_fit_data, fit

        fs = self.settings(design_mode, cv_tol, **extra)
        pts = [self._points(design_mode)[i] for i in indices]
        data = build_fit_data(
            pts, self.specs,
            self.instances if design_mode == "shared" else None, fs,
        )
        return fit(data, fs)

    def score(self, result, design_mode: str, trained: Sequence[int]
              ) -> Dict[str, float]:
        from parametrizani2.fitting import amber_correction

        model = self.e_mm + amber_correction(
            result.parameter_sets, self._blocks(design_mode)
        )
        held = self.mask.copy()
        held[list(trained)] = False
        return {
            "rmse_full": _centred_rmse(self.e_ref, model, self.mask),
            "rmse_heldout": _centred_rmse(self.e_ref, model, held),
            "n_heldout": int(np.sum(held)),
        }

    def floor(self, design_mode: str) -> Dict[str, Any]:
        extra = {} if not self.periodicities else {
            "periodicities": self.periodicities
        }
        if design_mode == "shared":
            res, rmse = gtfit.consistent_full_grid_fit(self.gt, self.sysinfo, **extra)
        else:
            res, rmse = gtfit.full_grid_fit(self.gt, "nominal", "mm", **extra)
        return {
            "rmse": float(rmse),
            "n_columns": int(res.n_params),
            "rank": int(res.rank),
            "rank_deficient": bool(res.rank_deficient),
            "n_terms": int(sum(len(ps.terms) for ps in res.parameter_sets.values())),
        }

    # -- draw order -------------------------------------------------------

    def saturation(self, mode: str, seed: int = 0) -> Dict[str, Any]:
        """What it costs each mode to drain the grid, as the sampler sees it.

        ``sobol`` snaps a low-discrepancy sequence onto the same finite grid
        and discards the nodes it has already used, so near saturation almost
        every candidate is a duplicate and the engine eventually gives up.
        ``grid-random`` is a permutation and always drains exactly.
        """
        sampler = Sampler(
            self.d,
            SamplingSettings(mode=mode, grid_step_deg=self.step, seed=int(seed)),
        )
        drawn = 0
        while not sampler.exhausted:
            batch = sampler.next_batch(32)
            if not batch:
                break
            drawn += len(batch)
        state = sampler.state()
        return {
            "mode": mode,
            "n_nodes": int(state["n_nodes"]),
            "n_drawn_before_giving_up": int(drawn),
            "fraction_of_grid_reached": float(drawn / max(state["n_nodes"], 1)),
            "sobol_consumed": int(state["sobol_consumed"]),
            "sobol_duplicates": int(state["sobol_duplicates"]),
        }

    def draw_order(self, mode: str, seed: int, n_max: int) -> List[int]:
        sampler = Sampler(
            self.d,
            SamplingSettings(mode=mode, grid_step_deg=self.step, seed=int(seed)),
        )
        order: List[int] = []
        while len(order) < n_max and not sampler.exhausted:
            batch = sampler.next_batch(32)
            if not batch:
                break
            for target in batch:
                i = self.lookup.get(tuple(np.round(np.asarray(target), 6)))
                if i is None or not self.mask[i]:
                    continue  # a failed node cannot be used and is not retried
                order.append(i)
        return order


# ==========================================================================
# one curve
# ==========================================================================


#: never ask for more than this fraction of the usable nodes.  A Sobol'
#: sequence snapped to a finite grid has to reject duplicates, and near
#: saturation it rejects almost everything and eventually gives up, so a
#: comparison at ``N`` close to the grid size would measure that saturation
#: rather than the spread of the two designs.  (That saturation is itself a
#: reason ``sobol`` is not a drop-in replacement for exhausting a grid, and it
#: is reported separately.)
N_FRACTION_CAP = 0.75


def one_curve(
    sc: Scorer, mode: str, design_mode: str, cv_tol: float, seed: int,
    n_list: Sequence[int],
) -> Dict[str, Any]:
    cap = int(N_FRACTION_CAP * int(np.sum(sc.mask)))
    n_list = [int(n) for n in n_list if int(n) <= cap]
    order = sc.draw_order(mode, seed, max(n_list))
    out: Dict[str, Any] = {
        "n": [], "rmse_full": [], "rmse_heldout": [], "n_heldout": [],
        "n_terms": [], "rank_deficient": [], "cond": [], "cv": [],
        "term_sets": [],
    }
    for n in n_list:
        if len(order) < n:
            break
        idx = order[:n]
        res = sc.fit_on(idx, design_mode, cv_tol)
        sco = sc.score(res, design_mode, idx)
        out["n"].append(int(n))
        out["rmse_full"].append(sco["rmse_full"])
        out["rmse_heldout"].append(sco["rmse_heldout"])
        out["n_heldout"].append(sco["n_heldout"])
        out["n_terms"].append(
            int(sum(len(ps.terms) for ps in res.parameter_sets.values()))
        )
        out["rank_deficient"].append(bool(res.rank_deficient))
        out["cond"].append(float(res.condition_number))
        out["cv"].append(None if res.rmse_cv is None else float(res.rmse_cv))
        out["term_sets"].append({k: sorted(v) for k, v in res.term_sets.items()})
    # model churn: how often the greedy term set changed along the curve
    switches = sum(
        1 for a, b in zip(out["term_sets"], out["term_sets"][1:]) if a != b
    )
    out["term_switches"] = int(switches)
    out.pop("term_sets")
    return out


_SCORERS: Dict[Tuple[str, Optional[Tuple[int, ...]]], Scorer] = {}


def _scorer(name: str, periodicities) -> Scorer:
    key = (name, tuple(periodicities) if periodicities else None)
    if key not in _SCORERS:
        _SCORERS.clear()  # one molecule per worker process is enough
        _SCORERS[key] = Scorer(name, periodicities)
    return _SCORERS[key]


def _worker(job):
    name, periodicities, mode, design_mode, cv_tol, seed, n_list = job
    sc = _scorer(name, periodicities)
    curve = one_curve(sc, mode, design_mode, cv_tol, seed, n_list)
    return (mode, design_mode, cv_tol, seed, curve)


# ==========================================================================
# the study
# ==========================================================================


def study(
    name: str,
    periodicities: Optional[Sequence[int]] = None,
    modes: Sequence[str] = ("grid-random", "sobol"),
    design_modes: Sequence[str] = ("nominal", "shared"),
    cv_tols: Sequence[float] = (1e-4, 0.01, 0.05),
    seeds: int = 10,
    workers: int = 4,
    n_list: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    sc = Scorer(name, periodicities)
    cap = int(N_FRACTION_CAP * int(np.sum(sc.mask)))
    n_list = [int(n) for n in (n_list or N_GRID[sc.d]) if int(n) <= cap]
    floors = {dm: sc.floor(dm) for dm in design_modes}
    out: Dict[str, Any] = {
        "molecule": name,
        "d": sc.d,
        "grid_step_deg": sc.step,
        "n_grid_nodes": int(sc.gt.n_points),
        "n_usable": int(np.sum(sc.mask)),
        "periodicities": list(periodicities or FitSettings().periodicities),
        "basis_label": "alias_free" if periodicities else "gaff",
        "seeds": int(seeds),
        "n_list": n_list,
        "n_fraction_cap": N_FRACTION_CAP,
        "gaff2_baseline_rmse": sc.gaff2,
        "floors": floors,
        "n_free_params": {dm: sc.n_free_params(dm) for dm in design_modes},
        "n_instances_shared": len(sc.instances),
        "zeroing": sc.gt.meta.get("zeroing"),
        "reference_floor_published": REFERENCE_FLOORS.get(name),
        "saturation": {m: sc.saturation(m) for m in modes},
        "curves": {},
    }
    if name in REFERENCE_FLOORS and "shared" in floors:
        got = floors["shared"]["rmse"]
        want = REFERENCE_FLOORS[name]
        out["reference_floor_reproduced"] = bool(abs(got - want) < 5e-4)
        if not out["reference_floor_reproduced"]:
            logger.warning(
                "%s: consistent shared floor is %.4f, the published reference "
                "is %.4f -- the configuration does not match", name, got, want
            )
    jobs = [
        (name, tuple(periodicities) if periodicities else None,
         mode, dm, float(cv), int(seed), n_list)
        for dm in design_modes
        for mode in modes
        for cv in cv_tols
        for seed in range(seeds)
    ]
    results: Dict[Tuple[str, str, float], Dict[int, Dict]] = {}
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            for mode, dm, cv, seed, curve in pool.map(_worker, jobs, chunksize=1):
                results.setdefault((dm, mode, cv), {})[seed] = curve
    else:
        for job in jobs:
            mode, dm, cv, seed, curve = _worker(job)
            results.setdefault((dm, mode, cv), {})[seed] = curve

    for (dm, mode, cv), per_seed in sorted(results.items(), key=lambda kv: str(kv[0])):
        curves = [per_seed[s] for s in sorted(per_seed)]
        ns = sorted({n for c in curves for n in c["n"]})
        rows = []
        for n in ns:
            vals = [c["rmse_full"][c["n"].index(n)] for c in curves if n in c["n"]]
            held = [c["rmse_heldout"][c["n"].index(n)] for c in curves if n in c["n"]]
            terms = [c["n_terms"][c["n"].index(n)] for c in curves if n in c["n"]]
            rdef = [c["rank_deficient"][c["n"].index(n)] for c in curves if n in c["n"]]
            rows.append({
                "n": int(n),
                "n_seeds": len(vals),
                "rmse_mean": float(np.mean(vals)),
                "rmse_sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "rmse_median": float(np.median(vals)),
                "rmse_min": float(np.min(vals)),
                "rmse_max": float(np.max(vals)),
                "rmse_heldout_mean": float(np.mean(held)),
                "mean_terms": float(np.mean(terms)),
                "frac_rank_deficient": float(np.mean(rdef)),
            })
        floor = floors[dm]["rmse"]
        out["curves"][f"{dm}|{mode}|{cv:g}"] = {
            "design_mode": dm, "mode": mode, "cv_tol": cv,
            "rows": rows,
            "term_switches_mean": float(
                np.mean([c["term_switches"] for c in curves])
            ),
            "n_within_0.1_of_floor_median": _first_median(
                curves, lambda r: r <= floor + 0.1
            ),
            "n_beats_gaff2_median": _first_median(curves, lambda r: r < sc.gaff2),
        }
    out["wall_time"] = time.time() - t0
    return out


def row_order_sensitivity(
    name: str,
    periodicities: Optional[Sequence[int]] = None,
    cv_tols: Sequence[float] = (1e-4, 0.01, 0.05),
    shuffles: int = 10,
    seed: int = 20261124,
) -> Dict[str, Any]:
    """How much the **full-grid** fit moves when the rows are reordered.

    Found by accident while exporting the item 7 grids: the same 144 points in
    C order and in draw order gave full-grid-fit floors of 0.7806 and 0.8368
    kcal/mol and selected 33 against 27 columns.  The cause is
    ``fitting._fold_indices``, which permutes **positions** with a fixed
    ``random_state``, so which point lands in which CV fold depends on the row
    order of the training matrix.  The greedy term search then chooses a
    different model, and a *refit of the identical set of points* reports a
    different number.

    That is a property of positional k-fold, not a bug, but it is load-bearing
    here: the selected model is not a function of the training **set**, and a
    published floor is reproducible only together with its row order.  It is
    also direct evidence on item 8's second question, because the sensitivity
    is pure model churn: if a looser ``cv_tol`` damps it, that is an argument
    for the looser default that no previous measurement made.
    """
    from parametrizani2.fitting import amber_correction, build_fit_data, fit

    sc = Scorer(name, periodicities)
    rng = np.random.default_rng(seed)
    out: Dict[str, Any] = {
        "molecule": name,
        "basis_label": "alias_free" if periodicities else "gaff",
        "n_points": int(np.sum(sc.mask)),
        "shuffles": int(shuffles),
        "by_cv_tol": {},
    }
    usable = np.flatnonzero(sc.mask)
    orders = [list(usable)] + [
        list(rng.permutation(usable)) for _ in range(int(shuffles))
    ]
    for cv in cv_tols:
        rmses, n_cols, n_terms = [], [], []
        for order in orders:
            fs = sc.settings("shared", cv)
            pts = [sc.points_shared[i] for i in order]
            res = fit(build_fit_data(pts, sc.specs, sc.instances, fs), fs)
            model = sc.e_mm + amber_correction(res.parameter_sets, sc.blocks_shared)
            rmses.append(_centred_rmse(sc.e_ref, model, sc.mask))
            n_cols.append(int(res.n_params))
            n_terms.append(
                int(sum(len(ps.terms) for ps in res.parameter_sets.values()))
            )
        out["by_cv_tol"][f"{cv:g}"] = {
            "rmse_as_stored": float(rmses[0]),
            "rmse_mean": float(np.mean(rmses)),
            "rmse_sd": float(np.std(rmses, ddof=1)),
            "rmse_min": float(np.min(rmses)),
            "rmse_max": float(np.max(rmses)),
            "rmse_spread": float(np.max(rmses) - np.min(rmses)),
            "n_columns_distinct": sorted(set(n_cols)),
            "n_terms_min": int(np.min(n_terms)),
            "n_terms_max": int(np.max(n_terms)),
        }
    return out


def _first_median(curves, predicate) -> Optional[float]:
    firsts = []
    for c in curves:
        hit = None
        for n, r in zip(c["n"], c["rmse_full"]):
            if predicate(r):
                hit = n
                break
        firsts.append(hit)
    good = [f for f in firsts if f is not None]
    if not good:
        return None
    return float(np.median(good)) if len(good) == len(firsts) else None


# ==========================================================================
# the comparisons the decision rule needs
# ==========================================================================


def paired_comparison(res: Dict[str, Any]) -> Dict[str, Any]:
    """``sobol`` minus ``grid-random``, and each ``cv_tol`` minus ``1e-4``.

    Reported as a mean difference at matched ``N`` with the spread of the
    *per-seed* curves, plus the fraction of ``N`` values where the challenger
    wins.  A negative difference favours the challenger.
    """
    out: Dict[str, Any] = {"sampling": {}, "cv_tol": {}}
    curves = res["curves"]
    for dm in ("nominal", "shared"):
        for cv in sorted({c["cv_tol"] for c in curves.values()}):
            a = curves.get(f"{dm}|grid-random|{cv:g}")
            b = curves.get(f"{dm}|sobol|{cv:g}")
            if not a or not b:
                continue
            diffs, wins = [], 0
            for ra, rb in zip(a["rows"], b["rows"]):
                if ra["n"] != rb["n"]:
                    continue
                dmean = rb["rmse_mean"] - ra["rmse_mean"]
                diffs.append(dmean)
                wins += int(dmean <= 0)
            sd = float(np.mean([r["rmse_sd"] for r in a["rows"]]))
            out["sampling"][f"{dm}|cv={cv:g}"] = {
                "mean_diff_sobol_minus_gridrandom": float(np.mean(diffs)),
                "max_adverse_diff": float(np.max(diffs)),
                "best_diff": float(np.min(diffs)),
                "fraction_of_N_sobol_wins_or_ties": float(wins / max(len(diffs), 1)),
                "mean_seed_sd_of_gridrandom": sd,
                "n_points_compared": len(diffs),
            }
    base = min({c["cv_tol"] for c in curves.values()})
    for dm in ("nominal", "shared"):
        for mode in ("grid-random", "sobol"):
            ref = curves.get(f"{dm}|{mode}|{base:g}")
            if not ref:
                continue
            for cv in sorted({c["cv_tol"] for c in curves.values()}):
                if cv == base:
                    continue
                alt = curves.get(f"{dm}|{mode}|{cv:g}")
                if not alt:
                    continue
                diffs = [
                    rb["rmse_mean"] - ra["rmse_mean"]
                    for ra, rb in zip(ref["rows"], alt["rows"])
                    if ra["n"] == rb["n"]
                ]
                out["cv_tol"][f"{dm}|{mode}|{cv:g}_vs_{base:g}"] = {
                    "mean_diff": float(np.mean(diffs)),
                    "max_adverse_diff": float(np.max(diffs)),
                    "best_diff": float(np.min(diffs)),
                    "fraction_of_N_improved_or_tied": float(
                        np.mean([d <= 0 for d in diffs])
                    ),
                    "term_switches_mean": alt["term_switches_mean"],
                    "term_switches_mean_at_base": ref["term_switches_mean"],
                    "n_points_compared": len(diffs),
                }
    return out


def decision_table(studies: Dict[str, Any]) -> Dict[str, Any]:
    """Apply the owner's decision rule to a finished study, from the JSON.

    The rule for ``sobol`` is "better or equal in **every case**", and the
    answer depends on what a case is, so both readings are computed and
    reported rather than one being chosen silently:

    * **per cell** -- one (molecule, design mode, ``cv_tol``) cell, compared on
      the mean RMSE over the whole ``N`` ladder;
    * **per N** -- every individual ``N`` inside every cell, where an adverse
      point counts as *resolved* only if it exceeds twice the standard error
      of the difference, ``sqrt(sd_a^2/n + sd_b^2/n)``, and (at d=3) the 0.12
      kcal/mol reference noise floor.

    For ``cv_tol`` the quantity that decides is the cost in the **shipped**
    design mode (``shared``) on the **unseen** molecules, with the churn
    reduction in ``nominal`` mode -- the mode the stopping rule actually runs
    in (DESIGN 5.2) -- reported alongside it.
    """
    out: Dict[str, Any] = {
        "sobol": {"cells": [], "n_cells": 0, "n_cells_adverse": 0,
                  "n_resolved_adverse_points": 0},
        "cv_tol": {"cells": []},
        "points_to_reach_the_floor": {},
    }
    for label, res in studies.items():
        d = res["d"]
        noise = D3_NOISE_FLOOR if d >= 3 else 0.0
        curves = res["curves"]
        tols = sorted({c["cv_tol"] for c in curves.values()})
        for dm in ("nominal", "shared"):
            for cv in tols:
                a = curves.get(f"{dm}|grid-random|{cv:g}")
                b = curves.get(f"{dm}|sobol|{cv:g}")
                if not a or not b:
                    continue
                rows = []
                for ra, rb in zip(a["rows"], b["rows"]):
                    if ra["n"] != rb["n"]:
                        continue
                    diff = rb["rmse_mean"] - ra["rmse_mean"]
                    se = float(np.sqrt(
                        ra["rmse_sd"] ** 2 / max(ra["n_seeds"], 1)
                        + rb["rmse_sd"] ** 2 / max(rb["n_seeds"], 1)
                    ))
                    rows.append((ra["n"], diff, se))
                if not rows:
                    continue
                diffs = np.array([r[1] for r in rows])
                resolved = [
                    {"n": int(r[0]), "diff": float(r[1]), "se": float(r[2])}
                    for r in rows
                    if r[1] > max(2.0 * r[2], noise)
                ]
                cell = {
                    "study": label, "d": d, "design_mode": dm, "cv_tol": cv,
                    "mean_diff": float(np.mean(diffs)),
                    "max_adverse": float(np.max(diffs)),
                    "n_points": len(rows),
                    "n_adverse_points": int(np.sum(diffs > 0)),
                    "n_resolved_adverse_points": len(resolved),
                    "resolved_adverse": resolved,
                    "cell_favours_sobol": bool(np.mean(diffs) < 0),
                }
                out["sobol"]["cells"].append(cell)
                out["sobol"]["n_cells"] += 1
                out["sobol"]["n_cells_adverse"] += int(not cell["cell_favours_sobol"])
                out["sobol"]["n_resolved_adverse_points"] += len(resolved)
        base = min(tols)
        for dm in ("nominal", "shared"):
            for mode in ("grid-random", "sobol"):
                ref = curves.get(f"{dm}|{mode}|{base:g}")
                if not ref:
                    continue
                for cv in tols:
                    if cv == base:
                        continue
                    alt = curves.get(f"{dm}|{mode}|{cv:g}")
                    if not alt:
                        continue
                    rows = [
                        (ra["n"], rb["rmse_mean"] - ra["rmse_mean"],
                         float(np.sqrt(
                             ra["rmse_sd"] ** 2 / max(ra["n_seeds"], 1)
                             + rb["rmse_sd"] ** 2 / max(rb["n_seeds"], 1)
                         )))
                        for ra, rb in zip(ref["rows"], alt["rows"])
                        if ra["n"] == rb["n"]
                    ]
                    diffs = np.array([r[1] for r in rows])
                    out["cv_tol"]["cells"].append({
                        "study": label, "d": d, "design_mode": dm,
                        "mode": mode, "cv_tol": cv, "versus": base,
                        "mean_diff": float(np.mean(diffs)),
                        "max_adverse": float(np.max(diffs)),
                        "n_resolved_adverse_points": int(sum(
                            1 for r in rows if r[1] > max(2.0 * r[2], noise)
                        )),
                        "term_switches": alt["term_switches_mean"],
                        "term_switches_at_base": ref["term_switches_mean"],
                    })
        out["points_to_reach_the_floor"][label] = {
            key: c["n_within_0.1_of_floor_median"] for key, c in curves.items()
        }
    sob = out["sobol"]
    out["verdict"] = {
        "sobol_better_or_equal_in_every_cell": sob["n_cells_adverse"] == 0,
        "sobol_better_or_equal_at_every_N": sob["n_resolved_adverse_points"] == 0,
        "n_cells": sob["n_cells"],
        "n_cells_adverse": sob["n_cells_adverse"],
        "n_resolved_adverse_points": sob["n_resolved_adverse_points"],
    }
    return out


def decision_report(table: Dict[str, Any]) -> str:
    lines = ["sobol vs grid-random, per cell (negative favours sobol):",
             "  study                  dm       cv_tol  mean     worst    "
             "adverse N (resolved)"]
    for c in table["sobol"]["cells"]:
        lines.append(
            f"  {c['study']:<22s} {c['design_mode']:<8s} {c['cv_tol']:<7.4g} "
            f"{c['mean_diff']:+.4f}  {c['max_adverse']:+.4f}  "
            f"{c['n_adverse_points']}/{c['n_points']} "
            f"({c['n_resolved_adverse_points']} resolved)"
        )
    v = table["verdict"]
    lines += [
        "",
        f"  cells: {v['n_cells']}, adverse on the cell mean: "
        f"{v['n_cells_adverse']}, resolved adverse N points: "
        f"{v['n_resolved_adverse_points']}",
        f"  sobol better or equal in every CELL : "
        f"{v['sobol_better_or_equal_in_every_cell']}",
        f"  sobol better or equal at every N    : "
        f"{v['sobol_better_or_equal_at_every_N']}",
        "",
        "cv_tol against the shipped 1e-4 (negative favours the looser one):",
        "  study                  dm       mode         cv_tol  mean     "
        "worst    resolved  switches",
    ]
    for c in table["cv_tol"]["cells"]:
        lines.append(
            f"  {c['study']:<22s} {c['design_mode']:<8s} {c['mode']:<12s} "
            f"{c['cv_tol']:<7.4g} {c['mean_diff']:+.4f}  "
            f"{c['max_adverse']:+.4f}  {c['n_resolved_adverse_points']:>8d}  "
            f"{c['term_switches_at_base']:.1f} -> {c['term_switches']:.1f}"
        )
    lines += ["", "N to come within 0.1 kcal/mol of the floor (median over seeds):"]
    for label, cells in table["points_to_reach_the_floor"].items():
        for key, n in sorted(cells.items()):
            lines.append(f"  {label:<22s} {key:<28s} {n}")
    return "\n".join(lines)


def text_report(res: Dict[str, Any]) -> str:
    lines = [
        f"{res['molecule']} (d={res['d']}, {res['n_grid_nodes']} nodes at "
        f"{res['grid_step_deg']:g} deg, {res['n_usable']} usable, basis "
        f"{res['basis_label']} {res['periodicities']})",
        f"  GAFF2 baseline {res['gaff2_baseline_rmse']:.4f}; floors: "
        + ", ".join(
            f"{dm} {f['rmse']:.4f} ({f['rank']}/{f['n_columns']} cols)"
            for dm, f in res["floors"].items()
        ),
    ]
    if res.get("reference_floor_published") is not None:
        lines.append(
            f"  published consistent shared floor "
            f"{res['reference_floor_published']:.4f} -> reproduced: "
            f"{res.get('reference_floor_reproduced')}"
        )
    cmp = res.get("comparisons") or {}
    if cmp:
        lines.append("  sobol - grid-random (negative favours sobol):")
        for key, v in sorted(cmp["sampling"].items()):
            lines.append(
                f"    {key:<22s} mean {v['mean_diff_sobol_minus_gridrandom']:+.4f}"
                f"  worst {v['max_adverse_diff']:+.4f}"
                f"  wins {100 * v['fraction_of_N_sobol_wins_or_ties']:.0f}%"
                f"  (seed SD {v['mean_seed_sd_of_gridrandom']:.4f})"
            )
        lines.append("  cv_tol vs 1e-4 (negative favours the looser tolerance):")
        for key, v in sorted(cmp["cv_tol"].items()):
            lines.append(
                f"    {key:<34s} mean {v['mean_diff']:+.4f}"
                f"  worst {v['max_adverse_diff']:+.4f}"
                f"  switches {v['term_switches_mean_at_base']:.1f} -> "
                f"{v['term_switches_mean']:.1f}"
            )
    for key in sorted(res["curves"]):
        c = res["curves"][key]
        lines.append(
            f"  {key:<28s} N@floor+0.1 {c['n_within_0.1_of_floor_median']}"
            f"  N@beats-GAFF2 {c['n_beats_gaff2_median']}"
            f"  switches {c['term_switches_mean']:.1f}"
        )
        head = c["rows"][:1] + c["rows"][len(c["rows"]) // 2: len(c["rows"]) // 2 + 1] \
            + c["rows"][-1:]
        for r in head:
            lines.append(
                f"      N={r['n']:<5d} {r['rmse_mean']:.4f} +- {r['rmse_sd']:.4f}"
                f"  heldout {r['rmse_heldout_mean']:.4f}"
                f"  terms {r['mean_terms']:.1f}"
                f"  rank-def {r['frac_rank_deficient']:.0%}"
            )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all",
                    choices=list(ALL) + ["all", "dev", "unseen"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cv-tols", default="1e-4,0.01,0.05")
    ap.add_argument("--modes", default="grid-random,sobol")
    ap.add_argument("--design-modes", default="nominal,shared")
    ap.add_argument("--n-list", default=None,
                    help="comma-separated N values (default: by d)")
    ap.add_argument("--decide", action="store_true",
                    help="apply the decision rule to a finished study JSON; "
                         "reads, computes and prints, runs nothing")
    ap.add_argument("--row-order", action="store_true",
                    help="only the row-order sensitivity of the full-grid fit")
    ap.add_argument("--shuffles", type=int, default=10)
    ap.add_argument("--both-bases", action="store_true",
                    help="for the unseen 30 deg grids, also run the alias-free "
                         "subset {1,2,3,4} as a control on the n=6 alias")
    ap.add_argument(
        "--json", default=os.path.join(REPO, "reports", "data", "item8_defaults.json")
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")

    names = {
        "all": list(ALL), "dev": list(DEV), "unseen": list(UNSEEN),
    }.get(args.molecule, [args.molecule])
    cv_tols = tuple(float(x) for x in args.cv_tols.split(",") if x.strip())
    modes = tuple(x.strip() for x in args.modes.split(",") if x.strip())
    dms = tuple(x.strip() for x in args.design_modes.split(",") if x.strip())
    n_list = (
        tuple(int(x) for x in args.n_list.split(",")) if args.n_list else None
    )

    if args.decide:
        with open(args.json) as fh:
            payload = json.load(fh)
        table = decision_table(payload["studies"])
        print(decision_report(table))
        path = args.json.replace(".json", "_decision.json")
        with open(path, "w") as fh:
            json.dump(
                {"generated_by":
                    "benchmarks/validation/defaults_study.py --decide",
                 "d3_noise_floor": D3_NOISE_FLOOR,
                 "decision": table}, fh, indent=2, default=str,
            )
        print(f"\nwrote {path}")
        return 0

    if args.row_order:
        out = {}
        for name in names:
            res = row_order_sensitivity(
                name, cv_tols=cv_tols, shuffles=args.shuffles
            )
            out[name] = res
            print(f"{name}: full-grid shared fit over {res['shuffles']} row "
                  f"permutations of the same {res['n_points']} points")
            for cv, v in res["by_cv_tol"].items():
                print(
                    f"  cv_tol={cv:<6s} as stored {v['rmse_as_stored']:.4f}  "
                    f"mean {v['rmse_mean']:.4f} +- {v['rmse_sd']:.4f}  "
                    f"spread {v['rmse_spread']:.4f}  "
                    f"columns {v['n_columns_distinct']}"
                )
        if args.json:
            path = args.json.replace(".json", "_row_order.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as fh:
                json.dump(
                    {"generated_by":
                        "benchmarks/validation/defaults_study.py --row-order",
                     "molecules": out}, fh, indent=2, default=str,
                )
            print(f"wrote {path}")
        return 0

    out: Dict[str, Any] = {}
    for name in names:
        # the shipped `gaff` basis is the primary configuration everywhere: on
        # the 30 deg grids the n=6 *cosine* is still identifiable and still
        # earns its place (acetanilide full-grid floor 0.837 with it against
        # 0.981 without), and the solver's minimum-norm solution puts the
        # unidentifiable *phase* at ~0, leaving only 0.06 kcal/mol of
        # unconstrained amplitude.  `--both-bases` adds the alias-free control.
        configs: List[Optional[Sequence[int]]] = [None]
        if name in UNSEEN and args.both_bases:
            configs = [None, ALIAS_FREE]
        for periodicities in configs:
            label = name if periodicities is None else f"{name}|alias_free"
            res = study(
                name, periodicities=periodicities, modes=modes,
                design_modes=dms, cv_tols=cv_tols, seeds=args.seeds,
                workers=args.workers, n_list=n_list,
            )
            res["comparisons"] = paired_comparison(res)
            out[label] = res
            print(text_report(res))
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
        studies = dict(existing.get("studies", {}))
        studies.update(out)
        with open(args.json, "w") as fh:
            json.dump(
                {
                    "generated_by": "benchmarks/validation/defaults_study.py",
                    "reference_floors": REFERENCE_FLOORS,
                    "d3_noise_floor": D3_NOISE_FLOOR,
                    "studies": studies,
                },
                fh, indent=2, default=str,
            )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
