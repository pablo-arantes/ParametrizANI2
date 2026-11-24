#!/usr/bin/env python
"""
Pre-audit item 1 and 2: the held-out stopping rule, measured at d = 1, 2, 3.

What this script answers
------------------------
**Item 1.** The rule DESIGN section 5 specifies -- max change of the fitted
correction over the last ``k = 5`` refits, on a 5 deg analytic grid, below
0.05 kcal/mol -- never fires at ``d = 3`` (0/8 runs, every ``cv_tol``, out to
360 points) and its ``d = 2`` behaviour is decided at the third decimal
place: it *missed* by 0.0003 kcal/mol on the superseded single-start butanol
grid and fires on the rebuilt multi-start one.  Replace it with a rule that
watches the data: hold out a sixth of the sampled points, never fit them, and
stop when their RMSE stops improving.  Report, per run, **the N where it
stops** and **the RMSE gap to the full-grid floor at that N**.

**Item 2.** DESIGN 5.2 says the loop converges on a ``nominal`` model and
ships a ``shared`` one because the grid-based metric cannot be evaluated in
``shared`` mode at all.  The held-out points are *computed*, so they carry
every torsion instance's measured angle -- which is exactly what an
uncomputed grid node does not have.  So the same rule is run in ``shared``
mode here, directly, and the ``nominal``/``shared`` gap is re-measured on the
rebuilt grids.

Everything is measured against the **consistent reference configuration**
(type-level zeroing + the type-level instance list, with geometries attached
so the instance keying is verified geometrically rather than positionally):
``gtfit.consistent_full_grid_fit``, floors butane 0.0092, butanol 0.2158,
ccssco 1.5006 kcal/mol.

Three arms per (molecule, seed), all on the **same** draw sequence so the
comparison is not confounded by sampling:

``corr_change``
    The shipped rule.  Fits **every** sampled point in ``nominal`` mode and
    drives the real ``driver.ConvergenceMonitor`` with the shipped
    ``ConvergenceSettings``.  This is the old number, reproduced.
``heldout/nominal``
    The new rule: 1/6 reserved, ``nominal`` fit on the rest.
``heldout/shared``
    The new rule in the design mode that actually ships.

Honesty notes that apply to every number below
----------------------------------------------
* The **d = 3 reference noise floor is ~0.12 kcal/mol** (mirror-symmetry
  violation 0.1248 RMS, max 4.055; ``n_starts = 4`` is validated at d = 2 and
  explicitly not at d = 3).  A d = 3 gap below ~0.12 is **not resolved**.
* Fits here start as early as the engine allows (``--n-min-fit``, default
  ``2*d + 4``) rather than at the shipped ``n_min = 2 * n_free_params``.
  Starting at ``n_min`` is what censored the old "points to beat GAFF2"
  numbers from below (item 3); a stopping-point distribution measured that
  way cannot report a stop below its own first fit.
* The butane grid is **36 nodes** (10 deg, d = 1), so a 1/6 reserve is 6
  points and ``min_heldout = 8`` can never be reached.  d = 1 is therefore
  run with ``min_heldout = 6``, a documented deviation, and the estimator's
  scatter at h = 6 is reported so the reader can discount it.  A full d = 1
  scan is 36 points anyway, so a stopping rule saves at most 36 reference
  optimizations there.

    python benchmarks/validation/heldout_stopping.py --molecule butanol \
        --runs 20 --workers 9 --json reports/data/heldout_butanol.json
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from benchmarks.validation import gtfit  # noqa: E402
from benchmarks.validation.systems import cached_only  # noqa: E402
from parametrizani2.driver import (  # noqa: E402
    ConvergenceMonitor,
    ConvergenceSettings,
    HeldOutMonitor,
    HeldOutSettings,
    HeldOutSplit,
    ProductionFitter,
    assert_no_leak,
    heldout_rmse,
)
from parametrizani2.sampling import Sampler, SamplingSettings  # noqa: E402
from parametrizani2.types import FitSettings  # noqa: E402

#: how far from the floor counts as "a good fit is in hand", for the
#: budget calibration.  0.1 kcal/mol is the thesis's "same as the full scan"
#: criterion, which is also what DESIGN 5.1 used.
DEFAULT_WITHIN = 0.1

#: default cap on sampled points, per molecule
N_MAX = {"butane": 36, "butanol": 300, "ccssco": 420}

_CACHE: Dict[str, Any] = {}


# --------------------------------------------------------------------------
# the reference configuration, built once per process
# --------------------------------------------------------------------------


class Bench:
    """One molecule's grid, instance list, floors and full-grid angle blocks.

    Built once and reused across seeds: nothing in it depends on the seed,
    and rebuilding it per run would dominate the wall time at d = 3.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        gt = load_ground_truth(name, zeroing="type", with_geometries=True)
        sysinfo = cached_only(name)
        if sysinfo is None:
            raise RuntimeError(
                f"no cached GAFF2 topology for {name!r}; build it with "
                "`python benchmarks/ground_truth/ship_topology.py --molecule "
                f"{name}` (the shared-mode instance list needs it)"
            )
        self.gt = gt
        self.d = gt.d
        self.specs = gtfit.specs_from_grid(gt)
        self.instances = gtfit.instances_on_zeroed_type_bonds(gt, sysinfo)
        # full-grid angle blocks for scoring, in both design modes
        self.table_shared = gtfit.measure_instance_angles(gt, self.instances, "mm")
        self.blocks_shared = gtfit.angle_blocks_for(self.instances, self.table_shared)
        self.blocks_nominal = gtfit.angle_blocks(gt, "nominal", "mm")
        self.e_mm = np.asarray(gt.e_mm, dtype=float)
        # the floors every gap below is measured against
        _res, self.floor_shared = gtfit.consistent_full_grid_fit(gt, sysinfo)
        _res, self.floor_nominal = gtfit.full_grid_fit(gt, "nominal", "mm")
        self.gaff2 = float(gt.gaff2_baseline_rmse())
        # SamplePoints carrying instance angles AND geometries, so
        # build_fit_data verifies the instance keying geometrically
        self.points = gtfit.points_with_instances(
            gt, self.instances, "mm", include_geometries=True
        )
        self.mask = gt.mask()
        self.lookup = {
            tuple(np.round(row, 6)): i for i, row in enumerate(gt.target)
        }

    def floor(self, mode: str) -> float:
        return self.floor_shared if mode == "shared" else self.floor_nominal

    def blocks(self, mode: str) -> Dict[str, np.ndarray]:
        return self.blocks_shared if mode == "shared" else self.blocks_nominal

    def full_grid_rmse(self, fit, mode: str) -> float:
        """RMSE of this fit's exported surface over **every** usable node."""
        from parametrizani2.fitting import amber_correction

        blocks = self.blocks(mode)
        present = {k: v for k, v in blocks.items() if k in fit.parameter_sets}
        if not present:
            return float("nan")
        model = self.e_mm + amber_correction(fit.parameter_sets, present)
        return float(self.gt.rmse_against_reference(model))

    def fitter(self, mode: str, cv_tol: float) -> ProductionFitter:
        base = FitSettings(
            design_mode=mode, angle_source="mm", cv_tol=float(cv_tol)
        )
        if mode == "shared":
            return ProductionFitter(
                self.d,
                settings=base,
                instances=self.instances,
                specs=self.specs,
            )
        return ProductionFitter(
            self.d,
            quartet_keys=[s.quartet_key for s in self.specs],
            settings=base,
        )


def bench(name: str) -> Bench:
    if name not in _CACHE:
        _CACHE[name] = Bench(name)
    return _CACHE[name]


# --------------------------------------------------------------------------
# one run
# --------------------------------------------------------------------------


def draw_sequence(b: Bench, seed: int, n_max: int, mode: str = "grid-random"):
    """The sampler's own point sequence, relabelled by **draw rank**.

    ``point_id`` is overwritten with the draw rank because that is what the
    held-out split keys on (and what :class:`ActiveLoop` would assign).  The
    grid's own ``point_id`` is the node index, which is a different thing.
    """
    sampler = Sampler(
        b.d,
        SamplingSettings(mode=mode, grid_step_deg=b.gt.step_deg, seed=int(seed)),
    )
    out = []
    rank = 0
    while len(out) < n_max and not sampler.exhausted:
        for target in sampler.next_batch(8):
            idx = b.lookup.get(tuple(np.round(np.asarray(target), 6)))
            if idx is None or not b.mask[idx]:
                continue
            p = copy.copy(b.points[idx])
            p.point_id = rank
            rank += 1
            out.append(p)
            if len(out) >= n_max:
                break
    return out


def run_one(
    name: str,
    seed: int,
    modes: Sequence[str] = ("nominal", "shared"),
    heldout: Optional[HeldOutSettings] = None,
    cv_tol: float = 0.01,
    n_max: Optional[int] = None,
    n_min_fit: Optional[int] = None,
    batch: Optional[int] = None,
    within: float = DEFAULT_WITHIN,
    with_corr_arm: bool = True,
) -> Dict[str, Any]:
    """One seed: the old rule and the held-out rule on the same draw order."""
    b = bench(name)
    n_max = int(n_max or N_MAX.get(name, 300))
    batch = int(batch or max(1, b.d))
    n_min_fit = int(n_min_fit or (2 * b.d + 4))
    hs = heldout or HeldOutSettings()
    split = HeldOutSplit(hs)

    pts = draw_sequence(b, seed, n_max)
    rec: Dict[str, Any] = {
        "molecule": name,
        "d": b.d,
        "seed": int(seed),
        "cv_tol": float(cv_tol),
        "n_max": n_max,
        "batch": batch,
        "n_min_fit": n_min_fit,
        "n_sampled": len(pts),
        "within": float(within),
        "heldout_settings": split.state(),
        "floor_nominal": b.floor_nominal,
        "floor_shared": b.floor_shared,
        "gaff2": b.gaff2,
        "arms": {},
    }

    # ---- arm A: the shipped correction-change rule, nominal, no reserve.
    #
    # This arm also carries the DESIGN 5.2 option (i) re-measurement: at
    # every step the *same* points are also fitted in shared mode, so that
    # at the nominal rule's certification point we can say how far the
    # shipped shared fit sits above its own floor.  Phase 3 reported +0.037
    # with a 3x thinner margin than nominal's -- on the superseded grid.
    if with_corr_arm:
        fitter_a = b.fitter("nominal", cv_tol)
        fitter_a_sh = b.fitter("shared", cv_tol)
        monitor = ConvergenceMonitor(b.d, ConvergenceSettings())
        arm: Dict[str, Any] = {
            "n": [], "rmse_full": [], "rmse_full_shared_shadow": [],
            "corr_change_window": [],
            "stop_n": None, "rmse_full_at_stop": None, "gap_at_stop": None,
            "shared_shadow_at_stop": None, "shared_shadow_gap_at_stop": None,
            "reach_n": None, "first_eligible_n": None,
            "floor": b.floor_nominal,
        }
        for n in range(n_min_fit, len(pts) + 1, batch):
            sub = pts[:n]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    fit = fitter_a.fit(sub)
                except Exception:  # noqa: BLE001
                    continue
                try:
                    fit_sh = fitter_a_sh.fit(sub)
                    shadow = b.full_grid_rmse(fit_sh, "shared")
                except Exception:  # noqa: BLE001
                    shadow = float("nan")
            state = monitor.update(fit, fitter_a, n)
            full = b.full_grid_rmse(fit, "nominal")
            arm["n"].append(n)
            arm["rmse_full"].append(full)
            arm["rmse_full_shared_shadow"].append(
                None if not np.isfinite(shadow) else float(shadow)
            )
            arm["corr_change_window"].append(
                None if state.corr_change_window is None
                else float(state.corr_change_window)
            )
            if (
                arm["reach_n"] is None
                and np.isfinite(full)
                and full <= b.floor_nominal + within
            ):
                arm["reach_n"] = n
            if state.converged and arm["stop_n"] is None:
                arm["stop_n"] = n
                arm["rmse_full_at_stop"] = full
                arm["gap_at_stop"] = float(full - b.floor_nominal)
                if np.isfinite(shadow):
                    arm["shared_shadow_at_stop"] = float(shadow)
                    arm["shared_shadow_gap_at_stop"] = float(
                        shadow - b.floor_shared
                    )
                break
        arm["n_free_params"] = int(fitter_a.n_free_params)
        rec["arms"]["corr_change/nominal"] = arm

    # ---- arm B: the held-out rule, in each design mode
    for mode in modes:
        fitter = b.fitter(mode, cv_tol)
        hm = HeldOutMonitor(hs)
        floor = b.floor(mode)
        arm = {
            "n": [], "n_train": [], "n_heldout": [],
            "rmse_full": [], "rmse_heldout": [], "rmse_heldout_centred": [],
            "heldout_improvement": [], "n_terms": [],
            "stop_n": None, "stop_n_train": None, "stop_n_heldout": None,
            "rmse_full_at_stop": None, "gap_at_stop": None,
            "reach_n": None, "reach_n_train": None,
            # the first N at which the criterion is even allowed to fire, so
            # a stop that is censored from below is visible rather than
            # reported as a result
            "first_eligible_n": None,
            "n_free_params": int(fitter.n_free_params),
            "floor": floor,
        }
        for n in range(n_min_fit, len(pts) + 1, batch):
            sub = pts[:n]
            train, held = split.partition(sub)
            if not train:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    fit = fitter.fit(train)
                except Exception:  # noqa: BLE001
                    continue
            # the leak guard runs on every refit, not once at the end
            assert_no_leak(fit, train, held)
            ho = heldout_rmse(fit, fitter, train, held, offset=hs.offset)
            ho_c = heldout_rmse(fit, fitter, train, held, offset="heldout")
            state = hm.update(
                ho, n_train=sum(1 for p in train if p.ok), n_heldout=len(held)
            )
            full = b.full_grid_rmse(fit, mode)
            arm["n"].append(n)
            arm["n_train"].append(len(train))
            arm["n_heldout"].append(len(held))
            arm["rmse_full"].append(full)
            arm["rmse_heldout"].append(None if ho is None else float(ho))
            arm["rmse_heldout_centred"].append(
                None if ho_c is None else float(ho_c)
            )
            arm["heldout_improvement"].append(
                None if state.improvement is None else float(state.improvement)
            )
            arm["n_terms"].append(
                int(sum(len(p.terms) for p in fit.parameter_sets.values()))
            )
            if arm["reach_n"] is None and np.isfinite(full) and full <= floor + within:
                arm["reach_n"] = n
                arm["reach_n_train"] = len(train)
            if (
                arm["first_eligible_n"] is None
                and state.n_eligible >= hs.window + 1
            ):
                arm["first_eligible_n"] = n
            if state.converged and arm["stop_n"] is None:
                arm["stop_n"] = n
                arm["stop_n_train"] = len(train)
                arm["stop_n_heldout"] = len(held)
                arm["rmse_full_at_stop"] = full
                arm["gap_at_stop"] = (
                    None if not np.isfinite(full) else float(full - floor)
                )
                break
        rec["arms"][f"heldout/{mode}"] = arm
    return rec


def _worker(args):
    (name, seed, modes, hs_kw, cv_tol, n_max, n_min_fit, batch, within, corr) = args
    return run_one(
        name, seed, modes, HeldOutSettings(**hs_kw), cv_tol, n_max,
        n_min_fit, batch, within, corr,
    )


def _hs_kwargs(hs: HeldOutSettings) -> Dict[str, Any]:
    return dict(
        fraction=hs.fraction, assignment=hs.assignment, seed=hs.seed,
        tol_kcal=hs.tol_kcal, window=hs.window, min_heldout=hs.min_heldout,
        max_heldout=hs.max_heldout, offset=hs.offset,
    )


# --------------------------------------------------------------------------
# the study
# --------------------------------------------------------------------------


def _stats(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    good = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not good:
        return {"n": 0}
    a = np.asarray(good, dtype=float)
    return {
        "n": int(a.size),
        "median": float(np.median(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "q1": float(np.percentile(a, 25)),
        "q3": float(np.percentile(a, 75)),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=1)) if a.size > 1 else 0.0,
    }


def study(
    name: str,
    runs: int = 20,
    modes: Sequence[str] = ("nominal", "shared"),
    heldout: Optional[HeldOutSettings] = None,
    cv_tol: float = 0.01,
    n_max: Optional[int] = None,
    n_min_fit: Optional[int] = None,
    batch: Optional[int] = None,
    within: float = DEFAULT_WITHIN,
    workers: int = 9,
    with_corr_arm: bool = True,
) -> Dict[str, Any]:
    hs = heldout or HeldOutSettings()
    hs_kw = _hs_kwargs(hs)
    jobs = [
        (name, s, list(modes), hs_kw, cv_tol, n_max, n_min_fit, batch,
         within, with_corr_arm)
        for s in range(runs)
    ]
    recs: List[Dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for r in pool.map(_worker, jobs):
                recs.append(r)
    else:
        recs = [_worker(j) for j in jobs]

    out: Dict[str, Any] = {
        "molecule": name,
        "d": recs[0]["d"],
        "runs": len(recs),
        "cv_tol": float(cv_tol),
        "within": float(within),
        "heldout_settings": recs[0]["heldout_settings"],
        "n_min_fit": recs[0]["n_min_fit"],
        "batch": recs[0]["batch"],
        "n_max": recs[0]["n_max"],
        "n_sampled": recs[0]["n_sampled"],
        "floor_nominal": recs[0]["floor_nominal"],
        "floor_shared": recs[0]["floor_shared"],
        "gaff2": recs[0]["gaff2"],
        "arms": {},
        "estimator": {},
        "runs_raw": recs,
    }

    arm_names = sorted({k for r in recs for k in r["arms"]})
    for arm in arm_names:
        got = [r["arms"][arm] for r in recs if arm in r["arms"]]
        fired = [a["stop_n"] for a in got if a["stop_n"] is not None]
        out["arms"][arm] = {
            "n_fired": len(fired),
            "n_runs": len(got),
            "n_free_params": got[0].get("n_free_params"),
            "floor": got[0].get("floor"),
            "stop_n": _stats([a["stop_n"] for a in got]),
            "stop_n_per_param": _stats(
                [
                    None if a["stop_n"] is None
                    else a["stop_n"] / float(a["n_free_params"])
                    for a in got
                ]
            ),
            "rmse_full_at_stop": _stats([a["rmse_full_at_stop"] for a in got]),
            "gap_at_stop": _stats([a.get("gap_at_stop") for a in got]),
            "reach_n": _stats([a.get("reach_n") for a in got]),
            "reach_n_per_param": _stats(
                [
                    None if a.get("reach_n") is None
                    else a["reach_n"] / float(a["n_free_params"])
                    for a in got
                ]
            ),
            "first_eligible_n": _stats([a.get("first_eligible_n") for a in got]),
            # DESIGN 5.2 option (i), on the corr_change arm: how far the
            # shipped shared fit sits above its own floor at the point the
            # nominal rule certifies convergence
            "shared_shadow_gap_at_stop": _stats(
                [a.get("shared_shadow_gap_at_stop") for a in got]
            ),
            "shared_shadow_at_stop": _stats(
                [a.get("shared_shadow_at_stop") for a in got]
            ),
            "n_stopped_at_first_eligible": sum(
                1
                for a in got
                if a["stop_n"] is not None
                and a.get("first_eligible_n") is not None
                and a["stop_n"] <= a["first_eligible_n"]
            ),
            "best_rmse_full_seen": _stats(
                [
                    min(
                        (v for v in a["rmse_full"] if v is not None and np.isfinite(v)),
                        default=None,
                    )
                    for a in got
                ]
            ),
        }

    # is the held-out RMSE a fair estimate of the full-grid RMSE?
    for mode in modes:
        arm = f"heldout/{mode}"
        pairs: List[Tuple[int, float, float, float]] = []
        for r in recs:
            a = r["arms"].get(arm)
            if a is None:
                continue
            for h, ho, hoc, full in zip(
                a["n_heldout"], a["rmse_heldout"],
                a["rmse_heldout_centred"], a["rmse_full"],
            ):
                if ho is None or not np.isfinite(full):
                    continue
                pairs.append((int(h), float(ho), float(hoc), float(full)))
        if not pairs:
            continue
        arr = np.asarray(pairs, dtype=float)
        rows = []
        for lo, hi in ((2, 5), (6, 7), (8, 11), (12, 19), (20, 10_000)):
            sel = arr[(arr[:, 0] >= lo) & (arr[:, 0] <= hi)]
            if sel.shape[0] < 3:
                continue
            rows.append(
                {
                    "h_range": [lo, min(hi, int(np.max(sel[:, 0])))],
                    "n": int(sel.shape[0]),
                    "bias_train_offset": float(np.mean(sel[:, 1] - sel[:, 3])),
                    "sd_train_offset": float(np.std(sel[:, 1] - sel[:, 3], ddof=1)),
                    "bias_centred": float(np.mean(sel[:, 2] - sel[:, 3])),
                    "sd_centred": float(np.std(sel[:, 2] - sel[:, 3], ddof=1)),
                    "corr": float(np.corrcoef(sel[:, 1], sel[:, 3])[0, 1]),
                }
            )
        out["estimator"][mode] = rows
    return out


#: The configurations swept to choose the defaults.  Nothing here is tuned
#: to make a number look good: every one of them is reported, including the
#: ones that fire too early or not at all.
VARIANTS: Dict[str, Dict[str, Any]] = {
    "growing/h8/tol0.01/k5": dict(max_heldout=None, min_heldout=8, tol_kcal=0.01, window=5),
    "frozen12/h8/tol0.01/k5": dict(max_heldout=12, min_heldout=8, tol_kcal=0.01, window=5),
    "frozen20/h8/tol0.01/k5": dict(max_heldout=20, min_heldout=8, tol_kcal=0.01, window=5),
    "frozen20/h20/tol0.01/k5": dict(max_heldout=20, min_heldout=20, tol_kcal=0.01, window=5),
    "frozen20/h20/tol0.01/k8": dict(max_heldout=20, min_heldout=20, tol_kcal=0.01, window=8),
    "frozen20/h20/tol0.005/k8": dict(max_heldout=20, min_heldout=20, tol_kcal=0.005, window=8),
    "frozen30/h20/tol0.01/k8": dict(max_heldout=30, min_heldout=20, tol_kcal=0.01, window=8),
}

#: The second sweep: ``min_heldout == max_heldout``, so the criterion only
#: becomes eligible once the reserve is **complete and frozen** and every
#: comparison in the window is on identical points.  This is the shape the
#: first sweep pointed at, and it is what sets the shipped defaults.
VARIANTS_PAIRED: Dict[str, Dict[str, Any]] = {
    "paired20/k5": dict(max_heldout=20, min_heldout=20, tol_kcal=0.01, window=5),
    "paired20/k8": dict(max_heldout=20, min_heldout=20, tol_kcal=0.01, window=8),
    "paired20/k12": dict(max_heldout=20, min_heldout=20, tol_kcal=0.01, window=12),
    "paired30/k8": dict(max_heldout=30, min_heldout=30, tol_kcal=0.01, window=8),
    "paired30/k12": dict(max_heldout=30, min_heldout=30, tol_kcal=0.01, window=12),
    "paired40/k8": dict(max_heldout=40, min_heldout=40, tol_kcal=0.01, window=8),
}

#: d = 1 needs its own set: the butane grid is 36 nodes, so a 1/6 reserve is
#: 6 points and nothing above ``min_heldout = 5`` can ever become eligible.
#: These use ``fraction = 1/5`` (20%, the top of the brief's band) to fill a
#: small reserve faster, and are reported as the documented deviation they
#: are.
VARIANTS_D1: Dict[str, Dict[str, Any]] = {
    "paired4/k5 (1/5)": dict(
        fraction=0.2, max_heldout=4, min_heldout=4, tol_kcal=0.01, window=5
    ),
    "paired5/k5 (1/5)": dict(
        fraction=0.2, max_heldout=5, min_heldout=5, tol_kcal=0.01, window=5
    ),
    "paired6/k5 (1/5)": dict(
        fraction=0.2, max_heldout=6, min_heldout=6, tol_kcal=0.01, window=5
    ),
    "paired6/k3 (1/5)": dict(
        fraction=0.2, max_heldout=6, min_heldout=6, tol_kcal=0.01, window=3
    ),
    "shipped defaults": dict(),
}

VARIANT_SETS = {
    "first": VARIANTS,
    "paired": VARIANTS_PAIRED,
    "d1": VARIANTS_D1,
}


def variant_study(
    name: str,
    runs: int = 8,
    modes: Sequence[str] = ("nominal", "shared"),
    variants: Optional[Dict[str, Dict[str, Any]]] = None,
    base: Optional[HeldOutSettings] = None,
    **kw,
) -> Dict[str, Any]:
    """Sweep the rule's settings, so the defaults are picked by measurement.

    Reports every variant's firing rate, stop-N distribution and gap to the
    floor.  A variant that fires at its first eligible N in most runs is
    reported as such: that is censoring from below, not convergence.
    """
    variants = variants or VARIANTS
    base = base or HeldOutSettings()
    out: Dict[str, Any] = {"molecule": name, "runs": runs, "variants": {}}
    for label, over in variants.items():
        hs = replace(base, **over)
        res = study(
            name, runs=runs, modes=modes, heldout=hs, with_corr_arm=False, **kw
        )
        out["d"] = res["d"]
        out["floor_nominal"] = res["floor_nominal"]
        out["floor_shared"] = res["floor_shared"]
        out["variants"][label] = {
            "settings": res["heldout_settings"],
            "arms": {
                a: {
                    k: v for k, v in m.items() if k != "runs"
                }
                for a, m in res["arms"].items()
            },
        }
    return out


def variant_report(res: Dict[str, Any]) -> str:
    lines = [
        f"Held-out rule variants: {res['molecule']} (d={res['d']}), "
        f"{res['runs']} seeds; floors nominal {res['floor_nominal']:.4f} / "
        f"shared {res['floor_shared']:.4f}",
        "",
        "  variant                       mode      fired  stop N med [IQR]"
        "        gap to floor at stop        at 1st eligible",
    ]
    for label, v in res["variants"].items():
        for arm, m in sorted(v["arms"].items()):
            s, g = m["stop_n"], m["gap_at_stop"]
            mode = arm.split("/")[-1]
            if not m["n_fired"]:
                lines.append(
                    f"  {label:<29s} {mode:<9s} 0/{m['n_runs']}    "
                    "NEVER FIRES"
                )
                continue
            lines.append(
                f"  {label:<29s} {mode:<9s} {m['n_fired']}/{m['n_runs']}  "
                f"{s['median']:>6.0f} [{s['q1']:.0f}-{s['q3']:.0f}]"
                f"{'':6s}"
                f"{g['median']:+.4f} [{g['min']:+.4f},{g['max']:+.4f}]"
                f"      {m['n_stopped_at_first_eligible']}/{m['n_fired']}"
            )
    return "\n".join(lines)


def report(res: Dict[str, Any]) -> str:
    hs = res["heldout_settings"]
    lines = [
        f"Held-out stopping rule: {res['molecule']} (d={res['d']}), "
        f"{res['runs']} seeds, cv_tol={res['cv_tol']}, "
        f"first fit at N={res['n_min_fit']}, batch {res['batch']}, "
        f"cap N={res['n_max']} ({res['n_sampled']} drawn)",
        f"  reserve: {hs['fraction_realised'] * 100:.1f}% "
        f"({hs['assignment']}, period {hs['period']}, phase {hs['phase']}), "
        f"tol {hs['tol_kcal']}, window {hs['window']}, "
        f"min_heldout {hs['min_heldout']}, offset {hs['offset']}",
        f"  GAFF2 {res['gaff2']:.4f} | floor nominal {res['floor_nominal']:.4f}"
        f" | floor shared {res['floor_shared']:.4f}",
        "",
        "  arm                   fired   stop N (med [IQR] min-max)      "
        "stop N / param   gap to floor at stop (med [min,max])",
    ]
    for arm, m in sorted(res["arms"].items()):
        s, p, g = m["stop_n"], m["stop_n_per_param"], m["gap_at_stop"]

        def f(st, key, prec=0):
            v = st.get(key)
            return "  -  " if v is None else f"{v:.{prec}f}"

        lines.append(
            f"  {arm:<21s} {m['n_fired']}/{m['n_runs']}    "
            f"{f(s, 'median'):>5s} [{f(s, 'q1')}-{f(s, 'q3')}] "
            f"{f(s, 'min')}-{f(s, 'max')}".ljust(62)
            + f"{f(p, 'median', 2):>6s}          "
            + (
                "  -  "
                if g.get("median") is None
                else f"{g['median']:+.4f} [{g['min']:+.4f},{g['max']:+.4f}]"
            )
        )
    lines.append("")
    lines.append(
        "  points to REACH within "
        f"{res['within']} of the floor (not to certify it):"
    )
    for arm, m in sorted(res["arms"].items()):
        r = m["reach_n"]
        rp = m["reach_n_per_param"]
        if not r.get("n"):
            lines.append(f"    {arm:<21s} never within tolerance")
            continue
        lines.append(
            f"    {arm:<21s} median {r['median']:.0f} "
            f"[{r['q1']:.0f}-{r['q3']:.0f}], "
            f"{rp['median']:.2f} x the {m['n_free_params']} free parameters"
        )
    old = res["arms"].get("corr_change/nominal")
    if old is not None and old["n_fired"]:
        g, s = old["gap_at_stop"], old["shared_shadow_gap_at_stop"]
        lines.append("")
        lines.append(
            "  DESIGN 5.2 option (i): at the point the NOMINAL rule certifies "
            "convergence,"
        )
        lines.append(
            f"    the nominal fit sits {g['median']:+.4f} above the nominal "
            f"floor [{g['min']:+.4f},{g['max']:+.4f}]"
        )
        if s.get("n"):
            lines.append(
                f"    the shipped SHARED fit sits {s['median']:+.4f} above the "
                f"shared floor [{s['min']:+.4f},{s['max']:+.4f}]"
                f"  -- margin ratio {s['median'] / g['median']:.1f}x"
            )
        else:
            lines.append("    the shared shadow fit could not be scored")
    if res.get("estimator"):
        lines.append("")
        lines.append(
            "  is the reserve a fair sample?  held-out RMSE minus full-grid "
            "RMSE of the same fit:"
        )
        for mode, rows in res["estimator"].items():
            lines.append(f"    {mode}:")
            lines.append(
                "      h          n     bias(train off)   sd      "
                "bias(centred)    sd       corr"
            )
            for row in rows:
                lines.append(
                    f"      {row['h_range'][0]:>2d}-{row['h_range'][1]:<4d} "
                    f"{row['n']:>6d}   {row['bias_train_offset']:+.4f}  "
                    f"{row['sd_train_offset']:7.4f}   "
                    f"{row['bias_centred']:+.4f}  {row['sd_centred']:7.4f}   "
                    f"{row['corr']:+.3f}"
                )
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--cv-tol", type=float, default=0.01)
    ap.add_argument("--n-max", type=int, default=None)
    ap.add_argument("--n-min-fit", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--within", type=float, default=DEFAULT_WITHIN)
    # every held-out knob defaults to None and is then left at whatever
    # HeldOutSettings ships.  Hard-coding the shipped values here once let
    # the CLI silently diverge from them when the defaults moved, which is
    # the sort of thing that makes a recorded command not reproduce its own
    # number.
    ap.add_argument("--fraction", type=float, default=None)
    ap.add_argument("--assignment", default=None,
                    choices=("systematic", "hash"))
    ap.add_argument("--tol", type=float, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--min-heldout", type=int, default=None)
    ap.add_argument("--max-heldout", type=int, default=None)
    ap.add_argument("--no-max-heldout", action="store_true",
                    help="let the reserve grow forever (max_heldout=None)")
    ap.add_argument("--offset", default=None, choices=("train", "heldout"))
    ap.add_argument("--heldout-seed", type=int, default=None)
    ap.add_argument("--modes", default="nominal,shared")
    ap.add_argument("--no-corr-arm", action="store_true")
    ap.add_argument("--variants", action="store_true",
                    help="sweep the rule's settings instead of one config")
    ap.add_argument("--variant-set", default="first",
                    choices=sorted(VARIANT_SETS))
    ap.add_argument("--json", default=None)
    ap.add_argument("--keep-raw", action="store_true",
                    help="keep every per-refit series in the JSON (large)")
    args = ap.parse_args(argv)

    over = {
        k: v
        for k, v in (
            ("fraction", args.fraction),
            ("assignment", args.assignment),
            ("seed", args.heldout_seed),
            ("tol_kcal", args.tol),
            ("window", args.window),
            ("min_heldout", args.min_heldout),
            ("max_heldout", args.max_heldout),
            ("offset", args.offset),
        )
        if v is not None
    }
    if args.no_max_heldout:
        over["max_heldout"] = None
    hs = replace(HeldOutSettings(), **over)
    print(f"# held-out settings: {HeldOutSplit(hs).state()}")
    if args.variants:
        res = variant_study(
            args.molecule, runs=args.runs,
            modes=[m for m in args.modes.split(",") if m],
            variants=VARIANT_SETS[args.variant_set],
            base=hs, cv_tol=args.cv_tol, n_max=args.n_max,
            n_min_fit=args.n_min_fit, batch=args.batch, within=args.within,
            workers=args.workers,
        )
        print(variant_report(res))
        if args.json:
            with open(args.json, "w") as fh:
                json.dump(res, fh, indent=2, sort_keys=True)
            print(f"\nwrote {args.json}")
        return 0
    res = study(
        args.molecule, runs=args.runs,
        modes=[m for m in args.modes.split(",") if m],
        heldout=hs, cv_tol=args.cv_tol, n_max=args.n_max,
        n_min_fit=args.n_min_fit, batch=args.batch, within=args.within,
        workers=args.workers, with_corr_arm=not args.no_corr_arm,
    )
    print(report(res))
    if args.json:
        slim = dict(res)
        if not args.keep_raw:
            trimmed = []
            for r in slim["runs_raw"]:
                rr = {k: v for k, v in r.items() if k != "arms"}
                rr["arms"] = {
                    a: {
                        k: v for k, v in m.items()
                        if not isinstance(v, list)
                    }
                    for a, m in r["arms"].items()
                }
                trimmed.append(rr)
            slim["runs_raw"] = trimmed
        with open(args.json, "w") as fh:
            json.dump(slim, fh, indent=2, sort_keys=True)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
