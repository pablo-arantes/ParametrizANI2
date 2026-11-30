#!/usr/bin/env python
"""Auditor C, task C1: hysteresis of the constrained ANI-2x optimization,
measured by me, from fresh independent starts, on a seeded random sample of
every committed grid.

Protocol (re-implemented; nothing from benchmarks/** or tests/** is imported):

* node sample: ``numpy.random.default_rng(20261130).choice(n, k, replace=False)``
  then sorted, with ``k = round(fraction * n)``.
* for each node, ``parametrizani2.conformers.make_generator`` with
  ``n_starts = 3`` and ``base_seed = 20261130`` -- a seed used by neither the
  grids (1000) nor the project's own hysteresis run (7000), so the starts are
  statistically independent of both.
* each start is scored by ``parametrizani2.reference.ReferenceOptimizer.score``
  configured with the protocol that grid's ``meta_json`` records (optimizer,
  fmax 0.01 eV/A, 500 steps, float64, angle_tol 1 deg, check_structure).
* reported per node:
    - ``spread``      = max - min over the usable fresh starts (what C1 asks
                        for: the hysteresis of one constrained optimization)
    - ``stored_bias`` = stored grid ``e_ref`` - min over the fresh starts
                        (the one-sided error that actually pollutes an RMSE:
                        positive means the committed node is above a branch
                        that 3 fresh starts found)
    - ``gap_2nd``     = second best - best over the fresh starts

Usage (from the repo root):
    python audit/C_c1_hysteresis.py --molecule butane --fraction 1.0 --workers 2
    python audit/C_c1_hysteresis.py --molecule ccssco --fraction 0.02 --workers 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

SAMPLE_SEED = 20261130
START_BASE_SEED = 20261130
TEMPLATE_SEED = 0xF00D

GRIDS = {
    "butane": "benchmarks/ground_truth/butane_grid.npz",
    "butanol": "benchmarks/ground_truth/butanol_grid.npz",
    "ccssco": "benchmarks/ground_truth/ccssco_grid.npz",
    "acetanilide": "benchmarks/ground_truth/unseen/acetanilide_grid.npz",
    "acetanilide24": "benchmarks/ground_truth/unseen/acetanilide24_grid.npz",
    "acetanilide24s8": "benchmarks/ground_truth/unseen/acetanilide24s8_grid.npz",
    "glycol": "benchmarks/ground_truth/unseen/glycol_grid.npz",
}
#: the floor each grid's reports claim for it, for the "fraction above" column
CLAIMED_FLOOR = {
    "butane": 1e-07, "butanol": 1e-07, "ccssco": 0.1248,
    "acetanilide": 0.4805, "acetanilide24": 1.0049,
    "acetanilide24s8": 0.4006, "glycol": 0.0001,
}


def grid_meta(name):
    z = np.load(os.path.join(REPO, GRIDS[name]), allow_pickle=True)
    return z, json.loads(str(z["meta_json"].item()))


_W = None


class _State:
    def __init__(self, name, n_starts, base_seed):
        from parametrizani2.conformers import (
            ConformerSettings, MoleculeContext, make_generator,
            nondriven_rotamer_torsions,
        )
        from parametrizani2.reference import ReferenceOptimizer, ReferenceSettings

        z, meta = grid_meta(name)
        self.meta = meta
        dih = [tuple(int(i) for i in q) for q in meta["dihedrals"]]
        ctx = MoleculeContext.from_smiles(
            meta["smiles"], dih, list(meta["dihedral_labels"]),
            random_seed=TEMPLATE_SEED,
        )
        self.numbers_match = bool(
            tuple(int(x) for x in ctx.numbers) == tuple(int(x) for x in meta["numbers"]))
        # meta records e.g. "ase.optimize.BFGS (the shipped default; the
        # project's own grids used LBFGS, which the CLI cannot select)", so the
        # optimizer is the token immediately after the first "ase.optimize.".
        raw = str(meta["reference"]["optimizer"])
        head = raw.split("ase.optimize.", 1)[1].split()[0].strip("(),.")
        opt = "LBFGS" if head.upper() == "LBFGS" else "BFGS"
        self.optimizer_raw = raw
        self.optimizer = opt
        self.refopt = ReferenceOptimizer(
            ctx,
            instances=[tuple(int(i) for i in q) for q in meta["instances"]],
            settings=ReferenceSettings(
                backend="ani2x", optimizer=opt, fmax=0.01, steps=500,
                dtype="float64", n_threads=1, angle_tol_deg=1.0,
                check_structure=True, cache_size=8,
            ),
        )
        self.gen = make_generator(
            ctx,
            settings=ConformerSettings(
                n_starts=int(n_starts), base_seed=int(base_seed), selection="e_ref"),
            scorer=self.refopt.score,
        )
        self.n_rotamers = len(nondriven_rotamer_torsions(ctx))
        self.has_ring_torsion = bool(ctx.has_ring_torsion)


def _init(name, n_starts, base_seed):
    global _W
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    import logging
    logging.basicConfig(level=logging.ERROR)
    _W = _State(name, n_starts, base_seed)


def _node(task):
    idx, target, stored = task
    t0 = time.time()
    res = _W.gen.generate(list(target))
    scores = [
        None if (c.score is None or not np.isfinite(c.score)) else float(c.score)
        for c in res.candidates
    ]
    usable = [s for s in scores if s is not None]
    best = min(usable) if usable else None
    srt = sorted(usable)
    out = {
        "index": int(idx),
        "target": [float(x) for x in target],
        "stored_e_ref": float(stored),
        "start_labels": [c.start_label for c in res.candidates],
        "start_scores": scores,
        "start_reasons": [c.reason for c in res.candidates],
        "n_usable": len(usable),
        "ok": bool(res.ok),
        "reason": res.reason,
        "best": best,
        "worst": max(usable) if usable else None,
        "spread": (max(usable) - min(usable)) if len(usable) > 1 else None,
        "gap_2nd": (srt[1] - srt[0]) if len(srt) > 1 else None,
        "stored_bias": (None if best is None else float(stored - best)),
        "wall_time": time.time() - t0,
    }
    return out


def dist(values, floor=None):
    v = np.asarray([x for x in values if x is not None], float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    out = {
        "n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)), "max": float(v.max()),
        "min": float(v.min()),
        "sd": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "rms": float(np.sqrt(np.mean(v ** 2))),
        "centred_rms": float(np.sqrt(np.mean((v - v.mean()) ** 2))),
        "frac_above_0.05": float(np.mean(np.abs(v) > 0.05)),
        "frac_above_0.5": float(np.mean(np.abs(v) > 0.5)),
    }
    if floor is not None:
        out["claimed_floor"] = float(floor)
        out["frac_above_claimed_floor"] = float(np.mean(np.abs(v) > floor))
        out["n_above_claimed_floor"] = int(np.sum(np.abs(v) > floor))
    return out


def run(name, fraction, workers, n_starts=3, limit=None):
    z, meta = grid_meta(name)
    target = np.asarray(z["target"], float)
    stored = np.asarray(z["e_ref"], float)
    n = target.shape[0]
    k = max(1, min(n, int(round(float(fraction) * n))))
    rng = np.random.default_rng(SAMPLE_SEED)
    idx = np.sort(rng.choice(n, size=k, replace=False))
    if limit:
        idx = idx[: int(limit)]
    tasks = [(int(i), tuple(float(x) for x in target[i]), float(stored[i])) for i in idx]
    t0 = time.time()
    rows = []
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(
            processes=int(workers), initializer=_init,
            initargs=(name, n_starts, START_BASE_SEED),
        ) as pool:
            for j, r in enumerate(pool.imap_unordered(_node, tasks, chunksize=1), 1):
                rows.append(r)
                if j % max(1, len(tasks) // 10) == 0:
                    el = time.time() - t0
                    print(f"  {name}: {j}/{len(tasks)}  {el:.0f}s "
                          f"(eta {el / j * (len(tasks) - j):.0f}s)", flush=True)
    else:
        _init(name, n_starts, START_BASE_SEED)
        for j, t in enumerate(tasks, 1):
            rows.append(_node(t))
            print(f"  {name}: {j}/{len(tasks)} {time.time() - t0:.0f}s", flush=True)
    rows.sort(key=lambda r: r["index"])
    floor = CLAIMED_FLOOR.get(name)
    worst = sorted(
        [r for r in rows if r["spread"] is not None],
        key=lambda r: -r["spread"])[:10]
    worst_bias = sorted(
        [r for r in rows if r["stored_bias"] is not None],
        key=lambda r: -r["stored_bias"])[:10]
    out = {
        "molecule": name,
        "d": int(meta["d"]),
        "step_deg": float(meta["grid_step_deg"]),
        "n_grid_points": int(n),
        "n_sampled": len(rows),
        "fraction_actual": len(rows) / n,
        "sample_seed": SAMPLE_SEED,
        "start_base_seed": START_BASE_SEED,
        "n_starts": int(n_starts),
        "grid_base_seed": meta.get("geometry", {}).get("base_seed"),
        "grid_n_starts": meta.get("geometry", {}).get("n_starts"),
        "grid_optimizer": meta.get("reference", {}).get("optimizer"),
        "wall_time": time.time() - t0,
        "cpu_seconds": float(sum(r["wall_time"] for r in rows)),
        "n_all_starts_failed": int(sum(1 for r in rows if r["n_usable"] == 0)),
        "distributions": {
            "spread": dist([r["spread"] for r in rows], floor),
            "stored_bias": dist([r["stored_bias"] for r in rows], floor),
            "gap_2nd": dist([r["gap_2nd"] for r in rows], floor),
        },
        "frac_stored_on_best_branch": float(np.mean([
            (r["stored_bias"] is not None and r["stored_bias"] <= 1e-6) for r in rows])),
        "worst_by_spread": worst,
        "worst_by_stored_bias": worst_bias,
        "rows": rows,
    }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecule", required=True)
    ap.add_argument("--fraction", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n-starts", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)
    res = run(a.molecule, a.fraction, a.workers, a.n_starts, a.limit)
    res["interpreter"] = sys.executable
    tag = a.tag or a.molecule
    outp = os.path.join(REPO, "audit", "data", f"C_c1_{tag}.json")
    with open(outp, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    d = res["distributions"]
    print(f"{a.molecule}: {res['n_sampled']} nodes "
          f"({100 * res['fraction_actual']:.1f}%), {res['wall_time']:.0f}s")
    print("  spread      ", json.dumps({k: round(v, 8) if isinstance(v, float) else v
                                        for k, v in d["spread"].items()}))
    print("  stored_bias ", json.dumps({k: round(v, 8) if isinstance(v, float) else v
                                        for k, v in d["stored_bias"].items()}))
    print("wrote", outp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
