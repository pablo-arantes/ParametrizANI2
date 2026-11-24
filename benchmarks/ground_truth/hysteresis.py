#!/usr/bin/env python
"""
Measure the single-start bias (energy hysteresis) of the ground-truth grids.

The three grids in this directory were generated **single-start**: one
geometry per node, one constrained ANI-2x optimization.  Every RMSE in
``reports/validation.md`` is measured against them, so if a single start
systematically lands above the lowest branch available at the same target,
every one of those RMSEs carries that bias as a noise floor.

``reports/conformer_benchmark.md`` measured exactly that effect on these same
molecules (0.280 kcal/mol on butanol ``d=2``, 0.160 on ccssco ``d=3``).  This
script measures it **on the committed grid nodes themselves**: for a seeded
random fraction of each grid it re-runs the constrained optimization from
``--n-starts`` genuinely different starting structures through the *shipped*
multi-start machinery (``parametrizani2.conformers.make_generator`` selecting
on lowest ``E_ref`` via ``parametrizani2.reference.ReferenceOptimizer.score``)
and records every candidate energy.

Four quantities per node:

``spread``
    ``max(E_ref) - min(E_ref)`` over the usable starts -- the hysteresis of
    the reference optimization at a fixed target.
``stored_bias``
    ``E_ref(stored in the grid) - min(E_ref over the starts)``: how far above
    the lowest branch the committed grid value sits.  This is the quantity
    that pollutes every reported RMSE.
``replica_bias``
    the same, but with the stored value recomputed here from the grid's own
    single-start geometry recipe (``generate.RDKitGeometrySource``), so that
    the protocol difference (float32/float64, this machine) is separated from
    the branch difference.
``branch_gap``
    second-best minus best, the benchmark's own diagnostic, free of charge.

Usage
-----
    python benchmarks/ground_truth/hysteresis.py --molecule all --workers 10
    python benchmarks/ground_truth/hysteresis.py --molecule butane --workers 4

Results go to ``reports/data/hysteresis_ground_truth.json`` (one entry per
sampled node plus the distributions).  Fixed seed, CPU, every worker
single-threaded.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.generate import (  # noqa: E402
    GRIDS,
    RDKitGeometrySource,
    torsion_instances,
)
from benchmarks.ground_truth.loader import load_ground_truth  # noqa: E402
from parametrizani2.conformers import (  # noqa: E402
    ConformerSettings,
    MoleculeContext,
    make_generator,
    nondriven_rotamer_torsions,
)
from parametrizani2.reference import ReferenceOptimizer, ReferenceSettings  # noqa: E402

logger = logging.getLogger("hysteresis")

#: the seed of the node sample.  Changing it changes which nodes are measured.
DEFAULT_SAMPLE_SEED = 20261124

#: ETKDG template seed of the grids (``generate.build_topology``), so the
#: :class:`MoleculeContext` template is the grids' template atom for atom.
TEMPLATE_SEED = 0xF00D


# ==========================================================================
# the per-worker state
# ==========================================================================


def build_context(name: str):
    """The grid's own molecule template and torsion-instance list."""
    spec = GRIDS[name]
    ctx = MoleculeContext.from_smiles(
        spec.smiles,
        [tuple(int(i) for i in q) for q in spec.dihedrals],
        list(spec.labels),
        random_seed=TEMPLATE_SEED,
    )
    inst = torsion_instances(ctx.molblock, spec.dihedrals)
    return ctx, inst


def reference_settings() -> ReferenceSettings:
    """The grids' reference protocol, stated explicitly.

    ``generate.AniReferenceEngine`` used ``ase.optimize.LBFGS``,
    ``fmax = 0.01`` eV/A, ``steps = 500``, ``angle_tol = 1`` deg.  Only the
    model precision differs (the grids used TorchANI's float32 default, the
    package default is float64, which DESIGN.md 6 measures at 3.5e-4
    kcal/mol); ``replica_bias`` shows what that is worth in practice.
    """
    return ReferenceSettings(
        backend="ani2x",
        optimizer="LBFGS",
        fmax=0.01,
        steps=500,
        dtype="float64",
        n_threads=1,
        angle_tol_deg=1.0,
        check_structure=True,
        cache_size=16,
    )


class _State:
    """Per-worker objects: built once, reused for every node."""

    def __init__(self, name: str, n_starts: int, base_seed: int) -> None:
        self.name = name
        self.spec = GRIDS[name]
        self.ctx, self.instances = build_context(name)
        self.refopt = ReferenceOptimizer(
            self.ctx, instances=self.instances, settings=reference_settings()
        )
        self.settings = ConformerSettings(
            n_starts=int(n_starts), base_seed=int(base_seed), selection="e_ref"
        )
        self.gen = make_generator(
            self.ctx, settings=self.settings, scorer=self.refopt.score
        )
        # deliberately the SUPERSEDED cached-template source: this is the
        # only place that wants the old grids' exact recipe, so that the
        # branch error can be separated from the numerical protocol.  Its
        # warning is silenced here and nowhere else.
        self.replica = RDKitGeometrySource(
            self.ctx.molblock,
            tuple(tuple(int(i) for i in q) for q in self.spec.dihedrals),
            warn=False,
        )
        self.n_rotamers = len(nondriven_rotamer_torsions(self.ctx))


_WORKER: Optional[_State] = None


def _init_worker(name: str, n_starts: int, base_seed: int) -> None:
    global _WORKER
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:  # pragma: no cover - torch optional
        pass
    logging.basicConfig(level=logging.ERROR)
    _WORKER = _State(name, n_starts, base_seed)


def _node(task: Tuple[int, Tuple[float, ...], float]) -> Dict[str, Any]:
    """One node: ``n_starts`` fresh optimizations plus the grid's own recipe."""
    assert _WORKER is not None
    idx, target, stored = task
    t0 = time.time()
    out: Dict[str, Any] = {
        "index": int(idx),
        "target": [float(x) for x in target],
        "stored_e_ref": (
            None if stored is None or not np.isfinite(stored) else float(stored)
        ),
    }

    res = _WORKER.gen.generate(list(target))
    scores = [
        None if (c.score is None or not np.isfinite(c.score)) else float(c.score)
        for c in res.candidates
    ]
    out["start_labels"] = [c.start_label for c in res.candidates]
    out["start_scores"] = scores
    out["start_reasons"] = [c.reason for c in res.candidates]
    out["ok"] = bool(res.ok)
    out["reason"] = res.reason
    out["selected"] = res.meta.get("selected")
    out["branch_gap"] = res.meta.get("branch_gap")
    out["branch_spread"] = res.meta.get("branch_spread")

    usable = [s for s in scores if s is not None]
    out["n_usable"] = len(usable)
    out["best"] = min(usable) if usable else None
    out["worst"] = max(usable) if usable else None
    out["spread"] = (max(usable) - min(usable)) if len(usable) > 1 else None

    # the grid's own single-start recipe, re-run here
    rep: Optional[float] = None
    rep_reason = ""
    try:
        pos = _WORKER.replica.geometry_at(list(target))
        rr = _WORKER.refopt.run(list(target), pos)
        if rr.ok and np.isfinite(rr.e_ref):
            rep = float(rr.e_ref)
        else:
            rep_reason = rr.reason or "replica_not_ok"
    except Exception as exc:  # noqa: BLE001 - recorded, never swallowed
        rep_reason = f"replica_exception:{type(exc).__name__}: {exc}"
    out["replica_e_ref"] = rep
    out["replica_reason"] = rep_reason
    out["replica_bias"] = (
        None if (rep is None or out["best"] is None) else float(rep - out["best"])
    )
    out["stored_bias"] = (
        None
        if (out["stored_e_ref"] is None or out["best"] is None)
        else float(out["stored_e_ref"] - out["best"])
    )
    out["stored_minus_replica"] = (
        None
        if (out["stored_e_ref"] is None or rep is None)
        else float(out["stored_e_ref"] - rep)
    )
    out["wall_time"] = time.time() - t0
    return out


# ==========================================================================
# distributions
# ==========================================================================


def distribution(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    """mean / median / p95 / max of a quantity, plus the tolerance fractions."""
    v = np.asarray([x for x in values if x is not None], dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "max": float(np.max(v)),
        "min": float(np.min(v)),
        "sd": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        # the fit tolerance DESIGN.md 5 sets for the whole loop
        "frac_above_0.05": float(np.mean(np.abs(v) > 0.05)),
        "frac_above_0.5": float(np.mean(np.abs(v) > 0.5)),
        # an additive constant is not physics (DESIGN.md 3.3): the part of a
        # bias that actually pollutes an RMSE is what survives mean-centring
        "centred_rms": float(np.sqrt(np.mean((v - np.mean(v)) ** 2))),
    }


def measure(
    name: str,
    fraction: float = 0.10,
    n_starts: int = 3,
    seed: int = DEFAULT_SAMPLE_SEED,
    workers: int = 8,
    limit: Optional[int] = None,
    base_seed: int = 1000,
    root: Optional[str] = None,
) -> Dict[str, Any]:
    """Sample ``fraction`` of grid ``name`` and measure the hysteresis.

    ``base_seed`` is the ETKDG seed of start 0 (``conformers.build_starts``).
    Pass a value **different from the one the grid was built with** to get
    starts that are statistically independent of the grid's own, which is what
    turns this from a self-consistency check into a measurement of the
    residual bias.  Pass the same value with a larger ``n_starts`` to measure
    what *more* starts would buy on top of the grid's own set.
    """
    gt = load_ground_truth(name, root=root)
    n = gt.n_points
    k = int(round(float(fraction) * n))
    k = max(1, min(n, k))
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(n, size=k, replace=False))
    if limit:
        idx = idx[: int(limit)]

    targets = np.asarray(gt.arrays["target"], dtype=float)
    stored = np.asarray(gt.arrays["e_ref"], dtype=float)
    ok = np.asarray(gt.arrays["ok"], dtype=bool)
    tasks = [(int(i), tuple(float(x) for x in targets[i]), float(stored[i])) for i in idx]

    logger.info(
        "%s: %d of %d nodes (%.1f%%), %d starts each (base_seed %d), "
        "sample seed %d, %d workers",
        name,
        len(tasks),
        n,
        100.0 * len(tasks) / n,
        n_starts,
        base_seed,
        seed,
        workers,
    )
    t0 = time.time()
    rows: List[Dict[str, Any]] = []
    if workers > 1:
        import multiprocessing as mp

        pctx = mp.get_context("spawn")
        with pctx.Pool(
            processes=int(workers),
            initializer=_init_worker,
            initargs=(name, n_starts, base_seed),
        ) as pool:
            for j, row in enumerate(pool.imap_unordered(_node, tasks, chunksize=1), 1):
                rows.append(row)
                if j % max(1, len(tasks) // 20) == 0:
                    logger.info("  %s: %d/%d nodes", name, j, len(tasks))
    else:
        _init_worker(name, n_starts, base_seed)
        for j, task in enumerate(tasks, 1):
            rows.append(_node(task))
            if j % 5 == 0:
                logger.info("  %s: %d/%d nodes", name, j, len(tasks))
    rows.sort(key=lambda r: r["index"])
    wall = time.time() - t0

    ctx, _instances = build_context(name)
    grid_ok = {int(r["index"]): bool(ok[int(r["index"])]) for r in rows}
    out = {
        "molecule": name,
        "d": gt.d,
        "step_deg": gt.step_deg,
        "n_grid_points": n,
        "n_sampled": len(rows),
        "fraction": len(rows) / float(n),
        "sample_seed": int(seed),
        "n_starts": int(n_starts),
        "base_seed": int(base_seed),
        "grid_root": root,
        "grid_strategy": gt.meta.get("geometry", {}).get("strategy"),
        "grid_n_starts": gt.meta.get("geometry", {}).get("n_starts"),
        "n_nondriven_rotamers": len(nondriven_rotamer_torsions(ctx)),
        "reference": {
            "backend": "ani2x",
            "optimizer": "LBFGS",
            "fmax": 0.01,
            "steps": 500,
            "dtype": "float64",
            "note": "the grids used TorchANI's float32 default; see replica_bias",
        },
        "wall_time": wall,
        "cpu_seconds": float(sum(r["wall_time"] for r in rows)),
        "n_all_starts_failed": int(sum(1 for r in rows if not r["ok"])),
        "n_replica_failed": int(sum(1 for r in rows if r["replica_e_ref"] is None)),
        "n_stored_failed_in_grid": int(sum(1 for v in grid_ok.values() if not v)),
        "distributions": {
            "spread": distribution([r["spread"] for r in rows]),
            "stored_bias": distribution([r["stored_bias"] for r in rows]),
            "replica_bias": distribution([r["replica_bias"] for r in rows]),
            "branch_gap": distribution([r["branch_gap"] for r in rows]),
            "stored_minus_replica": distribution(
                [r["stored_minus_replica"] for r in rows]
            ),
        },
        "frac_stored_on_best_branch": (
            float(
                np.mean(
                    [
                        1.0 if r["stored_bias"] <= 0.05 else 0.0
                        for r in rows
                        if r["stored_bias"] is not None
                    ]
                )
            )
            if any(r["stored_bias"] is not None for r in rows)
            else None
        ),
        "rows": rows,
    }
    return out


def make_figure(old_path: str, new_path: str, out_path: str) -> str:
    """Superseded vs rebuilt: the distribution of the per-node bias.

    One panel per grid, the empirical CDF of ``stored_bias`` on the superseded
    grid against the rebuilt one, with the loop's 0.05 kcal/mol tolerance
    marked.  A CDF rather than a histogram because the question is "what
    fraction of nodes is further than x above the lowest branch", which is read
    straight off it.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(old_path) as fh:
        old = json.load(fh)["grids"]
    with open(new_path) as fh:
        new = json.load(fh)["grids"]
    names = [n for n in ("butane", "butanol", "ccssco") if n in old]
    fig, axes = plt.subplots(1, len(names), figsize=(4.4 * len(names), 3.8),
                             squeeze=False)
    for col, name in enumerate(names):
        ax = axes[0][col]
        for label, src, colour in (
            ("single-start (superseded)", old, "#d65f5f"),
            ("multi-start (shipped)", new, "#4878d0"),
        ):
            grid = src.get(name)
            if grid is None:
                continue
            vals = np.asarray(
                [
                    r["stored_bias"]
                    for r in grid["rows"]
                    if r["stored_bias"] is not None
                ],
                dtype=float,
            )
            vals = np.sort(vals[np.isfinite(vals)])
            if vals.size == 0:
                continue
            y = np.arange(1, vals.size + 1) / vals.size
            ax.step(np.maximum(vals, 1e-9), y, where="post", label=label,
                    color=colour, lw=1.8)
        ax.axvline(0.05, color="k", ls=":", lw=1.0)
        ax.set_xscale("log")
        ax.set_xlabel("E_ref(grid) - lowest branch found (kcal/mol)")
        ax.set_ylabel("fraction of sampled nodes")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"{name} (d={old[name]['d']})", fontsize=10)
        if col == len(names) - 1:
            ax.legend(fontsize=7, loc="upper left")
        ax.annotate(
            "0.05 kcal/mol\nloop tolerance",
            xy=(0.05, 0.5),
            xytext=(4, 0),
            textcoords="offset points",
            fontsize=6,
            va="center",
            rotation=90,
        )
    fig.suptitle(
        "How far above the lowest reachable branch each grid node sits\n"
        "(seeded 10% sample, 3 independent starts per node)",
        fontsize=10,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=sorted(GRIDS) + ["all"])
    ap.add_argument("--fraction", type=float, default=0.10)
    ap.add_argument("--n-starts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=DEFAULT_SAMPLE_SEED)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--base-seed",
        type=int,
        default=1000,
        help="ETKDG seed of start 0 (conformers.DEFAULT_BASE_SEED is 1000). "
        "Use a different value from the grid's own to get independent starts.",
    )
    ap.add_argument(
        "--root",
        default=None,
        help="directory holding the NPZ grids (default: this directory)",
    )
    ap.add_argument(
        "--out",
        default=os.path.join(REPO, "reports", "data", "hysteresis_ground_truth.json"),
    )
    ap.add_argument(
        "--plot",
        nargs=2,
        metavar=("OLD_JSON", "NEW_JSON"),
        default=None,
        help="measure nothing; draw the superseded-vs-rebuilt bias CDF from "
        "two result files and exit",
    )
    args = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    if args.plot:
        path = make_figure(
            args.plot[0],
            args.plot[1],
            os.path.join(REPO, "reports", "figures", "ground_truth_hysteresis.png"),
        )
        logger.info("wrote %s", path)
        return 0

    names = sorted(GRIDS) if args.molecule == "all" else [args.molecule]
    results = {}
    for name in names:
        results[name] = measure(
            name,
            fraction=args.fraction,
            n_starts=args.n_starts,
            seed=args.seed,
            workers=args.workers,
            limit=args.limit,
            base_seed=args.base_seed,
            root=args.root,
        )
        d = results[name]["distributions"]
        logger.info(
            "%s: spread median %.4f p95 %.4f max %.4f | stored_bias median %.4f "
            "p95 %.4f max %.4f centred_rms %.4f",
            name,
            d["spread"].get("median", float("nan")),
            d["spread"].get("p95", float("nan")),
            d["spread"].get("max", float("nan")),
            d["stored_bias"].get("median", float("nan")),
            d["stored_bias"].get("p95", float("nan")),
            d["stored_bias"].get("max", float("nan")),
            d["stored_bias"].get("centred_rms", float("nan")),
        )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    payload = {
        "generated_by": "benchmarks/ground_truth/hysteresis.py",
        "sample_seed": int(args.seed),
        "fraction": float(args.fraction),
        "n_starts": int(args.n_starts),
        "base_seed": int(args.base_seed),
        "grid_root": args.root,
        "grids": results,
    }
    with open(args.out, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
