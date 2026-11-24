#!/usr/bin/env python
"""Pre-audit item 9: run the replicas and store the raw torsion angles.

    # the two production runs (each writes one NPZ + one JSON)
    python benchmarks/md_populations/run.py --temperature 300 --workers 3
    python benchmarks/md_populations/run.py --temperature 500 --workers 3

Protocol, and why it is this protocol
-------------------------------------

**Replicas, not one long trajectory.**  1-butanol's two driven torsions make
a 3x3-well landscape, and at 300 K with gamma = 1 ps^-1 a *single* 100 ps
trajectory made **0** C-C-C-C well changes in a calibration run - it simply
stayed in the well it started in.  So the sample is 9 starting rotamers
(anti / gauche+ / gauche- for each driven torsion, with the non-driven
C-C-O-H rotamer cycled through its own three wells so each is seeded three
times) x 2 velocity seeds = **18 independent replicas**.  Every well is
therefore *seeded* by construction, identically for every potential, and the
replica spread is an honest error bar on everything averaged over them.

**Two temperatures, because 300 K is not ergodic in this budget.**  Measured
on the cheap GAFF2 leg over 9 x 30 ps: well changes per nanosecond are

    300 K, gamma =  1 ps^-1   37 (C-C-C-C)   70 (C-C-C-O)
    300 K, gamma =  5 ps^-1   30             52
    300 K, gamma = 20 ps^-1    4             33
    500 K, gamma =  1 ps^-1  226            330

so gamma = 1 ps^-1 is the best of the three at 300 K (Langevin friction does
not change the equilibrium distribution, only the kinetics, so choosing it
for crossing rate is legitimate), and **500 K is where the well populations
become measurable at all**.  300 K is the physically interesting temperature
and is reported as the primary result *with its under-sampling stated*; 500 K
is the ergodicity probe that puts error bars on the populations.

**ANI-2x is the budget.**  12.5 ms per force evaluation on 15 atoms on this
CPU, so 18 replicas x 55 ps x 1 fs is ~3.4 core-hours per temperature.  The
MM legs cost ~6 s per replica and are free by comparison.

Everything else (integrator, timestep, friction, seeds, starting geometries)
is identical across potentials and temperatures.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.md_populations import engine  # noqa: E402
from benchmarks.md_populations.forcefield import (  # noqa: E402
    LEG_DESCRIPTIONS,
    build_force_fields,
)

DATA_DIR = os.path.join(REPO, "reports", "data")

#: the full set of legs, in report order
POTENTIALS = ("ani2x", "gaff2", "fitted", "fitted_nominal")

#: one ETKDG seed per rotamer start, fixed so the starts are reproducible
START_SEED_BASE = 1700

__all__ = ["build_starts", "run_all", "main"]


# ==========================================================================
# starting structures (built once, shared by every potential)
# ==========================================================================


def build_starts(sysinfo) -> List[Dict[str, Any]]:
    """The 9 rotamer starts, each verified to sit at its requested angles."""
    out = []
    for k, (label, target, oh_preset) in enumerate(engine.ROTAMER_STARTS):
        pos, info = engine.rotamer_start(
            sysinfo, target, seed=START_SEED_BASE + k, rotamer_presets=(oh_preset,)
        )
        if info["max_angle_error_deg"] > 1e-3:
            raise RuntimeError(
                f"start {label} missed its target by "
                f"{info['max_angle_error_deg']:.3g} deg"
            )
        out.append({"label": label, "positions": pos, "info": info})
    return out


# ==========================================================================
# worker
# ==========================================================================

#: per-process calculator cache, so a worker pays the model-load cost once
_CALC_CACHE: Dict[str, Any] = {}


def _calculator(kind: str, prmtop: Optional[str], dtype: str):
    key = f"{kind}:{prmtop}:{dtype}"
    if key not in _CALC_CACHE:
        import torch

        torch.set_num_threads(1)
        _CALC_CACHE[key] = engine.make_potential(
            kind, prmtop=prmtop, dtype=dtype, n_threads=1
        )
    return _CALC_CACHE[key]


def _job(payload: Dict[str, Any]) -> Dict[str, Any]:
    """One replica, in a worker process.  Returns plain arrays and numbers."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    kind = payload["potential"]
    settings = engine.MDSettings(**payload["settings"])
    calc, desc = _calculator(kind, payload.get("prmtop"), settings.dtype)
    t0 = time.time()
    traj = engine.run_replica(
        calc,
        payload["numbers"],
        np.asarray(payload["positions"], dtype=float),
        payload["dihedrals"],
        settings,
        potential=kind,
        replica=payload["replica"],
        start_label=payload["start_label"],
        seed=payload["seed"],
    )
    return {
        "potential": kind,
        "replica": traj.replica,
        "start_label": traj.start_label,
        "seed": traj.seed,
        "ok": bool(traj.ok),
        "reason": traj.reason,
        "angles": traj.angles.astype(np.float32),
        "temperature": traj.temperature.astype(np.float32),
        "potential_energy": traj.potential_energy.astype(np.float64),
        "diagnostics": dict(traj.diagnostics),
        "wall_time": float(time.time() - t0),
        "backend": desc,
    }


# ==========================================================================
# driver
# ==========================================================================


def run_all(
    name: str = "butanol",
    *,
    settings: Optional[engine.MDSettings] = None,
    potentials: Sequence[str] = POTENTIALS,
    n_velocity_seeds: int = 2,
    workers: int = 3,
    drift_probe: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run every (potential, replica) job; return ``(metadata, arrays)``."""
    from benchmarks.validation.systems import cached_only

    settings = settings or engine.MDSettings()
    sysinfo = cached_only(name)
    if sysinfo is None:
        raise RuntimeError(f"no cached topology for {name!r}")
    ffs = build_force_fields(
        name, check_grid=True,
        legs=[p for p in potentials if p != "ani2x"] or None,
    )
    starts = build_starts(sysinfo)

    payloads: List[Dict[str, Any]] = []
    replica = 0
    replica_index: List[Dict[str, Any]] = []
    for v in range(int(n_velocity_seeds)):
        for s, start in enumerate(starts):
            replica_index.append(
                {
                    "replica": replica,
                    "start_label": start["label"],
                    "velocity_seed_index": v,
                    "seed": int(settings.seed + 1000 * replica),
                    "start_info": {
                        k: val for k, val in start["info"].items()
                        if k != "positions"
                    },
                }
            )
            for kind in potentials:
                payloads.append(
                    {
                        "potential": kind,
                        "prmtop": ffs[kind].prmtop if kind in ffs else None,
                        "numbers": [int(z) for z in sysinfo.numbers],
                        "dihedrals": [
                            [int(i) for i in q] for q in sysinfo.dihedrals
                        ],
                        "positions": start["positions"].tolist(),
                        "replica": replica,
                        "start_label": start["label"],
                        "seed": int(settings.seed + 1000 * replica),
                        "settings": settings.as_kwargs(),
                    }
                )
            replica += 1

    # the expensive jobs first, so the tail of the pool is cheap
    order = {"ani2x": 0, "fitted": 3, "gaff2": 2, "fitted_nominal": 1}
    payloads.sort(key=lambda p: order.get(p["potential"], 9))

    t0 = time.time()
    results: List[Dict[str, Any]] = []
    n_workers = max(1, int(workers))
    if n_workers == 1:
        for i, p in enumerate(payloads):
            results.append(_job(p))
            _progress(i + 1, len(payloads), t0)
    else:
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with ctx.Pool(n_workers) as pool:
            for i, res in enumerate(pool.imap_unordered(_job, payloads)):
                results.append(res)
                _progress(i + 1, len(payloads), t0)
    wall = time.time() - t0

    arrays: Dict[str, np.ndarray] = {}
    records: List[Dict[str, Any]] = []
    for res in results:
        tag = f"{res['potential']}_r{res['replica']:02d}"
        arrays[f"angles_{tag}"] = res["angles"]
        arrays[f"temperature_{tag}"] = res["temperature"]
        records.append(
            {k: v for k, v in res.items()
             if k not in ("angles", "temperature", "potential_energy")}
        )
        arrays[f"epot_{tag}"] = res["potential_energy"]
    records.sort(key=lambda r: (r["potential"], r["replica"]))

    meta: Dict[str, Any] = {
        "molecule": name,
        "potentials": list(potentials),
        "leg_descriptions": {
            k: LEG_DESCRIPTIONS.get(k, "ANI-2x reference") for k in potentials
        },
        "settings": settings.as_dict(),
        "n_replicas": replica,
        "n_velocity_seeds": int(n_velocity_seeds),
        "replicas": replica_index,
        "force_fields": {k: ff.as_dict() for k, ff in ffs.items()},
        "runs": records,
        "wall_time_s": float(wall),
        "cpu_seconds": float(sum(r["wall_time"] for r in records)),
        "workers": n_workers,
        "environment": _environment(),
        "dihedral_labels": [str(x) for x in sysinfo.labels],
        "dihedrals": [[int(i) for i in q] for q in sysinfo.dihedrals],
    }
    if drift_probe:
        meta["timestep_justification"] = _drift_probe(
            sysinfo, ffs, starts[0]["positions"], potentials, settings
        )
    return meta, arrays


def _progress(done: int, total: int, t0: float) -> None:
    elapsed = time.time() - t0
    rate = done / max(elapsed, 1e-9)
    eta = (total - done) / rate if rate > 0 else float("nan")
    print(
        f"  [{done:3d}/{total}] {elapsed / 60:6.1f} min elapsed, "
        f"ETA {eta / 60:6.1f} min",
        flush=True,
    )


def _drift_probe(sysinfo, ffs, positions, potentials, settings) -> Dict[str, Any]:
    """NVE total-energy drift at the chosen timestep and at half of it."""
    out: Dict[str, Any] = {
        "what": (
            "NVE Velocity-Verlet total-energy drift, the honest way to "
            "justify a timestep for a system with no constraints: a Langevin "
            "thermostat hides integration error by construction."
        )
    }
    for kind in potentials:
        calc, _ = engine.make_potential(
            kind, prmtop=ffs[kind].prmtop if kind in ffs else None,
            dtype=settings.dtype,
        )
        out[kind] = {
            f"{dt:g}fs": engine.energy_drift(
                calc, sysinfo.numbers, positions,
                timestep_fs=dt, n_steps=800, temperature_K=settings.temperature_K,
            )
            for dt in (settings.timestep_fs, settings.timestep_fs / 2.0)
        }
    return out


def _environment() -> Dict[str, Any]:
    import ase
    import openmm
    import torch
    import torchani

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "openmm": openmm.version.version,
        "ase": ase.__version__,
        "torch": torch.__version__,
        "torchani": torchani.__version__,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--temperature", type=float, default=300.0)
    ap.add_argument("--timestep-fs", type=float, default=1.0)
    ap.add_argument("--friction-per-ps", type=float, default=1.0)
    ap.add_argument("--production-ps", type=float, default=50.0)
    ap.add_argument("--equilibration-ps", type=float, default=5.0)
    ap.add_argument("--sample-interval-fs", type=float, default=20.0)
    ap.add_argument("--velocity-seeds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20251124)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument(
        "--potentials", nargs="+", default=list(POTENTIALS), choices=list(POTENTIALS)
    )
    ap.add_argument("--no-drift-probe", action="store_true")
    ap.add_argument("--tag", default=None, help="output tag; default T<temperature>")
    ap.add_argument("--out-dir", default=DATA_DIR)
    args = ap.parse_args(argv)

    settings = engine.MDSettings(
        temperature_K=args.temperature,
        timestep_fs=args.timestep_fs,
        friction_per_ps=args.friction_per_ps,
        production_ps=args.production_ps,
        equilibration_ps=args.equilibration_ps,
        sample_interval_fs=args.sample_interval_fs,
        seed=args.seed,
    )
    tag = args.tag or f"T{int(round(args.temperature))}"
    print(f"item 9: {args.molecule}, {tag}, {args.potentials}")
    print(f"  {settings.as_dict()}")
    meta, arrays = run_all(
        args.molecule,
        settings=settings,
        potentials=args.potentials,
        n_velocity_seeds=args.velocity_seeds,
        workers=args.workers,
        drift_probe=not args.no_drift_probe,
    )
    meta["tag"] = tag
    os.makedirs(args.out_dir, exist_ok=True)
    npz = os.path.join(args.out_dir, f"md_populations_{args.molecule}_{tag}.npz")
    js = os.path.join(args.out_dir, f"md_populations_{args.molecule}_{tag}_runs.json")
    np.savez_compressed(npz, **arrays)
    with open(js, "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"wrote {npz} ({os.path.getsize(npz) / 1e6:.2f} MB)")
    print(f"wrote {js}")
    failed = [r for r in meta["runs"] if not r["ok"]]
    print(
        f"{len(meta['runs']) - len(failed)} of {len(meta['runs'])} replicas "
        f"completed; {meta['wall_time_s'] / 60:.1f} min wall, "
        f"{meta['cpu_seconds'] / 3600:.2f} core-hours"
    )
    for r in failed[:6]:
        print(f"  FAILED {r['potential']} r{r['replica']}: {r['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
