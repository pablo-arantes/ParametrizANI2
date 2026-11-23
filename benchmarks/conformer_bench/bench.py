"""End-to-end benchmark: generate -> constrained reference opt -> restrained MM.

Every strategy is scored on the *same* four things, and always after the full
pipeline, never on the generator alone:

1. final dihedral error ``|achieved - target|`` after the reference opt;
2. failure rate broken down by cause;
3. **energy hysteresis** - the same target reached from ``n_starts`` genuinely
   different starting structures must give the same energy; and
4. wall time per point.

Hysteresis is reported for ``E_ref``, for ``E_MM`` and for
``delta = E_ref - E_MM``, because ``delta`` is what the torsion series is
actually fitted to, and that is the number that gets corrupted.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from parametrizani2.types import periodic_distance, wrap_deg

from .geometry import compare_structures, fingerprint, potential_stereocenters
from .strategies import Anchor, GenResult, RdkitSequential, WarmStart
from .systems import SYSTEMS, BenchSystem, build_topology

__all__ = ["STRATEGIES", "make_targets", "build_anchors", "run_system", "summarize"]

# strategy name -> (kind, kwargs).  "start index" means something different per
# kind: a fresh embedding seed + rotamer for the RDKit strategies, and the rank
# of the warm-start predecessor for the warm strategies.
STRATEGIES: Dict[str, Dict[str, object]] = {
    "rdkit_seq":       dict(kind="rdkit", v1_position_constraints=False),
    "rdkit_seq_v1pos": dict(kind="rdkit", v1_position_constraints=True),
    "warm_mm":         dict(kind="warm", mode="mm"),
    "warm_rdkit":      dict(kind="warm", mode="rdkit"),
    "warm_ase_a4":     dict(kind="warm", mode="ase_a4"),
}


# --------------------------------------------------------------------------
# target points
# --------------------------------------------------------------------------


def make_targets(d: int, n: int, grid_step: float = 15.0, seed: int = 20261123,
                 min_sep: float = 20.0) -> List[Tuple[float, ...]]:
    """``n`` distinct nodes of the ``grid_step`` grid on T^d, mutually separated."""
    rng = np.random.default_rng(seed)
    nodes = np.arange(-180.0, 180.0, grid_step)
    out: List[Tuple[float, ...]] = []
    guard = 0
    while len(out) < n and guard < 100000:
        guard += 1
        p = tuple(float(x) for x in rng.choice(nodes, size=d))
        if all(periodic_distance(p, q) >= min_sep for q in out):
            out.append(p)
    return out


# --------------------------------------------------------------------------
# per-worker state
# --------------------------------------------------------------------------

_W: Dict[str, object] = {}


def _worker_init(payload: Dict[str, object]) -> None:
    import torch

    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    _W["payload"] = payload
    _W["cache"] = {}


def _ctx(system_name: str):
    cache = _W["cache"]
    if system_name in cache:
        return cache[system_name]
    payload = _W["payload"][system_name]
    from .mm import RestrainedMinimizer
    from .reference import ReferenceOptimizer

    sys_ = SYSTEMS[system_name]
    mol = sys_.mol(embed_seed=0xC0FFEE, mmff=True)
    fp = fingerprint(mol, mol.GetConformer().GetPositions())
    ctx = dict(
        system=sys_,
        mol=mol,
        fp=fp,
        stereo_atoms=potential_stereocenters(mol),
        numbers=[a.GetAtomicNum() for a in mol.GetAtoms()],
        ref=ReferenceOptimizer(sys_.dihedral_indices, fmax=payload["fmax"],
                               steps=payload["steps"], dtype=payload["dtype"],
                               n_threads=1),
        mm_zero=RestrainedMinimizer(payload["prmtop"], sys_.dihedral_indices,
                                    zero_driven=True),
        mm_full=RestrainedMinimizer(payload["prmtop"], sys_.dihedral_indices,
                                    zero_driven=False),
        anchors=[Anchor(tuple(a["angles"]), np.asarray(a["positions"], float),
                        float(a["e_ref"])) for a in payload["anchors"]],
        gens={},
    )
    cache[system_name] = ctx
    return ctx


def _generator(ctx, strategy: str, start: int):
    key = (strategy, start)
    if key in ctx["gens"]:
        return ctx["gens"][key]
    spec = STRATEGIES[strategy]
    sys_ = ctx["system"]
    if spec["kind"] == "rdkit":
        g = RdkitSequential(
            sys_, seed=1000 + 97 * start, rotamer=start,
            v1_position_constraints=bool(spec.get("v1_position_constraints", False)),
        )
        g.name = strategy
    else:
        g = WarmStart(sys_, ctx["mm_full"], mode=str(spec["mode"]), neighbour_rank=start)
    ctx["gens"][key] = g
    return g


# --------------------------------------------------------------------------
# one point
# --------------------------------------------------------------------------


def _run_point(task) -> Dict[str, object]:
    system_name, strategy, start, target_idx, target = task
    ctx = _ctx(system_name)
    gen = _generator(ctx, strategy, start)
    row: Dict[str, object] = dict(
        system=system_name, strategy=strategy, start=start,
        target_idx=target_idx, target=list(target),
    )
    t0 = time.time()
    g: GenResult = gen(target, ctx["anchors"])
    row.update(
        gen_ok=g.ok, gen_reason=g.reason, gen_max_err=g.max_err,
        gen_time=g.wall_time, start_distance=g.start_distance,
        n_twist_steps=g.n_twist_steps,
        gen_max_err_after_set=g.max_err_after_set,
    )
    if g.positions is None:
        row.update(ok=False, reason=g.reason or "gen_failed",
                   wall_time=time.time() - t0)
        return row

    # the generated geometry itself, against the *template*: bond lengths, ring
    # strain and clashes are label-independent, chirality is compared only at
    # genuine stereocentres (see geometry.potential_stereocenters).
    gdiff = compare_structures(ctx["mol"], g.positions, ctx["fp"],
                               parity_atoms=ctx["stereo_atoms"])
    row.update(gen_clash_ratio=gdiff.clash_ratio,
               gen_bond_strain=gdiff.max_bond_strain,
               gen_ring_strain=gdiff.max_ring_bond_strain,
               gen_stereo_changed=gdiff.stereo_changed,
               gen_stereocenter_flips=gdiff.n_parity_flips,
               gen_problems=gdiff.problems)
    if gdiff.problems:
        row.update(ok=False, reason="gen_" + gdiff.problems[0],
                   wall_time=time.time() - t0)
        return row

    # the reference optimization, against the geometry it started from: every
    # 4-coordinate atom is comparable here, so umbrella inversion is caught.
    fp_gen = fingerprint(ctx["mol"], g.positions)
    r = ctx["ref"].run(ctx["numbers"], g.positions, target,
                       mol=ctx["mol"], ref_fingerprint=fp_gen)
    row.update(ref_ok=r.ok, ref_reason=r.reason, e_ref=r.e_kcal,
               ref_max_err=r.max_err, ref_steps=r.n_steps, ref_time=r.wall_time,
               ref_converged=r.converged)
    if r.diff is not None:
        row.update(ref_clash_ratio=r.diff.clash_ratio,
                   ref_bond_strain=r.diff.max_bond_strain,
                   ref_ring_strain=r.diff.max_ring_bond_strain,
                   ref_parity_flips=r.diff.n_parity_flips,
                   ref_global_reflection=r.diff.global_reflection)
    if not r.ok:
        row.update(ok=False, reason=r.reason, wall_time=time.time() - t0)
        return row

    # stereochemistry of the final reference geometry vs. the input molecule
    sdiff = compare_structures(ctx["mol"], r.positions, ctx["fp"],
                               parity_atoms=ctx["stereo_atoms"])
    row.update(ref_stereo_changed=sdiff.stereo_changed,
               ref_stereocenter_flips=sdiff.n_parity_flips)
    if sdiff.stereo_changed or sdiff.n_parity_flips:
        row.update(ok=False, reason="ref_stereo_flip", wall_time=time.time() - t0)
        return row

    fp_ref = fingerprint(ctx["mol"], r.positions)
    # The restrained MM minimum sits a few degrees off target by construction:
    # at k = 1000 kJ/mol the restraint torque k*sin(dtheta) balances a GAFF
    # torque of ~20 kJ/mol/rad at dtheta ~ 1 deg, so a 1 deg tolerance would
    # reject physically correct points.  The achieved angle is recorded and is
    # what DESIGN 3.4's angle_source="mm" uses in the design matrix.
    m = ctx["mm_zero"].minimize(r.positions, target, mol=ctx["mol"],
                                ref_fingerprint=fp_ref,
                                tol_deg=float(_W["payload"][system_name]["mm_tol_deg"]))
    row.update(mm_ok=m.ok, mm_reason=m.reason, e_mm=m.e_kcal,
               e_mm_total=m.e_total_kcal, e_mm_restraint=m.e_restraint_kcal,
               mm_max_err=m.max_err, mm_time=m.wall_time)
    if not m.ok:
        row.update(ok=False, reason=m.reason, wall_time=time.time() - t0)
        return row

    row.update(ok=True, reason="", delta=r.e_kcal - m.e_kcal,
               wall_time=time.time() - t0)
    return row


# --------------------------------------------------------------------------
# anchors for the warm start
# --------------------------------------------------------------------------


def build_anchors(
    system: BenchSystem,
    prmtop: str,
    n_anchors: int = 40,
    grid_step: float = 15.0,
    seed: int = 7,
    fmax: float = 0.01,
    steps: int = 500,
    dtype: str = "float64",
    verbose: bool = True,
) -> List[Dict[str, object]]:
    """Build the pool of already-optimized points a warm start can depart from.

    Generated with strategy (a) at seed 0 and fully reference-optimized, i.e.
    exactly the points an active loop would already have in its table.
    """
    from .mm import RestrainedMinimizer
    from .reference import ReferenceOptimizer

    import torch

    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
    mol = system.mol(embed_seed=0xC0FFEE, mmff=True)
    fp = fingerprint(mol, mol.GetConformer().GetPositions())
    stereo = potential_stereocenters(mol)
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    ro = ReferenceOptimizer(system.dihedral_indices, fmax=fmax, steps=steps, dtype=dtype,
                            n_threads=max(1, (os.cpu_count() or 2) - 1))
    gen = RdkitSequential(system, seed=0, rotamer=0)
    targets = make_targets(system.d, n_anchors, grid_step=grid_step, seed=seed, min_sep=0.0)
    out: List[Dict[str, object]] = []
    for i, t in enumerate(targets):
        g = gen(t, None)
        if g.positions is None:
            continue
        if compare_structures(mol, g.positions, fp, parity_atoms=stereo).problems:
            continue
        r = ro.run(numbers, g.positions, t, mol=mol,
                   ref_fingerprint=fingerprint(mol, g.positions))
        if not r.ok:
            continue
        if compare_structures(mol, r.positions, fp, parity_atoms=stereo).problems:
            continue
        out.append(dict(angles=list(r.angles), positions=r.positions.tolist(),
                        e_ref=float(r.e_kcal)))
    if verbose:
        print(f"    anchors: {len(out)}/{len(targets)} usable")
    return out


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------


def run_system(
    system_name: str,
    out_dir: str,
    strategies: Sequence[str] = tuple(STRATEGIES),
    n_targets: int = 24,
    n_starts: int = 4,
    n_anchors: int = 40,
    grid_step: float = 15.0,
    fmax: float = 0.01,
    steps: int = 500,
    dtype: str = "float64",
    n_workers: Optional[int] = None,
    seed: int = 20261123,
    mm_tol_deg: float = 5.0,
) -> Dict[str, object]:
    import multiprocessing as mp

    system = SYSTEMS[system_name]
    os.makedirs(out_dir, exist_ok=True)
    top_dir = os.path.join(out_dir, "topology", system.smiles.replace("/", "_"))
    top = build_topology(system, top_dir)

    anchor_file = os.path.join(out_dir, f"anchors_{system_name}.json")
    if os.path.exists(anchor_file):
        anchors = json.load(open(anchor_file))
    else:
        print(f"  building anchors for {system_name} ...")
        anchors = build_anchors(system, top.prmtop, n_anchors=n_anchors,
                                grid_step=grid_step, fmax=fmax, steps=steps, dtype=dtype)
        json.dump(anchors, open(anchor_file, "w"))

    targets = make_targets(system.d, n_targets, grid_step=grid_step, seed=seed)
    payload = {system_name: dict(prmtop=top.prmtop, anchors=anchors,
                                 fmax=fmax, steps=steps, dtype=dtype,
                                 mm_tol_deg=mm_tol_deg)}
    tasks = [
        (system_name, s, k, i, t)
        for s in strategies
        for i, t in enumerate(targets)
        for k in range(n_starts)
    ]
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 2)
    t0 = time.time()
    ctxmp = mp.get_context("spawn")
    with ctxmp.Pool(n_workers, initializer=_worker_init, initargs=(payload,)) as pool:
        rows = pool.map(_run_point, tasks, chunksize=1)
    print(f"  {system_name}: {len(rows)} points in {time.time()-t0:.1f}s "
          f"on {n_workers} workers")
    res = dict(system=system_name, d=system.d, targets=[list(t) for t in targets],
               n_anchors=len(anchors), rows=rows, strategies=list(strategies),
               n_starts=n_starts, grid_step=grid_step, fmax=fmax, steps=steps,
               dtype=dtype, atom_types=list(top.atom_types),
               mm_tol_deg=mm_tol_deg)
    with open(os.path.join(out_dir, f"bench_{system_name}.json"), "w") as fh:
        json.dump(res, fh)
    return res


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------


def _q(a, p):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    return float(np.percentile(a, p)) if a.size else float("nan")


def summarize(res: Dict[str, object]) -> Dict[str, object]:
    """Per-strategy tables for the four measurements."""
    rows = res["rows"]
    n_starts = int(res["n_starts"])
    out: Dict[str, object] = dict(system=res["system"], d=res["d"], per_strategy={})

    # best reference energy found at each target by *any* strategy or start.
    # A strategy that is internally consistent (small hysteresis) can still be
    # consistently stuck on a higher branch of the hidden, non-driven degrees
    # of freedom; this is what measures that.
    best_at_target: Dict[int, float] = {}
    for r in rows:
        if not r.get("ok"):
            continue
        i = r["target_idx"]
        if i not in best_at_target or r["e_ref"] < best_at_target[i]:
            best_at_target[i] = r["e_ref"]

    for strat in res["strategies"]:
        sub = [r for r in rows if r["strategy"] == strat]
        ok = [r for r in sub if r.get("ok")]
        errs = [r["ref_max_err"] for r in ok if r.get("ref_max_err") is not None]
        times = [r["wall_time"] for r in sub]

        causes: Dict[str, int] = {}
        for r in sub:
            if r.get("ok"):
                continue
            causes[str(r.get("reason") or "unknown")] = causes.get(
                str(r.get("reason") or "unknown"), 0) + 1

        # hysteresis: group by target, need >= 2 successful starts
        hys_ref, hys_mm, hys_delta, hys_n, hys_dist = [], [], [], [], []
        for i in {r["target_idx"] for r in sub}:
            grp = [r for r in ok if r["target_idx"] == i]
            if len(grp) < 2:
                continue
            er = np.array([r["e_ref"] for r in grp], float)
            em = np.array([r["e_mm"] for r in grp], float)
            de = np.array([r["delta"] for r in grp], float)
            hys_ref.append(float(er.max() - er.min()))
            hys_mm.append(float(em.max() - em.min()))
            hys_delta.append(float(de.max() - de.min()))
            hys_n.append(len(grp))
            ds = [r.get("start_distance") for r in grp]
            ds = [x for x in ds if x is not None and np.isfinite(x)]
            hys_dist.append(float(np.mean(ds)) if ds else float("nan"))

        n_cov = len({r["target_idx"] for r in ok})
        above = [r["e_ref"] - best_at_target[r["target_idx"]] for r in ok]
        above_best_of_starts = []
        for i in {r["target_idx"] for r in sub}:
            grp = [r for r in ok if r["target_idx"] == i]
            if grp:
                above_best_of_starts.append(
                    min(r["e_ref"] for r in grp) - best_at_target[i])
        mm_errs = [r.get("mm_max_err") for r in ok]
        out["per_strategy"][strat] = dict(
            e_above_best_mean=float(np.mean(above)) if above else float("nan"),
            e_above_best_p95=_q(above, 95),
            e_above_best_max=float(np.max(above)) if above else float("nan"),
            ms_above_best_mean=float(np.mean(above_best_of_starts))
            if above_best_of_starts else float("nan"),
            ms_above_best_max=float(np.max(above_best_of_starts))
            if above_best_of_starts else float("nan"),
            mm_err_median=_q(mm_errs, 50), mm_err_p95=_q(mm_errs, 95),
            mm_err_max=float(np.nanmax([x for x in mm_errs if x is not None]))
            if any(x is not None for x in mm_errs) else float("nan"),
            n_points=len(sub), n_ok=len(ok),
            success_rate=len(ok) / max(1, len(sub)),
            targets_with_any_success=n_cov,
            targets_total=len({r["target_idx"] for r in sub}),
            targets_all_starts_ok=sum(
                1 for i in {r["target_idx"] for r in sub}
                if len([r for r in ok if r["target_idx"] == i]) == n_starts),
            err_mean=float(np.mean(errs)) if errs else float("nan"),
            err_median=_q(errs, 50), err_p95=_q(errs, 95),
            err_max=float(np.max(errs)) if errs else float("nan"),
            failure_causes=dict(sorted(causes.items(), key=lambda kv: -kv[1])),
            hyst_ref_mean=float(np.mean(hys_ref)) if hys_ref else float("nan"),
            hyst_ref_median=_q(hys_ref, 50), hyst_ref_p95=_q(hys_ref, 95),
            hyst_ref_max=float(np.max(hys_ref)) if hys_ref else float("nan"),
            hyst_mm_median=_q(hys_mm, 50), hyst_mm_p95=_q(hys_mm, 95),
            hyst_delta_mean=float(np.mean(hys_delta)) if hys_delta else float("nan"),
            hyst_delta_median=_q(hys_delta, 50), hyst_delta_p95=_q(hys_delta, 95),
            hyst_delta_max=float(np.max(hys_delta)) if hys_delta else float("nan"),
            n_hyst_groups=len(hys_ref),
            mean_start_distance=float(np.nanmean(hys_dist)) if hys_dist else float("nan"),
            time_mean=float(np.mean(times)) if times else float("nan"),
            time_median=_q(times, 50), time_p95=_q(times, 95),
            hyst_ref_list=hys_ref, hyst_delta_list=hys_delta,
            hyst_dist_list=hys_dist,
        )

    # multi-start (c): best-of-n_starts per target, per base strategy
    ms: Dict[str, object] = {}
    for strat in res["strategies"]:
        ok = [r for r in rows if r["strategy"] == strat and r.get("ok")]
        best, n_cov = [], 0
        for i in {r["target_idx"] for r in rows if r["strategy"] == strat}:
            grp = [r for r in ok if r["target_idx"] == i]
            if not grp:
                continue
            n_cov += 1
            b = min(grp, key=lambda r: r["e_ref"])
            best.append(b)
        gains = []
        for i in {r["target_idx"] for r in rows if r["strategy"] == strat}:
            grp = [r for r in ok if r["target_idx"] == i]
            if len(grp) < 2:
                continue
            er = np.array([r["e_ref"] for r in grp], float)
            gains.append(float(er.mean() - er.min()))
        ms[strat] = dict(
            coverage=n_cov,
            targets_total=len({r["target_idx"] for r in rows if r["strategy"] == strat}),
            mean_gain_vs_single=float(np.mean(gains)) if gains else float("nan"),
            max_gain_vs_single=float(np.max(gains)) if gains else float("nan"),
            cost_factor=float(res["n_starts"]),
        )
    out["multistart"] = ms
    out["policies"] = policy_table(res, best_at_target)
    return out


# the policies worth recommending, as sets of (strategy, start index).  Each is
# scored by replaying the runs that were already done, so the whole cost /
# accuracy curve costs nothing extra.
POLICIES: Dict[str, List[Tuple[str, int]]] = {
    "(a) x1": [("rdkit_seq", 0)],
    "(a) x2": [("rdkit_seq", 0), ("rdkit_seq", 1)],
    "(a) x4  = (c) multi-start": [("rdkit_seq", k) for k in range(4)],
    "(b) warm, nearest only": [("warm_mm", 0)],
    "(b) warm x4 nearest neighbours": [("warm_mm", k) for k in range(4)],
    "(b) warm + (a) x1": [("warm_mm", 0), ("rdkit_seq", 0)],
    "(b) warm + (a) x2": [("warm_mm", 0), ("rdkit_seq", 0), ("rdkit_seq", 1)],
    "(b) warm + (a) x4": [("warm_mm", 0)] + [("rdkit_seq", k) for k in range(4)],
}


def policy_table(res: Dict[str, object], best_at_target: Dict[int, float]
                 ) -> Dict[str, object]:
    """How close to the best branch does each generate-and-keep policy get, and
    at what cost in reference optimizations per surface point?"""
    rows = res["rows"]
    by_key = {(r["strategy"], r["start"], r["target_idx"]): r for r in rows}
    targets = sorted({r["target_idx"] for r in rows})
    out: Dict[str, object] = {}
    for label, members in POLICIES.items():
        if not all(any(r["strategy"] == s for r in rows) for s, _ in members):
            continue
        gaps, cov = [], 0
        for i in targets:
            cands = [by_key.get((s, k, i)) for s, k in members]
            cands = [c for c in cands if c is not None and c.get("ok")]
            if not cands:
                continue
            cov += 1
            gaps.append(min(c["e_ref"] for c in cands) - best_at_target[i])
        g = np.asarray(gaps, float)
        out[label] = dict(
            cost=len(members), coverage=cov, n_targets=len(targets),
            gap_mean=float(g.mean()) if g.size else float("nan"),
            gap_sd=float(g.std()) if g.size else float("nan"),
            gap_p95=_q(g, 95),
            gap_max=float(g.max()) if g.size else float("nan"),
            frac_on_best_branch=float((g < 0.01).mean()) if g.size else float("nan"),
        )
    return out
