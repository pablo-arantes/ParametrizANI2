"""Does a warm start inherit its anchors' mistakes?

The main benchmark shows the warm start has essentially zero hysteresis and yet
sits a *target-dependent* ~0.4 kcal/mol above the lowest branch found by
multi-start.  The obvious explanation is that it faithfully propagates whatever
branch of the non-driven degrees of freedom its anchor pool happened to be on.

This experiment tests that directly: build two anchor pools over the same anchor
points, one with a single RDKit start per point and one keeping the best of
``n_rotamers`` starts, then drive the *same* evaluation targets from each and
compare the gap to the best branch known from the main run.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import compare_structures, fingerprint, potential_stereocenters
from .systems import SYSTEMS, BenchSystem, build_topology

__all__ = ["build_pool", "compare_pools"]


def build_pool(
    system: BenchSystem,
    prmtop: str,
    n_anchors: int,
    n_rotamers: int,
    grid_step: float = 15.0,
    seed: int = 7,
    fmax: float = 0.01,
    steps: int = 500,
) -> List[Dict[str, object]]:
    """Anchor pool keeping the lowest ``E_ref`` over ``n_rotamers`` starts."""
    import torch

    from .bench import make_targets
    from .reference import ReferenceOptimizer
    from .strategies import RdkitSequential

    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    mol = system.mol(embed_seed=0xC0FFEE, mmff=True)
    fp = fingerprint(mol, mol.GetConformer().GetPositions())
    stereo = potential_stereocenters(mol)
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    ro = ReferenceOptimizer(system.dihedral_indices, fmax=fmax, steps=steps,
                            n_threads=max(1, (os.cpu_count() or 2) - 2))
    gens = [RdkitSequential(system, seed=1000 + 97 * k, rotamer=k)
            for k in range(n_rotamers)]
    targets = make_targets(system.d, n_anchors, grid_step=grid_step, seed=seed,
                           min_sep=0.0)
    pool = []
    for t in targets:
        cands = []
        for g in gens:
            r0 = g(t, None)
            if r0.positions is None:
                continue
            if compare_structures(mol, r0.positions, fp, parity_atoms=stereo).problems:
                continue
            r = ro.run(numbers, r0.positions, t, mol=mol,
                       ref_fingerprint=fingerprint(mol, r0.positions))
            if r.ok and not compare_structures(mol, r.positions, fp,
                                               parity_atoms=stereo).problems:
                cands.append(r)
        if not cands:
            continue
        b = min(cands, key=lambda r: r.e_kcal)
        pool.append(dict(angles=list(b.angles), positions=b.positions.tolist(),
                         e_ref=float(b.e_kcal)))
    return pool


def compare_pools(
    system_name: str = "butanol",
    work: str = "work/conformer_bench",
    n_anchors: int = 40,
    n_rotamers: int = 4,
    grid_step: float = 15.0,
) -> Dict[str, object]:
    import torch

    from .bench import make_targets
    from .mm import RestrainedMinimizer
    from .reference import ReferenceOptimizer
    from .strategies import Anchor, WarmStart

    system = SYSTEMS[system_name]
    top = build_topology(system, os.path.join(
        work, "main", "topology", system.smiles.replace("/", "_")))

    pools = {}
    single = os.path.join(work, "main", f"anchors_{system_name}.json")
    pools["single-start anchors"] = json.load(open(single))
    msf = os.path.join(work, f"anchors_ms_{system_name}.json")
    if os.path.exists(msf):
        pools[f"best-of-{n_rotamers} anchors"] = json.load(open(msf))
    else:
        print(f"  building best-of-{n_rotamers} anchor pool for {system_name} ...")
        p = build_pool(system, top.prmtop, n_anchors, n_rotamers, grid_step=grid_step)
        json.dump(p, open(msf, "w"))
        pools[f"best-of-{n_rotamers} anchors"] = p

    # best branch known from the main run, as the yardstick
    main = json.load(open(os.path.join(work, "main", f"bench_{system_name}.json")))
    best: Dict[int, float] = {}
    for r in main["rows"]:
        if r.get("ok"):
            i = r["target_idx"]
            best[i] = min(best.get(i, 1e18), r["e_ref"])
    targets = [tuple(t) for t in main["targets"]]

    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 2))
    mol = system.mol(embed_seed=0xC0FFEE, mmff=True)
    fp = fingerprint(mol, mol.GetConformer().GetPositions())
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    ro = ReferenceOptimizer(system.dihedral_indices,
                            n_threads=max(1, (os.cpu_count() or 2) - 2))
    mm_full = RestrainedMinimizer(top.prmtop, system.dihedral_indices,
                                  zero_driven=False)
    ws = WarmStart(system, mm_full, mode="mm", neighbour_rank=0)

    out: Dict[str, object] = dict(system=system_name, pools={})
    for label, pool in pools.items():
        ancs = [Anchor(tuple(a["angles"]), np.asarray(a["positions"], float),
                       float(a["e_ref"])) for a in pool]
        gaps, fails = [], 0
        t0 = time.time()
        for i, t in enumerate(targets):
            g = ws(t, ancs)
            if g.positions is None:
                fails += 1
                continue
            r = ro.run(numbers, g.positions, t, mol=mol,
                       ref_fingerprint=fingerprint(mol, g.positions))
            if not r.ok:
                fails += 1
                continue
            if i in best:
                gaps.append(r.e_kcal - best[i])
        a = np.asarray(gaps, float)
        out["pools"][label] = dict(
            n_anchors=len(pool), n_targets=len(targets), n_fail=fails,
            pool_e_mean=float(np.mean([p["e_ref"] for p in pool])),
            gap_mean=float(a.mean()) if a.size else float("nan"),
            gap_sd=float(a.std()) if a.size else float("nan"),
            gap_max=float(a.max()) if a.size else float("nan"),
            gap_min=float(a.min()) if a.size else float("nan"),
            frac_on_best_branch=float((a < 0.01).mean()) if a.size else float("nan"),
            wall_time=time.time() - t0,
        )
    with open(os.path.join(work, f"anchor_quality_{system_name}.json"), "w") as fh:
        json.dump(out, fh)
    return out
