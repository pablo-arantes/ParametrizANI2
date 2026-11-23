"""Strategy (d): TorsionDrive wavefront propagation, benchmark only.

``torsiondrive`` and ``geometric`` install into the project env in under a
minute (``pip install geometric torsiondrive`` -> geometric 1.1.1,
torsiondrive 1.2.0), so this is measured rather than skipped.

We drive the ``td_api`` JSON state machine ourselves and plug in **our own**
engine - ASE ``FixInternals`` + ANI-2x - instead of geomeTRIC, so the
comparison against strategies (a)-(c) is apples-to-apples: same reference
potential, same constraint mechanism, only the *order in which points are
visited and which geometry each one starts from* differs.

What TorsionDrive adds over a naive scan is exactly the thing hysteresis
punishes: when a grid point finds a lower energy than before, every neighbour
is re-queued and re-optimized from that better geometry, so the surface is
pushed towards being single-valued.  The price is that it needs the **full
grid** and several passes over it - which is what ParametrizANI2 is trying to
avoid.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .geometry import dihedrals_deg
from .systems import SYSTEMS, BenchSystem

__all__ = ["available", "run_torsiondrive"]

# use geometric's own constant: torsiondrive keys its task cache on
# (coords*1000).astype(int), and a slightly different conversion factor would
# risk a cache miss that makes the scan loop forever on the same grid point.
from geometric.nifty import bohr2ang as BOHR  # Angstrom per bohr

# torsiondrive builds its grid axis at multiples of grid_spacing, but
# current_state_json_load re-derives a point's grid id as
# round(angle/spacing)*spacing.  The two agree only when 360/spacing is even,
# i.e. spacing in {15, 30, 45, 60, 90, 180}.  grid_spacing=120 makes the
# scanner file every result under an id its own grid does not contain, and the
# scan then re-issues the same job forever.  Guard against it.
_VALID_SPACING = (15, 20, 30, 36, 45, 60, 90, 180)


def available() -> bool:
    try:
        import geometric  # noqa: F401
        import torsiondrive  # noqa: F401

        return True
    except Exception:
        return False


def run_torsiondrive(
    system_name: str = "butanol",
    grid_spacing: int = 60,
    fmax: float = 0.01,
    steps: int = 500,
    max_passes: int = 40,
    out_dir: str = "work/td",
    verbose: bool = True,
) -> Dict[str, object]:
    from torsiondrive import td_api

    from .reference import ReferenceOptimizer

    if int(grid_spacing) not in _VALID_SPACING:
        raise ValueError(
            f"grid_spacing={grid_spacing} is not safe for torsiondrive; "
            f"use one of {_VALID_SPACING}")
    os.makedirs(out_dir, exist_ok=True)
    sys_ = SYSTEMS[system_name]
    mol = sys_.mol(embed_seed=0xC0FFEE, mmff=True)
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    quartets = [list(int(i) for i in q) for q in sys_.dihedral_indices]

    import torch
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms

    # one ANI evaluation on a 15-atom molecule is faster single-threaded than
    # multi-threaded (measured: 1.0 s vs 4.1 s per constrained optimization)
    torch.set_num_threads(2)
    ro = ReferenceOptimizer(sys_.dihedral_indices, fmax=fmax, steps=steps, n_threads=2)

    def _prerotate(P, target):
        """TorsionDrive hands us a neighbour's geometry and the new grid point.
        geomeTRIC would *drive* there; ASE FixInternals cannot (its SHAKE
        iteration fails beyond ~60-90 deg, see probes.measure_pull_range), so we
        rigidly rotate each branch to the target first - the same single step
        that strategy (b) 'rdkit' takes."""
        work = Chem.Mol(mol)
        conf = work.GetConformer()
        for i in range(work.GetNumAtoms()):
            conf.SetAtomPosition(i, [float(x) for x in P[i]])
        for q, t in zip(quartets, target):
            b = work.GetBondBetweenAtoms(int(q[1]), int(q[2]))
            if b is not None and b.IsInRing():
                continue
            rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in q], float(t))
        return conf.GetPositions()

    P0 = mol.GetConformer().GetPositions()
    state = td_api.create_initial_state(
        dihedrals=quartets,
        grid_spacing=[int(grid_spacing)] * sys_.d,
        elements=elements,
        init_coords=[(P0 / BOHR).ravel().tolist()],
    )

    n_opt = 0
    t0 = time.time()
    for p in range(max_passes):
        jobs = td_api.next_jobs_from_state(state, verbose=False)
        if not jobs:
            break
        results: Dict[str, List] = {}
        for grid_id_str, coord_list in jobs.items():
            gid = td_api.grid_id_from_string(grid_id_str)
            target = tuple(float(x) for x in gid)
            out = []
            for c in coord_list:
                start = np.asarray(c, float).reshape(-1, 3) * BOHR
                r = ro.run(numbers, _prerotate(start, target), target)
                n_opt += 1
                if not r.ok or r.positions is None:
                    continue
                out.append([
                    (start / BOHR).ravel().tolist(),
                    (r.positions / BOHR).ravel().tolist(),
                    float(r.e_kcal / 627.5094740631),   # torsiondrive wants hartree
                ])
            if out:
                results[grid_id_str] = out
        if not results:
            break
        td_api.update_state(state, results)
        if verbose:
            print(f"    td pass {p+1}: {sum(len(v) for v in jobs.values())} jobs, "
                  f"{n_opt} cumulative optimizations")
    wall = time.time() - t0

    lowest = td_api.collect_lowest_energies(state)
    final = {",".join(str(int(x)) for x in k): float(v) * 627.5094740631
             for k, v in lowest.items()}
    res = dict(system=system_name, grid_spacing=grid_spacing, d=sys_.d,
               n_optimizations=n_opt, n_grid_points=len(final),
               wall_time=wall, lowest_energies_kcal=final,
               passes=p + 1)
    with open(os.path.join(out_dir, f"td_{system_name}_{grid_spacing}.json"), "w") as fh:
        json.dump(res, fh)
    return res
