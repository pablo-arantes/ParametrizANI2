#!/usr/bin/env python
"""
Reproduce the grids' stored ``E_MM`` at the stored geometry, and quantify the
index-level vs type-level zeroing difference.

``reports/SUMMARY.md`` limitation 6 records two benchmark defects.  This
script settles both as measurements rather than conjectures.

**Defect A -- the grids did not ship their topology.**  ``E_MM`` is a GAFF2
energy on an AM1-BCC prmtop, and the prmtop was not committed, so nobody could
check it.  ``ship_topology.py`` now ships it; this script uses the shipped
prmtop to recompute a **single-point** GAFF2 energy at the stored ``geom_mm``
with the grid's own zeroing, and compares it with the stored ``E_MM``.  Since
``geom_mm`` is the converged restrained minimum, a single point there must
reproduce ``E_MM`` (restraint penalty removed) to the precision of the stored
float32 coordinates.  The residual is therefore a direct measure of whether
the shipped topology **is** the one the grid was computed with.

**Defect B -- the stored instance list is the atom-INDEX set while the force
field zeroes at the atom-TYPE level** (18 vs 27 torsions on butanol).  Here
both systems are built and both single-point energies are taken at every
stored geometry.  The question that matters is not the size of the difference
but its **shape**: a constant is absorbed by ``c0`` (DESIGN.md 3.3) and is
harmless, while target-dependent structure is not.  So the difference's mean
and its *mean-centred RMS* are both reported, and the centred RMS is the
verdict.

Usage
-----
    python benchmarks/ground_truth/emm_reproduction.py
    python benchmarks/ground_truth/emm_reproduction.py --molecule butanol --limit 100
    python benchmarks/ground_truth/emm_reproduction.py --root benchmarks/ground_truth/singlestart
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.generate import GRIDS  # noqa: E402
from benchmarks.ground_truth.loader import load_ground_truth, prmtop_path  # noqa: E402
from parametrizani2.topology import (  # noqa: E402
    build_torsion_inventory,
    read_mol2,
    resolve_dihedral_specs,
)
from parametrizani2.types import DihedralSpec  # noqa: E402

logger = logging.getLogger("emm_reproduction")

TOPOLOGY_DIR = os.path.join(HERE, "topology")


def _zero_sets(name: str) -> Dict[str, Any]:
    """The two zeroing sets as explicit torsion-index predicates."""
    spec = GRIDS[name]
    mol2 = os.path.join(TOPOLOGY_DIR, f"{name}.mol2")
    topo = read_mol2(mol2)
    specs = resolve_dihedral_specs(
        topo,
        [
            DihedralSpec(indices=tuple(int(i) for i in q), name=str(label))
            for q, label in zip(spec.dihedrals, spec.labels)
        ],
    )
    inv = build_torsion_inventory(topo, specs)
    zero_keys = set(inv.zero_targets(inv.driven_quartet_keys))
    # index level: the central bond by atom index, which is what
    # generate.OpenMMEngine used
    central = set()
    for quad in spec.dihedrals:
        central.add((int(quad[1]), int(quad[2])))
        central.add((int(quad[2]), int(quad[1])))
    return {
        "atom_types": list(topo.atom_types),
        "zero_keys": sorted(zero_keys),
        "central_index_bonds": sorted(central),
        "driven_quartet_keys": list(inv.driven_quartet_keys),
    }


def _build_systems(name: str):
    """``(prmtop, {mode: (context, system)})`` for the three zeroing modes."""
    import openmm as mm
    from openmm import unit
    from openmm.app import AmberPrmtopFile

    from parametrizani2.topology import canonical_quartet_key

    info = _zero_sets(name)
    atom_types = info["atom_types"]
    zero_keys = set(info["zero_keys"])
    central = set(info["central_index_bonds"])

    prmtop = AmberPrmtopFile(prmtop_path(name))
    out: Dict[str, Any] = {}
    counts: Dict[str, int] = {}
    for mode in ("default", "index", "type"):
        system = prmtop.createSystem(constraints=None, removeCMMotion=False)
        n = 0
        for force in system.getForces():
            if not isinstance(force, mm.PeriodicTorsionForce):
                continue
            for j in range(force.getNumTorsions()):
                p1, p2, p3, p4, per, phase, k = force.getTorsionParameters(j)
                hit = False
                if mode == "index":
                    hit = (p2, p3) in central
                elif mode == "type":
                    key = canonical_quartet_key(
                        [atom_types[p1], atom_types[p2], atom_types[p3], atom_types[p4]]
                    )
                    hit = key in zero_keys
                if hit:
                    force.setTorsionParameters(j, p1, p2, p3, p4, 1, 0.0, 0.0)
                    n += 1
        counts[mode] = n
        integrator = mm.VerletIntegrator(0.001 * unit.picoseconds)
        sim = mm.app.Simulation(prmtop.topology, system, integrator)
        out[mode] = sim
    return out, counts, info


def _single_points(name: str, geoms: np.ndarray, limit: Optional[int] = None):
    """Single-point GAFF2 energies (kcal/mol) at ``geoms`` under each mode."""
    from openmm import unit

    sims, counts, info = _build_systems(name)
    n = geoms.shape[0] if limit is None else min(int(limit), geoms.shape[0])
    vals = {mode: np.full(n, np.nan) for mode in sims}
    for i in range(n):
        pos = np.asarray(geoms[i], dtype=float)
        if not np.all(np.isfinite(pos)):
            continue
        for mode, sim in sims.items():
            sim.context.setPositions(pos * 0.1 * unit.nanometer)
            state = sim.context.getState(getEnergy=True)
            vals[mode][i] = state.getPotentialEnergy().value_in_unit(
                unit.kilocalorie_per_mole
            )
    return vals, counts, info, n


def _stats(v: np.ndarray) -> Dict[str, Any]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p95": float(np.percentile(np.abs(v), 95)),
        "max_abs": float(np.max(np.abs(v))),
        "centred_rms": float(np.sqrt(np.mean((v - np.mean(v)) ** 2))),
        "sd": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
    }


def check(name: str, root: Optional[str] = None, limit: Optional[int] = None):
    """Both defects, measured, for one grid."""
    gt = load_ground_truth(name, root=root, with_geometries=True)
    geoms = np.asarray(gt.geometries["geom_mm"], dtype=float)
    vals, counts, info, n = _single_points(name, geoms, limit=limit)
    mask = gt.mask()[:n]

    stored = np.asarray(gt.arrays["e_mm"], dtype=float)[:n]
    stored_pen = np.asarray(gt.arrays["e_mm_restraint"], dtype=float)[:n]
    stored_gaff = np.asarray(gt.arrays["e_gaff2"], dtype=float)[:n]

    # the grid stores e_mm with the restraint energy already subtracted, and
    # geom_mm is the converged minimum, so the single point at geom_mm with the
    # same zeroing must reproduce e_mm (the restraint force is not in these
    # systems at all, which is exactly the quantity e_mm claims to be)
    repro = vals["index"] - stored
    repro_type = vals["type"] - stored
    index_vs_type = vals["index"] - vals["type"]

    out = {
        "molecule": name,
        "root": root,
        "n_checked": int(n),
        "n_usable": int(np.sum(mask)),
        "prmtop": os.path.relpath(prmtop_path(name), REPO),
        "n_zeroed_terms": counts,
        "driven_quartet_keys": info["driven_quartet_keys"],
        "zero_target_quartet_keys": info["zero_keys"],
        "defect_A_emm_reproduction_index_zeroing": _stats(repro[mask]),
        "defect_A_emm_reproduction_type_zeroing": _stats(repro_type[mask]),
        "defect_B_index_minus_type_zeroing": _stats(index_vs_type[mask]),
        # NOT a reproduction test: e_gaff2 comes from its OWN restrained
        # minimization, which relaxes to its own geometry, and that geometry is
        # not shipped (only geom_ref and geom_mm are).  So a single point of
        # the default system at geom_mm is a different quantity and is expected
        # to differ; it is reported because it bounds how far the two minima
        # sit apart, and it is the one thing on this list that the shipped
        # files still cannot reproduce.
        "e_gaff2_single_point_at_geom_mm_minus_stored": _stats(
            (vals["default"] - stored_gaff)[mask]
        ),
        "stored_restraint_penalty": _stats(stored_pen[mask]),
    }
    logger.info(
        "%s: zeroed terms index=%d type=%d default=%d | E_MM reproduced to "
        "mean %+.4f / centred RMS %.2e / max |%.4f| (index zeroing); "
        "index-minus-type zeroing mean %+.4f, centred RMS %.2e, max |%.4f|",
        name,
        counts["index"],
        counts["type"],
        counts["default"],
        out["defect_A_emm_reproduction_index_zeroing"]["mean"],
        out["defect_A_emm_reproduction_index_zeroing"]["centred_rms"],
        out["defect_A_emm_reproduction_index_zeroing"]["max_abs"],
        out["defect_B_index_minus_type_zeroing"]["mean"],
        out["defect_B_index_minus_type_zeroing"]["centred_rms"],
        out["defect_B_index_minus_type_zeroing"]["max_abs"],
    )
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=sorted(GRIDS) + ["all"])
    ap.add_argument("--root", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--out",
        default=os.path.join(REPO, "reports", "data", "ground_truth_emm_check.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    names = sorted(GRIDS) if args.molecule == "all" else [args.molecule]
    results: Dict[str, Any] = {}
    for name in names:
        results[name] = check(name, root=args.root, limit=args.limit)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(
            {
                "generated_by": "benchmarks/ground_truth/emm_reproduction.py",
                "root": args.root,
                "grids": results,
            },
            fh,
            indent=2,
            default=str,
        )
    logger.info("wrote %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
