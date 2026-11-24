#!/usr/bin/env python
"""
Turn a ``parametrizani2 fit`` run into a ground-truth grid (pre-audit item 7).

The chemistry is computed by the **shipped CLI**, exactly as a user would:

    python -m parametrizani2 fit --smiles "CC(=O)Nc1ccccc1" \\
        --dihedrals "0,1,3,4;1,3,4,5" --grid-step 30 --mode grid-random \\
        --seed 20261124 --n-starts 4 --max-points 200 --n-min 100000 \\
        --batch-size 8 --workers 4 --out work/item7/acetanilide

``--n-min`` above the point budget means no in-loop refit ever happens, so the
convergence rule cannot stop the loop early and ``grid-random`` -- which draws
without replacement -- exhausts the ``12^d`` grid.  **That is the only way to
get a full reference surface for a new molecule out of the shipped interface**:
``ground-truth --generate`` accepts only the three names hard-coded in
``benchmarks/ground_truth/generate.py:GRIDS``.

This script does the three things the shipped pipeline leaves undone, and
nothing else:

1. **The default-GAFF2 baseline.** ``driver.PointComputer`` computes ``E_MM``
   (torsions zeroed) and never the same minimization with GAFF2 intact, so the
   number "the fit has to beat" does not exist in a ``fit`` run.  It is
   recomputed here with the public API -- ``mm.RestrainedMinimizer(...,
   zero_driven=False)`` -- starting from the stored ``geom_mm`` rather than
   from the generator's output, because the generator's starting geometry is
   not stored by the driver.  Protocol difference from the shipped grids,
   where both minimizations start from the same geometry; recorded in the
   grid's metadata as ``mm.gaff2_started_from``.

2. **The schema translation.** The ``fit`` store and the ground-truth NPZ are
   different formats: the store's ``meta["atom_types"]`` is ``{quartet_key:
   types}`` while the grid's is a per-atom list, the store's instance list is
   the *whole* inventory, and the driver writes the reference instance angles
   under ``meta["ref_angles_instances"]`` while ``export_grid`` reads
   ``meta["ref_instance_angles"]``.  Nothing in either tree converts one to
   the other.

3. **The instance list.** The stored instance columns are reduced to the
   torsions whose GAFF energy ``E_MM`` actually removed -- every proper
   torsion on a driven central **type** bond, which is what ``mm.py``'s
   default ``zeroing="atom_types"`` flattens.  That makes the design matrix
   and the zeroing describe the same set of torsions, which is the reference
   configuration of pre-audit item 5, instead of the whole-inventory list the
   store carries (which would be the mirror image of the same
   misspecification: columns for torsions whose energy is still in ``E_MM``).

A type-level ``E_MM`` sidecar is written too, so that
``load_ground_truth(name, root=UNSEEN_DIR, zeroing="type")`` works and
``gtfit.consistent_full_grid_fit`` can be used unchanged.  **It is an identity
copy**: the shipped ``mm.py`` already zeroes at the atom-type level, so the
grid's own ``e_mm`` *is* the type-level surface.  The shipped grids need a real
sidecar only because ``benchmarks/ground_truth/generate.py`` zeroed by atom
index.

    python benchmarks/unseen/export_grid.py --molecule acetanilide \\
        --run work/item7/acetanilide --workers 4
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from benchmarks.ground_truth.generate import GridSpec, export_grid  # noqa: E402
from benchmarks.unseen.molecules import (  # noqa: E402
    MOLECULES,
    TEMPLATE_SEED,
    UNSEEN_DIR,
)
from benchmarks.validation.systems import ValidationSystem  # noqa: E402
from parametrizani2.store import PointStore  # noqa: E402

logger = logging.getLogger("export_grid")

#: the grids' own topologies go next to the shipped ones, because
#: ``loader.prmtop_path`` / ``loader.instance_lists`` resolve by *name* in a
#: fixed directory and take no ``root``
TOPOLOGY_DIR = os.path.join(REPO, "benchmarks", "ground_truth", "topology")


# ==========================================================================
# the system behind a fit run
# ==========================================================================


def unseen_system(name: str, run_dir: Optional[str] = None) -> ValidationSystem:
    """The :class:`ValidationSystem` of one item 7 molecule.

    Built from the ``prep/`` tree of its ``fit`` run -- the same antechamber
    mol2, parmchk2 frcmod and tleap prmtop the grid's energies were computed
    on.  ``benchmarks.validation.systems.get_system`` cannot be used: it keys
    off ``generate.GRIDS``, which holds the three development molecules only.
    """
    mol = MOLECULES[name]
    run_dir = run_dir or os.path.join(REPO, "work", "item7", name)
    prep = os.path.join(run_dir, "prep")
    mol2 = os.path.join(prep, "ligand.mol2")
    frcmod = os.path.join(prep, "ligand.frcmod")
    prmtop = os.path.join(prep, "amber", "SYS.prmtop")
    inpcrd = os.path.join(prep, "amber", "SYS.inpcrd")
    shipped = os.path.join(TOPOLOGY_DIR, f"{name}.prmtop")
    if not os.path.isfile(prmtop) and os.path.isfile(shipped):
        # a checkout without the (gitignored) run tree: use the shipped files
        prmtop = shipped
        mol2 = os.path.join(TOPOLOGY_DIR, f"{name}.mol2")
        frcmod = os.path.join(TOPOLOGY_DIR, f"{name}.frcmod")
        inpcrd = ""
    if not os.path.isfile(prmtop):
        raise FileNotFoundError(
            f"no prmtop for {name!r}: looked in {prep} and {TOPOLOGY_DIR}. "
            "Run the `fit` command in this module's docstring first."
        )
    from parametrizani2.mm import read_prmtop_atom_types

    atom_types = [str(t) for t in read_prmtop_atom_types(prmtop)]
    from parametrizani2.conformers import MoleculeContext

    ctx = MoleculeContext.from_smiles(
        mol.smiles, mol.dihedrals, mol.labels, random_seed=TEMPLATE_SEED
    )
    return ValidationSystem(
        name=name,
        smiles=mol.smiles,
        work_dir=prep,
        prmtop=prmtop,
        inpcrd=inpcrd,
        mol2=mol2,
        frcmod=frcmod,
        atom_types=atom_types,
        numbers=[int(z) for z in ctx.numbers],
        dihedrals=tuple(tuple(int(i) for i in q) for q in mol.dihedrals),
        labels=tuple(mol.labels),
        step_deg=float(mol.step_deg),
        info={"source": "benchmarks/unseen/export_grid.py:unseen_system"},
    )


def consistent_instances(sysinfo) -> List[Any]:
    """Every proper torsion whose GAFF energy ``E_MM`` removed, driven first."""
    from benchmarks.validation.gtfit import instances_on_zeroed_type_bonds

    class _GT:  # instances_on_zeroed_type_bonds only reads sysinfo
        pass

    return instances_on_zeroed_type_bonds(_GT(), sysinfo)


# ==========================================================================
# the default-GAFF2 baseline
# ==========================================================================


class _Gaff2Worker:
    """Picklable: one unzeroed minimizer per worker process."""

    def __init__(self, prmtop: str, dihedrals, instances, atom_types, force_constant,
                 tolerance) -> None:
        self.prmtop = prmtop
        self.dihedrals = dihedrals
        self.instances = instances
        self.atom_types = atom_types
        self.force_constant = float(force_constant)
        self.tolerance = float(tolerance)
        self._engine = None

    @property
    def engine(self):
        if self._engine is None:
            from parametrizani2.mm import MMSettings, RestrainedMinimizer

            self._engine = RestrainedMinimizer(
                self.prmtop,
                dihedrals=self.dihedrals,
                instances=self.instances,
                atom_types=self.atom_types,
                zero_driven=False,
                settings=MMSettings(
                    force_constant_kj=self.force_constant,
                    tolerance_kj_nm=self.tolerance,
                    check_structure=False,
                ),
            )
        return self._engine

    def __call__(self, task):
        idx, target, positions = task
        res = self.engine.run(np.asarray(target, float), np.asarray(positions, float))
        return (
            idx,
            float(res.e_mm),
            float(res.e_restraint),
            [float(a) for a in (res.angles or ())],
            float(res.max_err),
            bool(res.ok),
            str(res.reason),
        )


def gaff2_baseline(
    points: Sequence[Any], sysinfo, workers: int = 4
) -> Dict[int, Tuple[float, float, List[float], float, bool, str]]:
    """``E_GAFF2`` at every usable node: the same restrained minimization with
    the driven torsions **not** zeroed.

    Keyed by **position in ``points``**, so it must be given the same list the
    grid is exported from -- not the store, whose order is the draw order.
    """
    from concurrent.futures import ProcessPoolExecutor

    inst = [tuple(int(i) for i in ins.indices) for ins in consistent_instances(sysinfo)]
    worker = _Gaff2Worker(
        sysinfo.prmtop,
        tuple(sysinfo.dihedrals),
        tuple(inst),
        tuple(sysinfo.atom_types),
        1000.0,
        0.001,
    )
    tasks = [
        (i, p.target, np.asarray(p.geom_mm, dtype=float))
        for i, p in enumerate(points)
        if p.ok and p.geom_mm is not None
    ]
    out: Dict[int, Tuple] = {}
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            for row in pool.map(worker, tasks, chunksize=8):
                out[row[0]] = row[1:]
    else:
        for task in tasks:
            row = worker(task)
            out[row[0]] = row[1:]
    bad = [i for i, r in out.items() if not r[4]]
    logger.info(
        "GAFF2 baseline: %d nodes in %.1f s (%d failed)",
        len(out), time.time() - t0, len(bad),
    )
    return out


# ==========================================================================
# export
# ==========================================================================


class _StoreView:
    """What :func:`export_grid` reads from a store: points, meta, natoms."""

    def __init__(self, points, meta, natoms) -> None:
        self.points = list(points)
        self.meta = dict(meta)
        self.natoms = int(natoms)

    def update_meta(self, extra):  # export_grid does not call it, but be safe
        self.meta.update(extra)

    def close(self):
        pass


def _remap_instances(points, inventory_instances, wanted) -> None:
    """Re-key every point's ``angles_instances`` to ``wanted``'s positions.

    The driver keys the dict by position in the list the MM engine was built
    with, which is the whole ``TorsionInventory``.  The grid stores the
    consistent subset, so column ``j`` must become ``wanted[j]``.
    """
    pos = {tuple(int(i) for i in q): j for j, q in enumerate(inventory_instances)}
    picks = []
    for ins in wanted:
        q = tuple(int(i) for i in ins.indices)
        j = pos.get(q, pos.get(tuple(reversed(q))))
        if j is None:
            raise KeyError(f"instance {q} is not in the stored inventory list")
        picks.append(j)
    for p in points:
        if not p.angles_instances:
            continue
        old = dict(p.angles_instances)
        p.angles_instances = {
            new: float(old[src]) for new, src in enumerate(picks) if src in old
        }
        ref = (p.meta or {}).get("ref_angles_instances")
        if isinstance(ref, (list, tuple)) and len(ref) > max(picks):
            # export_grid reads this one under a different name
            p.meta["ref_instance_angles"] = [float(ref[src]) for src in picks]


def _sort_into_c_order(points, step_deg: float, d: int):
    """Row order = C order over the torus, as the shipped grids have it.

    A ``fit`` store is in **draw** order, because that is the order the active
    loop computed the points in.  Every consumer that reshapes a grid into a
    ``(n,)*d`` cube -- ``surface_checks.as_cube``, the slice plots, the mirror
    test -- indexes by node, so draw order is not *wrong*; but
    ``test_grid_is_a_complete_torus`` asserts C order for the shipped grids,
    and a grid that honours the same convention cannot surprise anyone later.
    """
    n = int(round(360.0 / float(step_deg)))

    def key(p):
        k = np.mod(
            np.rint((np.asarray(p.target, dtype=float) + 180.0) / step_deg
                    ).astype(int),
            n,
        )
        flat = 0
        for j in range(d):
            flat = flat * n + int(k[j])
        return flat

    return sorted(points, key=key)


def _patch_meta(path: str, updates: Dict[str, Any]) -> None:
    """Rewrite only ``meta_json`` inside an NPZ written by ``export_grid``."""
    with np.load(path, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta_json"].item()))
    meta.update(updates)
    arrays["meta_json"] = np.array(json.dumps(meta), dtype=object)
    np.savez_compressed(path, **arrays)


def export(
    name: str,
    run_dir: Optional[str] = None,
    out_dir: str = UNSEEN_DIR,
    workers: int = 4,
    ship_topology: bool = True,
) -> Dict[str, Any]:
    mol = MOLECULES[name]
    run_dir = run_dir or os.path.join(REPO, "work", "item7", name)
    sysinfo = unseen_system(name, run_dir)
    store = PointStore.open(os.path.join(run_dir, "store"))
    settings_path = os.path.join(run_dir, "settings.json")
    run_settings = {}
    if os.path.isfile(settings_path):
        with open(settings_path) as fh:
            run_settings = json.load(fh)

    inventory_instances = [
        tuple(int(i) for i in q) for q in store.meta.get("instances", [])
    ]
    wanted = consistent_instances(sysinfo)
    points = _sort_into_c_order(store.points, mol.step_deg, mol.d)
    _remap_instances(points, inventory_instances, wanted)

    base = gaff2_baseline(points, sysinfo, workers=workers)
    for i, p in enumerate(points):
        row = base.get(i)
        if row is None:
            continue
        e_gaff2, pen, angles, max_err, ok, reason = row
        p.meta["mm_e_gaff2"] = e_gaff2
        p.meta["mm_e_gaff2_restraint"] = pen
        p.meta["mm_angles_gaff2"] = angles
        p.meta["mm_angle_error_gaff2_deg"] = max_err
        if not ok:
            p.meta["mm_gaff2_failed"] = reason

    fit_settings = (run_settings.get("fit_settings") or {})
    sampling = (run_settings.get("sampling_settings") or {})
    meta = {
        "molecule": name,
        "smiles": mol.smiles,
        "d": mol.d,
        "grid_step_deg": mol.step_deg,
        "n_grid_points": mol.n_nodes,
        "dihedrals": [list(map(int, q)) for q in mol.dihedrals],
        "dihedral_labels": list(mol.labels),
        "quartet_keys": [s.quartet_key for s in sysinfo.specs],
        "atom_types": list(sysinfo.atom_types),
        "numbers": list(sysinfo.numbers),
        "natoms": len(sysinfo.atom_types),
        "instances": [list(map(int, ins.indices)) for ins in wanted],
        "instance_level": "atom_type_bond",
        "instance_level_note": (
            "every proper torsion on a driven central ATOM-TYPE bond -- the "
            "set mm.py's default zeroing=\"atom_types\" actually flattens, so "
            "the shared design matrix and E_MM describe the same torsions "
            "(the reference configuration of pre-audit item 5). The shipped "
            "grids store the smaller atom-INDEX set instead, because their "
            "generator zeroed by index."
        ),
        "built_by": "parametrizani2 fit (the shipped CLI) + "
                    "benchmarks/unseen/export_grid.py",
        "topology_shipped": f"benchmarks/ground_truth/topology/{name}.prmtop",
        "reference": {
            "backend": "torchani ANI-2x (CPU)",
            "engine": "parametrizani2.reference.ReferenceOptimizer via "
                      "reference.make_reference_engine",
            "constraint": "ase.constraints.FixInternals, all d dihedrals",
            "optimizer": "ase.optimize.BFGS (the shipped default; the project's "
                         "own grids used LBFGS, which the CLI cannot select)",
            "fmax_eV_per_A": 0.01,
            "max_steps": 500,
            "angle_tol_deg": 1.0,
            "dtype": "float64",
            "check_structure": True,
        },
        "mm": {
            "force_field": "gaff2 (antechamber AM1-BCC + parmchk2 + tleap)",
            "engine": "parametrizani2.mm.RestrainedMinimizer via mm.make_mm_engine",
            "nonbonded": "NoCutoff (gas phase)",
            "restraint": "CustomTorsionForce k*(1-cos(theta-theta0)), k=1000 kJ/mol",
            "restraint_energy": "removed from e_mm; kept as e_mm_restraint",
            "zeroed": "every torsion on a driven central ATOM-TYPE bond "
                      "(mm.py default, DESIGN 6.1)",
            "tolerance_kJ_per_mol_nm": 0.001,
            "accept_angle_tol_deg": 10.0,
            "gaff2_baseline": "same restrained minimization with GAFF2 torsions "
                              "intact (RestrainedMinimizer(zero_driven=False))",
            "gaff2_started_from": "geom_mm, the zeroed-surface restrained "
                                  "minimum at the same target. The shipped "
                                  "grids start both minimizations from the "
                                  "generator's geometry, which driver.py does "
                                  "not store.",
        },
        "geometry": {
            "strategy": "multi-start/rdkit-sequential",
            "n_starts": int(
                (run_settings.get("flags") or {}).get("n_starts")
                or 4
            ),
            "base_seed": 1000,
            "selection": "e_ref (lowest reference energy over the starts)",
            "nondriven_rotamers": [],
            "detail": "conformers.make_geometry_source -> make_generator: "
                      "n_starts RDKitSequentialGenerator members, each a fresh "
                      "ETKDGv3 embed with a preset of every non-driven "
                      "rotamer, SetDihedralDeg per driven dihedral, restrained "
                      "MMFF on all d torsions; the member with the lowest "
                      "constrained ANI-2x energy wins (DESIGN 4.1)",
        },
        "sampling": {
            "mode": sampling.get("mode"),
            "seed": sampling.get("seed"),
            "note": "grid-random draws without replacement, so a point budget "
                    "above 12^d and an n_min above it (no in-loop refit, hence "
                    "no early convergence stop) enumerates the full grid",
        },
        "fit_settings_of_the_run": fit_settings,
        "note": mol.note,
        "alias_report": (run_settings.get("alias_report") or {}),
    }
    view = _StoreView(points, meta, store.natoms or len(sysinfo.atom_types))
    spec = GridSpec(
        name=name,
        smiles=mol.smiles,
        dihedrals=tuple(tuple(int(i) for i in q) for q in mol.dihedrals),
        labels=tuple(mol.labels),
        step_deg=float(mol.step_deg),
        note=mol.note,
    )
    os.makedirs(out_dir, exist_ok=True)
    paths = export_grid(view, spec, out_dir)
    _patch_meta(
        paths["table"],
        {
            "instance_level": "atom_type_bond",
            "instance_level_note": meta["instance_level_note"],
            "instance_zeroing": "atom_types (what mm.py zeroed and what the "
                                "exported frcmod flattens)",
        },
    )

    # ---- the identity type-level sidecar -------------------------------
    with np.load(paths["table"], allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}
    side_meta = {
        "molecule": name,
        "identity_sidecar": True,
        "why": "the shipped parametrizani2.mm zeroes at the atom-TYPE level by "
               "default, so this grid's own e_mm already IS the type-level "
               "surface. The sidecar exists only so that "
               "load_ground_truth(name, zeroing='type') -- and therefore "
               "gtfit.consistent_full_grid_fit -- can be used unchanged.",
        "n_points": int(arrays["target"].shape[0]),
    }
    side = os.path.join(out_dir, f"{name}_emm_typelevel.npz")
    np.savez_compressed(
        side,
        e_mm=arrays["e_mm"],
        e_mm_restraint=arrays["e_mm_restraint"],
        angles_mm=arrays["angles_mm"],
        angles_instances_mm=arrays["angles_instances_mm"],
        instance_quartets=arrays["instance_quartets"],
        ok=arrays["ok"],
        reason=arrays["reason"],
        point_id=arrays["point_id"],
        target=arrays["target"],
        meta_json=np.array(json.dumps(side_meta), dtype=object),
    )

    # ---- ship the topology ---------------------------------------------
    shipped: Dict[str, str] = {}
    if ship_topology:
        os.makedirs(TOPOLOGY_DIR, exist_ok=True)
        for key, src in (
            ("prmtop", sysinfo.prmtop),
            ("mol2", sysinfo.mol2),
            ("frcmod", sysinfo.frcmod),
        ):
            dst = os.path.join(TOPOLOGY_DIR, f"{name}.{key}")
            if os.path.isfile(src) and os.path.abspath(src) != os.path.abspath(dst):
                shutil.copyfile(src, dst)
            shipped[key] = os.path.relpath(dst, REPO)
        shipped["instances"] = os.path.relpath(
            write_instance_lists(name, sysinfo), REPO
        )

    out = {
        "molecule": name,
        "run_dir": os.path.relpath(run_dir, REPO),
        "exported": {k: (os.path.relpath(v, REPO) if v else None)
                     for k, v in paths.items()},
        "sidecar": os.path.relpath(side, REPO),
        "topology": shipped,
        "n_points": int(arrays["target"].shape[0]),
        "n_ok": int(np.sum(np.asarray(arrays["ok"], bool))),
        "n_instances": int(len(wanted)),
        "n_inventory_instances": int(len(inventory_instances)),
        "sizes": {
            k: os.path.getsize(v) for k, v in
            {**paths, "sidecar": side}.items() if v and os.path.exists(v)
        },
    }
    store.close()
    return out


def write_instance_lists(name: str, sysinfo) -> str:
    """The ``<name>_instances.json`` sidecar ``loader.instance_lists`` reads."""
    from parametrizani2.topology import canonical_bond_key

    at = list(sysinfo.atom_types)
    driven_bonds = {
        canonical_bond_key(at[q[1]], at[q[2]]) for q in sysinfo.dihedrals
    }
    driven_idx_bonds = {
        tuple(sorted((int(q[1]), int(q[2])))) for q in sysinfo.dihedrals
    }
    all_proper = list(sysinfo.inventory.instances)
    index_level = [
        tuple(int(i) for i in ins.indices)
        for ins in all_proper
        if tuple(sorted((int(ins.indices[1]), int(ins.indices[2]))))
        in driven_idx_bonds
    ]
    type_level = [
        {
            "indices": [int(i) for i in ins.indices],
            "quartet_key": ins.quartet_key,
            "in_index_level": tuple(int(i) for i in ins.indices) in index_level,
        }
        for ins in all_proper
        if canonical_bond_key(at[int(ins.indices[1])], at[int(ins.indices[2])])
        in driven_bonds
    ]
    payload = {
        "molecule": name,
        "atom_types": at,
        "dihedrals": [list(map(int, q)) for q in sysinfo.dihedrals],
        "index_level": [list(q) for q in index_level],
        "n_index_level": len(index_level),
        "type_level": type_level,
        "n_type_level": len(type_level),
        "n_type_level_not_in_index_level": sum(
            1 for r in type_level if not r["in_index_level"]
        ),
        "n_all_proper_torsions": len(all_proper),
        "note": "unlike the shipped grids, this grid's stored instance columns "
                "are the TYPE-level list, because the shipped mm.py zeroes by "
                "type; index_level is reported for comparison only.",
    }
    path = os.path.join(TOPOLOGY_DIR, f"{name}_instances.json")
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--molecule", default="all", choices=sorted(MOLECULES) + ["all"])
    ap.add_argument("--run", default=None, help="the `fit` output directory")
    ap.add_argument("--out-dir", default=UNSEEN_DIR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--no-ship-topology", dest="ship", action="store_false",
                    default=True)
    ap.add_argument(
        "--json",
        default=os.path.join(REPO, "reports", "data", "unseen_grids.json"),
    )
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    names = sorted(MOLECULES) if args.molecule == "all" else [args.molecule]
    out: Dict[str, Any] = {}
    for name in names:
        out[name] = export(
            name, run_dir=args.run, out_dir=args.out_dir,
            workers=args.workers, ship_topology=args.ship,
        )
        print(json.dumps(out[name], indent=2))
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
        grids.update(out)
        with open(args.json, "w") as fh:
            json.dump(
                {"generated_by": "benchmarks/unseen/export_grid.py",
                 "grids": grids}, fh, indent=2, default=str,
            )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
