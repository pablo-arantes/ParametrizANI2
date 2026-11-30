"""E: v1-style RELAXED 1-D torsion scans, generated independently.

Written from scratch against the documented ``parametrizani2`` API
(:class:`parametrizani2.reference.ReferenceOptimizer`,
:class:`parametrizani2.mm.RestrainedMinimizer`,
:class:`parametrizani2.conformers.MoleculeContext`) plus RDKit.  Nothing from
``benchmarks/**`` is imported.  The grid NPZ, the shipped prmtop and the
molecule's SMILES are read as data.

Two protocols, both with ONLY the scanned torsion restrained and every other
degree of freedom free -- which is what v1 does
(``parametrizani/reference_energy.py::_apply_dihedral_constraint``):

``multistart``
    ``n_starts`` independent starts per scan point, each a fresh ETKDGv3
    embed with seed ``base_seed + 97*k`` and the non-driven rotamers preset
    from ``conformers.ROTAMER_PRESETS`` in odometer order -- i.e. exactly the
    start set the REBUILT grids' own generator uses, so the separate side's
    points are of the same quality as the grid nodes it is scored against.
``v1chain``
    v1's sequential warm-start chain: one conformer mutated in place, MMFF
    with ``MMFFAddTorsionConstraint`` on the scanned torsion and
    ``MMFFAddPositionConstraint(i, 0.05, 200)`` on every atom
    (``conformers.V1_POSITION_CONSTRAINT``), then the same ANI/MM stages.

    python audit/E_scans.py --molecule butanol --variant default \
        --mode multistart --n-starts 4 --workers 2
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

GT = os.path.join(REPO, "benchmarks", "ground_truth")
TOPO = os.path.join(GT, "topology")

#: the grids' own reference-side settings (grid meta["reference"]), with
#: check_structure off because no MoleculeContext is shipped to the worker
REFERENCE_KW: Dict[str, Any] = {
    "backend": "ani2x", "optimizer": "LBFGS", "fmax": 0.01, "steps": 500,
    "angle_tol_deg": 1.0, "check_structure": False, "n_threads": 1,
    "dtype": "float64",
}
#: the grids' own MM settings (grid meta["mm"]); index-level zeroing is what
#: the stored ``e_mm`` was computed with
MM_KW: Dict[str, Any] = {
    "zeroing": "atom_indices", "on_zeroing_mismatch": "warn",
    "check_structure": False, "angle_tol_deg": 10.0,
    "force_constant_kj": 1000.0, "tolerance_kj_nm": 0.001,
    "platform": "CPU", "cpu_threads": 1,
}
MMFF_FORCE = 1.0e4
MMFF_ITERS = 1000
MMFF_TOL_DEG = 1.0


def grid_meta(name: str, variant: str):
    root = GT if variant in ("default", "multistart") else os.path.join(GT, "singlestart")
    with np.load(os.path.join(root, f"{name}_grid.npz"), allow_pickle=True) as z:
        meta = json.loads(str(z["meta_json"].item()))
        target = np.asarray(z["target"], dtype=float)
        e_ref = np.asarray(z["e_ref"], dtype=float)
        e_mm = np.asarray(z["e_mm"], dtype=float)
        ok = np.asarray(z["ok"], dtype=bool)
    return meta, target, e_ref, e_mm, ok


def context_molblock(meta) -> str:
    from parametrizani2.conformers import MoleculeContext

    ctx = MoleculeContext.from_smiles(
        str(meta["smiles"]),
        [tuple(int(i) for i in q) for q in meta["dihedrals"]],
        [str(s) for s in meta.get("dihedral_labels", [])],
        random_seed=0xF00D,
    )
    got = [int(z) for z in ctx.numbers]
    want = [int(z) for z in meta["numbers"]]
    if got != want:
        raise RuntimeError(f"atom order mismatch: {got} vs {want}")
    return ctx.molblock, ctx


def start_templates(molblock, dihedrals, rotamers, slice_at, n_starts, base_seed=1000):
    """One template conformer per start, at the slice origin."""
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolTransforms
    from parametrizani2.conformers import ROTAMER_PRESETS

    base = len(ROTAMER_PRESETS)
    out = []
    for k in range(int(n_starts)):
        seed = int(base_seed) + 97 * k
        presets = [ROTAMER_PRESETS[(k // (base ** r)) % base]
                   for r in range(len(rotamers))]
        mol = Chem.MolFromMolBlock(molblock, removeHs=False)
        p = AllChem.ETKDGv3()
        p.randomSeed = seed
        if AllChem.EmbedMolecule(mol, p) != 0:
            raise RuntimeError(f"ETKDG failed for seed {seed}")
        AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        conf = mol.GetConformer()
        for quad, val in zip(rotamers, presets):
            rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in quad], float(val))
        for quad, val in zip(dihedrals, slice_at):
            rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in quad], float(val))
        out.append({"start": k, "seed": seed, "presets": presets,
                    "molblock": Chem.MolToMolBlock(mol)})
    return out


class Worker:
    """One relaxed scan point per call (``multistart``) or one chain."""

    def __init__(self, numbers, prmtop, dihedrals, instances, atom_types,
                 templates, mode="multistart"):
        self.numbers = tuple(int(z) for z in numbers)
        self.prmtop = str(prmtop)
        self.dihedrals = tuple(tuple(int(i) for i in q) for q in dihedrals)
        self.instances = tuple(tuple(int(i) for i in q) for q in instances)
        self.atom_types = tuple(str(t) for t in atom_types)
        self.templates = tuple(str(t) for t in templates)
        self.mode = str(mode)
        self._ref: Dict[Any, Any] = {}
        self._mm: Dict[Any, Any] = {}

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_ref"] = {}
        s["_mm"] = {}
        return s

    def _reference(self, dims):
        key = tuple(dims)
        if key not in self._ref:
            from parametrizani2.reference import ReferenceOptimizer
            self._ref[key] = ReferenceOptimizer(
                dihedrals=[self.dihedrals[d] for d in dims],
                numbers=self.numbers, instances=self.instances, **REFERENCE_KW)
        return self._ref[key]

    def _minimizer(self, dims):
        key = tuple(dims)
        if key not in self._mm:
            from parametrizani2.mm import RestrainedMinimizer
            logging.getLogger("parametrizani2.mm").setLevel(logging.ERROR)
            self._mm[key] = RestrainedMinimizer(
                self.prmtop, dihedrals=[self.dihedrals[d] for d in dims],
                instances=self.instances, atom_types=self.atom_types, **MM_KW)
        return self._mm[key]

    # -- geometry --------------------------------------------------------

    def _mmff_point(self, dim, angle, start):
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolTransforms
        from parametrizani2.types import wrap_deg

        quad = [int(i) for i in self.dihedrals[dim]]
        mol = Chem.MolFromMolBlock(self.templates[start], removeHs=False)
        conf = mol.GetConformer()
        rdMolTransforms.SetDihedralDeg(conf, *quad, float(angle))
        props = AllChem.MMFFGetMoleculeProperties(mol)
        ff = AllChem.MMFFGetMoleculeForceField(mol, props)
        ff.MMFFAddTorsionConstraint(*quad, False, float(angle), float(angle),
                                    MMFF_FORCE)
        ff.Minimize(maxIts=MMFF_ITERS)
        err = float(abs(wrap_deg(
            rdMolTransforms.GetDihedralDeg(conf, *quad) - float(angle))))
        if err > MMFF_TOL_DEG:
            raise RuntimeError(f"MMFF torsion restraint held only to {err:.2f} deg")
        return np.asarray(conf.GetPositions(), dtype=float), err

    def _stages(self, dims, target, P0, rec):
        from parametrizani2.topology import measure_dihedrals
        ref = self._reference(dims).run(list(target), P0)
        if not ref.ok:
            rec["reason"] = f"reference:{ref.reason}"
            return rec
        mmr = self._minimizer(dims).run(list(target), P0)
        if not mmr.ok:
            rec["reason"] = f"mm:{mmr.reason}"
            return rec
        quartets = [tuple(int(i) for i in q) for q in self.dihedrals]
        rec.update(
            ok=True, e_ref=float(ref.e_ref), e_mm=float(mmr.e_mm),
            e_mm_restraint=float(mmr.e_restraint),
            angles_all_ref=[float(x) for x in measure_dihedrals(
                np.asarray(ref.positions, dtype=float), quartets)],
            angles_all_mm=[float(x) for x in measure_dihedrals(
                np.asarray(mmr.positions, dtype=float), quartets)],
            angles_instances_ref=[float(ref.angles_instances[i])
                                  for i in range(len(self.instances))],
            angles_instances_mm=[float(mmr.angles_instances[i])
                                 for i in range(len(self.instances))],
            angle_err_ref=float(ref.max_err), angle_err_mm=float(mmr.max_err),
            n_steps_ref=int(ref.n_steps))
        return rec

    def __call__(self, job):
        if self.mode == "node":
            return self._node(job)
        if self.mode == "v1chain":
            return self._chain(job)
        dim, angle, start = int(job[0]), float(job[1]), int(job[2])
        t0 = time.time()
        rec = {"dim": dim, "angle": angle, "start": start, "ok": False, "reason": ""}
        try:
            P0, err = self._mmff_point(dim, angle, start)
        except Exception as exc:  # noqa: BLE001
            rec["reason"] = f"geometry:{type(exc).__name__}: {exc}"
            rec["wall_s"] = time.time() - t0
            return rec
        rec["mmff_angle_err_deg"] = err
        rec = self._stages([dim], [angle], P0, rec)
        rec["wall_s"] = time.time() - t0
        return rec

    def _node(self, job):
        """Re-compute one FULL grid node (all d restrained): consistency check."""
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolTransforms
        target = [float(a) for a in job[1]]
        t0 = time.time()
        rec = {"target": target, "ok": False, "reason": ""}
        try:
            mol = Chem.MolFromMolBlock(self.templates[int(job[2])], removeHs=False)
            conf = mol.GetConformer()
            for quad, val in zip(self.dihedrals, target):
                rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in quad], val)
            props = AllChem.MMFFGetMoleculeProperties(mol)
            ff = AllChem.MMFFGetMoleculeForceField(mol, props)
            for quad, val in zip(self.dihedrals, target):
                ff.MMFFAddTorsionConstraint(*[int(i) for i in quad], False,
                                            val, val, MMFF_FORCE)
            ff.Minimize(maxIts=MMFF_ITERS)
            P0 = np.asarray(conf.GetPositions(), dtype=float)
        except Exception as exc:  # noqa: BLE001
            rec["reason"] = f"geometry:{type(exc).__name__}: {exc}"
            return rec
        rec = self._stages(list(range(len(self.dihedrals))), target, P0, rec)
        rec["wall_s"] = time.time() - t0
        return rec

    def _chain(self, job):
        from rdkit import Chem
        from rdkit.Chem import AllChem, rdMolTransforms
        from parametrizani2.conformers import V1_POSITION_CONSTRAINT
        from parametrizani2.types import wrap_deg

        dim, angles = int(job[0]), [float(a) for a in job[1]]
        quad = [int(i) for i in self.dihedrals[dim]]
        tol, force = V1_POSITION_CONSTRAINT
        mol = Chem.MolFromMolBlock(self.templates[0], removeHs=False)
        conf = mol.GetConformer()
        out = []
        for angle in angles:
            t0 = time.time()
            rec = {"dim": dim, "angle": angle, "start": 0, "ok": False, "reason": ""}
            try:
                rdMolTransforms.SetDihedralDeg(conf, *quad, float(angle))
                props = AllChem.MMFFGetMoleculeProperties(mol)
                ff = AllChem.MMFFGetMoleculeForceField(mol, props)
                ff.MMFFAddTorsionConstraint(*quad, False, float(angle),
                                            float(angle), MMFF_FORCE)
                for i in range(mol.GetNumAtoms()):
                    ff.MMFFAddPositionConstraint(int(i), float(tol), float(force))
                ff.Minimize(maxIts=MMFF_ITERS)
                P0 = np.asarray(conf.GetPositions(), dtype=float)
                err = float(abs(wrap_deg(
                    rdMolTransforms.GetDihedralDeg(conf, *quad) - float(angle))))
                if err > MMFF_TOL_DEG:
                    raise RuntimeError(f"MMFF held only to {err:.2f} deg")
                rec["mmff_angle_err_deg"] = err
            except Exception as exc:  # noqa: BLE001
                rec["reason"] = f"geometry:{type(exc).__name__}: {exc}"
                rec["wall_s"] = time.time() - t0
                out.append(rec)
                continue
            rec = self._stages([dim], [angle], P0, rec)
            rec["wall_s"] = time.time() - t0
            out.append(rec)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--molecule", default="butanol")
    ap.add_argument("--variant", default="default", choices=["default", "singlestart"])
    ap.add_argument("--mode", default="multistart",
                    choices=["multistart", "v1chain", "check"])
    ap.add_argument("--n-starts", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--check-nodes", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.ERROR)

    meta, target, e_ref, e_mm, ok = grid_meta(args.molecule, args.variant)
    molblock, ctx = context_molblock(meta)
    from parametrizani2.conformers import nondriven_rotamer_torsions
    rotamers = [tuple(int(i) for i in q) for q in nondriven_rotamer_torsions(ctx)]
    dihedrals = [tuple(int(i) for i in q) for q in meta["dihedrals"]]
    instances = [tuple(int(i) for i in q) for q in meta["instances"]]
    atom_types = [str(t) for t in meta["atom_types"]]
    numbers = [int(z) for z in meta["numbers"]]
    prmtop = os.path.join(TOPO, f"{args.molecule}.prmtop")
    d = int(meta["d"])

    usable = np.flatnonzero(ok & np.isfinite(e_ref) & np.isfinite(e_mm))
    best = usable[int(np.argmin(e_ref[usable]))]
    origin = [float(x) for x in target[best]]
    angles = sorted(set(float(x) for x in np.round(target[:, 0], 6)))

    n_starts = 1 if args.mode == "v1chain" else int(args.n_starts)
    templates = start_templates(molblock, dihedrals, rotamers, origin,
                                max(1, n_starts))
    worker = Worker(numbers, prmtop, dihedrals, instances, atom_types,
                    [t["molblock"] for t in templates],
                    mode={"check": "node"}.get(args.mode, args.mode))

    if args.mode == "check":
        pick = np.sort(np.random.default_rng(args.seed).choice(
            usable, size=min(args.check_nodes, usable.size), replace=False))
        jobs = [(0, tuple(target[i]), s) for i in pick
                for s in range(max(1, n_starts))]
    elif args.mode == "v1chain":
        jobs = [(dim, angles) for dim in range(d)]
    else:
        jobs = [(dim, a, s) for dim in range(d) for a in angles
                for s in range(n_starts)]

    t0 = time.time()
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as pool:
            raw = list(pool.map(worker, jobs, chunksize=1))
    else:
        raw = [worker(j) for j in jobs]
    wall = time.time() - t0
    recs = [r for item in raw for r in (item if isinstance(item, list) else [item])]

    res = {
        "molecule": args.molecule, "d": d, "variant": args.variant,
        "mode": args.mode, "grid_path": os.path.relpath(
            os.path.join(GT if args.variant == "default"
                         else os.path.join(GT, "singlestart"),
                         f"{args.molecule}_grid.npz"), REPO),
        "grid_n_starts": int(meta.get("geometry", {}).get("n_starts") or 1),
        "slice_origin": origin, "scan_angles": angles,
        "nondriven_rotamers": [list(q) for q in rotamers],
        "start_specs": [{k: v for k, v in t.items() if k != "molblock"}
                        for t in templates],
        "n_starts": n_starts, "base_seed": 1000,
        "dihedrals": [list(q) for q in dihedrals],
        "instances": [list(q) for q in instances],
        "atom_types": atom_types, "numbers": numbers,
        "reference_settings": dict(REFERENCE_KW), "mm_settings": dict(MM_KW),
        "mmff": {"force_constant": MMFF_FORCE, "max_iters": MMFF_ITERS,
                 "tol_deg": MMFF_TOL_DEG},
        "n_points": len(recs), "n_ok": int(sum(1 for r in recs if r["ok"])),
        "n_reference_optimizations": len(recs),
        "failure_reasons": {},
        "wall_s": wall, "workers": int(args.workers),
        "env": {"python": platform.python_version(), "executable": sys.executable,
                "numpy": np.__version__, "platform": platform.platform()},
        "command": " ".join([os.path.relpath(os.path.abspath(__file__), REPO)]
                            + list(sys.argv[1:])),
        "records": recs,
    }
    for r in recs:
        if not r["ok"]:
            res["failure_reasons"][r["reason"]] = \
                res["failure_reasons"].get(r["reason"], 0) + 1

    if args.mode == "check":
        pick = [int(i) for i in pick]
        # the rebuilt grid node is the LOWEST-e_ref of its n_starts starts, so
        # the check has to make the same selection before comparing
        pools = {}
        for j, r in enumerate(recs):
            if not r["ok"]:
                continue
            pools.setdefault(j // max(1, n_starts), []).append(r)
        st_mm, got_mm, st_ref, got_ref = [], [], [], []
        for k, i in enumerate(pick):
            pool = pools.get(k) or []
            if not pool:
                continue
            r = min(pool, key=lambda x: float(x["e_ref"]))
            st_mm.append(float(e_mm[i])); got_mm.append(float(r["e_mm"]))
            st_ref.append(float(e_ref[i])); got_ref.append(float(r["e_ref"]))

        def cmp(a, b):
            a = np.array(a); b = np.array(b)
            if a.size < 2:
                return {"n": int(a.size)}
            ca = a - a.mean(); cb = b - b.mean()
            return {"n": int(a.size),
                    "rms_centred": float(np.sqrt(np.mean((ca - cb) ** 2))),
                    "max_abs_centred": float(np.max(np.abs(ca - cb))),
                    "mean_offset": float(np.mean(b - a))}
        res["node_indices"] = pick
        res["e_mm_vs_stored"] = cmp(st_mm, got_mm)
        res["e_ref_vs_stored"] = cmp(st_ref, got_ref)
        print(f"check {args.molecule}/{args.variant}: "
              f"E_MM {res['e_mm_vs_stored']}, E_ref {res['e_ref_vs_stored']}")

    print(f"{args.molecule}/{args.variant} {args.mode}: {res['n_ok']}/"
          f"{res['n_points']} ok in {wall:.0f}s; origin {origin}; "
          f"rotamers {rotamers}")
    if res["failure_reasons"]:
        print("  failures:", res["failure_reasons"])
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(res, fh, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
