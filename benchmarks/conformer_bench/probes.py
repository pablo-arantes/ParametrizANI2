"""Small, cheap experiments that answer specific factual questions.

* :func:`verify_set_dihedral` - does ``rdMolTransforms.SetDihedralDeg`` on one
  bond really leave the other acyclic dihedrals alone, and is the sequential
  application order-independent?
* :func:`measure_pull_range` - how far from the target can the *reference*
  optimizer's ``FixInternals`` SHAKE iteration still recover?
* :func:`ani_noise_floor` - the numerical energy resolution of the reference
  potential, which is the floor below which a hysteresis number is meaningless.
* :func:`nearest_neighbour_distances` - how "warm" a nearest-neighbour warm
  start actually is, as a function of the number of points already computed and
  of ``d``.  This is the quantity that decides whether the 1D adiabatic scan
  idea survives in n dimensions.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from parametrizani2.types import periodic_distance, wrap_deg

from .geometry import dihedral_deg, dihedrals_deg
from .systems import BenchSystem

__all__ = [
    "enumerate_torsions",
    "verify_set_dihedral",
    "stereo_probe",
    "ase_vs_rdkit_rotation",
    "measure_pull_range",
    "ani_noise_floor",
    "nearest_neighbour_distances",
]


# --------------------------------------------------------------------------
# torsion inventory
# --------------------------------------------------------------------------


def enumerate_torsions(mol) -> List[Tuple[int, int, int, int]]:
    """Every proper torsion i-j-k-l of the molecule (one per (i,j,k,l), both
    directions collapsed)."""
    out = []
    seen = set()
    for b in mol.GetBonds():
        j, k = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        for aj in mol.GetAtomWithIdx(j).GetNeighbors():
            if aj.GetIdx() == k:
                continue
            for ak in mol.GetAtomWithIdx(k).GetNeighbors():
                if ak.GetIdx() == j:
                    continue
                q = (aj.GetIdx(), j, k, ak.GetIdx())
                key = min(q, tuple(reversed(q)))
                if key in seen:
                    continue
                seen.add(key)
                out.append(q)
    return out


# --------------------------------------------------------------------------
# SetDihedralDeg verification
# --------------------------------------------------------------------------


@dataclass
class SetDihedralReport:
    system: str
    n_trials: int = 0
    # max |change| in degrees, by relationship of the monitored torsion to the
    # torsion that was set
    max_change_same_bond: float = 0.0
    max_change_other_driven: float = 0.0
    max_change_other_bond_acyclic: float = 0.0
    max_change_other_bond_ring: float = 0.0
    max_bond_length_change: float = 0.0
    # after setting all d sequentially
    max_target_error: float = 0.0
    max_order_spread_angle: float = 0.0   # spread of achieved angles over orders
    max_order_spread_rmsd: float = 0.0    # best-fit RMSD between order variants
    ring_exceptions: List[str] = field(default_factory=list)
    rows: List[Dict[str, object]] = field(default_factory=list)


def verify_set_dihedral(system: BenchSystem, n_trials: int = 24, seed: int = 0) -> SetDihedralReport:
    """Measure what ``SetDihedralDeg`` actually does to *every other* torsion."""
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms
    from rdkit.Chem import rdMolAlign

    rep = SetDihedralReport(system=system.name)
    rng = np.random.default_rng(seed)
    base = system.mol(embed_seed=0xC0FFEE, mmff=True)
    all_tors = enumerate_torsions(base)
    driven = [tuple(int(i) for i in q) for q in system.dihedral_indices]
    d = len(driven)

    def central(q):
        return (min(q[1], q[2]), max(q[1], q[2]))

    ring_bonds = {
        central((0, b.GetBeginAtomIdx(), b.GetEndAtomIdx(), 0))
        for b in base.GetBonds()
        if b.IsInRing()
    }
    bond_pairs = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in base.GetBonds()]

    for trial in range(n_trials):
        mol = system.mol(embed_seed=int(rng.integers(1, 10**6)), mmff=True)
        conf = mol.GetConformer()
        P0 = conf.GetPositions()
        tors0 = {q: dihedral_deg(P0, q) for q in all_tors}
        L0 = np.array([np.linalg.norm(P0[i] - P0[j]) for i, j in bond_pairs])

        # --- one-at-a-time cross-talk -----------------------------------
        for k, qk in enumerate(driven):
            tgt = float(wrap_deg(rng.uniform(-180, 180)))
            mol_k = Chem.Mol(mol)
            conf_k = mol_k.GetConformer()
            try:
                rdMolTransforms.SetDihedralDeg(conf_k, *qk, tgt)
            except Exception as exc:
                rep.ring_exceptions.append(f"{system.name} {qk}: {exc}")
                continue
            P1 = conf_k.GetPositions()
            got = dihedral_deg(P1, qk)
            rep.rows.append(
                dict(system=system.name, trial=trial, set=qk, target=tgt,
                     achieved=got, err=float(abs(wrap_deg(got - tgt))))
            )
            rep.max_target_error = max(rep.max_target_error, float(abs(wrap_deg(got - tgt))))
            L1 = np.array([np.linalg.norm(P1[i] - P1[j]) for i, j in bond_pairs])
            rep.max_bond_length_change = max(
                rep.max_bond_length_change, float(np.max(np.abs(L1 - L0)))
            )
            for q in all_tors:
                if q == qk or tuple(reversed(q)) == qk:
                    continue
                ch = float(abs(wrap_deg(dihedral_deg(P1, q) - tors0[q])))
                if central(q) == central(qk):
                    rep.max_change_same_bond = max(rep.max_change_same_bond, ch)
                elif q in driven or tuple(reversed(q)) in driven:
                    rep.max_change_other_driven = max(rep.max_change_other_driven, ch)
                elif central(q) in ring_bonds:
                    rep.max_change_other_bond_ring = max(rep.max_change_other_bond_ring, ch)
                else:
                    rep.max_change_other_bond_acyclic = max(
                        rep.max_change_other_bond_acyclic, ch
                    )

        # --- order dependence of the sequential application --------------
        if d > 1:
            tgt = tuple(float(x) for x in wrap_deg(rng.uniform(-180, 180, size=d)))
            variants = []
            for order in itertools.permutations(range(d)):
                mol_o = Chem.Mol(mol)
                conf_o = mol_o.GetConformer()
                failed = False
                for k in order:
                    try:
                        rdMolTransforms.SetDihedralDeg(conf_o, *driven[k], float(tgt[k]))
                    except Exception as exc:
                        rep.ring_exceptions.append(f"{system.name} {driven[k]}: {exc}")
                        failed = True
                        break
                if failed:
                    continue
                variants.append((order, mol_o, conf_o.GetPositions()))
            if len(variants) > 1:
                angs = np.array([dihedrals_deg(P, driven) for _, _, P in variants])
                rep.max_target_error = max(
                    rep.max_target_error,
                    float(np.max(np.abs(wrap_deg(angs - np.asarray(tgt))))),
                )
                spread = float(np.max(np.abs(wrap_deg(angs - angs[0]))))
                rep.max_order_spread_angle = max(rep.max_order_spread_angle, spread)
                ref_mol = variants[0][1]
                for _, mol_o, _ in variants[1:]:
                    rmsd = rdMolAlign.GetBestRMS(Chem.Mol(mol_o), Chem.Mol(ref_mol))
                    rep.max_order_spread_rmsd = max(rep.max_order_spread_rmsd, float(rmsd))
        rep.n_trials += 1
    return rep


# --------------------------------------------------------------------------
# the chirality check: does it fire when it should, and does it ever fire
# spuriously on a molecule that actually has a stereocentre?
# --------------------------------------------------------------------------

# (R)-2-butanol: C0 C1(*) O2 C3 C4, hydroxyl H at index 9.
CHIRAL_SYSTEM = BenchSystem(
    name="r_2_butanol",
    smiles="C[C@@H](O)CC",
    dihedral_indices=((0, 1, 3, 4), (3, 1, 2, 9)),
    dihedral_names=("C-C-C-C", "C-C-O-H"),
    note="the only test molecule with a real stereocentre",
    rotamer_torsions=((4, 3, 1, 2),),
    rotamer_values=((60.0,), (180.0,), (-60.0,), (0.0,)),
)


def stereo_probe(n_targets: int = 8, seed: int = 0, ref_optimizer=None
                 ) -> Dict[str, object]:
    """Three things, on a molecule that has a stereocentre:

    1. the detector fires on a deliberately mirrored geometry (positive
       control - without this, "no stereo flips observed" means nothing);
    2. :func:`geometry.potential_stereocenters` finds the one real centre;
    3. running real targets through generate + reference optimization never
       flips it.

    The three systems in the main benchmark are achiral, so their stereo
    column is vacuously clean; this is what makes the check meaningful.
    """
    from .geometry import (compare_structures, fingerprint,
                           potential_stereocenters)
    from .reference import ReferenceOptimizer
    from .strategies import RdkitSequential

    s = CHIRAL_SYSTEM
    mol = s.mol(embed_seed=0xC0FFEE, mmff=True)
    P = mol.GetConformer().GetPositions()
    fp = fingerprint(mol, P)
    stereo = potential_stereocenters(mol)

    mirrored = P.copy()
    mirrored[:, 0] *= -1.0
    dm = compare_structures(mol, mirrored, fp, parity_atoms=stereo)

    ro = ref_optimizer or ReferenceOptimizer(s.dihedral_indices, n_threads=2)
    numbers = [a.GetAtomicNum() for a in mol.GetAtoms()]
    rng = np.random.default_rng(seed)
    nodes = np.arange(-180.0, 180.0, 15.0)
    rows = []
    for _ in range(n_targets):
        t = tuple(float(x) for x in rng.choice(nodes, size=s.d))
        for k in range(2):
            g = RdkitSequential(s, seed=1000 + 97 * k, rotamer=k)(t, None)
            if g.positions is None:
                rows.append(dict(target=list(t), start=k, ok=False,
                                 reason=g.reason))
                continue
            r = ro.run(numbers, g.positions, t, mol=mol,
                       ref_fingerprint=fingerprint(mol, g.positions))
            d = (compare_structures(mol, r.positions, fp, parity_atoms=stereo)
                 if r.positions is not None else None)
            rows.append(dict(
                target=list(t), start=k, ok=bool(r.ok), reason=r.reason,
                gen_stereo_changed=bool(
                    compare_structures(mol, g.positions, fp,
                                       parity_atoms=stereo).stereo_changed),
                ref_stereo_changed=bool(d.stereo_changed) if d else None,
                ref_stereocenter_flips=int(d.n_parity_flips) if d else None,
            ))
    return dict(
        system=s.name, smiles=s.smiles,
        potential_stereocenters=sorted(stereo),
        cip_of_input=[list(x) for x in fp.cip_atoms],
        mirror_detected=bool(dm.stereo_changed or dm.n_parity_flips > 0),
        mirror_problems=dm.problems,
        n_points=len(rows),
        n_gen_stereo_changed=sum(1 for r in rows if r.get("gen_stereo_changed")),
        n_ref_stereo_changed=sum(1 for r in rows if r.get("ref_stereo_changed")),
        rows=rows,
    )


# --------------------------------------------------------------------------
# ase.Atoms.set_dihedral without a mask: what the installed dev copy does
# --------------------------------------------------------------------------


def ase_vs_rdkit_rotation(
    system: BenchSystem, step_deg: float = 15.0, seed: int = 0
) -> List[Dict[str, object]]:
    """Compare the two ways of rigidly rotating to a new dihedral value.

    The installed dev copy of ParametrizANI warm-starts each scan point with
    ``ase_atoms.set_dihedral(at1, at2, at3, at4, deg)`` and no ``mask``.  ASE's
    docstring is explicit: *"if not provided, set mask to the last atom in the
    dihedral description"*, so only atom ``at4`` is rotated and every
    substituent of ``at4`` is left behind.  RDKit's ``SetDihedralDeg`` rotates
    the whole branch.  This measures the difference in bond strain and in how
    many atoms move.
    """
    from ase import Atoms
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms

    mol = system.mol(embed_seed=0xC0FFEE, mmff=True)
    symbols = [a.GetSymbol() for a in mol.GetAtoms()]
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    P0 = mol.GetConformer().GetPositions()
    L0 = np.array([np.linalg.norm(P0[i] - P0[j]) for i, j in bonds])
    out = []
    for q in system.dihedral_indices:
        q = [int(i) for i in q]
        cur = dihedral_deg(P0, q)
        tgt = float(wrap_deg(cur + step_deg))
        row: Dict[str, object] = dict(system=system.name, quartet=q, step=step_deg)

        at = Atoms(symbols=symbols, positions=P0.copy())
        at.set_dihedral(*q, tgt)
        Pa = at.get_positions()
        La = np.array([np.linalg.norm(Pa[i] - Pa[j]) for i, j in bonds])
        row["ase_n_atoms_moved"] = int(np.sum(np.linalg.norm(Pa - P0, axis=1) > 1e-8))
        row["ase_max_bond_strain"] = float(np.max(np.abs(La - L0) / L0))
        row["ase_achieved"] = dihedral_deg(Pa, q)

        work = Chem.Mol(mol)
        conf = work.GetConformer()
        try:
            rdMolTransforms.SetDihedralDeg(conf, *q, tgt)
            Pr = conf.GetPositions()
            Lr = np.array([np.linalg.norm(Pr[i] - Pr[j]) for i, j in bonds])
            row["rdkit_n_atoms_moved"] = int(
                np.sum(np.linalg.norm(Pr - P0, axis=1) > 1e-8))
            row["rdkit_max_bond_strain"] = float(np.max(np.abs(Lr - L0) / L0))
            row["rdkit_achieved"] = dihedral_deg(Pr, q)
            row["rmsd_ase_vs_rdkit"] = float(
                np.sqrt(np.mean(np.sum((Pa - Pr) ** 2, axis=1))))
        except Exception as exc:
            row["rdkit_error"] = str(exc)
        row["n_atoms"] = int(mol.GetNumAtoms())
        out.append(row)
    return out


# --------------------------------------------------------------------------
# how far can FixInternals pull?
# --------------------------------------------------------------------------


def measure_pull_range(
    system: BenchSystem,
    offsets: Sequence[float] = (0.0, 1.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0, 90.0, 120.0),
    seed: int = 3,
    ref_optimizer=None,
) -> List[Dict[str, object]]:
    """Offset the starting geometry from the target by ``offset`` degrees in
    every driven torsion and see whether the reference optimization survives."""
    from rdkit.Chem import rdMolTransforms

    from .reference import ReferenceOptimizer

    ro = ref_optimizer or ReferenceOptimizer(system.dihedral_indices, n_threads=2)
    rng = np.random.default_rng(seed)
    target = tuple(float(x) for x in wrap_deg(rng.uniform(-180, 180, size=system.d)))
    out = []
    for off in offsets:
        mol = system.mol(embed_seed=7, mmff=True)
        conf = mol.GetConformer()
        skipped = 0
        for q, t in zip(system.dihedral_indices, target):
            try:
                rdMolTransforms.SetDihedralDeg(conf, *[int(i) for i in q], float(t + off))
            except Exception:
                skipped += 1
        P = conf.GetPositions()
        nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
        r = ro.run(nums, P, target)
        out.append(dict(system=system.name, offset=float(off), ok=bool(r.ok),
                        reason=r.reason, n_steps=r.n_steps, e_kcal=r.e_kcal,
                        max_err=r.max_err, skipped_ring=skipped))
    return out


# --------------------------------------------------------------------------
# numerical noise floor of the reference potential
# --------------------------------------------------------------------------


def ani_noise_floor(system: BenchSystem, n: int = 8, dtype: str = "float64",
                    seed: int = 0) -> Dict[str, float]:
    """Spread of the reference energy over random rigid rotations/translations
    of the *same* geometry.  Rotational invariance is exact in exact arithmetic,
    so this is pure numerics."""
    from .reference import ReferenceOptimizer

    ro = ReferenceOptimizer(system.dihedral_indices, dtype=dtype, n_threads=2)
    mol = system.mol(embed_seed=5, mmff=True)
    nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
    P = mol.GetConformer().GetPositions()
    rng = np.random.default_rng(seed)
    es = []
    for _ in range(n):
        A = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(A)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        es.append(ro.energy(nums, P @ Q.T + rng.normal(scale=5.0, size=3)))
    es = np.asarray(es, float)
    return dict(system=system.name, dtype=dtype, n=n,
                spread=float(es.max() - es.min()), std=float(es.std()))


# --------------------------------------------------------------------------
# how warm is a nearest-neighbour warm start?
# --------------------------------------------------------------------------


def nearest_neighbour_distances(
    d: int,
    n_points: Sequence[int] = (20, 40, 60, 80, 120, 200),
    grid_step: float = 15.0,
    n_rep: int = 200,
    seed: int = 0,
) -> List[Dict[str, float]]:
    """Distribution of the distance to the nearest already-sampled point when
    ``N`` points have been drawn from the ``grid_step``-degree grid on T^d.

    Reported both as the full torus distance (the quantity
    ``periodic_distance`` returns) and as the per-torsion maximum, because the
    latter is what sets the number of 15-degree twisting steps needed.
    """
    rng = np.random.default_rng(seed)
    nodes = np.arange(-180.0, 180.0, grid_step)
    out = []
    for N in n_points:
        dist, maxcomp = [], []
        for _ in range(n_rep):
            pts = rng.choice(nodes, size=(N, d))
            tgt = rng.choice(nodes, size=d)
            diff = wrap_deg(pts - tgt)
            dd = np.sqrt(np.sum(diff * diff, axis=1))
            i = int(np.argmin(dd))
            dist.append(float(dd[i]))
            maxcomp.append(float(np.max(np.abs(diff[i]))))
        dist = np.asarray(dist)
        maxcomp = np.asarray(maxcomp)
        out.append(dict(d=d, n_points=N,
                        torus_mean=float(dist.mean()), torus_p95=float(np.percentile(dist, 95)),
                        maxcomp_mean=float(maxcomp.mean()),
                        maxcomp_p95=float(np.percentile(maxcomp, 95)),
                        steps_mean=float(np.mean(np.ceil(maxcomp / 15.0))),
                        steps_p95=float(np.percentile(np.ceil(maxcomp / 15.0), 95))))
    return out
