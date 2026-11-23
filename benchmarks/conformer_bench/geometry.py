"""Geometry measurement and structural-integrity checks.

Everything in here is pure numpy / RDKit and has no ML or OpenMM dependency,
so it can be imported (and unit tested) cheaply.

Angle convention: **identical to RDKit's** ``rdMolTransforms.GetDihedralDeg``,
i.e. the IUPAC sign convention returning a value in ``(-180, 180]``, which we
then wrap with :func:`parametrizani2.types.wrap_deg` into ``[-180, 180)``.
ASE's ``Atoms.get_dihedral`` returns the *same* angle mapped to ``[0, 360)``;
we never use it for measurement so that one convention holds throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from parametrizani2.types import wrap_deg

__all__ = [
    "dihedral_deg",
    "dihedrals_deg",
    "angle_error",
    "max_angle_error",
    "StructureFingerprint",
    "fingerprint",
    "StructureDiff",
    "compare_structures",
    "min_nonbonded_distance",
    "potential_stereocenters",
]


# --------------------------------------------------------------------------
# dihedral measurement
# --------------------------------------------------------------------------


def dihedral_deg(positions: np.ndarray, idx: Sequence[int]) -> float:
    """Dihedral i-j-k-l in degrees, RDKit sign convention, wrapped."""
    p = np.asarray(positions, dtype=float)
    p0, p1, p2, p3 = p[idx[0]], p[idx[1]], p[idx[2]], p[idx[3]]
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-9:
        return float("nan")
    b1n = b1 / n1
    v = b0 - np.dot(b0, b1n) * b1n
    w = b2 - np.dot(b2, b1n) * b1n
    if np.linalg.norm(v) < 1e-9 or np.linalg.norm(w) < 1e-9:
        return float("nan")  # dihedral undefined (planar inner angle)
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1n, v), w))
    return float(wrap_deg(np.degrees(np.arctan2(y, x))))


def dihedrals_deg(positions: np.ndarray, idx_list: Iterable[Sequence[int]]) -> Tuple[float, ...]:
    return tuple(dihedral_deg(positions, i) for i in idx_list)


def angle_error(achieved, target) -> np.ndarray:
    """Per-component |achieved - target| on the circle, in degrees."""
    return np.abs(wrap_deg(np.asarray(achieved, float) - np.asarray(target, float)))


def max_angle_error(achieved, target) -> float:
    e = angle_error(achieved, target)
    return float(np.max(e)) if e.size else 0.0


# --------------------------------------------------------------------------
# structural integrity: clashes, broken bonds, stereo
# --------------------------------------------------------------------------

# covalent radii (Angstrom), only the elements we need
_COV = {1: 0.31, 6: 0.76, 7: 0.71, 8: 0.66, 9: 0.57, 15: 1.07, 16: 1.05, 17: 1.02}


def _bonded_pairs(mol) -> List[Tuple[int, int]]:
    return [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]


def _topological_distance_matrix(mol) -> np.ndarray:
    from rdkit import Chem

    return Chem.GetDistanceMatrix(mol)


def min_nonbonded_distance(mol, positions: np.ndarray, min_path: int = 3) -> Tuple[float, Tuple[int, int]]:
    """Smallest distance between atom pairs separated by >= ``min_path`` bonds.

    Reported as a *ratio* elsewhere; here it is the raw distance plus the pair.
    """
    P = np.asarray(positions, float)
    D = _topological_distance_matrix(mol)
    n = P.shape[0]
    best = (np.inf, (-1, -1))
    for i in range(n):
        d = np.linalg.norm(P - P[i], axis=1)
        for j in range(i + 1, n):
            if D[i, j] < min_path:
                continue
            if d[j] < best[0]:
                best = (float(d[j]), (i, j))
    return best


def _chiral_parity(positions: np.ndarray, center: int, nbrs: Sequence[int]) -> int:
    """Sign of the signed volume of the first three neighbours seen from the
    fourth.  A topological invariant of the embedding for a 4-coordinate atom:
    it can only change by umbrella inversion or by breaking a bond."""
    P = np.asarray(positions, float)
    a, b, c = (P[nbrs[0]] - P[center], P[nbrs[1]] - P[center], P[nbrs[2]] - P[center])
    v = float(np.dot(np.cross(a, b), c))
    return int(np.sign(v)) if abs(v) > 1e-6 else 0


@dataclass
class StructureFingerprint:
    """Everything needed to detect that a generated geometry is a different
    *molecule* (or a different stereoisomer) rather than a different
    conformer."""

    bond_lengths: Dict[Tuple[int, int], float]
    parities: Dict[int, int]
    cip_atoms: Tuple[Tuple[int, str], ...]
    cip_bonds: Tuple[Tuple[Tuple[int, int], str], ...]
    ring_bond_lengths: Dict[Tuple[int, int], float] = field(default_factory=dict)


def fingerprint(mol, positions: np.ndarray) -> StructureFingerprint:
    """Measure the fingerprint of ``positions`` using ``mol``'s connectivity.

    ``mol`` is only used for topology; the coordinates are taken from
    ``positions``, so the same template can fingerprint many geometries.
    """
    from rdkit import Chem

    P = np.asarray(positions, float)
    bl: Dict[Tuple[int, int], float] = {}
    rbl: Dict[Tuple[int, int], float] = {}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        key = (min(i, j), max(i, j))
        bl[key] = float(np.linalg.norm(P[i] - P[j]))
        if b.IsInRing():
            rbl[key] = bl[key]

    par: Dict[int, int] = {}
    for a in mol.GetAtoms():
        nb = [x.GetIdx() for x in a.GetNeighbors()]
        if len(nb) == 4:
            par[a.GetIdx()] = _chiral_parity(P, a.GetIdx(), sorted(nb)[:3])

    # CIP codes assigned *from the 3D geometry*
    work = Chem.Mol(mol)
    conf = work.GetConformer()
    for i in range(work.GetNumAtoms()):
        conf.SetAtomPosition(i, P[i].tolist())
    Chem.AssignStereochemistryFrom3D(work)
    cip_a = tuple(
        (a.GetIdx(), a.GetPropsAsDict().get("_CIPCode", str(a.GetChiralTag())))
        for a in work.GetAtoms()
        if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        or a.HasProp("_CIPCode")
    )
    cip_b = tuple(
        ((b.GetBeginAtomIdx(), b.GetEndAtomIdx()), str(b.GetStereo()))
        for b in work.GetBonds()
        if b.GetStereo() != Chem.BondStereo.STEREONONE
    )
    return StructureFingerprint(bl, par, cip_a, cip_b, rbl)


def potential_stereocenters(mol) -> set:
    """Atoms that are, or could be, tetrahedral stereocentres.

    Parity comparison is only meaningful at these atoms when the two geometries
    come from *different* embeddings: ETKDG is free to place the three
    hydrogens of a methyl group in either handedness, so the signed volume at a
    CH3 or CH2 carbon legitimately differs between independent embeddings and
    is **not** evidence of a failure.  Within one embedding (generator output
    vs. optimized output) every 4-coordinate atom is comparable, which is what
    detects a genuine umbrella inversion.
    """
    from rdkit import Chem

    out = set()
    try:
        si = Chem.FindPotentialStereo(Chem.Mol(mol))
        for e in si:
            if str(e.type).endswith("Atom_Tetrahedral"):
                out.add(int(e.centeredOn))
    except Exception:  # pragma: no cover - older RDKit
        for idx, _ in Chem.FindMolChiralCenters(
            Chem.Mol(mol), includeUnassigned=True, useLegacyImplementation=False
        ):
            out.add(int(idx))
    return out


@dataclass
class StructureDiff:
    max_bond_strain: float = 0.0          # max |dL|/L0 over all bonds
    max_ring_bond_strain: float = 0.0
    n_parity_flips: int = 0               # over `parity_atoms`
    global_reflection: bool = False       # *all* parities flipped == mirror image
    stereo_changed: bool = False          # CIP atom / bond labels differ
    clash_ratio: float = np.inf           # min 1-4+ distance / sum of cov radii
    clash_pair: Tuple[int, int] = (-1, -1)

    @property
    def problems(self) -> List[str]:
        out: List[str] = []
        if self.clash_ratio < 1.0:
            out.append("steric_clash")
        if self.max_ring_bond_strain > 0.10:
            out.append("ring_problem")
        elif self.max_bond_strain > 0.15:
            out.append("broken_bond")
        if self.n_parity_flips and not self.global_reflection:
            out.append("chirality_inversion")
        if self.stereo_changed:
            out.append("stereo_flip")
        return out


def compare_structures(
    mol,
    positions: np.ndarray,
    ref: StructureFingerprint,
    clash_min_path: int = 3,
    parity_atoms: Optional[Iterable[int]] = None,
) -> StructureDiff:
    """Compare a generated geometry against a reference fingerprint.

    ``parity_atoms`` restricts the chirality comparison.  ``None`` means every
    4-coordinate atom, which is only valid when ``ref`` and ``positions``
    describe the *same* embedding.  Pass :func:`potential_stereocenters` when
    comparing against an independently embedded template.
    """
    fp = fingerprint(mol, positions)
    d = StructureDiff()

    strains = []
    ring_strains = []
    for key, L0 in ref.bond_lengths.items():
        L = fp.bond_lengths[key]
        s = abs(L - L0) / max(L0, 1e-6)
        strains.append(s)
        if key in ref.ring_bond_lengths:
            ring_strains.append(s)
    d.max_bond_strain = float(max(strains)) if strains else 0.0
    d.max_ring_bond_strain = float(max(ring_strains)) if ring_strains else 0.0

    keys = set(ref.parities) if parity_atoms is None else (set(ref.parities) & set(parity_atoms))
    flips = [k for k in keys if fp.parities.get(k, 0) != ref.parities[k]]
    d.n_parity_flips = len(flips)
    nonzero = [k for k in keys if ref.parities[k] != 0]
    d.global_reflection = bool(
        nonzero
        and len(flips) == len(nonzero)
        and all(fp.parities.get(k, 0) == -ref.parities[k] for k in nonzero)
    )
    d.stereo_changed = (fp.cip_atoms != ref.cip_atoms) or (fp.cip_bonds != ref.cip_bonds)

    dist, pair = min_nonbonded_distance(mol, positions, min_path=clash_min_path)
    zi = mol.GetAtomWithIdx(pair[0]).GetAtomicNum() if pair[0] >= 0 else 1
    zj = mol.GetAtomWithIdx(pair[1]).GetAtomicNum() if pair[1] >= 0 else 1
    rsum = _COV.get(zi, 0.8) + _COV.get(zj, 0.8)
    d.clash_ratio = float(dist / rsum) if np.isfinite(dist) else np.inf
    d.clash_pair = pair
    return d
